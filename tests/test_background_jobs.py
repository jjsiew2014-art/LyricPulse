"""Background/cancellation regressions. No QApplication or native widget is created."""
from __future__ import annotations

import copy
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QCoreApplication, QTimer
from PySide6.QtGui import QColor
import karaoke_pybridge
from ai_worker.process_utils import (
    FFmpegPipe, LineReader, PipeTail, PipeWriter, TaskCancelledError,
    check_cancel, run_cancellable, start_owned_process, stop_owned_process,
)
from ai_worker.worker_server import AIWorkerSidecar
from app.background_jobs import BatchQueueStore, BatchWorker, VideoExportWorker, prepare_jobs, error_text
from app.ui import karaoke_preview_widget as preview
from app.ui.main_window import KaraokeStudioWindow


def project():
    p = json.loads(karaoke_pybridge.default_project_json())
    p["duration_ms"] = 200
    return p


def jobs():
    return prepare_jobs([{"audio_path": f"song_{i}.wav", "project": None} for i in range(3)])


def test_batch_failure_isolated_and_retry_skips_completed(tmp_path):
    store = BatchQueueStore(tmp_path / "queue.json")
    called = []
    def process(job, progress, cancel):
        called.append(job["audio_path"])
        progress(20, "testing")
        if job["audio_path"] == "song_1.wav":
            raise RuntimeError("bad input")
        return project()
    worker = BatchWorker(jobs(), "sync", process, store=store)
    worker.run()
    assert worker.summary["completed"] == 2
    assert worker.summary["failed"] == 1
    assert called == ["song_0.wav", "song_1.wav", "song_2.wav"]
    restored = store.load()
    assert [j["sync_state"] for j in restored] == ["complete", "failed", "complete"]
    failed = [j["job_id"] for j in restored if j["sync_state"] == "failed"]
    retry_calls = []
    retry = BatchWorker(restored, "sync", lambda j, p, c: retry_calls.append(j["audio_path"]) or project(),
                        store=store, job_ids=failed)
    retry.run()
    assert retry_calls == ["song_1.wav"]
    assert all(j["sync_state"] == "complete" for j in store.load())


def test_batch_cancel_keeps_completed_and_remaining_pending():
    worker = None
    def process(job, progress, cancel):
        if job["audio_path"] == "song_1.wav":
            worker.cancel()
            check_cancel(cancel)
        return project()
    worker = BatchWorker(jobs(), "sync", process)
    worker.run()
    assert worker.summary["completed"] == 1
    assert worker.summary["cancelled"] == 1
    assert [j["sync_state"] for j in worker.jobs] == ["complete", "cancelled", "pending"]


def test_cancel_before_start_does_not_run_processor():
    processor = MagicMock()
    worker = BatchWorker(jobs(), "sync", processor)
    worker.cancel()
    worker.run()
    processor.assert_not_called()
    assert worker.summary["stopped"]
    assert all(j["sync_state"] == "pending" for j in worker.jobs)


def test_checkpoint_recovers_interrupted_tasks_and_missing_outputs(tmp_path):
    entries = jobs()
    entries[0]["sync_state"] = "running"
    entries[1].update(project=project(), sync_state="complete", export_state="running")
    entries[2].update(project=project(), sync_state="complete", export_state="complete", outputs=[str(tmp_path / "missing.mov")])
    store = BatchQueueStore(tmp_path / "queue.json")
    store.save(entries)
    recovered = store.load()
    assert recovered[0]["sync_state"] == "pending"
    assert recovered[1]["export_state"] == "pending"
    assert recovered[2]["export_state"] == "pending"


def test_atomic_checkpoint_failure_preserves_previous_file(tmp_path, monkeypatch):
    store = BatchQueueStore(tmp_path / "queue.json")
    store.save(jobs())
    before = store.path.read_bytes()
    monkeypatch.setattr("app.background_jobs.os.replace", MagicMock(side_effect=OSError("disk full")))
    with pytest.raises(OSError):
        store.save([])
    assert store.path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_corrupt_checkpoint_not_overwritten(tmp_path):
    path = tmp_path / "queue.json"
    path.write_text("broken json", encoding="utf-8")
    with pytest.raises(ValueError):
        BatchQueueStore(path).load()
    assert path.read_text(encoding="utf-8") == "broken json"


def test_duplicate_names_have_stable_unique_output_names():
    entries = prepare_jobs([{"audio_path": "a/song.wav"}, {"audio_path": "b/song.wav"}, {"audio_path": "c/song.wav"}])
    assert [j["output_stem"] for j in entries] == ["song", "song_2", "song_3"]
    identities = [j["job_id"] for j in entries]
    prepare_jobs(entries)
    assert [j["output_stem"] for j in entries] == ["song", "song_2", "song_3"]
    assert [j["job_id"] for j in entries] == identities


def test_video_worker_uses_immutable_snapshot_and_reports_failure():
    p, mode = project(), {"mode": "test", "output_path": "out.mov"}
    captured = []
    class Exporter:
        last_export_stats = {"frames": 2}
        def export_video(self, payload, params, **kwargs):
            captured.append((payload, params))
            return params["output_path"]
    worker = VideoExportWorker(p, mode, exporter_factory=Exporter)
    p["title"] = "changed later"
    mode["output_path"] = "changed.mov"
    worker.run()
    assert captured[0][0]["title"] != p["title"]
    assert worker.result["output"] == "out.mov"
    class BrokenExporter:
        def export_video(self, *args, **kwargs):
            raise RuntimeError("encoder failure")
    broken = VideoExportWorker(p, mode, exporter_factory=BrokenExporter)
    broken.run()
    assert broken.error == "encoder failure"
    assert broken.result is None


def test_video_worker_cancel_before_start():
    factory = MagicMock()
    worker = VideoExportWorker(project(), {"output_path": "out.mov"}, exporter_factory=factory)
    cancelled = []
    worker.cancelled.connect(lambda: cancelled.append(True))
    worker.cancel()
    worker.run()
    factory.assert_not_called()
    assert cancelled == [True]


def test_subprocess_stderr_flood_does_not_deadlock_and_is_bounded():
    result = run_cancellable([sys.executable, "-c", "import sys;sys.stderr.buffer.write(b'x'*2000000);sys.stdout.write('ok')"], timeout=10)
    assert result.returncode == 0
    assert result.stdout == "ok"
    assert len(result.stderr) == 65536


def test_blocked_stdin_write_times_out_and_reaps_process():
    session = FFmpegPipe([sys.executable, "-c", "import time;time.sleep(30)"], write_timeout=0.2)
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        with session:
            session.write(b"x" * 4000000)
    assert time.monotonic() - start < 5
    assert session.proc.poll() is not None
    assert not session.writer.thread.is_alive()
    assert not session.stderr.thread.is_alive()


def test_cancel_during_blocked_write_reaps_process():
    cancelled = threading.Event()
    timer = threading.Timer(0.2, cancelled.set)
    session = FFmpegPipe([sys.executable, "-c", "import time;time.sleep(30)"], cancel_cb=cancelled.is_set)
    timer.start()
    try:
        with pytest.raises(TaskCancelledError):
            with session:
                session.write(b"x" * 4000000)
    finally:
        timer.cancel()
    assert session.proc.poll() is not None
    assert not session.writer.thread.is_alive()


def test_encoding_finalization_timeout_reaps_process():
    session = FFmpegPipe([sys.executable, "-c", "import sys,time;sys.stdin.buffer.read();time.sleep(30)"], finish_timeout=0.2)
    with pytest.raises(TimeoutError):
        with session:
            session.write(b"small frame")
            session.finish()
    assert session.proc.poll() is not None
    assert not session.stderr.thread.is_alive()


def test_subprocess_failure_retains_encoder_diagnostic():
    session = FFmpegPipe([sys.executable, "-c", "import sys;sys.stderr.write('codec failed');sys.exit(1)"])
    with pytest.raises(Exception) as info:
        with session:
            session.write(b"x" * 4000000)
            session.finish()
    assert "codec failed" in error_text(info.value)
    assert session.proc.poll() is not None


class FakeSidecar(AIWorkerSidecar):
    def __init__(self, code):
        super().__init__()
        self.code = code
    def start(self):
        self._proc = start_owned_process([sys.executable, "-u", "-c", self.code],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._reader, self._writer = LineReader(self._proc.stdout), PipeWriter(self._proc)
        self._stderr = PipeTail(self._proc.stderr)


@pytest.mark.parametrize("cancelled", [False, True])
def test_rpc_stall_can_timeout_or_cancel_and_shutdown(cancelled):
    sidecar = FakeSidecar("import sys,time;sys.stdin.buffer.readline();sys.stderr.buffer.write(b'x'*200000);time.sleep(30)")
    event = threading.Event()
    timer = threading.Timer(0.2, event.set)
    if cancelled:
        timer.start()
    try:
        with pytest.raises(TaskCancelledError if cancelled else TimeoutError):
            sidecar.call("ping", timeout=0.3 if not cancelled else 10, cancel_cb=event.is_set)
        proc = sidecar._proc
    finally:
        timer.cancel()
        sidecar.shutdown()
    assert proc.poll() is not None
    assert sidecar._proc is None


def test_rpc_progress_and_log_events_reach_caller():
    code = (
        "import sys,json; r=json.loads(sys.stdin.buffer.readline()); i=r['id']; "
        "print(json.dumps({'id':i,'event':'progress','pct':42,'stage':'testing'}),flush=True); "
        "print(json.dumps({'id':i,'event':'log','message':'hello'}),flush=True); "
        "print(json.dumps({'id':i,'result':{'ok':True}}),flush=True)"
    )
    sidecar, events, logs = FakeSidecar(code), [], []
    try:
        result = sidecar.call("ping", timeout=5, progress_cb=lambda p, s: events.append((p, s)), log_cb=logs.append)
    finally:
        sidecar.shutdown()
    assert result == {"ok": True}
    assert events == [(42, "testing")]
    assert logs == ["hello"]


def test_checkpoint_failure_is_reported_without_stopping_processing():
    store = SimpleNamespace(save=MagicMock(side_effect=OSError("disk full")))
    worker = BatchWorker(jobs(), "sync", lambda j, p, c: project(), store=store)
    worker.run()
    assert worker.summary["completed"] == 3
    assert worker.summary["checkpoint_error"] == "disk full"


def test_window_close_defers_destruction_until_worker_finishes(monkeypatch):
    from app.ui import main_window
    worker = MagicMock()
    worker.isRunning.return_value = True
    event, timer = MagicMock(), MagicMock()
    monkeypatch.setattr(main_window, "QTimer", SimpleNamespace(singleShot=timer))
    status = MagicMock()
    fake = SimpleNamespace(_close_pending=False, _prompt_save_before_close=lambda: True,
                           _mw_stop_audition=MagicMock(),
                           _background_workers={worker}, _active_media_workers=set(), _active_ai_worker=None,
                           ui_lang="zh", statusBar=lambda: status, close=MagicMock())
    KaraokeStudioWindow.closeEvent(fake, event)
    assert fake._close_pending
    fake._mw_stop_audition.assert_called_once()
    event.ignore.assert_called_once()
    worker.cancel.assert_called_once()
    assert fake._background_workers == {worker}
    timer.assert_called_once_with(150, fake.close)


def _pid_running(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes as wt
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes, kernel.OpenProcess.restype = [wt.DWORD, wt.BOOL, wt.DWORD], wt.HANDLE
        kernel.GetExitCodeProcess.argtypes, kernel.GetExitCodeProcess.restype = [wt.HANDLE, ctypes.POINTER(wt.DWORD)], wt.BOOL
        kernel.CloseHandle.argtypes, kernel.CloseHandle.restype = [wt.HANDLE], wt.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = wt.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value == 259)
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.mark.parametrize("parent_exits", [False, True])
def test_owned_process_tree_cleanup_including_exited_parent(tmp_path, parent_exits):
    pid_file = tmp_path / "child.pid"
    code = (
        "import subprocess,sys,time,os,pathlib; "
        "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        + ("os._exit(0)" if parent_exits else "time.sleep(30)")
    )
    proc = start_owned_process([sys.executable, "-c", code, str(pid_file)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    child_pid = None
    try:
        deadline = time.monotonic() + 5
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pid_file.exists()
        child_pid = int(pid_file.read_text())
        if parent_exits:
            proc.wait(timeout=5)
            if os.name == "nt" and getattr(proc, "_lyricpulse_job", None) is None:
                pytest.skip("Windows environment prevents assigning a nested Job Object")
        stop_owned_process(proc)
        deadline = time.monotonic() + 3
        while _pid_running(child_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _pid_running(child_pid)
    finally:
        stop_owned_process(proc)
        if child_pid is not None and _pid_running(child_pid):
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(child_pid), "/F"], capture_output=True, timeout=5)
            else:
                import signal
                os.kill(child_pid, signal.SIGKILL)


def test_cancelled_media_extraction_cleans_partial_wav(tmp_path, monkeypatch):
    from ai_worker import media_io
    source, cache = tmp_path / "source.mp4", tmp_path / "cache"
    source.write_bytes(b"input placeholder")
    event = threading.Event()
    def fake_convert(command, cancel_cb=None, **kwargs):
        Path(command[-1]).write_bytes(b"partial wav")
        return run_cancellable([sys.executable, "-c", "import time;time.sleep(30)"], cancel_cb=cancel_cb)
    monkeypatch.setattr(media_io, "_resolve_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(media_io, "run_cancellable", fake_convert)
    timer = threading.Timer(0.2, event.set)
    timer.start()
    try:
        with pytest.raises(TaskCancelledError):
            media_io.ensure_processable_wav(source, cache, cancel_cb=event.is_set)
    finally:
        timer.cancel()
    assert source.read_bytes() == b"input placeholder"
    assert not list(cache.iterdir())


def test_worker_only_entry_does_not_create_gui(monkeypatch):
    from app import main
    from ai_worker import worker_server
    gui = MagicMock(side_effect=AssertionError("GUI must not be created"))
    configure, dispatch = MagicMock(), MagicMock(return_value=0)
    from PySide6 import QtWidgets
    monkeypatch.setattr(QtWidgets, "QApplication", gui)
    monkeypatch.setattr(main.sys, "argv", ["LyricPulse", "--ai-worker-stdio"])
    monkeypatch.setattr(worker_server, "configure_worker_stdio", configure)
    monkeypatch.setattr(worker_server, "worker_main", dispatch)
    assert main.main() == 0
    gui.assert_not_called()
    configure.assert_called_once()
    dispatch.assert_called_once_with(["--stdio"])


def test_frozen_sidecar_uses_worker_entry_flag(monkeypatch):
    from ai_worker import worker_server
    captured = []
    def capture(command, **kwargs):
        captured.append(command)
        raise RuntimeError("captured before launch")
    monkeypatch.setattr(worker_server.sys, "frozen", True, raising=False)
    monkeypatch.setattr(worker_server, "start_owned_process", capture)
    with pytest.raises(RuntimeError, match="captured before launch"):
        AIWorkerSidecar().start()
    assert captured == [[sys.executable, "--ai-worker-stdio"]]


def test_rpc_handler_forwards_progress_and_logs(tmp_path, monkeypatch):
    from ai_worker import worker_server, pipeline
    progress, logs = [], []
    def process(**kwargs):
        kwargs["progress_cb"](42, "testing")
        kwargs["log_cb"]("hello")
        return project()
    monkeypatch.setattr(pipeline, "KaraokeAIPipeline", lambda **kwargs: SimpleNamespace(process_song=process))
    result = worker_server._handle_rpc_request("process_song", {
        "audio_path": "test.wav", "cache_dir": str(tmp_path),
        "progress_cb": lambda p, s: progress.append((p, s)), "log_cb": logs.append,
    })
    assert result["duration_ms"] == 200
    assert progress == [(42, "testing")] and logs == ["hello"]


def test_missing_python_stdio_is_restored_in_worker_process():
    code = (
        "import sys,json; from ai_worker.worker_server import configure_worker_stdio; "
        "sys.stdin=None;sys.stdout=None;sys.stderr=None;configure_worker_stdio(); "
        "req=json.loads(sys.stdin.readline());sys.stdout.write(json.dumps(req));sys.stdout.flush()"
    )
    result = subprocess.run([sys.executable, "-B", "-c", code], input='{"ok": true}\n',
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"ok": True}


def test_pipeline_cancel_before_sidecar_start_uses_public_exception(tmp_path, monkeypatch):
    from ai_worker.pipeline import KaraokeAIPipeline, PipelineCancelledError
    from ai_worker import worker_server
    start = MagicMock(side_effect=AssertionError("Cancelled task must not start a process"))
    monkeypatch.setattr(worker_server.AIWorkerSidecar, "start", start)
    pipeline = KaraokeAIPipeline(models_dir=tmp_path / "models")
    with pytest.raises(PipelineCancelledError):
        pipeline.process_song(tmp_path / "input.wav", "测试", tmp_path / "cache",
                              use_sidecar=True, cancel_cb=lambda: True)
    start.assert_not_called()


def test_pipeline_media_cancel_uses_public_exception(tmp_path, monkeypatch):
    from ai_worker import pipeline as pipeline_module
    from ai_worker.pipeline import PipelineCancelledError
    cancelled = threading.Event()
    def fake_prepare(path, cache, cancel_cb=None):
        cancelled.set()
        check_cancel(cancel_cb)
    monkeypatch.setattr(pipeline_module, "ensure_processable_wav", fake_prepare)
    runner = pipeline_module.KaraokeAIPipeline(models_dir=tmp_path / "models")
    with pytest.raises(PipelineCancelledError):
        runner.process_song(tmp_path / "input.wav", "测试", tmp_path / "cache", cancel_cb=cancelled.is_set)


def test_real_pipeline_sidecar_propagates_intermediate_progress(tmp_path):
    import numpy as np
    import soundfile as sf
    from ai_worker.pipeline import KaraokeAIPipeline
    wav = tmp_path / "input.wav"
    sf.write(wav, 0.2 * np.sin(2 * np.pi * 220 * np.arange(22050) / 44100), 44100)
    events = []
    runner = KaraokeAIPipeline(models_dir=tmp_path / "models")
    output = runner.process_song(wav, "测试", tmp_path / "cache", use_sidecar=True,
                                 enable_vocal_separation=False, enable_tail_extension=False,
                                 progress_cb=lambda p, s: events.append((p, s)))
    assert any(0 < p < 100 for p, _ in events)
    assert any(p == 100 for p, _ in events)
    assert "".join(t["text"] for t in output["lines"][0]["tokens"]) == "测试"
    assert output["source_media_path"] == str(wav)


def bare_renderer():
    pipeline = preview.VideoRenderPipeline.__new__(preview.VideoRenderPipeline)
    pipeline.last_export_stats = {}
    pipeline.renderer = SimpleNamespace(clear_cache=MagicMock())
    return pipeline


def test_atomic_video_failure_preserves_existing_output_and_removes_partial(tmp_path):
    pipeline = bare_renderer()
    target = tmp_path / "movie.mov"
    target.write_bytes(b"existing complete movie")
    def fail(p, mode, *args, **kwargs):
        Path(mode["output_path"]).write_bytes(b"incomplete")
        raise RuntimeError("render failed")
    pipeline._export_video_unpublished = fail
    with pytest.raises(RuntimeError):
        pipeline.export_video(project(), {"output_path": str(target), "mode": "transparent_pro_res_mov"})
    assert target.read_bytes() == b"existing complete movie"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["movie.mov"]


def test_atomic_video_success_publishes_complete_file_and_uses_saved_line_styles(tmp_path):
    pipeline = bare_renderer()
    target = tmp_path / "movie.mov"
    p = project()
    p["line_style_overrides"] = {"L001": {"font_size": 80}}
    captured = []
    def complete(payload, mode, *args, **kwargs):
        captured.append(args[-1])
        Path(mode["output_path"]).write_bytes(b"complete")
    pipeline._export_video_unpublished = complete
    assert pipeline.export_video(p, {"output_path": str(target)}) == str(target)
    assert target.read_bytes() == b"complete"
    assert captured == [p["line_style_overrides"]]


def test_png_cancel_keeps_empty_destination_and_cleans_staging(tmp_path):
    pipeline = bare_renderer()
    target = tmp_path / "frames"
    target.mkdir()
    def fail(p, mode, *args, **kwargs):
        (Path(mode["output_dir"]) / "frame_000001.png").write_bytes(b"partial")
        raise TaskCancelledError("cancelled")
    pipeline._export_video_unpublished = fail
    with pytest.raises(TaskCancelledError):
        pipeline.export_video(project(), {"output_path": str(target), "mode": "png_sequence"})
    assert target.is_dir() and not list(target.iterdir())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["frames"]


def test_png_refuses_nonempty_directory_without_touching_files(tmp_path):
    pipeline = bare_renderer()
    target = tmp_path / "frames"
    target.mkdir()
    (target / "keep.txt").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        pipeline.export_video(project(), {"output_path": str(target), "mode": "png_sequence"})
    assert (target / "keep.txt").read_bytes() == b"keep"


# Note: Main-window right-panel batch UI workflow tests were retired when the
# right-panel batch UI was removed; core BatchQueueStore/BatchWorker/BatchExportProcessor
# tests above and below remain active.


def test_actual_qthread_allows_core_event_loop_heartbeat():
    # Isolate QCoreApplication so a later GUI suite can still create QApplication.
    code = "\n".join([
        "import json,time",
        "from PySide6.QtCore import QCoreApplication,QTimer",
        "from app.background_jobs import BatchWorker",
        "app=QCoreApplication([])",
        "ticks=[]; timer=QTimer(); timer.setInterval(10)",
        "timer.timeout.connect(lambda:ticks.append(True))",
        "worker=BatchWorker([{'audio_path':'test.wav','project':None}], 'sync', lambda j,p,c:time.sleep(.2) or {'title':'test'})",
        "timer.start(); worker.start(); deadline=time.monotonic()+5",
        "while worker.isRunning() and time.monotonic()<deadline:",
        "    app.processEvents(); time.sleep(.005)",
        "timer.stop(); assert worker.wait(2000)",
        "print(json.dumps({'ticks':len(ticks),'completed':worker.summary['completed']}))",
    ])
    result = subprocess.run([sys.executable, "-B", "-c", code], text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["ticks"] >= 4 and data["completed"] == 1


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_real_blank_rgba_video_export_without_gui(tmp_path):
    pipeline = bare_renderer()
    pipeline.hw = SimpleNamespace(ffmpeg_path=shutil.which("ffmpeg"), target_platform="windows_cpu",
                                  has_nvenc=False, has_videotoolbox=False)
    pipeline.renderer.compute_subtitle_band = lambda p, w, h: (0, h)
    pipeline.renderer.frame_signature = lambda *a, **kw: "constant"
    pipeline.renderer.render_to_painter = lambda painter, p, t, w, h, **kw: painter.fillRect(0, 0, w, h, QColor(255, 0, 0, 128))
    target = tmp_path / "overlay.mov"
    result = pipeline.export_video(project(), {"mode": "transparent_pro_res_mov", "output_path": str(target)},
                                   width=64, height=36, fps=10, duration_ms_override=200)
    assert result == str(target) and target.stat().st_size > 100
    info = run_cancellable([shutil.which("ffprobe"), "-v", "error", "-select_streams", "v:0",
                           "-show_entries", "stream=width,height,pix_fmt", "-of", "json", str(target)], timeout=10)
    stream = json.loads(info.stdout)["streams"][0]
    assert (stream["width"], stream["height"]) == (64, 36)
    assert "yuva" in stream["pix_fmt"]
