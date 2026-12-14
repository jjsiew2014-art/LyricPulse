from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QMessageBox

import app.ui.main_window as mw_mod
from app.ui.progress_dialog import (
    StudioProgressDialog,
    format_duration_human,
    format_elapsed_mmss,
    set_prevent_system_sleep,
)
from app.ui.theme import StudioMessageBox


def test_studio_progress_dialog_eta_elapsed_and_cancel_confirmation(monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    dlg = StudioProgressDialog(ui_lang="zh")
    try:
        assert dlg.windowModality() == Qt.WindowModality.WindowModal
        assert format_elapsed_mmss(65) == "01:05"
        assert "1 分 23 秒" in format_duration_human(83, "zh")
        assert "1 minute, 23 seconds" in format_duration_human(83, "en")

        cancelled_calls: list[bool] = []
        dlg.start_task("正在渲染输出 · demo.mp4", initial_pct=0, on_cancel=lambda: cancelled_calls.append(True))
        # Immediately after start_task() returns (even before external processEvents), dark surface & controls must be rendered (never white)
        assert dlg.isVisible()
        assert dlg.palette().color(dlg.backgroundRole()).name().lower() == "#18181b"
        px = dlg.grab().toImage().pixelColor(10, 10)
        assert px.red() < 60 and px.green() < 60 and px.blue() < 60
        assert "估算" in dlg.lbl_eta.text()
        assert "已用时间：00:00" in dlg.lbl_elapsed.text()
        # No frame-count text anywhere in labels
        assert "帧" not in dlg.lbl_eta.text() and "帧" not in dlg.lbl_elapsed.text()

        # Simulate steady progress over 5s -> EMA ETA converges smoothly
        base = dlg._start_ts
        dlg.update_progress(25, fraction=0.25, now_ts=base + 5.0)
        assert dlg.progress_bar.value() == 25
        assert dlg.lbl_pct.text() == "25%"
        assert "预计剩余时间：" in dlg.lbl_eta.text()
        assert "15 秒" in dlg.lbl_eta.text()

        # Under 10s elapsed -> cancel triggers immediately without confirmation prompt
        dlg.btn_cancel.click()
        assert len(cancelled_calls) == 1
        assert dlg._cancelling is True
        assert not dlg.btn_cancel.isEnabled()
        assert "正在取消" in dlg.lbl_eta.text()

        # Reset and test >10s & >10% confirmation prompt
        cancelled_calls.clear()
        dlg.start_task("正在渲染输出 · long.mp4", initial_pct=20, on_cancel=lambda: cancelled_calls.append(True))
        dlg.confirm_cancel_enabled = True
        dlg._start_ts = time.monotonic() - 12.0
        dlg._pct = 25

        # First decline -> stays active, no cancel callback
        prompts: list[str] = []
        monkeypatch.setattr(
            StudioMessageBox,
            "question",
            lambda *args, **kwargs: prompts.append(args[2]) or QMessageBox.StandardButton.No,
        )
        dlg._request_cancel()
        assert len(prompts) == 1
        assert len(cancelled_calls) == 0
        assert not dlg._cancelling

        # Esc also routes through cancel confirmation; accepting cancels
        monkeypatch.setattr(
            StudioMessageBox,
            "question",
            lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
        )
        esc_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        dlg.keyPressEvent(esc_ev)
        assert len(cancelled_calls) == 1
        assert dlg._cancelling is True

        dlg.finish_and_close()
        app.processEvents()
        assert not dlg.isVisible()
    finally:
        set_prevent_system_sleep(False)
        dlg.finish_and_close()
        dlg.close()


def test_mainwindow_modal_progress_for_ai_and_video_export_blocks_shortcuts(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.resize(1280, 820)
        win.show()
        app.processEvents()

        # 1. AI busy task (ASR / Forced Alignment) opens modal dialog & blocks global shortcuts
        win._begin_busy_task("预处理音轨", 15, modal_title="正在进行全曲强制对齐 · 测试歌曲")
        app.processEvents()
        dlg = win._modal_progress_dialog
        assert dlg is not None and dlg.isVisible()
        assert dlg.windowModality() == Qt.WindowModality.WindowModal
        assert "全曲强制对齐" in dlg.windowTitle()

        # Space shortcut must be blocked while modal progress dialog is open
        space_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        assert win._handle_shortcut_key_event(space_ev) is False
        assert win._is_playing is False

        win._update_busy_task("正在对齐", 65)
        assert dlg.progress_bar.value() == 65
        assert dlg.lbl_pct.text() == "65%"

        win._end_busy_task()
        app.processEvents()
        assert not dlg.isVisible()

        # 2. Video export opens modal progress dialog, updates ETA/pct, and closes cleanly on completion
        class _FakeExporter:
            def __init__(self) -> None:
                self.last_export_stats = {}

            def export_video(self, project, mode, progress_callback=None, cancel_check=None, **_kwargs):
                if progress_callback:
                    progress_callback(1, 4)
                    progress_callback(3, 4)
                    progress_callback(4, 4)
                return str(mode["output_path"])

        win._video_exporter_factory = _FakeExporter
        out_mp4 = tmp_path / "demo_out.mp4"
        mode = {
            "mode": "composite_video",
            "output_path": str(out_mp4),
            "background_path": None,
            "is_background_image": False,
            "original_audio_path": "",
            "instrumental_audio_path": None,
            "container": "mp4",
            "video_codec": "h264",
        }
        monkeypatch.setattr(mw_mod.QMessageBox, "information", lambda *a, **kw: QMessageBox.StandardButton.Ok)
        worker = win._start_video_export(mode)
        assert worker is not None
        assert dlg.isVisible()
        assert "demo_out.mp4" in dlg.windowTitle()

        assert worker.wait(5000)
        app.processEvents()
        assert not dlg.isVisible()
        assert win._export_in_progress is False
    finally:
        win.close()


def test_open_project_file_background_shows_modal_progress_and_offloads_probe(tmp_path: Path, monkeypatch) -> None:
    import json
    import threading
    import numpy as np
    import soundfile as sf
    import karaoke_pybridge

    sr = 44100
    wav_p = tmp_path / "song.wav"
    sf.write(str(wav_p), np.zeros((sr, 2), dtype=np.float32), sr, subtype="PCM_16")
    fake_mov = tmp_path / "mv.mov"
    fake_mov.write_bytes(b"stub")

    proj = json.loads(karaoke_pybridge.default_project_json())
    proj["title"] = "测试工程"
    proj["audio_path"] = str(wav_p)
    proj["background_media_path"] = str(fake_mov)
    proj["source_media_path"] = str(fake_mov)
    kproj_p = tmp_path / "demo.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(kproj_p))
    db.save_project(json.dumps(proj), "init", True)
    del db

    probe_threads: list[int] = []
    main_tid = threading.get_ident()

    def _fake_probe(p, cancel_cb=None):
        probe_threads.append(threading.get_ident())
        return {"width": 1920, "height": 1080, "fps": 60.0, "has_video": True, "has_audio": True}

    monkeypatch.setattr(mw_mod, "probe_media_info", _fake_probe)

    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.resize(1280, 820)
        win.show()
        app.processEvents()

        # 1. Background project open shows modal progress dialog immediately & never blocks main thread with ffprobe
        win.open_project_file(str(kproj_p), background=True)
        assert probe_threads == [] or all(tid != main_tid for tid in probe_threads)
        dlg = win._modal_progress_dialog
        assert dlg is not None and dlg.isVisible()
        assert "正在打开工程" in dlg.windowTitle()
        assert "demo.kproj" in dlg.windowTitle()

        # Wait for background media workers to finish -> modal closes automatically
        for w in list(win._active_media_workers):
            w.wait(5000)
        app.processEvents()
        assert all(tid != main_tid for tid in probe_threads)
        assert not dlg.isVisible()
        assert win._project_open_modal_active is False

        # 2. Project with no media opens instantly without leaving modal progress dialog visible
        no_media_proj = json.loads(karaoke_pybridge.default_project_json())
        no_media_proj["title"] = "无媒体工程"
        kproj_empty = tmp_path / "empty.kproj"
        db2 = karaoke_pybridge.PyProjectDatabase(str(kproj_empty))
        db2.save_project(json.dumps(no_media_proj), "init", True)
        del db2

        win.open_project_file(str(kproj_empty), background=True)
        app.processEvents()
        assert not dlg.isVisible()
    finally:
        win.close()


def test_progress_dialog_never_shows_zero_eta_while_running_or_stalled() -> None:
    app = QApplication.instance() or QApplication([])
    dlg = StudioProgressDialog(ui_lang="zh")
    try:
        dlg.start_task("正在进行全曲强制对齐", initial_pct=0)
        base = dlg._start_ts

        # Simulate a fast initial jump to 80% in 0.1s (previously caused EMA to show "0 秒")
        dlg.update_progress(80, fraction=0.80, now_ts=base + 0.1)
        # Backwards update must be ignored (monotonic progress)
        dlg.update_progress(45, fraction=0.45, now_ts=base + 0.5)
        assert dlg.progress_bar.value() == 80

        # At t=2.5s (still running at 80%), ETA must be >= 1s and NEVER "0 秒"
        dlg._refresh_time_labels(now_ts=base + 2.5)
        assert "0 秒" not in dlg.lbl_eta.text()
        rem_25 = dlg._estimate_remaining_seconds(base + 2.5)
        assert rem_25 is not None and rem_25 >= 1.0

        # After >8s with no new progress ticks (heavy stage), ETA reverts to estimating instead of stale 0s
        dlg._refresh_time_labels(now_ts=base + 10.0)
        assert dlg._estimate_remaining_seconds(base + 10.0) is None
        assert "估算" in dlg.lbl_eta.text()
    finally:
        dlg.finish_and_close()
        dlg.close()
        app.processEvents()


def test_forced_alignment_pipeline_emits_smooth_monotonic_progress_without_80pct_jump(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf
    from ai_worker.pipeline import KaraokeAIPipeline

    wav_path = tmp_path / "song.wav"
    sr = 16000
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    sig = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    sf.write(str(wav_path), sig, sr, subtype="PCM_16")

    lyrics = "星光照亮夜空\n海风吹过窗前\n梦在远方闪烁\n歌声永不停歇"
    events: list[tuple[int, str]] = []

    pipeline = KaraokeAIPipeline(models_dir=tmp_path / "empty_models")
    pipeline.process_song(
        audio_path=wav_path,
        lyrics_text=lyrics,
        cache_dir=tmp_path / "cache",
        enable_vocal_separation=False,
        use_sidecar=False,
        progress_cb=lambda pct, stage: events.append((int(pct), str(stage))),
    )

    pcts = [p for p, _ in events]
    assert pcts == sorted(pcts), f"Progress regressed: {events}"
    assert pcts[0] <= 10
    assert pcts[-1] == 100
    # Must emit intermediate forced_alignment ticks below 48% when vocal separation is skipped
    align_pcts = [p for p, stg in events if stg == "forced_alignment"]
    assert len(align_pcts) >= 5, f"Expected granular alignment ticks, got {events}"
    assert min(align_pcts) <= 15
    assert any(50 <= p <= 95 for p in align_pcts)
