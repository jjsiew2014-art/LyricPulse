from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication

from ai_worker.hardware_probe import detect_hardware
from ai_worker.model_manager import BUILTIN_MODEL_CATALOG, ModelManager
from ai_worker.onnx_runtime_host import (
    ONNXSessionHost,
    build_minimal_neural_weight_bundle,
    probe_inference_runtimes,
    verify_weight_file,
)
from ai_worker.pipeline import KaraokeAIPipeline
from ai_worker.worker_server import AIWorkerSidecar, SharedAudioBuffer
from app.ui.model_manager_dialog import ModelManagerDialog


def _synth_vocal_mix_wav(path: Path, sr: int = 44100, duration_s: float = 3.2) -> Path:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    env = np.zeros_like(t)
    # Two distinct vocal phrases: [0.25s..1.35s] and [1.65s..2.85s]
    for s_t, e_t in ((0.25, 1.35), (1.65, 2.85)):
        idx = (t >= s_t) & (t <= e_t)
        local = np.linspace(0.0, np.pi, int(idx.sum()), dtype=np.float32)
        env[idx] = 0.55 * np.sin(local) + 0.12
    vocal = env * (0.7 * np.sin(2.0 * np.pi * 240.0 * t) + 0.3 * np.sin(2.0 * np.pi * 480.0 * t))
    side_pad = 0.15 * np.sin(2.0 * np.pi * 110.0 * t)
    stereo = np.column_stack([vocal + side_pad, vocal - side_pad]).astype(np.float32)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def test_onnx_runtime_host_and_ctc_viterbi_forced_alignment(tmp_path: Path):
    rt = probe_inference_runtimes()
    assert rt["resolved_providers"]
    assert rt["target_platform"]

    stub = tmp_path / "stub.onnx"
    stub.write_bytes(b"FAKE_ONNX_HEADER_FOR_OFFLINE_IMPORT_TEST")
    stub_report = verify_weight_file(stub)
    assert stub_report.exists is True
    assert stub_report.format == "offline_stub"
    assert stub_report.is_valid_weights is False

    host = ONNXSessionHost(detect_hardware())
    assert host.load(stub, model_type="ctc_aligner") is False
    assert host.is_loaded is False

    weights_path = build_minimal_neural_weight_bundle(tmp_path / "aligner.onnx", model_type="ctc_aligner")
    report = verify_weight_file(weights_path)
    assert report.is_valid_weights is True
    assert report.format == "ks_neural_npz"
    assert len(report.sha256) == 64
    assert "w_enc" in report.input_shapes

    assert host.load(weights_path, model_type="ctc_aligner") is True
    assert host.is_loaded is True
    assert host.backend_name.startswith("ks_neural:")

    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    samples = np.where((t >= 0.2) & (t <= 1.8), 0.5 * np.sin(2.0 * np.pi * 300.0 * t), 0.005).astype(np.float32)

    log_probs = host.run_ctc_emission_posteriors(samples, n_tokens=4, frame_ms=10)
    assert log_probs.shape == (200, 5)
    assert np.all(np.isfinite(log_probs))

    spans = host.ctc_viterbi_forced_align(
        log_probs,
        token_weights=[1.0, 1.0, 1.0, 1.0],
        frame_ms=10,
        win_start_ms=200,
        win_end_ms=1800,
    )
    assert len(spans) == 4
    assert spans[0][0] == 200
    assert spans[-1][1] == 1800
    for idx, (ts, te, prob, onset) in enumerate(spans):
        assert ts < te
        assert 0.4 <= prob <= 1.0
        assert 0.0 <= onset <= 1.0
        if idx > 0:
            assert ts == spans[idx - 1][1]


def test_model_manager_health_verification_and_neural_pipeline_execution(tmp_path: Path):
    mm = ModelManager(models_dir=tmp_path / "models")
    for mid in ("mel-band-roformer-kim-onnx", "mms-fa-300m-onnx", "sensevoice-small-onnx"):
        mm.provision_verified_local_weights(mid)
        health = mm.verify_model_health(mid)
        assert health["installed"] is True
        assert health["is_valid_weights"] is True
        assert health["format"] == "ks_neural_npz"

    all_reports = mm.verify_all_models()
    assert len(all_reports) == len(BUILTIN_MODEL_CATALOG)

    wav = _synth_vocal_mix_wav(tmp_path / "duet_demo.wav")
    pipeline = KaraokeAIPipeline(models_dir=mm.models_dir)

    raw_lyrics = "海风吹过\nShine bright"
    proj = pipeline.process_song(
        audio_path=wav,
        lyrics_text=raw_lyrics,
        cache_dir=tmp_path / "cache_sync",
        title="Test Phase 4",
    )
    assert pipeline.last_backends["separator"].startswith("ks_neural:")
    assert pipeline.last_backends["aligner"].startswith("mms-fa-300m-onnx:ks_neural:")
    assert len(proj["lines"]) == 2
    assert "".join(t["text"] for t in proj["lines"][0]["tokens"]) == "海风吹过"
    assert "".join(t["text"] for t in proj["lines"][1]["tokens"]) == "Shine bright"

    # Blind ASR mode with verified SenseVoice weights loaded
    blind_proj = pipeline.process_song(
        audio_path=wav,
        lyrics_text=None,
        cache_dir=tmp_path / "cache_asr",
        title="Blind ASR",
    )
    assert pipeline.last_backends["asr"].startswith("sensevoice-small-onnx:ks_neural:")
    assert len(blind_proj["lines"]) >= 1
    first_text = "".join(t["text"] for t in blind_proj["lines"][0]["tokens"])
    assert "人声片段" not in first_text
    assert len(first_text) > 0


def test_zero_copy_shared_memory_audio_and_sidecar_ipc_worker(tmp_path: Path):
    sr = 44100
    pcm = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0.0, 0.5, sr // 2, dtype=np.float32))).astype(np.float32)
    stereo = np.column_stack([pcm, 0.8 * pcm]).astype(np.float32)

    buf, desc = SharedAudioBuffer.create_from_array(stereo, sr)
    with buf:
        loaded, loaded_sr = SharedAudioBuffer.read_from_descriptor(desc)
        assert loaded_sr == sr
        assert loaded.shape == stereo.shape
        assert np.allclose(loaded, stereo)

    wav = _synth_vocal_mix_wav(tmp_path / "sidecar_song.wav")
    with AIWorkerSidecar() as sidecar:
        pong = sidecar.ping()
        assert pong["status"] == "ok"
        assert pong["pid"] != os.getpid()

        rt = sidecar.probe_runtime()
        assert "resolved_providers" in rt

        stats = sidecar.analyze_shared_audio(stereo, sr)
        assert stats["pid"] == pong["pid"]
        assert stats["sample_rate"] == sr
        assert stats["num_samples"] == len(stereo)
        assert stats["rms_peak"] > 0.1

        proj = sidecar.call(
            "process_song",
            {
                "models_dir": str(tmp_path / "models_sidecar"),
                "audio_path": str(wav),
                "lyrics_text": "你好世界\nGoodbye rain",
                "cache_dir": str(tmp_path / "cache_sidecar"),
                "title": "Sidecar Song",
            },
        )
        assert len(proj["lines"]) == 2
        assert "".join(t["text"] for t in proj["lines"][0]["tokens"]) == "你好世界"

    assert sidecar.is_running is False

    # End-to-end KaraokeAIPipeline execution with use_sidecar=True
    pipeline = KaraokeAIPipeline(models_dir=tmp_path / "models_sidecar")
    sidecar_proj = pipeline.process_song(
        audio_path=wav,
        lyrics_text="海风吹过\nShine bright",
        cache_dir=tmp_path / "cache_sidecar_e2e",
        title="Sidecar E2E",
        use_sidecar=True,
    )
    assert pipeline.last_backends["execution_mode"] == "sidecar_subprocess"
    assert "".join(t["text"] for t in sidecar_proj["lines"][0]["tokens"]) == "海风吹过"


def test_model_manager_dialog_health_check_ui(tmp_path: Path):
    _app = QApplication.instance() or QApplication([])
    mm = ModelManager(models_dir=tmp_path / "ui_models")
    dlg = ModelManagerDialog(mm)

    provisioned = dlg._provision_all_lightweight_weights(show_popup=False)
    assert provisioned == len(BUILTIN_MODEL_CATALOG)

    reports = dlg._verify_all_models(show_popup=False)
    assert len(reports) == len(BUILTIN_MODEL_CATALOG)
    assert all(r["is_valid_weights"] for r in reports)
    assert dlg.table.rowCount() == len(BUILTIN_MODEL_CATALOG)
    assert "已就绪" in dlg.table.item(0, 4).text()
    assert mm.get_disk_usage_bytes() > 0
    assert dlg.lbl_disk_usage.text()
    assert dlg.btn_change_dir.isVisibleTo(dlg) or not dlg.btn_change_dir.isHidden()
    assert dlg.btn_open_dir.isVisibleTo(dlg) or not dlg.btn_open_dir.isHidden()

    # Repeated language switches & refreshes must not leak duplicate action cell widgets
    from PySide6.QtWidgets import QToolButton, QWidget

    dlg.manager_widget.set_ui_lang("en")
    dlg.manager_widget.set_ui_lang("zh")
    _app.processEvents()
    vp_widgets = [w for w in dlg.table.viewport().children() if isinstance(w, QWidget) and not w.isHidden()]
    assert len(vp_widgets) == dlg.table.rowCount()
    for r in range(dlg.table.rowCount()):
        cell = dlg.table.cellWidget(r, 5)
        assert cell in vp_widgets
        overflows = [b for b in cell.findChildren(QToolButton) if not b.isHidden()]
        assert len(overflows) == 1
        assert len(overflows[0].menu().actions()) == 3

    # Remove single model cleanly and verify UI/disk usage updates
    assert dlg.manager_widget._remove_model(BUILTIN_MODEL_CATALOG[0].model_id, confirm=False) is True
    assert not mm.is_installed(BUILTIN_MODEL_CATALOG[0].model_id)
    dlg.close()


def test_model_manager_paths_resume_cancel_and_sha256(tmp_path: Path, monkeypatch):
    import hashlib
    import http.server
    import threading
    from ai_worker.model_manager import (
        ModelSpec,
        default_models_dir,
        get_os_standard_models_dir,
    )

    # 1. OS-standard paths for macOS & Windows + env override
    mac_std = get_os_standard_models_dir("Darwin")
    assert mac_std.parts[-3:] == ("Application Support", "LyricPulse", "models")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "WinLocalAppData"))
    win_std = get_os_standard_models_dir("Windows")
    assert win_std == (tmp_path / "WinLocalAppData" / "LyricPulse" / "models")

    custom_env = tmp_path / "env_models"
    monkeypatch.setenv("KARAOKE_STUDIO_MODELS_DIR", str(custom_env))
    assert default_models_dir() == custom_env
    monkeypatch.delenv("KARAOKE_STUDIO_MODELS_DIR", raising=False)

    # 2. HTTP Range resume + SHA-256 verification + cancellation cleanup
    payload = b"KS_WEIGHT_PAYLOAD_" * 512
    expected_sha = hashlib.sha256(payload).hexdigest()

    class _RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/unauthorized.bin":
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/aux.json":
                aux_bytes = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(aux_bytes)))
                self.end_headers()
                self.wfile.write(aux_bytes)
                return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start = int(rng.replace("bytes=", "").split("-")[0])
                chunk = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        mm_dir = tmp_path / "models_a"
        mm = ModelManager(models_dir=mm_dir)
        test_spec = ModelSpec(
            model_id="test-resume-model",
            display_name="Test Resume",
            category="asr",
            languages=["en"],
            license="MIT",
            size_mb=1,
            description="Test",
            huggingface_url=f"http://127.0.0.1:{port}/model.bin",
            modelscope_url=f"http://127.0.0.1:{port}/model.bin",
            entry_filename="model.bin",
            sha256=expected_sha,
        )
        mm.catalog[test_spec.model_id] = test_spec

        # Simulate interrupted download leaving first 1024 bytes in `.part`
        part_file = mm.model_path(test_spec.model_id) / "model.bin.part"
        part_file.parent.mkdir(parents=True, exist_ok=True)
        part_file.write_bytes(payload[:1024])

        # Cooperative cancel removes `.part` and raises InterruptedError
        try:
            mm.download_model(test_spec.model_id, cancel_cb=lambda: True)
            assert False, "Expected InterruptedError"
        except InterruptedError:
            assert not part_file.exists()

        # Range resume completes full file & passes SHA-256 check
        part_file.write_bytes(payload[:1024])
        mm.download_model(test_spec.model_id)
        entry = mm.get_entry_file(test_spec.model_id)
        assert entry is not None and entry.read_bytes() == payload

        # Mirror fallback + companion auxiliary_files when primary returns HTTP 401
        fb_spec = ModelSpec(
            model_id="test-fallback-model",
            display_name="Test Fallback",
            category="asr",
            languages=["en"],
            license="MIT",
            size_mb=1,
            description="Test fallback",
            huggingface_url=f"http://127.0.0.1:{port}/unauthorized.bin",
            modelscope_url=f"http://127.0.0.1:{port}/model.bin",
            entry_filename="model.bin",
            sha256=expected_sha,
            auxiliary_files={
                "config.json": (
                    f"http://127.0.0.1:{port}/unauthorized.bin",
                    f"http://127.0.0.1:{port}/aux.json",
                )
            },
        )
        mm.catalog[fb_spec.model_id] = fb_spec
        fb_dir = mm.download_model(fb_spec.model_id, mirror="huggingface")
        assert (fb_dir / "model.bin").read_bytes() == payload
        assert (fb_dir / "config.json").read_bytes() == b'{"ok": true}'

        # Built-in catalog specs use real non-placeholder public HTTPS endpoints & 64-hex SHA-256
        for item in BUILTIN_MODEL_CATALOG:
            assert "KaraokeStudio" not in item.huggingface_url
            assert "KaraokeStudio" not in item.modelscope_url
            assert item.huggingface_url.startswith("https://")
            assert item.modelscope_url.startswith("https://")
            assert item.sha256 and len(item.sha256) == 64

        # SHA-256 mismatch rejects corrupted payload
        bad_spec = ModelSpec(**{**test_spec.__dict__, "model_id": "test-bad-sha", "sha256": "0" * 64})
        mm.catalog[bad_spec.model_id] = bad_spec
        try:
            mm.download_model(bad_spec.model_id)
            assert False, "Expected ValueError for SHA-256 mismatch"
        except ValueError as exc:
            assert "SHA-256 mismatch" in str(exc)

        # Storage directory migration transfers installed catalog models cleanly
        mm.provision_verified_local_weights(BUILTIN_MODEL_CATALOG[0].model_id)
        target_dir = tmp_path / "models_b"
        mm.set_models_dir(target_dir, migrate_existing=True, persist=False)
        assert mm.models_dir == target_dir
        assert mm.is_installed(BUILTIN_MODEL_CATALOG[0].model_id)
    finally:
        server.shutdown()
        server.server_close()


def test_model_manager_ui_queue_and_progress_display(tmp_path: Path, monkeypatch):
    import hashlib
    import http.server
    import threading
    import time
    from PySide6.QtWidgets import QPushButton
    from ai_worker.model_manager import ModelSpec

    _app = QApplication.instance() or QApplication([])
    payload = b"KS_QUEUED_WEIGHTS_" * 512
    sha = hashlib.sha256(payload).hexdigest()
    release_first = threading.Event()
    first_started = threading.Event()

    class _SlowQueueHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/first.bin":
                first_started.set()
                release_first.wait(timeout=5.0)
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowQueueHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        mm = ModelManager(models_dir=tmp_path / "queue_models")
        m0 = BUILTIN_MODEL_CATALOG[0]
        m1 = BUILTIN_MODEL_CATALOG[1]
        monkeypatch.setitem(
            mm.catalog,
            m0.model_id,
            ModelSpec(
                **{
                    **m0.__dict__,
                    "huggingface_url": f"http://127.0.0.1:{port}/first.bin",
                    "modelscope_url": f"http://127.0.0.1:{port}/first.bin",
                    "sha256": sha,
                    "auxiliary_files": {},
                }
            ),
        )
        monkeypatch.setitem(
            mm.catalog,
            m1.model_id,
            ModelSpec(
                **{
                    **m1.__dict__,
                    "huggingface_url": f"http://127.0.0.1:{port}/second.bin",
                    "modelscope_url": f"http://127.0.0.1:{port}/second.bin",
                    "sha256": sha,
                    "auxiliary_files": {},
                }
            ),
        )

        dlg = ModelManagerDialog(mm, ui_lang="zh")
        dlg.manager_widget._show_dl_popups = False

        # Queue two models sequentially while first download is in-flight
        dlg.manager_widget._start_download(m0.model_id)
        assert first_started.wait(timeout=3.0)
        dlg.manager_widget._start_download(m1.model_id)
        _app.processEvents()

        # Progress header & progress bar display active downloading model and queued count
        assert m0.display_name in dlg.lbl_dl_status.text()
        assert "队列等待 1 项" in dlg.lbl_dl_status.text()
        assert m0.display_name in dlg.progress_bar.format()

        # Row 0 button shows "下载中..." (disabled); Row 1 button shows "排队中..." (disabled)
        row0_dl_btn = dlg.table.cellWidget(0, 5).findChildren(QPushButton)[0]
        row1_dl_btn = dlg.table.cellWidget(1, 5).findChildren(QPushButton)[0]
        assert row0_dl_btn.text() == "下载中..." and not row0_dl_btn.isEnabled()
        assert row1_dl_btn.text() == "排队中..." and not row1_dl_btn.isEnabled()

        # Let first download finish; second should start and complete automatically in sequence
        release_first.set()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            _app.processEvents()
            if (
                dlg.manager_widget._active_download_id is None
                and mm.is_installed(m0.model_id)
                and mm.is_installed(m1.model_id)
            ):
                break
            time.sleep(0.03)

        assert mm.is_installed(m0.model_id)
        assert mm.is_installed(m1.model_id)
        assert dlg.manager_widget._active_download_id is None
        assert dlg.manager_widget._download_queue == []
        from PySide6.QtWidgets import QToolButton
        assert not dlg.manager_widget.dl_progress_row.isVisible()
        assert dlg.table.cellWidget(0, 5).findChildren(QToolButton)[0].menu().actions()[0].text() == "重新下载"
        assert dlg.table.cellWidget(1, 5).findChildren(QToolButton)[0].menu().actions()[0].text() == "重新下载"
        dlg.close()
    finally:
        release_first.set()
        server.shutdown()
        server.server_close()


def test_cross_platform_packaging_spec_and_build_scripts():
    project_root = Path(__file__).resolve().parent.parent

    pyproject_text = (project_root / "pyproject.toml").read_text(encoding="utf-8")
    for extra in ("ai-cpu", "ai-cuda", "ai-macos-metal", "packaging"):
        assert extra in pyproject_text

    spec_path = project_root / "packaging" / "karaoke_studio.spec"
    assert spec_path.exists()
    compile(spec_path.read_text(encoding="utf-8"), str(spec_path), "exec")

    mac_script = project_root / "scripts" / "build_macos_arm64.sh"
    assert mac_script.exists()
    if shutil.which("bash"):
        res = subprocess.run(
            ["bash", str(mac_script), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert "Dry-Run / Check Mode" in res.stdout
    else:
        mac_text = mac_script.read_text(encoding="utf-8")
        assert "aarch64-apple-darwin" in mac_text
        assert '"$BASE_PYTHON" -m py_compile "$SPEC_FILE"' in mac_text
        assert "Dry-Run / Check Mode" in mac_text

    win_script = project_root / "scripts" / "build_windows_x64.ps1"
    win_text = win_script.read_text(encoding="utf-8")
    assert "x86_64-pc-windows-msvc" in win_text
    assert "ValidateSet(\"cpu\", \"cuda\")" in win_text
    if sys.platform == "win32" and shutil.which("powershell"):
        win_res = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(win_script), "-DryRun"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert win_res.returncode == 0, win_res.stderr
        assert "Isolated Windows x64" in win_res.stdout


def test_sayatoo_workstation_ui_lyrics_sheet_and_color_swatches(tmp_path: Path):
    from app.ui.main_window import KaraokeStudioWindow

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        assert win.root_splitter.count() == 2
        assert win.upper_splitter.count() == 3
        assert win.inspector_tabs is win.left_tabs
        assert win.left_dock_tabs.count() >= 2

        win.project["duration_ms"] = 8000
        win.project["lines"] = [
            {
                "line_id": "line-1",
                "role": "male",
                "start_ms": 500,
                "end_ms": 2200,
                "translation_text": "First line",
                "tokens": [
                    {
                        "token_id": "tok-1",
                        "text": "夜",
                        "lang": "zh",
                        "start_ms": 500,
                        "end_ms": 1300,
                        "status": "verified",
                        "confidence": 0.98,
                    },
                    {
                        "token_id": "tok-2",
                        "text": "空",
                        "lang": "zh",
                        "start_ms": 1300,
                        "end_ms": 2200,
                        "status": "verified",
                        "confidence": 0.96,
                    },
                ],
            },
            {
                "line_id": "line-2",
                "role": "female",
                "start_ms": 3200,
                "end_ms": 5100,
                "translation_text": "Second line",
                "tokens": [
                    {
                        "token_id": "tok-3",
                        "text": "星",
                        "lang": "zh",
                        "start_ms": 3200,
                        "end_ms": 4100,
                        "status": "needs_review",
                        "confidence": 0.72,
                    },
                    {
                        "token_id": "tok-4",
                        "text": "光",
                        "lang": "zh",
                        "start_ms": 4100,
                        "end_ms": 5100,
                        "status": "low_confidence",
                        "confidence": 0.48,
                    },
                ],
            },
        ]
        win._refresh_views()
        app.processEvents()

        from app.ui.theme import CAPTION_TIME_ROLE
        assert win.lyrics_table.rowCount() == 2
        assert "00:03.20" in str(win.lyrics_table.item(1).data(CAPTION_TIME_ROLE))

        win._on_lyrics_table_row_activated(1)
        assert win.timeline_widget.selected_line_id == "line-2"
        assert win._playhead_ms == 3200
        assert "00:03.20" in win.lbl_timecode.text()

        win._set_color_hex(win.ed_sung, "#10B981")
        assert win.project["style_preset"]["sung_color"].upper() == "#10B981"
        sw = win.color_swatches[win.ed_sung]
        assert sw._color_hex.lower() == "#10b981" or "#10b981" in sw.styleSheet().lower()

        win.resize(1440, 900)
        app.processEvents()
        pixmap = win.grab()
        assert pixmap.width() == 1440
        assert pixmap.height() == 900
    finally:
        win.close()




def test_import_mainstream_videos_and_burn_in_karaoke_export(tmp_path: Path):
    import shutil
    from ai_worker.media_io import ensure_processable_wav, is_video_file, probe_media_info
    from app.ui.karaoke_preview_widget import VideoRenderPipeline
    from app.ui.main_window import KaraokeStudioWindow

    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH for video import & burn-in test"

    wav_src = _synth_vocal_mix_wav(tmp_path / "vocal_src.wav", duration_s=1.8)
    mp4_path = tmp_path / "sample_mv.mp4"
    mkv_path = tmp_path / "sample_mv.mkv"
    silent_mp4 = tmp_path / "silent_clip.mp4"

    for out_vid, bg_col in ((mp4_path, "#1E3A8A"), (mkv_path, "#0F766E")):
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={bg_col}:s=320x180:r=15:d=1.8",
                "-i",
                str(wav_src),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(out_vid),
            ],
            check=True,
        )

    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=15:d=1.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(silent_mp4),
        ],
        check=True,
    )

    assert is_video_file(mp4_path)
    assert is_video_file(mkv_path)
    silent_wav = ensure_processable_wav(silent_mp4, tmp_path / "media_cache")
    assert silent_wav.exists() and silent_wav.stat().st_size > 44

    # 1. Pipeline directly ingests .mp4 video, extracts vocal/mix stems, aligns lyrics, and binds background video
    pipe = KaraokeAIPipeline(models_dir=tmp_path / "models")
    proj = pipe.process_song(
        audio_path=mp4_path,
        lyrics_text="星光闪耀",
        cache_dir=tmp_path / "ai_cache",
        title="Video MV Test",
        artist="Tester",
        enable_vocal_separation=False,
    )
    assert proj["background_media_path"] == str(mp4_path)
    assert Path(proj["audio_path"]).exists()
    assert len(proj["lines"]) == 1

    # 2. UI Window imports .mkv video directly -> waveform + video backdrop preview + mov/webm burn-in containers
    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        win.import_media_file(str(mkv_path))
        app.processEvents()
        assert win.ed_bg_media.text() == str(mkv_path)
        assert win.project["background_media_path"] == str(mkv_path)
        assert len(win.timeline_widget.mix_waveform_buckets) > 0
        bg_qimg = win.preview_widget._get_stage_background_image()
        assert bg_qimg is not None and not bg_qimg.isNull()

        containers = [win.comp_container.itemData(i) for i in range(win.comp_container.count())]
        assert {"mp4", "mkv", "mov", "webm"}.issubset(set(containers))

        mode_dict = win._build_composite_mode_dict(proj, str(tmp_path / "burned_karaoke.mp4"), container="mp4")
    finally:
        win.close()




    # 3. Direct karaoke burn-in export onto the imported video
    exporter = VideoRenderPipeline()
    burned_out = Path(
        exporter.export_video(
            proj,
            mode_dict,
            width=320,
            height=180,
            fps=15,
            duration_ms_override=1000,
        )
    )
    assert burned_out.exists() and burned_out.stat().st_size > 1000
    burned_info = probe_media_info(burned_out)
    assert burned_info["has_video"] is True
    assert burned_info["has_audio"] is True
    assert burned_info["width"] == 320
    assert burned_info["height"] == 180


def test_video_only_align_srt_import_settings_and_i18n(tmp_path: Path):
    """
    Verify:
    1) Default language is English ('en') and SettingsDialog toggles EN <-> ZH cleanly.
    2) Official SRT import strips timestamps/indices and loads timed lines into project.
    3) Importing ONLY a video file (with no separate audio file) supports full AI align & burn-in.
    """
    import shutil
    import subprocess
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import KaraokeStudioWindow
    from app.ui.settings_dialog import SettingsDialog

    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH"
    mp4_path = tmp_path / "video_only_mv.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=320x180:r=15:d=1.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(mp4_path),
        ],
        capture_output=True,
        check=True,
    )

    srt_path = tmp_path / "official.srt"
    srt_path.write_text(
        "1\n"
        "00:00:00,100 --> 00:00:00,600\n"
        "今天我寒夜里\n\n"
        "2\n"
        "00:00:00,650 --> 00:00:01,150\n"
        "看雪飘过\n",
        encoding="utf-8",
    )

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        # 1. Default Simplified Chinese ("zh") workstation UI
        assert win.ui_lang == "zh"
        assert win.preview_widget.ui_lang == "zh"
        assert win.timeline_widget.ui_lang == "zh"
        assert "设定" in win.act_settings.text()
        assert "字幕样式" in win.inspector_tabs.tabText(0)
        assert "渲染导出" in win.inspector_tabs.tabText(1)
        assert win.ed_title.text() == ""
        assert win.preview_widget.has_media is False
        assert win.preview_widget.has_raw_lyrics is False

        # 2. SettingsDialog language switching ("zh" <-> "en") & backing settings sync
        dlg = SettingsDialog(win)
        idx_en = dlg.combo_ui_lang.findData("en")
        assert idx_en >= 0
        dlg.combo_ui_lang.setCurrentIndex(idx_en)
        assert win.ui_lang == "en"
        assert win.preview_widget.ui_lang == "en"
        assert win.timeline_widget.ui_lang == "en"
        assert "Settings" in win.act_settings.text()
        assert "Style" in win.left_tabs.tabText(0)
        dlg.chk_vocal_sep.setChecked(False)
        assert win.chk_vocal_sep.isChecked() is False

        idx_zh = dlg.combo_ui_lang.findData("zh")
        dlg.combo_ui_lang.setCurrentIndex(idx_zh)
        assert win.ui_lang == "zh"
        assert win.preview_widget.ui_lang == "zh"
        assert "设定" in win.act_settings.text()
        dlg.close()

        # 3. Official SRT import populates clean text, timed cues, and onboarding state
        cue_count = win.import_lyrics_file(str(srt_path), show_dialog=False)
        assert cue_count == 2
        plain = win.txt_lyrics.toPlainText()
        assert "-->" not in plain
        assert "今天我寒夜里" in plain
        assert "看雪飘过" in plain
        assert len(win.project["lines"]) == 2
        assert win.project["lines"][0]["start_ms"] == 100
        assert win.preview_widget.has_raw_lyrics is True

        # 4. Video-only AI forced alignment works with NO separate audio file imported
        win.lbl_audio_path.clear()
        win.ed_bg_media.setText(str(mp4_path))
        win._run_ai_align()
        assert len(win.project["lines"]) == 2
        assert win.project["background_media_path"] == str(mp4_path)
        assert Path(win.project["audio_path"]).exists()
        assert win.lbl_audio_path.text() == str(mp4_path)
        assert "媒体已就绪" in win.lbl_media_status.text()
        assert win.media_filename.text() == mp4_path.name
        assert win.preview_widget.has_media is True

        # 5. Timeline semantic zoom & scrollbar synchronization
        zoom_events = []
        win.timeline_widget.zoom_changed.connect(lambda v: zoom_events.append(v))
        win.timeline_widget.set_zoom(45.0)
        assert win.timeline_widget.px_per_sec == 45.0
        assert zoom_events[-1] == 45.0
        assert win.zoom_slider.value() == 45
        win.timeline_widget.set_zoom(120.0)
        assert win.zoom_slider.value() == 120

        mode_dict = win._build_composite_mode_dict(win.project, str(tmp_path / "out_burn.mp4"))
        assert mode_dict["background_path"] == str(mp4_path)
        assert Path(mode_dict["original_audio_path"]).exists()
    finally:
        win.close()




def test_gem_infinite_live_mov_and_lrc_e2e_workflow_and_smooth_preview(tmp_path: Path) -> None:
    import json
    import time
    import pytest
    import karaoke_pybridge  # type: ignore
    from ai_worker.media_io import probe_media_info
    from app.ui.karaoke_preview_widget import VideoRenderPipeline
    from app.ui.main_window import KaraokeStudioWindow

    root = Path(__file__).resolve().parent.parent
    mov_path = root / "G.E.M.鄧紫棋【海闊天空 Infinite】LIVE現場版 (時光音樂會 · 老友記 EP.12).mov"
    lrc_path = root / "G.E.M.鄧紫棋【海闊天空 Infinite】LIVE現場版 (時光音樂會 · 老友記 EP.12).lrc"
    if not mov_path.exists() or not lrc_path.exists():
        pytest.skip("Real G.E.M. MOV/LRC workspace test assets not present")

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        # 1. Import 1080p@25fps MOV directly without separate audio
        t_imp0 = time.perf_counter()
        win.import_media_file(str(mov_path))
        import_s = time.perf_counter() - t_imp0
        assert import_s < 4.0, f"Video/mel import too slow: {import_s:.2f}s"
        assert win.project is not None
        assert win.project["background_media_path"] == str(mov_path)
        assert win.project["style_preset"]["video_width"] == 1920
        assert win.project["style_preset"]["video_height"] == 1080
        assert win.project["style_preset"]["fps"] == 25
        assert win.project["duration_ms"] > 260000
        assert win.timeline_widget.mel_image is not None

        # 2. Import official LRC and check metadata + blank end markers
        cue_count = win.import_lyrics_file(str(lrc_path), show_dialog=False)
        assert cue_count == 32
        lines = win.project["lines"]
        assert len(lines) == 32
        assert lines[0]["start_ms"] == 14890
        assert lines[-1]["end_ms"] == 252920
        assert win.project["title"] == "G.E.M.鄧紫棋【海闊天空 Infinite】LIVE現場版 (時光音樂會 · 老友記 EP.12)"
        assert win.project["artist"] == "GEM鄧紫棋"

        # 3. Profile 30 preview repaints across 14000..22000ms (crossing 2000ms boundaries)
        win.preview_widget.resize(960, 540)
        win.preview_widget.set_playhead_ms(14000)
        win.preview_widget.repaint()  # initial warm-up (poster + first cached glyph layer)

        frame_times_ms = []
        for step in range(30):
            ts_ms = 14000 + step * 270
            win.preview_widget.set_playhead_ms(ts_ms)
            t0 = time.perf_counter()
            win.preview_widget.repaint()
            frame_times_ms.append((time.perf_counter() - t0) * 1000.0)
        max_frame_ms = max(frame_times_ms)
        avg_frame_ms = sum(frame_times_ms) / len(frame_times_ms)
        assert max_frame_ms < 25.0, (
            f"Preview frame spike detected: max={max_frame_ms:.2f}ms, avg={avg_frame_ms:.2f}ms"
        )

        # 4. Verify ASS / SRT / ELRC / .kproj & composite burn-in slice export
        proj_json = json.dumps(win.project)
        ass_out = tmp_path / "gem.ass"
        srt_out = tmp_path / "gem.srt"
        elrc_out = tmp_path / "gem.elrc.lrc"
        kproj_out = tmp_path / "gem.kproj"
        ass_out.write_text(karaoke_pybridge.compile_ass(proj_json), encoding="utf-8")
        srt_out.write_text(karaoke_pybridge.compile_srt(proj_json), encoding="utf-8")
        elrc_out.write_text(karaoke_pybridge.compile_elrc(proj_json), encoding="utf-8")
        ass_txt = ass_out.read_text(encoding="utf-8")
        srt_txt = srt_out.read_text(encoding="utf-8")
        elrc_txt = elrc_out.read_text(encoding="utf-8")
        assert "Dialogue:" in ass_txt and "{\\kf" in ass_txt and "PlayResX: 1920" in ass_txt
        assert "今天我寒夜裡看雪飄過" in srt_txt and "-->" in srt_txt
        assert "<00:14." in elrc_txt and "今" in elrc_txt

        db = karaoke_pybridge.PyProjectDatabase(str(kproj_out))
        db.save_project(proj_json, "gem_e2e_test", True)
        assert kproj_out.exists() and kproj_out.stat().st_size > 1000

        mp4_out = tmp_path / "gem_slice.mp4"
        mode = win._build_composite_mode_dict(win.project, str(mp4_out), container="mp4", codec="h264")
        pipeline = VideoRenderPipeline()
        pipeline.export_video(win.project, mode, duration_ms_override=3500)
        assert mp4_out.exists() and mp4_out.stat().st_size > 50000
        out_info = probe_media_info(mp4_out)
        assert out_info["has_video"] is True and out_info["has_audio"] is True
        assert out_info["width"] == 1920 and out_info["height"] == 1080
    finally:
        win.close()




def test_full_song_zoom_no_top_nav_direct_lyrics_edit_script_toggle_and_async_import(tmp_path: Path) -> None:
    import time
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QPushButton
    from ai_worker.zh_convert import convert_chinese_script
    from app.ui.main_window import KaraokeStudioWindow

    # 1. Contextual Simplified <-> Traditional converter verification
    hant = convert_chinese_script("今天我寒夜里看雪飘过 头发 发现 皇后", "zh-hant")
    assert "看雪飄過" in hant
    assert "頭髮" in hant and "發現" in hant and "皇后" in hant
    hans = convert_chinese_script(hant, "zh-hans")
    assert "看雪飘过" in hans and "头发" in hans and "发现" in hans

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        win.resize(1440, 900)

        # 2. Top step pills ("1. 导入素材" etc.) must be removed
        assert not hasattr(win, "btn_nav_sync")
        assert not hasattr(win, "btn_nav_lyrics")
        top_btn_texts = [b.text() for b in win.findChildren(QPushButton)]
        assert not any("1. 导入素材" in t or "2. 同步校对" in t for t in top_btn_texts)

        # 3. Full-song timeline zoom-out (e.g. 267s song must fit completely in viewport)
        win.timeline_widget.resize(960, 260)
        win.timeline_widget.audio_duration_ms = 267_000
        win.timeline_widget.zoom_to_fit()
        assert win.timeline_widget.px_per_sec < 10.0, (
            f"Expected full 267s song zoom_to_fit < 10 px/s, got {win.timeline_widget.px_per_sec}"
        )
        end_x = win.timeline_widget.ms_to_x(267_000)
        assert end_x <= win.timeline_widget.width() + 5, (
            f"Full song end {end_x:.1f}px exceeded viewport {win.timeline_widget.width()}px"
        )
        assert win.zoom_slider.minimum() <= 1
        assert win.zoom_slider.value() <= 10
        # Trigger paintEvent at full-song zoom-out to verify adaptive ruler ticks don't crash
        pix = win.timeline_widget.grab()
        assert not pix.isNull()

        # 4. Direct lyrics edit under Lyrics tab (quick bar + inline table edit) & S<->T toggle
        win.txt_lyrics.setPlainText("[男]今天我寒夜/里\n看雪飘过头发")
        win.btn_load_lyrics_to_sheet.click()
        assert len(win.project["lines"]) == 2
        orig_l0_start = win.project["lines"][0]["start_ms"]
        orig_l0_end = win.project["lines"][0]["end_ms"]

        # Switch to Traditional under Lyrics tab
        win.btn_convert_hant.click()
        assert "看雪飄過" in win.txt_lyrics.toPlainText()
        assert "頭髮" in win.txt_lyrics.toPlainText()
        assert "".join(t["text"] for t in win.project["lines"][1]["tokens"]) == "看雪飄過頭髮"
        assert win.project["lines"][0]["start_ms"] == orig_l0_start
        assert win.project["lines"][0]["end_ms"] == orig_l0_end
        # Convert back to Simplified
        win.btn_convert_hans.click()
        assert "今天我寒夜/里" in win.txt_lyrics.toPlainText()
        assert "看雪飘过头发" in "".join(t["text"] for t in win.project["lines"][1]["tokens"])

        from app.ui.theme import CAPTION_TEXT_ROLE

        # Programmatic text edit & slash phrase-splitting in Lyrics tab
        win._on_lyrics_table_row_activated(0)
        win.ed_sheet_line_text.setText("今天我/大雪/里")
        win._apply_sheet_line_text_edit()
        assert [t["text"] for t in win.project["lines"][0]["tokens"]] == ["今天我", "大雪", "里"]
        assert win.lyrics_table.item(0).data(CAPTION_TEXT_ROLE) == "今天我大雪里"

        # Inline double-click caption card edit in Lyrics tab
        assert win.lyrics_list.start_inline_edit(1) is True
        win.lyrics_list.inline_edit_input.setText("看雪飞扬")
        win.lyrics_list._commit_inline_edit()
        assert "".join(t["text"] for t in win.project["lines"][1]["tokens"]) == "看雪飞扬"

        # 5. Non-blocking async media import returns immediately without freezing the UI thread
        wav_path = _synth_vocal_mix_wav(tmp_path / "async_test.wav", duration_s=2.4)
        t0 = time.perf_counter()
        win.import_media_file(str(wav_path), background=True)
        elapsed_call = time.perf_counter() - t0
        assert elapsed_call < 0.2, f"background=True blocked GUI thread for {elapsed_call:.3f}s"

        deadline = time.perf_counter() + 8.0
        while time.perf_counter() < deadline:
            app.processEvents()
            if win.project.get("duration_ms", 0) >= 2000 and not win._active_media_workers:
                break
            time.sleep(0.02)
        assert win.project["duration_ms"] >= 2000
        assert len(win.timeline_widget.mix_waveform_buckets) > 0
        assert win.ai_progress_widget.isVisible() is False
    finally:
        win.close()




def test_kproj_reopen_restores_video_audio_and_cross_platform_save_shortcuts(tmp_path: Path) -> None:
    import json
    import shutil
    import sys
    import time
    import karaoke_pybridge  # type: ignore
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeySequence
    from PySide6.QtTest import QTest
    from app.ui.main_window import KaraokeStudioWindow

    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None

    wav_src = _synth_vocal_mix_wav(tmp_path / "kproj_src.wav", duration_s=1.8)
    mp4_path = tmp_path / "mv_reopen.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#1D4ED8:s=320x180:r=15:d=1.8",
            "-i",
            str(wav_src),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(mp4_path),
        ],
        check=True,
    )

    kproj_path = tmp_path / "saved_project.kproj"
    app = QApplication.instance() or QApplication([])

    # 1. Import video + lyrics, save .kproj, and verify Ctrl+S / Cmd+S shortcut quick-save
    win1 = KaraokeStudioWindow()
    win1.show()
    app.processEvents()
    try:
        win1.import_media_file(str(mp4_path), background=False)
        win1.txt_lyrics.setPlainText("[男]保存测试第一句")
        win1.btn_load_lyrics_to_sheet.click()
        assert win1.project is not None

        # Seed DB path as Save-As would
        win1._sync_project_metadata_for_save()
        win1.db = karaoke_pybridge.PyProjectDatabase(str(kproj_path))
        win1.db.save_project(json.dumps(win1.project), "save_as", True)
        win1.project_db_path = str(kproj_path)
        win1._is_dirty = False
        cached_wav = Path(win1.project["audio_path"])

        # Verify standard QAction shortcut bindings for Windows (Ctrl+S) and macOS (Cmd+S / Meta+S)
        assert win1.act_save in win1.actions()
        assert QKeySequence(QKeySequence.StandardKey.Save) in win1.act_save.shortcuts()
        if sys.platform == "darwin":
            assert QKeySequence("Meta+S") in win1.act_save.shortcuts()
        assert win1.act_save_as in win1.actions()

        # Modify title while focus is INSIDE QLineEdit and QPlainTextEdit, then press Save shortcut
        win1.ed_title.setFocus()
        win1.ed_title.setText("快捷键保存测试")
        win1._is_dirty = True
        app.processEvents()
        QTest.keyClick(win1.ed_title, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
        app.processEvents()
        assert win1._is_dirty is False
        reloaded = json.loads(karaoke_pybridge.PyProjectDatabase(str(kproj_path)).load_project())
        assert reloaded["title"] == "快捷键保存测试"

        win1.ed_artist.setText("双平台歌手")
        win1._is_dirty = True
        win1.txt_lyrics.setFocus()
        app.processEvents()
        QTest.keyClick(win1.txt_lyrics, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
        app.processEvents()
        assert win1._is_dirty is False
        reloaded2 = json.loads(karaoke_pybridge.PyProjectDatabase(str(kproj_path)).load_project())
        assert reloaded2["artist"] == "双平台歌手"

        # Shift+Ctrl/Cmd+S triggers Save As handler without conflict
        save_as_calls = []
        orig_save_as = win1._save_project_dialog
        win1._save_project_dialog = lambda: save_as_calls.append(True)  # type: ignore
        try:
            win1.timeline_widget.setFocus()
            QTest.keyClick(
                win1.timeline_widget,
                Qt.Key.Key_S,
                Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
            )
            app.processEvents()
            assert len(save_as_calls) == 1
        finally:
            win1._save_project_dialog = orig_save_as  # type: ignore
    finally:
        win1.close()

    # Simulate temp WAV cache cleanup between sessions so reopening must recover from original video
    if cached_wav.exists() and cached_wav != mp4_path:
        cached_wav.unlink()

    # 2. Reopen .kproj in fresh window -> must restore video, audio, waveform, mel, player, and lyrics!
    win2 = KaraokeStudioWindow()
    try:
        win2.open_project_file(str(kproj_path), background=False)
        assert win2._is_dirty is False
        assert win2.ed_title.text() == "快捷键保存测试"
        assert win2.ed_artist.text() == "双平台歌手"
        assert win2._audio_path == str(mp4_path)
        assert win2._bg_media_path == str(mp4_path)
        assert win2.lbl_audio_path.text() == str(mp4_path)
        assert win2.ed_bg_media.text() == str(mp4_path)
        assert Path(win2._playback_source_path or "").exists()
        assert win2._active_playback_path == str(mp4_path)
        assert len(win2.timeline_widget.mix_waveform_buckets) > 0
        assert win2.timeline_widget.mel_image is not None
        assert win2.project["duration_ms"] >= 1500
        assert win2.preview_widget.has_media is True
        assert "[男]保存测试第一句" in win2.txt_lyrics.toPlainText()

        # 3. Also test background=True interactive reopen path
        win2.open_project_file(str(kproj_path), background=True)
        deadline = time.perf_counter() + 8.0
        while time.perf_counter() < deadline:
            app.processEvents()
            if len(win2.timeline_widget.mix_waveform_buckets) > 0 and not win2._active_media_workers:
                break
            time.sleep(0.02)
        assert len(win2.timeline_widget.mix_waveform_buckets) > 0
        assert win2._is_dirty is False
    finally:
        win2.close()


def test_coalesced_seek_and_ffmpeg_mmco_log_suppression(tmp_path):
    """Rapid scrub seeks coalesce to protect H.264 DPB and Qt FFmpeg stays at AV_LOG_FATAL."""
    import ctypes
    import subprocess
    import sys

    from PySide6.QtWidgets import QApplication

    import app.ui.main_window as mw
    from app.ui.main_window import KaraokeStudioWindow, _configure_qt_ffmpeg_logging

    app = QApplication.instance() or QApplication([])

    wav_path = tmp_path / "tone.wav"
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    sf.write(str(wav_path), 0.1 * np.sin(2.0 * np.pi * 440.0 * t), sr)

    win = KaraokeStudioWindow()
    try:
        win.import_media_file(str(wav_path), background=False)
        app.processEvents()

        # Verify rapid _seek_ms calls (<120ms apart) coalesce into a bounded number of setPosition calls
        # and flush accurately to the final playhead on drag finish.
        assert win._media_player is not None
        recorded_seeks = []
        orig_set_pos = win._media_player.setPosition

        def _spy_set_pos(ms: int) -> None:
            recorded_seeks.append(int(ms))
            orig_set_pos(ms)

        win._media_player.setPosition = _spy_set_pos  # type: ignore[method-assign]
        try:
            win._last_seek_audio_ts = 0.0
            win.timeline_widget._drag_mode = "scrub"
            for target_ms in range(100, 1100, 50):
                win._seek_ms(target_ms)
            assert len(recorded_seeks) == 1
            assert recorded_seeks[0] == 100
            assert win._pending_coalesced_seek is True

            win.timeline_widget._drag_mode = None
            win._on_timeline_drag_finished("scrub")
            assert recorded_seeks[-1] == 1050
            assert win._pending_coalesced_seek is False
        finally:
            win._media_player.setPosition = orig_set_pos  # type: ignore[method-assign]

        # Verify Qt's bundled libavutil log level stays at AV_LOG_FATAL (8)
        _configure_qt_ffmpeg_logging()
        for lib in mw._QT_AVUTIL_LIBS:
            lib.av_log_get_level.restype = ctypes.c_int
            assert lib.av_log_get_level() == 8

        # If the real Open-GOP .mov asset exists in workspace root, assert zero mmco stderr errors on 64s seek
        gem_movs = [p for p in Path.cwd().glob("*.mov") if not p.name.startswith("._")]
        if gem_movs:
            script = (
                "import time\n"
                "from pathlib import Path\n"
                "from PySide6.QtWidgets import QApplication\n"
                "from app.ui.main_window import KaraokeStudioWindow\n"
                f"mov = {str(gem_movs[0].resolve())!r}\n"
                "app = QApplication([])\n"
                "win = KaraokeStudioWindow()\n"
                "win.import_media_file(mov, background=False)\n"
                "app.processEvents()\n"
                "for ms in (57000, 64000, 71000):\n"
                "    win._last_seek_audio_ts = 0.0\n"
                "    win._seek_ms(ms)\n"
                "    t0 = time.monotonic()\n"
                "    while time.monotonic() - t0 < 0.12:\n"
                "        app.processEvents()\n"
                "        time.sleep(0.01)\n"
                "win.close()\n"
                "app.processEvents()\n"
            )
            env = dict(**os.environ)
            env.setdefault("QT_QPA_PLATFORM", "windows" if sys.platform == "win32" else "offscreen")
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(Path.cwd()),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert proc.returncode == 0, proc.stderr
            combined = f"{proc.stdout}\n{proc.stderr}"
            assert "mmco: unref short failure" not in combined
    finally:
        win.close()




def test_searchable_font_combo_box_dropdown_and_type_filter():
    """Verify font selector drops down all system fonts on click, auto-selects, and filters via typing."""
    from PySide6.QtCore import Qt, QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from app.ui.main_window import KaraokeStudioWindow, SearchableFontComboBox

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        win.show()
        app.processEvents()

        from PySide6.QtGui import QFontDatabase

        # 1. Verify component setup
        assert isinstance(win.font_combo, SearchableFontComboBox)
        assert win.ed_font is win.font_combo
        avail_families = QFontDatabase.families()
        is_offscreen = app.platformName().lower() == "offscreen"
        min_expected = 1 if is_offscreen else min(30, len(avail_families))
        assert win.font_combo.count() >= min_expected, (
            f"Expected >= {min_expected} system fonts ({app.platformName()}), got {win.font_combo.count()}"
        )

        le = win.font_combo.lineEdit()
        assert le is not None
        c = win.font_combo.completer()
        assert c is not None

        # 2. Simulate mouse click on lineEdit: triggers full dropdown of all system fonts and selects all text
        QTest.mouseClick(le, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        app.processEvents()
        assert c.popup().isVisible() is True
        assert c.completionCount() == win.font_combo.count()

        # 3. Simulate typing search into font selector (Arial on desktop, or first available family in offscreen)
        combo_items = [win.font_combo.itemText(i) for i in range(win.font_combo.count())]
        target_query = "Arial" if any("Arial" in f for f in combo_items) else combo_items[0]
        le.clear()
        QTest.keyClicks(le, target_query)
        app.processEvents()
        assert c.popup().isVisible() is True
        assert c.completionCount() > 0

        # Press Return to commit the searched font
        QTest.keyClick(le, Qt.Key.Key_Return)
        app.processEvents()
        applied_font = win.project["style_preset"]["font_family"]
        assert target_query in applied_font
        assert win.font_combo.text() == applied_font

        # 4. Preset switching updates font selector seamlessly
        win.preset_combo.setCurrentIndex(1)
        app.processEvents()
        preset_font = win.project["style_preset"]["font_family"]
        assert win.font_combo.text() == preset_font
    finally:
        win.close()




def test_preview_stage_maximize_shortcut_and_restore():
    """Verify Premiere-style preview stage maximization via ` / ~ / · shortcut and button toggle."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from app.ui.main_window import KaraokeStudioWindow

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        win.show()
        app.processEvents()

        # 1. Verify initial layout
        assert not win._is_stage_maximized
        assert win.left_dock_tabs.isVisible()
        assert win.inspector_tabs.isVisible()
        assert win.tl_panel.isVisible()
        assert win.stage_panel.isVisible()
        initial_stage_size = win.stage_panel.size()

        # 2. Press QuoteLeft key (` / ~ / ·)
        fw = QApplication.focusWidget() or win
        QTest.keyClick(fw, Qt.Key.Key_QuoteLeft)
        app.processEvents()

        assert win._is_stage_maximized is True
        assert not win.left_dock_tabs.isVisible()
        assert not win.inspector_tabs.isVisible()
        assert not win.tl_panel.isVisible()
        assert win.stage_panel.isVisible()
        assert win.stage_panel.width() > initial_stage_size.width()
        assert win.stage_panel.height() > initial_stage_size.height()

        # 3. Press Chinese middle dot "·" to toggle back
        dot_event = QKeyEvent(QKeyEvent.Type.KeyPress, 0, Qt.KeyboardModifier.NoModifier, "·")
        win._handle_shortcut_key_event(dot_event)
        app.processEvents()

        assert win._is_stage_maximized is False
        assert win.left_dock_tabs.isVisible()
        assert win.inspector_tabs.isVisible()
        assert win.tl_panel.isVisible()
        assert win.stage_panel.isVisible()

        # 4. Button click maximize + Escape restore
        win.btn_stage_maximize.click()
        app.processEvents()
        assert win._is_stage_maximized is True

        esc_event = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        win._handle_shortcut_key_event(esc_event)
        app.processEvents()
        assert win._is_stage_maximized is False

        # 5. Typing safety: "·" inside text input does not toggle stage maximize
        win.ed_title.setFocus()
        app.processEvents()
        dot_in_text = QKeyEvent(QKeyEvent.Type.KeyPress, 0, Qt.KeyboardModifier.NoModifier, "·")
        handled = win._handle_shortcut_key_event(dot_in_text)
        assert handled is False
        assert win._is_stage_maximized is False
    finally:
        win.close()


def test_full_song_lrc_anchored_alignment_and_vocab_ctc(tmp_path: Path):
    from ai_worker.media_io import parse_srt_or_lrc_lyrics
    from app.ui.main_window import KaraokeStudioWindow

    # 1. Multi-timestamp & [offset:...] LRC parsing
    lrc_multi = "[ti:Test Song]\n[offset:500]\n[00:01.50][00:08.50]海风吹过\n[00:11.00] \n"
    plain_m, cues_m = parse_srt_or_lrc_lyrics(lrc_multi, suffix=".lrc")
    assert len(cues_m) == 2
    assert cues_m[0]["start_ms"] == 2000 and cues_m[0]["text"] == "海风吹过"
    assert cues_m[1]["start_ms"] == 9000 and cues_m[1]["text"] == "海风吹过"
    assert "[00:" not in plain_m and "[ti:" not in plain_m

    # 2. Synthesize 14s stereo song with 2 vocal phrases separated by a 4.5s instrumental interlude:
    #    - 0.0..2.0s: low bass intro
    #    - 2.0..4.5s: vocal phrase 1
    #    - 4.5..9.0s: instrumental break (no vocal)
    #    - 9.0..11.8s: vocal phrase 2
    #    - 11.8..14.0s: outro
    sr = 16000
    dur = 14.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    vocal = np.zeros_like(t)
    for s_s, e_s, f0 in ((2.0, 4.5, 280.0), (9.0, 11.8, 340.0)):
        mask = (t >= s_s) & (t <= e_s)
        lt = t[mask] - s_s
        env = np.maximum(0.0, np.sin(np.pi * np.clip(lt / (e_s - s_s), 0.0, 1.0))) ** 0.35
        syl = 0.65 + 0.35 * np.abs(np.sin(2.0 * np.pi * 2.5 * lt))
        vocal[mask] = (0.55 * env * syl * (0.7 * np.sin(2 * np.pi * f0 * lt) + 0.3 * np.sin(2 * np.pi * 2 * f0 * lt))).astype(np.float32)
    wide_accomp = 0.12 * np.sin(2 * np.pi * 95.0 * t)
    stereo = np.column_stack([vocal + wide_accomp, vocal - wide_accomp]).astype(np.float32)
    wav_path = tmp_path / "lrc_song.wav"
    sf.write(str(wav_path), stereo, sr, subtype="PCM_16")

    # 3. Direct raw LRC text passed to KaraokeAIPipeline stays anchored to [2s..4.5s] and [9s..11.8s]
    lrc_text = "[ti:海风]\n[00:02.00]海风吹过\n[00:09.00]月亮弯弯\n[00:11.90] \n"
    pipeline = KaraokeAIPipeline(models_dir=tmp_path / "models_empty")
    proj = pipeline.process_song(
        audio_path=wav_path,
        lyrics_text=lrc_text,
        cache_dir=tmp_path / "cache_lrc",
        title="LRC Align Test",
    )
    assert len(proj["lines"]) == 2
    assert "".join(tk["text"] for tk in proj["lines"][0]["tokens"]) == "海风吹过"
    assert "".join(tk["text"] for tk in proj["lines"][1]["tokens"]) == "月亮弯弯"
    assert 1700 <= proj["lines"][0]["start_ms"] <= 2600
    assert proj["lines"][0]["end_ms"] <= 5100
    assert 8700 <= proj["lines"][1]["start_ms"] <= 9600
    assert proj["lines"][1]["end_ms"] <= 12400

    # 4. Plain TXT (no LRC timestamps) still skips instrumental interlude via vocal-island mapping
    proj_txt = pipeline.process_song(
        audio_path=wav_path,
        lyrics_text="海风吹过\n月亮弯弯",
        cache_dir=tmp_path / "cache_txt",
        title="TXT Align Test",
    )
    assert len(proj_txt["lines"]) == 2
    assert 1500 <= proj_txt["lines"][0]["start_ms"] <= 2800
    assert 8500 <= proj_txt["lines"][1]["start_ms"] <= 9800

    # 5. MainWindow workflow: import .lrc -> click _run_ai_align preserves LRC cue anchors
    lrc_file = tmp_path / "song.lrc"
    lrc_file.write_text(lrc_text, encoding="utf-8")
    _app = QApplication.instance() or QApplication([])
    mw = KaraokeStudioWindow()
    try:
        mw.ai_pipeline = pipeline
        mw.import_media_file(str(wav_path), background=False)
        mw.import_lyrics_file(str(lrc_file), show_dialog=False)
        assert len(mw._imported_line_anchors) == 2
        mw._run_ai_align()
        assert len(mw.project["lines"]) == 2
        assert 1700 <= mw.project["lines"][0]["start_ms"] <= 2600
        assert 8700 <= mw.project["lines"][1]["start_ms"] <= 9600
    finally:
        mw.close()

    # 6. ONNXSessionHost.align_tokens_with_ctc_vocab never halves timestamps on 20ms Wav2Vec2 frames
    class _FakeInput:
        name = "audio"

    class _MockWav2Vec2Session:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _out, feed):
            wav_arr = next(iter(feed.values()))
            # 20ms stride -> half the number of 10ms frames!
            t_20ms = max(1, wav_arr.shape[1] // 320)
            vocab_logits = np.zeros((1, t_20ms, 31), dtype=np.float32)
            vocab_logits[:, :, 0] = 0.2
            mid = t_20ms // 2
            vocab_logits[0, :mid, 18] = 4.0  # 'h'
            vocab_logits[0, mid:, 27] = 4.0  # 'f'
            return [vocab_logits]

    host = ONNXSessionHost(detect_hardware())
    host._ort_session = _MockWav2Vec2Session()
    host._ctc_vocab = {"<blank>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "h": 18, "a": 4, "i": 5, "f": 27, "e": 6, "n": 7, "g": 17}
    samples_4s = np.ones(16000 * 4, dtype=np.float32) * 0.2
    spans = host.align_tokens_with_ctc_vocab(
        samples_4s,
        token_pronunciations=["hai3", "feng1"],
        token_weights=[1.0, 1.0],
        win_start_ms=1000,
        win_end_ms=3000,
        frame_ms=10,
    )
    assert spans is not None and len(spans) == 2
    assert spans[0][0] == 1000
    assert spans[-1][1] == 3000
    assert 1700 <= spans[0][1] <= 2300


def test_three_model_onnx_roformer_ctc_boundary_and_ui_wiring(tmp_path: Path):
    from ai_worker.g2p_polyglot import tokenize_and_g2p
    from app.ui.main_window import KaraokeStudioWindow

    # 1. G2P unaccented ASCII align_text & Cantonese coverage
    zh_toks = tokenize_and_g2p("海风绿叶", language_hint="zh")
    assert [t.align_text for t in zh_toks] == ["hai", "feng", "lu", "ye"]
    yue_toks = tokenize_and_g2p("海闊天空承", language_hint="yue")
    assert [t.align_text for t in yue_toks] == ["hoi", "fut", "tin", "hung", "sing"]

    # 2. 4D RoFormer STFT ONNX [1, 4, 1025, 801] separation preserves vocal and subtracts backing
    class _RoMeta:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class _MockRoFormerSession:
        def get_inputs(self):
            return [_RoMeta("mix_spec", [1, 4, 1025, 801])]

        def run(self, _out, feed):
            mix_spec = feed["mix_spec"]
            assert mix_spec.shape == (1, 4, 1025, 801)
            # Keep mid (0.5 * (L + R)) complex STFT on both output vocal channels
            mid_re = 0.5 * (mix_spec[:, 0:1] + mix_spec[:, 2:3])
            mid_im = 0.5 * (mix_spec[:, 1:2] + mix_spec[:, 3:4])
            return [np.concatenate([mid_re, mid_im, mid_re, mid_im], axis=1).astype(np.float32)]

    host_ro = ONNXSessionHost(detect_hardware())
    host_ro._ort_session = _MockRoFormerSession()
    sr_ro = 44100
    t_ro = np.linspace(0.0, 2.0, 2 * sr_ro, endpoint=False, dtype=np.float32)
    vocal_sig = 0.4 * np.sin(2 * np.pi * 330.0 * t_ro)
    side_sig = 0.3 * np.sin(2 * np.pi * 90.0 * t_ro)
    stereo = np.column_stack([vocal_sig + side_sig, vocal_sig - side_sig]).astype(np.float32)
    v_out, inst_out = host_ro.run_roformer_stft_separation(stereo, sr_ro)
    assert v_out.shape == (2 * sr_ro,)
    assert inst_out.shape == (2 * sr_ro,)
    assert np.allclose(v_out[4096:-4096], vocal_sig[4096:-4096], atol=0.03)
    assert float(np.abs(inst_out[4096:-4096]).max()) < 0.03

    # 3. Extract full-song emissions + hidden -> boundary.onnx peak snapping
    class _SofaSession:
        def get_inputs(self):
            return [_RoMeta("audio", ["batch", "samples"])]

        def run(self, _out, feed):
            wav_arr = feed["audio"]
            t_frames = max(1, wav_arr.shape[1] // 320)
            logits = np.zeros((1, t_frames, 31), dtype=np.float32)
            logits[:, :, 0] = 2.0
            # Emit "hai" inside [1000..1800ms] -> frames [50..90], "feng" inside [1800..2600ms] -> [90..130]
            logits[0, 50:60, 18] = 6.0  # h
            logits[0, 60:75, 4] = 6.0   # a
            logits[0, 75:90, 5] = 6.0   # i
            logits[0, 90:100, 27] = 6.0 # f
            logits[0, 100:110, 6] = 6.0 # e
            logits[0, 110:120, 7] = 6.0 # n
            logits[0, 120:130, 17] = 6.0 # g
            hidden = np.zeros((1, t_frames, 1024), dtype=np.float32)
            return [logits, hidden]

    class _BoundarySession:
        def get_inputs(self):
            return [_RoMeta("hidden", [1, "frames", 1024])]

        def run(self, _out, feed):
            tf = feed["hidden"].shape[1]
            probs = np.zeros((1, tf), dtype=np.float32)
            probs[0, 52] = 0.92   # 1040ms onset peak
            probs[0, 91] = 0.89   # 1820ms onset peak
            return [probs]

    host_ctc = ONNXSessionHost(detect_hardware())
    host_ctc._ort_session = _SofaSession()
    host_ctc._boundary_session = _BoundarySession()
    host_ctc._do_normalize_audio = False
    host_ctc._ctc_vocab = {"<blank>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "h": 18, "a": 4, "i": 5, "f": 27, "e": 6, "n": 7, "g": 17}

    wav_4s = np.ones(16000 * 4, dtype=np.float32) * 0.2
    em = host_ctc.extract_song_ctc_emissions(wav_4s)
    assert em is not None
    vocab_lp, bnd_probs, step_ms = em
    assert bnd_probs is not None and len(bnd_probs) == len(vocab_lp)
    tok_spans = host_ctc.align_tokens_with_ctc_vocab(
        wav_4s,
        token_pronunciations=["hai", "feng"],
        token_weights=[1.0, 1.0],
        win_start_ms=0,
        win_end_ms=4000,
        song_vocab_lp=vocab_lp,
        song_boundary_probs=bnd_probs,
        emission_step_ms=step_ms,
        apply_boundary_head=True,
    )
    assert tok_spans is not None and len(tok_spans) == 2
    assert 980 <= tok_spans[0][0] <= 1120
    assert 1760 <= tok_spans[1][0] <= 1900

    # 4. UI async QThread alignment reads ai_engine_combo & ai_granularity_combo cleanly
    wav_ui = tmp_path / "ui_sync.wav"
    sf.write(str(wav_ui), stereo[:sr_ro], sr_ro, subtype="PCM_16")
    _app = QApplication.instance() or QApplication([])
    mw = KaraokeStudioWindow()
    try:
        mw.ai_pipeline = KaraokeAIPipeline(models_dir=tmp_path / "empty_m")
        mw.import_media_file(str(wav_ui), background=False)
        mw.txt_lyrics.setPlainText("[00:00.10]海风 吹过\n[00:00.90] ")
        mw.ai_engine_combo.setCurrentIndex(1)       # mms_fa
        mw.ai_granularity_combo.setCurrentIndex(1)  # phrase_word
        mw._run_ai_align()
        assert mw.project is not None and len(mw.project["lines"]) == 1
        assert len(mw.project["lines"][0]["tokens"]) == 2
        assert "".join(t["text"] for t in mw.project["lines"][0]["tokens"]) == "海风 吹过"
    finally:
        mw.close()


def test_nonblocking_align_studio_progress_and_console_log_dialog(tmp_path: Path) -> None:
    import time
    import numpy as np
    import pytest
    import soundfile as sf
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication
    from ai_worker.hardware_probe import detect_hardware
    from ai_worker.onnx_runtime_host import ONNXSessionHost, PipelineCancelledError
    from ai_worker.pipeline import KaraokeAIPipeline
    from app.ui.main_window import KaraokeStudioWindow

    app = QApplication.instance() or QApplication([])

    # 1. Verify RoFormer & CTC chunk loops abort cleanly on cancel_cb
    host = ONNXSessionHost(detect_hardware())
    class _SlowRoMeta:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class _CancelRoSession:
        def __init__(self):
            self.calls = 0

        def get_inputs(self):
            return [_SlowRoMeta("input", [1, 4, 1025, 801])]

        def run(self, _out, feed):
            self.calls += 1
            return [feed["input"]]

    host._ort_session = _CancelRoSession()
    stereo_18s = np.zeros((44100 * 18, 2), dtype=np.float32)
    with pytest.raises(PipelineCancelledError):
        host.run_roformer_stft_separation(
            stereo_18s,
            44100,
            cancel_cb=lambda: host._ort_session.calls >= 1,
        )
    assert host._ort_session.calls == 1

    # 2. Verify Project Settings, Console Log & Settings live in Menu Bar (no top header bar icons)
    mw = KaraokeStudioWindow()
    try:
        assert not hasattr(mw, "app_header")
        assert not hasattr(mw, "btn_hdr_project")
        assert not hasattr(mw, "btn_hdr_console")
        assert not hasattr(mw, "btn_hdr_settings")
        assert mw.act_project_settings in mw.menu_file.actions()
        assert mw.act_settings in mw.menu_file.actions()
        assert not hasattr(mw, "act_edit_settings")
        assert mw.act_settings not in mw.menu_edit.actions()
        assert mw.act_console_log in mw.menu_window.actions()
        assert mw.act_console_log in mw.menu_help.actions()

        # Triggering Console Log menu action opens runtime log window & captures logs
        mw._append_console_log("[Test] Console capture check")
        mw.act_console_log.trigger()
        assert mw._console_log_dialog is not None
        assert mw._console_log_dialog.isVisible()
        assert "[Test] Console capture check" in mw._console_log_dialog.log_view.toPlainText()

        # 3. Verify studio_ai_progress_widget is placed right below btn_ai_studio_transcribe / align buttons
        studio_layout = mw.btn_ai_studio_transcribe.parentWidget().layout()
        idx_transcribe = studio_layout.indexOf(mw.btn_ai_studio_transcribe)
        idx_progress = studio_layout.indexOf(mw.studio_ai_progress_widget)
        assert idx_transcribe >= 0 and idx_progress == idx_transcribe + 1

        # 4. Non-blocking async GUI click returns immediately while background QThread runs & updates progress/elapsed
        sr = 16000
        t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
        wav_p = tmp_path / "async_align.wav"
        sf.write(str(wav_p), 0.25 * np.sin(2 * np.pi * 260.0 * t), sr, subtype="PCM_16")
        mw.ai_pipeline = KaraokeAIPipeline(models_dir=tmp_path / "empty_models")
        mw.import_media_file(str(wav_p), background=False)
        mw.txt_lyrics.setPlainText("[00:00.10]海风吹过\n[00:01.00] ")
        mw.show()
        mw.left_dock_tabs.setCurrentIndex(2)

        t0 = time.monotonic()
        mw.btn_ai_studio_align_full.click()
        click_elapsed = time.monotonic() - t0
        # Non-blocking GUI click must return rapidly (< 0.5s) and keep studio progress visible while working
        assert click_elapsed < 0.5
        assert not mw.studio_ai_progress_widget.isHidden()
        assert mw.studio_ai_progress_widget.isVisible()
        assert mw.lbl_studio_ai_elapsed.text() != ""

        # Wait until background QThread completes cleanly via Qt event loop
        wait_loop = QEventLoop()
        poll = QTimer()
        poll.setInterval(30)
        deadline = time.monotonic() + 10.0

        def _check_done():
            if (mw._active_ai_worker is None and not mw.studio_ai_progress_widget.isVisible()) or time.monotonic() > deadline:
                poll.stop()
                wait_loop.quit()

        poll.timeout.connect(_check_done)
        poll.start()
        wait_loop.exec()

        assert mw._active_ai_worker is None
        assert not mw.studio_ai_progress_widget.isVisible()
        assert mw.project is not None and len(mw.project["lines"]) == 1
        assert "Full-song alignment complete" in mw._console_log_dialog.log_view.toPlainText()
    finally:
        mw.close()


def test_global_ctc_line_anchoring_lrc_offset_calibration_and_cantonese_g2p() -> None:
    import numpy as np
    from ai_worker.g2p_polyglot import tokenize_and_g2p
    from ai_worker.hardware_probe import detect_hardware
    from ai_worker.onnx_runtime_host import ONNXSessionHost

    # 1. Expanded Cantonese Jyutping mapping avoids Mandarin Pinyin fallback on common lyrics
    toks = tokenize_and_g2p("漂遠方影蹤自在", language_hint="yue")
    align_map = {t.clean_text: t.align_text for t in toks}
    assert align_map["漂"] == "piu"
    assert align_map["蹤"] == "zung"
    assert align_map["在"] == "zoi"

    # 2. LRC global offset calibration detects -2000ms shift cleanly & leaves aligned cues at 0
    # Song active at [2000..4500ms] and [6000..8500ms] in 10ms RMS frames
    rms_10ms = np.full(1000, 0.002, dtype=np.float32)
    rms_10ms[200:450] = 0.08
    rms_10ms[600:850] = 0.08
    aligned_cues = [(2000, 4500), (6000, 8500)]
    shifted_cues = [(4000, 6500), (8000, 10500)]  # +2000ms late vs audio -> expects ~ -2000ms
    assert ONNXSessionHost.calibrate_lrc_global_offset(aligned_cues, rms_10ms, frame_ms=10) == 0
    detected_off = ONNXSessionHost.calibrate_lrc_global_offset(shifted_cues, rms_10ms, frame_ms=10)
    assert -2150 <= detected_off <= -1850, f"Expected ~-2000ms offset, got {detected_off}"

    # 3. Global CTC line alignment ignores brief pre-vocal noise island and lands on true phonemes
    host = ONNXSessionHost(detect_hardware())
    host._ctc_vocab = {"<blank>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "g": 4, "a": 5, "m": 6, "t": 7, "i": 8, "n": 9}
    t_frames = 400  # 20ms/frame = 8000ms
    vocab_lp = np.full((t_frames, 10), -9.0, dtype=np.float32)
    vocab_lp[:, 0] = -0.05  # default blank
    # Line 0 ("gam tin") sung at [2000..3200ms] -> frames [100..160]
    for f0, f1, cid in [(100, 110, 4), (110, 120, 5), (120, 130, 6), (130, 140, 7), (140, 150, 8), (150, 160, 9)]:
        vocab_lp[f0:f1, 0] = -4.0
        vocab_lp[f0:f1, cid] = -0.05
    # Line 1 ("tin gam") sung at [5500..6700ms] -> frames [275..335]
    for f0, f1, cid in [(275, 285, 7), (285, 295, 8), (295, 305, 9), (305, 315, 4), (315, 325, 5), (325, 335, 6)]:
        vocab_lp[f0:f1, 0] = -4.0
        vocab_lp[f0:f1, cid] = -0.05

    rms_8s = np.full(800, 0.002, dtype=np.float32)
    rms_8s[25:45] = 0.05    # brief decoy pre-singing cough at 250..450ms (must NOT trap Line 0!)
    rms_8s[200:320] = 0.09  # true Line 0 singing
    rms_8s[550:670] = 0.09  # true Line 1 singing
    windows = host.align_global_lines_ctc(
        lines_pronunciations=[["gam", "tin"], ["tin", "gam"]],
        song_vocab_lp=vocab_lp,
        emission_step_ms=20.0,
        duration_ms=8000,
        rms_frames=rms_8s,
        frame_ms=10,
    )
    assert windows is not None and len(windows) == 2
    assert 1900 <= windows[0][0] <= 2100
    assert 5400 <= windows[1][0] <= 5600


def test_close_event_save_project_prompt(tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    from app.i18n import tr
    from app.ui.main_window import KaraokeStudioWindow

    _app = QApplication.instance() or QApplication([])

    # 1. Clean project closes immediately with no prompt
    mw_clean = KaraokeStudioWindow()
    mw_clean._prompt_save_on_close = True
    mw_clean._is_dirty = False
    prompted = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: (prompted.append(self.windowTitle()), 0)[1])
    assert mw_clean.close() is True
    assert len(prompted) == 0

    # 2. Dirty project: Cancel -> keeps window open; Save + FileDialog cancel -> keeps open; Save + path -> saves & closes
    mw = KaraokeStudioWindow()
    mw._prompt_save_on_close = True
    mw.txt_lyrics.setPlainText("今天我寒夜裡看雪飄過")
    mw.load_raw_lyrics_to_project(preserve_existing_times=False)
    assert mw._is_dirty is True

    kproj_out = tmp_path / "saved_on_close.kproj"
    mode_seq = iter(["cancel", "save_abort_dlg", "save_ok"])
    save_paths = iter(["", str(kproj_out)])

    def _fake_exec(box_self):
        prompted.append(box_self.windowTitle())
        act = next(mode_seq)
        target_key = "btn_cancel_close" if act == "cancel" else "btn_save_close"
        target_label = tr(mw.ui_lang, target_key)
        for btn in box_self.buttons():
            if btn.text() == target_label:
                box_self.setClickedButton(btn) if hasattr(box_self, "setClickedButton") else btn.click()
                break
        return 0

    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (next(save_paths), "Karaoke Project (*.kproj)"))

    # Cancel keeps window alive
    assert mw.close() is False
    assert mw._is_closed is False

    # Save -> user cancels file dialog -> keeps window alive
    assert mw.close() is False
    assert mw._is_closed is False
    assert mw._is_dirty is True

    # Save -> user picks path -> saves .kproj and closes cleanly
    assert mw.close() is True
    assert mw._is_closed is True
    assert kproj_out.exists() and kproj_out.stat().st_size > 1000

    # 3. Dirty project + Don't Save -> closes without creating file
    mw2 = KaraokeStudioWindow()
    mw2._prompt_save_on_close = True
    mw2.txt_lyrics.setPlainText("看雪飄過")
    mw2.load_raw_lyrics_to_project(preserve_existing_times=False)

    def _fake_discard(box_self):
        discard_lbl = tr(mw2.ui_lang, "btn_discard_close")
        for btn in box_self.buttons():
            if btn.text() == discard_lbl:
                btn.click()
                break
        return 0

    monkeypatch.setattr(QMessageBox, "exec", _fake_discard)
    assert mw2.close() is True
    assert mw2._is_closed is True


def test_sensevoice_lfr_features_and_onnx_ctc_decoding():
    from types import SimpleNamespace
    from ai_worker.onnx_runtime_host import (
        ONNXSessionHost,
        _extract_sensevoice_lfr_features,
        _reconstruct_sensevoice_text,
    )

    sr = 16000
    t = np.linspace(0.0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
    wav = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    meta = {
        "normalize_samples": "0",
        "lfr_window_size": "7",
        "lfr_window_shift": "6",
        "neg_mean": ",".join(["-10.0"] * 560),
        "inv_stddev": ",".join(["0.2"] * 560),
        "lang_auto": "0",
        "lang_zh": "3",
        "lang_en": "4",
        "lang_yue": "7",
        "without_itn": "15",
    }
    x = _extract_sensevoice_lfr_features(wav, sr=sr, meta=meta)
    assert x.ndim == 3 and x.shape[0] == 1 and x.shape[2] == 560
    assert x.dtype == np.float32
    assert np.isfinite(x).all()

    # Check CJK + English SentencePiece reconstruction
    assert _reconstruct_sensevoice_text(["▁今", "▁天", "▁你", "▁好"]) == "今天你好"
    assert _reconstruct_sensevoice_text(["▁i", "▁heard", "▁that"]) == "i heard that"

    # Mock ONNX session: returns 4 prefix frames + T_lfr audio frames
    vocab = ["<unk>", "<s>", "</s>", "▁i", "▁heard", "今", "天", "<|zh|>"]

    class _MockSVSession:
        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map=meta)

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _outputs, feed):
            t_lfr = int(feed["x_length"][0])
            logits = np.full((1, t_lfr + 4, len(vocab)), -8.0, dtype=np.float32)
            # Prefix frames contain special tag (must be skipped via 4-frame offset)
            logits[0, :4, 7] = 5.0
            # Blank by default
            logits[0, 4:, 0] = 4.0
            # Emit "i" "heard" early, then pause >= 900ms (15+ LFR frames), then emit "今天"
            if t_lfr > 26:
                logits[0, 4 + 1, 3] = 8.0
                logits[0, 4 + 2, 3] = 8.0  # duplicate must collapse
                logits[0, 4 + 4, 4] = 8.0
                logits[0, 4 + 22, 5] = 8.0
                logits[0, 4 + 24, 6] = 8.0
            return [logits]

    host = ONNXSessionHost(detect_hardware())
    host._ort_session = _MockSVSession()
    host._sensevoice_tokens = vocab
    host._sensevoice_meta = meta
    host._backend_name = "onnx:CPUExecutionProvider"

    # Non-silent vocal energy across the clip so RMS VAD keeps the chunk
    spoken = (0.3 * np.sin(2.0 * np.pi * 300.0 * np.linspace(0.0, 2.2, int(sr * 2.2), dtype=np.float32))).astype(np.float32)
    segs = host.run_sensevoice_ctc_transcribe(spoken, sr=sr, language_hint="zh")
    assert len(segs) == 2
    assert segs[0][2] == "i heard"
    assert segs[1][2] == "今天"
    assert segs[1][0] > segs[0][1]


def test_blind_asr_plugin_runs_onnx_sensevoice_and_logs_diagnostics(tmp_path: Path, monkeypatch):
    import importlib.util
    from ai_worker.plugins.asr_transcriber import BlindASRPlugin

    mm = ModelManager(models_dir=tmp_path / "models")
    sv_dir = mm.models_dir / "sensevoice-small-onnx"
    sv_dir.mkdir(parents=True, exist_ok=True)
    # Create dummy ONNX-header file + tokens.txt to exercise ORT load path
    sv_onnx = sv_dir / "model_quant.onnx"
    sv_onnx.write_bytes(b"\x08\x07\x12\x00" + b"\x00" * 1024)
    (sv_dir / "tokens.txt").write_text("<unk> 0\n<s> 1\n</s> 2\n▁hello 3\n▁world 4\n", encoding="utf-8")

    # Create large dummy whisper model.bin so whisper fallback logs missing faster_whisper package cleanly
    wh_dir = mm.models_dir / "faster-whisper-large-v3-turbo"
    wh_dir.mkdir(parents=True, exist_ok=True)
    (wh_dir / "model.bin").write_bytes(b"\x00" * 1_200_000)

    wav = _synth_vocal_mix_wav(tmp_path / "asr_diag.wav")
    plugin = BlindASRPlugin(mm, detect_hardware())

    def _fake_load(entry_path, model_type="ctc_aligner", **_kw):
        plugin._session_host._ort_session = object()
        plugin._session_host._sensevoice_tokens = ["<unk>", "<s>", "</s>", "▁hello", "▁world"]
        plugin._session_host._backend_name = "onnx:CPUExecutionProvider"
        return True

    plugin._session_host.load = _fake_load  # type: ignore[method-assign]
    plugin._session_host.run_sensevoice_ctc_transcribe = (  # type: ignore[method-assign]
        lambda samples_16k, sr=16000, language_hint=None, **_kw: [(200, 1400, "hello world", 0.91)]
    )

    logs: list[str] = []
    lines = plugin.transcribe(wav, language_hint="en", log_cb=logs.append)
    assert plugin.last_backend_used == "sensevoice-small-onnx:onnx:CPUExecutionProvider"
    assert len(lines) == 1
    assert "".join(t.text for t in lines[0].tokens) == "hello world"
    assert plugin._session_host.is_loaded is False

    # Verify Whisper diagnostic logging when SenseVoice produces empty output and faster_whisper is missing
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name == "faster_whisper" else orig_find_spec(name, *a, **kw),
    )
    plugin._session_host.run_sensevoice_ctc_transcribe = lambda *a, **kw: []  # type: ignore[method-assign]
    logs2: list[str] = []
    lines2 = plugin.transcribe(wav, language_hint="ms", log_cb=logs2.append)
    assert plugin.last_backend_used == "vad_placeholder"
    assert len(lines2) >= 1
    assert any("faster-whisper" in m for m in logs2)


def test_blind_asr_segments_to_lines_preserves_words_and_filters_hallucinations():
    from types import SimpleNamespace
    from ai_worker.plugins.asr_transcriber import BlindASRPlugin

    segments = [
        SimpleNamespace(
            text="Thank you for watching!",
            start=0.0,
            end=1.2,
            no_speech_prob=0.12,
            avg_logprob=-0.25,
            words=[],
        ),
        SimpleNamespace(
            text="noise hallucination",
            start=1.3,
            end=2.0,
            no_speech_prob=0.88,
            avg_logprob=-1.8,
            words=[],
        ),
        SimpleNamespace(
            text="I heard that you",
            start=2.1,
            end=4.5,
            no_speech_prob=0.05,
            avg_logprob=-0.2,
            words=[
                SimpleNamespace(word=" I", start=2.10, end=2.32, probability=0.96),
                SimpleNamespace(word=" heard", start=2.34, end=2.75, probability=0.93),
                # Gap >= 700ms splits phrase into L002
                SimpleNamespace(word=" that", start=3.60, end=3.85, probability=0.91),
                SimpleNamespace(word=" you", start=3.88, end=4.45, probability=0.94),
            ],
        ),
    ]

    lines = BlindASRPlugin._segments_to_lines(segments, language_hint="en")
    assert len(lines) == 2
    assert lines[0].line_id == "L001"
    assert [t.text.strip() for t in lines[0].tokens] == ["I", "heard"]
    assert lines[0].tokens[0].start_ms == 2100
    assert lines[0].tokens[0].end_ms == 2320
    assert lines[0].tokens[1].start_ms == 2340
    assert lines[0].tokens[1].end_ms == 2750

    assert lines[1].line_id == "L002"
    assert [t.text.strip() for t in lines[1].tokens] == ["that", "you"]
    assert lines[1].tokens[0].start_ms == 3600
    assert lines[1].tokens[1].end_ms == 4450


def test_vocal_separator_cache_hit_and_fast_cpu_path(tmp_path: Path, monkeypatch):
    from ai_worker.hardware_probe import HardwareCapabilities
    from ai_worker.plugins.vocal_separator import VocalSeparatorPlugin

    mm = ModelManager(models_dir=tmp_path / "models")
    ro_dir = mm.models_dir / "mel-band-roformer-kim-onnx"
    ro_dir.mkdir(parents=True, exist_ok=True)
    # Valid ONNX protobuf prefix (> 1024 bytes) so wait-free fast_cpu path checks weight format as onnx_protobuf
    (ro_dir / "model.onnx").write_bytes(b"\x08\x07\x12\x00" + b"\x00" * 2048)

    wav = _synth_vocal_mix_wav(tmp_path / "fast_cpu_src.wav")
    out_dir = tmp_path / "stems_out"

    cpu_hw = HardwareCapabilities(
        os_name="Windows",
        arch="AMD64",
        target_platform="windows_cpu",
        has_apple_silicon=False,
        has_metal=False,
        has_nvidia_cuda=False,
        gpu_name="",
        preferred_onnx_providers=["CPUExecutionProvider"],
        has_videotoolbox=False,
        has_nvenc=False,
        ffmpeg_path="ffmpeg",
    )
    plugin = VocalSeparatorPlugin(mm, cpu_hw)
    load_calls = 0

    def _forbid_load():
        nonlocal load_calls
        load_calls += 1
        raise AssertionError("load_model() should not be called during fast_cpu or cache hit")

    monkeypatch.setattr(plugin, "load_model", _forbid_load)

    # 1. CPU-only blind ASR fast path bypasses RoFormer model load cleanly
    res1 = plugin.separate(wav, out_dir, prefer_fast_cpu=True)
    assert res1.backend_used == "stft_harmonic_midside_dsp(fast_cpu)"
    assert Path(res1.vocal_stem_path).exists()
    assert Path(res1.instrumental_stem_path).exists()
    assert load_calls == 0

    # 2. Second run on identical audio + same prefer_fast_cpu hits fast-CPU stem disk cache before load_model()
    res2 = plugin.separate(wav, out_dir, prefer_fast_cpu=True)
    assert res2.backend_used == "fast_cpu_cached"
    assert res2.vocal_stem_path == res1.vocal_stem_path
    assert load_calls == 0

    # 3. Existing valid stem reuse bypasses both separation and load_model()
    res3 = plugin.separate(
        wav,
        tmp_path / "stems_other",
        prefer_fast_cpu=False,
        existing_vocal_stem_path=res1.vocal_stem_path,
        existing_instrumental_path=res1.instrumental_stem_path,
    )
    assert res3.backend_used == "reused_project_stem"
    assert res3.vocal_stem_path == res1.vocal_stem_path
    assert load_calls == 0



