from __future__ import annotations

import json
from fractions import Fraction
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication

import karaoke_pybridge
from app.frame_rates import FRAME_RATE_CHOICES, ffmpeg_frame_rate, format_frame_rate, normalize_frame_rate, render_frame_rate
from app.ui.main_window import KaraokeStudioWindow
from app.ui.project_settings_dialog import ProjectSettingsDialog

RATES = [(23.976, "24000/1001"), (29.97, "30000/1001"), (59.94, "60000/1001"), (120, "120")]


@pytest.mark.parametrize("rate,clock", RATES)
def test_fractional_clocks_are_exact_and_legacy_integer_rates_still_work(rate, clock):
    assert normalize_frame_rate(clock) == rate
    assert ffmpeg_frame_rate(rate) == clock
    assert render_frame_rate(rate) == float(Fraction(clock))
    assert format_frame_rate(rate) == str(rate)
    for old in (24, 25, 30, 50, 60):
        assert normalize_frame_rate(old) == old
        assert ffmpeg_frame_rate(old) == str(old)


@pytest.mark.parametrize("rate,clock", RATES)
def test_native_project_save_and_ffmpeg_bridge_retain_rates(rate, clock, tmp_path):
    project = json.loads(karaoke_pybridge.default_project_json())
    project["style_preset"]["fps"] = rate
    db = karaoke_pybridge.PyProjectDatabase(str(tmp_path / "rates.kproj"))
    db.save_project(json.dumps(project), "frame_rate", True)
    assert json.loads(db.load_project())["style_preset"]["fps"] == rate
    mode = {"mode": "transparent_qtrle_mov", "output_path": "render.mov"}
    args = karaoke_pybridge.build_ffmpeg_export_args("windows_cpu", json.dumps(mode), 64, 32, rate, False, False)
    assert args[args.index("-r") + 1] == clock


@pytest.mark.parametrize("rate,clock", RATES)
def test_video_import_and_project_settings_keep_decimal_rates(rate, clock, monkeypatch):
    application = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    monkeypatch.setattr(win, "_persist_project", lambda *_: None)
    monkeypatch.setattr(win, "_sync_project_to_db_quietly", lambda *_: None)
    dialog = None
    try:
        assert [win.export_fps_combo.itemData(i) for i in range(win.export_fps_combo.count())] == list(FRAME_RATE_CHOICES)
        assert win.export_fps_combo.currentData() == 60
        win._match_export_quality_to_video({"width": 1920, "height": 1080, "fps": float(Fraction(clock))}, "clip.mov")
        assert win.export_fps_combo.currentData() == rate
        assert win.project["style_preset"]["fps"] == rate
        assert win._normalize_preset_for_project({})["fps"] == rate
        dialog = ProjectSettingsDialog(win, win)
        assert dialog.combo_fps.currentData() == rate
        assert all(dialog.combo_fps.findData(option) >= 0 for option in FRAME_RATE_CHOICES)
        # Applying settings uses a test-only storage stub; never change user preferences.
        import app.ui.project_settings_dialog as settings_module
        monkeypatch.setattr(settings_module, "save_user_settings", lambda *_: None)
        dialog._apply_and_accept()
        assert win.project["style_preset"]["fps"] == rate
        assert win.export_fps_combo.currentData() == rate
        win._update_export_summary()
        assert format_frame_rate(rate) + "fps" in win.lbl_export_summary.text()
    finally:
        if dialog is not None:
            dialog.close()
        win._is_dirty = False
        win.close()
        application.processEvents()


@pytest.mark.parametrize("rate,clock", RATES)
def test_real_render_and_reimport_have_exact_frame_rate(rate, clock, tmp_path):
    from ai_worker.platform_utils import resolve_binary
    from ai_worker.media_io import probe_media_info
    from app.ui.karaoke_preview_widget import KaraokeFrameRenderer, VideoRenderPipeline
    from ai_worker.platform_utils import subprocess_no_window_kwargs
    import subprocess
    ffmpeg, ffprobe = resolve_binary("ffmpeg"), resolve_binary("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("FFmpeg and ffprobe required")
    application = QApplication.instance() or QApplication([])
    pipeline = VideoRenderPipeline.__new__(VideoRenderPipeline)
    pipeline.renderer = KaraokeFrameRenderer()
    pipeline.hw = SimpleNamespace(ffmpeg_path=ffmpeg, target_platform="windows_cpu", has_nvenc=False, has_videotoolbox=False)
    pipeline.last_export_stats = {}
    project = json.loads(karaoke_pybridge.default_project_json())
    project["duration_ms"] = 1000
    project["lines"] = []
    project["style_preset"]["fps"] = rate
    output = tmp_path / "rate.mov"
    pipeline._export_video_unpublished(project, {"mode": "transparent_qtrle_mov", "output_path": str(output)}, width=64, height=32)
    result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate,nb_frames", "-of", "json", str(output)],
                            capture_output=True, text=True, timeout=30, **subprocess_no_window_kwargs())
    assert result.returncode == 0, result.stderr
    stream = json.loads(result.stdout)["streams"][0]
    assert Fraction(stream["avg_frame_rate"]) == Fraction(clock)
    assert int(stream["nb_frames"]) == round(render_frame_rate(rate))
    assert probe_media_info(str(output))["fps"] == rate
    application.processEvents()
