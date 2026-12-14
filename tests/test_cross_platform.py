from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from pathlib import Path

from PySide6.QtCore import Qt, qInstallMessageHandler
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from ai_worker import platform_utils, zh_convert
from app.i18n import TRANSLATIONS
from app.presets import BUILTIN_STYLE_PRESETS
from app.ui import theme
from app.ui.karaoke_preview_widget import KaraokeFrameRenderer
from app.ui.main_window import KaraokeStudioWindow


def test_zh_convert_hans_hant_and_fallback_roundtrip():
    assert zh_convert.convert_chinese_script("海阔天空", "zh-hant") == "海闊天空"
    assert zh_convert.convert_chinese_script("海闊天空", "zh-hans") == "海阔天空"
    assert zh_convert.convert_chinese_script("慢慢懂了", "zh-hant") == "慢慢懂了"
    assert zh_convert.convert_chinese_script("娱乐开心", "zh-hant") == "娛樂開心"
    assert zh_convert.convert_chinese_script("牺牲精神", "zh-hant") == "犧牲精神"

    assert zh_convert._fallback_convert("海阔天空", "zh-hant") == "海闊天空"
    assert zh_convert._fallback_convert("海闊天空", "zh-hans") == "海阔天空"
    assert zh_convert._fallback_convert("慢慢懂了", "zh-hant") == "慢慢懂了"
    assert zh_convert._fallback_convert("娱乐开心", "zh-hant") == "娛樂開心"
    assert zh_convert._fallback_convert("牺牲精神", "zh-hant") == "犧牲精神"
    assert zh_convert._fallback_convert("头发发现", "zh-hant") == "頭髮發現"
    assert zh_convert._fallback_convert("快乐音乐", "zh-hant") == "快樂音樂"


def test_sanitize_filename_cross_platform():
    assert platform_utils.sanitize_filename('My:Song*Name?"<>| ') == "My_Song_Name_"
    assert platform_utils.sanitize_filename("trailing.dots. .") == "trailing.dots"
    assert platform_utils.sanitize_filename("   ", fallback="default_track") == "default_track"
    assert platform_utils.sanitize_filename("normal-track_01") == "normal-track_01"


def test_subprocess_no_window_kwargs():
    kwargs = platform_utils.subprocess_no_window_kwargs()
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        assert kwargs == {"creationflags": subprocess.CREATE_NO_WINDOW}
    else:
        assert kwargs == {}


def test_resolve_binary_checks_path_and_meipass(monkeypatch, tmp_path: Path):
    bundle_bin = tmp_path / "bin"
    bundle_bin.mkdir()
    exe_name = "ffprobe.exe" if sys.platform == "win32" else "ffprobe"
    fake_bin = bundle_bin / exe_name
    fake_bin.write_bytes(b"")

    monkeypatch.setattr(platform_utils.shutil, "which", lambda _name: None)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    assert platform_utils.resolve_binary("ffprobe") == str(fake_bin)


def test_resolve_reopened_media_path_cross_platform(tmp_path: Path):
    media = tmp_path / "demo_track.mp4"
    media.write_bytes(b"fake-video")

    assert (
        KaraokeStudioWindow._resolve_reopened_media_path("/Users/siewjiajun/Music/demo_track.mp4", tmp_path)
        == str(media)
    )
    assert (
        KaraokeStudioWindow._resolve_reopened_media_path(r"C:\Users\Admin\Music\demo_track.mp4", tmp_path)
        == str(media)
    )
    assert (
        KaraokeStudioWindow._resolve_reopened_media_path("/missing/nowhere/other.mp4", tmp_path)
        is None
    )


def test_platform_font_helpers_non_empty():
    assert isinstance(theme.default_ui_font_name(), str) and theme.default_ui_font_name()
    assert isinstance(theme.default_mono_font_name(), str) and theme.default_mono_font_name()
    assert isinstance(theme.default_karaoke_font_name(), str) and theme.default_karaoke_font_name()


def test_no_sayatoo_or_sayaytooth_in_ui_strings():
    for lang, mapping in TRANSLATIONS.items():
        for k, v in mapping.items():
            low = str(v).lower()
            assert "sayatoo" not in low, f"Unexpected branding in i18n[{lang!r}][{k!r}]: {v!r}"
            assert "sayaytooth" not in low, f"Unexpected branding in i18n[{lang!r}][{k!r}]: {v!r}"
    for pid, preset in BUILTIN_STYLE_PRESETS.items():
        pname = str(preset.get("name", "")).lower()
        assert "sayatoo" not in pname, f"Unexpected branding in preset {pid}: {pname!r}"
        assert "sayaytooth" not in pname, f"Unexpected branding in preset {pid}: {pname!r}"


def test_export_quality_fps_progress_position_and_timeline_lock(monkeypatch, tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        # 1a. Label changed to colonless 分辨率 / 帧率 | 解析度 / 影格率 | Res / FPS
        assert win.lbl_render_res_fps.text() == "分辨率 / 帧率"
        win.set_language("zh-TW")
        assert win.lbl_render_res_fps.text() == "解析度 / 影格率"
        win.set_language("en")
        assert win.lbl_render_res_fps.text() == "Res / FPS"
        win.set_language("zh")

        # 1b. FPS dropdown contains 25 fps & 50 fps alongside 60/30/24
        fps_values = [win.export_fps_combo.itemData(i) for i in range(win.export_fps_combo.count())]
        assert fps_values == [120, 60, 59.94, 50, 30, 29.97, 25, 24, 23.976]

        # 1c. Sticky footer lives at the bottom of the Export tab and holds export_progress_wrap
        export_page = win.inspector_tabs.widget(1)
        export_layout = export_page.layout()
        assert export_layout.itemAt(export_layout.count() - 1).widget() is win.export_footer
        assert win.export_footer.isAncestorOf(win.export_progress_wrap)
        assert win.comp_box.layout().indexOf(win.export_progress_wrap) == -1

        # 1c. Timeline locks during export and unlocks afterwards (both success & failure paths)
        assert win.timeline_widget.is_locked is False
        started, release = threading.Event(), threading.Event()
        def _fake_export(proj, mode, **kwargs):
            started.set()
            assert release.wait(5)
            return mode["output_path"]

        def _wait_export():
            deadline = time.monotonic() + 5
            while win._active_export_worker is not None and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            assert win._active_export_worker is None

        out_file = tmp_path / "out.webm"
        win._video_exporter_factory = lambda: SimpleNamespace(export_video=_fake_export, last_export_stats={})
        monkeypatch.setattr(
            "app.ui.main_window.QFileDialog.getSaveFileName",
            lambda *a, **kw: (str(out_file), ""),
        )
        monkeypatch.setattr("app.ui.main_window.QMessageBox.information", lambda *a, **kw: None)
        monkeypatch.setattr("app.ui.main_window.QMessageBox.critical", lambda *a, **kw: None)

        win._export_video_mode("webm")
        assert started.wait(5)
        assert win.timeline_widget.is_locked and not win.tl_panel.isEnabled()
        # GUI assertions stay on the main thread, while the fake export is running.
        before_ms = win._playhead_ms
        win._seek_ms(before_ms + 5000)
        assert win._playhead_ms == before_ms
        assert win.timeline_widget.split_selected_token() is None
        release.set()
        _wait_export()
        assert win.timeline_widget.is_locked is False
        assert win.tl_panel.isEnabled() is True

        def _failing_export(*a, **kw):
            raise RuntimeError("simulated export failure")

        win._video_exporter_factory = lambda: SimpleNamespace(export_video=_failing_export, last_export_stats={})
        win._export_video_mode("webm")
        _wait_export()
        assert win.timeline_widget.is_locked is False
        assert win.tl_panel.isEnabled() is True
    finally:
        win.close()


def test_speed_switch_ignores_transient_zero_position_when_playing(tmp_path: Path):
    import karaoke_pybridge  # type: ignore
    from PySide6.QtMultimedia import QMediaPlayer

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    media_file = tmp_path / "mv.mp4"
    media_file.write_bytes(b"\x00" * 64)
    stretched_wav = tmp_path / "st_075.wav"
    stretched_wav.write_bytes(b"\x00" * 64)

    class _LaggingZeroPlayer:
        def __init__(self):
            self._pos = 0
            self._status = QMediaPlayer.MediaStatus.LoadedMedia
            self._seekable = True
            self._state = QMediaPlayer.PlaybackState.PlayingState
            self._duration = 120000
            self.positions_set = []

        def mediaStatus(self):
            return self._status

        def isSeekable(self):
            return self._seekable

        def playbackState(self):
            return self._state

        def duration(self):
            return self._duration

        def position(self):
            return self._pos

        def setSource(self, url):
            self._pos = 0
            self._status = QMediaPlayer.MediaStatus.LoadingMedia

        def setPosition(self, ms):
            self.positions_set.append(int(ms))
            # Simulate Qt 6 FFmpeg backend momentarily still reporting 0 until seek settles
            if len(self.positions_set) > 1:
                self._pos = int(ms)

        def setPlaybackRate(self, r):
            pass

        def setVideoSink(self, sink):
            pass

        def play(self):
            self._state = QMediaPlayer.PlaybackState.PlayingState

        def pause(self):
            self._state = QMediaPlayer.PlaybackState.PausedState

        def stop(self):
            self._state = QMediaPlayer.PlaybackState.StoppedState

    orig_media = win._media_player
    orig_bg = win._bg_video_player
    orig_prepare = win._prepare_stretched_audio
    fake_p = _LaggingZeroPlayer()
    fake_b = _LaggingZeroPlayer()
    try:
        win.project = json.loads(karaoke_pybridge.default_project_json())
        win.project["background_media_path"] = str(media_file)
        win.project["duration_ms"] = 120000
        win._audio_path = str(media_file)
        win._bg_media_path = str(media_file)
        win._playback_source_path = str(media_file)
        win._active_playback_path = str(media_file)
        win._media_player = fake_p
        win._bg_video_player = fake_b
        win._prepare_stretched_audio = lambda rate: str(stretched_wav) if abs(rate - 1.0) >= 0.01 else None

        win._is_playing = True
        win._playhead_ms = 52000
        win.set_playback_speed(0.75, apply_audio=True)

        fake_p._status = QMediaPlayer.MediaStatus.LoadedMedia
        fake_b._status = QMediaPlayer.MediaStatus.LoadedMedia
        win._flush_pending_player_seek(fake_p)
        win._flush_pending_player_seek(fake_b)

        # Even though fake_p.position() transiently reports 0 after first setPosition,
        # _on_sim_tick MUST NOT jump back to 0 and must retry seeking near 52s.
        win._on_sim_tick()
        assert win._playhead_ms >= 52000
        assert fake_p.positions_set[-1] >= int(round(52000 / 0.75))
        assert fake_b.positions_set[-1] >= 52000
    finally:
        win._media_player = orig_media
        win._bg_video_player = orig_bg
        win._prepare_stretched_audio = orig_prepare
        win.close()


def test_ruby_animate_checkbox_and_indicator_direction_dropdown():
    import karaoke_pybridge  # type: ignore

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        # 4. Ruby animate defaults to True
        assert win.chk_ruby_animate.isChecked() is True
        assert win.project["style_preset"]["ruby"]["animate"] is True

        # 5. Indicator direction dropdown offers rtl and ltr
        dirs = [win.combo_ind_direction.itemData(i) for i in range(win.combo_ind_direction.count())]
        assert dirs == ["rtl", "ltr"]

        win.txt_lyrics.setPlainText("[默认] 海阔天空")
        assert win._ensure_lines_for_tap()
        line = win.project["lines"][0]
        line["start_ms"] = 4000
        line["end_ms"] = 6000
        for idx, tok in enumerate(line["tokens"]):
            tok["start_ms"] = 4000 + idx * 500
            tok["end_ms"] = 4500 + idx * 500
            tok["ruby"] = tok.get("ruby") or f"r{idx}"

        win.chk_ruby_animate.setChecked(False)
        idx_rtl = win.combo_ind_direction.findData("rtl")
        win.combo_ind_direction.setCurrentIndex(idx_rtl)
        win._on_style_edited()

        assert win.project["style_preset"]["ruby"]["animate"] is False
        assert win.project["style_preset"]["indicator"]["direction"] == "rtl"

        ass = karaoke_pybridge.compile_ass(json.dumps(win.project))
        ruby_lines = [l for l in ass.splitlines() if ",KTV_Ruby," in l]
        assert ruby_lines and "\\kf" not in ruby_lines[0]

        # Smoke-render preview frames for both rtl/ltr and ruby animate on/off
        renderer = KaraokeFrameRenderer()
        for anim_val, ind_dir in ((True, "ltr"), (False, "rtl")):
            win.project["style_preset"]["ruby"]["animate"] = anim_val
            win.project["style_preset"]["indicator"]["direction"] = ind_dir
            win.project["style_preset"]["indicator"]["countdown_mode"] = "overlay_sweep"
            img = QImage(640, 360, QImage.Format.Format_RGBA8888)
            img.fill(Qt.GlobalColor.transparent)
            p = QPainter(img)
            renderer.render_to_painter(p, win.project, 2600, 640, 360)
            p.end()
    finally:
        win.close()


def test_zero_win32_precise_timer_warnings():
    app = QApplication.instance() or QApplication([])
    captured = []

    def _handler(_mode, _ctx, msg):
        if "registerTimer" in msg:
            captured.append(msg)

    prev = qInstallMessageHandler(_handler)
    win = KaraokeStudioWindow()
    try:
        win.show()
        app.processEvents()
        assert captured == []
    finally:
        qInstallMessageHandler(prev)
        win.close()


def test_studio_branded_message_and_input_dialogs(monkeypatch):
    from PySide6.QtWidgets import QDialog, QMessageBox
    from app.ui.theme import StudioInputDialog, StudioMessageBox

    app = QApplication.instance() or QApplication([])
    box = StudioMessageBox()
    try:
        assert isinstance(box, QMessageBox)
        assert not box.windowIcon().isNull()
        assert not box.iconPixmap().isNull()
        btn_ok = box.addButton(QMessageBox.StandardButton.Ok)
        btn_del = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(btn_ok)
        box.setIcon(QMessageBox.Icon.Warning)
        box._style_buttons()
        assert btn_ok.objectName() == "PrimaryBtn"
        assert btn_del.objectName() == "DangerBtn"
        assert not box.iconPixmap().isNull()
    finally:
        box.close()

    # Static helpers route cleanly through StudioMessageBox
    monkeypatch.setattr(StudioMessageBox, "exec", lambda self: int(QMessageBox.StandardButton.Yes))
    assert StudioMessageBox.question(None, "Confirm", "Save?") == QMessageBox.StandardButton.Yes
    monkeypatch.setattr(StudioMessageBox, "exec", lambda self: int(QMessageBox.StandardButton.Ok))
    assert StudioMessageBox.information(None, "Done", "Saved") == QMessageBox.StandardButton.Ok
    assert StudioMessageBox.warning(None, "Warn", "Careful") == QMessageBox.StandardButton.Ok
    assert StudioMessageBox.critical(None, "Error", "Failed") == QMessageBox.StandardButton.Ok

    dlg = StudioInputDialog(None, "Save Preset", "Name:", text="My Preset")
    try:
        assert not dlg.windowIcon().isNull()
        assert dlg.btn_ok.objectName() == "PrimaryBtn"
        assert dlg.edit.text() == "My Preset"
    finally:
        dlg.close()

    monkeypatch.setattr(StudioInputDialog, "exec", lambda self: int(QDialog.DialogCode.Accepted))
    text_out, ok_out = StudioInputDialog.get_text(None, "Title", "Prompt:", text="Custom")
    assert ok_out is True and text_out == "Custom"


def test_preview_and_timeline_frame_caching(tmp_path: Path):
    import numpy as np
    from app.ui.karaoke_preview_widget import KaraokePreviewWidget
    from app.ui.timeline_widget import LyricsTimelineWidget

    app = QApplication.instance() or QApplication([])

    # 1. Timeline reuses static background pixmap across playhead updates
    tl = LyricsTimelineWidget()
    tl.resize(800, 260)
    samples = np.sin(np.linspace(0, 40, 16000)).astype(np.float32).tolist()
    tl.set_mix_samples(samples, 16000, 10000)
    tl.grab()
    cached_pm = tl._bg_layer_pixmap
    assert cached_pm is not None
    tl.set_playhead_ms(1200)
    tl.grab()
    assert tl._bg_layer_pixmap is cached_pm

    # 2. Preview caches scaled background QPixmap across repeated playhead ticks
    bg_img_path = tmp_path / "stage_bg.png"
    src_img = QImage(320, 180, QImage.Format.Format_RGBA8888)
    src_img.fill(Qt.GlobalColor.darkBlue)
    src_img.save(str(bg_img_path), "PNG")

    prev = KaraokePreviewWidget()
    prev.resize(480, 270)
    prev.set_project(
        {
            "title": "Test",
            "artist": "A",
            "background_media_path": str(bg_img_path),
            "style_preset": {"video_width": 1920, "video_height": 1080},
            "lines": [],
        }
    )
    prev.grab()
    scaled_pm = prev._bg_scaled_pixmap
    assert scaled_pm is not None
    prev.set_playhead_ms(500)
    prev.grab()
    assert prev._bg_scaled_pixmap is scaled_pm

    # 3. Preview defers frame.toImage() out of _on_video_frame until paint/fetch
    vid_file = tmp_path / "dummy.mp4"
    vid_file.write_bytes(b"\x00" * 32)
    prev.set_project(
        {
            "title": "Test",
            "background_media_path": str(vid_file),
            "style_preset": {"video_width": 1920, "video_height": 1080},
            "lines": [],
        }
    )
    prev.set_playing(True)
    to_img_calls = []

    class _DummyFrame:
        def isValid(self):
            return True

        def toImage(self):
            to_img_calls.append(1)
            im = QImage(320, 180, QImage.Format.Format_RGBA8888)
            im.fill(Qt.GlobalColor.darkRed)
            return im

    prev._on_video_frame(_DummyFrame())
    assert to_img_calls == []
    prev.grab()
    assert len(to_img_calls) == 1
    live_pm = prev._live_video_pixmap
    assert live_pm is not None
    # Subsequent lyric playhead tick reuses cached scaled video QPixmap without calling toImage()
    prev.set_playhead_ms(750)
    prev.grab()
    assert len(to_img_calls) == 1
    assert prev._live_video_pixmap is live_pm


def test_idle_video_no_repeated_seek_or_decode_loop(tmp_path: Path):
    import subprocess
    import time
    from PySide6.QtWidgets import QApplication
    from ai_worker.platform_utils import resolve_binary
    from app.ui.main_window import HAS_MULTIMEDIA, KaraokeStudioWindow

    ffmpeg = resolve_binary("ffmpeg")
    if not HAS_MULTIMEDIA or not ffmpeg:
        return

    mp4 = tmp_path / "idle_probe_1080p.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=640x360:r=24:d=2",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo:d=2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    win.show()
    app.processEvents()
    try:
        counts = {"setpos": 0, "frames": 0}
        orig_setpos = win._media_player.setPosition

        def _spy_setpos(pos):
            counts["setpos"] += 1
            return orig_setpos(pos)

        win._media_player.setPosition = _spy_setpos
        if win.preview_widget.video_sink is not None:
            win.preview_widget.video_sink.videoFrameChanged.connect(
                lambda _f: counts.__setitem__("frames", counts["frames"] + 1)
            )

        win.import_media_file(str(mp4), background=False)
        # Allow initial media load + one-shot prime to settle
        t_settle = time.perf_counter()
        while time.perf_counter() - t_settle < 0.7:
            app.processEvents()
            time.sleep(0.01)

        base_setpos = counts["setpos"]
        base_frames = counts["frames"]
        t_idle = time.perf_counter()
        while time.perf_counter() - t_idle < 1.2:
            app.processEvents()
            time.sleep(0.01)

        assert counts["setpos"] - base_setpos == 0
        assert counts["frames"] - base_frames <= 1
    finally:
        win.close()


def test_renderer_layer_cache_lru_memory_budget_and_shared_wipe_work():
    from PySide6.QtGui import QImage, QPainter
    from app.presets import BUILTIN_STYLE_PRESETS
    from app.ui.karaoke_preview_widget import KaraokeFrameRenderer

    renderer = KaraokeFrameRenderer()
    style = dict(BUILTIN_STYLE_PRESETS["classic_ktv_dual_blue_gold"])
    img = QImage(1920, 1080, QImage.Format.Format_RGBA8888)

    lines = []
    for i in range(28):
        s_ms = i * 1000
        lines.append(
            {
                "line_id": f"L{i + 1}",
                "start_ms": s_ms,
                "end_ms": s_ms + 900,
                "pre_roll_ms": 0,
                "post_roll_ms": 0,
                "role": "default",
                "layout_slot": "upper_left",
                "tokens": [
                    {
                        "token_id": f"T{i + 1}",
                        "text": f"测试歌词第{i + 1}行性能",
                        "ruby": "ce shi",
                        "lang": "zh",
                        "start_ms": s_ms,
                        "end_ms": s_ms + 850,
                    }
                ],
            }
        )
    proj = {"style_preset": style, "lines": lines}

    painter = QPainter(img)
    try:
        for i in range(28):
            renderer.render_to_painter(painter, proj, i * 1000 + 350, 1920, 1080, draw_guides=False)
    finally:
        painter.end()

    assert 1 <= len(renderer._line_layer_cache) <= renderer._MAX_LAYER_CACHE_ENTRIES
    assert renderer._line_layer_cache_bytes <= renderer._MAX_LAYER_CACHE_BYTES
    for entry in renderer._line_layer_cache.values():
        assert "wipe_work" not in entry
    assert renderer._shared_wipe_work is not None

    renderer.clear_cache()
    assert len(renderer._line_layer_cache) == 0
    assert renderer._line_layer_cache_bytes == 0
    assert renderer._shared_wipe_work is None


def test_ai_pipeline_unloads_onnx_sessions_after_completion(tmp_path: Path):
    import numpy as np
    import soundfile as sf
    from ai_worker.model_manager import BUILTIN_MODEL_CATALOG
    from ai_worker.pipeline import KaraokeAIPipeline

    models_dir = tmp_path / "models"
    pipeline = KaraokeAIPipeline(models_dir=models_dir)
    for spec in BUILTIN_MODEL_CATALOG:
        pipeline.model_manager.provision_verified_local_weights(spec.model_id)

    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    wav_data = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    wav_path = tmp_path / "song.wav"
    sf.write(str(wav_path), wav_data, sr)

    res = pipeline.process_song(
        audio_path=wav_path,
        lyrics_text="测试歌声释放内存",
        cache_dir=tmp_path / "cache",
        enable_vocal_separation=True,
    )
    assert len(res.get("lines") or []) == 1
    assert pipeline.last_backends["separator"].startswith("ks_neural:")
    assert pipeline.last_backends["aligner"]
    assert pipeline.separator._session_host.is_loaded is False
    assert pipeline.aligner._session_host.is_loaded is False
    assert pipeline.aligner._global_session_host.is_loaded is False
    assert pipeline.asr._session_host.is_loaded is False


def test_timeline_video_eye_and_audio_sound_toggles(tmp_path: Path):
    import numpy as np
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QMouseEvent
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import KaraokeStudioWindow

    app = QApplication.instance() or QApplication([])

    bg_png = tmp_path / "bg_cyan.png"
    bg_img = QImage(320, 180, QImage.Format.Format_ARGB32)
    bg_img.fill(QColor("#38BDF8"))
    assert bg_img.save(str(bg_png))

    win = KaraokeStudioWindow()
    try:
        win.resize(1200, 760)
        win.show()
        win.project["background_media_path"] = str(bg_png)
        win.project["lines"] = [
            {
                "line_id": "L001",
                "role": "default",
                "layout_slot": "auto",
                "start_ms": 1000,
                "end_ms": 3000,
                "pre_roll_ms": 200,
                "post_roll_ms": 200,
                "countdown_dots": False,
                "translation_text": None,
                "tokens": [
                    {
                        "token_id": "T001",
                        "text": "测",
                        "ruby": None,
                        "lang": "zh",
                        "start_ms": 1000,
                        "end_ms": 3000,
                        "confidence": 1.0,
                        "status": "verified",
                        "review_reason": None,
                        "sub_curves": [],
                    }
                ],
            }
        ]
        win.timeline_widget.set_project(win.project)
        win.timeline_widget.set_precomputed_audio_visuals(
            10000,
            source="mix",
            buckets=[(-0.5, 0.5, 0.35)] * 120,
        )
        win.preview_widget.set_project(win.project)
        app.processEvents()

        tl = win.timeline_widget
        assert tl.video_enabled is True
        assert tl.audio_enabled is True
        assert win._video_enabled is True
        assert win._audio_enabled is True
        assert win.preview_widget._video_enabled is True

        # Helper to simulate a left-click on a timeline QRectF hitbox
        def _click_rect_center(rect):
            assert rect is not None
            pt = QPointF(rect.center())
            ev_press = QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                pt,
                pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            ev_rel = QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                pt,
                pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            tl.mousePressEvent(ev_press)
            tl.mouseReleaseEvent(ev_rel)
            app.processEvents()

        def _grab_preview_arr() -> np.ndarray:
            qimg = win.preview_widget.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            buf = qimg.constBits()
            arr = np.frombuffer(buf, dtype=np.uint8, count=qimg.sizeInBytes())
            return arr.reshape((qimg.height(), qimg.width(), 4)).copy()

        arr_on = _grab_preview_arr()
        # Bright #38BDF8 background pixels (with stage dim overlay alpha=60 -> ~45, 147, 193) must be visible
        cyan_mask_on = (arr_on[:, :, 0] < 80) & (arr_on[:, :, 1] > 125) & (arr_on[:, :, 2] > 170)
        assert int(np.count_nonzero(cyan_mask_on)) > 5000

        # Click Eye toggle -> disable video
        _click_rect_center(tl._video_toggle_rect())
        assert tl.video_enabled is False
        assert win._video_enabled is False
        assert win.preview_widget._video_enabled is False

        arr_off = _grab_preview_arr()
        cyan_mask_off = (arr_off[:, :, 0] < 80) & (arr_off[:, :, 1] > 125) & (arr_off[:, :, 2] > 170)
        assert int(np.count_nonzero(cyan_mask_off)) == 0

        # Click Eye toggle again -> re-enable video
        _click_rect_center(tl._video_toggle_rect())
        assert tl.video_enabled is True
        assert win._video_enabled is True
        assert win.preview_widget._video_enabled is True
        arr_re = _grab_preview_arr()
        cyan_mask_re = (arr_re[:, :, 0] < 80) & (arr_re[:, :, 1] > 125) & (arr_re[:, :, 2] > 170)
        assert int(np.count_nonzero(cyan_mask_re)) > 5000

        # Click Sound toggle -> mute audio
        _click_rect_center(tl._audio_toggle_rect())
        assert tl.audio_enabled is False
        assert win._audio_enabled is False
        if win._audio_output is not None:
            assert win._audio_output.isMuted() is True

        win._is_playing = True
        win._playhead_ms = 2000
        win._update_transport_readout()
        assert win.audio_meter._left == 0.0
        assert win.audio_meter._right == 0.0
        win._is_playing = False

        # Click Sound toggle again -> unmute audio
        _click_rect_center(tl._audio_toggle_rect())
        assert tl.audio_enabled is True
        assert win._audio_enabled is True
        if win._audio_output is not None:
            assert win._audio_output.isMuted() is False

        # When timeline is locked, clicking toggles is ignored
        tl.set_locked(True)
        _click_rect_center(tl._video_toggle_rect())
        _click_rect_center(tl._audio_toggle_rect())
        assert tl.video_enabled is True
        assert tl.audio_enabled is True
        tl.set_locked(False)

        # Disable both, then _new_project() resets both back to True
        _click_rect_center(tl._video_toggle_rect())
        _click_rect_center(tl._audio_toggle_rect())
        assert tl.video_enabled is False and tl.audio_enabled is False
        win._new_project()
        assert tl.video_enabled is True
        assert tl.audio_enabled is True
        assert win._video_enabled is True
        assert win._audio_enabled is True
        assert win.preview_widget._video_enabled is True
    finally:
        win.close()


def test_audio_output_follows_system_default_device_changes(monkeypatch):
    from PySide6.QtCore import QEvent
    from PySide6.QtMultimedia import QAudioDevice, QMediaDevices
    from PySide6.QtWidgets import QApplication
    import app.ui.main_window as mw_mod

    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        assert mw_mod.HAS_MULTIMEDIA
        assert win._media_devices is not None
        assert win._audio_output is not None

        real_outputs = [d for d in QMediaDevices.audioOutputs() if not d.isNull()]
        if len(real_outputs) >= 2:
            cur_id = bytes(win._audio_output.device().id())
            dev_a = next((d for d in real_outputs if bytes(d.id()) == cur_id), real_outputs[0])
            dev_b = next((d for d in real_outputs if bytes(d.id()) != bytes(dev_a.id())), real_outputs[1])

            state = {"dev": dev_a}
            set_calls: list[bytes] = []
            orig_set_device = win._audio_output.setDevice

            class _PatchedMediaDevices:
                @staticmethod
                def defaultAudioOutput():
                    return state["dev"]

            monkeypatch.setattr(mw_mod, "QMediaDevices", _PatchedMediaDevices)
            monkeypatch.setattr(
                win._audio_output,
                "setDevice",
                lambda dev: (set_calls.append(bytes(dev.id())), orig_set_device(dev)),
            )

            # 1. Same device -> no redundant setDevice call
            assert win._sync_default_audio_output() is False
            assert set_calls == []

            # 2. Mute audio, then switch OS default output & emit audioOutputsChanged
            win.timeline_widget.set_audio_enabled(False, emit=True)
            assert win._audio_output.isMuted() is True
            state["dev"] = dev_b
            win._media_devices.audioOutputsChanged.emit()
            app.processEvents()
            assert len(set_calls) == 1
            assert bytes(win._audio_output.device().id()) == bytes(dev_b.id())
            assert win._audio_output.isMuted() is True

            # 3. Switch back via window ActivationChange event (returning from Windows Sound Settings)
            state["dev"] = dev_a
            monkeypatch.setattr(win, "isActiveWindow", lambda: True)
            win.changeEvent(QEvent(QEvent.Type.ActivationChange))
            assert len(set_calls) == 2
            assert bytes(win._audio_output.device().id()) == bytes(dev_a.id())
            assert win._audio_output.isMuted() is True
        else:
            class _FakeDev:
                def __init__(self, dev_id: bytes):
                    self._id = dev_id

                def isNull(self) -> bool:
                    return False

                def id(self) -> bytes:
                    return self._id

            dev_a = _FakeDev(b"dev_a")
            dev_b = _FakeDev(b"dev_b")
            state = {"dev": dev_a}
            set_calls = []

            class _FakeAudioOutput:
                def __init__(self):
                    self._dev = dev_a
                    self._muted = False

                def device(self):
                    return self._dev

                def setDevice(self, dev):
                    set_calls.append(bytes(dev.id()))
                    self._dev = dev

                def setMuted(self, muted: bool):
                    self._muted = bool(muted)

                def isMuted(self) -> bool:
                    return self._muted

            class _FakeMediaDevices:
                @staticmethod
                def defaultAudioOutput():
                    return state["dev"]

            fake_ao = _FakeAudioOutput()
            monkeypatch.setattr(win, "_audio_output", fake_ao)
            monkeypatch.setattr(mw_mod, "QMediaDevices", _FakeMediaDevices)

            assert win._sync_default_audio_output() is False
            assert set_calls == []

            win.timeline_widget.set_audio_enabled(False, emit=True)
            state["dev"] = dev_b
            win._media_devices.audioOutputsChanged.emit()
            app.processEvents()
            assert len(set_calls) == 1
            assert fake_ao.device().id() == b"dev_b"
            assert fake_ao.isMuted() is True

            state["dev"] = dev_a
            monkeypatch.setattr(win, "isActiveWindow", lambda: True)
            win.changeEvent(QEvent(QEvent.Type.ActivationChange))
            assert len(set_calls) == 2
            assert fake_ao.device().id() == b"dev_a"
            assert fake_ao.isMuted() is True
    finally:
        win.close()


def test_media_library_panel_no_horizontal_clipping_with_long_filenames(tmp_path: Path):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import KaraokeStudioWindow

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        win.resize(1440, 860)
        win.show()
        import numpy as np
        import soundfile as sf

        long_media = tmp_path / "Adele - Someone Like You (Official Music Video).wav"
        sf.write(str(long_media), np.zeros((4410, 2), dtype=np.float32), 44100)
        win.project["audio_path"] = str(long_media)
        win.project["vocal_stem_path"] = r"C:\Temp\Adele - Someone Like You (Official Music Video)_0274b9f3a1c2d4e5_vocals.wav"
        win.project["instrumental_audio_path"] = r"C:\Temp\Adele - Someone Like You (Official Music Video)_6fee439a00112233_inst.wav"
        win.lbl_audio_path.setText(str(long_media))
        win.ed_title.setText("Adele - Someone Like You (Official Music Video)")
        win.ed_artist.setText("Adele")
        win.txt_lyrics.setPlainText(
            "I heard that you're settled down\nThat you found a girl and you're married now"
        )
        win._switch_workflow("sync")
        win.left_dock_tabs.setCurrentIndex(0)
        win._update_media_status_banner()

        widgets_to_check = (
            win.lbl_media_status,
            win.btn_left_import,
            win.primary_asset_card,
            win.media_filename,
            win.lbl_vocal_stem_val,
            win.lbl_inst_stem_val,
            win.txt_lyrics,
            win.btn_ai_align,
            win.btn_ai_more,
        )

        for lang in ("zh", "zh-TW", "en"):
            win.set_language(lang)
            app.processEvents()
            dock_w = win.left_dock_tabs.width()
            assert dock_w >= 220
            assert win._media_content.width() <= dock_w + 2
            for widget in widgets_to_check:
                assert widget.isVisible(), f"{widget!r} should be visible in Media Workbench ({lang})"
                assert widget.width() >= 24, (
                    f"{lang}: {widget.objectName() or type(widget).__name__} collapsed to width {widget.width()}"
                )
                right_x = widget.mapTo(win.left_dock_tabs, QPoint(widget.width(), 0)).x()
                assert right_x <= dock_w + 1, (
                    f"{lang}: {widget.objectName() or type(widget).__name__} overflows left_dock_tabs "
                    f"({right_x} > {dock_w})"
                )
    finally:
        win.close()


def test_taiwan_ktv_red_white_kai_preset_render_and_persistence(tmp_path: Path):
    import json
    import numpy as np
    import karaoke_pybridge
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication
    from app.presets import BUILTIN_STYLE_PRESETS, normalize_style_preset
    from app.ui.karaoke_preview_widget import KaraokeFrameRenderer
    from app.ui.main_window import KaraokeStudioWindow

    raw_preset = BUILTIN_STYLE_PRESETS["taiwan_ktv_red_white_kai"]
    norm = normalize_style_preset(raw_preset)
    assert norm["font_family"] == "KaiTi"
    assert norm["sung_color"] == "#F0220C"
    assert norm["unsung_color"] == "#FFFFFF"
    assert norm["stroke_color"] == "#000000"
    assert norm["sung_stroke_color"] == "#FFFFFF"
    assert norm["wipe_style"] == "hard_clip"
    assert norm["glow_radius"] == 0.0
    assert norm["leading_glow"] is False
    assert norm["particle_sparkles"] is False

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        idx = win.preset_combo.findData("taiwan_ktv_red_white_kai")
        assert idx >= 0
        win.preset_combo.setCurrentIndex(idx)
        app.processEvents()

        assert win.chk_sung_stroke.isChecked() is True
        assert win.ed_sung_stroke_col.text().strip().upper() == "#FFFFFF"
        assert win.wipe_style_combo.currentData() == "hard_clip"
        assert win.project["style_preset"]["sung_stroke_color"] == "#FFFFFF"

        # Toggle sung outline off -> persists empty string; toggle back on -> restores "#FFFFFF"
        win.chk_sung_stroke.setChecked(False)
        app.processEvents()
        assert win.project["style_preset"]["sung_stroke_color"] == ""
        win.chk_sung_stroke.setChecked(True)
        app.processEvents()
        assert win.project["style_preset"]["sung_stroke_color"] == "#FFFFFF"

        # Render mid-wipe frame and inspect pixels on sung left half vs unsung right half
        chars = list("每個人的嘴裡")
        line = {
            "line_id": "L001",
            "role": "default",
            "layout_slot": "auto",
            "start_ms": 1000,
            "end_ms": 3400,
            "countdown_dots": False,
            "translation_text": None,
            "tokens": [
                {
                    "token_id": f"T{i + 1}",
                    "text": ch,
                    "ruby": None,
                    "lang": "zh",
                    "start_ms": 1000 + i * 400,
                    "end_ms": 1400 + i * 400,
                    "confidence": 0.95,
                    "status": "verified",
                    "review_reason": None,
                    "sub_curves": [],
                }
                for i, ch in enumerate(chars)
            ],
        }
        proj = json.loads(karaoke_pybridge.default_project_json())
        proj["style_preset"] = normalize_style_preset(raw_preset)
        proj["style_preset"]["timing"]["offset_ms"] = 0
        proj["lines"] = [line]

        renderer = KaraokeFrameRenderer()
        img = renderer.render_rgba_image(proj, 2400, 1920, 1080).convertToFormat(QImage.Format_RGBA8888)
        w, h = img.width(), img.height()
        bpl = img.bytesPerLine()
        arr = np.frombuffer(bytes(img.constBits()), dtype=np.uint8).reshape(h, bpl)[:, : w * 4].reshape(h, w, 4)

        ys, xs = np.where(arr[:, :, 3] > 200)
        assert len(xs) > 500
        mid_x = int(xs.min() + (xs.max() - xs.min()) * 0.55)

        left_slice = arr[:, :mid_x, :]
        right_slice = arr[:, mid_x + 40 :, :]

        sung_red_px = ((left_slice[:, :, 0] > 210) & (left_slice[:, :, 1] < 60) & (left_slice[:, :, 2] < 50) & (left_slice[:, :, 3] > 200)).sum()
        sung_white_px = ((left_slice[:, :, 0] > 235) & (left_slice[:, :, 1] > 235) & (left_slice[:, :, 2] > 235) & (left_slice[:, :, 3] > 200)).sum()
        unsung_red_px = ((right_slice[:, :, 0] > 210) & (right_slice[:, :, 1] < 60) & (right_slice[:, :, 2] < 50) & (right_slice[:, :, 3] > 200)).sum()
        unsung_white_px = ((right_slice[:, :, 0] > 235) & (right_slice[:, :, 1] > 235) & (right_slice[:, :, 2] > 235) & (right_slice[:, :, 3] > 200)).sum()
        unsung_black_px = ((right_slice[:, :, 0] < 25) & (right_slice[:, :, 1] < 25) & (right_slice[:, :, 2] < 25) & (right_slice[:, :, 3] > 200)).sum()

        assert sung_red_px > 200
        assert sung_white_px > 200
        assert unsung_red_px == 0
        assert unsung_white_px > 200
        assert unsung_black_px > 200

        # Rust PyProjectDatabase save + reopen preserves sung_stroke_color
        db_file = tmp_path / "ktv_preset_roundtrip.kproj"
        db = karaoke_pybridge.PyProjectDatabase(str(db_file))
        db.save_project(json.dumps(proj, ensure_ascii=False))
        del db
        db2 = karaoke_pybridge.PyProjectDatabase(str(db_file))
        reloaded = json.loads(db2.load_project())
        assert reloaded["style_preset"]["preset_id"] == "taiwan_ktv_red_white_kai"
        assert reloaded["style_preset"]["sung_stroke_color"] == "#FFFFFF"
        assert reloaded["style_preset"]["stroke_color"] == "#000000"
    finally:
        win.close()


def test_indicator_default_rtl_and_preview_true_video_colors(tmp_path: Path):
    import json
    import karaoke_pybridge
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtWidgets import QApplication
    from app.presets import DEFAULT_INDICATOR_STYLE, normalize_style_preset
    from app.ui.karaoke_preview_widget import KaraokePreviewWidget
    from app.ui.main_window import KaraokeStudioWindow

    # 1. Default indicator direction is rtl across Python presets & Rust default JSON
    assert DEFAULT_INDICATOR_STYLE["direction"] == "rtl"
    assert normalize_style_preset({})["indicator"]["direction"] == "rtl"
    rust_default = json.loads(karaoke_pybridge.default_project_json())
    assert rust_default["style_preset"]["indicator"]["direction"] == "rtl"

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        assert win.combo_ind_direction.currentData() == "rtl"
    finally:
        win.close()

    # 2. Preview widget renders video/background at true original color brightness without dark dimming scrim
    bg_file = tmp_path / "bright_ref.png"
    ref_img = QImage(320, 180, QImage.Format.Format_RGBA8888)
    ref_img.fill(QColor(240, 160, 80))
    assert ref_img.save(str(bg_file))

    widget = KaraokePreviewWidget()
    try:
        widget.resize(640, 360)
        proj = json.loads(karaoke_pybridge.default_project_json())
        proj["background_media_path"] = str(bg_file)
        # Include a line positioned at later time so onboarding card isn't drawn over center
        proj["lines"] = [
            {
                "line_id": "L001",
                "role": "default",
                "layout_slot": "auto",
                "start_ms": 10000,
                "end_ms": 12000,
                "countdown_dots": False,
                "translation_text": None,
                "tokens": [
                    {
                        "token_id": "T001",
                        "text": "歌",
                        "ruby": None,
                        "lang": "zh",
                        "start_ms": 10000,
                        "end_ms": 12000,
                        "confidence": 1.0,
                        "status": "verified",
                        "review_reason": None,
                        "sub_curves": [],
                    }
                ],
            }
        ]
        widget.set_project(proj)
        widget.set_playhead_ms(0)
        rendered = widget.grab().toImage()
        center_px = rendered.pixelColor(rendered.width() // 2, rendered.height() // 2)
        assert abs(center_px.red() - 240) <= 3
        assert abs(center_px.green() - 160) <= 3
        assert abs(center_px.blue() - 80) <= 3
    finally:
        widget.close()


