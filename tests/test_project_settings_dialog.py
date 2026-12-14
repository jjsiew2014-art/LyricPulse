from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.ui.main_window import KaraokeStudioWindow
from app.ui.project_settings_dialog import ProjectSettingsDialog


def _app() -> QApplication:
    return QApplication.instance() or QApplication(sys.argv[:1])


def test_project_settings_two_column_layout_save_and_cancel(tmp_path: Path, monkeypatch) -> None:
    import app.ui.project_settings_dialog as psd

    monkeypatch.setattr(psd, "_theme_settings_file_path", lambda *_a, **_k: tmp_path / "settings.json")
    app = _app()
    win = KaraokeStudioWindow()
    win.project["audio_path"] = str(tmp_path / "missing_main.wav")
    real = tmp_path / "vocal.wav"
    real.write_bytes(b"x")
    win.project["vocal_stem_path"] = str(real)
    dlg = ProjectSettingsDialog(win)
    try:
        app.processEvents()
        assert dlg.windowTitle() == "项目设置 — LyricPulse"
        assert len(dlg._nav_buttons) == 4 and dlg.stack.count() == 4
        assert dlg._nav_buttons[0].isChecked()
        dlg._select_page(2)
        assert dlg.stack.currentIndex() == 2 and dlg._nav_buttons[2].isChecked()

        # media list: filename only, full path in tooltip, missing flagged
        names = {k: n for k, _r, n, _s in dlg._media_rows}
        assert names["vocal_stem_path"].toolTip() == str(real)
        assert "\\" not in names["vocal_stem_path"].text() and "C:" not in names["vocal_stem_path"].text()
        assert dlg.lbl_media_summary.property("state") == "bad"

        # canvas preset <-> size sync
        dlg.combo_res.setCurrentIndex(1)
        assert (dlg.sp_width.value(), dlg.sp_height.value()) == (3840, 2160)
        dlg.sp_width.setValue(1000)
        assert dlg.combo_res.currentData() is None

        # bpm steppers
        dlg.sp_bpm.setValue(100.0)
        dlg.btn_bpm_plus.click()
        assert dlg.sp_bpm.value() == 101.0

        dlg.ed_title.setText("T2")
        dlg.chk_autosave.setChecked(True)
        dlg.sp_backups.setValue(7)
        dlg.chk_safe.setChecked(True)
        dlg.ed_notes.setPlainText("hello")
        dlg._apply_and_accept()
        assert win.project["title"] == "T2"
        assert win.project["style_preset"]["video_width"] == 1000
        assert win.project["project_settings"]["notes"] == "hello"
        assert win.chk_safe_guide.isChecked()
        assert psd.load_autosave_settings()["autosave_enabled"] is True
        assert psd.load_autosave_settings()["autosave_max_backups"] == 7

        # cancel discards
        dlg2 = ProjectSettingsDialog(win)
        dlg2.ed_title.setText("discarded")
        dlg2.reject()
        assert win.project["title"] == "T2"
        dlg2.deleteLater()
    finally:
        win._autosave_timer.stop()
        win.close()
        dlg.deleteLater()


def test_project_settings_relink_applies_only_on_save(tmp_path: Path, monkeypatch) -> None:
    import app.ui.project_settings_dialog as psd

    monkeypatch.setattr(psd, "_theme_settings_file_path", lambda *_a, **_k: tmp_path / "settings.json")
    app = _app()
    win = KaraokeStudioWindow()
    new_file = tmp_path / "inst.wav"
    new_file.write_bytes(b"x")
    monkeypatch.setattr(psd.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(new_file), "")))
    dlg = ProjectSettingsDialog(win)
    try:
        dlg._relink_media("instrumental_audio_path")
        assert not win.project.get("instrumental_audio_path")
        dlg._apply_and_accept()
        assert win.project["instrumental_audio_path"] == str(new_file)
        assert win.ed_inst_audio.text() == str(new_file)
    finally:
        win._autosave_timer.stop()
        win.close()
        dlg.deleteLater()


def test_project_settings_follows_active_theme() -> None:
    from app.ui.project_settings_dialog import _build_ps_qss
    from app.ui.theme import THEME_REGISTRY, apply_theme_tokens

    _app()
    win = KaraokeStudioWindow()
    try:
        apply_theme_tokens("crimson")
        win.ui_theme = "crimson"
        dlg = ProjectSettingsDialog(win)
        try:
            qss = dlg.styleSheet()
            ps_qss = _build_ps_qss("crimson")
            crimson_hex = THEME_REGISTRY["crimson"].accent_primary
            blue_hex = THEME_REGISTRY["blue"].accent_primary
            assert crimson_hex in ps_qss
            assert crimson_hex in qss
            assert blue_hex not in qss
            assert "#4098FF" not in qss
            assert "45, 140, 255" not in ps_qss

            apply_theme_tokens("blue")
            dlg.apply_theme("blue")
            qss_blue = dlg.styleSheet()
            assert blue_hex in qss_blue
            assert crimson_hex not in qss_blue
        finally:
            dlg.deleteLater()
    finally:
        apply_theme_tokens("blue")
        win._autosave_timer.stop()
        win.close()
