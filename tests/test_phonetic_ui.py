import json
from unittest.mock import Mock
import pytest
import karaoke_pybridge
from PySide6.QtWidgets import QApplication
from app.phonetics import normalize_phonetic_style
from app.ui.new_subtitle_track_dialog import CreateSubtitleTrackDialog
from app.ui.main_window import KaraokeStudioWindow
from app.ui.theme import InspectorRow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, monkeypatch):
    win = KaraokeStudioWindow()
    win._prompt_save_on_close = False
    win.ui_lang = "zh"
    win.project = json.loads(karaoke_pybridge.default_project_json())
    win.project["style_preset"]["ruby"] = normalize_phonetic_style()
    monkeypatch.setattr(win, "_persist_project", Mock())
    monkeypatch.setattr(win, "_sync_project_to_db_quietly", Mock())
    win._sync_style_controls_from_project()
    yield win
    win._is_dirty = False
    win.close()
    app.processEvents()


def test_scheme_options_are_exclusive_and_style_sync_does_not_emit_edits(window, monkeypatch):
    assert not window.chk_ruby_follow_font.isChecked()
    assert window.sp_ruby_letter_spacing.value() == 0.0
    assert window.chk_ruby_anti_collision.isChecked()
    signal = Mock()
    window.combo_phonetic_scheme.currentIndexChanged.connect(signal)
    window.project["style_preset"]["ruby"].update(scheme="bopomofo", bopomofo_layout="vertical_right")
    window._sync_style_controls_from_project()
    signal.assert_not_called()
    assert window.combo_phonetic_scheme.currentData() == "bopomofo"
    assert window.combo_pinyin_tones.isHidden()
    assert not window.combo_bopomofo_layout.isHidden()
    assert window.chk_jyutping_tones.isHidden()
    window.combo_phonetic_scheme.setCurrentIndex(window.combo_phonetic_scheme.findData("jyutping"))
    assert window.combo_bopomofo_layout.isHidden()
    assert not window.chk_jyutping_tones.isHidden()
    assert window.project["style_preset"]["ruby"]["scheme"] == "jyutping"


def test_stroke_follow_is_independent_of_color_follow(window):
    window.chk_ruby_follow_colors.setChecked(False)
    assert window.chk_ruby_follow_stroke.isChecked()
    assert window.ruby_unsung_stroke_row.isHidden()
    assert window.ruby_sung_stroke_row.isHidden()
    window.chk_ruby_follow_stroke.setChecked(False)
    assert not window.ruby_unsung_stroke_row.isHidden()
    assert not window.ruby_sung_stroke_row.isHidden()
    window.chk_ruby_sung_stroke.setChecked(True)
    window.ed_ruby_sung_stroke.setText("#FFFFFF")
    window._on_style_edited()
    cfg = window.project["style_preset"]["ruby"]
    assert not cfg["follow_main_color"] and not cfg["follow_main_stroke"]
    assert cfg["sung_stroke_enabled"] and cfg["sung_stroke_color"] == "#FFFFFF"
    assert window.ed_ruby_stroke.isEnabled()


def test_new_phonetic_rows_use_existing_strict_inspector_grid(window):
    rows = window.sec_ruby.findChildren(InspectorRow)
    assert rows
    for inspector in rows:
        assert inspector.LABEL_WIDTH == 92
        if inspector.label is not None:
            assert inspector.label.width() == 92
            assert inspector.label.text() and not inspector.label.text().endswith((":", "："))
    assert not window.lbl_phonetic_options.text().endswith((":", "："))
    assert not window.lbl_ruby_unsung_stroke.text().endswith((":", "："))


@pytest.mark.parametrize("scheme,track_name", [("pinyin", "汉语拼音轨"), ("bopomofo", "台湾注音轨"), ("jyutping", "粤语拼音轨")])
def test_derivation_dialog_pairs_track_kind_with_scheme_and_preserves_custom_name(app, scheme, track_name):
    dlg = CreateSubtitleTrackDialog(default_name="字幕轨 2", subtitle_tracks=[{"track_id": "S1", "name": "原轨", "lines": [{}]}],
                                    active_track_id="S1", active_line_count=1)
    try:
        dlg.set_mode("derive")
        dlg.combo_phonetic_scheme.setCurrentIndex(dlg.combo_phonetic_scheme.findData(scheme))
        assert dlg.result_payload()["phonetic_scheme"] == scheme
        assert dlg.combo_kind.currentData() == "ruby_only"
        assert track_name in dlg.ed_name.text()
        assert dlg.combo_lang.isHidden() and not dlg.combo_phonetic_scheme.isHidden()
        assert dlg.metadata_grid.rowCount() == 2
        dlg.ed_name.setText("自定义")
        dlg.ed_name.textEdited.emit("自定义")
        dlg.combo_phonetic_scheme.setCurrentIndex((dlg.combo_phonetic_scheme.currentIndex()+1)%3)
        assert dlg.ed_name.text() == "自定义"
        dlg.derivation_cards["derive_copy"].click()
        assert "phonetic_scheme" not in dlg.result_payload()
        assert dlg.combo_phonetic_scheme.isHidden() and not dlg.combo_lang.isHidden()
    finally:
        dlg.close()
