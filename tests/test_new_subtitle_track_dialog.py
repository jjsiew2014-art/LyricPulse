from __future__ import annotations

import copy
import json
import os
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QRadioButton
import karaoke_pybridge
from ai_worker.media_io import parse_srt_or_lrc_lyrics
from app.subtitle_tracks import ensure_subtitle_tracks, subtitle_preview_project
from app.ui.new_subtitle_track_dialog import CreateSubtitleTrackDialog, read_subtitle_text
from app.ui.subtitle_sync_dialog import CreateSubtitleTrackDialog as PublicDialog
from app.ui.theme import StudioColors


def source_project():
    project = json.loads(karaoke_pybridge.default_project_json())
    def line(lid, text, start):
        return {"line_id": lid, "role": "male", "layout_slot": "upper_left",
                "start_ms": start, "end_ms": start+800, "pre_roll_ms": 0,
                "post_roll_ms": 0, "countdown_dots": False, "translation_text": None,
                "tokens": [{"token_id": lid+"_T1", "text": text, "ruby": "huan1", "lang": "zh",
                            "start_ms": start, "end_ms": start+800, "status": "verified",
                            "confidence": 0.9, "review_reason": None,
                            "sub_curves": [{"offset_ms": 0, "duration_ms": 800, "weight": 1.0}]}]}
    tracks = [
        {"track_id": "S1", "name": "字幕轨 1", "lines": [line("S1_L1", "欢", 1000)], "kind": "standard"},
        {"track_id": "S2", "name": "港式中文", "lines": [line("S2_L1", "歡", 2000), line("S2_L2", "迎", 4000)], "kind": "regional"},
    ]
    project.update(subtitle_tracks=tracks, active_subtitle_track_id="S1", activeSoloSubtitleTrackId="S1",
                   lines=copy.deepcopy(tracks[0]["lines"]), duration_ms=6000)
    ensure_subtitle_tracks(project)
    return project


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dialog(qt_app):
    project = source_project()
    dlg = CreateSubtitleTrackDialog(default_name="字幕轨 3", has_active_lines=True,
                                    subtitle_tracks=project["subtitle_tracks"], active_track_id="S1",
                                    active_line_count=1, ui_lang="zh")
    yield dlg
    dlg.close()
    qt_app.processEvents()


def test_public_import_localized_chrome_and_footer_order(dialog, qt_app):
    assert PublicDialog is CreateSubtitleTrackDialog
    dialog.show()
    qt_app.processEvents()
    assert dialog.windowTitle() == "新建字幕轨 — LyricPulse"
    assert dialog.btn_create.text() == "创建字幕轨"
    assert dialog.btn_cancel.text() == "取消"
    assert dialog.footer.height() == 52
    assert dialog.btn_cancel.mapTo(dialog.footer, dialog.btn_cancel.rect().topLeft()).x() < dialog.btn_create.mapTo(dialog.footer, dialog.btn_create.rect().topLeft()).x()
    assert not dialog.findChildren(QRadioButton)
    assert dialog.chk_auto_solo.isChecked()
    assert dialog.paste_microbar.height() == 28
    for label in dialog.findChildren(QLabel, "SubtitleFieldLabel"):
        assert label.width() == 80
        assert not label.text().endswith((":", "："))
    assert not dialog.btn_create.isEnabled()
    assert dialog.btn_create.toolTip()
    dialog.accept()
    assert dialog.isVisible()  # Programmatic/Enter acceptance cannot bypass empty validation.


def test_live_nonempty_line_counts_and_plain_inheritance(dialog):
    assert dialog.lbl_line_match.text() == "当前轨共 1 行"
    dialog.txt_paste.setPlainText("\n 欢 \n\n")
    assert dialog.input_line_count == 1
    assert "一致 ✓" in dialog.lbl_line_match.text()
    assert "#34A853" in dialog.lbl_line_match.styleSheet()
    assert dialog.btn_create.isEnabled()
    assert dialog.chk_inherit_timing.isChecked()
    dialog.txt_paste.setPlainText("欢\n迎\n")
    assert dialog.input_line_count == 2
    assert "当前轨 1 行" in dialog.lbl_line_match.text()
    assert "#F59E0B" in dialog.lbl_line_match.styleSheet()
    dialog.txt_paste.setPlainText(" \n\t")
    assert not dialog.btn_create.isEnabled()


@pytest.mark.parametrize("mode,kind", [("derive_ruby", "ruby_only"), ("derive_hant", "regional"),
                                      ("derive_hans", "regional"), ("derive_copy", "standard")])
def test_derivation_cards_sync_kind_source_and_keep_custom_names(dialog, qt_app, mode, kind):
    dialog.show()
    qt_app.processEvents()
    paste_height = dialog.height()
    dialog.combo_kind.setCurrentIndex(dialog.combo_kind.findData("translation"))
    dialog.txt_paste.setPlainText("粘贴草稿")
    dialog.btn_mode_derive.click()
    dialog.combo_source.setCurrentIndex(dialog.combo_source.findData("S2"))
    dialog.derivation_cards[mode].click()
    qt_app.processEvents()
    assert not dialog.txt_paste.isVisible()
    assert not dialog.paste_panel.isVisible()
    assert dialog.derive_panel.isVisible()
    assert dialog.height() < paste_height
    assert not dialog.combo_kind.isEnabled()
    assert dialog.combo_kind.currentData() == kind
    assert sum(c.isChecked() for c in dialog.derivation_cards.values()) == 1
    payload = dialog.result_payload()
    assert payload["mode"] == mode and payload["source_track_id"] == "S2"
    assert payload["kind"] == kind
    assert dialog.ed_name.text() != "字幕轨 3"
    dialog.ed_name.setText("我的自定义轨名")
    dialog.ed_name.textEdited.emit("我的自定义轨名")
    dialog.derivation_cards["derive_hans"].click()
    assert dialog.ed_name.text() == "我的自定义轨名"
    dialog.btn_mode_paste.click()
    qt_app.processEvents()
    assert dialog.txt_paste.isVisible()
    assert dialog.txt_paste.toPlainText() == "粘贴草稿"
    assert dialog.combo_kind.currentData() == "translation"
    assert dialog.ed_name.text() == "我的自定义轨名"


def test_empty_source_validation_and_inactive_source_can_still_derive(qt_app):
    project = source_project()
    project["subtitle_tracks"][0]["lines"] = []
    dlg = CreateSubtitleTrackDialog(default_name="字幕轨 3", has_active_lines=False,
                                    subtitle_tracks=project["subtitle_tracks"], active_track_id="S1", active_line_count=0)
    try:
        assert dlg.btn_mode_derive.isEnabled()
        dlg.set_mode("derive")
        assert not dlg.btn_create.isEnabled()
        dlg.combo_source.setCurrentIndex(dlg.combo_source.findData("S2"))
        assert dlg.btn_create.isEnabled()
        assert not dlg.chk_inherit_timing.isEnabled()
        assert "(2 行)" in dlg.combo_source.currentText()
    finally:
        dlg.close()


@pytest.mark.parametrize("suffix,content", [
    (".txt", "欢\n迎"),
    (".lrc", "[00:01.00]欢\n[00:02.00]迎"),
    (".elrc", "[00:01.00]<00:01.00>欢<00:01.40>迎<00:02.00>"),
    (".srt", "1\n00:00:01,000 --> 00:00:02,000\n欢迎\n"),
    (".ass", "[Events]\nDialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,{\\kf40}欢{\\kf60}迎\n"),
])
def test_import_passes_original_timestamp_markup_to_existing_parser(dialog, tmp_path, suffix, content):
    path = tmp_path / ("歌词"+suffix)
    path.write_text(content, encoding="utf-8", newline="")
    before = parse_srt_or_lrc_lyrics(content, suffix="")
    assert dialog.import_file(path)
    assert dialog.txt_paste.toPlainText() == content
    assert parse_srt_or_lrc_lyrics(dialog.result_payload()["raw_text"], suffix="") == before
    assert dialog.btn_create.isEnabled()


def test_import_encodings_fail_without_corrupting_draft(dialog, tmp_path, monkeypatch):
    text = "[00:01.00]欢迎"
    path = tmp_path / "UTF16.lrc"
    path.write_bytes(text.encode("utf-16"))
    assert read_subtitle_text(path) == text
    assert dialog.import_file(path)
    bad = tmp_path / "binary.txt"
    bad.write_bytes(b"\xff\x00invalid")
    warning = Mock()
    monkeypatch.setattr("app.ui.new_subtitle_track_dialog.QMessageBox.warning", warning)
    assert not dialog.import_file(bad)
    assert dialog.txt_paste.toPlainText() == text
    warning.assert_called_once()


@pytest.mark.parametrize("lang,title,create,cancel", [
    ("zh", "新建字幕轨 — LyricPulse", "创建字幕轨", "取消"),
    ("zh-TW", "新建字幕軌 — LyricPulse", "建立字幕軌", "取消"),
    ("en", "New Subtitle Track — LyricPulse", "Create track", "Cancel"),
])
def test_language_and_dynamic_theme(qt_app, monkeypatch, lang, title, create, cancel):
    dlg = CreateSubtitleTrackDialog(default_name="Track 2", ui_lang=lang)
    try:
        assert dlg.windowTitle() == title
        assert dlg.btn_create.text() == create and dlg.btn_cancel.text() == cancel
        monkeypatch.setattr(StudioColors, "ACCENT_PRIMARY", "#E65F42")
        dlg.apply_theme()
        assert "#E65F42" in dlg.styleSheet()
    finally:
        dlg.close()


@pytest.fixture
def window(qt_app, monkeypatch):
    from app.ui.main_window import KaraokeStudioWindow
    win = KaraokeStudioWindow()
    win._prompt_save_on_close = False
    win.project = source_project()
    monkeypatch.setattr(win, "_sync_project_to_db_quietly", Mock())
    monkeypatch.setattr(win, "_persist_project", Mock())
    win._refresh_views()
    yield win
    win._is_dirty = False
    win.close()
    qt_app.processEvents()


@pytest.mark.parametrize("auto_solo", [False, True])
def test_plain_creation_inherits_existing_timing_and_optional_solo(window, auto_solo):
    previous = copy.deepcopy(window.project["lines"])
    new = window.create_subtitle_track_from_text("新轨", "欢", inherit_timing=True, auto_solo=auto_solo)
    assert (new["lines"][0]["start_ms"], new["lines"][0]["end_ms"]) == (1000, 1800)
    assert window.project["subtitle_tracks"][0]["lines"] == previous
    expected = new["track_id"] if auto_solo else "S1"
    assert window.project["activeSoloSubtitleTrackId"] == expected
    assert window.timeline_widget.activeSoloSubtitleTrackId == expected
    assert subtitle_preview_project(window.project)["lines"] == (new["lines"] if auto_solo else previous)
    window._persist_project.assert_called_once_with("create_subtitle_track_from_text")


@pytest.mark.parametrize("mode", ["derive_ruby", "derive_hant", "derive_hans", "derive_copy"])
def test_nonactive_source_derivation_preserves_word_timing_and_enables_solo(window, mode):
    original = copy.deepcopy(window.project["subtitle_tracks"])
    new = window.derive_subtitle_track(mode, source_track_id="S2", name="派生测试", auto_solo=True)
    assert len(new["lines"]) == 2  # Chosen S2, not the one-line editing track S1.
    assert [(l["start_ms"], l["end_ms"]) for l in new["lines"]] == [(2000, 2800), (4000, 4800)]
    assert [l["tokens"][0]["sub_curves"] for l in new["lines"]] == [l["tokens"][0]["sub_curves"] for l in original[1]["lines"]]
    assert window.project["subtitle_tracks"][0]["lines"] == original[0]["lines"]
    assert window.project["subtitle_tracks"][1]["lines"] == original[1]["lines"]
    assert window.project["activeSoloSubtitleTrackId"] == new["track_id"]
    assert window.timeline_widget.activeSoloSubtitleTrackId == new["track_id"]
    assert subtitle_preview_project(window.project)["lines"] == new["lines"]
    if mode == "derive_ruby":
        assert new["lines"][0]["tokens"][0]["text"] == "huan1"
    if mode == "derive_hans":
        assert new["lines"][0]["tokens"][0]["text"] == "欢"
    window._persist_project.assert_called_once_with(f"subtitle_{mode}")


@pytest.mark.parametrize("mode", ["paste", "derive_hans"])
def test_modal_routes_selected_source_and_auto_solo_through_existing_handlers(window, monkeypatch, mode):
    payload = {"mode": mode, "name": "新建测试", "kind": "regional", "lang": "zh",
               "raw_text": "欢", "inherit_timing": True, "source_track_id": "S2", "auto_solo": False}
    fake = Mock()
    fake.exec.return_value = QDialog.DialogCode.Accepted
    fake.result_payload.return_value = payload
    constructor = Mock(return_value=fake)
    derive, create = Mock(), Mock()
    monkeypatch.setattr("app.ui.main_window.CreateSubtitleTrackDialog", constructor)
    monkeypatch.setattr(window, "derive_subtitle_track", derive)
    monkeypatch.setattr(window, "create_subtitle_track_from_text", create)
    window._open_create_subtitle_track_dialog()
    assert constructor.call_args.kwargs["active_line_count"] == 1
    if mode == "paste":
        create.assert_called_once_with("新建测试", "欢", kind="regional", lang="zh", inherit_timing=True, auto_solo=False)
        derive.assert_not_called()
    else:
        derive.assert_called_once_with("derive_hans", name="新建测试", lang_hint="zh", source_track_id="S2", auto_solo=False)
        create.assert_not_called()


def test_invalid_explicit_source_never_silently_uses_editing_track(window):
    original = copy.deepcopy(window.project["subtitle_tracks"])
    with pytest.raises(ValueError, match="Unknown subtitle source track"):
        window.derive_subtitle_track("derive_copy", source_track_id="missing")
    assert window.project["subtitle_tracks"] == original
    window._persist_project.assert_not_called()
