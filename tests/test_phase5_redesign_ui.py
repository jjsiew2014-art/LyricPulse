from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, qInstallMessageHandler
from PySide6.QtWidgets import QApplication, QCheckBox

from ai_worker.model_manager import ModelManager
from app.i18n import SUPPORTED_LANGUAGES, TRANSLATIONS, normalize_language, tr
from app.presets import CustomPresetStore
from app.ui.dialogs import KeyboardShortcutsDialog, ProjectSettingsDialog
from app.ui.karaoke_preview_widget import VideoRenderPipeline
from app.ui.main_window import KaraokeStudioWindow
from app.ui.model_manager_dialog import ModelManagerDialog
from app.ui.settings_dialog import SettingsDialog
from app.ui.theme import (
    DARK_STUDIO_QSS,
    DEFAULT_THEME_ID,
    THEME_REGISTRY,
    StudioColors,
    StudioToggleSwitch,
    ThemeSpec,
    app_logo_path,
    apply_theme_tokens,
    build_studio_qss,
    ensure_checkmark_asset,
    ensure_chevron_asset,
    get_theme,
    load_saved_theme_id,
    register_theme,
    ui_font_family,
)


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_design_system_and_localization_parity():
    assert set(SUPPORTED_LANGUAGES) == {"zh", "zh-TW", "en"}
    assert normalize_language("zh_CN") == "zh"
    assert normalize_language("zh-Hant") == "zh-TW"
    assert normalize_language("en_US") == "en"

    k_zh = set(TRANSLATIONS["zh"].keys())
    k_tw = set(TRANSLATIONS["zh-TW"].keys())
    k_en = set(TRANSLATIONS["en"].keys())
    assert k_zh == k_tw == k_en
    assert len(k_zh) >= 400

    assert DEFAULT_THEME_ID == "blue"
    assert StudioColors.MAIN_BG == "#0F0F11"
    assert StudioColors.PANEL_BG == "#18181B"
    assert StudioColors.ELEVATED_BG == "#232327"
    assert StudioColors.BORDER == "#2E2E34"
    assert StudioColors.ACCENT_PRIMARY == "#2D8CFF"
    assert StudioColors.TEXT_PRIMARY == "#E5E5EA"
    assert StudioColors.TEXT_SECONDARY == "#8E8E93"
    assert StudioColors.TEXT_MUTED == "#5A5A60"
    assert get_theme("crimson").accent_primary == "#C94A61"
    assert StudioColors.MAIN_BG in DARK_STUDIO_QSS
    assert ui_font_family()


def test_workspaces_dynamic_inspector_and_localization_switching():
    app = _ensure_app()
    win = KaraokeStudioWindow()
    win.show()
    app.processEvents()

    # Export and all dock/inspector tabs fit default startup layout without clipping
    for tw in (win.left_dock_tabs, win.inspector_tabs):
        for i in range(tw.count()):
            tw.setCurrentIndex(i)
            app.processEvents()
            page = tw.widget(i)
            inner = page.widget() if hasattr(page, "viewport") else page
            vp_w = page.viewport().width() if hasattr(page, "viewport") else page.width()
            vp_h = page.viewport().height() if hasattr(page, "viewport") else page.height()
            assert inner.minimumSizeHint().width() <= vp_w
            if tw is win.inspector_tabs and i == 0:
                # Consolidated Basic card is expanded by default inside a vertical scroll area
                assert page.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff
                win.sec_basic.set_expanded(False)
                app.processEvents()
                assert inner.sizeHint().height() <= vp_h
                win.sec_basic.set_expanded(True)
                app.processEvents()
            else:
                assert inner.height() <= vp_h

    # Load a sample lyric line directly
    win.txt_lyrics.setPlainText("[男] 测试卡拉OK逐字打点")
    assert win._ensure_lines_for_tap()
    win._seek_ms(1234)

    # 5-workspace switching preserves project & playhead while updating tabs/nav
    win._switch_workflow("lyrics")
    assert win.left_dock_tabs.currentIndex() == 1
    assert win._playhead_ms == 1234

    win._switch_workflow("timeline")
    assert win.left_dock_tabs.currentIndex() == 1
    assert win._playhead_ms == 1234

    win._switch_workflow("ai")
    assert win.left_dock_tabs.currentIndex() == 2
    assert win._playhead_ms == 1234

    win._switch_workflow("style")
    assert win.inspector_tabs.currentIndex() == 0
    assert win._playhead_ms == 1234

    win._switch_workflow("export")
    assert win.inspector_tabs.currentIndex() == 1
    assert win._playhead_ms == 1234

    win._switch_workflow("media")
    assert win.left_dock_tabs.currentIndex() == 0
    assert win._playhead_ms == 1234

    # Right inspector has 2 tabs (Style / Export); Batch Processing & Lyrics Properties tabs are removed.
    assert win.inspector_tabs.count() == 2
    assert not hasattr(win, "batch_table")
    assert not hasattr(win, "btn_batch_add")
    win._switch_workflow("style")
    app.processEvents()
    assert win.preset_combo.width() >= 120
    assert win.wipe_style_combo.width() >= 120
    assert win.layout_combo.width() >= 120
    assert win.font_combo.width() >= 120
    win.preset_combo.setCurrentIndex(1)
    app.processEvents()
    assert win.project["style_preset"]["preset_id"] == win.preset_combo.currentData()

    # Top header bar & all header buttons are removed; File/Edit/Project/Console/Settings live in Menu Bar.
    assert not hasattr(win, "_workspace_buttons")
    assert not hasattr(win, "app_header")
    assert not hasattr(win, "_mode_tab_buttons")
    assert not hasattr(win, "lbl_project_badge")
    assert not hasattr(win, "btn_hdr_export")
    assert not hasattr(win, "btn_hdr_project")
    assert not hasattr(win, "btn_hdr_console")
    assert not hasattr(win, "btn_hdr_settings")
    assert not hasattr(win, "btn_hdr_new")
    assert not hasattr(win, "btn_hdr_open")
    assert not hasattr(win, "btn_hdr_save")
    assert not hasattr(win, "btn_hdr_undo")
    assert not hasattr(win, "btn_hdr_redo")
    assert not hasattr(win, "btn_hdr_models")
    assert not hasattr(win, "btn_hdr_batch")
    assert not hasattr(win, "btn_hdr_shortcuts")
    assert win.left_dock_tabs.cornerWidget(Qt.Corner.TopLeftCorner) is win.btn_toggle_left
    assert win.inspector_tabs.cornerWidget(Qt.Corner.TopRightCorner) is win.btn_toggle_right
    assert win.btn_toggle_left.text() == "" and not win.btn_toggle_left.icon().isNull()
    assert win.btn_toggle_right.text() == "" and not win.btn_toggle_right.icon().isNull()
    left_gap = win.btn_toggle_left.x()
    right_gap = win.inspector_tabs.width() - (win.btn_toggle_right.x() + win.btn_toggle_right.width())
    assert abs(left_gap - right_gap) <= 2
    assert win.btn_reopen_left.isHidden()
    assert win.btn_reopen_right.isHidden()

    # Comprehensive Menu Bar (8 menus) with File/Edit/Project/Console/Settings integrated
    mb = win.menuBar()
    top_menus = [
        win.menu_file,
        win.menu_edit,
        win.menu_lyrics,
        win.menu_timeline,
        win.menu_markers,
        win.menu_style,
        win.menu_window,
        win.menu_help,
    ]
    assert len(mb.actions()) == 8
    for m in top_menus:
        assert len(m.actions()) >= 4
    assert win.act_new in win.menu_file.actions()
    assert win.act_open in win.menu_file.actions()
    assert win.act_save in win.menu_file.actions()
    assert win.act_project_settings in win.menu_file.actions()
    assert win.act_settings in win.menu_file.actions()
    assert win.act_undo in win.menu_edit.actions()
    assert win.act_redo in win.menu_edit.actions()
    assert not hasattr(win, "act_edit_settings")
    assert win.act_settings not in win.menu_edit.actions()
    assert "QMenu::indicator" in win.styleSheet()
    assert win.act_console_log in win.menu_window.actions()
    assert win.act_console_log in win.menu_help.actions()
    assert win.act_auto_link_line in win.menu_lyrics.actions()
    assert win.act_auto_link_line.isCheckable() and win.act_auto_link_line.isChecked()
    assert win.speed_slider.isVisible()
    assert (win.speed_slider.minimum(), win.speed_slider.maximum(), win.speed_slider.value()) == (50, 150, 100)
    assert (win.menu_speed_slider.minimum(), win.menu_speed_slider.maximum(), win.menu_speed_slider.value()) == (50, 150, 100)
    assert win.btn_speed_value.text() == "1.00x"

    # Window title reflects project name & save status
    win.project["title"] = "Test Track"
    win._update_project_badge()
    assert "Test Track" in win.windowTitle()
    assert tr(win.ui_lang, "proj_status_dirty") in win.windowTitle() or tr(win.ui_lang, "proj_status_saved") in win.windowTitle()

    # One-row NLE toolbar replaces the duplicate vertical strip; meter is unchanged.
    assert not win.tl_tool_strip.isVisible()
    assert win.nle_timeline_toolbar.height() == 36
    assert len(win.nle_toolbar_zones) == 3
    assert win.audio_meter.width() == 38
    win.audio_meter.set_levels(0.75, 0.62)
    assert win.audio_meter._left == 0.75
    win.audio_meter.decay_to_idle()
    assert win.audio_meter._left < 0.75

    # Window panel toggle actions & reset layout
    win.act_view_timeline.setChecked(False)
    app.processEvents()
    assert not win.tl_panel.isVisible()
    win.act_view_teleprompter.setChecked(False)
    app.processEvents()
    assert not win.teleprompter_frame.isVisible()
    win.act_reset_layout.trigger()
    app.processEvents()
    assert win.tl_panel.isVisible()
    assert win.teleprompter_frame.isVisible()

    win.btn_toggle_left.click()
    app.processEvents()
    assert not win.left_dock_tabs.isVisible()
    assert not win.btn_reopen_left.isHidden()
    win.btn_reopen_left.click()
    app.processEvents()
    assert win.left_dock_tabs.isVisible()
    assert win.btn_reopen_left.isHidden()

    win.btn_toggle_right.click()
    app.processEvents()
    assert not win.inspector_tabs.isVisible()
    assert not win.btn_reopen_right.isHidden()
    win.btn_reopen_right.click()
    app.processEvents()
    assert win.inspector_tabs.isVisible()
    assert win.btn_reopen_right.isHidden()

    # 3-locale switching across Main Window + Menu Bar + Preview + Timeline
    for lang in ("en", "zh-TW", "zh"):
        win.set_language(lang)
        app.processEvents()
        assert win.ui_lang == lang
        assert win.preview_widget.ui_lang == lang
        assert win.timeline_widget.ui_lang == lang
        assert win.btn_toggle_left.toolTip() == tr(lang, "toggle_left_panel")
        assert win.btn_toggle_right.toolTip() == tr(lang, "toggle_right_panel")
        assert win.menu_file.title() == tr(lang, "menu_file")
        assert win.menu_edit.title() == tr(lang, "menu_edit")
        assert win.menu_lyrics.title() == tr(lang, "menu_lyrics")
        assert win.menu_timeline.title() == tr(lang, "menu_timeline")
        assert win.menu_markers.title() == tr(lang, "menu_markers")
        assert win.menu_style.title() == tr(lang, "menu_style")
        assert win.menu_window.title() == tr(lang, "menu_window")
        assert win.menu_help.title() == tr(lang, "menu_help")
        assert win.act_settings.text() == tr(lang, "act_settings")
        assert win.act_auto_link_line.text() == tr(lang, "act_auto_link_line")
        assert win.speed_slider.toolTip() == tr(lang, "tip_speed_slider")
        assert win.btn_speed_value.toolTip() == tr(lang, "tip_speed_reset")
        assert win.lbl_menu_speed_title.text() == tr(lang, "lbl_menu_speed_slider")
        assert tr(lang, "proj_status_dirty") in win.windowTitle() or tr(lang, "proj_status_saved") in win.windowTitle()

    # Responsive window sizes (compact + wide desktop)
    win.resize(960, 680)
    app.processEvents()
    win.resize(1600, 960)
    app.processEvents()
    assert win.width() >= 960
    win.close()


def test_timeline_word_nudge_and_style_presets(tmp_path: Path):
    _ensure_app()
    win = KaraokeStudioWindow()
    win.preset_store = CustomPresetStore(tmp_path / "presets.json")
    win._reload_preset_combos()

    win.txt_lyrics.setPlainText("Hello world karaoke")
    assert win._ensure_lines_for_tap()
    line = win.project["lines"][0]
    tok = line["tokens"][0]
    win.timeline_widget.selected_line_id = line["line_id"]
    win.timeline_widget.selected_token_id = tok["token_id"]

    # Word nudge shifts timestamps cleanly
    old_start = int(tok["start_ms"])
    win.btn_tp_nudge_right.click()
    assert int(win.project["lines"][0]["tokens"][0]["start_ms"]) == old_start + 20

    # Timeline markers, multi-selection, track visibility, and height scaling
    win.timeline_widget.add_marker(500)
    assert 500 in win.timeline_widget.markers_ms
    assert win.timeline_widget.remove_nearest_marker(510, tol_ms=100) == 500
    win.timeline_widget.set_track_visibility("video", False)
    assert win.timeline_widget.track_visibility["video"] is False
    win.timeline_widget.set_track_height_scale(1.35)
    assert win.timeline_widget.track_height_scale == 1.35

    tok_ids = [t["token_id"] for t in line["tokens"]]
    win.timeline_widget.selected_token_ids = {tok_ids[0], tok_ids[1]}
    assert len(win.timeline_widget.selected_token_ids) == 2
    assert win.timeline_widget.verify_selected_token() in {tok_ids[0], tok_ids[1]}
    win.timeline_widget.clear_multi_selection()
    assert win.timeline_widget.selected_token_ids == {tok_ids[0]}

    # Style duplicate, per-line override, global clear, and delete custom preset
    dup = win._duplicate_custom_preset("Stage Neon Test")
    assert dup is not None
    assert dup["preset_id"].startswith("custom_")
    assert win.btn_del_preset.isEnabled()

    assert win._apply_style_to_selected_line() is True
    assert line["line_id"] in win._line_style_overrides
    win._apply_style_globally()
    assert win._line_style_overrides == {}

    assert win._delete_selected_custom_preset() is True
    assert dup["preset_id"] not in win.preset_store.custom_presets
    win.close()


def test_export_center_alpha_png_sequence_and_dialogs(tmp_path: Path):
    app = _ensure_app()
    win = KaraokeStudioWindow()
    win.txt_lyrics.setPlainText("夜空中最亮的星")
    assert win._ensure_lines_for_tap()
    win.project["title"] = "Starry Night"
    win.project["artist"] = "Studio Artist"

    # Alpha transparency badge updates dynamically across burn-in & alpha modes
    win._set_export_panel_mode("burn_in")
    idx_h264 = win.export_format_combo.findData("mp4_h264")
    assert idx_h264 >= 0
    win.export_format_combo.setCurrentIndex(idx_h264)
    assert tr(win.ui_lang, "lbl_alpha_badge_no") in win.lbl_alpha_badge.text()

    win._set_export_panel_mode("alpha")
    idx_prores4444 = win.export_format_combo.findData("mov_prores4444")
    assert idx_prores4444 >= 0
    win.export_format_combo.setCurrentIndex(idx_prores4444)
    assert tr(win.ui_lang, "lbl_alpha_badge_yes") in win.lbl_alpha_badge.text()

    idx_png = win.export_format_combo.findData("png_seq")
    assert idx_png >= 0
    win.export_format_combo.setCurrentIndex(idx_png)
    assert tr(win.ui_lang, "lbl_alpha_badge_yes") in win.lbl_alpha_badge.text()

    # Plain LRC compilation
    lrc_text = win.compile_plain_lrc(win.project)
    assert "[ti:Starry Night]" in lrc_text
    assert "[ar:Studio Artist]" in lrc_text
    assert "夜空中最亮的星" in lrc_text

    # PNG Sequence RGBA export renders real RGBA frames
    png_dir = tmp_path / "png_frames"
    pipeline = VideoRenderPipeline()
    out_dir = pipeline.export_video(
        win.project,
        {"mode": "png_sequence", "output_dir": str(png_dir), "output_path": str(png_dir)},
        width=320,
        height=180,
        fps=5,
        duration_ms_override=600,
        line_style_overrides=win._line_style_overrides,
    )
    assert Path(out_dir).exists()
    frames = sorted(png_dir.glob("frame_*.png"))
    assert len(frames) == 3

    # Settings, Project Settings, Shortcuts, About, and embedded Model Manager across locales
    sd = SettingsDialog(win, initial_page="ai_models")
    assert sd.pages.currentIndex() == 3
    assert sd.model_table.rowCount() >= 1
    assert sd.combo_ui_lang.findData("en") >= 0
    assert sd.combo_ui_lang.findData("zh") >= 0
    assert sd.combo_ui_lang.findData("zh-TW") >= 0
    sd.select_page("shortcuts")
    assert sd.pages.currentIndex() == 4
    assert sd.shortcuts_table.rowCount() >= 12
    sd.select_page("about")
    assert sd.pages.currentIndex() == 5
    assert sd.lbl_sidebar_brand.text() == "LyricPulse"
    assert sd.lbl_about_hero.text() == "LyricPulse"
    assert sd.lbl_about_app_v.text() == "LyricPulse"
    assert sd.lbl_about_dev_v.text() == "jjsiew2014-art"
    assert sd.lbl_about_ver_v.text() == "v0.1.0"
    logo_p = app_logo_path()
    assert logo_p is not None and logo_p.name == "LyricPulse_logo.png"
    assert not win.windowIcon().isNull()
    assert not sd.lbl_about_logo.pixmap().isNull()
    assert not sd.lbl_sidebar_logo.pixmap().isNull()
    assert Path("LyricPulse.app/Contents/Resources/LyricPulse.icns").is_file()
    sd.select_page("general")
    assert sd.pages.currentIndex() == 0
    sd.combo_ui_lang.setCurrentIndex(sd.combo_ui_lang.findData("en"))
    app.processEvents()
    assert sd.model_manager_widget.ui_lang == "en"
    assert sd.shortcuts_widget.ui_lang == "en"
    assert win.ui_lang == "en"
    import re
    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    assert not cjk_re.search(win.preset_combo.currentText())
    assert not cjk_re.search(sd.model_table.item(0, 0).text())
    assert not cjk_re.search(sd.model_manager_widget.lbl_disk_usage.text())
    sd.combo_ui_lang.setCurrentIndex(sd.combo_ui_lang.findData("zh"))
    app.processEvents()
    sd.close()

    ps = ProjectSettingsDialog(win)
    ps.ed_title.setText("Updated Title")
    ps.sp_bpm.setValue(128.0)
    ps._apply_and_accept()
    assert win.project["title"] == "Updated Title"
    assert win.project["bpm"] == 128.0

    sc = KeyboardShortcutsDialog("zh-TW", win)
    assert sc.table.rowCount() >= 12
    assert sc.windowTitle() == tr("zh-TW", "shortcuts_title")
    sc.close()

    mm = ModelManagerDialog(ModelManager(tmp_path / "models"), win, ui_lang="en")
    assert mm.windowTitle() == tr("en", "mm_title")
    assert mm.table.rowCount() >= 1
    mm.close()

    app.processEvents()
    win.close()


def test_theme_switching_persistence_and_extensibility(tmp_path: Path):
    import json

    app = _ensure_app()
    cfg_file = tmp_path / "settings.json"
    cfg_file.write_text(json.dumps({"models_dir": str(tmp_path / "custom_models")}), encoding="utf-8")

    win = KaraokeStudioWindow()
    win._theme_settings_path = cfg_file
    win.show()
    app.processEvents()

    custom_id = "emerald_test"
    try:
        # 1. Fresh startup defaults to Premiere/Resolve NLE Blue theme (#2D8CFF)
        assert win.ui_theme == "blue"
        assert StudioColors.ACCENT_PRIMARY == "#2D8CFF"
        assert load_saved_theme_id(tmp_path / "nonexistent_settings.json") == "blue"

        # 2. Settings -> General & Appearance lists blue (default) & crimson and switches live
        sd = SettingsDialog(win, initial_page="general")
        assert sd.combo_ui_theme.currentData() == "blue"
        idx_crimson = sd.combo_ui_theme.findData("crimson")
        assert idx_crimson >= 0
        sd.combo_ui_theme.setCurrentIndex(idx_crimson)
        app.processEvents()

        assert win.ui_theme == "crimson"
        assert StudioColors.ACCENT_PRIMARY == "#C94A61"
        assert "#C94A61" in win.styleSheet()
        assert load_saved_theme_id(cfg_file) == "crimson"

        # Existing settings keys (like models_dir) must be preserved when saving ui_theme
        persisted = json.loads(cfg_file.read_text(encoding="utf-8"))
        assert persisted["ui_theme"] == "crimson"
        assert persisted["models_dir"] == str(tmp_path / "custom_models")

        # Retranslation updates theme label and options cleanly across all 3 locales
        for lang in ("en", "zh-TW", "zh"):
            sd.combo_ui_lang.setCurrentIndex(sd.combo_ui_lang.findData(lang))
            app.processEvents()
            assert sd.lbl_theme.text() == tr(lang, "set_lbl_theme")
            assert sd.combo_ui_theme.itemText(idx_crimson) == tr(lang, "theme_crimson")
        sd.close()

        # 3. Extensibility: registering a new ThemeSpec automatically surfaces it in SettingsDialog
        TRANSLATIONS["zh"]["theme_emerald_test"] = "翡翠绿测试"
        TRANSLATIONS["zh-TW"]["theme_emerald_test"] = "翡翠綠測試"
        TRANSLATIONS["en"]["theme_emerald_test"] = "Emerald Test"
        register_theme(
            ThemeSpec(
                theme_id=custom_id,
                i18n_key="theme_emerald_test",
                swatch_hex="#10B981",
                accent_primary="#10B981",
                accent_primary_hover="#059669",
                accent_primary_bg="#064E3B",
                accent_cyan="#34D399",
                accent_border_light="#6EE7B7",
                accent_banner_bg="#063B2C",
                accent_banner_border="#047857",
                accent_ai="#8E63F5",
                accent_ai_hover="#794CE6",
                accent_ai_bg="#2A2042",
            )
        )
        sd2 = SettingsDialog(win, initial_page="general")
        idx_em = sd2.combo_ui_theme.findData(custom_id)
        assert idx_em >= 0
        sd2.combo_ui_theme.setCurrentIndex(idx_em)
        app.processEvents()
        assert win.ui_theme == custom_id
        assert StudioColors.ACCENT_PRIMARY == "#10B981"
        assert load_saved_theme_id(cfg_file) == custom_id
        sd2.close()
    finally:
        THEME_REGISTRY.pop(custom_id, None)
        for d in TRANSLATIONS.values():
            d.pop("theme_emerald_test", None)
        apply_theme_tokens(DEFAULT_THEME_ID)
        win.close()


def test_checkbox_checkmark_design_and_quick_chips():
    app = _ensure_app()
    chk_white = ensure_checkmark_asset("white")
    chk_disabled = ensure_checkmark_asset("disabled")
    assert Path(chk_white).is_file() and Path(chk_white).stat().st_size > 0
    assert Path(chk_disabled).is_file() and Path(chk_disabled).stat().st_size > 0

    for tid in ("crimson", "blue"):
        spec = get_theme(tid)
        qss = build_studio_qss(tid)
        assert "#60A5FA" not in qss
        assert f'image: url("{chk_white}")' in qss
        assert f'image: url("{chk_disabled}")' in qss
        assert f"background-color: {spec.accent_primary_bg};" in qss
        assert "QPushButton#CompactChipBtn" in qss

    # Verify a real QCheckBox renders a crisp bright white checkmark distinct from solid swatch fills
    cb = QCheckBox("Enable Option")
    cb.setStyleSheet(build_studio_qss("crimson"))
    cb.resize(160, 24)
    cb.setChecked(False)
    cb.show()
    app.processEvents()
    unchecked_img = cb.grab().toImage()

    cb.setChecked(True)
    app.processEvents()
    checked_img = cb.grab().toImage()

    diff_pixels = 0
    bright_check_pixels = 0
    for y in range(min(24, checked_img.height())):
        for x in range(min(20, checked_img.width())):
            uc = unchecked_img.pixelColor(x, y)
            cc = checked_img.pixelColor(x, y)
            if (uc.red(), uc.green(), uc.blue()) != (cc.red(), cc.green(), cc.blue()):
                diff_pixels += 1
            if cc.red() > 210 and cc.green() > 210 and cc.blue() > 210:
                bright_check_pixels += 1

    assert diff_pixels > 15
    assert bright_check_pixels >= 8, f"Expected crisp white checkmark stroke pixels, got {bright_check_pixels}"
    cb.close()

    # Verify the 4 indicator quick-preset buttons use CompactChipBtn styling so text doesn't clip
    win = KaraokeStudioWindow()
    win.show()
    app.processEvents()
    for btn in (
        win.btn_ind_quick_bars,
        win.btn_ind_quick_dots,
        win.btn_ind_quick_num,
        win.btn_ind_quick_bar,
    ):
        assert btn.objectName() == "CompactChipBtn"
    win.close()


def test_style_basic_ruby_and_color_refactoring():
    import json
    import karaoke_pybridge  # type: ignore
    from PySide6.QtGui import QImage, QPainter
    from app.ui.karaoke_preview_widget import KaraokeFrameRenderer

    app = _ensure_app()
    win = KaraokeStudioWindow()
    win.txt_lyrics.setPlainText("[女] 明月几时有")
    assert win._ensure_lines_for_tap()
    line = win.project["lines"][0]
    line["start_ms"] = 1000
    line["end_ms"] = 4000
    for idx, tok in enumerate(line["tokens"]):
        tok["start_ms"] = 1000 + idx * 500
        tok["end_ms"] = 1500 + idx * 500
        if not tok.get("ruby"):
            tok["ruby"] = f"r{idx}"
    win.show()
    app.processEvents()

    try:
        # 1. NLE Inspector Accordions (Typography & Layout, Fill & Color, Stroke & Shadow, Karaoke Animation, Ruby)
        assert win.sec_basic.title() == tr("zh", "sec_effects_typography")
        assert win.sec_basic.toggle_btn.isChecked() is True
        assert win.sec_colors.title() == tr("zh", "sec_effects_colors")
        assert win.sec_colors.toggle_btn.isChecked() is True
        assert win.sec_stroke.title() == tr("zh", "sec_effects_stroke")
        assert win.sec_stroke.toggle_btn.isChecked() is False
        assert win.sec_adv_extra.title() == tr("zh", "sec_effects_anim")
        assert win.sec_adv_extra.toggle_btn.isChecked() is False
        assert win.sec_ruby.title() == tr("zh", "sec_effects_ruby")
        assert win.sec_ruby.isAncestorOf(win.chk_ruby)
        assert not win.sec_adv_extra.isAncestorOf(win.chk_ruby)
        assert win.chk_ruby.text() == tr("zh", "chk_ruby")

        # 2. Gradient enable/disable decouples neatly without erasing user's hex choice
        assert win.chk_sung_gradient.isChecked() is True
        assert win.grad_end_picker.isEnabled() is True
        win.chk_sung_gradient.setChecked(False)
        app.processEvents()
        assert win.project["style_preset"]["sung_gradient_end"] is None
        assert win.grad_end_picker.isEnabled() is False
        win.chk_sung_gradient.setChecked(True)
        app.processEvents()
        assert win.project["style_preset"]["sung_gradient_end"] is not None
        assert win.grad_end_picker.isEnabled() is True

        # 3. Feather spinbox disables when wipe mode is hard cut
        idx_hard = win.wipe_style_combo.findData("hard_clip")
        idx_feath = win.wipe_style_combo.findData("feathered_wipe")
        win.wipe_style_combo.setCurrentIndex(idx_hard)
        app.processEvents()
        assert win.sp_feather.isEnabled() is False
        win.wipe_style_combo.setCurrentIndex(idx_feath)
        app.processEvents()
        assert win.sp_feather.isEnabled() is True

        # 4. Duet role gradient must tint harmonically (never blue bleed into female pink)
        win.ed_female_col.setText("#F472B6")
        win.ed_grad_end.setText("#2563EB")
        win._on_style_edited()
        renderer = KaraokeFrameRenderer()
        duet_img = QImage(640, 360, QImage.Format.Format_RGBA8888)
        duet_img.fill(Qt.GlobalColor.transparent)
        dp = QPainter(duet_img)
        renderer.render_to_painter(dp, win.project, 2600, 640, 360)
        dp.end()
        pink_pixels = 0
        blue_bleed_pixels = 0
        for y in range(duet_img.height()):
            for x in range(duet_img.width()):
                col = duet_img.pixelColor(x, y)
                if col.alpha() > 140:
                    if col.red() > col.blue() + 20 and col.red() > 150:
                        pink_pixels += 1
                    if col.blue() > col.red() + 45 and col.blue() > 140:
                        blue_bleed_pixels += 1
        assert pink_pixels > 40
        assert blue_bleed_pixels == 0

        # 5. Dedicated Ruby styling flows to project JSON, ASS compilation & offscreen preview
        win.chk_ruby_follow_font.setChecked(False)
        win.ruby_font_combo.setText("Helvetica")
        win.sp_ruby_size.setValue(36)
        win.sp_ruby_offset_y.setValue(14.0)
        win.sp_ruby_letter_spacing.setValue(2.0)
        win.chk_ruby_follow_colors.setChecked(False)
        win.chk_ruby_follow_stroke.setChecked(False)
        win.ed_ruby_sung.setText("#22C55E")
        win.ed_ruby_unsung.setText("#E2E8F0")
        win.ed_ruby_stroke.setText("#111827")
        win.sp_ruby_stroke_w.setValue(1.5)
        win.chk_ruby_shadow.setChecked(False)
        win._on_style_edited()

        rb = win.project["style_preset"]["ruby"]
        assert rb["enabled"] is True
        assert rb["font_family"] == "Helvetica"
        assert rb["font_size"] == 36
        assert rb["follow_lyric_colors"] is False
        assert rb["sung_color"] == "#22C55E"

        ass_out = karaoke_pybridge.compile_ass(json.dumps(win.project))
        assert "Style: KTV_Ruby,Helvetica,36,&H005EC522,&H00F0E8E2,&H00271811" in ass_out

        img_ruby_on = QImage(640, 360, QImage.Format.Format_RGBA8888)
        img_ruby_on.fill(Qt.GlobalColor.transparent)
        p1 = QPainter(img_ruby_on)
        renderer.render_to_painter(p1, win.project, 2600, 640, 360)
        p1.end()

        green_pixels = 0
        for y in range(img_ruby_on.height()):
            for x in range(img_ruby_on.width()):
                c = img_ruby_on.pixelColor(x, y)
                if c.alpha() > 140 and c.green() > 160 and c.red() < 90:
                    green_pixels += 1
        assert green_pixels >= 12

        win.chk_ruby.setChecked(False)
        app.processEvents()
        assert win.ruby_params_wrap.isEnabled() is False
        img_ruby_off = QImage(640, 360, QImage.Format.Format_RGBA8888)
        img_ruby_off.fill(Qt.GlobalColor.transparent)
        p2 = QPainter(img_ruby_off)
        renderer.render_to_painter(p2, win.project, 2600, 640, 360)
        p2.end()
        assert img_ruby_on != img_ruby_off

        # 6. Per-layout Lyric Position controls adapt dynamically per layout & update preview + ASS
        idx_single = win.layout_combo.findData("single_line")
        idx_dual = win.layout_combo.findData("dual_alternating")
        idx_stack = win.layout_combo.findData("vertical_stack")

        win.layout_combo.setCurrentIndex(idx_dual)
        app.processEvents()
        assert win.pos_dual_wrap.isVisible()
        assert win.pos_dual_lower_wrap.isVisible()
        assert win.btn_pos_reset_dual.isVisible()
        assert win.btn_pos_reset_dual_lower.isVisible()
        assert win.btn_pos_reset_dual_lower.text() == win.btn_pos_reset_dual.text()
        assert not win.pos_single_wrap.isVisible()
        assert not win.pos_stack_wrap.isVisible()

        # Upper/Lower position rows align with other form fields in the Basic card
        assert win.pos_dual_wrap.geometry().x() == win.layout_combo.geometry().x()
        assert win.pos_dual_lower_wrap.geometry().x() == win.layout_combo.geometry().x()
        assert win.sp_pos_dual_ux.width() == win.sp_pos_dual_lx.width()

        # Lower reset button resets only lower X/Y; upper reset button resets only upper X/Y
        win.sp_pos_dual_ux.setValue(40)
        win.sp_pos_dual_uy.setValue(-20)
        win.sp_pos_dual_lx.setValue(-30)
        win.sp_pos_dual_ly.setValue(16)
        app.processEvents()
        win.btn_pos_reset_dual_lower.click()
        app.processEvents()
        assert (win.sp_pos_dual_lx.value(), win.sp_pos_dual_ly.value()) == (0, 0)
        assert (win.sp_pos_dual_ux.value(), win.sp_pos_dual_uy.value()) == (40, -20)
        win.btn_pos_reset_dual.click()
        app.processEvents()
        assert (win.sp_pos_dual_ux.value(), win.sp_pos_dual_uy.value()) == (0, 0)

        win.layout_combo.setCurrentIndex(idx_single)
        app.processEvents()
        assert win.pos_single_wrap.isVisible()
        assert not win.pos_dual_wrap.isVisible()
        assert not win.pos_dual_lower_wrap.isVisible()
        assert not win.pos_stack_wrap.isVisible()
        assert win.pos_single_wrap.geometry().x() == win.layout_combo.geometry().x()

        win.layout_combo.setCurrentIndex(idx_stack)
        app.processEvents()
        assert win.pos_stack_wrap.isVisible()
        assert win.pos_stack_lr_wrap.isVisible()
        assert not win.pos_single_wrap.isVisible()
        assert not win.pos_dual_wrap.isVisible()
        assert not win.pos_dual_lower_wrap.isVisible()
        assert win.pos_stack_wrap.geometry().x() == win.layout_combo.geometry().x()

        # Shift single-line Y upward by -160px and X right by +120px -> reflected in ASS \pos and preview
        win.layout_combo.setCurrentIndex(idx_single)
        win.sp_pos_single_x.setValue(120)
        win.sp_pos_single_y.setValue(-160)
        app.processEvents()
        pos_dict = win.project["style_preset"]["position"]
        assert pos_dict["single_offset_x"] == 120
        assert pos_dict["single_offset_y"] == -160

        ass_pos = karaoke_pybridge.compile_ass(json.dumps(win.project))
        # Default 1920x1080 single centered X=960 -> +120 = 1080
        assert "\\pos(1080," in ass_pos

        img_base_pos = QImage(640, 360, QImage.Format.Format_RGBA8888)
        img_base_pos.fill(Qt.GlobalColor.transparent)
        p_shifted = QPainter(img_base_pos)
        renderer.render_to_painter(p_shifted, win.project, 2600, 640, 360)
        p_shifted.end()

        win.btn_pos_reset_single.click()
        app.processEvents()
        assert win.sp_pos_single_x.value() == 0
        assert win.sp_pos_single_y.value() == 0
        assert win.project["style_preset"]["position"]["single_offset_y"] == 0

        img_reset_pos = QImage(640, 360, QImage.Format.Format_RGBA8888)
        img_reset_pos.fill(Qt.GlobalColor.transparent)
        p_reset = QPainter(img_reset_pos)
        renderer.render_to_painter(p_reset, win.project, 2600, 640, 360)
        p_reset.end()
        assert img_base_pos != img_reset_pos
    finally:
        win.close()


def test_settings_dialog_redesign_visual_and_functional_parity(tmp_path: Path):
    import re

    app = _ensure_app()
    captured_qt_msgs: list[str] = []
    prev_handler = qInstallMessageHandler(lambda _mode, _ctx, msg: captured_qt_msgs.append(str(msg)))

    try:
        # 1. Theme QSS has zero hardcoded blue clashes and generates crisp chevron PNG asset
        chevron_path = ensure_chevron_asset("#B8B8BE")
        assert Path(chevron_path).is_file() and Path(chevron_path).stat().st_size > 0
        qss_crimson = build_studio_qss("crimson")
        assert "rgba(59, 130, 246" not in qss_crimson
        assert "rgba(45, 140, 235" not in qss_crimson
        assert chevron_path in qss_crimson

        win = KaraokeStudioWindow()
        win._theme_settings_path = tmp_path / "settings.json"
        win.show()
        app.processEvents()

        try:
            sd = SettingsDialog(win, initial_page="general")
            sd.show()
            app.processEvents()

            # 2. All 6 sidebar nav buttons have crisp vector icons
            assert len(sd._nav_buttons) == 6
            for key, btn in sd._nav_buttons.items():
                assert not btn.icon().isNull(), f"Missing sidebar icon for {key}"

            # 3. Clicking a visual theme swatch card syncs combo_ui_theme and main window theme
            assert "crimson" in sd._theme_swatch_cards and "blue" in sd._theme_swatch_cards
            sd._theme_swatch_cards["crimson"].clicked.emit("crimson")
            app.processEvents()
            assert win.ui_theme == "crimson"
            assert sd.combo_ui_theme.currentData() == "crimson"
            assert sd._theme_swatch_cards["crimson"].property("selected") is True
            assert sd._theme_swatch_cards["blue"].property("selected") is False

            # 4. Sync & Timeline toggle switches subclass QCheckBox and sync cleanly
            assert isinstance(sd.chk_vocal_sep, StudioToggleSwitch)
            assert isinstance(sd.chk_vocal_sep, QCheckBox)
            orig_vocal = win.chk_vocal_sep.isChecked()
            sd.chk_vocal_sep.setChecked(not orig_vocal)
            app.processEvents()
            assert win.chk_vocal_sep.isChecked() is (not orig_vocal)

            # 5. Model table & Shortcuts table column widths prevent label clipping
            sd.select_page("ai_models")
            app.processEvents()
            assert sd.model_table.columnWidth(0) >= 180

            sd.select_page("shortcuts")
            app.processEvents()
            assert sd.shortcuts_table.columnWidth(0) >= 100
            assert sd.shortcuts_table.columnWidth(1) >= 120

            # 6. Shortcuts search filter and category pills filter visible rows accurately
            scw = sd.shortcuts_widget
            total_rows = scw.table.rowCount()
            assert total_rows >= 12
            scw._filter_buttons["sc_grp_transport"].click()
            app.processEvents()
            visible_transport = [r for r in range(total_rows) if not scw.table.isRowHidden(r)]
            assert 0 < len(visible_transport) < total_rows
            scw._filter_buttons[""].click()
            app.processEvents()
            scw.ed_search.setText("Ctrl+Z" if not scw.table.item(0, 1).text().startswith("⌘") else "Wheel")
            app.processEvents()
            visible_search = [r for r in range(total_rows) if not scw.table.isRowHidden(r)]
            assert 1 <= len(visible_search) < total_rows
            scw.ed_search.clear()
            app.processEvents()
            assert all(not scw.table.isRowHidden(r) for r in range(total_rows))

            # 7. Cycle remaining pages & switch all 3 locales cleanly (no CJK leaks in English)
            for page_key in ("render", "about"):
                sd.select_page(page_key)
                app.processEvents()

            cjk_re = re.compile(r"[\u4e00-\u9fff]")
            for lang in SUPPORTED_LANGUAGES:
                sd.combo_ui_lang.setCurrentIndex(sd.combo_ui_lang.findData(lang))
                app.processEvents()
            sd.combo_ui_lang.setCurrentIndex(sd.combo_ui_lang.findData("en"))
            app.processEvents()
            assert not cjk_re.search(sd.btn_close.text())
            assert not cjk_re.search(sd._nav_buttons["general"].text())
            assert not cjk_re.search(sd.shortcuts_table.item(0, 0).text())

            sd.close()
        finally:
            apply_theme_tokens(DEFAULT_THEME_ID)
            win.close()

        timer_warnings = [m for m in captured_qt_msgs if "registerTimer" in m]
        assert not timer_warnings, f"Unexpected Windows timer warnings: {timer_warnings}"
    finally:
        qInstallMessageHandler(prev_handler)


def test_settings_dialog_fast_open_and_header_only_weight_probe(tmp_path: Path, monkeypatch):
    import time
    from pathlib import Path as _Path
    from ai_worker.hardware_probe import detect_hardware
    from ai_worker.onnx_runtime_host import verify_weight_file

    app = _ensure_app()

    # 1. verify_weight_file(..., fast=True) must read only 64 bytes instead of slurping multi-MB/GB weights
    dummy_onnx = tmp_path / "large_dummy.onnx"
    dummy_onnx.write_bytes(b"\x08\x07\x12\x02lp" + b"\x00" * (4 * 1024 * 1024))

    orig_read_bytes = _Path.read_bytes

    def _forbid_full_read(self_p: _Path) -> bytes:
        if self_p.resolve() == dummy_onnx.resolve():
            raise AssertionError("verify_weight_file(fast=True) must not call read_bytes() on entire model!")
        return orig_read_bytes(self_p)

    monkeypatch.setattr(_Path, "read_bytes", _forbid_full_read)
    t0 = time.perf_counter()
    rep_fast = verify_weight_file(dummy_onnx, fast=True)
    dt_fast_ms = (time.perf_counter() - t0) * 1000.0
    assert rep_fast.exists is True
    assert rep_fast.format == "onnx_protobuf"
    assert rep_fast.is_valid_weights is True
    assert dt_fast_ms < 50.0
    monkeypatch.undo()

    # Full verification still computes SHA-256 cleanly
    rep_full = verify_weight_file(dummy_onnx, fast=False)
    assert len(rep_full.sha256) == 64

    # 2. detect_hardware() is cached cleanly for subsequent calls
    _ = detect_hardware()
    t0 = time.perf_counter()
    hw2 = detect_hardware()
    dt_hw_ms = (time.perf_counter() - t0) * 1000.0
    assert hw2.target_platform
    assert dt_hw_ms < 10.0

    # 3. SettingsDialog opens cleanly without blocking UI thread
    win = KaraokeStudioWindow()
    win.show()
    app.processEvents()
    try:
        t0 = time.perf_counter()
        sd = SettingsDialog(win, initial_page="general")
        sd.show()
        app.processEvents()
        dt_open_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_open_ms < 500.0
        sd.close()
    finally:
        win.close()


def test_file_dialogs_remember_last_folder_and_export_prepends_media_name(tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QApplication, QFileDialog
    import app.ui.main_window as mw_mod
    import app.ui.theme as theme_mod

    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(theme_mod, "_theme_settings_file_path", lambda settings_path=None: settings_file)

    media_dir = tmp_path / "my_songs"
    media_dir.mkdir(parents=True, exist_ok=True)
    lyrics_dir = tmp_path / "my_lyrics"
    lyrics_dir.mkdir(parents=True, exist_ok=True)
    video_file = media_dir / "恭喜恭喜.mp4"
    video_file.write_bytes(b"")
    lyrics_file = lyrics_dir / "恭喜恭喜.txt"
    lyrics_file.write_text("恭喜恭喜\n", encoding="utf-8")

    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        seen_open_dirs: list[str] = []
        seen_save_paths: list[str] = []

        def _fake_get_open(parent, caption, dir_path="", filter_str=""):
            seen_open_dirs.append(dir_path)
            if "txt" in filter_str.lower() or "srt" in filter_str.lower():
                return str(lyrics_file), ""
            return str(video_file), ""

        def _fake_get_save(parent, caption, dir_path="", filter_str=""):
            seen_save_paths.append(dir_path)
            return "", ""  # Cancel actual render/save

        monkeypatch.setattr(QFileDialog, "getOpenFileName", _fake_get_open)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", _fake_get_save)
        monkeypatch.setattr(win, "import_media_file", lambda p, background=True: None)
        monkeypatch.setattr(win, "import_lyrics_file", lambda p, show_dialog=False: 1)

        # 1. Open media via File -> Import Audio/Video remembers `media_dir`
        win._browse_audio()
        assert win._last_open_dir() == str(media_dir)
        assert theme_mod.load_saved_last_open_dir() == str(media_dir)

        # 2. Next File -> Open / Import Lyrics starts in `media_dir`, then remembers `lyrics_dir`
        win._import_lyrics_txt()
        assert seen_open_dirs[1] == str(media_dir)
        assert win._last_open_dir() == str(lyrics_dir)

        # 3. Fresh window restores persisted `last_open_dir` from settings.json
        win2 = mw_mod.KaraokeStudioWindow()
        try:
            win2._prompt_save_on_close = False
            assert win2._last_open_dir() == str(lyrics_dir)

            # 4. Export filenames prepend sanitized media stem (e.g. `恭喜恭喜_karaoke_burn_in.mp4`)
            win2.project["source_media_path"] = str(video_file)
            win2.project["audio_path"] = str(video_file)
            win2._export_video_mode("burn_in")
            assert Path(seen_save_paths[-1]).name == "恭喜恭喜_karaoke_burn_in.mp4"
            assert Path(seen_save_paths[-1]).parent == lyrics_dir

            win2._export_video_mode("prores_422")
            assert Path(seen_save_paths[-1]).name == "恭喜恭喜_karaoke_prores422.mov"

            win2._export_video_mode("prores")
            assert Path(seen_save_paths[-1]).name == "恭喜恭喜_overlay_prores4444.mov"

            win2._export_ass()
            assert Path(seen_save_paths[-1]).name == "恭喜恭喜_karaoke.ass"
        finally:
            win2.close()
    finally:
        win.close()


def test_video_preview_stays_intact_across_lyric_and_db_edits(tmp_path: Path) -> None:
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtWidgets import QApplication
    import app.ui.main_window as mw_mod

    app = QApplication.instance() or QApplication([])
    vid_path = tmp_path / "demo_mv.mp4"
    vid_path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    srt_path = tmp_path / "lyrics.srt"
    srt_path.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n你好世界\n\n2\n00:00:04,000 --> 00:00:06,000\n新年快乐\n",
        encoding="utf-8",
    )

    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        # Import lyrics first, then set video background without calling _persist_project explicitly
        win.import_lyrics_file(str(srt_path), show_dialog=False)
        win._audio_path = str(vid_path)
        win._bg_media_path = str(vid_path)
        win.ed_bg_media.setText(str(vid_path))
        win.project["source_media_path"] = str(vid_path)
        win.project["background_media_path"] = str(vid_path)
        win._sync_project_to_db_quietly()

        # Inject a live video QImage simulating QVideoSink delivery
        live_img = QImage(320, 180, QImage.Format.Format_RGBA8888)
        live_img.fill(QColor("#2266AA"))
        win.preview_widget._live_video_image = live_img
        win.preview_widget._live_video_frame_seq = 5
        win.preview_widget._live_video_image_seq = 5
        app.processEvents()

        assert win.preview_widget._get_stage_background_image() is live_img

        # DB mutations (verify token, timing edit, line text edit, insert/delete, undo) must NOT wipe background_media_path
        lid = win.project["lines"][0]["line_id"]
        tid = win.project["lines"][0]["tokens"][0]["token_id"]
        win._on_verify_token(lid, tid)
        app.processEvents()
        assert win.project.get("background_media_path") == str(vid_path)
        assert win.preview_widget._get_stage_background_image() is live_img

        win._on_token_timing_edited(lid, tid, 1050, 1450)
        app.processEvents()
        assert win.project.get("background_media_path") == str(vid_path)
        assert win.preview_widget._get_stage_background_image() is live_img

        win._apply_line_text_change(lid, "测试修改")
        app.processEvents()
        assert win.project.get("background_media_path") == str(vid_path)
        assert win.preview_widget._get_stage_background_image() is live_img

        # Invalid/null frames arriving at _on_video_frame must not discard the valid live image
        win.preview_widget._on_video_frame(None)
        app.processEvents()
        assert win.preview_widget._get_stage_background_image() is live_img
    finally:
        win.close()


def test_preset_dropdown_inline_delete_button(tmp_path: Path) -> None:
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from app.presets import BUILTIN_STYLE_PRESETS, CustomPresetStore
    import app.ui.main_window as mw_mod

    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.preset_store = CustomPresetStore(store_path=tmp_path / "presets.json")
        custom_a = win.preset_store.save_preset(win.project["style_preset"], "My Custom A")
        custom_b = win.preset_store.save_preset(win.project["style_preset"], "My Custom B")
        first_builtin = next(iter(BUILTIN_STYLE_PRESETS.keys()))
        win._reload_preset_combos(first_builtin)

        # Built-in items are not deletable; custom presets carry _PRESET_DELETABLE_ROLE=True
        idx_builtin = win.preset_combo.findData(first_builtin)
        idx_a = win.preset_combo.findData(custom_a["preset_id"])
        idx_b = win.preset_combo.findData(custom_b["preset_id"])
        assert idx_builtin >= 0 and idx_a >= 0 and idx_b >= 0
        assert bool(win.preset_combo.itemData(idx_builtin, mw_mod._PRESET_DELETABLE_ROLE)) is False
        assert bool(win.preset_combo.itemData(idx_a, mw_mod._PRESET_DELETABLE_ROLE)) is True
        assert bool(win.preset_combo.itemData(idx_b, mw_mod._PRESET_DELETABLE_ROLE)) is True

        # Built-in preset cannot be deleted even if requested
        assert win._delete_custom_preset_by_id(first_builtin) is False

        # Clicking the inline delete icon inside the dropdown popup deletes Custom A without changing current preset
        win.show()
        win.preset_combo.showPopup()
        app.processEvents()
        view = win.preset_combo.view()
        vp = view.viewport()
        model_idx_a = win.preset_combo.model().index(idx_a, 0)
        item_rect = view.visualRect(model_idx_a)
        delegate = win.preset_combo._preset_delete_delegate
        del_center = delegate.delete_button_rect(item_rect).center()

        press_ev = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(del_center),
            QPointF(vp.mapToGlobal(del_center)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        rel_ev = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(del_center),
            QPointF(vp.mapToGlobal(del_center)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(vp, press_ev)
        QApplication.sendEvent(vp, rel_ev)
        app.processEvents()

        assert win.preset_combo.findData(custom_a["preset_id"]) == -1
        assert win.preset_store.get(custom_a["preset_id"]) is None
        assert win.preset_combo.currentData() == first_builtin

        # Deleting the active custom preset B falls back cleanly to built-in
        win.preset_combo.setCurrentIndex(win.preset_combo.findData(custom_b["preset_id"]))
        app.processEvents()
        assert win._delete_custom_preset_by_id(custom_b["preset_id"]) is True
        assert win.preset_combo.findData(custom_b["preset_id"]) == -1
        assert win.preset_combo.currentData() == first_builtin
    finally:
        win.close()


def test_export_quality_auto_matches_imported_video(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf
    from PySide6.QtWidgets import QApplication
    import app.ui.main_window as mw_mod

    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        wav_stub = tmp_path / "stub.wav"
        sf.write(str(wav_stub), np.zeros(4410, dtype="float32"), 44100)

        # 1. Standard HD 1280x720 @ 29.97fps .mov preserves NTSC rather than rounding to 30.
        win._apply_loaded_audio_payload(
            {
                "seq": win._media_import_seq,
                "original_path": str(tmp_path / "clip_720p.mov"),
                "wav_path": str(wav_stub),
                "source": "mix",
                "sample_rate": 44100,
                "duration_ms": 5000,
                "set_as_player_source": False,
                "video_info": {"has_video": True, "width": 1280, "height": 720, "fps": 29.97},
            }
        )
        assert win.export_res_combo.currentData() == (1280, 720)
        assert win.export_fps_combo.currentData() == 29.97
        assert win.comp_container.currentData() == "mov"
        assert win.project["style_preset"]["video_width"] == 1280
        assert win.project["style_preset"]["video_height"] == 720
        assert win.project["style_preset"]["fps"] == 29.97

        # Switching style preset keeps imported video resolution/fps intact
        win.preset_combo.setCurrentIndex(1)
        app.processEvents()
        assert win.project["style_preset"]["video_width"] == 1280
        assert win.project["style_preset"]["video_height"] == 720
        assert win.project["style_preset"]["fps"] == 29.97

        # 2. Non-standard 2560x1440 @ 48fps .mkv -> adds/selects custom source entries cleanly
        win._apply_loaded_audio_payload(
            {
                "seq": win._media_import_seq,
                "original_path": str(tmp_path / "clip_qhd.mkv"),
                "wav_path": str(wav_stub),
                "source": "mix",
                "sample_rate": 44100,
                "duration_ms": 5000,
                "set_as_player_source": False,
                "video_info": {"has_video": True, "width": 2560, "height": 1440, "fps": 48.0},
            }
        )
        assert win.export_res_combo.currentData() == (2560, 1440)
        assert "2560 × 1440" in win.export_res_combo.currentText()
        assert win.export_fps_combo.currentData() == 48
        assert win.comp_container.currentData() == "mkv"
        # Language switch updates custom resolution label cleanly
        win.set_language("en")
        assert "Match Source" in win.export_res_combo.currentText()
    finally:
        win.close()


def test_maximized_startup_and_responsive_side_panel_proportions(monkeypatch) -> None:
    from PySide6.QtWidgets import QApplication
    import app.main as app_main
    import app.ui.main_window as mw_mod

    app = QApplication.instance() or QApplication([])

    # 1. Verify app entrypoint launches maximized
    calls: list[str] = []

    class _StubWin:
        def setWindowIcon(self, _ic) -> None:
            pass

        def show(self) -> None:
            calls.append("show")

        def showMaximized(self) -> None:
            calls.append("showMaximized")

    # GUI imports are deliberately lazy: AI/resource-tracker subprocesses must
    # never import the editor. Patch the owning modules during entrypoint only.
    import PySide6.QtWidgets as qt_widgets
    import app.ui.theme as theme_module
    import app.single_instance as single_instance
    from types import SimpleNamespace
    with monkeypatch.context() as entry_patch:
        entry_patch.setattr(single_instance, "SingleInstanceGuard", lambda *a, **k: SimpleNamespace(
            acquire=lambda _argv: True, release=lambda: None,
            activation_requested=SimpleNamespace(connect=lambda _slot: None)))
        entry_patch.setattr(mw_mod, "KaraokeStudioWindow", lambda: _StubWin())
        entry_patch.setattr(theme_module, "apply_windows_dark_titlebar", lambda _w: None)
        entry_patch.setattr(app, "exec", lambda: 0)
        entry_patch.setattr(qt_widgets, "QApplication", lambda _argv: app)
        assert app_main.main() == 0
    assert calls == ["showMaximized"]

    # 2. Verify wide/maximized proportions expand left & right docks and keep center preview tight
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.show()
        win.resize(1920, 1080)
        app.processEvents()
        l_w, c_w, r_w = win.upper_splitter.sizes()
        assert l_w >= 450, f"Expected expanded left dock at 1920px, got {l_w}"
        assert r_w >= 470, f"Expected expanded right dock at 1920px, got {r_w}"
        assert 760 <= c_w <= 1040, f"Expected compact center preview without excess whitespace, got {c_w}"

        # 2560x1440 ultrawide/QHD: sidebars scale up further rather than pinning at 335/370
        win.resize(2560, 1440)
        app.processEvents()
        l_w2, c_w2, r_w2 = win.upper_splitter.sizes()
        assert l_w2 > l_w + 50
        assert r_w2 > r_w + 50
        assert c_w2 <= int(win.width() * 0.56)

        # Vertical 9:16 preset narrows center stage and gives extra space to side columns
        win.project["style_preset"]["video_width"] = 1080
        win.project["style_preset"]["video_height"] = 1920
        win._apply_responsive_upper_splitter(force=True)
        app.processEvents()
        l_vert, c_vert, r_vert = win.upper_splitter.sizes()
        assert l_vert >= l_w2
        assert r_vert >= r_w2
        assert c_vert < c_w2
    finally:
        win.close()


def _make_sample_two_line_project(audio_path: str = "", dur_ms: int = 8000) -> dict:
    from app.ui.main_window import BUILTIN_STYLE_PRESETS
    preset = dict(BUILTIN_STYLE_PRESETS["classic_ktv_dual_blue_gold"])
    preset["video_width"] = 640
    preset["video_height"] = 360
    return {
        "project_version": "1.0.0",
        "title": "RangeTest",
        "artist": "Tester",
        "audio_path": audio_path,
        "source_media_path": audio_path or None,
        "vocal_stem_path": None,
        "background_media_path": None,
        "instrumental_audio_path": None,
        "sample_rate": 44100,
        "duration_ms": dur_ms,
        "bpm": 100.0,
        "style_preset": preset,
        "line_style_overrides": {},
        "audio_tracks": [],
        "lines": [
            {
                "line_id": "line_1",
                "role": "default",
                "slot": 0,
                "start_ms": 500,
                "end_ms": 1800,
                "tokens": [
                    {"token_id": "t1", "text": "你", "start_ms": 500, "end_ms": 1100, "confidence": 0.9, "status": "needs_review", "lang": "zh"},
                    {"token_id": "t2", "text": "好", "start_ms": 1100, "end_ms": 1800, "confidence": 0.85, "status": "needs_review", "lang": "zh"},
                ],
            },
            {
                "line_id": "line_2",
                "role": "default",
                "slot": 1,
                "start_ms": 4000,
                "end_ms": 5800,
                "tokens": [
                    {"token_id": "t3", "text": "世", "start_ms": 4000, "end_ms": 4800, "confidence": 0.88, "status": "needs_review", "lang": "zh"},
                    {"token_id": "t4", "text": "界", "start_ms": 4800, "end_ms": 5800, "confidence": 0.92, "status": "needs_review", "lang": "zh"},
                ],
            },
        ],
    }


def test_timeline_multiselect_shortcuts_marquee_and_batch_ops() -> None:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication
    import app.ui.main_window as mw_mod

    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.project = _make_sample_two_line_project()
        win._refresh_views()
        win.show()
        win.resize(1400, 820)
        app.processEvents()
        tl = win.timeline_widget
        tl.set_zoom(120.0)
        tl.scroll_ms = 0
        app.processEvents()

        # 1. Ctrl+A selects all tokens across both lines (4 tokens, 2 lines)
        win.timeline_widget.setFocus()
        ctrl_a = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        assert win._handle_shortcut_key_event(ctrl_a) is True
        assert tl.selected_token_ids == {"t1", "t2", "t3", "t4"}
        assert tl.selected_line_ids == {"line_1", "line_2"}
        assert "4" in win.lbl_selection_info.text()

        # 2. V switches to selection without altering review status; Shift+V verifies.
        win._set_timeline_edit_mode("razor")
        v_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_V, Qt.KeyboardModifier.NoModifier)
        assert win._handle_shortcut_key_event(v_ev) is True
        assert tl.edit_tool == "select"
        assert all(t["status"] == "needs_review" for line in win.project["lines"] for t in line["tokens"])
        verify_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_V, Qt.KeyboardModifier.ShiftModifier)
        assert win._handle_shortcut_key_event(verify_ev) is True
        statuses = [t["status"] for l in win.project["lines"] for t in l["tokens"]]
        assert statuses == ["verified", "verified", "verified", "verified"]

        # 3. Escape clears multi-selection cleanly
        esc_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        assert win._handle_shortcut_key_event(esc_ev) is True
        assert len(tl.selected_token_ids) <= 1

        # 4. Expand the active NLE word lane before precise Shift+Click range selection.
        tl.set_subtitle_track_expanded(tl.active_subtitle_track_id, True)
        word_y = int(tl._nle_word_band(tl._active_subtitle_lane_rect(), True).center().y())
        from PySide6.QtCore import QPoint, QRectF
        from PySide6.QtTest import QTest
        QTest.mouseClick(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(int(tl.ms_to_x(1400)), word_y))
        QTest.mouseClick(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, QPoint(int(tl.ms_to_x(4400)), word_y))
        app.processEvents()
        assert tl.selected_token_ids == {"t2", "t3"}
        assert tl.selected_line_ids == {"line_1", "line_2"}

        # 5. Batch shift (Apostrophe ';'/''' +50ms) shifts both selected lines
        s1_before = win.project["lines"][0]["start_ms"]
        s2_before = win.project["lines"][1]["start_ms"]
        apo_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Apostrophe, Qt.KeyboardModifier.NoModifier)
        assert win._handle_shortcut_key_event(apo_ev) is True
        assert win.project["lines"][0]["start_ms"] == s1_before + 50
        assert win.project["lines"][1]["start_ms"] == s2_before + 50

        # 6. Apply line style override applies to all selected lines
        assert win._apply_style_to_selected_line() is True
        assert "line_1" in win.project["line_style_overrides"]
        assert "line_2" in win.project["line_style_overrides"]

        # 7. Marquee drag on empty space selects intersecting tokens cleanly & Delete removes only selected items
        tl.clear_multi_selection()
        from PySide6.QtGui import QMouseEvent
        x0 = int(tl.ms_to_x(3900))
        x1 = int(tl.ms_to_x(6000))
        p_start = QPointF(float(x0), float(word_y))
        p_end = QPointF(float(x1), float(word_y))
        press_ev = QMouseEvent(QMouseEvent.Type.MouseButtonPress, p_start, p_start, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        tl.mousePressEvent(press_ev)
        move_ev = QMouseEvent(QMouseEvent.Type.MouseMove, p_end, p_end, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        tl.mouseMoveEvent(move_ev)
        rel_ev = QMouseEvent(QMouseEvent.Type.MouseButtonRelease, p_end, p_end, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        tl.mouseReleaseEvent(rel_ev)
        app.processEvents()
        assert tl.selected_token_ids == {"t3", "t4"}
        assert tl.selected_line_ids == {"line_2"}

        del_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
        assert win._handle_shortcut_key_event(del_ev) is True
        assert [l["line_id"] for l in win.project["lines"]] == ["line_1"]
    finally:
        win.close()


def test_timeline_in_out_points_scope_ai_asr_align_and_video_export(tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    import soundfile as sf
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication
    import app.ui.main_window as mw_mod
    from app.ui.karaoke_preview_widget import VideoRenderPipeline

    app = QApplication.instance() or QApplication([])
    audio_file = tmp_path / "song.wav"
    sr = 16000
    t = np.linspace(0, 8.0, int(sr * 8.0), endpoint=False, dtype=np.float32)
    wav = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    sf.write(str(audio_file), wav, sr)

    win = mw_mod.KaraokeStudioWindow()
    monkeypatch.setattr(mw_mod.QMessageBox, "information", lambda *a, **kw: mw_mod.QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(mw_mod.QMessageBox, "warning", lambda *a, **kw: mw_mod.QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(mw_mod.QMessageBox, "critical", lambda *a, **kw: mw_mod.QMessageBox.StandardButton.Ok)
    try:
        win._prompt_save_on_close = False
        win.project = _make_sample_two_line_project(audio_path=str(audio_file), dur_ms=8000)
        win._audio_path = str(audio_file)
        win._refresh_views()
        app.processEvents()

        # 1. Set In Point (2000ms) and Out Point (6000ms) with I / O shortcuts
        win._seek_ms(2000)
        i_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_I, Qt.KeyboardModifier.NoModifier)
        assert win._handle_shortcut_key_event(i_ev) is True
        win._seek_ms(6000)
        o_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_O, Qt.KeyboardModifier.NoModifier)
        assert win._handle_shortcut_key_event(o_ev) is True

        assert win._get_active_in_out_range_ms() == (2000, 6000)
        assert "00:02.00" in win.lbl_in_out_badge.text()
        assert "00:06.00" in win.lbl_export_scope.text()

        # 2. Range ASR runs on sliced [2000, 6000] WAV and preserves line_1 (outside range)
        # 3. Range Forced Align scopes only overlapping lines inside [2000, 6000]
        captured_asr_args: list[dict] = []
        captured_align_args: list[dict] = []

        def _fake_process_song(**kwargs):
            info = sf.info(kwargs["audio_path"])
            assert 3.8 <= info.duration <= 4.2
            if kwargs.get("lyrics_text") is None:
                captured_asr_args.append(dict(kwargs))
                p = _make_sample_two_line_project(audio_path=kwargs["audio_path"], dur_ms=4000)
                p["lines"] = [
                    {
                        "line_id": "asr_l1",
                        "role": "default",
                        "slot": 1,
                        "start_ms": 500,
                        "end_ms": 1500,
                        "tokens": [
                            {"token_id": "at1", "text": "新", "start_ms": 500, "end_ms": 1500, "confidence": 0.9, "status": "needs_review", "lang": "zh"}
                        ],
                    }
                ]
                return p
            captured_align_args.append(dict(kwargs))
            assert kwargs["lyrics_text"].strip() == "新"
            assert kwargs["line_windows"] == [(500, 1500)]
            p2 = _make_sample_two_line_project(audio_path=kwargs["audio_path"], dur_ms=4000)
            p2["lines"] = [
                {
                    "line_id": "aligned_clip",
                    "role": "default",
                    "slot": 1,
                    "start_ms": 600,
                    "end_ms": 1400,
                    "tokens": [
                        {"token_id": "al1", "text": "新", "start_ms": 600, "end_ms": 1400, "confidence": 0.99, "status": "verified", "lang": "zh"}
                    ],
                }
            ]
            return p2

        monkeypatch.setattr(win.ai_pipeline, "process_song", _fake_process_song)
        win._run_ai_asr(confirm_protect=False, wait=True)
        assert len(captured_asr_args) == 1
        assert captured_asr_args[0]["audio_path"] != str(audio_file)
        assert [l["line_id"] for l in win.project["lines"]] == ["line_1", "asr_l1"]
        # Offset applied: 500 + 2000 = 2500ms, full audio_path preserved
        assert win.project["lines"][1]["start_ms"] == 2500
        assert win.project["lines"][1]["end_ms"] == 3500
        assert win.project["audio_path"] == str(audio_file)

        win.txt_lyrics.setPlainText("你好\n新")
        win._run_ai_align(wait=True)
        assert len(captured_align_args) == 1
        assert [l["line_id"] for l in win.project["lines"]] == ["line_1", "aligned_clip"]
        assert win.project["lines"][1]["start_ms"] == 2600
        assert win.project["lines"][1]["end_ms"] == 3400

        # 4. _start_video_export passes clip_start_ms / clip_end_ms automatically
        seen_export_kwargs: list[dict] = []

        class _StubExporter:
            last_export_stats = {}

            def export_video(self, proj, mode, **kw):
                seen_export_kwargs.append(dict(kw))
                return mode["output_path"]

        win._video_exporter_factory = lambda: _StubExporter()
        w = win._start_video_export({"mode": "transparent_webm_alpha", "output_path": str(tmp_path / "out.webm")}, {"width": 640, "height": 360, "fps": 10})
        assert w is not None
        w.wait(5000)
        app.processEvents()
        assert seen_export_kwargs[-1]["clip_start_ms"] == 2000
        assert seen_export_kwargs[-1]["clip_end_ms"] == 6000

        # 5. VideoRenderPipeline PNG sequence range export outputs exact frame count & shifted timing
        png_dir = tmp_path / "png_seq"
        pipeline = VideoRenderPipeline()
        out = pipeline.export_video(
            win.project,
            {"mode": "png_sequence", "output_dir": str(png_dir)},
            width=320,
            height=180,
            fps=10,
            clip_start_ms=2000,
            clip_end_ms=3500,
        )
        assert out == str(png_dir)
        frames = sorted(png_dir.glob("frame_*.png"))
        assert 14 <= len(frames) <= 16
        assert int(pipeline.last_export_stats.get("clip_start_ms", -1)) == 2000

        # 6. Alt+X clears In/Out range
        alt_x = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_X, Qt.KeyboardModifier.AltModifier)
        assert win._handle_shortcut_key_event(alt_x) is True
        assert win._get_active_in_out_range_ms() is None
    finally:
        win.close()


def test_export_remembers_last_export_folder_separately_from_open_folder(tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QApplication, QFileDialog
    import app.ui.theme as theme_mod
    import app.ui.main_window as mw_mod

    app = QApplication.instance() or QApplication([])
    settings_path = tmp_path / "settings.json"
    open_dir = tmp_path / "open_src"
    export_dir = tmp_path / "export_out"
    open_dir.mkdir()
    export_dir.mkdir()
    media_file = open_dir / "新年快乐.mp4"
    media_file.write_bytes(b"fake")

    settings_file = settings_path
    monkeypatch.setattr(theme_mod, "_theme_settings_file_path", lambda settings_path=None: settings_file)
    seen_save_args: list[str] = []

    def _fake_save(parent, caption, dir_path="", filter_str=""):
        seen_save_args.append(dir_path)
        return str(export_dir / "新年快乐_karaoke.ass"), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", _fake_save)
    monkeypatch.setattr(mw_mod.QMessageBox, "information", lambda *a, **kw: mw_mod.QMessageBox.StandardButton.Ok)

    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win._remember_open_dir(media_file)
        win.project["source_media_path"] = str(media_file)
        win.project["lines"] = _make_sample_two_line_project()["lines"]

        # First export falls back to open_dir, then saves export_dir separately
        win._export_ass()
        assert Path(seen_save_args[-1]).parent == open_dir
        assert win._last_open_dir() == str(open_dir)
        assert win._last_export_dir() == str(export_dir)
        assert theme_mod.load_saved_last_export_dir(settings_path) == str(export_dir)

        # Fresh window remembers export_dir automatically for video/subtitle exports while keeping open_dir intact
        win2 = mw_mod.KaraokeStudioWindow()
        try:
            win2._prompt_save_on_close = False
            assert win2._last_export_dir() == str(export_dir)
            assert win2._last_open_dir() == str(open_dir)
            win2.project["source_media_path"] = str(media_file)
            win2._export_video_mode("burn_in")
            assert Path(seen_save_args[-1]).parent == export_dir
        finally:
            win2.close()
    finally:
        win.close()


def test_context_aware_panel_maximize_and_expanded_two_column_layouts() -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication
    import app.ui.main_window as mw_mod

    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.show()
        win.resize(1440, 860)
        app.processEvents()

        # Focus a visible production control, not the hidden compatibility button.
        win.left_dock_tabs.setCurrentIndex(0)
        win.primary_dropzone.setFocus()
        app.processEvents()
        grave_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_QuoteLeft, Qt.KeyboardModifier.NoModifier, "`")
        assert win._handle_shortcut_key_event(grave_ev) is True
        assert win._maximized_panel == "left"
        assert win._is_stage_maximized is False
        assert win.left_dock_tabs.isVisible()
        assert not win.stage_panel.isVisible()
        assert not win.inspector_tabs.isVisible()
        assert not win.tl_panel.isVisible()
        assert win._panel_max_bar.isVisible()
        # The latest media workbench preserves its guided vertical pipeline when
        # maximized; the separate AI review workspace still uses its two-column split.
        assert win._media_main_layout is None
        assert win._media_content.isAncestorOf(win.primary_dropzone)
        assert getattr(win._ai_studio_main_layout, "_split_container_ai_studio", None) is not None

        # Restore via button/shortcut
        win._toggle_stage_maximize(False)
        app.processEvents()
        assert win._maximized_panel is None
        assert getattr(win._media_main_layout, "_split_container_media", None) is None
        assert win.stage_panel.isVisible()

        # 2. Maximize Right Inspector when inside inspector_tabs (Style + Export split into 2 columns)
        win.inspector_tabs.setCurrentIndex(1)
        win.btn_burn_in_export.setFocus()
        app.processEvents()
        assert win._handle_shortcut_key_event(grave_ev) is True
        assert win._maximized_panel == "right"
        assert win.inspector_tabs.isVisible()
        assert not win.left_dock_tabs.isVisible()
        assert not win.stage_panel.isVisible()
        assert getattr(win._export_main_layout, "_split_container_export", None) is not None
        assert getattr(win._effects_main_layout, "_split_container_effects", None) is not None
        # Restore restores single column layout & progress wrap remains last item
        esc_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        assert win._handle_shortcut_key_event(esc_ev) is True
        assert win._maximized_panel is None
        assert getattr(win._export_main_layout, "_split_container_export", None) is None
        assert win.inspector_tabs.widget(1).layout().itemAt(win.inspector_tabs.widget(1).layout().count() - 1).widget() is win.export_footer
        assert win.export_footer.isAncestorOf(win.export_progress_wrap)

        # 3. Maximize Timeline panel when timeline_widget has focus
        win.timeline_widget.setFocus()
        app.processEvents()
        dot_ev = QKeyEvent(QKeyEvent.Type.KeyPress, 0, Qt.KeyboardModifier.NoModifier, "·")
        assert win._handle_shortcut_key_event(dot_ev) is True
        assert win._maximized_panel == "timeline"
        assert win.tl_panel.isVisible()
        assert not win.upper_splitter.isVisible()
        win._toggle_stage_maximize(False)
        app.processEvents()
        assert win._maximized_panel is None
        assert win.upper_splitter.isVisible()
    finally:
        win.close()


def test_safe_frame_button_below_preview_and_removed_from_settings() -> None:
    app = _ensure_app()
    win = KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.resize(1280, 820)
        win.show()
        app.processEvents()

        # 1. Removed from SettingsDialog (Sync & Timeline page)
        sd = SettingsDialog(win, initial_page="sync_timeline")
        try:
            assert not hasattr(sd, "chk_safe_guide")
            assert not hasattr(sd, "lbl_safe_guide")
        finally:
            sd.close()

        # 2. Placed as a compact toggle button below the video preview without text/icon compression
        btn = win.btn_stage_safe_frame
        assert btn.isVisible()
        assert btn.isCheckable()
        assert not btn.icon().isNull()
        for lang in ("zh", "zh-TW", "en"):
            win.set_language(lang)
            app.processEvents()
            # The current monitor control is intentionally icon-only, not a
            # localized text button sized from QPushButton's generic padding hint.
            assert (btn.width(), btn.height()) == (26, 26)
            assert btn.text() == ""
            assert btn.iconSize().width() < btn.width()
            assert btn.toolTip()
        prev_bottom = win.preview_widget.mapTo(win, win.preview_widget.rect().bottomLeft()).y()
        btn_top = btn.mapTo(win, btn.rect().topLeft()).y()
        assert btn_top >= prev_bottom

        # 3. Toggling updates project style_preset["safe_title_guide"] immediately
        assert win.project["style_preset"]["safe_title_guide"] is False
        btn.click()
        app.processEvents()
        assert btn.isChecked() is True
        assert win.chk_safe_guide.isChecked() is True
        assert win.project["style_preset"]["safe_title_guide"] is True
        btn.click()
        app.processEvents()
        assert win.project["style_preset"]["safe_title_guide"] is False
    finally:
        win.close()


def test_nle_aesthetic_panels_scrubbable_inputs_and_timeline_ergonomics(tmp_path: Path) -> None:
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QEnterEvent, QMouseEvent
    from app.ui.theme import MediaFilenameField, ScrubbableSpinBox, SlimScrubberSlider

    app = _ensure_app()
    win = KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.resize(1380, 860)
        win.show()
        app.processEvents()

        # Phase 1: Left panel hides multi-line inline tips, renders filename-only field + badge, full path in tooltip
        assert isinstance(win.lbl_audio_path, MediaFilenameField)
        sample_path = str(tmp_path / "demo_sub" / "vocal_master_take.wav")
        win.lbl_audio_path.setText(sample_path)
        win.project["duration_ms"] = 125000
        win._update_media_status_banner()
        assert win.lbl_audio_path.text() == sample_path
        assert win.lbl_audio_path.toolTip() == sample_path
        assert "WAV" in win.lbl_audio_path._meta_badge
        assert win.btn_left_import.isVisible()
        assert win.btn_left_help.isVisible() and "?" in win.btn_left_help.text()
        assert len(win.btn_left_help.toolTip().strip()) > 20
        assert win.lbl_workflow_guide.isHidden()
        assert win.lbl_lyrics_protected.isHidden()
        assert win.lbl_ai_align_hint.isHidden()

        # Phase 2: Center preview & minimal DaVinci transport bar
        assert isinstance(win.stage_scrub_slider, SlimScrubberSlider)
        assert win.stage_scrub_slider._track_h == 3.0
        QApplication.sendEvent(
            win.stage_scrub_slider,
            QEnterEvent(QPointF(10, 5), QPointF(10, 5), QPointF(100, 100)),
        )
        assert win.stage_scrub_slider._track_h == 5.0
        QApplication.sendEvent(win.stage_scrub_slider, QEvent(QEvent.Type.Leave))
        assert win.stage_scrub_slider._track_h == 3.0

        assert win.btn_play.text() == ""
        assert not win.btn_play.icon().isNull()
        assert win.btn_loop_toggle.text() == "" and win.btn_loop_toggle.isCheckable()
        assert win.lbl_bpm_badge.isHidden()
        assert win.preview_zoom_combo.count() == 3
        win.preview_zoom_combo.setCurrentIndex(1)  # 50%
        app.processEvents()
        assert win.preview_widget._zoom_mode == 0.5
        win.preview_zoom_combo.setCurrentIndex(0)  # Fit
        app.processEvents()
        assert win.preview_widget._zoom_mode == "fit"

        # Phase 3: Right Inspector collapsible accordions & horizontal drag-to-scrub inputs
        assert isinstance(win.sp_font_size, ScrubbableSpinBox)
        le = win.sp_font_size.lineEdit()
        assert le is not None
        orig_fs = win.sp_font_size.value()
        press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(10, 10),
            QPointF(100, 100),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(40, 10),
            QPointF(130, 100),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        release = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(40, 10),
            QPointF(130, 100),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(le, press)
        QApplication.sendEvent(le, move)
        QApplication.sendEvent(le, release)
        app.processEvents()
        assert win.sp_font_size.value() > orig_fs

        # Label drag scrubbing on bound micro-grid label
        orig_mh = win.sp_margin_h.value()
        QApplication.sendEvent(win.lbl_micro_mh, press)
        QApplication.sendEvent(win.lbl_micro_mh, move)
        QApplication.sendEvent(win.lbl_micro_mh, release)
        app.processEvents()
        assert win.sp_margin_h.value() > orig_mh

        # Phase 4: Icon-first 28x28px timeline toolbar buttons with action+shortcut tooltips
        icon_btns = (
            win.btn_prev_tok,
            win.btn_next_tok,
            win.btn_split_tok,
            win.btn_merge_tok,
            win.btn_verify_tok,
            win.btn_line_left,
            win.btn_line_right,
            win.btn_tl_marker,
            win.btn_tl_set_in,
            win.btn_tl_set_out,
            win.btn_tl_clear_loop,
            win.btn_tl_snap,
            win.btn_zoom_out,
            win.btn_zoom_in,
            win.btn_zoom_fit,
            win.btn_add_audio_track,
            win.btn_auto_align,
            win.btn_ab_switch,
            win.btn_ghost_overlay,
        )
        # The visible one-row NLE toolbar uses 26px buttons; retained legacy
        # overflow actions keep their original 28px compatibility widgets.
        assert win.nle_timeline_toolbar.height() == 36
        for ib in icon_btns:
            expected_size = 26 if win.nle_timeline_toolbar.isAncestorOf(ib) else 28
            assert ib.width() == expected_size and ib.height() == expected_size
            assert ib.text() == ""
            assert not ib.icon().isNull()
            assert ib.toolTip().strip()
        # Timeline paint completes cleanly under desaturated clip/waveform palette
        win.timeline_widget.repaint()
        win.preview_widget.repaint()
    finally:
        win.close()


def test_subtitle_style_inspector_strict_nle_grid() -> None:
    """Verify strict 92px+12px+1fr grid alignment, micro-components, overflow menu, slider feather, and neutral numeric color."""
    from PySide6.QtCore import QPoint
    from app.ui.theme import ColorSwatchPill, InspectorRow, ScrubNumberField, SliderNumberInput, StudioColors, build_studio_qss

    app = _ensure_app()
    win = KaraokeStudioWindow()
    win.show()
    app.processEvents()

    try:
        # 1. Left-aligned section headers & default expand states
        assert win.sec_basic.toggle_btn.isChecked() is True
        assert win.sec_colors.toggle_btn.isChecked() is True
        assert win.sec_stroke.toggle_btn.isChecked() is False
        assert win.sec_adv_extra.toggle_btn.isChecked() is False
        assert win.sec_ruby.toggle_btn.isChecked() is False

        # Expand all 5 style accordions to measure exact global X alignment
        for sec in (win.sec_basic, win.sec_colors, win.sec_stroke, win.sec_adv_extra, win.sec_ruby):
            sec.set_expanded(True)
        app.processEvents()

        # 2. Every right-column control shares exact 92px + 12px horizontal alignment
        def _win_x(w) -> int:
            return w.mapTo(win, QPoint(0, 0)).x()

        ref_x = _win_x(win.wipe_style_combo)
        assert win.lbl_wipe.width() == 92
        assert _win_x(win.layout_combo) == ref_x
        assert _win_x(win.pos_dual_wrap) == ref_x
        assert _win_x(win.btn_apply_line_style) == ref_x
        assert _win_x(win.chk_sung_gradient) == ref_x
        assert _win_x(win.sp_stroke.parentWidget()) == ref_x
        assert _win_x(win.feather_slider_wrap) == ref_x
        assert _win_x(win.chk_trans) == ref_x
        assert _win_x(win.chk_glow) == ref_x
        assert _win_x(win.chk_sparkles) == ref_x
        assert _win_x(win.chk_ruby) == ref_x
        assert _win_x(win.chk_ruby_animate) == ref_x
        assert _win_x(win.chk_ruby_follow_colors) == ref_x
        assert _win_x(win.chk_ruby_shadow) == ref_x

        # 3. No trailing colons on inspector labels + consistent '行距' terminology
        for lbl in (
            win.lbl_preset,
            win.lbl_wipe,
            win.lbl_layout,
            win.lbl_font,
            win.lbl_spacing,
            win.lbl_margins,
            win.lbl_unsung,
            win.lbl_sung_grad,
            win.lbl_duet_cols,
            win.lbl_out_stroke,
            win.lbl_in_stroke,
            win.lbl_sung_stroke,
            win.lbl_glow_shadow,
            win.lbl_feather_row,
            win.lbl_fx_options,
            win.lbl_ruby_enable,
            win.lbl_ruby_stroke,
            win.lbl_ruby_shadow,
        ):
            assert not lbl.text().endswith(":")
            assert not lbl.text().endswith("：")
        assert win.lbl_micro_line_h.text() == "行距"

        # 4. Preset bar: compact 26x26 icon buttons + '...' overflow menu owning delete & .kstyle actions
        assert win.btn_save_preset.width() == 26 and win.btn_save_preset.height() == 26
        assert win.btn_dup_preset.width() == 26 and win.btn_dup_preset.height() == 26
        assert win.btn_preset_more.width() == 26 and win.btn_preset_more.height() == 26
        assert win.preset_more_menu.actions()
        assert win.act_menu_del_preset in win.preset_more_menu.actions()
        assert win.act_menu_imp_tpl in win.preset_more_menu.actions()
        assert win.act_menu_exp_tpl in win.preset_more_menu.actions()
        assert not win.sec_adv_extra.isAncestorOf(win.btn_export_tpl)
        assert not win.sec_adv_extra.isAncestorOf(win.btn_import_tpl)

        # Verify '...' overflow menu opens cleanly without NameError on QPoint
        from PySide6.QtCore import QTimer as _QTimer
        _QTimer.singleShot(30, win.preset_more_menu.close)
        win.btn_preset_more.click()
        app.processEvents()

        # Typography / Spacing / Margins Reset buttons restore preset defaults
        for rb in (win.btn_reset_font, win.btn_reset_spacing, win.btn_reset_margins):
            assert rb.width() == 28 and rb.height() == 28
            assert not rb.icon().isNull()
        orig_fs = win.sp_font_size.value()
        win.sp_font_size.setValue(96)
        win.btn_reset_font.click()
        assert win.sp_font_size.value() == orig_fs

        orig_ls = win.sp_letter_spacing.value()
        win.sp_letter_spacing.setValue(12.0)
        win.btn_reset_spacing.click()
        assert win.sp_letter_spacing.value() == orig_ls

        orig_mh = win.sp_margin_h.value()
        win.sp_margin_h.setValue(240)
        win.btn_reset_margins.click()
        assert win.sp_margin_h.value() == orig_mh

        # Effects options stack inside sec_adv_extra is not vertically compressed
        assert win.chk_trans.height() >= 20
        assert win.chk_glow.height() >= 20
        assert win.chk_sparkles.height() >= 20
        assert win.chk_sparkles.geometry().bottom() > win.chk_glow.geometry().bottom() > win.chk_trans.geometry().bottom()
        assert win.chk_sparkles.geometry().bottom() <= win.chk_sparkles.parentWidget().height()

        # 5. Inline-prefixed ScrubNumberField + SliderNumberInput for Feather
        assert isinstance(win.feather_slider_wrap, SliderNumberInput)
        assert win.feather_slider_wrap.field.width() == 68
        win.feather_slider_wrap.slider.setValue(42)
        app.processEvents()
        assert win.sp_feather.value() == 42

        # 6. Compact ColorSwatchPill replaces visible hex line edits while staying synced
        unsung_pill = win.color_swatches[win.ed_unsung]
        assert isinstance(unsung_pill, ColorSwatchPill)
        assert win.ed_unsung.isHidden() is True
        win.ed_unsung.setText("#12AB34")
        app.processEvents()
        assert unsung_pill._color_hex == "#12AB34"

        # 7. Ruby stroke and shadow are split onto separate InspectorRow lines; shadow is a QCheckBox + numeric depth + reset
        assert win.sp_ruby_stroke_w.parentWidget().parentWidget() is not win.chk_ruby_shadow.parentWidget()
        assert win.chk_ruby_shadow.mapTo(win, QPoint(0, 0)).y() > win.sp_ruby_stroke_w.mapTo(win, QPoint(0, 0)).y()
        assert type(win.chk_ruby_shadow) is QCheckBox
        assert win.sp_ruby_shadow_depth.isEnabled() is True
        win.sp_ruby_shadow_depth.setValue(4.5)
        app.processEvents()
        assert win.project["style_preset"]["ruby"]["shadow_depth"] == 4.5
        win.btn_reset_ruby_shadow.click()
        assert win.sp_ruby_shadow_depth.value() == 1.8
        win.chk_ruby_shadow.setChecked(False)
        app.processEvents()
        assert win.sp_ruby_shadow_depth.isEnabled() is False
        win.chk_ruby_shadow.setChecked(True)
        app.processEvents()
        assert win.sp_ruby_shadow_depth.isEnabled() is True

        # 8. Outer & inner strokes share one row; Pre-roll & Post-roll share one row
        assert abs(win.sp_stroke.mapTo(win, QPoint(0, 0)).y() - win.sp_inner_stroke.mapTo(win, QPoint(0, 0)).y()) <= 2
        assert abs(win.sp_timing_pre_roll.mapTo(win, QPoint(0, 0)).y() - win.sp_timing_post_roll.mapTo(win, QPoint(0, 0)).y()) <= 2

        # 9. Indicator base/overlay fill & stroke use labeled ColorSwatchPills
        for ed_ind in (win.ed_ind_fill, win.ed_ind_stroke, win.ed_ind_ov_fill, win.ed_ind_ov_stroke):
            pill = win.color_swatches[ed_ind]
            assert isinstance(pill, ColorSwatchPill)
            assert pill._label_widget is not None and pill._label_widget.text().strip()
            assert ed_ind.isHidden() is True

        # 10. Indicator stroke & shadow are split into 2 rows, with chk_ind_shadow placed first + numeric depth + reset
        win.sec_indicator.set_expanded(True)
        app.processEvents()
        assert win.chk_ind_shadow.mapTo(win, QPoint(0, 0)).y() > win.sp_ind_stroke_w.mapTo(win, QPoint(0, 0)).y()
        assert win.chk_ind_shadow.mapTo(win, QPoint(0, 0)).x() < win.sp_ind_shadow_depth.mapTo(win, QPoint(0, 0)).x()
        win.sp_ind_shadow_depth.setValue(5.0)
        app.processEvents()
        assert win.project["style_preset"]["indicator"]["shadow_depth"] == 5.0
        win.btn_reset_ind_shadow.click()
        assert win.sp_ind_shadow_depth.value() == 2.0
        win.chk_ind_shadow.setChecked(False)
        app.processEvents()
        assert win.sp_ind_shadow_depth.isEnabled() is False
        win.chk_ind_shadow.setChecked(True)
        app.processEvents()
        assert win.sp_ind_shadow_depth.isEnabled() is True

        # 11. Chinese UI omits English suffixes on Transition and Indicator section titles
        assert win.sec_transition.title() == "过渡转场"
        assert win.sec_indicator.title() == "倒数指示灯"
        assert tr("zh-TW", "sec_effects_transition") == "過渡轉場"
        assert tr("zh-TW", "sec_effects_indicator") == "倒數指示燈"

        # 12. All numeric-row reset buttons work & restore preset defaults
        for rb in getattr(win, "_style_reset_buttons", []):
            assert rb.width() == 28 and rb.height() == 28
            assert not rb.icon().isNull()
        orig_stroke = win.sp_stroke.value()
        win.sp_stroke.setValue(9.0)
        win.btn_reset_strokes.click()
        assert win.sp_stroke.value() == orig_stroke
        win.sp_feather.setValue(55)
        win.btn_reset_feather.click()
        assert win.sp_feather.value() == 18
        orig_pre = win.sp_timing_pre_roll.value()
        win.sp_timing_pre_roll.setValue(5000)
        win.btn_reset_timing_rolls.click()
        assert win.sp_timing_pre_roll.value() == orig_pre

        # 13. QSS keeps ScrubbableSpin neutral (#E5E5EA) at rest and uses #2D8CFF on hover/focus/scrub
        qss = build_studio_qss("studio_dark")
        spin_block = qss.split("QSpinBox#ScrubbableSpin, QDoubleSpinBox#ScrubbableSpin {")[1].split("}")[0]
        assert f"color: {StudioColors.TEXT_PRIMARY};" in spin_block
        assert f"color: {StudioColors.ACCENT_CYAN};" not in spin_block
        assert f"color: {StudioColors.ACCENT_PRIMARY};" in qss
    finally:
        win.close()


def test_media_file_pill_elision_tracks_label_resize():
    from app.ui.theme import MediaFilePill
    application = QApplication.instance() or QApplication([])
    pill = MediaFilePill()
    path = "D:/media/LP548_大地回春.mov"
    pill.set_file_path(path)
    pill.show()
    try:
        for width in (400, 160, 90, 280):
            pill.resize(width, 28)
            application.processEvents()
            label = pill.name_lbl
            assert label.fontMetrics().horizontalAdvance(label.text()) <= label.contentsRect().width()
            assert pill.display_text == "LP548_大地回春.mov"
            assert label.accessibleName() == pill.display_text
            assert pill.toolTip() == path
            assert pill.badge_lbl.text() == "MOV"
        pill.set_file_path("")
        application.processEvents()
        assert pill.badge_lbl.isHidden()
        assert pill.display_text == "—"
    finally:
        pill.close()


def test_export_panel_davinci_deliver_workflow(tmp_path: Path) -> None:
    app = _ensure_app()
    from app.ui.theme import InspectorRow, StudioColors

    win = KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.project = _make_sample_two_line_project(dur_ms=10000)
        win.show()
        win.resize(1360, 860)
        win.inspector_tabs.setCurrentIndex(1)
        app.processEvents()

        # 1. Pinned Top Mode Segmented Control & Sticky Footer CTA (cancel hidden when idle)
        assert win.btn_exp_mode_burn.isChecked() is True
        assert win.btn_burn_in_export.isVisible() is True
        assert win.btn_burn_in_export.objectName() == "PrimaryBtn"
        assert StudioColors.ACCENT_PRIMARY == "#2D8CFF"
        assert win.export_progress_wrap.isVisible() is False
        assert win.btn_cancel_render.isVisible() is False

        # 2. Strict 92px left-aligned colonless InspectorRow grid across visible Export rows
        for row in win._export_scroll.findChildren(InspectorRow):
            if row.isVisible() and row.label is not None:
                assert row.label.width() == 92
                assert not row.label.text().endswith((":", "："))

        # 3. Burn-in Mode: filtered codecs, visible background pill, filename-only & cache-stem sanitization
        burn_codes = [win.export_format_combo.itemData(i) for i in range(win.export_format_combo.count())]
        assert burn_codes == ["mp4_h264", "mp4_h265", "mov_prores422"]
        assert win.row_bg_media.isVisible() is True
        assert win.row_alpha_channel.isVisible() is False

        raw_bg = r"D:\261002 CNY Visualizer\LP548_大地回春.mov"
        raw_inst_cache = str(tmp_path / "_studio_cache" / "757109c146e0ae07_instrumental_stem.wav")
        win.ed_bg_media.setText(raw_bg)
        win.ed_inst_audio.setText(raw_inst_cache)
        app.processEvents()
        assert "261002 CNY Visualizer" not in win.bg_file_pill.name_lbl.text()
        assert "LP548" in win.bg_file_pill.name_lbl.text()
        assert win.bg_file_pill.badge_lbl.text() == "MOV"
        assert win.bg_file_pill.toolTip() == raw_bg
        assert "_studio_cache" not in win.inst_file_pill.name_lbl.text()
        assert "757109c146e0ae07" not in win.inst_file_pill.name_lbl.text()
        # Responsive pills may elide status text; canonical display and accessibility
        # names must retain the full friendly status rather than an internal cache stem.
        assert win.inst_file_pill.display_text == tr(win.ui_lang, "inst_cache_matched")
        assert win.inst_file_pill.name_lbl.accessibleName() == win.inst_file_pill.display_text
        assert win.inst_file_pill.name_lbl.fontMetrics().horizontalAdvance(win.inst_file_pill.name_lbl.text()) <= win.inst_file_pill.name_lbl.contentsRect().width()
        assert win.inst_file_pill.badge_lbl.text() == "WAV"
        assert win.inst_file_pill.toolTip() == raw_inst_cache

        # Live spec summary in Burn-in mode
        idx_25 = win.export_fps_combo.findData(25)
        win.export_fps_combo.setCurrentIndex(idx_25)
        app.processEvents()
        sum_burn = win.lbl_export_summary.text()
        assert "MP4 · H.264" in sum_burn
        assert "25fps" in sum_burn
        assert tr(win.ui_lang, "exp_sum_full") in sum_burn

        # 4. Interactive Export Range segmented toggle ([全曲] vs [选区 (In/Out)])
        assert win.btn_scope_full.isChecked() is True
        assert win.btn_scope_range.isEnabled() is False
        win._seek_ms(1000)
        win._mark_loop_bound(True)
        win._seek_ms(5000)
        win._mark_loop_bound(False)
        app.processEvents()
        assert win.btn_scope_range.isEnabled() is True
        assert win.btn_scope_range.isChecked() is True
        assert win._get_export_selected_range_ms() == (1000, 5000)
        win.btn_scope_full.click()
        app.processEvents()
        assert win._get_export_selected_range_ms() is None
        assert win._get_active_in_out_range_ms() == (1000, 5000)

        # Mute audio removes audio streams cleanly
        idx_mute = win.export_audio_combo.findData("mute")
        win.export_audio_combo.setCurrentIndex(idx_mute)
        mute_mode = win._build_composite_mode_dict(win.project, str(tmp_path / "silent.mp4"))
        assert mute_mode["audio_streams"] == []
        assert mute_mode["original_audio_path"] == ""

        # 5. Alpha Mode: hides background, defaults audio to mute, shows RGBA badge + checkerboard icon
        win.btn_exp_mode_alpha.click()
        app.processEvents()
        alpha_codes = [win.export_format_combo.itemData(i) for i in range(win.export_format_combo.count())]
        assert alpha_codes[:4] == ["mov_prores4444", "mov_hevc_alpha", "webm_alpha", "mov_qtrle"]
        assert win.row_bg_media.isVisible() is False
        assert win.row_alpha_channel.isVisible() is True
        assert win.export_audio_combo.currentData() == "mute"
        assert win.lbl_export_summary_icon.isVisible() is True
        assert "ProRes 4444 Alpha" in win.lbl_export_summary.text()

        # 6. Subtitles Mode: shows 2x2 cards, updates CTA + live summary line count
        win.btn_exp_mode_subs.click()
        app.processEvents()
        assert win.sub_box.isVisible() is True
        assert win.sec_export_video.isVisible() is False
        assert win.btn_burn_in_export.text() == tr(win.ui_lang, "btn_export_sub_cta")
        win.card_sub_srt.click()
        app.processEvents()
        assert win._selected_sub_format == "srt"
        assert "SRT" in win.lbl_export_summary.text()
        assert "2" in win.lbl_export_summary.text()

        # 7. Project Packaging (.kpack / .kproj + deps) relocated to top-right '...' utility popover
        assert not hasattr(win, "sec_export_archive")
        assert win.act_utils_kpack in win.export_utils_menu.actions()
        assert win.act_utils_unpack in win.export_utils_menu.actions()
        assert win.act_utils_kproj in win.export_utils_menu.actions()
        assert win.act_export_deps_status in win.export_utils_menu.actions()
    finally:
        win.close()


def test_lyrics_editor_premiere_captions_workflow(tmp_path: Path) -> None:
    app = _ensure_app()
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from app.ui.theme import (
        CAPTION_INDEX_ROLE,
        CAPTION_ROLE_KEY_ROLE,
        CAPTION_SLASH_TEXT_ROLE,
        CAPTION_STATUS_ROLE,
        CAPTION_TEXT_ROLE,
        CAPTION_TIME_ROLE,
        StudioColors,
    )

    win = KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        proj = _make_sample_two_line_project(dur_ms=10000)
        # Line 0: verified, Line 1: needs_review, Line 2: low_confidence
        for tok in proj["lines"][0]["tokens"]:
            tok["status"] = "verified"
        proj["lines"][0]["role"] = "male"
        for tok in proj["lines"][1]["tokens"]:
            tok["status"] = "needs_review"
        proj["lines"][1]["role"] = "female"
        proj["lines"].append({
            "line_id": "line_3",
            "role": "chorus",
            "start_ms": 6240,
            "end_ms": 9180,
            "tokens": [
                {"token_id": "l3_t1", "text": "星", "start_ms": 6240, "end_ms": 7500, "confidence": 0.35, "status": "low_confidence", "lang": "zh"},
                {"token_id": "l3_t2", "text": "辰", "start_ms": 7500, "end_ms": 9180, "confidence": 0.92, "status": "verified", "lang": "zh"},
            ],
        })
        win.project = proj
        win.show()
        win.resize(1360, 860)
        win.left_dock_tabs.setCurrentIndex(1)
        win._refresh_views()
        app.processEvents()

        # 1. Premiere Blue theme & 2-row compact header (36px toolbar + 32px filter bar + 28px sticky footer)
        assert StudioColors.ACCENT_PRIMARY == "#2D8CFF"
        assert win.lyrics_toolbar.height() == 36
        assert win.lyrics_filter_bar.height() == 32
        assert win.lyrics_footer.height() == 28
        assert win.btn_line_tap.objectName() == "PrimaryBtn"
        assert "Tab" in win.btn_next_flag.toolTip()
        for icon_btn in (win.btn_add_line, win.btn_del_line, win.btn_sync_line_tracks, win.btn_lyrics_more):
            assert icon_btn.width() == 28 and icon_btn.height() == 28
            assert icon_btn.text() == ""
        assert win.act_menu_convert_hans in win.lyrics_more_menu.actions()
        assert win.act_menu_convert_hant in win.lyrics_more_menu.actions()
        assert not win.ed_sheet_line_text.isVisible()

        # 2. Two-line caption cards store untruncated timecode, vocal role, and status hierarchy
        assert win.lyrics_list.count() == 3
        assert win.lyrics_list.item(0).data(CAPTION_STATUS_ROLE) == "verified"
        assert win.lyrics_list.item(0).data(CAPTION_ROLE_KEY_ROLE) == "male"
        assert win.lyrics_list.item(2).data(CAPTION_TIME_ROLE) == "00:06.24 → 00:09.18"
        assert win.lyrics_list.item(2).data(CAPTION_STATUS_ROLE) == "low_confidence"
        assert win.lyrics_list.item(2).data(CAPTION_TEXT_ROLE) == "星辰"

        # 3. Sticky progress footer shows verified count & percentage
        assert win.lyrics_progress_bar.value() == 33
        assert "1/3" in win.lbl_conf_summary.text()
        assert "33%" in win.lbl_conf_summary.text()

        # 4. Interactive filter pills & search isolate matching caption cards cleanly
        assert "3" in win.btn_filter_all.text()
        assert "1" in win.btn_filter_pending.text()
        assert "1" in win.btn_filter_low.text()

        win.btn_filter_pending.click()
        app.processEvents()
        assert win.lyrics_list.count() == 1
        assert win.lyrics_list.item(0).data(CAPTION_INDEX_ROLE) == 1
        # Clicking filtered card still activates the underlying line & seeks correctly
        win._on_lyrics_table_row_activated(0)
        assert win.timeline_widget.selected_line_id == proj["lines"][1]["line_id"]

        win.btn_filter_low.click()
        app.processEvents()
        assert win.lyrics_list.count() == 1
        assert win.lyrics_list.item(0).data(Qt.ItemDataRole.UserRole) == "line_3"

        win.btn_filter_all.click()
        win.ed_lyrics_search.setText("星辰")
        app.processEvents()
        assert win.lyrics_list.count() == 1
        assert win.lyrics_list.item(0).data(Qt.ItemDataRole.UserRole) == "line_3"
        win.ed_lyrics_search.clear()
        app.processEvents()
        assert win.lyrics_list.count() == 3

        # 5. Clean plain-text inline editing (no `/` delimiters) & Esc cancel
        assert win.lyrics_list.start_inline_edit(2) is True
        assert win.lyrics_list.is_inline_editing() is True
        assert win.lyrics_list.inline_edit_input.text() == "星辰"
        assert "/" not in win.lyrics_list.inline_edit_input.text()
        assert "/" not in win.lyrics_list.inline_edit_hint.text()
        assert "Enter" in win.lyrics_list.inline_edit_hint.text()
        esc_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        app.sendEvent(win.lyrics_list.inline_edit_input, esc_ev)
        app.processEvents()
        assert win.lyrics_list.is_inline_editing() is False
        assert win.lyrics_list.item(2).data(CAPTION_TEXT_ROLE) == "星辰"

        assert win.lyrics_list.start_inline_edit(2) is True
        win.lyrics_list.inline_edit_input.setText("浩瀚星空")
        win.lyrics_list._commit_inline_edit()
        app.processEvents()
        assert [t["text"] for t in win.project["lines"][2]["tokens"]] == ["浩", "瀚", "星", "空"]
        assert win.lyrics_list.item(2).data(CAPTION_TEXT_ROLE) == "浩瀚星空"
    finally:
        win.close()


def test_clean_inline_lyrics_editing_and_timestamp_preservation(tmp_path: Path) -> None:
    app = _ensure_app()
    from ai_worker.g2p_polyglot import auto_tokenize_lyrics, tokens_to_plain_text
    from app.ui.theme import CAPTION_TEXT_ROLE

    # 1. tokens_to_plain_text & auto_tokenize_lyrics unit behavior
    assert tokens_to_plain_text([{"text": "原"}, {"text": "野"}, {"text": "層"}]) == "原野層"
    assert tokens_to_plain_text([{"text": "Happy"}, {"text": "New"}, {"text": "Year"}]) == "Happy New Year"
    assert tokens_to_plain_text([{"text": "今"}, {"text": "天 "}, {"text": "Happy "}, {"text": "一"}, {"text": "下"}]) == "今天 Happy 一下"

    mixed = auto_tokenize_lyrics("祝福你 Happy New Year!")
    assert [t.text for t in mixed] == ["祝", "福", "你 ", "Happy ", "New ", "Year!"]
    assert tokens_to_plain_text(mixed) == "祝福你 Happy New Year!"

    win = KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        orig_chars = ["原", "野", "層", "層", "草", "如", "茵"]
        win.project["duration_ms"] = 10000
        win.project["lines"] = [
            {
                "line_id": "line_zh",
                "role": "default",
                "start_ms": 1000,
                "end_ms": 3800,
                "tokens": [
                    {
                        "token_id": f"t_{i}",
                        "text": ch,
                        "start_ms": 1000 + i * 400,
                        "end_ms": 1000 + (i + 1) * 400,
                        "status": "verified",
                        "confidence": 0.95,
                        "lang": "zh",
                        "sub_curves": [],
                    }
                    for i, ch in enumerate(orig_chars)
                ],
            },
            {
                "line_id": "line_en",
                "role": "default",
                "start_ms": 4000,
                "end_ms": 6000,
                "tokens": [
                    {"token_id": "e1", "text": "Happy", "start_ms": 4000, "end_ms": 4600, "status": "verified", "confidence": 0.9, "lang": "en", "sub_curves": []},
                    {"token_id": "e2", "text": "New", "start_ms": 4600, "end_ms": 5200, "status": "verified", "confidence": 0.9, "lang": "en", "sub_curves": []},
                    {"token_id": "e3", "text": "Year", "start_ms": 5200, "end_ms": 6000, "status": "verified", "confidence": 0.9, "lang": "en", "sub_curves": []},
                ],
            },
        ]
        win.show()
        win.left_dock_tabs.setCurrentIndex(1)
        win._refresh_views()
        app.processEvents()

        # Entering inline edit displays clean natural text with NO `/`
        assert win.lyrics_list.start_inline_edit(0) is True
        assert win.lyrics_list.inline_edit_input.text() == "原野層層草如茵"
        assert "/" not in win.lyrics_list.inline_edit_input.text()
        assert win.lyrics_list.inline_edit_hint.text() == "Enter 保存 · Esc 取消"

        # Case A: Typo fix (原野層層草如茵 -> 原野層層草如菌) preserves ALL timestamps identically
        orig_spans = [(t["start_ms"], t["end_ms"]) for t in win.project["lines"][0]["tokens"]]
        win.lyrics_list.inline_edit_input.setText("原野層層草如菌")
        win.lyrics_list._commit_inline_edit()
        app.processEvents()
        new_toks = win.project["lines"][0]["tokens"]
        assert [t["text"] for t in new_toks] == ["原", "野", "層", "層", "草", "如", "菌"]
        assert [(t["start_ms"], t["end_ms"]) for t in new_toks] == orig_spans

        # Case B: Inserting a Chinese character preserves prefix/suffix timestamps and stays monotonic
        assert win.lyrics_list.start_inline_edit(0) is True
        win.lyrics_list.inline_edit_input.setText("原野層層綠草如菌")
        win.lyrics_list._commit_inline_edit()
        app.processEvents()
        ins_toks = win.project["lines"][0]["tokens"]
        assert [t["text"] for t in ins_toks] == ["原", "野", "層", "層", "綠", "草", "如", "菌"]
        assert ins_toks[0]["start_ms"] == 1000 and ins_toks[0]["end_ms"] == 1400
        assert ins_toks[1]["start_ms"] == 1400 and ins_toks[1]["end_ms"] == 1800
        assert ins_toks[-1]["start_ms"] == 3400 and ins_toks[-1]["end_ms"] == 3800
        for idx_t, tk in enumerate(ins_toks):
            assert tk["start_ms"] < tk["end_ms"]
            if idx_t > 0:
                assert ins_toks[idx_t - 1]["end_ms"] <= tk["start_ms"]

        # Deleting a Chinese character preserves prefix/suffix timestamps and stays monotonic
        assert win.lyrics_list.start_inline_edit(0) is True
        win.lyrics_list.inline_edit_input.setText("原野層層草如菌")
        win.lyrics_list._commit_inline_edit()
        app.processEvents()
        del_toks = win.project["lines"][0]["tokens"]
        assert [t["text"] for t in del_toks] == ["原", "野", "層", "層", "草", "如", "菌"]
        assert del_toks[0]["start_ms"] == 1000 and del_toks[-1]["end_ms"] == 3800
        for idx_t, tk in enumerate(del_toks):
            assert tk["start_ms"] < tk["end_ms"]
            if idx_t > 0:
                assert del_toks[idx_t - 1]["end_ms"] <= tk["start_ms"]

        # Case C: Mixed Chinese + English line auto-tokenizes cleanly & preserves English spaces
        assert win.lyrics_list.start_inline_edit(1) is True
        assert win.lyrics_list.inline_edit_input.text() == "Happy New Year"
        win.lyrics_list.inline_edit_input.setText("祝福你 Happy New Year")
        win.lyrics_list._commit_inline_edit()
        app.processEvents()
        mix_toks = win.project["lines"][1]["tokens"]
        assert [t["text"] for t in mix_toks] == ["祝", "福", "你 ", "Happy ", "New ", "Year"]
        assert win.lyrics_list.item(1).data(CAPTION_TEXT_ROLE) == "祝福你 Happy New Year"
        assert mix_toks[-1]["start_ms"] == 5200 and mix_toks[-1]["end_ms"] == 6000
    finally:
        win.close()


def test_ai_lyrics_sync_panel_nle_layout_and_queue() -> None:
    app = _ensure_app()
    from app.ui.theme import (
        AI_QUEUE_IS_EMPTY_ROLE,
        InspectorRow,
        ProofreadingLineCard,
        format_ms_to_timecode,
    )

    assert format_ms_to_timecode(8786) == "00:08.78"
    assert format_ms_to_timecode(0) == "00:00.00"

    win = KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.project["duration_ms"] = 15000
        win.project["lines"] = [
            {
                "line_id": "ai_l1",
                "role": "default",
                "start_ms": 8000,
                "end_ms": 9500,
                "tokens": [
                    {"token_id": "at1", "text": "原", "start_ms": 8000, "end_ms": 8786, "confidence": 0.96, "status": "verified", "lang": "zh"},
                    {"token_id": "at2", "text": "回", "start_ms": 8786, "end_ms": 9500, "confidence": 0.74, "status": "needs_review", "lang": "zh"},
                ],
            },
            {
                "line_id": "ai_l2",
                "role": "default",
                "start_ms": 10000,
                "end_ms": 12000,
                "tokens": [
                    {"token_id": "at3", "text": "星", "start_ms": 10000, "end_ms": 11000, "confidence": 0.42, "status": "low_confidence", "lang": "zh"},
                    {"token_id": "at4", "text": "辰", "start_ms": 11000, "end_ms": 12000, "confidence": 0.91, "status": "verified", "lang": "zh"},
                ],
            },
        ]
        win.show()
        win.resize(1360, 860)
        win.left_dock_tabs.setCurrentIndex(2)
        win._refresh_views()
        app.processEvents()

        # 1. Compact 24px hardware bar & 2-mode switcher + collapsed Advanced accordion with preview
        assert win.ai_hw_bar.height() == 24
        assert win.ai_mode_track.height() == 30
        assert win.btn_ai_mode_align.isChecked() is True
        assert win.sec_ai_advanced.toggle_btn.isChecked() is False
        assert win.sec_ai_advanced.preview_lbl.isVisible() is True
        assert " · " in win.sec_ai_advanced.preview_lbl.text()

        # Preview updates dynamically when advanced engine changes
        win.ai_engine_combo.setCurrentIndex(win.ai_engine_combo.findData("mms_fa"))
        app.processEvents()
        assert "MMS-FA" in win.sec_ai_advanced.preview_lbl.text()

        # 2. Strict 92px colonless InspectorRow grid
        for row in win.ai_top_container.findChildren(InspectorRow):
            if row.isVisible() and row.label is not None:
                assert row.label.width() == 92
                assert not row.label.text().endswith((":", "："))

        # 3. Mode switching updates parameters and action CTA cleanly
        assert win.row_ai_source.isVisible() is True
        assert win._ai_studio_ops_row_w.isVisible() is True
        assert win.btn_ai_studio_transcribe.isVisible() is False

        win.btn_ai_mode_transcribe.click()
        app.processEvents()
        assert win.row_ai_source.isVisible() is False
        assert win._ai_studio_ops_row_w.isVisible() is False
        assert win.btn_ai_studio_transcribe.isVisible() is True

        win.btn_ai_mode_align.click()
        app.processEvents()
        assert win.row_ai_source.isVisible() is True

        # 4. Empty-void bug fixed: review list expands cleanly with no 110px cap
        assert win.ai_review_list.maximumHeight() > 1000
        assert win.ai_review_list.height() >= 150
        assert win.ai_review_box.minimumHeight() >= 260
        # Header border rule must be scoped to the header frame (not cascade onto pills/labels)
        assert win.ai_queue_header.styleSheet().lstrip().startswith("QFrame#AiQueueHeader")
        import app.ui.theme as _theme_mod
        import inspect as _inspect
        _src = _inspect.getsource(_theme_mod)
        assert _src.count("class InteractiveLyricLineLabel(") == 1
        assert _src.count("class ProofreadingLineCard(") == 1
        for _pill in (win.btn_ai_filter_all, win.btn_ai_filter_low, win.btn_ai_filter_pending):
            assert _pill.width() >= _pill.sizeHint().width()
            assert _pill.height() >= 24

        # 5. Summary progress & filter pills & line-grouped ProofreadingLineCard widgets
        assert win.ai_review_progress_bar.value() == 50
        assert "2/4" in win.lbl_ai_conf_report.text()
        assert "50%" in win.lbl_ai_conf_report.text()
        assert "2" in win.btn_ai_filter_all.text()
        assert "1" in win.btn_ai_filter_low.text()
        assert "1" in win.btn_ai_filter_pending.text()

        assert win.ai_review_list.count() == 2
        card0 = win.ai_review_list.itemWidget(win.ai_review_list.item(0))
        card1 = win.ai_review_list.itemWidget(win.ai_review_list.item(1))
        assert isinstance(card0, ProofreadingLineCard)
        assert isinstance(card1, ProofreadingLineCard)
        assert card0.lbl_idx.text() == "#01"
        assert card0.lbl_time.text() == "00:08.00 → 00:09.50"
        assert "74%" in card0.lbl_issue_pill.text()
        assert card1.lbl_idx.text() == "#02"
        assert card1.lbl_time.text() == "00:10.00 → 00:12.00"
        assert "42%" in card1.lbl_issue_pill.text()
        # Cards are not squashed into the legacy 32px row height
        for _it, _cd in ((win.ai_review_list.item(0), card0), (win.ai_review_list.item(1), card1)):
            assert win.ai_review_list.visualItemRect(_it).height() >= 60
            assert _cd.height() >= 60
            assert _cd.lyric_label.height() >= 21

        # Filter pills isolate low vs pending line cards
        win.btn_ai_filter_low.click()
        app.processEvents()
        assert win.ai_review_list.count() == 1
        assert win.ai_review_list.itemWidget(win.ai_review_list.item(0)).lbl_idx.text() == "#02"

        win.btn_ai_filter_pending.click()
        app.processEvents()
        assert win.ai_review_list.count() == 1
        assert win.ai_review_list.itemWidget(win.ai_review_list.item(0)).lbl_idx.text() == "#01"

        win.btn_ai_filter_all.click()
        app.processEvents()
        assert win.ai_review_list.count() == 2

        # Clicking an inline highlighted word seeks with 300ms pre-roll and selects token
        card0 = win.ai_review_list.itemWidget(win.ai_review_list.item(0))
        card0.lyric_label.wordClicked.emit("ai_l1", "at2", 8786)
        app.processEvents()
        assert win.timeline_widget.selected_line_id == "ai_l1"
        assert win.timeline_widget.selected_token_id == "at2"
        assert win._playhead_ms == max(0, 8786 - 300)

        # Clicking play-line button seeks to line start
        card1 = win.ai_review_list.itemWidget(win.ai_review_list.item(1))
        card1.btn_play_line.click()
        app.processEvents()
        assert win.timeline_widget.selected_line_id == "ai_l2"
        assert win._playhead_ms == 10000

        # Clicking verify-line button marks flagged tokens verified, dismisses card, updates progress
        card0 = win.ai_review_list.itemWidget(win.ai_review_list.item(0))
        card0.btn_verify_line.click()
        app.processEvents()
        assert win.ai_review_list.count() == 1
        assert win.ai_review_progress_bar.value() == 75
        assert "3/4" in win.lbl_ai_conf_report.text()

        card_rem = win.ai_review_list.itemWidget(win.ai_review_list.item(0))
        card_rem.btn_verify_line.click()
        app.processEvents()
        assert win.ai_review_list.count() == 1
        assert win.ai_review_list.item(0).data(AI_QUEUE_IS_EMPTY_ROLE) is True
        assert win.ai_review_progress_bar.value() == 100
        assert "4/4" in win.lbl_ai_conf_report.text()
    finally:
        win.close()
