"""NLE timeline regressions: geometry, existing edit signals, exclusive preview and toolbar bindings."""
from __future__ import annotations

import copy
import json
import os
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication
import karaoke_pybridge
from app.subtitle_tracks import ensure_subtitle_tracks, remove_subtitle_track, subtitle_preview_project
from app.ui.timeline_widget import LyricsTimelineWidget
from app.ui.timeline_workspace import nle_tooltip_html, word_status_color


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def sample_project(count=3):
    project = json.loads(karaoke_pybridge.default_project_json())
    tracks = []
    for index in range(count):
        tid = f"S{index+1}"
        line = {
            "line_id": f"{tid}_L1", "start_ms": 1000, "end_ms": 3000,
            "role": "default", "layout_slot": "upper_left", "pre_roll_ms": 0,
            "post_roll_ms": 0, "countdown_dots": False, "translation_text": None,
            "tokens": [
                {"token_id": f"{tid}_T1", "text": "欢", "ruby": "huan1", "lang": "zh", "start_ms": 1000, "end_ms": 1600,
                 "status": "verified", "confidence": 0.96, "review_reason": None, "sub_curves": []},
                {"token_id": f"{tid}_T2", "text": "迎", "ruby": "ying2", "lang": "zh", "start_ms": 1600, "end_ms": 2200,
                 "status": "needs_review", "confidence": 0.75, "review_reason": None, "sub_curves": []},
                {"token_id": f"{tid}_T3", "text": str(index+1), "ruby": "", "lang": "zh", "start_ms": 2200, "end_ms": 3000,
                 "status": "low_confidence", "confidence": 0.3, "review_reason": "low_energy", "sub_curves": []},
            ],
        }
        tracks.append({"track_id": tid, "name": ["字幕轨 1", "简体中文", "粤语注音"][index % 3],
                       "lines": [line], "visible": True, "locked": False, "kind": "standard",
                       "line_style_overrides": {}, "style_override": None})
    project.update(duration_ms=10000, subtitle_tracks=tracks, active_subtitle_track_id="S1",
                   activeSoloSubtitleTrackId="S1", lines=copy.deepcopy(tracks[0]["lines"]))
    project["audio_tracks"] = [
        {"track_id": "A1", "name": "人声", "role": "master", "enabled": True, "solo": False,
         "locked": True, "duration_ms": 10000, "offset_ms": 0, "buckets": [(-0.2, 0.3, 0.1)] * 50},
        {"track_id": "A2", "name": "伴奏", "role": "instrumental", "enabled": True, "solo": False,
         "locked": False, "duration_ms": 10000, "offset_ms": 200, "buckets": [(-0.1, 0.1, 0.05)] * 50},
    ]
    ensure_subtitle_tracks(project)
    return project


@pytest.fixture
def timeline(qt_app):
    widget = LyricsTimelineWidget()
    widget.resize(1100, 330)
    widget.set_project(sample_project())
    widget.set_zoom(120)
    widget.show_beat_grid = False
    widget.snap_to_grid = False
    yield widget
    widget.close()


def mouse(widget, kind, point, mods=Qt.KeyboardModifier.NoModifier):
    button = Qt.MouseButton.NoButton if kind == QMouseEvent.Type.MouseMove else Qt.MouseButton.LeftButton
    held = Qt.MouseButton.NoButton if kind == QMouseEvent.Type.MouseButtonRelease else Qt.MouseButton.LeftButton
    event = QMouseEvent(kind, point, point, button, held, mods)
    {QMouseEvent.Type.MouseButtonPress: widget.mousePressEvent,
     QMouseEvent.Type.MouseButtonRelease: widget.mouseReleaseEvent,
     QMouseEvent.Type.MouseButtonDblClick: widget.mouseDoubleClickEvent,
     QMouseEvent.Type.MouseMove: widget.mouseMoveEvent}[kind](event)


def click(widget, point):
    mouse(widget, QMouseEvent.Type.MouseButtonPress, point)
    mouse(widget, QMouseEvent.Type.MouseButtonRelease, point)


def test_uniform_capsules_independent_expansion_and_legacy_single_track(timeline):
    assert timeline.HEADER_W == 136
    assert [r.height() for _, _, r, _ in timeline._subtitle_lane_rects()] == [40, 40, 40]
    line = timeline.project["lines"][0]
    lane = timeline._active_subtitle_lane_rect()
    capsule = timeline._nle_line_rect(line, lane)
    assert capsule.height() == 34
    assert timeline._nle_word_band(lane, False).height() == 6
    click(timeline, timeline._subtitle_track_expand_rect("S2").center())
    assert [r.height() for _, _, r, _ in timeline._subtitle_lane_rects()] == [40, 68, 40]
    assert timeline.active_subtitle_track_id == "S1"
    assert timeline.activeSoloSubtitleTrackId == "S1"
    mouse(timeline, QMouseEvent.Type.MouseButtonDblClick, QPointF(capsule.center().x(), capsule.top()+10))
    assert [r.height() for _, _, r, _ in timeline._subtitle_lane_rects()] == [68, 68, 40]
    timeline.set_all_words_expanded(False)
    assert [r.height() for _, _, r, _ in timeline._subtitle_lane_rects()] == [40, 40, 40]
    project = sample_project(1)
    project.pop("subtitle_tracks")
    project.pop("activeSoloSubtitleTrackId")
    timeline.set_project(project)
    assert timeline._is_multi_subtitle_mode()
    assert timeline._active_subtitle_lane_rect().height() == 40
    assert timeline.activeSoloSubtitleTrackId == "S1"


def test_pinned_audio_and_subtitle_scroll_share_horizontal_transform(timeline):
    timeline.set_project(sample_project(5))
    timeline.resize(1100, 220)
    timeline._nle_sync_scrollbar()
    assert [r.height() for _, _, r in timeline._audio_lane_rects()] == [46, 28]
    assert timeline._band_metrics()[0] == 24
    audio_before = [r for _, _, r in timeline._audio_lane_rects()]
    x_before = [timeline.ms_to_x(ms) for ms in (1000, 1600, 3000)]
    assert timeline.subtitle_vscroll.maximum() > 0
    timeline.subtitle_vscroll.setValue(timeline.subtitle_vscroll.maximum())
    assert [r for _, _, r in timeline._audio_lane_rects()] == audio_before
    assert [timeline.ms_to_x(ms) for ms in (1000, 1600, 3000)] == x_before
    _, _, _, top, _ = timeline._geometry_bands()
    hidden_lane = timeline._subtitle_lane_rects()[0][2]
    assert hidden_lane.top() < top
    assert timeline._hit_test_token(timeline.ms_to_x(1300), hidden_lane.top()+34) is None
    assert timeline._subtitle_track_solo_rect("S1") is None
    assert timeline._hit_test_subtitle_lane(top-1) is None
    timeline.set_subtitle_track_expanded("S5", True)
    assert [r for _, _, r in timeline._audio_lane_rects()] == audio_before


@pytest.mark.parametrize("expanded", [False, True])
def test_microbar_and_expanded_words_keep_legato_drag_math(timeline, expanded):
    timeline.set_subtitle_track_expanded("S1", expanded)
    lane = timeline._active_subtitle_lane_rect()
    y = timeline._nle_word_band(lane, expanded).center().y()
    point = QPointF(timeline.ms_to_x(1600), y)
    hit = timeline._hit_test_token(point.x(), point.y())
    assert hit[2]["token_id"] == "S1_T1"
    assert timeline._hit_test_line_header(point.x(), point.y()) is None
    changes, commits = [], []
    timeline.legato_boundary_dragged.connect(lambda *args: changes.append(args))
    timeline.drag_finished.connect(commits.append)
    mouse(timeline, QMouseEvent.Type.MouseButtonPress, point)
    assert timeline._drag_mode == "legato"
    mouse(timeline, QMouseEvent.Type.MouseMove, point + QPointF(12, 0))
    mouse(timeline, QMouseEvent.Type.MouseButtonRelease, point + QPointF(12, 0))
    assert changes[-1] == ("S1_L1", "S1_T1", "S1_T2", 1700)
    assert commits == ["legato"]


def test_razor_uses_existing_split_signal_and_clamps_inside_word(timeline):
    splits = []
    timeline.token_split_requested.connect(lambda *args: splits.append(args))
    timeline.edit_tool = "razor"
    lane = timeline._active_subtitle_lane_rect()
    click(timeline, QPointF(timeline.ms_to_x(1800), lane.top()+15))
    assert splits == [("S1_L1", "S1_T2", 1800)]
    assert timeline._drag_mode is None
    assert timeline.project["lines"][0]["tokens"][1]["end_ms"] == 2200


def test_ctrl_shift_zoom_precedes_vertical_scrolling_and_keeps_anchor(timeline):
    timeline.set_project(sample_project(5))
    timeline.resize(1100, 220)
    timeline.set_scroll_ms(2000)
    _, _, _, top, _ = timeline._geometry_bands()
    point = QPointF(timeline.HEADER_W+300, top+15)
    anchor = timeline.x_to_ms(point.x())
    old_scroll_y = timeline._subtitle_scroll_y
    event = QWheelEvent(point, point, QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    timeline.wheelEvent(event)
    assert timeline.px_per_sec > 120
    assert abs(timeline.x_to_ms(point.x()) - anchor) <= 1
    assert timeline._subtitle_scroll_y == old_scroll_y


def test_status_colors_tooltips_and_inactive_clip_opacity(timeline):
    assert word_status_color({"status": "needs_review"}).name() == "#f59e0b"
    assert word_status_color({"status": "low_confidence"}).name() == "#ef4444"
    assert word_status_color({"status": "verified"}).alpha() < 255
    image = timeline.grab().toImage()
    lanes = timeline._subtitle_lane_rects()
    dpr = image.devicePixelRatio()
    x = round(timeline.ms_to_x(2800) * dpr)
    active = image.pixelColor(x, round((lanes[0][2].top()+9) * dpr))
    inactive = image.pixelColor(x, round((lanes[1][2].top()+9) * dpr))
    assert inactive.blue() < active.blue()
    tip = timeline._nle_tooltip_at(QPointF(timeline.ms_to_x(1900), lanes[0][2].top()+34))
    assert "1600" in tip and "2200" in tip and "0.750" in tip
    assert "&lt;tag&gt;" in nle_tooltip_html("<tag>\n20ms")


def test_solo_default_fallback_after_removal_and_live_editor_selector():
    project = sample_project()
    project["activeSoloSubtitleTrackId"] = "invalid"
    ensure_subtitle_tracks(project)
    assert project["activeSoloSubtitleTrackId"] == "S1"
    project["activeSoloSubtitleTrackId"] = "S2"
    assert subtitle_preview_project(project)["lines"][0]["line_id"] == "S2_L1"
    remove_subtitle_track(project, "S2")
    assert project["activeSoloSubtitleTrackId"] == "S1"
    project["lines"][0]["tokens"][0]["text"] = "实时编辑"
    assert subtitle_preview_project(project)["lines"][0]["tokens"][0]["text"] == "实时编辑"


@pytest.fixture
def window(qt_app, monkeypatch):
    from app.ui.main_window import KaraokeStudioWindow
    win = KaraokeStudioWindow()
    win._prompt_save_on_close = False
    win.project = sample_project()
    monkeypatch.setattr(win, "_persist_project", Mock())
    monkeypatch.setattr(win, "_sync_project_to_db_quietly", Mock())
    win._refresh_views()
    win.resize(1280, 840)
    win.show()
    qt_app.processEvents()
    yield win
    win._is_dirty = False
    win.close()
    qt_app.processEvents()


def test_toolbar_has_one_row_three_zones_and_preserves_secondary_actions(window, monkeypatch):
    assert window.nle_timeline_toolbar.height() == 36
    assert len(window.nle_toolbar_zones) == 3
    assert not window.tl_tool_strip.isVisible()
    assert not window.lbl_selection_info.isVisible()
    assert not window.btn_tool_snap.isVisible()
    assert window.btn_tl_snap.isVisible()
    assert window.zoom_slider.isVisible()
    nudge = Mock()
    monkeypatch.setattr(window, "_nudge_selected", nudge)
    window.nle_nudge_left.click()
    window.nle_nudge_right.click()
    assert nudge.call_args_list[0].args == (-20, "both")
    assert nudge.call_args_list[1].args == (20, "both")
    window.nle_tool_razor.click()
    assert window.timeline_widget.edit_tool == "razor"
    window.nle_tool_select.click()
    assert window.timeline_widget.edit_tool == "select"
    window.nle_expand_all_words.click()
    assert [r.height() for _, _, r, _ in window.timeline_widget._subtitle_lane_rects()] == [68, 68, 68]
    window.timeline_widget.set_subtitle_track_expanded("S2", False)
    assert not window.nle_expand_all_words.isChecked()
    window._nle_refresh_overflow()
    assert any(original is window.btn_merge_tok for _, original in window.nle_legacy_menu_actions)
    assert any(original is window.btn_tl_set_in for _, original in window.nle_legacy_menu_actions)
    for language in ("en", "zh-TW", "zh"):
        window.set_language(language)
        assert window.nle_new_subtitle_track.text()
        assert "N" in window.btn_tl_snap.toolTip()


def test_solo_click_switches_real_preview_without_editor_or_audio_overlap(window, monkeypatch):
    renderer = Mock()
    monkeypatch.setattr(window.preview_widget.renderer, "render_to_painter", renderer)
    timeline = window.timeline_widget
    timeline.set_audio_track_solo("A2", True)
    original_lines = copy.deepcopy(window.project["lines"])
    timeline.resize(1100, 330)
    click(timeline, timeline._subtitle_track_solo_rect("S2").center())
    assert window.project["activeSoloSubtitleTrackId"] == "S2"
    assert window.project["active_subtitle_track_id"] == "S1"
    assert window.project["lines"] == original_lines
    assert timeline.audio_tracks[1]["solo"] is True
    window.preview_widget.set_preview_all_visible_tracks(True)  # legacy flag must not overlap tracks
    renderer.reset_mock()
    window.preview_widget.grab()
    assert renderer.call_count >= 1
    for call in renderer.call_args_list:
        assert [line["line_id"] for line in call.args[1]["lines"]] == ["S2_L1"]
    click(timeline, timeline._subtitle_track_solo_rect("S2").center())
    assert window.project["activeSoloSubtitleTrackId"] == "S2"  # cannot toggle the only Solo off
    click(timeline, timeline._subtitle_track_solo_rect("S1").center())
    assert window.project["activeSoloSubtitleTrackId"] == "S1"
    window._persist_project.assert_not_called()
