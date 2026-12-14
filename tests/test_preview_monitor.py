from __future__ import annotations

import os
from unittest.mock import Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent
from PySide6.QtWidgets import QApplication, QFrame

from app.ui.main_window import KaraokeStudioWindow
from app.ui.karaoke_preview_widget import KaraokePreviewWidget
from app.ui.preview_monitor import monitor_text


@pytest.fixture(scope='module')
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qt_app, monkeypatch):
    win = KaraokeStudioWindow()
    monkeypatch.setattr(win, '_persist_project', lambda *_a, **_kw: None)
    monkeypatch.setattr(win, '_sync_project_to_db_quietly', lambda: None)
    monkeypatch.setattr(win, '_apply_playback_speed', lambda *_a, **_kw: None)
    win.set_language('zh')
    yield win
    win._is_dirty = False
    win.close()
    qt_app.processEvents()


def click_painted(widget, action):
    widget.grab()
    rect = next(rect for key, rect in widget._cta_rects if key == action)
    point = rect.center()
    event = QMouseEvent(QMouseEvent.Type.MouseButtonPress, point, point,
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier)
    widget.mousePressEvent(event)


def prepare_lyrics(win):
    win.txt_lyrics.setPlainText('测试歌词\n下一句')
    assert win._ensure_lines_for_tap()
    win._refresh_teleprompter_bar()


def test_stage1_is_compact_single_action_even_for_portrait(qt_app):
    widget = KaraokePreviewWidget()
    widget.resize(640, 360)
    widget.set_project({'lines': [], 'style_preset': {'video_width': 1080, 'video_height': 1920}})
    widget.set_onboarding_state(False, False)
    widget.grab()
    assert widget._onboarding_rect.width() <= 320
    assert widget._onboarding_rect.contains(widget.rect().center())
    assert [key for key, _ in widget._cta_rects] == ['import_media']
    assert '第 1 步' not in monitor_text('zh', 'title')
    widget.close()


def test_stage2_never_covers_video_center_and_is_dismissible(qt_app, monkeypatch):
    widget = KaraokePreviewWidget()
    widget.resize(640, 360)
    widget.set_checkerboard(False)
    widget.set_project({'lines': [], 'style_preset': {'video_width': 1920, 'video_height': 1080}})
    background = QImage(640, 360, QImage.Format.Format_ARGB32)
    background.fill(QColor('#376C91'))
    monkeypatch.setattr(widget, '_get_stage_background_image', lambda: background)
    widget.set_onboarding_state(True, False, media_key='song.mp4')
    rendered = widget.grab().toImage()
    assert widget._onboarding_rect.height() == 44
    assert not widget._onboarding_rect.contains(widget.rect().center())
    assert rendered.pixelColor(rendered.width() // 2, rendered.height() // 2) == QColor('#376C91')
    assert {key for key, _ in widget._cta_rects} == {'import_lyrics', 'auto_transcribe', 'dismiss_onboarding'}
    requested = []
    widget.empty_state_action_requested.connect(requested.append)
    click_painted(widget, 'import_lyrics')
    assert requested == ['import_lyrics']
    click_painted(widget, 'dismiss_onboarding')
    widget.grab()
    assert widget._stage2_dismissed
    assert widget._onboarding_rect is None
    assert not widget._cta_rects
    widget.set_onboarding_state(True, True, media_key='song.mp4')
    widget.grab()
    assert widget._stage2_dismissed  # Typing raw lyrics must not revive a dismissed prompt.
    widget.set_onboarding_state(True, False, media_key='different.mp4')
    widget.grab()
    assert not widget._stage2_dismissed
    assert widget._onboarding_rect is not None
    widget.close()


def test_stage3_has_no_onboarding_or_stale_hit_targets(qt_app, monkeypatch):
    widget = KaraokePreviewWidget()
    widget.resize(640, 360)
    widget.set_project({'lines': [], 'style_preset': {}})
    widget.set_onboarding_state(True, False)
    widget.grab()
    assert widget._cta_rects
    monkeypatch.setattr(widget.renderer, 'render_to_painter', Mock())
    widget.set_project({'lines': [{'line_id': 'L1', 'tokens': []}], 'style_preset': {}})
    widget.set_onboarding_state(True, True)
    widget.grab()
    assert not widget._cta_rects
    assert widget._onboarding_rect is None
    widget.renderer.render_to_painter.assert_called_once()
    widget.close()


def test_timing_strip_follows_loaded_lines_not_raw_text_or_layout_reset(window):
    window._refresh_teleprompter_bar()
    assert window.teleprompter_frame.isHidden()
    window.txt_lyrics.setPlainText('仅粘贴，尚未载入')
    assert window.teleprompter_frame.isHidden()
    window._on_toggle_teleprompter(True)
    assert window.teleprompter_frame.isHidden()
    window._reset_workspace_layout()
    assert window.teleprompter_frame.isHidden()
    prepare_lyrics(window)
    assert not window.teleprompter_frame.isHidden()
    window._on_toggle_teleprompter(False)
    window._refresh_teleprompter_bar()
    assert window.teleprompter_frame.isHidden()
    window._on_toggle_teleprompter(True)
    assert not window.teleprompter_frame.isHidden()
    window.project['lines'] = []
    window._refresh_teleprompter_bar()
    assert window.teleprompter_frame.isHidden()


def test_timing_badges_and_idle_recording_control_groups(window):
    prepare_lyrics(window)
    assert window.lbl_teleprompter_status.isHidden()
    assert window.lbl_timing_line.text() == 'L01 / 2'
    assert not window.btn_tap_mode.isChecked()
    assert window.btn_tap_mode.text() == '● 开启打点'
    for button in (window.btn_tap_hit, window.btn_tap_rest, window.btn_tap_back):
        assert button.isHidden()
    tokens = window.project['lines'][0]['tokens']
    for token in tokens:
        token['status'] = 'verified'
    window._refresh_teleprompter_bar()
    assert window.lbl_timing_verified.text() == f'✓ {len(tokens)}/{len(tokens)}'
    assert '#34A853' in window.lbl_timing_verified.styleSheet()
    # Reflect a toggled mode without starting audio or an inference/session worker.
    window.btn_tap_mode.blockSignals(True)
    window.btn_tap_mode.setChecked(True)
    window.btn_tap_mode.blockSignals(False)
    window._pm_update_timing_controls()
    assert window.btn_tap_mode.text() == '● 打点中'
    for button in (window.btn_tap_hit, window.btn_tap_rest, window.btn_tap_back):
        assert not button.isHidden()
        assert '(' not in button.text()
        assert button.toolTip()
    window.btn_tap_mode.blockSignals(True)
    window.btn_tap_mode.setChecked(False)
    window.btn_tap_mode.blockSignals(False)
    window._pm_update_timing_controls()


def test_monitor_icons_backing_toggles_and_speed_behavior(window):
    for button in (window.btn_stage_checker, window.btn_stage_maximize, window.btn_stage_fullscreen, window.btn_stage_safe_frame):
        assert (button.width(), button.height()) == (26, 26)
        assert button.text() == ''
        assert not button.icon().isNull()
        assert button.toolTip()
    window.btn_stage_checker.setChecked(False)
    assert not window.chk_checker.isChecked()
    assert not window.preview_widget.show_checkerboard
    window.btn_stage_checker.setChecked(True)
    assert window.chk_checker.isChecked()
    assert window.preview_widget.show_checkerboard
    window.btn_stage_safe_frame.setChecked(True)
    assert window.chk_safe_guide.isChecked()
    window.btn_stage_safe_frame.setChecked(False)
    assert not window.chk_safe_guide.isChecked()
    assert not window.lbl_speed_icon.pixmap().isNull()
    window.set_playback_speed(1.35)
    assert window.speed_slider.value() == 135
    assert window.btn_speed_value.text() == '1.35x'
    window.btn_speed_value.click()
    assert window._playback_rate == 1.0
    assert window.speed_slider.value() == 100
    assert window.btn_speed_value.text() == '1.00x'
    assert window.stage_panel.findChild(QFrame, 'StageHeaderStrip').height() == 32
    assert window.stage_panel.findChild(QFrame, 'TransportBar').height() == 38


@pytest.mark.parametrize('language', ['zh', 'zh-TW', 'en'])
def test_compact_controls_keep_shortcuts_in_tooltips_in_every_language(window, language):
    window.set_language(language)
    assert '(' not in window.btn_tap_hit.text()
    assert 'J/Space' in window.btn_tap_hit.toolTip()
    assert 'Enter' in window.btn_tap_rest.toolTip()
    assert 'Backspace' in window.btn_tap_back.toolTip()
    assert 'T ' in window.btn_timing_help.toolTip()
    assert window.btn_tp_nudge_left.text() == '-20ms'
    assert window.btn_tp_nudge_right.text() == '+20ms'
    assert window.btn_stage_checker.text() == ''
    assert window.btn_stage_safe_frame.text() == ''
