"""Presentation-only helpers for the progressive preview monitor.

Canvas rendering, transport, tap recording and shortcut dispatch remain in their existing owners.
"""
from __future__ import annotations

import os
from PySide6.QtCore import QPointF, QPropertyAnimation, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QBoxLayout, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QWidget,
)
from app.ui.theme import StudioColors, default_ui_font_name, make_monitor_icon, make_transport_icon, mono_font_family

_TEXT = {
    'title': ('导入歌曲或 MV', '匯入歌曲或 MV', 'Import a song or MV'),
    'formats': ('MP4 · MOV · WAV · MP3 · 拖放或点击导入', 'MP4 · MOV · WAV · MP3 · 拖放或點擊匯入', 'MP4 · MOV · WAV · MP3 · Drop or click to import'),
    'import': ('导入媒体', '匯入媒體', 'Import media'),
    'ready': ('媒体已就绪', '媒體已就緒', 'Media ready'),
    'lyrics': ('导入歌词', '匯入歌詞', 'Import lyrics'),
    'asr': ('AI 语音转写', 'AI 語音轉寫', 'AI transcribe'),
    'dismiss': ('隐藏提示，查看完整视频', '隱藏提示，查看完整影片', 'Dismiss to inspect the full video'),
    'timing_on': ('● 开启打点', '● 開啟打點', '● Start timing'),
    'timing_active': ('● 打点中', '● 打點中', '● Timing'),
    'hit': ('打点', '打點', 'Tap'),
    'rest': ('断拍', '斷拍', 'Rest'),
    'back': ('退回', '退回', 'Back'),
    'hold': ('按住定长', '按住定長', 'Hold duration'),
    'beat': ('节奏打点', '節奏打點', 'Beat timing'),
    'help': ('点击字词定位 · T 开启打点 · J/Space 打点 · Enter 断拍 · Backspace 退回 · -20ms/+20ms 微调', '點擊字詞定位 · T 開啟打點 · J/Space 打點 · Enter 斷拍 · Backspace 退回 · -20ms/+20ms 微調', 'Click a word to seek · T toggle timing · J/Space tap · Enter rest · Backspace step back · -20ms/+20ms nudge'),
    'checker': ('透明棋盘格', '透明棋盤格', 'Transparency checkerboard'),
    'safe': ('显示字幕安全框', '顯示字幕安全框', 'Show subtitle safe area'),
    'mark_in': ('设置入点 (I)', '設定入點 (I)', 'Mark In (I)'),
    'mark_out': ('设置出点 (O)', '設定出點 (O)', 'Mark Out (O)'),
}


def monitor_text(lang, key):
    return _TEXT[key][2 if lang == 'en' else 1 if lang == 'zh-TW' else 0]


def pixel_font(size, weight=QFont.Weight.Normal):
    font = QFont(default_ui_font_name())
    font.setPixelSize(size)
    font.setWeight(weight)
    return font


def paint_onboarding(widget, painter, stage_rect, background_image=None):
    """Draw only onboarding chrome; never alter the video, guides or subtitle renderer."""
    widget._onboarding_rect = None
    widget._onboarding_tips = {}
    if (widget.project or {}).get('lines'):
        return
    t = lambda key: monitor_text(widget.ui_lang, key)
    has_media = widget.has_media
    if has_media and widget._stage2_dismissed:
        return

    painter.save()
    painter.setFont(pixel_font(11))
    if not has_media:
        empty_canvas = QRectF(widget.rect()).adjusted(10, 10, -10, -10)
        painter.setClipRect(empty_canvas)
        width = min(320.0, max(120.0, empty_canvas.width() - 24.0))
        height = min(186.0, max(120.0, empty_canvas.height() - 24.0))
        box = QRectF(empty_canvas.center().x() - width / 2, empty_canvas.center().y() - height / 2, width, height)
        painter.setBrush(QColor(24, 24, 27, 230))
        painter.setPen(QPen(QColor('#2E2E34'), 1.0))
        painter.drawRoundedRect(box, 8.0, 8.0)
        if not widget._brand_logo_pm.isNull():
            logo = widget._brand_logo_pm.scaled(32, 32, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            painter.drawPixmap(int(box.center().x() - logo.width() / 2), int(box.top() + 24), logo)
        else:
            painter.drawPixmap(int(box.center().x() - 12), int(box.top() + 28), make_transport_icon('film').pixmap(24, 24))
        painter.setFont(pixel_font(15, QFont.Weight.DemiBold))
        painter.setPen(QColor('#E5E5EA'))
        painter.drawText(QRectF(box.left() + 20, box.top() + 63, width - 40, 22), Qt.AlignmentFlag.AlignCenter, t('title'))
        painter.setFont(pixel_font(11))
        painter.setPen(QColor('#8E8E93'))
        hint = QFontMetricsF(painter.font()).elidedText(t('formats'), Qt.TextElideMode.ElideRight, max(1, width - 40))
        painter.drawText(QRectF(box.left() + 20, box.top() + 89, width - 40, 18), Qt.AlignmentFlag.AlignCenter, hint)
        button = QRectF(box.center().x() - 54, box.bottom() - 56, 108, 32)
        buttons = [('import_media', t('import'), button, True)]
        widget._onboarding_rect = box
    else:
        if stage_rect.width() < 100 or stage_rect.height() < 70:
            painter.restore()
            return
        painter.setFont(pixel_font(11))
        metrics = QFontMetricsF(painter.font())
        lyric_width = max(76.0, metrics.horizontalAdvance(t('lyrics')) + 20)
        asr_width = max(86.0, metrics.horizontalAdvance(t('asr')) + 20)
        status_width = max(112.0, metrics.horizontalAdvance(t('ready')) + 22)
        desired = 28 + status_width + 8 + lyric_width + 8 + asr_width + 8 + 22
        width = min(desired, stage_rect.width() - 32)
        box = QRectF(stage_rect.center().x() - width / 2, stage_rect.bottom() - 16 - 44, width, 44)
        path = QPainterPath()
        path.addRoundedRect(box, 8.0, 8.0)
        # Small downsampled backdrop only. No screen capture, full-frame blur or renderer mutation.
        if background_image is not None and not background_image.isNull():
            scale = max(stage_rect.width() / background_image.width(), stage_rect.height() / background_image.height())
            ox = stage_rect.center().x() - background_image.width() * scale / 2
            oy = stage_rect.center().y() - background_image.height() * scale / 2
            source = QRectF((box.left() - ox) / scale, (box.top() - oy) / scale, width / scale, 44 / scale).toAlignedRect()
            crop = background_image.copy(source.intersected(background_image.rect()))
            if not crop.isNull():
                frosted = crop.scaled(max(2, int(width / 12)), 4, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
                painter.save()
                painter.setClipPath(path)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                painter.drawImage(box, frosted)
                painter.restore()
        painter.setBrush(QColor(24, 24, 27, 217))
        painter.setPen(QPen(QColor(255, 255, 255, 26), 1.0))
        painter.drawRoundedRect(box, 8.0, 8.0)
        # On portrait/narrow canvases retain both actions, reducing status to its green dot first.
        available = width - 28 - 22 - 24
        show_status_text = available >= status_width + lyric_width + asr_width
        status_width = status_width if show_status_text else 10.0
        action_space = max(40.0, available - status_width)
        if lyric_width + asr_width > action_space:
            lyric_width = action_space * .48
            asr_width = action_space * .52
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor('#34A853'))
        painter.drawEllipse(QRectF(box.left() + 14, box.center().y() - 3, 6, 6))
        if show_status_text:
            painter.setPen(QColor('#E5E5EA'))
            painter.setFont(pixel_font(12))
            painter.drawText(QRectF(box.left() + 26, box.top(), status_width - 12, 44), Qt.AlignmentFlag.AlignVCenter, t('ready'))
        x = box.left() + 14 + status_width + 8
        buttons = [
            ('import_lyrics', t('lyrics'), QRectF(x, box.top() + 8, lyric_width, 28), True),
            ('auto_transcribe', t('asr'), QRectF(x + lyric_width + 8, box.top() + 8, asr_width, 28), False),
        ]
        dismiss = QRectF(box.right() - 14 - 22, box.top() + 11, 22, 22)
        painter.setPen(QPen(QColor('#8E8E93'), 1.4))
        painter.drawLine(dismiss.topLeft() + QPointF(7, 7), dismiss.bottomRight() - QPointF(7, 7))
        painter.drawLine(dismiss.topRight() + QPointF(-7, 7), dismiss.bottomLeft() + QPointF(7, -7))
        widget._cta_rects.append(('dismiss_onboarding', dismiss))
        widget._onboarding_tips['dismiss_onboarding'] = t('dismiss')
        widget._onboarding_rect = box

    painter.setFont(pixel_font(11, QFont.Weight.Medium))
    for action, label, rect, primary in buttons:
        painter.setBrush(QColor(StudioColors.ACCENT_PRIMARY if primary else '#232327'))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.setPen(QColor('#FFFFFF' if primary else '#E5E5EA'))
        caption = QFontMetricsF(painter.font()).elidedText(label, Qt.TextElideMode.ElideRight, max(1, rect.width() - 10))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, caption)
        widget._cta_rects.append((action, rect))
        widget._onboarding_tips[action] = label
    painter.restore()


class ResponsiveTimingHeader(QWidget):
    """Wrap control groups at narrow dock widths, without losing recording actions."""
    def __init__(self):
        super().__init__()
        self.row = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(8)
        left, right = QWidget(), QWidget()
        self.badges_layout = QHBoxLayout(left)
        self.controls_layout = QHBoxLayout(right)
        for layout in (self.badges_layout, self.controls_layout):
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(4)
        self.badges_layout.setSpacing(8)
        self._left, self._right = left, right
        self.row.addWidget(left, 0, Qt.AlignmentFlag.AlignLeft)
        self.row.addWidget(right, 1, Qt.AlignmentFlag.AlignRight)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def relayout(self):
        needed = self._left.minimumSizeHint().width() + self._right.minimumSizeHint().width() + 8
        direction = QBoxLayout.Direction.TopToBottom if self.width() < needed else QBoxLayout.Direction.LeftToRight
        if self.row.direction() != direction:
            self.row.setDirection(direction)
            self.updateGeometry()

    def minimumSizeHint(self):
        # The dock must be allowed to shrink before its resize event wraps the groups.
        return QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.relayout()


class PreviewMonitorMixin:
    def _pm_text(self, key):
        return monitor_text(self.ui_lang, key)

    def _pm_build_badges(self, layout):
        self._teleprompter_requested_visible = True
        self.lbl_teleprompter_status.setParent(self)
        self.lbl_teleprompter_status.hide()  # Legacy telemetry remains available to shortcuts/tests.
        self.lbl_timing_line = QLabel('L00 / 0')
        self.lbl_timing_line.setObjectName('TimingLineBadge')
        self.lbl_timing_verified = QLabel('✓ 0/0')
        self.lbl_timing_verified.setObjectName('TimingProofBadge')
        self.btn_timing_help = QPushButton('?')
        self.btn_timing_help.setObjectName('TimingHelpBtn')
        self.btn_timing_help.setFixedSize(18, 18)
        self.btn_timing_help.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for widget in (self.lbl_timing_line, self.lbl_timing_verified, self.btn_timing_help):
            layout.addWidget(widget)
        self._timing_fade_effect = QGraphicsOpacityEffect(self.teleprompter_frame)
        self.teleprompter_frame.setGraphicsEffect(self._timing_fade_effect)
        self._timing_fade = QPropertyAnimation(self._timing_fade_effect, b'opacity', self.teleprompter_frame)
        self._timing_fade.setDuration(120)

    def _pm_sync_timing_visibility(self):
        if not hasattr(self, 'teleprompter_frame'):
            return
        lines = bool((self.project or {}).get('lines'))
        wanted = bool(getattr(self, '_teleprompter_requested_visible', True))
        visible = lines and wanted
        changed = self.teleprompter_frame.isHidden() == visible
        if changed:
            self._timing_fade.stop()
            self.teleprompter_frame.setVisible(visible)
            if visible and 'PYTEST_CURRENT_TEST' not in os.environ:
                self._timing_fade.setStartValue(0.0)
                self._timing_fade.setEndValue(1.0)
                self._timing_fade.start()
            else:
                self._timing_fade_effect.setOpacity(1.0)
        for attr in ('btn_toggle_teleprompter', 'act_view_teleprompter'):
            control = getattr(self, attr, None)
            if control is not None:
                control.setEnabled(lines)
                control.blockSignals(True)
                control.setChecked(wanted)
                control.blockSignals(False)
        self._pm_update_timing_controls()

    def _pm_update_timing_controls(self, *_):
        if not hasattr(self, 'btn_tap_mode'):
            return
        active = bool(self.btn_tap_mode.isChecked() or self.tap_controller.state.active or self._tap_countdown_active)
        lines = bool((self.project or {}).get('lines'))
        self.btn_tap_mode.setText(self._pm_text('timing_active' if active else 'timing_on'))
        self.btn_tap_mode.setToolTip(self._pm_text('help'))
        for attr, key, shortcut in (('btn_tap_hit', 'hit', 'J/Space'), ('btn_tap_rest', 'rest', 'Enter'), ('btn_tap_back', 'back', 'Backspace')):
            button = getattr(self, attr)
            button.setText(self._pm_text(key))
            button.setToolTip(f'{self._pm_text(key)} ({shortcut})')
            button.setVisible(lines and active)
            button.setEnabled(lines and active)
        if hasattr(self, 'timing_header'):
            self.timing_header.relayout()

    def _pm_timing_badges(self, line_idx=0, lines=None, tokens=None):
        if not hasattr(self, 'lbl_timing_line'):
            return
        lines = lines or []
        tokens = tokens or []
        count = sum(t.get('status') == 'verified' for t in tokens)
        self.lbl_timing_line.setText(f'L{line_idx + 1:02d} / {len(lines)}' if lines else 'L00 / 0')
        self.lbl_timing_verified.setText(f'✓ {count}/{len(tokens)}')
        color = '#34A853' if tokens and count == len(tokens) else '#8E8E93'
        self.lbl_timing_verified.setStyleSheet(f'color: {color}; font-family: {mono_font_family()}; font-size: 11px; background: transparent;')

    def _pm_refresh_monitor_icons(self, *_):
        for attr, kind in (('btn_stage_checker', 'checker'), ('btn_stage_safe_frame', 'safe')):
            button = getattr(self, attr, None)
            if button is not None:
                button.setIcon(make_monitor_icon(kind, active=button.isChecked()))
        if hasattr(self, 'lbl_speed_icon'):
            self.lbl_speed_icon.setPixmap(make_monitor_icon('speed').pixmap(16, 16))
        if hasattr(self, 'btn_stage_maximize'):
            any_max = self._maximized_panel is not None or self._is_stage_maximized
            self.btn_stage_maximize.setIcon(make_monitor_icon('restore' if any_max else 'maximize'))
        if hasattr(self, 'btn_stage_fullscreen'):
            self.btn_stage_fullscreen.setIcon(make_monitor_icon('exit_fullscreen' if self._is_stage_fullscreen else 'fullscreen', active=self._is_stage_fullscreen))

    def _pm_retranslate(self):
        if not hasattr(self, 'btn_timing_help'):
            return
        self.btn_timing_help.setToolTip(self._pm_text('help'))
        for attr, key in (('btn_stage_checker', 'checker'), ('btn_stage_safe_frame', 'safe'), ('btn_loop_in', 'mark_in'), ('btn_loop_out', 'mark_out')):
            button = getattr(self, attr)
            button.setText('')
            button.setToolTip(self._pm_text(key))
            button.setAccessibleName(self._pm_text(key))
        for attr in ('btn_stage_maximize', 'btn_stage_fullscreen'):
            getattr(self, attr).setText('')
        self.btn_tp_nudge_left.setText('-20ms')
        self.btn_tp_nudge_right.setText('+20ms')
        self.btn_tp_nudge_left.setToolTip('-20ms')
        self.btn_tp_nudge_right.setToolTip('+20ms')
        self.tap_mode_visible_combo.setItemText(0, self._pm_text('hold'))
        self.tap_mode_visible_combo.setItemText(1, self._pm_text('beat'))
        self.lbl_speed_icon.setToolTip(self.speed_slider.toolTip())
        self.speed_ctrl_wrap.setToolTip(self.speed_slider.toolTip())
        self._pm_update_timing_controls()
        self._pm_refresh_monitor_icons()
