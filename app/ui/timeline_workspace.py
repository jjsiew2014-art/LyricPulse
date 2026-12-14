"""Compact NLE presentation. All horizontal transforms and edit signals stay in LyricsTimelineWidget."""
from __future__ import annotations

import html
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFrame, QHBoxLayout, QLabel, QMenu,
    QPushButton, QScrollBar, QToolButton, QVBoxLayout, QWidget, QWidgetAction,
)
from app.i18n import tr
from app.subtitle_tracks import ensure_subtitle_tracks
from app.ui.theme import StudioColors, default_mono_font_name, make_tool_icon, mono_font_family


def nle_text(lang, zh, hant, en):
    return en if lang == "en" else hant if lang == "zh-TW" else zh


def nle_tooltip_html(text):
    safe = html.escape(str(text)).replace("\n", "<br>")
    return f'<span style="font-family:{html.escape(default_mono_font_name())};font-size:11px">{safe}</span>'


def word_status_color(token):
    status = token.get("status", "verified")
    if status == "low_confidence":
        return QColor("#EF4444")
    if status in ("needs_review", "pending"):
        return QColor("#F59E0B")
    return QColor(182, 204, 238, 100)


class TimelineNleMixin:
    SUBTITLE_COMPACT_H = 40
    SUBTITLE_EXPANDED_H = 68
    CAPSULE_H = 34
    WORD_MICRO_H = 6

    def _nle_init(self):
        self.activeSoloSubtitleTrackId = None
        self.expanded_subtitle_track_ids = set()
        self.edit_tool = "select"
        self.subtitle_vscroll = QScrollBar(Qt.Orientation.Vertical, self)
        self.subtitle_vscroll.setObjectName("SubtitleLaneScrollBar")
        self.subtitle_vscroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.subtitle_vscroll.setFixedWidth(10)
        self.subtitle_vscroll.valueChanged.connect(self._nle_scroll_subtitles)
        self.subtitle_vscroll.setStyleSheet(
            "QScrollBar:vertical {background:#0F0F11;width:10px;margin:0;}"
            "QScrollBar::handle:vertical {background:#2E2E34;min-height:20px;border-radius:4px;}"
            "QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}"
            "QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent;}"
        )
        self.subtitle_vscroll.hide()

    def _nle_sync_tracks(self):
        valid = {str(t["track_id"]) for t in self.subtitle_tracks}
        self.expanded_subtitle_track_ids.intersection_update(valid)
        requested = (self.project or {}).get("activeSoloSubtitleTrackId", self.activeSoloSubtitleTrackId)
        self.activeSoloSubtitleTrackId = requested if requested in valid else (
            str(self.subtitle_tracks[0]["track_id"]) if self.subtitle_tracks else None
        )
        if self.project is not None and self.activeSoloSubtitleTrackId:
            self.project["activeSoloSubtitleTrackId"] = self.activeSoloSubtitleTrackId
        self._nle_sync_scrollbar()
        self.subtitle_track_expansion_changed.emit()

    def set_subtitle_solo(self, track_id, *, emit=False):
        if not any(str(t["track_id"]) == track_id for t in self.subtitle_tracks):
            return
        changed = self.activeSoloSubtitleTrackId != track_id
        self.activeSoloSubtitleTrackId = track_id
        if self.project is not None:
            self.project["activeSoloSubtitleTrackId"] = track_id
        self._bg_rev += 1
        self.update()
        if changed and emit:
            self.subtitle_track_solo_changed.emit(track_id)

    def set_subtitle_track_expanded(self, track_id, expanded):
        if not any(str(t["track_id"]) == track_id for t in self.subtitle_tracks):
            return
        if expanded:
            self.expanded_subtitle_track_ids.add(track_id)
        else:
            self.expanded_subtitle_track_ids.discard(track_id)
        self._bg_rev += 1
        self._nle_sync_scrollbar()
        self.update()
        self.subtitle_track_expansion_changed.emit()

    def set_all_words_expanded(self, expanded):
        self.expanded_subtitle_track_ids = (
            {str(t["track_id"]) for t in self.subtitle_tracks} if expanded else set()
        )
        self._bg_rev += 1
        self._nle_sync_scrollbar()
        self.update()
        self.subtitle_track_expansion_changed.emit()

    def _nle_track_height(self, track_id):
        return self.SUBTITLE_EXPANDED_H if track_id in self.expanded_subtitle_track_ids else self.SUBTITLE_COMPACT_H

    def _nle_geometry_bands(self):
        video_h = self.VIDEO_H if self.track_visibility.get("video", True) else 0
        wave_top = self.RULER_H + video_h
        n_audio = max(1, len(self.audio_tracks))
        wave_h = 46 + (n_audio - 1) * 30 if self.track_visibility.get("audio", True) else 0
        track_top = wave_top + wave_h + 2
        return self.RULER_H, wave_top, wave_h, track_top, max(0, self.height() - track_top)

    def _nle_audio_lane_rects(self):
        _, wave_top, wave_h, _, _ = self._geometry_bands()
        if not wave_h:
            return []
        self._audio_scroll_y = 0
        result, y = [], float(wave_top)
        for idx, track in enumerate(self._effective_audio_tracks_for_render()):
            lane_h = 46 if idx == 0 else 28
            result.append((idx, track, QRectF(0, y, self.width(), lane_h)))
            y += lane_h + 2
        return result

    def _nle_subtitle_lane_rects(self):
        _, _, _, top, height = self._geometry_bands()
        total = sum(self._nle_track_height(str(t["track_id"])) for t in self.subtitle_tracks)
        self._subtitle_scroll_y = max(0, min(self._subtitle_scroll_y, max(0, total - height)))
        result, y = [], float(top - self._subtitle_scroll_y)
        for idx, track in enumerate(self.subtitle_tracks):
            tid = str(track["track_id"])
            lane_h = self._nle_track_height(tid)
            result.append((idx, track, QRectF(0, y, self.width(), lane_h), tid == self.active_subtitle_track_id))
            y += lane_h
        return result

    def _nle_sync_scrollbar(self):
        if not hasattr(self, "subtitle_vscroll"):
            return
        _, _, _, top, height = self._geometry_bands()
        total = sum(self._nle_track_height(str(t["track_id"])) for t in self.subtitle_tracks)
        maximum = max(0, total - height)
        self._subtitle_scroll_y = max(0, min(self._subtitle_scroll_y, maximum))
        bar = self.subtitle_vscroll
        bar.blockSignals(True)
        bar.setGeometry(max(0, self.width() - 10), top, 10, height)
        bar.setRange(0, maximum)
        bar.setPageStep(max(1, height))
        bar.setSingleStep(20)
        bar.setValue(self._subtitle_scroll_y)
        bar.setVisible(maximum > 0 and height > 0)
        bar.blockSignals(False)

    def _nle_scroll_subtitles(self, value):
        self._subtitle_scroll_y = int(value)
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "subtitle_tracks"):
            self._nle_sync_scrollbar()

    def _nle_lane_lines(self, track):
        if str(track["track_id"]) == self.active_subtitle_track_id and self.project is not None:
            return self.project.get("lines", [])
        return track.get("lines", [])

    def _nle_subtitle_button_rect(self, track_id, kind):
        _, _, _, top, height = self._geometry_bands()
        lane = next((r for _, t, r, _ in self._subtitle_lane_rects() if str(t["track_id"]) == track_id), None)
        if lane is None:
            return None
        x = {"expand": 5, "solo": self.HEADER_W - 50, "lock": self.HEADER_W - 25}[kind]
        size = 18 if kind == "expand" else 22
        rect = QRectF(x, lane.top() + 9, size, size)
        # Partially clipped rows never leave invisible clickable controls over pinned media.
        if rect.top() < top or rect.bottom() > top + height:
            return None
        return rect

    def _subtitle_track_solo_rect(self, track_id):
        return self._nle_subtitle_button_rect(track_id, "solo")

    def _subtitle_track_expand_rect(self, track_id):
        return self._nle_subtitle_button_rect(track_id, "expand")

    def _nle_word_band(self, lane, expanded):
        return QRectF(self.HEADER_W, lane.top() + (39 if expanded else 31),
                      max(1, self.width() - self.HEADER_W), 26 if expanded else 6)

    def _nle_line_rect(self, line, lane, line_index=None, editable=False):
        start, end = int(line["start_ms"]), int(line["end_ms"])
        if editable and self.live_tap_preview and self.live_tap_preview[0] == line_index:
            end = max(end, int(self.live_tap_preview[2]))
        x0, x1 = self.ms_to_x(start), self.ms_to_x(end)
        return QRectF(x0, lane.top() + 3, max(4.0, x1 - x0), self.CAPSULE_H)

    def _nle_hit_line_header(self, x, y):
        if not self.project or not self.track_visibility.get("lines", True) or x < self.HEADER_W:
            return None
        _, _, _, top, height = self._geometry_bands()
        if not top <= y < top + height:
            return None
        lane = self._active_subtitle_lane_rect()
        expanded = self.active_subtitle_track_id in self.expanded_subtitle_track_ids
        for idx, line in enumerate(self.project.get("lines", [])):
            rect = self._nle_line_rect(line, lane, idx, True)
            bottom = rect.bottom() if expanded else rect.bottom() - self.WORD_MICRO_H
            if rect.top() <= y < bottom and rect.left() - 7 <= x <= rect.right() + 7:
                mode = "scale_left" if abs(x - rect.left()) <= 7 else "scale_right" if abs(x - rect.right()) <= 7 else "shift"
                return line, mode
        return None

    def _nle_hit_token(self, x, y):
        if not self.project or not self.track_visibility.get("words", True) or x < self.HEADER_W:
            return None
        _, _, _, top, height = self._geometry_bands()
        if not top <= y < top + height:
            return None
        lane = self._active_subtitle_lane_rect()
        expanded = self.active_subtitle_track_id in self.expanded_subtitle_track_ids
        band = self._nle_word_band(lane, expanded)
        if not band.top() <= y <= band.bottom():
            return None
        for line in self.project.get("lines", []):
            for idx, token in enumerate(line.get("tokens", [])):
                if self.ms_to_x(int(token["start_ms"])) - 6 <= x <= self.ms_to_x(int(token["end_ms"])) + 6:
                    return line, idx, token
        return None

    def _nle_header_click(self, point):
        for _, track, _, _ in self._subtitle_lane_rects():
            tid = str(track["track_id"])
            for kind in ("expand", "solo", "lock"):
                rect = self._nle_subtitle_button_rect(tid, kind)
                if rect is None or not rect.contains(point):
                    continue
                if kind == "expand":
                    self.set_subtitle_track_expanded(tid, tid not in self.expanded_subtitle_track_ids)
                elif kind == "solo":
                    self.set_subtitle_solo(tid, emit=True)
                else:
                    track["locked"] = not bool(track.get("locked", False))
                    self._bg_rev += 1
                    self.update()
                    self.subtitle_track_locked_changed.emit(tid, track["locked"])
                return True
        return False

    def _nle_header_hover(self, point):
        for _, track, _, _ in self._subtitle_lane_rects():
            tid = str(track["track_id"])
            for kind in ("expand", "solo", "lock"):
                rect = self._nle_subtitle_button_rect(tid, kind)
                if rect is not None and rect.contains(point):
                    return f"sub_{kind}:{tid}"
        return None

    def _nle_paint_headers(self, painter):
        _, _, _, top, height = self._geometry_bands()
        painter.fillRect(QRectF(0, top - 2, self.width(), 2), QColor("#2E2E34"))
        painter.save()
        painter.setClipRect(QRectF(0, top, self.HEADER_W, height))
        painter.fillRect(QRectF(0, top, self.HEADER_W, height), QColor("#18181B"))
        font = QFont(self._font_hdr_zh)
        font.setPixelSize(11)
        for idx, track, lane, _ in self._subtitle_lane_rects():
            if lane.bottom() < top or lane.top() > top + height:
                continue
            tid = str(track["track_id"])
            solo = tid == self.activeSoloSubtitleTrackId
            if solo:
                painter.fillRect(QRectF(0, lane.top(), 2, lane.height()), QColor(StudioColors.ACCENT_PRIMARY))
            painter.setPen(QColor("#2E2E34"))
            painter.drawLine(QPointF(0, lane.bottom()), QPointF(self.HEADER_W, lane.bottom()))
            painter.setFont(font)
            painter.setPen(QColor("#E5E5EA" if solo else "#8E8E93"))
            name_rect = QRectF(25, lane.top() + 3, self.HEADER_W - 79, 34)
            name = str(track.get("name") or tr(self.ui_lang, "sub_track_default_name", n=idx + 1))
            painter.drawText(name_rect, Qt.AlignmentFlag.AlignVCenter,
                             painter.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, int(name_rect.width())))
            expand = self._subtitle_track_expand_rect(tid)
            if expand is not None:
                painter.setPen(QPen(QColor("#E5E5EA" if self._hovered_header_btn == f"sub_expand:{tid}" else "#8E8E93"), 1.3))
                c = expand.center()
                if tid in self.expanded_subtitle_track_ids:
                    painter.drawLine(QPointF(c.x()-4, c.y()-2), QPointF(c.x(), c.y()+2))
                    painter.drawLine(QPointF(c.x(), c.y()+2), QPointF(c.x()+4, c.y()-2))
                else:
                    painter.drawLine(QPointF(c.x()-2, c.y()-4), QPointF(c.x()+2, c.y()))
                    painter.drawLine(QPointF(c.x()+2, c.y()), QPointF(c.x()-2, c.y()+4))
            solo_rect = self._subtitle_track_solo_rect(tid)
            if solo_rect is not None:
                painter.setPen(QPen(QColor("#F59E0B" if solo else "#2E2E34"), 1))
                painter.setBrush(QColor("#F59E0B" if solo else "#232327"))
                painter.drawRoundedRect(solo_rect, 4, 4)
                solo_font = QFont(font)
                solo_font.setBold(True)
                painter.setFont(solo_font)
                painter.setPen(QColor("#0F0F11" if solo else "#5A5A60"))
                painter.drawText(solo_rect, Qt.AlignmentFlag.AlignCenter, "S")
            lock_rect = self._subtitle_track_lock_rect(tid)
            if lock_rect is not None:
                self._draw_lock_toggle(painter, lock_rect, bool(track.get("locked")), self._hovered_header_btn == f"sub_lock:{tid}")
        painter.setPen(QColor("#2E2E34"))
        painter.drawLine(QPointF(self.HEADER_W - 1, top), QPointF(self.HEADER_W - 1, top + height))
        painter.restore()

    def _nle_paint_subtitles(self, painter, fill_progress):
        _, _, _, top, height = self._geometry_bands()
        painter.save()
        painter.setClipRect(QRectF(self.HEADER_W, top, max(1, self.width()-self.HEADER_W), height))
        font = QFont(self._font_line)
        font.setPixelSize(12)
        numeric_font = QFont(default_mono_font_name())
        numeric_font.setPixelSize(11)
        show_lines = self.track_visibility.get("lines", True)
        show_words = self.track_visibility.get("words", True)
        for _, track, lane, editable in self._subtitle_lane_rects():
            if lane.bottom() < top or lane.top() > top + height:
                continue
            tid = str(track["track_id"])
            expanded = tid in self.expanded_subtitle_track_ids
            solo = tid == self.activeSoloSubtitleTrackId
            painter.setPen(QColor("#232327"))
            painter.drawLine(QPointF(self.HEADER_W, lane.bottom()), QPointF(self.width(), lane.bottom()))
            painter.save()
            painter.setClipRect(lane.intersected(QRectF(self.HEADER_W, top, self.width()-self.HEADER_W, height)), Qt.ClipOperation.IntersectClip)
            painter.setOpacity(1.0 if solo else 0.45)
            for li, line in enumerate(self._nle_lane_lines(track)):
                rect = self._nle_line_rect(line, lane, li, editable)
                if rect.right() < self.HEADER_W or rect.left() > self.width():
                    continue
                tokens = line.get("tokens", [])
                selected = editable and (line.get("line_id") == self.selected_line_id or line.get("line_id") in self.selected_line_ids)
                if show_lines:
                    painter.setBrush(QColor("#263B5E"))
                    painter.setPen(QPen(QColor(StudioColors.ACCENT_PRIMARY if selected else "#3B5B8C"), 1.3 if selected else 1))
                    painter.drawRoundedRect(rect, 4, 4)
                    painter.save()
                    path = QPainterPath()
                    path.addRoundedRect(rect, 4, 4)
                    painter.setClipPath(path, Qt.ClipOperation.IntersectClip)
                    if show_words:
                        for ti, token in enumerate(tokens):
                            end = int(token["end_ms"])
                            if editable and self.live_tap_preview and self.live_tap_preview[:2] == (li, ti):
                                end = max(int(token["start_ms"])+40, int(self.live_tap_preview[2]))
                            x0, x1 = self.ms_to_x(int(token["start_ms"])), self.ms_to_x(end)
                            micro = QRectF(x0, rect.bottom()-self.WORD_MICRO_H, max(1, x1-x0), self.WORD_MICRO_H)
                            painter.fillRect(micro, word_status_color(token))
                            if editable and (token.get("token_id") == self.selected_token_id or token.get("token_id") in self.selected_token_ids):
                                painter.fillRect(QRectF(x0, micro.top(), max(1, x1-x0), 1), QColor(StudioColors.ACCENT_PRIMARY))
                            painter.setPen(QPen(QColor(255, 255, 255, 64), 1))
                            painter.drawLine(QPointF(x1, micro.top()), QPointF(x1, micro.bottom()))
                    painter.restore()
                    painter.setPen(QColor("#E5E5EA"))
                    label_rect = rect.adjusted(6, 0, -6, -6)
                    if label_rect.width() > 12:
                        painter.setFont(numeric_font)
                        prefix = f"#{li+1:02d} "
                        prefix_w = painter.fontMetrics().horizontalAdvance(prefix)
                        painter.drawText(label_rect, Qt.AlignmentFlag.AlignVCenter, prefix)
                        painter.setFont(font)
                        text_rect = label_rect.adjusted(prefix_w, 0, 0, 0)
                        text = "".join(str(t.get("text", "")) for t in tokens)
                        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter,
                                         painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(0, int(text_rect.width()))))
                if not expanded or not show_words:
                    continue
                word_band = self._nle_word_band(lane, True)
                for ti, token in enumerate(tokens):
                    start, end = int(token["start_ms"]), int(token["end_ms"])
                    if editable and self.live_tap_preview and self.live_tap_preview[:2] == (li, ti):
                        end = max(start+40, int(self.live_tap_preview[2]))
                    x0, x1 = self.ms_to_x(start), self.ms_to_x(end)
                    if x1 < self.HEADER_W or x0 > self.width():
                        continue
                    word_rect = QRectF(x0, word_band.top(), max(4, x1-x0), word_band.height())
                    chosen = editable and (token.get("token_id") == self.selected_token_id or token.get("token_id") in self.selected_token_ids)
                    painter.setBrush(QColor("#263B5E"))
                    painter.setPen(QPen(QColor(StudioColors.ACCENT_PRIMARY if chosen else "#3B5B8C"), 1.3 if chosen else 1))
                    painter.drawRoundedRect(word_rect, 3, 3)
                    progress = fill_progress(token, self.playhead_ms)
                    if progress:
                        accent = QColor(StudioColors.ACCENT_PRIMARY)
                        accent.setAlpha(70)
                        painter.fillRect(QRectF(x0+1, word_rect.top()+1, max(0, (word_rect.width()-2)*progress), word_rect.height()-2), accent)
                    painter.fillRect(QRectF(x0+1, word_rect.bottom()-3, max(1, word_rect.width()-2), 2), word_status_color(token))
                    text_rect = word_rect.adjusted(4, 0, -4, -2)
                    ruby = str(token.get("ruby") or "")
                    if ruby and word_rect.width() >= 28:
                        ruby_font = QFont(self._font_ruby)
                        ruby_font.setPixelSize(9)
                        painter.setFont(ruby_font)
                        painter.setPen(QColor("#8E8E93"))
                        ruby_rect = QRectF(word_rect.left()+3, word_rect.top()+1, max(1, word_rect.width()-6), 10)
                        painter.drawText(ruby_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                                         painter.fontMetrics().elidedText(ruby, Qt.TextElideMode.ElideRight, int(ruby_rect.width())))
                        text_rect.adjust(0, 8, 0, 0)
                    painter.setFont(font)
                    painter.setPen(QColor("#E5E5EA"))
                    painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignHCenter,
                                     painter.fontMetrics().elidedText(str(token.get("text", "")), Qt.TextElideMode.ElideRight, max(0, int(word_rect.width()-8))))
                    if self.px_per_sec >= 65:
                        painter.setPen(QPen(QColor("#C6CBD4"), 1, Qt.PenStyle.DashLine))
                        for curve in (token.get("sub_curves") or [])[1:]:
                            ax = self.ms_to_x(start + int(curve.get("offset_ms", 0)))
                            painter.drawLine(QPointF(ax, word_rect.top()+3), QPointF(ax, word_rect.bottom()-3))
            painter.restore()
        painter.restore()

    def _nle_tooltip_at(self, point):
        for _, track, lane, _ in self._subtitle_lane_rects():
            hit = self._hit_test_subtitle_lane(point.y())
            if hit is None or hit[1]["track_id"] != track["track_id"]:
                continue
            tid = str(track["track_id"])
            if point.x() < self.HEADER_W:
                for kind in ("expand", "solo", "lock"):
                    rect = self._nle_subtitle_button_rect(tid, kind)
                    if rect is not None and rect.contains(point):
                        return {
                            "expand": nle_text(self.ui_lang, "展开/收起逐字微调", "展開/收起逐字微調", "Expand/collapse word timing"),
                            "solo": nle_text(self.ui_lang, "独占字幕预览（不切换编辑轨）", "獨佔字幕預覽（不切換編輯軌）", "Exclusive subtitle preview (editing track unchanged)"),
                            "lock": tr(self.ui_lang, "ctx_unlock_track" if track.get("locked") else "ctx_lock_track"),
                        }[kind]
                return str(track.get("name") or tid)
            for li, line in enumerate(self._nle_lane_lines(track)):
                rect = self._nle_line_rect(line, lane)
                word_band = self._nle_word_band(lane, tid in self.expanded_subtitle_track_ids)
                if not (rect.top() <= point.y() <= max(rect.bottom(), word_band.bottom())):
                    continue
                if word_band.top() <= point.y() <= word_band.bottom():
                    for token in line.get("tokens", []):
                        start, end = int(token["start_ms"]), int(token["end_ms"])
                        if self.ms_to_x(start)-2 <= point.x() <= self.ms_to_x(end)+2:
                            confidence = token.get("confidence")
                            conf_text = f"{float(confidence):.3f}" if confidence is not None else "—"
                            tip = f"{token.get('text', '')}\n{start}–{end} ms · {end-start} ms\n{nle_text(self.ui_lang, '置信度', '置信度', 'Confidence')} {conf_text} · {token.get('status', 'verified')}"
                            if token.get("ruby"):
                                tip += f"\n{token['ruby']}"
                            if token.get("review_reason"):
                                tip += f"\n{token['review_reason']}"
                            curves = token.get("sub_curves") or []
                            if len(curves) > 1:
                                tip += "\n" + " · ".join(f"{int(c.get('offset_ms', 0))}ms" for c in curves)
                            return tip
                if rect.left() <= point.x() <= rect.right():
                    tokens = line.get("tokens", [])
                    count = sum(t.get("status", "verified") == "verified" for t in tokens)
                    text = "".join(str(t.get("text", "")) for t in tokens)
                    return f"L{li+1:02d} · {text}\n{line['start_ms']}–{line['end_ms']} ms · ✓ {count}/{len(tokens)}\n" + nle_text(self.ui_lang, "双击展开逐字微调", "雙擊展開逐字微調", "Double-click to expand word timing")
        return ""

    def mouseDoubleClickEvent(self, event):
        point = event.position()
        if self._locked or event.button() != Qt.MouseButton.LeftButton or point.x() < self.HEADER_W:
            super().mouseDoubleClickEvent(event)
            return
        hit = self._hit_test_subtitle_lane(point.y())
        if hit is None:
            super().mouseDoubleClickEvent(event)
            return
        _, track, lane, editable = hit
        lines = self._nle_lane_lines(track)
        clicked = next((l for l in lines if self._nle_line_rect(l, lane).contains(point)), None)
        if clicked is None:
            super().mouseDoubleClickEvent(event)
            return
        self._drag_mode = None
        tid = str(track["track_id"])
        if not editable:
            self.active_subtitle_track_id = tid
            self.subtitle_track_selected.emit(tid)
        self.selected_line_id = clicked["line_id"]
        self.set_subtitle_track_expanded(tid, True)
        event.accept()

    def _nle_razor_click(self, point):
        if self.edit_tool != "razor" or not self.project or point.x() < self.HEADER_W:
            return False
        hit = self._hit_test_subtitle_lane(point.y())
        if hit is None or not hit[3]:
            return False
        track = hit[1]
        if track.get("locked"):
            return True
        at = self.x_to_ms(point.x())
        for line in self.project.get("lines", []):
            rect = self._nle_line_rect(line, hit[2])
            if not rect.top() <= point.y() <= hit[2].bottom()-3:
                continue
            for token in line.get("tokens", []):
                if int(token["start_ms"]) <= at <= int(token["end_ms"]):
                    self.selected_line_id, self.selected_token_id = line["line_id"], token["token_id"]
                    self.token_selected.emit(line["line_id"], token["token_id"])
                    self.split_selected_token(at)
                    return True
        return False


class TimelineWorkspaceMixin:
    """One-row toolbar; secondary legacy actions remain reachable in the overflow menu."""
    def _nle_rebuild_toolbar(self, frame):
        self.nle_timeline_toolbar = frame
        frame.setObjectName("TimelineNleToolbar")
        frame.setFixedHeight(36)
        root = frame.layout()
        def detach(layout):
            while layout.count():
                item = layout.takeAt(0)
                if item.layout():
                    detach(item.layout())
                    item.layout().deleteLater()
                elif item.widget():
                    item.widget().hide()
                    item.widget().setParent(self)
        detach(root)
        root.setContentsMargins(10, 0, 10, 0)
        root.setSpacing(0)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        root.addLayout(row)
        self.nle_toolbar_zones = []
        for index in range(3):
            if index:
                divider = QFrame()
                divider.setFixedSize(1, 20)
                divider.setStyleSheet("background:#2E2E34;border:0;")
                row.addWidget(divider)
            zone = QWidget()
            zone.setObjectName(f"TimelineNleZone{index}")
            layout = QHBoxLayout(zone)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(4)
            row.addWidget(zone, 1 if index == 1 else 0)
            self.nle_toolbar_zones.append(layout)
        left, center, right = self.nle_toolbar_zones
        def button(kind=None, checkable=False):
            b = QPushButton()
            b.setObjectName("TimelineNleButton")
            b.setFixedSize(26, 26)
            b.setIconSize(QSize(16, 16))
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setCheckable(checkable)
            if kind:
                b.setIcon(make_tool_icon(kind))
            return b
        self.nle_tool_select, self.nle_tool_razor = button("select", True), button("razor", True)
        self.nle_mode_pill = QFrame()
        self.nle_mode_pill.setObjectName("TimelineNleModes")
        mode_layout = QHBoxLayout(self.nle_mode_pill)
        mode_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout.setSpacing(0)
        self.nle_edit_group = QButtonGroup(self)
        self.nle_edit_group.setExclusive(True)
        for mode, b in (("select", self.nle_tool_select), ("razor", self.nle_tool_razor)):
            b.setMinimumWidth(68)
            b.setMaximumWidth(110)
            self.nle_edit_group.addButton(b)
            b.clicked.connect(lambda _checked=False, m=mode: self._set_timeline_edit_mode(m))
            mode_layout.addWidget(b)
        left.addWidget(self.nle_mode_pill)
        self.nle_tool_select.setChecked(True)
        self.btn_tl_snap.setObjectName("TimelineNleButton")
        self.btn_tl_snap.setFixedSize(26, 26)
        left.addWidget(self.btn_tl_snap)
        self.nle_previous_line, self.nle_next_line = button(), button()
        self.nle_previous_line.setText("⏮")
        self.nle_next_line.setText("⏭")
        self.nle_previous_line.clicked.connect(lambda: self.timeline_widget.select_adjacent_line(-1))
        self.nle_next_line.clicked.connect(lambda: self.timeline_widget.select_adjacent_line(1))
        left.addWidget(self.nle_previous_line)
        left.addWidget(self.nle_next_line)
        self.nle_wave_label = QLabel()
        center.addWidget(self.nle_wave_label)
        self.wf_source_combo.setFixedHeight(26)
        self.wf_source_combo.setFixedWidth(105)
        center.addWidget(self.wf_source_combo)
        self.nle_nudge_pill = QFrame()
        self.nle_nudge_pill.setObjectName("TimelineNleNudge")
        nudge = QHBoxLayout(self.nle_nudge_pill)
        nudge.setContentsMargins(0, 0, 0, 0)
        nudge.setSpacing(0)
        self.nle_nudge_left, self.nle_nudge_right = button(), button()
        for b, label, delta in ((self.nle_nudge_left, "-20ms", -20), (self.nle_nudge_right, "+20ms", 20)):
            b.setFixedWidth(48)
            b.setText(label)
            b.clicked.connect(lambda _checked=False, d=delta: self._nudge_selected(d, "both"))
            nudge.addWidget(b)
        center.addWidget(self.nle_nudge_pill)
        self.nle_new_subtitle_track = button()
        self.nle_new_subtitle_track.setMinimumWidth(94)
        self.nle_new_subtitle_track.setMaximumWidth(160)
        self.nle_new_subtitle_track.clicked.connect(self._open_create_subtitle_track_dialog)
        center.addWidget(self.nle_new_subtitle_track)
        center.addStretch(1)
        self.nle_expand_all_words = button(checkable=True)
        self.nle_expand_all_words.setText("▾≡")
        self.nle_expand_all_words.toggled.connect(self.timeline_widget.set_all_words_expanded)
        self.timeline_widget.subtitle_track_expansion_changed.connect(self._nle_sync_expand_button)
        right.addWidget(self.nle_expand_all_words)
        for widget in (self.btn_zoom_out, self.zoom_slider, self.btn_zoom_in, self.btn_zoom_fit):
            if widget is not self.zoom_slider:
                widget.setObjectName("TimelineNleButton")
                widget.setFixedSize(26, 26)
            else:
                widget.setFixedWidth(88)
            right.addWidget(widget)
        self.nle_more = QToolButton()
        self.nle_more.setObjectName("TimelineNleButton")
        self.nle_more.setFixedSize(26, 26)
        self.nle_more.setText("···")
        self.nle_more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.nle_more_menu = QMenu(self)
        self.nle_more.setMenu(self.nle_more_menu)
        right.addWidget(self.nle_more)
        self.nle_legacy_menu_actions = []
        for attr in (
            "btn_prev_tok", "btn_next_tok", "btn_split_tok", "btn_merge_tok", "btn_verify_tok",
            "btn_line_left", "btn_line_right", "btn_tl_marker", "btn_tl_set_in", "btn_tl_set_out", "btn_tl_clear_loop",
            "btn_add_audio_track", "btn_auto_align", "btn_ab_switch", "btn_ghost_overlay", "btn_track_phase", "btn_track_rms_match",
        ):
            original = getattr(self, attr)
            action = self.nle_more_menu.addAction(original.toolTip() or original.text() or attr)
            action.triggered.connect(lambda _checked=False, b=original: b.click())
            self.nle_legacy_menu_actions.append((action, original))
        self.nle_more_menu.addSeparator()
        self.nle_more_menu.addMenu(self._tl_tracks_menu)
        panel = QWidget()
        controls = QVBoxLayout(panel)
        controls.setContentsMargins(10, 6, 10, 6)
        # The detailed height selector remains a compatibility object; expansion is per track.
        line = QHBoxLayout()
        line.addWidget(self.lbl_tl_view)
        line.addWidget(self.tl_view_combo)
        self.lbl_tl_view.show()
        self.tl_view_combo.show()
        controls.addLayout(line)
        offset = QHBoxLayout()
        for b in (self.btn_track_off_m10, self.btn_track_off_m1, self.sp_track_offset, self.btn_track_off_p1, self.btn_track_off_p10):
            offset.addWidget(b)
            b.show()
        controls.addLayout(offset)
        settings = QWidgetAction(self.nle_more_menu)
        settings.setDefaultWidget(panel)
        self.nle_more_menu.addAction(settings)
        self.nle_more_menu.aboutToShow.connect(self._nle_refresh_overflow)
        for layout in self.nle_toolbar_zones:
            for index in range(layout.count()):
                widget = layout.itemAt(index).widget()
                if widget:
                    widget.show()
        self._nle_retranslate_toolbar()
        self._nle_refresh_theme()

    def _nle_refresh_overflow(self):
        for action, original in self.nle_legacy_menu_actions:
            action.setText(original.toolTip() or original.text())
            action.setEnabled(original.isEnabled())
            action.setCheckable(original.isCheckable())
            if original.isCheckable():
                action.setChecked(original.isChecked())
        self._tl_tracks_menu.setTitle(tr(self.ui_lang, "btn_tl_tracks"))

    def _set_timeline_edit_mode(self, mode):
        if mode not in ("select", "razor"):
            return
        self.timeline_widget.edit_tool = mode
        self.nle_tool_select.setChecked(mode == "select")
        self.nle_tool_razor.setChecked(mode == "razor")
        self._nle_refresh_theme()
        self.timeline_widget.setFocus()

    def _nle_timeline_has_focus(self):
        focused = QApplication.focusWidget()
        return focused is self.timeline_widget or (focused is not None and self.tl_panel.isAncestorOf(focused))

    def _nle_sync_expand_button(self):
        tracks = self.timeline_widget.subtitle_tracks
        active = bool(tracks) and len(self.timeline_widget.expanded_subtitle_track_ids) == len(tracks)
        self.nle_expand_all_words.blockSignals(True)
        self.nle_expand_all_words.setChecked(active)
        self.nle_expand_all_words.setEnabled(bool(tracks))
        self.nle_expand_all_words.blockSignals(False)
        self._nle_refresh_theme()

    def _nle_retranslate_toolbar(self):
        if not hasattr(self, "nle_tool_select"):
            return
        L = self.ui_lang
        self.nle_tool_select.setText(nle_text(L, "选择", "選擇", "Select"))
        self.nle_tool_select.setToolTip(nle_text(L, "选择工具 (V，时间线内)", "選擇工具 (V，時間線內)", "Selection tool (V in timeline)"))
        self.nle_tool_razor.setText(nle_text(L, "切分", "切分", "Razor"))
        self.nle_tool_razor.setToolTip(nle_text(L, "切分工具 (C，时间线内)", "切分工具 (C，時間線內)", "Razor tool (C in timeline)"))
        self.btn_tl_snap.setToolTip(nle_text(L, "吸附 (N)", "吸附 (N)", "Snapping (N)"))
        self.nle_previous_line.setToolTip(nle_text(L, "上一句 (↑)", "上一句 (↑)", "Previous line (↑)"))
        self.nle_next_line.setToolTip(nle_text(L, "下一句 (↓)", "下一句 (↓)", "Next line (↓)"))
        self.nle_wave_label.setText(nle_text(L, "波形", "波形", "Wave"))
        self.nle_new_subtitle_track.setText(nle_text(L, "+ 新建字幕轨", "+ 新建字幕軌", "+ Subtitle track"))
        self.nle_new_subtitle_track.setToolTip(self.nle_new_subtitle_track.text())
        self.nle_expand_all_words.setToolTip(nle_text(L, "展开/收起全部逐字", "展開/收起全部逐字", "Expand/collapse all word lanes"))
        self.nle_more.setToolTip(nle_text(L, "更多时间线与音轨工具", "更多時間線與音軌工具", "More timeline and audio tools"))
        self.nle_nudge_left.setToolTip(nle_text(L, "选中字词提前 20ms", "選中字詞提前 20ms", "Nudge selected words -20ms"))
        self.nle_nudge_right.setToolTip(nle_text(L, "选中字词延后 20ms", "選中字詞延後 20ms", "Nudge selected words +20ms"))
        self.zoom_slider.setToolTip(nle_text(L, "时间线缩放 (Ctrl+滚轮)", "時間線縮放 (Ctrl+滾輪)", "Timeline zoom (Ctrl+wheel)"))

    def _nle_refresh_theme(self):
        if not hasattr(self, "nle_timeline_toolbar"):
            return
        accent = StudioColors.ACCENT_PRIMARY
        self.nle_timeline_toolbar.setStyleSheet(f"""
            QFrame#TimelineNleToolbar {{background:#18181B;border:0;border-bottom:1px solid #2E2E34;}}
            QWidget#TimelineNleZone0,QWidget#TimelineNleZone1,QWidget#TimelineNleZone2 {{background:transparent;}}
            #TimelineNleToolbar QLabel {{color:#8E8E93;font-size:11px;background:transparent;}}
            #TimelineNleToolbar QPushButton,#TimelineNleToolbar QToolButton {{background:#232327;color:#E5E5EA;border:1px solid #2E2E34;border-radius:4px;padding:0 3px;font-size:11px;min-height:24px;max-height:24px;}}
            #TimelineNleToolbar QPushButton:checked {{background:{StudioColors.ACCENT_PRIMARY_BG};color:{accent};border-color:{accent};}}
            #TimelineNleToolbar QPushButton:hover,#TimelineNleToolbar QToolButton:hover {{background:#2E2E34;}}
            #TimelineNleToolbar QComboBox {{background:#232327;color:#E5E5EA;border:1px solid #2E2E34;border-radius:4px;padding:0 5px;font-size:11px;min-height:24px;max-height:24px;}}
            QFrame#TimelineNleModes {{background:#232327;border:1px solid #2E2E34;border-radius:4px;}}
            QFrame#TimelineNleModes QPushButton {{border:0;border-right:1px solid #2E2E34;border-radius:0;}}
            QFrame#TimelineNleNudge {{background:#232327;border:0;border-radius:4px;}}
            QFrame#TimelineNleNudge QPushButton {{font-family:{mono_font_family()};border-radius:0;border:0;border-right:1px solid #2E2E34;}}
        """)
        for button, kind in ((self.nle_tool_select, "select"), (self.nle_tool_razor, "razor"), (self.btn_tl_snap, "snap")):
            button.setIcon(make_tool_icon(kind))
        self.timeline_widget.update()

    def _on_subtitle_track_solo_changed(self, track_id):
        if self.project is None:
            return
        tracks = ensure_subtitle_tracks(self.project)
        if not any(str(t["track_id"]) == track_id for t in tracks):
            return
        # View-only change: never insert an edit command into timing undo/redo history.
        self.project["activeSoloSubtitleTrackId"] = track_id
        self.timeline_widget.set_subtitle_solo(track_id)
        self.preview_widget.set_project(self.project)
        self.preview_widget.update()
