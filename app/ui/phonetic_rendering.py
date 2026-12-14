"""Shared outline/slot geometry for the live renderer, RGBA video frames and ASS export."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainterPath, QPainterPathStroker, QTransform
from app.phonetics import (FONT_FALLBACKS, default_phonetic_font, fit_phonetic_slot,
                           is_han_char, normalize_phonetic_style, split_bopomofo, token_phonetics)


def resolve_phonetic_config(style, main_family, main_size):
    cfg = normalize_phonetic_style(style.get("ruby"))
    cfg["enabled"] = bool(style.get("show_ruby", True)) and bool(cfg["enabled"])
    cfg["font_family"] = main_family if cfg.get("follow_main_font") else cfg.get("font_family") or default_phonetic_font()
    cfg["font_size"] = max(12, min(72, int(cfg["font_size"])))
    if cfg["follow_main_stroke"]:
        cfg["stroke_color"] = style.get("stroke_color", "#0F172A")
        cfg["sung_stroke_enabled"] = bool(style.get("sung_stroke_color"))
        cfg["sung_stroke_color"] = style.get("sung_stroke_color") or "#FFFFFF"
        cfg["inner_stroke_width"] = max(0, float(style.get("inner_stroke_width", 0))) * cfg["font_size"] / max(1, main_size)
        cfg["inner_stroke_color"] = style.get("inner_stroke_color", "#FFFFFF")
    else:
        cfg.setdefault("inner_stroke_width", 0.0)
        cfg.setdefault("inner_stroke_color", "#FFFFFF")
    cfg["sung_rim_width"] = 1.3 * cfg["font_size"] / max(1, main_size) if cfg["follow_main_stroke"] and cfg["sung_stroke_enabled"] else 0.0
    return cfg


def phonetic_color(value, default="#FFFFFF"):
    """Use the project's RGBA convention, not Qt's eight-digit ARGB convention."""
    if isinstance(value, QColor):
        return QColor(value)
    text = str(value or default).strip()
    if text.startswith("#") and len(text) == 9:
        try:
            return QColor(*(int(text[i:i+2], 16) for i in (1, 3, 5, 7)))
        except ValueError:
            return QColor(default)
    result = QColor(text)
    return result if result.isValid() else QColor(default)


def phonetic_font(cfg, size=None):
    font = QFont()
    font.setFamilies(list(dict.fromkeys([cfg["font_family"], *FONT_FALLBACKS])))
    font.setPixelSize(max(1, int(round(size or cfg["font_size"]))))
    font.setBold(bool(cfg["bold"]))
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(cfg["letter_spacing"]))
    return font


def vertical_column_width(cfg, main_size):
    if not cfg.get("enabled") or cfg["scheme"] != "bopomofo" or cfg["bopomofo_layout"] != "vertical_right":
        return 0.0
    size = min(cfg["font_size"], max(10, main_size / 3.1))
    stroke = float(cfg.get("stroke_width", 0)) + float(cfg.get("inner_stroke_width", 0)) + float(cfg.get("sung_rim_width", 0))
    return size * 1.7 + max(4.0, size * 0.14) + 2*stroke


def token_advance(font, text, cfg):
    fm = QFontMetricsF(font)
    extra = vertical_column_width(cfg, font.pixelSize())
    if not extra:
        return max(4.0, fm.horizontalAdvance(text))
    return max(4.0, fm.horizontalAdvance(text) + extra*sum(is_han_char(c) for c in text))


def main_text_path(font, text, x, baseline, cfg):
    path = QPainterPath()
    extra = vertical_column_width(cfg, font.pixelSize())
    if not extra:
        path.addText(x, baseline, font, text)
        return path
    fm = QFontMetricsF(font)
    pending = ""
    for char in text:
        if not is_han_char(char):
            pending += char
            continue
        if pending:
            path.addText(x, baseline, font, pending)
            x += fm.horizontalAdvance(pending)
            pending = ""
        path.addText(x, baseline, font, char)
        x += fm.horizontalAdvance(char) + extra
    if pending:
        path.addText(x, baseline, font, pending)
    return path


@lru_cache(maxsize=4096)
def _syllable_path(families, size, bold, spacing, text):
    font = QFont()
    font.setFamilies(list(families))
    font.setPixelSize(size)
    font.setBold(bold)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    path = QPainterPath()
    path.addText(0, 0, font, text)
    return path


def glyph_path(cfg, text, size=None):
    font = phonetic_font(cfg, size)
    return QPainterPath(_syllable_path(tuple(font.families()), font.pixelSize(), font.bold(), font.letterSpacing(), text))


@dataclass
class PhoneticSlot:
    text: str
    path: QPainterPath
    token_index: int
    char_index: int
    progress_start: float
    progress_end: float
    center_x: float
    baseline_y: float
    slot_width: float
    hard_clip: QRectF | None = None

    def progress(self, token_progress):
        return max(0.0, min(1.0, (token_progress-self.progress_start)/max(0.001, self.progress_end-self.progress_start)))


def build_phonetic_slots(style, tokens, spans, baseline, ascent, main_font, cfg=None):
    cfg = cfg or resolve_phonetic_config(style, main_font.family(), main_font.pixelSize())
    if not cfg["enabled"]:
        return []
    readings = token_phonetics(tokens, cfg)
    mf = QFontMetricsF(main_font)
    plain = QFont(main_font)
    plain.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0)
    plain_metrics = QFontMetricsF(plain)
    extra = vertical_column_width(cfg, main_font.pixelSize())
    stroke = max(0.0, float(cfg["stroke_width"])) + float(cfg.get("inner_stroke_width", 0)) + cfg.get("sung_rim_width", 0.0)
    slots = []
    for ti, (token, values, span) in enumerate(zip(tokens, readings, spans)):
        text = str(token.get("text") or "")
        total = token_advance(main_font, text, cfg)
        span_width = max(1.0, span[1]-span[0])
        factor = span_width / total
        cursor = 0.0
        for ci, (char, reading) in enumerate(zip(text, values)):
            offset = mf.horizontalAdvance(text[:ci]) + extra*sum(is_han_char(c) for c in text[:ci])
            advance = mf.horizontalAdvance(char) + (extra if is_han_char(char) else 0)
            cursor += advance
            if not is_han_char(char) or not reading:
                continue
            char_width = max(1, plain_metrics.horizontalAdvance(char)) * factor
            left = span[0] + offset*factor
            center = left + char_width/2
            ruby_baseline = baseline-ascent-float(cfg["offset_y"])
            clip = None
            if extra:
                symbols, tone = split_bopomofo(reading)
                if not symbols:
                    continue
                size = min(cfg["font_size"], max(10.0, ascent / 3.1))
                x = left+char_width+max(2.0, size*0.10)
                top = baseline-ascent/2-len(symbols)*size/2
                path = QPainterPath()
                for index, symbol in enumerate(symbols):
                    part = glyph_path(cfg, symbol, size)
                    bounds = part.boundingRect()
                    xf = QTransform.fromTranslate(x-bounds.left(), top+(index+1)*size)
                    path.addPath(xf.map(part))
                if tone:
                    mark = glyph_path(cfg, tone, max(8.0, size*0.65))
                    bounds = mark.boundingRect()
                    if tone == "˙":
                        mx = x+size/2-bounds.center().x()
                        my = top-max(2, size*0.12)-bounds.bottom()
                    else:
                        mx = x+size+max(1, size*0.08)-bounds.left()
                        my = top+(len(symbols)-0.35)*size-bounds.bottom()
                    path.addPath(QTransform.fromTranslate(mx, my).map(mark))
                ruby_baseline = baseline
            else:
                path = glyph_path(cfg, reading)
                bounds = path.boundingRect()
                slot_width = max(1.0, advance*factor)
                sx, uniform = fit_phonetic_slot(bounds.width(), slot_width, cfg["font_size"], stroke, cfg["anti_collision"])
                xf = QTransform()
                xf.translate(center, ruby_baseline)
                xf.scale(sx*uniform, uniform)
                xf.translate(-bounds.center().x(), 0)
                path = xf.map(path)
                if cfg["anti_collision"]:
                    safe = max(1.0, slot_width-max(4.0, cfg["font_size"]*0.14))
                    clip = QRectF(center-safe/2, ruby_baseline-200, safe, 400)
            slots.append(PhoneticSlot(reading, path, ti, ci, offset/total, min(1.0, (offset+advance)/total), center,
                                      ruby_baseline, advance*factor, clip))
    return slots


def _outlined(painter, path, fill, stroke, width, inner_color=None, inner_width=0):
    if width+inner_width > 0:
        stroker = QPainterPathStroker()
        stroker.setWidth((width+inner_width)*2)
        stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.fillPath(stroker.createStroke(path), stroke)
    if inner_width > 0:
        stroker.setWidth(inner_width*2)
        painter.fillPath(stroker.createStroke(path), inner_color or stroke)
    painter.fillPath(path, fill)


class PhoneticRenderingMixin:
    @staticmethod
    def _resolve_ruby_cfg(style, font_family, font_size):
        return resolve_phonetic_config(style, font_family, font_size)

    def _draw_ruby_track(self, painter, style, tokens, token_x_spans, token_progresses, baseline_y,
                         ascent, font_family, font_size, wipe_style, glyph_scale, glyph_lift,
                         sung_top, unsung_col, stroke_col, shadow_col, *, animate_ruby=True, main_font=None):
        if main_font is None:
            main_font = QFont(font_family)
            main_font.setPixelSize(font_size)
            main_font.setBold(bool(style.get("bold", True)))
            main_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(style.get("letter_spacing", 0)))
        else:
            main_font = QFont(main_font)
        cfg = resolve_phonetic_config(style, main_font.family(), main_font.pixelSize())
        slots = build_phonetic_slots(style, tokens, token_x_spans, baseline_y, ascent, main_font, cfg)
        unsung = unsung_col if cfg["follow_main_color"] else phonetic_color(cfg["unsung_color"])
        sung = sung_top if cfg["follow_main_color"] else phonetic_color(cfg["sung_color"])
        stroke = phonetic_color(cfg["stroke_color"])
        sung_stroke = phonetic_color(cfg["sung_stroke_color"]) if cfg["sung_stroke_enabled"] else stroke
        width = max(0, float(cfg["stroke_width"]))
        inner_width = float(cfg.get("inner_stroke_width", 0))
        for slot in slots:
            painter.save()
            if slot.hard_clip is not None:
                painter.setClipRect(slot.hard_clip, Qt.ClipOperation.IntersectClip)
            if cfg["shadow"] and cfg["shadow_depth"] > 0:
                painter.fillPath(QTransform.fromTranslate(cfg["shadow_depth"], cfg["shadow_depth"]).map(slot.path), shadow_col)
            _outlined(painter, slot.path, unsung, stroke, width, phonetic_color(cfg.get("inner_stroke_color", "#FFFFFF")), inner_width)
            progress = slot.progress(token_progresses[slot.token_index]) if animate_ruby else 0.0
            if progress > 0:
                rim = cfg.get("sung_rim_width", 0.0)
                bounds = slot.path.boundingRect().adjusted(-width-inner_width-rim, -width-inner_width-rim, width+inner_width+rim, width+inner_width+rim)
                painter.setClipRect(QRectF(bounds.left(), bounds.top(), bounds.width()*progress, bounds.height()), Qt.ClipOperation.IntersectClip)
                # One identical clip covers both the sung fill and the sung border.
                if rim > 0:
                    _outlined(painter, slot.path, sung, stroke, width+inner_width+rim)
                _outlined(painter, slot.path, sung, sung_stroke, width, sung_stroke if cfg["sung_stroke_enabled"] else phonetic_color(cfg.get("inner_stroke_color", "#FFFFFF")), inner_width)
            painter.restore()
