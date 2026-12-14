"""Native ASS compilation with measured, font-independent phonetic outline events.

Main lyrics, word timing, transitions, indicators and translation events stay native.
Only the legacy full-line ruby event is replaced by per-parent-character outline slots.
"""
from __future__ import annotations

import copy
import json
import re
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QGuiApplication, QPainterPath, QTransform
from app.phonetics import is_han_char, token_phonetics
from app.ui.phonetic_rendering import build_phonetic_slots, resolve_phonetic_config, token_advance, vertical_column_width, phonetic_color


def _ms(value):
    hours, minutes, seconds = value.split(":")
    return round((int(hours)*3600+int(minutes)*60+float(seconds))*1000)


def _color(value):
    color = phonetic_color(value)
    return f"&H{color.blue():02X}{color.green():02X}{color.red():02X}&"


def _color_fx(fx, fill, outline, shadow, hide_fill=False):
    """Combine per-channel RGBA opacity with native fades instead of resetting either."""
    opacity = {1: phonetic_color(fill).alpha(), 2: phonetic_color(fill).alpha(),
               3: phonetic_color(outline).alpha(), 4: phonetic_color(shadow).alpha()}
    if hide_fill:
        opacity[1] = opacity[2] = 0
    def tag(channel, alpha):
        combined = round(255-opacity[channel]*(255-alpha)/255)
        return f"\\{channel}a&H{combined:02X}&"
    def replace(match):
        name, value = match.group(1).lower(), int(match.group(2), 16)
        return "".join(tag(channel, value) for channel in opacity) if name == "alpha" else tag(int(name[0]), value)
    initial = "".join(tag(channel, 0) for channel in opacity)
    return initial+re.sub(r"\\(alpha|[1-4]a)&H([0-9a-f]{1,2})&", replace, fx, flags=re.IGNORECASE)


def _vector(path):
    bounds = path.boundingRect()
    path = QTransform.fromTranslate(-bounds.left(), -bounds.top()).map(path)
    output, i = [], 0
    def point(el):
        return f"{el.x:.3f} {el.y:.3f}"
    while i < path.elementCount():
        element = path.elementAt(i)
        if element.type == QPainterPath.ElementType.MoveToElement:
            output.append("m "+point(element))
        elif element.type == QPainterPath.ElementType.LineToElement:
            output.append("l "+point(element))
        elif element.type == QPainterPath.ElementType.CurveToElement and i+2 < path.elementCount():
            output.append("b "+" ".join(point(path.elementAt(j)) for j in range(i, i+3)))
            i += 2
        i += 1
    return " ".join(output), bounds


def _curve(token):
    start, end = int(token["start_ms"]), int(token["end_ms"])
    curves = token.get("sub_curves") or []
    if not curves:
        return [(start, 0.0), (max(start+1, end), 1.0)]
    total = sum(max(0.01, float(c.get("weight", 1))) for c in curves)
    breakpoints = {start, max(start+1, end)}
    for segment in curves:
        off = int(segment.get("offset_ms", 0))
        duration = max(1, int(segment.get("duration_ms", 1)))
        breakpoints.update((max(start, min(end, start+off)), max(start, min(end, start+off+duration)),
                            max(start, min(end, start+off+duration+1))))
    def progress(time):
        if time <= start:
            return 0.0
        if time >= end:
            return 1.0
        elapsed, accumulated = time-start, 0.0
        # Preserve the existing ordered sub-curve timing, including overlapping segments.
        for segment in curves:
            off = int(segment.get("offset_ms", 0))
            duration = max(1, int(segment.get("duration_ms", 1)))
            weight = max(0.01, float(segment.get("weight", 1)))/total
            if elapsed <= off+duration:
                local = max(0.0, min(1.0, (elapsed-off)/duration))
                return max(0.0, min(1.0, accumulated+weight*local))
            accumulated += weight
        return 1.0
    return [(time, progress(time)) for time in sorted(breakpoints)]


def _interpolate(points, time):
    if time <= points[0][0]:
        return points[0][1]
    for (t0, p0), (t1, p1) in zip(points, points[1:]):
        if time <= t1:
            return p0+(p1-p0)*(time-t0)/max(1, t1-t0)
    return points[-1][1]


def _clip_tags(slot, token, bounds, display_start, display_end, timing_offset, motion, sung):
    curve = [(t+timing_offset-display_start, p) for t, p in _curve(token)]
    duration = max(1, display_end-display_start)
    times = {0, duration, *[max(0, min(duration, t)) for t, _ in curve]}
    # Add crossings so a multi-character token keeps the same pixel-relative progression as preview.
    for (t0, p0), (t1, p1) in zip(curve, curve[1:]):
        for threshold in (slot.progress_start, slot.progress_end):
            if p0 < threshold < p1:
                times.add(max(0, min(duration, round(t0+(threshold-p0)*(t1-t0)/(p1-p0)))))
    if motion:
        times.update((max(0, min(duration, motion[4])), max(0, min(duration, motion[5]))))
    def clip(time):
        p = slot.progress(_interpolate(curve, time)) if sung else 1.0
        dx = dy = 0.0
        if motion:
            x0, y0, x1, y1, t0, t1 = motion
            fraction = max(0.0, min(1.0, (time-t0)/max(1, t1-t0)))
            dx, dy = (x0-x1)*(1-fraction), (y0-y1)*(1-fraction)
        left, right = bounds.left(), bounds.left()+bounds.width()*p
        if slot.hard_clip is not None:
            left = max(left, slot.hard_clip.left())
            right = min(right, slot.hard_clip.right())
        right = max(left, right)
        return f"\\clip({round(left+dx)},{round(bounds.top()+dy)},{round(right+dx)},{round(bounds.bottom()+dy)})"
    times = sorted(times)
    tags = clip(0)
    for t0, t1 in zip(times, times[1:]):
        if clip(t0) != clip(t1):
            tags += f"\\t({t0},{t1},{clip(t1)})"
    return tags


def _visual_fx(fx):
    """Preserve timed opacity/blur tags without flattening nested ASS transforms."""
    output, i = [], 0
    while i < len(fx):
        if fx[i] != "\\":
            i += 1
            continue
        start, depth = i, 0
        i += 1
        while i < len(fx):
            if fx[i] == "(":
                depth += 1
            elif fx[i] == ")":
                depth -= 1
            elif fx[i] == "\\" and depth == 0:
                break
            i += 1
        tag = fx[start:i]
        name = re.match(r"\\([a-z]+|[1-4]a)", tag)
        name = name.group(1) if name else ""
        if name in ("fad", "fade", "blur", "be", "alpha", "1a", "2a", "3a", "4a"):
            output.append(tag)
        elif name == "t":
            tag = re.sub(r"\\(?:fscx|fscy|fs|fsp|frz|frx|fry)[-.\d]+", "", tag)
            if "\\blur" in tag or re.search(r"\\(?:alpha|[1-4]a)", tag):
                output.append(tag)
    return "".join(output)


def compile_ass(project):
    """Accept a project dict or JSON string; never mutate the caller's project."""
    import karaoke_pybridge
    source = json.loads(project) if isinstance(project, str) else project
    prepared = copy.deepcopy(source)
    style = source.get("style_preset") or {}
    family, size = style.get("font_family", "Microsoft YaHei"), int(style.get("font_size", 64))
    cfg = resolve_phonetic_config(style, family, size)
    # Ensure native events exist for newly generated schemes, even when legacy token ruby was empty.
    for line in prepared.get("lines", []):
        values = token_phonetics(line.get("tokens", []), cfg)
        for token, readings in zip(line.get("tokens", []), values):
            token["ruby"] = "".join(readings) or None
    native = karaoke_pybridge.compile_ass(json.dumps(prepared))
    if not cfg["enabled"]:
        return native
    if QGuiApplication.instance() is None:
        raise RuntimeError("Phonetic outline ASS export requires the application's Qt GUI context")
    font = QFont(family)
    font.setPixelSize(size)
    font.setBold(True)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(style.get("letter_spacing", 0)))
    fm = QFontMetricsF(font)
    lines = source.get("lines") or []
    output, line_index = [], 0
    # There is one main KTV dialogue per source line; invisible/non-Han lines still advance the index.
    current_line, main_fx = None, ""
    extra = vertical_column_width(cfg, size)
    for record in native.splitlines():
        fields = record.split(",", 9) if record.startswith("Dialogue:") else []
        if fields and fields[3] in ("KTV_Default", "KTV_Male", "KTV_Female", "KTV_Chorus"):
            current_line = lines[line_index] if line_index < len(lines) else None
            line_index += 1
            main_fx = re.match(r"\{([^}]*)\}", fields[9]).group(1) if fields[9].startswith("{") else ""
        if fields and extra and fields[3] in ("KTV_Default", "KTV_Male", "KTV_Female", "KTV_Chorus", "KTV_Glow", "KTV_InnerStroke"):
            # Reserve a right-side column without inserting text, tokens or karaoke timing tags.
            chunks = re.split(r"(?<!\\)(\{[^}]*\})", fields[9])
            spacing = float(style.get("letter_spacing", 0))
            fields[9] = "".join(chunk if chunk.startswith("{") else "".join(
                f"{{\\fsp{spacing+extra:.3f}}}{c}{{\\fsp{spacing:.3f}}}" if is_han_char(c) else c for c in chunk) for chunk in chunks)
            record = ",".join(fields)
        if not fields or fields[3] != "KTV_Ruby":
            output.append(record)
            continue
        if current_line is None:
            continue
        tokens = current_line.get("tokens") or []
        position = re.search(r"\\pos\(([-.\d]+),([-.\d]+)\)", main_fx)
        moving = re.search(r"\\move\(([^)]+)\)", main_fx)
        alignment = re.search(r"\\an([1-9])", main_fx)
        motion = None
        if moving:
            coordinates = [float(v) for v in moving.group(1).split(",")]
            if len(coordinates) == 4:
                coordinates += [0, max(1, _ms(fields[2])-_ms(fields[1]))]
            motion = coordinates
            x, y = coordinates[2:4]
        elif position:
            x, y = map(float, position.groups())
        else:
            raise ValueError("Native ASS lyric geometry is missing; refusing unanchored phonetic export")
        an = int(alignment.group(1)) if alignment else 2
        widths = [token_advance(font, str(t.get("text") or ""), cfg) for t in tokens]
        total = sum(widths)
        x -= total/2 if an in (2, 5, 8) else total if an in (3, 6, 9) else 0
        baseline = y-fm.descent() if an <= 3 else y+(fm.ascent()-fm.descent())/2 if an <= 6 else y+fm.ascent()
        spans, cursor = [], x
        for width in widths:
            spans.append((cursor, cursor+width))
            cursor += width
        slots = build_phonetic_slots(style, tokens, spans, baseline, fm.ascent(), font, cfg)
        role = current_line.get("role", "default")
        sung_color = style.get({"male": "male_sung_color", "female": "female_sung_color", "chorus": "chorus_sung_color"}.get(role, "sung_color"), "#38BDF8") if cfg["follow_main_color"] else cfg["sung_color"]
        unsung = style.get("unsung_color", "#FFFFFF") if cfg["follow_main_color"] else cfg["unsung_color"]
        stroke, inner = float(cfg["stroke_width"]), float(cfg.get("inner_stroke_width", 0))
        display_start, display_end = _ms(fields[1]), _ms(fields[2])
        timing_offset = int((style.get("timing") or {}).get("offset_ms", -250))
        ruby_fx = re.match(r"\{([^}]*)\}", fields[9]).group(1) if fields[9].startswith("{") else ""
        # Keep the native fade/blur behavior; drawing vectors do not depend on installed ASS fonts.
        fade = _visual_fx(ruby_fx)
        for slot in slots:
            drawing, raw_bounds = _vector(slot.path)
            rim = cfg.get("sung_rim_width", 0.0)
            bounds = raw_bounds.adjusted(-stroke-inner-rim, -stroke-inner-rim, stroke+inner+rim, stroke+inner+rim)
            location = f"\\pos({raw_bounds.left():.3f},{raw_bounds.top():.3f})"
            if motion:
                dx, dy = motion[0]-motion[2], motion[1]-motion[3]
                location = f"\\move({raw_bounds.left()+dx:.3f},{raw_bounds.top()+dy:.3f},{raw_bounds.left():.3f},{raw_bounds.top():.3f},{round(motion[4])},{round(motion[5])})"
            common = f"\\an7{location}\\p1\\fscx100\\fscy100"
            def event(layer, fill, outline, width, sung=False, shadow=0, hide_fill=False):
                clip_bounds = bounds if sung else bounds.adjusted(-shadow, -shadow, shadow, shadow)
                clip = _clip_tags(slot, tokens[slot.token_index], clip_bounds, display_start, display_end, timing_offset, motion, sung)
                shadow_color = style.get("shadow_color", "#000000")
                opacity_fx = _color_fx(fade, fill, outline, shadow_color, hide_fill)
                tags = common+opacity_fx+f"\\1c{_color(fill)}\\2c{_color(fill)}\\3c{_color(outline)}\\bord{width:.3f}\\shad{shadow:.3f}\\4c{_color(shadow_color)}"+clip
                return f"Dialogue: {layer},{fields[1]},{fields[2]},KTV_Ruby,LyricPulse_PhoneticOutline,0,0,0,,{{{tags}}}{drawing}{{\\p0}}"
            output.append(event(2, unsung, cfg["stroke_color"], stroke+inner, shadow=cfg["shadow_depth"] if cfg["shadow"] else 0, hide_fill=inner > 0))
            if inner > 0:
                output.append(event(3, unsung, cfg.get("inner_stroke_color", "#FFFFFF"), inner))
            if cfg["animate"]:
                sung_stroke = cfg["sung_stroke_color"] if cfg["sung_stroke_enabled"] else cfg["stroke_color"]
                if rim > 0:
                    output.append(event(4, sung_color, cfg["stroke_color"], stroke+inner+rim, sung=True, hide_fill=True))
                output.append(event(5, sung_color, sung_stroke, stroke+inner, sung=True, hide_fill=inner > 0))
                if inner > 0:
                    inner_color = sung_stroke if cfg["sung_stroke_enabled"] else cfg.get("inner_stroke_color", "#FFFFFF")
                    output.append(event(6, sung_color, inner_color, inner, sung=True))
    return "\n".join(output)+"\n"
