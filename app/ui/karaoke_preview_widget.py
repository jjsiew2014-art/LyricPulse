from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import uuid
import math
import subprocess
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QFontMetricsF,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QTransform,
)
from PySide6.QtWidgets import QWidget

from app.frame_rates import ffmpeg_frame_rate, render_frame_rate
from app.ui.phonetic_rendering import PhoneticRenderingMixin, token_advance, main_text_path
from app.subtitle_tracks import subtitle_preview_project
from app.ui.preview_monitor import paint_onboarding
from app.i18n import normalize_language, tr
from app.presets import normalize_style_preset
from app.ui.theme import (
    StudioColors,
    default_karaoke_font_name,
    default_ui_font_name,
    load_app_logo_pixmap,
)

try:
    from PySide6.QtMultimedia import QVideoSink
    HAS_VIDEO_SINK = True
except ImportError:
    HAS_VIDEO_SINK = False
    QVideoSink = None  # type: ignore

from ai_worker.hardware_probe import detect_hardware
from ai_worker.media_io import (
    ensure_processable_wav,
    extract_video_preview_frame,
    is_image_file,
    is_video_file,
)
from ai_worker.process_utils import FFmpegPipe, TaskCancelledError, check_cancel
from ai_worker.platform_utils import subprocess_no_window_kwargs

try:
    import karaoke_pybridge  # type: ignore
except ImportError:
    karaoke_pybridge = None


def _parse_color(hex_str: str, default: str = "#FFFFFF") -> QColor:
    s = (hex_str or default).strip()
    if s.startswith("#") and len(s) == 9:
        # #RRGGBBAA -> QColor(r, g, b, a)
        r = int(s[1:3], 16)
        g = int(s[3:5], 16)
        b = int(s[5:7], 16)
        a = int(s[7:9], 16)
        return QColor(r, g, b, a)
    c = QColor(s)
    return c if c.isValid() else QColor(default)


_FONT_FAMILIES_CACHE: Optional[set] = None


def _resolve_cross_platform_font_family(font_family: str) -> str:
    global _FONT_FAMILIES_CACHE
    fam = (font_family or "").strip()
    if not fam:
        return default_karaoke_font_name()
    if fam.lower() in ("kaiti", "biaukai", "stkaiti", "dfkai-sb", "kaiti sc", "kaiti tc"):
        if _FONT_FAMILIES_CACHE is None:
            try:
                _FONT_FAMILIES_CACHE = set(QFontDatabase.families())
            except Exception:
                _FONT_FAMILIES_CACHE = set()
        if fam in _FONT_FAMILIES_CACHE:
            return fam
        for cand in ("KaiTi", "BiauKai", "STKaiti", "Kaiti SC", "Kaiti TC", "DFKai-SB", "Noto Serif TC"):
            if cand in _FONT_FAMILIES_CACHE:
                return cand
    return fam


def _token_progress(token: dict, time_ms: int) -> float:
    s = int(token["start_ms"])
    e = int(token["end_ms"])
    if time_ms <= s:
        return 0.0
    if time_ms >= e:
        return 1.0
    dur = max(1, e - s)
    sub_curves = token.get("sub_curves") or []
    if not sub_curves:
        return (time_ms - s) / dur

    elapsed = time_ms - s
    total_w = sum(max(0.01, float(seg.get("weight", 1.0))) for seg in sub_curves)
    acc_w = 0.0
    for seg in sub_curves:
        off = int(seg.get("offset_ms", 0))
        sd = max(1, int(seg.get("duration_ms", 1)))
        w = max(0.01, float(seg.get("weight", 1.0))) / total_w
        if elapsed <= off + sd:
            local_p = max(0.0, min(1.0, (elapsed - off) / sd))
            return max(0.0, min(1.0, acc_w + w * local_p))
        acc_w += w
    return 1.0


def _apply_easing(t: float, easing: str) -> float:
    t = max(0.0, min(1.0, float(t)))
    if easing == "linear":
        return t
    if easing == "ease_in_out":
        return 2.0 * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 2) * 0.5
    if easing == "back_overshoot":
        c1 = 1.70158
        c3 = c1 + 1.0
        u = t - 1.0
        return max(0.0, 1.0 + c3 * (u ** 3) + c1 * (u ** 2))
    # Default: ease_out_cubic
    u = 1.0 - t
    return 1.0 - (u * u * u)


def _box_blur_1d_rgba(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """Fast vectorized 1D box blur along `axis` (0=vertical, 1=horizontal) on float32 RGBA."""
    if radius <= 0:
        return arr
    k = 2 * radius + 1
    if axis == 1:
        padded = np.pad(arr, ((0, 0), (radius, radius), (0, 0)), mode="edge")
        csum = np.empty((padded.shape[0], padded.shape[1] + 1, 4), dtype=np.float32)
        csum[:, 0, :] = 0.0
        np.cumsum(padded, axis=1, out=csum[:, 1:, :])
        return (csum[:, k:, :] - csum[:, :-k, :]) * (1.0 / k)
    padded = np.pad(arr, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    csum = np.empty((padded.shape[0] + 1, padded.shape[1], 4), dtype=np.float32)
    csum[0, :, :] = 0.0
    np.cumsum(padded, axis=0, out=csum[1:, :, :])
    return (csum[k:, :, :] - csum[:-k, :, :]) * (1.0 / k)


def _apply_directional_blur_qimage(img: QImage, strength: float, direction: str) -> QImage:
    """Applies separable directional box blur (2 passes approximating Gaussian) to a QImage."""
    rad = int(round(max(0.0, min(32.0, float(strength)))))
    if rad <= 0 or img.isNull():
        return img
    rgba = img.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = rgba.width(), rgba.height()
    if w <= 2 or h <= 2:
        return rgba
    buf = rgba.bits()
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, rgba.bytesPerLine()))[:, : w * 4]
    work = arr.reshape((h, w, 4)).astype(np.float32)
    for _ in range(2):
        if direction in ("horizontal", "both"):
            work = _box_blur_1d_rgba(work, rad, axis=1)
        if direction in ("vertical", "both"):
            work = _box_blur_1d_rgba(work, rad, axis=0)
    out_u8 = np.clip(np.rint(work), 0, 255).astype(np.uint8)
    out_img = QImage(w, h, QImage.Format.Format_RGBA8888)
    out_arr = np.frombuffer(out_img.bits(), dtype=np.uint8).reshape((h, out_img.bytesPerLine()))[:, : w * 4]
    out_arr[:] = out_u8.reshape((h, w * 4))
    return out_img


def _resolve_out_phase(trans: dict) -> dict:
    in_eff = trans.get("in_effect") or {}
    out_eff = trans.get("out_effect") or {}
    if str(out_eff.get("effect_type", "same_as_in")) == "same_as_in":
        resolved = dict(in_eff)
        resolved["enabled"] = bool(out_eff.get("enabled", True))
        resolved["duration_ms"] = int(out_eff.get("duration_ms", in_eff.get("duration_ms", 350)))
        return resolved
    return dict(out_eff)


def _compute_transition_transform(trans: dict, in_t: float, out_t: float, applies: bool) -> dict:
    """
    Resolves visual transform parameters for the current frame.
    `in_t` goes 0.0 -> 1.0 during entrance; `out_t` goes 0.0 -> 1.0 during exit.
    """
    res = {
        "opacity": 1.0,
        "dx": 0.0,
        "dy": 0.0,
        "scale": 1.0,
        "blur_strength": 0.0,
        "blur_direction": "horizontal",
        "letter_spacing_delta": 0.0,
        "wipe_reveal": None,
    }
    if not applies or not trans.get("enabled", True):
        return res

    in_eff = trans.get("in_effect") or {}
    out_eff = _resolve_out_phase(trans)

    # Entrance phase (0.0 -> 1.0; p = 1.0 - eased means amount of initial offset remaining)
    if in_eff.get("enabled", True) and in_t < 1.0:
        etype = str(in_eff.get("effect_type", "fade"))
        if etype != "none":
            eased = _apply_easing(in_t, str(in_eff.get("easing", "ease_out_cubic")))
            rem = max(0.0, 1.0 - eased)
            dist = float(in_eff.get("distance_px", 42.0))
            sc_ratio = max(0.2, min(2.0, float(in_eff.get("scale_pct", 85.0)) / 100.0))
            if etype != "wipe_lr":
                res["opacity"] *= max(0.0, min(1.0, eased))
            else:
                res["wipe_reveal"] = max(0.0, min(1.0, eased))
            if etype == "slide_up":
                res["dy"] += dist * rem
            elif etype == "slide_down":
                res["dy"] -= dist * rem
            elif etype == "slide_left":
                res["dx"] -= dist * rem
            elif etype == "slide_right":
                res["dx"] += dist * rem
            elif etype == "zoom_in":
                res["scale"] *= sc_ratio + (1.0 - sc_ratio) * eased
            elif etype == "zoom_out":
                start_sc = max(1.12, 2.0 - sc_ratio)
                res["scale"] *= start_sc + (1.0 - start_sc) * eased
            elif etype == "blur_focus":
                blur_base = max(6.0, float(in_eff.get("blur_strength", 0.0)))
                res["blur_strength"] = max(res["blur_strength"], blur_base * rem)
                res["blur_direction"] = str(in_eff.get("blur_direction", "horizontal"))

            extra_blur = float(in_eff.get("blur_strength", 0.0))
            if etype != "blur_focus" and extra_blur > 0.05:
                res["blur_strength"] = max(res["blur_strength"], extra_blur * rem)
                res["blur_direction"] = str(in_eff.get("blur_direction", "horizontal"))

            sp_delta = float(in_eff.get("letter_spacing_delta", 0.0))
            if abs(sp_delta) > 0.05:
                res["letter_spacing_delta"] += sp_delta * rem

    # Exit phase (0.0 -> 1.0; eased goes 0.0 at steady -> 1.0 at full exit)
    if out_eff.get("enabled", True) and out_t > 0.0:
        etype = str(out_eff.get("effect_type", "fade"))
        if etype != "none":
            eased = max(0.0, min(1.0, _apply_easing(out_t, str(out_eff.get("easing", "ease_out_cubic")))))
            dist = float(out_eff.get("distance_px", 42.0))
            sc_ratio = max(0.2, min(2.0, float(out_eff.get("scale_pct", 85.0)) / 100.0))
            if etype != "wipe_lr":
                res["opacity"] *= max(0.0, 1.0 - eased)
            else:
                cur_wipe = 1.0 - eased
                res["wipe_reveal"] = cur_wipe if res["wipe_reveal"] is None else min(res["wipe_reveal"], cur_wipe)
            if etype == "slide_up":
                res["dy"] -= dist * eased
            elif etype == "slide_down":
                res["dy"] += dist * eased
            elif etype == "slide_left":
                res["dx"] -= dist * eased
            elif etype == "slide_right":
                res["dx"] += dist * eased
            elif etype == "zoom_in":
                res["scale"] *= 1.0 + (sc_ratio - 1.0) * eased
            elif etype == "zoom_out":
                end_sc = max(1.12, 2.0 - sc_ratio)
                res["scale"] *= 1.0 + (end_sc - 1.0) * eased
            elif etype == "blur_focus":
                blur_base = max(6.0, float(out_eff.get("blur_strength", 0.0)))
                res["blur_strength"] = max(res["blur_strength"], blur_base * eased)
                res["blur_direction"] = str(out_eff.get("blur_direction", "horizontal"))

            extra_blur = float(out_eff.get("blur_strength", 0.0))
            if etype != "blur_focus" and extra_blur > 0.05:
                res["blur_strength"] = max(res["blur_strength"], extra_blur * eased)
                res["blur_direction"] = str(out_eff.get("blur_direction", "horizontal"))

            sp_delta = float(out_eff.get("letter_spacing_delta", 0.0))
            if abs(sp_delta) > 0.05:
                res["letter_spacing_delta"] += sp_delta * eased

    return res


@dataclass
class _LineLayoutState:
    line_idx: int
    line: dict
    display_start: int
    display_end: int
    opacity: float
    slot: int
    countdown_dots_remaining: int
    line_visible: bool = True
    in_progress: float = 1.0
    out_progress: float = 0.0
    transition_applies: bool = True
    indicator_active: bool = False
    indicator_progress: float = 0.0
    indicator_step_index: int = 0
    indicator_step_frac: float = 0.0


class KaraokeFrameRenderer:
    """
    WYSIWYG KTV Frame Renderer shared between live PySide6 preview and offline FFmpeg export.
    Supports dual-line alternating layout, 10 entrance/exit lyric transitions, 6 intro countdown
    indicator styles, feathered gradient sweep, leading glow, multi-singer duet coloring, ruby
    phonetics (Jyutping/Pinyin), and translations.
    """

    _MAX_LAYER_CACHE_ENTRIES = 16
    _MAX_LAYER_CACHE_BYTES = 64 * 1024 * 1024

    def __init__(self) -> None:
        self._line_layer_cache: "OrderedDict[tuple, dict]" = OrderedDict()
        self._line_layer_cache_bytes: int = 0
        self._shared_wipe_work: Optional[QImage] = None

    def clear_cache(self) -> None:
        """Releases cached lyric raster layers and temporary wipe scratch buffer."""
        self._line_layer_cache.clear()
        self._line_layer_cache_bytes = 0
        self._shared_wipe_work = None

    def _get_wipe_work(self, box_w: int, box_h: int) -> QImage:
        bw = max(4, int(box_w))
        bh = max(4, int(box_h))
        cur = self._shared_wipe_work
        if (
            cur is None
            or cur.isNull()
            or cur.width() < bw
            or cur.height() < bh
            or (cur.width() * cur.height()) > (bw * bh * 2)
        ):
            cur = QImage(bw, bh, QImage.Format.Format_RGBA8888)
            self._shared_wipe_work = cur
        return cur

    @staticmethod
    def _resolve_ruby_cfg(style: dict, font_family: str, font_size: int) -> dict:
        return PhoneticRenderingMixin._resolve_ruby_cfg(style, font_family, font_size)

    @staticmethod
    def _resolve_layout_offset(style: dict, layout_mode: str, slot: int) -> Tuple[float, float]:
        pos = style.get("position") if isinstance(style.get("position"), dict) else {}
        if layout_mode == "single_line":
            return float(pos.get("single_offset_x", 0)), float(pos.get("single_offset_y", 0))
        if layout_mode == "vertical_stack":
            base_x = float(pos.get("stack_offset_x", 0))
            line_dx = float(pos.get("stack_upper_offset_x", 0) if slot == 0 else pos.get("stack_lower_offset_x", 0))
            return base_x + line_dx, float(pos.get("stack_offset_y", 0))
        if slot == 0:
            return float(pos.get("dual_upper_offset_x", 0)), float(pos.get("dual_upper_offset_y", 0))
        return float(pos.get("dual_lower_offset_x", 0)), float(pos.get("dual_lower_offset_y", 0))

    def compute_active_lines(
        self, project: dict, time_ms: int
    ) -> List[_LineLayoutState]:
        lines = project.get("lines") or []
        style = normalize_style_preset(project.get("style_preset") or {})
        layout_mode = style.get("layout_mode", "dual_alternating")
        num_slots = 1 if layout_mode == "single_line" else 2
        trans = style.get("transition") or {}
        ind = style.get("indicator") or {}
        timing = style.get("timing") or {}
        pre_roll = max(0, int(timing.get("pre_roll_ms", 2000)))
        post_roll = max(0, int(timing.get("post_roll_ms", 2000)))
        offset_ms = int(timing.get("offset_ms", -250))
        bpm = max(40.0, float(project.get("bpm", 90.0)))
        beat_ms = int(max(350, min(750, round(60000.0 / bpm))))

        tr_enabled = bool(trans.get("enabled", True))
        tr_scope = str(trans.get("display_scope", "all_lines"))
        in_eff = trans.get("in_effect") or {}
        out_eff = _resolve_out_phase(trans)
        in_dur = int(in_eff.get("duration_ms", 350)) if (tr_enabled and in_eff.get("enabled", True) and in_eff.get("effect_type") != "none") else 0
        out_dur = int(out_eff.get("duration_ms", 350)) if (tr_enabled and out_eff.get("enabled", True) and out_eff.get("effect_type") != "none") else 0

        ind_enabled = bool(ind.get("enabled", True)) and bool(style.get("show_countdown_dots", True))
        ind_beat_sync = bool(ind.get("beat_sync", True))
        ind_count = max(1, min(12, int(ind.get("count", 4))))
        ind_total = ind_count * beat_ms if ind_beat_sync else max(200, int(ind.get("duration_ms", 4000)))
        ind_step_ms = max(1.0, ind_total / float(ind_count))
        ind_new_para = bool(ind.get("show_on_new_paragraph", True))
        para_gap = max(0, int(ind.get("paragraph_gap_threshold_ms", style.get("countdown_gap_threshold_ms", 4000))))

        slot_last_end = [0] * num_slots
        active: List[_LineLayoutState] = []

        for idx, line in enumerate(lines):
            slot = idx % num_slots
            l_start = max(0, int(line["start_ms"]) + offset_ms)
            l_end = max(l_start, int(line["end_ms"]) + offset_ms)

            next_same_start = None
            for j in range(idx + num_slots, len(lines), num_slots):
                next_same_start = max(0, int(lines[j]["start_ms"]) + offset_ms)
                break

            d_start = max(slot_last_end[slot], max(0, l_start - pre_roll))
            d_end = l_end + post_roll
            if next_same_start is not None:
                d_end = max(l_end, min(d_end, next_same_start - 120))
            slot_last_end[slot] = d_end

            prev_end = 0 if idx == 0 else max(0, int(lines[idx - 1]["end_ms"]) + offset_ms)
            gap_before = max(0, l_start - prev_end)
            is_para_start = (idx == 0) or (gap_before >= para_gap)

            ind_eligible = (
                ind_enabled
                and bool(line.get("countdown_dots", True))
                and ((idx == 0 and l_start >= 400) or (ind_new_para and gap_before >= para_gap))
            )
            ind_start = max(prev_end if idx > 0 else 0, l_start - ind_total)
            ind_active = bool(ind_eligible and (ind_start <= time_ms < l_start) and (l_start > ind_start))
            line_visible = bool(d_start <= time_ms <= d_end)

            if line_visible or ind_active:
                tr_applies = (
                    (tr_scope == "all_lines")
                    or (tr_scope == "first_line_only" and idx == 0)
                    or (tr_scope == "paragraph_starts" and is_para_start)
                    or (tr_scope == "non_first_lines" and idx > 0)
                )

                in_p = 1.0
                if in_dur > 0 and tr_applies and tr_enabled:
                    in_p = max(0.0, min(1.0, (time_ms - d_start) / float(in_dur)))
                out_p = 0.0
                if out_dur > 0 and tr_applies and tr_enabled and (d_end - time_ms) < out_dur:
                    out_p = max(0.0, min(1.0, 1.0 - (d_end - time_ms) / float(out_dur)))

                xf_op = _compute_transition_transform(trans, in_p, out_p, tr_applies)["opacity"] if line_visible else 0.0

                ind_prog = 0.0
                ind_step_idx = 0
                ind_step_frac = 0.0
                dots_rem = 0
                if ind_active:
                    win_dur = max(1.0, float(l_start - ind_start))
                    ind_prog = max(0.0, min(1.0, (time_ms - ind_start) / win_dur))
                    elapsed_ind = max(0.0, float(time_ms - ind_start))
                    ind_step_idx = min(ind_count - 1, int(elapsed_ind / ind_step_ms))
                    ind_step_frac = max(0.0, min(1.0, (elapsed_ind - ind_step_idx * ind_step_ms) / ind_step_ms))
                    rem_float = (l_start - time_ms) / float(max(1.0, ind_step_ms))
                    dots_rem = int(max(1, min(ind_count, math.ceil(rem_float))))

                active.append(
                    _LineLayoutState(
                        line_idx=idx,
                        line=line,
                        display_start=d_start,
                        display_end=d_end,
                        opacity=xf_op,
                        slot=slot,
                        countdown_dots_remaining=dots_rem,
                        line_visible=line_visible,
                        in_progress=in_p,
                        out_progress=out_p,
                        transition_applies=tr_applies,
                        indicator_active=ind_active,
                        indicator_progress=ind_prog,
                        indicator_step_index=ind_step_idx,
                        indicator_step_frac=ind_step_frac,
                    )
                )
        return active

    def frame_signature(self, project: dict, time_ms: int) -> tuple:
        """Compact hashable key to detect identical static frames for zero-copy repeat."""
        active = self.compute_active_lines(project, time_ms)
        if not active:
            return ("empty",)
        style = normalize_style_preset(project.get("style_preset") or {})
        eff_time_ms = time_ms - int((style.get("timing") or {}).get("offset_ms", -250))
        sig = []
        for st in active:
            toks_sig = (
                tuple(round(_token_progress(t, eff_time_ms), 4) for t in st.line.get("tokens", []))
                if st.line_visible
                else ()
            )
            sig.append(
                (
                    st.line_idx,
                    st.line_visible,
                    round(st.in_progress, 3),
                    round(st.out_progress, 3),
                    round(st.opacity, 3),
                    st.indicator_active,
                    round(st.indicator_progress, 3),
                    st.indicator_step_index,
                    toks_sig,
                )
            )
        return tuple(sig)

    def compute_subtitle_band(self, project: dict, width: int, height: int) -> Tuple[int, int]:
        """
        Computes the tight vertical dirty bounding band `(band_y, band_h)` in target pixels
        containing all subtitle tracks, intro indicators, transition motion/blur, ruby phonetics,
        glow, and translations.
        """
        style = normalize_style_preset(project.get("style_preset") or {})
        ref_w = max(1, int(style.get("video_width", 1920)))
        ref_h = max(1, int(style.get("video_height", 1080)))
        scale = min(width / ref_w, height / ref_h)
        offset_y = (height - ref_h * scale) * 0.5

        font_family = str(style.get("font_family") or default_karaoke_font_name())
        font_size = int(style.get("font_size", 64))
        line_spacing = float(style.get("line_spacing", 18.0))
        margin_v = float(style.get("safe_margin_v", 72))
        ruby_cfg = self._resolve_ruby_cfg(style, font_family, font_size)
        show_ruby = bool(ruby_cfg["enabled"])
        show_trans = bool(style.get("show_translation", True))
        stroke_w = float(style.get("stroke_width", 3.5))
        inner_w = float(style.get("inner_stroke_width", 0.0))
        glow_r = float(style.get("glow_radius", 8.0))
        shadow_d = float(style.get("shadow_depth", 3.0))
        lift_px = float(style.get("active_glyph_lift_px", 4.0))

        trans = style.get("transition") or {}
        tr_pad_top = 0.0
        tr_pad_bot = 0.0
        if trans.get("enabled", True):
            in_eff = trans.get("in_effect") or {}
            out_eff = _resolve_out_phase(trans)
            for phase, eff in (("in", in_eff), ("out", out_eff)):
                if not eff.get("enabled", True):
                    continue
                etype = str(eff.get("effect_type", "fade"))
                if etype == "none":
                    continue
                dist = abs(float(eff.get("distance_px", 42.0)))
                if (phase == "in" and etype == "slide_down") or (phase == "out" and etype == "slide_up"):
                    tr_pad_top = max(tr_pad_top, dist)
                elif (phase == "in" and etype == "slide_up") or (phase == "out" and etype == "slide_down"):
                    tr_pad_bot = max(tr_pad_bot, dist)
                elif etype in ("zoom_in", "zoom_out"):
                    sc_ratio = max(0.2, min(2.0, float(eff.get("scale_pct", 85.0)) / 100.0))
                    max_sc = max(1.0, sc_ratio if etype == "zoom_in" else max(1.12, 2.0 - sc_ratio))
                    zoom_pad = font_size * max(0.0, max_sc - 1.0) * 0.6
                    tr_pad_top = max(tr_pad_top, zoom_pad)
                    tr_pad_bot = max(tr_pad_bot, zoom_pad)
                blur_dir = str(eff.get("blur_direction", "horizontal"))
                blur_val = max(6.0, float(eff.get("blur_strength", 0.0))) if etype == "blur_focus" else float(eff.get("blur_strength", 0.0))
                if blur_val > 0.05 and blur_dir != "horizontal":
                    tr_pad_top = max(tr_pad_top, blur_val * 2.0)
                    tr_pad_bot = max(tr_pad_bot, blur_val * 2.0)

        ind = style.get("indicator") or {}
        ind_pad = (
            float(ind.get("size", 22.0))
            + abs(float(ind.get("offset_y", 0.0)))
            + max(0.0, float(ind.get("gap_to_lyrics", 14.0)))
            + float(ind.get("stroke_width", 2.0)) * 2.0
            + float(ind.get("shadow_depth", 2.0))
            + 6.0
        ) if ind.get("enabled", True) else 0.0

        ruby_pad = (ruby_cfg["font_size"] + ruby_cfg["offset_y"] * 0.5 + 2.0) if show_ruby else 0.0
        trans_pad = font_size * 0.72 if show_trans else 0.0
        has_any_trans = show_trans and any(
            str((ln or {}).get("translation_text") or (ln or {}).get("translation") or "").strip()
            for ln in (project.get("lines") or [])
        )
        layout_mode = str(style.get("layout_mode", "dual_alternating"))
        _, dy0 = self._resolve_layout_offset(style, layout_mode, 0)
        _, dy1 = self._resolve_layout_offset(style, layout_mode, 1)
        min_dy = min(dy0, dy1)
        max_dy = max(dy0, dy1) if layout_mode != "single_line" else dy0
        y_lower_base = ref_h - margin_v - trans_pad
        row_gap = font_size + line_spacing + ruby_pad + trans_pad
        y_upper_base = (y_lower_base if layout_mode == "single_line" else y_lower_base - row_gap) + min_dy
        y_lower_eff = y_lower_base + max_dy

        sparkle_extra = max(10.0, font_size * 0.35) if style.get("particle_sparkles", False) else max(8.0, font_size * 0.22)
        effect_pad_top = max(font_size * 0.45, glow_r + stroke_w + inner_w + lift_px + sparkle_extra)
        pad_top = max(effect_pad_top, ind_pad) + tr_pad_top
        pad_bot = glow_r + stroke_w + inner_w + shadow_d + max(8.0, font_size * 0.25) + tr_pad_bot
        top_ref = y_upper_base - font_size * 1.15 - ruby_pad - pad_top
        bot_ref = y_lower_eff + font_size * 0.35 + (trans_pad if has_any_trans else 0.0) + pad_bot

        band_y = max(0, min(height - 1, int(math.floor(offset_y + top_ref * scale))))
        band_y1 = max(band_y + 1, min(height, int(math.ceil(offset_y + bot_ref * scale))))
        return band_y, band_y1 - band_y

    def render_to_painter(
        self,
        painter: QPainter,
        project: dict,
        time_ms: int,
        target_w: int,
        target_h: int,
        draw_guides: bool = False,
        recording_target: Optional[Tuple[int, int, Optional[int]]] = None,
        line_style_overrides: Optional[Dict[str, dict]] = None,
    ) -> None:
        style = normalize_style_preset(project.get("style_preset") or {})
        ref_w = max(1, int(style.get("video_width", 1920)))
        ref_h = max(1, int(style.get("video_height", 1080)))
        scale_x = target_w / ref_w
        scale_y = target_h / ref_h
        scale = min(scale_x, scale_y)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        # Map virtual PlayRes coordinates cleanly to actual target canvas
        offset_x = (target_w - ref_w * scale) * 0.5
        offset_y = (target_h - ref_h * scale) * 0.5
        painter.translate(offset_x, offset_y)
        painter.scale(scale, scale)

        if draw_guides and style.get("safe_title_guide", False):
            mh = float(style.get("safe_margin_h", 96))
            mv = float(style.get("safe_margin_v", 72))
            pen = QPen(QColor(56, 189, 248, 130), 2.0, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(mh, mv, max(40.0, ref_w - 2.0 * mh), max(40.0, ref_h - 2.0 * mv)))

        active_lines = self.compute_active_lines(project, time_ms)
        rec_line_idx: Optional[int] = None
        rec_tok_idx: Optional[int] = None
        rec_holding = False
        if recording_target is not None:
            rec_line_idx, rec_tok_idx, rec_hold_ms = recording_target
            rec_holding = rec_hold_ms is not None
            lines = project.get("lines") or []
            if 0 <= rec_line_idx < len(lines):
                active_ids = {st.line_idx for st in active_lines}
                if rec_line_idx not in active_ids:
                    layout_mode = style.get("layout_mode", "dual_alternating")
                    num_slots = 1 if layout_mode == "single_line" else 2
                    pinned = [
                        _LineLayoutState(
                            line_idx=rec_line_idx,
                            line=lines[rec_line_idx],
                            display_start=time_ms,
                            display_end=time_ms + 5000,
                            opacity=1.0,
                            slot=rec_line_idx % num_slots,
                            countdown_dots_remaining=0,
                        )
                    ]
                    if num_slots > 1 and rec_line_idx + 1 < len(lines):
                        pinned.append(
                            _LineLayoutState(
                                line_idx=rec_line_idx + 1,
                                line=lines[rec_line_idx + 1],
                                display_start=time_ms,
                                display_end=time_ms + 5000,
                                opacity=0.82,
                                slot=(rec_line_idx + 1) % num_slots,
                                countdown_dots_remaining=0,
                            )
                        )
                    active_lines = pinned

        for state in active_lines:
            tok_target = rec_tok_idx if (rec_line_idx is not None and state.line_idx == rec_line_idx) else None
            lid = str(state.line.get("line_id") or "")
            eff_style = style
            if line_style_overrides and lid and lid in line_style_overrides:
                eff_style = normalize_style_preset({**style, **line_style_overrides[lid]})
            self._render_single_line(
                painter,
                eff_style,
                state,
                time_ms,
                ref_w,
                ref_h,
                recording_tok_idx=tok_target,
                is_holding_target=rec_holding,
            )

        painter.restore()

    def render_rgba_image(
        self,
        project: dict,
        time_ms: int,
        width: int,
        height: int,
        line_style_overrides: Optional[Dict[str, dict]] = None,
    ) -> QImage:
        img = QImage(width, height, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        self.render_to_painter(
            painter,
            project,
            time_ms,
            width,
            height,
            draw_guides=False,
            line_style_overrides=line_style_overrides,
        )
        painter.end()
        return img

    def render_sparse_rgba_frame(
        self,
        project: dict,
        time_ms: int,
        width: int,
        height: int,
        zero_frame_bytes: bytes,
        band_geom: Optional[Tuple[int, int]] = None,
    ) -> bytes:
        """
        Renders only the horizontal dirty subtitle band into a tightly cropped QImage and
        splices it into a full-frame RGBA byte buffer via Rust `splice_rgba_band`.
        Returns `zero_frame_bytes` immediately in O(1) for empty frames.
        """
        if not self.compute_active_lines(project, time_ms):
            return zero_frame_bytes

        band_y, band_h = band_geom or self.compute_subtitle_band(project, width, height)
        band_img = QImage(width, band_h, QImage.Format.Format_RGBA8888)
        band_img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(band_img)
        painter.translate(0.0, -float(band_y))
        self.render_to_painter(painter, project, time_ms, width, height, draw_guides=False)
        painter.end()

        band_bytes = bytes(band_img.constBits()[: band_img.sizeInBytes()])
        if karaoke_pybridge is not None and hasattr(karaoke_pybridge, "splice_rgba_band"):
            return karaoke_pybridge.splice_rgba_band(width, height, band_y, band_bytes)

        buf = bytearray(width * height * 4)
        start = band_y * width * 4
        buf[start : start + len(band_bytes)] = band_bytes
        return bytes(buf)

    def _render_single_line(
        self,
        painter: QPainter,
        style: dict,
        state: _LineLayoutState,
        time_ms: int,
        ref_w: int,
        ref_h: int,
        recording_tok_idx: Optional[int] = None,
        is_holding_target: bool = False,
    ) -> None:
        line = state.line
        tokens = line.get("tokens") or []
        if not tokens:
            return

        painter.save()

        font_family = _resolve_cross_platform_font_family(style.get("font_family") or default_karaoke_font_name())
        font_size = int(style.get("font_size", 64))
        base_letter_spacing = float(style.get("letter_spacing", 2.0))
        line_spacing = float(style.get("line_spacing", 18.0))
        margin_h = float(style.get("safe_margin_h", 96))
        margin_v = float(style.get("safe_margin_v", 72))
        ruby_cfg = self._resolve_ruby_cfg(style, font_family, font_size)
        show_ruby = bool(ruby_cfg["enabled"])
        show_trans = bool(style.get("show_translation", True))
        layout_mode = style.get("layout_mode", "dual_alternating")
        wipe_style = style.get("wipe_style", "feathered_wipe")
        glyph_scale = max(1.0, float(style.get("active_glyph_scale", 1.08)))
        glyph_lift = max(0.0, float(style.get("active_glyph_lift_px", 4.0)))

        # Compute base anchor geometry (used by indicator even before line fades in)
        base_font = QFont(font_family)
        base_font.setPixelSize(font_size)
        base_font.setBold(True)
        base_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, base_letter_spacing)
        base_fm = QFontMetricsF(base_font)
        base_widths = [token_advance(base_font, tok["text"], ruby_cfg) for tok in tokens]
        base_total_w = sum(base_widths)
        base_ascent = base_fm.ascent()

        ruby_pad = (ruby_cfg["font_size"] + ruby_cfg["offset_y"] * 0.5 + 2.0) if show_ruby else 0.0
        trans_pad = font_size * 0.72 if show_trans else 0.0
        y_lower_base = ref_h - margin_v - trans_pad
        row_gap = font_size + line_spacing + ruby_pad + trans_pad
        y_upper_base = y_lower_base - row_gap

        pos_dx, pos_dy = self._resolve_layout_offset(style, layout_mode, state.slot)
        if layout_mode == "single_line":
            baseline_y = y_lower_base + pos_dy
            base_start_x = (ref_w - base_total_w) * 0.5 + pos_dx
        elif layout_mode == "vertical_stack":
            baseline_y = (y_upper_base if state.slot == 0 else y_lower_base) + pos_dy
            base_start_x = (ref_w - base_total_w) * 0.5 + pos_dx
        else:
            if state.slot == 0:
                baseline_y = y_upper_base + pos_dy
                base_start_x = margin_h + pos_dx
            else:
                baseline_y = y_lower_base + pos_dy
                base_start_x = ref_w - margin_h - base_total_w + pos_dx

        # 1. Intro Countdown Indicator (rendered independently of lyric fade/pre-roll)
        if state.indicator_active:
            self._render_intro_indicator(
                painter,
                style,
                state,
                base_start_x,
                base_total_w,
                baseline_y,
                base_ascent,
                ruby_pad,
                show_ruby,
                font_family,
                ref_w,
                margin_h,
            )

        if not state.line_visible:
            painter.restore()
            return

        trans_cfg = style.get("transition") or {}
        xf_info = _compute_transition_transform(
            trans_cfg, state.in_progress, state.out_progress, state.transition_applies
        )
        if xf_info["opacity"] <= 0.001:
            painter.restore()
            return

        sp_delta = float(xf_info["letter_spacing_delta"])
        letter_spacing = base_letter_spacing + sp_delta
        if abs(sp_delta) > 0.05:
            font = QFont(font_family)
            font.setPixelSize(font_size)
            font.setBold(True)
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, letter_spacing)
            fm = QFontMetricsF(font)
            dynamic_ruby_cfg = self._resolve_ruby_cfg(style, font.family(), font.pixelSize())
            token_widths = [token_advance(font, tok["text"], dynamic_ruby_cfg) for tok in tokens]
            total_w = sum(token_widths)
            ascent = fm.ascent()
            line_h = fm.height()
            if layout_mode == "single_line" or layout_mode == "vertical_stack":
                start_x = (ref_w - total_w) * 0.5 + pos_dx
            elif state.slot == 0:
                start_x = margin_h + pos_dx
            else:
                start_x = ref_w - margin_h - total_w + pos_dx
        else:
            font = base_font
            fm = base_fm
            token_widths = base_widths
            total_w = base_total_w
            ascent = base_ascent
            line_h = base_fm.height()
            start_x = base_start_x

        glow_r = float(style.get("glow_radius", 8.0))
        stroke_w = max(0.0, float(style.get("stroke_width", 3.5)))
        inner_stroke_w = max(0.0, float(style.get("inner_stroke_width", 0.0)))
        outer_total_w = stroke_w + inner_stroke_w
        shadow_d = float(style.get("shadow_depth", 3.0))

        blur_str = float(xf_info["blur_strength"])
        wipe_rev = xf_info["wipe_reveal"]
        needs_offscreen = (blur_str > 0.25) or (wipe_rev is not None)

        center_x = start_x + total_w * 0.5
        center_y = baseline_y - ascent * 0.45
        ruby_animate = bool(ruby_cfg.get("animate", True))

        painter.save()
        painter.setOpacity(xf_info["opacity"])
        dx, dy, sc = float(xf_info["dx"]), float(xf_info["dy"]), float(xf_info["scale"])
        if abs(dx) > 0.01 or abs(dy) > 0.01 or abs(sc - 1.0) > 0.001:
            painter.translate(center_x + dx, center_y + dy)
            if abs(sc - 1.0) > 0.001:
                painter.scale(sc, sc)
            painter.translate(-center_x, -center_y)

        if not needs_offscreen:
            self._draw_lyric_body(
                painter,
                style,
                state,
                line,
                tokens,
                token_widths,
                total_w,
                font,
                fm,
                ascent,
                line_h,
                start_x,
                baseline_y,
                font_family,
                font_size,
                letter_spacing,
                line_spacing,
                margin_h,
                margin_v,
                show_ruby and ruby_animate,
                show_trans,
                layout_mode,
                wipe_style,
                glyph_scale,
                glyph_lift,
                time_ms,
                ref_w,
                ref_h,
                recording_tok_idx,
                is_holding_target,
            )
            painter.restore()
            if show_ruby and not ruby_animate:
                self._draw_static_line_ruby(
                    painter,
                    style,
                    line,
                    tokens,
                    base_widths,
                    base_start_x,
                    baseline_y,
                    base_ascent,
                    font_family,
                    font_size,
                    wipe_style,
                    glyph_scale,
                    glyph_lift,
                )
            painter.restore()
            return

        # Offscreen composition pass for directional blur and/or wipe reveal transition
        trans_extra_pad = int(math.ceil(blur_str * 2.5 + 24.0))
        pad_x = int(math.ceil(outer_total_w + glow_r + shadow_d + glyph_lift + 40 + trans_extra_pad))
        pad_top = int(math.ceil(outer_total_w + glow_r + shadow_d + glyph_lift + ruby_pad + 36 + trans_extra_pad))
        pad_bot = int(math.ceil(outer_total_w + glow_r + shadow_d + trans_pad + 40 + trans_extra_pad))
        box_x = int(math.floor(start_x - pad_x))
        box_y = int(math.floor(baseline_y - ascent - pad_top))
        box_w = max(8, int(math.ceil(max(total_w + 40.0, 520.0 if (show_trans and line.get("translation_text")) else total_w) + pad_x * 2)))
        box_h = max(8, int(math.ceil(line_h + pad_top + pad_bot)))

        fx_img = QImage(box_w, box_h, QImage.Format.Format_RGBA8888)
        fx_img.fill(Qt.GlobalColor.transparent)
        fxp = QPainter(fx_img)
        fxp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fxp.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        fxp.translate(-box_x, -box_y)
        self._draw_lyric_body(
            fxp,
            style,
            state,
            line,
            tokens,
            token_widths,
            total_w,
            font,
            fm,
            ascent,
            line_h,
            start_x,
            baseline_y,
            font_family,
            font_size,
            letter_spacing,
            line_spacing,
            margin_h,
            margin_v,
            show_ruby and ruby_animate,
            show_trans,
            layout_mode,
            wipe_style,
            glyph_scale,
            glyph_lift,
            time_ms,
            ref_w,
            ref_h,
            recording_tok_idx,
            is_holding_target,
        )
        fxp.end()

        if blur_str > 0.25:
            fx_img = _apply_directional_blur_qimage(fx_img, blur_str, str(xf_info["blur_direction"]))

        if wipe_rev is not None:
            wipe_rev = max(0.0, min(1.0, float(wipe_rev)))
            if wipe_rev < 0.999:
                wp = QPainter(fx_img)
                wp.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
                feather_px = 28.0
                rev_x = (start_x - box_x - 16.0) + (total_w + 32.0) * wipe_rev
                grad = QLinearGradient(rev_x - feather_px, 0, rev_x + feather_px, 0)
                grad.setColorAt(0.0, QColor(255, 255, 255, 255))
                grad.setColorAt(1.0, QColor(255, 255, 255, 0))
                wp.fillRect(QRectF(0, 0, box_w, box_h), grad)
                wp.end()

        painter.drawImage(box_x, box_y, fx_img)
        painter.restore()
        if show_ruby and not ruby_animate:
            self._draw_static_line_ruby(
                painter,
                style,
                line,
                tokens,
                base_widths,
                base_start_x,
                baseline_y,
                base_ascent,
                font_family,
                font_size,
                wipe_style,
                glyph_scale,
                glyph_lift,
            )
        painter.restore()

    def _render_intro_indicator(
        self,
        painter: QPainter,
        style: dict,
        state: _LineLayoutState,
        start_x: float,
        total_w: float,
        baseline_y: float,
        ascent: float,
        ruby_pad: float,
        show_ruby: bool,
        font_family: str,
        ref_w: int,
        margin_h: float,
    ) -> None:
        ind = style.get("indicator") or {}
        ind_type = str(ind.get("indicator_type", "dots"))
        mode = str(ind.get("countdown_mode", "vanish"))
        align = str(ind.get("align", "left"))
        direction = str(ind.get("direction", "rtl"))
        is_rtl = direction == "rtl"
        off_x = float(ind.get("offset_x", 0.0))
        off_y = float(ind.get("offset_y", 0.0))
        gap_y = float(ind.get("gap_to_lyrics", 14.0))
        size = max(6.0, float(ind.get("size", 22.0)))
        bar_w = max(4.0, float(ind.get("bar_width", 14.0)))
        count = max(1, min(12, int(ind.get("count", 4))))
        item_sp = max(0.0, float(ind.get("item_spacing", 10.0)))
        ratio = max(0.25, min(5.0, float(ind.get("front_back_ratio", 1.0))))
        fill_col = _parse_color(ind.get("fill_color", "#FACC15"))
        stroke_col = _parse_color(ind.get("stroke_color", "#0F172A"))
        ov_fill = _parse_color(ind.get("overlay_fill_color", "#2563EB"))
        ov_stroke = _parse_color(ind.get("overlay_stroke_color", "#FFFFFF"))
        stroke_w = max(0.0, float(ind.get("stroke_width", 2.0)))
        use_shadow = bool(ind.get("shadow", True))
        ind_shadow_d = max(0.0, float(ind.get("shadow_depth", 2.0)))
        blink_on = bool(ind.get("blink_enabled", False))
        blink_cnt = max(1, min(12, int(ind.get("blink_count", 3))))
        blink_ratio = max(0.05, min(1.0, float(ind.get("blink_duration_ratio", 100.0)) / 100.0))

        # Blink modulation factor (pulsing inside configured blink_duration_ratio window)
        blink_alpha = 1.0
        if blink_on:
            win_p = state.indicator_progress
            if win_p <= blink_ratio:
                phase = win_p / blink_ratio
                blink_alpha = 0.32 + 0.68 * (0.5 + 0.5 * math.cos(2.0 * math.pi * blink_cnt * phase))

        bottom_y = baseline_y - ascent - (ruby_pad if show_ruby else 6.0) - gap_y + off_y

        def _taper_scale(idx: int) -> float:
            if count <= 1 or abs(ratio - 1.0) < 0.01:
                return 1.0
            frac = idx / float(count - 1)
            # front (idx=0) has weight `ratio`, back (idx=count-1) has weight `1.0`, normalized to max=1.0
            raw = ratio * (1.0 - frac) + 1.0 * frac
            return raw / max(ratio, 1.0)

        painter.save()

        if ind_type == "numeric":
            num_val = max(1, count - state.indicator_step_index)
            anchor_x = (
                start_x + total_w * 0.5
                if align == "center"
                else (start_x + total_w if align == "right" else start_x)
            ) + off_x
            pulse = 1.0 + 0.14 * max(0.0, 1.0 - state.indicator_step_frac * 2.2)
            num_px = max(16.0, size * 1.15)
            nf = QFont(font_family)
            nf.setPixelSize(int(round(num_px)))
            nf.setBold(True)
            path = QPainterPath()
            nfm = QFontMetricsF(nf)
            txt = str(num_val)
            tw = nfm.horizontalAdvance(txt)
            tx = anchor_x - tw * 0.5 if align == "center" else (anchor_x - tw if align == "right" else anchor_x)
            path.addText(tx, bottom_y, nf, txt)
            cx = tx + tw * 0.5
            cy = bottom_y - nfm.ascent() * 0.4
            painter.translate(cx, cy)
            painter.scale(pulse, pulse)
            painter.translate(-cx, -cy)
            if blink_on:
                painter.setOpacity(blink_alpha)
            if use_shadow and ind_shadow_d > 0.05:
                painter.save()
                painter.translate(ind_shadow_d, ind_shadow_d)
                painter.fillPath(path, QColor(0, 0, 0, 165))
                painter.restore()
            if stroke_w > 0:
                stroker = QPainterPathStroker()
                stroker.setWidth(stroke_w * 2.0)
                stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.fillPath(stroker.createStroke(path), stroke_col)
            painter.fillPath(path, ov_fill if mode == "overlay_sweep" else fill_col)
            painter.restore()
            return

        if ind_type == "progress_bar":
            total_bar_w = max(80.0, bar_w * max(3, count) if bar_w < 60.0 else bar_w)
            bar_h = max(8.0, min(48.0, size))
            start_bx = (
                start_x + (total_w - total_bar_w) * 0.5
                if align == "center"
                else (start_x + total_w - total_bar_w if align == "right" else start_x)
            ) + off_x
            rect = QRectF(start_bx, bottom_y - bar_h, total_bar_w, bar_h)
            if use_shadow and ind_shadow_d > 0.05:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(0, 0, 0, 130))
                painter.drawRoundedRect(rect.translated(ind_shadow_d, ind_shadow_d), bar_h * 0.5, bar_h * 0.5)
            painter.setPen(QPen(stroke_col, stroke_w) if stroke_w > 0 else Qt.PenStyle.NoPen)
            painter.setBrush(fill_col)
            painter.drawRoundedRect(rect, bar_h * 0.5, bar_h * 0.5)

            rem_w = max(0.0, total_bar_w * (1.0 - state.indicator_progress))
            if rem_w > 1.0:
                fill_x = start_bx + (total_bar_w - rem_w) if is_rtl else start_bx
                fill_rect = QRectF(fill_x, bottom_y - bar_h, rem_w, bar_h)
                painter.save()
                if blink_on and state.indicator_progress > 0.65:
                    painter.setOpacity(blink_alpha)
                painter.setPen(QPen(ov_stroke, max(0.0, stroke_w * 0.8)) if stroke_w > 0 else Qt.PenStyle.NoPen)
                painter.setBrush(ov_fill)
                painter.drawRoundedRect(fill_rect, bar_h * 0.5, bar_h * 0.5)
                painter.restore()
            painter.restore()
            return

        # Itemized indicators: volume_bars, dots, stars, notes
        if ind_type == "volume_bars":
            item_w = bar_w
        else:
            item_w = size
        group_w = count * item_w + max(0, count - 1) * item_sp
        group_x = (
            start_x + (total_w - group_w) * 0.5
            if align == "center"
            else (start_x + total_w - group_w if align == "right" else start_x)
        ) + off_x

        for i in range(count):
            step_slot = (count - 1 - i) if is_rtl else i
            # Which item disappears/activates on step_index
            is_vanished = (mode == "vanish") and (step_slot < state.indicator_step_index)
            if is_vanished:
                continue
            is_swept = (mode == "overlay_sweep") and (step_slot <= state.indicator_step_index)
            is_current_step = step_slot == state.indicator_step_index

            f_col = ov_fill if is_swept else fill_col
            s_col = ov_stroke if is_swept else stroke_col

            sc_taper = _taper_scale(step_slot)
            ix = group_x + i * (item_w + item_sp)

            painter.save()
            if blink_on and (is_current_step or mode == "overlay_sweep"):
                painter.setOpacity(blink_alpha)

            if ind_type == "volume_bars":
                bh = max(6.0, size * sc_taper)
                by = bottom_y - bh
                rad_bar = min(item_w, bh) * 0.22
                brect = QRectF(ix, by, item_w, bh)
                if use_shadow and ind_shadow_d > 0.05:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(0, 0, 0, 140))
                    painter.drawRoundedRect(brect.translated(ind_shadow_d, ind_shadow_d), rad_bar, rad_bar)
                painter.setPen(QPen(s_col, stroke_w) if stroke_w > 0 else Qt.PenStyle.NoPen)
                painter.setBrush(f_col)
                painter.drawRoundedRect(brect, rad_bar, rad_bar)
            elif ind_type == "stars":
                r_outer = max(4.0, (size * 0.5) * sc_taper)
                r_inner = r_outer * 0.44
                cx = ix + item_w * 0.5
                cy = bottom_y - size * 0.5
                pts = []
                for v in range(10):
                    ang = -math.pi * 0.5 + v * (math.pi / 5.0)
                    rr = r_outer if v % 2 == 0 else r_inner
                    pts.append(QPointF(cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
                poly = QPolygonF(pts)
                if use_shadow and ind_shadow_d > 0.05:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(0, 0, 0, 145))
                    painter.drawPolygon(poly.translated(ind_shadow_d, ind_shadow_d))
                painter.setPen(QPen(s_col, stroke_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin) if stroke_w > 0 else Qt.PenStyle.NoPen)
                painter.setBrush(f_col)
                painter.drawPolygon(poly)
            elif ind_type == "notes":
                glyph_px = max(14.0, size * 1.1 * sc_taper)
                nf = QFont(font_family)
                nf.setPixelSize(int(round(glyph_px)))
                nf.setBold(True)
                npath = QPainterPath()
                nfm = QFontMetricsF(nf)
                nw = nfm.horizontalAdvance("♪")
                nx = ix + (item_w - nw) * 0.5
                npath.addText(nx, bottom_y, nf, "♪")
                if use_shadow and ind_shadow_d > 0.05:
                    painter.save()
                    painter.translate(ind_shadow_d, ind_shadow_d)
                    painter.fillPath(npath, QColor(0, 0, 0, 145))
                    painter.restore()
                if stroke_w > 0:
                    stroker = QPainterPathStroker()
                    stroker.setWidth(stroke_w * 1.6)
                    stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    painter.fillPath(stroker.createStroke(npath), s_col)
                painter.fillPath(npath, f_col)
            else:
                # Classic dots
                dot_d = max(5.0, size * sc_taper)
                cx = ix + item_w * 0.5
                cy = bottom_y - size * 0.5
                drect = QRectF(cx - dot_d * 0.5, cy - dot_d * 0.5, dot_d, dot_d)
                if use_shadow and ind_shadow_d > 0.05:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(0, 0, 0, 140))
                    painter.drawEllipse(drect.translated(ind_shadow_d, ind_shadow_d))
                painter.setPen(QPen(s_col, stroke_w) if stroke_w > 0 else Qt.PenStyle.NoPen)
                painter.setBrush(f_col)
                painter.drawEllipse(drect)

            painter.restore()

        painter.restore()

    def _draw_static_line_ruby(
        self,
        painter: QPainter,
        style: dict,
        line: dict,
        tokens: List[dict],
        base_widths: List[float],
        base_start_x: float,
        baseline_y: float,
        base_ascent: float,
        font_family: str,
        font_size: int,
        wipe_style: str,
        glyph_scale: float,
        glyph_lift: float,
    ) -> None:
        token_x_spans: List[Tuple[float, float]] = []
        span_x = base_start_x
        for tw in base_widths:
            token_x_spans.append((span_x, span_x + tw))
            span_x += tw
        role = line.get("role", "default")
        sung_hex = {
            "male": style.get("male_sung_color", "#38BDF8"),
            "female": style.get("female_sung_color", "#F472B6"),
            "chorus": style.get("chorus_sung_color", "#FACC15"),
        }.get(role, style.get("sung_color", "#38BDF8"))
        self._draw_ruby_track(
            painter,
            style,
            tokens,
            token_x_spans,
            [0.0] * len(tokens),
            baseline_y,
            base_ascent,
            font_family,
            font_size,
            wipe_style,
            glyph_scale,
            glyph_lift,
            _parse_color(sung_hex),
            _parse_color(style.get("unsung_color", "#FFFFFF")),
            _parse_color(style.get("stroke_color", "#0F172A")),
            _parse_color(style.get("shadow_color", "#000000AA")),
            animate_ruby=False,
        )

    def _draw_ruby_track(
        self,
        painter: QPainter,
        style: dict,
        tokens: List[dict],
        token_x_spans: List[Tuple[float, float]],
        token_progresses: List[float],
        baseline_y: float,
        ascent: float,
        font_family: str,
        font_size: int,
        wipe_style: str,
        glyph_scale: float,
        glyph_lift: float,
        sung_top: QColor,
        unsung_col: QColor,
        stroke_col: QColor,
        shadow_col: QColor,
        *,
        animate_ruby: bool = True,
        main_font: Optional[QFont] = None,
    ) -> None:
        PhoneticRenderingMixin._draw_ruby_track(
            self, painter, style, tokens, token_x_spans, token_progresses, baseline_y, ascent,
            font_family, font_size, wipe_style, glyph_scale, glyph_lift, sung_top, unsung_col,
            stroke_col, shadow_col, animate_ruby=animate_ruby, main_font=main_font,
        )

    def _draw_lyric_body(
        self,
        painter: QPainter,
        style: dict,
        state: _LineLayoutState,
        line: dict,
        tokens: List[dict],
        token_widths: List[float],
        total_w: float,
        font: QFont,
        fm: QFontMetricsF,
        ascent: float,
        line_h: float,
        start_x: float,
        baseline_y: float,
        font_family: str,
        font_size: int,
        letter_spacing: float,
        line_spacing: float,
        margin_h: float,
        margin_v: float,
        show_ruby: bool,
        show_trans: bool,
        layout_mode: str,
        wipe_style: str,
        glyph_scale: float,
        glyph_lift: float,
        time_ms: int,
        ref_w: int,
        ref_h: int,
        recording_tok_idx: Optional[int],
        is_holding_target: bool,
    ) -> None:
        # Calculate exact karaoke wipe position in pixels relative to start_x
        eff_time_ms = time_ms - int((style.get("timing") or {}).get("offset_ms", -250))
        wipe_rel_x = 0.0
        token_progresses = [_token_progress(tok, eff_time_ms) for tok in tokens]
        for tw, p in zip(token_widths, token_progresses):
            wipe_rel_x += tw * p

        # 2. Glow + Drop Shadow + Dual-Stroke (Outer + Inner) + Unsung Base + 3. Sung Wipe
        glow_r = float(style.get("glow_radius", 8.0))
        stroke_w = max(0.0, float(style.get("stroke_width", 3.5)))
        inner_stroke_w = max(0.0, float(style.get("inner_stroke_width", 0.0)))
        outer_total_w = stroke_w + inner_stroke_w
        shadow_d = float(style.get("shadow_depth", 3.0))
        role = line.get("role", "default")
        sung_hex = {
            "male": style.get("male_sung_color", "#38BDF8"),
            "female": style.get("female_sung_color", "#F472B6"),
            "chorus": style.get("chorus_sung_color", "#FACC15"),
        }.get(role, style.get("sung_color", "#38BDF8"))
        sung_top = _parse_color(sung_hex)
        grad_end_raw = str(style.get("sung_gradient_end") or "").strip()
        if not grad_end_raw:
            sung_bot = sung_top
        elif role in ("male", "female", "chorus"):
            # Duet role lines use a harmonious deeper tint of their own voice color
            sung_bot = sung_top.darker(132)
        else:
            sung_bot = _parse_color(grad_end_raw)
        unsung_col = _parse_color(style.get("unsung_color", "#FFFFFF"))
        stroke_col = _parse_color(style.get("stroke_color", "#0F172A"))
        inner_stroke_col = _parse_color(style.get("inner_stroke_color", "#FFFFFF"))
        sung_stroke_raw = str(style.get("sung_stroke_color") or "").strip()
        sung_stroke_col = _parse_color(sung_stroke_raw) if sung_stroke_raw else None
        shadow_col = _parse_color(style.get("shadow_color", "#000000AA"))

        token_x_spans: List[Tuple[float, float]] = []
        span_x = start_x
        for tw in token_widths:
            token_x_spans.append((span_x, span_x + tw))
            span_x += tw

        feather = 0.5 if wipe_style == "hard_clip" else max(2.0, float(style.get("feather_width_px", 18)))

        if wipe_style != "bounce_pop":
            layer_key = (
                ref_w,
                ref_h,
                state.slot,
                int(round(start_x)),
                int(round(baseline_y)),
                role,
                tuple(str(t.get("text", "")) for t in tokens),
                font_family,
                font_size,
                letter_spacing,
                line_spacing,
                margin_h,
                margin_v,
                show_ruby,
                str(style.get("ruby") or {}),
                show_trans,
                layout_mode,
                wipe_style,
                sung_top.rgba(),
                sung_bot.rgba(),
                unsung_col.rgba(),
                stroke_col.rgba(),
                inner_stroke_col.rgba(),
                sung_stroke_col.rgba() if sung_stroke_col is not None else 0,
                shadow_col.rgba(),
                glow_r,
                stroke_w,
                inner_stroke_w,
                shadow_d,
            )
            cached = self._line_layer_cache.get(layer_key)
            if cached is not None:
                self._line_layer_cache.move_to_end(layer_key)
            if cached is None:
                extra_rim = 3 if (sung_stroke_col is not None and outer_total_w > 0) else 0
                pad = int(math.ceil(outer_total_w + glow_r + shadow_d + glyph_lift + 20 + extra_rim))
                box_x = int(start_x - pad)
                box_y = int(baseline_y - ascent - pad)
                box_w = max(4, int(total_w + pad * 2))
                box_h = max(4, int(line_h + pad * 2))

                mask_img = QImage(box_w, box_h, QImage.Format.Format_RGBA8888)
                mask_img.fill(Qt.GlobalColor.transparent)
                mp = QPainter(mask_img)
                mp.setFont(font)
                mp.setPen(Qt.GlobalColor.white)
                cur_x = start_x
                body_ruby_cfg = self._resolve_ruby_cfg(style, font.family(), font.pixelSize())
                for tok, tw in zip(tokens, token_widths):
                    if body_ruby_cfg["enabled"] and body_ruby_cfg["scheme"] == "bopomofo" and body_ruby_cfg["bopomofo_layout"] == "vertical_right":
                        mp.fillPath(main_text_path(font, tok["text"], cur_x-box_x, baseline_y-box_y, body_ruby_cfg), Qt.GlobalColor.white)
                    else:
                        mp.drawText(QPointF(cur_x - box_x, baseline_y - box_y), tok["text"])
                    cur_x += tw
                mp.end()

                def _tint_stamp(src: QImage, col: QColor) -> QImage:
                    out = QImage(box_w, box_h, QImage.Format.Format_RGBA8888)
                    out.fill(Qt.GlobalColor.transparent)
                    tp = QPainter(out)
                    tp.drawImage(0, 0, src)
                    tp.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
                    tp.fillRect(0, 0, box_w, box_h, col)
                    tp.end()
                    return out

                def _draw_ring(dst_p: QPainter, stamp: QImage, radius: float, steps: int) -> None:
                    for k in range(steps):
                        ang = (2.0 * math.pi * k) / steps
                        dst_p.drawImage(
                            QPointF(math.cos(ang) * radius, math.sin(ang) * radius),
                            stamp,
                        )

                fg_layer = QImage(box_w, box_h, QImage.Format.Format_RGBA8888)
                fg_layer.fill(Qt.GlobalColor.transparent)
                fgp = QPainter(fg_layer)
                if outer_total_w > 0:
                    stroke_stamp = _tint_stamp(mask_img, stroke_col)
                    if outer_total_w > 2.5:
                        _draw_ring(fgp, stroke_stamp, outer_total_w * 0.55, 8)
                    _draw_ring(fgp, stroke_stamp, outer_total_w, 12)
                if inner_stroke_w > 0:
                    inner_stamp = _tint_stamp(mask_img, inner_stroke_col)
                    _draw_ring(fgp, inner_stamp, inner_stroke_w, 8)
                unsung_stamp = _tint_stamp(mask_img, unsung_col)
                fgp.drawImage(0, 0, unsung_stamp)
                fgp.end()

                shadow_stamp = _tint_stamp(mask_img, shadow_col) if shadow_d > 0 else None

                base_no_glow = QImage(box_w, box_h, QImage.Format.Format_RGBA8888)
                base_no_glow.fill(Qt.GlobalColor.transparent)
                bnp = QPainter(base_no_glow)
                if shadow_stamp is not None:
                    bnp.drawImage(QPointF(shadow_d, shadow_d), shadow_stamp)
                bnp.drawImage(0, 0, fg_layer)
                bnp.end()

                if glow_r > 0:
                    glow_col = QColor(sung_top)
                    glow_col.setAlpha(28)
                    glow_stamp = _tint_stamp(mask_img, glow_col)
                    base_with_glow = QImage(box_w, box_h, QImage.Format.Format_RGBA8888)
                    base_with_glow.fill(Qt.GlobalColor.transparent)
                    bgp = QPainter(base_with_glow)
                    if shadow_stamp is not None:
                        bgp.drawImage(QPointF(shadow_d, shadow_d), shadow_stamp)
                    _draw_ring(bgp, glow_stamp, outer_total_w + glow_r * 0.45, 8)
                    bgp.drawImage(0, 0, fg_layer)
                    bgp.end()
                else:
                    base_with_glow = base_no_glow

                sung_full = QImage(box_w, box_h, QImage.Format.Format_RGBA8888)
                sung_full.fill(Qt.GlobalColor.transparent)
                sp = QPainter(sung_full)
                if sung_stroke_col is not None and outer_total_w > 0 and wipe_style != "outline_sweep":
                    # Dual-state KTV wipe: thin outer dark contour + bright sung outline + crisp sung fill
                    rim_stamp = _tint_stamp(mask_img, stroke_col)
                    _draw_ring(sp, rim_stamp, outer_total_w + 1.3, 16)
                    sung_stroke_stamp = _tint_stamp(mask_img, sung_stroke_col)
                    if outer_total_w > 2.5:
                        _draw_ring(sp, sung_stroke_stamp, outer_total_w * 0.55, 8)
                    _draw_ring(sp, sung_stroke_stamp, outer_total_w, 16)

                    sung_fill = QImage(box_w, box_h, QImage.Format.Format_RGBA8888)
                    sung_fill.fill(Qt.GlobalColor.transparent)
                    sfp = QPainter(sung_fill)
                    sfp.drawImage(0, 0, mask_img)
                    sfp.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
                    v_grad = QLinearGradient(
                        0, baseline_y - ascent - box_y, 0, baseline_y + fm.descent() - box_y
                    )
                    v_grad.setColorAt(0.0, sung_top)
                    v_grad.setColorAt(1.0, sung_bot)
                    sfp.fillRect(QRectF(0, 0, box_w, box_h), v_grad)
                    sfp.end()

                    sp.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
                    sp.drawImage(0, 0, sung_fill)
                else:
                    if wipe_style == "outline_sweep":
                        _draw_ring(sp, mask_img, max(2.0, outer_total_w * 0.65), 8)
                    else:
                        sp.drawImage(0, 0, mask_img)
                    sp.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
                    v_grad = QLinearGradient(
                        0, baseline_y - ascent - box_y, 0, baseline_y + fm.descent() - box_y
                    )
                    v_grad.setColorAt(0.0, sung_top)
                    v_grad.setColorAt(1.0, sung_bot)
                    sp.fillRect(QRectF(0, 0, box_w, box_h), v_grad)
                    if wipe_style == "outline_sweep":
                        sp.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
                        sp.drawImage(0, 0, _tint_stamp(mask_img, QColor(sung_top.red(), sung_top.green(), sung_top.blue(), 155)))
                sp.end()

                entry_bytes = int(base_no_glow.sizeInBytes()) + int(sung_full.sizeInBytes())
                if base_with_glow is not base_no_glow:
                    entry_bytes += int(base_with_glow.sizeInBytes())
                cached = {
                    "box_x": box_x,
                    "box_y": box_y,
                    "box_w": box_w,
                    "box_h": box_h,
                    "base_no_glow": base_no_glow,
                    "base_with_glow": base_with_glow,
                    "sung_full": sung_full,
                    "bytes": entry_bytes,
                }
                self._line_layer_cache[layer_key] = cached
                self._line_layer_cache_bytes += entry_bytes
                while len(self._line_layer_cache) > 1 and (
                    len(self._line_layer_cache) > self._MAX_LAYER_CACHE_ENTRIES
                    or self._line_layer_cache_bytes > self._MAX_LAYER_CACHE_BYTES
                ):
                    _, evicted = self._line_layer_cache.popitem(last=False)
                    self._line_layer_cache_bytes = max(
                        0, self._line_layer_cache_bytes - int(evicted.get("bytes", 0))
                    )

            box_x = cached["box_x"]
            box_y = cached["box_y"]
            box_w = cached["box_w"]
            box_h = cached["box_h"]
            base_img = cached["base_with_glow"] if (glow_r > 0 and wipe_rel_x > 1.0) else cached["base_no_glow"]
            painter.drawImage(box_x, box_y, base_img)

            if wipe_rel_x > 0.5:
                wipe_abs_x = start_x + wipe_rel_x
                if wipe_abs_x - feather * 0.5 >= box_x + box_w:
                    painter.drawImage(box_x, box_y, cached["sung_full"])
                else:
                    wipe_work = self._get_wipe_work(box_w, box_h)
                    wp = QPainter(wipe_work)
                    wp.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
                    wp.fillRect(QRectF(0, 0, box_w, box_h), Qt.GlobalColor.transparent)
                    wp.drawImage(0, 0, cached["sung_full"])
                    wp.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
                    wipe_local_x = wipe_abs_x - box_x
                    mask_grad = QLinearGradient(
                        wipe_local_x - feather * 0.5, 0, wipe_local_x + feather * 0.5, 0
                    )
                    mask_grad.setColorAt(0.0, QColor(255, 255, 255, 255))
                    mask_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
                    wp.fillRect(QRectF(0, 0, box_w, box_h), mask_grad)
                    wp.end()
                    painter.drawImage(QPointF(box_x, box_y), wipe_work, QRectF(0, 0, box_w, box_h))
        else:
            # Dynamic bounce_pop path (glyph scale/lift varies per active syllable)
            text_path = QPainterPath()
            cur_x = start_x
            for tok, tw, p in zip(tokens, token_widths, token_progresses):
                if 0.0 < p < 1.0:
                    b = math.sin(math.pi * p)
                    sc = 1.0 + b * (glyph_scale - 1.0)
                    lift = b * glyph_lift
                    sub = main_text_path(font, tok["text"], 0.0, 0.0, self._resolve_ruby_cfg(style, font.family(), font.pixelSize()))
                    cx, cy = tw * 0.5, -ascent * 0.4
                    xf = QTransform()
                    xf.translate(cur_x + cx, baseline_y - lift + cy)
                    xf.scale(sc, sc)
                    xf.translate(-cx, -cy)
                    text_path.addPath(xf.map(sub))
                else:
                    text_path.addPath(main_text_path(font, tok["text"], cur_x, baseline_y, self._resolve_ruby_cfg(style, font.family(), font.pixelSize())))
                cur_x += tw

            if shadow_d > 0:
                painter.save()
                painter.translate(shadow_d, shadow_d)
                painter.fillPath(text_path, shadow_col)
                painter.restore()

            if glow_r > 0 and wipe_rel_x > 1.0:
                glow_col = QColor(sung_top)
                glow_col.setAlpha(75)
                stroker = QPainterPathStroker()
                stroker.setWidth(outer_total_w * 2.0 + glow_r)
                stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.fillPath(stroker.createStroke(text_path), glow_col)

            if outer_total_w > 0:
                stroker = QPainterPathStroker()
                stroker.setWidth(outer_total_w * 2.0)
                stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.fillPath(stroker.createStroke(text_path), stroke_col)

            if inner_stroke_w > 0:
                stroker = QPainterPathStroker()
                stroker.setWidth(inner_stroke_w * 2.0)
                stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.fillPath(stroker.createStroke(text_path), inner_stroke_col)

            painter.fillPath(text_path, unsung_col)

            if wipe_rel_x > 0.5:
                pad = int(math.ceil(outer_total_w + glow_r + shadow_d + glyph_lift + 16))
                box_x = int(start_x - pad)
                box_y = int(baseline_y - ascent - pad)
                box_w = max(4, int(total_w + pad * 2))
                box_h = max(4, int(line_h + pad * 2))

                wipe_img = QImage(box_w, box_h, QImage.Format.Format_RGBA8888)
                wipe_img.fill(Qt.GlobalColor.transparent)
                wp = QPainter(wipe_img)
                wp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                wp.translate(-box_x, -box_y)

                if sung_stroke_col is not None and outer_total_w > 0:
                    rim_stroker = QPainterPathStroker()
                    rim_stroker.setWidth((outer_total_w + 1.3) * 2.0)
                    rim_stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    wp.fillPath(rim_stroker.createStroke(text_path), stroke_col)

                    sung_stroker = QPainterPathStroker()
                    sung_stroker.setWidth(outer_total_w * 2.0)
                    sung_stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    wp.fillPath(sung_stroker.createStroke(text_path), sung_stroke_col)

                v_grad = QLinearGradient(0, baseline_y - ascent, 0, baseline_y + fm.descent())
                v_grad.setColorAt(0.0, sung_top)
                v_grad.setColorAt(1.0, sung_bot)
                wp.fillPath(text_path, v_grad)

                wp.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
                wipe_abs_x = start_x + wipe_rel_x
                mask_grad = QLinearGradient(
                    wipe_abs_x - feather * 0.5, 0, wipe_abs_x + feather * 0.5, 0
                )
                mask_grad.setColorAt(0.0, QColor(255, 255, 255, 255))
                mask_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
                wp.fillRect(QRectF(box_x, box_y, box_w, box_h), mask_grad)
                wp.end()
                painter.drawImage(box_x, box_y, wipe_img)

        # Leading-Edge Glow Spot + Deterministic Star & Sparkle Particles
        if wipe_rel_x > 0.5:
            if style.get("leading_glow", True) and wipe_rel_x < total_w - 2.0:
                spot_x = start_x + wipe_rel_x
                spot_y = baseline_y - ascent * 0.45
                rad = max(16.0, font_size * 0.42)
                rg = QRadialGradient(spot_x, spot_y, rad)
                rg.setColorAt(0.0, QColor(255, 255, 255, 200))
                rg.setColorAt(0.4, QColor(sung_top.red(), sung_top.green(), sung_top.blue(), 120))
                rg.setColorAt(1.0, QColor(sung_top.red(), sung_top.green(), sung_top.blue(), 0))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(rg)
                painter.drawEllipse(QRectF(spot_x - rad, spot_y - rad, rad * 2, rad * 2))

                if style.get("particle_sparkles", True):
                    self._draw_star_and_sparkles(painter, spot_x, spot_y, rad, time_ms, sung_top)

        # 4. Ruby Phonetics (Jyutping / Pinyin) above tokens
        if show_ruby:
            self._draw_ruby_track(
                painter,
                style,
                tokens,
                token_x_spans,
                token_progresses,
                baseline_y,
                ascent,
                font_family,
                font_size,
                wipe_style,
                glyph_scale,
                glyph_lift,
                sung_top,
                unsung_col,
                stroke_col,
                shadow_col,
                animate_ruby=bool(self._resolve_ruby_cfg(style, font_family, font_size).get("animate", True)),
                main_font=font,
            )

        # 5. Bilingual Translation Sub-track below line
        trans = line.get("translation_text")
        if show_trans and trans and trans.strip():
            trans_size = max(18, int(round(font_size * 0.48)))
            t_font = QFont(font_family)
            t_font.setPixelSize(trans_size)
            t_font.setBold(False)
            painter.setFont(t_font)
            t_rect = QRectF(start_x - 20, baseline_y + 10.0, max(total_w + 40, 480.0), trans_size + 14)
            painter.setPen(stroke_col)
            painter.drawText(t_rect.translated(1.5, 1.5), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, trans.strip())
            painter.setPen(unsung_col)
            painter.drawText(t_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, trans.strip())

        # 6. Live Recording Cursor Highlight beneath active target token
        if recording_tok_idx is not None and 0 <= recording_tok_idx < len(token_x_spans):
            tx0, tx1 = token_x_spans[recording_tok_idx]
            cursor_col = QColor("#F59E0B") if is_holding_target else QColor("#38BDF8")
            fill_col = QColor(245, 158, 11, 55) if is_holding_target else QColor(56, 189, 248, 38)
            box = QRectF(tx0 - 4.0, baseline_y - ascent - 4.0, max(12.0, (tx1 - tx0) + 8.0), line_h + 6.0)
            painter.setPen(QPen(cursor_col, 2.5))
            painter.setBrush(fill_col)
            painter.drawRoundedRect(box, 6.0, 6.0)
            # Crisp pointer triangle below target glyph
            cx = (tx0 + tx1) * 0.5
            cy_top = baseline_y + 8.0
            tri = QPolygonF(
                [
                    QPointF(cx, cy_top),
                    QPointF(cx - 7.0, cy_top + 9.0),
                    QPointF(cx + 7.0, cy_top + 9.0),
                ]
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(cursor_col)
            painter.drawPolygon(tri)

    @staticmethod
    def _draw_star_and_sparkles(
        painter: QPainter,
        spot_x: float,
        spot_y: float,
        rad: float,
        time_ms: int,
        tint: QColor,
    ) -> None:
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)

        # Crisp 4-point star flare at leading wipe edge
        arm = rad * 0.72
        core = max(2.2, arm * 0.16)
        star = QPolygonF(
            [
                QPointF(spot_x, spot_y - arm),
                QPointF(spot_x + core, spot_y - core),
                QPointF(spot_x + arm, spot_y),
                QPointF(spot_x + core, spot_y + core),
                QPointF(spot_x, spot_y + arm),
                QPointF(spot_x - core, spot_y + core),
                QPointF(spot_x - arm, spot_y),
                QPointF(spot_x - core, spot_y - core),
            ]
        )
        painter.setBrush(QColor(255, 255, 255, 225))
        painter.drawPolygon(star)

        # 6 deterministic micro-sparkles orbiting the wipe frontier
        for i in range(6):
            angle = i * (2.0 * math.pi / 6.0) + time_ms * 0.006
            orbit = rad * (0.42 + 0.45 * (0.5 + 0.5 * math.sin(time_ms * 0.013 + i * 1.4)))
            px = spot_x + math.cos(angle) * orbit
            py = spot_y + math.sin(angle) * orbit * 0.75
            sp_r = 2.0 + 1.5 * (0.5 + 0.5 * math.cos(time_ms * 0.02 + i))
            col = QColor(255, 255, 255, 210) if i % 2 == 0 else QColor(tint.red(), tint.green(), tint.blue(), 190)
            painter.setBrush(col)
            painter.drawEllipse(QRectF(px - sp_r, py - sp_r, sp_r * 2.0, sp_r * 2.0))

        painter.restore()


class KaraokePreviewWidget(QWidget):
    """Interactive real-time karaoke canvas previewing transparency, fonts, colors, and sync."""

    empty_state_action_requested = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(210)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.project: Optional[dict] = None
        self.preview_all_visible_tracks: bool = False
        self.playhead_ms: int = 0
        self.show_checkerboard: bool = True
        self.ui_lang: str = "zh"
        self.has_media: bool = False
        self.has_raw_lyrics: bool = False
        self.recording_target: Optional[Tuple[int, int, Optional[int]]] = None
        self.line_style_overrides: Dict[str, dict] = {}
        self._cta_rects: List[Tuple[str, QRectF]] = []
        self._stage2_dismissed = False
        self._onboarding_media_key = None
        self._onboarding_rect = None
        self._onboarding_tips = {}
        self.renderer = KaraokeFrameRenderer()
        self._is_playing: bool = False
        self._bg_cached_path: Optional[str] = None
        self._bg_cached_raw_path: Optional[str] = None
        self._bg_cached_image: Optional[QImage] = None
        self._bg_path_meta: Optional[Tuple[str, bool, bool]] = None
        self._video_frame_cache: Dict[str, QImage] = {}
        self._bg_scaled_key: Optional[tuple] = None
        self._bg_scaled_pixmap: Optional[QPixmap] = None
        self._pending_video_frame = None
        self._live_video_frame_seq: int = 0
        self._live_video_image_seq: int = -1
        self._live_video_image: Optional[QImage] = None
        self._live_video_pixmap: Optional[QPixmap] = None
        self._live_video_pm_key: Optional[tuple] = None
        self._video_enabled: bool = True
        self._zoom_mode: str | float = "fit"
        self._tap_countdown_state: Optional[Tuple[int, str, int]] = None
        self._brand_logo_pm = load_app_logo_pixmap(56)
        self._video_sink = None
        if HAS_VIDEO_SINK and QVideoSink is not None:
            try:
                self._video_sink = QVideoSink(self)
                self._video_sink.videoFrameChanged.connect(self._on_video_frame)
            except Exception:
                self._video_sink = None
        self._checker_brush = self._build_checker_brush()

    @property
    def video_sink(self):
        return self._video_sink

    def clear_live_video_frame(self) -> None:
        had_frame = (
            self._live_video_image is not None
            or self._pending_video_frame is not None
            or self._live_video_pixmap is not None
        )
        self._pending_video_frame = None
        self._live_video_image = None
        self._live_video_pixmap = None
        self._live_video_pm_key = None
        self._bg_path_meta = None
        self._live_video_frame_seq += 1
        if had_frame:
            self.update()

    def set_playing(self, playing: bool) -> None:
        playing_b = bool(playing)
        if self._is_playing == playing_b:
            return
        self._is_playing = playing_b
        if not playing_b:
            # Refresh current paused frame cleanly with SmoothTransformation
            self._live_video_pm_key = None
            self.update()

    def set_video_enabled(self, enabled: bool) -> None:
        val = bool(enabled)
        if self._video_enabled == val:
            return
        self._video_enabled = val
        self.update()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._ensure_live_video_image()
        self._pending_video_frame = None
        super().hideEvent(event)

    def _decode_video_frame_image(self, frame) -> Optional[QImage]:
        if frame is None or not frame.isValid():
            return None
        try:
            img = frame.toImage()
        except Exception:
            return None
        if img is None or img.isNull():
            return None
        if img.width() > 1920 or img.height() > 1080:
            tx = (
                Qt.TransformationMode.FastTransformation
                if self._is_playing
                else Qt.TransformationMode.SmoothTransformation
            )
            img = img.scaled(1920, 1080, Qt.AspectRatioMode.KeepAspectRatio, tx)
        return img

    def _on_video_frame(self, frame) -> None:
        if frame is None or not frame.isValid():
            return
        top_win = self.window()
        if top_win is not None and top_win.isMinimized():
            self._pending_video_frame = None
            return
        self._pending_video_frame = frame
        self._live_video_frame_seq += 1
        if self._video_enabled:
            self.update()

    @staticmethod
    def _build_checker_brush() -> QBrush:
        tile = 16
        pix = QPixmap(tile * 2, tile * 2)
        c1 = QColor("#1B1B1B")
        c2 = QColor("#141414")
        pix.fill(c2)
        cp = QPainter(pix)
        cp.fillRect(0, 0, tile, tile, c1)
        cp.fillRect(tile, tile, tile, tile, c1)
        cp.end()
        return QBrush(pix)

    def set_ui_lang(self, lang: str) -> None:
        self.ui_lang = normalize_language(lang)
        self.update()

    def set_onboarding_state(self, has_media: bool, has_raw_lyrics: bool, *, media_key=None) -> None:
        if not has_media or (has_media and not self.has_media) or media_key != self._onboarding_media_key:
            self._stage2_dismissed = False
        self._onboarding_media_key = media_key
        self.has_media = bool(has_media)
        self.has_raw_lyrics = bool(has_raw_lyrics)
        self._cta_rects.clear()
        self._onboarding_tips.clear()
        self.update()

    def set_recording_target(self, target: Optional[Tuple[int, int, Optional[int]]]) -> None:
        if target != self.recording_target:
            self.recording_target = target
            self.update()

    def set_line_style_overrides(self, overrides: Optional[Dict[str, dict]]) -> None:
        self.line_style_overrides = {str(k): dict(v) for k, v in (overrides or {}).items()}
        self.update()

    def set_tap_countdown(
        self, seconds_left: Optional[int], token_text: str = "", line_num: int = 1
    ) -> None:
        if seconds_left is not None and int(seconds_left) > 0:
            self._tap_countdown_state = (int(seconds_left), str(token_text), int(line_num))
        else:
            self._tap_countdown_state = None
        self.update()

    def _ensure_live_video_image(self) -> Optional[QImage]:
        if (
            self._pending_video_frame is not None
            and self._live_video_image_seq != self._live_video_frame_seq
        ):
            frame = self._pending_video_frame
            self._pending_video_frame = None
            img = self._decode_video_frame_image(frame)
            if img is not None:
                self._live_video_image = img
            self._live_video_image_seq = self._live_video_frame_seq
        return self._live_video_image

    def _get_stage_background_image(self) -> Optional[QImage]:
        bg_path = (self.project or {}).get("background_media_path")
        if not bg_path:
            self._bg_cached_path = None
            self._bg_cached_raw_path = None
            self._bg_cached_image = None
            self._bg_scaled_key = None
            self._bg_scaled_pixmap = None
            self._bg_path_meta = None
            self._pending_video_frame = None
            self._live_video_image = None
            self._live_video_pixmap = None
            self._live_video_pm_key = None
            return None

        if self._bg_path_meta is not None and self._bg_path_meta[0] == bg_path:
            _, exists_flag, is_vid = self._bg_path_meta
            if not exists_flag:
                p = Path(bg_path)
                exists_flag = p.exists()
                self._bg_path_meta = (bg_path, exists_flag, is_vid)
        else:
            p = Path(bg_path)
            exists_flag = p.exists()
            is_vid = exists_flag and (is_video_file(p) or (not is_image_file(p) and p.is_file()))
            self._bg_path_meta = (bg_path, exists_flag, is_vid)

        if not exists_flag:
            self._bg_cached_path = None
            self._bg_cached_raw_path = None
            self._bg_cached_image = None
            self._bg_scaled_key = None
            self._bg_scaled_pixmap = None
            self._pending_video_frame = None
            self._live_video_image = None
            self._live_video_pixmap = None
            self._live_video_pm_key = None
            return None

        if is_vid:
            live_img = self._ensure_live_video_image()
            if live_img is not None and not live_img.isNull():
                return live_img

        # Use a fixed poster timestamp so playback/scrubbing NEVER spawns synchronous ffmpeg subprocesses inside paintEvent
        p = Path(bg_path)
        bucket_ms = 300
        try:
            cache_key = f"{p.resolve()}:{p.stat().st_mtime_ns}:{bucket_ms}"
        except OSError:
            cache_key = f"{p}:{bucket_ms}"

        if cache_key == self._bg_cached_path and self._bg_cached_image is not None:
            self._bg_cached_raw_path = bg_path
            return self._bg_cached_image
        if cache_key in self._video_frame_cache:
            self._bg_cached_path = cache_key
            self._bg_cached_raw_path = bg_path
            self._bg_cached_image = self._video_frame_cache[cache_key]
            self._bg_scaled_key = None
            self._bg_scaled_pixmap = None
            return self._bg_cached_image

        img: Optional[QImage] = None
        if is_image_file(p):
            loaded = QImage(str(p))
            if not loaded.isNull():
                img = loaded
        elif is_vid:
            frame_png = extract_video_preview_frame(p, time_ms=bucket_ms)
            if frame_png is not None and frame_png.exists():
                loaded = QImage(str(frame_png))
                if not loaded.isNull():
                    img = loaded

        if img is not None:
            if img.width() > 1920 or img.height() > 1080:
                img = img.scaled(
                    1920,
                    1080,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            if len(self._video_frame_cache) >= 3:
                oldest = next(iter(self._video_frame_cache))
                self._video_frame_cache.pop(oldest, None)
            self._video_frame_cache[cache_key] = img
        self._bg_cached_path = cache_key
        self._bg_cached_raw_path = bg_path
        self._bg_cached_image = img
        self._bg_scaled_key = None
        self._bg_scaled_pixmap = None
        return img

    def set_project(self, project: Optional[dict]) -> None:
        self.project = project
        self._cta_rects.clear()
        self._onboarding_tips.clear()
        self._onboarding_rect = None
        if project is None:
            self.renderer.clear_cache()
        self._bg_path_meta = None
        self._bg_scaled_key = None
        self._bg_scaled_pixmap = None
        self.update()

    def set_preview_all_visible_tracks(self, enabled: bool) -> None:
        self.preview_all_visible_tracks = bool(enabled)
        self.update()

    def set_playhead_ms(self, ms: int) -> None:
        new_ms = max(0, int(ms))
        if new_ms == self.playhead_ms:
            return
        self.playhead_ms = new_ms
        self.update()

    def set_checkerboard(self, enabled: bool) -> None:
        self.show_checkerboard = enabled
        self.update()

    def set_zoom_mode(self, mode: object) -> None:
        self._zoom_mode = "fit" if mode in (None, "fit") else float(mode)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        self._cta_rects = []
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        # NLE L0 canvas letterbox surround
        painter.fillRect(0, 0, w, h, QColor(StudioColors.MAIN_BG))

        style = (self.project or {}).get("style_preset") or {}
        ref_w = max(1, int(style.get("video_width", 1920)))
        ref_h = max(1, int(style.get("video_height", 1080)))
        pad = 10.0
        avail_w = max(40.0, w - 2.0 * pad)
        avail_h = max(40.0, h - 2.0 * pad)
        fit_scale = min(avail_w / ref_w, avail_h / ref_h)
        has_lines = bool(self.project and self.project.get("lines"))
        if isinstance(self._zoom_mode, (int, float)) and has_lines:
            scale = max(0.1, float(self._zoom_mode))
        else:
            scale = fit_scale
        stage_w = ref_w * scale
        stage_h = ref_h * scale
        stage_x = (w - stage_w) * 0.5
        stage_y = (h - stage_h) * 0.5
        stage_rect = QRectF(stage_x, stage_y, stage_w, stage_h)

        painter.save()
        painter.setClipRect(stage_rect.intersected(QRectF(0.0, 0.0, float(w), float(h))))
        if self.show_checkerboard:
            painter.setBrushOrigin(stage_x, stage_y)
            painter.fillRect(stage_rect, self._checker_brush)
        else:
            painter.fillRect(stage_rect, QColor(StudioColors.MAIN_BG))

        bg_img = self._get_stage_background_image() if self._video_enabled else None
        if bg_img is not None and not bg_img.isNull() and bg_img.width() > 0 and bg_img.height() > 0:
            img_w = float(bg_img.width())
            img_h = float(bg_img.height())
            fill_scale = max(stage_w / img_w, stage_h / img_h)
            draw_w = img_w * fill_scale
            draw_h = img_h * fill_scale
            draw_x = stage_rect.x() + (stage_w - draw_w) * 0.5
            draw_y = stage_rect.y() + (stage_h - draw_h) * 0.5
            dpr = max(1.0, float(self.devicePixelRatioF()))
            phys_w = max(1, int(round(draw_w * dpr)))
            phys_h = max(1, int(round(draw_h * dpr)))
            use_smooth = not self._is_playing
            tx_mode = (
                Qt.TransformationMode.SmoothTransformation
                if use_smooth
                else Qt.TransformationMode.FastTransformation
            )
            if bg_img is self._live_video_image:
                pm_key = (self._live_video_image_seq, phys_w, phys_h, use_smooth)
                if self._live_video_pixmap is None or self._live_video_pm_key != pm_key:
                    scaled_img = bg_img.scaled(phys_w, phys_h, Qt.AspectRatioMode.IgnoreAspectRatio, tx_mode)
                    pm = QPixmap.fromImage(scaled_img)
                    pm.setDevicePixelRatio(dpr)
                    self._live_video_pixmap = pm
                    self._live_video_pm_key = pm_key
                draw_pm = self._live_video_pixmap
            else:
                bg_key = (self._bg_cached_path, phys_w, phys_h, True)
                if self._bg_scaled_pixmap is None or self._bg_scaled_key != bg_key:
                    scaled_img = bg_img.scaled(
                        phys_w, phys_h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
                    )
                    pm = QPixmap.fromImage(scaled_img)
                    pm.setDevicePixelRatio(dpr)
                    self._bg_scaled_pixmap = pm
                    self._bg_scaled_key = bg_key
                draw_pm = self._bg_scaled_pixmap
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            painter.drawPixmap(QRectF(draw_x, draw_y, draw_w, draw_h), draw_pm, QRectF(draw_pm.rect()))

        # Exclusive preview is independent of which track the Lyrics Editor is editing.
        # The legacy preview_all_visible_tracks flag never enables overlapping overlays.
        if self.project:
            preview_project = subtitle_preview_project(self.project)
            if preview_project.get("lines") or style.get("safe_title_guide", False):
                painter.save()
                painter.translate(stage_x, stage_y)
                self.renderer.render_to_painter(
                    painter,
                    preview_project,
                    self.playhead_ms,
                    max(1, int(round(stage_w))),
                    max(1, int(round(stage_h))),
                    draw_guides=True,
                    recording_target=(
                        self.recording_target
                        if self.project.get("activeSoloSubtitleTrackId", "S1")
                        == self.project.get("active_subtitle_track_id", "S1") else None
                    ),
                    line_style_overrides=preview_project.get("line_style_overrides") or {},
                )
                painter.restore()

        paint_onboarding(self, painter, stage_rect, bg_img)
        painter.restore()

        if self._tap_countdown_state is not None:
            secs, tok_txt, line_num = self._tap_countdown_state
            painter.save()
            painter.setClipRect(stage_rect)
            painter.fillRect(stage_rect, QColor(10, 12, 16, 152))

            badge_d = max(62.0, min(140.0, min(stage_w, stage_h) * 0.34))
            cx, cy = stage_rect.center().x(), stage_rect.center().y() - 10.0
            badge_rect = QRectF(cx - badge_d * 0.5, cy - badge_d * 0.5, badge_d, badge_d)
            painter.setBrush(QColor(22, 22, 26, 225))
            painter.setPen(QPen(QColor(StudioColors.ACCENT_PRIMARY), 4.0))
            painter.drawEllipse(badge_rect)

            ui_font = default_ui_font_name()
            f_num = QFont(ui_font, max(26, int(round(badge_d * 0.48))), QFont.Weight.Bold)
            painter.setFont(f_num)
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, str(secs))

            f_title = QFont(ui_font, 13, QFont.Weight.DemiBold)
            painter.setFont(f_title)
            title_rect = QRectF(
                stage_rect.left() + 16.0,
                badge_rect.top() - 32.0,
                stage_w - 32.0,
                26.0,
            )
            painter.setPen(QColor("#F3F4F6"))
            painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, tr(self.ui_lang, "tap_cd_title"))

            f_sub = QFont(ui_font, 11, QFont.Weight.Medium)
            painter.setFont(f_sub)
            sub_txt = tr(self.ui_lang, "tap_cd_sub", line=line_num, text=tok_txt or "—")
            sub_rect = QRectF(
                stage_rect.left() + 16.0,
                badge_rect.bottom() + 12.0,
                stage_w - 32.0,
                24.0,
            )
            painter.setPen(QColor("#D4D4D8"))
            painter.drawText(sub_rect, Qt.AlignmentFlag.AlignCenter, sub_txt)
            painter.restore()

        # Subtle stage border only — resolution & style telemetry live outside the video frame
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#2B2B2B"), 1.0))
        if self.has_media or has_lines:
            painter.drawRect(stage_rect)
        painter.end()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        hovered = next((action for action, rect in self._cta_rects if rect.contains(pos)), None)
        if hovered is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip(self._onboarding_tips.get(hovered, ''))
        else:
            self.unsetCursor()
            self.setToolTip('')
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        for action_id, rect in self._cta_rects:
            if rect.contains(pos):
                if action_id == 'dismiss_onboarding':
                    self._stage2_dismissed = True
                    self._cta_rects.clear()
                    self._onboarding_tips.clear()
                    self.setToolTip('')
                    self.update()
                else:
                    self.empty_state_action_requested.emit(action_id)
                return
        super().mousePressEvent(event)


class VideoRenderPipeline:
    """
    High-speed FFmpeg video exporter using dirty-rect band rasterization, sparse frame-signature
    caching, and hardware encoding (VideoToolbox / NVENC).
    """

    def __init__(self) -> None:
        self.renderer = KaraokeFrameRenderer()
        self.hw = detect_hardware()
        self.last_export_stats: dict = {}

    def _export_png_sequence(
        self,
        project: dict,
        out_dir: Path,
        out_w: int,
        out_h: int,
        out_fps: float,
        total_frames: int,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
        line_style_overrides: Optional[Dict[str, dict]] = None,
        render_offset_ms: int = 0,
    ) -> str:
        out_dir.mkdir(parents=True, exist_ok=True)
        for f_idx in range(total_frames):
            check_cancel(cancel_cb)
            t_ms = max(0, int(render_offset_ms)) + int(round((f_idx * 1000.0) / out_fps))
            img = self.renderer.render_rgba_image(
                project, t_ms, out_w, out_h, line_style_overrides=line_style_overrides
            )
            if not img.save(str(out_dir / f"frame_{f_idx + 1:06d}.png"), "PNG"):
                raise OSError("Failed to write PNG frame")
            if progress_cb and (f_idx % max(1, out_fps // 4) == 0 or f_idx == total_frames - 1):
                progress_cb(f_idx + 1, total_frames)
        self.last_export_stats = {
            "total_frames": total_frames,
            "mode": "png_sequence",
            "output_dir": str(out_dir),
        }
        return str(out_dir)

    def _build_prores422_ffmpeg_args(
        self,
        mode_dict: dict,
        out_w: int,
        out_h: int,
        out_fps: float,
    ) -> List[str]:
        size = f"{out_w}x{out_h}"
        fps_s = ffmpeg_frame_rate(out_fps)
        bg = mode_dict.get("background_path")
        is_img = bool(mode_dict.get("is_background_image"))
        orig_audio = mode_dict.get("original_audio_path")
        inst_audio = mode_dict.get("instrumental_audio_path")
        out_path = str(mode_dict["output_path"])

        args = ["-y", "-hide_banner", "-loglevel", "error"]
        if bg and is_img:
            args.extend(["-loop", "1", "-r", fps_s, "-i", str(bg)])
        elif bg:
            args.extend(["-stream_loop", "-1", "-i", str(bg)])
        else:
            args.extend(["-f", "lavfi", "-i", f"color=c=#0B1120:s={size}:r={fps_s}"])

        args.extend(["-f", "rawvideo", "-pix_fmt", "rgba", "-s", size, "-r", fps_s, "-i", "pipe:0"])
        audio_streams = mode_dict.get("audio_streams") or []
        inst_offset = int(mode_dict.get("instrumental_offset_ms") or 0)
        eff_streams: List[dict] = []
        if audio_streams:
            for st in audio_streams:
                p_str = str(st.get("path") or "").strip()
                if p_str and Path(p_str).exists():
                    eff_streams.append(dict(st))
        else:
            if orig_audio and Path(orig_audio).exists():
                eff_streams.append({"path": str(orig_audio), "title": "Original", "offset_ms": 0, "volume": 1.0, "invert_phase": False})
            if inst_audio and Path(inst_audio).exists():
                eff_streams.append({"path": str(inst_audio), "title": "Instrumental", "offset_ms": inst_offset, "volume": 1.0, "invert_phase": False})

        fc_parts = [
            f"[0:v]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},setsar=1,format=rgba[bg];"
            f"[bg][1:v]overlay=0:0:shortest=1,format=yuv422p10le[vout]"
        ]
        audio_maps: List[str] = []
        audio_meta: List[str] = []
        for idx, st in enumerate(eff_streams):
            in_idx = 2 + idx
            args.extend(["-i", str(st["path"])])
            off_ms = int(st.get("offset_ms") or 0)
            inv = bool(st.get("invert_phase", False))
            vol = float(st.get("volume", 1.0))
            if off_ms != 0 or inv or abs(vol - 1.0) > 0.005:
                chain = ["aformat=channel_layouts=stereo"]
                if off_ms > 0:
                    chain.append(f"adelay={off_ms}|{off_ms}")
                elif off_ms < 0:
                    chain.append(f"atrim=start={(-off_ms) / 1000.0:.6f},asetpts=PTS-STARTPTS")
                if inv:
                    chain.append("aeval=-val(0)|-val(1)")
                if abs(vol - 1.0) > 0.005:
                    chain.append(f"volume={max(0.0, min(4.0, vol)):.4f}")
                lbl = f"[aout{idx}]"
                fc_parts.append(f"[{in_idx}:a]{','.join(chain)}{lbl}")
                audio_maps.extend(["-map", lbl])
            else:
                audio_maps.extend(["-map", f"{in_idx}:a"])
            title = str(st.get("title") or f"Track {idx + 1}").strip() or f"Track {idx + 1}"
            audio_meta.extend([f"-metadata:s:a:{idx}", f"title={title}"])

        fc = ";".join(fc_parts)
        args.extend(["-filter_complex", fc, "-map", "[vout]"])
        args.extend(audio_maps)
        args.extend(audio_meta)
        args.extend(["-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le"])
        if audio_maps:
            args.extend(["-c:a", "pcm_s16le", "-shortest"])
        args.extend(["-movflags", "+faststart", out_path])
        return args

    def export_video(
        self, project: dict, mode_dict: dict, width=None, height=None, fps=None,
        duration_ms_override=None, progress_cb=None, cancel_cb=None, line_style_overrides=None,
        clip_start_ms=None, clip_end_ms=None,
    ) -> str:
        """Publish only complete output, preserving existing files on failure/cancellation."""
        check_cancel(cancel_cb)
        self.last_export_stats = {}
        project = copy.deepcopy(project)
        mode = copy.deepcopy(mode_dict)
        overrides = copy.deepcopy(line_style_overrides if line_style_overrides is not None
                                  else project.get("line_style_overrides") or {})
        is_png = mode.get("mode") == "png_sequence"
        final = Path(mode.get("output_dir") or mode["output_path"]) if is_png else Path(mode["output_path"])
        final.parent.mkdir(parents=True, exist_ok=True)
        existed_empty = is_png and final.is_dir()
        if is_png and final.exists() and (not final.is_dir() or any(final.iterdir())):
            raise FileExistsError("PNG sequence requires an empty output directory")
        staging = (Path(tempfile.mkdtemp(prefix=f".{final.name}.partial-", dir=final.parent)) if is_png
                   else final.with_name(f".{final.stem}.partial-{uuid.uuid4().hex}{final.suffix or '.mp4'}"))
        mode["output_path"] = str(staging)
        if is_png:
            mode["output_dir"] = str(staging)
        range_temp_dir: Optional[Path] = None
        try:
            if clip_start_ms is not None and clip_end_ms is not None and int(clip_end_ms) > int(clip_start_ms) + 50:
                range_temp_dir = Path(tempfile.mkdtemp(prefix="lyricpulse_export_range_"))
            self._export_video_unpublished(
                project, mode, width, height, fps, duration_ms_override,
                progress_cb, cancel_cb, overrides,
                clip_start_ms=clip_start_ms,
                clip_end_ms=clip_end_ms,
                range_temp_dir=range_temp_dir,
            )
            check_cancel(cancel_cb)
            if clip_start_ms is not None and clip_end_ms is not None and int(clip_end_ms) > int(clip_start_ms) + 50:
                self.last_export_stats["clip_start_ms"] = int(clip_start_ms)
                self.last_export_stats["clip_end_ms"] = int(clip_end_ms)
            if is_png and final.exists():
                final.rmdir()  # Refuses to remove a directory populated by another process.
            os.replace(staging, final)
            if is_png:
                self.last_export_stats["output_dir"] = str(final)
            return str(final)
        finally:
            self.renderer.clear_cache()
            if range_temp_dir is not None and range_temp_dir.exists():
                shutil.rmtree(range_temp_dir, ignore_errors=True)
            if is_png:
                if staging.exists():
                    shutil.rmtree(staging)
                if existed_empty and not final.exists():
                    final.mkdir()
            else:
                staging.unlink(missing_ok=True)

    @staticmethod
    def _slice_wav_for_export_range(
        src_wav: str,
        out_wav: Path,
        range_start_ms: int,
        range_dur_ms: int,
        offset_ms: int = 0,
        offset_samples_44100: Optional[int] = None,
    ) -> str:
        """Slices `[range_start_ms, range_start_ms + range_dur_ms]` in timeline coords into a 0-based WAV."""
        import soundfile as sf

        data, sr = sf.read(str(src_wav), always_2d=True, dtype="float32")
        sr_int = max(1, int(sr))
        ch = max(1, int(data.shape[1]) if data.ndim > 1 else 1)
        out_samples = max(1, int(round((max(100, range_dur_ms) / 1000.0) * sr_int)))
        start_timeline_samp = int(round((range_start_ms / 1000.0) * sr_int))
        if offset_samples_44100 is not None and int(offset_samples_44100) != 0:
            track_off_samp = int(round((int(offset_samples_44100) / 44100.0) * sr_int))
        else:
            track_off_samp = int(round((int(offset_ms) / 1000.0) * sr_int))

        src_start = start_timeline_samp - track_off_samp
        src_end = src_start + out_samples
        out_buf = np.zeros((out_samples, ch), dtype=np.float32)

        copy_s = max(0, src_start)
        copy_e = min(len(data), src_end)
        if copy_e > copy_s:
            dst_s = copy_s - src_start
            out_buf[dst_s : dst_s + (copy_e - copy_s), :] = data[copy_s:copy_e, :]

        sf.write(str(out_wav), out_buf, sr_int, subtype="PCM_16")
        return str(out_wav)

    def _export_video_unpublished(
        self,
        project: dict,
        mode_dict: dict,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[float] = None,
        duration_ms_override: Optional[int] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
        line_style_overrides: Optional[Dict[str, dict]] = None,
        clip_start_ms: Optional[int] = None,
        clip_end_ms: Optional[int] = None,
        range_temp_dir: Optional[Path] = None,
    ) -> str:
        style = project.get("style_preset") or {}
        out_w = int(width or style.get("video_width", 1920))
        out_h = int(height or style.get("video_height", 1080))
        out_fps = render_frame_rate(fps or style.get("fps", 60))

        lines = project.get("lines") or []
        last_line_end = max((int(l.get("end_ms", 0)) for l in lines), default=0)
        has_clip_range = (
            clip_start_ms is not None
            and clip_end_ms is not None
            and int(clip_end_ms) > int(clip_start_ms) + 50
        )
        render_offset_ms = max(0, int(clip_start_ms)) if has_clip_range else 0
        if has_clip_range:
            total_ms = max(100, int(clip_end_ms) - render_offset_ms)
        else:
            total_ms = int(
                duration_ms_override
                or max(int(project.get("duration_ms", 0)), last_line_end + 800, 1000)
            )
        total_frames = max(1, int(round((total_ms / 1000.0) * out_fps)))

        if mode_dict.get("mode") == "png_sequence":
            out_dir = Path(mode_dict.get("output_dir") or mode_dict["output_path"])
            return self._export_png_sequence(
                project,
                out_dir,
                out_w,
                out_h,
                out_fps,
                total_frames,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                line_style_overrides=line_style_overrides,
                render_offset_ms=render_offset_ms,
            )

        if not self.hw.ffmpeg_path:
            raise RuntimeError("ffmpeg binary was not found on PATH")

        mode_name = mode_dict.get("mode")
        if mode_name in ("composite_video", "prores_422"):
            mode_dict = dict(mode_dict)
            if not mode_dict.get("original_audio_path") and mode_dict.get("background_path"):
                mode_dict["original_audio_path"] = mode_dict["background_path"]
            orig_audio = mode_dict.get("original_audio_path")
            if orig_audio and Path(orig_audio).exists():
                orig_wav = str(ensure_processable_wav(orig_audio, cancel_cb=cancel_cb))
                if has_clip_range and range_temp_dir is not None:
                    orig_wav = self._slice_wav_for_export_range(
                        orig_wav, range_temp_dir / "orig_range.wav", render_offset_ms, total_ms, 0, None
                    )
                mode_dict["original_audio_path"] = orig_wav
            inst_audio = mode_dict.get("instrumental_audio_path")
            if inst_audio and Path(inst_audio).exists():
                inst_wav = str(ensure_processable_wav(inst_audio, cancel_cb=cancel_cb))
                if has_clip_range and range_temp_dir is not None:
                    inst_off = int(mode_dict.get("instrumental_offset_ms") or 0)
                    inst_wav = self._slice_wav_for_export_range(
                        inst_wav, range_temp_dir / "inst_range.wav", render_offset_ms, total_ms, inst_off, None
                    )
                    mode_dict["instrumental_offset_ms"] = 0
                mode_dict["instrumental_audio_path"] = inst_wav
            if mode_dict.get("audio_streams"):
                norm_streams = []
                for idx_st, st in enumerate(mode_dict["audio_streams"]):
                    st_copy = dict(st)
                    sp = st_copy.get("path")
                    if sp and Path(sp).exists():
                        st_wav = str(ensure_processable_wav(sp, cancel_cb=cancel_cb))
                        if has_clip_range and range_temp_dir is not None:
                            st_wav = self._slice_wav_for_export_range(
                                st_wav,
                                range_temp_dir / f"stream_{idx_st}_range.wav",
                                render_offset_ms,
                                total_ms,
                                int(st_copy.get("offset_ms") or 0),
                                st_copy.get("offset_samples_44100"),
                            )
                            st_copy["offset_ms"] = 0
                            st_copy["offset_samples_44100"] = None
                        st_copy["path"] = st_wav
                        norm_streams.append(st_copy)
                mode_dict["audio_streams"] = norm_streams

        if mode_name == "prores_422":
            ff_args = self._build_prores422_ffmpeg_args(mode_dict, out_w, out_h, out_fps)
        else:
            if karaoke_pybridge is None:
                raise RuntimeError("karaoke_pybridge Rust extension is required for video export")
            ff_args = karaoke_pybridge.build_ffmpeg_export_args(
                self.hw.target_platform,
                json.dumps(mode_dict),
                out_w,
                out_h,
                out_fps,
                self.hw.has_nvenc and mode_dict.get("encoder_priority", "auto") == "auto",
                self.hw.has_videotoolbox and mode_dict.get("encoder_priority", "auto") == "auto",
            )
            if mode_name == "composite_video" and mode_dict.get("encoder_priority") == "qsv":
                # Keep container/audio/maps unchanged; replace only eligible H.264/HEVC
                # video options, never transparent formats or ProRes.
                from app.preferences_runtime import qsv_export_arguments
                ff_args = qsv_export_arguments(ff_args)

        if has_clip_range and render_offset_ms > 0 and mode_name in ("composite_video", "prores_422"):
            bg_p = mode_dict.get("background_path")
            if bg_p and not bool(mode_dict.get("is_background_image")):
                try:
                    bg_idx = ff_args.index(str(bg_p))
                    if bg_idx >= 1 and ff_args[bg_idx - 1] == "-i":
                        # Seek source MV cleanly to render_offset_ms while keeping audio pipe aligned to 0
                        ff_args = (
                            ff_args[: bg_idx - 1]
                            + ["-ss", f"{render_offset_ms / 1000.0:.3f}"]
                            + ff_args[bg_idx - 1 :]
                        )
                except ValueError:
                    pass

        cmd = [self.hw.ffmpeg_path] + ff_args
        # Overrides can move text outside the global band; use the full canvas then.
        band_y, band_h = ((0, out_h) if line_style_overrides
                          else self.renderer.compute_subtitle_band(project, out_w, out_h))
        total_bytes = out_w * out_h * 4
        zero_frame = bytes(total_bytes)
        cur_buf = bytearray(total_bytes)
        cur_mv = memoryview(cur_buf)
        band_img = QImage(out_w, max(1, band_h), QImage.Format.Format_RGBA8888)
        band_start = band_y * out_w * 4
        band_byte_len = min(band_h * out_w * 4, band_img.sizeInBytes())
        stats = {
            "total_frames": total_frames,
            "rendered_dirty_bands": 0,
            "reused_cached_frames": 0,
            "zero_copy_empty_frames": 0,
            "dirty_band_y": band_y,
            "dirty_band_h": band_h,
        }

        last_sig = None
        last_is_empty = True
        with FFmpegPipe(
            cmd, cancel_cb=cancel_cb,
            write_timeout=float(mode_dict.get("write_timeout", 30.0)),
            finish_timeout=float(mode_dict.get("finish_timeout", 120.0)),
        ) as pipe:
            for f_idx in range(total_frames):
                check_cancel(cancel_cb)
                t_ms = render_offset_ms + int(round((f_idx * 1000.0) / out_fps))
                sig = self.renderer.frame_signature(project, t_ms)
                if sig == ("empty",):
                    pipe.write(zero_frame)
                    last_sig = sig
                    last_is_empty = True
                    stats["zero_copy_empty_frames"] += 1
                elif sig == last_sig and not last_is_empty:
                    pipe.write(cur_mv)
                    stats["reused_cached_frames"] += 1
                else:
                    band_img.fill(Qt.GlobalColor.transparent)
                    painter = QPainter(band_img)
                    try:
                        painter.translate(0.0, -float(band_y))
                        self.renderer.render_to_painter(
                            painter, project, t_ms, out_w, out_h,
                            draw_guides=False, line_style_overrides=line_style_overrides,
                        )
                    finally:
                        painter.end()
                    cur_mv[band_start : band_start + band_byte_len] = band_img.constBits()[:band_byte_len]
                    pipe.write(cur_mv)
                    last_sig = sig
                    last_is_empty = False
                    stats["rendered_dirty_bands"] += 1
                if progress_cb and (f_idx % max(1, out_fps // 4) == 0 or f_idx == total_frames - 1):
                    progress_cb(f_idx + 1, total_frames)
            pipe.finish()

        self.last_export_stats = stats
        return mode_dict["output_path"]
