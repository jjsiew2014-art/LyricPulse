from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Dict, Optional
from app.phonetics import DEFAULT_PHONETIC_STYLE, normalize_phonetic_style


DEFAULT_TRANSITION_PHASE = {
    "enabled": True,
    "duration_ms": 350,
    "effect_type": "fade",
    "blur_strength": 0.0,
    "blur_direction": "horizontal",
    "letter_spacing_delta": 0.0,
    "distance_px": 42.0,
    "scale_pct": 85.0,
    "easing": "ease_out_cubic",
}

DEFAULT_TRANSITION_STYLE = {
    "enabled": True,
    "in_effect": {**DEFAULT_TRANSITION_PHASE},
    "out_effect": {**DEFAULT_TRANSITION_PHASE, "effect_type": "same_as_in"},
    "display_scope": "all_lines",
}

DEFAULT_INDICATOR_STYLE = {
    "enabled": True,
    "duration_ms": 4000,
    "beat_sync": True,
    "show_on_new_paragraph": True,
    "paragraph_gap_threshold_ms": 4000,
    "indicator_type": "dots",
    "countdown_mode": "vanish",
    "offset_x": 0.0,
    "offset_y": 0.0,
    "gap_to_lyrics": 14.0,
    "size": 22.0,
    "bar_width": 14.0,
    "count": 4,
    "item_spacing": 10.0,
    "align": "left",
    "direction": "rtl",
    "front_back_ratio": 1.0,
    "fill_color": "#FACC15",
    "stroke_color": "#0F172A",
    "overlay_fill_color": "#2563EB",
    "overlay_stroke_color": "#FFFFFF",
    "stroke_width": 2.0,
    "shadow": True,
    "shadow_depth": 2.0,
    "blink_enabled": False,
    "blink_count": 3,
    "blink_duration_ratio": 100.0,
}

INDICATOR_QUICK_PRESETS: Dict[str, dict] = {
    "volume_bars": {
        **DEFAULT_INDICATOR_STYLE,
        "enabled": True,
        "duration_ms": 4000,
        "beat_sync": False,
        "show_on_new_paragraph": True,
        "paragraph_gap_threshold_ms": 4000,
        "indicator_type": "volume_bars",
        "countdown_mode": "overlay_sweep",
        "offset_x": 0.0,
        "offset_y": 0.0,
        "gap_to_lyrics": 16.0,
        "size": 46.0,
        "bar_width": 16.0,
        "count": 3,
        "item_spacing": 6.0,
        "align": "left",
        "front_back_ratio": 3.0,
        "fill_color": "#FFFFFF",
        "stroke_color": "#1D4ED8",
        "overlay_fill_color": "#2563EB",
        "overlay_stroke_color": "#FFFFFF",
        "stroke_width": 2.0,
        "shadow": True,
        "blink_enabled": True,
        "blink_count": 3,
        "blink_duration_ratio": 100.0,
    },
    "dots": {
        **DEFAULT_INDICATOR_STYLE,
        "enabled": True,
        "duration_ms": 4000,
        "beat_sync": True,
        "indicator_type": "dots",
        "countdown_mode": "vanish",
        "size": 22.0,
        "count": 4,
        "item_spacing": 10.0,
        "align": "left",
        "front_back_ratio": 1.0,
        "fill_color": "#FACC15",
        "stroke_color": "#0F172A",
        "stroke_width": 2.0,
        "shadow": True,
        "blink_enabled": False,
    },
    "numeric": {
        **DEFAULT_INDICATOR_STYLE,
        "enabled": True,
        "duration_ms": 4000,
        "beat_sync": True,
        "indicator_type": "numeric",
        "countdown_mode": "vanish",
        "size": 42.0,
        "count": 4,
        "align": "left",
        "fill_color": "#38BDF8",
        "stroke_color": "#0F172A",
        "stroke_width": 2.5,
        "shadow": True,
        "blink_enabled": True,
        "blink_count": 1,
        "blink_duration_ratio": 80.0,
    },
    "progress_bar": {
        **DEFAULT_INDICATOR_STYLE,
        "enabled": True,
        "duration_ms": 4000,
        "beat_sync": False,
        "indicator_type": "progress_bar",
        "countdown_mode": "overlay_sweep",
        "size": 14.0,
        "bar_width": 160.0,
        "count": 4,
        "align": "left",
        "fill_color": "#FFFFFF55",
        "stroke_color": "#0F172A",
        "overlay_fill_color": "#38BDF8",
        "overlay_stroke_color": "#FFFFFF",
        "stroke_width": 1.5,
        "shadow": True,
        "blink_enabled": False,
    },
}

DEFAULT_RUBY_STYLE = copy.deepcopy(DEFAULT_PHONETIC_STYLE)

DEFAULT_POSITION_CONFIG = {
    "single_offset_x": 0,
    "single_offset_y": 0,
    "dual_upper_offset_x": 0,
    "dual_upper_offset_y": 0,
    "dual_lower_offset_x": 0,
    "dual_lower_offset_y": 0,
    "stack_offset_x": 0,
    "stack_offset_y": 0,
    "stack_upper_offset_x": 0,
    "stack_lower_offset_x": 0,
}

DEFAULT_TIMING_STYLE = {
    "pre_roll_ms": 2000,
    "post_roll_ms": 2000,
    "offset_ms": -250,
}

DEFAULT_STYLE_EXTRAS = {
    "wipe_style": "feathered_wipe",
    "inner_stroke_width": 0.0,
    "inner_stroke_color": "#FFFFFF",
    "sung_stroke_color": "",
    "active_glyph_scale": 1.08,
    "active_glyph_lift_px": 4.0,
    "particle_sparkles": True,
    "safe_title_guide": False,
    "transition": copy.deepcopy(DEFAULT_TRANSITION_STYLE),
    "indicator": copy.deepcopy(DEFAULT_INDICATOR_STYLE),
    "ruby": copy.deepcopy(DEFAULT_RUBY_STYLE),
    "timing": copy.deepcopy(DEFAULT_TIMING_STYLE),
    "position": copy.deepcopy(DEFAULT_POSITION_CONFIG),
}


def normalize_style_preset(style: dict) -> dict:
    """Fills any missing styling keys (including transition, indicator, ruby, timing & position) so older presets stay compatible."""
    raw = style if isinstance(style, dict) else {}
    has_tr = isinstance(raw.get("transition"), dict)
    has_ind = isinstance(raw.get("indicator"), dict)
    has_ruby = isinstance(raw.get("ruby"), dict)
    has_timing = isinstance(raw.get("timing"), dict)
    has_pos = isinstance(raw.get("position"), dict)

    merged = copy.deepcopy(DEFAULT_STYLE_EXTRAS)
    for k, v in raw.items():
        if k not in ("transition", "indicator", "ruby", "timing", "position"):
            merged[k] = copy.deepcopy(v)

    tr_raw = raw.get("transition") if has_tr else {}
    in_raw = tr_raw.get("in_effect") if isinstance(tr_raw.get("in_effect"), dict) else {}
    out_raw = tr_raw.get("out_effect") if isinstance(tr_raw.get("out_effect"), dict) else {}
    tr_norm = copy.deepcopy(DEFAULT_TRANSITION_STYLE)
    tr_norm["enabled"] = bool(tr_raw.get("enabled", tr_norm["enabled"]))
    tr_norm["display_scope"] = str(tr_raw.get("display_scope") or tr_norm["display_scope"])
    tr_norm["in_effect"].update(copy.deepcopy(in_raw))
    tr_norm["out_effect"].update(copy.deepcopy(out_raw))

    if not has_tr:
        if "fade_in_ms" in raw:
            tr_norm["in_effect"]["duration_ms"] = max(0, int(raw["fade_in_ms"]))
        if "fade_out_ms" in raw:
            tr_norm["out_effect"]["duration_ms"] = max(0, int(raw["fade_out_ms"]))

    ind_raw = raw.get("indicator") if has_ind else {}
    ind_norm = copy.deepcopy(DEFAULT_INDICATOR_STYLE)
    ind_norm.update(copy.deepcopy(ind_raw))
    if not has_ind:
        if "show_countdown_dots" in raw:
            ind_norm["enabled"] = bool(raw["show_countdown_dots"])
        if "countdown_gap_threshold_ms" in raw:
            ind_norm["paragraph_gap_threshold_ms"] = max(0, int(raw["countdown_gap_threshold_ms"]))

    ruby_raw = raw.get("ruby") if has_ruby else {}
    ruby_norm = normalize_phonetic_style(ruby_raw)
    if not has_ruby:
        if "show_ruby" in raw:
            ruby_norm["enabled"] = bool(raw["show_ruby"])

    pos_raw = raw.get("position") if has_pos else {}
    pos_norm = copy.deepcopy(DEFAULT_POSITION_CONFIG)
    for pk in DEFAULT_POSITION_CONFIG:
        if pk in pos_raw:
            try:
                pos_norm[pk] = int(pos_raw[pk])
            except Exception:
                pass

    timing_raw = raw.get("timing") if has_timing else {}
    timing_norm = copy.deepcopy(DEFAULT_TIMING_STYLE)
    try:
        if "pre_roll_ms" in timing_raw:
            timing_norm["pre_roll_ms"] = max(0, min(10000, int(timing_raw["pre_roll_ms"])))
        if "post_roll_ms" in timing_raw:
            timing_norm["post_roll_ms"] = max(0, min(10000, int(timing_raw["post_roll_ms"])))
        if "offset_ms" in timing_raw:
            timing_norm["offset_ms"] = max(-5000, min(5000, int(timing_raw["offset_ms"])))
    except Exception:
        pass

    merged["transition"] = tr_norm
    merged["indicator"] = ind_norm
    merged["ruby"] = ruby_norm
    merged["timing"] = timing_norm
    merged["position"] = pos_norm

    # Keep top-level legacy mirror fields strictly synchronized
    merged["fade_in_ms"] = int(tr_norm["in_effect"]["duration_ms"]) if (tr_norm["enabled"] and tr_norm["in_effect"].get("enabled", True) and tr_norm["in_effect"].get("effect_type") != "none") else 0
    merged["fade_out_ms"] = int(tr_norm["out_effect"]["duration_ms"]) if (tr_norm["enabled"] and tr_norm["out_effect"].get("enabled", True) and tr_norm["out_effect"].get("effect_type") != "none") else 0
    merged["show_countdown_dots"] = bool(ind_norm.get("enabled", True))
    merged["countdown_gap_threshold_ms"] = int(ind_norm.get("paragraph_gap_threshold_ms", 4000))
    merged["show_ruby"] = bool(ruby_norm.get("enabled", True))
    return merged


BUILTIN_STYLE_PRESETS: Dict[str, dict] = {
    "classic_ktv_dual_blue_gold": {
        "preset_id": "classic_ktv_dual_blue_gold",
        "name": "经典 KTV 双行蓝白/粉白对唱",
        "layout_mode": "dual_alternating",
        "font_family": "PingFang SC",
        "font_size": 64,
        "letter_spacing": 2.0,
        "line_spacing": 18.0,
        "unsung_color": "#FFFFFF",
        "sung_color": "#38BDF8",
        "sung_gradient_end": "#2563EB",
        "male_sung_color": "#38BDF8",
        "female_sung_color": "#F472B6",
        "chorus_sung_color": "#FACC15",
        "feather_width_px": 18,
        "leading_glow": True,
        "stroke_width": 3.5,
        "stroke_color": "#0F172A",
        "shadow_depth": 3.0,
        "shadow_color": "#000000AA",
        "glow_radius": 8.0,
        "fade_in_ms": 350,
        "fade_out_ms": 350,
        "safe_margin_h": 96,
        "safe_margin_v": 72,
        "show_ruby": True,
        "show_translation": True,
        "show_countdown_dots": True,
        "countdown_gap_threshold_ms": 4000,
        "video_width": 1920,
        "video_height": 1080,
        "fps": 60,
        "wipe_style": "feathered_wipe",
        "inner_stroke_width": 0.0,
        "inner_stroke_color": "#FFFFFF",
        "active_glyph_scale": 1.08,
        "active_glyph_lift_px": 4.0,
        "particle_sparkles": True,
        "safe_title_guide": False,
        "transition": copy.deepcopy(DEFAULT_TRANSITION_STYLE),
        "indicator": copy.deepcopy(DEFAULT_INDICATOR_STYLE),
    },
    "pink_romantic_duet": {
        "preset_id": "pink_romantic_duet",
        "name": "浪漫情歌霓虹扫光",
        "layout_mode": "dual_alternating",
        "font_family": "PingFang SC",
        "font_size": 62,
        "letter_spacing": 3.0,
        "line_spacing": 22.0,
        "unsung_color": "#F8FAFC",
        "sung_color": "#FB7185",
        "sung_gradient_end": "#C026D3",
        "male_sung_color": "#60A5FA",
        "female_sung_color": "#FB7185",
        "chorus_sung_color": "#FDE047",
        "feather_width_px": 24,
        "leading_glow": True,
        "stroke_width": 3.0,
        "stroke_color": "#1E1B4B",
        "shadow_depth": 4.0,
        "shadow_color": "#000000BB",
        "glow_radius": 12.0,
        "fade_in_ms": 450,
        "fade_out_ms": 450,
        "safe_margin_h": 96,
        "safe_margin_v": 80,
        "show_ruby": True,
        "show_translation": True,
        "show_countdown_dots": True,
        "countdown_gap_threshold_ms": 4000,
        "video_width": 1920,
        "video_height": 1080,
        "fps": 60,
        "wipe_style": "feathered_wipe",
        "inner_stroke_width": 1.2,
        "inner_stroke_color": "#FDF2F8",
        "active_glyph_scale": 1.08,
        "active_glyph_lift_px": 4.0,
        "particle_sparkles": True,
        "safe_title_guide": False,
        "transition": {
            "enabled": True,
            "display_scope": "all_lines",
            "in_effect": {
                **DEFAULT_TRANSITION_PHASE,
                "duration_ms": 450,
                "effect_type": "blur_focus",
                "blur_strength": 6.0,
                "blur_direction": "horizontal",
                "letter_spacing_delta": 8.0,
            },
            "out_effect": {**DEFAULT_TRANSITION_PHASE, "duration_ms": 450, "effect_type": "same_as_in"},
        },
        "indicator": {
            **DEFAULT_INDICATOR_STYLE,
            "indicator_type": "stars",
            "countdown_mode": "vanish",
            "fill_color": "#F472B6",
            "stroke_color": "#1E1B4B",
        },
    },
    "neon_gold_stage": {
        "preset_id": "neon_gold_stage",
        "name": "金曲盛典舞台金字",
        "layout_mode": "vertical_stack",
        "font_family": "PingFang SC",
        "font_size": 68,
        "letter_spacing": 2.5,
        "line_spacing": 20.0,
        "unsung_color": "#FFFFFF",
        "sung_color": "#FACC15",
        "sung_gradient_end": "#EA580C",
        "male_sung_color": "#38BDF8",
        "female_sung_color": "#F472B6",
        "chorus_sung_color": "#FACC15",
        "feather_width_px": 20,
        "leading_glow": True,
        "stroke_width": 4.0,
        "stroke_color": "#451A03",
        "shadow_depth": 4.0,
        "shadow_color": "#000000CC",
        "glow_radius": 10.0,
        "fade_in_ms": 350,
        "fade_out_ms": 350,
        "safe_margin_h": 84,
        "safe_margin_v": 68,
        "show_ruby": False,
        "show_translation": True,
        "show_countdown_dots": True,
        "countdown_gap_threshold_ms": 4000,
        "video_width": 1920,
        "video_height": 1080,
        "fps": 60,
        "wipe_style": "feathered_wipe",
        "inner_stroke_width": 1.5,
        "inner_stroke_color": "#FEF08A",
        "active_glyph_scale": 1.08,
        "active_glyph_lift_px": 4.0,
        "particle_sparkles": True,
        "safe_title_guide": False,
        "transition": {
            "enabled": True,
            "display_scope": "all_lines",
            "in_effect": {
                **DEFAULT_TRANSITION_PHASE,
                "duration_ms": 350,
                "effect_type": "slide_up",
                "distance_px": 36.0,
            },
            "out_effect": {**DEFAULT_TRANSITION_PHASE, "duration_ms": 350, "effect_type": "same_as_in"},
        },
        "indicator": {
            **copy.deepcopy(INDICATOR_QUICK_PRESETS["numeric"]),
            "fill_color": "#FACC15",
            "stroke_color": "#451A03",
        },
    },
    "short_video_single_line": {
        "preset_id": "short_video_single_line",
        "name": "短视频单行居中大字",
        "layout_mode": "single_line",
        "font_family": "PingFang SC",
        "font_size": 72,
        "letter_spacing": 2.0,
        "line_spacing": 14.0,
        "unsung_color": "#FFFFFF",
        "sung_color": "#22D3EE",
        "sung_gradient_end": "#3B82F6",
        "male_sung_color": "#22D3EE",
        "female_sung_color": "#F472B6",
        "chorus_sung_color": "#FACC15",
        "feather_width_px": 16,
        "leading_glow": True,
        "stroke_width": 4.5,
        "stroke_color": "#020617",
        "shadow_depth": 3.5,
        "shadow_color": "#000000CC",
        "glow_radius": 10.0,
        "fade_in_ms": 280,
        "fade_out_ms": 280,
        "safe_margin_h": 64,
        "safe_margin_v": 110,
        "show_ruby": True,
        "show_translation": True,
        "show_countdown_dots": True,
        "countdown_gap_threshold_ms": 4000,
        "video_width": 1920,
        "video_height": 1080,
        "fps": 60,
        "wipe_style": "feathered_wipe",
        "inner_stroke_width": 0.0,
        "inner_stroke_color": "#FFFFFF",
        "active_glyph_scale": 1.08,
        "active_glyph_lift_px": 4.0,
        "particle_sparkles": True,
        "safe_title_guide": False,
        "transition": {
            "enabled": True,
            "display_scope": "all_lines",
            "in_effect": {
                **DEFAULT_TRANSITION_PHASE,
                "duration_ms": 280,
                "effect_type": "zoom_in",
                "scale_pct": 78.0,
                "easing": "back_overshoot",
            },
            "out_effect": {**DEFAULT_TRANSITION_PHASE, "duration_ms": 280, "effect_type": "same_as_in"},
        },
        "indicator": copy.deepcopy(INDICATOR_QUICK_PRESETS["progress_bar"]),
    },
    "sayatoo_dual_border_bounce": {
        "preset_id": "sayatoo_dual_border_bounce",
        "name": "经典双描边动感弹跳",
        "layout_mode": "dual_alternating",
        "font_family": "PingFang SC",
        "font_size": 66,
        "letter_spacing": 2.5,
        "line_spacing": 20.0,
        "unsung_color": "#FFFFFF",
        "sung_color": "#38BDF8",
        "sung_gradient_end": "#0284C7",
        "male_sung_color": "#38BDF8",
        "female_sung_color": "#F472B6",
        "chorus_sung_color": "#FACC15",
        "feather_width_px": 18,
        "leading_glow": True,
        "stroke_width": 3.5,
        "stroke_color": "#0F172A",
        "shadow_depth": 3.5,
        "shadow_color": "#000000BB",
        "glow_radius": 10.0,
        "fade_in_ms": 500,
        "fade_out_ms": 500,
        "safe_margin_h": 96,
        "safe_margin_v": 76,
        "show_ruby": True,
        "show_translation": True,
        "show_countdown_dots": True,
        "countdown_gap_threshold_ms": 4000,
        "video_width": 1920,
        "video_height": 1080,
        "fps": 60,
        "wipe_style": "bounce_pop",
        "inner_stroke_width": 1.8,
        "inner_stroke_color": "#FFFFFF",
        "active_glyph_scale": 1.12,
        "active_glyph_lift_px": 6.0,
        "particle_sparkles": True,
        "safe_title_guide": False,
        "transition": {
            "enabled": True,
            "display_scope": "all_lines",
            "in_effect": {
                **DEFAULT_TRANSITION_PHASE,
                "duration_ms": 500,
                "effect_type": "fade",
                "blur_strength": 4.0,
                "blur_direction": "horizontal",
            },
            "out_effect": {**DEFAULT_TRANSITION_PHASE, "duration_ms": 500, "effect_type": "same_as_in"},
        },
        "indicator": copy.deepcopy(INDICATOR_QUICK_PRESETS["volume_bars"]),
    },
    "taiwan_ktv_red_white_kai": {
        "preset_id": "taiwan_ktv_red_white_kai",
        "name": "经典台式 KTV 楷体红白描边",
        "layout_mode": "dual_alternating",
        "font_family": "KaiTi",
        "font_size": 72,
        "letter_spacing": 2.0,
        "line_spacing": 18.0,
        "unsung_color": "#FFFFFF",
        "sung_color": "#F0220C",
        "sung_gradient_end": None,
        "male_sung_color": "#2563EB",
        "female_sung_color": "#F0220C",
        "chorus_sung_color": "#FACC15",
        "feather_width_px": 2,
        "leading_glow": False,
        "stroke_width": 4.0,
        "stroke_color": "#000000",
        "sung_stroke_color": "#FFFFFF",
        "shadow_depth": 3.0,
        "shadow_color": "#000000D8",
        "glow_radius": 0.0,
        "fade_in_ms": 150,
        "fade_out_ms": 150,
        "safe_margin_h": 96,
        "safe_margin_v": 72,
        "show_ruby": False,
        "show_translation": False,
        "show_countdown_dots": True,
        "countdown_gap_threshold_ms": 4000,
        "video_width": 1920,
        "video_height": 1080,
        "fps": 60,
        "wipe_style": "hard_clip",
        "inner_stroke_width": 0.0,
        "inner_stroke_color": "#FFFFFF",
        "active_glyph_scale": 1.0,
        "active_glyph_lift_px": 0.0,
        "particle_sparkles": False,
        "safe_title_guide": False,
        "transition": {
            "enabled": True,
            "display_scope": "all_lines",
            "in_effect": {
                **DEFAULT_TRANSITION_PHASE,
                "duration_ms": 150,
                "effect_type": "fade",
            },
            "out_effect": {
                **DEFAULT_TRANSITION_PHASE,
                "duration_ms": 150,
                "effect_type": "same_as_in",
            },
        },
        "indicator": {
            **DEFAULT_INDICATOR_STYLE,
            "indicator_type": "dots",
            "countdown_mode": "vanish",
            "fill_color": "#F0220C",
            "stroke_color": "#FFFFFF",
            "stroke_width": 2.0,
            "shadow": True,
        },
    },
}


class CustomPresetStore:
    """Manages user-defined karaoke presets and standalone `.kstyle.json` template files."""

    def __init__(self, store_path: Optional[Path] = None) -> None:
        if store_path is not None:
            self.store_path = Path(store_path)
        else:
            new_path = Path.home() / ".lyricpulse" / "presets_registry.json"
            legacy_path = Path.home() / ".karaoke_studio" / "presets_registry.json"
            self.store_path = new_path if (new_path.exists() or not legacy_path.exists()) else legacy_path
        self.custom_presets: Dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            self.custom_presets = {}
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.custom_presets = {
                    str(k): normalize_style_preset(v)
                    for k, v in raw.items()
                    if isinstance(v, dict)
                }
        except Exception:
            self.custom_presets = {}

    def _flush(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(
            json.dumps(self.custom_presets, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_all(self) -> Dict[str, dict]:
        merged = {k: normalize_style_preset(v) for k, v in BUILTIN_STYLE_PRESETS.items()}
        merged.update({k: normalize_style_preset(v) for k, v in self.custom_presets.items()})
        return merged

    def get(self, preset_id: str) -> Optional[dict]:
        if preset_id in self.custom_presets:
            return dict(normalize_style_preset(self.custom_presets[preset_id]))
        if preset_id in BUILTIN_STYLE_PRESETS:
            return dict(normalize_style_preset(BUILTIN_STYLE_PRESETS[preset_id]))
        return None

    def save_preset(self, preset: dict, custom_name: Optional[str] = None) -> dict:
        item = normalize_style_preset(dict(preset))
        name = (custom_name or item.get("name") or "自定义预设").strip()
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower() or "custom_style"
        pid = item.get("preset_id") or f"custom_{slug}"
        if pid in BUILTIN_STYLE_PRESETS or not str(pid).startswith("custom_"):
            pid = f"custom_{slug}"
        item["preset_id"] = pid
        item["name"] = name
        self.custom_presets[pid] = item
        self._flush()
        return dict(item)

    def delete_preset(self, preset_id: str) -> bool:
        if preset_id in BUILTIN_STYLE_PRESETS or preset_id not in self.custom_presets:
            return False
        del self.custom_presets[preset_id]
        self._flush()
        return True

    def export_template(self, preset: dict, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "karaoke_studio_style_template/1.0",
            "preset": normalize_style_preset(dict(preset)),
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def import_template(self, in_path: str | Path, persist: bool = True) -> dict:
        raw = json.loads(Path(in_path).read_text(encoding="utf-8"))
        preset = raw["preset"] if isinstance(raw, dict) and "preset" in raw else raw
        if not isinstance(preset, dict):
            raise ValueError("Invalid .kstyle.json preset payload")
        norm = normalize_style_preset(preset)
        if persist:
            return self.save_preset(norm, norm.get("name"))
        return norm
