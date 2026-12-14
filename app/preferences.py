"""Global preferences layered over the existing user config (unknown keys survive)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from threading import RLock

from app.ui import theme as _theme


def _theme_settings_file_path():
    return _theme._theme_settings_file_path()

_LOCK = RLock()
DEFAULTS = {
    "ui_scale": 100, "reopen_last_project": False, "default_project_dir": "",
    "max_undo_steps": 100, "audio_device": "", "sample_rate": 44100,
    "tap_latency_ms": 0, "preview_pre_roll_ms": 300, "timeline_follow": "smooth",
    "vocal_separation": True, "tail_extension": True, "tap_mode": "hold_release",
    "checkerboard": True, "beat_grid": True, "edge_snap": True, "loop_selection": True,
    "encoder_priority": "auto", "default_export_dir": "", "export_after": "none",
    "cache_dir": "", "cache_limit_gb": 10, "inference_device": "auto",
    "vram_strategy": "balanced", "download_mirror": "huggingface",
}
CHOICES = {
    "ui_scale": (100, 125, 150), "sample_rate": (44100, 48000),
    "timeline_follow": ("smooth", "page", "off"),
    "encoder_priority": ("auto", "qsv", "software"),
    "export_after": ("none", "folder", "sound"),
    "inference_device": ("auto", "cpu"), "vram_strategy": ("balanced", "resident"),
    "tap_mode": ("hold_release", "rhythmic_beat"),
    "download_mirror": ("huggingface", "modelscope"),
}
RANGES = {"tap_latency_ms": (-200, 200), "preview_pre_roll_ms": (0, 5000),
          "max_undo_steps": (1, 1000), "cache_limit_gb": (1, 1000)}


def read_config() -> dict:
    path = _theme_settings_file_path()
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("User settings must be a JSON object")
    return raw


def patch_config(patch: dict) -> None:
    """Atomic read/merge/write; never destroy an unreadable existing config."""
    with _LOCK:
        data = read_config()
        data.update(patch)
        path = _theme_settings_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        name = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             prefix=".preferences-", suffix=".tmp", delete=False) as f:
                name = f.name
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, path)
        finally:
            if name and os.path.exists(name):
                os.unlink(name)


def normalize_preferences(raw: dict) -> dict:
    out = dict(DEFAULTS)
    for key, default in DEFAULTS.items():
        value = raw.get(key, default)
        if isinstance(default, bool):
            value = value if isinstance(value, bool) else default
        elif isinstance(default, int):
            try:
                value = int(value) if not isinstance(value, bool) else default
            except (ValueError, TypeError, OverflowError):
                value = default
        else:
            value = value if isinstance(value, str) else default
        if key in CHOICES and value not in CHOICES[key]:
            value = default
        if key in RANGES:
            lo, hi = RANGES[key]
            value = max(lo, min(hi, value))
        out[key] = value
    return out


def load_preferences() -> dict:
    try:
        cfg = read_config()
        raw = cfg.get("preferences", {})
        return normalize_preferences(raw if isinstance(raw, dict) else {})
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save_preferences(patch: dict) -> dict:
    with _LOCK:
        cfg = read_config()
        existing = cfg.get("preferences", {})
        raw = dict(existing) if isinstance(existing, dict) else {}
        raw.update(patch)
        normalized = normalize_preferences(raw)
        raw.update(normalized)
        patch_config({"preferences": raw})
        return normalized


def cache_directory() -> Path:
    custom = load_preferences()["cache_dir"]
    return Path(custom).expanduser() if custom else Path(tempfile.gettempdir()) / "lyricpulse_cache"


def apply_preferences(window, prefs: dict | None = None) -> None:
    prefs = prefs or load_preferences()
    old = getattr(window, "preferences", {})
    if old and (old.get("inference_device") != prefs["inference_device"] or (old.get("vram_strategy") != prefs["vram_strategy"] and prefs["vram_strategy"] == "balanced")):
        from ai_worker.onnx_runtime_host import ONNXSessionHost
        with ONNXSessionHost._resident_lock:
            ONNXSessionHost._resident_sessions.clear()
    window.preferences = dict(prefs)
    for key, attr in (("vocal_separation", "chk_vocal_sep"), ("tail_extension", "chk_tail_ext"),
                      ("checkerboard", "chk_checker"), ("beat_grid", "chk_beat_grid"),
                      ("edge_snap", "chk_snap_beat"), ("loop_selection", "chk_auto_loop")):
        widget = getattr(window, attr, None)
        if widget is not None and (not old or old.get(key) != prefs[key]):
            widget.setChecked(prefs[key])
    combo = getattr(window, "tap_mode_combo", None)
    if combo is not None and (not old or old.get("tap_mode") != prefs["tap_mode"]):
        combo.setCurrentIndex(max(0, combo.findData(prefs["tap_mode"])))
    tl = getattr(window, "timeline_widget", None)
    if tl is not None:
        tl.follow_mode = prefs["timeline_follow"]
        tl.preview_pre_roll_ms = prefs["preview_pre_roll_ms"]
    if not old or old.get("default_project_dir") != prefs["default_project_dir"]:
        if prefs["default_project_dir"]:
            window._last_dialog_dir = prefs["default_project_dir"]
        elif old:
            window._last_dialog_dir = _theme.load_saved_last_open_dir()
    if not old or old.get("default_export_dir") != prefs["default_export_dir"]:
        if prefs["default_export_dir"]:
            window._last_export_dialog_dir = prefs["default_export_dir"]
        elif old:
            window._last_export_dialog_dir = _theme.load_saved_last_export_dir()
    if hasattr(window, "_apply_autosave_settings") and not old:
        window._apply_autosave_settings()
    if hasattr(window, "_sync_default_audio_output"):
        window._sync_default_audio_output()
    mixer = getattr(window, "_audio_mixer", None)
    if mixer is not None and hasattr(mixer, "set_output_preferences"):
        mixer.set_output_preferences(prefs["audio_device"], prefs["sample_rate"])
