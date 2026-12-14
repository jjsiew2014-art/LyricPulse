"""Application-local CJK/Latin-tone/Bopomofo fallback; never install system fonts."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication

FALLBACK_FAMILY = "Noto Sans CJK TC"
_loaded_paths: set[str] = set()


def bundled_fonts_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent / "_internal")) / "fonts"
    return Path(__file__).resolve().parents[1] / "packaging" / "fonts"


def register_bundled_fonts() -> list[str]:
    if QGuiApplication.instance() is None:
        return []
    loaded = []
    for path in sorted(bundled_fonts_dir().glob("*.otf")):
        key = str(path)
        if key not in _loaded_paths or FALLBACK_FAMILY not in QFontDatabase.families():
            font_id = QFontDatabase.addApplicationFont(key)
            if font_id < 0:
                # Windows native font loading can reject non-ASCII installation paths.
                # Loading the identical bytes avoids that path conversion without
                # installing fonts system-wide or altering the user's font settings.
                font_id = QFontDatabase.addApplicationFontFromData(path.read_bytes())
            if font_id < 0:
                raise RuntimeError(f"Cannot load bundled font: {path.name}")
            _loaded_paths.add(key)
            loaded.extend(QFontDatabase.applicationFontFamilies(font_id))
    if FALLBACK_FAMILY in QFontDatabase.families():
        for requested in ("Microsoft YaHei", "Microsoft YaHei UI", "Microsoft JhengHei",
                          "Microsoft JhengHei UI", "PingFang SC", "PingFang TC",
                          "Noto Sans CJK SC", "KaiTi", "SimKai", "Songti SC", "SimSun",
                          "Segoe UI", "SF Pro Text"):
            choices = list(QFont.substitutes(requested))
            if FALLBACK_FAMILY.casefold() not in {choice.casefold() for choice in choices}:
                QFont.insertSubstitutions(requested, choices + [FALLBACK_FAMILY])
    return sorted(set(loaded))
