from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QDoubleSpinBox,
    QFontComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class ThemeSpec:
    """Extensible color theme definition for LyricPulse Studio Chrome & Accents."""

    theme_id: str
    i18n_key: str
    swatch_hex: str
    accent_primary: str
    accent_primary_hover: str
    accent_primary_bg: str
    accent_cyan: str
    accent_border_light: str
    accent_banner_bg: str
    accent_banner_border: str
    accent_ai: str
    accent_ai_hover: str
    accent_ai_bg: str
    main_bg: str = "#0F0F11"
    panel_bg: str = "#18181B"
    elevated_bg: str = "#232327"
    surface_deep: str = "#0F0F11"
    chrome_bar: str = "#18181B"
    border: str = "#2E2E34"
    border_subtle: str = "#2E2E34"
    text_primary: str = "#E5E5EA"
    text_secondary: str = "#8E8E93"
    text_muted: str = "#5A5A60"
    success: str = "#34A853"
    success_bg: str = "#16291D"
    warning: str = "#D99B26"
    warning_bg: str = "#2A2213"
    error: str = "#D9535F"
    error_bg: str = "#2C181B"


DEFAULT_THEME_ID = "blue"

THEME_REGISTRY: Dict[str, ThemeSpec] = {
    "blue": ThemeSpec(
        theme_id="blue",
        i18n_key="theme_blue",
        swatch_hex="#2D8CFF",
        accent_primary="#2D8CFF",
        accent_primary_hover="#4098FF",
        accent_primary_bg="#162C47",
        accent_cyan="#5CA4FF",
        accent_border_light="#5CA4FF",
        accent_banner_bg="#152336",
        accent_banner_border="#244269",
        accent_ai="#2D8CFF",
        accent_ai_hover="#1E7AE6",
        accent_ai_bg="#162C47",
    ),
    "crimson": ThemeSpec(
        theme_id="crimson",
        i18n_key="theme_crimson",
        swatch_hex="#C94A61",
        accent_primary="#C94A61",
        accent_primary_hover="#B23C52",
        accent_primary_bg="#361A22",
        accent_cyan="#E07589",
        accent_border_light="#E07589",
        accent_banner_bg="#2B161D",
        accent_banner_border="#592835",
        accent_ai="#C94A61",
        accent_ai_hover="#B23C52",
        accent_ai_bg="#361A22",
    ),
}

_ACTIVE_THEME_ID: str = DEFAULT_THEME_ID


class StudioColors:
    """Centralized Premiere Pro / DaVinci Resolve neutral dark + single-accent color tokens."""

    MAIN_BG = "#0F0F11"
    PANEL_BG = "#18181B"
    ELEVATED_BG = "#232327"
    SURFACE_DEEP = "#0F0F11"
    CHROME_BAR = "#18181B"
    BORDER = "#2E2E34"
    BORDER_SUBTLE = "#2E2E34"
    HOVER_BG = "#2E2E34"

    TEXT_PRIMARY = "#E5E5EA"
    TEXT_SECONDARY = "#8E8E93"
    TEXT_MUTED = "#5A5A60"

    ACCENT_PRIMARY = "#2D8CFF"
    ACCENT_PRIMARY_HOVER = "#1E7AE6"
    ACCENT_PRIMARY_BG = "#162C47"
    ACCENT_CYAN = "#5CA4FF"
    ACCENT_BORDER_LIGHT = "#5CA4FF"
    ACCENT_BANNER_BG = "#152336"
    ACCENT_BANNER_BORDER = "#244269"
    ACCENT_AI = "#2D8CFF"
    ACCENT_AI_HOVER = "#1E7AE6"
    ACCENT_AI_BG = "#162C47"

    SUCCESS = "#34A853"
    SUCCESS_BG = "#16291D"
    WARNING = "#D99B26"
    WARNING_BG = "#2A2213"
    ERROR = "#D9535F"
    ERROR_BG = "#2C181B"


def register_theme(spec: ThemeSpec) -> None:
    """Registers or updates a theme in `THEME_REGISTRY` so future themes appear automatically."""
    THEME_REGISTRY[spec.theme_id] = spec


def list_themes() -> List[ThemeSpec]:
    """Returns all registered themes in display order."""
    return list(THEME_REGISTRY.values())


def get_theme(theme_id: Optional[str] = None) -> ThemeSpec:
    """Resolves `theme_id` from `THEME_REGISTRY`, falling back to `DEFAULT_THEME_ID`."""
    tid = (theme_id or "").strip().lower()
    if tid in THEME_REGISTRY:
        return THEME_REGISTRY[tid]
    if theme_id and theme_id in THEME_REGISTRY:
        return THEME_REGISTRY[theme_id]
    return THEME_REGISTRY[DEFAULT_THEME_ID]


def get_active_theme_id() -> str:
    return _ACTIVE_THEME_ID


def _theme_settings_file_path(settings_path: Optional[Path] = None) -> Path:
    if settings_path is not None:
        return Path(settings_path).expanduser()
    try:
        from ai_worker.model_manager import get_app_config_dir

        return get_app_config_dir() / "settings.json"
    except Exception:
        return Path.home() / ".lyricpulse" / "settings.json"


def load_saved_theme_id(settings_path: Optional[Path] = None) -> str:
    """Loads persisted `ui_theme` from user settings.json, defaulting to `DEFAULT_THEME_ID`."""
    cfg_path = _theme_settings_file_path(settings_path)
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                raw = str(data.get("ui_theme") or "").strip()
                if raw in THEME_REGISTRY:
                    return raw
        except Exception:
            pass
    return DEFAULT_THEME_ID


def save_theme_id(theme_id: str, settings_path: Optional[Path] = None) -> str:
    """Persists `ui_theme` into user settings.json while preserving existing keys."""
    resolved = get_theme(theme_id).theme_id
    cfg_path = _theme_settings_file_path(settings_path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    data["ui_theme"] = resolved
    cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return resolved


def _load_saved_dir_setting(key: str, settings_path: Optional[Path] = None) -> str:
    """Loads a persisted directory setting from user settings.json if it exists on disk."""
    cfg_path = _theme_settings_file_path(settings_path)
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                raw = str(data.get(key) or "").strip()
                if raw and Path(raw).is_dir():
                    return raw
        except Exception:
            pass
    return ""


def _save_dir_setting(key: str, directory: str | Path, settings_path: Optional[Path] = None) -> str:
    """Persists a directory path key into user settings.json while preserving existing keys."""
    p = Path(directory).expanduser()
    resolved = str(p if p.is_dir() else p.parent)
    if not resolved:
        return ""
    cfg_path = _theme_settings_file_path(settings_path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    data[key] = resolved
    cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return resolved


def load_saved_last_open_dir(settings_path: Optional[Path] = None) -> str:
    """Loads persisted `last_open_dir` from user settings.json if it exists on disk."""
    return _load_saved_dir_setting("last_open_dir", settings_path=settings_path)


def save_last_open_dir(directory: str | Path, settings_path: Optional[Path] = None) -> str:
    """Persists `last_open_dir` into user settings.json while preserving existing keys."""
    return _save_dir_setting("last_open_dir", directory, settings_path=settings_path)


def load_saved_last_export_dir(settings_path: Optional[Path] = None) -> str:
    """Loads persisted `last_export_dir` from user settings.json if it exists on disk."""
    return _load_saved_dir_setting("last_export_dir", settings_path=settings_path)


def save_last_export_dir(directory: str | Path, settings_path: Optional[Path] = None) -> str:
    """Persists `last_export_dir` into user settings.json while preserving existing keys."""
    return _save_dir_setting("last_export_dir", directory, settings_path=settings_path)


def make_theme_swatch_icon(hex_color: str, size: int = 12) -> QIcon:
    """Creates a crisp rounded square color swatch icon for theme selector items."""
    icon = QIcon()
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(QPen(QColor("#FFFFFF"), 1.0))
    p.setBrush(QColor(hex_color))
    p.drawRoundedRect(QRectF(1.0, 1.0, size - 2.0, size - 2.0), 3.0, 3.0)
    p.end()
    icon.addPixmap(pm)
    return icon


_CHECKMARK_ASSET_CACHE: Dict[str, str] = {}
_CHEVRON_ASSET_CACHE: Dict[str, str] = {}


def _hex_to_rgba(hex_str: str, alpha: float) -> str:
    """Converts a `#RRGGBB` hex color into a CSS `rgba(r, g, b, alpha)` string."""
    col = QColor(str(hex_str or "#E82D58"))
    if not col.isValid():
        col = QColor("#E82D58")
    a = max(0.0, min(1.0, float(alpha)))
    return f"rgba({col.red()}, {col.green()}, {col.blue()}, {a:.2f})"


def ensure_checkmark_asset(variant: str = "white") -> str:
    """Generates and caches a crisp 32x32 HiDPI PNG checkmark asset for QCheckBox QSS."""
    cached = _CHECKMARK_ASSET_CACHE.get(variant)
    if cached and Path(cached).is_file():
        return cached

    stroke_hex = "#8A8A8A" if variant == "disabled" else "#FFFFFF"
    asset_dir = Path(tempfile.gettempdir()) / "lyricpulse_ui_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    out_path = asset_dir / f"checkbox_check_{variant}_v1.png"

    if not out_path.is_file():
        img = QImage(32, 32, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(
            QColor(stroke_hex),
            3.8,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        p.setPen(pen)
        path = QPainterPath()
        path.moveTo(7.0, 16.5)
        path.lineTo(13.2, 22.8)
        path.lineTo(25.0, 9.5)
        p.drawPath(path)
        p.end()
        img.save(str(out_path), "PNG")

    posix_path = out_path.as_posix()
    _CHECKMARK_ASSET_CACHE[variant] = posix_path
    return posix_path


def ensure_menu_checkmark_asset(variant: str = "white") -> str:
    """Vector menu tick: Qt rasterizes it at the current screen's pixel ratio."""
    key = f"menu_{variant}"
    cached = _CHECKMARK_ASSET_CACHE.get(key)
    if cached and Path(cached).is_file():
        return cached
    stroke = "#8E8E93" if variant == "disabled" else "#FFFFFF"
    directory = Path(tempfile.gettempdir()) / "lyricpulse_ui_assets"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"menu_check_{variant}_v1.svg"
    if not path.is_file():
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16">'
            f'<path d="M3 8 L6.3 11.3 L13 4" fill="none" stroke="{stroke}" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
            encoding="utf-8",
        )
    result = path.as_posix()
    _CHECKMARK_ASSET_CACHE[key] = result
    return result


def ensure_chevron_asset(color_hex: str = "#B5B5B5") -> str:
    """Generates and caches a crisp 2x HiDPI down-chevron PNG asset for QComboBox drop-downs."""
    key = str(color_hex or "#B5B5B5").strip().lower()
    cached = _CHEVRON_ASSET_CACHE.get(key)
    if cached and Path(cached).is_file():
        return cached

    safe_name = key.lstrip("#") or "b5b5b5"
    asset_dir = Path(tempfile.gettempdir()) / "lyricpulse_ui_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    out_path = asset_dir / f"combo_chevron_down_{safe_name}_v1.png"

    if not out_path.is_file():
        img = QImage(20, 20, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(
            QColor(color_hex),
            2.4,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        p.setPen(pen)
        path = QPainterPath()
        path.moveTo(4.2, 7.2)
        path.lineTo(10.0, 13.0)
        path.lineTo(15.8, 7.2)
        p.drawPath(path)
        p.end()
        img.save(str(out_path), "PNG")

    posix_path = out_path.as_posix()
    _CHEVRON_ASSET_CACHE[key] = posix_path
    return posix_path


class StudioMetrics:
    """Centralized spacing, crisp NLE radii, and control sizing tokens."""

    HEADER_HEIGHT = 36
    SPACING_XS = 3
    SPACING_SM = 5
    SPACING_MD = 8
    SPACING_LG = 12
    RADIUS_SM = 2
    RADIUS_MD = 3
    RADIUS_LG = 4
    CONTROL_HEIGHT = 24


def default_ui_font_name() -> str:
    """Primary UI font family name per OS."""
    if sys.platform == "darwin":
        return "PingFang SC"
    if sys.platform.startswith("win"):
        return "Microsoft YaHei UI"
    return "Noto Sans CJK SC"


def default_mono_font_name() -> str:
    """Primary monospace font family name per OS."""
    if sys.platform == "darwin":
        return "Menlo"
    if sys.platform.startswith("win"):
        return "Consolas"
    return "DejaVu Sans Mono"


def default_karaoke_font_name() -> str:
    """Primary karaoke subtitle font family name per OS."""
    if sys.platform == "darwin":
        return "PingFang SC"
    if sys.platform.startswith("win"):
        return "Microsoft YaHei"
    return "Noto Sans CJK SC"


_FONT_SUBSTITUTIONS_REGISTERED = False


def register_platform_font_substitutions() -> None:
    """Registers bidirectional macOS <-> Windows font fallback substitutions once."""
    global _FONT_SUBSTITUTIONS_REGISTERED
    if _FONT_SUBSTITUTIONS_REGISTERED:
        return
    _FONT_SUBSTITUTIONS_REGISTERED = True
    try:
        if sys.platform.startswith("win"):
            QFont.insertSubstitutions(
                "PingFang SC", ["Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Segoe UI"]
            )
            QFont.insertSubstitutions(
                "PingFang TC", ["Microsoft JhengHei UI", "Microsoft JhengHei", "Microsoft YaHei"]
            )
            QFont.insertSubstitutions("SF Pro Text", ["Segoe UI", "Microsoft YaHei UI"])
            QFont.insertSubstitutions("Menlo", ["Cascadia Mono", "Consolas", "Courier New"])
            QFont.insertSubstitutions("SF Mono", ["Cascadia Mono", "Consolas", "Courier New"])
            QFont.insertSubstitutions("Helvetica", ["Arial", "Microsoft YaHei", "Segoe UI"])
        elif sys.platform == "darwin":
            QFont.insertSubstitutions("Microsoft YaHei", ["PingFang SC", "Hiragino Sans GB", "Heiti SC"])
            QFont.insertSubstitutions("Microsoft YaHei UI", ["PingFang SC", "Hiragino Sans GB", "Heiti SC"])
            QFont.insertSubstitutions("Segoe UI", ["SF Pro Text", "Helvetica Neue", "PingFang SC"])
            QFont.insertSubstitutions("Consolas", ["Menlo", "SF Mono", "Monaco"])
            QFont.insertSubstitutions("Cascadia Mono", ["Menlo", "SF Mono", "Monaco"])
        else:
            QFont.insertSubstitutions("PingFang SC", ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"])
            QFont.insertSubstitutions("Microsoft YaHei", ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"])
            QFont.insertSubstitutions("Menlo", ["DejaVu Sans Mono", "Liberation Mono"])
    except Exception:
        pass
    # Registered after native substitutions so bundled CJK remains the final fallback.
    from app.bundled_fonts import register_bundled_fonts
    register_bundled_fonts()


def app_icon_path() -> Optional[Path]:
    """Resolves `LyricPulse.ico` across PyInstaller bundles, workspace packaging, and CWD."""
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "LyricPulse.ico")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "LyricPulse.ico")
        candidates.append(exe_dir / "_internal" / "LyricPulse.ico")
    candidates.append(Path(__file__).resolve().parents[2] / "packaging" / "LyricPulse.ico")
    candidates.append(Path.cwd() / "packaging" / "LyricPulse.ico")
    for p in candidates:
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def apply_windows_taskbar_icon(widget: QWidget) -> None:
    """Explicitly binds LyricPulse.ico HICON to a native Windows HWND for reliable taskbar icon display."""
    if sys.platform != "win32":
        return
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return
    try:
        if widget is None or not widget.testAttribute(Qt.WidgetAttribute.WA_WState_Created):
            return
        hwnd = int(widget.winId())
        if not hwnd:
            return
        ico_path = app_icon_path()
        if ico_path is None:
            return
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1
        hicon_big = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, 48, 48, LR_LOADFROMFILE)
        hicon_small = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
        if hicon_big:
            user32.SendMessageW(ctypes.c_void_p(hwnd), WM_SETICON, ICON_BIG, ctypes.c_void_p(hicon_big))
        if hicon_small:
            user32.SendMessageW(ctypes.c_void_p(hwnd), WM_SETICON, ICON_SMALL, ctypes.c_void_p(hicon_small))
    except Exception:
        pass


def apply_windows_dark_titlebar(widget: QWidget) -> None:
    """Enables Windows 10/11 DWM immersive dark title bar when running non-offscreen on Windows."""
    if sys.platform != "win32":
        return
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return
    try:
        if widget is None or not widget.testAttribute(Qt.WidgetAttribute.WA_WState_Created):
            return
        hwnd = int(widget.winId())
        if not hwnd:
            return
        dwmapi = ctypes.windll.dwmapi  # type: ignore[attr-defined]
        val = ctypes.c_int(1)
        # 20 = DWMWA_USE_IMMERSIVE_DARK_MODE (Win11 / Win10 20H1+), 19 = legacy pre-20H1
        res = dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(hwnd), 20, ctypes.byref(val), ctypes.sizeof(val)
        )
        if res != 0:
            dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd), 19, ctypes.byref(val), ctypes.sizeof(val)
            )
    except Exception:
        pass


def ui_font_family() -> str:
    """Cross-platform CJK (SC/TC/JP) + Latin UI font fallback stack."""
    if sys.platform == "darwin":
        return (
            '"SF Pro Text", "PingFang SC", "PingFang TC", "Hiragino Sans", '
            '"Hiragino Kaku Gothic ProN", "Helvetica Neue", sans-serif'
        )
    if sys.platform.startswith("win"):
        return (
            '"Segoe UI", "Microsoft YaHei UI", "Microsoft JhengHei UI", '
            '"Yu Gothic UI", "Meiryo UI", sans-serif'
        )
    return '"Inter", "Noto Sans CJK SC", "Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans", sans-serif'


def mono_font_family() -> str:
    if sys.platform == "darwin":
        return '"SF Mono", "Menlo", "Monaco", monospace'
    if sys.platform.startswith("win"):
        return '"Cascadia Mono", "Consolas", monospace'
    return '"JetBrains Mono", "DejaVu Sans Mono", monospace'


def build_studio_qss(theme_id: Optional[str] = None) -> str:
    """Generates the Dark Studio stylesheet using centralized tokens for `theme_id`."""
    c = StudioColors
    if theme_id is not None:
        spec = get_theme(theme_id)

        class _SpecPalette:
            MAIN_BG = spec.main_bg
            PANEL_BG = spec.panel_bg
            ELEVATED_BG = spec.elevated_bg
            SURFACE_DEEP = spec.surface_deep
            CHROME_BAR = spec.chrome_bar
            BORDER = spec.border
            BORDER_SUBTLE = spec.border_subtle
            TEXT_PRIMARY = spec.text_primary
            TEXT_SECONDARY = spec.text_secondary
            TEXT_MUTED = spec.text_muted
            ACCENT_PRIMARY = spec.accent_primary
            ACCENT_PRIMARY_HOVER = spec.accent_primary_hover
            ACCENT_PRIMARY_BG = spec.accent_primary_bg
            ACCENT_CYAN = spec.accent_cyan
            ACCENT_BORDER_LIGHT = spec.accent_border_light
            ACCENT_BANNER_BG = spec.accent_banner_bg
            ACCENT_BANNER_BORDER = spec.accent_banner_border
            ACCENT_AI = spec.accent_ai
            ACCENT_AI_HOVER = spec.accent_ai_hover
            ACCENT_AI_BG = spec.accent_ai_bg
            SUCCESS = spec.success
            SUCCESS_BG = spec.success_bg
            WARNING = spec.warning
            WARNING_BG = spec.warning_bg
            ERROR = spec.error
            ERROR_BG = spec.error_bg

        c = _SpecPalette
    font_stack = ui_font_family()
    mono_stack = mono_font_family()
    chk_white = ensure_checkmark_asset("white")
    chk_disabled = ensure_checkmark_asset("disabled")
    menu_check = ensure_menu_checkmark_asset("white")
    menu_check_disabled = ensure_menu_checkmark_asset("disabled")
    chevron_down = ensure_chevron_asset("#B8B8BE")
    accent_tint_14 = _hex_to_rgba(c.ACCENT_PRIMARY, 0.14)
    accent_tint_16 = _hex_to_rgba(c.ACCENT_PRIMARY, 0.16)
    accent_tint_26 = _hex_to_rgba(c.ACCENT_PRIMARY, 0.26)
    accent_tint_36 = _hex_to_rgba(c.ACCENT_PRIMARY, 0.36)
    accent_tint_50 = _hex_to_rgba(c.ACCENT_PRIMARY, 0.50)
    return f"""
QMainWindow, QWidget {{
    background-color: {c.PANEL_BG};
    color: {c.TEXT_PRIMARY};
    font-family: {font_stack};
    font-size: 12px;
}}
QMainWindow::separator {{
    background-color: {c.MAIN_BG};
    width: 4px;
    height: 4px;
}}
QWidget#WorkspaceRoot {{
    background-color: {c.MAIN_BG};
}}
QDialog {{
    background-color: {c.PANEL_BG};
    color: {c.TEXT_PRIMARY};
    font-family: {font_stack};
    font-size: 12px;
}}
QMenuBar {{
    background-color: {c.MAIN_BG};
    color: {c.TEXT_PRIMARY};
    border-bottom: 1px solid {c.BORDER_SUBTLE};
    padding: 1px 6px;
    spacing: 2px;
    font-size: 12px;
}}
QMenuBar::item {{
    background: transparent;
    padding: 4px 9px;
    border-radius: 3px;
    color: {c.TEXT_PRIMARY};
}}
QMenuBar::item:selected {{
    background-color: {c.ELEVATED_BG};
    color: #FFFFFF;
}}
QMenuBar::item:pressed {{
    background-color: {c.ACCENT_PRIMARY_BG};
    color: #FFFFFF;
}}
QFrame#StudioPanel {{
    background-color: {c.PANEL_BG};
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: {StudioMetrics.RADIUS_MD}px;
}}
QFrame#StageDeck {{
    background-color: {c.PANEL_BG};
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: {StudioMetrics.RADIUS_MD}px;
}}
QFrame#StageHeaderStrip {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-bottom: 1px solid {c.BORDER_SUBTLE};
    border-top-left-radius: {StudioMetrics.RADIUS_SM}px;
    border-top-right-radius: {StudioMetrics.RADIUS_SM}px;
}}
QFrame#StudioCard, QFrame#InspectorSection {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-radius: {StudioMetrics.RADIUS_MD}px;
}}
QFrame#CollapseBody {{
    background-color: {c.PANEL_BG};
    border: none;
    border-radius: {StudioMetrics.RADIUS_SM}px;
}}
QFrame#TransportBar, QFrame#TeleprompterBar {{
    background-color: {c.PANEL_BG};
    border: none;
    border-radius: {StudioMetrics.RADIUS_MD}px;
}}
QFrame#TimelineDeckBar {{
    background-color: {c.PANEL_BG};
    border: none;
    border-bottom: 1px solid {c.BORDER_SUBTLE};
}}
QFrame#TimelineToolStrip {{
    background-color: {c.PANEL_BG};
    border: none;
    border-right: 1px solid {c.BORDER_SUBTLE};
}}
QPushButton#TimelineToolBtn, QPushButton#TimelineIconBtn, QToolButton#TimelineIconBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: {StudioMetrics.RADIUS_SM}px;
    padding: 0px;
}}
QPushButton#TimelineToolBtn:hover, QPushButton#TimelineIconBtn:hover, QToolButton#TimelineIconBtn:hover {{
    background-color: {c.BORDER};
    border-color: {c.BORDER};
}}
QPushButton#TimelineToolBtn:checked, QPushButton#TimelineIconBtn:checked, QToolButton#TimelineIconBtn:checked {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border-color: {c.ACCENT_PRIMARY};
}}
QPushButton#CompactHeaderBtn, QToolButton#CompactHeaderBtn {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-radius: 3px;
    padding: 3px 8px;
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#CompactHeaderBtn:hover, QToolButton#CompactHeaderBtn:hover {{
    background-color: {c.BORDER};
    color: #FFFFFF;
}}
QPushButton#HelpIconBtn {{
    background-color: transparent;
    border: 1px solid {c.BORDER};
    border-radius: 9px;
    color: {c.TEXT_SECONDARY};
    font-size: 10px;
    font-weight: 700;
    padding: 0px;
}}
QPushButton#HelpIconBtn:hover {{
    background-color: {c.ELEVATED_BG};
    color: {c.TEXT_PRIMARY};
    border-color: {c.TEXT_SECONDARY};
}}
QFrame#AudioMeterFrame {{
    background-color: {c.PANEL_BG};
    border: none;
    border-left: 1px solid {c.BORDER_SUBTLE};
}}
QFrame#WorkspaceNavBar {{
    background-color: {c.MAIN_BG};
    border: none;
    border-radius: {StudioMetrics.RADIUS_MD}px;
}}
QPushButton#WorkspacePillBtn {{
    background-color: transparent;
    border: none;
    border-radius: {StudioMetrics.RADIUS_SM}px;
    padding: 4px 10px;
    color: {c.TEXT_SECONDARY};
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#WorkspacePillBtn:hover {{
    background-color: {c.ELEVATED_BG};
    color: {c.TEXT_PRIMARY};
}}
QPushButton#WorkspacePillBtn:checked {{
    background-color: {c.ELEVATED_BG};
    border-bottom: 2px solid {c.ACCENT_PRIMARY};
    color: #FFFFFF;
    font-weight: 600;
}}
QPushButton#MonitorIconBtn {{
    background: transparent; border: none; border-radius: 4px; padding: 0;
}}
QPushButton#MonitorIconBtn:hover {{ background: #2E2E34; }}
QPushButton#MonitorIconBtn:checked {{ background: {c.ACCENT_PRIMARY_BG}; color: {c.ACCENT_PRIMARY}; }}
QLabel#TimingLineBadge {{
    background: #232327; color: #E5E5EA; border-radius: 4px; padding: 3px 6px;
    font-family: {mono_font_family()}; font-size: 11px;
}}
QLabel#TimingProofBadge {{ font-family: {mono_font_family()}; font-size: 11px; }}
QPushButton#TimingHelpBtn {{ background: transparent; border: none; padding: 0; color: #5A5A60; font-size: 11px; }}
QPushButton#TimingHelpBtn:hover {{ color: #E5E5EA; }}
QFrame#TimingNudgeGroup {{ background: #232327; border: none; border-radius: 4px; }}
QFrame#TimingNudgeDivider {{ background: #2E2E34; border: none; }}
QPushButton#TimingNudgeBtn {{
    background: transparent; border: none; padding: 0; color: #E5E5EA;
    font-family: {mono_font_family()}; font-size: 11px;
}}
QPushButton#TimingNudgeBtn:hover {{ background: #2E2E34; }}
QComboBox#TimingModeCombo {{ background: #232327; font-size: 11px; padding: 2px 6px; }}
QPushButton#TimingModeToggle, QPushButton#TimingActionBtn {{
    background: #232327; border: 1px solid #2E2E34; border-radius: 4px;
    padding: 2px 7px; font-size: 11px; color: #E5E5EA;
}}
QPushButton#TimingModeToggle:checked {{
    background: {c.ACCENT_PRIMARY_BG}; border-color: {c.ACCENT_PRIMARY}; color: {c.ACCENT_PRIMARY};
}}
QPushButton#TimingModeToggle:hover, QPushButton#TimingActionBtn:hover {{ background: #2E2E34; }}
QPushButton#TpTokenPending {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-radius: {StudioMetrics.RADIUS_SM}px;
    padding: 3px 8px;
    color: {c.TEXT_PRIMARY};
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#TpTokenVerified {{
    background-color: #1F2624;
    border: none;
    border-bottom: 2px solid {c.SUCCESS};
    border-radius: {StudioMetrics.RADIUS_SM}px;
    padding: 3px 8px;
    color: {c.TEXT_PRIMARY};
    font-size: 12px;
    font-weight: 600;
}}
QPushButton#TpTokenNeedsReview {{
    background-color: #27241D;
    border: none;
    border-bottom: 2px solid {c.WARNING};
    border-radius: {StudioMetrics.RADIUS_SM}px;
    padding: 3px 8px;
    color: {c.TEXT_PRIMARY};
    font-size: 12px;
    font-weight: 600;
}}
QPushButton#TpTokenLowConf {{
    background-color: #2A1F21;
    border: none;
    border-bottom: 2px solid {c.ERROR};
    border-radius: {StudioMetrics.RADIUS_SM}px;
    padding: 3px 8px;
    color: {c.TEXT_PRIMARY};
    font-size: 12px;
    font-weight: 600;
}}
QPushButton#TpTokenActive {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border: 1.5px solid {c.ACCENT_PRIMARY};
    border-radius: {StudioMetrics.RADIUS_SM}px;
    padding: 2px 9px;
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 700;
}}
QPushButton#TpTokenHolding {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border: 1.5px solid {c.ACCENT_CYAN};
    border-radius: {StudioMetrics.RADIUS_SM}px;
    padding: 2px 9px;
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 700;
}}
QSplitter::handle {{
    background-color: {c.MAIN_BG};
}}
QSplitter::handle:horizontal {{
    width: 4px;
}}
QSplitter::handle:vertical {{
    height: 4px;
}}
QSplitter::handle:hover {{
    background-color: {c.ACCENT_PRIMARY};
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QTabWidget::pane {{
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: {StudioMetrics.RADIUS_MD}px;
    background: {c.PANEL_BG};
    top: -1px;
}}
QTabBar::tab {{
    background: {c.MAIN_BG};
    color: {c.TEXT_SECONDARY};
    padding: 5px 11px;
    min-width: 40px;
    border: none;
    border-bottom: 2px solid transparent;
    margin-right: 1px;
    font-size: 11px;
    font-weight: 500;
}}
QTabBar::tab:hover {{
    color: {c.TEXT_PRIMARY};
    background: {c.ELEVATED_BG};
}}
QTabBar::tab:selected {{
    background: {c.PANEL_BG};
    color: {c.TEXT_PRIMARY};
    font-weight: 600;
    border-bottom: 2px solid {c.ACCENT_PRIMARY};
}}
QPushButton {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-radius: {StudioMetrics.RADIUS_SM}px;
    padding: 4px 9px;
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
}}
QPushButton:hover {{
    background-color: {c.BORDER};
    color: #FFFFFF;
}}
QPushButton:pressed {{
    background-color: {c.SURFACE_DEEP};
}}
QPushButton:disabled {{
    color: {c.TEXT_MUTED};
    background-color: {c.PANEL_BG};
    border-color: {c.BORDER_SUBTLE};
}}
QPushButton#GhostBtn, QPushButton#StageMaximizeBtn {{
    background-color: transparent;
    border: 1px solid {c.BORDER_SUBTLE};
    color: {c.TEXT_SECONDARY};
    padding: 3px 8px;
}}
QFrame#TransportBar QPushButton {{
    padding: 3px 7px;
}}
QPushButton#GhostBtn:hover, QPushButton#StageMaximizeBtn:hover {{
    background-color: {c.ELEVATED_BG};
    border-color: {c.BORDER};
    color: {c.TEXT_PRIMARY};
}}
QPushButton#GhostBtn:checked, QPushButton#StageMaximizeBtn:checked {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border-color: {c.ACCENT_PRIMARY};
    color: #D7ECFF;
}}
QPushButton#PanelToggleBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 3px;
}}
QPushButton#PanelToggleBtn:hover {{
    background-color: {c.ELEVATED_BG};
    border-color: {c.BORDER};
}}
QPushButton#PanelToggleBtn:checked {{
    background-color: {accent_tint_16};
    border-color: {accent_tint_50};
}}
QPushButton#PanelToggleBtn:checked:hover {{
    background-color: {accent_tint_26};
    border-color: {c.ACCENT_PRIMARY};
}}
QTabWidget::left-corner {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 2px;
}}
QTabWidget::right-corner {{
    subcontrol-origin: margin;
    subcontrol-position: top right;
    right: -1px;
}}
QPushButton#DockCornerToggleBtn {{
    background-color: {c.SURFACE_DEEP};
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: 3px;
    padding: 3px;
    margin: 2px 0px 2px 0px;
}}
QPushButton#DockCornerToggleBtn:hover {{
    background-color: {c.ELEVATED_BG};
    border-color: {c.BORDER};
}}
QPushButton#DockCornerToggleBtn:checked {{
    background-color: {accent_tint_16};
    border-color: {accent_tint_50};
}}
QPushButton#DockCornerToggleBtn:checked:hover {{
    background-color: {accent_tint_26};
    border-color: {c.ACCENT_PRIMARY};
}}
QFrame#SettingsSidebar {{
    background-color: {c.SURFACE_DEEP};
    border-right: 1px solid {c.BORDER_SUBTLE};
}}
QFrame#SettingsSidebarHeader {{
    background-color: transparent;
    border-bottom: 1px solid {c.BORDER_SUBTLE};
}}
QLabel#SettingsNavGroup {{
    color: {c.TEXT_MUTED};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.7px;
    padding: 8px 10px 3px 10px;
    background: transparent;
}}
QPushButton#SettingsNavBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 6px;
    padding: 8px 10px;
    text-align: left;
    color: {c.TEXT_SECONDARY};
    font-size: 12px;
    font-weight: 500;
}}
QPushButton#SettingsNavBtn:hover {{
    background-color: #222225;
    color: {c.TEXT_PRIMARY};
}}
QPushButton#SettingsNavBtn:checked {{
    background-color: {accent_tint_14};
    border: 1px solid {accent_tint_36};
    border-left: 3px solid {c.ACCENT_PRIMARY};
    color: #FFFFFF;
    font-weight: 600;
}}
QLineEdit#SettingsSearchInput {{
    background-color: #121214;
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: 6px;
    padding: 5px 10px;
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
}}
QLineEdit#SettingsSearchInput:focus {{
    border-color: {c.ACCENT_PRIMARY};
    background-color: #151518;
}}
QFrame#PrefCard {{
    background-color: {c.PANEL_BG};
    border: 1px solid #2F2F33;
    border-radius: 8px;
}}
QFrame#PrefRowDivider {{
    background-color: {c.BORDER_SUBTLE};
    border: none;
    max-height: 1px;
    min-height: 1px;
}}
QLabel#PrefCardTitle {{
    color: {c.TEXT_PRIMARY};
    font-size: 12px;
    font-weight: 700;
}}
QLabel#PrefPageTitle {{
    color: {c.TEXT_PRIMARY};
    font-size: 16px;
    font-weight: 700;
}}
QLabel#PrefPageDesc {{
    color: {c.TEXT_SECONDARY};
    font-size: 11.5px;
}}
QLabel#PrefRowTitle {{
    color: {c.TEXT_PRIMARY};
    font-size: 12px;
    font-weight: 600;
}}
QLabel#PrefRowDesc {{
    color: {c.TEXT_SECONDARY};
    font-size: 11px;
}}
QFrame#ThemeSwatchCard {{
    background-color: #1B1B1E;
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: 7px;
}}
QFrame#ThemeSwatchCard:hover {{
    background-color: #232328;
    border-color: #46464D;
}}
QFrame#ThemeSwatchCard[selected="true"] {{
    background-color: {accent_tint_14};
    border: 1.5px solid {c.ACCENT_PRIMARY};
}}
QPushButton#SettingsActionTile {{
    background-color: #1B1B1E;
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: 7px;
    text-align: left;
    padding: 10px 12px;
    color: {c.TEXT_PRIMARY};
}}
QPushButton#SettingsActionTile:hover {{
    background-color: #252529;
    border-color: {c.ACCENT_PRIMARY};
}}
QPushButton#SettingsActionTile:pressed {{
    background-color: #17171A;
}}
QFrame#TelemetryChip {{
    background-color: #1A1A1D;
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: 6px;
}}
QPushButton#ShortcutFilterChip {{
    background-color: #1B1B1E;
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: 12px;
    padding: 4px 11px;
    color: {c.TEXT_SECONDARY};
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#ShortcutFilterChip:hover {{
    background-color: #26262B;
    color: {c.TEXT_PRIMARY};
    border-color: {c.BORDER};
}}
QPushButton#ShortcutFilterChip:checked {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border-color: {c.ACCENT_PRIMARY};
    color: #FFFFFF;
    font-weight: 600;
}}
QFrame#AboutHeroCard {{
    background-color: #1C1C20;
    border: 1px solid #303036;
    border-top: 2px solid {c.ACCENT_PRIMARY};
    border-radius: 10px;
}}
QFrame#PrefFooter {{
    background-color: {c.CHROME_BAR};
    border-top: 1px solid {c.BORDER_SUBTLE};
}}
QPushButton#NavPillBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 4px 8px;
    color: {c.TEXT_SECONDARY};
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#NavPillBtn:hover {{
    background-color: {c.ELEVATED_BG};
    color: {c.TEXT_PRIMARY};
}}
QPushButton#NavPillBtn:checked {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border-color: {c.ACCENT_PRIMARY};
    color: #FFFFFF;
    font-weight: 600;
}}
QPushButton#PrimaryBtn, QPushButton#AccentBtn {{
    background-color: {c.ACCENT_PRIMARY};
    border: none;
    color: #FFFFFF;
    font-weight: 600;
}}
QPushButton#PrimaryBtn:hover, QPushButton#AccentBtn:hover {{
    background-color: {c.ACCENT_PRIMARY_HOVER};
}}
QPushButton#AIBtn, QPushButton#AiAccentBtn, QPushButton#SuccessBtn, QPushButton#DangerBtn, QPushButton#AccentTapBtn {{
    background-color: {c.ELEVATED_BG};
    border: none;
    color: {c.TEXT_PRIMARY};
    font-weight: 500;
}}
QPushButton#AIBtn:hover, QPushButton#AiAccentBtn:hover, QPushButton#SuccessBtn:hover, QPushButton#DangerBtn:hover, QPushButton#AccentTapBtn:hover {{
    background-color: {c.BORDER};
    color: #FFFFFF;
}}
QPushButton#AccentTapBtn:checked {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border: 1px solid {c.ACCENT_PRIMARY};
    color: #FFFFFF;
    font-weight: 600;
}}
QPushButton#ColorSwatchBtn {{
    border: none;
    border-radius: 3px;
    padding: 0px;
}}
QPushButton#ColorSwatchBtn:hover {{
    border: 1px solid {c.TEXT_PRIMARY};
}}
QToolButton#CollapseHeader, QPushButton#CollapseHeader {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-radius: 4px;
    padding: 6px 12px;
    color: {c.TEXT_PRIMARY};
    font-weight: 600;
    font-size: 12px;
    text-align: left;
}}
QToolButton#CollapseHeader:hover, QPushButton#CollapseHeader:hover {{
    background-color: {c.BORDER};
}}
QLabel#InspectorLabel {{
    color: {c.TEXT_SECONDARY};
    font-size: 12px;
    font-weight: 400;
    background: transparent;
}}
QPushButton#InspectorIconBtn {{
    background-color: {c.ELEVATED_BG};
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 0px;
}}
QPushButton#InspectorIconBtn:hover {{
    background-color: {c.BORDER};
}}
QPushButton#InspectorIconBtn:pressed {{
    border: 1px solid {c.ACCENT_PRIMARY};
}}
QPushButton#InspectorIconBtn:disabled {{
    background-color: {c.PANEL_BG};
    opacity: 0.5;
}}
QFrame#ScrubFieldContainer {{
    background-color: {c.ELEVATED_BG};
    border: 1px solid transparent;
    border-radius: 4px;
}}
QFrame#ScrubFieldContainer:hover {{
    background-color: {c.BORDER};
}}
QFrame#ScrubFieldContainer[focused="true"] {{
    background-color: {c.MAIN_BG};
    border: 1px solid {c.ACCENT_PRIMARY};
}}
QFrame#ScrubFieldContainer[disabledState="true"], QFrame#ScrubFieldContainer:disabled {{
    background-color: {c.PANEL_BG};
}}
QLabel#ScrubPrefix {{
    color: {c.TEXT_SECONDARY};
    font-size: 11px;
    font-weight: 400;
    background: transparent;
}}
QLabel#ScrubPrefix:disabled {{
    color: {c.TEXT_MUTED};
}}
QFrame#ExportHeaderBar {{
    background-color: {c.PANEL_BG};
    border-bottom: 1px solid {c.BORDER_SUBTLE};
}}
QFrame#SegmentedTrack {{
    background-color: {c.MAIN_BG};
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: 5px;
}}
QPushButton#SegmentedTabBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 4px 8px;
    color: {c.TEXT_SECONDARY};
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#SegmentedTabBtn:hover {{
    background-color: {c.ELEVATED_BG};
    color: {c.TEXT_PRIMARY};
}}
QPushButton#SegmentedTabBtn:checked {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border: 1px solid {c.ACCENT_PRIMARY};
    color: #FFFFFF;
    font-weight: 600;
}}
QPushButton#SegmentedTabBtn:disabled {{
    color: {c.TEXT_MUTED};
    background-color: transparent;
    border: 1px solid transparent;
}}
QFrame#MediaFilePill {{
    background-color: {c.ELEVATED_BG};
    border: 1px solid transparent;
    border-radius: 4px;
}}
QFrame#MediaFilePill:hover {{
    background-color: {c.BORDER};
}}
QLabel#MediaFilePillText {{
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
    background: transparent;
}}
QLabel#MediaFilePillText[emptyState="true"] {{
    color: {c.TEXT_MUTED};
}}
QLabel#MediaFilePillBadge {{
    background-color: {c.MAIN_BG};
    border: 1px solid {c.BORDER};
    border-radius: 3px;
    padding: 1px 5px;
    color: {c.TEXT_SECONDARY};
    font-family: {mono_stack};
    font-size: 9px;
    font-weight: 600;
}}
QFrame#AlphaChannelPill {{
    background-color: {c.ELEVATED_BG};
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: 4px;
}}
QLabel#AlphaChannelBadge {{
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
    font-weight: 500;
    background: transparent;
}}
QPushButton#SubFormatCard {{
    background-color: {c.ELEVATED_BG};
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: 6px;
    padding: 10px 10px;
    text-align: left;
    color: {c.TEXT_PRIMARY};
}}
QPushButton#SubFormatCard:hover {{
    background-color: {c.BORDER};
    border-color: #46464D;
}}
QPushButton#SubFormatCard:checked {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border: 1.5px solid {c.ACCENT_PRIMARY};
    color: #FFFFFF;
}}
QLabel#SubFormatCardTitle {{
    color: {c.TEXT_PRIMARY};
    font-family: {mono_stack};
    font-size: 12px;
    font-weight: 700;
    background: transparent;
}}
QLabel#SubFormatCardDesc {{
    color: {c.TEXT_SECONDARY};
    font-size: 10px;
    background: transparent;
}}
QFrame#ExportStickyFooter {{
    background-color: {c.PANEL_BG};
    border-top: 1px solid {c.BORDER_SUBTLE};
}}
QLabel#ExportSummaryLabel {{
    color: {c.TEXT_SECONDARY};
    font-family: {mono_stack};
    font-size: 11px;
    background: transparent;
}}
QFrame#LyricsHeaderToolbar {{
    background-color: {c.PANEL_BG};
}}
QFrame#LyricsFilterBar {{
    background-color: {c.PANEL_BG};
    border-bottom: 1px solid {c.BORDER_SUBTLE};
}}
QPushButton#LyricsSecondaryBtn {{
    background-color: {c.ELEVATED_BG};
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 3px 8px;
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#LyricsSecondaryBtn:hover {{
    background-color: {c.BORDER};
    color: #FFFFFF;
}}
QPushButton#LyricsFilterPill {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 11px;
    padding: 2px 7px;
    color: {c.TEXT_SECONDARY};
    font-family: {mono_stack};
    font-size: 10px;
    font-weight: 500;
}}
QPushButton#LyricsFilterPill:hover {{
    background-color: {c.ELEVATED_BG};
    color: {c.TEXT_PRIMARY};
}}
QPushButton#LyricsFilterPill:checked {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border: 1px solid {c.ACCENT_PRIMARY};
    color: #FFFFFF;
    font-weight: 600;
}}
QLineEdit#LyricsSearchInput {{
    background-color: {c.MAIN_BG};
    border: 1px solid {c.BORDER_SUBTLE};
    border-radius: 4px;
    padding: 2px 6px;
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
}}
QLineEdit#LyricsSearchInput:focus {{
    border: 1px solid {c.ACCENT_PRIMARY};
}}
QListWidget#CaptionCardList {{
    background-color: {c.PANEL_BG};
    border: none;
    outline: none;
}}
QLineEdit#CaptionInlineInput {{
    background-color: {c.MAIN_BG};
    border: 1px solid {c.ACCENT_PRIMARY};
    border-radius: 4px;
    padding: 2px 7px;
    color: {c.TEXT_PRIMARY};
    font-size: 13px;
}}
QLabel#CaptionInlineHint {{
    color: {c.TEXT_SECONDARY};
    font-size: 10px;
    background: transparent;
}}
QFrame#LyricsStickyFooter {{
    background-color: {c.PANEL_BG};
    border-top: 1px solid {c.BORDER_SUBTLE};
}}
QProgressBar#LyricsMiniProgress {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-radius: 2px;
    height: 4px;
}}
QProgressBar#LyricsMiniProgress::chunk {{
    background-color: {c.ACCENT_PRIMARY};
    border-radius: 2px;
}}
QFrame#AiHwMicroBar {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-radius: 4px;
}}
QFrame#AiQueueSection {{
    background-color: {c.PANEL_BG};
    border-top: 1px solid {c.BORDER_SUBTLE};
}}
QLabel#AiQueueTitle {{
    color: {c.TEXT_PRIMARY};
    font-size: 12px;
    font-weight: 600;
    background: transparent;
}}
QListWidget#AiReviewQueueList {{
    background-color: {c.PANEL_BG};
    border: none;
    outline: none;
}}
QFrame#ProofreadingLineCard {{
    background-color: {c.PANEL_BG};
    border: none;
    border-bottom: 1px solid {c.ELEVATED_BG};
    border-left: 2px solid transparent;
}}
QFrame#ProofreadingLineCard:hover {{
    background-color: #202024;
}}
QFrame#ProofreadingLineCard[selected="true"] {{
    background-color: rgba(45, 140, 255, 0.10);
    border-left: 2px solid {c.ACCENT_PRIMARY};
}}
QPushButton#QueueActionBtn {{
    background-color: transparent;
    border: none;
    border-radius: 4px;
    padding: 0px;
}}
QPushButton#QueueActionBtn:hover {{
    background-color: {c.BORDER_SUBTLE};
}}
QSlider#InspectorSlider::groove:horizontal {{
    height: 3px;
    background: {c.BORDER};
    border-radius: 1px;
}}
QSlider#InspectorSlider::sub-page:horizontal {{
    background: {c.ACCENT_PRIMARY};
    border-radius: 1px;
}}
QSlider#InspectorSlider::handle:horizontal {{
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 6px;
    background: #E5E5EA;
    border: 2px solid {c.ACCENT_PRIMARY};
}}
QSlider#InspectorSlider::handle:horizontal:hover {{
    background: #FFFFFF;
}}
QSlider#InspectorSlider::sub-page:horizontal:disabled {{
    background: {c.TEXT_MUTED};
}}
QSlider#InspectorSlider::handle:horizontal:disabled {{
    background: {c.TEXT_MUTED};
    border: 2px solid {c.BORDER};
}}
QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QFontComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-radius: 3px;
    padding: 4px 7px;
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QComboBox:focus, QFontComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {c.ACCENT_PRIMARY};
}}
QSpinBox#ScrubbableSpin, QDoubleSpinBox#ScrubbableSpin {{
    background-color: {c.ELEVATED_BG};
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 3px 6px;
    color: {c.TEXT_PRIMARY};
    font-family: {mono_stack};
    font-size: 11px;
    font-weight: 600;
}}
QSpinBox#ScrubbableSpin:hover, QDoubleSpinBox#ScrubbableSpin:hover {{
    background-color: {c.BORDER};
    color: {c.ACCENT_PRIMARY};
}}
QSpinBox#ScrubbableSpin:focus, QDoubleSpinBox#ScrubbableSpin:focus {{
    background-color: {c.MAIN_BG};
    border: 1px solid {c.ACCENT_PRIMARY};
    color: {c.ACCENT_PRIMARY};
}}
QSpinBox#ScrubbableSpin[scrubbing="true"], QDoubleSpinBox#ScrubbableSpin[scrubbing="true"] {{
    color: {c.ACCENT_PRIMARY};
}}
QSpinBox#ScrubbableSpin[inContainer="true"], QDoubleSpinBox#ScrubbableSpin[inContainer="true"] {{
    background-color: transparent;
    border: none;
    border-radius: 0px;
    padding: 0px 2px;
}}
QSpinBox#ScrubbableSpin[inContainer="true"]:hover, QDoubleSpinBox#ScrubbableSpin[inContainer="true"]:hover,
QSpinBox#ScrubbableSpin[inContainer="true"]:focus, QDoubleSpinBox#ScrubbableSpin[inContainer="true"]:focus {{
    background-color: transparent;
    border: none;
    color: {c.ACCENT_PRIMARY};
}}
QSpinBox#ScrubbableSpin:disabled, QDoubleSpinBox#ScrubbableSpin:disabled {{
    color: {c.TEXT_MUTED};
}}
QSpinBox#ScrubbableSpin::up-button, QSpinBox#ScrubbableSpin::down-button,
QDoubleSpinBox#ScrubbableSpin::up-button, QDoubleSpinBox#ScrubbableSpin::down-button {{
    width: 0px;
    height: 0px;
    border: none;
}}
QLineEdit#MediaFilenameField {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-radius: 3px;
    padding: 4px 7px;
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
}}
QComboBox::drop-down, QFontComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border: none;
    border-top-right-radius: 3px;
    border-bottom-right-radius: 3px;
    background-color: transparent;
}}
QComboBox::drop-down:hover, QFontComboBox::drop-down:hover {{
    background-color: {c.BORDER};
}}
QComboBox::down-arrow, QFontComboBox::down-arrow {{
    image: url("{chevron_down}");
    width: 10px;
    height: 10px;
    border: none;
    background: transparent;
}}
QComboBox QAbstractItemView, QFontComboBox QAbstractItemView, QListView#FontCompleterPopup {{
    background-color: {c.PANEL_BG};
    border: 1px solid {c.BORDER};
    border-radius: 4px;
    selection-background-color: {c.ACCENT_PRIMARY_BG};
    selection-color: #FFFFFF;
    color: {c.TEXT_PRIMARY};
    padding: 3px;
    outline: none;
    font-size: 11px;
}}
QComboBox QAbstractItemView::item, QFontComboBox QAbstractItemView::item, QListView#FontCompleterPopup::item {{
    min-height: 22px;
    padding: 3px 6px;
    border-radius: 3px;
}}
QComboBox QAbstractItemView::item:hover, QFontComboBox QAbstractItemView::item:hover, QListView#FontCompleterPopup::item:hover {{
    background-color: {c.ELEVATED_BG};
}}
QComboBox QAbstractItemView::item:selected, QFontComboBox QAbstractItemView::item:selected, QListView#FontCompleterPopup::item:selected {{
    background-color: {c.ACCENT_PRIMARY_BG};
    color: #FFFFFF;
}}
QTableWidget {{
    background-color: {c.MAIN_BG};
    alternate-background-color: {c.PANEL_BG};
    border: none;
    border-radius: 4px;
    gridline-color: {c.BORDER_SUBTLE};
    selection-background-color: {c.ACCENT_PRIMARY_BG};
    selection-color: #FFFFFF;
    font-size: 11px;
}}
QHeaderView::section {{
    background-color: {c.ELEVATED_BG};
    color: {c.TEXT_SECONDARY};
    padding: 5px 6px;
    border: none;
    border-bottom: 1px solid {c.BORDER};
    font-weight: 600;
    font-size: 11px;
}}
QGroupBox {{
    background-color: transparent;
    border: none;
    border-radius: 0px;
    margin-top: 14px;
    padding: 6px 2px 4px 2px;
    font-weight: 600;
    color: {c.TEXT_SECONDARY};
    font-size: 11px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 2px;
    padding: 0 2px;
    background-color: transparent;
    color: {c.TEXT_SECONDARY};
    font-weight: 600;
}}
QCheckBox {{
    spacing: 7px;
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
    background: transparent;
}}
QCheckBox:disabled {{
    color: {c.TEXT_MUTED};
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1.5px solid {c.TEXT_MUTED};
    border-radius: 3px;
    background-color: {c.MAIN_BG};
}}
QCheckBox::indicator:hover {{
    border-color: {c.ACCENT_PRIMARY};
    background-color: {c.ELEVATED_BG};
}}
QCheckBox::indicator:checked {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border: 1.5px solid {c.ACCENT_PRIMARY};
    image: url("{chk_white}");
}}
QCheckBox::indicator:checked:hover {{
    background-color: {c.ACCENT_PRIMARY_BG};
    border: 1.5px solid {c.ACCENT_BORDER_LIGHT};
    image: url("{chk_white}");
}}
QCheckBox::indicator:disabled {{
    border: 1.5px solid {c.BORDER};
    background-color: {c.PANEL_BG};
}}
QCheckBox::indicator:checked:disabled {{
    background-color: {c.ELEVATED_BG};
    border: 1.5px solid {c.TEXT_MUTED};
    image: url("{chk_disabled}");
}}
QLabel {{
    background: transparent;
}}
QLabel#SectionTitle {{
    color: {c.TEXT_PRIMARY};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.3px;
}}
QLabel#MutedNote {{
    color: {c.TEXT_SECONDARY};
    font-size: 11px;
}}
QLabel#MonoReadout {{
    font-family: {mono_stack};
    color: {c.TEXT_PRIMARY};
    background: {c.ELEVATED_BG};
    border: none;
    border-radius: 3px;
    padding: 2px 6px;
    font-size: 11px;
}}
QMenu {{
    background-color: {c.ELEVATED_BG};
    border: 1px solid {c.BORDER};
    color: {c.TEXT_PRIMARY};
    padding: 4px 10px;
    font-size: 12px;
}}
QMenu::item {{
    padding: 5px 24px 5px 12px;
    border-radius: 2px;
}}
QMenu::indicator {{
    width: 16px;
    height: 16px;
    margin: 0px;
}}
QMenu::indicator:unchecked {{
    image: none;
}}
QMenu::indicator:checked {{
    image: url("{menu_check}");
}}
QMenu::indicator:checked:disabled {{
    image: url("{menu_check_disabled}");
}}
QMenu::item:selected {{
    background-color: {c.ACCENT_PRIMARY};
    color: #FFFFFF;
}}
QMenu::item:disabled {{
    color: {c.TEXT_MUTED};
}}
QMenu::separator {{
    height: 1px;
    background-color: {c.BORDER};
    margin: 4px 8px;
}}
QSlider::groove:horizontal {{
    height: 3px;
    background: {c.BORDER};
    border-radius: 1px;
}}
QSlider::sub-page:horizontal {{
    background: {c.ACCENT_PRIMARY};
    border-radius: 1px;
}}
QSlider::handle:horizontal {{
    background: {c.TEXT_PRIMARY};
    border: 1px solid {c.MAIN_BG};
    width: 10px;
    height: 10px;
    margin: -4px 0;
    border-radius: 5px;
}}
QSlider::handle:horizontal:hover {{
    background: {c.ACCENT_PRIMARY};
    border-color: #FFFFFF;
}}
QFrame#SpeedControlCapsule {{
    background-color: {c.ELEVATED_BG};
    border: none;
    border-radius: 3px;
}}
QPushButton#SpeedValueBtn {{
    background: transparent;
    border: none;
    border-radius: 3px;
    padding: 1px 4px;
    color: {c.TEXT_PRIMARY};
    font-family: {mono_stack};
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#SpeedValueBtn:hover {{
    background-color: {c.BORDER};
}}
QPushButton#SpeedValueBtn[speedModified="true"] {{
    color: {c.ACCENT_PRIMARY};
}}
QPushButton#CompactChipBtn {{
    padding: 3px 4px;
    font-size: 11px;
}}
QProgressBar {{
    background-color: {c.MAIN_BG};
    border: none;
    border-radius: 4px;
    height: 6px;
    text-align: center;
    font-size: 9px;
}}
QProgressBar::chunk {{
    background-color: {c.ACCENT_PRIMARY};
    border-radius: 3px;
}}
QScrollBar:vertical {{
    background: {c.SURFACE_DEEP};
    width: 6px;
    margin: 0px;
}}
QScrollBar::handle:vertical {{
    background: {c.BORDER};
    min-height: 24px;
    border-radius: 3px;
}}
QScrollBar::handle:vertical:hover {{
    background: {c.ACCENT_PRIMARY};
}}
QScrollBar:horizontal {{
    background: {c.SURFACE_DEEP};
    height: 8px;
    margin: 0px;
}}
QScrollBar::handle:horizontal {{
    background: {c.BORDER};
    min-width: 28px;
    border-radius: 4px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {c.ACCENT_PRIMARY};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
    height: 0px;
}}
QStatusBar {{
    background-color: {c.PANEL_BG};
    border-top: 1px solid {c.BORDER_SUBTLE};
    color: {c.TEXT_SECONDARY};
    font-size: 11px;
}}
QMessageBox {{
    background-color: {c.PANEL_BG};
    color: {c.TEXT_PRIMARY};
    border: 1px solid {c.BORDER_SUBTLE};
}}
QMessageBox QLabel#qt_msgbox_label {{
    color: {c.TEXT_PRIMARY};
    font-size: 13px;
    font-weight: 500;
    background: transparent;
    padding-top: 2px;
}}
QMessageBox QLabel#qt_msgbox_informativelabel {{
    color: {c.TEXT_SECONDARY};
    font-size: 12px;
    background: transparent;
}}
QMessageBox QPushButton, QDialogButtonBox QPushButton {{
    min-width: 82px;
    min-height: 28px;
    padding: 5px 14px;
    border-radius: 4px;
    font-size: 12px;
}}
QFrame#StudioDialogHeader {{
    background-color: {c.CHROME_BAR};
    border-bottom: 1px solid {c.BORDER_SUBTLE};
}}
"""

DARK_STUDIO_QSS = build_studio_qss()


def apply_theme_tokens(theme_id: Optional[str] = None) -> ThemeSpec:
    """Activates `theme_id`, updates `StudioColors` in-place, and refreshes `DARK_STUDIO_QSS`."""
    global _ACTIVE_THEME_ID, DARK_STUDIO_QSS
    spec = get_theme(theme_id)
    _ACTIVE_THEME_ID = spec.theme_id

    StudioColors.MAIN_BG = spec.main_bg
    StudioColors.PANEL_BG = spec.panel_bg
    StudioColors.ELEVATED_BG = spec.elevated_bg
    StudioColors.SURFACE_DEEP = spec.surface_deep
    StudioColors.CHROME_BAR = spec.chrome_bar
    StudioColors.BORDER = spec.border
    StudioColors.BORDER_SUBTLE = spec.border_subtle
    StudioColors.TEXT_PRIMARY = spec.text_primary
    StudioColors.TEXT_SECONDARY = spec.text_secondary
    StudioColors.TEXT_MUTED = spec.text_muted

    StudioColors.ACCENT_PRIMARY = spec.accent_primary
    StudioColors.ACCENT_PRIMARY_HOVER = spec.accent_primary_hover
    StudioColors.ACCENT_PRIMARY_BG = spec.accent_primary_bg
    StudioColors.ACCENT_CYAN = spec.accent_cyan
    StudioColors.ACCENT_BORDER_LIGHT = spec.accent_border_light
    StudioColors.ACCENT_BANNER_BG = spec.accent_banner_bg
    StudioColors.ACCENT_BANNER_BORDER = spec.accent_banner_border
    StudioColors.ACCENT_AI = spec.accent_ai
    StudioColors.ACCENT_AI_HOVER = spec.accent_ai_hover
    StudioColors.ACCENT_AI_BG = spec.accent_ai_bg

    StudioColors.SUCCESS = spec.success
    StudioColors.SUCCESS_BG = spec.success_bg
    StudioColors.WARNING = spec.warning
    StudioColors.WARNING_BG = spec.warning_bg
    StudioColors.ERROR = spec.error
    StudioColors.ERROR_BG = spec.error_bg

    DARK_STUDIO_QSS = build_studio_qss(spec.theme_id)
    return spec


class CollapsibleBox(QWidget):
    """Lightweight accordion box so secondary inspector controls stay compact until needed."""

    def __init__(self, title: str = "", expanded: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._title = title
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)

        self.toggle_btn = QPushButton(self)
        self.toggle_btn.setObjectName("CollapseHeader")
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.setMinimumWidth(0)
        self.toggle_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.toggle_btn.toggled.connect(self._on_toggled)

        hb_hdr = QHBoxLayout(self.toggle_btn)
        hb_hdr.setContentsMargins(12, 0, 10, 0)
        hb_hdr.setSpacing(6)
        hb_hdr.addStretch(1)
        self.preview_lbl = QLabel("", self.toggle_btn)
        self.preview_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.preview_lbl.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-size: 11px; font-weight: 400; background: transparent;"
        )
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.preview_lbl.hide()
        hb_hdr.addWidget(self.preview_lbl, 0)

        self.body = QFrame(self)
        self.body.setObjectName("CollapseBody")
        self.body.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(12, 12, 12, 12)
        self.body_layout.setSpacing(8)

        root.addWidget(self.toggle_btn)
        root.addWidget(self.body)
        self.body.setVisible(expanded)
        self._refresh_header()

    def set_title(self, title: str) -> None:
        self._title = title
        self._refresh_header()

    def setTitle(self, title: str) -> None:
        self.set_title(title)

    def title(self) -> str:
        return self._title

    def set_preview_text(self, text: str) -> None:
        clean = str(text or "").strip()
        self.preview_lbl.setText(clean)
        self.preview_lbl.setVisible(bool(clean) and not self.toggle_btn.isChecked())

    def set_expanded(self, expanded: bool) -> None:
        self.toggle_btn.setChecked(expanded)

    def _on_toggled(self, checked: bool) -> None:
        self.body.setVisible(checked)
        if hasattr(self, "preview_lbl"):
            self.preview_lbl.setVisible(bool(self.preview_lbl.text()) and not checked)
        self._refresh_header()

    def _refresh_header(self) -> None:
        prefix = "▾ " if self.toggle_btn.isChecked() else "▸ "
        self.toggle_btn.setText((prefix + self._title).replace("&", "&&"))


class SectionHeader(QWidget):
    """Clean, low-clutter flat section divider header (replaces nested QGroupBoxes)."""

    def __init__(self, title: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 2)
        lay.setSpacing(8)
        self.label = QLabel(title)
        self.label.setObjectName("SectionTitle")
        self.line = QFrame()
        self.line.setFrameShape(QFrame.Shape.HLine)
        self.line.setStyleSheet(f"color: {StudioColors.BORDER_SUBTLE}; background: {StudioColors.BORDER_SUBTLE}; max-height: 1px;")
        lay.addWidget(self.label)
        lay.addWidget(self.line, 1)

    def set_title(self, title: str) -> None:
        self.label.setText(title)


class CompactComboBox(QComboBox):
    """QComboBox with a bounded minimumSizeHint to prevent dock/inspector clipping without triggering Qt's 20ms AdjustToMinimumContentsLength timer."""

    def __init__(self, parent: Optional[QWidget] = None, *, max_min_width: int = 64) -> None:
        super().__init__(parent)
        self._max_min_width = max(32, int(max_min_width))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        sh = super().minimumSizeHint()
        return QSize(min(sh.width(), self._max_min_width), sh.height())


class StudioToggleSwitch(QCheckBox):
    """Modern NLE pill toggle switch subclassing QCheckBox for full signal & test compatibility."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(40, 22)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(40, 22)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(40, 22)

    def hitButton(self, pos: QPoint) -> bool:  # noqa: N802
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        track_rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        radius = track_rect.height() / 2.0
        checked = self.isChecked()
        enabled = self.isEnabled()
        hovered = self.underMouse()

        if not enabled:
            track_fill = QColor("#252528" if checked else "#1A1A1C")
            track_border = QColor("#3A3A3F")
            thumb_fill = QColor("#7A7A82")
        elif checked:
            base = QColor(StudioColors.ACCENT_PRIMARY)
            track_fill = base.lighter(112) if hovered else base
            track_border = QColor(StudioColors.ACCENT_BORDER_LIGHT)
            thumb_fill = QColor("#FFFFFF")
        else:
            track_fill = QColor("#252529" if hovered else "#1B1B1E")
            track_border = QColor("#5E5E66" if hovered else "#46464D")
            thumb_fill = QColor("#EAEAEF" if hovered else "#C2C2C8")

        if self.hasFocus() and enabled:
            track_border = QColor(StudioColors.ACCENT_PRIMARY)
        p.setBrush(track_fill)
        p.setPen(QPen(track_border, 1.15))
        p.drawRoundedRect(track_rect, radius, radius)

        knob_d = track_rect.height() - 4.4
        knob_y = track_rect.y() + 2.2
        knob_x = (
            track_rect.right() - knob_d - 2.4
            if checked
            else track_rect.x() + 2.4
        )
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(thumb_fill)
        p.drawEllipse(QRectF(knob_x, knob_y, knob_d, knob_d))
        p.end()


class SearchableFontComboBox(QFontComboBox):
    """Searchable font combo box that drops down all system fonts and supports substring filtering via typing."""

    fontApplied = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setFontFilters(QFontComboBox.FontFilter.AllFonts)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        completer = QCompleter(self.model(), self)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        popup = completer.popup()
        if popup is not None:
            popup.setObjectName("FontCompleterPopup")
            popup.setMaximumHeight(260)
        self.setCompleter(completer)

        le = self.lineEdit()
        if le is not None:
            le.setClearButtonEnabled(True)
            le.setPlaceholderText("Search font...")
            le.installEventFilter(self)
            le.returnPressed.connect(self._on_edit_committed)
            le.editingFinished.connect(self._on_edit_committed)

        self.textActivated.connect(self._on_item_activated)
        completer.activated.connect(self._on_completer_activated)
        self.editingFinished = self.fontApplied

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        sh = super().minimumSizeHint()
        return QSize(min(sh.width(), 88), sh.height())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.lineEdit():
            if event.type() == QEvent.Type.MouseButtonPress:
                QTimer.singleShot(0, self._show_all_completions)
            elif event.type() == QEvent.Type.FocusIn:
                QTimer.singleShot(0, self.lineEdit().selectAll)
        return super().eventFilter(watched, event)

    def _show_all_completions(self) -> None:
        if self.lineEdit() is not None:
            self.lineEdit().selectAll()
        c = self.completer()
        if c is not None:
            c.setCompletionPrefix("")
            c.complete()

    def _on_item_activated(self, text: str) -> None:
        self.setText(text)
        self.fontApplied.emit(self.text())

    def _on_completer_activated(self, text: str) -> None:
        self.setText(text)
        self.fontApplied.emit(self.text())

    def _on_edit_committed(self) -> None:
        raw = self.currentText().strip()
        if raw:
            self.setText(raw)
        self.fontApplied.emit(self.text())

    def text(self) -> str:
        txt = self.currentText().strip()
        if txt:
            return txt
        family = self.currentFont().family().strip()
        return family or default_karaoke_font_name()

    def setText(self, font_name: str) -> None:
        font_name = str(font_name or "").strip()
        if not font_name:
            return
        was_blocked = self.signalsBlocked()
        self.blockSignals(True)
        try:
            self.setCurrentFont(QFont(font_name))
            if self.currentText().strip() != font_name:
                idx = self.findText(font_name, Qt.MatchFlag.MatchFixedString | Qt.MatchFlag.MatchCaseSensitive)
                if idx < 0:
                    idx = self.findText(font_name, Qt.MatchFlag.MatchFixedString)
                if idx >= 0:
                    self.setCurrentIndex(idx)
                else:
                    self.setEditText(font_name)
        finally:
            self.blockSignals(was_blocked)


class _ScrubbableSpinMixin:
    """Shared Premiere Pro horizontal drag-to-scrub behavior for borderless numeric inputs."""

    def _init_scrub(self) -> None:
        self.setObjectName("ScrubbableSpin")
        self.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setKeyboardTracking(False)
        self._scrub_active = False
        self._scrub_moved = False
        self._scrub_start_x = 0.0
        self._scrub_start_val = 0.0
        self._scrub_container = None
        le = self.lineEdit()
        if le is not None:
            le.setCursor(Qt.CursorShape.SizeHorCursor)
            le.installEventFilter(self)

    def _set_scrub_state(self, active: bool) -> None:
        prev = bool(self.property("scrubbing"))
        if prev != active:
            self.setProperty("scrubbing", active)
            self.style().unpolish(self)
            self.style().polish(self)
        if self._scrub_container is not None:
            self._scrub_container.sync_focus_or_scrub()

    def _scrub_step(self, ev) -> float:
        step = float(self.singleStep() or 1)
        if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            step = max(0.05 if isinstance(self, QDoubleSpinBox) else 1.0, step * 0.25)
        return step

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self.lineEdit() and self.isEnabled():
            et = event.type()
            if et in (QEvent.Type.FocusIn, QEvent.Type.FocusOut, QEvent.Type.Enter, QEvent.Type.Leave):
                if self._scrub_container is not None:
                    self._scrub_container.sync_focus_or_scrub()
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._scrub_active = True
                self._scrub_moved = False
                self._scrub_start_x = float(event.globalPosition().x())
                self._scrub_start_val = float(self.value())
                return True
            if et == QEvent.Type.MouseMove and self._scrub_active:
                dx = float(event.globalPosition().x()) - self._scrub_start_x
                if abs(dx) >= 3.0 or self._scrub_moved:
                    self._scrub_moved = True
                    self._set_scrub_state(True)
                    delta = (dx / 3.0) * self._scrub_step(event)
                    new_val = self._scrub_start_val + delta
                    if isinstance(self, QSpinBox):
                        self.setValue(int(round(new_val)))
                    else:
                        self.setValue(float(new_val))
                    return True
            if et == QEvent.Type.MouseButtonRelease and self._scrub_active:
                was_moved = self._scrub_moved
                self._scrub_active = False
                self._scrub_moved = False
                self._set_scrub_state(False)
                if not was_moved:
                    self.setFocus(Qt.FocusReason.MouseFocusReason)
                    le = self.lineEdit()
                    if le is not None:
                        QTimer.singleShot(0, le.selectAll)
                return True
        return super().eventFilter(watched, event)


class ScrubbableSpinBox(_ScrubbableSpinMixin, QSpinBox):
    """Borderless NLE integer input with ew-resize horizontal scrubbing and click-to-type."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._init_scrub()


class ScrubbableDoubleSpinBox(_ScrubbableSpinMixin, QDoubleSpinBox):
    """Borderless NLE float input with ew-resize horizontal scrubbing and click-to-type."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._init_scrub()


class _LabelScrubFilter(QObject):
    """Allows dragging a parameter QLabel horizontally to scrub its paired spinbox."""

    def __init__(self, label: QLabel, spin: QAbstractSpinBox) -> None:
        super().__init__(label)
        self._label = label
        self._spin = spin
        self._active = False
        self._start_x = 0.0
        self._start_val = 0.0
        label.setCursor(Qt.CursorShape.SizeHorCursor)
        label.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self._label and self._spin.isEnabled():
            et = event.type()
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._active = True
                self._start_x = float(event.globalPosition().x())
                self._start_val = float(self._spin.value())
                return True
            if et == QEvent.Type.MouseMove and self._active:
                dx = float(event.globalPosition().x()) - self._start_x
                step = float(self._spin.singleStep() or 1)
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    step = max(0.05 if isinstance(self._spin, QDoubleSpinBox) else 1.0, step * 0.25)
                new_val = self._start_val + (dx / 3.0) * step
                if isinstance(self._spin, QSpinBox):
                    self._spin.setValue(int(round(new_val)))
                else:
                    self._spin.setValue(float(new_val))
                return True
            if et == QEvent.Type.MouseButtonRelease and self._active:
                self._active = False
                return True
        return super().eventFilter(watched, event)


def bind_scrub_label(label: QLabel, spin: QAbstractSpinBox) -> QLabel:
    """Attaches horizontal scrub behavior (ew-resize cursor) from `label` to `spin`."""
    _LabelScrubFilter(label, spin)
    return label


class InspectorRow(QWidget):
    """Strict NLE 2-column inspector row (`92px` label + `12px` gap + `1fr` control, `28px` min-height)."""

    LABEL_WIDTH = 92
    COLUMN_GAP = 12

    def __init__(
        self,
        label: Optional[QLabel | str],
        control: QWidget,
        *,
        label_width: int = LABEL_WIDTH,
        spacing: int = COLUMN_GAP,
        align_top: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumHeight(28)
        self._control = control
        hl = QHBoxLayout(self)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(spacing)

        if label is None:
            spacer = QWidget()
            spacer.setFixedWidth(label_width)
            spacer.setFixedHeight(1)
            self.label: Optional[QLabel] = None
            hl.addWidget(spacer, 0)
        else:
            lbl = QLabel(label) if isinstance(label, str) else label
            lbl.setObjectName("InspectorLabel")
            lbl.setFixedWidth(label_width)
            lbl.setAlignment(
                Qt.AlignmentFlag.AlignLeft | (Qt.AlignmentFlag.AlignTop if align_top else Qt.AlignmentFlag.AlignVCenter)
            )
            if align_top:
                lbl.setContentsMargins(0, 4, 0, 0)
            self.label = lbl
            hl.addWidget(lbl, 0)

        if control.maximumWidth() < 16777215 or control.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Fixed:
            hl.addWidget(
                control,
                0,
                Qt.AlignmentFlag.AlignLeft | (Qt.AlignmentFlag.AlignTop if align_top else Qt.AlignmentFlag.AlignVCenter),
            )
            hl.addStretch(1)
        else:
            hl.addWidget(control, 1)

        if align_top:
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            self.setMinimumHeight(max(28, control.sizeHint().height()))


class ScrubNumberField(QFrame):
    """28px NLE inline-prefixed numeric container (`#232327`, 4px radius, right-aligned scrubbable value)."""

    def __init__(
        self,
        spin: QAbstractSpinBox,
        prefix_label: Optional[QLabel | str] = None,
        *,
        height: int = 28,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ScrubFieldContainer")
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.spin = spin

        hl = QHBoxLayout(self)
        hl.setContentsMargins(8, 0, 6, 0)
        hl.setSpacing(4)

        self.prefix_label: Optional[QLabel] = None
        if prefix_label is not None:
            plbl = QLabel(prefix_label) if isinstance(prefix_label, str) else prefix_label
            plbl.setObjectName("ScrubPrefix")
            plbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            plbl.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
            bind_scrub_label(plbl, spin)
            self.prefix_label = plbl
            hl.addWidget(plbl, 0)

        spin.setProperty("inContainer", True)
        spin.setMinimumWidth(0)
        spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        spin.style().unpolish(spin)
        spin.style().polish(spin)
        if hasattr(spin, "_scrub_container"):
            spin._scrub_container = self
        spin.installEventFilter(self)
        hl.addWidget(spin, 1)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(56 if self.prefix_label is not None else 44, self.height())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self.spin:
            et = event.type()
            if et == QEvent.Type.EnabledChange:
                self.sync_disabled_state()
            elif et in (QEvent.Type.FocusIn, QEvent.Type.FocusOut, QEvent.Type.Enter, QEvent.Type.Leave):
                self.sync_focus_or_scrub()
        return super().eventFilter(watched, event)

    def sync_disabled_state(self) -> None:
        dis = not self.spin.isEnabled()
        if bool(self.property("disabledState")) != dis:
            self.setProperty("disabledState", dis)
            self.style().unpolish(self)
            self.style().polish(self)
        if self.prefix_label is not None:
            self.prefix_label.setEnabled(not dis)

    def sync_focus_or_scrub(self) -> None:
        focused = self.spin.hasFocus() or (self.spin.lineEdit() is not None and self.spin.lineEdit().hasFocus())
        if bool(self.property("focused")) != bool(focused):
            self.setProperty("focused", bool(focused))
            self.style().unpolish(self)
            self.style().polish(self)


class ColorSwatchPill(QPushButton):
    """Compact 28px Figma/NLE color swatch pill (`[■ label]` or compact stroke swatch)."""

    def __init__(
        self,
        label: Optional[QLabel] = None,
        line_edit: Optional[QLineEdit] = None,
        *,
        compact: bool = False,
        height: int = 28,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ColorSwatchPill")
        self.setFixedHeight(height)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._label_widget = label
        self._color_hex = "#FFFFFF"
        self._compact = compact
        if compact and label is None:
            self.setFixedWidth(34)
        else:
            self.setMinimumWidth(0)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if line_edit is not None:
            self.bind_line_edit(line_edit)

    def bind_line_edit(self, line_edit: QLineEdit) -> None:
        self.set_color(line_edit.text())
        line_edit.textChanged.connect(self.set_color)

    def set_color(self, hex_str: str) -> None:
        c = QColor(str(hex_str or "").strip())
        self._color_hex = c.name().upper() if c.isValid() else "#232327"
        self.setToolTip(self._color_hex if c.isValid() else "")
        self.update()

    def set_label_text(self, text: str) -> None:
        if self._label_widget is not None:
            self._label_widget.setText(text)
        self.update()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        if self._compact and self._label_widget is None:
            return QSize(34, self.height())
        return QSize(48, self.height())

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        enabled = self.isEnabled()
        hovered = enabled and self.underMouse()

        bg = QColor(StudioColors.PANEL_BG if not enabled else (StudioColors.BORDER if hovered else StudioColors.ELEVATED_BG))
        border_col = QColor(StudioColors.ACCENT_PRIMARY if (enabled and hovered) else "transparent")
        p.setBrush(bg)
        p.setPen(QPen(border_col, 1.0) if hovered else Qt.PenStyle.NoPen)
        p.drawRoundedRect(r, 4.0, 4.0)

        swatch_col = QColor(self._color_hex)
        if not swatch_col.isValid():
            swatch_col = QColor("#232327")
        if not enabled:
            swatch_col.setAlpha(110)

        label_text = self._label_widget.text().strip() if self._label_widget is not None else ""
        if label_text:
            sw_x = 6.0
            sw_y = (self.height() - 16.0) * 0.5
            sw_rect = QRectF(sw_x, sw_y, 16.0, 16.0)
            p.setBrush(swatch_col)
            p.setPen(QPen(QColor(255, 255, 255, 45 if enabled else 20), 1.0))
            p.drawRoundedRect(sw_rect, 3.0, 3.0)

            p.setPen(QColor(StudioColors.TEXT_PRIMARY if enabled else StudioColors.TEXT_MUTED))
            font = self.font()
            font.setPixelSize(11 if self._compact else 12)
            p.setFont(font)
            txt_rect = QRectF(sw_x + 21.0, 0.0, max(12.0, self.width() - sw_x - 26.0), float(self.height()))
            elided = p.fontMetrics().elidedText(label_text, Qt.TextElideMode.ElideRight, max(8, int(txt_rect.width())))
            p.drawText(txt_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)
        else:
            sw_w = min(22.0, max(14.0, self.width() - 14.0))
            sw_x = (self.width() - sw_w) * 0.5
            sw_y = (self.height() - 16.0) * 0.5
            sw_rect = QRectF(sw_x, sw_y, sw_w, 16.0)
            p.setBrush(swatch_col)
            p.setPen(QPen(QColor(255, 255, 255, 50 if enabled else 20), 1.0))
            p.drawRoundedRect(sw_rect, 3.0, 3.0)
        p.end()


class SliderNumberInput(QWidget):
    """Horizontal slim `#2D8CFF` slider (`flex: 1`) paired with a fixed `68px` scrubbable numeric input."""

    def __init__(
        self,
        spin: QAbstractSpinBox,
        *,
        spin_width: int = 68,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setFixedHeight(28)
        self.spin = spin
        self._is_double = isinstance(spin, QDoubleSpinBox)
        self._scale = 100.0 if self._is_double else 1.0

        hl = QHBoxLayout(self)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(8)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName("InspectorSlider")
        self.slider.setMinimumWidth(0)
        self.slider.setRange(
            int(round(float(spin.minimum()) * self._scale)),
            int(round(float(spin.maximum()) * self._scale)),
        )
        self.slider.setValue(int(round(float(spin.value()) * self._scale)))
        self.slider.setCursor(Qt.CursorShape.PointingHandCursor)

        self.field = ScrubNumberField(spin)
        self.field.setFixedWidth(spin_width)

        hl.addWidget(self.slider, 1)
        hl.addWidget(self.field, 0)

        self.slider.valueChanged.connect(self._on_slider_changed)
        spin.valueChanged.connect(self._on_spin_changed)
        spin.installEventFilter(self)

    def _on_slider_changed(self, iv: int) -> None:
        self.spin.blockSignals(True)
        try:
            if self._is_double:
                self.spin.setValue(float(iv) / self._scale)
            else:
                self.spin.setValue(int(iv))
        finally:
            self.spin.blockSignals(False)
        self.spin.valueChanged.emit(self.spin.value())

    def _on_spin_changed(self, val) -> None:
        iv = int(round(float(val) * self._scale))
        if self.slider.value() != iv:
            self.slider.blockSignals(True)
            try:
                self.slider.setValue(iv)
            finally:
                self.slider.blockSignals(False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(96, self.height())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self.spin and event.type() == QEvent.Type.EnabledChange:
            self.slider.setEnabled(self.spin.isEnabled())
            self.field.sync_disabled_state()
        return super().eventFilter(watched, event)


class MediaFilePill(QFrame):
    """28px NLE file pill displaying icon + filename/friendly status + extension badge (full path in tooltip)."""

    def __init__(self, kind: str = "film", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("MediaFilePill")
        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._raw_path: str = ""
        self._full_display_text: str = "—"

        hl = QHBoxLayout(self)
        hl.setContentsMargins(8, 0, 6, 0)
        hl.setSpacing(6)

        self.icon_lbl = QLabel()
        self.icon_lbl.setFixedSize(14, 14)
        self.icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon_lbl.setStyleSheet("background: transparent;")
        self._icon_kind = kind

        self.name_lbl = QLabel("—")
        self.name_lbl.setObjectName("MediaFilePillText")
        self.name_lbl.setProperty("emptyState", "true")
        self.name_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.name_lbl.installEventFilter(self)

        self.badge_lbl = QLabel("")
        self.badge_lbl.setObjectName("MediaFilePillBadge")
        self.badge_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.badge_lbl.hide()

        hl.addWidget(self.icon_lbl, 0)
        hl.addWidget(self.name_lbl, 1)
        hl.addWidget(self.badge_lbl, 0)
        self.refresh_icon()

    @property
    def display_text(self) -> str:
        """Canonical filename/status, independent of the available label width."""
        return self._full_display_text

    def refresh_icon(self) -> None:
        pm = make_transport_icon(self._icon_kind).pixmap(14, 14)
        self.icon_lbl.setPixmap(pm)

    @staticmethod
    def _is_internal_cache_stem(clean_path: str) -> bool:
        norm = clean_path.replace("\\", "/").lower()
        name = Path(clean_path).name.lower()
        if "/_studio_cache/" in norm or norm.startswith("_studio_cache/"):
            return True
        if "_instrumental_stem" in name or "_vocal_stem" in name:
            return True
        return False

    def set_file_path(
        self,
        raw_path: str,
        *,
        empty_text: str = "—",
        is_instrumental: bool = False,
        cache_matched_text: str = "",
    ) -> None:
        clean = str(raw_path or "").strip()
        self._raw_path = clean
        self.setToolTip(clean)
        if not clean:
            self._full_display_text = empty_text
            self.name_lbl.setProperty("emptyState", "true")
            self.badge_lbl.hide()
        else:
            p = Path(clean)
            ext = p.suffix.lstrip(".").upper()
            if is_instrumental and self._is_internal_cache_stem(clean) and cache_matched_text:
                self._full_display_text = cache_matched_text
            else:
                self._full_display_text = p.name or clean
            self.name_lbl.setProperty("emptyState", "false")
            if ext:
                self.badge_lbl.setText(ext)
                self.badge_lbl.show()
            else:
                self.badge_lbl.hide()
        self.name_lbl.setAccessibleName(self._full_display_text)
        self.name_lbl.style().unpolish(self.name_lbl)
        self.name_lbl.style().polish(self.name_lbl)
        self._update_elided_text()

    def _update_elided_text(self) -> None:
        avail = max(0, self.name_lbl.contentsRect().width())
        # The extension is already in the badge. Keep the filename's identifying
        # prefix visible instead of spending scarce label width on the suffix.
        elided = self.name_lbl.fontMetrics().elidedText(
            self._full_display_text, Qt.TextElideMode.ElideRight, avail
        )
        if elided != self.name_lbl.text():
            self.name_lbl.setText(elided)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.name_lbl and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._update_elided_text()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_elided_text()


CAPTION_INDEX_ROLE = Qt.ItemDataRole.UserRole + 21
CAPTION_TIME_ROLE = Qt.ItemDataRole.UserRole + 22
CAPTION_START_MS_ROLE = Qt.ItemDataRole.UserRole + 23
CAPTION_ROLE_KEY_ROLE = Qt.ItemDataRole.UserRole + 24
CAPTION_ROLE_LABEL_ROLE = Qt.ItemDataRole.UserRole + 25
CAPTION_STATUS_ROLE = Qt.ItemDataRole.UserRole + 26
CAPTION_STATUS_LABEL_ROLE = Qt.ItemDataRole.UserRole + 27
CAPTION_TEXT_ROLE = Qt.ItemDataRole.UserRole + 28
CAPTION_SLASH_TEXT_ROLE = Qt.ItemDataRole.UserRole + 29


def make_dot_icon(hex_color: str, size: int = 8) -> QIcon:
    """Renders a crisp HiDPI status dot icon for filter pills and vocal tags."""
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(hex_color))
    pad = 1.0
    p.drawEllipse(QRectF(pad, pad, size - 2 * pad, size - 2 * pad))
    p.end()
    icon = QIcon()
    icon.addPixmap(pm)
    return icon


class CaptionCardDelegate(QStyledItemDelegate):
    """Paints Premiere Pro Text/Captions style two-line cards inside CaptionListWidget."""

    _ROLE_DOT_COLORS = {
        "default": "#8E8E93",
        "male": "#38BDF8",
        "female": "#F472B6",
        "chorus": "#FACC15",
    }

    def __init__(self, list_widget: QListWidget) -> None:
        super().__init__(list_widget)
        self._list = list_widget

    @staticmethod
    def tap_btn_rect(row_rect: QRect) -> QRect:
        return QRect(row_rect.right() - 12 - 18, row_rect.top() + 7, 18, 18)

    @staticmethod
    def play_btn_rect(row_rect: QRect) -> QRect:
        return QRect(row_rect.right() - 12 - 18 - 4 - 18, row_rect.top() + 7, 18, 18)

    def _effective_width(self, option: QStyleOptionViewItem) -> int:
        if option.rect.width() > 40:
            return option.rect.width()
        vw = self._list.viewport().width()
        return vw if vw > 40 else 280

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:  # noqa: N802
        w = self._effective_width(option)
        lid = str(index.data(Qt.ItemDataRole.UserRole) or "")
        editing_lid = getattr(self._list, "_editing_line_id", None)
        if editing_lid and lid == editing_lid:
            return QSize(w, 84)
        text = str(index.data(CAPTION_TEXT_ROLE) or "")
        f_body = QFont(ui_font_family().split(",")[0].strip().strip('"'))
        f_body.setPixelSize(13)
        fm = QFontMetrics(f_body)
        avail_w = max(80, w - 24)
        br = fm.boundingRect(QRect(0, 0, avail_w, 1200), Qt.TextFlag.TextWordWrap, text or " ")
        line_count = max(1, int(round(br.height() / max(1, fm.height()))))
        body_h = max(br.height(), int(round(fm.height() * 1.38 * line_count)))
        return QSize(w, max(54, 8 + 18 + 4 + body_h + 9))

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:  # noqa: N802
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(option.rect)
        is_sel = bool(option.state & QStyle.StateFlag.State_Selected)
        hover_row = getattr(self._list, "_hover_row", -1)
        is_hover = (index.row() == hover_row) or bool(option.state & QStyle.StateFlag.State_MouseOver)

        # Row background + selection accent
        if is_sel:
            painter.fillRect(r, QColor(45, 140, 255, 31))
            painter.fillRect(QRectF(r.left(), r.top(), 2.0, max(1.0, r.height() - 1.0)), QColor(StudioColors.ACCENT_PRIMARY))
        elif is_hover:
            painter.fillRect(r, QColor(StudioColors.ELEVATED_BG))
        else:
            painter.fillRect(r, QColor(StudioColors.PANEL_BG))

        # Subtle horizontal divider only
        painter.setPen(QPen(QColor(StudioColors.ELEVATED_BG), 1.0))
        painter.drawLine(QPointF(r.left(), r.bottom() - 0.5), QPointF(r.right(), r.bottom() - 0.5))

        left_x = r.left() + 12.0
        right_x = r.right() - 12.0
        meta_top = r.top() + 8.0
        meta_h = 18.0
        meta_cy = meta_top + meta_h / 2.0

        f_mono = QFont(default_mono_font_name())
        f_mono.setPixelSize(11)
        fm_mono = QFontMetrics(f_mono)

        f_ui_sm = QFont()
        f_ui_sm.setPixelSize(10)
        fm_ui_sm = QFontMetrics(f_ui_sm)

        # Right side: hover quick actions & proofreading status
        hover_action = getattr(self._list, "_hover_action", None)
        if is_hover:
            play_r = QRectF(self.play_btn_rect(option.rect))
            tap_r = QRectF(self.tap_btn_rect(option.rect))
            for act_name, act_rect, icon_kind in (
                ("play", play_r, "play_sm"),
                ("tap", tap_r, "timing"),
            ):
                painter.setPen(Qt.PenStyle.NoPen)
                if hover_action == act_name:
                    painter.setBrush(QColor(StudioColors.ACCENT_PRIMARY_BG))
                else:
                    painter.setBrush(QColor(StudioColors.BORDER))
                painter.drawRoundedRect(act_rect, 4.0, 4.0)
                pm = make_transport_icon(icon_kind).pixmap(12, 12)
                painter.drawPixmap(
                    int(round(act_rect.center().x() - 6)),
                    int(round(act_rect.center().y() - 6)),
                    pm,
                )
            right_cursor = play_r.left() - 6.0
        else:
            right_cursor = right_x

        status_key = str(index.data(CAPTION_STATUS_ROLE) or "verified")
        status_label = str(index.data(CAPTION_STATUS_LABEL_ROLE) or "")
        if status_key == "low_confidence":
            painter.setFont(f_ui_sm)
            txt_w = fm_ui_sm.horizontalAdvance(status_label)
            pill_w = txt_w + 18.0
            pill_r = QRectF(max(left_x + 40.0, right_cursor - pill_w), meta_top + 1.0, pill_w, 16.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(239, 68, 68, 38))
            painter.drawRoundedRect(pill_r, 3.0, 3.0)
            painter.setBrush(QColor("#EF4444"))
            painter.drawEllipse(QRectF(pill_r.left() + 5.0, meta_cy - 2.5, 5.0, 5.0))
            painter.setPen(QColor("#EF4444"))
            painter.drawText(
                QRectF(pill_r.left() + 13.0, pill_r.top(), txt_w + 2.0, pill_r.height()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                status_label,
            )
            right_cursor = pill_r.left() - 6.0
        elif status_key == "needs_review":
            painter.setFont(f_ui_sm)
            txt_w = fm_ui_sm.horizontalAdvance(status_label)
            need_w = txt_w + 10.0
            if right_cursor - need_w > left_x + 80.0:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#F59E0B"))
                dot_x = right_cursor - need_w
                painter.drawEllipse(QRectF(dot_x, meta_cy - 2.5, 5.0, 5.0))
                painter.setPen(QColor("#F59E0B"))
                painter.drawText(
                    QRectF(dot_x + 8.0, meta_top, txt_w + 2.0, meta_h),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    status_label,
                )
                right_cursor = dot_x - 6.0
        else:
            painter.setFont(f_mono)
            chk_w = fm_mono.horizontalAdvance("✓") + 2.0
            painter.setPen(QColor(StudioColors.TEXT_MUTED))
            painter.drawText(
                QRectF(right_cursor - chk_w, meta_top, chk_w, meta_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                "✓",
            )
            right_cursor -= chk_w + 6.0

        # Left side: #01 + untruncated timecode range + compact voice pill
        raw_idx = int(index.data(CAPTION_INDEX_ROLE) or 0)
        idx_str = f"#{raw_idx + 1:02d}"
        painter.setFont(f_mono)
        idx_w = float(fm_mono.horizontalAdvance(idx_str))
        painter.setPen(QColor(StudioColors.TEXT_MUTED))
        painter.drawText(
            QRectF(left_x, meta_top, idx_w + 2.0, meta_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            idx_str,
        )
        cur_x = left_x + idx_w + 6.0

        tc_str = str(index.data(CAPTION_TIME_ROLE) or "")
        tc_w = float(fm_mono.horizontalAdvance(tc_str))
        painter.setPen(QColor(StudioColors.TEXT_SECONDARY))
        painter.drawText(
            QRectF(cur_x, meta_top, tc_w + 2.0, meta_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            tc_str,
        )
        cur_x += tc_w + 7.0

        role_key = str(index.data(CAPTION_ROLE_KEY_ROLE) or "default")
        role_lbl = str(index.data(CAPTION_ROLE_LABEL_ROLE) or "")
        if role_lbl:
            painter.setFont(f_ui_sm)
            rl_w = float(fm_ui_sm.horizontalAdvance(role_lbl))
            pill_w = rl_w + 17.0
            if cur_x + pill_w <= right_cursor:
                rp_rect = QRectF(cur_x, meta_top + 1.0, pill_w, 16.0)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(StudioColors.BORDER if is_hover else StudioColors.ELEVATED_BG))
                painter.drawRoundedRect(rp_rect, 3.0, 3.0)
                dot_hex = self._ROLE_DOT_COLORS.get(role_key, "#8E8E93")
                painter.setBrush(QColor(dot_hex))
                painter.drawEllipse(QRectF(rp_rect.left() + 5.0, meta_cy - 2.5, 5.0, 5.0))
                painter.setPen(QColor(StudioColors.TEXT_SECONDARY))
                painter.drawText(
                    QRectF(rp_rect.left() + 13.0, rp_rect.top(), rl_w + 2.0, rp_rect.height()),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    role_lbl,
                )

        # Line 2: Full-width lyrics content (suppressed while inline editor overlays this card)
        lid = str(index.data(Qt.ItemDataRole.UserRole) or "")
        editing_lid = getattr(self._list, "_editing_line_id", None)
        if not (editing_lid and lid == editing_lid):
            lyric_text = str(index.data(CAPTION_TEXT_ROLE) or "")
            f_body = QFont(painter.font())
            f_body.setPixelSize(13)
            painter.setFont(f_body)
            painter.setPen(QColor(StudioColors.TEXT_PRIMARY))
            body_rect = QRectF(
                left_x,
                r.top() + 30.0,
                max(40.0, right_x - left_x),
                max(18.0, r.bottom() - (r.top() + 30.0) - 7.0),
            )
            painter.drawText(body_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, lyric_text)

        painter.restore()


class CaptionListWidget(QListWidget):
    """Virtualizable Premiere-style Captions list with hover quick-actions and inline double-click edit."""

    rowActivated = Signal(int)
    playLineRequested = Signal(str)
    tapLineRequested = Signal(str)
    inlineEditCommitted = Signal(str, str)
    inlineEditCancelled = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("CaptionCardList")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)

        self._hover_row: int = -1
        self._hover_action: Optional[str] = None
        self._editing_line_id: Optional[str] = None
        self._cancelling_inline: bool = False
        self._inline_hint_text: str = "Enter 保存 · Esc 取消"

        self._delegate = CaptionCardDelegate(self)
        self.setItemDelegate(self._delegate)

        self.inline_edit_wrap = QFrame(self.viewport())
        self.inline_edit_wrap.setStyleSheet("background: transparent; border: none;")
        ew_l = QVBoxLayout(self.inline_edit_wrap)
        ew_l.setContentsMargins(0, 0, 0, 0)
        ew_l.setSpacing(3)
        self.inline_edit_input = QLineEdit(self.inline_edit_wrap)
        self.inline_edit_input.setObjectName("CaptionInlineInput")
        self.inline_edit_input.setFixedHeight(26)
        self.inline_edit_hint = QLabel(self._inline_hint_text, self.inline_edit_wrap)
        self.inline_edit_hint.setObjectName("CaptionInlineHint")
        ew_l.addWidget(self.inline_edit_input)
        ew_l.addWidget(self.inline_edit_hint)
        self.inline_edit_wrap.hide()

        self.inline_edit_input.returnPressed.connect(self._commit_inline_edit)
        self.inline_edit_input.installEventFilter(self)

        self.itemClicked.connect(self._on_item_clicked)
        self.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.verticalScrollBar().valueChanged.connect(lambda _v: self._reposition_inline_editor())

    def rowCount(self) -> int:  # noqa: N802
        return self.count()

    def selectRow(self, row: int) -> None:  # noqa: N802
        self.setCurrentRow(row)

    def set_inline_hint_text(self, text: str) -> None:
        self._inline_hint_text = text
        self.inline_edit_hint.setText(text)

    def is_inline_editing(self) -> bool:
        return self._editing_line_id is not None and self.inline_edit_wrap.isVisible()

    def start_inline_edit(self, row: Optional[int] = None) -> bool:
        target_row = self.currentRow() if row is None else int(row)
        if target_row < 0 or target_row >= self.count():
            return False
        it = self.item(target_row)
        if it is None:
            return False
        lid = str(it.data(Qt.ItemDataRole.UserRole) or "")
        if not lid:
            return False
        plain_txt = str(it.data(CAPTION_TEXT_ROLE) or "").replace("/", "")
        self.setCurrentRow(target_row)
        self._cancelling_inline = False
        self._editing_line_id = lid
        self.doItemsLayout()
        self.scrollToItem(it)
        self.inline_edit_input.setText(plain_txt)
        self.inline_edit_wrap.show()
        self._reposition_inline_editor()
        self.inline_edit_input.setFocus()
        self.inline_edit_input.selectAll()
        self.viewport().update()
        return True

    def _reposition_inline_editor(self) -> None:
        if not self._editing_line_id or not self.inline_edit_wrap.isVisible():
            return
        for r in range(self.count()):
            it = self.item(r)
            if it is not None and str(it.data(Qt.ItemDataRole.UserRole) or "") == self._editing_line_id:
                vr = self.visualItemRect(it)
                if vr.isValid() and vr.bottom() >= 0 and vr.top() <= self.viewport().height():
                    self.inline_edit_wrap.setGeometry(
                        vr.left() + 10,
                        vr.top() + 29,
                        max(80, vr.width() - 20),
                        max(46, vr.height() - 34),
                    )
                    self.inline_edit_wrap.raise_()
                else:
                    self.inline_edit_wrap.hide()
                return
        self.cancel_inline_edit()

    def _commit_inline_edit(self) -> None:
        if not self._editing_line_id:
            return
        lid = self._editing_line_id
        txt = self.inline_edit_input.text().strip()
        self._editing_line_id = None
        self.inline_edit_wrap.hide()
        self.doItemsLayout()
        self.viewport().update()
        if txt:
            self.inlineEditCommitted.emit(lid, txt)

    def cancel_inline_edit(self) -> None:
        if self._editing_line_id is None and not self.inline_edit_wrap.isVisible():
            return
        self._editing_line_id = None
        self.inline_edit_wrap.hide()
        self.doItemsLayout()
        self.viewport().update()
        self.inlineEditCancelled.emit()

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        r = self.row(item)
        if r >= 0:
            self.rowActivated.emit(r)

    def _on_item_double_clicked(self, item: QListWidgetItem) -> None:
        r = self.row(item)
        if r >= 0:
            self.start_inline_edit(r)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self.inline_edit_input:
            if event.type() == QEvent.Type.KeyPress:
                if event.key() == Qt.Key.Key_Escape:
                    self._cancelling_inline = True
                    try:
                        self.cancel_inline_edit()
                        self.setFocus()
                    finally:
                        self._cancelling_inline = False
                    return True
            elif event.type() == QEvent.Type.FocusOut and not self._cancelling_inline:
                reason = event.reason()
                if reason not in (Qt.FocusReason.ActiveWindowFocusReason, Qt.FocusReason.PopupFocusReason):
                    self._commit_inline_edit()
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.currentRow() >= 0:
            if self.start_inline_edit(self.currentRow()):
                event.accept()
                return
        super().keyPressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position().toPoint()
        idx = self.indexAt(pos)
        new_row = idx.row() if idx.isValid() else -1
        new_action: Optional[str] = None
        if new_row >= 0:
            vr = self.visualRect(idx)
            if CaptionCardDelegate.play_btn_rect(vr).contains(pos):
                new_action = "play"
            elif CaptionCardDelegate.tap_btn_rect(vr).contains(pos):
                new_action = "tap"
        if new_row != self._hover_row or new_action != self._hover_action:
            self._hover_row = new_row
            self._hover_action = new_action
            self.setCursor(Qt.CursorShape.PointingHandCursor if new_action else Qt.CursorShape.ArrowCursor)
            self.viewport().update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            idx = self.indexAt(pos)
            if idx.isValid():
                vr = self.visualRect(idx)
                lid = str(idx.data(Qt.ItemDataRole.UserRole) or "")
                if lid and CaptionCardDelegate.play_btn_rect(vr).contains(pos):
                    self.setCurrentRow(idx.row())
                    self.playLineRequested.emit(lid)
                    event.accept()
                    return
                if lid and CaptionCardDelegate.tap_btn_rect(vr).contains(pos):
                    self.setCurrentRow(idx.row())
                    self.tapLineRequested.emit(lid)
                    event.accept()
                    return
        super().mousePressEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover_row != -1 or self._hover_action is not None:
            self._hover_row = -1
            self._hover_action = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.viewport().update()
        super().leaveEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.doItemsLayout()
        self._reposition_inline_editor()


def format_ms_to_timecode(ms: int) -> str:
    """Formats milliseconds as compact `MM:SS.cc` NLE timecode."""
    safe_ms = max(0, int(ms))
    total_sec, rem_ms = divmod(safe_ms, 1000)
    mins, secs = divmod(total_sec, 60)
    centis = rem_ms // 10
    return f"{mins:02d}:{secs:02d}.{centis:02d}"


AI_QUEUE_STATUS_ROLE = Qt.ItemDataRole.UserRole + 31
AI_QUEUE_LINE_IDX_ROLE = Qt.ItemDataRole.UserRole + 32
AI_QUEUE_WORD_ROLE = Qt.ItemDataRole.UserRole + 33
AI_QUEUE_TIME_ROLE = Qt.ItemDataRole.UserRole + 34
AI_QUEUE_CONF_PCT_ROLE = Qt.ItemDataRole.UserRole + 35
AI_QUEUE_IS_EMPTY_ROLE = Qt.ItemDataRole.UserRole + 36


class AiReviewQueueDelegate(QStyledItemDelegate):
    """Paints sleek 32px NLE QA queue rows (status dot + #line + word | MM:SS.cc | conf% + hover play)."""

    def __init__(self, list_widget: QListWidget) -> None:
        super().__init__(list_widget)
        self._list = list_widget

    @staticmethod
    def play_btn_rect(row_rect: QRect) -> QRect:
        return QRect(row_rect.right() - 12 - 18, row_rect.top() + (row_rect.height() - 18) // 2, 18, 18)

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:  # noqa: N802
        w = option.rect.width() if option.rect.width() > 40 else (self._list.viewport().width() or 260)
        if bool(index.data(AI_QUEUE_IS_EMPTY_ROLE)):
            return QSize(w, 44)
        hint = index.data(Qt.ItemDataRole.SizeHintRole)
        if isinstance(hint, QSize) and hint.height() > 32:
            return QSize(w, hint.height())
        return QSize(w, 32)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:  # noqa: N802
        if not bool(index.data(AI_QUEUE_IS_EMPTY_ROLE)) and self._list.indexWidget(index) is not None:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(option.rect)

        if bool(index.data(AI_QUEUE_IS_EMPTY_ROLE)):
            painter.fillRect(r, QColor(StudioColors.PANEL_BG))
            painter.setPen(QColor(StudioColors.TEXT_MUTED))
            f_empty = QFont(painter.font())
            f_empty.setPixelSize(11)
            painter.setFont(f_empty)
            painter.drawText(
                r.adjusted(12.0, 0.0, -12.0, 0.0),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                str(index.data(Qt.ItemDataRole.DisplayRole) or ""),
            )
            painter.restore()
            return

        is_sel = bool(option.state & QStyle.StateFlag.State_Selected)
        hover_row = getattr(self._list, "_hover_row", -1)
        is_hover = (index.row() == hover_row) or bool(option.state & QStyle.StateFlag.State_MouseOver)

        if is_sel:
            painter.fillRect(r, QColor(45, 140, 255, 31))
            painter.fillRect(QRectF(r.left(), r.top(), 2.0, max(1.0, r.height() - 1.0)), QColor(StudioColors.ACCENT_PRIMARY))
        elif is_hover:
            painter.fillRect(r, QColor(StudioColors.ELEVATED_BG))
        else:
            painter.fillRect(r, QColor(StudioColors.PANEL_BG))

        painter.setPen(QPen(QColor(StudioColors.ELEVATED_BG), 1.0))
        painter.drawLine(QPointF(r.left(), r.bottom() - 0.5), QPointF(r.right(), r.bottom() - 0.5))

        left_x = r.left() + 12.0
        right_x = r.right() - 12.0
        cy = r.top() + r.height() / 2.0

        f_mono = QFont(default_mono_font_name())
        f_mono.setPixelSize(11)
        fm_mono = QFontMetrics(f_mono)

        status = str(index.data(AI_QUEUE_STATUS_ROLE) or "needs_review")
        is_low = status == "low_confidence"
        dot_col = QColor("#EF4444" if is_low else "#F59E0B")
        pill_bg = QColor(239, 68, 68, 38) if is_low else QColor(245, 158, 11, 34)
        pill_fg = QColor("#EF4444" if is_low else "#F59E0B")

        # Hover play button on far right
        right_cursor = right_x
        if is_hover:
            play_r = QRectF(self.play_btn_rect(option.rect))
            painter.setPen(Qt.PenStyle.NoPen)
            hover_act = getattr(self._list, "_hover_action", None)
            painter.setBrush(QColor(StudioColors.ACCENT_PRIMARY_BG if hover_act == "play" else StudioColors.BORDER))
            painter.drawRoundedRect(play_r, 4.0, 4.0)
            pm = make_transport_icon("play_sm").pixmap(12, 12)
            painter.drawPixmap(
                int(round(play_r.center().x() - 6)),
                int(round(play_r.center().y() - 6)),
                pm,
            )
            right_cursor = play_r.left() - 6.0

        # Confidence percentage pill
        pct_val = int(index.data(AI_QUEUE_CONF_PCT_ROLE) or 0)
        pct_str = f"{pct_val}%"
        painter.setFont(f_mono)
        pct_w = float(fm_mono.horizontalAdvance(pct_str)) + 10.0
        pct_r = QRectF(right_cursor - pct_w, cy - 9.0, pct_w, 18.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(pill_bg)
        painter.drawRoundedRect(pct_r, 3.0, 3.0)
        painter.setPen(pill_fg)
        painter.drawText(pct_r, Qt.AlignmentFlag.AlignCenter, pct_str)
        right_cursor = pct_r.left() - 10.0

        # Formatted NLE timecode (MM:SS.cc)
        tc_str = str(index.data(AI_QUEUE_TIME_ROLE) or "00:00.00")
        tc_w = float(fm_mono.horizontalAdvance(tc_str))
        tc_r = QRectF(max(left_x + 48.0, right_cursor - tc_w), r.top(), tc_w + 2.0, r.height())
        painter.setPen(QColor(StudioColors.TEXT_SECONDARY))
        painter.drawText(tc_r, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tc_str)
        right_cursor = tc_r.left() - 10.0

        # Left: 6px dot + #line + target word
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_col)
        painter.drawEllipse(QRectF(left_x, cy - 3.0, 6.0, 6.0))
        cur_x = left_x + 12.0

        line_idx = int(index.data(AI_QUEUE_LINE_IDX_ROLE) or 0)
        idx_str = f"#{line_idx + 1:02d}"
        idx_w = float(fm_mono.horizontalAdvance(idx_str))
        painter.setPen(QColor(StudioColors.TEXT_MUTED))
        painter.drawText(QRectF(cur_x, r.top(), idx_w + 2.0, r.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, idx_str)
        cur_x += idx_w + 8.0

        word_str = str(index.data(AI_QUEUE_WORD_ROLE) or "")
        f_word = QFont(painter.font())
        f_word.setPixelSize(12)
        f_word.setWeight(QFont.Weight.Medium)
        painter.setFont(f_word)
        fm_word = QFontMetrics(f_word)
        avail_w = max(20.0, right_cursor - cur_x)
        elided_word = fm_word.elidedText(word_str, Qt.TextElideMode.ElideRight, int(avail_w))
        painter.setPen(QColor(StudioColors.TEXT_PRIMARY))
        painter.drawText(QRectF(cur_x, r.top(), avail_w, r.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided_word)

        painter.restore()


class AiReviewQueueListWidget(QListWidget):
    """Scrollable NLE QA queue list with hover play preview and clean tabular rendering."""

    playWordRequested = Signal(object)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("AiReviewQueueList")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self._hover_row: int = -1
        self._hover_action: Optional[str] = None
        self._delegate = AiReviewQueueDelegate(self)
        self.setItemDelegate(self._delegate)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position().toPoint()
        idx = self.indexAt(pos)
        new_row = idx.row() if (idx.isValid() and not bool(idx.data(AI_QUEUE_IS_EMPTY_ROLE))) else -1
        new_action: Optional[str] = None
        if new_row >= 0:
            vr = self.visualRect(idx)
            if AiReviewQueueDelegate.play_btn_rect(vr).contains(pos):
                new_action = "play"
        if new_row != self._hover_row or new_action != self._hover_action:
            self._hover_row = new_row
            self._hover_action = new_action
            self.setCursor(Qt.CursorShape.PointingHandCursor if new_action else Qt.CursorShape.ArrowCursor)
            self.viewport().update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            idx = self.indexAt(pos)
            if idx.isValid() and not bool(idx.data(AI_QUEUE_IS_EMPTY_ROLE)):
                vr = self.visualRect(idx)
                if AiReviewQueueDelegate.play_btn_rect(vr).contains(pos):
                    self.setCurrentRow(idx.row())
                    payload = idx.data(Qt.ItemDataRole.UserRole)
                    if payload:
                        self.playWordRequested.emit(payload)
                    event.accept()
                    return
        super().mousePressEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover_row != -1 or self._hover_action is not None:
            self._hover_row = -1
            self._hover_action = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.viewport().update()
        super().leaveEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        vp_w = max(160, self.viewport().width())
        for r in range(self.count()):
            it = self.item(r)
            if it is None:
                continue
            w = self.itemWidget(it)
            if w is not None and hasattr(w, "height_for_width"):
                it.setSizeHint(QSize(vp_w, w.height_for_width(vp_w)))


class InteractiveLyricLineLabel(QWidget):
    """Paints a full lyric line with inline word-level confidence highlights, tooltips, and click-to-seek."""

    wordClicked = Signal(str, str, int)  # line_id, token_id, start_ms

    def __init__(
        self,
        line_id: str,
        tokens: List[dict],
        *,
        tooltip_fmt: str = "{tc} · 置信度 {pct}%",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self._line_id = str(line_id)
        self._tokens = list(tokens or [])
        self._tooltip_fmt = tooltip_fmt
        self._word_boxes: List[Tuple[QRectF, dict]] = []
        self._hover_idx: int = -1
        self._cached_w: int = -1
        self._cached_h: int = 24
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def _build_font(self) -> QFont:
        f = QFont(self.font())
        f.setPixelSize(13)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.26)
        return f

    def _layout_tokens(self, max_width: int) -> int:
        w_lim = max(80, int(max_width))
        f = self._build_font()
        fm = QFontMetrics(f)
        line_h = max(21, int(round(fm.height() * 1.6)))
        cur_x = 0.0
        cur_y = 0.0
        boxes: List[Tuple[QRectF, dict]] = []

        for tk in self._tokens:
            txt = str(tk.get("text") or "")
            if not txt:
                continue
            status = str(tk.get("status") or "verified")
            is_low = status == "low_confidence"
            is_pend = status == "needs_review"
            pad_x = 3.0 if is_low else (2.0 if is_pend else 0.0)
            txt_w = float(fm.horizontalAdvance(txt))
            box_w = txt_w + 2.0 * pad_x
            if cur_x > 0.0 and cur_x + box_w > float(w_lim):
                cur_x = 0.0
                cur_y += float(line_h)
            boxes.append((QRectF(cur_x, cur_y, box_w, float(line_h - 2)), tk))
            cur_x += box_w + (2.0 if (is_low or is_pend) else 0.0)

        self._word_boxes = boxes
        self._cached_w = w_lim
        self._cached_h = max(line_h, int(math.ceil(cur_y + line_h)))
        return self._cached_h

    def height_for_width(self, width: int) -> int:
        if width != self._cached_w:
            return self._layout_tokens(width)
        return self._cached_h

    def sizeHint(self) -> QSize:  # noqa: N802
        w = self.width() if self.width() > 40 else 240
        return QSize(w, self.height_for_width(w))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        h = self._layout_tokens(self.width())
        if self.minimumHeight() != h or self.maximumHeight() != h:
            self.setFixedHeight(h)

    def paintEvent(self, event) -> None:  # noqa: N802
        if self._cached_w != max(80, self.width()):
            self._layout_tokens(self.width())
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        f = self._build_font()
        p.setFont(f)

        for idx, (rect, tk) in enumerate(self._word_boxes):
            txt = str(tk.get("text") or "")
            status = str(tk.get("status") or "verified")
            hovered = idx == self._hover_idx

            if status == "low_confidence":
                bg_alpha = 78 if hovered else 56
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(239, 68, 68, bg_alpha))
                p.drawRoundedRect(rect, 3.0, 3.0)
                p.setPen(QPen(QColor("#EF4444"), 2.0))
                p.drawLine(QPointF(rect.left() + 1.0, rect.bottom() - 1.0), QPointF(rect.right() - 1.0, rect.bottom() - 1.0))
                p.setPen(QColor("#FCA5A5"))
                p.drawText(rect.adjusted(3.0, 0.0, -3.0, -1.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, txt)
            elif status == "needs_review":
                bg_alpha = 52 if hovered else 31
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(245, 158, 11, bg_alpha))
                p.drawRoundedRect(rect, 2.0, 2.0)
                p.setPen(QPen(QColor("#F59E0B"), 2.0))
                p.drawLine(QPointF(rect.left() + 1.0, rect.bottom() - 1.0), QPointF(rect.right() - 1.0, rect.bottom() - 1.0))
                p.setPen(QColor("#FDE68A" if hovered else "#E5E5EA"))
                p.drawText(rect.adjusted(2.0, 0.0, -2.0, -1.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, txt)
            else:
                p.setPen(QColor("#D1D1D6"))
                p.drawText(rect.adjusted(0.0, 0.0, 0.0, -1.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, txt)

        p.end()

    def _hit_test_word(self, pos: QPointF) -> int:
        for idx, (rect, tk) in enumerate(self._word_boxes):
            if rect.contains(pos) and str(tk.get("status") or "verified") in ("needs_review", "low_confidence"):
                return idx
        return -1

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        idx = self._hit_test_word(event.position())
        if idx != self._hover_idx:
            self._hover_idx = idx
            self.setCursor(Qt.CursorShape.PointingHandCursor if idx >= 0 else Qt.CursorShape.ArrowCursor)
            self.update()
        if idx >= 0:
            tk = self._word_boxes[idx][1]
            tc = format_ms_to_timecode(int(tk.get("start_ms", 0)))
            pct = max(0, min(100, int(round(float(tk.get("confidence", 0.0)) * 100.0))))
            tip = self._tooltip_fmt.format(tc=tc, pct=pct)
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_test_word(event.position())
            if idx >= 0:
                tk = self._word_boxes[idx][1]
                self.wordClicked.emit(
                    self._line_id,
                    str(tk.get("token_id") or ""),
                    int(tk.get("start_ms", 0)),
                )
                event.accept()
                return
        super().mousePressEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        QToolTip.hideText()
        super().leaveEvent(event)


class ProofreadingLineCard(QFrame):
    """Contextual line-grouped QA card (Line 1: #idx + timecode + issue pill + ▶/↻/✓; Line 2: highlighted words)."""

    playLineRequested = Signal(str)
    realignLineRequested = Signal(str)
    verifyLineRequested = Signal(str)
    wordClicked = Signal(str, str, int)
    cardSelected = Signal(str)

    def __init__(
        self,
        line_idx: int,
        line: dict,
        *,
        issue_summary_text: str,
        has_low_conf: bool,
        tip_play: str = "",
        tip_realign: str = "",
        tip_verify: str = "",
        word_tooltip_fmt: str = "{tc} · 置信度 {pct}%",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ProofreadingLineCard")
        self.setProperty("selected", "false")
        self._line_id = str(line.get("line_id") or "")
        self._start_ms = int(line.get("start_ms", 0))
        self._end_ms = int(line.get("end_ms", self._start_ms))

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 8)
        root.setSpacing(6)

        # Line 1: Metadata & In-Place QA Actions (height 22px)
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self.lbl_idx = QLabel(f"#{line_idx + 1:02d}")
        self.lbl_idx.setStyleSheet(
            f"color: {StudioColors.TEXT_MUTED}; font-family: {mono_font_family()}; font-size: 11px; background: transparent;"
        )
        tc_str = f"{format_ms_to_timecode(self._start_ms)} → {format_ms_to_timecode(self._end_ms)}"
        self.lbl_time = QLabel(tc_str)
        self.lbl_time.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; font-size: 11px; background: transparent;"
        )

        self.lbl_issue_pill = QLabel(issue_summary_text)
        pill_bg = "rgba(239, 68, 68, 0.16)" if has_low_conf else "rgba(245, 158, 11, 0.14)"
        pill_fg = "#FCA5A5" if has_low_conf else "#FBBF24"
        self.lbl_issue_pill.setStyleSheet(
            f"color: {pill_fg}; background: {pill_bg}; border-radius: 3px; "
            f"padding: 1px 6px; font-family: {mono_font_family()}; font-size: 10px; font-weight: 600;"
        )

        def _make_qa_btn(icon_kind: str, tip: str) -> QPushButton:
            b = QPushButton()
            b.setObjectName("QueueActionBtn")
            b.setFixedSize(24, 24)
            b.setIcon(make_transport_icon(icon_kind))
            b.setIconSize(QSize(13, 13))
            b.setToolTip(tip)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            return b

        self.btn_play_line = _make_qa_btn("play_sm", tip_play)
        self.btn_realign_line = _make_qa_btn("realign_cw", tip_realign)
        self.btn_verify_line = _make_qa_btn("check_sm", tip_verify)
        self.btn_play_line.clicked.connect(lambda _=False: self.playLineRequested.emit(self._line_id))
        self.btn_realign_line.clicked.connect(lambda _=False: self.realignLineRequested.emit(self._line_id))
        self.btn_verify_line.clicked.connect(lambda _=False: self.verifyLineRequested.emit(self._line_id))

        top_row.addWidget(self.lbl_idx, 0)
        top_row.addWidget(self.lbl_time, 0)
        top_row.addWidget(self.lbl_issue_pill, 0)
        top_row.addStretch(1)
        top_row.addWidget(self.btn_play_line, 0)
        top_row.addWidget(self.btn_realign_line, 0)
        top_row.addWidget(self.btn_verify_line, 0)
        root.addLayout(top_row)

        # Line 2: Full Lyric Sentence with Inline Confidence Highlights
        self.lyric_label = InteractiveLyricLineLabel(
            self._line_id,
            line.get("tokens", []),
            tooltip_fmt=word_tooltip_fmt,
        )
        self.lyric_label.wordClicked.connect(self.wordClicked.emit)
        root.addWidget(self.lyric_label)

    def set_selected_state(self, selected: bool) -> None:
        val = "true" if selected else "false"
        if self.property("selected") != val:
            self.setProperty("selected", val)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()

    def height_for_width(self, width: int) -> int:
        inner_w = max(80, int(width) - 24)
        body_h = self.lyric_label.height_for_width(inner_w)
        return 8 + 24 + 6 + body_h + 9

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.cardSelected.emit(self._line_id)
        super().mousePressEvent(event)


class MediaFilenameField(QLineEdit):
    """Displays truncated filename + compact metadata badge while storing full path in `.text()` & tooltip."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("MediaFilenameField")
        self.setReadOnly(True)
        self._meta_badge: str = ""
        self.textChanged.connect(self._sync_tooltip)

    def _sync_tooltip(self, val: str) -> None:
        clean = str(val or "").strip()
        self.setToolTip(clean)
        self.update()

    def set_meta_badge(self, badge: str) -> None:
        self._meta_badge = str(badge or "").strip()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(StudioColors.ELEVATED_BG))
        p.drawRoundedRect(r, 3.0, 3.0)

        raw = self.text().strip()
        if not raw:
            p.setPen(QColor(StudioColors.TEXT_MUTED))
            p.setFont(self.font())
            ph = self.placeholderText() or "—"
            elided_ph = p.fontMetrics().elidedText(ph, Qt.TextElideMode.ElideRight, max(20, int(r.width() - 14)))
            p.drawText(r.adjusted(7, 0, -7, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided_ph)
            p.end()
            return

        fname = Path(raw).name or raw
        ext_badge = self._meta_badge or Path(raw).suffix.lstrip(".").upper()
        badge_w = 0.0
        if ext_badge:
            f_badge = QFont(default_mono_font_name(), 8, QFont.Weight.DemiBold)
            p.setFont(f_badge)
            fm_b = p.fontMetrics()
            badge_w = min(r.width() * 0.42, float(fm_b.horizontalAdvance(ext_badge) + 10))
            b_rect = QRectF(r.right() - badge_w - 5.0, r.top() + 4.0, badge_w, max(12.0, r.height() - 8.0))
            p.setBrush(QColor(StudioColors.MAIN_BG))
            p.setPen(QPen(QColor(StudioColors.BORDER), 1.0))
            p.drawRoundedRect(b_rect, 2.5, 2.5)
            p.setPen(QColor(StudioColors.TEXT_SECONDARY))
            p.drawText(b_rect, Qt.AlignmentFlag.AlignCenter, ext_badge)

        text_right = r.right() - (badge_w + 10.0 if badge_w > 0 else 7.0)
        txt_rect = QRectF(r.left() + 7.0, r.top(), max(16.0, text_right - (r.left() + 7.0)), r.height())
        p.setFont(self.font())
        p.setPen(QColor(StudioColors.TEXT_PRIMARY))
        elided = p.fontMetrics().elidedText(fname, Qt.TextElideMode.ElideMiddle, int(txt_rect.width()))
        p.drawText(txt_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)
        p.end()


class SlimScrubberSlider(QSlider):
    """DaVinci / Premiere sleek 3px progress scrubber expanding smoothly to 5px on hover."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setMouseTracking(True)
        self.setFixedHeight(14)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._track_h: float = 3.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(120)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_val)

    def _on_anim_val(self, val) -> None:
        self._track_h = float(val)
        self.update()

    def _animate_height(self, target: float) -> None:
        if "PYTEST_CURRENT_TEST" in os.environ:
            self._track_h = float(target)
            self.update()
            return
        self._anim.stop()
        self._anim.setStartValue(self._track_h)
        self._anim.setEndValue(float(target))
        self._anim.start()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._animate_height(5.0)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if not self.isSliderDown():
            self._animate_height(3.0)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            span = max(1, self.maximum() - self.minimum())
            ratio = max(0.0, min(1.0, float(event.position().x()) / max(1.0, float(self.width()))))
            val = int(round(self.minimum() + ratio * span))
            self.setSliderDown(True)
            self.setValue(val)
            self.sliderMoved.emit(val)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.isSliderDown():
            span = max(1, self.maximum() - self.minimum())
            ratio = max(0.0, min(1.0, float(event.position().x()) / max(1.0, float(self.width()))))
            val = int(round(self.minimum() + ratio * span))
            self.setValue(val)
            self.sliderMoved.emit(val)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderDown(False)
            self.sliderReleased.emit()
            if not self.underMouse():
                self._animate_height(3.0)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        th = self._track_h
        ty = (h - th) * 0.5
        rad = th * 0.5

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(StudioColors.BORDER))
        p.drawRoundedRect(QRectF(0.0, ty, w, th), rad, rad)

        span = max(1, self.maximum() - self.minimum())
        frac = max(0.0, min(1.0, float(self.value() - self.minimum()) / float(span)))
        fill_w = w * frac
        if fill_w > 0.5:
            p.setBrush(QColor(StudioColors.ACCENT_PRIMARY))
            p.drawRoundedRect(QRectF(0.0, ty, fill_w, th), rad, rad)

        if self.underMouse() or self.isSliderDown():
            kx = max(4.0, min(w - 4.0, fill_w))
            p.setBrush(QColor(StudioColors.TEXT_PRIMARY))
            p.drawEllipse(QPointF(kx, h * 0.5), 4.0, 4.0)
        p.end()


def make_panel_toggle_icon(side: str = "left") -> QIcon:
    """Builds an original HiDPI drawer-rail + directional chevron icon for panel collapse/expand."""
    icon = QIcon()
    size = 20
    dpr = 2
    for checked, state in ((False, QIcon.State.Off), (True, QIcon.State.On)):
        pm = QPixmap(size * dpr, size * dpr)
        pm.setDevicePixelRatio(float(dpr))
        pm.fill(Qt.GlobalColor.transparent)

        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rail_color = QColor(StudioColors.ACCENT_PRIMARY if checked else "#8C8C8C")
        chev_color = QColor(StudioColors.ACCENT_PRIMARY if checked else "#A8A8A8")

        # Vertical edge anchor rail
        rail_x = 15.2 if side == "right" else 4.8
        rail_pen = QPen(rail_color, 1.8)
        rail_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(rail_pen)
        p.drawLine(QPointF(rail_x, 4.5), QPointF(rail_x, 15.5))

        # Directional chevron: points toward the rail when open (collapse), away when closed (expand)
        if side == "right":
            points_right = checked  # open -> collapse right (»); closed -> expand left (<)
        else:
            points_right = not checked  # open -> collapse left (<); closed -> expand right (>)

        cx = 10.2 if side == "left" else 9.8
        cy = 10.0
        dx = 3.2 if points_right else -3.2

        chev_pen = QPen(chev_color, 1.65)
        chev_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        chev_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(chev_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # Primary chevron
        p.drawLine(QPointF(cx - dx * 0.45, cy - 3.6), QPointF(cx + dx * 0.65, cy))
        p.drawLine(QPointF(cx + dx * 0.65, cy), QPointF(cx - dx * 0.45, cy + 3.6))

        # Subtle secondary trailing chevron when open to emphasize drawer motion
        if checked:
            trail_pen = QPen(QColor(StudioColors.ACCENT_CYAN), 1.35)
            trail_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            trail_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(trail_pen)
            tx = cx + (3.3 if side == "left" else -3.3)
            p.drawLine(QPointF(tx - dx * 0.35, cy - 2.6), QPointF(tx + dx * 0.45, cy))
            p.drawLine(QPointF(tx + dx * 0.45, cy), QPointF(tx - dx * 0.35, cy + 2.6))

        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def make_delete_icon(color_hex: str = "#9CA3AF", size: int = 16) -> QIcon:
    """Builds a crisp HiDPI trash-can delete icon for inline preset deletion buttons."""
    icon = QIcon()
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color_hex), max(1.25, size * 0.09))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    s = float(size)
    # Lid & top handle
    p.drawLine(QPointF(s * 0.22, s * 0.28), QPointF(s * 0.78, s * 0.28))
    p.drawLine(QPointF(s * 0.39, s * 0.28), QPointF(s * 0.42, s * 0.17))
    p.drawLine(QPointF(s * 0.42, s * 0.17), QPointF(s * 0.58, s * 0.17))
    p.drawLine(QPointF(s * 0.58, s * 0.17), QPointF(s * 0.61, s * 0.28))
    # Bin body
    p.drawLine(QPointF(s * 0.29, s * 0.28), QPointF(s * 0.33, s * 0.82))
    p.drawLine(QPointF(s * 0.33, s * 0.82), QPointF(s * 0.67, s * 0.82))
    p.drawLine(QPointF(s * 0.67, s * 0.82), QPointF(s * 0.71, s * 0.28))
    # Inner ribs
    p.drawLine(QPointF(s * 0.44, s * 0.42), QPointF(s * 0.45, s * 0.69))
    p.drawLine(QPointF(s * 0.56, s * 0.42), QPointF(s * 0.55, s * 0.69))
    p.end()

    icon.addPixmap(pm, QIcon.Mode.Normal, QIcon.State.Off)
    return icon


def make_settings_icon() -> QIcon:
    """Builds a crisp HiDPI gear/cog icon for Preferences/Settings."""
    icon = QIcon()
    size = 18
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    cx, cy = size / 2.0, size / 2.0

    # 8 precision gear teeth
    tooth_pen = QPen(QColor("#CCCCCC"), 1.65)
    tooth_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(tooth_pen)
    for k in range(8):
        ang = k * math.pi / 4.0
        x1 = cx + math.cos(ang) * 5.0
        y1 = cy + math.sin(ang) * 5.0
        x2 = cx + math.cos(ang) * 6.9
        y2 = cy + math.sin(ang) * 6.9
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    # Outer gear body ring & inner axle
    p.setBrush(QColor(StudioColors.PANEL_BG))
    p.setPen(QPen(QColor("#E5E5E5"), 1.45))
    p.drawEllipse(QPointF(cx, cy), 4.6, 4.6)

    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(StudioColors.ACCENT_CYAN), 1.3))
    p.drawEllipse(QPointF(cx, cy), 2.0, 2.0)

    p.end()
    icon.addPixmap(pm)
    return icon


def make_project_settings_icon() -> QIcon:
    """Builds a crisp HiDPI 3-fader slider icon for Project Settings."""
    icon = QIcon()
    size = 18
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    track_pen = QPen(QColor("#9E9E9E"), 1.35)
    track_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    knob_pen = QPen(QColor("#E5E5E5"), 1.25)

    rows = ((4.6, 6.4), (9.0, 11.8), (13.4, 7.8))
    for y, kx in rows:
        p.setPen(track_pen)
        p.drawLine(QPointF(2.8, y), QPointF(15.2, y))
        p.setPen(knob_pen)
        p.setBrush(QColor(StudioColors.ACCENT_PRIMARY if y == 9.0 else StudioColors.ELEVATED_BG))
        p.drawEllipse(QPointF(kx, y), 1.9, 1.9)

    p.end()
    icon.addPixmap(pm)
    return icon


def make_console_log_icon() -> QIcon:
    """Builds a crisp HiDPI terminal/console window icon (>_) for Runtime Console Logs."""
    icon = QIcon()
    size = 18
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    p.setBrush(QColor(StudioColors.PANEL_BG))
    p.setPen(QPen(QColor("#E5E5E5"), 1.35))
    p.drawRoundedRect(QRectF(2.4, 3.0, 13.2, 12.0), 2.2, 2.2)

    prompt_pen = QPen(QColor(StudioColors.ACCENT_CYAN), 1.55)
    prompt_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    prompt_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(prompt_pen)
    p.drawLine(QPointF(5.2, 6.8), QPointF(7.9, 9.0))
    p.drawLine(QPointF(7.9, 9.0), QPointF(5.2, 11.2))

    cursor_pen = QPen(QColor("#CCCCCC"), 1.45)
    cursor_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(cursor_pen)
    p.drawLine(QPointF(9.2, 11.2), QPointF(12.6, 11.2))

    p.end()
    icon.addPixmap(pm)
    return icon


def make_settings_nav_icon(kind: str) -> QIcon:
    """Builds crisp 2x HiDPI 16px vector icons for SettingsDialog sidebar navigation and page headers."""
    icon = QIcon()
    size = 16
    dpr = 2
    for checked, state in ((False, QIcon.State.Off), (True, QIcon.State.On)):
        pm = QPixmap(size * dpr, size * dpr)
        pm.setDevicePixelRatio(float(dpr))
        pm.fill(Qt.GlobalColor.transparent)

        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fg = QColor("#FFFFFF" if checked else "#B0B0B6")
        acc = QColor(StudioColors.ACCENT_CYAN if checked else StudioColors.ACCENT_PRIMARY)

        pen = QPen(fg, 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        acc_pen = QPen(acc, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)

        if kind == "general":
            # Two studio control sliders with accent dot
            p.drawLine(QPointF(2.5, 5.2), QPointF(13.5, 5.2))
            p.drawLine(QPointF(2.5, 10.8), QPointF(13.5, 10.8))
            p.setPen(QPen(fg, 1.25))
            p.setBrush(QColor(StudioColors.SURFACE_DEEP))
            p.drawEllipse(QPointF(10.2, 5.2), 2.1, 2.1)
            p.setPen(acc_pen)
            p.setBrush(acc)
            p.drawEllipse(QPointF(5.8, 10.8), 2.1, 2.1)
        elif kind == "sync":
            # Audio waveform pulse bars + vertical playhead accent
            heights = (3.4, 6.2, 4.4, 7.6, 5.0)
            xs = (2.8, 5.6, 8.4, 11.2, 13.6)
            for idx_b, (bx, bh) in enumerate(zip(xs, heights)):
                p.setPen(acc_pen if idx_b == 2 else pen)
                p.drawLine(QPointF(bx, 8.0 - bh * 0.5), QPointF(bx, 8.0 + bh * 0.5))
        elif kind == "render":
            # Rounded cinema frame + accent play triangle
            p.drawRoundedRect(QRectF(2.0, 3.0, 12.0, 10.0), 2.0, 2.0)
            p.drawLine(QPointF(4.4, 3.2), QPointF(4.4, 12.8))
            p.drawLine(QPointF(11.6, 3.2), QPointF(11.6, 12.8))
            from PySide6.QtGui import QPolygonF
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(acc if checked else fg)
            p.drawPolygon(QPolygonF([QPointF(6.7, 5.8), QPointF(10.1, 8.0), QPointF(6.7, 10.2)]))
        elif kind == "ai_models":
            # Neural processor chip with pins
            p.drawRoundedRect(QRectF(4.2, 4.2, 7.6, 7.6), 1.6, 1.6)
            for pos in (6.0, 8.0, 10.0):
                p.drawLine(QPointF(pos, 2.0), QPointF(pos, 4.0))
                p.drawLine(QPointF(pos, 12.0), QPointF(pos, 14.0))
                p.drawLine(QPointF(2.0, pos), QPointF(4.0, pos))
                p.drawLine(QPointF(12.0, pos), QPointF(14.0, pos))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(acc)
            p.drawRoundedRect(QRectF(6.2, 6.2, 3.6, 3.6), 0.8, 0.8)
        elif kind == "shortcuts":
            # Keyboard silhouette with key rows
            p.drawRoundedRect(QRectF(1.8, 3.6, 12.4, 8.8), 1.8, 1.8)
            for kx in (4.0, 6.6, 9.2, 11.8):
                p.drawLine(QPointF(kx, 6.4), QPointF(kx + 0.9, 6.4))
                p.drawLine(QPointF(kx, 8.4), QPointF(kx + 0.9, 8.4))
            p.setPen(acc_pen)
            p.drawLine(QPointF(5.2, 10.3), QPointF(10.8, 10.3))
        elif kind == "about":
            # Info circle with accent i stem
            p.drawEllipse(QPointF(8.0, 8.0), 5.8, 5.8)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(acc)
            p.drawEllipse(QPointF(8.0, 5.1), 1.0, 1.0)
            p.setPen(acc_pen)
            p.drawLine(QPointF(8.0, 7.4), QPointF(8.0, 11.1))
        else:
            p.drawEllipse(QPointF(8.0, 8.0), 4.5, 4.5)

        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def make_tool_icon(kind: str) -> QIcon:
    """Builds crisp HiDPI 18px Premiere-style vertical timeline tool strip icons."""
    from PySide6.QtGui import QPolygonF

    icon = QIcon()
    size = 18
    dpr = 2
    for checked, state in ((False, QIcon.State.Off), (True, QIcon.State.On)):
        pm = QPixmap(size * dpr, size * dpr)
        pm.setDevicePixelRatio(float(dpr))
        pm.fill(Qt.GlobalColor.transparent)

        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fg = QColor("#FFFFFF" if checked else "#C8C8C8")
        acc = QColor(StudioColors.ACCENT_PRIMARY)

        pen = QPen(fg, 1.45)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)

        if kind == "select":
            poly = QPolygonF(
                [
                    QPointF(5.0, 2.8),
                    QPointF(5.0, 14.2),
                    QPointF(8.0, 11.4),
                    QPointF(10.3, 15.5),
                    QPointF(12.0, 14.7),
                    QPointF(9.7, 10.6),
                    QPointF(13.6, 10.4),
                ]
            )
            p.setBrush(acc if checked else QColor("#D4D4D4"))
            p.setPen(QPen(QColor("#161616"), 0.8))
            p.drawPolygon(poly)
        elif kind == "razor":
            # Vertical razor cut blade + dashed cut line
            p.setPen(QPen(acc, 1.4, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(9.0, 2.4), QPointF(9.0, 15.6))
            blade = QPolygonF(
                [
                    QPointF(6.2, 4.0),
                    QPointF(11.8, 4.0),
                    QPointF(13.0, 8.2),
                    QPointF(5.0, 12.2),
                    QPointF(6.2, 4.0),
                ]
            )
            p.setPen(pen)
            p.setBrush(QColor("#3A3A3A"))
            p.drawPolygon(blade)
        elif kind == "merge":
            # Two brackets/blocks merging inward
            p.drawRoundedRect(QRectF(2.5, 5.2, 4.5, 7.6), 1.2, 1.2)
            p.drawRoundedRect(QRectF(11.0, 5.2, 4.5, 7.6), 1.2, 1.2)
            p.setPen(QPen(acc, 1.6))
            p.drawLine(QPointF(7.2, 9.0), QPointF(10.8, 9.0))
        elif kind == "tap":
            # Live tap / pulse target ring (neutral -> single accent when active)
            p.setPen(QPen(acc if checked else fg, 1.5))
            p.drawEllipse(QPointF(9.0, 9.0), 5.6, 5.6)
            p.setBrush(acc if checked else fg)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(9.0, 9.0), 2.5, 2.5)
        elif kind == "verify":
            # Crisp verification checkmark
            p.setPen(QPen(acc if checked else fg, 1.75, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawLine(QPointF(3.8, 9.4), QPointF(7.4, 13.0))
            p.drawLine(QPointF(7.4, 13.0), QPointF(14.4, 5.2))
        elif kind == "marker":
            # Premiere-style marker pennant (neutral hairline -> accent fill when active)
            flag = QPolygonF(
                [
                    QPointF(5.0, 3.0),
                    QPointF(13.0, 3.0),
                    QPointF(13.0, 10.2),
                    QPointF(9.0, 14.8),
                    QPointF(5.0, 10.2),
                ]
            )
            p.setPen(QPen(acc if checked else fg, 1.35))
            p.setBrush(acc if checked else Qt.BrushStyle.NoBrush)
            p.drawPolygon(flag)
        elif kind == "snap":
            # U-shaped magnet
            p.setPen(QPen(acc if checked else fg, 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(QRectF(4.4, 5.4, 9.2, 9.4), 180 * 16, 180 * 16)
            p.drawLine(QPointF(4.4, 5.0), QPointF(4.4, 10.2))
            p.drawLine(QPointF(13.6, 5.0), QPointF(13.6, 10.2))
            p.setPen(QPen(QColor("#E5E5EA"), 1.7))
            p.drawLine(QPointF(4.4, 3.6), QPointF(4.4, 4.8))
            p.drawLine(QPointF(13.6, 3.6), QPointF(13.6, 4.8))
        elif kind == "fit":
            # Horizontal fit-to-view double arrows
            p.drawLine(QPointF(2.6, 4.0), QPointF(2.6, 14.0))
            p.drawLine(QPointF(15.4, 4.0), QPointF(15.4, 14.0))
            p.drawLine(QPointF(4.8, 9.0), QPointF(13.2, 9.0))
            p.drawLine(QPointF(6.8, 6.8), QPointF(4.6, 9.0))
            p.drawLine(QPointF(6.8, 11.2), QPointF(4.6, 9.0))
            p.drawLine(QPointF(11.2, 6.8), QPointF(13.4, 9.0))
            p.drawLine(QPointF(11.2, 11.2), QPointF(13.4, 9.0))
        elif kind == "prev_tok":
            p.drawLine(QPointF(5.2, 4.2), QPointF(5.2, 13.8))
            p.drawLine(QPointF(12.2, 4.5), QPointF(7.6, 9.0))
            p.drawLine(QPointF(7.6, 9.0), QPointF(12.2, 13.5))
        elif kind == "next_tok":
            p.drawLine(QPointF(12.8, 4.2), QPointF(12.8, 13.8))
            p.drawLine(QPointF(5.8, 4.5), QPointF(10.4, 9.0))
            p.drawLine(QPointF(10.4, 9.0), QPointF(5.8, 13.5))
        elif kind == "line_left":
            p.drawLine(QPointF(13.4, 9.0), QPointF(4.6, 9.0))
            p.drawLine(QPointF(7.8, 5.4), QPointF(4.4, 9.0))
            p.drawLine(QPointF(7.8, 12.6), QPointF(4.4, 9.0))
        elif kind == "line_right":
            p.drawLine(QPointF(4.6, 9.0), QPointF(13.4, 9.0))
            p.drawLine(QPointF(10.2, 5.4), QPointF(13.6, 9.0))
            p.drawLine(QPointF(10.2, 12.6), QPointF(13.6, 9.0))
        elif kind == "loop_clear":
            p.drawLine(QPointF(3.5, 4.5), QPointF(3.5, 13.5))
            p.drawLine(QPointF(14.5, 4.5), QPointF(14.5, 13.5))
            p.drawLine(QPointF(6.5, 6.5), QPointF(11.5, 11.5))
            p.drawLine(QPointF(11.5, 6.5), QPointF(6.5, 11.5))
        elif kind == "zoom_in":
            p.drawEllipse(QPointF(7.8, 7.8), 4.4, 4.4)
            p.drawLine(QPointF(11.0, 11.0), QPointF(14.8, 14.8))
            p.drawLine(QPointF(5.8, 7.8), QPointF(9.8, 7.8))
            p.drawLine(QPointF(7.8, 5.8), QPointF(7.8, 9.8))
        elif kind == "zoom_out":
            p.drawEllipse(QPointF(7.8, 7.8), 4.4, 4.4)
            p.drawLine(QPointF(11.0, 11.0), QPointF(14.8, 14.8))
            p.drawLine(QPointF(5.8, 7.8), QPointF(9.8, 7.8))
        elif kind == "tracks":
            for yy in (4.8, 9.0, 13.2):
                p.drawLine(QPointF(3.0, yy), QPointF(5.0, yy))
                p.drawLine(QPointF(7.2, yy), QPointF(15.0, yy))
        elif kind == "add_audio":
            p.drawLine(QPointF(3.0, 9.0), QPointF(3.0, 12.0))
            p.drawLine(QPointF(5.6, 6.2), QPointF(5.6, 13.5))
            p.drawLine(QPointF(8.2, 4.2), QPointF(8.2, 13.8))
            p.drawLine(QPointF(10.8, 7.2), QPointF(10.8, 11.5))
            p.setPen(QPen(acc, 1.6))
            p.drawLine(QPointF(12.2, 5.0), QPointF(15.6, 5.0))
            p.drawLine(QPointF(13.9, 3.3), QPointF(13.9, 6.7))
        elif kind == "auto_align":
            # Synced parallel waveform bars + alignment spark
            for bx, bh in ((4.0, 5.0), (6.5, 9.0), (9.0, 6.0), (11.5, 9.0), (14.0, 5.0)):
                p.setPen(QPen(acc if bx in (6.5, 11.5) else fg, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(bx, 9.0 - bh * 0.5), QPointF(bx, 9.0 + bh * 0.5))
        elif kind == "ab_switch":
            p.drawRoundedRect(QRectF(2.5, 4.0, 5.5, 10.0), 1.4, 1.4)
            p.drawRoundedRect(QRectF(10.0, 4.0, 5.5, 10.0), 1.4, 1.4)
            p.setPen(QPen(acc, 1.4))
            p.drawLine(QPointF(6.5, 9.0), QPointF(11.5, 9.0))
        elif kind == "ghost_wave":
            p.setPen(QPen(acc if checked else fg, 1.4))
            p.drawPolyline(
                QPolygonF(
                    [
                        QPointF(2.5, 10.0),
                        QPointF(5.2, 6.0),
                        QPointF(7.8, 12.2),
                        QPointF(10.6, 5.2),
                        QPointF(13.0, 11.0),
                        QPointF(15.5, 8.5),
                    ]
                )
            )

        p.end()
        icon.addPixmap(pm, QIcon.Mode.Normal, state)
    return icon


def make_monitor_icon(kind: str, *, active: bool = False) -> QIcon:
    """16px monitor chrome; active glyphs follow the current theme accent."""
    pm = QPixmap(32, 32)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    color = QColor(StudioColors.ACCENT_PRIMARY if active else '#8E8E93')
    p.setPen(QPen(color, 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    if kind == 'checker':
        p.drawRoundedRect(QRectF(2, 2, 12, 12), 1, 1)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        for row in range(3):
            for col in range(3):
                if (row + col) % 2 == 0:
                    p.drawRect(QRectF(2.8 + col * 3.5, 2.8 + row * 3.5, 3.5, 3.5))
    elif kind == 'safe':
        p.drawRect(QRectF(2, 3, 12, 10))
        p.setPen(QPen(color, 1.1, Qt.PenStyle.DashLine))
        p.drawRect(QRectF(4.5, 5.5, 7, 5))
    elif kind in ('maximize', 'fullscreen'):
        for x, y, dx, dy in ((2.5, 2.5, 1, 1), (13.5, 2.5, -1, 1), (2.5, 13.5, 1, -1), (13.5, 13.5, -1, -1)):
            p.drawLine(QPointF(x, y), QPointF(x + 3.5 * dx, y))
            p.drawLine(QPointF(x, y), QPointF(x, y + 3.5 * dy))
        if kind == 'maximize':
            p.drawLine(QPointF(5, 11), QPointF(11, 5))
    elif kind in ('restore', 'exit_fullscreen'):
        p.drawRect(QRectF(3, 6, 7, 7))
        p.drawLine(QPointF(6, 3), QPointF(13, 3))
        p.drawLine(QPointF(13, 3), QPointF(13, 10))
        p.drawLine(QPointF(6, 3), QPointF(6, 5))
        p.drawLine(QPointF(11, 10), QPointF(13, 10))
    elif kind == 'speed':
        p.drawArc(QRectF(2, 3, 12, 12), 20 * 16, 140 * 16)
        p.drawLine(QPointF(3, 12), QPointF(13, 12))
        p.drawLine(QPointF(8, 10), QPointF(11, 6))
        p.drawEllipse(QRectF(7, 9, 2, 2))
    p.end()
    return QIcon(pm)


def make_transport_icon(kind: str) -> QIcon:
    """Builds crisp HiDPI 16px Premiere Program Monitor transport & loop icons."""
    from PySide6.QtGui import QPolygonF

    icon = QIcon()
    size = 16
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    fg = QColor("#E5E5E5")
    pen = QPen(fg, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(fg)

    if kind == "rewind":
        p.drawLine(QPointF(3.2, 3.6), QPointF(3.2, 12.4))
        p.drawPolygon(QPolygonF([QPointF(12.6, 3.6), QPointF(5.2, 8.0), QPointF(12.6, 12.4)]))
    elif kind == "step_back":
        p.drawLine(QPointF(4.6, 4.0), QPointF(4.6, 12.0))
        p.drawPolygon(QPolygonF([QPointF(11.6, 4.0), QPointF(6.2, 8.0), QPointF(11.6, 12.0)]))
    elif kind == "play":
        p.drawPolygon(QPolygonF([QPointF(4.6, 3.0), QPointF(12.8, 8.0), QPointF(4.6, 13.0)]))
    elif kind == "pause":
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(4.2, 3.4, 2.8, 9.2), 0.7, 0.7)
        p.drawRoundedRect(QRectF(9.0, 3.4, 2.8, 9.2), 0.7, 0.7)
    elif kind == "step_fwd":
        p.drawPolygon(QPolygonF([QPointF(4.4, 4.0), QPointF(9.8, 8.0), QPointF(4.4, 12.0)]))
        p.drawLine(QPointF(11.4, 4.0), QPointF(11.4, 12.0))
    elif kind == "loop_in":
        p.drawLine(QPointF(4.0, 3.0), QPointF(4.0, 13.0))
        p.drawLine(QPointF(4.0, 13.0), QPointF(12.0, 13.0))
        p.drawPolygon(QPolygonF([QPointF(4.0, 3.0), QPointF(11.0, 3.0), QPointF(4.0, 8.0)]))
    elif kind == "loop_out":
        p.drawLine(QPointF(12.0, 3.0), QPointF(12.0, 13.0))
        p.drawLine(QPointF(4.0, 13.0), QPointF(12.0, 13.0))
        p.drawPolygon(QPolygonF([QPointF(12.0, 3.0), QPointF(5.0, 3.0), QPointF(12.0, 8.0)]))
    elif kind == "safe_frame":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.35))
        p.drawRect(QRectF(2.2, 3.0, 11.6, 10.0))
        dash_pen = QPen(QColor("#E5E5EA"), 1.15, Qt.PenStyle.DashLine)
        p.setPen(dash_pen)
        p.drawRect(QRectF(4.4, 5.0, 7.2, 6.0))
    elif kind == "loop_toggle":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawArc(QRectF(3.0, 4.2, 10.0, 7.6), 30 * 16, 140 * 16)
        p.drawArc(QRectF(3.0, 4.2, 10.0, 7.6), 210 * 16, 140 * 16)
        p.drawLine(QPointF(11.2, 3.4), QPointF(13.0, 5.2))
        p.drawLine(QPointF(13.0, 5.2), QPointF(10.4, 5.8))
        p.drawLine(QPointF(4.8, 12.6), QPointF(3.0, 10.8))
        p.drawLine(QPointF(3.0, 10.8), QPointF(5.6, 10.2))
    elif kind == "teleprompter":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.35))
        p.drawRoundedRect(QRectF(2.2, 3.0, 11.6, 10.0), 1.6, 1.6)
        p.drawLine(QPointF(4.4, 6.2), QPointF(11.6, 6.2))
        p.drawLine(QPointF(4.4, 9.6), QPointF(9.2, 9.6))
    elif kind == "save":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPolygon(QPolygonF([QPointF(2.8, 2.8), QPointF(11.0, 2.8), QPointF(13.2, 5.0), QPointF(13.2, 13.2), QPointF(2.8, 13.2)]))
        p.drawRect(QRectF(5.2, 2.8, 4.8, 3.6))
        p.drawRect(QRectF(4.8, 9.0, 6.4, 4.2))
    elif kind == "duplicate":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawRoundedRect(QRectF(5.4, 2.8, 7.8, 8.2), 1.3, 1.3)
        p.drawLine(QPointF(3.0, 5.4), QPointF(3.0, 13.2))
        p.drawLine(QPointF(3.0, 13.2), QPointF(10.6, 13.2))
    elif kind == "more_dots":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#E5E5EA"))
        for cx in (4.0, 8.0, 12.0):
            p.drawEllipse(QPointF(cx, 8.0), 1.25, 1.25)
    elif kind == "reset_ccw":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        # Open circular arc starting at 145 deg (tip at ~4.31, 5.62) sweeping clockwise 290 deg
        p.drawArc(QRectF(3.5, 3.7, 9.0, 9.0), 145 * 16, -290 * 16)
        # Attached arrowhead vertex right on the 145 deg arc tip
        p.drawLine(QPointF(4.3, 2.7), QPointF(4.3, 5.6))
        p.drawLine(QPointF(4.3, 5.6), QPointF(7.2, 5.6))
    elif kind == "film":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawRoundedRect(QRectF(2.2, 3.0, 11.6, 10.0), 1.4, 1.4)
        p.drawLine(QPointF(5.2, 3.0), QPointF(5.2, 13.0))
        p.drawLine(QPointF(10.8, 3.0), QPointF(10.8, 13.0))
        p.drawLine(QPointF(2.2, 6.3), QPointF(5.2, 6.3))
        p.drawLine(QPointF(2.2, 9.7), QPointF(5.2, 9.7))
        p.drawLine(QPointF(10.8, 6.3), QPointF(13.8, 6.3))
        p.drawLine(QPointF(10.8, 9.7), QPointF(13.8, 9.7))
    elif kind == "audio":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawLine(QPointF(6.5, 11.2), QPointF(6.5, 3.6))
        p.drawLine(QPointF(6.5, 3.6), QPointF(12.2, 2.6))
        p.drawLine(QPointF(12.2, 2.6), QPointF(12.2, 10.0))
        p.setBrush(QColor("#E5E5EA"))
        p.drawEllipse(QPointF(4.8, 11.6), 1.8, 1.4)
        p.drawEllipse(QPointF(10.5, 10.4), 1.8, 1.4)
    elif kind == "close_x":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawLine(QPointF(4.5, 4.5), QPointF(11.5, 11.5))
        p.drawLine(QPointF(11.5, 4.5), QPointF(4.5, 11.5))
    elif kind == "sparkles":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawLine(QPointF(3.0, 13.0), QPointF(10.0, 6.0))
        p.drawLine(QPointF(8.5, 4.5), QPointF(11.5, 7.5))
        for x, y, radius in ((4.0, 4.0, 1.8), (12.0, 3.0, 1.3), (12.0, 11.5, 1.6)):
            p.drawLine(QPointF(x - radius, y), QPointF(x + radius, y))
            p.drawLine(QPointF(x, y - radius), QPointF(x, y + radius))
    elif kind == "folder":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPolygon(QPolygonF([
            QPointF(2.0, 3.6), QPointF(6.2, 3.6), QPointF(7.6, 5.2),
            QPointF(14.0, 5.2), QPointF(14.0, 12.6), QPointF(2.0, 12.6),
        ]))
    elif kind == "checkerboard":
        p.setPen(QPen(QColor("#5A5A60"), 0.8))
        p.setBrush(QColor("#3A3A40"))
        p.drawRoundedRect(QRectF(2.5, 2.5, 11.0, 11.0), 1.5, 1.5)
        p.setPen(Qt.PenStyle.NoPen)
        cell = 3.3
        for row_i in range(3):
            for col_i in range(3):
                col = QColor("#E5E5EA") if (row_i + col_i) % 2 == 0 else QColor("#4A4A52")
                p.setBrush(col)
                p.drawRect(QRectF(3.05 + col_i * cell, 3.05 + row_i * cell, cell, cell))
    elif kind == "plus":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(8.0, 3.2), QPointF(8.0, 12.8))
        p.drawLine(QPointF(3.2, 8.0), QPointF(12.8, 8.0))
    elif kind == "trash":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawLine(QPointF(3.0, 4.5), QPointF(13.0, 4.5))
        p.drawLine(QPointF(6.2, 4.5), QPointF(6.2, 2.8))
        p.drawLine(QPointF(6.2, 2.8), QPointF(9.8, 2.8))
        p.drawLine(QPointF(9.8, 2.8), QPointF(9.8, 4.5))
        p.drawPolygon(QPolygonF([
            QPointF(4.2, 4.5), QPointF(11.8, 4.5), QPointF(11.0, 13.0), QPointF(5.0, 13.0),
        ]))
        p.drawLine(QPointF(6.8, 6.8), QPointF(6.8, 10.8))
        p.drawLine(QPointF(9.2, 6.8), QPointF(9.2, 10.8))
    elif kind == "link_sync":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawArc(QRectF(2.4, 5.2, 5.8, 5.6), 45 * 16, 270 * 16)
        p.drawArc(QRectF(7.8, 5.2, 5.8, 5.6), 225 * 16, 270 * 16)
        p.drawLine(QPointF(6.2, 8.0), QPointF(9.8, 8.0))
    elif kind == "play_sm":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#E5E5EA"))
        p.drawPolygon(QPolygonF([QPointF(5.0, 3.6), QPointF(12.0, 8.0), QPointF(5.0, 12.4)]))
    elif kind == "timing":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawEllipse(QRectF(3.2, 4.2, 9.6, 9.6))
        p.drawLine(QPointF(6.4, 2.4), QPointF(9.6, 2.4))
        p.drawLine(QPointF(8.0, 9.0), QPointF(8.0, 6.4))
        p.drawLine(QPointF(8.0, 9.0), QPointF(10.3, 10.2))
    elif kind == "realign_cw":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawArc(QRectF(3.4, 3.6, 9.2, 9.2), 35 * 16, 290 * 16)
        p.drawLine(QPointF(11.8, 3.0), QPointF(11.8, 5.8))
        p.drawLine(QPointF(11.8, 5.8), QPointF(9.0, 5.8))
    elif kind == "check_sm":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA"), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawLine(QPointF(3.2, 8.2), QPointF(6.6, 11.4))
        p.drawLine(QPointF(6.6, 11.4), QPointF(12.8, 4.6))

    p.end()
    icon.addPixmap(pm)
    return icon


APP_NAME = "LyricPulse"
_LOGO_IMAGE_CACHE: Optional[Tuple[str, QImage]] = None


def app_logo_path() -> Optional[Path]:
    """Resolves `LyricPulse_logo.png` across PyInstaller bundles, workspace root, and CWD."""
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "LyricPulse_logo.png")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "LyricPulse_logo.png")
        candidates.append(exe_dir / "_internal" / "LyricPulse_logo.png")
    candidates.append(Path(__file__).resolve().parents[2] / "LyricPulse_logo.png")
    candidates.append(Path.cwd() / "LyricPulse_logo.png")
    for p in candidates:
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def _load_logo_source_image() -> Optional[QImage]:
    global _LOGO_IMAGE_CACHE
    path = app_logo_path()
    if path is None:
        return None
    key = str(path)
    if _LOGO_IMAGE_CACHE is not None and _LOGO_IMAGE_CACHE[0] == key:
        return _LOGO_IMAGE_CACHE[1]
    img = QImage(key)
    if img.isNull():
        return None
    _LOGO_IMAGE_CACHE = (key, img)
    return img


def load_app_logo_pixmap(size: int = 64) -> QPixmap:
    """Returns a smooth aspect-preserved QPixmap of `LyricPulse_logo.png` scaled to `size` px."""
    img = _load_logo_source_image()
    if img is None:
        return QPixmap()
    s = max(8, int(size))
    scaled = img.scaled(
        s,
        s,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    return QPixmap.fromImage(scaled)


def load_app_logo_icon() -> QIcon:
    """Builds a multi-resolution square QIcon from `LyricPulse.ico` and `LyricPulse_logo.png`."""
    ico = app_icon_path()
    icon = QIcon(str(ico)) if ico is not None else QIcon()
    img = _load_logo_source_image()
    if img is None:
        return icon
    for sz in (16, 24, 32, 48, 64, 128, 256):
        canvas = QPixmap(sz, sz)
        canvas.fill(Qt.GlobalColor.transparent)
        scaled = img.scaled(
            sz,
            sz,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        p = QPainter(canvas)
        p.drawImage((sz - scaled.width()) // 2, (sz - scaled.height()) // 2, scaled)
        p.end()
        icon.addPixmap(canvas)
    return icon


def make_dialog_brand_badge(kind: str = "info", size: int = 52) -> QPixmap:
    """Renders a crisp 2x HiDPI LyricPulse brand badge with a semantic corner status emblem."""
    s = max(32, int(size))
    dpr = 2.0
    pm = QPixmap(int(round(s * dpr)), int(round(s * dpr)))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)

    accent_map = {
        "info": (StudioColors.ACCENT_PRIMARY, "✓"),
        "success": (StudioColors.SUCCESS, "✓"),
        "warning": (StudioColors.WARNING, "!"),
        "critical": (StudioColors.ERROR, "×"),
        "question": (StudioColors.ACCENT_CYAN, "?"),
    }
    accent_hex, glyph = accent_map.get(kind, (StudioColors.ACCENT_PRIMARY, "i"))
    accent_col = QColor(accent_hex)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    card_rect = QRectF(1.5, 1.5, s - 3.0, s - 3.0)
    p.setBrush(QColor("#1F2128"))
    border_col = QColor(accent_col)
    border_col.setAlpha(155)
    p.setPen(QPen(border_col, 1.4))
    p.drawRoundedRect(card_rect, 11.0, 11.0)

    logo_img = _load_logo_source_image()
    if logo_img is not None:
        inner = s * 0.68
        scaled = logo_img.scaled(
            int(round(inner * dpr)),
            int(round(inner * dpr)),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        draw_w = scaled.width() / dpr
        draw_h = scaled.height() / dpr
        p.drawImage(
            QRectF((s - draw_w) * 0.5, (s - draw_h) * 0.5, draw_w, draw_h),
            scaled,
        )
    else:
        p.setPen(QColor("#F3F4F6"))
        p.setFont(QFont(default_ui_font_name(), max(11, int(s * 0.30)), QFont.Weight.Bold))
        p.drawText(card_rect, Qt.AlignmentFlag.AlignCenter, "LP")

    badge_d = max(16.0, s * 0.36)
    badge_rect = QRectF(s - badge_d - 1.0, s - badge_d - 1.0, badge_d, badge_d)
    p.setPen(QPen(QColor("#16161A"), 1.8))
    p.setBrush(accent_col)
    p.drawEllipse(badge_rect)

    p.setPen(QColor("#FFFFFF"))
    bf = QFont(default_ui_font_name(), max(9, int(round(badge_d * 0.56))), QFont.Weight.Bold)
    p.setFont(bf)
    p.drawText(badge_rect.adjusted(0.0, -0.5, 0.0, 0.0), Qt.AlignmentFlag.AlignCenter, glyph)
    p.end()
    return pm


class StudioMessageBox(QMessageBox):
    """Dark Studio themed QMessageBox with LyricPulse branding, icon, and Windows dark titlebar."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(build_studio_qss())
        logo_icon = load_app_logo_icon()
        if not logo_icon.isNull():
            self.setWindowIcon(logo_icon)
        self.setMinimumWidth(390)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._apply_brand_badge(QMessageBox.Icon.Information)

    def _apply_brand_badge(self, icon: QMessageBox.Icon) -> None:
        kind_map = {
            QMessageBox.Icon.Information: "info",
            QMessageBox.Icon.Warning: "warning",
            QMessageBox.Icon.Critical: "critical",
            QMessageBox.Icon.Question: "question",
        }
        kind = kind_map.get(icon, "info")
        pm = make_dialog_brand_badge(kind, 52)
        if not pm.isNull():
            self.setIconPixmap(pm)

    def setIcon(self, icon: QMessageBox.Icon) -> None:  # noqa: N802
        super().setIcon(icon)
        self._apply_brand_badge(icon)

    def _style_buttons(self) -> None:
        default_btn = self.defaultButton()
        has_primary = False
        for btn in self.buttons():
            role = self.buttonRole(btn)
            if role == QMessageBox.ButtonRole.DestructiveRole:
                btn.setObjectName("DangerBtn")
            elif (btn is default_btn) or (
                not has_primary
                and role in (QMessageBox.ButtonRole.AcceptRole, QMessageBox.ButtonRole.YesRole)
            ):
                btn.setObjectName("PrimaryBtn")
                has_primary = True
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def exec(self) -> int:  # noqa: A003
        self._style_buttons()
        return super().exec()

    def showEvent(self, event) -> None:  # noqa: N802
        self._style_buttons()
        super().showEvent(event)
        apply_windows_dark_titlebar(self)

    @classmethod
    def _run_standard(
        cls,
        parent: Optional[QWidget],
        title: str,
        text: str,
        icon: QMessageBox.Icon,
        buttons: QMessageBox.StandardButton = QMessageBox.StandardButton.Ok,
        defaultButton: QMessageBox.StandardButton = QMessageBox.StandardButton.NoButton,
    ) -> QMessageBox.StandardButton:
        box = cls(parent)
        box.setWindowTitle(str(title or APP_NAME))
        box.setText(str(text or ""))
        box.setStandardButtons(buttons)
        if defaultButton != QMessageBox.StandardButton.NoButton:
            box.setDefaultButton(defaultButton)
        else:
            first_btn = box.button(QMessageBox.StandardButton.Ok) or box.button(QMessageBox.StandardButton.Yes)
            if first_btn is not None:
                box.setDefaultButton(first_btn)
        box.setIcon(icon)
        res = box.exec()
        try:
            return QMessageBox.StandardButton(res)
        except Exception:
            return QMessageBox.StandardButton.Ok

    @classmethod
    def information(  # noqa: N802
        cls,
        parent: Optional[QWidget],
        title: str,
        text: str,
        buttons: QMessageBox.StandardButton = QMessageBox.StandardButton.Ok,
        defaultButton: QMessageBox.StandardButton = QMessageBox.StandardButton.NoButton,
    ) -> QMessageBox.StandardButton:
        return cls._run_standard(parent, title, text, QMessageBox.Icon.Information, buttons, defaultButton)

    @classmethod
    def warning(  # noqa: N802
        cls,
        parent: Optional[QWidget],
        title: str,
        text: str,
        buttons: QMessageBox.StandardButton = QMessageBox.StandardButton.Ok,
        defaultButton: QMessageBox.StandardButton = QMessageBox.StandardButton.NoButton,
    ) -> QMessageBox.StandardButton:
        return cls._run_standard(parent, title, text, QMessageBox.Icon.Warning, buttons, defaultButton)

    @classmethod
    def critical(  # noqa: N802
        cls,
        parent: Optional[QWidget],
        title: str,
        text: str,
        buttons: QMessageBox.StandardButton = QMessageBox.StandardButton.Ok,
        defaultButton: QMessageBox.StandardButton = QMessageBox.StandardButton.NoButton,
    ) -> QMessageBox.StandardButton:
        return cls._run_standard(parent, title, text, QMessageBox.Icon.Critical, buttons, defaultButton)

    @classmethod
    def question(  # noqa: N802
        cls,
        parent: Optional[QWidget],
        title: str,
        text: str,
        buttons: QMessageBox.StandardButton = (
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        ),
        defaultButton: QMessageBox.StandardButton = QMessageBox.StandardButton.NoButton,
    ) -> QMessageBox.StandardButton:
        return cls._run_standard(parent, title, text, QMessageBox.Icon.Question, buttons, defaultButton)


class StudioInputDialog(QDialog):
    """Dark Studio themed text input dialog with LyricPulse header branding."""

    def __init__(
        self,
        parent: Optional[QWidget],
        title: str,
        prompt: str,
        text: str = "",
        ok_text: str = "OK",
        cancel_text: str = "Cancel",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(str(title or APP_NAME))
        self.setStyleSheet(build_studio_qss())
        logo_icon = load_app_logo_icon()
        if not logo_icon.isNull():
            self.setWindowIcon(logo_icon)
        self.setMinimumWidth(400)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QFrame()
        header.setObjectName("StudioDialogHeader")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(16, 10, 16, 10)
        hl.setSpacing(10)
        lbl_logo = QLabel()
        pm = load_app_logo_pixmap(22)
        if not pm.isNull():
            lbl_logo.setPixmap(pm)
        lbl_logo.setFixedSize(22, 22)
        hl.addWidget(lbl_logo)
        lbl_title = QLabel(str(title or APP_NAME))
        lbl_title.setStyleSheet(
            f"color: {StudioColors.TEXT_PRIMARY}; font-size: 13px; font-weight: 700; background: transparent;"
        )
        hl.addWidget(lbl_title, 1)
        outer.addWidget(header)

        body = QVBoxLayout()
        body.setContentsMargins(18, 14, 18, 16)
        body.setSpacing(10)

        lbl_prompt = QLabel(str(prompt or ""))
        lbl_prompt.setWordWrap(True)
        lbl_prompt.setStyleSheet(f"color: {StudioColors.TEXT_SECONDARY}; font-size: 12px;")
        body.addWidget(lbl_prompt)

        self.edit = QLineEdit(str(text or ""))
        self.edit.selectAll()
        body.addWidget(self.edit)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        self.btn_cancel = QPushButton(cancel_text)
        self.btn_cancel.setMinimumWidth(82)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_ok = QPushButton(ok_text)
        self.btn_ok.setObjectName("PrimaryBtn")
        self.btn_ok.setMinimumWidth(82)
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_ok)
        body.addLayout(btn_row)
        outer.addLayout(body)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_dark_titlebar(self)
        self.edit.setFocus()

    @classmethod
    def get_text(
        cls,
        parent: Optional[QWidget],
        title: str,
        prompt: str,
        text: str = "",
        ok_text: str = "OK",
        cancel_text: str = "Cancel",
    ) -> Tuple[str, bool]:
        dlg = cls(parent, title, prompt, text=text, ok_text=ok_text, cancel_text=cancel_text)
        ok = dlg.exec() == QDialog.DialogCode.Accepted
        return dlg.edit.text(), ok


