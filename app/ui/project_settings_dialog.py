from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from app.frame_rates import FRAME_RATE_CHOICES, format_frame_rate, normalize_frame_rate
from typing import Dict, List, Optional

from PySide6.QtCore import QEvent, QRectF, QRegularExpression, QSize, QUrl, Qt
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QRegularExpressionValidator,
)
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.i18n import normalize_language, tr
from app.ui.theme import (
    CompactComboBox,
    InspectorRow,
    MediaFilePill,
    ScrubbableDoubleSpinBox,
    ScrubbableSpinBox,
    ScrubNumberField,
    StudioColors,
    StudioToggleSwitch,
    _hex_to_rgba,
    _theme_settings_file_path,
    apply_windows_dark_titlebar,
    build_studio_qss,
    get_theme,
    load_app_logo_icon,
    make_settings_nav_icon,
)

AUTOSAVE_DEFAULTS: Dict[str, object] = {
    "autosave_enabled": False,
    "autosave_interval_min": 5,
    "autosave_max_backups": 10,
}
PROJECT_EXTRA_DEFAULTS: Dict[str, object] = {
    "time_signature": "4/4",
    "notes": "",
    "start_timecode": "00:00:00:00",
    "safe_area_pct": 90,
}
LABEL_WIDTH = 108
COLUMN_GAP = 14
TIMECODE_RE = re.compile(r"^\d{2}:\d{2}:\d{2}:\d{2}$")


def studio_cache_dir() -> Path:
    from app.preferences import cache_directory
    return cache_directory()


def load_user_settings() -> dict:
    path = _theme_settings_file_path()
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def load_autosave_settings() -> Dict[str, object]:
    data = load_user_settings()
    out = dict(AUTOSAVE_DEFAULTS)
    for key, default in AUTOSAVE_DEFAULTS.items():
        if key in data:
            try:
                out[key] = bool(data[key]) if isinstance(default, bool) else int(data[key])
            except Exception:
                out[key] = default
    return out


def save_user_settings(patch: dict) -> None:
    path = _theme_settings_file_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = load_user_settings()
        data.update(patch)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for f in path.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except OSError:
                pass
    except OSError:
        pass
    return total


def _format_size(n: int) -> str:
    size = float(max(0, n))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"


def _tabular(widget: QWidget) -> None:
    """Enable tabular (fixed-width) numerals when the Qt build/font supports the `tnum` feature."""
    try:
        f = QFont(widget.font())
        f.setFeature(QFont.Tag("tnum"), 1)
        widget.setFont(f)
    except Exception:
        pass


def _line_icon(kind: str, color: str = "#B0B0B6", size: int = 14) -> QIcon:
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(QPen(QColor(color), 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    if kind == "link":
        p.drawRoundedRect(QRectF(1.5, 5.0, 6.0, 4.0), 2.0, 2.0)
        p.drawRoundedRect(QRectF(6.5, 5.0, 6.0, 4.0), 2.0, 2.0)
    else:  # folder
        p.drawRoundedRect(QRectF(1.5, 3.8, 11.0, 7.4), 1.4, 1.4)
        p.drawLine(1.8, 3.8, 5.0, 3.8)
        p.drawLine(5.0, 3.8, 6.2, 5.2)
    p.end()
    return QIcon(pm)


class _ElidedLabel(QLabel):
    """Single-line label that elides the middle of long text and keeps the full text in its tooltip."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(24)
        self.set_full_text(text)

    def set_full_text(self, text: str) -> None:
        self._full = str(text or "")
        self.setToolTip(self._full)
        self._refresh()

    def setText(self, text: str) -> None:  # noqa: N802
        self.set_full_text(text)

    def _refresh(self) -> None:
        avail = max(24, self.width())
        super().setText(self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideMiddle, avail))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._refresh()

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange) and hasattr(self, "_full"):
            self._refresh()


def _build_ps_qss(theme_id: Optional[str] = None) -> str:
    """Build ProjectSettingsDialog stylesheet from the active or specified theme tokens."""
    if theme_id is not None:
        spec = get_theme(theme_id)
        panel_bg = spec.panel_bg
        main_bg = spec.main_bg
        elevated_bg = spec.elevated_bg
        border = spec.border
        hover_bg = StudioColors.HOVER_BG
        text_primary = spec.text_primary
        text_secondary = spec.text_secondary
        text_muted = spec.text_muted
        accent = spec.accent_primary
        accent_hover = spec.accent_primary_hover
        success = spec.success
        error = spec.error
    else:
        panel_bg = StudioColors.PANEL_BG
        main_bg = StudioColors.MAIN_BG
        elevated_bg = StudioColors.ELEVATED_BG
        border = StudioColors.BORDER
        hover_bg = StudioColors.HOVER_BG
        text_primary = StudioColors.TEXT_PRIMARY
        text_secondary = StudioColors.TEXT_SECONDARY
        text_muted = StudioColors.TEXT_MUTED
        accent = StudioColors.ACCENT_PRIMARY
        accent_hover = StudioColors.ACCENT_PRIMARY_HOVER
        success = StudioColors.SUCCESS
        error = StudioColors.ERROR

    nav_bg = QColor(panel_bg).darker(115).name() if QColor(panel_bg).isValid() else main_bg
    accent_tint_12 = _hex_to_rgba(accent, 0.12)
    elevated_tint_40 = _hex_to_rgba(elevated_bg, 0.40)

    return f"""
QDialog#ProjectSettingsDialog {{ background: {panel_bg}; }}
QFrame#PsNav {{ background: {nav_bg}; border: none; border-right: 1px solid {border}; }}
QPushButton#PsNavItem {{
    text-align: left; padding: 0 10px; min-height: 34px; max-height: 34px;
    border: none; border-left: 2px solid transparent; border-radius: 6px;
    background: transparent; color: {text_secondary}; font-size: 13px;
}}
QPushButton#PsNavItem:hover {{ background: {elevated_bg}; color: {text_primary}; }}
QPushButton#PsNavItem:checked {{
    background: {accent_tint_12}; color: {text_primary};
    border-left: 2px solid {accent};
}}
QScrollArea#PsScroll {{ border: none; background: {panel_bg}; }}
QWidget#PsPage {{ background: {panel_bg}; }}
QLabel#PsHeading {{ color: {text_primary}; font-size: 14px; font-weight: 600; background: transparent; }}
QFrame#PsDivider {{ background: {elevated_bg}; border: none; min-height: 1px; max-height: 1px; }}
QFrame#PsFooter {{ background: {panel_bg}; border: none; border-top: 1px solid {border}; }}
QLineEdit#PsInput, QPlainTextEdit#PsInput {{
    background: {elevated_bg}; border: 1px solid transparent; border-radius: 4px;
    padding: 2px 8px; color: {text_primary}; min-height: 24px;
    selection-background-color: {accent};
}}
QLineEdit#PsInput:focus, QPlainTextEdit#PsInput:focus {{ border: 1px solid {accent}; }}
QLabel#PsPathPill {{
    background: {elevated_bg}; border-radius: 4px; padding: 0 8px;
    color: {text_primary}; min-height: 28px; max-height: 28px;
}}
QFrame#PsMediaRow {{ background: {elevated_tint_40}; border: none; border-radius: 6px; }}
QLabel#PsMediaRole {{ color: {text_secondary}; font-size: 12px; background: transparent; }}
QLabel#PsMediaName {{ color: {text_primary}; font-size: 12px; background: transparent; }}
QLabel#PsMediaName[unset="true"] {{ color: {text_muted}; }}
QLabel#PsMediaSummary {{ color: {text_primary}; font-size: 12px; background: transparent; }}
QLabel#PsMediaSummary[state="ok"] {{ color: {success}; }}
QLabel#PsMediaSummary[state="bad"] {{ color: {error}; }}
QLabel#PsState {{ font-size: 11px; background: transparent; color: {text_muted}; }}
QLabel#PsState[state="ok"] {{ color: {success}; }}
QLabel#PsState[state="bad"] {{ color: {error}; }}
QLabel#PsHint {{ color: {text_secondary}; font-size: 11px; background: transparent; }}
QToolButton#PsIconBtn {{
    min-width: 24px; max-width: 24px; min-height: 24px; max-height: 24px;
    border: none; border-radius: 4px; background: transparent;
}}
QToolButton#PsIconBtn:hover {{ background: {hover_bg}; }}
QToolButton#PsStepBtn {{
    min-width: 28px; max-width: 28px; min-height: 28px; max-height: 28px;
    border: none; border-radius: 4px; background: {elevated_bg};
    color: {text_primary}; font-size: 15px;
}}
QToolButton#PsStepBtn:hover {{ background: {hover_bg}; }}
QPushButton#PsSecondaryBtn {{
    background: {elevated_bg}; color: {text_primary}; border: none;
    border-radius: 4px; padding: 0 12px; min-height: 28px; max-height: 28px;
}}
QPushButton#PsSecondaryBtn:hover {{ background: {hover_bg}; }}
QPushButton#PsSecondaryBtn:disabled {{ color: {text_muted}; }}
QPushButton#PsGhostBtn {{
    background: transparent; color: {text_secondary}; border: none;
    padding: 0 6px; min-height: 28px;
}}
QPushButton#PsGhostBtn:hover {{ color: {text_primary}; }}
QPushButton#PsSaveBtn {{
    background: {accent}; color: #FFFFFF; border: none; border-radius: 4px;
    padding: 0 18px; min-height: 30px; max-height: 30px; font-weight: 600;
}}
QPushButton#PsSaveBtn:hover {{ background: {accent_hover}; }}
"""


class ProjectSettingsDialog(QDialog):
    """Two-column NLE project settings: sidebar navigation, content workspace and sticky footer."""

    PRESET_RESOLUTIONS = ((1920, 1080), (3840, 2160), (1080, 1920))
    FPS_CHOICES = tuple(reversed(FRAME_RATE_CHOICES))

    def __init__(self, main_window, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent or main_window)
        self.setObjectName("ProjectSettingsDialog")
        self.main_window = main_window
        self.ui_lang = normalize_language(getattr(main_window, "ui_lang", "zh"))
        self.ui_theme: Optional[str] = getattr(main_window, "ui_theme", None)
        self.resize(880, 600)
        self.setMinimumSize(760, 520)
        self.setStyleSheet(build_studio_qss(self.ui_theme) + _build_ps_qss(self.ui_theme))
        logo_icon = load_app_logo_icon()
        if not logo_icon.isNull():
            self.setWindowIcon(logo_icon)
        L = self.ui_lang
        self.setWindowTitle(tr(L, "proj_settings_title"))

        self._proj: dict = getattr(main_window, "project", None) or {}
        self._style: dict = self._proj.get("style_preset") or {}
        self._extras: dict = dict(PROJECT_EXTRA_DEFAULTS)
        raw_extras = self._proj.get("project_settings")
        if isinstance(raw_extras, dict):
            self._extras.update({k: v for k, v in raw_extras.items() if k in PROJECT_EXTRA_DEFAULTS})
        self._autosave = load_autosave_settings()
        self._media_orig: Dict[str, str] = {}
        self._media_paths: Dict[str, str] = {}
        self._media_rows: List[tuple] = []
        self._syncing_canvas = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        outer.addLayout(body, 1)

        self._build_nav(body)
        self.stack = QStackedWidget()
        self.stack.setObjectName("PsStack")
        body.addWidget(self.stack, 1)

        self._build_page_general()
        self._build_page_canvas()
        self._build_page_media()
        self._build_page_cache()
        self._build_footer(outer)
        self._select_page(0)

    # ------------------------------------------------------------------ helpers
    def _build_nav(self, body: QHBoxLayout) -> None:
        L = self.ui_lang
        nav = QFrame()
        nav.setObjectName("PsNav")
        nav.setFixedWidth(172)
        nv = QVBoxLayout(nav)
        nv.setContentsMargins(8, 12, 8, 12)
        nv.setSpacing(4)
        self._nav_buttons: List[QPushButton] = []
        self._nav_icon_kinds: List[str] = []
        for idx, (key, icon_kind) in enumerate(
            (("ps2_nav_general", "general"), ("ps2_nav_canvas", "render"), ("ps2_nav_media", "sync"), ("ps2_nav_cache", "ai_models"))
        ):
            btn = QPushButton(tr(L, key).replace("&", "&&"))
            btn.setObjectName("PsNavItem")
            btn.setCheckable(True)
            btn.setAutoExclusive(True)
            btn.setIcon(make_settings_nav_icon(icon_kind))
            btn.setIconSize(QSize(16, 16))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self._select_page(i))
            nv.addWidget(btn)
            self._nav_buttons.append(btn)
            self._nav_icon_kinds.append(icon_kind)
        nv.addStretch(1)
        body.addWidget(nav, 0)

    def apply_theme(self, theme_id: Optional[str] = None) -> None:
        """Refresh dialog stylesheet and vector icons to match `theme_id`."""
        self.ui_theme = theme_id
        self.setStyleSheet(build_studio_qss(theme_id) + _build_ps_qss(theme_id))
        for btn, icon_kind in zip(self._nav_buttons, self._nav_icon_kinds):
            btn.setIcon(make_settings_nav_icon(icon_kind))

    def _select_page(self, index: int) -> None:
        index = max(0, min(index, self.stack.count() - 1))
        self.stack.setCurrentIndex(index)
        for i, b in enumerate(self._nav_buttons):
            b.setChecked(i == index)

    def _new_page(self, heading_key: str) -> QVBoxLayout:
        scroll = QScrollArea()
        scroll.setObjectName("PsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QWidget()
        page.setObjectName("PsPage")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(10)
        head = QLabel(tr(self.ui_lang, heading_key))
        head.setObjectName("PsHeading")
        lay.addWidget(head)
        div = QFrame()
        div.setObjectName("PsDivider")
        div.setFrameShape(QFrame.Shape.NoFrame)
        lay.addWidget(div)
        lay.addSpacing(4)
        scroll.setWidget(page)
        self.stack.addWidget(scroll)
        return lay

    def _row(self, label_key: str, control: QWidget, *, top: bool = False) -> InspectorRow:
        lbl = QLabel(tr(self.ui_lang, label_key))
        row = InspectorRow(lbl, control, label_width=LABEL_WIDTH, spacing=COLUMN_GAP, align_top=top)
        row.setMinimumHeight(max(32, row.minimumHeight()))
        return row

    @staticmethod
    def _make_input(text: str = "") -> QLineEdit:
        ed = QLineEdit(text)
        ed.setObjectName("PsInput")
        return ed

    def _make_spin_field(self, spin, prefix: str = "") -> ScrubNumberField:
        _tabular(spin)
        return ScrubNumberField(spin, prefix or None, height=28)

    # ------------------------------------------------------------------ page 1
    def _build_page_general(self) -> None:
        L = self.ui_lang
        lay = self._new_page("ps2_head_general")
        proj = self._proj

        self.ed_title = self._make_input(str(proj.get("title") or ""))
        self.ed_artist = self._make_input(str(proj.get("artist") or ""))
        lay.addWidget(self._row("ps2_lbl_title", self.ed_title))
        lay.addWidget(self._row("ps2_lbl_artist", self.ed_artist))

        self.sp_bpm = ScrubbableDoubleSpinBox()
        self.sp_bpm.setRange(30.0, 260.0)
        self.sp_bpm.setDecimals(1)
        self.sp_bpm.setSingleStep(1.0)
        self.sp_bpm.setSuffix(tr(L, "ps2_bpm_suffix"))
        self.sp_bpm.setValue(float(proj.get("bpm") or 120.0))
        bpm_field = self._make_spin_field(self.sp_bpm)
        bpm_field.setFixedWidth(120)
        self.btn_bpm_minus = QToolButton()
        self.btn_bpm_minus.setObjectName("PsStepBtn")
        self.btn_bpm_minus.setText("−")
        self.btn_bpm_minus.setToolTip(tr(L, "ps2_step_minus"))
        self.btn_bpm_minus.setAutoRepeat(True)
        self.btn_bpm_minus.clicked.connect(lambda: self.sp_bpm.setValue(self.sp_bpm.value() - self.sp_bpm.singleStep()))
        self.btn_bpm_plus = QToolButton()
        self.btn_bpm_plus.setObjectName("PsStepBtn")
        self.btn_bpm_plus.setText("+")
        self.btn_bpm_plus.setToolTip(tr(L, "ps2_step_plus"))
        self.btn_bpm_plus.setAutoRepeat(True)
        self.btn_bpm_plus.clicked.connect(lambda: self.sp_bpm.setValue(self.sp_bpm.value() + self.sp_bpm.singleStep()))
        self.combo_timesig = CompactComboBox()
        for ts in ("4/4", "3/4", "6/8", "2/4"):
            self.combo_timesig.addItem(ts, ts)
        ts_idx = self.combo_timesig.findData(str(self._extras.get("time_signature") or "4/4"))
        self.combo_timesig.setCurrentIndex(ts_idx if ts_idx >= 0 else 0)
        self.combo_timesig.setFixedWidth(84)
        tempo_wrap = QWidget()
        th = QHBoxLayout(tempo_wrap)
        th.setContentsMargins(0, 0, 0, 0)
        th.setSpacing(6)
        th.addWidget(bpm_field)
        th.addWidget(self.btn_bpm_minus)
        th.addWidget(self.btn_bpm_plus)
        th.addSpacing(14)
        self.lbl_timesig = QLabel(tr(L, "ps2_lbl_timesig"))
        self.lbl_timesig.setObjectName("InspectorLabel")
        th.addWidget(self.lbl_timesig)
        th.addWidget(self.combo_timesig)
        th.addStretch(1)
        lay.addWidget(self._row("ps2_lbl_tempo", tempo_wrap))

        self.ed_notes = QPlainTextEdit(str(self._extras.get("notes") or ""))
        self.ed_notes.setObjectName("PsInput")
        self.ed_notes.setPlaceholderText(tr(L, "ps2_notes_ph"))
        self.ed_notes.setFixedHeight(64)
        notes_row = self._row("ps2_lbl_notes", self.ed_notes, top=True)
        notes_row.setFixedHeight(68)
        lay.addWidget(notes_row)
        lay.addStretch(1)

    # ------------------------------------------------------------------ page 2
    def _build_page_canvas(self) -> None:
        L = self.ui_lang
        lay = self._new_page("ps2_head_canvas")
        style = self._style
        cur_w = int(style.get("video_width", 1920) or 1920)
        cur_h = int(style.get("video_height", 1080) or 1080)

        self.combo_res = CompactComboBox()
        self.combo_res.addItem(tr(L, "res_1080p"), (1920, 1080))
        self.combo_res.addItem(tr(L, "res_4k"), (3840, 2160))
        self.combo_res.addItem(tr(L, "res_vertical"), (1080, 1920))
        self.combo_res.addItem(tr(L, "ps2_res_custom"), None)
        lay.addWidget(self._row("ps2_lbl_res_preset", self.combo_res))

        self.sp_width = ScrubbableSpinBox()
        self.sp_width.setRange(16, 8192)
        self.sp_width.setSuffix(" px")
        self.sp_width.setValue(cur_w)
        self.sp_height = ScrubbableSpinBox()
        self.sp_height.setRange(16, 8192)
        self.sp_height.setSuffix(" px")
        self.sp_height.setValue(cur_h)
        size_wrap = QWidget()
        sh = QHBoxLayout(size_wrap)
        sh.setContentsMargins(0, 0, 0, 0)
        sh.setSpacing(8)
        sh.addWidget(self._make_spin_field(self.sp_width, tr(L, "ps2_w")), 1)
        sh.addWidget(self._make_spin_field(self.sp_height, tr(L, "ps2_h")), 1)
        lay.addWidget(self._row("ps2_lbl_canvas", size_wrap))
        self._sync_preset_from_size()
        self.combo_res.currentIndexChanged.connect(self._on_res_preset_changed)
        self.sp_width.valueChanged.connect(self._sync_preset_from_size)
        self.sp_height.valueChanged.connect(self._sync_preset_from_size)

        self.combo_fps = CompactComboBox()
        for fps_val in self.FPS_CHOICES:
            self.combo_fps.addItem(f"{fps_val} fps", fps_val)
        current_fps = normalize_frame_rate(style.get("fps", 60))
        idx_f = self.combo_fps.findData(current_fps)
        if idx_f < 0:
            self.combo_fps.addItem(f"{format_frame_rate(current_fps)} fps", current_fps)
            idx_f = self.combo_fps.count() - 1
        self.combo_fps.setCurrentIndex(idx_f)
        lay.addWidget(self._row("ps2_lbl_fps", self.combo_fps))

        self.combo_sr = CompactComboBox()
        self.combo_sr.addItem(tr(L, "ps2_sr_48"), 48000)
        self.combo_sr.addItem(tr(L, "ps2_sr_441"), 44100)
        idx_sr = self.combo_sr.findData(int(self._proj.get("sample_rate", 44100) or 44100))
        self.combo_sr.setCurrentIndex(idx_sr if idx_sr >= 0 else 1)
        lay.addWidget(self._row("ps2_lbl_sr", self.combo_sr))

        self.ed_start_tc = self._make_input(str(self._extras.get("start_timecode") or "00:00:00:00"))
        self.ed_start_tc.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d{0,2}(:\d{0,2}){0,3}")))
        self.ed_start_tc.setMaximumWidth(140)
        _tabular(self.ed_start_tc)
        lay.addWidget(self._row("ps2_lbl_tc", self.ed_start_tc))

        self.chk_safe = StudioToggleSwitch()
        self.chk_safe.setChecked(bool(getattr(getattr(self.main_window, "chk_safe_guide", None), "isChecked", lambda: False)()))
        self.combo_safe = CompactComboBox()
        self.combo_safe.addItem(tr(L, "ps2_safe_90"), 90)
        self.combo_safe.addItem(tr(L, "ps2_safe_85"), 85)
        idx_s = self.combo_safe.findData(int(self._extras.get("safe_area_pct", 90) or 90))
        self.combo_safe.setCurrentIndex(idx_s if idx_s >= 0 else 0)
        self.combo_safe.setEnabled(self.chk_safe.isChecked())
        self.chk_safe.toggled.connect(self.combo_safe.setEnabled)
        safe_wrap = QWidget()
        sfh = QHBoxLayout(safe_wrap)
        sfh.setContentsMargins(0, 0, 0, 0)
        sfh.setSpacing(10)
        sfh.addWidget(self.chk_safe, 0)
        sfh.addWidget(self.combo_safe, 1)
        lay.addWidget(self._row("ps2_lbl_safe", safe_wrap))
        lay.addStretch(1)

    def _on_res_preset_changed(self) -> None:
        if self._syncing_canvas:
            return
        data = self.combo_res.currentData()
        if isinstance(data, (tuple, list)) and len(data) == 2:
            self._syncing_canvas = True
            try:
                self.sp_width.setValue(int(data[0]))
                self.sp_height.setValue(int(data[1]))
            finally:
                self._syncing_canvas = False

    def _sync_preset_from_size(self, *_args) -> None:
        if self._syncing_canvas:
            return
        size = (int(self.sp_width.value()), int(self.sp_height.value()))
        target = self.combo_res.count() - 1
        for i in range(self.combo_res.count()):
            if self.combo_res.itemData(i) == size:
                target = i
                break
        self._syncing_canvas = True
        try:
            self.combo_res.setCurrentIndex(target)
        finally:
            self._syncing_canvas = False

    # ------------------------------------------------------------------ page 3
    def _media_keys(self) -> List[tuple]:
        """(storage key, role label, always_show) for every dependency slot."""
        L = self.ui_lang
        keys = [
            ("source_media_path", tr(L, "ps2_role_source"), True),
            ("audio_path", tr(L, "ps2_role_audio"), True),
            ("vocal_stem_path", tr(L, "ps2_role_vocal"), True),
            ("instrumental_audio_path", tr(L, "ps2_role_inst"), True),
            ("background_media_path", tr(L, "ps2_role_bg"), False),
        ]
        for idx, trk in enumerate(self._proj.get("audio_tracks") or []):
            name = str((trk or {}).get("name") or f"A{idx + 1}")
            keys.append((f"audio_tracks:{idx}", f"A{idx + 1} · {name}", False))
        return keys

    def _read_project_media(self) -> None:
        proj = self._proj
        self._media_orig = {}
        for key, _role, _always in self._media_keys():
            if key.startswith("audio_tracks:"):
                trk = (proj.get("audio_tracks") or [])[int(key.split(":")[1])] or {}
                self._media_orig[key] = str(trk.get("file_path") or "").strip()
            else:
                self._media_orig[key] = str(proj.get(key) or "").strip()
        self._media_paths = dict(self._media_orig)

    def _build_page_media(self) -> None:
        lay = self._new_page("ps2_head_media")
        L = self.ui_lang
        self._read_project_media()

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 6)
        self.lbl_media_summary = QLabel("")
        self.lbl_media_summary.setObjectName("PsMediaSummary")
        _tabular(self.lbl_media_summary)
        bar.addWidget(self.lbl_media_summary, 1)
        self.btn_rescan = QPushButton(tr(L, "ps2_rescan"))
        self.btn_rescan.setObjectName("PsSecondaryBtn")
        self.btn_rescan.clicked.connect(self._rebuild_media_rows)
        bar.addWidget(self.btn_rescan, 0)
        lay.addLayout(bar)

        self.media_list_host = QWidget()
        self.media_list_layout = QVBoxLayout(self.media_list_host)
        self.media_list_layout.setContentsMargins(0, 0, 0, 0)
        self.media_list_layout.setSpacing(6)
        lay.addWidget(self.media_list_host)
        lay.addStretch(1)
        self._rebuild_media_rows()

    def _display_name(self, key: str, path_str: str) -> str:
        L = self.ui_lang
        if not path_str:
            return "—"
        if key in ("vocal_stem_path", "instrumental_audio_path") and MediaFilePill._is_internal_cache_stem(path_str):
            return tr(L, "ps2_cache_vocal" if key == "vocal_stem_path" else "ps2_cache_inst")
        return Path(path_str).name or path_str

    def _rebuild_media_rows(self) -> None:
        L = self.ui_lang
        while self.media_list_layout.count():
            item = self.media_list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._media_rows = []
        total = ok = missing = 0
        for key, role, always in self._media_keys():
            path_str = self._media_paths.get(key, "")
            if not path_str and not always:
                continue
            exists = bool(path_str) and Path(path_str).exists()
            if path_str:
                total += 1
                ok += 1 if exists else 0
                missing += 0 if exists else 1

            row = QFrame()
            row.setObjectName("PsMediaRow")
            rh = QHBoxLayout(row)
            rh.setContentsMargins(12, 10, 10, 10)
            rh.setSpacing(10)
            lbl_role = QLabel(role)
            lbl_role.setObjectName("PsMediaRole")
            lbl_role.setFixedWidth(88)
            name = _ElidedLabel(self._display_name(key, path_str))
            name.setObjectName("PsMediaName")
            name.setProperty("unset", "false" if path_str else "true")
            name.setToolTip(path_str)
            lbl_state = QLabel(tr(L, "ps2_state_linked" if exists else ("ps2_state_missing" if path_str else "ps2_state_unset")))
            lbl_state.setObjectName("PsState")
            lbl_state.setProperty("state", "ok" if exists else ("bad" if path_str else "none"))
            btn_relink = QToolButton()
            btn_relink.setObjectName("PsIconBtn")
            btn_relink.setIcon(_line_icon("link"))
            btn_relink.setToolTip(tr(L, "ps2_relink"))
            btn_relink.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_relink.clicked.connect(lambda _=False, k=key: self._relink_media(k))
            btn_reveal = QToolButton()
            btn_reveal.setObjectName("PsIconBtn")
            btn_reveal.setIcon(_line_icon("folder"))
            btn_reveal.setToolTip(tr(L, "ps2_reveal"))
            btn_reveal.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_reveal.setEnabled(bool(path_str))
            btn_reveal.clicked.connect(lambda _=False, k=key: self._reveal_media(k))
            rh.addWidget(lbl_role, 0)
            rh.addWidget(name, 1)
            rh.addWidget(lbl_state, 0)
            rh.addWidget(btn_relink, 0)
            rh.addWidget(btn_reveal, 0)
            self.media_list_layout.addWidget(row)
            self._media_rows.append((key, row, name, lbl_state))

        if total == 0:
            text, state = tr(L, "ps2_media_none"), "none"
        elif missing:
            text, state = tr(L, "ps2_media_missing", missing=missing, ok=ok, total=total), "bad"
        else:
            text, state = tr(L, "ps2_media_ok", ok=ok, total=total), "ok"
        self.lbl_media_summary.setText(text)
        self.lbl_media_summary.setProperty("state", state)
        self.lbl_media_summary.style().unpolish(self.lbl_media_summary)
        self.lbl_media_summary.style().polish(self.lbl_media_summary)

    def _relink_media(self, key: str) -> None:
        cur = self._media_paths.get(key, "")
        start = str(Path(cur).parent) if cur and Path(cur).parent.exists() else str(
            getattr(self.main_window, "_last_dialog_dir", "") or ""
        )
        path, _ = QFileDialog.getOpenFileName(self, tr(self.ui_lang, "ps2_relink_title"), start)
        if path:
            self._media_paths[key] = path
            self._rebuild_media_rows()

    def _reveal_media(self, key: str) -> None:
        p = Path(self._media_paths.get(key, "") or "")
        folder = p if p.is_dir() else p.parent
        while not folder.exists() and folder != folder.parent:
            folder = folder.parent
        if folder.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ------------------------------------------------------------------ page 4
    def _build_page_cache(self) -> None:
        L = self.ui_lang
        lay = self._new_page("ps2_head_cache")

        cache_dir = studio_cache_dir()
        self.lbl_cache_path = _ElidedLabel(str(cache_dir))
        self.lbl_cache_path.setObjectName("PsPathPill")
        self.lbl_cache_path.setToolTip(str(cache_dir))
        self.btn_open_cache = QPushButton(tr(L, "ps2_btn_open"))
        self.btn_open_cache.setObjectName("PsSecondaryBtn")
        self.btn_open_cache.clicked.connect(self._open_cache_dir)
        cache_wrap = QWidget()
        ch = QHBoxLayout(cache_wrap)
        ch.setContentsMargins(0, 0, 0, 0)
        ch.setSpacing(8)
        ch.addWidget(self.lbl_cache_path, 1)
        ch.addWidget(self.btn_open_cache, 0)
        lay.addWidget(self._row("ps2_lbl_cache", cache_wrap))

        self.btn_clear_cache = QPushButton(tr(L, "ps2_btn_clear"))
        self.btn_clear_cache.setObjectName("PsSecondaryBtn")
        self.btn_clear_cache.clicked.connect(self._clear_cache)
        self.lbl_cache_size = QLabel("")
        self.lbl_cache_size.setObjectName("PsHint")
        _tabular(self.lbl_cache_size)
        clear_wrap = QWidget()
        clh = QHBoxLayout(clear_wrap)
        clh.setContentsMargins(0, 0, 0, 0)
        clh.setSpacing(10)
        clh.addWidget(self.btn_clear_cache, 0)
        clh.addWidget(self.lbl_cache_size, 1)
        lay.addWidget(InspectorRow(None, clear_wrap, label_width=LABEL_WIDTH, spacing=COLUMN_GAP))
        self._refresh_cache_size()

        self.chk_autosave = StudioToggleSwitch()
        self.chk_autosave.setChecked(bool(self._autosave["autosave_enabled"]))
        lay.addWidget(self._row("ps2_lbl_autosave", self.chk_autosave))

        self.combo_interval = CompactComboBox()
        for n in (3, 5, 10):
            self.combo_interval.addItem(tr(L, "ps2_interval_n", n=n), n)
        idx_i = self.combo_interval.findData(int(self._autosave["autosave_interval_min"]))
        self.combo_interval.setCurrentIndex(idx_i if idx_i >= 0 else 1)
        self.combo_interval.setMaximumWidth(180)
        lay.addWidget(self._row("ps2_lbl_interval", self.combo_interval))

        self.sp_backups = ScrubbableSpinBox()
        self.sp_backups.setRange(1, 50)
        self.sp_backups.setSuffix(tr(L, "ps2_backups_suffix"))
        self.sp_backups.setValue(int(self._autosave["autosave_max_backups"]))
        backups_field = self._make_spin_field(self.sp_backups)
        backups_field.setFixedWidth(120)
        lay.addWidget(self._row("ps2_lbl_backups", backups_field))

        self.chk_autosave.toggled.connect(self._sync_autosave_enabled)
        self._sync_autosave_enabled(self.chk_autosave.isChecked())
        lay.addStretch(1)

    def _sync_autosave_enabled(self, on: bool) -> None:
        self.combo_interval.setEnabled(bool(on))
        self.sp_backups.setEnabled(bool(on))

    def _refresh_cache_size(self) -> None:
        self.lbl_cache_size.setText(tr(self.ui_lang, "ps2_cache_size", size=_format_size(_dir_size_bytes(studio_cache_dir()))))

    def _open_cache_dir(self) -> None:
        d = studio_cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _clear_cache(self) -> None:
        d = studio_cache_dir()
        before = _dir_size_bytes(d)
        if d.exists():
            for child in d.iterdir():
                try:
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink()
                except OSError:
                    pass
        freed = max(0, before - _dir_size_bytes(d))
        self._refresh_cache_size()
        sb = getattr(self.main_window, "statusBar", None)
        if callable(sb):
            try:
                sb().showMessage(tr(self.ui_lang, "ps2_cache_cleared", size=_format_size(freed)), 3000)
            except Exception:
                pass

    # ------------------------------------------------------------------ footer
    def _build_footer(self, outer: QVBoxLayout) -> None:
        L = self.ui_lang
        footer = QFrame()
        footer.setObjectName("PsFooter")
        footer.setFixedHeight(52)
        fh = QHBoxLayout(footer)
        fh.setContentsMargins(20, 0, 20, 0)
        fh.setSpacing(10)
        self.btn_reset = QPushButton(tr(L, "ps2_reset"))
        self.btn_reset.setObjectName("PsGhostBtn")
        self.btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset.clicked.connect(self._reset_defaults)
        fh.addWidget(self.btn_reset, 0)
        fh.addStretch(1)
        self.btn_cancel = QPushButton(tr(L, "ps_btn_cancel"))
        self.btn_cancel.setObjectName("PsSecondaryBtn")
        self.btn_cancel.setMinimumWidth(84)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_save = QPushButton(tr(L, "ps_btn_save"))
        self.btn_save.setObjectName("PsSaveBtn")
        self.btn_save.setMinimumWidth(96)
        self.btn_save.setDefault(True)
        self.btn_save.clicked.connect(self._apply_and_accept)
        fh.addWidget(self.btn_cancel, 0)
        fh.addWidget(self.btn_save, 0)
        outer.addWidget(footer, 0)

    def _reset_defaults(self) -> None:
        """Reset canvas/audio/timeline/auto-save controls (not title, artist, tempo, notes or media links)."""
        self.sp_width.setValue(1920)
        self.sp_height.setValue(1080)
        self.combo_fps.setCurrentIndex(max(0, self.combo_fps.findData(60)))
        self.combo_sr.setCurrentIndex(max(0, self.combo_sr.findData(44100)))
        self.ed_start_tc.setText("00:00:00:00")
        self.chk_safe.setChecked(False)
        self.combo_safe.setCurrentIndex(max(0, self.combo_safe.findData(90)))
        self.combo_timesig.setCurrentIndex(max(0, self.combo_timesig.findData("4/4")))
        self.chk_autosave.setChecked(bool(AUTOSAVE_DEFAULTS["autosave_enabled"]))
        self.combo_interval.setCurrentIndex(max(0, self.combo_interval.findData(AUTOSAVE_DEFAULTS["autosave_interval_min"])))
        self.sp_backups.setValue(int(AUTOSAVE_DEFAULTS["autosave_max_backups"]))

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_dark_titlebar(self)

    # ------------------------------------------------------------------ save
    def _apply_media_changes(self, proj: dict) -> None:
        mw = self.main_window
        for key, new_path in self._media_paths.items():
            if new_path == self._media_orig.get(key, ""):
                continue
            if key.startswith("audio_tracks:"):
                tracks = proj.get("audio_tracks") or []
                idx = int(key.split(":")[1])
                if 0 <= idx < len(tracks) and isinstance(tracks[idx], dict):
                    tracks[idx]["file_path"] = new_path
                continue
            proj[key] = new_path or None
            if key == "source_media_path" and new_path:
                mw._audio_path = new_path
            elif key == "instrumental_audio_path":
                mw._inst_override_path = new_path
                ed = getattr(mw, "ed_inst_audio", None)
                if ed is not None:
                    ed.blockSignals(True)
                    ed.setText(new_path)
                    ed.blockSignals(False)
            elif key == "background_media_path":
                mw._bg_media_path = new_path
                ed = getattr(mw, "ed_bg_media", None)
                if ed is not None:
                    ed.blockSignals(True)
                    ed.setText(new_path)
                    ed.blockSignals(False)

    def _apply_and_accept(self) -> None:
        mw = self.main_window
        proj = getattr(mw, "project", None)
        width, height = int(self.sp_width.value()), int(self.sp_height.value())
        fps_val = self.combo_fps.currentData()
        tc = self.ed_start_tc.text().strip()
        if not TIMECODE_RE.match(tc):
            tc = "00:00:00:00"

        save_user_settings(
            {
                "autosave_enabled": bool(self.chk_autosave.isChecked()),
                "autosave_interval_min": int(self.combo_interval.currentData() or 5),
                "autosave_max_backups": int(self.sp_backups.value()),
            }
        )
        if proj is not None:
            proj["title"] = self.ed_title.text().strip()
            proj["artist"] = self.ed_artist.text().strip()
            proj["bpm"] = float(self.sp_bpm.value())
            proj["sample_rate"] = int(self.combo_sr.currentData() or 44100)
            proj["project_settings"] = {
                "time_signature": str(self.combo_timesig.currentData() or "4/4"),
                "notes": self.ed_notes.toPlainText().strip(),
                "start_timecode": tc,
                "safe_area_pct": int(self.combo_safe.currentData() or 90),
            }
            style = proj.setdefault("style_preset", {})
            style["video_width"] = width
            style["video_height"] = height
            if fps_val:
                style["fps"] = normalize_frame_rate(fps_val)
            self._apply_media_changes(proj)

            if hasattr(mw, "ed_title"):
                mw.ed_title.blockSignals(True)
                mw.ed_title.setText(proj["title"])
                mw.ed_title.blockSignals(False)
            if hasattr(mw, "ed_artist"):
                mw.ed_artist.blockSignals(True)
                mw.ed_artist.setText(proj["artist"])
                mw.ed_artist.blockSignals(False)
            if hasattr(mw, "export_res_combo"):
                r_idx = mw.export_res_combo.findData((width, height))
                if r_idx >= 0:
                    mw.export_res_combo.setCurrentIndex(r_idx)
            if hasattr(mw, "export_fps_combo") and fps_val:
                f_idx = mw.export_fps_combo.findData(normalize_frame_rate(fps_val))
                if f_idx >= 0:
                    mw.export_fps_combo.setCurrentIndex(f_idx)
            safe_chk = getattr(mw, "chk_safe_guide", None)
            if safe_chk is not None and safe_chk.isChecked() != self.chk_safe.isChecked():
                safe_chk.setChecked(self.chk_safe.isChecked())
            if hasattr(mw, "_persist_project"):
                mw._persist_project("edit_project_settings")
            if hasattr(mw, "_refresh_views"):
                mw._refresh_views()
        if hasattr(mw, "_apply_autosave_settings"):
            mw._apply_autosave_settings()
        self.accept()
