from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QEvent, QKeyCombination, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QStyleOptionViewItem,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.i18n import normalize_language, tr
from app.ui.project_settings_dialog import ProjectSettingsDialog  # noqa: F401  (re-exported)
from app.ui.theme import (
    APP_NAME,
    StudioColors,
    _theme_settings_file_path,
    apply_windows_dark_titlebar,
    build_studio_qss,
    default_mono_font_name,
    load_app_logo_icon,
    load_app_logo_pixmap,
    mono_font_family,
)


class _CategoryPillDelegate(QStyledItemDelegate):
    """Renders shortcut category column as a clean neutral dark studio badge pill."""

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:  # noqa: N802
        txt = str(index.data() or "")
        fm = QFontMetrics(option.font)
        w = fm.horizontalAdvance(txt) + 34
        return QSize(max(116, w), 34)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:  # noqa: N802
        txt = str(index.data() or "")
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fm = QFontMetrics(option.font)
        pill_w = min(option.rect.width() - 16, fm.horizontalAdvance(txt) + 18)
        pill_h = 22
        pill_x = float(option.rect.x() + 10)
        pill_y = float(option.rect.y() + (option.rect.height() - pill_h) * 0.5)
        pill_rect = QRectF(pill_x, pill_y, float(pill_w), float(pill_h))
        painter.setBrush(QColor("#222227"))
        painter.setPen(QPen(QColor("#36363E"), 1.0))
        painter.drawRoundedRect(pill_rect, 5.0, 5.0)
        painter.setPen(QColor(StudioColors.TEXT_PRIMARY))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, txt)
        painter.restore()


class _KeycapDelegate(QStyledItemDelegate):
    """Renders keyboard shortcut strings as crisp right-aligned keycap badges.

    Item roles: ``Qt.UserRole`` = customized flag, ``Qt.UserRole + 1`` = capture-mode flag.
    """

    ROLE_MODIFIED = int(Qt.ItemDataRole.UserRole)
    ROLE_CAPTURING = int(Qt.ItemDataRole.UserRole) + 1

    @staticmethod
    def _tokenize(combo_text: str) -> List[List[str]]:
        raw = str(combo_text or "").strip()
        if raw == "/":
            return [["/"]]
        groups = [g.strip() for g in raw.split(" / ") if g.strip()]
        out: List[List[str]] = []
        for g in groups:
            if "+" in g and g != "+" and not g.endswith("++"):
                parts = [p.strip() for p in g.split("+") if p.strip()]
                out.append(parts if parts else [g])
            elif g.endswith("++"):
                parts = [p.strip() for p in g[:-2].split("+") if p.strip()] + ["+"]
                out.append(parts)
            else:
                out.append([g])
        return out

    def _keycap_font(self, base: QFont) -> QFont:
        f = QFont(base)
        f.setFamily(default_mono_font_name())
        f.setPixelSize(12)
        f.setWeight(QFont.Weight.DemiBold)
        return f

    def _measure(self, fm: QFontMetrics, groups: List[List[str]]) -> float:
        total = 0.0
        for gi, keys in enumerate(groups):
            if gi > 0:
                total += 16.0
            for ki, key in enumerate(keys):
                if ki > 0:
                    total += 12.0
                total += float(max(22, fm.horizontalAdvance(key) + 14))
        return total

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:  # noqa: N802
        txt = str(index.data() or "")
        fm = QFontMetrics(self._keycap_font(option.font))
        return QSize(max(130, int(self._measure(fm, self._tokenize(txt))) + 24), 34)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:  # noqa: N802
        txt = str(index.data() or "")
        if not txt:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        kf = self._keycap_font(option.font)
        painter.setFont(kf)
        fm = QFontMetrics(kf)
        cy = float(option.rect.y() + option.rect.height() * 0.5)
        cap_h = 22.0
        cap_y = cy - cap_h * 0.5

        if bool(index.data(self.ROLE_CAPTURING)):
            f = QFont(kf)
            f.setItalic(True)
            painter.setFont(f)
            rect = QRectF(option.rect.adjusted(8, 6, -8, -6))
            painter.setBrush(QColor(StudioColors.ACCENT_PRIMARY_BG))
            painter.setPen(QPen(QColor(StudioColors.ACCENT_PRIMARY), 1.0))
            painter.drawRoundedRect(rect, 5.0, 5.0)
            painter.setPen(QColor(StudioColors.ACCENT_CYAN))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, txt)
            painter.restore()
            return

        modified = bool(index.data(self.ROLE_MODIFIED))
        groups = self._tokenize(txt)
        total_w = self._measure(fm, groups)
        x = float(option.rect.right()) - 10.0 - total_w
        x = max(float(option.rect.x() + 6), x)
        face = QColor("#232327")
        border = QColor("#3A3A40")
        bottom = QColor("#3A3A40")
        text_col = QColor(StudioColors.ACCENT_CYAN if modified else StudioColors.TEXT_PRIMARY)
        for gi, keys in enumerate(groups):
            if gi > 0:
                painter.setPen(QColor(StudioColors.TEXT_MUTED))
                painter.drawText(QRectF(x, cap_y, 14.0, cap_h), Qt.AlignmentFlag.AlignCenter, "/")
                x += 16.0
            for ki, key in enumerate(keys):
                if ki > 0:
                    painter.setPen(QColor(StudioColors.TEXT_MUTED))
                    painter.drawText(QRectF(x, cap_y, 10.0, cap_h), Qt.AlignmentFlag.AlignCenter, "+")
                    x += 12.0
                cap_w = float(max(22, fm.horizontalAdvance(key) + 14))
                cap_rect = QRectF(x, cap_y, cap_w, cap_h)
                # Thicker bottom edge for a tactile keycap look.
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(bottom)
                painter.drawRoundedRect(cap_rect.adjusted(0.0, 0.0, 0.0, 1.5), 4.0, 4.0)
                painter.setBrush(face)
                painter.setPen(QPen(border, 1.0))
                painter.drawRoundedRect(cap_rect.adjusted(0.5, 0.5, -0.5, -0.5), 4.0, 4.0)
                painter.setPen(text_col)
                painter.drawText(cap_rect, Qt.AlignmentFlag.AlignCenter, key)
                x += cap_w
        painter.restore()


class KeyboardShortcutsWidget(QWidget):
    """Interactive grouped shortcut editor (search, category pills, scheme presets, key capture)."""

    shortcut_changed = Signal(str, str)

    _GROUP_KEYS = ("sc_grp_transport", "sc_grp_timing", "sc_grp_timeline", "sc_grp_project")
    _ROLE_ACTION_ID = int(Qt.ItemDataRole.UserRole) + 10

    # (group key, action id, i18n action key, default shortcut template, rebindable)
    # `{mod}` -> Ctrl+ / ⌘ ; `{fs}` -> fullscreen shortcut text
    # Old IDs remain primary commands so saved bindings remain backward compatible.
    # Split multi-command rows: each physical keyboard action can now be rebound independently.
    _ACTIONS = (
        ("sc_grp_transport", "play", "sc_act_play", "Space", True),
        ("sc_grp_transport", "pause", "sc_pause", "K", True),
        ("sc_grp_transport", "play_forward", "sc_forward", "L", True),
        ("sc_grp_transport", "frame", "sc_act_frame", "←", True),
        ("sc_grp_transport", "frame_next", "sc_frame_next", "→", True),
        ("sc_grp_transport", "line", "sc_act_line", "↑", True),
        ("sc_grp_transport", "line_next", "sc_line_next", "↓", True),
        ("sc_grp_timing", "tap", "sc_act_tap", "J / Space (Rec)", True),
        ("sc_grp_timing", "rest", "sc_act_rest", "Enter", True),
        ("sc_grp_timing", "undo_tap", "sc_act_undo_tap", "Backspace", True),
        ("sc_grp_timing", "prev_next_tok", "sc_act_prev_next_tok", ",", True),
        ("sc_grp_timing", "next_tok", "sc_next_tok", ".", True),
        ("sc_grp_timing", "split_merge", "sc_act_split_merge", "S", True),
        ("sc_grp_timing", "merge", "sc_merge", "M", True),
        ("sc_grp_timing", "verify", "sc_act_verify", "Shift+V", True),
        ("sc_grp_timing", "shift_line", "sc_act_shift_line", ";", True),
        ("sc_grp_timing", "shift_line_next", "sc_shift_next", "'", True),
        ("sc_grp_timeline", "select_tool", "sc_act_select_tool", "V", True),
        ("sc_grp_timeline", "razor_tool", "sc_act_razor_tool", "C", True),
        ("sc_grp_timeline", "pan", "sc_act_pan", "Middle-Drag / Alt+Drag", False),
        ("sc_grp_timeline", "zoom", "sc_act_zoom", "{mod}Wheel", False),
        ("sc_grp_timeline", "fit", "sc_act_fit", "F", True),
        ("sc_grp_project", "new_open_save", "sc_act_new_open_save", "{mod}N", True),
        ("sc_grp_project", "open_project", "sc_open", "{mod}O", True),
        ("sc_grp_project", "save_project", "sc_save", "{mod}S", True),
        ("sc_grp_project", "save_as", "sc_save_as", "Shift+{mod}S", True),
        ("sc_grp_project", "undo_redo", "sc_act_undo_redo", "{mod}Z", True),
        ("sc_grp_project", "redo", "sc_redo", "Shift+{mod}Z", True),
        ("sc_grp_project", "maximize_stage", "sc_maximize", "`", True),
        ("sc_grp_project", "fullscreen", "sc_act_fullscreen", "{fs}", True),
        ("sc_grp_project", "import_audio", "sc_import_audio", "{mod}I", True),
        ("sc_grp_project", "export_video", "sc_export_video", "{mod}M", True),
    )
    _ACTION_TEXT = {
        "sc_act_play": ("播放 / 暂停", "播放 / 暫停", "Play / Pause"),
        "sc_pause": ("暂停播放", "暫停播放", "Pause playback"),
        "sc_forward": ("正向走带", "正向走帶", "Play forward"),
        "sc_act_frame": ("向前一帧", "向前一格", "Previous frame"),
        "sc_frame_next": ("向后一帧", "向後一格", "Next frame"),
        "sc_act_line": ("上一句", "上一句", "Previous line"),
        "sc_line_next": ("下一句", "下一句", "Next line"),
        "sc_act_prev_next_tok": ("上一个字", "上一個字", "Previous token"),
        "sc_next_tok": ("下一个字", "下一個字", "Next token"),
        "sc_act_split_merge": ("拆分当前字", "拆分目前字", "Split token"),
        "sc_merge": ("合并当前字", "合併目前字", "Merge token"),
        "sc_act_shift_line": ("整句前移 50 ms", "整句前移 50 ms", "Shift line earlier 50 ms"),
        "sc_shift_next": ("整句后移 50 ms", "整句後移 50 ms", "Shift line later 50 ms"),
        "sc_act_new_open_save": ("新建工程", "新增專案", "New project"),
        "sc_open": ("打开工程", "開啟專案", "Open project"),
        "sc_save": ("保存工程", "儲存專案", "Save project"),
        "sc_save_as": ("工程另存为", "專案另存新檔", "Save project as"),
        "sc_act_undo_redo": ("撤销", "復原", "Undo"),
        "sc_redo": ("重做", "重做", "Redo"),
        "sc_maximize": ("最大化舞台", "最大化舞台", "Maximize stage"),
        "sc_import_audio": ("导入音频", "匯入音訊", "Import audio"),
        "sc_export_video": ("导出视频", "匯出影片", "Export video"),
    }

    def _action_text(self, key):
        copy = self._ACTION_TEXT.get(key)
        return copy[{"zh":0,"zh-TW":1,"en":2}[self.ui_lang]] if copy else tr(self.ui_lang, key)

    # Premiere Pro style preset applied as overrides (action id -> shortcut text).
    PREMIERE_PRESET: Dict[str, str] = {
        "play": "Space",
        "split_merge": "Ctrl+K",
        "fit": "\\",
        "fullscreen": "`",
        "maximize_stage": "Shift+`",
    }

    def __init__(self, ui_lang: str = "zh", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.ui_lang = normalize_language(ui_lang)
        self._active_group_key: str = ""
        self._row_group_keys: List[str] = []
        self._row_kinds: List[str] = []  # "header" | "item"
        self._row_action_ids: List[str] = []
        self._capture_row: int = -1
        self._status_kind: str = ""
        self._overrides: Dict[str, str] = self._load_overrides()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # --- Toolbar: search + pills (left) | scheme preset + reset all (right)
        tb = QHBoxLayout()
        tb.setContentsMargins(0, 0, 0, 0)
        tb.setSpacing(6)

        self.ed_search = QLineEdit()
        self.ed_search.setObjectName("SettingsSearchInput")
        self.ed_search.setClearButtonEnabled(True)
        self.ed_search.setMinimumWidth(150)
        self.ed_search.setMaximumWidth(220)
        self.ed_search.textChanged.connect(self._apply_filters)
        tb.addWidget(self.ed_search)

        filters = QHBoxLayout()
        filters.setSpacing(4)
        self._filter_btn_group = QButtonGroup(self)
        self._filter_btn_group.setExclusive(True)
        self._filter_buttons: Dict[str, QPushButton] = {}
        for gkey in ("", *self._GROUP_KEYS):
            btn = QPushButton()
            btn.setObjectName("ShortcutFilterChip")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, gk=gkey: self._set_group_filter(gk))
            self._filter_btn_group.addButton(btn)
            self._filter_buttons[gkey] = btn
            filters.addWidget(btn)
        self._filter_buttons[""].setChecked(True)
        tb.addStretch(1)

        self.combo_scheme = QComboBox()
        self.combo_scheme.addItem("", "default")
        self.combo_scheme.addItem("", "premiere")
        self.combo_scheme.currentIndexChanged.connect(self._on_scheme_changed)
        tb.addWidget(self.combo_scheme)

        self.btn_reset_all = QPushButton()
        self.btn_reset_all.setObjectName("GhostBtn")
        self.btn_reset_all.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_all.clicked.connect(self.reset_all)
        tb.addWidget(self.btn_reset_all)
        layout.addLayout(tb)
        filters.addStretch(1)
        layout.addLayout(filters)

        # --- Inline status label (conflicts / confirmations)
        self.lbl_status = QLabel("")
        self.lbl_status.setObjectName("ShortcutStatus")
        self.lbl_status.setVisible(False)
        layout.addWidget(self.lbl_status)

        # --- Grouped list
        self.table = QTableWidget(0, 3)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setFrameShape(QFrame.Shape.NoFrame)
        self.table.setAlternatingRowColors(False)
        self.table.setWordWrap(False)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.table.setVerticalScrollMode(QTableWidget.ScrollMode.ScrollPerPixel)
        self._keycap_delegate = _KeycapDelegate(self.table)
        self.table.setItemDelegateForColumn(1, self._keycap_delegate)

        hh = self.table.horizontalHeader()
        hh.setMinimumSectionSize(30)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(1, 280)
        self.table.setColumnWidth(2, 40)
        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.cellDoubleClicked.connect(self._on_cell_clicked)
        self.table.installEventFilter(self)
        layout.addWidget(self.table, 1)

        self._apply_table_style()
        self.set_ui_lang(self.ui_lang)
        self._sync_scheme_combo()

    # ------------------------------------------------------------ persistence
    @staticmethod
    def _load_overrides() -> Dict[str, str]:
        try:
            path = _theme_settings_file_path()
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                raw = data.get("shortcut_overrides") if isinstance(data, dict) else None
                if isinstance(raw, dict):
                    return {str(k): str(v) for k, v in raw.items() if str(v).strip()}
        except Exception:
            pass
        return {}

    def _save_overrides(self) -> bool:
        from app.preferences import patch_config
        try:
            patch_config({"shortcut_overrides": dict(self._overrides)})
            return True
        except (OSError, ValueError) as exc:
            self._set_status(str(exc), "warn")
            return False

    def get_overrides(self) -> Dict[str, str]:
        """Returns a copy of the user's shortcut overrides (action id -> key text)."""
        return dict(self._overrides)

    def apply_overrides_to_window(self, main_window) -> int:
        """Applies overrides to a main window.

        The main window currently handles NLE keys inside an app-level event filter
        (no QShortcut/QAction registry by action id), so this only updates objects that
        explicitly expose ``shortcut_actions`` (dict id -> QAction/QShortcut). Returns the
        number of objects updated.
        """
        from app.preferences_runtime import install_shortcut_overrides
        install_shortcut_overrides(main_window, self._overrides)
        registry = getattr(main_window, "shortcut_actions", None)
        if not isinstance(registry, dict):
            return 0
        n = 0
        for aid, key in self._overrides.items():
            obj = registry.get(aid)
            if obj is not None and hasattr(obj, "setShortcut"):
                obj.setShortcut(QKeySequence(key))
                n += 1
        return n

    # ------------------------------------------------------------ model helpers
    def _default_key(self, tmpl: str) -> str:
        mod = "⌘" if sys.platform == "darwin" else "Ctrl+"
        fs = "Ctrl+⌘+F / F11" if sys.platform == "darwin" else "F11"
        return tmpl.replace("{mod}", mod).replace("{fs}", fs)

    def _entry(self, action_id: str):
        for grp, aid, akey, tmpl, editable in self._ACTIONS:
            if aid == action_id:
                return grp, aid, akey, self._default_key(tmpl), editable
        return None

    def current_key(self, action_id: str) -> str:
        ent = self._entry(action_id)
        if ent is None:
            return ""
        return self._overrides.get(action_id, ent[3])

    @staticmethod
    def _norm_token(tok: str) -> str:
        text = re.sub(r"\s*\(.*?\)", "", tok or "").strip()
        text = text.replace("←", "Left").replace("→", "Right").replace("↑", "Up").replace("↓", "Down").replace("⌘", "Meta+")
        if text.casefold() == "enter":
            text = "Return"
        canonical = QKeySequence(text).toString(QKeySequence.SequenceFormat.PortableText)
        return (canonical or text).replace(" ", "").casefold()

    def _tokens_of(self, key_text: str) -> set:
        return {self._norm_token(t) for t in ([key_text] if key_text.strip() == "/" else key_text.split(" / "))}

    def _find_conflict(self, action_id: str, new_key: str) -> str:
        """Returns the conflicting action id or an empty string."""
        target = self._norm_token(new_key)
        for _g, aid, _a, _t, editable in self._ACTIONS:
            if aid == action_id or not editable:
                continue
            if target in self._tokens_of(self.current_key(aid)):
                return aid
        return ""

    def _t(self, translation_key: str, **kw) -> str:
        return tr(self.ui_lang, translation_key, **kw)

    # ------------------------------------------------------------ styling
    def _apply_table_style(self) -> None:
        self.table.setStyleSheet(
            "QTableWidget { background: transparent; border: none; outline: none; }"
            f"QTableWidget::item {{ padding: 0px 10px; border-bottom: 1px solid {StudioColors.ELEVATED_BG}; }}"
        )

    def _set_status(self, text: str, kind: str = "") -> None:
        self._status_kind = kind if text else ""
        color = {
            "warn": StudioColors.WARNING,
            "ok": StudioColors.SUCCESS,
        }.get(kind, StudioColors.TEXT_SECONDARY)
        self.lbl_status.setStyleSheet(f"color: {color}; font-size: 12px; padding: 0px 2px;")
        self.lbl_status.setText(text)
        self.lbl_status.setVisible(bool(text))

    # ------------------------------------------------------------ table build
    def _rebuild(self) -> None:
        L = self.ui_lang
        self._capture_row = -1
        self.table.clearSpans()
        self.table.setRowCount(0)
        self._row_group_keys = []
        self._row_kinds = []
        self._row_action_ids = []

        total = len(self._GROUP_KEYS) + len(self._ACTIONS)
        self.table.setRowCount(total)
        r = 0
        hdr_font = QFont(self.table.font())
        hdr_font.setPixelSize(11)
        hdr_font.setWeight(QFont.Weight.DemiBold)
        hdr_font.setCapitalization(QFont.Capitalization.AllUppercase)
        hdr_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        act_font = QFont(self.table.font())
        act_font.setPixelSize(13)
        flags_ro = Qt.ItemFlag.ItemIsEnabled
        for gk in self._GROUP_KEYS:
            it0 = QTableWidgetItem(tr(L, gk))
            it1 = QTableWidgetItem("")
            it2 = QTableWidgetItem("")
            it0.setFont(hdr_font)
            for it in (it0, it1, it2):
                it.setForeground(QColor(StudioColors.TEXT_MUTED))
                it.setFlags(Qt.ItemFlag.NoItemFlags)
            it0.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
            self.table.setItem(r, 0, it0)
            self.table.setItem(r, 1, it1)
            self.table.setItem(r, 2, it2)
            self.table.setSpan(r, 0, 1, 3)
            self.table.setRowHeight(r, 32)
            self._row_group_keys.append(gk)
            self._row_kinds.append("header")
            self._row_action_ids.append("")
            r += 1
            for grp, aid, akey, tmpl, editable in self._ACTIONS:
                if grp != gk:
                    continue
                it0 = QTableWidgetItem(self._action_text(akey))
                it0.setFont(act_font)
                it0.setForeground(QColor(StudioColors.TEXT_PRIMARY))
                it0.setFlags(flags_ro)
                it0.setData(self._ROLE_ACTION_ID, aid)
                it1 = QTableWidgetItem(self.current_key(aid))
                it1.setFlags(flags_ro)
                it1.setData(self._ROLE_ACTION_ID, aid)
                it1.setData(_KeycapDelegate.ROLE_MODIFIED, aid in self._overrides)
                if not editable:
                    it1.setToolTip(self._t("sc2_fixed"))
                else:
                    it1.setToolTip("")
                it2 = QTableWidgetItem("")
                it2.setFlags(Qt.ItemFlag.NoItemFlags)
                self.table.setItem(r, 0, it0)
                self.table.setItem(r, 1, it1)
                self.table.setItem(r, 2, it2)
                self.table.setRowHeight(r, 36)
                if aid in self._overrides:
                    self.table.setCellWidget(r, 2, self._make_reset_button(aid))
                self._row_group_keys.append(gk)
                self._row_kinds.append("item")
                self._row_action_ids.append(aid)
                r += 1
        self.table.setRowCount(r)
        self._apply_filters()

    def _make_reset_button(self, action_id: str) -> QToolButton:
        b = QToolButton()
        b.setText("↺")
        b.setObjectName("ShortcutResetBtn")
        b.setToolTip(self._t("sc2_reset_one"))
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setAutoRaise(True)
        b.setStyleSheet(
            f"QToolButton {{ color: {StudioColors.TEXT_SECONDARY}; border: none; background: transparent; font-size: 14px; }}"
            f"QToolButton:hover {{ color: {StudioColors.TEXT_PRIMARY}; }}"
        )
        b.clicked.connect(lambda _=False, a=action_id: self.reset_action(a))
        return b

    def _row_of(self, action_id: str) -> int:
        try:
            return self._row_action_ids.index(action_id)
        except ValueError:
            return -1

    # ------------------------------------------------------------ filtering
    def _set_group_filter(self, group_key: str) -> None:
        self._active_group_key = group_key
        self._apply_filters()

    def _apply_filters(self) -> None:
        query = self.ed_search.text().strip().lower()
        active_grp = self._active_group_key
        n = self.table.rowCount()
        visible_in_group: Dict[str, int] = {}
        for row in range(n):
            if row >= len(self._row_kinds) or self._row_kinds[row] == "header":
                continue
            grp = self._row_group_keys[row]
            show = True
            if active_grp and grp != active_grp:
                show = False
            elif query:
                a = self.table.item(row, 0)
                k = self.table.item(row, 1)
                hay = f"{a.text() if a else ''} {k.text() if k else ''}".lower()
                show = query in hay
            self.table.setRowHidden(row, not show)
            if show:
                visible_in_group[grp] = visible_in_group.get(grp, 0) + 1
        for row in range(n):
            if row < len(self._row_kinds) and self._row_kinds[row] == "header":
                self.table.setRowHidden(row, visible_in_group.get(self._row_group_keys[row], 0) == 0)

    # ------------------------------------------------------------ capture mode
    def _on_cell_clicked(self, row: int, col: int) -> None:
        if col != 1 or row >= len(self._row_kinds) or self._row_kinds[row] != "item":
            return
        self.begin_capture(self._row_action_ids[row])

    def begin_capture(self, action_id: str) -> bool:
        """Enters key-capture mode for a rebindable action. Returns False if not rebindable."""
        ent = self._entry(action_id)
        row = self._row_of(action_id)
        if ent is None or row < 0 or not ent[4]:
            return False
        self.cancel_capture()
        self._capture_row = row
        it = self.table.item(row, 1)
        it.setText(self._t("sc2_capture"))
        it.setData(_KeycapDelegate.ROLE_CAPTURING, True)
        self._set_status("")
        self.table.setFocus()
        self.table.viewport().update()
        return True

    def is_capturing(self) -> bool:
        return self._capture_row >= 0

    def cancel_capture(self) -> None:
        row = self._capture_row
        if row < 0:
            return
        self._capture_row = -1
        it = self.table.item(row, 1)
        if it is not None and row < len(self._row_action_ids):
            it.setData(_KeycapDelegate.ROLE_CAPTURING, False)
            it.setText(self.current_key(self._row_action_ids[row]))
        self.table.viewport().update()

    def commit_capture(self, key_text: str) -> bool:
        """Applies a captured key text to the action being captured. Returns True if applied."""
        row = self._capture_row
        key_text = (key_text or "").strip()
        if row < 0 or not key_text:
            self.cancel_capture()
            return False
        aid = self._row_action_ids[row]
        ent = self._entry(aid)
        self.cancel_capture()
        if ent is None:
            return False
        if self._norm_token(key_text) in self._tokens_of(self.current_key(aid)) and key_text == self.current_key(aid):
            return False
        other = self._find_conflict(aid, key_text)
        if other:
            oent = self._entry(other)
            self._set_status(self._t("sc2_conflict", key=key_text, action=self._action_text(oent[2])), "warn")
            return False
        if not self.set_override(aid, key_text):
            return False
        self._set_status(self._t("sc2_applied", action=self._action_text(ent[2]), key=key_text), "ok")
        return True

    def set_override(self, action_id: str, key_text: str) -> bool:
        ent = self._entry(action_id)
        if ent is None or not ent[4]:
            return False
        old = dict(self._overrides)
        if key_text == ent[3] or not key_text:
            self._overrides.pop(action_id, None)
            key_text = ent[3]
        else:
            self._overrides[action_id] = key_text
        if not self._save_overrides():
            self._overrides = old
            return False
        self._rebuild()
        self._sync_scheme_combo()
        self.shortcut_changed.emit(action_id, key_text)
        return True

    def reset_action(self, action_id: str) -> None:
        ent = self._entry(action_id)
        if ent is None or action_id not in self._overrides:
            return
        self.set_override(action_id, ent[3])

    def reset_all(self) -> None:
        old = dict(self._overrides)
        changed = list(old)
        self._overrides = {}
        if not self._save_overrides():
            self._overrides = old
            return
        self._rebuild()
        self._sync_scheme_combo()
        for aid in changed:
            ent = self._entry(aid)
            if ent:
                self.shortcut_changed.emit(aid, ent[3])
        self._set_status(self._t("sc2_reset_done"), "ok")

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.table and self._capture_row >= 0:
            et = event.type()
            if et == QEvent.Type.ShortcutOverride:
                event.accept()
                return True
            if et == QEvent.Type.KeyPress:
                key = event.key()
                if key == Qt.Key.Key_Escape and not event.modifiers():
                    self.cancel_capture()
                    return True
                if key in (
                    Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt,
                    Qt.Key.Key_Meta, Qt.Key.Key_AltGr, Qt.Key.Key_unknown, Qt.Key.Key_CapsLock,
                ):
                    return True
                mods = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
                try:
                    seq = QKeySequence(QKeyCombination(mods, Qt.Key(key)))
                    txt = seq.toString(QKeySequence.SequenceFormat.PortableText)
                except Exception:
                    txt = ""
                self.commit_capture(txt)
                return True
            if et == QEvent.Type.FocusOut:
                self.cancel_capture()
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------ scheme presets
    def _sync_scheme_combo(self) -> None:
        idx = 1 if (self._overrides and self._overrides == self.PREMIERE_PRESET) else 0
        self.combo_scheme.blockSignals(True)
        self.combo_scheme.setCurrentIndex(idx)
        self.combo_scheme.blockSignals(False)

    def _on_scheme_changed(self, _idx: int) -> None:
        scheme = str(self.combo_scheme.currentData() or "default")
        if scheme == "premiere":
            self.apply_scheme(self.PREMIERE_PRESET)
        else:
            self.apply_scheme({})

    def apply_scheme(self, mapping: Dict[str, str]) -> None:
        old = dict(self._overrides)
        self._overrides = {a: k for a, k in mapping.items() if self._entry(a) is not None and self._entry(a)[4]}
        if not self._save_overrides():
            self._overrides = old
            self._sync_scheme_combo()
            return
        self._rebuild()
        self._sync_scheme_combo()
        self._set_status("")
        for aid in sorted(set(old) | set(self._overrides)):
            if old.get(aid) != self._overrides.get(aid):
                self.shortcut_changed.emit(aid, self.current_key(aid))

    # ------------------------------------------------------------ i18n
    def set_ui_lang(self, ui_lang: str) -> None:
        L = normalize_language(ui_lang)
        self.ui_lang = L
        self.ed_search.setPlaceholderText(tr(L, "sc2_search_ph"))
        self._filter_buttons[""].setText(tr(L, "sc_filter_all"))
        for gk in self._GROUP_KEYS:
            self._filter_buttons[gk].setText(tr(L, gk).replace("&", "&&"))
        self.combo_scheme.setItemText(0, tr(L, "sc2_scheme_default"))
        self.combo_scheme.setItemText(1, tr(L, "sc2_scheme_premiere"))
        self.btn_reset_all.setText(tr(L, "sc2_reset_all"))
        self._set_status("")
        self._apply_table_style()
        self._rebuild()


class KeyboardShortcutsDialog(QDialog):
    """Localized reference table of workstation keyboard and mouse shortcuts."""

    def __init__(self, ui_lang: str = "zh", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.ui_lang = normalize_language(ui_lang)
        self.resize(760, 560)
        self.setStyleSheet(build_studio_qss())
        logo_icon = load_app_logo_icon()
        if not logo_icon.isNull():
            self.setWindowIcon(logo_icon)
        L = self.ui_lang
        self.setWindowTitle(tr(L, "shortcuts_title"))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        self.shortcuts_widget = KeyboardShortcutsWidget(ui_lang=L, parent=self)
        self.table = self.shortcuts_widget.table
        layout.addWidget(self.shortcuts_widget, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_close = QPushButton(tr(L, "set_btn_close"))
        self.btn_close.setObjectName("PrimaryBtn")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_dark_titlebar(self)


class ConsoleLogDialog(QDialog):
    """Live runtime console log viewer opened from the top-right header bar."""

    def __init__(
        self,
        ui_lang: str = "zh",
        initial_lines: Optional[list[str]] = None,
        on_clear=None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.ui_lang = normalize_language(ui_lang)
        self._on_clear = on_clear
        self.resize(720, 440)
        self.setStyleSheet(build_studio_qss())
        logo_icon = load_app_logo_icon()
        if not logo_icon.isNull():
            self.setWindowIcon(logo_icon)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log_view.setStyleSheet(
            f"background: #141414; color: {StudioColors.TEXT_PRIMARY}; border: 1px solid {StudioColors.BORDER}; "
            f"border-radius: 3px; padding: 8px; font-family: {mono_font_family()}; font-size: 12px;"
        )
        layout.addWidget(self.log_view, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet(f"color: {StudioColors.TEXT_SECONDARY}; font-size: 11px;")
        btn_row.addWidget(self.lbl_status, 1)

        self.btn_clear = QPushButton()
        self.btn_clear.clicked.connect(self._clear_logs)
        btn_row.addWidget(self.btn_clear)

        self.btn_copy = QPushButton()
        self.btn_copy.clicked.connect(self._copy_logs)
        btn_row.addWidget(self.btn_copy)

        self.btn_close = QPushButton()
        self.btn_close.setObjectName("PrimaryBtn")
        self.btn_close.clicked.connect(self.hide)
        btn_row.addWidget(self.btn_close)
        layout.addLayout(btn_row)

        self.retranslate(self.ui_lang)
        if initial_lines:
            self.set_logs(initial_lines)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_dark_titlebar(self)

    def retranslate(self, ui_lang: str) -> None:
        self.ui_lang = normalize_language(ui_lang)
        L = self.ui_lang
        self.setWindowTitle(tr(L, "console_log_title"))
        self.log_view.setPlaceholderText(tr(L, "console_log_empty"))
        self.btn_clear.setText(tr(L, "console_log_clear"))
        self.btn_copy.setText(tr(L, "console_log_copy"))
        self.btn_close.setText(tr(L, "console_log_close"))

    def set_logs(self, lines: list[str]) -> None:
        self.log_view.setPlainText("\n".join(lines))
        sb = self.log_view.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def append_line(self, line: str) -> None:
        self.log_view.appendPlainText(line)
        sb = self.log_view.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def _clear_logs(self) -> None:
        self.log_view.clear()
        self.lbl_status.setText("")
        if self._on_clear is not None:
            self._on_clear()

    def _copy_logs(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.log_view.toPlainText())
            self.lbl_status.setText(tr(self.ui_lang, "console_log_copied"))
