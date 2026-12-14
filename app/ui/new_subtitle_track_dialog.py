"""NLE subtitle-track creation form; returns payloads to the existing creation/parser handlers."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, QTimer, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QTextBlockFormat, QTextCursor
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QPushButton, QSizePolicy, QStyle, QVBoxLayout, QWidget,
)
from app.i18n import normalize_language
from app.phonetics import SCHEMES
from app.ui.theme import StudioColors, apply_windows_dark_titlebar, default_mono_font_name, load_app_logo_icon, mono_font_family


def dialog_text(lang, zh, hant, en):
    return en if lang == "en" else hant if lang == "zh-TW" else zh


def read_subtitle_text(path):
    """Keep all original timestamp/karaoke markup; never silently replace undecodable bytes."""
    data = Path(path).read_bytes()
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    text = data.decode(encoding)
    if "\x00" in text:
        raise ValueError("Not a supported text encoding")
    return text


class NleCheckBox(QCheckBox):
    """Native checkbox semantics with an explicit vector checkmark, independent of Qt QSS assets."""
    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(0.5, (self.height()-14)/2, 14, 14)
        accent = QColor(StudioColors.ACCENT_PRIMARY)
        enabled = self.isEnabled()
        border = accent if enabled and (self.isChecked() or self.hasFocus()) else QColor("#2E2E34")
        fill = accent if enabled and self.isChecked() else QColor("#232327")
        painter.setPen(QPen(border, 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(box, 3, 3)
        if self.isChecked():
            painter.setPen(QPen(QColor("#FFFFFF" if enabled else "#5A5A60"), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawLine(QPointF(box.left()+3, box.top()+7), QPointF(box.left()+6, box.top()+10))
            painter.drawLine(QPointF(box.left()+6, box.top()+10), QPointF(box.left()+11, box.top()+4))
        painter.setFont(self.font())
        painter.setPen(QColor("#8E8E93" if enabled else "#5A5A60"))
        painter.drawText(QRectF(22, 0, max(0, self.width()-22), self.height()), Qt.AlignmentFlag.AlignVCenter, self.text())
        painter.end()


class LyricsPasteEdit(QPlainTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        font = QFont(self.font())
        font.setPixelSize(13)
        self.setFont(font)
        self._set_line_spacing()

    def _set_line_spacing(self):
        # Formatting only at document initialization/replacement; never add formatting-only
        # undo commands while the user types. Ordinary text editing keeps its native undo stack.
        undo = self.isUndoRedoEnabled()
        self.setUndoRedoEnabled(False)
        cursor = QTextCursor(self.document())
        cursor.select(QTextCursor.SelectionType.Document)
        block = QTextBlockFormat()
        block.setLineHeight(160, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
        cursor.mergeBlockFormat(block)
        self.setUndoRedoEnabled(undo)

    def setPlainText(self, text):  # noqa: N802
        super().setPlainText(text)
        self._set_line_spacing()


class DerivationCard(QPushButton):
    def __init__(self, title, description, parent=None):
        super().__init__(parent)
        self.setObjectName("SubtitleDerivationCard")
        self.setCheckable(True)
        self.setMinimumHeight(66)
        self.setAccessibleName(title)
        self.setToolTip(description)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        content = QVBoxLayout(self)
        content.setContentsMargins(12, 9, 10, 9)
        content.setSpacing(3)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("SubtitleCardTitle")
        self.description_label = QLabel(description)
        self.description_label.setObjectName("SubtitleCardDescription")
        self.description_label.setWordWrap(True)
        for label in (self.title_label, self.description_label):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            content.addWidget(label)


class CreateSubtitleTrackDialog(QDialog):
    def __init__(self, *, default_name: str, has_active_lines: bool = False,
                 ui_lang: str = "zh", parent: Optional[QWidget] = None,
                 subtitle_tracks=None, active_track_id=None, active_line_count=None):
        super().__init__(parent)
        self.ui_lang = normalize_language(ui_lang)
        self._tracks = list(subtitle_tracks or [])
        self._legacy_has_active_lines = bool(has_active_lines)
        self._active_track_id = active_track_id
        active = next((t for t in self._tracks if t.get("track_id") == active_track_id), None)
        if active is None and self._tracks:
            active = self._tracks[0]
            self._active_track_id = active.get("track_id")
        self.reference_line_count = (int(active_line_count) if active_line_count is not None else
                                     len(active.get("lines") or []) if active is not None else None)
        self._has_reference = (self.reference_line_count > 0 if self.reference_line_count is not None else bool(has_active_lines))
        self._mode = "paste"
        self._derivation_method = "derive_ruby"
        self._name_customized = False
        self._paste_name = default_name
        self._paste_kind = "standard"
        self._theme_accent = None
        self.setObjectName("NewSubtitleTrackDialog")
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.setWindowTitle(self._text("新建字幕轨 — LyricPulse", "新建字幕軌 — LyricPulse", "New Subtitle Track — LyricPulse"))
        self.setWindowIcon(load_app_logo_icon())
        self.setMinimumWidth(640 if self.ui_lang == "en" else 620)
        self.resize(self.minimumWidth(), 460)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.body = QWidget()
        self.body.setObjectName("SubtitleDialogBody")
        body = QVBoxLayout(self.body)
        body.setContentsMargins(18, 18, 18, 16)
        body.setSpacing(16)
        root.addWidget(self.body, 1)

        self.mode_segment = QFrame()
        self.mode_segment.setObjectName("SubtitleModeSegment")
        segment = QHBoxLayout(self.mode_segment)
        segment.setContentsMargins(2, 2, 2, 2)
        segment.setSpacing(2)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.btn_mode_paste = QPushButton(self._text("粘贴 / 导入新建", "貼上 / 匯入新建", "Paste / Import"))
        self.btn_mode_derive = QPushButton(self._text("从已有轨派生", "從已有軌派生", "Derive from Track"))
        for button in (self.btn_mode_paste, self.btn_mode_derive):
            button.setObjectName("SubtitleModeTab")
            button.setCheckable(True)
            button.setAutoDefault(False)
            button.setFixedHeight(32)
            self.mode_group.addButton(button)
            segment.addWidget(button, 1)
        self.btn_mode_paste.setChecked(True)
        self.btn_mode_derive.setEnabled(any(t.get("lines") for t in self._tracks) or (not self._tracks and has_active_lines))
        self.btn_mode_derive.setToolTip(self._text("从有歌词的字幕轨派生", "從有歌詞的字幕軌派生", "Derive from a subtitle track containing lyrics"))
        body.addWidget(self.mode_segment)

        self.metadata_grid = QGridLayout()
        self.metadata_grid.setHorizontalSpacing(12)
        self.metadata_grid.setVerticalSpacing(12)
        self.metadata_grid.setColumnMinimumWidth(0, 80)
        self.metadata_grid.setColumnStretch(1, 1)
        self.ed_name = QLineEdit(default_name)
        self.ed_name.setFixedHeight(30)
        self.ed_name.textEdited.connect(self._on_name_edited)
        self.metadata_grid.addWidget(self._label(self._text("轨道名称", "軌道名稱", "Track name")), 0, 0)
        self.metadata_grid.addWidget(self.ed_name, 0, 1)
        self.combo_kind = QComboBox()
        for zh, hant, en, value in (
            ("标准歌词轨", "標準歌詞軌", "Standard lyrics", "standard"),
            ("仅拼音 / 注音轨", "僅拼音 / 注音軌", "Phonetic-only track", "ruby_only"),
            ("地域 / 繁简中文轨", "地域 / 繁簡中文軌", "Regional / Chinese script", "regional"),
            ("双语译文轨", "雙語譯文軌", "Bilingual translation", "translation"),
            ("自定义", "自訂", "Custom", "custom"),
        ):
            self.combo_kind.addItem(self._text(zh, hant, en), value)
        self.combo_kind.setToolTip(self._text("轨道类型", "軌道類型", "Track type"))
        self.combo_lang = QComboBox()
        for zh, hant, en, value in (
            ("自动识别", "自動識別", "Auto-detect", None),
            ("中文", "中文", "Chinese", "zh"),
            ("粤语", "粵語", "Cantonese", "yue"),
            ("英语", "英語", "English", "en"),
            ("马来语", "馬來語", "Malay", "ms"),
        ):
            self.combo_lang.addItem(self._text(zh, hant, en), value)
        self.combo_lang.setToolTip(self._text("语言提示", "語言提示", "Language hint"))
        type_language = QWidget()
        pair = QHBoxLayout(type_language)
        pair.setContentsMargins(0, 0, 0, 0)
        pair.setSpacing(8)
        for combo in (self.combo_kind, self.combo_lang):
            combo.setFixedHeight(30)
            combo.setMinimumWidth(0)
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            pair.addWidget(combo, 1)
        self.lbl_type_language = self._label(self._text("类型与语言", "類型與語言", "Type / language"))
        self.metadata_grid.addWidget(self.lbl_type_language, 1, 0)
        self.metadata_grid.addWidget(type_language, 1, 1)
        self.combo_phonetic_scheme = QComboBox()
        self.combo_phonetic_scheme.setFixedHeight(30)
        for names, scheme in zip((("汉语拼音", "漢語拼音", "Hanyu Pinyin"), ("台湾注音", "台灣注音", "Taiwan Bopomofo"), ("粤语拼音", "粵語拼音", "Cantonese Jyutping")), SCHEMES):
            self.combo_phonetic_scheme.addItem(self._text(*names), scheme)
        self.combo_phonetic_scheme.setMinimumWidth(0)
        self.combo_phonetic_scheme.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        pair.addWidget(self.combo_phonetic_scheme, 1)
        self.combo_phonetic_scheme.currentIndexChanged.connect(self._on_source_changed)
        self.combo_kind.currentIndexChanged.connect(self._sync_input_state)
        body.addLayout(self.metadata_grid)

        self.paste_panel = QWidget()
        self.paste_panel.setObjectName("SubtitlePastePanel")
        paste = QVBoxLayout(self.paste_panel)
        paste.setContentsMargins(0, 0, 0, 0)
        paste.setSpacing(10)
        workbench = QFrame()
        workbench.setObjectName("SubtitlePasteWorkbench")
        workbench_layout = QVBoxLayout(workbench)
        workbench_layout.setContentsMargins(0, 0, 0, 0)
        workbench_layout.setSpacing(0)
        self.paste_microbar = QFrame()
        self.paste_microbar.setObjectName("SubtitlePasteMicrobar")
        self.paste_microbar.setFixedHeight(28)
        microbar = QHBoxLayout(self.paste_microbar)
        microbar.setContentsMargins(10, 0, 10, 0)
        microbar.setSpacing(8)
        self.btn_import_file = QPushButton(self._text("导入文件", "匯入檔案", "Import file"))
        self.btn_import_file.setObjectName("SubtitleImportButton")
        self.btn_import_file.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        self.btn_import_file.setIconSize(QSize(14, 14))
        self.btn_import_file.setAutoDefault(False)
        self.btn_import_file.setFixedHeight(24)
        self.btn_import_file.clicked.connect(self._choose_import_file)
        self.lbl_line_match = QLabel()
        self.lbl_line_match.setObjectName("SubtitleLineMatch")
        self.lbl_line_match.setToolTip(self._text("按非空文本行统计；带时间戳的字幕保留原有时间轴", "按非空文字行統計；帶時間戳的字幕保留原有時間軸", "Counts non-empty text rows; timestamped subtitles retain their original timing"))
        microbar.addWidget(self.btn_import_file)
        microbar.addStretch(1)
        microbar.addWidget(self.lbl_line_match)
        workbench_layout.addWidget(self.paste_microbar)
        self.txt_paste = LyricsPasteEdit()
        self.txt_paste.setObjectName("SubtitlePasteEditor")
        self.txt_paste.setMinimumHeight(160)
        self.txt_paste.setPlaceholderText(self._text(
            "在此粘贴纯文本歌词，或包含时间戳的 LRC / ELRC / SRT / ASS 内容...",
            "在此貼上純文字歌詞，或包含時間戳的 LRC / ELRC / SRT / ASS 內容...",
            "Paste plain lyrics or timestamped LRC / ELRC / SRT / ASS content here..."))
        self.txt_paste.textChanged.connect(self._sync_input_state)
        workbench_layout.addWidget(self.txt_paste)
        paste.addWidget(workbench)
        self.chk_inherit_timing = NleCheckBox(self._text(
            "沿用当前轨时间轴（纯文本行数一致时自动生效）",
            "沿用目前軌時間軸（純文字行數一致時自動生效）",
            "Inherit current timing when plain-text line counts match"))
        self.chk_inherit_timing.setChecked(True)
        self.chk_inherit_timing.setEnabled(self._has_reference)
        paste.addWidget(self.chk_inherit_timing)
        body.addWidget(self.paste_panel)

        self.derive_panel = QWidget()
        self.derive_panel.setObjectName("SubtitleDerivePanel")
        derive = QGridLayout(self.derive_panel)
        derive.setContentsMargins(0, 0, 0, 0)
        derive.setHorizontalSpacing(12)
        derive.setVerticalSpacing(12)
        derive.setColumnMinimumWidth(0, 80)
        derive.setColumnStretch(1, 1)
        self.combo_source = QComboBox()
        self.combo_source.setFixedHeight(30)
        self.combo_source.setFont(QFont(default_mono_font_name(), 9))
        for track in self._tracks:
            count = len(track.get("lines") or [])
            units = self._text("行", "行", "lines")
            self.combo_source.addItem(f"[{track.get('track_id')}] {track.get('name', '')} ({count} {units})", track.get("track_id"))
        if not self._tracks:
            self.combo_source.addItem(self._text("当前轨", "目前軌", "Current track"), active_track_id)
        index = self.combo_source.findData(self._active_track_id)
        self.combo_source.setCurrentIndex(max(0, index))
        derive.addWidget(self._label(self._text("来源轨道", "來源軌道", "Source track")), 0, 0)
        derive.addWidget(self.combo_source, 0, 1)
        self.derivation_grid = QGridLayout()
        self.derivation_grid.setContentsMargins(0, 0, 0, 0)
        self.derivation_grid.setSpacing(8)
        self.derivation_grid.setColumnStretch(0, 1)
        self.derivation_grid.setColumnStretch(1, 1)
        self.derivation_group = QButtonGroup(self)
        self.derivation_group.setExclusive(True)
        self.derivation_cards = {}
        definitions = (
            ("derive_ruby", "拼音 / 注音轨", "拼音 / 注音軌", "Phonetic track", "汉语拼音 / 台湾注音 / 粤语拼音", "漢語拼音 / 台灣注音 / 粵語拼音", "Pinyin / Bopomofo / Jyutping"),
            ("derive_hant", "繁体转换轨", "繁體轉換軌", "Traditional Chinese", "转换为繁体中文", "轉換為繁體中文", "Convert to Traditional Chinese"),
            ("derive_hans", "简体转换轨", "簡體轉換軌", "Simplified Chinese", "转换为简体中文", "轉換為簡體中文", "Convert to Simplified Chinese"),
            ("derive_copy", "完整复制副本", "完整複製副本", "Full duplicate", "保留原文与逐字时间轴", "保留原文與逐字時間軸", "Preserve text and word timings"),
        )
        for index, (mode, zh, hant, en, desc_zh, desc_hant, desc_en) in enumerate(definitions):
            card = DerivationCard(self._text(zh, hant, en), self._text(desc_zh, desc_hant, desc_en))
            card.setAutoDefault(False)
            self.derivation_group.addButton(card)
            self.derivation_cards[mode] = card
            card.clicked.connect(lambda _checked=False, m=mode: self._select_derivation(m))
            self.derivation_grid.addWidget(card, index // 2, index % 2)
        self.derivation_cards["derive_ruby"].setChecked(True)
        derive.addWidget(self._label(self._text("派生方式", "派生方式", "Derivation")), 1, 0, Qt.AlignmentFlag.AlignTop)
        derive.addLayout(self.derivation_grid, 1, 1)
        body.addWidget(self.derive_panel)
        self.derive_panel.hide()

        self.footer = QFrame()
        self.footer.setObjectName("SubtitleDialogFooter")
        self.footer.setFixedHeight(52)
        footer = QHBoxLayout(self.footer)
        footer.setContentsMargins(18, 0, 18, 0)
        footer.setSpacing(10)
        self.chk_auto_solo = NleCheckBox(self._text("创建后自动独显 (Solo) 预览", "建立後自動獨顯 (Solo) 預覽", "Solo-preview the new track"))
        self.chk_auto_solo.setChecked(True)
        self.btn_cancel = QPushButton(self._text("取消", "取消", "Cancel"))
        self.btn_create = QPushButton(self._text("创建字幕轨", "建立字幕軌", "Create track"))
        self.btn_create.setObjectName("SubtitleCreatePrimary")
        self.btn_create.setDefault(True)
        self.btn_cancel.setAutoDefault(False)
        self.btn_create.setFixedHeight(30)
        self.btn_cancel.setFixedHeight(30)
        self.btn_cancel.setMinimumWidth(70)
        self.btn_create.setMinimumWidth(110)
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_create.clicked.connect(self.accept)
        footer.addWidget(self.chk_auto_solo)
        footer.addStretch(1)
        footer.addWidget(self.btn_cancel)
        footer.addWidget(self.btn_create)
        root.addWidget(self.footer)
        self.btn_mode_paste.clicked.connect(lambda: self.set_mode("paste"))
        self.btn_mode_derive.clicked.connect(lambda: self.set_mode("derive"))
        self.combo_source.currentIndexChanged.connect(self._on_source_changed)
        self.apply_theme()
        self._sync_input_state()
        QTimer.singleShot(0, self._adjust_mode_height)

    def _text(self, zh, hant, en):
        return dialog_text(self.ui_lang, zh, hant, en)

    def _label(self, text):
        label = QLabel(text)
        label.setObjectName("SubtitleFieldLabel")
        label.setFixedWidth(80)
        label.setWordWrap(True)
        return label

    def _on_name_edited(self, text):
        self._name_customized = bool(text.strip())

    def _source_has_lines(self):
        selected = self.combo_source.currentData()
        source = next((t for t in self._tracks if t.get("track_id") == selected), None)
        return bool(source.get("lines")) if source is not None else (not self._tracks and self._legacy_has_active_lines)

    def set_mode(self, mode):
        if mode not in ("paste", "derive") or (mode == "derive" and not self.btn_mode_derive.isEnabled()):
            return
        if mode == self._mode:
            return
        if mode == "derive":
            self._paste_kind = self.combo_kind.currentData()
            if not self._name_customized:
                self._paste_name = self.ed_name.text()
        self._mode = mode
        self.btn_mode_paste.setChecked(mode == "paste")
        self.btn_mode_derive.setChecked(mode == "derive")
        self.paste_panel.setVisible(mode == "paste")
        self.derive_panel.setVisible(mode == "derive")
        self.combo_kind.setEnabled(mode == "paste")
        if mode == "derive":
            self._sync_derivation_metadata()
        else:
            self.combo_kind.setCurrentIndex(max(0, self.combo_kind.findData(self._paste_kind)))
            if not self._name_customized:
                self.ed_name.setText(self._paste_name)
        self._sync_input_state()
        self._adjust_mode_height()
        QTimer.singleShot(0, self._adjust_mode_height)

    def _select_derivation(self, mode):
        self._derivation_method = mode
        self.derivation_cards[mode].setChecked(True)
        if self._mode == "derive":
            self._sync_derivation_metadata()
        self._sync_input_state()

    def _on_source_changed(self, *_args):
        if self._mode == "derive":
            self._sync_derivation_metadata()
        self._sync_input_state()

    def _sync_derivation_metadata(self):
        kind = {"derive_ruby": "ruby_only", "derive_hant": "regional", "derive_hans": "regional", "derive_copy": "standard"}[self._derivation_method]
        self.combo_kind.setCurrentIndex(self.combo_kind.findData(kind))
        if self._name_customized:
            return
        names = {
            "derive_ruby": self._text(*{
                "pinyin": ("汉语拼音轨", "漢語拼音軌", "Hanyu Pinyin track"),
                "bopomofo": ("台湾注音轨", "台灣注音軌", "Taiwan Bopomofo track"),
                "jyutping": ("粤语拼音轨", "粵語拼音軌", "Cantonese Jyutping track"),
            }[self.combo_phonetic_scheme.currentData()]),
            "derive_hant": self._text("繁体中文", "繁體中文", "Traditional Chinese"),
            "derive_hans": self._text("简体中文", "簡體中文", "Simplified Chinese"),
        }
        source = next((t for t in self._tracks if t.get("track_id") == self.combo_source.currentData()), {})
        source_name = str(source.get("name") or self._text("当前轨", "目前軌", "Current track"))
        name = names.get(self._derivation_method, source_name + self._text(" 副本", " 副本", " copy"))
        self.ed_name.setText(name)

    def _sync_input_state(self):
        if not hasattr(self, "btn_create"):
            return
        uses_phonetics = self.combo_kind.currentData() == "ruby_only"
        self.combo_lang.setVisible(not uses_phonetics)
        self.lbl_type_language.setText(self._text("类型与方案", "類型與方案", "Type / scheme") if uses_phonetics else self._text("类型与语言", "類型與語言", "Type / language"))
        self.combo_phonetic_scheme.setVisible(uses_phonetics)
        if getattr(self, "_phonetic_row_visible", None) != uses_phonetics:
            self._phonetic_row_visible = uses_phonetics
            QTimer.singleShot(0, self._adjust_mode_height)
        self.input_line_count = sum(bool(line.strip()) for line in self.txt_paste.toPlainText().splitlines())
        count, reference = self.input_line_count, self.reference_line_count
        if not count:
            label = (self._text(f"当前轨共 {reference} 行", f"目前軌共 {reference} 行", f"Current track: {reference} lines") if reference is not None else self._text("等待输入歌词", "等待輸入歌詞", "Waiting for lyrics"))
            color = "#5A5A60"
        elif reference is not None and count == reference:
            label = self._text(f"已输入 {count} 行 · 与当前轨一致 ✓", f"已輸入 {count} 行 · 與目前軌一致 ✓", f"{count} lines · Matches current track ✓")
            color = "#34A853"
        else:
            label = (self._text(f"已输入 {count} 行（当前轨 {reference} 行）", f"已輸入 {count} 行（目前軌 {reference} 行）", f"{count} lines (current: {reference})") if reference is not None else self._text(f"已输入 {count} 行", f"已輸入 {count} 行", f"{count} lines entered"))
            color = "#F59E0B"
        self.lbl_line_match.setText(label)
        self.lbl_line_match.setStyleSheet(f"color:{color};font-size:11px;font-family:{mono_font_family()};background:transparent;")
        enabled = bool(count) if self._mode == "paste" else self._source_has_lines()
        self.btn_create.setEnabled(enabled)
        self.btn_create.setToolTip("" if enabled else self._text("请先输入或导入歌词" if self._mode == "paste" else "来源轨道尚无歌词", "請先輸入或匯入歌詞" if self._mode == "paste" else "來源軌道尚無歌詞", "Enter or import lyrics first" if self._mode == "paste" else "The source track has no lyrics"))

    def _adjust_mode_height(self):
        if self.layout():
            self.layout().activate()
            self.resize(max(self.width(), self.minimumWidth()), self.sizeHint().height())

    def _choose_import_file(self):
        path, _ = QFileDialog.getOpenFileName(self, self._text("导入歌词 / 字幕", "匯入歌詞 / 字幕", "Import lyrics / subtitles"), "", self._text("歌词 / 字幕", "歌詞 / 字幕", "Lyrics / subtitles") + " (*.txt *.lrc *.elrc *.srt *.ass)")
        if path:
            self.import_file(path)

    def import_file(self, path):
        try:
            content = read_subtitle_text(path)
        except (OSError, UnicodeError, ValueError) as exc:
            QMessageBox.warning(self, self._text("无法导入文件", "無法匯入檔案", "Unable to import file"), self._text("请使用 UTF-8 或带 BOM 的 UTF-16 文本文件。", "請使用 UTF-8 或帶 BOM 的 UTF-16 文字檔案。", "Use a UTF-8 or BOM-marked UTF-16 text file.") + "\n" + str(exc))
            return False
        self.txt_paste.setPlainText(content)
        self.txt_paste.setFocus()
        return True

    def accept(self):
        self._sync_input_state()
        if not self.btn_create.isEnabled():
            return
        super().accept()

    def result_payload(self):
        return {
            "mode": "paste" if self._mode == "paste" else self._derivation_method,
            "name": self.ed_name.text().strip(), "kind": str(self.combo_kind.currentData() or "standard"),
            "lang": self.combo_lang.currentData(), "raw_text": self.txt_paste.toPlainText(),
            "inherit_timing": bool(self.chk_inherit_timing.isChecked()),
            "source_track_id": self.combo_source.currentData() if self._mode == "derive" else self._active_track_id,
            "auto_solo": bool(self.chk_auto_solo.isChecked()),
            **({"phonetic_scheme": self.combo_phonetic_scheme.currentData()} if self.combo_kind.currentData() == "ruby_only" else {}),
        }

    def apply_theme(self):
        self._theme_accent = StudioColors.ACCENT_PRIMARY
        accent = self._theme_accent
        self.setStyleSheet(f"""
            QDialog#NewSubtitleTrackDialog {{background:#0F0F11;color:#E5E5EA;}}
            #NewSubtitleTrackDialog QWidget {{color:#E5E5EA;font-size:12px;}}
            #NewSubtitleTrackDialog QWidget#SubtitleDialogBody,#NewSubtitleTrackDialog QWidget#SubtitlePastePanel,#NewSubtitleTrackDialog QWidget#SubtitleDerivePanel {{background:transparent;border:0;}}
            #NewSubtitleTrackDialog QFrame#SubtitlePasteWorkbench {{background:transparent;border:0;}}
            #NewSubtitleTrackDialog QLabel#SubtitleFieldLabel {{color:#8E8E93;font-size:12px;}}
            #NewSubtitleTrackDialog QLineEdit,#NewSubtitleTrackDialog QComboBox {{background:#232327;border:1px solid #2E2E34;border-radius:5px;padding:0 9px;min-height:28px;}}
            #NewSubtitleTrackDialog QLineEdit:focus,#NewSubtitleTrackDialog QComboBox:focus {{border-color:{accent};}}
            #NewSubtitleTrackDialog QComboBox:disabled {{color:#8E8E93;}}
            #NewSubtitleTrackDialog QComboBox QAbstractItemView {{background:#232327;color:#E5E5EA;selection-background-color:{accent};}}
            QFrame#SubtitleModeSegment {{background:#18181B;border:1px solid #2E2E34;border-radius:6px;}}
            #NewSubtitleTrackDialog QPushButton {{background:#232327;border:1px solid #2E2E34;border-radius:5px;padding:0 12px;}}
            #NewSubtitleTrackDialog QPushButton:hover {{background:#2E2E34;}}
            #NewSubtitleTrackDialog QPushButton:focus {{border-color:{accent};}}
            #NewSubtitleTrackDialog QPushButton#SubtitleModeTab {{background:transparent;border:1px solid transparent;}}
            #NewSubtitleTrackDialog QPushButton#SubtitleModeTab:checked {{background:{StudioColors.ACCENT_PRIMARY_BG};border-color:{accent};color:{accent};}}
            #NewSubtitleTrackDialog QPushButton:disabled {{color:#5A5A60;background:#18181B;border-color:#232327;}}
            #NewSubtitleTrackDialog QPushButton#SubtitleDerivationCard {{background:#232327;border:1px solid #2E2E34;padding:0;}}
            #NewSubtitleTrackDialog QPushButton#SubtitleDerivationCard:checked {{background:{StudioColors.ACCENT_PRIMARY_BG};border-color:{accent};}}
            #NewSubtitleTrackDialog QPushButton#SubtitleDerivationCard:focus,#NewSubtitleTrackDialog QPushButton#SubtitleModeTab:focus {{border-color:{accent};}}
            #NewSubtitleTrackDialog QLabel#SubtitleCardTitle {{background:transparent;color:#E5E5EA;font-weight:600;font-size:12px;}}
            #NewSubtitleTrackDialog QLabel#SubtitleCardDescription {{background:transparent;color:#8E8E93;font-size:11px;}}
            QFrame#SubtitlePasteMicrobar {{background:#232327;border:1px solid #2E2E34;border-top-left-radius:6px;border-top-right-radius:6px;}}
            #NewSubtitleTrackDialog QPushButton#SubtitleImportButton {{background:transparent;border:0;padding:0 3px;font-size:11px;}}
            #NewSubtitleTrackDialog QPlainTextEdit#SubtitlePasteEditor {{background:#141417;border:1px solid #2E2E34;border-top:0;border-bottom-left-radius:6px;border-bottom-right-radius:6px;padding:10px 12px;font-size:13px;}}
            #NewSubtitleTrackDialog QPlainTextEdit#SubtitlePasteEditor:focus {{border-color:{accent};}}
            #NewSubtitleTrackDialog QCheckBox {{background:transparent;border:0;padding:0;spacing:7px;font-size:11px;}}
            #NewSubtitleTrackDialog QCheckBox::indicator {{width:14px;height:14px;background:#232327;border:1px solid #2E2E34;border-radius:3px;}}
            #NewSubtitleTrackDialog QCheckBox::indicator:checked {{background:{accent};border-color:{accent};}}
            #NewSubtitleTrackDialog QCheckBox:focus {{color:{accent};}}
            QFrame#SubtitleDialogFooter {{background:#18181B;border:0;border-top:1px solid #2E2E34;}}
            #NewSubtitleTrackDialog QPushButton#SubtitleCreatePrimary {{background:{accent};border-color:{accent};color:white;font-weight:600;}}
            #NewSubtitleTrackDialog QPushButton#SubtitleCreatePrimary:disabled {{background:#232327;border-color:#2E2E34;color:#5A5A60;}}
        """)

    def changeEvent(self, event):  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.Type.StyleChange, QEvent.Type.PaletteChange) and hasattr(self, "_theme_accent") and self._theme_accent != StudioColors.ACCENT_PRIMARY:
            self.apply_theme()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        apply_windows_dark_titlebar(self)
