from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path
from typing import Optional, Union

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QPainter
from PySide6.QtWidgets import (QAbstractButton, QApplication, QButtonGroup, QComboBox, QDialog, QFileDialog,
    QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from ai_worker.hardware_probe import get_cached_hardware, make_placeholder_hardware
from app import APP_VERSION_TAG
from app.i18n import normalize_language, tr
from app.preferences import DEFAULTS, apply_preferences, cache_directory, load_preferences, patch_config, read_config, save_preferences
from app.ui.dialogs import KeyboardShortcutsWidget
from app.ui.model_manager_dialog import AIModelManagerWidget
from app.ui.project_settings_dialog import _dir_size_bytes, _format_size, _tabular, _ElidedLabel
from app.ui.theme import (APP_NAME, StudioColors, StudioToggleSwitch, StudioMessageBox,
    apply_windows_dark_titlebar, build_studio_qss, get_active_theme_id, list_themes,
    load_app_logo_icon, load_app_logo_pixmap, make_settings_nav_icon)


class _ThemeSwatchCard(QFrame):
    clicked = Signal(str)

    def __init__(self, spec, lang="zh", parent=None):
        super().__init__(parent)
        self.spec, self.theme_id = spec, spec.theme_id
        self.setObjectName("ThemeSwatchCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(176, 76)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        self.preview = QWidget()
        self.preview.setMinimumHeight(30)
        self.preview.paintEvent = self._paint_preview
        lay.addWidget(self.preview)
        row = QHBoxLayout()
        self.lbl_name = QLabel(tr(lang, spec.i18n_key))
        self.lbl_check = QLabel("✓")
        row.addWidget(self.lbl_name, 1)
        row.addWidget(self.lbl_check)
        lay.addLayout(row)
        self.set_selected(False)

    def _paint_preview(self, event):
        p = QPainter(self.preview)
        p.fillRect(self.preview.rect(), QColor(self.spec.main_bg))
        p.fillRect(0, 0, self.preview.width(), 6, QColor(self.spec.chrome_bar))
        p.fillRect(0, 8, 35, 22, QColor(self.spec.panel_bg))
        p.fillRect(40, 8, self.preview.width() - 40, 22, QColor(self.spec.panel_bg))
        p.fillRect(46, 13, 70, 5, QColor(self.spec.accent_primary))
        p.fillRect(46, 22, 48, 4, QColor(self.spec.accent_primary))
        p.end()

    def set_selected(self, selected):
        self.setProperty("selected", selected)
        self.lbl_check.setVisible(selected)
        self.style().unpolish(self)
        self.style().polish(self)

    def set_language(self, lang):
        self.lbl_name.setText(tr(lang, self.spec.i18n_key))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.theme_id)
        super().mousePressEvent(event)


class _PrefCard(QFrame):
    """Unboxed section, kept under the old name for API compatibility."""
    def __init__(self):
        super().__init__()
        self.setObjectName("PreferenceSection")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 8, 0, 10)
        self._layout.setSpacing(6)
        self.title_label = QLabel()
        self.title_label.setObjectName("PreferenceSectionTitle")
        self._layout.addWidget(self.title_label)
        divider = QFrame()
        divider.setObjectName("PrefRowDivider")
        divider.setFixedHeight(1)
        self._layout.addWidget(divider)

    def add_setting_row(self, title, desc, control, **kwargs):
        row = QHBoxLayout()
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(12)
        labels = QVBoxLayout()
        labels.setSpacing(2)
        title.setObjectName("PrefRowTitle")
        title.setWordWrap(True)
        desc.setObjectName("PrefRowDesc")
        desc.setWordWrap(True)
        labels.addWidget(title)
        if desc.text():
            labels.addWidget(desc)
        row.addLayout(labels, 1)
        row.addWidget(control)
        self._layout.addLayout(row)
        return row


class SettingsDialog(QDialog):
    _PAGE_KEYS = ("general", "sync", "render", "ai_models", "shortcuts", "about")
    _WORKSPACE_PAGES = _PAGE_KEYS[:3]
    _SYSTEM_PAGES = _PAGE_KEYS[3:]
    _SEARCH_KEYWORDS = {
        "general": "appearance theme language scale startup autosave undo 主题 语言 缩放 启动 自动保存 撤销 工程目录",
        "sync": "audio latency sample timeline tap vocal preroll 音频 设备 采样率 延迟 前卷 打点 人声 棋盘格 节拍 吸附 循环 跟随",
        "render": "render cache encoder export directory 渲染 缓存 编码 导出 目录 空间",
        "ai_models": "AI model engine mirror inference GPU 模型 引擎 下载 镜像 推理 显存 校验",
        "shortcuts": "shortcut keyboard hotkey 快捷键 热键 键盘",
        "about": "about diagnostics logs version system GPU license gpl copyright legal third party 关于 诊断 日志 版本 系统 环境 控制台 许可 协议 开源 版权 第三方",
    }
    # Chinese, Traditional Chinese, English; new copy is localized without changing legacy keys.
    _TITLES = {
        "general": ("常规与外观", "一般與外觀", "General & Appearance"),
        "sync": ("音频与时间轴", "音訊與時間軸", "Audio & Timeline"),
        "render": ("渲染与缓存", "渲染與快取", "Render & Cache"),
        "ai_models": ("AI 模型与引擎", "AI 模型與引擎", "AI Models & Engine"),
        "shortcuts": ("快捷键", "快捷鍵", "Keyboard Shortcuts"),
        "about": ("关于与诊断", "關於與診斷", "About & Diagnostics"),
    }

    def __init__(self, main_window, parent=None, initial_page: Union[int, str] = 0):
        super().__init__(parent or main_window)
        self.main_window = main_window
        self.resize(1000, 700)
        self.setMinimumSize(860, 560)
        self.setWindowIcon(load_app_logo_icon())
        self._prefs = load_preferences()
        self._texts, self._combos, self._resetters = [], [], {key: [] for key in self._PAGE_KEYS}
        self._theme_swatch_cards, self._nav_buttons, self._page_titles = {}, {}, {}
        self._hw_profile = get_cached_hardware() or make_placeholder_hardware(tr(self._lang(), "set_hw_detecting"))
        self._build_ui()
        self._retranslate()
        self.select_page(initial_page)
        self._refresh_theme_styles()

    def _lang(self):
        return normalize_language(getattr(self.main_window, "ui_lang", "zh"))

    def _copy(self, zh, tw, en):
        return (zh, tw, en)[{"zh": 0, "zh-TW": 1, "en": 2}[self._lang()]]

    @staticmethod
    def _widget_text(widget, text: str) -> str:
        if isinstance(widget, QAbstractButton) and "&&" not in text:
            return text.replace("&", "&&")
        return text

    def _text(self, widget, zh, tw, en):
        self._texts.append((widget, (zh, tw, en)))
        widget.setText(self._widget_text(widget, self._copy(zh, tw, en)))
        return widget

    def _label(self, zh, tw, en):
        return self._text(QLabel(), zh, tw, en)

    def _button(self, zh, tw, en, callback, primary=False, parent=None):
        # Own controls before changing visibility: an unparented QWidget shown
        # during construction becomes a flashing, independent native window.
        b = self._text(QPushButton(self if parent is None else parent), zh, tw, en)
        b.setObjectName("PrimaryBtn" if primary else "GhostBtn")
        b.setFixedHeight(26)
        b.clicked.connect(callback)
        return b

    def _section(self, lay, zh, tw, en):
        section = _PrefCard()
        self._text(section.title_label, zh, tw, en)
        lay.addWidget(section)
        return section

    def _row(self, section, copy, control, helper=None):
        desc = self._label(*helper) if helper else QLabel()
        title = self._label(*copy)
        self._last_row_title = title
        return section.add_setting_row(title, desc, control)

    def _save(self, key, value):
        try:
            self._prefs = save_preferences({key: value})
            apply_preferences(self.main_window, self._prefs)
            if key == "ui_scale":
                self._apply_scale()
        except (OSError, ValueError) as exc:
            StudioMessageBox.warning(self, self._copy("设置保存失败", "設定儲存失敗", "Cannot save settings"), str(exc))

    def _toggle(self, key, page):
        w = StudioToggleSwitch()
        w.setFixedSize(32, 18)
        backing = {"vocal_separation":"chk_vocal_sep", "tail_extension":"chk_tail_ext", "checkerboard":"chk_checker", "beat_grid":"chk_beat_grid", "edge_snap":"chk_snap_beat", "loop_selection":"chk_auto_loop"}.get(key)
        source = getattr(self.main_window, backing, None) if backing else None
        w.setChecked(source.isChecked() if source is not None else self._prefs[key])
        if source is not None:
            source.toggled.connect(w.setChecked)
        w.toggled.connect(lambda v: self._save(key, v))
        self._resetters[page].append(lambda: w.setChecked(DEFAULTS[key]))
        setattr(self, "pref_" + key, w)
        return w

    def _combo(self, key, page, options):
        w = QComboBox()
        w.setMinimumWidth(200)
        w.setMaximumWidth(300)
        for value, copy in options:
            w.addItem(self._copy(*copy), value)
        w.setCurrentIndex(max(0, w.findData(self._prefs[key])))
        w.currentIndexChanged.connect(lambda _: self._save(key, w.currentData()))
        self._combos.append((w, options))
        self._resetters[page].append(lambda: w.setCurrentIndex(max(0, w.findData(DEFAULTS[key]))))
        setattr(self, "pref_" + key, w)
        _tabular(w)
        return w

    def _segments(self, key, page, options):
        w = QFrame()
        w.setObjectName("SegmentedTrack")
        row = QHBoxLayout(w)
        row.setContentsMargins(2, 2, 2, 2)
        row.setSpacing(2)
        group = QButtonGroup(w)
        for value, copy in options:
            b = self._text(QPushButton(), *copy)
            b.setObjectName("SegmentedTabBtn")
            b.setCheckable(True)
            b.setFixedHeight(24)
            group.addButton(b)
            b.setChecked(self._prefs[key] == value)
            b.clicked.connect(lambda _, v=value: self._save(key, v))
            self._resetters[page].append(lambda b=b, v=value: b.setChecked(v == DEFAULTS[key]))
            row.addWidget(b)
            _tabular(b)
        self._resetters[page].append(lambda: self._save(key, DEFAULTS[key]))
        setattr(self, "pref_" + key, w)
        return w

    def _spin(self, key, page, lo, hi, suffix):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setSuffix(suffix)
        w.setFixedWidth(112)
        w.setValue(self._prefs[key])
        w.valueChanged.connect(lambda v: self._save(key, v))
        self._resetters[page].append(lambda: w.setValue(DEFAULTS[key]))
        setattr(self, "pref_" + key, w)
        _tabular(w)
        return w

    def _path(self, key, page, open_button=False):
        w = QWidget()
        w.setFixedWidth(360)
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        def path():
            return str(cache_directory()) if key == "cache_dir" else self._prefs[key]
        label = _ElidedLabel(path())
        label.setObjectName("PreferencePath")
        row.addWidget(label, 1)
        def pick():
            selected = QFileDialog.getExistingDirectory(self, self._copy("选择目录", "選擇目錄", "Choose directory"), path())
            if selected:
                if key == "cache_dir" and Path(selected).name not in ("_studio_cache", "lyricpulse_cache", "karaoke_studio_cache"):
                    selected = str(Path(selected) / "_studio_cache")
                    try:
                        Path(selected).mkdir(parents=True, exist_ok=True)
                    except OSError as exc:
                        StudioMessageBox.warning(self, "Cache directory", str(exc))
                        return
                self._save(key, selected)
                label.setText(path())
                if key == "cache_dir":
                    self._refresh_cache_usage()
        row.addWidget(self._button("更改", "更改", "Change", pick))
        if open_button:
            row.addWidget(self._button("打开目录", "開啟目錄", "Open", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(path()))))
        self._resetters[page].append(lambda: (self._save(key, DEFAULTS[key]), label.setText(path())))
        return w

    def _make_page_shell(self, key):
        page = QWidget(self.pages)
        root = QVBoxLayout(page)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        header = QFrame(page)
        header.setObjectName("PreferencePageHeader")
        header.setFixedHeight(40)
        row = QHBoxLayout(header)
        row.setContentsMargins(16, 0, 16, 0)
        title = self._text(_ElidedLabel(), *self._TITLES[key])
        title.setObjectName("PreferencePageTitle")
        self._page_titles[key] = title
        row.addWidget(title, 1)
        reset = self._button("恢复本页默认", "還原本頁預設", "Reset page defaults", lambda: self._reset_page(key), parent=header)
        row.addWidget(reset)
        # About has no mutable preferences; never reset app info or installed models.
        reset.setVisible(key != "about")
        root.addWidget(header)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.Shape.NoFrame)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget()
        host_l = QHBoxLayout(host)
        host_l.setContentsMargins(16, 4, 16, 12)
        content = QWidget()
        content.setMaximumWidth(720)
        content.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay = QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        host_l.addWidget(content, 1)
        host_l.addStretch(0)
        sc.setWidget(host)
        root.addWidget(sc, 1)
        self.pages.addWidget(page)
        return lay

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QHBoxLayout()
        body.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("SettingsSidebar")
        sidebar.setFixedWidth(188)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(8, 12, 8, 8)
        side.setSpacing(5)
        self.ed_sidebar_search = QLineEdit()
        self.ed_sidebar_search.setObjectName("SettingsSearchInput")
        self.ed_sidebar_search.setClearButtonEnabled(True)
        self.ed_sidebar_search.textChanged.connect(self._on_sidebar_search)
        side.addWidget(self.ed_sidebar_search)
        self.nav_group = QButtonGroup(self)
        for group, copy in ((self._WORKSPACE_PAGES, ("工作区", "工作區", "Workspace")),
                            (self._SYSTEM_PAGES, ("引擎与系统", "引擎與系統", "Engine & System"))):
            label = self._label(*copy)
            label.setObjectName("SettingsNavGroup")
            side.addWidget(label)
            for key in group:
                b = self._text(QPushButton(), *self._TITLES[key])
                b.setObjectName("SettingsNavBtn")
                b.setCheckable(True)
                b.setIcon(make_settings_nav_icon(key))
                b.setIconSize(QSize(14, 14))
                b.clicked.connect(lambda _, k=key: self.select_page(k))
                self.nav_group.addButton(b)
                self._nav_buttons[key] = b
                side.addWidget(b)
        side.addStretch(1)
        brand = QHBoxLayout()
        self.lbl_sidebar_logo = QLabel()
        self.lbl_sidebar_logo.setPixmap(load_app_logo_pixmap(16))
        self.lbl_sidebar_brand = QLabel("LyricPulse")
        brand.addWidget(self.lbl_sidebar_logo)
        brand.addWidget(self.lbl_sidebar_brand, 1)
        brand.addWidget(QLabel(APP_VERSION_TAG))
        side.addLayout(brand)
        body.addWidget(sidebar)
        self.pages = QStackedWidget()
        body.addWidget(self.pages, 1)
        outer.addLayout(body, 1)
        self._build_general(self._make_page_shell("general"))
        self._build_audio(self._make_page_shell("sync"))
        self._build_render(self._make_page_shell("render"))
        ai_l = self._make_page_shell("ai_models")
        self.model_manager_widget = AIModelManagerWidget(self.main_window.ai_pipeline.model_manager,
            self, ui_lang=self._lang(), hw=self._hw_profile, hw_is_placeholder=get_cached_hardware() is None)
        ai_l.addWidget(self.model_manager_widget, 1)
        self.model_table = self.model_manager_widget.table
        self._build_inference(self.model_manager_widget)
        sc_l = self._make_page_shell("shortcuts")
        self.shortcuts_widget = KeyboardShortcutsWidget(ui_lang=self._lang(), parent=self)
        self.shortcuts_widget.shortcut_changed.connect(lambda *_: self.shortcuts_widget.apply_overrides_to_window(self.main_window))
        self.shortcuts_widget.apply_overrides_to_window(self.main_window)
        self.shortcuts_table = self.shortcuts_widget.table
        sc_l.addWidget(self.shortcuts_widget, 1)
        self._resetters["shortcuts"].append(self.shortcuts_widget.reset_all)
        self._build_about(self._make_page_shell("about"))
        footer = QFrame()
        footer.setObjectName("PrefFooter")
        footer.setFixedHeight(44)
        foot = QHBoxLayout(footer)
        foot.setContentsMargins(14, 0, 14, 0)
        self.lbl_live_hint = QLabel()
        foot.addWidget(self.lbl_live_hint)
        foot.addStretch(1)
        self.btn_close = self._button("完成", "完成", "Done", self.accept, True)
        foot.addWidget(self.btn_close)
        outer.addWidget(footer)

    def _build_general(self, lay):
        self.card_general = s = self._section(lay, "界面与显示", "介面與顯示", "Interface & Display")
        self.combo_ui_lang = QComboBox()
        for text, value in (("English (US)", "en"), ("简体中文", "zh"), ("繁體中文", "zh-TW")):
            self.combo_ui_lang.addItem(text, value)
        self.combo_ui_lang.setCurrentIndex(self.combo_ui_lang.findData(self._lang()))
        self.combo_ui_lang.currentIndexChanged.connect(self._on_language_changed)
        self._row(s, ("界面语言", "介面語言", "Interface language"), self.combo_ui_lang)
        # Hidden compatibility adapter, never a duplicate visible theme selector.
        self.combo_ui_theme = QComboBox(self)
        self.combo_ui_theme.hide()
        gallery = QWidget()
        self.theme_gallery_layout = QHBoxLayout(gallery)
        self.theme_gallery_layout.setContentsMargins(0, 0, 0, 0)
        self.theme_gallery_layout.setSpacing(8)
        for spec in list_themes():
            self.combo_ui_theme.addItem(tr(self._lang(), spec.i18n_key), spec.theme_id)
            card = _ThemeSwatchCard(spec, self._lang())
            card.clicked.connect(self._on_swatch_clicked)
            self._theme_swatch_cards[spec.theme_id] = card
            self.theme_gallery_layout.addWidget(card)
        self.combo_ui_theme.setCurrentIndex(max(0, self.combo_ui_theme.findData(getattr(self.main_window, "ui_theme", get_active_theme_id()))))
        self.combo_ui_theme.currentIndexChanged.connect(self._on_theme_changed)
        self._row(s, ("界面主题", "介面主題", "Interface theme"), gallery)
        self.lbl_theme = self._last_row_title
        self._row(s, ("界面缩放", "介面縮放", "Interface scale"), self._segments("ui_scale", "general", [(v, (f"{v}%",)*3) for v in (100,125,150)]))
        s = self._section(lay, "启动与自动保存", "啟動與自動儲存", "Startup & Auto-Save")
        self._row(s, ("启动时自动打开上次工程", "啟動時開啟上次專案", "Reopen last project on startup"), self._toggle("reopen_last_project", "general"))
        self._row(s, ("默认工程目录", "預設專案目錄", "Default project directory"), self._path("default_project_dir", "general"))
        self.combo_autosave = QComboBox()
        try:
            cfg = read_config()
        except (OSError, ValueError):
            cfg = {}
        autosave_options = []
        for v, text in ((0, ("关闭", "關閉", "Off")), (3,("3 分钟","3 分鐘","3 minutes")), (5,("5 分钟","5 分鐘","5 minutes")), (10,("10 分钟","10 分鐘","10 minutes"))):
            self.combo_autosave.addItem(self._copy(*text), v)
            autosave_options.append((v, text))
        self._combos.append((self.combo_autosave, autosave_options))
        self.combo_autosave.setCurrentIndex(max(0, self.combo_autosave.findData(cfg.get("autosave_interval_min", 5) if cfg.get("autosave_enabled", False) else 0)))
        self.combo_autosave.currentIndexChanged.connect(self._autosave_changed)
        self._row(s, ("自动保存间隔", "自動儲存間隔", "Auto-save interval"), self.combo_autosave)
        self._row(s, ("最大撤销步数", "最大復原步數", "Maximum undo steps"), self._spin("max_undo_steps", "general", 1,1000,""))
        self._resetters["general"] += [lambda: self.combo_autosave.setCurrentIndex(0), lambda: self.combo_ui_theme.setCurrentIndex(max(0,self.combo_ui_theme.findData("blue"))), lambda: self.combo_ui_lang.setCurrentIndex(self.combo_ui_lang.findData("zh"))]
        lay.addStretch(1)

    def _build_audio(self, lay):
        s = self._section(lay, "音频硬件与延迟补偿", "音訊硬體與延遲補償", "Audio Hardware & Latency")
        options = [("", ("系统默认", "系統預設", "System Default"))]
        try:
            from PySide6.QtMultimedia import QMediaDevices
            for dev in QMediaDevices.audioOutputs():
                options.append((bytes(dev.id()).hex(), (dev.description(),)*3))
        except ImportError:
            pass
        if self._prefs["audio_device"] and self._prefs["audio_device"] not in [o[0] for o in options]:
            options.append((self._prefs["audio_device"], ("已断开设备（使用系统默认）","已中斷裝置（使用系統預設）","Disconnected device (system fallback)")))
        self._row(s, ("音频输出设备", "音訊輸出裝置", "Audio output device"), self._combo("audio_device", "sync", options))
        self._row(s, ("采样率", "取樣率", "Sample rate"), self._segments("sample_rate", "sync", [(48000,("48 kHz",)*3),(44100,("44.1 kHz",)*3)]))
        latency = QWidget()
        row = QHBoxLayout(latency)
        row.setContentsMargins(0,0,0,0)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(-200,200)
        slider.setFixedWidth(130)
        slider.setValue(self._prefs["tap_latency_ms"])
        spin = self._spin("tap_latency_ms","sync",-200,200," ms")
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)
        row.addWidget(slider)
        row.addWidget(spin)
        self._row(s, ("打点监听延迟补偿","打點監聽延遲補償","Tap latency offset"), latency,
            ("补偿蓝牙耳机或外置声卡延迟，防止逐字打点整体偏晚","補償藍牙耳機或外接音效卡延遲","Compensate for Bluetooth or audio device latency; positive values shift taps earlier."))
        self.card_ai_sync = s = self._section(lay,"AI 分轨与打点行为","AI 分軌與打點行為","AI Separation & Tapping")
        self.chk_vocal_sep = self._toggle("vocal_separation","sync")
        self._row(s,("对齐前自动分离人声与伴奏","對齊前分離人聲與伴奏","Separate vocals before alignment"),self.chk_vocal_sep)
        self.chk_tail_ext = self._toggle("tail_extension","sync")
        self._row(s,("自动延长句尾长音拖拍","自動延長句尾長音","Extend held vocal notes"),self.chk_tail_ext)
        self.combo_tap_mode = self._combo("tap_mode","sync",[("hold_release",("按住开始，松手结束 (适合拖音)","按住開始，放開結束 (適合長音)","Hold to mark start, release for end")),("rhythmic_beat",("单击打点","單擊打點","Single tap per word"))])
        self._row(s,("逐字打点模式","逐字打點模式","Tap-to-Sync mode"),self.combo_tap_mode)
        self._row(s,("试听前卷时间 (Pre-roll)","試聽前卷時間 (Pre-roll)","Preview pre-roll"),self._spin("preview_pre_roll_ms","sync",0,5000," ms"))
        self.card_stage = s = self._section(lay,"时间轴与画布默认辅助","時間軸與畫布預設輔助","Timeline & Canvas Defaults")
        self._row(s,("时间轴播放跟随模式","時間軸播放跟隨模式","Playhead follow mode"),self._segments("timeline_follow","sync",[("smooth",("平滑跟随","平滑跟隨","Smooth")),("page",("翻页滚动","翻頁捲動","Page")),("off",("关闭","關閉","Off"))]))
        grid = QGridLayout()
        for i,(key,attr,copy) in enumerate((("checkerboard","chk_checker",("透明棋盘格","透明棋盤格","Checkerboard background")),("beat_grid","chk_beat_grid",("节拍网格","節拍網格","Beat grid")),("edge_snap","chk_snap_beat",("边缘吸附","邊緣吸附","Edge snapping")),("loop_selection","chk_auto_loop",("循环选区","循環選區","Loop selection")))):
            w = self._toggle(key,"sync")
            setattr(self,attr,w)
            r = QHBoxLayout()
            r.addWidget(self._label(*copy),1)
            r.addWidget(w)
            r.setContentsMargins(0,4,20,4)
            grid.addLayout(r,i//2,i%2)
        s._layout.addLayout(grid)
        lay.addStretch(1)

    def _build_render(self, lay):
        self.card_export = s = self._section(lay,"默认渲染配置","預設渲染設定","Default Render Configuration")
        self._row(s,("硬件编码器优先级","硬體編碼器優先順序","Encoder priority"),self._combo("encoder_priority","render",[("auto",("自动 (优先硬件)","自動 (優先硬體)","Auto (hardware preferred)")),("qsv",("Intel QSV",)*3),("software",("仅软件编码","僅軟體編碼","Software only"))]))
        self._row(s,("默认导出目录","預設匯出目錄","Default export directory"),self._path("default_export_dir","render"))
        self._row(s,("导出完成后","匯出完成後","After export completes"),self._combo("export_after","render",[("none",("无动作","無動作","No action")),("folder",("打开输出文件夹","開啟輸出資料夾","Open output folder")),("sound",("播放提示音","播放提示音","Play notification sound"))]))
        s = self._section(lay,"媒体与人声缓存","媒體與人聲快取","Media & Vocal Cache")
        self._row(s,("缓存目录","快取目錄","Cache directory"),self._path("cache_dir","render",True))
        self._row(s,("最大缓存上限","最大快取上限","Cache size limit"),self._spin("cache_limit_gb","render",1,1000," GB"))
        status = QHBoxLayout()
        self.lbl_cache_usage = QLabel()
        status.addWidget(self.lbl_cache_usage,1)
        status.addWidget(self._button("清理缓存","清理快取","Clear cache",self._clear_cache))
        s._layout.addLayout(status)
        QTimer.singleShot(0,self,self._refresh_cache_usage)
        lay.addStretch(1)

    def _build_inference(self, widget):
        row = QHBoxLayout()
        row.addWidget(self._label("推理设备","推理裝置","Inference device"))
        row.addWidget(self._combo("inference_device","ai_models",[("auto",("自动 (优先 GPU)","自動 (優先 GPU)","Auto (GPU preferred)")),("cpu",("强制 CPU","強制 CPU","Force CPU"))]))
        row.addWidget(self._label("显存策略","顯存策略","VRAM strategy"))
        strategy = self._combo("vram_strategy","ai_models",[("balanced",("平衡模式","平衡模式","Balanced")),("resident",("常驻显存 (极速)","常駐顯存 (極速)","Keep models in VRAM"))])
        row.addWidget(strategy)
        widget.layout().insertLayout(1,row)
        widget.mirror_combo.setCurrentIndex(max(0,widget.mirror_combo.findData(self._prefs["download_mirror"])))
        widget.mirror_combo.currentIndexChanged.connect(lambda _: self._save("download_mirror",widget.mirror_combo.currentData()))
        self._resetters["ai_models"].append(lambda: widget.mirror_combo.setCurrentIndex(0))

    def _build_about(self, lay):
        hero = QHBoxLayout()
        self.lbl_about_logo = logo = QLabel()
        logo.setPixmap(load_app_logo_pixmap(32))
        hero.addWidget(logo)
        col = QVBoxLayout()
        names = QHBoxLayout()
        self.lbl_about_hero = QLabel("LyricPulse")
        self.lbl_about_hero.setObjectName("PreferencePageTitle")
        self.lbl_about_app_v = self.lbl_about_hero
        self.lbl_about_ver_v = QLabel(APP_VERSION_TAG)
        _tabular(self.lbl_about_ver_v)
        names.addWidget(self.lbl_about_hero)
        names.addWidget(self.lbl_about_ver_v)
        names.addStretch(1)
        col.addLayout(names)
        col.addWidget(self._label("专业桌面卡拉 OK 歌词制作工作站","專業桌面卡拉 OK 歌詞製作工作站","Professional desktop karaoke lyrics workstation"))
        hero.addLayout(col,1)
        update = self._button("检查更新","檢查更新","Check updates",self._check_updates)
        hero.addWidget(update)
        lay.addLayout(hero)
        s = self._section(lay,"系统环境","系統環境","System Environment")
        import PySide6
        rust = sys.modules.get("karaoke_pybridge") is not None
        self.lbl_about_gpu_v = QLabel(self._hw_profile.gpu_name)
        self._env_values = [QLabel("jjsiew2014-art"),QLabel(f"{platform.system()} {platform.release()} ({platform.machine()})"),QLabel(f"Python {platform.python_version()} · PySide6 {PySide6.__version__}"),self._label("已就绪" if rust else "Python 回退", "已就緒" if rust else "Python 備援", "Ready" if rust else "Python fallback"),self.lbl_about_gpu_v]
        self.lbl_about_dev_v = self._env_values[0]
        env = QGridLayout()
        env.setColumnMinimumWidth(0,120)
        env.setColumnStretch(1,1)
        for i,copy in enumerate((("开发者","開發者","Developer"),("操作系统","作業系統","Operating system"),("运行环境","執行環境","Runtime"),("Rust 核心引擎","Rust 核心引擎","Rust core engine"),("图形设备","圖形裝置","Graphics device"))):
            env.addWidget(self._label(*copy),i,0)
            env.addWidget(self._env_values[i],i,1)
        s._layout.addLayout(env)
        row = QHBoxLayout()
        self.btn_copy_diagnostics = self._button("复制系统诊断信息","複製系統診斷資訊","Copy diagnostics",self._copy_diagnostics)
        row.addWidget(self.btn_copy_diagnostics)
        self.btn_open_console_log = self._button("打开运行日志控制台","開啟執行日誌主控台","Open log console",lambda: self.main_window._open_console_log_dialog())
        row.addWidget(self.btn_open_console_log)
        row.addWidget(self._button("打开日志目录","開啟日誌目錄","Open log folder",self._open_logs))
        row.addStretch(1)
        s._layout.addLayout(row)

        lic = self._section(lay, "开源许可与声明", "開源授權與聲明", "License & Legal Notices")
        lic_grid = QGridLayout()
        lic_grid.setColumnMinimumWidth(0, 120)
        lic_grid.setColumnStretch(1, 1)
        self.lbl_about_license_v = QLabel("GNU General Public License v3.0 (GPL-3.0)")
        self.lbl_about_copyright_v = QLabel("© 2026 LyricPulse Contributors (jjsiew2014-art)")
        for i, (copy, val) in enumerate((
            (("软件协议", "軟體授權", "Software license"), self.lbl_about_license_v),
            (("版权署名", "版權署名", "Copyright"), self.lbl_about_copyright_v),
        )):
            lic_grid.addWidget(self._label(*copy), i, 0)
            lic_grid.addWidget(val, i, 1)
        lic._layout.addLayout(lic_grid)

        self.lbl_about_license_note = self._label(
            "• 源代码：LyricPulse 源代码依据 GNU GPL-3.0 协议开源，可按协议自由使用、修改与再分发。\n"
            "• 内置运行库：安装包随附 FFmpeg / FFprobe (GPL-3.0)、PySide6 (LGPL-3.0 / GPL-3.0)、Noto Sans CJK 字体 (OFL-1.1) 及其他开源组件，详见 THIRD_PARTY_LICENSES.md。\n"
            "• 外部 AI 模型：本软件与安装包不包含任何第三方 AI 模型权重；模型由用户按需自行下载，受各模型自身协议（如 MIT、CC-BY-NC-4.0）约束。",
            "• 原始碼：LyricPulse 原始碼依據 GNU GPL-3.0 授權開源，可依授權自由使用、修改與再散布。\n"
            "• 內建執行庫：安裝包隨附 FFmpeg / FFprobe (GPL-3.0)、PySide6 (LGPL-3.0 / GPL-3.0)、Noto Sans CJK 字體 (OFL-1.1) 及其他開源元件，詳見 THIRD_PARTY_LICENSES.md。\n"
            "• 外部 AI 模型：本軟體與安裝包不包含任何第三方 AI 模型權重；模型由使用者依需求自行下載，受各模型自身授權（如 MIT、CC-BY-NC-4.0）約束。",
            "• Source Code: LyricPulse source code is licensed under GNU GPL-3.0.\n"
            "• Bundled Runtimes: Installers include FFmpeg / FFprobe (GPL-3.0), PySide6 (LGPL-3.0 / GPL-3.0), Noto Sans CJK fonts (OFL-1.1), and permissive open-source libraries; see THIRD_PARTY_LICENSES.md.\n"
            "• External AI Models: No third-party AI model weights are bundled. Models are downloaded separately by the user on demand and remain governed by their own licenses (e.g., MIT, CC-BY-NC-4.0).",
        )
        self.lbl_about_license_note.setObjectName("PreferenceDesc")
        self.lbl_about_license_note.setWordWrap(True)
        lic._layout.addWidget(self.lbl_about_license_note)

        lic_row = QHBoxLayout()
        self.btn_open_license = self._button(
            "查看 GPL-3.0 协议", "檢視 GPL-3.0 授權", "View GPL-3.0 License",
            lambda: self._open_legal_doc("LICENSE"),
        )
        self.btn_open_third_party = self._button(
            "查看第三方许可", "檢視第三方授權", "View Third-Party Licenses",
            lambda: self._open_legal_doc("THIRD_PARTY_LICENSES.md"),
        )
        lic_row.addWidget(self.btn_open_license)
        lic_row.addWidget(self.btn_open_third_party)
        lic_row.addStretch(1)
        lic._layout.addLayout(lic_row)
        lay.addStretch(1)

    def _reset_page(self,key):
        if StudioMessageBox.question(self,self._copy("恢复本页默认","還原本頁預設","Reset page defaults"),self._copy("本页偏好将立即恢复默认。已下载模型和工程内容不受影响。","本頁偏好將立即還原。模型與專案不受影響。","Reset this page immediately? Installed models and project contents are unchanged."),StudioMessageBox.StandardButton.Yes | StudioMessageBox.StandardButton.No,StudioMessageBox.StandardButton.No) != StudioMessageBox.StandardButton.Yes:
            return
        for reset in self._resetters[key]:
            reset()

    def select_page(self,page):
        idx = self._PAGE_KEYS.index(page) if isinstance(page,str) and page in self._PAGE_KEYS else (max(0,min(5,int(page))) if not isinstance(page,str) else 0)
        self.pages.setCurrentIndex(idx)
        if self._PAGE_KEYS[idx] == "about":
            self.lbl_about_gpu_v.setText(self.model_manager_widget.hw.gpu_name)
        self._nav_buttons[self._PAGE_KEYS[idx]].setChecked(True)

    def _on_sidebar_search(self,query):
        query = query.strip().casefold()
        matches = []
        for key,b in self._nav_buttons.items():
            page = self.pages.widget(self._PAGE_KEYS.index(key))
            visible_copy = " ".join(label.text() for label in page.findChildren(QLabel) if not label.isHidden())
            if key in ("shortcuts", "ai_models"):
                table = self.shortcuts_table if key == "shortcuts" else self.model_table
                visible_copy += " " + " ".join(table.item(r,c).text() for r in range(table.rowCount()) for c in range(table.columnCount()) if table.item(r,c) is not None and not table.isColumnHidden(c))
            text = " ".join((*self._TITLES[key],self._SEARCH_KEYWORDS[key], visible_copy)).casefold()
            match = not query or query in text
            b.setEnabled(match)
            if match:
                matches.append(key)
        self.ed_sidebar_search.setToolTip("" if matches else self._copy("未找到匹配设置","找不到符合設定","No matching settings"))
        if matches and self._PAGE_KEYS[self.pages.currentIndex()] not in matches:
            self.select_page(matches[0])

    def _on_swatch_clicked(self,theme_id):
        self.combo_ui_theme.setCurrentIndex(self.combo_ui_theme.findData(theme_id))

    def _on_theme_changed(self,*_):
        self.main_window.set_theme(self.combo_ui_theme.currentData())
        self._refresh_theme_styles()

    def _on_language_changed(self,*_):
        lang = self.combo_ui_lang.currentData()
        try:
            patch_config({"ui_lang": lang})
        except (OSError, ValueError) as exc:
            StudioMessageBox.warning(self, self._copy("语言设置保存失败", "語言設定儲存失敗", "Cannot save language"), str(exc))
        self.main_window.set_language(lang)
        self._retranslate()

    def _retranslate(self):
        lang = self._lang()
        self.setWindowTitle(tr(lang,"settings_title"))
        for widget,copy in self._texts:
            widget.setText(self._widget_text(widget, self._copy(*copy)))
        for combo,options in self._combos:
            for i,(_,copy) in enumerate(options):
                combo.setItemText(i,self._copy(*copy))
        for i,spec in enumerate(list_themes()):
            self.combo_ui_theme.setItemText(i,tr(lang,spec.i18n_key))
            self._theme_swatch_cards[spec.theme_id].set_language(lang)
        self.ed_sidebar_search.setPlaceholderText(self._copy("搜索设置项...","搜尋設定項...","Search settings..."))
        self.lbl_live_hint.setText("● " + tr(lang,"set_live_hint"))
        # Both embedded editors are already initialized in the active language.
        # Rebuilding their tables again during opening repeats model filesystem
        # checks and shortcut-widget creation without changing any visible copy.
        if self.shortcuts_widget.ui_lang != lang:
            self.shortcuts_widget.set_ui_lang(lang)
        if self.model_manager_widget.ui_lang != lang:
            self.model_manager_widget.set_ui_lang(lang)
        self._on_sidebar_search(self.ed_sidebar_search.text())

    def _refresh_theme_styles(self):
        c = StudioColors
        self.setStyleSheet(build_studio_qss() + f"""
            QDialog {{ background: #0F0F11; }}
            QFrame#SettingsSidebar {{ background: #141417; border: none; border-right: 1px solid #2E2E34; }}
            QPushButton#SettingsNavBtn {{ border: none; border-left: 2px solid transparent; border-radius: 0; padding: 7px 6px; text-align: left; font-size: 12px; }}
            QPushButton#SettingsNavBtn:checked {{ background: {c.ACCENT_PRIMARY_BG}; border-left: 2px solid {c.ACCENT_PRIMARY}; color: #E5E5EA; }}
            QFrame#PreferencePageHeader {{ background: #18181B; border: none; border-bottom: 1px solid #232327; }}
            QLabel#PreferencePageTitle {{ font-size: 15px; font-weight: 600; color: #E5E5EA; }}
            QFrame#PreferenceSection {{ background: transparent; border: none; }}
            QLabel#PreferenceSectionTitle {{ font-size: 12px; font-weight: 600; color: #E5E5EA; }}
            QLabel#PrefRowTitle {{ font-size: 12px; color: #E5E5EA; }}
            QLabel#PrefRowDesc {{ font-size: 11px; color: #8E8E93; }}
            QFrame#PrefRowDivider {{ background: #232327; border: none; max-height: 1px; min-height: 1px; }}
            QFrame#PrefFooter {{ background: #18181B; border: none; border-top: 1px solid #2E2E34; }}
            QLabel#PreferencePath {{ background: #232327; border: none; border-radius: 4px; padding: 4px 6px; font-size: 11px; }}
            QComboBox, QSpinBox, QLineEdit {{ min-height: 24px; font-size: 12px; }}
            QFrame#ThemeSwatchCard {{ border: 1px solid #2E2E34; border-radius: 4px; background: #18181B; }}
            QFrame#ThemeSwatchCard[selected="true"] {{ border: 1px solid {c.ACCENT_PRIMARY}; background: {c.ACCENT_PRIMARY_BG}; }}
            QSlider::sub-page:horizontal {{ background: {c.ACCENT_PRIMARY}; }}
            QFrame#PrefCard {{ background: transparent; border: none; border-radius: 0; }}
        """)
        for tid,card in self._theme_swatch_cards.items():
            card.set_selected(tid == self.combo_ui_theme.currentData())
        for key,b in self._nav_buttons.items():
            b.setIcon(make_settings_nav_icon(key))
        for sw in self.findChildren(StudioToggleSwitch):
            sw.update()
        self._apply_scale()

    def _apply_scale(self):
        from app.preferences_runtime import scale_interface
        scale_interface(self.main_window, self._prefs["ui_scale"])
        scale_interface(self, self._prefs["ui_scale"])

    def _autosave_changed(self,*_):
        value = self.combo_autosave.currentData()
        try:
            patch_config({"autosave_enabled":bool(value),"autosave_interval_min":value or 5})
            self.main_window._apply_autosave_settings()
        except (OSError,ValueError) as exc:
            StudioMessageBox.warning(self,"Auto-save",str(exc))

    def _refresh_cache_usage(self):
        self.lbl_cache_usage.setText(self._copy("当前缓存用量 ","目前快取用量 ","Current cache usage ") + _format_size(_dir_size_bytes(cache_directory())))
        _tabular(self.lbl_cache_usage)

    def _clear_cache(self):
        # Never recursively delete an arbitrary user-selected folder. Only known generated artifacts.
        busy = getattr(self.main_window, "_processing_busy", lambda: False)()
        if getattr(self.main_window,"_is_playing",False) or busy:
            StudioMessageBox.information(self,self._copy("缓存正在使用","快取使用中","Cache in use"),self._copy("请停止播放和后台处理后重试。","請停止播放與背景處理後重試。","Stop playback and background processing first."))
            return
        if StudioMessageBox.question(self,self._copy("清理缓存","清理快取","Clear cache"),self._copy("仅清理已生成的临时媒体。工程和模型不会删除。","僅清理產生的暫存媒體。專案與模型不會刪除。","Remove generated temporary media only? Projects and models are untouched."),StudioMessageBox.StandardButton.Yes | StudioMessageBox.StandardButton.No,StudioMessageBox.StandardButton.No) != StudioMessageBox.StandardButton.Yes:
            return
        from app.preferences_runtime import clear_generated_cache, protected_media_paths
        failures = clear_generated_cache(cache_directory(), protected=protected_media_paths(self.main_window))
        if failures:
            StudioMessageBox.warning(self, self._copy("部分缓存未能清理", "部分快取無法清理", "Some cache files could not be cleared"), "\n".join(failures[:4]))
        self._refresh_cache_usage()

    def _copy_diagnostics(self):
        manager = self.model_manager_widget
        self.lbl_about_gpu_v.setText(manager.hw.gpu_name)
        rt = manager._rt_cache or {}
        text = f"LyricPulse {APP_VERSION_TAG}\n" + "\n".join(w.text() for w in self._env_values) + "\nLicense: GPL-3.0\nONNX Runtime: " + str(rt.get("onnxruntime_version") or "unavailable / detecting") + "\nProviders: " + ", ".join(manager.hw.preferred_onnx_providers)
        QApplication.clipboard().setText(text)
        self.btn_copy_diagnostics.setText(self._copy("已复制","已複製","Copied"))
        QTimer.singleShot(1800,self,lambda: self.btn_copy_diagnostics.setText(self._copy("复制系统诊断信息","複製系統診斷資訊","Copy diagnostics")))

    def _open_logs(self):
        from app.ui.theme import _theme_settings_file_path
        directory = _theme_settings_file_path().parent / "logs"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            from datetime import datetime
            snapshot = directory / f"runtime-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
            snapshot.write_text("\n".join(getattr(self.main_window, "_console_logs", [])), encoding="utf-8")
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))
        except OSError as exc:
            StudioMessageBox.warning(self, self._copy("日志目录不可用", "日誌目錄無法使用", "Log folder unavailable"), str(exc))

    def _resolve_legal_doc_path(self, filename: str) -> Optional[Path]:
        candidates = []
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            base = Path(meipass)
            candidates.extend([base / "licenses" / filename, base / filename])
        if getattr(sys, "frozen", False):
            exe_dir = Path(sys.executable).resolve().parent
            candidates.extend([exe_dir / "_internal" / "licenses" / filename, exe_dir / "licenses" / filename, exe_dir / filename])
        repo_root = Path(__file__).resolve().parents[2]
        candidates.extend([repo_root / filename, repo_root / "packaging" / "licenses" / filename])
        for p in candidates:
            if p.is_file():
                return p
        return None

    def _open_legal_doc(self, filename: str):
        path = self._resolve_legal_doc_path(filename)
        if path is None:
            StudioMessageBox.information(
                self,
                self._copy("许可文件", "授權檔案", "License document"),
                self._copy(
                    f"未在当前目录找到 {filename}，请前往 LyricPulse 官方仓库查看完整协议文本。",
                    f"未在目前目錄找到 {filename}，請前往 LyricPulse 官方倉庫檢視完整授權文字。",
                    f"{filename} was not found locally. Please view the full license text in the official LyricPulse repository.",
                ),
            )
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _check_updates(self):
        # No update service is configured: be explicit, don't claim a successful online check.
        StudioMessageBox.information(self,self._copy("检查更新","檢查更新","Check updates"),self._copy(f"当前版本 {APP_VERSION_TAG}。此构建尚未配置在线更新服务。",f"目前版本 {APP_VERSION_TAG}。此版本尚未設定線上更新服務。",f"Current version {APP_VERSION_TAG}. This build has no online update service configured."))

    def showEvent(self,event):
        super().showEvent(event)
        apply_windows_dark_titlebar(self)

    def done(self,result):
        self.model_manager_widget.shutdown_worker()
        super().done(result)

    def closeEvent(self,event):
        self.model_manager_widget.shutdown_worker()
        super().closeEvent(event)
