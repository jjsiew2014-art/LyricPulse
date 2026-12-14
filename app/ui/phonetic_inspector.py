"""Additive controls for the existing 92px NLE ruby inspector and its style handlers."""
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QWidget
from app.phonetics import normalize_phonetic_style, _cantonese_engine
from app.ui.theme import InspectorRow
from app.ui.new_subtitle_track_dialog import NleCheckBox


def text(window, zh, tw, en):
    return en if window.ui_lang == "en" else tw if window.ui_lang == "zh-TW" else zh


def row(*widgets):
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    for item in widgets:
        layout.addWidget(item, 1 if isinstance(item, QComboBox) else 0)
    return widget


def changed(window):
    window._update_style_dependent_states()
    window._on_style_edited()


def scheme_selector(window):
    window.combo_phonetic_scheme = QComboBox()
    for zh, tw, en, scheme in (("汉语拼音", "漢語拼音", "Hanyu Pinyin", "pinyin"),
                               ("台湾注音", "台灣注音", "Taiwan Bopomofo", "bopomofo"),
                               ("粤语拼音", "粵語拼音", "Cantonese Jyutping", "jyutping")):
        window.combo_phonetic_scheme.addItem(text(window, zh, tw, en), scheme)
    window.combo_phonetic_scheme.setFixedHeight(28)
    window.combo_phonetic_scheme.currentIndexChanged.connect(lambda *_: changed(window))
    return row(window.chk_ruby, window.combo_phonetic_scheme)


def build_scheme_options(window, layout):
    window.lbl_phonetic_options = QLabel()
    window.combo_pinyin_tones = QComboBox()
    window.combo_pinyin_tones.addItem(text(window, "带声调", "帶聲調", "Tone marks"), "toned")
    window.combo_pinyin_tones.addItem(text(window, "无声调", "無聲調", "No tones"), "plain")
    window.combo_bopomofo_layout = QComboBox()
    window.combo_bopomofo_layout.addItem(text(window, "字上方横排", "字上方橫排", "Horizontal above"), "horizontal_above")
    window.combo_bopomofo_layout.addItem(text(window, "字右侧竖排", "字右側直排", "Vertical right"), "vertical_right")
    window.chk_jyutping_tones = NleCheckBox()
    window.chk_jyutping_tones.setChecked(True)
    for combo in (window.combo_pinyin_tones, window.combo_bopomofo_layout):
        combo.setFixedHeight(28)
        combo.currentIndexChanged.connect(lambda *_: changed(window))
    window.chk_jyutping_tones.toggled.connect(lambda *_: changed(window))
    layout.addWidget(InspectorRow(window.lbl_phonetic_options, row(window.combo_pinyin_tones, window.combo_bopomofo_layout, window.chk_jyutping_tones)))
    window.chk_ruby_anti_collision = NleCheckBox()
    window.chk_ruby_anti_collision.setChecked(True)
    window.chk_ruby_anti_collision.toggled.connect(window._on_style_edited)


def add_independent_strokes(window, layout):
    window.lbl_ruby_unsung_stroke = QLabel()
    window.lbl_ruby_sung_stroke = QLabel()
    window.chk_ruby_sung_stroke = NleCheckBox()
    window.chk_ruby_sung_stroke.toggled.connect(lambda *_: changed(window))
    window.ruby_unsung_stroke_picker = window._make_color_picker_row(window.ed_ruby_stroke, compact=True)
    window.ruby_sung_stroke_picker = window._make_color_picker_row(window.ed_ruby_sung_stroke, compact=True)
    window.ruby_unsung_stroke_row = InspectorRow(window.lbl_ruby_unsung_stroke, window.ruby_unsung_stroke_picker)
    window.ruby_sung_stroke_row = InspectorRow(window.lbl_ruby_sung_stroke, row(window.chk_ruby_sung_stroke, window.ruby_sung_stroke_picker))
    layout.addWidget(window.ruby_unsung_stroke_row)
    layout.addWidget(window.ruby_sung_stroke_row)


def update_states(window):
    if not hasattr(window, "combo_phonetic_scheme"):
        return
    scheme = window.combo_phonetic_scheme.currentData()
    window.combo_phonetic_scheme.setToolTip(text(window, "粤语词典组件未安装：暂用内置字典，缺字不伪造读音。请安装项目依赖并重启。", "粵語詞典元件未安裝：暫用內建字典，缺字不偽造讀音。請安裝專案依賴並重新啟動。", "Cantonese package missing: embedded dictionary only; unknown readings stay empty. Install project dependencies and restart.") if scheme == "jyutping" and _cantonese_engine() is None else "")
    if hasattr(window, "combo_pinyin_tones"):
        window.combo_pinyin_tones.setVisible(scheme == "pinyin")
        window.combo_bopomofo_layout.setVisible(scheme == "bopomofo")
        window.chk_jyutping_tones.setVisible(scheme == "jyutping")
    if hasattr(window, "ruby_sung_stroke_row"):
        independent = not window.chk_ruby_follow_stroke.isChecked()
        window.ruby_unsung_stroke_row.setVisible(independent)
        window.ruby_sung_stroke_row.setVisible(independent)
        window.ruby_sung_stroke_picker.setEnabled(window.chk_ruby_sung_stroke.isChecked())
        window.ed_ruby_stroke.setEnabled(independent)
        if window.ed_ruby_stroke in window.color_swatches:
            window.color_swatches[window.ed_ruby_stroke].setEnabled(independent)


def sync_controls(window, raw):
    cfg = normalize_phonetic_style(raw)
    for combo, value in ((window.combo_phonetic_scheme, cfg["scheme"]), (window.combo_pinyin_tones, cfg["pinyin_tone_mode"]),
                         (window.combo_bopomofo_layout, cfg["bopomofo_layout"])):
        combo.setCurrentIndex(max(0, combo.findData(value)))
    window.chk_jyutping_tones.setChecked(cfg["jyutping_show_tones"])
    window.chk_ruby_anti_collision.setChecked(cfg["anti_collision"])
    window.chk_ruby_follow_stroke.setChecked(cfg["follow_main_stroke"])
    window.chk_ruby_sung_stroke.setChecked(cfg["sung_stroke_enabled"])
    window.ed_ruby_sung_stroke.setText(cfg["sung_stroke_color"])
    window.chk_ruby_follow_font.setChecked(cfg["follow_main_font"])
    window.ruby_font_combo.setText((window.project.get("style_preset") or {}).get("font_family", cfg["font_family"]) if cfg["follow_main_font"] else cfg["font_family"])
    window.chk_ruby_follow_colors.setChecked(cfg["follow_main_color"])
    update_states(window)


def style_fields(window):
    return {"scheme": window.combo_phonetic_scheme.currentData(),
            "pinyin_tone_mode": window.combo_pinyin_tones.currentData(),
            "bopomofo_layout": window.combo_bopomofo_layout.currentData(),
            "jyutping_show_tones": window.chk_jyutping_tones.isChecked(),
            "anti_collision": window.chk_ruby_anti_collision.isChecked(),
            "follow_main_font": window.chk_ruby_follow_font.isChecked(),
            "follow_main_color": window.chk_ruby_follow_colors.isChecked(),
            "follow_main_stroke": window.chk_ruby_follow_stroke.isChecked(),
            "sung_stroke_enabled": window.chk_ruby_sung_stroke.isChecked(),
            "sung_stroke_color": window.ed_ruby_sung_stroke.text().strip() or "#FFFFFF"}


def localize(window):
    if not hasattr(window, "lbl_phonetic_options"):
        return
    labels = ((window.lbl_ruby_enable, "开关 / 方案", "開關 / 方案", "Enable / scheme"),
              (window.lbl_phonetic_options, "方案选项", "方案選項", "Scheme options"),
              (window.lbl_ruby_anim_row, "动画同步", "動畫同步", "Animation sync"),
              (window.lbl_ruby_font, "字体设置", "字型設定", "Font settings"),
              (window.lbl_ruby_size_style, "字号 / 样式", "字級 / 樣式", "Size / style"),
              (window.lbl_ruby_spacing, "位置间距", "位置間距", "Position / spacing"),
              (window.lbl_ruby_color_mode, "配色方案", "配色方案", "Colors"),
              (window.lbl_ruby_fill_cols, "独立配色", "獨立配色", "Custom colors"),
              (window.lbl_ruby_stroke, "描边设置", "描邊設定", "Stroke settings"),
              (window.lbl_ruby_unsung_stroke, "未唱描边", "未唱描邊", "Unsung stroke"),
              (window.lbl_ruby_sung_stroke, "已唱描边", "已唱描邊", "Sung stroke"))
    for label, zh, tw, en in labels:
        window._set_insp_label(label, text(window, zh, tw, en))
    for checkbox, zh, tw, en in ((window.chk_ruby, "启用", "啟用", "Enable"),
        (window.chk_jyutping_tones, "显示声调数字", "顯示聲調數字", "Tone numbers"),
        (window.chk_ruby_anti_collision, "防重叠", "防重疊", "Anti-collision"),
        (window.chk_ruby_follow_stroke, "跟随主歌词描边", "跟隨主歌詞描邊", "Follow main stroke"),
        (window.chk_ruby_sung_stroke, "启用", "啟用", "Enable"),
        (window.chk_ruby_follow_colors, "跟随主歌词配色", "跟隨主歌詞配色", "Follow main colors"),
        (window.chk_ruby_animate, "逐字卡拉同步", "逐字卡拉同步", "Karaoke sync")):
        checkbox.setText(text(window, zh, tw, en))
    for index, names in enumerate((("汉语拼音", "漢語拼音", "Hanyu Pinyin"), ("台湾注音", "台灣注音", "Taiwan Bopomofo"), ("粤语拼音", "粵語拼音", "Cantonese Jyutping"))):
        window.combo_phonetic_scheme.setItemText(index, text(window, *names))
    window.combo_pinyin_tones.setItemText(0, text(window, "带声调", "帶聲調", "Tone marks"))
    window.combo_pinyin_tones.setItemText(1, text(window, "无声调", "無聲調", "No tones"))
    window.combo_bopomofo_layout.setItemText(0, text(window, "字上方横排", "字上方橫排", "Horizontal above"))
    window.combo_bopomofo_layout.setItemText(1, text(window, "字右侧竖排", "字右側直排", "Vertical right"))
