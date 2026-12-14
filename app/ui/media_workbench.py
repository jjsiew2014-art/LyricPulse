"""Karaoke-specific media/lyrics presentation; production handlers stay on the window."""
from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QFont, QPainter, QPen, QTextCursor, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMenu, QPlainTextEdit, QProgressBar, QPushButton,
    QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)
from app.ui.theme import StudioColors, MediaFilenameField, make_transport_icon, mono_font_family
from ai_worker.media_io import is_video_file

_TEXT = {
    'import': ('+ 导入', '+ 匯入', '+ Import'),
    'video': ('导入视频 / MV', '匯入影片 / MV', 'Import video / MV'),
    'audio': ('导入音频', '匯入音訊', 'Import audio'),
    'stems': ('导入伴奏 / 干声', '匯入伴奏 / 乾聲', 'Import instrumental / vocal'),
    'lyrics_import': ('导入歌词 (TXT/LRC/SRT)', '匯入歌詞 (TXT/LRC/SRT)', 'Import lyrics (TXT/LRC/SRT)'),
    'empty': ('待导入素材', '待匯入素材', 'Awaiting media'),
    'ready': ('媒体已就绪', '媒體已就緒', 'Media ready'),
    'drop': ('拖入 MV 视频或音频，或点击导入', '拖入 MV 影片或音訊，或點擊匯入', 'Drop MV video or audio, or click to import'),
    'primary': ('主媒体', '主媒體', 'Primary media'),
    'preview': ('播放 / 预览', '播放 / 預覽', 'Play / Preview'),
    'swap': ('更换主媒体', '更換主媒體', 'Replace primary media'),
    'vocal': ('人声轨', '人聲軌', 'Vocal'),
    'inst': ('伴奏轨', '伴奏軌', 'Inst.'),
    'pending': ('待分离', '待分離', 'Not separated'),
    'unset': ('未指定', '未指定', 'Not assigned'),
    'separated': ('已分离', '已分離', 'Separated'),
    'stem_ready': ('已就绪', '已就緒', 'Ready'),
    'separate': ('✨ 一键分离', '✨ 一鍵分離', '✨ Separate'),
    'vocal_import': ('手动导入干声', '手動匯入乾聲', 'Import dry vocal'),
    'inst_import': ('导入纯伴奏', '匯入純伴奏', 'Import instrumental'),
    'audition': ('试听', '試聽', 'Audition'),
    'replace': ('替换', '替換', 'Replace'),
    'clear': ('清除', '清除', 'Clear'),
    'metadata': ('曲目信息与语种', '曲目資訊與語種', 'Song info & language'),
    'title': ('曲目标题', '曲目標題', 'Title'),
    'artist': ('演唱者', '演唱者', 'Artist'),
    'language': ('歌词语种', '歌詞語種', 'Language'),
    'untitled': ('未填写', '未填寫', 'Not set'),
    'auto': ('自动识别', '自動識別', 'Auto-detect'),
    'raw': ('原始歌词', '原始歌詞', 'Raw lyrics'),
    'clean': ('一键清洗歌词', '一鍵清洗歌詞', 'Clean lyrics'),
    'clear_raw': ('清空原文', '清空原文', 'Clear raw text'),
    'export_raw': ('导出纯文本', '匯出純文字', 'Export plain text'),
    'track_more': ('字幕轨管理', '字幕軌管理', 'Subtitle track actions'),
    'new_track': ('新建字幕轨', '新增字幕軌', 'New subtitle track'),
    'link': ('联动同步字幕轨', '連動同步字幕軌', 'Link subtitle track sync'),
    'more': ('更多', '更多', 'More'),
    'placeholder': ('在此粘贴官方歌词，或拖入 TXT / LRC / SRT 文件（载入后将自动按字/词切分）。', '在此貼上官方歌詞，或拖入 TXT / LRC / SRT 檔案（載入後將自動按字/詞切分）。', 'Paste official lyrics, or drop TXT / LRC / SRT files here (automatically split into characters/words on load).'),
    'lines': ('行', '行', 'lines'),
    'chars': ('字', '字', 'chars'),
    'synced': ('已同步', '已同步', 'Synced'),
    'unsynced': ('未载入', '未載入', 'Not loaded'),
    'align': ('载入并全曲对齐', '載入並全曲對齊', 'Load & align song'),
    'load': ('仅载入编辑', '僅載入編輯', 'Load to edit'),
    'asr': ('AI 语音转写生成歌词', 'AI 語音轉寫產生歌詞', 'AI transcribe lyrics'),
    'no_media': ('请先导入音视频素材', '請先匯入影音素材', 'Import audio or video first'),
    'help': ('导入主媒体 → 准备干声/伴奏 → 粘贴原始歌词 → 载入对齐。歌词文件也可直接拖入文本框。', '匯入主媒體 → 準備乾聲/伴奏 → 貼上原始歌詞 → 載入對齊。歌詞檔案也可直接拖入文字框。', 'Import media → prepare stems → paste raw lyrics → load and align. You can drop lyrics files directly into the editor.'),
    'cancel': ('取消任务', '取消任務', 'Cancel task'),
    'separation_error': ('分离失败', '分離失敗', 'Separation failed'),
}


def clean_raw_lyrics(text: str) -> str:
    """Remove accidental LRC time tags/blank lines without changing vocal tags or slashes."""
    text = re.sub(r'\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]', '', text)
    return '\n'.join(line.strip() for line in text.splitlines() if line.strip())


def replace_line_part(text: str, position: int, tag: str) -> tuple[str, int]:
    position = max(0, min(len(text), position))
    start = text.rfind('\n', 0, position) + 1
    end = text.find('\n', position)
    if end < 0:
        end = len(text)
    line = text[start:end]
    match = re.match(r'^\s*(?:\[(?:男|女|合)\]\s*)*', line)
    removed = match.end()
    replacement = tag + line[removed:]
    cursor = start + len(tag) + max(0, position - start - removed)
    return text[:start] + replacement + text[end:], min(start + len(replacement), cursor)


class ElidingLabel(QLabel):
    """Keep the source label intact while showing a genuine ellipsis in narrow docks."""
    def __init__(self, text='', parent=None):
        super().__init__(parent)
        self._full_text = str(text)
        self.setText(text)

    def setText(self, text):
        self._full_text = str(text)
        self.setToolTip(self._full_text)
        self._elide()

    def _elide(self):
        super().setText(self.fontMetrics().elidedText(self._full_text, Qt.TextElideMode.ElideRight, max(1, self.width())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide()


class LyricsDropEdit(QPlainTextEdit):
    filesDropped = Signal(list)

    def _paths(self, event):
        return [u.toLocalFile() for u in event.mimeData().urls()
                if u.isLocalFile() and Path(u.toLocalFile()).suffix.lower() in ('.txt', '.lrc', '.srt')]

    def dragEnterEvent(self, event):
        if self._paths(event):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if self._paths(event):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        paths = self._paths(event)
        if paths:
            self.filesDropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)


class MediaDropButton(QPushButton):
    filesDropped = Signal(list)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self._drop_hover = False

    def paintEvent(self, event):
        super().paintEvent(event)
        # Qt's stylesheet dashed rounded borders can lose whole sides on wide buttons.
        # Paint one closed outline inside the widget so all edges survive clipping/DPI scaling.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        active = self.isEnabled() and (self.underMouse() or self.hasFocus() or self._drop_hover)
        pen = QPen(QColor(StudioColors.ACCENT_PRIMARY if active else '#3A3A40'))
        pen.setWidthF(1.0)
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setDashPattern([5.0, 3.0])
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        outline = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        painter.drawRoundedRect(outline, 6.0, 6.0)
        painter.end()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def dragLeaveEvent(self, event):
        self._drop_hover = False
        self.update()
        super().dragLeaveEvent(event)

    def _paths(self, event):
        return [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile() and
                (is_video_file(u.toLocalFile()) or Path(u.toLocalFile()).suffix.lower() in
                 ('.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg', '.opus', '.wma', '.aiff'))]

    def dragEnterEvent(self, event):
        self._drop_hover = bool(self._paths(event))
        self.update()
        if self._drop_hover:
            event.acceptProposedAction()
        else:
            event.ignore()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event):
        self._drop_hover = False
        self.update()
        paths = self._paths(event)
        if paths:
            self.filesDropped.emit(paths)
            event.acceptProposedAction()
        else:
            event.ignore()


class _SeparationPipeline:
    """Adapter for the existing cancellable AI worker; never modifies lyrics/project state."""
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def process_song(self, audio_path, cache_dir, progress_cb, cancel_cb, log_cb, **_):
        separator = self.pipeline.separator
        try:
            result = separator.separate(audio_path, cache_dir,
                                        progress_cb=lambda done, total: progress_cb(int(100 * done / max(1, total)), 'vocal_separation'),
                                        cancel_cb=cancel_cb, log_cb=log_cb)
            return {'vocal_stem_path': result.vocal_stem_path,
                    'instrumental_audio_path': result.instrumental_stem_path}
        finally:
            separator.unload_model()


class MediaWorkbenchMixin:
    def _mw_text(self, key):
        lang = getattr(self, 'ui_lang', 'zh')
        return _TEXT[key][2 if lang == 'en' else 1 if lang == 'zh-TW' else 0]

    def _mw_icon(self, kind, callback, size=26):
        btn = QPushButton()
        btn.setObjectName('MediaIconBtn')
        btn.setFixedSize(size, size)
        btn.setIcon(make_transport_icon(kind))
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(callback)
        return btn

    def _build_media_workbench(self):
        outer = QWidget()
        outer.setObjectName('MediaWorkbench')
        outer.setMinimumWidth(0)
        root = QVBoxLayout(outer)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self._media_content = outer
        self._media_main_layout = None  # Keep the production pipeline vertical even when maximized.
        self._mw_ai_enabled = True
        self._mw_loaded_raw = {}
        # Keep only nonvisual compatibility attributes for menu/shortcut callers.
        for attr in ('lbl_workflow_guide', 'lbl_lyrics_protected', 'lbl_ai_align_hint'):
            label = QLabel(self)
            label.hide()
            setattr(self, attr, label)
        for attr, handler in (('btn_choose_media', self._browse_audio),
                              ('btn_import_video_side', self._browse_video_source),
                              ('btn_import_txt', self._import_lyrics_txt),
                              ('btn_import_srt', self._import_lyrics_srt),
                              ('btn_ai_settings', self._open_settings_dialog)):
            button = QPushButton(self)
            button.clicked.connect(handler)
            button.hide()
            setattr(self, attr, button)
        self.lbl_audio_path = MediaFilenameField(self)
        self.lbl_audio_path.hide()
        self.lbl_media_file = QLabel(self)
        self.lbl_media_file.hide()

        self._media_header_bar = QFrame()
        self._media_header_bar.setObjectName('MediaToolbar')
        self._media_header_bar.setFixedHeight(34)
        bar = QHBoxLayout(self._media_header_bar)
        bar.setContentsMargins(10, 0, 10, 0)
        bar.setSpacing(6)
        self.lbl_media_status = QLabel()
        self.lbl_media_status.setMinimumWidth(0)
        bar.addWidget(self.lbl_media_status, 1)
        self.btn_left_import = QToolButton()
        self.btn_left_import.setObjectName('CompactHeaderBtn')
        self.btn_left_import.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        imports = QMenu(self)
        self._act_left_imp_video = imports.addAction('')
        self._act_left_imp_video.triggered.connect(self._browse_video_source)
        self._act_left_imp_audio = imports.addAction('')
        self._act_left_imp_audio.triggered.connect(self._browse_audio)
        self._mw_stem_menu = imports.addMenu('')
        self._mw_import_vocal = self._mw_stem_menu.addAction('')
        self._mw_import_vocal.triggered.connect(self._mw_browse_vocal)
        self._mw_import_inst = self._mw_stem_menu.addAction('')
        self._mw_import_inst.triggered.connect(self._browse_inst_audio)
        self._act_left_imp_txt = imports.addAction('')
        self._act_left_imp_txt.triggered.connect(self._import_lyrics_txt)
        self._act_left_imp_srt = QAction(self)
        self._act_left_imp_srt.triggered.connect(self._import_lyrics_srt)
        self.btn_left_import.setMenu(imports)
        self.btn_left_help = QPushButton('?')
        self.btn_left_help.setObjectName('HelpIconBtn')
        self.btn_left_help.setFixedSize(18, 18)
        bar.addWidget(self.btn_left_import)
        bar.addWidget(self.btn_left_help)
        root.addWidget(self._media_header_bar)

        self.media_asset_zone = QFrame()
        zone = QVBoxLayout(self.media_asset_zone)
        zone.setContentsMargins(12, 8, 12, 8)
        zone.setSpacing(6)
        self.primary_dropzone = MediaDropButton()
        self.primary_dropzone.setObjectName('MediaDropzone')
        self.primary_dropzone.setMinimumHeight(82)
        drop_layout = QVBoxLayout(self.primary_dropzone)
        drop_layout.setContentsMargins(12, 12, 12, 12)
        drop_layout.setSpacing(3)
        self.primary_drop_icon = QLabel()
        self.primary_drop_icon.setPixmap(make_transport_icon('film').pixmap(18, 18))
        self.primary_drop_title = QLabel()
        self.primary_drop_title.setWordWrap(True)
        self.primary_drop_formats = QLabel('MP4 · MOV · WAV · MP3')
        for label in (self.primary_drop_icon, self.primary_drop_title, self.primary_drop_formats):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            drop_layout.addWidget(label)
        self.primary_dropzone.clicked.connect(self._browse_audio)
        self.primary_dropzone.filesDropped.connect(lambda paths: self.import_media_file(paths[0], background=True))
        zone.addWidget(self.primary_dropzone)
        self.primary_asset_card = QFrame()
        self.primary_asset_card.setObjectName('MediaAssetCard')
        card = QHBoxLayout(self.primary_asset_card)
        card.setContentsMargins(10, 8, 10, 8)
        card.setSpacing(10)
        self.media_thumbnail = QLabel('≋')
        self.media_thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.media_thumbnail.setFixedSize(48, 32)
        card.addWidget(self.media_thumbnail)
        info = QVBoxLayout()
        info.setSpacing(2)
        self.media_filename = ElidingLabel()
        self.media_filename.setMinimumWidth(0)
        self.media_filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.media_specs = QLabel()
        self.media_specs.setObjectName('MediaNumeric')
        self.media_specs.setMinimumWidth(0)
        self.media_specs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        info.addWidget(self.media_filename)
        info.addWidget(self.media_specs)
        card.addLayout(info, 1)
        self.btn_media_preview = self._mw_icon('play', self._mw_preview_primary, 24)
        self.btn_media_swap = self._mw_icon('folder', self._browse_audio, 24)
        card.addWidget(self.btn_media_preview)
        card.addWidget(self.btn_media_swap)
        zone.addWidget(self.primary_asset_card)
        self.stem_slots = QFrame()
        self.stem_slots.setObjectName('StemSlots')
        stems = QVBoxLayout(self.stem_slots)
        stems.setContentsMargins(8, 0, 0, 0)
        stems.setSpacing(4)
        self._mw_stem_controls = {}
        for kind in ('vocal', 'inst'):
            row = QHBoxLayout()
            row.setSpacing(4)
            label = QLabel()
            label.setFixedWidth(48)
            status = QLabel()
            status.setMinimumWidth(0)
            status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            setattr(self, 'lbl_vocal_stem' if kind == 'vocal' else 'lbl_inst_stem', label)
            setattr(self, 'lbl_vocal_stem_val' if kind == 'vocal' else 'lbl_inst_stem_val', status)
            row.addWidget(label)
            row.addWidget(status, 1)
            if kind == 'vocal':
                self.btn_separate_stems = QPushButton()
                self.btn_separate_stems.setObjectName('MediaSeparateBtn')
                self.btn_separate_stems.setFixedHeight(24)
                self.btn_separate_stems.clicked.connect(self._mw_separate)
                row.addWidget(self.btn_separate_stems)
            browse = self._mw_browse_vocal if kind == 'vocal' else self._browse_inst_audio
            imp = self._mw_icon('folder', browse, 24)
            play = self._mw_icon('play', lambda _=False, k=kind: self._mw_audition(k), 24)
            swap = self._mw_icon('folder', browse, 24)
            clear = self._mw_icon('close_x', lambda _=False, k=kind: self._mw_clear_stem(k), 24)
            for b in (imp, play, swap, clear):
                row.addWidget(b)
            self._mw_stem_controls[kind] = (imp, play, swap, clear)
            stems.addLayout(row)
        zone.addWidget(self.stem_slots)
        root.addWidget(self.media_asset_zone)

        # Separate title and summary widgets prevent overlap on narrow panels.
        self.meta_box = QGroupBox()
        self.meta_box.setObjectName('MediaMetadata')
        meta = QVBoxLayout(self.meta_box)
        meta.setContentsMargins(12, 0, 12, 6)
        meta.setSpacing(0)
        self.metadata_toggle = QPushButton()
        self.metadata_toggle.setObjectName('MediaMetadataHeader')
        self.metadata_toggle.setCheckable(True)
        self.metadata_toggle.setFixedHeight(30)
        header = QHBoxLayout(self.metadata_toggle)
        header.setContentsMargins(8, 0, 8, 0)
        self.metadata_label = QLabel()
        self.metadata_summary = ElidingLabel()
        for label in (self.metadata_label, self.metadata_summary):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.metadata_summary.setMinimumWidth(0)
        self.metadata_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.metadata_summary.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.metadata_label)
        header.addWidget(self.metadata_summary, 1)
        meta.addWidget(self.metadata_toggle)
        self.metadata_body = QFrame()
        grid = QGridLayout(self.metadata_body)
        grid.setContentsMargins(8, 8, 8, 6)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        grid.setColumnMinimumWidth(0, 80)
        grid.setColumnStretch(1, 1)
        self.ed_title = QLineEdit()
        self.ed_artist = QLineEdit()
        self.lang_combo = QComboBox()
        for lang in (None, 'zh', 'yue', 'ms', 'en'):
            self.lang_combo.addItem('', lang)
        for i, (label_attr, field) in enumerate((('lbl_song_title', self.ed_title),
                                                ('lbl_artist', self.ed_artist),
                                                ('lbl_lang_hint', self.lang_combo))):
            label = QLabel()
            label.setFixedWidth(80)
            setattr(self, label_attr, label)
            field.setMinimumWidth(0)
            field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            grid.addWidget(label, i, 0)
            grid.addWidget(field, i, 1)
        self.ed_title.editingFinished.connect(self._on_project_meta_edited)
        self.ed_artist.editingFinished.connect(self._on_project_meta_edited)
        self.ed_title.textChanged.connect(self._mw_update_metadata)
        self.ed_artist.textChanged.connect(self._mw_update_metadata)
        self.lang_combo.currentIndexChanged.connect(self._mw_update_metadata)
        self.metadata_toggle.toggled.connect(self._mw_toggle_metadata)
        self.metadata_body.hide()
        meta.addWidget(self.metadata_body)
        root.addWidget(self.meta_box)

        self.lyr_box = QGroupBox()
        self.lyr_box.setObjectName('RawLyricsWorkbench')
        self.lyr_box.setMinimumHeight(160)
        self.lyr_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        ll = QVBoxLayout(self.lyr_box)
        ll.setContentsMargins(12, 4, 12, 8)
        ll.setSpacing(0)
        self.raw_lyrics_title = QLabel()
        ll.addWidget(self.raw_lyrics_title)
        self.raw_track_toolbar = QFrame()
        self.raw_track_toolbar.setFixedHeight(32)
        track = QHBoxLayout(self.raw_track_toolbar)
        track.setContentsMargins(0, 0, 0, 0)
        track.setSpacing(3)
        self.sub_track_combo = QComboBox()
        self.sub_track_combo.setObjectName('RawTrackSelector')
        self.sub_track_combo.setMinimumWidth(0)
        self.sub_track_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.sub_track_combo.currentIndexChanged.connect(self._on_sub_track_combo_changed)
        self.btn_new_sub_track = self._mw_icon('plus', self._open_create_subtitle_track_dialog)
        self.btn_raw_import = self._mw_icon('folder', self._import_lyrics_txt)
        self.btn_clean_lyrics = self._mw_icon('sparkles', self._mw_clean_lyrics)
        self.btn_sub_link_sync = self._mw_icon('link_sync', lambda: None)
        self.btn_sub_link_sync.setCheckable(True)
        self.btn_sub_link_sync.toggled.connect(self._on_sub_link_sync_toggled)
        self.btn_sub_track_more = self._mw_icon('more_dots', lambda: None)
        raw_menu = QMenu(self)
        self._mw_clear_raw_action = raw_menu.addAction('')
        self._mw_clear_raw_action.triggered.connect(lambda: self.txt_lyrics.clear())
        self._mw_export_raw_action = raw_menu.addAction('')
        self._mw_export_raw_action.triggered.connect(self._mw_export_raw)
        raw_menu.addSeparator()
        self._mw_track_more_action = raw_menu.addAction('')
        self._mw_track_more_action.triggered.connect(self._open_sub_track_actions_menu)
        self.btn_sub_track_more.setMenu(raw_menu)
        track.addWidget(self.sub_track_combo, 1)
        for b in (self.btn_new_sub_track, self.btn_raw_import, self.btn_clean_lyrics,
                  self.btn_sub_link_sync, self.btn_sub_track_more):
            track.addWidget(b)
        ll.addWidget(self.raw_track_toolbar)
        self.raw_microbar = QFrame()
        self.raw_microbar.setObjectName('RawLyricsMicrobar')
        self.raw_microbar.setFixedHeight(28)
        micro = QHBoxLayout(self.raw_microbar)
        micro.setContentsMargins(4, 0, 6, 0)
        micro.setSpacing(0)
        self._vocal_part_buttons = []
        for role_key, zh_tag, en_tag in (('male', '[男]', '[M]'), ('female', '[女]', '[F]'), ('chorus', '[合]', '[C]')):
            b = QPushButton(zh_tag)
            b.setObjectName('VocalPartChip')
            b.setFixedSize(30, 24)
            b.setToolTip(zh_tag)
            b.clicked.connect(lambda _=False, rk=role_key: self._mw_insert_part(
                {'male': '[M]', 'female': '[F]', 'chorus': '[C]'}[rk]
                if self.ui_lang == 'en' else {'male': '[男]', 'female': '[女]', 'chorus': '[合]'}[rk]
            ))
            self._vocal_part_buttons.append((b, zh_tag, en_tag))
            micro.addWidget(b)
        self.raw_lyrics_stats = QLabel()
        self.raw_lyrics_stats.setObjectName('MediaNumeric')
        self.raw_lyrics_stats.setMinimumWidth(0)
        self.raw_lyrics_stats.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.raw_lyrics_stats.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        micro.addWidget(self.raw_lyrics_stats, 1)
        ll.addWidget(self.raw_microbar)
        self.txt_lyrics = LyricsDropEdit()
        self.txt_lyrics.setObjectName('RawLyricsText')
        self.txt_lyrics.setMinimumSize(0, 60)
        self.txt_lyrics.filesDropped.connect(lambda paths: self.import_subtitle_files(paths, show_dialog=False))
        self.txt_lyrics.textChanged.connect(self._sync_preview_onboarding)
        self.txt_lyrics.textChanged.connect(self._mw_update_state)
        ll.addWidget(self.txt_lyrics, 1)
        root.addWidget(self.lyr_box, 1)

        self.media_action_footer = QFrame()
        self.media_action_footer.setObjectName('MediaActionFooter')
        footer = QVBoxLayout(self.media_action_footer)
        footer.setContentsMargins(12, 10, 12, 10)
        footer.setSpacing(5)
        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.btn_ai_align = QPushButton()
        self.btn_ai_align.setObjectName('PrimaryBtn')
        self.btn_ai_align.setMinimumWidth(0)
        self.btn_ai_align.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_ai_align.clicked.connect(self._mw_primary_action)
        self.btn_load_lyrics_to_sheet = QPushButton()
        self.btn_load_lyrics_to_sheet.setMinimumWidth(0)
        self.btn_load_lyrics_to_sheet.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_load_lyrics_to_sheet.clicked.connect(self._mw_load_only)
        self.btn_ai_asr = QPushButton(self)
        self.btn_ai_asr.hide()
        self.btn_ai_asr.clicked.connect(lambda: self._run_ai_asr(confirm_protect=True, wait=False))
        self.btn_ai_more = self._mw_icon('more_dots', lambda: None, 28)
        more = QMenu(self)
        self._mw_asr_action = more.addAction('')
        self._mw_asr_action.triggered.connect(lambda: self._run_ai_asr(confirm_protect=True, wait=False))
        more.addSeparator()
        more.addAction(self.act_models)
        more.addAction(self.act_settings)
        self.btn_ai_more.setMenu(more)
        actions.addWidget(self.btn_ai_align, 2)
        actions.addWidget(self.btn_load_lyrics_to_sheet, 1)
        actions.addWidget(self.btn_ai_more)
        footer.addLayout(actions)
        self.ai_progress_widget = QFrame()
        prg = QVBoxLayout(self.ai_progress_widget)
        prg.setContentsMargins(0, 2, 0, 0)
        top = QHBoxLayout()
        self.lbl_ai_progress = QLabel()
        self.lbl_ai_progress.setMinimumWidth(0)
        self.lbl_ai_progress.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_ai_cancel = QPushButton()
        self.btn_ai_cancel.clicked.connect(self._cancel_ai_task)
        top.addWidget(self.lbl_ai_progress, 1)
        top.addWidget(self.btn_ai_cancel)
        self.ai_progress_bar = QProgressBar()
        self.ai_progress_bar.setTextVisible(False)
        prg.addLayout(top)
        prg.addWidget(self.ai_progress_bar)
        self.ai_progress_widget.hide()
        footer.addWidget(self.ai_progress_widget)
        root.addWidget(self.media_action_footer)
        self._mw_apply_theme()
        sink = self.preview_widget.video_sink
        if sink is not None:
            sink.videoFrameChanged.connect(self._mw_update_thumbnail)
        return outer

    def _mw_update_thumbnail(self, frame):
        path = self._resolve_active_media_path()
        if is_video_file(path) and frame.isValid():
            image = frame.toImage()
            if not image.isNull():
                self.media_thumbnail.setPixmap(QPixmap.fromImage(image).scaled(48, 32, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation))

    def _mw_apply_theme(self):
        if not hasattr(self, 'primary_dropzone'):
            return
        accent = StudioColors.ACCENT_PRIMARY
        self._media_content.setStyleSheet(f'''
            QWidget#MediaWorkbench {{ background: #18181B; }}
            QFrame#MediaToolbar {{ border-bottom: 1px solid #232327; }}
            QFrame#MediaAssetCard {{ background: #232327; border-radius: 6px; }}
            QPushButton#MediaDropzone {{ background: #141417; border: 1px solid transparent;
                border-radius: 6px; padding: 16px 12px; color: #E5E5EA; font-size: 12px; }}
            QFrame#StemSlots {{ border-left: 2px solid #2E2E34; }}
            QGroupBox#MediaMetadata, QGroupBox#RawLyricsWorkbench {{ border: none; margin: 0; padding: 0; }}
            QPushButton#MediaMetadataHeader {{ background: #232327; border: none; padding: 0; text-align: left; }}
            QPushButton#MediaIconBtn {{ background: transparent; border: none; padding: 0; }}
            QPushButton#MediaIconBtn::menu-indicator {{ image: none; width: 0; }}
            QPushButton#MediaIconBtn:hover, QPushButton#VocalPartChip:hover {{ background: #2E2E34; }}
            QPushButton#MediaIconBtn:checked {{ background: {StudioColors.ACCENT_PRIMARY_BG}; }}
            QPushButton#MediaSeparateBtn {{ background: #232327; padding: 0 6px; font-size: 11px; }}
            QFrame#RawLyricsMicrobar {{ background: #232327; border-top-left-radius: 6px; border-top-right-radius: 6px; }}
            QPushButton#VocalPartChip {{ border: none; background: transparent; padding: 0; font-size: 11px; }}
            QPlainTextEdit#RawLyricsText {{ background: #141417; border: 1px solid #232327;
                border-top: none; border-bottom-left-radius: 6px; border-bottom-right-radius: 6px;
                padding: 10px 12px; font-size: 13px; }}
            QFrame#MediaActionFooter {{ background: #18181B; border-top: 1px solid #2E2E34; }}
            QPushButton#PrimaryBtn:disabled {{ background: #232327; color: #5A5A60; border: none; }}
            QLabel#MediaNumeric {{ color: #8E8E93; font-size: 11px; font-family: {mono_font_family()}; }}
            QComboBox#RawTrackSelector {{ font-family: {mono_font_family()}; font-size: 11px; }}
        ''')
        families = [family.strip().strip('"') for family in mono_font_family().split(',') if family.strip() != 'monospace']
        numeric_font = QFont()
        numeric_font.setFamilies(families)
        numeric_font.setPixelSize(11)
        numeric_font.setStyleHint(QFont.StyleHint.Monospace)
        for label in (self.media_specs, self.raw_lyrics_stats):
            label.setFont(numeric_font)  # Qt equivalent of tabular-nums (QSS has no font-variant-numeric).
        self.sub_track_combo.setFont(numeric_font)
        self.metadata_summary.setStyleSheet('color: #8E8E93; font-size: 11px; background: transparent;')
        self.metadata_label.setStyleSheet('background: transparent; font-size: 11px;')
        self.primary_drop_title.setStyleSheet('color: #E5E5EA; font-size: 12px; background: transparent;')
        self.primary_drop_formats.setStyleSheet('color: #5A5A60; font-size: 11px; background: transparent;')
        self.primary_drop_icon.setStyleSheet('background: transparent;')
        self.media_thumbnail.setStyleSheet('background: #141417; border-radius: 4px; color: #8E8E93;')
        self.media_filename.setStyleSheet('color: #E5E5EA; font-size: 12px;')

    def _mw_retranslate(self):
        if not hasattr(self, 'primary_dropzone'):
            return
        t = self._mw_text
        self.meta_box.setTitle('')
        self.lyr_box.setTitle('')
        self.btn_left_import.setText(t('import'))
        self.btn_left_help.setToolTip(t('help'))
        self._act_left_imp_video.setText(t('video'))
        self._act_left_imp_audio.setText(t('audio'))
        self._mw_stem_menu.setTitle(t('stems'))
        self._mw_import_vocal.setText(t('vocal_import'))
        self._mw_import_inst.setText(t('inst_import'))
        self._act_left_imp_txt.setText(t('lyrics_import'))
        self.primary_dropzone.setText('')
        self.primary_drop_title.setText(t('drop'))
        self.primary_dropzone.setToolTip(t('drop'))
        self.btn_media_preview.setToolTip(t('preview'))
        self.btn_media_swap.setToolTip(t('swap'))
        for kind in ('vocal', 'inst'):
            label = self.lbl_vocal_stem if kind == 'vocal' else self.lbl_inst_stem
            label.setText(t(kind))
            label.setStyleSheet('color: #8E8E93; font-size: 11px;')
            imp, play, swap, clear = self._mw_stem_controls[kind]
            imp.setToolTip(t(kind + '_import'))
            play.setToolTip(t('audition') + ' ' + t(kind))
            swap.setToolTip(t('replace') + ' ' + t(kind))
            clear.setToolTip(t('clear') + ' ' + t(kind))
        self.btn_separate_stems.setText(t('separate'))
        self.lbl_song_title.setText(t('title'))
        self.lbl_artist.setText(t('artist'))
        self.lbl_lang_hint.setText(t('language'))
        self.raw_lyrics_title.setText(t('raw'))
        self.btn_raw_import.setToolTip(t('lyrics_import'))
        self.btn_clean_lyrics.setToolTip(t('clean'))
        self.btn_new_sub_track.setToolTip(t('new_track'))
        self.btn_sub_link_sync.setToolTip(t('link'))
        self.btn_sub_track_more.setToolTip(t('more'))
        self._mw_clear_raw_action.setText(t('clear_raw'))
        self._mw_export_raw_action.setText(t('export_raw'))
        self._mw_track_more_action.setText(t('track_more'))
        self.txt_lyrics.setPlaceholderText(t('placeholder'))
        self.btn_ai_more.setText('')
        self.btn_ai_more.setToolTip(t('more'))
        self._mw_asr_action.setText(t('asr'))
        self.btn_ai_cancel.setText(t('cancel'))
        for b, zh_tag, en_tag in getattr(self, '_vocal_part_buttons', ()):
            label_tag = en_tag if self.ui_lang == 'en' else zh_tag
            b.setText(label_tag)
            b.setToolTip(label_tag)
        for button in self._media_content.findChildren(QPushButton):
            if button.toolTip():
                button.setAccessibleName(button.toolTip())
        self._mw_update_metadata()
        self._mw_update_state()

    def _mw_toggle_metadata(self, expanded):
        self.metadata_body.setVisible(expanded)
        self.metadata_summary.setVisible(not expanded)
        self._mw_update_metadata()

    def _mw_update_metadata(self, *_):
        self.metadata_label.setText(('▾ ' if self.metadata_toggle.isChecked() else '▸ ') + self._mw_text('metadata'))
        title = self.ed_title.text().strip() or self._mw_text('untitled')
        lang = self.lang_combo.currentData()
        summary = title + ' · ' + ({'zh': '中', 'yue': '粤', 'en': '英', 'ms': '马'}.get(lang, self._mw_text('auto')) if self.ui_lang != 'en' else {'zh': 'Chinese', 'yue': 'Cantonese', 'en': 'English', 'ms': 'Malay'}.get(lang, 'Auto-detect'))
        self.metadata_summary.setText(summary)
        self.metadata_summary.setToolTip(summary)

    def _mw_track_key(self):
        return (id(self.project), str((self.project or {}).get('active_subtitle_track_id') or self.sub_track_combo.currentData() or 'S1'))

    def _mw_update_state(self):
        if not hasattr(self, 'raw_lyrics_stats'):
            return
        raw = self.txt_lyrics.toPlainText()
        lines = [line for line in raw.splitlines() if line.strip()]
        chars = len(re.sub(r'\s+', '', re.sub(r'\[(男|女|合)\]', '', raw)))
        key = self._mw_track_key()
        # The snapshot is set only after successful loading, not merely after raw-text persistence.
        loaded = self._mw_loaded_raw.get(key)
        if loaded is None and self.project:
            from app.subtitle_tracks import lines_to_raw_lyrics
            project_raw = lines_to_raw_lyrics(self.project.get('lines') or [])
            synced = bool(lines and clean_raw_lyrics(project_raw) == clean_raw_lyrics(raw))
        else:
            synced = bool(lines and loaded == raw)
        t = self._mw_text
        stats = f"{len(lines)} {t('lines')} · {chars} {t('chars')} · {t('synced') if synced else t('unsynced')}"
        self.raw_lyrics_stats.setText(stats)
        self.raw_lyrics_stats.setToolTip(stats)
        path = self._resolve_active_media_path()
        has_media = bool(path and Path(path).is_file())
        enabled = bool(self._mw_ai_enabled and not self._processing_busy())
        self.btn_ai_align.setText(t('align') if has_media and lines else t('asr') if has_media else t('no_media'))
        self.btn_ai_align.setToolTip(self.btn_ai_align.text())
        self.btn_ai_align.setEnabled(has_media and enabled)
        self.btn_load_lyrics_to_sheet.setText(t('load'))
        self.btn_load_lyrics_to_sheet.setToolTip(t('load'))
        self.btn_load_lyrics_to_sheet.setVisible(has_media and bool(lines))
        self.btn_load_lyrics_to_sheet.setEnabled(enabled)
        self._mw_asr_action.setEnabled(has_media and enabled)
        self._mw_import_vocal.setEnabled(bool(self.project) and enabled)
        self._mw_import_inst.setEnabled(bool(self.project) and enabled)
        self.btn_separate_stems.setEnabled(has_media and enabled)
        self.btn_media_swap.setEnabled(enabled)
        self.primary_dropzone.setEnabled(enabled)
        for controls in self._mw_stem_controls.values():
            for button in controls:
                button.setEnabled(bool(self.project) and enabled)
        self._mw_update_metadata()

    def _mw_update_assets(self):
        if not hasattr(self, 'primary_asset_card'):
            return
        path = self._resolve_active_media_path()
        ready = bool(path and Path(path).is_file())
        t = self._mw_text
        self.lbl_media_status.setText(f"<span style='color: {'#34A853' if ready else '#5A5A60'}'>●</span> {t('ready' if ready else 'empty')}")
        self.lbl_media_status.setStyleSheet('color: #8E8E93; font-size: 11px; background: transparent;')
        self.primary_dropzone.setVisible(not ready)
        self.primary_asset_card.setVisible(ready)
        self.media_filename.setText(Path(path).name if path else '')
        self.media_filename.setToolTip(path)
        info = self._imported_video_info or {}
        specs = []
        if is_video_file(path) and info.get('path') == path:
            if info.get('width') and info.get('height'):
                specs.append(f"{info['width']}×{info['height']}")
            if info.get('fps'):
                specs.append(f"{info['fps']:g}fps")
        project = self.project or {}
        duration = int(project.get('duration_ms') or 0) // 1000
        if duration:
            specs.append(f'{duration // 60:02d}:{duration % 60:02d}')
        if project.get('sample_rate'):
            specs.append(f"{project['sample_rate'] / 1000:g}kHz")
        if not specs and path:
            specs.append(Path(path).suffix.lstrip('.').upper())
        self.media_specs.setText(' · '.join(specs))
        self.media_specs.setToolTip(self.media_specs.text())
        # Use the live video sink frame when available; no extra ffmpeg process on the GUI thread.
        self.media_thumbnail.setText('▣' if is_video_file(path) else '≋')
        sink = self.preview_widget.video_sink
        if is_video_file(path) and sink is not None:
            frame = sink.videoFrame()
            if frame.isValid():
                image = frame.toImage()
                if not image.isNull():
                    self.media_thumbnail.setPixmap(QPixmap.fromImage(image).scaled(48, 32, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation))
        for kind in ('vocal', 'inst'):
            value = project.get('vocal_stem_path' if kind == 'vocal' else 'instrumental_audio_path') or ''
            if kind == 'inst' and not value and hasattr(self, 'ed_inst_audio'):
                value = self.ed_inst_audio.text().strip()
            available = bool(value and Path(value).is_file())
            status = self.lbl_vocal_stem_val if kind == 'vocal' else self.lbl_inst_stem_val
            ext = Path(value).suffix.lstrip('.').upper()
            status.setText(('● ' + t('separated' if kind == 'vocal' else 'stem_ready') + f' ({ext})') if available else t('pending' if kind == 'vocal' else 'unset'))
            status.setToolTip(value)
            status.setStyleSheet(f"color: {'#34A853' if available else '#5A5A60'}; font-size: 11px;")
            imp, play, swap, clear = self._mw_stem_controls[kind]
            imp.setVisible(not available)
            for button in (play, swap, clear):
                button.setVisible(available)
            if kind == 'vocal':
                self.btn_separate_stems.setVisible(ready and not available)
        self._mw_update_state()

    def _mw_clean_lyrics(self):
        edit = self.txt_lyrics
        cursor = edit.textCursor()
        cursor.beginEditBlock()
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(clean_raw_lyrics(edit.toPlainText()))
        cursor.endEditBlock()

    def _mw_insert_part(self, tag):
        edit = self.txt_lyrics
        cursor = edit.textCursor()
        # Operate on the current block so unrelated lines, selections and undo history survive.
        line = cursor.block().text()
        offset = cursor.positionInBlock()
        replacement, new_pos = replace_line_part(line, offset, tag)
        cursor.beginEditBlock()
        cursor.movePosition(QTextCursor.MoveOperation.StartOfBlock)
        start = cursor.position()
        cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
        cursor.insertText(replacement)
        cursor.setPosition(start + new_pos)
        cursor.endEditBlock()
        edit.setTextCursor(cursor)
        edit.setFocus()

    def _mw_load_only(self):
        if self._processing_busy():
            return False
        from ai_worker.media_io import parse_srt_or_lrc_lyrics
        raw = self.txt_lyrics.toPlainText()
        plain, cues = parse_srt_or_lrc_lyrics(raw, suffix='')
        if cues:
            self._imported_line_anchors = [(str(c.get('raw_text') or c['text']), int(c['start_ms']), int(c['end_ms'])) for c in cues]
            self.txt_lyrics.setPlainText(plain)
        if self.load_raw_lyrics_to_project(preserve_existing_times=True):
            self._mw_loaded_raw[self._mw_track_key()] = self.txt_lyrics.toPlainText()
            self._mw_update_state()
            self._switch_workflow('lyrics')
            return True
        return False

    def _mw_primary_action(self):
        if not self.btn_ai_align.isEnabled():
            return
        if not self.txt_lyrics.toPlainText().strip():
            self._run_ai_asr(confirm_protect=True, wait=False)
        elif self._mw_load_only():
            self._run_ai_align(wait=False, force_full_song=True)

    def _mw_export_raw(self):
        path, _ = QFileDialog.getSaveFileName(self, self._mw_text('export_raw'), self._default_dialog_path(), 'Text (*.txt)')
        if path:
            try:
                Path(path).write_text(self.txt_lyrics.toPlainText(), encoding='utf-8')
            except OSError as exc:
                from app.ui.theme import QMessageBox
                QMessageBox.warning(self, self._mw_text('export_raw'), str(exc))

    def _mw_browse_vocal(self):
        if not self.project or self._processing_busy():
            return
        path, _ = QFileDialog.getOpenFileName(self, self._mw_text('vocal_import'), self._default_dialog_path(), 'Audio (*.wav *.mp3 *.flac *.m4a *.aiff)')
        if path:
            self._remember_open_dir(path)
            self.project['vocal_stem_path'] = path
            self._load_audio_into_timeline_and_player(path, source='vocal', set_as_player_source=False, background=True)
            self._persist_project('import_vocal_stem')
            self._update_media_status_banner()

    def _mw_clear_stem(self, kind):
        if not self.project or self._processing_busy():
            return
        self._mw_stop_audition()
        key = 'vocal_stem_path' if kind == 'vocal' else 'instrumental_audio_path'
        value = self.project.get(key)
        self.project[key] = None
        if kind == 'vocal':
            self.timeline_widget.vocal_waveform_buckets = list(self.timeline_widget.mix_waveform_buckets)
            self.timeline_widget.update()
        else:
            self.ed_inst_audio.clear()
            tracks = self.project.get('audio_tracks', [])
            # Retire only the designated stem, never arbitrary user-added tracks or files.
            removed = [t for t in tracks if t.get('role') in ('minus_one', 'ai_instrumental') and t.get('file_path') == value]
            for track in removed:
                self._track_load_seq[track['track_id']] = self._track_load_seq.get(track['track_id'], 0) + 1
            self.project['audio_tracks'] = [t for t in tracks if t not in removed]
            self._sync_audio_tracks_to_timeline_and_mixer()
            self._refresh_audio_track_controls()
        self._persist_project('clear_' + kind + '_stem')
        self._update_media_status_banner()

    def _mw_separate(self):
        if not self.project or self._processing_busy():
            return
        source = self._resolve_active_media_path()
        if not source or not Path(source).is_file():
            return
        project = self.project
        self._mw_stop_audition()
        self._begin_busy_task(self._mw_text('separate'), 0)

        def apply(result):
            if self.project is not project or self._resolve_active_media_path() != source:
                return
            project['vocal_stem_path'] = result['vocal_stem_path']
            self._load_audio_into_timeline_and_player(result['vocal_stem_path'], source='vocal', set_as_player_source=False, background=True)
            inst = result.get('instrumental_audio_path')
            if inst and not project.get('instrumental_audio_path') and not self.ed_inst_audio.text().strip():
                project['instrumental_audio_path'] = inst
                self.ed_inst_audio.setText(inst)
                self._upsert_secondary_stem_track(inst, role='ai_instrumental', enabled=False, background=True)
            self._persist_project('separate_media_stems')
            self._update_media_status_banner()

        def error(exc):
            from app.ui.theme import QMessageBox
            QMessageBox.warning(self, self._mw_text('separation_error'), str(exc))

        self._launch_ai_worker({'audio_path': source, 'cache_dir': str(self._stretch_cache_dir)},
                               on_success=apply, on_error=error, wait=False,
                               pipeline=_SeparationPipeline(self.ai_pipeline))

    def _mw_preview_primary(self):
        self._mw_stop_audition()
        self._toggle_play()

    def _mw_stop_audition(self):
        player = getattr(self, '_mw_audition_player', None)
        if player is not None:
            player.stop()

    def _mw_audition(self, kind):
        if self._processing_busy():
            return
        path = (self.project or {}).get('vocal_stem_path' if kind == 'vocal' else 'instrumental_audio_path')
        if not path or not Path(path).is_file():
            return
        from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
        if not hasattr(self, '_mw_audition_player'):
            self._mw_audition_player = QMediaPlayer(self)
            self._mw_audition_output = QAudioOutput(self)
            self._mw_audition_player.setAudioOutput(self._mw_audition_output)
        player = self._mw_audition_player
        if player.source().toLocalFile() == path and player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            player.stop()
            return
        self._pause_playback()
        player.setSource(QUrl.fromLocalFile(path))
        player.play()
