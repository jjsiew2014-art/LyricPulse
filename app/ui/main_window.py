from __future__ import annotations

import copy
import ctypes
import hashlib
import inspect
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import weakref
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.frame_rates import FRAME_RATE_CHOICES, format_frame_rate, normalize_frame_rate
from app.background_jobs import VideoExportWorker
from ai_worker.process_utils import TaskCancelledError, check_cancel
import numpy as np
import soundfile as sf
from PySide6.QtCore import QEvent, QEventLoop, QMetaObject, QObject, QPoint, QRect, QSize, QThread, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup, QColor, QCursor, QFont, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QCompleter,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFontComboBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer
    HAS_MULTIMEDIA = True
except ImportError:
    HAS_MULTIMEDIA = False
    QAudioOutput = None  # type: ignore
    QMediaDevices = None  # type: ignore
    QMediaPlayer = None  # type: ignore

_QT_AVUTIL_LIBS: list = []
_QT_AVUTIL_PROBED = False


def _configure_qt_ffmpeg_logging(level: int = 8) -> None:
    """Keep QtMultimedia's bundled FFmpeg at AV_LOG_FATAL unless QT_FFMPEG_DEBUG is enabled.

    Qt's FFmpeg media plugin resets av_log_set_level(32) on source initialization, which emits
    non-fatal Open-GOP/MMCO recovery diagnostics (e.g. 'mmco: unref short failure') to stderr.
    """
    global _QT_AVUTIL_PROBED
    if os.environ.get("QT_FFMPEG_DEBUG", "").strip().lower() in {"1", "true", "yes"}:
        return
    try:
        if not _QT_AVUTIL_PROBED:
            _QT_AVUTIL_PROBED = True
            import PySide6  # type: ignore

            pyside_root = Path(PySide6.__file__).resolve().parent
            patterns = (
                ("libavutil.*.dylib",)
                if sys.platform == "darwin"
                else ("avutil-*.dll",)
                if sys.platform.startswith("win")
                else ("libavutil.so*",)
            )
            seen_handles = set()
            for pattern in patterns:
                for path in sorted(pyside_root.rglob(pattern), key=lambda p: len(p.name)):
                    try:
                        lib = ctypes.CDLL(str(path))
                        if getattr(lib, "_handle", None) in seen_handles:
                            continue
                        seen_handles.add(getattr(lib, "_handle", None))
                        lib.av_log_set_level.argtypes = [ctypes.c_int]
                        lib.av_log_set_level.restype = None
                        _QT_AVUTIL_LIBS.append(lib)
                    except Exception:
                        continue
        for lib in _QT_AVUTIL_LIBS:
            lib.av_log_set_level(int(level))
    except Exception:
        pass

from ai_worker.audio_aligner import compute_rms_match_volume, render_aligned_wav
from ai_worker.g2p_polyglot import G2PToken, auto_tokenize_lyrics, tokenize_and_g2p, tokens_to_plain_text
from ai_worker.zh_convert import convert_chinese_script
from ai_worker.media_io import (
    LYRICS_SUBTITLE_DIALOG_FILTER,
    MEDIA_SOURCE_DIALOG_FILTER,
    VIDEO_AND_IMAGE_DIALOG_FILTER,
    VIDEO_ONLY_DIALOG_FILTER,
    ensure_processable_wav,
    is_image_file,
    is_video_file,
    parse_srt_or_lrc_lyrics,
    probe_media_info,
)
from ai_worker.onnx_runtime_host import PipelineCancelledError
from ai_worker.pipeline import KaraokeAIPipeline, parse_lyrics_with_roles
from ai_worker.platform_utils import resolve_binary, sanitize_filename, subprocess_no_window_kwargs
from app.audio_mixer import MultiTrackAudioEngine
from app.controllers.tap_to_sync import TapToSyncController
from app.i18n import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES, normalize_language, tr
from app.preferences import cache_directory
from app.subtitle_tracks import (
    MAX_SUBTITLE_TRACKS,
    apply_line_calibration_to_targets,
    create_subtitle_track,
    derive_ruby_only_lines,
    derive_phonetic_only_lines,
    ensure_subtitle_tracks,
    find_matching_line_index,
    flush_active_track_from_project,
    get_active_subtitle_track,
    lines_to_raw_lyrics,
    propagate_line_calibration,
    remove_subtitle_track,
    switch_active_subtitle_track,
)
from app.ui.progress_dialog import StudioProgressDialog, format_duration_human, set_prevent_system_sleep
from app.ui.subtitle_sync_dialog import CreateSubtitleTrackDialog, PropagateCalibrationDialog
from app.phonetics import default_phonetic_font, normalize_phonetic_style, generate_phonetics
from app.ui import phonetic_inspector
from app.ass_export import compile_ass as compile_phonetic_ass
from app.presets import (
    BUILTIN_STYLE_PRESETS,
    CustomPresetStore,
    INDICATOR_QUICK_PRESETS,
    normalize_style_preset,
)
from app.project_pack import export_kpack, import_kpack
from app.ui.auto_align_dialog import AutoAlignDialog
from app.ui.dialogs import ConsoleLogDialog, KeyboardShortcutsDialog, ProjectSettingsDialog
from app.ui.karaoke_preview_widget import KaraokePreviewWidget, VideoRenderPipeline
from app.ui.model_manager_dialog import ModelManagerDialog
from app.ui.settings_dialog import SettingsDialog
from app.ui.theme import (
    AI_QUEUE_CONF_PCT_ROLE,
    AI_QUEUE_IS_EMPTY_ROLE,
    AI_QUEUE_LINE_IDX_ROLE,
    AI_QUEUE_STATUS_ROLE,
    AI_QUEUE_TIME_ROLE,
    AI_QUEUE_WORD_ROLE,
    APP_NAME,
    AiReviewQueueListWidget,
    CAPTION_INDEX_ROLE,
    CAPTION_ROLE_KEY_ROLE,
    CAPTION_ROLE_LABEL_ROLE,
    CAPTION_SLASH_TEXT_ROLE,
    CAPTION_START_MS_ROLE,
    CAPTION_STATUS_LABEL_ROLE,
    CAPTION_STATUS_ROLE,
    CAPTION_TEXT_ROLE,
    CAPTION_TIME_ROLE,
    CaptionListWidget,
    CollapsibleBox,
    ColorSwatchPill,
    CompactComboBox,
    DEFAULT_THEME_ID,
    InspectorRow,
    MediaFilePill,
    MediaFilenameField,
    ProofreadingLineCard,
    ScrubNumberField,
    ScrubbableDoubleSpinBox,
    ScrubbableSpinBox,
    SearchableFontComboBox,
    SectionHeader,
    SliderNumberInput,
    SlimScrubberSlider,
    StudioColors,
    StudioInputDialog,
    StudioMessageBox as QMessageBox,
    StudioToggleSwitch,
    apply_theme_tokens,
    apply_windows_dark_titlebar,
    bind_scrub_label,
    build_studio_qss,
    default_karaoke_font_name,
    format_ms_to_timecode,
    load_app_logo_icon,
    load_saved_last_export_dir,
    load_saved_last_open_dir,
    load_saved_theme_id,
    make_console_log_icon,
    make_delete_icon,
    make_dot_icon,
    make_panel_toggle_icon,
    make_project_settings_icon,
    make_settings_icon,
    make_tool_icon,
    make_transport_icon,
    mono_font_family,
    register_platform_font_substitutions,
    save_last_export_dir,
    save_last_open_dir,
    save_theme_id,
    ui_font_family,
)
from app.ui.timeline_widget import AudioLevelMeterWidget, LyricsTimelineWidget

try:
    import karaoke_pybridge  # type: ignore
except ImportError:
    karaoke_pybridge = None


_UI_FONT_FAMILY = ui_font_family()
DARK_STUDIO_QSS = build_studio_qss()
_PRESET_DELETABLE_ROLE = Qt.ItemDataRole.UserRole + 11
_EXPORT_CUSTOM_ROLE = Qt.ItemDataRole.UserRole + 12


class _PresetDropdownDeleteDelegate(QStyledItemDelegate):
    """Paints an inline delete icon on user-saved presets inside QComboBox dropdown popups."""

    delete_requested = Signal(str)

    def __init__(self, combo: QComboBox, lang_getter, parent: Optional[QObject] = None) -> None:
        super().__init__(parent or combo)
        self._combo = combo
        self._lang_getter = lang_getter
        self._hovered_row: int = -1
        self._hovered_delete: bool = False
        self._pressed_delete_row: int = -1
        self._icon_normal = make_delete_icon("#9CA3AF", size=14)
        self._icon_hover = make_delete_icon("#F87171", size=14)

    @staticmethod
    def delete_button_rect(item_rect: QRect) -> QRect:
        btn_size = 18
        x = item_rect.right() - btn_size - 5
        y = item_rect.top() + (item_rect.height() - btn_size) // 2
        return QRect(x, y, btn_size, btn_size)

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:  # noqa: N802
        sz = super().sizeHint(option, index)
        h = max(24, sz.height())
        extra_w = 28 if index.data(_PRESET_DELETABLE_ROLE) else 8
        return QSize(sz.width() + extra_w, h)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:  # noqa: N802
        deletable = bool(index.data(_PRESET_DELETABLE_ROLE))
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        text = opt.text
        opt.text = ""
        widget = option.widget
        style = widget.style() if widget is not None else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)

        painter.save()
        text_rect = opt.rect.adjusted(8, 0, -28 if deletable else -8, 0)
        is_selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        text_color = QColor("#FFFFFF") if is_selected else QColor(StudioColors.TEXT_PRIMARY)
        painter.setPen(text_color)
        painter.setFont(opt.font)
        elided = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(10, text_rect.width()))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)

        if deletable:
            btn_rect = self.delete_button_rect(opt.rect)
            is_del_hover = self._hovered_delete and self._hovered_row == index.row()
            if is_del_hover:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(239, 68, 68, 62))
                painter.drawRoundedRect(btn_rect, 4.0, 4.0)
            icon = self._icon_hover if is_del_hover else self._icon_normal
            icon.paint(painter, btn_rect.adjusted(2, 2, -2, -2), Qt.AlignmentFlag.AlignCenter)
        painter.restore()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            combo = self._combo
            if combo is None:
                return False
            view = combo.view()
        except RuntimeError:
            return False
        if view is None or watched is not view.viewport():
            return super().eventFilter(watched, event)
        etype = event.type()
        if etype == QEvent.Type.MouseMove:
            pt = event.position().toPoint()
            idx = view.indexAt(pt)
            row = idx.row() if idx.isValid() else -1
            deletable = bool(idx.isValid() and idx.data(_PRESET_DELETABLE_ROLE))
            in_del = bool(deletable and self.delete_button_rect(view.visualRect(idx)).contains(pt))
            if row != self._hovered_row or in_del != self._hovered_delete:
                self._hovered_row = row
                self._hovered_delete = in_del
                view.viewport().update()
            if in_del:
                lang = self._lang_getter() if callable(self._lang_getter) else "zh"
                QToolTip.showText(view.viewport().mapToGlobal(pt), tr(lang, "tip_del_preset_item"), view.viewport())
            else:
                QToolTip.hideText()
        elif etype == QEvent.Type.Leave:
            if self._hovered_row != -1 or self._hovered_delete:
                self._hovered_row = -1
                self._hovered_delete = False
                view.viewport().update()
            QToolTip.hideText()
        elif etype in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            if event.button() == Qt.MouseButton.LeftButton:
                pt = event.position().toPoint()
                idx = view.indexAt(pt)
                if idx.isValid() and idx.data(_PRESET_DELETABLE_ROLE):
                    if self.delete_button_rect(view.visualRect(idx)).contains(pt):
                        self._pressed_delete_row = idx.row()
                        return True
        elif etype == QEvent.Type.MouseButtonRelease:
            if self._pressed_delete_row >= 0 and event.button() == Qt.MouseButton.LeftButton:
                pressed_row = self._pressed_delete_row
                self._pressed_delete_row = -1
                pt = event.position().toPoint()
                idx = view.indexAt(pt)
                if (
                    idx.isValid()
                    and idx.row() == pressed_row
                    and idx.data(_PRESET_DELETABLE_ROLE)
                    and self.delete_button_rect(view.visualRect(idx)).contains(pt)
                ):
                    pid = str(idx.data(Qt.ItemDataRole.UserRole) or "")
                    if pid:
                        QToolTip.hideText()
                        self.delete_requested.emit(pid)
                return True
        return super().eventFilter(watched, event)


def _compute_media_import_payload(
    path: str,
    stretch_cache_dir: Path,
    *,
    seq: int = 0,
    source: str = "mix",
    set_as_player_source: bool = True,
    probe_video: bool = False,
    probe_video_path: Optional[str] = None,
    need_mel: bool = True,
    need_beats: bool = True,
    preserve_clean: bool = False,
    cancel_cb=None,
    progress_cb=None,
) -> dict:
    """Heavy media decoding, WAV extraction, peaks, beats, and Mel computation off the GUI thread."""
    def _emit_progress(pct: int) -> None:
        if progress_cb is not None:
            try:
                progress_cb(max(0, min(100, int(pct))))
            except Exception:
                pass

    _emit_progress(15)
    video_info: dict = {}
    probe_target = probe_video_path or (path if probe_video else None)
    if probe_target:
        try:
            video_info = probe_media_info(probe_target, cancel_cb=cancel_cb) or {}
        except Exception:
            video_info = {}

    wav_path = str(ensure_processable_wav(path, stretch_cache_dir, cancel_cb=cancel_cb))
    _emit_progress(35)
    check_cancel(cancel_cb)
    data, sr = sf.read(wav_path, always_2d=False, dtype="float32")
    mono = data.mean(axis=1) if getattr(data, "ndim", 1) > 1 else data
    sr_int = int(sr)
    dur_ms = int(round((len(mono) / max(1, sr_int)) * 1000.0))
    mono_list = mono.tolist()
    _emit_progress(55)

    buckets: Optional[List[float]] = None
    mel_bytes: Optional[bytes] = None
    mel_dims: Optional[Tuple[int, int]] = None
    bpm: Optional[float] = None
    beats_ms: List[int] = []

    if karaoke_pybridge is not None and mono_list:
        num_buckets = max(200, min(8000, int((max(1, dur_ms) / 1000.0) * 60)))
        buckets = list(karaoke_pybridge.compute_waveform_peaks(mono_list, num_buckets))
        _emit_progress(72)
        if need_mel:
            hop = max(160, sr_int // 100, len(mono_list) // 4000)
            n_frames, n_mels, flat = karaoke_pybridge.compute_mel_spectrogram(
                mono_list, sr_int, 512, hop, 40
            )
            if n_frames > 0 and n_mels > 0:
                mel_bytes = LyricsTimelineWidget.build_mel_rgba_bytes(n_frames, n_mels, flat)
                if mel_bytes is not None:
                    mel_dims = (n_frames, n_mels)
        _emit_progress(86)
        if need_beats:
            bpm_val, detected = karaoke_pybridge.detect_beats_and_bpm(mono_list, sr_int)
            bpm = float(bpm_val)
            beats_ms = [int(b) for b in detected]
        _emit_progress(95)

    return {
        "seq": seq,
        "original_path": path,
        "wav_path": wav_path,
        "source": source,
        "set_as_player_source": set_as_player_source,
        "probe_video": bool(probe_target),
        "video_media_path": probe_target,
        "video_info": video_info,
        "sample_rate": sr_int,
        "duration_ms": dur_ms,
        "buckets": buckets,
        "mel_bytes": mel_bytes,
        "mel_dims": mel_dims,
        "bpm": bpm,
        "beats_ms": beats_ms,
        "preserve_clean": preserve_clean,
    }


class _MediaImportWorker(QThread):
    """Background worker so importing audio/video keeps the workstation responsive."""

    finished_payload = Signal(dict)
    failed_error = Signal(int, str)
    progress_changed = Signal(int)

    def __init__(
        self,
        path: str,
        stretch_cache_dir: Path,
        *,
        seq: int,
        source: str = "mix",
        set_as_player_source: bool = True,
        probe_video: bool = False,
        probe_video_path: Optional[str] = None,
        need_mel: bool = True,
        need_beats: bool = True,
        preserve_clean: bool = False,
        preload_mixer: Optional[MultiTrackAudioEngine] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._path = path
        self._cache_dir = stretch_cache_dir
        self._seq = seq
        self._source = source
        self._set_as_player = set_as_player_source
        self._probe_video = probe_video
        self._probe_video_path = probe_video_path
        self._need_mel = need_mel
        self._need_beats = need_beats
        self._preserve_clean = preserve_clean
        self._preload_mixer = preload_mixer

    def run(self) -> None:
        try:
            payload = _compute_media_import_payload(
                self._path,
                self._cache_dir,
                seq=self._seq,
                source=self._source,
                set_as_player_source=self._set_as_player,
                probe_video=self._probe_video,
                probe_video_path=self._probe_video_path,
                need_mel=self._need_mel,
                need_beats=self._need_beats,
                preserve_clean=self._preserve_clean,
                cancel_cb=self.isInterruptionRequested,
                progress_cb=lambda p: self.progress_changed.emit(int(p)),
            )
            if not self.isInterruptionRequested() and self._preload_mixer is not None and payload.get("wav_path"):
                try:
                    self._preload_mixer.preload_pcm(str(payload["wav_path"]))
                except Exception:
                    pass
            if not self.isInterruptionRequested():
                self.progress_changed.emit(100)
                self.finished_payload.emit(payload)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed_error.emit(self._seq, str(exc))


class _ElidedLabel(QLabel):
    """Single-line QLabel that middle-elides overflowing text while retaining full text() & tooltip."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(max(18, self.fontMetrics().height() + 2))
        if text:
            self.setToolTip(text)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, max(18, self.fontMetrics().height() + 2))

    def sizeHint(self) -> QSize:
        return QSize(120, max(18, self.fontMetrics().height() + 2))

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self.setToolTip(text if text and text != "—" else "")

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        rect = self.contentsRect()
        elided = self.fontMetrics().elidedText(
            self.text(),
            Qt.TextElideMode.ElideMiddle,
            max(0, rect.width()),
        )
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(rect, int(self.alignment() or (Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)), elided)


class _QtConsoleLogHandler(logging.Handler):
    """Forwards Python logging records safely to KaraokeStudioWindow's console log buffer."""

    def __init__(self, emit_fn) -> None:
        super().__init__(level=logging.INFO)
        self._emit_fn = emit_fn

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._emit_fn(msg)
        except Exception:
            pass


class _AIProcessWorker(QThread):
    """Runs KaraokeAIPipeline.process_song off the UI thread so AI inference never freezes Qt."""

    progress_changed = Signal(int, str)
    log_emitted = Signal(str)
    finished_ok = Signal(object)
    failed_err = Signal(str)
    cancelled = Signal()

    def __init__(self, pipeline: KaraokeAIPipeline, kwargs: dict, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._pipeline = pipeline
        self._kwargs = dict(kwargs)
        self._kwargs.setdefault("use_sidecar", True)
        self.result_project: Optional[dict] = None
        self.error: Optional[Exception] = None
        self.was_cancelled: bool = False

    def run(self) -> None:
        try:
            result = self._pipeline.process_song(
                progress_cb=lambda pct, stg: self.progress_changed.emit(int(pct), str(stg)),
                cancel_cb=self.isInterruptionRequested,
                log_cb=lambda msg: self.log_emitted.emit(str(msg)),
                **self._kwargs,
            )
            if self.isInterruptionRequested():
                self.was_cancelled = True
                self.cancelled.emit()
                return
            self.result_project = result
            self.finished_ok.emit(result)
        except TaskCancelledError:
            self.was_cancelled = True
            self.cancelled.emit()
        except Exception as exc:
            self.error = exc
            self.failed_err.emit(str(exc))


class _WindowShortcutFilter(QObject):
    """Weak-referenced application event filter preventing C++ dangling pointers when windows GC."""

    def __init__(self, window: "KaraokeStudioWindow", parent: QObject) -> None:
        super().__init__(parent)
        self._win_ref = weakref.ref(window)

    def eventFilter(self, obj, event) -> bool:
        win = self._win_ref()
        if win is None or getattr(win, "_is_closed", False):
            return False
        et = event.type()
        if et in (QEvent.Type.MouseButtonPress, QEvent.Type.FocusIn):
            if isinstance(obj, QWidget) and (obj is win or obj.window() is win):
                win._update_active_panel_from_widget(obj)
        if et in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            if QApplication.activePopupWidget() is not None or QApplication.activeModalWidget() is not None:
                return False
            if isinstance(obj, QWidget) and (obj is win or obj.window() is win):
                if win._handle_shortcut_key_event(
                    event, is_release=(et == QEvent.Type.KeyRelease), target_obj=obj
                ):
                    return True
        return False


from app.ui.media_workbench import MediaWorkbenchMixin
from app.ui.preview_monitor import PreviewMonitorMixin, ResponsiveTimingHeader
from app.ui.timeline_workspace import TimelineWorkspaceMixin


class LyricPulseWindow(TimelineWorkspaceMixin, PreviewMonitorMixin, MediaWorkbenchMixin, QMainWindow):
    """Unified single-workspace KTV lyrics editing workstation (Modules A through E)."""

    _console_log_emitted = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        register_platform_font_substitutions()
        self._is_closed: bool = False
        self._is_stage_maximized: bool = False
        self._last_layout_window_size: Optional[Tuple[int, int]] = None
        self._user_resized_upper_splitter: bool = False
        initial_lang = DEFAULT_LANGUAGE
        if "PYTEST_CURRENT_TEST" not in os.environ:
            try:
                from app.preferences import read_config
                saved_lang = read_config().get("ui_lang")
                if saved_lang in SUPPORTED_LANGUAGES:
                    initial_lang = saved_lang
            except Exception:
                pass
        self.ui_lang: str = initial_lang
        self._theme_settings_path: Optional[Path] = None
        initial_theme = DEFAULT_THEME_ID if "PYTEST_CURRENT_TEST" in os.environ else load_saved_theme_id()
        spec = apply_theme_tokens(initial_theme)
        self.ui_theme: str = spec.theme_id
        self._app_logo_icon = load_app_logo_icon()
        if not self._app_logo_icon.isNull():
            self.setWindowIcon(self._app_logo_icon)
        self.resize(1440, 900)
        self.setMinimumSize(860, 620)
        if "PYTEST_CURRENT_TEST" not in os.environ:
            self.setWindowState(self.windowState() | Qt.WindowState.WindowMaximized)
        self._last_layout_window_size: Optional[Tuple[int, int]] = None
        self._user_resized_upper_splitter: bool = False
        self.setAcceptDrops(True)
        self.setStyleSheet(build_studio_qss(self.ui_theme))

        self._console_logs: deque[str] = deque(maxlen=2000)
        self._console_log_dialog: Optional[ConsoleLogDialog] = None
        self._console_log_emitted.connect(self._on_console_log_received)
        self._qt_log_handler = _QtConsoleLogHandler(self._append_console_log)
        self._qt_log_handler.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
        for logger_name in ("ai_worker", "app", "lyricpulse"):
            logging.getLogger(logger_name).addHandler(self._qt_log_handler)

        self.ai_pipeline = KaraokeAIPipeline()
        self.tap_controller = TapToSyncController()
        self._ai_auto_link_line: bool = True
        self._tap_countdown_enabled: bool = True
        self._tap_countdown_active: bool = False
        self._tap_countdown_remaining: int = 0
        self._tap_countdown_pending: Optional[dict] = None
        self._tap_countdown_timer = QTimer(self)
        self._tap_countdown_timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._tap_countdown_timer.setInterval(1000)
        self._tap_countdown_timer.timeout.connect(self._on_tap_countdown_tick)
        self.video_exporter = VideoRenderPipeline()
        self.preset_store = CustomPresetStore()

        self.project: Optional[dict] = None
        self.db = None
        self.project_db_path: Optional[str] = None
        self._is_dirty: bool = False
        self._prompt_save_on_close: bool = "PYTEST_CURRENT_TEST" not in os.environ
        self._ai_cancel_requested: bool = False
        self._background_workers: set = set()
        self._active_export_worker = None
        self._modal_progress_dialog: Optional[StudioProgressDialog] = None
        self._project_open_workers: Dict[object, int] = {}
        self._project_open_total_workers: int = 0
        self._project_open_done_workers: int = 0
        self._project_open_modal_active: bool = False
        self._close_pending = False

        self._audio_path: str = ""
        self._bg_media_path: str = ""
        self._inst_override_path: str = ""
        self._last_dialog_dir: str = load_saved_last_open_dir()
        self._last_export_dialog_dir: str = load_saved_last_export_dir()
        self._imported_line_anchors: List[tuple[str, int, int]] = []
        self._media_import_seq: int = 0
        self._active_media_workers: set = set()
        self._active_ai_worker: Optional[_AIProcessWorker] = None
        self._active_ai_loop: Optional[QEventLoop] = None
        self._ai_task_start_ts: float = 0.0
        self._ai_task_pct: int = 0
        self._ai_elapsed_timer = QTimer(self)
        self._ai_elapsed_timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._ai_elapsed_timer.setInterval(500)
        self._ai_elapsed_timer.timeout.connect(self._refresh_ai_elapsed_label)
        self.color_swatches: Dict[QLineEdit, QPushButton] = {}

        # Audio playback engine & WSOLA slow-motion cache
        self._playhead_ms: int = 0
        self._is_playing: bool = False
        self._playback_source_path: Optional[str] = None
        self._active_playback_path: Optional[str] = None
        self._active_stretch_rate: float = 1.0
        self._playback_rate: float = 1.0
        self._stretch_cache_dir = Path(tempfile.gettempdir()) / "lyricpulse_stretch_cache"
        self._stretch_cache_dir.mkdir(parents=True, exist_ok=True)
        self._stretched_wav_cache: Dict[Tuple[str, float], str] = {}
        self._media_player = None
        self._audio_output = None
        self._media_devices = None
        self._bg_video_player = None
        self._bg_loaded_path: Optional[str] = None
        self._video_sink_owner: Optional[str] = None
        self._pending_primary_seek_ms: Optional[int] = None
        self._pending_bg_seek_ms: Optional[int] = None
        self._pending_primary_resume_play: bool = False
        self._pending_bg_resume_play: bool = False
        self._primary_seek_guard_ms: Optional[int] = None
        self._primary_seek_guard_until: float = 0.0
        self._primary_seek_retry_done: bool = False
        self._primary_initial_frame_primed: bool = False
        self._bg_seek_guard_ms: Optional[int] = None
        self._bg_seek_guard_until: float = 0.0
        self._bg_seek_retry_done: bool = False
        self._bg_initial_frame_primed: bool = False
        self._speed_switch_in_progress: bool = False
        self._export_in_progress: bool = False
        self._video_enabled: bool = True
        self._audio_enabled: bool = True
        self._audio_mixer = MultiTrackAudioEngine(self)
        self._use_multitrack_mixer: bool = False
        self._track_load_seq: Dict[str, int] = {}
        self._ab_active_secondary_id: Optional[str] = None
        if HAS_MULTIMEDIA:
            try:
                self._media_player = QMediaPlayer(self)
                self._audio_output = QAudioOutput(self)
                if QMediaDevices is not None:
                    self._media_devices = QMediaDevices(self)
                    self._media_devices.audioOutputsChanged.connect(self._sync_default_audio_output)
                self._sync_default_audio_output()
                self._media_player.setAudioOutput(self._audio_output)
                self._media_player.positionChanged.connect(self._on_player_pos_changed)
                self._media_player.mediaStatusChanged.connect(self._on_video_media_status_changed)
                self._media_player.seekableChanged.connect(self._on_player_seekable_changed)
                self._bg_video_player = QMediaPlayer(self)
                self._bg_video_player.mediaStatusChanged.connect(self._on_video_media_status_changed)
                self._bg_video_player.seekableChanged.connect(self._on_player_seekable_changed)
                _configure_qt_ffmpeg_logging()
            except Exception:
                self._media_player = None
                self._bg_video_player = None

        self._sim_timer = QTimer(self)
        if sys.platform == "win32":
            self._sim_timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._sim_timer.setInterval(16)
        self._sim_timer.timeout.connect(self._on_sim_tick)
        self._in_sim_tick: bool = False
        self._in_resize_adjust: bool = False
        self._seek_coalesce_timer = QTimer(self)
        self._seek_coalesce_timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._seek_coalesce_timer.setSingleShot(True)
        self._seek_coalesce_timer.timeout.connect(self._flush_coalesced_seek)
        self._last_tick_mono: float = time.monotonic()
        self._last_seek_audio_ts: float = 0.0
        self._pending_coalesced_seek: bool = False
        self._timeline_drag_dirty: bool = False
        self._teleprompter_token_buttons: List[QPushButton] = []
        self._teleprompter_render_sig: Optional[tuple] = None
        self._is_stage_maximized: bool = False
        self._maximized_panel: Optional[str] = None
        self._last_active_panel: str = "stage"
        self._saved_upper_splitter_sizes: Optional[List[int]] = None
        self._saved_root_splitter_sizes: Optional[List[int]] = None
        self._active_workspace: str = "media"
        self._inspector_ctx: str = "word"
        self._is_stage_fullscreen: bool = False
        self._line_style_overrides: Dict[str, dict] = {}
        self._imported_video_info: Optional[dict] = None

        self._init_default_project()
        self._build_ui()
        for btn in (self.btn_tap_mode, self.btn_tap_hit, self.btn_tap_rest, self.btn_tap_back):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._bind_shortcuts()
        self._refresh_views()
        if hasattr(self, "preview_widget"):
            self.preview_widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.preview_widget.setFocus()
        QTimer.singleShot(150, self._schedule_background_hw_warmup)
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._autosave_timer.timeout.connect(self._on_autosave_tick)
        from app.preferences_runtime import initialize_preferences
        initialize_preferences(self)
        if "PYTEST_CURRENT_TEST" not in os.environ:
            self._apply_autosave_settings()

    def _apply_autosave_settings(self) -> None:
        """(Re)start the auto-save timer from the user's persisted auto-save settings."""
        from app.ui.project_settings_dialog import load_autosave_settings

        cfg = load_autosave_settings()
        timer = getattr(self, "_autosave_timer", None)
        if timer is None:
            return
        timer.stop()
        if bool(cfg.get("autosave_enabled")):
            timer.setInterval(max(1, int(cfg.get("autosave_interval_min", 5))) * 60 * 1000)
            timer.start()

    def _on_autosave_tick(self) -> None:
        """Back up the saved project file, then quick-save when there are unsaved edits."""
        if (
            getattr(self, "_is_closed", False)
            or not getattr(self, "_is_dirty", False)
            or not self.project_db_path
            or self.db is None
            or getattr(self, "_export_in_progress", False)
            or getattr(self, "_close_pending", False)
        ):
            return
        try:
            from datetime import datetime

            from app.ui.project_settings_dialog import load_autosave_settings

            keep = max(1, int(load_autosave_settings().get("autosave_max_backups", 10)))
            src = Path(self.project_db_path)
            if src.is_file():
                backup_dir = src.parent / f"{src.stem}_backups"
                backup_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                shutil.copy2(src, backup_dir / f"{src.stem}_{stamp}{src.suffix}")
                old = sorted(backup_dir.glob(f"{src.stem}_*{src.suffix}"), key=lambda p: p.stat().st_mtime, reverse=True)
                for stale in old[keep:]:
                    try:
                        stale.unlink()
                    except OSError:
                        pass
            self._save_project_quick()
        except Exception as exc:  # never let auto-save interrupt editing
            logging.getLogger("app").warning("Auto-save failed: %s", exc)

    def _schedule_background_hw_warmup(self) -> None:
        if getattr(self, "_is_closed", False):
            return
        try:
            from ai_worker.hardware_probe import start_background_hardware_and_runtime_warmup

            start_background_hardware_and_runtime_warmup()
        except Exception:
            pass

    def _init_default_project(self) -> None:
        self.db = None
        if karaoke_pybridge is not None:
            self.project = json.loads(karaoke_pybridge.default_project_json())
            self.project["title"] = ""
            self.project["artist"] = ""
            self.db = karaoke_pybridge.PyProjectDatabase(":memory:")
            self.db.save_project(json.dumps(self.project), "init", True)
        else:
            self.project = {
                "project_version": "1.0.0",
                "title": "",
                "artist": "",
                "audio_path": "",
                "source_media_path": None,
                "vocal_stem_path": None,
                "background_media_path": None,
                "instrumental_audio_path": None,
                "sample_rate": 44100,
                "duration_ms": 0,
                "bpm": 90.0,
                "style_preset": dict(BUILTIN_STYLE_PRESETS["classic_ktv_dual_blue_gold"]),
                "line_style_overrides": {},
                "audio_tracks": [],
                "lines": [],
            }
        self._is_dirty = False
        if hasattr(self, "_audio_mixer"):
            self._audio_mixer.clear_tracks()
            self._use_multitrack_mixer = False

    @staticmethod
    def _fit_compact(w: QWidget, min_chars: int = 4) -> QWidget:
        w.setMinimumWidth(0)
        if isinstance(w, (QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox)):
            w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        return w

    @staticmethod
    def _wrap_scroll(w: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(w)
        return scroll

    @staticmethod
    def _setup_form(form: QFormLayout) -> None:
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)

    def _init_settings_backing_widgets(self) -> None:
        """
        Backing controls edited inside SettingsDialog. Kept hidden on the main window
        to avoid duplicate chrome while keeping all Phase 1-4 APIs connected.
        """
        self.chk_vocal_sep = QCheckBox(self)
        self.chk_vocal_sep.setChecked(True)
        self.chk_vocal_sep.hide()

        self.chk_tail_ext = QCheckBox(self)
        self.chk_tail_ext.setChecked(True)
        self.chk_tail_ext.hide()

        self.tap_mode_combo = QComboBox(self)
        self.tap_mode_combo.addItem("Hold onset / Release offset", "hold_release")
        self.tap_mode_combo.addItem("Continuous beat tap", "rhythmic_beat")
        self.tap_mode_combo.currentIndexChanged.connect(self._on_tap_mode_combo_changed)
        self.tap_mode_combo.hide()

        self.chk_checker = QCheckBox(self)
        self.chk_checker.setChecked(True)
        self.chk_checker.toggled.connect(self.preview_widget.set_checkerboard)
        self.chk_checker.hide()

        self.chk_safe_guide = QCheckBox(self)
        self.chk_safe_guide.setChecked(False)
        self.chk_safe_guide.toggled.connect(self._on_style_edited)
        self.chk_safe_guide.hide()

        self.chk_beat_grid = QCheckBox(self)
        self.chk_beat_grid.setChecked(True)
        self.chk_beat_grid.toggled.connect(self._on_beat_grid_toggled)
        self.chk_beat_grid.hide()

        self.chk_snap_beat = QCheckBox(self)
        self.chk_snap_beat.setChecked(True)
        self.chk_snap_beat.toggled.connect(self._on_snap_beat_toggled)
        self.chk_snap_beat.hide()

        self.chk_auto_loop = QCheckBox(self)
        self.chk_auto_loop.setChecked(True)
        self.chk_auto_loop.toggled.connect(self._on_auto_loop_toggled)
        self.chk_auto_loop.hide()

        self.comp_codec_combo = QComboBox(self)
        self.comp_codec_combo.addItem("H.264 Hardware", "h264")
        self.comp_codec_combo.addItem("HEVC / H.265 Hardware", "hevc")
        self.comp_codec_combo.hide()

        self.ed_inst_audio = QLineEdit(self)
        self.ed_inst_audio.hide()

    def _build_ui(self) -> None:
        # Actions preserved cleanly for menu/shortcuts/tests
        self.act_new = QAction(self)
        self.act_new.triggered.connect(self._new_project)
        self.act_open = QAction(self)
        self.act_open.triggered.connect(self._open_project_dialog)
        self.act_import_video = QAction(self)
        self.act_import_video.triggered.connect(self._browse_video_source)
        self.act_save = QAction(self)
        self.act_save.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        if sys.platform == "darwin":
            self.act_save.setShortcuts([QKeySequence.StandardKey.Save, QKeySequence("Meta+S")])
        else:
            self.act_save.setShortcuts([QKeySequence.StandardKey.Save])
        self.act_save.triggered.connect(self._save_project_quick)
        self.addAction(self.act_save)

        self.act_save_as = QAction(self)
        self.act_save_as.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        save_as_seqs = [QKeySequence("Ctrl+Shift+S")]
        if sys.platform == "darwin":
            save_as_seqs.append(QKeySequence("Meta+Shift+S"))
        self.act_save_as.setShortcuts(save_as_seqs)
        self.act_save_as.triggered.connect(self._save_project_dialog)
        self.addAction(self.act_save_as)
        self.act_undo = QAction(self)
        self.act_undo.triggered.connect(self._undo)
        self.act_redo = QAction(self)
        self.act_redo.triggered.connect(self._redo)
        self.act_models = QAction(self)
        self.act_models.triggered.connect(self._open_model_manager)
        self.act_settings = QAction(self)
        self.act_settings.triggered.connect(self._open_settings_dialog)
        self.act_project_settings = QAction(self)
        self.act_project_settings.triggered.connect(self._open_project_settings)
        self.act_shortcuts = QAction(self)
        self.act_shortcuts.triggered.connect(self._open_shortcuts_dialog)
        self.act_maximize_stage = QAction(self)
        self.act_maximize_stage.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.act_maximize_stage.setShortcuts([QKeySequence("`"), QKeySequence("~"), QKeySequence("·")])
        self.act_maximize_stage.triggered.connect(lambda: self._toggle_stage_maximize())
        self.addAction(self.act_maximize_stage)
        self.act_fullscreen = QAction(self)
        self.act_fullscreen.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        fs_seqs = [QKeySequence("F11")]
        if sys.platform == "darwin":
            fs_seqs.append(QKeySequence("Ctrl+Meta+F"))
        self.act_fullscreen.setShortcuts(fs_seqs)
        self.act_fullscreen.triggered.connect(lambda: self._toggle_stage_fullscreen())
        self.addAction(self.act_fullscreen)

        central = QWidget()
        self.setCentralWidget(central)
        outer_layout = QVBoxLayout(central)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        # Workspace Body (headerless DaVinci / Premiere Pro 4px-gutter multi-pane dock layout)
        body_wrap = QWidget()
        body_wrap.setObjectName("WorkspaceRoot")
        body_layout = QVBoxLayout(body_wrap)
        body_layout.setContentsMargins(4, 4, 4, 4)
        body_layout.setSpacing(4)
        outer_layout.addWidget(body_wrap, 1)

        # Contextual restore banner shown when left / right / timeline panel is maximized
        self._panel_max_bar = QFrame()
        self._panel_max_bar.setObjectName("StageHeaderStrip")
        max_bar_l = QHBoxLayout(self._panel_max_bar)
        max_bar_l.setContentsMargins(10, 3, 10, 3)
        max_bar_l.setSpacing(8)
        self.lbl_panel_max_title = QLabel("")
        self.lbl_panel_max_title.setStyleSheet(
            f"font-weight: 600; color: {StudioColors.TEXT_PRIMARY}; font-size: 11px;"
        )
        self.btn_panel_restore = QPushButton()
        self.btn_panel_restore.setObjectName("StageMaximizeBtn")
        self.btn_panel_restore.setFixedHeight(22)
        self.btn_panel_restore.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_panel_restore.clicked.connect(lambda: self._toggle_stage_maximize(False))
        max_bar_l.addWidget(self.lbl_panel_max_title, 1)
        max_bar_l.addWidget(self.btn_panel_restore)
        self._panel_max_bar.hide()
        body_layout.addWidget(self._panel_max_bar)

        self.root_splitter = QSplitter(Qt.Orientation.Vertical)
        body_layout.addWidget(self.root_splitter, 1)

        self.upper_splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- Center Preview Stage created early so backing checkboxes can bind directly ---
        stage_panel = QFrame()
        stage_panel.setObjectName("StageDeck")
        stage_panel.setMinimumWidth(450)
        self.stage_panel = stage_panel
        stage_layout = QVBoxLayout(stage_panel)
        stage_layout.setContentsMargins(0, 0, 0, 4)
        stage_layout.setSpacing(2)

        stage_hdr_strip = QFrame()
        stage_hdr_strip.setObjectName("StageHeaderStrip")
        stage_hdr_strip.setFixedHeight(32)
        stage_header = QHBoxLayout(stage_hdr_strip)
        stage_header.setContentsMargins(8, 3, 8, 3)
        stage_header.setSpacing(5)
        self.btn_reopen_left = QPushButton()
        self.btn_reopen_left.setObjectName("PanelToggleBtn")
        self.btn_reopen_left.setFixedSize(26, 26)
        self.btn_reopen_left.setIconSize(QSize(18, 18))
        self.btn_reopen_left.setIcon(make_panel_toggle_icon("left"))
        self.btn_reopen_left.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reopen_left.clicked.connect(lambda: self._on_toggle_left_panel(True))
        self.btn_reopen_left.hide()
        stage_header.addWidget(self.btn_reopen_left)

        self.lbl_stage_title = QLabel()
        self.lbl_stage_title.setStyleSheet(
            f"font-weight: 600; color: {StudioColors.TEXT_PRIMARY}; font-size: 11px; "
            f"padding: 2px 6px; border-bottom: 2px solid {StudioColors.ACCENT_PRIMARY};"
        )
        self.lbl_stage_meta = QLabel("1920×1080 · 60fps")
        self.lbl_stage_meta.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; background: {StudioColors.MAIN_BG}; "
            f"border: none; border-radius: 3px; padding: 2px 7px; "
            f"font-family: {mono_font_family()}; font-size: 11px;"
        )
        stage_header.addWidget(self.lbl_stage_title)
        stage_header.addStretch(1)
        stage_header.addWidget(self.lbl_stage_meta)

        self.btn_stage_checker = QPushButton()
        self.btn_stage_checker.setObjectName("GhostBtn")
        self.btn_stage_checker.setCheckable(True)
        self.btn_stage_checker.setChecked(True)
        self.btn_stage_checker.setFixedSize(26, 26)
        self.btn_stage_checker.setObjectName("MonitorIconBtn")
        self.btn_stage_checker.setIconSize(QSize(16, 16))
        self.btn_stage_checker.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_stage_checker.toggled.connect(self._pm_refresh_monitor_icons)

        self.btn_stage_safe_frame = QPushButton()
        self.btn_stage_safe_frame.setObjectName("GhostBtn")
        self.btn_stage_safe_frame.setCheckable(True)
        self.btn_stage_safe_frame.setChecked(False)
        self.btn_stage_safe_frame.setFixedSize(26, 26)
        self.btn_stage_safe_frame.setObjectName("MonitorIconBtn")
        self.btn_stage_safe_frame.toggled.connect(self._pm_refresh_monitor_icons)
        self.btn_stage_safe_frame.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_stage_safe_frame.setIconSize(QSize(13, 13))
        self.btn_stage_safe_frame.setIcon(make_transport_icon("safe_frame"))
        self.btn_stage_safe_frame.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_stage_safe_frame.setCursor(Qt.CursorShape.PointingHandCursor)

        self.btn_stage_maximize = QPushButton()
        self.btn_stage_maximize.setObjectName("StageMaximizeBtn")
        self.btn_stage_maximize.setFixedSize(26, 26)
        self.btn_stage_maximize.setObjectName("MonitorIconBtn")
        self.btn_stage_maximize.setIconSize(QSize(16, 16))
        self.btn_stage_maximize.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_stage_maximize.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stage_maximize.clicked.connect(lambda: self._toggle_stage_maximize(panel="stage"))

        self.btn_stage_fullscreen = QPushButton()
        self.btn_stage_fullscreen.setObjectName("StageMaximizeBtn")
        self.btn_stage_fullscreen.setCheckable(True)
        self.btn_stage_fullscreen.setFixedSize(26, 26)
        self.btn_stage_fullscreen.setObjectName("MonitorIconBtn")
        self.btn_stage_fullscreen.setIconSize(QSize(16, 16))
        self.btn_stage_fullscreen.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_stage_fullscreen.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stage_fullscreen.clicked.connect(lambda chk=False: self._toggle_stage_fullscreen(bool(chk)))

        self.btn_reopen_right = QPushButton()
        self.btn_reopen_right.setObjectName("PanelToggleBtn")
        self.btn_reopen_right.setFixedSize(26, 26)
        self.btn_reopen_right.setIconSize(QSize(18, 18))
        self.btn_reopen_right.setIcon(make_panel_toggle_icon("right"))
        self.btn_reopen_right.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reopen_right.clicked.connect(lambda: self._on_toggle_right_panel(True))
        self.btn_reopen_right.hide()

        stage_header.addWidget(self.btn_stage_checker)
        stage_header.addWidget(self.btn_stage_maximize)
        stage_header.addWidget(self.btn_stage_fullscreen)
        stage_header.addWidget(self.btn_reopen_right)
        stage_layout.addWidget(stage_hdr_strip)

        self.preview_widget = KaraokePreviewWidget()
        self.preview_widget.empty_state_action_requested.connect(self._on_preview_empty_action)
        stage_layout.addWidget(self.preview_widget, 1)

        self._init_settings_backing_widgets()
        self.btn_stage_checker.toggled.connect(self.chk_checker.setChecked)
        self.chk_checker.toggled.connect(self.btn_stage_checker.setChecked)
        self.btn_stage_safe_frame.toggled.connect(self.chk_safe_guide.setChecked)
        self.chk_safe_guide.toggled.connect(self.btn_stage_safe_frame.setChecked)

        # --- Interactive Karaoke Teleprompter & Live Recording Strip ---
        self.teleprompter_frame = QFrame()
        self.teleprompter_frame.setObjectName("TeleprompterBar")
        tp_vbox = QVBoxLayout(self.teleprompter_frame)
        tp_vbox.setContentsMargins(8, 5, 8, 5)
        tp_vbox.setSpacing(4)

        self.timing_header = ResponsiveTimingHeader()
        tp_top = self.timing_header.controls_layout
        self.lbl_teleprompter_status = QLabel()
        self.lbl_teleprompter_status.setMinimumWidth(60)
        self.lbl_teleprompter_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_teleprompter_status.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-size: 11px; font-weight: 500;"
        )

        self.tap_mode_visible_combo = QComboBox()
        self.tap_mode_visible_combo.addItem("", "hold_release")
        self.tap_mode_visible_combo.addItem("", "rhythmic_beat")
        self.tap_mode_visible_combo.setMaximumWidth(160)
        self.tap_mode_visible_combo.currentIndexChanged.connect(self._on_visible_tap_mode_changed)

        self.btn_tap_mode = QPushButton()
        self.btn_tap_mode.setObjectName("AccentTapBtn")
        self.btn_tap_mode.setCheckable(True)
        self.btn_tap_mode.setFixedHeight(22)
        self.btn_tap_mode.toggled.connect(self._toggle_tap_mode)

        self.btn_tap_hit = QPushButton()
        self.btn_tap_hit.setFixedHeight(22)
        self.btn_tap_hit.pressed.connect(self._on_tap_press)
        self.btn_tap_hit.released.connect(self._on_tap_release)

        self.btn_tap_rest = QPushButton()
        self.btn_tap_rest.setMinimumWidth(0)
        self.btn_tap_rest.setStyleSheet("padding: 2px 7px;")
        self.btn_tap_rest.clicked.connect(self._on_tap_rest_or_end)

        self.btn_tap_back = QPushButton()
        self.btn_tap_back.setMinimumWidth(0)
        self.btn_tap_back.setStyleSheet("padding: 2px 7px;")
        self.btn_tap_back.clicked.connect(self._on_tap_step_back)

        self.btn_tp_nudge_left = QPushButton()
        self.btn_tp_nudge_left.setMinimumWidth(0)
        self.btn_tp_nudge_left.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_tp_nudge_left.clicked.connect(lambda: self._nudge_selected(-20, edge="both"))

        self.btn_tp_nudge_right = QPushButton()
        self.btn_tp_nudge_right.setMinimumWidth(0)
        self.btn_tp_nudge_right.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_tp_nudge_right.clicked.connect(lambda: self._nudge_selected(20, edge="both"))

        self._pm_build_badges(self.timing_header.badges_layout)
        self.tp_nudge_group = QFrame()
        self.tp_nudge_group.setObjectName("TimingNudgeGroup")
        nudge_row = QHBoxLayout(self.tp_nudge_group)
        nudge_row.setContentsMargins(0, 0, 0, 0)
        nudge_row.setSpacing(0)
        for button in (self.btn_tp_nudge_left, self.btn_tp_nudge_right):
            button.setObjectName("TimingNudgeBtn")
            button.setFixedSize(48, 24)
        nudge_row.addWidget(self.btn_tp_nudge_left)
        divider = QFrame()
        divider.setObjectName("TimingNudgeDivider")
        divider.setFixedSize(1, 14)
        nudge_row.addWidget(divider)
        nudge_row.addWidget(self.btn_tp_nudge_right)
        tp_top.addWidget(self.tp_nudge_group)
        tp_top.addWidget(self.tap_mode_visible_combo)
        tp_top.addWidget(self.btn_tap_mode)
        tp_top.addWidget(self.btn_tap_hit)
        tp_top.addWidget(self.btn_tap_rest)
        tp_top.addWidget(self.btn_tap_back)
        self.tap_mode_visible_combo.setObjectName("TimingModeCombo")
        self.tap_mode_visible_combo.setMaximumWidth(112)
        self.tap_mode_visible_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_tap_mode.setObjectName("TimingModeToggle")
        self.btn_tap_mode.setFixedHeight(24)
        self.btn_tap_mode.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_tap_mode.toggled.connect(self._pm_update_timing_controls)
        for button in (self.btn_tap_hit, self.btn_tap_rest, self.btn_tap_back):
            button.setObjectName("TimingActionBtn")
            button.setFixedHeight(24)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.hide()
        tp_vbox.addWidget(self.timing_header)

        self.teleprompter_tokens_scroll = QScrollArea()
        self.teleprompter_tokens_scroll.setWidgetResizable(True)
        self.teleprompter_tokens_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.teleprompter_tokens_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.teleprompter_tokens_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.teleprompter_tokens_scroll.setFixedHeight(34)
        tp_host = QWidget()
        tp_host.setStyleSheet("background: transparent;")
        self.teleprompter_tokens_layout = QHBoxLayout(tp_host)
        self.teleprompter_tokens_layout.setContentsMargins(0, 1, 0, 1)
        self.teleprompter_tokens_layout.setSpacing(4)
        self.teleprompter_tokens_layout.addStretch()
        self.teleprompter_tokens_scroll.setWidget(tp_host)
        tp_vbox.addWidget(self.teleprompter_tokens_scroll)

        self.lbl_teleprompter_next_line = QLabel()
        self.lbl_teleprompter_next_line.setMinimumWidth(60)
        self.lbl_teleprompter_next_line.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_teleprompter_next_line.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-size: 10px;"
        )
        tp_vbox.addWidget(self.lbl_teleprompter_next_line)

        stage_sub_wrap = QWidget()
        stage_sub_wrap.setStyleSheet("background: transparent;")
        stage_sub_l = QVBoxLayout(stage_sub_wrap)
        stage_sub_l.setContentsMargins(6, 0, 6, 0)
        stage_sub_l.setSpacing(4)
        stage_sub_l.addWidget(self.teleprompter_frame)

        transport_bar = QFrame()
        transport_bar.setObjectName("TransportBar")
        transport_bar.setFixedHeight(38)
        tb_vbox = QVBoxLayout(transport_bar)
        tb_vbox.setContentsMargins(8, 6, 8, 6)
        tb_vbox.setSpacing(0)

        # Row 1: Sleek 3px -> 5px Hover Scrubber Slider
        self.stage_scrub_slider = SlimScrubberSlider()
        self.stage_scrub_slider.setRange(0, 1000)
        self.stage_scrub_slider.setValue(0)
        self.stage_scrub_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stage_scrub_slider.sliderMoved.connect(self._seek_ms)
        self.stage_scrub_slider.valueChanged.connect(self._on_stage_scrub_changed)
        stage_sub_l.addWidget(self.stage_scrub_slider)

        # Hidden BPM badge retained for compatibility without cluttering the stage deck
        self.lbl_bpm_badge = QLabel("90.0 BPM", self)
        self.lbl_bpm_badge.hide()

        # Row 2: DaVinci-style Transport Bar
        # Left: Current timecode (tabular-nums, crisp white)
        # Center: Pure icon-only transport group (Prev Frame, Play/Pause, Next Frame, Loop)
        # Right: Total duration + Preview Zoom dropdown + Safe Frame toggle
        tb_row = QHBoxLayout()
        tb_row.setSpacing(6)

        self.lbl_timecode = QLabel("00:00.00")
        self.lbl_timecode.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.lbl_timecode.setStyleSheet(
            f"font-family: {mono_font_family()}; font-weight: 700; color: {StudioColors.TEXT_PRIMARY}; "
            f"background: transparent; border: none; padding: 1px 4px; font-size: 12px; letter-spacing: 0.4px;"
        )

        self.btn_loop_in = QPushButton()
        self.btn_loop_in.setObjectName("GhostBtn")
        self.btn_loop_in.setFixedSize(26, 26)
        self.btn_loop_in.setIconSize(QSize(14, 14))
        self.btn_loop_in.setIcon(make_transport_icon("loop_in"))
        self.btn_loop_in.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_loop_in.clicked.connect(lambda: self._mark_loop_bound(True))

        self.btn_loop_out = QPushButton()
        self.btn_loop_out.setObjectName("GhostBtn")
        self.btn_loop_out.setFixedSize(26, 26)
        self.btn_loop_out.setIconSize(QSize(14, 14))
        self.btn_loop_out.setIcon(make_transport_icon("loop_out"))
        self.btn_loop_out.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_loop_out.clicked.connect(lambda: self._mark_loop_bound(False))

        self.btn_toggle_teleprompter = QPushButton()
        self.btn_toggle_teleprompter.setObjectName("GhostBtn")
        self.btn_toggle_teleprompter.setCheckable(True)
        self.btn_toggle_teleprompter.setChecked(True)
        self.btn_toggle_teleprompter.setFixedSize(26, 24)
        self.btn_toggle_teleprompter.setIconSize(QSize(14, 14))
        self.btn_toggle_teleprompter.setIcon(make_transport_icon("teleprompter"))
        self.btn_toggle_teleprompter.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_toggle_teleprompter.toggled.connect(self._on_toggle_teleprompter)

        # Center pure icon-only transport cluster
        center_transport = QHBoxLayout()
        center_transport.setContentsMargins(0, 0, 0, 0)
        center_transport.setSpacing(6)

        self.btn_rewind = QPushButton()
        self.btn_rewind.setObjectName("GhostBtn")
        self.btn_rewind.setFixedSize(28, 26)
        self.btn_rewind.setIconSize(QSize(14, 14))
        self.btn_rewind.setIcon(make_transport_icon("rewind"))
        self.btn_rewind.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rewind.clicked.connect(lambda: self._seek_ms(0))

        self.btn_step_back = QPushButton()
        self.btn_step_back.setObjectName("GhostBtn")
        self.btn_step_back.setFixedSize(28, 26)
        self.btn_step_back.setIconSize(QSize(14, 14))
        self.btn_step_back.setIcon(make_transport_icon("step_back"))
        self.btn_step_back.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_step_back.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_step_back.clicked.connect(lambda: self._nudge_playhead(-40))

        self.btn_play = QPushButton()
        self.btn_play.setObjectName("PrimaryBtn")
        self.btn_play.setFixedSize(34, 26)
        self.btn_play.setIconSize(QSize(14, 14))
        self.btn_play.setIcon(make_transport_icon("play"))
        self.btn_play.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_play.clicked.connect(self._toggle_play)

        self.btn_step_fwd = QPushButton()
        self.btn_step_fwd.setObjectName("GhostBtn")
        self.btn_step_fwd.setFixedSize(28, 26)
        self.btn_step_fwd.setIconSize(QSize(14, 14))
        self.btn_step_fwd.setIcon(make_transport_icon("step_fwd"))
        self.btn_step_fwd.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_step_fwd.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_step_fwd.clicked.connect(lambda: self._nudge_playhead(40))

        self.btn_loop_toggle = QPushButton()
        self.btn_loop_toggle.setObjectName("GhostBtn")
        self.btn_loop_toggle.setCheckable(True)
        self.btn_loop_toggle.setChecked(True)
        self.btn_loop_toggle.setFixedSize(28, 26)
        self.btn_loop_toggle.setIconSize(QSize(14, 14))
        self.btn_loop_toggle.setIcon(make_transport_icon("loop_toggle"))
        self.btn_loop_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_loop_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_loop_toggle.toggled.connect(self.chk_auto_loop.setChecked)
        self.chk_auto_loop.toggled.connect(self.btn_loop_toggle.setChecked)

        center_transport.addWidget(self.btn_rewind)
        center_transport.addWidget(self.btn_step_back)
        center_transport.addWidget(self.btn_play)
        center_transport.addWidget(self.btn_step_fwd)
        center_transport.addWidget(self.btn_loop_toggle)

        self.speed_combo = QComboBox(self)
        self.speed_combo.addItem("1.0x", 1.0)
        self.speed_combo.addItem("0.75x", 0.75)
        self.speed_combo.addItem("0.5x", 0.5)
        self.speed_combo.addItem("1.25x", 1.25)
        self.speed_combo.addItem("1.5x", 1.5)
        self.speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        self.speed_combo.hide()

        self.speed_ctrl_wrap = QFrame()
        self.speed_ctrl_wrap.setObjectName("SpeedControlCapsule")
        speed_ctrl_l = QHBoxLayout(self.speed_ctrl_wrap)
        speed_ctrl_l.setContentsMargins(5, 1, 3, 1)
        speed_ctrl_l.setSpacing(4)

        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(50, 150)
        self.speed_slider.setSingleStep(5)
        self.speed_slider.setPageStep(10)
        self.speed_slider.setTickInterval(25)
        self.speed_slider.setValue(100)
        self.speed_slider.setFixedWidth(60)
        self.speed_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.speed_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.speed_slider.valueChanged.connect(self._on_speed_slider_changed)
        self.speed_slider.sliderReleased.connect(self._on_speed_slider_released)

        self.btn_speed_value = QPushButton("1.00x")
        self.btn_speed_value.setObjectName("SpeedValueBtn")
        self.btn_speed_value.setFixedSize(42, 22)
        self.btn_speed_value.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_speed_value.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_speed_value.clicked.connect(lambda _=False: self.set_playback_speed(1.0))

        self.lbl_speed_icon = QLabel()
        self.lbl_speed_icon.setFixedSize(16, 16)
        speed_ctrl_l.addWidget(self.lbl_speed_icon)
        speed_ctrl_l.addWidget(self.speed_slider)
        speed_ctrl_l.addWidget(self.btn_speed_value)

        self.lbl_timecode_total = QLabel("00:00.00")
        self.lbl_timecode_total.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.lbl_timecode_total.setStyleSheet(
            f"font-family: {mono_font_family()}; color: {StudioColors.TEXT_SECONDARY}; "
            f"background: transparent; border: none; padding: 1px 4px; font-size: 11px;"
        )

        self.preview_zoom_combo = CompactComboBox(max_min_width=52)
        self.preview_zoom_combo.setFixedWidth(62)
        self.preview_zoom_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.preview_zoom_combo.addItem("", "fit")
        self.preview_zoom_combo.addItem("50%", 0.5)
        self.preview_zoom_combo.addItem("100%", 1.0)
        self.preview_zoom_combo.currentIndexChanged.connect(
            lambda: self.preview_widget.set_zoom_mode(self.preview_zoom_combo.currentData())
        )

        tb_row.addWidget(self.lbl_timecode)
        tb_row.addWidget(self.btn_loop_in)
        tb_row.addWidget(self.btn_loop_out)
        tb_row.addWidget(self.speed_ctrl_wrap)
        tb_row.addStretch(1)
        tb_row.addLayout(center_transport)
        tb_row.addStretch(1)
        tb_row.addWidget(self.lbl_timecode_total)
        tb_row.addWidget(self.preview_zoom_combo)
        tb_row.addWidget(self.btn_stage_safe_frame)
        tb_row.addWidget(self.btn_toggle_teleprompter)
        tb_vbox.addLayout(tb_row)
        stage_sub_l.addWidget(transport_bar)
        stage_layout.addWidget(stage_sub_wrap)

        # --- Left Dock: Media Library / Lyrics Editor / AI Lyrics Sync Studio ---
        self.left_dock_tabs = QTabWidget()
        self.left_dock_tabs.setMinimumWidth(225)
        self.left_dock_tabs.addTab(self._build_ai_studio_tab(), "")
        self.left_dock_tabs.addTab(self._build_lyrics_sheet_tab(), "")
        self.left_dock_tabs.addTab(self._build_ai_sync_studio_tab(), "")
        self.left_dock_tabs.currentChanged.connect(self._on_left_tab_changed)

        self.btn_toggle_left = QPushButton()
        self.btn_toggle_left.setObjectName("DockCornerToggleBtn")
        self.btn_toggle_left.setCheckable(True)
        self.btn_toggle_left.setChecked(True)
        self.btn_toggle_left.setFixedSize(26, 26)
        self.btn_toggle_left.setIconSize(QSize(17, 17))
        self.btn_toggle_left.setIcon(make_panel_toggle_icon("left"))
        self.btn_toggle_left.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_left.clicked.connect(self._on_toggle_left_panel)
        self.left_dock_tabs.setCornerWidget(self.btn_toggle_left, Qt.Corner.TopLeftCorner)

        # --- Right Inspector: Subtitle Style / Export ---
        # Preserves `self.left_tabs` alias alongside `self.inspector_tabs`
        self.inspector_tabs = QTabWidget()
        self.inspector_tabs.setMinimumWidth(245)
        self.inspector_tabs.addTab(self._build_effects_tab(), "")
        self.inspector_tabs.addTab(self._build_export_tab(), "")
        self.inspector_tabs.currentChanged.connect(self._on_inspector_tab_changed)
        self.left_tabs = self.inspector_tabs
        # Preserve line text editing aliases mapped to the Lyrics Editor controls
        if hasattr(self, "ed_sheet_line_text"):
            self.ed_line_text = self.ed_sheet_line_text
        if hasattr(self, "btn_sheet_apply"):
            self.btn_apply_line_text = self.btn_sheet_apply

        self.btn_toggle_right = QPushButton()
        self.btn_toggle_right.setObjectName("DockCornerToggleBtn")
        self.btn_toggle_right.setCheckable(True)
        self.btn_toggle_right.setChecked(True)
        self.btn_toggle_right.setFixedSize(26, 26)
        self.btn_toggle_right.setIconSize(QSize(17, 17))
        self.btn_toggle_right.setIcon(make_panel_toggle_icon("right"))
        self.btn_toggle_right.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_right.clicked.connect(self._on_toggle_right_panel)
        self.inspector_tabs.setCornerWidget(self.btn_toggle_right, Qt.Corner.TopRightCorner)

        for tw in (self.left_dock_tabs, self.inspector_tabs):
            tb = tw.tabBar()
            tb.setElideMode(Qt.TextElideMode.ElideNone)
            tb.setExpanding(False)
            tb.setUsesScrollButtons(True)

        self.upper_splitter.addWidget(self.left_dock_tabs)
        self.upper_splitter.addWidget(stage_panel)
        self.upper_splitter.addWidget(self.inspector_tabs)
        self.upper_splitter.setStretchFactor(0, 1)
        self.upper_splitter.setStretchFactor(1, 2)
        self.upper_splitter.setStretchFactor(2, 1)
        self.upper_splitter.splitterMoved.connect(self._on_upper_splitter_moved)
        self.upper_splitter.setSizes(self._compute_responsive_upper_splitter_sizes(total_w=1428, total_h=595))
        self.root_splitter.addWidget(self.upper_splitter)

        # --- Bottom Pane: Layered 4-Track Timeline ---
        self.timeline_widget = LyricsTimelineWidget()
        self.timeline_widget.set_ui_lang(self.ui_lang)
        self.timeline_widget.seek_requested.connect(self._seek_ms)
        self.timeline_widget.token_selected.connect(self._on_token_selected)
        self.timeline_widget.token_timing_edited.connect(self._on_token_timing_edited)
        self.timeline_widget.legato_boundary_dragged.connect(self._on_legato_drag)
        self.timeline_widget.line_shifted.connect(self._on_line_shifted)
        self.timeline_widget.line_scaled.connect(self._on_line_scaled)
        self.timeline_widget.token_sub_curves_edited.connect(self._on_sub_curves_edited)
        self.timeline_widget.token_split_requested.connect(self._on_split_token)
        self.timeline_widget.tokens_merge_requested.connect(self._on_merge_tokens)
        self.timeline_widget.token_verified_requested.connect(self._on_verify_token)
        self.timeline_widget.drag_finished.connect(self._on_timeline_drag_finished)
        self.timeline_widget.scroll_changed.connect(self._sync_timeline_scrollbar)
        self.timeline_widget.zoom_changed.connect(self._on_timeline_zoom_changed)
        self.timeline_widget.video_enabled_changed.connect(self._on_timeline_video_enabled_changed)
        self.timeline_widget.audio_enabled_changed.connect(self._on_timeline_audio_enabled_changed)
        self.timeline_widget.audio_track_enabled_changed.connect(self._on_audio_track_enabled_changed)
        self.timeline_widget.audio_track_solo_changed.connect(self._on_audio_track_solo_changed)
        self.timeline_widget.audio_track_phase_changed.connect(self._on_audio_track_phase_changed)
        self.timeline_widget.audio_track_offset_changed.connect(self._on_audio_track_offset_live)
        self.timeline_widget.audio_track_offset_drag_finished.connect(self._on_audio_track_offset_committed)
        self.timeline_widget.audio_track_selected.connect(self._on_audio_track_selected)
        self.timeline_widget.audio_track_context_requested.connect(self._on_audio_track_context_menu)
        self.timeline_widget.audio_files_dropped.connect(self._on_audio_files_dropped_to_timeline)
        self.timeline_widget.subtitle_track_selected.connect(self._on_subtitle_track_selected)
        self.timeline_widget.subtitle_track_solo_changed.connect(self._on_subtitle_track_solo_changed)
        self.timeline_widget.subtitle_track_visibility_changed.connect(self._on_subtitle_track_visibility_changed)
        self.timeline_widget.subtitle_track_locked_changed.connect(self._on_subtitle_track_locked_changed)
        self.timeline_widget.subtitle_track_context_requested.connect(self._on_subtitle_track_context_menu)
        self.timeline_widget.subtitle_line_context_requested.connect(self._on_subtitle_line_context_menu)
        self.timeline_widget.subtitle_files_dropped.connect(self._on_subtitle_files_dropped_to_timeline)
        self._linked_subtitle_track_ids: set[str] = set()
        self._auto_link_subtitle_sync: bool = False
        self.timeline_widget.selected_tokens_changed.connect(self._on_timeline_selection_count_changed)
        self.timeline_widget.in_out_range_changed.connect(self._on_timeline_in_out_changed)
        self.timeline_widget.lines_batch_shifted.connect(self._on_lines_batch_shifted)
        self.timeline_widget.tokens_batch_verify_requested.connect(self._on_tokens_batch_verify)
        self.timeline_widget.tokens_batch_nudged.connect(self._on_tokens_batch_nudged)
        self.timeline_widget.timeline_delete_requested.connect(self._delete_selected_timeline_items)

        self.tl_panel = QFrame()
        self.tl_panel.setObjectName("StudioPanel")
        tl_outer_h = QHBoxLayout(self.tl_panel)
        tl_outer_h.setContentsMargins(0, 0, 0, 0)
        tl_outer_h.setSpacing(0)

        # Left: Premiere Pro Vertical Timeline Tool Strip
        self.tl_tool_strip = QFrame()
        self.tl_tool_strip.setObjectName("TimelineToolStrip")
        self.tl_tool_strip.setFixedWidth(34)
        strip_l = QVBoxLayout(self.tl_tool_strip)
        strip_l.setContentsMargins(3, 5, 3, 5)
        strip_l.setSpacing(3)

        def _make_strip_btn(kind: str, *, checkable: bool = False, checked: bool = False) -> QPushButton:
            b = QPushButton()
            b.setObjectName("TimelineToolBtn")
            b.setFixedSize(26, 26)
            b.setIconSize(QSize(17, 17))
            b.setIcon(make_tool_icon(kind))
            b.setCheckable(checkable)
            if checkable:
                b.setChecked(checked)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            return b

        self.btn_tool_select = _make_strip_btn("select", checkable=True, checked=True)
        self.btn_tool_select.clicked.connect(lambda: self.btn_tool_select.setChecked(True))
        self.btn_tool_razor = _make_strip_btn("razor")
        self.btn_tool_razor.clicked.connect(lambda: self.timeline_widget.split_selected_token())
        self.btn_tool_merge = _make_strip_btn("merge")
        self.btn_tool_merge.clicked.connect(lambda: self.timeline_widget.merge_selected_token_with_next())
        self.btn_tool_tap = _make_strip_btn("tap", checkable=True, checked=False)
        self.btn_tool_tap.toggled.connect(self.btn_tap_mode.setChecked)
        self.btn_tap_mode.toggled.connect(self.btn_tool_tap.setChecked)
        self.btn_tool_verify = _make_strip_btn("verify")
        self.btn_tool_verify.clicked.connect(lambda: self.timeline_widget.verify_selected_token())
        self.btn_tool_marker = _make_strip_btn("marker")
        self.btn_tool_marker.clicked.connect(self._on_timeline_marker_clicked)
        self.btn_tool_snap = _make_strip_btn("snap", checkable=True, checked=True)
        self.btn_tool_snap.toggled.connect(self.chk_snap_beat.setChecked)
        self.chk_snap_beat.toggled.connect(self.btn_tool_snap.setChecked)
        self.btn_tool_fit = _make_strip_btn("fit")
        self.btn_tool_fit.clicked.connect(self.timeline_widget.zoom_to_fit)

        for tb_w in (
            self.btn_tool_select,
            self.btn_tool_razor,
            self.btn_tool_merge,
            self.btn_tool_tap,
            self.btn_tool_verify,
            self.btn_tool_marker,
            self.btn_tool_snap,
            self.btn_tool_fit,
        ):
            strip_l.addWidget(tb_w)
        strip_l.addStretch(1)
        # Retain shortcut/action objects, but do not mount the duplicate vertical toolbar.
        self.tl_tool_strip.setParent(self)
        self.tl_tool_strip.hide()

        # Center: Timeline Deck Header + Multi-Track Timeline Canvas + H-Scroll
        tl_center_w = QWidget()
        tl_layout = QVBoxLayout(tl_center_w)
        tl_layout.setContentsMargins(0, 0, 0, 3)
        tl_layout.setSpacing(0)

        tl_deck_bar = QFrame()
        tl_deck_bar.setObjectName("TimelineDeckBar")
        tl_deck_v = QVBoxLayout(tl_deck_bar)
        tl_deck_v.setContentsMargins(8, 3, 8, 3)
        tl_deck_v.setSpacing(3)

        tl_bar = QHBoxLayout()
        tl_bar.setSpacing(6)

        self.lbl_tl_seq = QLabel()
        self.lbl_tl_seq.setStyleSheet(
            f"font-weight: 600; color: {StudioColors.TEXT_PRIMARY}; font-size: 11px; "
            f"padding: 2px 6px; border-bottom: 2px solid {StudioColors.ACCENT_PRIMARY};"
        )
        self.lbl_tl_timecode = QLabel("00:00.00")
        self.lbl_tl_timecode.setStyleSheet(
            f"font-family: {mono_font_family()}; font-weight: 700; color: {StudioColors.TEXT_PRIMARY}; "
            f"font-size: 11px; padding: 0px 4px;"
        )
        tl_bar.addWidget(self.lbl_tl_seq)
        tl_bar.addWidget(self.lbl_tl_timecode)

        self.lbl_tl_view = QLabel()
        tl_bar.addWidget(self.lbl_tl_view)
        self.tl_view_combo = QComboBox()
        self.tl_view_combo.addItem("", "waveform_and_mel")
        self.tl_view_combo.addItem("", "waveform")
        self.tl_view_combo.addItem("", "mel")
        self.tl_view_combo.currentIndexChanged.connect(self._on_tl_view_combo_changed)
        tl_bar.addWidget(self.tl_view_combo)

        self.lbl_tl_wave = QLabel()
        tl_bar.addWidget(self.lbl_tl_wave)
        self.wf_source_combo = QComboBox()
        self.wf_source_combo.addItem("", "vocal")
        self.wf_source_combo.addItem("", "mix")
        self.wf_source_combo.addItem("", "overlay_both")
        self.wf_source_combo.currentIndexChanged.connect(self._on_wf_source_combo_changed)
        tl_bar.addWidget(self.wf_source_combo)

        self.lbl_selection_info = QLabel()
        self.lbl_selection_info.setMinimumWidth(80)
        self.lbl_selection_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_selection_info.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; padding-left: 6px; font-size: 11px;"
        )
        tl_bar.addWidget(self.lbl_selection_info, 1)

        def _make_tl_icon_btn(kind: Optional[str] = None, *, text: str = "", checkable: bool = False) -> QPushButton:
            b = QPushButton(text)
            b.setObjectName("TimelineIconBtn")
            b.setFixedSize(28, 28)
            if kind:
                b.setIconSize(QSize(16, 16))
                b.setIcon(make_tool_icon(kind) if kind not in ("loop_in", "loop_out") else make_transport_icon(kind))
            b.setCheckable(checkable)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            return b

        self.lbl_tl_zoom = QLabel()
        self.lbl_tl_zoom.setStyleSheet(f"color: {StudioColors.TEXT_SECONDARY}; font-size: 11px;")
        tl_bar.addWidget(self.lbl_tl_zoom)
        self.btn_zoom_out = _make_tl_icon_btn("zoom_out")
        self.btn_zoom_out.clicked.connect(lambda: self.timeline_widget.set_zoom(self.timeline_widget.px_per_sec * 0.8))
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(1, 420)
        self.zoom_slider.setValue(30)
        self.zoom_slider.setMaximumWidth(100)
        self.zoom_slider.valueChanged.connect(self._on_zoom_slider_changed)
        self.btn_zoom_in = _make_tl_icon_btn("zoom_in")
        self.btn_zoom_in.clicked.connect(lambda: self.timeline_widget.set_zoom(self.timeline_widget.px_per_sec * 1.25))
        self.btn_zoom_fit = _make_tl_icon_btn("fit")
        self.btn_zoom_fit.clicked.connect(self.timeline_widget.zoom_to_fit)

        # Track Height & Track Visibility & Snap Controls
        self.btn_tl_snap = _make_tl_icon_btn("snap", checkable=True)
        self.btn_tl_snap.setChecked(True)
        self.btn_tl_snap.toggled.connect(self.chk_snap_beat.setChecked)
        self.chk_snap_beat.toggled.connect(self.btn_tl_snap.setChecked)

        self.tl_height_combo = QComboBox()
        self.tl_height_combo.addItem("", 0.8)
        self.tl_height_combo.addItem("", 1.0)
        self.tl_height_combo.addItem("", 1.32)
        self.tl_height_combo.setCurrentIndex(1)
        self.tl_height_combo.currentIndexChanged.connect(
            lambda: self.timeline_widget.set_track_height_scale(float(self.tl_height_combo.currentData() or 1.0))
        )

        self.btn_tl_tracks = QToolButton()
        self.btn_tl_tracks.setObjectName("TimelineIconBtn")
        self.btn_tl_tracks.setFixedSize(28, 28)
        self.btn_tl_tracks.setIconSize(QSize(16, 16))
        self.btn_tl_tracks.setIcon(make_tool_icon("tracks"))
        self.btn_tl_tracks.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._tl_tracks_menu = QMenu(self)
        self._tl_track_actions: Dict[str, QAction] = {}
        for trk in ("video", "audio", "lines", "words"):
            act_trk = QAction(self)
            act_trk.setCheckable(True)
            act_trk.setChecked(True)
            act_trk.toggled.connect(
                lambda checked, t_name=trk: self.timeline_widget.set_track_visibility(t_name, checked)
            )
            self._tl_tracks_menu.addAction(act_trk)
            self._tl_track_actions[trk] = act_trk
        self.btn_tl_tracks.setMenu(self._tl_tracks_menu)

        tl_bar.addWidget(self.btn_tl_snap)
        tl_bar.addWidget(self.btn_tl_tracks)
        tl_bar.addWidget(self.tl_height_combo)
        tl_bar.addWidget(self.btn_zoom_out)
        tl_bar.addWidget(self.zoom_slider)
        tl_bar.addWidget(self.btn_zoom_in)
        tl_bar.addWidget(self.btn_zoom_fit)

        tl_precision_bar = QHBoxLayout()
        tl_precision_bar.setSpacing(3)
        self.btn_prev_tok = _make_tl_icon_btn("prev_tok")
        self.btn_prev_tok.clicked.connect(lambda: self.timeline_widget.select_adjacent_token(-1))
        self.btn_next_tok = _make_tl_icon_btn("next_tok")
        self.btn_next_tok.clicked.connect(lambda: self.timeline_widget.select_adjacent_token(1))
        self.btn_split_tok = _make_tl_icon_btn("razor")
        self.btn_split_tok.clicked.connect(lambda: self.timeline_widget.split_selected_token())
        self.btn_merge_tok = _make_tl_icon_btn("merge")
        self.btn_merge_tok.clicked.connect(lambda: self.timeline_widget.merge_selected_token_with_next())
        self.btn_verify_tok = _make_tl_icon_btn("verify")
        self.btn_verify_tok.clicked.connect(lambda: self.timeline_widget.verify_selected_token())
        self.btn_line_left = _make_tl_icon_btn("line_left")
        self.btn_line_left.clicked.connect(lambda: self.timeline_widget.nudge_selected_line(-50))
        self.btn_line_right = _make_tl_icon_btn("line_right")
        self.btn_line_right.clicked.connect(lambda: self.timeline_widget.nudge_selected_line(50))
        self.btn_tl_marker = _make_tl_icon_btn("marker")
        self.btn_tl_marker.clicked.connect(self._on_timeline_marker_clicked)
        self.btn_tl_set_in = _make_tl_icon_btn("loop_in")
        self.btn_tl_set_in.clicked.connect(lambda: self._mark_loop_bound(True))
        self.btn_tl_set_out = _make_tl_icon_btn("loop_out")
        self.btn_tl_set_out.clicked.connect(lambda: self._mark_loop_bound(False))
        self.lbl_in_out_badge = QLabel()
        self.lbl_in_out_badge.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; background: {StudioColors.ELEVATED_BG}; "
            f"font-family: {mono_font_family()}; font-size: 10px; padding: 2px 6px; border: none; border-radius: 3px;"
        )
        self.btn_tl_clear_loop = _make_tl_icon_btn("loop_clear")
        self.btn_tl_clear_loop.clicked.connect(self._clear_in_out_range)

        for btn in (
            self.btn_prev_tok,
            self.btn_next_tok,
            self.btn_split_tok,
            self.btn_merge_tok,
            self.btn_verify_tok,
            self.btn_line_left,
            self.btn_line_right,
            self.btn_tl_marker,
            self.btn_tl_set_in,
            self.btn_tl_set_out,
        ):
            tl_precision_bar.addWidget(btn)
        tl_precision_bar.addWidget(self.lbl_in_out_badge)
        tl_precision_bar.addWidget(self.btn_tl_clear_loop)

        # Multi-Track Audio & Auto Align Controls (Icon-first 28x28 + scrubbable offset)
        self.btn_add_audio_track = _make_tl_icon_btn("add_audio")
        self.btn_add_audio_track.clicked.connect(self._add_audio_tracks_dialog)
        self.btn_auto_align = _make_tl_icon_btn("auto_align")
        self.btn_auto_align.clicked.connect(lambda: self._open_auto_align_dialog())
        self.btn_ab_switch = _make_tl_icon_btn("ab_switch")
        self.btn_ab_switch.clicked.connect(self._on_ab_switch_clicked)
        self.btn_ghost_overlay = _make_tl_icon_btn("ghost_wave", checkable=True)
        self.btn_ghost_overlay.toggled.connect(self.timeline_widget.set_waveform_ghost_overlay)

        self.btn_track_off_m10 = _make_tl_icon_btn(text="-10")
        self.btn_track_off_m10.clicked.connect(lambda: self._nudge_selected_audio_track_offset(-10))
        self.btn_track_off_m1 = _make_tl_icon_btn(text="-1")
        self.btn_track_off_m1.clicked.connect(lambda: self._nudge_selected_audio_track_offset(-1))
        self.sp_track_offset = ScrubbableSpinBox()
        self.sp_track_offset.setRange(-600000, 600000)
        self.sp_track_offset.setSuffix(" ms")
        self.sp_track_offset.setFixedWidth(74)
        self.sp_track_offset.editingFinished.connect(self._on_track_offset_spin_edited)
        self.btn_track_off_p1 = _make_tl_icon_btn(text="+1")
        self.btn_track_off_p1.clicked.connect(lambda: self._nudge_selected_audio_track_offset(1))
        self.btn_track_off_p10 = _make_tl_icon_btn(text="+10")
        self.btn_track_off_p10.clicked.connect(lambda: self._nudge_selected_audio_track_offset(10))
        self.btn_track_phase = _make_tl_icon_btn(text="Ø", checkable=True)
        self.btn_track_phase.clicked.connect(self._on_selected_track_phase_btn_clicked)
        self.btn_track_rms_match = _make_tl_icon_btn(text="RMS")
        self.btn_track_rms_match.clicked.connect(lambda: self._match_selected_track_rms())

        for w_aud in (
            self.btn_add_audio_track,
            self.btn_auto_align,
            self.btn_ab_switch,
            self.btn_ghost_overlay,
            self.btn_track_off_m10,
            self.btn_track_off_m1,
            self.sp_track_offset,
            self.btn_track_off_p1,
            self.btn_track_off_p10,
            self.btn_track_phase,
            self.btn_track_rms_match,
        ):
            tl_precision_bar.addWidget(w_aud)
        tl_precision_bar.addStretch()

        self.tl_hscroll = QScrollBar(Qt.Orientation.Horizontal)
        self.tl_hscroll.valueChanged.connect(lambda v: self.timeline_widget.set_scroll_ms(v))

        tl_deck_v.addLayout(tl_bar)
        tl_deck_v.addLayout(tl_precision_bar)
        self._nle_rebuild_toolbar(tl_deck_bar)
        tl_layout.addWidget(tl_deck_bar)
        tl_layout.addWidget(self.timeline_widget, 1)
        tl_layout.addWidget(self.tl_hscroll)
        tl_outer_h.addWidget(tl_center_w, 1)

        # Right: Premiere Pro Vertical Stereo Audio Level Meter
        meter_frame = QFrame()
        meter_frame.setObjectName("AudioMeterFrame")
        meter_l = QVBoxLayout(meter_frame)
        meter_l.setContentsMargins(1, 2, 1, 2)
        meter_l.setSpacing(0)
        self.audio_meter = AudioLevelMeterWidget()
        meter_l.addWidget(self.audio_meter, 1)
        tl_outer_h.addWidget(meter_frame)

        self.root_splitter.addWidget(self.tl_panel)
        self.root_splitter.setStretchFactor(0, 7)
        self.root_splitter.setStretchFactor(1, 3)
        self.root_splitter.setSizes([600, 260])

        # Permanent low-contrast hardware telemetry in status bar (attribute `hw_lbl` retained)
        gpu_short = self.ai_pipeline.hw.gpu_name
        if len(gpu_short) > 42:
            gpu_short = gpu_short[:39] + "..."
        self.hw_lbl = QLabel(gpu_short)
        self.hw_lbl.setToolTip(self.ai_pipeline.hw.gpu_name)
        self.hw_lbl.setStyleSheet(f"color: {StudioColors.TEXT_MUTED}; padding: 0 6px; font-size: 11px;")
        self.statusBar().addPermanentWidget(self.hw_lbl)

        self._build_menu_bar()
        self._retranslate_ui()
        self._sync_style_controls_from_project()
        self._refresh_views()

    def _on_upper_splitter_moved(self, _pos: int, _index: int) -> None:
        if not getattr(self, "_in_resize_adjust", False):
            self._user_resized_upper_splitter = True

    def _compute_responsive_upper_splitter_sizes(
        self,
        total_w: Optional[int] = None,
        total_h: Optional[int] = None,
    ) -> List[int]:
        """Compute balanced `[left, center, right]` widths eliminating excess horizontal video pillarbox whitespace."""
        uw = int(total_w if total_w is not None else max(self.upper_splitter.width(), self.width() - 12))
        uw = max(860, uw)
        uh = int(total_h if total_h is not None else max(self.upper_splitter.height(), int(self.height() * 0.68)))
        uh = max(340, uh)

        if uw < 1200:
            left_w = min(270, max(225, int(uw * 0.235)))
            right_w = min(295, max(245, int(uw * 0.255)))
            center_w = max(450, uw - left_w - right_w - 16)
            return [left_w, center_w, right_w]

        tp_visible = (
            not self.teleprompter_frame.isHidden()
            if hasattr(self, "teleprompter_frame") and self.teleprompter_frame is not None
            else True
        )
        overhead = 114 + (64 if tp_visible else 0)
        preview_h = max(220, uh - overhead)

        style = (self.project or {}).get("style_preset") or {}
        try:
            ref_w = max(1, int(style.get("video_width", 1920) or 1920))
            ref_h = max(1, int(style.get("video_height", 1080) or 1080))
        except Exception:
            ref_w, ref_h = 1920, 1080
        aspect = max(0.5625, min(2.2, ref_w / float(ref_h)))

        if aspect >= 1.15:
            ideal_center = int(round(preview_h * aspect)) + 24
        else:
            # Portrait/square videos still keep comfortable room for header & transport controls
            ideal_center = max(500, int(round(preview_h * max(aspect, 1.0))) + 36)

        min_center = max(480, int(round(uw * 0.40)))
        max_center = max(min_center, int(round(uw * 0.49)))
        center_w = max(min_center, min(max_center, ideal_center))

        side_avail = max(470, uw - center_w - 12)
        min_left = 348 if uw >= 1400 else 235
        left_w = max(min_left, int(round(side_avail * 0.485)))
        right_w = max(255, side_avail - left_w)
        if uw >= 1400 and left_w + center_w + right_w > uw - 12:
            center_w = max(min_center, uw - 12 - left_w - right_w)
        return [left_w, center_w, right_w]

    def _apply_responsive_upper_splitter(self, *, force: bool = False) -> None:
        if (
            getattr(self, "_in_resize_adjust", False)
            or getattr(self, "_is_stage_maximized", False)
            or not hasattr(self, "left_dock_tabs")
            or not hasattr(self, "inspector_tabs")
            or not hasattr(self, "upper_splitter")
            or not self.left_dock_tabs.isVisible()
            or not self.inspector_tabs.isVisible()
        ):
            return
        cur_size = (int(self.width()), int(self.height()))
        prev_size = getattr(self, "_last_layout_window_size", None)
        if not force and prev_size is not None:
            dw = abs(cur_size[0] - prev_size[0])
            if self._user_resized_upper_splitter and dw < 120 and cur_size[0] >= 1200:
                return
        self._in_resize_adjust = True
        try:
            target = self._compute_responsive_upper_splitter_sizes()
            cur = self.upper_splitter.sizes()
            if len(cur) != 3 or any(abs(a - b) > 4 for a, b in zip(cur, target)):
                self.upper_splitter.setSizes(target)
            self._last_layout_window_size = cur_size
        finally:
            self._in_resize_adjust = False

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        from app.ui.theme import apply_windows_taskbar_icon
        QTimer.singleShot(0, lambda: (not self._is_closed) and (apply_windows_taskbar_icon(self), self._apply_responsive_upper_splitter(force=not self._user_resized_upper_splitter)))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_responsive_upper_splitter(force=False)
        self._sync_timeline_scrollbar()

    # --- Menu Bar & Top Navigation / Panel Switching ---

    def _build_menu_bar(self) -> None:
        """Creates the Premiere Pro style 8-menu workstation Menu Bar."""
        mb = self.menuBar()
        mb.clear()

        # 1. File Menu
        self.menu_file = mb.addMenu("")
        self.act_new.setShortcut(QKeySequence.StandardKey.New)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_import_audio = QAction(self)
        self.act_import_audio.setShortcut(QKeySequence("Ctrl+I"))
        self.act_import_audio.triggered.connect(self._browse_audio)
        self.act_import_lyrics = QAction(self)
        self.act_import_lyrics.triggered.connect(self._import_lyrics_txt)
        self.act_import_srt = QAction(self)
        self.act_import_srt.triggered.connect(self._import_lyrics_srt)

        self.act_export_video = QAction(self)
        self.act_export_video.setShortcut(QKeySequence("Ctrl+M"))
        self.act_export_video.triggered.connect(self._focus_export_workflow)
        self.act_export_ass = QAction(self)
        self.act_export_ass.triggered.connect(self._export_ass)
        self.act_export_srt = QAction(self)
        self.act_export_srt.triggered.connect(self._export_srt)
        self.act_export_lrc = QAction(self)
        self.act_export_lrc.triggered.connect(self._export_lrc)
        self.act_export_elrc = QAction(self)
        self.act_export_elrc.triggered.connect(self._export_elrc)
        self.act_export_kpack = QAction(self)
        self.act_export_kpack.triggered.connect(lambda _=False: self._export_kpack_dialog())
        self.act_import_kpack = QAction(self)
        self.act_import_kpack.triggered.connect(lambda _=False: self._import_kpack_dialog())

        self.act_project_settings.setIcon(make_project_settings_icon())
        self.act_project_settings.setMenuRole(QAction.MenuRole.NoRole)
        self.act_settings.setIcon(make_settings_icon())
        self.act_settings.setShortcut(QKeySequence.StandardKey.Preferences)
        self.act_settings.setMenuRole(QAction.MenuRole.PreferencesRole)
        self.act_quit = QAction(self)
        self.act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        self.act_quit.setMenuRole(QAction.MenuRole.QuitRole)
        self.act_quit.triggered.connect(self.close)

        self.menu_file.addAction(self.act_new)
        self.menu_file.addAction(self.act_open)
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.act_save)
        self.menu_file.addAction(self.act_save_as)
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.act_import_audio)
        self.menu_file.addAction(self.act_import_video)
        self.menu_file.addAction(self.act_import_lyrics)
        self.menu_file.addAction(self.act_import_srt)
        self.menu_export_sub = self.menu_file.addMenu("")
        self.menu_export_sub.addAction(self.act_export_video)
        self.menu_export_sub.addSeparator()
        self.menu_export_sub.addAction(self.act_export_ass)
        self.menu_export_sub.addAction(self.act_export_srt)
        self.menu_export_sub.addAction(self.act_export_lrc)
        self.menu_export_sub.addAction(self.act_export_elrc)
        self.menu_export_sub.addSeparator()
        self.menu_export_sub.addAction(self.act_export_kpack)
        self.menu_export_sub.addAction(self.act_import_kpack)
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.act_project_settings)
        self.menu_file.addAction(self.act_settings)
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.act_quit)

        # 2. Edit Menu
        self.menu_edit = mb.addMenu("")
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.act_split_tok = QAction(self)
        self.act_split_tok.triggered.connect(lambda: self.timeline_widget.split_selected_token())
        self.act_merge_tok = QAction(self)
        self.act_merge_tok.triggered.connect(lambda: self.timeline_widget.merge_selected_token_with_next())
        self.act_verify_tok = QAction(self)
        self.act_verify_tok.triggered.connect(lambda: self.timeline_widget.verify_selected_token())
        self.act_nudge_tok_left = QAction(self)
        self.act_nudge_tok_left.triggered.connect(lambda: self._nudge_selected(-20, edge="both"))
        self.act_nudge_tok_right = QAction(self)
        self.act_nudge_tok_right.triggered.connect(lambda: self._nudge_selected(20, edge="both"))
        self.act_shift_line_left = QAction(self)
        self.act_shift_line_left.triggered.connect(lambda: self.timeline_widget.nudge_selected_line(-50))
        self.act_shift_line_right = QAction(self)
        self.act_shift_line_right.triggered.connect(lambda: self.timeline_widget.nudge_selected_line(50))

        self.act_select_all_tl = QAction(self)
        self.act_select_all_tl.triggered.connect(lambda: self._select_all_timeline_subtitles())
        self.act_clear_sel_tl = QAction(self)
        self.act_clear_sel_tl.triggered.connect(lambda: self.timeline_widget.clear_multi_selection())

        self.menu_edit.addAction(self.act_undo)
        self.menu_edit.addAction(self.act_redo)
        self.menu_edit.addSeparator()
        self.menu_edit.addAction(self.act_select_all_tl)
        self.menu_edit.addAction(self.act_clear_sel_tl)
        self.menu_edit.addSeparator()
        self.menu_edit.addAction(self.act_split_tok)
        self.menu_edit.addAction(self.act_merge_tok)
        self.menu_edit.addAction(self.act_verify_tok)
        self.menu_edit.addSeparator()
        self.menu_edit.addAction(self.act_nudge_tok_left)
        self.menu_edit.addAction(self.act_nudge_tok_right)
        self.menu_edit.addAction(self.act_shift_line_left)
        self.menu_edit.addAction(self.act_shift_line_right)
        self.menu_edit.addSeparator()
        self.menu_edit.addAction(self.act_shortcuts)

        # 3. Lyrics Menu
        self.menu_lyrics = mb.addMenu("")
        self.act_load_lyrics = QAction(self)
        self.act_load_lyrics.triggered.connect(
            lambda _=False: self.load_raw_lyrics_to_project(preserve_existing_times=True)
        )
        self.act_add_line = QAction(self)
        self.act_add_line.triggered.connect(self._insert_lyric_line)
        self.act_del_line = QAction(self)
        self.act_del_line.triggered.connect(self._delete_selected_lyric_line)
        self.act_convert_hans = QAction(self)
        self.act_convert_hans.triggered.connect(lambda: self._convert_lyrics_script("zh-hans"))
        self.act_convert_hant = QAction(self)
        self.act_convert_hant.triggered.connect(lambda: self._convert_lyrics_script("zh-hant"))
        self.act_ai_align = QAction(self)
        self.act_ai_align.triggered.connect(lambda _=False: self._run_ai_align(wait=False))
        self.act_ai_align_line = QAction(self)
        self.act_ai_align_line.triggered.connect(lambda _=False: self._run_ai_align_selected_line(wait=False))
        self.act_ai_asr = QAction(self)
        self.act_ai_asr.triggered.connect(lambda _=False: self._run_ai_asr(confirm_protect=True, wait=False))
        self.act_cancel_ai = QAction(self)
        self.act_cancel_ai.triggered.connect(self._cancel_ai_task)
        self.act_tap_mode = QAction(self)
        self.act_tap_mode.setCheckable(True)
        self.act_tap_mode.toggled.connect(self.btn_tap_mode.setChecked)
        self.btn_tap_mode.toggled.connect(self.act_tap_mode.setChecked)
        self.act_tap_line = QAction(self)
        self.act_tap_line.triggered.connect(self._start_line_tap_with_lead_in)
        self.act_tap_rest = QAction(self)
        self.act_tap_rest.triggered.connect(self._on_tap_rest_or_end)
        self.act_tap_back = QAction(self)
        self.act_tap_back.triggered.connect(self._on_tap_step_back)
        self.act_auto_link_line = QAction(self)
        self.act_auto_link_line.setCheckable(True)
        self.act_auto_link_line.setChecked(bool(self.tap_controller.state.auto_link_line))
        self.act_auto_link_line.toggled.connect(self._on_auto_link_line_toggled)
        self.act_ai_auto_link_line = QAction(self)
        self.act_ai_auto_link_line.setCheckable(True)
        self.act_ai_auto_link_line.setChecked(bool(self._ai_auto_link_line))
        self.act_ai_auto_link_line.toggled.connect(self._on_ai_auto_link_line_toggled)
        self.act_tap_countdown = QAction(self)
        self.act_tap_countdown.setCheckable(True)
        self.act_tap_countdown.setChecked(bool(self._tap_countdown_enabled))
        self.act_tap_countdown.toggled.connect(self._on_tap_countdown_toggled)
        self.act_next_review = QAction(self)
        self.act_next_review.triggered.connect(lambda: self._jump_next_review(False))
        self.act_prev_review = QAction(self)
        self.act_prev_review.triggered.connect(lambda: self._jump_next_review(True))

        self.menu_lyrics.addAction(self.act_load_lyrics)
        self.menu_lyrics.addAction(self.act_add_line)
        self.menu_lyrics.addAction(self.act_del_line)
        self.menu_lyrics.addSeparator()
        self.menu_lyrics.addAction(self.act_convert_hans)
        self.menu_lyrics.addAction(self.act_convert_hant)
        self.menu_lyrics.addSeparator()
        self.menu_lyrics.addAction(self.act_ai_align)
        self.menu_lyrics.addAction(self.act_ai_align_line)
        self.menu_lyrics.addAction(self.act_ai_asr)
        self.menu_lyrics.addAction(self.act_ai_auto_link_line)
        self.menu_lyrics.addAction(self.act_cancel_ai)
        self.menu_lyrics.addSeparator()
        self.menu_lyrics.addAction(self.act_tap_mode)
        self.menu_lyrics.addAction(self.act_tap_line)
        self.menu_lyrics.addAction(self.act_tap_rest)
        self.menu_lyrics.addAction(self.act_tap_back)
        self.menu_lyrics.addAction(self.act_auto_link_line)
        self.menu_lyrics.addAction(self.act_tap_countdown)
        self.menu_lyrics.addSeparator()
        self.menu_lyrics.addAction(self.act_next_review)
        self.menu_lyrics.addAction(self.act_prev_review)

        # 4. Timeline Menu
        self.menu_timeline = mb.addMenu("")
        self.act_play_pause = QAction(self)
        self.act_play_pause.triggered.connect(self._toggle_play)
        self.act_rewind = QAction(self)
        self.act_rewind.triggered.connect(lambda: self._seek_ms(0))

        self.menu_speed_sub = self.menu_timeline.addMenu("")
        self._menu_speed_widget_action = QWidgetAction(self.menu_speed_sub)
        menu_speed_wrap = QWidget(self.menu_speed_sub)
        menu_speed_l = QHBoxLayout(menu_speed_wrap)
        menu_speed_l.setContentsMargins(10, 6, 10, 6)
        menu_speed_l.setSpacing(8)
        self.lbl_menu_speed_title = QLabel()
        self.menu_speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.menu_speed_slider.setRange(50, 150)
        self.menu_speed_slider.setSingleStep(5)
        self.menu_speed_slider.setPageStep(10)
        self.menu_speed_slider.setValue(100)
        self.menu_speed_slider.setFixedWidth(128)
        self.menu_speed_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.menu_speed_slider.valueChanged.connect(self._on_menu_speed_slider_changed)
        self.menu_speed_slider.sliderReleased.connect(self._on_speed_slider_released)
        self.lbl_menu_speed_val = QLabel("1.00x")
        self.lbl_menu_speed_val.setFixedWidth(40)
        self.lbl_menu_speed_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        menu_speed_l.addWidget(self.lbl_menu_speed_title)
        menu_speed_l.addWidget(self.menu_speed_slider)
        menu_speed_l.addWidget(self.lbl_menu_speed_val)
        self._menu_speed_widget_action.setDefaultWidget(menu_speed_wrap)
        self.menu_speed_sub.addAction(self._menu_speed_widget_action)
        self.menu_speed_sub.addSeparator()

        self._speed_action_group = QActionGroup(self)
        self._speed_action_group.setExclusive(True)
        self._speed_actions: Dict[float, QAction] = {}
        for rate in (0.5, 0.75, 1.0, 1.25, 1.5):
            sa = QAction(self)
            sa.setCheckable(True)
            sa.setChecked(abs(rate - 1.0) < 0.01)
            sa.triggered.connect(lambda _chk=False, r=rate: self.set_playback_speed(r))
            self._speed_action_group.addAction(sa)
            self.menu_speed_sub.addAction(sa)
            self._speed_actions[rate] = sa

        self.act_loop_in = QAction(self)
        self.act_loop_in.triggered.connect(lambda: self._mark_loop_bound(True))
        self.act_loop_out = QAction(self)
        self.act_loop_out.triggered.connect(lambda: self._mark_loop_bound(False))
        self.act_clear_loop = QAction(self)
        self.act_clear_loop.triggered.connect(lambda: self._clear_in_out_range())
        self.act_auto_loop = QAction(self)
        self.act_auto_loop.setCheckable(True)
        self.act_auto_loop.setChecked(self.chk_auto_loop.isChecked())
        self.act_auto_loop.toggled.connect(self.chk_auto_loop.setChecked)
        self.chk_auto_loop.toggled.connect(self.act_auto_loop.setChecked)

        self.act_beat_grid = QAction(self)
        self.act_beat_grid.setCheckable(True)
        self.act_beat_grid.setChecked(self.chk_beat_grid.isChecked())
        self.act_beat_grid.toggled.connect(self.chk_beat_grid.setChecked)
        self.chk_beat_grid.toggled.connect(self.act_beat_grid.setChecked)

        self.act_snap_beat = QAction(self)
        self.act_snap_beat.setCheckable(True)
        self.act_snap_beat.setChecked(self.chk_snap_beat.isChecked())
        self.act_snap_beat.toggled.connect(self.chk_snap_beat.setChecked)
        self.chk_snap_beat.toggled.connect(self.act_snap_beat.setChecked)

        self.menu_tl_view_sub = self.menu_timeline.addMenu("")
        self._tl_view_action_group = QActionGroup(self)
        self._tl_view_action_group.setExclusive(True)
        self._tl_view_actions: Dict[str, QAction] = {}
        for idx_v, vkey in enumerate(("waveform_and_mel", "waveform", "mel")):
            va = QAction(self)
            va.setCheckable(True)
            va.setChecked(idx_v == 0)
            va.triggered.connect(
                lambda _chk=False, vk=vkey: self.tl_view_combo.setCurrentIndex(
                    max(0, self.tl_view_combo.findData(vk))
                )
            )
            self._tl_view_action_group.addAction(va)
            self.menu_tl_view_sub.addAction(va)
            self._tl_view_actions[vkey] = va

        self.menu_wf_src_sub = self.menu_timeline.addMenu("")
        self._wf_src_action_group = QActionGroup(self)
        self._wf_src_action_group.setExclusive(True)
        self._wf_src_actions: Dict[str, QAction] = {}
        for idx_w, wkey in enumerate(("vocal", "mix", "overlay_both")):
            wa = QAction(self)
            wa.setCheckable(True)
            wa.setChecked(idx_w == 0)
            wa.triggered.connect(
                lambda _chk=False, wk=wkey: self.wf_source_combo.setCurrentIndex(
                    max(0, self.wf_source_combo.findData(wk))
                )
            )
            self._wf_src_action_group.addAction(wa)
            self.menu_wf_src_sub.addAction(wa)
            self._wf_src_actions[wkey] = wa

        self.menu_tl_tracks_sub = self.menu_timeline.addMenu("")
        for trk in ("video", "audio", "lines", "words"):
            self.menu_tl_tracks_sub.addAction(self._tl_track_actions[trk])

        self.act_zoom_in = QAction(self)
        self.act_zoom_in.triggered.connect(lambda: self.timeline_widget.set_zoom(self.timeline_widget.px_per_sec * 1.25))
        self.act_zoom_out = QAction(self)
        self.act_zoom_out.triggered.connect(lambda: self.timeline_widget.set_zoom(self.timeline_widget.px_per_sec * 0.8))
        self.act_zoom_fit = QAction(self)
        self.act_zoom_fit.triggered.connect(self.timeline_widget.zoom_to_fit)

        self.menu_timeline.insertAction(self.menu_speed_sub.menuAction(), self.act_play_pause)
        self.menu_timeline.insertAction(self.menu_speed_sub.menuAction(), self.act_rewind)
        self.menu_timeline.insertSeparator(self.menu_speed_sub.menuAction())
        self.menu_timeline.addSeparator()
        self.menu_timeline.addAction(self.act_loop_in)
        self.menu_timeline.addAction(self.act_loop_out)
        self.menu_timeline.addAction(self.act_clear_loop)
        self.menu_timeline.addAction(self.act_auto_loop)
        self.menu_timeline.addSeparator()
        self.menu_timeline.addAction(self.act_beat_grid)
        self.menu_timeline.addAction(self.act_snap_beat)
        self.menu_timeline.addSeparator()
        self.menu_timeline.addAction(self.act_zoom_in)
        self.menu_timeline.addAction(self.act_zoom_out)
        self.menu_timeline.addAction(self.act_zoom_fit)

        # 5. Markers Menu
        self.menu_markers = mb.addMenu("")
        self.act_add_marker = QAction(self)
        self.act_add_marker.triggered.connect(lambda: self.timeline_widget.add_marker())
        self.act_remove_marker = QAction(self)
        self.act_remove_marker.triggered.connect(lambda: self.timeline_widget.remove_nearest_marker())
        self.act_next_marker = QAction(self)
        self.act_next_marker.triggered.connect(lambda: self.timeline_widget.jump_to_next_marker(False))
        self.act_prev_marker = QAction(self)
        self.act_prev_marker.triggered.connect(lambda: self.timeline_widget.jump_to_next_marker(True))
        self.act_clear_markers = QAction(self)
        self.act_clear_markers.triggered.connect(self.timeline_widget.clear_markers)

        self.menu_markers.addAction(self.act_add_marker)
        self.menu_markers.addAction(self.act_remove_marker)
        self.menu_markers.addSeparator()
        self.menu_markers.addAction(self.act_next_marker)
        self.menu_markers.addAction(self.act_prev_marker)
        self.menu_markers.addSeparator()
        self.menu_markers.addAction(self.act_clear_markers)

        # 6. Style Menu
        self.menu_style = mb.addMenu("")
        self.act_apply_line_style = QAction(self)
        self.act_apply_line_style.triggered.connect(lambda: self._apply_style_to_selected_line())
        self.act_apply_global_style = QAction(self)
        self.act_apply_global_style.triggered.connect(lambda: self._apply_style_globally())
        self.act_save_preset = QAction(self)
        self.act_save_preset.triggered.connect(lambda: self._save_custom_preset())
        self.act_dup_preset = QAction(self)
        self.act_dup_preset.triggered.connect(lambda: self._duplicate_custom_preset())
        self.act_del_preset = QAction(self)
        self.act_del_preset.triggered.connect(lambda: self._delete_selected_custom_preset())
        self.act_export_kstyle = QAction(self)
        self.act_export_kstyle.triggered.connect(lambda: self._export_style_template())
        self.act_import_kstyle = QAction(self)
        self.act_import_kstyle.triggered.connect(lambda: self._import_style_template())
        self.act_checker = QAction(self)
        self.act_checker.setCheckable(True)
        self.act_checker.setChecked(self.chk_checker.isChecked())
        self.act_checker.toggled.connect(self.chk_checker.setChecked)
        self.chk_checker.toggled.connect(self.act_checker.setChecked)
        self.act_safe_guide = QAction(self)
        self.act_safe_guide.setCheckable(True)
        self.act_safe_guide.setChecked(self.chk_safe_guide.isChecked())
        self.act_safe_guide.toggled.connect(self.chk_safe_guide.setChecked)
        self.chk_safe_guide.toggled.connect(self.act_safe_guide.setChecked)

        self.menu_style.addAction(self.act_apply_line_style)
        self.menu_style.addAction(self.act_apply_global_style)
        self.menu_style.addSeparator()
        self.menu_style.addAction(self.act_save_preset)
        self.menu_style.addAction(self.act_dup_preset)
        self.menu_style.addAction(self.act_del_preset)
        self.menu_style.addSeparator()
        self.menu_style.addAction(self.act_export_kstyle)
        self.menu_style.addAction(self.act_import_kstyle)
        self.menu_style.addSeparator()
        self.menu_style.addAction(self.act_checker)
        self.menu_style.addAction(self.act_safe_guide)

        # 7. Window Menu
        self.menu_window = mb.addMenu("")
        self.menu_workspaces_sub = self.menu_window.addMenu("")
        self._ws_menu_actions: Dict[str, QAction] = {}
        for ws_key in ("media", "lyrics", "ai", "style", "export"):
            wa = QAction(self)
            wa.triggered.connect(lambda _chk=False, k=ws_key: self._switch_workflow(k))
            self.menu_workspaces_sub.addAction(wa)
            self._ws_menu_actions[ws_key] = wa

        self.act_view_left_panel = QAction(self)
        self.act_view_left_panel.setCheckable(True)
        self.act_view_left_panel.setChecked(True)
        self.act_view_left_panel.toggled.connect(self._on_toggle_left_panel)

        self.act_view_right_panel = QAction(self)
        self.act_view_right_panel.setCheckable(True)
        self.act_view_right_panel.setChecked(True)
        self.act_view_right_panel.toggled.connect(self._on_toggle_right_panel)

        self.act_view_timeline = QAction(self)
        self.act_view_timeline.setCheckable(True)
        self.act_view_timeline.setChecked(True)
        self.act_view_timeline.toggled.connect(self._on_toggle_timeline_panel)

        self.act_view_teleprompter = QAction(self)
        self.act_view_teleprompter.setCheckable(True)
        self.act_view_teleprompter.setChecked(True)
        self.act_view_teleprompter.toggled.connect(self._on_toggle_teleprompter)

        self.act_reset_layout = QAction(self)
        self.act_reset_layout.triggered.connect(self._reset_workspace_layout)

        self.act_console_log = QAction(self)
        self.act_console_log.setIcon(make_console_log_icon())
        self.act_console_log.setMenuRole(QAction.MenuRole.NoRole)
        self.act_console_log.triggered.connect(self._open_console_log_dialog)

        self.menu_window.addSeparator()
        self.menu_window.addAction(self.act_view_left_panel)
        self.menu_window.addAction(self.act_view_right_panel)
        self.menu_window.addAction(self.act_view_timeline)
        self.menu_window.addAction(self.act_view_teleprompter)
        self.menu_window.addSeparator()
        self.menu_window.addAction(self.act_reset_layout)
        self.menu_window.addAction(self.act_maximize_stage)
        self.menu_window.addAction(self.act_fullscreen)
        self.menu_window.addSeparator()
        self.menu_window.addAction(self.act_models)
        self.menu_window.addAction(self.act_console_log)

        # 8. Help Menu
        self.menu_help = mb.addMenu("")
        self.act_about = QAction(self)
        self.act_about.setMenuRole(QAction.MenuRole.AboutRole)
        self.act_about.triggered.connect(lambda: SettingsDialog(self, self, initial_page="about").exec())
        self.menu_help.addAction(self.act_shortcuts)
        self.menu_help.addAction(self.act_console_log)
        self.menu_help.addSeparator()
        self.menu_help.addAction(self.act_about)

    def _on_tl_view_combo_changed(self) -> None:
        vmode = self.tl_view_combo.currentData()
        self.timeline_widget.set_view_mode(vmode)
        if hasattr(self, "_tl_view_actions") and vmode in self._tl_view_actions:
            self._tl_view_actions[vmode].setChecked(True)

    def _on_wf_source_combo_changed(self) -> None:
        wsrc = self.wf_source_combo.currentData()
        self.timeline_widget.set_waveform_source(wsrc)
        if hasattr(self, "_wf_src_actions") and wsrc in self._wf_src_actions:
            self._wf_src_actions[wsrc].setChecked(True)

    def _on_toggle_timeline_panel(self, checked: bool) -> None:
        if hasattr(self, "tl_panel") and self.tl_panel is not None:
            self.tl_panel.setVisible(bool(checked))
        self._sync_panel_toggle_state()

    def _on_toggle_teleprompter(self, checked: bool) -> None:
        self._teleprompter_requested_visible = bool(checked)
        self._pm_sync_timing_visibility()
        self._sync_panel_toggle_state()

    def _on_stage_scrub_changed(self, value: int) -> None:
        if hasattr(self, "stage_scrub_slider") and self.stage_scrub_slider.isSliderDown():
            self._seek_ms(int(value))

    def _reset_workspace_layout(self) -> None:
        if self._is_stage_maximized:
            self._toggle_stage_maximize(False)
        self.left_dock_tabs.setVisible(True)
        self.inspector_tabs.setVisible(True)
        if hasattr(self, "tl_panel") and self.tl_panel is not None:
            self.tl_panel.setVisible(True)
        self._teleprompter_requested_visible = True
        self._pm_sync_timing_visibility()
        self._user_resized_upper_splitter = False
        self._apply_responsive_upper_splitter(force=True)
        root_h = max(600, self.root_splitter.height() or int(self.height() * 0.92))
        self.root_splitter.setSizes([int(root_h * 0.7), int(root_h * 0.3)])
        self._sync_panel_toggle_state()

    def _sync_panel_toggle_state(self) -> None:
        left_open = not self.left_dock_tabs.isHidden()
        right_open = not self.inspector_tabs.isHidden()
        tl_open = not self.tl_panel.isHidden() if hasattr(self, "tl_panel") and self.tl_panel is not None else True
        tp_open = bool(getattr(self, "_teleprompter_requested_visible", True))
        self.btn_toggle_left.setChecked(left_open)
        self.btn_toggle_right.setChecked(right_open)
        if hasattr(self, "btn_toggle_teleprompter"):
            self.btn_toggle_teleprompter.blockSignals(True)
            self.btn_toggle_teleprompter.setChecked(tp_open)
            self.btn_toggle_teleprompter.blockSignals(False)
        for act, val in (
            (getattr(self, "act_view_left_panel", None), left_open),
            (getattr(self, "act_view_right_panel", None), right_open),
            (getattr(self, "act_view_timeline", None), tl_open),
            (getattr(self, "act_view_teleprompter", None), tp_open),
        ):
            if act is not None:
                act.blockSignals(True)
                act.setChecked(val)
                act.blockSignals(False)
        any_maximized = bool(self._maximized_panel is not None or self._is_stage_maximized)
        if hasattr(self, "btn_reopen_left"):
            self.btn_reopen_left.setVisible(not left_open and not any_maximized)
        if hasattr(self, "btn_reopen_right"):
            self.btn_reopen_right.setVisible(not right_open and not any_maximized)

    def _on_toggle_left_panel(self, checked: bool) -> None:
        self.left_dock_tabs.setVisible(checked)
        self._sync_panel_toggle_state()

    def _on_toggle_right_panel(self, checked: bool) -> None:
        self.inspector_tabs.setVisible(checked)
        self._sync_panel_toggle_state()

    def _on_left_tab_changed(self, idx: int) -> None:
        return

    def _on_inspector_tab_changed(self, idx: int) -> None:
        return

    def _switch_workflow(self, stage: str) -> None:
        alias_map = {"sync": "media", "effects": "style"}
        ws = alias_map.get(stage, stage)
        if self._maximized_panel is not None or self._is_stage_maximized:
            self._toggle_stage_maximize(False)
        self._active_workspace = ws

        if ws == "media":
            self.left_dock_tabs.setVisible(True)
            self.btn_toggle_left.setChecked(True)
            self.left_dock_tabs.setCurrentIndex(0)
        elif ws == "ai":
            self.left_dock_tabs.setVisible(True)
            self.btn_toggle_left.setChecked(True)
            ai_idx = 2 if self.left_dock_tabs.count() >= 3 else 0
            self.left_dock_tabs.setCurrentIndex(ai_idx)
        elif ws == "lyrics":
            self.left_dock_tabs.setVisible(True)
            self.btn_toggle_left.setChecked(True)
            self.left_dock_tabs.setCurrentIndex(1)
        elif ws == "timeline":
            self.left_dock_tabs.setVisible(True)
            self.btn_toggle_left.setChecked(True)
            self.left_dock_tabs.setCurrentIndex(1)
            if hasattr(self, "tl_panel") and self.tl_panel is not None:
                self.tl_panel.setVisible(True)
                total_h = max(600, self.root_splitter.height())
                tl_h = max(320, int(total_h * 0.44))
                self.root_splitter.setSizes([max(260, total_h - tl_h), tl_h])
        elif ws == "style":
            self.inspector_tabs.setVisible(True)
            self.btn_toggle_right.setChecked(True)
            self.inspector_tabs.setCurrentIndex(0)
        elif ws == "export":
            self.inspector_tabs.setVisible(True)
            self.btn_toggle_right.setChecked(True)
            self.inspector_tabs.setCurrentIndex(1)
        self._sync_panel_toggle_state()

    def _on_preview_empty_action(self, action_id: str) -> None:
        if action_id == "import_media":
            self._switch_workflow("sync")
            self._browse_audio()
        elif action_id == "import_lyrics":
            self._switch_workflow("sync")
            self._import_lyrics_txt()
        elif action_id == "auto_transcribe":
            self._switch_workflow("sync")
            self._run_ai_asr(confirm_protect=False, wait=False)
        elif action_id == "ai_align":
            self._switch_workflow("sync")
            self._run_ai_align(wait=False)
        elif action_id == "load_manual_tap":
            if self.load_raw_lyrics_to_project(preserve_existing_times=False):
                self._switch_workflow("lyrics")

    def _open_settings_dialog(self) -> None:
        dlg = SettingsDialog(self, self)
        dlg.exec()

    # --- Left Panel Tabs: 1) Media & Lyrics, 2) Lyrics Table ---

    def _build_ai_studio_tab(self) -> QWidget:
        return self._build_media_workbench()

    def _build_lyrics_sheet_tab(self) -> QWidget:
        """Premiere Pro Text/Captions style Lyrics Editor: 2-row compact header, 2-line cards, sticky progress footer."""
        w = QWidget()
        w.setMinimumWidth(0)
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._lyrics_filter_mode = "all"
        self._lyrics_counts = (0, 0, 0, 0)

        # Hidden compatibility controls retained for existing keyboard / script / edit callers
        self.btn_convert_hans = QPushButton(self)
        self.btn_convert_hans.hide()
        self.btn_convert_hans.clicked.connect(lambda: self._convert_lyrics_script("zh-hans"))
        self.btn_convert_hant = QPushButton(self)
        self.btn_convert_hant.hide()
        self.btn_convert_hant.clicked.connect(lambda: self._convert_lyrics_script("zh-hant"))
        self.lbl_sheet_edit = QLabel(self)
        self.lbl_sheet_edit.hide()
        self.ed_sheet_line_text = QLineEdit(self)
        self.ed_sheet_line_text.hide()
        self.ed_sheet_line_text.returnPressed.connect(self._apply_sheet_line_text_edit)
        self.btn_sheet_apply = QPushButton(self)
        self.btn_sheet_apply.hide()
        self.btn_sheet_apply.clicked.connect(self._apply_sheet_line_text_edit)

        # Row 1: Primary Action Toolbar (height 36px, #18181B bg, padding 0 10px)
        self.lyrics_toolbar = QFrame()
        self.lyrics_toolbar.setObjectName("LyricsHeaderToolbar")
        self.lyrics_toolbar.setFixedHeight(36)
        tb_l = QHBoxLayout(self.lyrics_toolbar)
        tb_l.setContentsMargins(10, 0, 10, 0)
        tb_l.setSpacing(6)

        self.btn_line_tap = QPushButton()
        self.btn_line_tap.setObjectName("PrimaryBtn")
        self.btn_line_tap.setFixedHeight(26)
        self.btn_line_tap.setMinimumWidth(0)
        self.btn_line_tap.setIcon(make_transport_icon("play_sm"))
        self.btn_line_tap.setIconSize(QSize(11, 11))
        self.btn_line_tap.setStyleSheet("padding: 0px 10px;")
        self.btn_line_tap.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_line_tap.clicked.connect(self._start_line_tap_with_lead_in)

        self.btn_next_flag = QPushButton()
        self.btn_next_flag.setObjectName("LyricsSecondaryBtn")
        self.btn_next_flag.setFixedHeight(26)
        self.btn_next_flag.setMinimumWidth(0)
        self.btn_next_flag.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_next_flag.clicked.connect(lambda _=False: self._jump_next_review(False))

        tb_l.addWidget(self.btn_line_tap, 0)
        tb_l.addWidget(self.btn_next_flag, 0)
        tb_l.addStretch(1)

        def _make_tb_icon_btn(icon_kind: str) -> QPushButton:
            b = QPushButton()
            b.setObjectName("InspectorIconBtn")
            b.setFixedSize(28, 28)
            b.setIcon(make_transport_icon(icon_kind))
            b.setIconSize(QSize(14, 14))
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            return b

        self.btn_add_line = _make_tb_icon_btn("plus")
        self.btn_add_line.clicked.connect(self._insert_lyric_line)
        self.btn_del_line = _make_tb_icon_btn("trash")
        self.btn_del_line.clicked.connect(self._delete_selected_lyric_line)
        self.btn_sync_line_tracks = _make_tb_icon_btn("link_sync")
        self.btn_sync_line_tracks.clicked.connect(lambda _=False: self._open_propagate_line_dialog())
        self.btn_lyrics_more = _make_tb_icon_btn("more_dots")

        self.lyrics_more_menu = QMenu(self.btn_lyrics_more)
        self.act_menu_convert_hans = self.lyrics_more_menu.addAction("")
        self.act_menu_convert_hans.triggered.connect(lambda _=False: self._convert_lyrics_script("zh-hans"))
        self.act_menu_convert_hant = self.lyrics_more_menu.addAction("")
        self.act_menu_convert_hant.triggered.connect(lambda _=False: self._convert_lyrics_script("zh-hant"))
        self.btn_lyrics_more.clicked.connect(
            lambda _=False: self.lyrics_more_menu.exec(
                self.btn_lyrics_more.mapToGlobal(QPoint(0, self.btn_lyrics_more.height() + 2))
            )
        )

        icon_grp = QHBoxLayout()
        icon_grp.setContentsMargins(0, 0, 0, 0)
        icon_grp.setSpacing(4)
        icon_grp.addWidget(self.btn_add_line)
        icon_grp.addWidget(self.btn_del_line)
        icon_grp.addWidget(self.btn_sync_line_tracks)
        icon_grp.addWidget(self.btn_lyrics_more)
        tb_l.addLayout(icon_grp, 0)
        layout.addWidget(self.lyrics_toolbar, 0)

        # Row 2: Interactive Filter Pills & Search (height 32px, #18181B bg, padding 0 10px)
        self.lyrics_filter_bar = QFrame()
        self.lyrics_filter_bar.setObjectName("LyricsFilterBar")
        self.lyrics_filter_bar.setFixedHeight(32)
        fb_l = QHBoxLayout(self.lyrics_filter_bar)
        fb_l.setContentsMargins(10, 0, 10, 0)
        fb_l.setSpacing(4)

        self.lyrics_filter_group = QButtonGroup(self)
        self.lyrics_filter_group.setExclusive(True)
        self.btn_filter_all = QPushButton()
        self.btn_filter_pending = QPushButton()
        self.btn_filter_pending.setIcon(make_dot_icon("#F59E0B", 8))
        self.btn_filter_pending.setIconSize(QSize(8, 8))
        self.btn_filter_low = QPushButton()
        self.btn_filter_low.setIcon(make_dot_icon("#EF4444", 8))
        self.btn_filter_low.setIconSize(QSize(8, 8))

        for idx_f, (btn_f, f_key) in enumerate((
            (self.btn_filter_all, "all"),
            (self.btn_filter_pending, "pending"),
            (self.btn_filter_low, "low"),
        )):
            btn_f.setObjectName("LyricsFilterPill")
            btn_f.setCheckable(True)
            btn_f.setFixedHeight(22)
            btn_f.setMinimumWidth(0)
            btn_f.setCursor(Qt.CursorShape.PointingHandCursor)
            self.lyrics_filter_group.addButton(btn_f, idx_f)
            btn_f.clicked.connect(lambda _=False, fk=f_key: self._set_lyrics_filter_mode(fk))
            fb_l.addWidget(btn_f, 0)
        self.btn_filter_all.setChecked(True)

        self.ed_lyrics_search = QLineEdit()
        self.ed_lyrics_search.setObjectName("LyricsSearchInput")
        self.ed_lyrics_search.setFixedHeight(22)
        self.ed_lyrics_search.setMinimumWidth(48)
        self.ed_lyrics_search.setMaximumWidth(140)
        self.ed_lyrics_search.setClearButtonEnabled(True)
        self.ed_lyrics_search.textChanged.connect(lambda _t: self._refresh_lyrics_table())
        fb_l.addStretch(1)
        fb_l.addWidget(self.ed_lyrics_search, 1)
        layout.addWidget(self.lyrics_filter_bar, 0)

        # Two-Line Caption Cards List (replaces 6-column table cleanly)
        self.lyrics_list = CaptionListWidget()
        self.lyrics_table = self.lyrics_list
        self.lyrics_list.rowActivated.connect(self._on_lyrics_table_row_activated)
        self.lyrics_list.playLineRequested.connect(self._play_caption_line_by_id)
        self.lyrics_list.tapLineRequested.connect(self._tap_caption_line_by_id)
        self.lyrics_list.inlineEditCommitted.connect(self._on_caption_inline_edit_committed)
        layout.addWidget(self.lyrics_list, 1)

        # Minimal Sticky Progress Footer (height 28px)
        self.lyrics_footer = QFrame()
        self.lyrics_footer.setObjectName("LyricsStickyFooter")
        self.lyrics_footer.setFixedHeight(28)
        lf_l = QHBoxLayout(self.lyrics_footer)
        lf_l.setContentsMargins(12, 0, 12, 0)
        lf_l.setSpacing(8)

        self.lyrics_progress_bar = QProgressBar()
        self.lyrics_progress_bar.setObjectName("LyricsMiniProgress")
        self.lyrics_progress_bar.setRange(0, 100)
        self.lyrics_progress_bar.setValue(0)
        self.lyrics_progress_bar.setTextVisible(False)
        self.lyrics_progress_bar.setFixedSize(56, 4)

        self.lbl_conf_summary = QLabel()
        self.lbl_conf_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_conf_summary.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; "
            f"font-size: 11px; background: transparent;"
        )

        self.lbl_lyrics_shortcut_hint = QLabel()
        self.lbl_lyrics_shortcut_hint.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.lbl_lyrics_shortcut_hint.setStyleSheet(
            f"color: {StudioColors.TEXT_MUTED}; font-size: 11px; background: transparent;"
        )

        lf_l.addWidget(self.lyrics_progress_bar, 0)
        lf_l.addWidget(self.lbl_conf_summary, 1)
        lf_l.addWidget(self.lbl_lyrics_shortcut_hint, 0)
        layout.addWidget(self.lyrics_footer, 0)
        return w

    def _build_ai_sync_studio_tab(self) -> QWidget:
        """Dedicated NLE AI Lyrics Sync Studio: compact HW badge, 2-mode workflow, strict 92px grid & full-height QA queue."""
        w = QWidget()
        w.setMinimumWidth(0)
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._ai_studio_main_layout = layout

        self._ai_workflow_mode = "align"
        self._ai_queue_filter_mode = "all"
        self._ai_queue_counts = (0, 0, 0, 0, 0)

        # Top Fixed/Shrink-0 Container
        self.ai_top_container = QWidget()
        self.ai_top_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        top_l = QVBoxLayout(self.ai_top_container)
        top_l.setContentsMargins(10, 8, 10, 8)
        top_l.setSpacing(8)

        # 1) Compact Hardware Micro-Bar (height 24px, #232327)
        self.ai_hw_bar = QFrame()
        self.ai_hw_bar.setObjectName("AiHwMicroBar")
        self.ai_hw_bar.setFixedHeight(24)
        hw_l = QHBoxLayout(self.ai_hw_bar)
        hw_l.setContentsMargins(8, 0, 8, 0)
        hw_l.setSpacing(6)
        self.lbl_ai_hw_dot = QLabel()
        self.lbl_ai_hw_dot.setFixedSize(6, 6)
        self.lbl_ai_hw_info = QLabel()
        self.lbl_ai_hw_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_ai_hw_info.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; "
            f"font-size: 11px; background: transparent;"
        )
        hw_l.addWidget(self.lbl_ai_hw_dot, 0)
        hw_l.addWidget(self.lbl_ai_hw_info, 1)
        top_l.addWidget(self.ai_hw_bar)

        # 2) 2-Tab Segmented Control (Forced Alignment | Speech Transcription)
        self.ai_mode_track = QFrame()
        self.ai_mode_track.setObjectName("SegmentedTrack")
        self.ai_mode_track.setFixedHeight(30)
        am_l = QHBoxLayout(self.ai_mode_track)
        am_l.setContentsMargins(2, 2, 2, 2)
        am_l.setSpacing(2)
        self.ai_mode_group = QButtonGroup(self)
        self.ai_mode_group.setExclusive(True)
        self.btn_ai_mode_align = QPushButton()
        self.btn_ai_mode_transcribe = QPushButton()
        for idx_am, (btn_am, am_key) in enumerate((
            (self.btn_ai_mode_align, "align"),
            (self.btn_ai_mode_transcribe, "transcribe"),
        )):
            btn_am.setObjectName("SegmentedTabBtn")
            btn_am.setCheckable(True)
            btn_am.setMinimumWidth(0)
            btn_am.setFixedHeight(24)
            btn_am.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn_am.setCursor(Qt.CursorShape.PointingHandCursor)
            self.ai_mode_group.addButton(btn_am, idx_am)
            btn_am.clicked.connect(lambda _=False, mk=am_key: self._set_ai_workflow_mode(mk))
            am_l.addWidget(btn_am, 1)
        self.btn_ai_mode_align.setChecked(True)
        top_l.addWidget(self.ai_mode_track)

        # 3) Basic Settings Grid (strict 92px 1fr InspectorRows)
        self.ai_cfg_box = QWidget()
        af = QVBoxLayout(self.ai_cfg_box)
        af.setContentsMargins(0, 0, 0, 0)
        af.setSpacing(8)

        self.lbl_ai_lang = QLabel()
        self.ai_lang_combo = CompactComboBox()
        self.ai_lang_combo.addItem("", None)
        self.ai_lang_combo.addItem("", "zh")
        self.ai_lang_combo.addItem("", "yue")
        self.ai_lang_combo.addItem("", "ms")
        self.ai_lang_combo.addItem("", "en")
        self._fit_compact(self.ai_lang_combo)
        self.ai_lang_combo.setFixedHeight(28)
        self.ai_lang_combo.currentIndexChanged.connect(
            lambda idx: self.lang_combo.setCurrentIndex(idx) if idx != self.lang_combo.currentIndex() else None
        )
        self.lang_combo.currentIndexChanged.connect(
            lambda idx: self.ai_lang_combo.setCurrentIndex(idx) if idx != self.ai_lang_combo.currentIndex() else None
        )
        self.row_ai_lang = InspectorRow(self.lbl_ai_lang, self.ai_lang_combo)
        af.addWidget(self.row_ai_lang)

        self.lbl_ai_granularity = QLabel()
        self.ai_granularity_combo = CompactComboBox()
        self.ai_granularity_combo.addItem("", "cjk_char_en_word")
        self.ai_granularity_combo.addItem("", "phrase_word")
        self._fit_compact(self.ai_granularity_combo)
        self.ai_granularity_combo.setFixedHeight(28)
        self.row_ai_granularity = InspectorRow(self.lbl_ai_granularity, self.ai_granularity_combo)
        af.addWidget(self.row_ai_granularity)

        self.lbl_ai_source = QLabel()
        self.ai_source_combo = CompactComboBox()
        self.ai_source_combo.addItem("", "official_lyrics")
        self.ai_source_combo.addItem("", "audio_transcribe")
        self._fit_compact(self.ai_source_combo)
        self.ai_source_combo.setFixedHeight(28)
        self.row_ai_source = InspectorRow(self.lbl_ai_source, self.ai_source_combo)
        af.addWidget(self.row_ai_source)
        top_l.addWidget(self.ai_cfg_box)

        # 4) Collapsible Advanced Engine & Vocal Source (collapsed by default)
        self.sec_ai_advanced = CollapsibleBox(expanded=False)
        self.sec_ai_advanced.body_layout.setContentsMargins(0, 8, 0, 2)
        self.sec_ai_advanced.body_layout.setSpacing(8)

        self.lbl_ai_vocal_src = QLabel()
        self.ai_vocal_source_combo = CompactComboBox()
        self.ai_vocal_source_combo.addItem("", True)
        self.ai_vocal_source_combo.addItem("", False)
        self._fit_compact(self.ai_vocal_source_combo)
        self.ai_vocal_source_combo.setFixedHeight(28)
        self.ai_vocal_source_combo.currentIndexChanged.connect(self._on_ai_vocal_src_changed)
        self.chk_vocal_sep.toggled.connect(
            lambda chk: self.ai_vocal_source_combo.setCurrentIndex(0 if chk else 1)
        )
        self.row_ai_vocal_src = InspectorRow(self.lbl_ai_vocal_src, self.ai_vocal_source_combo)
        self.sec_ai_advanced.body_layout.addWidget(self.row_ai_vocal_src)

        self.lbl_ai_engine = QLabel()
        self.ai_engine_combo = CompactComboBox()
        self.ai_engine_combo.addItem("", "auto")
        self.ai_engine_combo.addItem("", "mms_fa")
        self.ai_engine_combo.addItem("", "sofa")
        self.ai_engine_combo.addItem("", "asr")
        self._fit_compact(self.ai_engine_combo)
        self.ai_engine_combo.setFixedHeight(28)
        self.ai_engine_combo.currentIndexChanged.connect(lambda _i: self._update_ai_advanced_preview())
        self.row_ai_engine = InspectorRow(self.lbl_ai_engine, self.ai_engine_combo)
        self.sec_ai_advanced.body_layout.addWidget(self.row_ai_engine)
        top_l.addWidget(self.sec_ai_advanced)

        # 5) Mode-Specific Action Bar + Running Progress Container
        self.ai_action_wrap = QWidget()
        act_l = QVBoxLayout(self.ai_action_wrap)
        act_l.setContentsMargins(0, 2, 0, 0)
        act_l.setSpacing(0)

        self._ai_studio_ops_row_w = QWidget()
        ops_row = QHBoxLayout(self._ai_studio_ops_row_w)
        ops_row.setContentsMargins(0, 0, 0, 0)
        ops_row.setSpacing(8)
        self.btn_ai_studio_align_full = QPushButton()
        self.btn_ai_studio_align_full.setObjectName("PrimaryBtn")
        self.btn_ai_studio_align_full.setMinimumWidth(0)
        self.btn_ai_studio_align_full.setFixedHeight(30)
        self.btn_ai_studio_align_full.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_ai_studio_align_full.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_studio_align_full.clicked.connect(lambda _checked=False: self._run_ai_align(wait=False))

        self.btn_ai_studio_align_line = QPushButton()
        self.btn_ai_studio_align_line.setObjectName("LyricsSecondaryBtn")
        self.btn_ai_studio_align_line.setMinimumWidth(0)
        self.btn_ai_studio_align_line.setFixedHeight(30)
        self.btn_ai_studio_align_line.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_ai_studio_align_line.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_studio_align_line.clicked.connect(lambda _checked=False: self._run_ai_align_selected_line(wait=False))
        ops_row.addWidget(self.btn_ai_studio_align_full, 2)
        ops_row.addWidget(self.btn_ai_studio_align_line, 1)
        act_l.addWidget(self._ai_studio_ops_row_w)

        self.btn_ai_studio_transcribe = QPushButton()
        self.btn_ai_studio_transcribe.setObjectName("PrimaryBtn")
        self.btn_ai_studio_transcribe.setMinimumWidth(0)
        self.btn_ai_studio_transcribe.setFixedHeight(30)
        self.btn_ai_studio_transcribe.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_ai_studio_transcribe.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_studio_transcribe.clicked.connect(lambda _checked=False: self._run_ai_asr(confirm_protect=True, wait=False))
        self.btn_ai_studio_transcribe.hide()
        act_l.addWidget(self.btn_ai_studio_transcribe)

        self.studio_ai_progress_widget = QFrame()
        self.studio_ai_progress_widget.setObjectName("StudioCard")
        s_prg_l = QVBoxLayout(self.studio_ai_progress_widget)
        s_prg_l.setContentsMargins(8, 7, 8, 7)
        s_prg_l.setSpacing(5)
        s_prg_top = QHBoxLayout()
        s_prg_top.setSpacing(6)
        self.lbl_studio_ai_progress = QLabel("")
        self.lbl_studio_ai_progress.setStyleSheet(f"color: {StudioColors.TEXT_PRIMARY}; font-size: 11px;")
        self.lbl_studio_ai_progress.setWordWrap(True)
        self.lbl_studio_ai_pct = QLabel("0%")
        self.lbl_studio_ai_pct.setStyleSheet(
            f"color: {StudioColors.ACCENT_PRIMARY}; font-family: {mono_font_family()}; font-size: 11px; font-weight: 600;"
        )
        self.btn_studio_ai_cancel = QPushButton()
        self.btn_studio_ai_cancel.setFixedHeight(22)
        self.btn_studio_ai_cancel.setStyleSheet("padding: 0px 8px;")
        self.btn_studio_ai_cancel.clicked.connect(self._cancel_ai_task)
        s_prg_top.addWidget(self.lbl_studio_ai_progress, 1)
        s_prg_top.addWidget(self.lbl_studio_ai_pct)
        s_prg_top.addWidget(self.btn_studio_ai_cancel)
        s_prg_l.addLayout(s_prg_top)

        self.studio_ai_progress_bar = QProgressBar()
        self.studio_ai_progress_bar.setRange(0, 100)
        self.studio_ai_progress_bar.setTextVisible(False)
        self.studio_ai_progress_bar.setFixedHeight(4)
        s_prg_l.addWidget(self.studio_ai_progress_bar)

        s_prg_bot = QHBoxLayout()
        s_prg_bot.setSpacing(6)
        self.lbl_studio_ai_elapsed = QLabel("")
        self.lbl_studio_ai_elapsed.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; font-size: 10px;"
        )
        self.lbl_studio_ai_eta = QLabel("")
        self.lbl_studio_ai_eta.setStyleSheet(
            f"color: {StudioColors.TEXT_MUTED}; font-family: {mono_font_family()}; font-size: 10px;"
        )
        self.lbl_studio_ai_eta.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        s_prg_bot.addWidget(self.lbl_studio_ai_elapsed, 1)
        s_prg_bot.addWidget(self.lbl_studio_ai_eta)
        s_prg_l.addLayout(s_prg_bot)
        self.studio_ai_progress_widget.setVisible(False)
        act_l.addWidget(self.studio_ai_progress_widget)
        top_l.addWidget(self.ai_action_wrap)

        self.lbl_ai_studio_protect = QLabel(self)
        self.lbl_ai_studio_protect.hide()
        layout.addWidget(self.ai_top_container, 0)

        # Bottom Expanding Section: Compact Summary Header + NLE Proofreading Queue (flex: 1)
        self.ai_review_box = QFrame()
        self.ai_review_box.setObjectName("AiQueueSection")
        self.ai_review_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.ai_review_box.setMinimumHeight(270)
        rv_l = QVBoxLayout(self.ai_review_box)
        rv_l.setContentsMargins(0, 0, 0, 0)
        rv_l.setSpacing(0)

        self.ai_queue_header = QFrame()
        self.ai_queue_header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.ai_queue_header.setObjectName("AiQueueHeader")
        self.ai_queue_header.setStyleSheet(
            f"QFrame#AiQueueHeader {{ border: none; border-bottom: 1px solid {StudioColors.ELEVATED_BG}; background: transparent; }}"
        )
        qh_l = QVBoxLayout(self.ai_queue_header)
        qh_l.setContentsMargins(12, 8, 12, 8)
        qh_l.setSpacing(6)

        # Header Row 1: Title + Mini Progress Bar + Concise Readout
        qh_top = QHBoxLayout()
        qh_top.setContentsMargins(0, 0, 0, 0)
        qh_top.setSpacing(8)
        self.lbl_ai_queue_title = QLabel()
        self.lbl_ai_queue_title.setObjectName("AiQueueTitle")
        self.ai_review_progress_bar = QProgressBar()
        self.ai_review_progress_bar.setObjectName("LyricsMiniProgress")
        self.ai_review_progress_bar.setRange(0, 100)
        self.ai_review_progress_bar.setValue(0)
        self.ai_review_progress_bar.setTextVisible(False)
        self.ai_review_progress_bar.setFixedSize(48, 4)
        self.lbl_ai_conf_report = QLabel()
        self.lbl_ai_conf_report.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.lbl_ai_conf_report.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; "
            f"font-size: 11px; border: none; background: transparent;"
        )
        qh_top.addWidget(self.lbl_ai_queue_title, 0)
        qh_top.addStretch(1)
        qh_top.addWidget(self.ai_review_progress_bar, 0)
        qh_top.addWidget(self.lbl_ai_conf_report, 0)
        qh_l.addLayout(qh_top)

        # Header Row 2: Clickable Filter Pills
        qh_flt = QHBoxLayout()
        qh_flt.setContentsMargins(0, 0, 0, 0)
        qh_flt.setSpacing(4)
        self.ai_filter_group = QButtonGroup(self)
        self.ai_filter_group.setExclusive(True)
        self.btn_ai_filter_all = QPushButton()
        self.btn_ai_filter_low = QPushButton()
        self.btn_ai_filter_low.setIcon(make_dot_icon("#EF4444", 8))
        self.btn_ai_filter_low.setIconSize(QSize(8, 8))
        self.btn_ai_filter_pending = QPushButton()
        self.btn_ai_filter_pending.setIcon(make_dot_icon("#F59E0B", 8))
        self.btn_ai_filter_pending.setIconSize(QSize(8, 8))
        for idx_af, (btn_af, af_key) in enumerate((
            (self.btn_ai_filter_all, "all"),
            (self.btn_ai_filter_low, "low"),
            (self.btn_ai_filter_pending, "pending"),
        )):
            btn_af.setObjectName("LyricsFilterPill")
            btn_af.setCheckable(True)
            btn_af.setFixedHeight(24)
            btn_af.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            btn_af.setCursor(Qt.CursorShape.PointingHandCursor)
            self.ai_filter_group.addButton(btn_af, idx_af)
            btn_af.clicked.connect(lambda _=False, fk=af_key: self._set_ai_queue_filter_mode(fk))
            qh_flt.addWidget(btn_af, 0)
        self.btn_ai_filter_all.setChecked(True)
        qh_flt.addStretch(1)
        qh_l.addLayout(qh_flt)
        rv_l.addWidget(self.ai_queue_header, 0)

        self.ai_review_list = AiReviewQueueListWidget()
        self.ai_review_list.setMinimumHeight(200)
        self.ai_review_list.itemClicked.connect(self._on_ai_review_item_clicked)
        self.ai_review_list.playWordRequested.connect(self._on_ai_review_play_requested)
        rv_l.addWidget(self.ai_review_list, 1)
        layout.addWidget(self.ai_review_box, 1)

        # Scroll the whole tab when the window is short, so the queue is never crushed.
        scroll = self._wrap_scroll(w)
        scroll.setObjectName("AiSyncScroll")
        scroll.setStyleSheet("QScrollArea#AiSyncScroll { background: transparent; border: none; }")
        scroll.viewport().setAutoFillBackground(False)
        w.setAutoFillBackground(False)
        self._ai_sync_scroll = scroll
        return scroll

    # --- Right Context Inspector Tabs: 0) Properties, 1) Style, 2) Export, 3) Batch ---

    def _build_properties_inspector_tab(self) -> QWidget:
        """Dynamic context-sensitive Inspector (Word / Lyric Line / Style / Video & Audio)."""
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Context Pill Selector Bar — hides irrelevant cards when another object is inspected
        ctx_bar = QFrame()
        ctx_bar.setObjectName("WorkspaceNavBar")
        ctx_hl = QHBoxLayout(ctx_bar)
        ctx_hl.setContentsMargins(3, 2, 3, 2)
        ctx_hl.setSpacing(2)
        self.insp_ctx_group = QButtonGroup(self)
        self.insp_ctx_group.setExclusive(True)

        self.insp_ctx_word = QPushButton()
        self.insp_ctx_line = QPushButton()
        self.insp_ctx_style = QPushButton()
        self.insp_ctx_video = QPushButton()
        self._insp_ctx_buttons: Dict[str, QPushButton] = {
            "word": self.insp_ctx_word,
            "line": self.insp_ctx_line,
            "style": self.insp_ctx_style,
            "video": self.insp_ctx_video,
        }
        for ctx_key, btn in self._insp_ctx_buttons.items():
            btn.setObjectName("WorkspacePillBtn")
            btn.setCheckable(True)
            btn.setMinimumWidth(0)
            btn.clicked.connect(lambda _chk=False, k=ctx_key: self._set_inspector_context(k))
            self.insp_ctx_group.addButton(btn)
            ctx_hl.addWidget(btn, 1)
        layout.addWidget(ctx_bar)

        # 1) Word Timing Context Card
        self.token_box = QGroupBox()
        tf = QFormLayout(self.token_box)
        self._setup_form(tf)
        tf.setVerticalSpacing(5)
        self.lbl_tok_text = QLabel()
        self.lbl_tok_val = QLabel("—")
        self.lbl_tok_val.setStyleSheet(
            f"font-weight: 700; color: {StudioColors.TEXT_PRIMARY}; font-size: 14px;"
        )

        self.lbl_tok_start = QLabel()
        self.sp_tok_start = ScrubbableSpinBox()
        self.sp_tok_start.setRange(0, 3_600_000)
        self.sp_tok_start.setSingleStep(20)
        self._fit_compact(self.sp_tok_start)
        bind_scrub_label(self.lbl_tok_start, self.sp_tok_start)

        self.lbl_tok_end = QLabel()
        self.sp_tok_end = ScrubbableSpinBox()
        self.sp_tok_end.setRange(0, 3_600_000)
        self.sp_tok_end.setSingleStep(20)
        self._fit_compact(self.sp_tok_end)
        bind_scrub_label(self.lbl_tok_end, self.sp_tok_end)

        self.lbl_tok_dur = QLabel()
        self.lbl_tok_dur_val = QLabel("—")
        self.lbl_tok_dur_val.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()};"
        )
        self.sp_tok_start.valueChanged.connect(self._update_token_duration_preview)
        self.sp_tok_end.valueChanged.connect(self._update_token_duration_preview)

        self.lbl_tok_conf = QLabel()
        self.lbl_tok_conf_val = QLabel("—")
        self.lbl_tok_conf_val.setStyleSheet(f"color: {StudioColors.TEXT_SECONDARY};")

        nudge_row = QHBoxLayout()
        nudge_row.setSpacing(4)
        self.btn_tok_nudge_m50 = QPushButton("-50ms")
        self.btn_tok_nudge_m10 = QPushButton("-10ms")
        self.btn_tok_nudge_p10 = QPushButton("+10ms")
        self.btn_tok_nudge_p50 = QPushButton("+50ms")
        for btn_n, delta in (
            (self.btn_tok_nudge_m50, -50),
            (self.btn_tok_nudge_m10, -10),
            (self.btn_tok_nudge_p10, 10),
            (self.btn_tok_nudge_p50, 50),
        ):
            btn_n.setMinimumWidth(0)
            btn_n.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn_n.setStyleSheet("padding: 4px 2px;")
            btn_n.clicked.connect(lambda _=False, d=delta: self._nudge_selected(d, edge="both"))
            nudge_row.addWidget(btn_n, 1)

        tok_act_row = QHBoxLayout()
        tok_act_row.setSpacing(5)
        self.btn_apply_tok_time = QPushButton()
        self.btn_apply_tok_time.setObjectName("PrimaryBtn")
        self.btn_apply_tok_time.setMinimumWidth(0)
        self.btn_apply_tok_time.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_apply_tok_time.clicked.connect(self._apply_inspector_token_timing)
        self.btn_mark_reviewed = QPushButton()
        self.btn_mark_reviewed.setObjectName("SuccessBtn")
        self.btn_mark_reviewed.setMinimumWidth(0)
        self.btn_mark_reviewed.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_mark_reviewed.clicked.connect(lambda: self.timeline_widget.verify_selected_token())
        tok_act_row.addWidget(self.btn_apply_tok_time, 1)
        tok_act_row.addWidget(self.btn_mark_reviewed, 1)

        tf.addRow(self.lbl_tok_text, self.lbl_tok_val)
        tf.addRow(self.lbl_tok_start, self.sp_tok_start)
        tf.addRow(self.lbl_tok_end, self.sp_tok_end)
        tf.addRow(self.lbl_tok_dur, self.lbl_tok_dur_val)
        tf.addRow(self.lbl_tok_conf, self.lbl_tok_conf_val)
        tf.addRow(nudge_row)
        tf.addRow(tok_act_row)
        layout.addWidget(self.token_box)

        # 2) Lyric Line Context Card
        self.line_box = QGroupBox()
        lf = QFormLayout(self.line_box)
        self._setup_form(lf)
        lf.setVerticalSpacing(5)

        self.lbl_line_start = QLabel()
        self.lbl_line_start_val = QLabel("—")
        self.lbl_line_start_val.setStyleSheet(f"font-family: {mono_font_family()};")
        self.lbl_line_end = QLabel()
        self.lbl_line_end_val = QLabel("—")
        self.lbl_line_end_val.setStyleSheet(f"font-family: {mono_font_family()};")
        self.lbl_line_dur = QLabel()
        self.lbl_line_dur_val = QLabel("—")
        self.lbl_line_dur_val.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()};"
        )

        self.line_role_combo = QComboBox()
        self.line_role_combo.addItem("", "default")
        self.line_role_combo.addItem("", "male")
        self.line_role_combo.addItem("", "female")
        self.line_role_combo.addItem("", "chorus")
        self._fit_compact(self.line_role_combo)
        self.line_role_combo.currentIndexChanged.connect(self._on_selected_line_edited)

        self.line_slot_combo = QComboBox()
        self.line_slot_combo.addItem("", "auto")
        self.line_slot_combo.addItem("", "upper_left")
        self.line_slot_combo.addItem("", "lower_right")
        self._fit_compact(self.line_slot_combo)
        self.line_slot_combo.currentIndexChanged.connect(self._on_selected_line_edited)

        self.ed_line_text = QLineEdit()
        self._fit_compact(self.ed_line_text)
        self.btn_apply_line_text = QPushButton()
        self.btn_apply_line_text.setObjectName("PrimaryBtn")
        self.btn_apply_line_text.clicked.connect(self._apply_selected_line_text_edit)

        self.ed_line_trans = QLineEdit()
        self._fit_compact(self.ed_line_trans)
        self.ed_line_trans.editingFinished.connect(self._on_selected_line_edited)

        line_shift_row = QHBoxLayout()
        line_shift_row.setSpacing(5)
        self.btn_insp_line_earlier = QPushButton()
        self.btn_insp_line_earlier.setMinimumWidth(0)
        self.btn_insp_line_earlier.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_insp_line_earlier.clicked.connect(lambda: self.timeline_widget.nudge_selected_line(-50))
        self.btn_insp_line_later = QPushButton()
        self.btn_insp_line_later.setMinimumWidth(0)
        self.btn_insp_line_later.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_insp_line_later.clicked.connect(lambda: self.timeline_widget.nudge_selected_line(50))
        line_shift_row.addWidget(self.btn_insp_line_earlier, 1)
        line_shift_row.addWidget(self.btn_insp_line_later, 1)

        self.lbl_line_role = QLabel()
        self.lbl_line_slot = QLabel()
        self.lbl_line_text = QLabel()
        self.lbl_line_trans = QLabel()
        lf.addRow(self.lbl_line_start, self.lbl_line_start_val)
        lf.addRow(self.lbl_line_end, self.lbl_line_end_val)
        lf.addRow(self.lbl_line_dur, self.lbl_line_dur_val)
        lf.addRow(line_shift_row)
        lf.addRow(self.lbl_line_role, self.line_role_combo)
        lf.addRow(self.lbl_line_slot, self.line_slot_combo)
        lf.addRow(self.lbl_line_text, self.ed_line_text)
        lf.addRow(self.btn_apply_line_text)
        lf.addRow(self.lbl_line_trans, self.ed_line_trans)
        layout.addWidget(self.line_box)

        # 3) Style Context Summary Card
        self.style_inspector_box = QGroupBox()
        sf = QFormLayout(self.style_inspector_box)
        self._setup_form(sf)
        sf.setVerticalSpacing(5)
        self.lbl_insp_style_typo = QLabel()
        self.lbl_insp_style_typo_val = QLabel("—")
        self.lbl_insp_style_typo_val.setWordWrap(True)
        self.lbl_insp_style_colors = QLabel()
        self.lbl_insp_style_colors_val = QLabel("—")
        self.lbl_insp_style_fx = QLabel()
        self.lbl_insp_style_fx_val = QLabel("—")
        self.lbl_insp_style_anim = QLabel()
        self.lbl_insp_style_anim_val = QLabel("—")
        self.btn_insp_open_style = QPushButton()
        self.btn_insp_open_style.setObjectName("PrimaryBtn")
        self.btn_insp_open_style.clicked.connect(lambda: self._switch_workflow("style"))
        sf.addRow(self.lbl_insp_style_typo, self.lbl_insp_style_typo_val)
        sf.addRow(self.lbl_insp_style_colors, self.lbl_insp_style_colors_val)
        sf.addRow(self.lbl_insp_style_fx, self.lbl_insp_style_fx_val)
        sf.addRow(self.lbl_insp_style_anim, self.lbl_insp_style_anim_val)
        sf.addRow(self.btn_insp_open_style)
        layout.addWidget(self.style_inspector_box)

        # 4) Video & Audio Properties Context Card
        self.video_inspector_box = QGroupBox()
        vf = QFormLayout(self.video_inspector_box)
        self._setup_form(vf)
        vf.setVerticalSpacing(5)
        self.lbl_vid_src = QLabel()
        self.lbl_vid_src_val = _ElidedLabel("—")
        self.lbl_vid_src_val.setStyleSheet(f"color: {StudioColors.TEXT_PRIMARY};")
        self.lbl_vid_res = QLabel()
        self.lbl_vid_res_val = QLabel("1920×1080")
        self.lbl_vid_fps = QLabel()
        self.lbl_vid_fps_val = QLabel("60 fps")
        self.lbl_vid_sr = QLabel()
        self.lbl_vid_sr_val = QLabel("44100 Hz")
        self.lbl_vid_dur = QLabel()
        self.lbl_vid_dur_val = QLabel("00:00.0")
        self.lbl_vid_bpm = QLabel()
        self.lbl_vid_bpm_val = QLabel("90.0 BPM")
        vf.addRow(self.lbl_vid_src, self.lbl_vid_src_val)
        vf.addRow(self.lbl_vid_res, self.lbl_vid_res_val)
        vf.addRow(self.lbl_vid_fps, self.lbl_vid_fps_val)
        vf.addRow(self.lbl_vid_sr, self.lbl_vid_sr_val)
        vf.addRow(self.lbl_vid_dur, self.lbl_vid_dur_val)
        vf.addRow(self.lbl_vid_bpm, self.lbl_vid_bpm_val)
        layout.addWidget(self.video_inspector_box)

        layout.addStretch()
        self._set_inspector_context(self._inspector_ctx)
        return self._wrap_scroll(w)

    def _set_inspector_context(self, ctx: str) -> None:
        valid = {"word", "line", "style", "video"}
        if ctx not in valid:
            ctx = "word"
        self._inspector_ctx = ctx
        if hasattr(self, "_insp_ctx_buttons") and ctx in self._insp_ctx_buttons:
            self._insp_ctx_buttons[ctx].setChecked(True)
        if hasattr(self, "token_box"):
            self.token_box.setVisible(ctx == "word")
        if hasattr(self, "line_box"):
            self.line_box.setVisible(ctx == "line")
        if hasattr(self, "style_inspector_box"):
            self.style_inspector_box.setVisible(ctx == "style")
        if hasattr(self, "video_inspector_box"):
            self.video_inspector_box.setVisible(ctx == "video")
        self._refresh_dynamic_inspector()

    def _update_token_duration_preview(self) -> None:
        if not hasattr(self, "lbl_tok_dur_val"):
            return
        dur = max(0, int(self.sp_tok_end.value()) - int(self.sp_tok_start.value()))
        self.lbl_tok_dur_val.setText(f"{dur} ms")

    def _refresh_dynamic_inspector(self) -> None:
        if not self.project:
            return
        style = self.project.get("style_preset") or {}
        if hasattr(self, "lbl_insp_style_typo_val"):
            ff = style.get("font_family") or default_karaoke_font_name()
            fs = style.get("font_size", 64)
            self.lbl_insp_style_typo_val.setText(f"{ff} · {fs}px")
            ucol = style.get("unsung_fill_color", "#FFFFFF")
            scol = style.get("sung_fill_color", "#3B82F6")
            self.lbl_insp_style_colors_val.setText(f"{ucol} → {scol}")
            ow = style.get("outline_width", 3.0)
            gl = "On" if style.get("glow_enabled", False) else "Off"
            sd = "On" if style.get("shadow_enabled", True) else "Off"
            self.lbl_insp_style_fx_val.setText(f"Outline {ow}px · Glow {gl} · Shadow {sd}")
            self.lbl_insp_style_anim_val.setText(
                f"{style.get('wipe_style', 'feathered_wipe')} · {style.get('layout_mode', 'dual_alternating')}"
            )
        if hasattr(self, "lbl_vid_res_val"):
            bg = self.project.get("background_media_path") or self.project.get("audio_path") or "—"
            self.lbl_vid_src_val.setText(Path(str(bg)).name if bg and bg != "—" else "—")
            self.lbl_vid_res_val.setText(f"{int(style.get('video_width', 1920))}×{int(style.get('video_height', 1080))}")
            self.lbl_vid_fps_val.setText(f"{format_frame_rate(style.get('fps', 60))} fps")
            self.lbl_vid_sr_val.setText(f"{int(self.project.get('sample_rate', 44100))} Hz")
            dur_ms = int(self.project.get("duration_ms", 0))
            self.lbl_vid_dur_val.setText(f"{dur_ms / 1000.0:.1f}s ({dur_ms} ms)")
            self.lbl_vid_bpm_val.setText(f"{float(self.project.get('bpm', 90.0)):.1f} BPM")

    @staticmethod
    def _set_insp_label(lbl: QLabel, text: str) -> None:
        lbl.setText(str(text or "").rstrip(":： ").strip())

    def _build_effects_tab(self) -> QWidget:
        w = QWidget()
        w.setMinimumWidth(0)
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 6, 4, 6)
        layout.setSpacing(6)
        self._effects_main_layout = layout

        def _configure_section_body(sec: CollapsibleBox) -> QVBoxLayout:
            sec.body_layout.setContentsMargins(8, 12, 8, 12)
            sec.body_layout.setSpacing(8)
            return sec.body_layout

        def _make_subgrid2(w1: QWidget, w2: QWidget, spacing: int = 8) -> QWidget:
            wrap = QWidget()
            hl = QHBoxLayout(wrap)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(spacing)
            hl.addWidget(w1, 1)
            hl.addWidget(w2, 1)
            return wrap

        def _make_icon_btn(icon_kind: str, size: int = 26, icon_size: int = 14) -> QPushButton:
            btn = QPushButton()
            btn.setObjectName("InspectorIconBtn")
            btn.setFixedSize(size, size)
            btn.setIcon(make_transport_icon(icon_kind))
            btn.setIconSize(QSize(icon_size, icon_size))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            return btn

        def _with_reset_btn(content: QWidget, key: str) -> Tuple[QWidget, QPushButton]:
            btn = _make_icon_btn("reset_ccw", 28, icon_size=16)
            btn.clicked.connect(lambda _=False, k=key: self._reset_style_control_group(k))
            wrap = QWidget()
            hl = QHBoxLayout(wrap)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(8)
            hl.addWidget(content, 1)
            hl.addWidget(btn, 0)
            self._style_reset_buttons.append(btn)
            return wrap, btn

        self._style_reset_buttons: List[QPushButton] = []

        def _make_color_edit(default_hex: str) -> QLineEdit:
            ed = QLineEdit(default_hex, self)
            ed.hide()
            ed.editingFinished.connect(self._on_style_edited)
            return ed

        # Card 1: Typography & Layout (Expanded by default)
        self.sec_basic = CollapsibleBox(expanded=True)
        bf = _configure_section_body(self.sec_basic)
        self._style_basic_form = bf

        self.preset_combo = CompactComboBox(max_min_width=40)
        for pid, pdata in self.preset_store.list_all().items():
            self.preset_combo.addItem(pdata["name"], pid)
        self._fit_compact(self.preset_combo)
        self.preset_combo.setFixedHeight(28)
        self._attach_preset_delete_delegate(self.preset_combo)
        self.preset_combo.currentIndexChanged.connect(self._apply_selected_preset)

        self.wipe_style_combo = CompactComboBox()
        self.wipe_style_combo.addItem("", "feathered_wipe")
        self.wipe_style_combo.addItem("", "hard_clip")
        self.wipe_style_combo.addItem("", "outline_sweep")
        self.wipe_style_combo.addItem("", "bounce_pop")
        self._fit_compact(self.wipe_style_combo)
        self.wipe_style_combo.setFixedHeight(28)
        self.wipe_style_combo.currentIndexChanged.connect(self._on_wipe_style_changed)

        self.layout_combo = CompactComboBox()
        self.layout_combo.addItem("", "dual_alternating")
        self.layout_combo.addItem("", "single_line")
        self.layout_combo.addItem("", "vertical_stack")
        self._fit_compact(self.layout_combo)
        self.layout_combo.setFixedHeight(28)
        self.layout_combo.currentIndexChanged.connect(self._on_layout_mode_changed)

        self.font_combo = SearchableFontComboBox()
        self.ed_font = self.font_combo
        self.ed_font.setText(default_karaoke_font_name())
        self._fit_compact(self.font_combo, min_chars=6)
        self.font_combo.setFixedHeight(28)
        self.font_combo.fontApplied.connect(self._on_style_edited)

        self.sp_font_size = ScrubbableSpinBox()
        self.sp_font_size.setRange(24, 140)
        self.sp_font_size.setValue(64)
        self.sp_font_size.setSuffix(" px")
        self._fit_compact(self.sp_font_size)
        self.sp_font_size.valueChanged.connect(self._on_style_edited)

        self.ed_unsung = _make_color_edit("#FFFFFF")
        self.ed_sung = _make_color_edit("#38BDF8")
        self.ed_grad_end = _make_color_edit("#2563EB")
        self.ed_male_col = _make_color_edit("#38BDF8")
        self.ed_female_col = _make_color_edit("#F472B6")
        self.ed_chorus_col = _make_color_edit("#FACC15")
        self.ed_stroke_col = _make_color_edit("#0F172A")
        self.ed_inner_stroke_col = _make_color_edit("#FFFFFF")
        self.ed_sung_stroke_col = _make_color_edit("#FFFFFF")

        self.lbl_preset = QLabel()
        self.lbl_wipe = QLabel()
        self.lbl_layout = QLabel()
        self.lbl_font = QLabel()
        self.lbl_fontsize = QLabel()
        self.lbl_unsung = QLabel()
        self.lbl_sung_grad = QLabel()
        self.lbl_color_unsung_chip = QLabel(self)
        self.lbl_color_unsung_chip.hide()
        self.lbl_color_sung_chip = QLabel(self)
        self.lbl_color_sung_chip.hide()
        self.lbl_grad_end_chip = QLabel(self)
        self.lbl_grad_end_chip.hide()
        self.lbl_sung_stroke_chip = QLabel(self)
        self.lbl_sung_stroke_chip.hide()
        self.lbl_duet_m = QLabel(self)
        self.lbl_duet_m.hide()
        self.lbl_duet_f = QLabel(self)
        self.lbl_duet_f.hide()
        self.lbl_duet_c = QLabel(self)
        self.lbl_duet_c.hide()
        self.lbl_duet_hint = QLabel(self)
        self.lbl_duet_hint.hide()

        # Preset selector + compact 26x26 Save, Duplicate, Overflow (...) icon actions
        preset_row_wrap = QWidget()
        pr_hl = QHBoxLayout(preset_row_wrap)
        pr_hl.setContentsMargins(0, 0, 0, 0)
        pr_hl.setSpacing(3)
        self.btn_save_preset = _make_icon_btn("save", 26)
        self.btn_save_preset.clicked.connect(lambda _=False: self._save_custom_preset())
        self.btn_dup_preset = _make_icon_btn("duplicate", 26)
        self.btn_dup_preset.clicked.connect(lambda _=False: self._duplicate_custom_preset())
        self.btn_preset_more = _make_icon_btn("more_dots", 26)

        self.preset_more_menu = QMenu(self.btn_preset_more)
        self.act_menu_del_preset = self.preset_more_menu.addAction("")
        self.act_menu_del_preset.triggered.connect(lambda _=False: self._delete_selected_custom_preset())
        self.preset_more_menu.addSeparator()
        self.act_menu_imp_tpl = self.preset_more_menu.addAction("")
        self.act_menu_imp_tpl.triggered.connect(lambda _=False: self._import_style_template())
        self.act_menu_exp_tpl = self.preset_more_menu.addAction("")
        self.act_menu_exp_tpl.triggered.connect(lambda _=False: self._export_style_template())
        self.btn_preset_more.clicked.connect(
            lambda _=False: self.preset_more_menu.exec(
                self.btn_preset_more.mapToGlobal(QPoint(0, self.btn_preset_more.height() + 2))
            )
        )

        # Hidden compatibility pushbuttons retained for legacy callers / tests
        self.btn_del_preset = QPushButton(self)
        self.btn_del_preset.hide()
        self.btn_del_preset.clicked.connect(lambda _=False: self._delete_selected_custom_preset())
        self.btn_export_tpl = QPushButton(self)
        self.btn_export_tpl.hide()
        self.btn_export_tpl.clicked.connect(lambda _=False: self._export_style_template())
        self.btn_import_tpl = QPushButton(self)
        self.btn_import_tpl.hide()
        self.btn_import_tpl.clicked.connect(lambda _=False: self._import_style_template())

        pr_hl.addWidget(self.preset_combo, 1)
        pr_hl.addWidget(self.btn_save_preset, 0)
        pr_hl.addWidget(self.btn_dup_preset, 0)
        pr_hl.addWidget(self.btn_preset_more, 0)
        bf.addWidget(InspectorRow(self.lbl_preset, preset_row_wrap))

        # Apply buttons row aligned inside right 1fr column
        self.btn_apply_line_style = QPushButton()
        self.btn_apply_line_style.clicked.connect(lambda _=False: self._apply_style_to_selected_line())
        self.btn_apply_global_style = QPushButton()
        self.btn_apply_global_style.clicked.connect(lambda _=False: self._apply_style_globally())
        for b in (self.btn_apply_line_style, self.btn_apply_global_style):
            b.setObjectName("CompactChipBtn")
            b.setFixedHeight(26)
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        bf.addWidget(InspectorRow(None, _make_subgrid2(self.btn_apply_line_style, self.btn_apply_global_style, spacing=8)))

        bf.addWidget(InspectorRow(self.lbl_wipe, self.wipe_style_combo))
        bf.addWidget(InspectorRow(self.lbl_layout, self.layout_combo))

        font_row_wrap = QWidget()
        fr_l = QHBoxLayout(font_row_wrap)
        fr_l.setContentsMargins(0, 0, 0, 0)
        fr_l.setSpacing(8)
        self.font_size_field = ScrubNumberField(self.sp_font_size)
        self.btn_reset_font = _make_icon_btn("reset_ccw", 28, icon_size=16)
        self.btn_reset_font.clicked.connect(lambda _=False: self._reset_typography_group("font"))
        fr_l.addWidget(self.ed_font, 2)
        fr_l.addWidget(self.font_size_field, 1)
        fr_l.addWidget(self.btn_reset_font, 0)
        bf.addWidget(InspectorRow(self.lbl_font, font_row_wrap))
        self.lbl_fontsize.hide()

        self.sp_letter_spacing = ScrubbableDoubleSpinBox()
        self.sp_letter_spacing.setRange(0.0, 30.0)
        self.sp_letter_spacing.setValue(2.0)
        self.sp_letter_spacing.setSuffix(" px")
        self._fit_compact(self.sp_letter_spacing)
        self.sp_letter_spacing.valueChanged.connect(self._on_style_edited)

        self.sp_line_spacing = ScrubbableDoubleSpinBox()
        self.sp_line_spacing.setRange(0.0, 80.0)
        self.sp_line_spacing.setValue(18.0)
        self.sp_line_spacing.setSuffix(" px")
        self._fit_compact(self.sp_line_spacing)
        self.sp_line_spacing.valueChanged.connect(self._on_style_edited)

        self.sp_margin_h = ScrubbableSpinBox()
        self.sp_margin_h.setRange(0, 400)
        self.sp_margin_h.setValue(96)
        self.sp_margin_h.setSuffix(" px")
        self._fit_compact(self.sp_margin_h)
        self.sp_margin_h.valueChanged.connect(self._on_style_edited)

        self.sp_margin_v = ScrubbableSpinBox()
        self.sp_margin_v.setRange(0, 400)
        self.sp_margin_v.setValue(72)
        self.sp_margin_v.setSuffix(" px")
        self._fit_compact(self.sp_margin_v)
        self.sp_margin_v.valueChanged.connect(self._on_style_edited)

        self.lbl_spacing = QLabel()
        self.lbl_margins = QLabel()
        self.lbl_micro_track = QLabel()
        self.lbl_micro_line_h = QLabel()
        self.lbl_micro_mh = QLabel()
        self.lbl_micro_mv = QLabel()

        self.btn_reset_spacing = _make_icon_btn("reset_ccw", 28, icon_size=16)
        self.btn_reset_spacing.clicked.connect(lambda _=False: self._reset_typography_group("spacing"))
        spacing_row_wrap = QWidget()
        sr_hl = QHBoxLayout(spacing_row_wrap)
        sr_hl.setContentsMargins(0, 0, 0, 0)
        sr_hl.setSpacing(8)
        sr_hl.addWidget(ScrubNumberField(self.sp_letter_spacing, self.lbl_micro_track), 1)
        sr_hl.addWidget(ScrubNumberField(self.sp_line_spacing, self.lbl_micro_line_h), 1)
        sr_hl.addWidget(self.btn_reset_spacing, 0)
        bf.addWidget(InspectorRow(self.lbl_spacing, spacing_row_wrap))

        self.btn_reset_margins = _make_icon_btn("reset_ccw", 28, icon_size=16)
        self.btn_reset_margins.clicked.connect(lambda _=False: self._reset_typography_group("margins"))
        margins_row_wrap = QWidget()
        mr_hl = QHBoxLayout(margins_row_wrap)
        mr_hl.setContentsMargins(0, 0, 0, 0)
        mr_hl.setSpacing(8)
        mr_hl.addWidget(ScrubNumberField(self.sp_margin_h, self.lbl_micro_mh), 1)
        mr_hl.addWidget(ScrubNumberField(self.sp_margin_v, self.lbl_micro_mv), 1)
        mr_hl.addWidget(self.btn_reset_margins, 0)
        bf.addWidget(InspectorRow(self.lbl_margins, margins_row_wrap))

        # Per-layout lyric position offsets (Inline X/Y ScrubNumberField + compact reset icon)
        def _make_pos_sb(min_v: int, max_v: int) -> ScrubbableSpinBox:
            sb = ScrubbableSpinBox()
            sb.setRange(min_v, max_v)
            sb.setSingleStep(4)
            sb.setValue(0)
            sb.setSuffix(" px")
            self._fit_compact(sb)
            sb.valueChanged.connect(self._on_style_edited)
            return sb

        def _make_pos_reset_btn(slot: str = "all") -> QPushButton:
            btn = _make_icon_btn("reset_ccw", 28, icon_size=16)
            btn.clicked.connect(lambda _=False, s=slot: self._reset_active_layout_position(s))
            return btn

        def _make_pos_field_row(
            sp1: ScrubbableSpinBox,
            p1: str,
            sp2: ScrubbableSpinBox,
            p2: str,
            reset_btn: Optional[QPushButton] = None,
        ) -> QWidget:
            wrap = QWidget()
            hl = QHBoxLayout(wrap)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(8)
            hl.addWidget(ScrubNumberField(sp1, p1), 1)
            hl.addWidget(ScrubNumberField(sp2, p2), 1)
            if reset_btn is not None:
                hl.addWidget(reset_btn, 0)
            return wrap

        # 1) Single Line Position
        self.lbl_pos_single = QLabel()
        self.sp_pos_single_x = _make_pos_sb(-960, 960)
        self.sp_pos_single_y = _make_pos_sb(-960, 360)
        self.btn_pos_reset_single = _make_pos_reset_btn("all")
        self.pos_single_wrap = _make_pos_field_row(
            self.sp_pos_single_x,
            "X",
            self.sp_pos_single_y,
            "Y",
            self.btn_pos_reset_single,
        )
        self.row_pos_single = InspectorRow(self.lbl_pos_single, self.pos_single_wrap)
        bf.addWidget(self.row_pos_single)

        # 2) Dual Alternating Position (Independent Upper & Lower Slots)
        self.lbl_pos_dual_upper = QLabel()
        self.lbl_pos_dual_lower = QLabel()
        self.sp_pos_dual_ux = _make_pos_sb(-960, 960)
        self.sp_pos_dual_uy = _make_pos_sb(-960, 360)
        self.sp_pos_dual_lx = _make_pos_sb(-960, 960)
        self.sp_pos_dual_ly = _make_pos_sb(-960, 360)
        self.btn_pos_reset_dual = _make_pos_reset_btn("upper")
        self.btn_pos_reset_dual_lower = _make_pos_reset_btn("lower")
        self.pos_dual_wrap = _make_pos_field_row(
            self.sp_pos_dual_ux,
            "X",
            self.sp_pos_dual_uy,
            "Y",
            self.btn_pos_reset_dual,
        )
        self.pos_dual_lower_wrap = _make_pos_field_row(
            self.sp_pos_dual_lx,
            "X",
            self.sp_pos_dual_ly,
            "Y",
            self.btn_pos_reset_dual_lower,
        )
        self.row_pos_dual_upper = InspectorRow(self.lbl_pos_dual_upper, self.pos_dual_wrap)
        self.row_pos_dual_lower = InspectorRow(self.lbl_pos_dual_lower, self.pos_dual_lower_wrap)
        bf.addWidget(self.row_pos_dual_upper)
        bf.addWidget(self.row_pos_dual_lower)

        # 3) Vertical Stack Position (Global Stack X/Y + Upper/Lower Horizontal Balance)
        self.lbl_pos_stack_main = QLabel()
        self.lbl_pos_stack_lr = QLabel()
        self.sp_pos_stack_x = _make_pos_sb(-960, 960)
        self.sp_pos_stack_y = _make_pos_sb(-960, 360)
        self.sp_pos_stack_ux = _make_pos_sb(-480, 480)
        self.sp_pos_stack_lx = _make_pos_sb(-480, 480)
        self.btn_pos_reset_stack = _make_pos_reset_btn("all")
        self.pos_stack_wrap = _make_pos_field_row(
            self.sp_pos_stack_x,
            "X",
            self.sp_pos_stack_y,
            "Y",
            self.btn_pos_reset_stack,
        )
        self.pos_stack_lr_wrap, self.btn_reset_pos_stack_lr = _with_reset_btn(
            _make_pos_field_row(self.sp_pos_stack_ux, "↑X", self.sp_pos_stack_lx, "↓X", None),
            "pos_stack_lr",
        )
        self.row_pos_stack_main = InspectorRow(self.lbl_pos_stack_main, self.pos_stack_wrap)
        self.row_pos_stack_lr = InspectorRow(self.lbl_pos_stack_lr, self.pos_stack_lr_wrap)
        bf.addWidget(self.row_pos_stack_main)
        bf.addWidget(self.row_pos_stack_lr)

        self._style_pos_rows = {
            self.pos_single_wrap: self.row_pos_single,
            self.pos_dual_wrap: self.row_pos_dual_upper,
            self.pos_dual_lower_wrap: self.row_pos_dual_lower,
            self.pos_stack_wrap: self.row_pos_stack_main,
            self.pos_stack_lr_wrap: self.row_pos_stack_lr,
        }
        layout.addWidget(self.sec_basic)

        # Card 2: Fill & Color (Expanded by default)
        self.sec_colors = CollapsibleBox(expanded=True)
        cf = _configure_section_body(self.sec_colors)

        cf.addWidget(
            InspectorRow(
                self.lbl_unsung,
                _make_subgrid2(
                    self._make_labeled_color_cell(self.lbl_color_unsung_chip, self.ed_unsung),
                    self._make_labeled_color_cell(self.lbl_color_sung_chip, self.ed_sung),
                ),
            )
        )
        self.chk_sung_gradient = QCheckBox()
        self.chk_sung_gradient.setChecked(True)
        self.chk_sung_gradient.toggled.connect(self._on_sung_gradient_toggled)
        self.grad_end_picker = self._make_labeled_color_cell(self.lbl_grad_end_chip, self.ed_grad_end)
        grad_row_wrap = QWidget()
        gr_hl = QHBoxLayout(grad_row_wrap)
        gr_hl.setContentsMargins(0, 0, 0, 0)
        gr_hl.setSpacing(8)
        gr_hl.addWidget(self.chk_sung_gradient, 0)
        gr_hl.addWidget(self.grad_end_picker, 1)
        cf.addWidget(InspectorRow(self.lbl_sung_grad, grad_row_wrap))

        self.lbl_duet_cols = QLabel()
        duet_wrap = QWidget()
        duet_hl = QHBoxLayout(duet_wrap)
        duet_hl.setContentsMargins(0, 0, 0, 0)
        duet_hl.setSpacing(6)
        duet_hl.addWidget(self._make_labeled_color_cell(self.lbl_duet_m, self.ed_male_col, compact=True), 1)
        duet_hl.addWidget(self._make_labeled_color_cell(self.lbl_duet_f, self.ed_female_col, compact=True), 1)
        duet_hl.addWidget(self._make_labeled_color_cell(self.lbl_duet_c, self.ed_chorus_col, compact=True), 1)
        cf.addWidget(InspectorRow(self.lbl_duet_cols, duet_wrap))
        layout.addWidget(self.sec_colors)

        # Card 3: Stroke & Shadow (Collapsed by default)
        self.sec_stroke = CollapsibleBox(expanded=False)
        sf_fx = _configure_section_body(self.sec_stroke)

        self.sp_stroke = ScrubbableDoubleSpinBox()
        self.sp_stroke.setRange(0.0, 12.0)
        self.sp_stroke.setValue(3.5)
        self.sp_stroke.setSuffix(" px")
        self._fit_compact(self.sp_stroke)
        self.sp_stroke.valueChanged.connect(self._on_style_edited)

        self.sp_inner_stroke = ScrubbableDoubleSpinBox()
        self.sp_inner_stroke.setRange(0.0, 10.0)
        self.sp_inner_stroke.setValue(0.0)
        self.sp_inner_stroke.setSuffix(" px")
        self._fit_compact(self.sp_inner_stroke)
        self.sp_inner_stroke.valueChanged.connect(self._on_style_edited)

        self.sp_glow_radius = ScrubbableDoubleSpinBox()
        self.sp_glow_radius.setRange(0.0, 40.0)
        self.sp_glow_radius.setValue(8.0)
        self.sp_glow_radius.setSuffix(" px")
        self._fit_compact(self.sp_glow_radius)
        self.sp_glow_radius.valueChanged.connect(self._on_style_edited)

        self.sp_shadow_depth = ScrubbableDoubleSpinBox()
        self.sp_shadow_depth.setRange(0.0, 20.0)
        self.sp_shadow_depth.setValue(3.0)
        self.sp_shadow_depth.setSuffix(" px")
        self._fit_compact(self.sp_shadow_depth)
        self.sp_shadow_depth.valueChanged.connect(self._on_style_edited)

        self.lbl_out_stroke = QLabel()
        self.lbl_in_stroke = QLabel(self)
        self.lbl_in_stroke.hide()
        self.lbl_sung_stroke = QLabel()
        self.lbl_glow_shadow = QLabel()
        self.lbl_micro_out_w = QLabel()
        self.lbl_micro_in_w = QLabel()
        self.lbl_micro_glow = QLabel()
        self.lbl_micro_shadow = QLabel()

        def _make_compact_stroke_cell(spin: ScrubbableDoubleSpinBox, p_lbl: QLabel, color_ed: QLineEdit) -> QWidget:
            wrap = QWidget()
            hl = QHBoxLayout(wrap)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(4)
            hl.addWidget(ScrubNumberField(spin, p_lbl), 1)
            hl.addWidget(self._make_color_picker_row(color_ed, compact=True), 0)
            return wrap

        self.chk_sung_stroke = QCheckBox()
        self.chk_sung_stroke.setChecked(False)
        self.chk_sung_stroke.toggled.connect(self._on_sung_stroke_toggled)
        self.sung_stroke_picker = self._make_labeled_color_cell(self.lbl_sung_stroke_chip, self.ed_sung_stroke_col)
        sung_stroke_wrap = QWidget()
        ss_hl = QHBoxLayout(sung_stroke_wrap)
        ss_hl.setContentsMargins(0, 0, 0, 0)
        ss_hl.setSpacing(8)
        ss_hl.addWidget(self.chk_sung_stroke, 0)
        ss_hl.addWidget(self.sung_stroke_picker, 1)

        strokes_pair_wrap, self.btn_reset_strokes = _with_reset_btn(
            _make_subgrid2(
                _make_compact_stroke_cell(self.sp_stroke, self.lbl_micro_out_w, self.ed_stroke_col),
                _make_compact_stroke_cell(self.sp_inner_stroke, self.lbl_micro_in_w, self.ed_inner_stroke_col),
                spacing=6,
            ),
            "strokes",
        )
        sf_fx.addWidget(InspectorRow(self.lbl_out_stroke, strokes_pair_wrap))
        sf_fx.addWidget(InspectorRow(self.lbl_sung_stroke, sung_stroke_wrap))

        glow_shadow_wrap, self.btn_reset_glow_shadow = _with_reset_btn(
            _make_subgrid2(
                ScrubNumberField(self.sp_glow_radius, self.lbl_micro_glow),
                ScrubNumberField(self.sp_shadow_depth, self.lbl_micro_shadow),
            ),
            "glow_shadow",
        )
        sf_fx.addWidget(InspectorRow(self.lbl_glow_shadow, glow_shadow_wrap))
        layout.addWidget(self.sec_stroke)

        # Card 4: Karaoke Animation (Collapsed by default; alias sec_adv_extra)
        self.sec_adv_extra = CollapsibleBox(expanded=False)
        ef = _configure_section_body(self.sec_adv_extra)

        self.sp_feather = ScrubbableSpinBox()
        self.sp_feather.setRange(0, 80)
        self.sp_feather.setValue(18)
        self.sp_feather.setSuffix(" px")
        self._fit_compact(self.sp_feather)
        self.sp_feather.valueChanged.connect(self._on_style_edited)
        self.lbl_feather_row = QLabel()
        self.feather_slider_wrap = SliderNumberInput(self.sp_feather, spin_width=68)
        feather_row_wrap, self.btn_reset_feather = _with_reset_btn(self.feather_slider_wrap, "feather")
        ef.addWidget(InspectorRow(self.lbl_feather_row, feather_row_wrap))

        self.lbl_fx_options = QLabel()
        fx_checks_wrap = QWidget()
        fx_checks_wrap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        fx_vl = QVBoxLayout(fx_checks_wrap)
        fx_vl.setContentsMargins(0, 2, 0, 2)
        fx_vl.setSpacing(8)
        self.chk_trans = QCheckBox()
        self.chk_trans.setChecked(True)
        self.chk_glow = QCheckBox()
        self.chk_glow.setChecked(True)
        self.chk_sparkles = QCheckBox()
        self.chk_sparkles.setChecked(True)
        for chk in (self.chk_trans, self.chk_glow, self.chk_sparkles):
            chk.setMinimumHeight(22)
            chk.toggled.connect(self._on_style_edited)
            fx_vl.addWidget(chk)
        ef.addWidget(InspectorRow(self.lbl_fx_options, fx_checks_wrap, align_top=True))
        layout.addWidget(self.sec_adv_extra)

        # Legacy aliases retained for callers inspecting consolidated sections
        self.preset_box = self.sec_basic
        self.sec_adv_layout = self.sec_basic
        self.sec_adv_colors = self.sec_colors
        self.color_box = self.sec_colors
        self.extra_box = self.sec_adv_extra

        # Card 5: Ruby Phonetics (Pinyin / Jyutping, Collapsed by default)
        self.sec_ruby = CollapsibleBox(expanded=False)
        rf_top = _configure_section_body(self.sec_ruby)

        self.lbl_ruby_enable = QLabel()
        self.chk_ruby = QCheckBox()
        self.chk_ruby.setChecked(True)
        self.chk_ruby.toggled.connect(self._on_ruby_enabled_toggled)
        rf_top.addWidget(InspectorRow(self.lbl_ruby_enable, phonetic_inspector.scheme_selector(self)))

        self.ruby_params_wrap = QWidget()
        rfl = QVBoxLayout(self.ruby_params_wrap)
        rfl.setContentsMargins(0, 0, 0, 0)
        rfl.setSpacing(8)
        phonetic_inspector.build_scheme_options(self, rfl)

        self.lbl_ruby_anim_row = QLabel()
        self.chk_ruby_animate = QCheckBox()
        self.chk_ruby_animate.setChecked(True)
        self.chk_ruby_animate.toggled.connect(self._on_style_edited)
        rfl.addWidget(InspectorRow(self.lbl_ruby_anim_row, self.chk_ruby_animate))

        self.chk_ruby_follow_font = QCheckBox()
        self.chk_ruby_follow_font.setChecked(False)
        self.chk_ruby_follow_font.toggled.connect(self._on_ruby_follow_font_toggled)
        self.ruby_font_combo = SearchableFontComboBox()
        self.ruby_font_combo.setText(default_phonetic_font())
        self._fit_compact(self.ruby_font_combo, min_chars=6)
        self.ruby_font_combo.setFixedHeight(28)
        self.ruby_font_combo.fontApplied.connect(self._on_style_edited)
        self.lbl_ruby_font = QLabel()
        rf_font_wrap = QWidget()
        rf_fhl = QHBoxLayout(rf_font_wrap)
        rf_fhl.setContentsMargins(0, 0, 0, 0)
        rf_fhl.setSpacing(8)
        rf_fhl.addWidget(self.chk_ruby_follow_font, 0)
        rf_fhl.addWidget(self.ruby_font_combo, 1)
        rfl.addWidget(InspectorRow(self.lbl_ruby_font, rf_font_wrap))

        self.sp_ruby_size = ScrubbableSpinBox()
        self.sp_ruby_size.setRange(12, 72)
        self.sp_ruby_size.setValue(28)
        self.sp_ruby_size.setSuffix(" px")
        self._fit_compact(self.sp_ruby_size)
        self.sp_ruby_size.valueChanged.connect(self._on_style_edited)
        self.chk_ruby_bold = QCheckBox()
        self.chk_ruby_bold.setChecked(True)
        self.chk_ruby_bold.toggled.connect(self._on_style_edited)
        self.lbl_ruby_size_style = QLabel()
        rb_sz_inner = QWidget()
        rb_sz_hl = QHBoxLayout(rb_sz_inner)
        rb_sz_hl.setContentsMargins(0, 0, 0, 0)
        rb_sz_hl.setSpacing(8)
        rb_sz_hl.addWidget(ScrubNumberField(self.sp_ruby_size), 1)
        rb_sz_hl.addWidget(self.chk_ruby_bold, 0)
        rb_sz_hl.addWidget(self.chk_ruby_anti_collision, 0)
        rb_sz_wrap, self.btn_reset_ruby_size = _with_reset_btn(rb_sz_inner, "ruby_size")
        rfl.addWidget(InspectorRow(self.lbl_ruby_size_style, rb_sz_wrap))

        self.sp_ruby_offset_y = ScrubbableDoubleSpinBox()
        self.sp_ruby_offset_y.setRange(0.0, 60.0)
        self.sp_ruby_offset_y.setSingleStep(1.0)
        self.sp_ruby_offset_y.setValue(10.0)
        self.sp_ruby_offset_y.setSuffix(" px")
        self._fit_compact(self.sp_ruby_offset_y)
        self.sp_ruby_offset_y.valueChanged.connect(self._on_style_edited)

        self.sp_ruby_letter_spacing = ScrubbableDoubleSpinBox()
        self.sp_ruby_letter_spacing.setRange(-2.0, 12.0)
        self.sp_ruby_letter_spacing.setSingleStep(0.5)
        self.sp_ruby_letter_spacing.setValue(0.0)
        self.sp_ruby_letter_spacing.setSuffix(" px")
        self._fit_compact(self.sp_ruby_letter_spacing)
        self.sp_ruby_letter_spacing.valueChanged.connect(self._on_style_edited)
        self.lbl_ruby_spacing = QLabel()
        self.lbl_micro_ruby_y = QLabel()
        self.lbl_micro_ruby_track = QLabel()
        rb_sp_wrap, self.btn_reset_ruby_spacing = _with_reset_btn(
            _make_subgrid2(
                ScrubNumberField(self.sp_ruby_offset_y, self.lbl_micro_ruby_y),
                ScrubNumberField(self.sp_ruby_letter_spacing, self.lbl_micro_ruby_track),
            ),
            "ruby_spacing",
        )
        rfl.addWidget(InspectorRow(self.lbl_ruby_spacing, rb_sp_wrap))

        self.lbl_ruby_color_mode = QLabel()
        self.chk_ruby_follow_colors = QCheckBox()
        self.chk_ruby_follow_colors.setChecked(True)
        self.chk_ruby_follow_colors.toggled.connect(self._on_ruby_follow_colors_toggled)
        rfl.addWidget(InspectorRow(self.lbl_ruby_color_mode, self.chk_ruby_follow_colors))

        self.ed_ruby_unsung = _make_color_edit("#FFFFFF")
        self.ed_ruby_sung = _make_color_edit("#38BDF8")
        self.ed_ruby_stroke = _make_color_edit("#0F172A")
        self.ed_ruby_sung_stroke = _make_color_edit("#FFFFFF")
        self.chk_ruby_follow_stroke = QCheckBox()
        self.chk_ruby_follow_stroke.setChecked(True)
        self.chk_ruby_follow_stroke.toggled.connect(lambda *_: phonetic_inspector.changed(self))
        self.lbl_ruby_unsung_chip = QLabel(self)
        self.lbl_ruby_unsung_chip.hide()
        self.lbl_ruby_sung_chip = QLabel(self)
        self.lbl_ruby_sung_chip.hide()
        self.lbl_ruby_fill_cols = QLabel()
        self.ruby_custom_colors_wrap = InspectorRow(
            self.lbl_ruby_fill_cols,
            _make_subgrid2(
                self._make_labeled_color_cell(self.lbl_ruby_unsung_chip, self.ed_ruby_unsung),
                self._make_labeled_color_cell(self.lbl_ruby_sung_chip, self.ed_ruby_sung),
            ),
        )
        rfl.addWidget(self.ruby_custom_colors_wrap)

        self.sp_ruby_stroke_w = ScrubbableDoubleSpinBox()
        self.sp_ruby_stroke_w.setRange(0.0, 6.0)
        self.sp_ruby_stroke_w.setSingleStep(0.5)
        self.sp_ruby_stroke_w.setValue(2.0)
        self.sp_ruby_stroke_w.setSuffix(" px")
        self._fit_compact(self.sp_ruby_stroke_w)
        self.sp_ruby_stroke_w.valueChanged.connect(self._on_style_edited)
        self.lbl_ruby_stroke = QLabel()
        self.lbl_micro_ruby_stroke_w = QLabel()
        rb_stroke_inner = QWidget()
        rb_st_hl = QHBoxLayout(rb_stroke_inner)
        rb_st_hl.setContentsMargins(0, 0, 0, 0)
        rb_st_hl.setSpacing(6)
        rb_st_hl.addWidget(self.chk_ruby_follow_stroke, 0)
        rb_st_hl.addWidget(ScrubNumberField(self.sp_ruby_stroke_w, self.lbl_micro_ruby_stroke_w), 1)
        rb_stroke_wrap, self.btn_reset_ruby_stroke = _with_reset_btn(rb_stroke_inner, "ruby_stroke")
        rfl.addWidget(InspectorRow(self.lbl_ruby_stroke, rb_stroke_wrap))
        phonetic_inspector.add_independent_strokes(self, rfl)

        self.lbl_ruby_shadow = QLabel()
        self.chk_ruby_shadow = QCheckBox()
        self.chk_ruby_shadow.setChecked(True)
        self.chk_ruby_shadow.toggled.connect(self._on_ruby_shadow_toggled)
        self.sp_ruby_shadow_depth = ScrubbableDoubleSpinBox()
        self.sp_ruby_shadow_depth.setRange(0.0, 12.0)
        self.sp_ruby_shadow_depth.setSingleStep(0.5)
        self.sp_ruby_shadow_depth.setValue(1.8)
        self.sp_ruby_shadow_depth.setSuffix(" px")
        self._fit_compact(self.sp_ruby_shadow_depth)
        self.sp_ruby_shadow_depth.valueChanged.connect(self._on_style_edited)
        rb_shadow_inner = QWidget()
        rb_sh_hl = QHBoxLayout(rb_shadow_inner)
        rb_sh_hl.setContentsMargins(0, 0, 0, 0)
        rb_sh_hl.setSpacing(8)
        rb_sh_hl.addWidget(self.chk_ruby_shadow, 0)
        rb_sh_hl.addWidget(ScrubNumberField(self.sp_ruby_shadow_depth), 1)
        rb_shadow_wrap, self.btn_reset_ruby_shadow = _with_reset_btn(rb_shadow_inner, "ruby_shadow")
        rfl.addWidget(InspectorRow(self.lbl_ruby_shadow, rb_shadow_wrap))

        rf_top.addWidget(self.ruby_params_wrap)
        layout.addWidget(self.sec_ruby)

        # Card 6: Global Subtitle Timing (Pre-roll + Post-roll paired on one row, Offset on second row)
        self.sec_timing = CollapsibleBox(expanded=False)
        tmf = _configure_section_body(self.sec_timing)

        self.sp_timing_pre_roll = ScrubbableSpinBox()
        self.sp_timing_pre_roll.setRange(0, 10000)
        self.sp_timing_pre_roll.setSingleStep(50)
        self.sp_timing_pre_roll.setValue(2000)
        self.sp_timing_pre_roll.setSuffix(" ms")
        self._fit_compact(self.sp_timing_pre_roll)
        self.sp_timing_pre_roll.valueChanged.connect(self._on_style_edited)

        self.sp_timing_post_roll = ScrubbableSpinBox()
        self.sp_timing_post_roll.setRange(0, 10000)
        self.sp_timing_post_roll.setSingleStep(50)
        self.sp_timing_post_roll.setValue(2000)
        self.sp_timing_post_roll.setSuffix(" ms")
        self._fit_compact(self.sp_timing_post_roll)
        self.sp_timing_post_roll.valueChanged.connect(self._on_style_edited)

        self.sp_timing_offset = ScrubbableSpinBox()
        self.sp_timing_offset.setRange(-5000, 5000)
        self.sp_timing_offset.setSingleStep(10)
        self.sp_timing_offset.setValue(-250)
        self.sp_timing_offset.setSuffix(" ms")
        self._fit_compact(self.sp_timing_offset)
        self.sp_timing_offset.valueChanged.connect(self._on_style_edited)

        self.lbl_timing_rolls = QLabel()
        self.lbl_timing_pre_roll = QLabel()
        self.lbl_timing_post_roll = QLabel()
        self.lbl_timing_offset = QLabel()
        bind_scrub_label(self.lbl_timing_offset, self.sp_timing_offset)
        timing_rolls_wrap, self.btn_reset_timing_rolls = _with_reset_btn(
            _make_subgrid2(
                ScrubNumberField(self.sp_timing_pre_roll, self.lbl_timing_pre_roll),
                ScrubNumberField(self.sp_timing_post_roll, self.lbl_timing_post_roll),
            ),
            "timing_rolls",
        )
        timing_offset_wrap, self.btn_reset_timing_offset = _with_reset_btn(
            ScrubNumberField(self.sp_timing_offset),
            "timing_offset",
        )
        tmf.addWidget(InspectorRow(self.lbl_timing_rolls, timing_rolls_wrap))
        tmf.addWidget(InspectorRow(self.lbl_timing_offset, timing_offset_wrap))
        layout.addWidget(self.sec_timing)

        # Card 7: Lyric Entrance & Exit Transitions (Collapsed by default)
        self.sec_transition = CollapsibleBox(expanded=False)
        tf = _configure_section_body(self.sec_transition)

        self.lbl_tr_enable = QLabel()
        self.chk_tr_enabled = QCheckBox()
        self.chk_tr_enabled.setChecked(True)
        self.chk_tr_enabled.toggled.connect(self._on_style_edited)
        tf.addWidget(InspectorRow(self.lbl_tr_enable, self.chk_tr_enabled))

        self.combo_tr_scope = CompactComboBox()
        for skey in ("all_lines", "first_line_only", "paragraph_starts", "non_first_lines"):
            self.combo_tr_scope.addItem("", skey)
        self._fit_compact(self.combo_tr_scope)
        self.combo_tr_scope.setFixedHeight(28)
        self.combo_tr_scope.currentIndexChanged.connect(self._on_style_edited)
        self.lbl_tr_scope = QLabel()
        tf.addWidget(InspectorRow(self.lbl_tr_scope, self.combo_tr_scope))

        def _populate_transition_types(cb: QComboBox, include_same_as_in: bool = False) -> None:
            if include_same_as_in:
                cb.addItem("", "same_as_in")
            for k in (
                "none",
                "fade",
                "slide_up",
                "slide_down",
                "slide_left",
                "slide_right",
                "zoom_in",
                "zoom_out",
                "wipe_lr",
                "blur_focus",
            ):
                cb.addItem("", k)

        def _populate_easings(cb: QComboBox) -> None:
            for k in ("linear", "ease_out_cubic", "ease_in_out", "back_overshoot"):
                cb.addItem("", k)

        def _populate_blur_dirs(cb: QComboBox) -> None:
            for k in ("horizontal", "vertical", "both"):
                cb.addItem("", k)

        # Entrance phase
        self.lbl_tr_in_dur = QLabel()
        self.chk_tr_in_enabled = QCheckBox()
        self.chk_tr_in_enabled.setChecked(True)
        self.chk_tr_in_enabled.toggled.connect(self._on_style_edited)
        self.sp_tr_in_dur = ScrubbableSpinBox()
        self.sp_tr_in_dur.setRange(0, 3000)
        self.sp_tr_in_dur.setValue(350)
        self.sp_tr_in_dur.setSuffix(" ms")
        self._fit_compact(self.sp_tr_in_dur)
        self.sp_tr_in_dur.valueChanged.connect(self._on_style_edited)
        tr_in_dur_inner = QWidget()
        tid_hl = QHBoxLayout(tr_in_dur_inner)
        tid_hl.setContentsMargins(0, 0, 0, 0)
        tid_hl.setSpacing(8)
        tid_hl.addWidget(self.chk_tr_in_enabled, 0)
        tid_hl.addWidget(ScrubNumberField(self.sp_tr_in_dur), 1)
        tr_in_dur_wrap, self.btn_reset_tr_in_dur = _with_reset_btn(tr_in_dur_inner, "tr_in_dur")
        tf.addWidget(InspectorRow(self.lbl_tr_in_dur, tr_in_dur_wrap))

        self.combo_tr_in_type = CompactComboBox()
        _populate_transition_types(self.combo_tr_in_type, include_same_as_in=False)
        self._fit_compact(self.combo_tr_in_type)
        self.combo_tr_in_type.setFixedHeight(28)
        self.combo_tr_in_type.currentIndexChanged.connect(self._on_style_edited)
        self.lbl_tr_in_type = QLabel()
        tf.addWidget(InspectorRow(self.lbl_tr_in_type, self.combo_tr_in_type))

        self.combo_tr_in_easing = CompactComboBox()
        _populate_easings(self.combo_tr_in_easing)
        self._fit_compact(self.combo_tr_in_easing)
        self.combo_tr_in_easing.setFixedHeight(28)
        self.combo_tr_in_easing.currentIndexChanged.connect(self._on_style_edited)
        self.lbl_tr_in_easing = QLabel()
        tf.addWidget(InspectorRow(self.lbl_tr_in_easing, self.combo_tr_in_easing))

        self.sp_tr_in_blur = ScrubbableDoubleSpinBox()
        self.sp_tr_in_blur.setRange(0.0, 32.0)
        self.sp_tr_in_blur.setValue(0.0)
        self.sp_tr_in_blur.setSuffix(" px")
        self._fit_compact(self.sp_tr_in_blur)
        self.sp_tr_in_blur.valueChanged.connect(self._on_style_edited)
        self.combo_tr_in_blur_dir = CompactComboBox()
        _populate_blur_dirs(self.combo_tr_in_blur_dir)
        self._fit_compact(self.combo_tr_in_blur_dir)
        self.combo_tr_in_blur_dir.setFixedHeight(28)
        self.combo_tr_in_blur_dir.currentIndexChanged.connect(self._on_style_edited)
        self.lbl_tr_in_blur = QLabel()
        tr_in_blur_wrap, self.btn_reset_tr_in_blur = _with_reset_btn(
            _make_subgrid2(ScrubNumberField(self.sp_tr_in_blur), self.combo_tr_in_blur_dir),
            "tr_in_blur",
        )
        tf.addWidget(InspectorRow(self.lbl_tr_in_blur, tr_in_blur_wrap))

        self.sp_tr_in_spacing = ScrubbableDoubleSpinBox()
        self.sp_tr_in_spacing.setRange(-30.0, 60.0)
        self.sp_tr_in_spacing.setValue(0.0)
        self.sp_tr_in_spacing.setSuffix(" px")
        self._fit_compact(self.sp_tr_in_spacing)
        self.sp_tr_in_spacing.valueChanged.connect(self._on_style_edited)
        self.lbl_tr_in_spacing = QLabel()
        tr_in_sp_wrap, self.btn_reset_tr_in_spacing = _with_reset_btn(
            ScrubNumberField(self.sp_tr_in_spacing),
            "tr_in_spacing",
        )
        tf.addWidget(InspectorRow(self.lbl_tr_in_spacing, tr_in_sp_wrap))

        self.sp_tr_in_dist = ScrubbableDoubleSpinBox()
        self.sp_tr_in_dist.setRange(0.0, 300.0)
        self.sp_tr_in_dist.setValue(42.0)
        self.sp_tr_in_dist.setSuffix(" px")
        self._fit_compact(self.sp_tr_in_dist)
        self.sp_tr_in_dist.valueChanged.connect(self._on_style_edited)
        self.sp_tr_in_scale = ScrubbableDoubleSpinBox()
        self.sp_tr_in_scale.setRange(20.0, 200.0)
        self.sp_tr_in_scale.setValue(85.0)
        self.sp_tr_in_scale.setSuffix(" %")
        self._fit_compact(self.sp_tr_in_scale)
        self.sp_tr_in_scale.valueChanged.connect(self._on_style_edited)
        self.lbl_tr_in_dist_scale = QLabel()
        tr_in_ds_wrap, self.btn_reset_tr_in_dist_scale = _with_reset_btn(
            _make_subgrid2(ScrubNumberField(self.sp_tr_in_dist), ScrubNumberField(self.sp_tr_in_scale)),
            "tr_in_dist_scale",
        )
        tf.addWidget(InspectorRow(self.lbl_tr_in_dist_scale, tr_in_ds_wrap))

        # Exit phase
        self.lbl_tr_out_dur = QLabel()
        self.chk_tr_out_enabled = QCheckBox()
        self.chk_tr_out_enabled.setChecked(True)
        self.chk_tr_out_enabled.toggled.connect(self._on_style_edited)
        self.sp_tr_out_dur = ScrubbableSpinBox()
        self.sp_tr_out_dur.setRange(0, 3000)
        self.sp_tr_out_dur.setValue(350)
        self.sp_tr_out_dur.setSuffix(" ms")
        self._fit_compact(self.sp_tr_out_dur)
        self.sp_tr_out_dur.valueChanged.connect(self._on_style_edited)
        tr_out_dur_inner = QWidget()
        tod_hl = QHBoxLayout(tr_out_dur_inner)
        tod_hl.setContentsMargins(0, 0, 0, 0)
        tod_hl.setSpacing(8)
        tod_hl.addWidget(self.chk_tr_out_enabled, 0)
        tod_hl.addWidget(ScrubNumberField(self.sp_tr_out_dur), 1)
        tr_out_dur_wrap, self.btn_reset_tr_out_dur = _with_reset_btn(tr_out_dur_inner, "tr_out_dur")
        tf.addWidget(InspectorRow(self.lbl_tr_out_dur, tr_out_dur_wrap))

        self.combo_tr_out_type = CompactComboBox()
        _populate_transition_types(self.combo_tr_out_type, include_same_as_in=True)
        self._fit_compact(self.combo_tr_out_type)
        self.combo_tr_out_type.setFixedHeight(28)
        self.combo_tr_out_type.currentIndexChanged.connect(self._on_transition_out_type_changed)
        self.lbl_tr_out_type = QLabel()
        tf.addWidget(InspectorRow(self.lbl_tr_out_type, self.combo_tr_out_type))

        # Independent exit parameters (shown when out_type != "same_as_in")
        self.tr_out_extra_wrap = QWidget()
        tof = QVBoxLayout(self.tr_out_extra_wrap)
        tof.setContentsMargins(0, 0, 0, 0)
        tof.setSpacing(8)
        self.combo_tr_out_easing = CompactComboBox()
        _populate_easings(self.combo_tr_out_easing)
        self._fit_compact(self.combo_tr_out_easing)
        self.combo_tr_out_easing.setFixedHeight(28)
        self.combo_tr_out_easing.currentIndexChanged.connect(self._on_style_edited)
        self.lbl_tr_out_easing = QLabel()
        tof.addWidget(InspectorRow(self.lbl_tr_out_easing, self.combo_tr_out_easing))

        self.sp_tr_out_blur = ScrubbableDoubleSpinBox()
        self.sp_tr_out_blur.setRange(0.0, 32.0)
        self.sp_tr_out_blur.setValue(0.0)
        self.sp_tr_out_blur.setSuffix(" px")
        self._fit_compact(self.sp_tr_out_blur)
        self.sp_tr_out_blur.valueChanged.connect(self._on_style_edited)
        self.combo_tr_out_blur_dir = CompactComboBox()
        _populate_blur_dirs(self.combo_tr_out_blur_dir)
        self._fit_compact(self.combo_tr_out_blur_dir)
        self.combo_tr_out_blur_dir.setFixedHeight(28)
        self.combo_tr_out_blur_dir.currentIndexChanged.connect(self._on_style_edited)
        self.lbl_tr_out_blur = QLabel()
        tr_out_blur_wrap, self.btn_reset_tr_out_blur = _with_reset_btn(
            _make_subgrid2(ScrubNumberField(self.sp_tr_out_blur), self.combo_tr_out_blur_dir),
            "tr_out_blur",
        )
        tof.addWidget(InspectorRow(self.lbl_tr_out_blur, tr_out_blur_wrap))

        self.sp_tr_out_spacing = ScrubbableDoubleSpinBox()
        self.sp_tr_out_spacing.setRange(-30.0, 60.0)
        self.sp_tr_out_spacing.setValue(0.0)
        self.sp_tr_out_spacing.setSuffix(" px")
        self._fit_compact(self.sp_tr_out_spacing)
        self.sp_tr_out_spacing.valueChanged.connect(self._on_style_edited)
        self.lbl_tr_out_spacing = QLabel()
        tr_out_sp_wrap, self.btn_reset_tr_out_spacing = _with_reset_btn(
            ScrubNumberField(self.sp_tr_out_spacing),
            "tr_out_spacing",
        )
        tof.addWidget(InspectorRow(self.lbl_tr_out_spacing, tr_out_sp_wrap))

        self.sp_tr_out_dist = ScrubbableDoubleSpinBox()
        self.sp_tr_out_dist.setRange(0.0, 300.0)
        self.sp_tr_out_dist.setValue(42.0)
        self.sp_tr_out_dist.setSuffix(" px")
        self._fit_compact(self.sp_tr_out_dist)
        self.sp_tr_out_dist.valueChanged.connect(self._on_style_edited)
        self.sp_tr_out_scale = ScrubbableDoubleSpinBox()
        self.sp_tr_out_scale.setRange(20.0, 200.0)
        self.sp_tr_out_scale.setValue(85.0)
        self.sp_tr_out_scale.setSuffix(" %")
        self._fit_compact(self.sp_tr_out_scale)
        self.sp_tr_out_scale.valueChanged.connect(self._on_style_edited)
        self.lbl_tr_out_dist_scale = QLabel()
        tr_out_ds_wrap, self.btn_reset_tr_out_dist_scale = _with_reset_btn(
            _make_subgrid2(ScrubNumberField(self.sp_tr_out_dist), ScrubNumberField(self.sp_tr_out_scale)),
            "tr_out_dist_scale",
        )
        tof.addWidget(InspectorRow(self.lbl_tr_out_dist_scale, tr_out_ds_wrap))
        self.tr_out_extra_wrap.hide()
        tf.addWidget(self.tr_out_extra_wrap)
        layout.addWidget(self.sec_transition)

        # Card 8: Intro Countdown Indicator (Volume Bars / KTV Dots / etc.)
        self.sec_indicator = CollapsibleBox(expanded=False)
        indf = _configure_section_body(self.sec_indicator)

        self.lbl_ind_enable = QLabel()
        self.chk_ind_enabled = QCheckBox()
        self.chk_ind_enabled.setChecked(True)
        self.chk_ind_enabled.toggled.connect(self._on_style_edited)
        indf.addWidget(InspectorRow(self.lbl_ind_enable, self.chk_ind_enabled))

        quick_wrap = QWidget()
        quick_row = QHBoxLayout(quick_wrap)
        quick_row.setContentsMargins(0, 0, 0, 0)
        quick_row.setSpacing(4)
        self.btn_ind_quick_bars = QPushButton()
        self.btn_ind_quick_dots = QPushButton()
        self.btn_ind_quick_num = QPushButton()
        self.btn_ind_quick_bar = QPushButton()
        for qkey, qbtn in (
            ("volume_bars", self.btn_ind_quick_bars),
            ("dots", self.btn_ind_quick_dots),
            ("numeric", self.btn_ind_quick_num),
            ("progress_bar", self.btn_ind_quick_bar),
        ):
            qbtn.setObjectName("CompactChipBtn")
            qbtn.setFixedHeight(26)
            qbtn.setMinimumWidth(0)
            qbtn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            qbtn.clicked.connect(lambda _=False, k=qkey: self._apply_indicator_quick_preset(k))
            quick_row.addWidget(qbtn, 1)
        self.lbl_ind_quick = QLabel()
        indf.addWidget(InspectorRow(self.lbl_ind_quick, quick_wrap))

        self.sp_ind_dur = ScrubbableSpinBox()
        self.sp_ind_dur.setRange(500, 15000)
        self.sp_ind_dur.setSingleStep(250)
        self.sp_ind_dur.setValue(4000)
        self.sp_ind_dur.setSuffix(" ms")
        self._fit_compact(self.sp_ind_dur)
        self.sp_ind_dur.valueChanged.connect(self._on_style_edited)
        self.chk_ind_beat_sync = QCheckBox()
        self.chk_ind_beat_sync.setChecked(True)
        self.chk_ind_beat_sync.toggled.connect(self._on_style_edited)
        self.lbl_ind_dur = QLabel()
        ind_dur_inner = QWidget()
        id_hl = QHBoxLayout(ind_dur_inner)
        id_hl.setContentsMargins(0, 0, 0, 0)
        id_hl.setSpacing(8)
        id_hl.addWidget(ScrubNumberField(self.sp_ind_dur), 1)
        id_hl.addWidget(self.chk_ind_beat_sync, 0)
        ind_dur_wrap, self.btn_reset_ind_dur = _with_reset_btn(ind_dur_inner, "ind_dur")
        indf.addWidget(InspectorRow(self.lbl_ind_dur, ind_dur_wrap))

        self.lbl_ind_para_gap = QLabel()
        self.chk_ind_new_para = QCheckBox()
        self.chk_ind_new_para.setChecked(True)
        self.chk_ind_new_para.toggled.connect(self._on_style_edited)
        self.sp_ind_para_gap = ScrubbableSpinBox()
        self.sp_ind_para_gap.setRange(1000, 15000)
        self.sp_ind_para_gap.setSingleStep(500)
        self.sp_ind_para_gap.setValue(4000)
        self.sp_ind_para_gap.setSuffix(" ms")
        self._fit_compact(self.sp_ind_para_gap)
        self.sp_ind_para_gap.valueChanged.connect(self._on_style_edited)
        ind_pg_inner = QWidget()
        ipg_hl = QHBoxLayout(ind_pg_inner)
        ipg_hl.setContentsMargins(0, 0, 0, 0)
        ipg_hl.setSpacing(8)
        ipg_hl.addWidget(self.chk_ind_new_para, 0)
        ipg_hl.addWidget(ScrubNumberField(self.sp_ind_para_gap), 1)
        ind_pg_wrap, self.btn_reset_ind_para_gap = _with_reset_btn(ind_pg_inner, "ind_para_gap")
        indf.addWidget(InspectorRow(self.lbl_ind_para_gap, ind_pg_wrap))

        self.combo_ind_type = CompactComboBox()
        for itype in ("dots", "volume_bars", "numeric", "stars", "notes", "progress_bar"):
            self.combo_ind_type.addItem("", itype)
        self._fit_compact(self.combo_ind_type)
        self.combo_ind_type.setFixedHeight(28)
        self.combo_ind_type.currentIndexChanged.connect(self._on_style_edited)
        self.lbl_ind_type = QLabel()
        indf.addWidget(InspectorRow(self.lbl_ind_type, self.combo_ind_type))

        self.combo_ind_mode = CompactComboBox()
        self.combo_ind_mode.addItem("", "vanish")
        self.combo_ind_mode.addItem("", "overlay_sweep")
        self._fit_compact(self.combo_ind_mode)
        self.combo_ind_mode.setFixedHeight(28)
        self.combo_ind_mode.currentIndexChanged.connect(self._on_style_edited)
        self.lbl_ind_mode = QLabel()
        indf.addWidget(InspectorRow(self.lbl_ind_mode, self.combo_ind_mode))

        self.sp_ind_off_x = ScrubbableDoubleSpinBox()
        self.sp_ind_off_x.setRange(-400.0, 400.0)
        self.sp_ind_off_x.setSuffix(" px")
        self._fit_compact(self.sp_ind_off_x)
        self.sp_ind_off_x.valueChanged.connect(self._on_style_edited)
        self.sp_ind_off_y = ScrubbableDoubleSpinBox()
        self.sp_ind_off_y.setRange(-400.0, 400.0)
        self.sp_ind_off_y.setSuffix(" px")
        self._fit_compact(self.sp_ind_off_y)
        self.sp_ind_off_y.valueChanged.connect(self._on_style_edited)
        self.lbl_ind_pos = QLabel()
        ind_pos_wrap, self.btn_reset_ind_pos = _with_reset_btn(
            _make_subgrid2(ScrubNumberField(self.sp_ind_off_x, "X"), ScrubNumberField(self.sp_ind_off_y, "Y")),
            "ind_pos",
        )
        indf.addWidget(InspectorRow(self.lbl_ind_pos, ind_pos_wrap))

        self.sp_ind_gap = ScrubbableDoubleSpinBox()
        self.sp_ind_gap.setRange(-100.0, 200.0)
        self.sp_ind_gap.setValue(14.0)
        self.sp_ind_gap.setSuffix(" px")
        self._fit_compact(self.sp_ind_gap)
        self.sp_ind_gap.valueChanged.connect(self._on_style_edited)
        self.sp_ind_size = ScrubbableDoubleSpinBox()
        self.sp_ind_size.setRange(6.0, 120.0)
        self.sp_ind_size.setValue(22.0)
        self.sp_ind_size.setSuffix(" px")
        self._fit_compact(self.sp_ind_size)
        self.sp_ind_size.valueChanged.connect(self._on_style_edited)
        self.lbl_ind_gap_size = QLabel()
        ind_gs_wrap, self.btn_reset_ind_gap_size = _with_reset_btn(
            _make_subgrid2(ScrubNumberField(self.sp_ind_gap), ScrubNumberField(self.sp_ind_size)),
            "ind_gap_size",
        )
        indf.addWidget(InspectorRow(self.lbl_ind_gap_size, ind_gs_wrap))

        self.sp_ind_bar_w = ScrubbableDoubleSpinBox()
        self.sp_ind_bar_w.setRange(4.0, 260.0)
        self.sp_ind_bar_w.setValue(14.0)
        self.sp_ind_bar_w.setSuffix(" px")
        self._fit_compact(self.sp_ind_bar_w)
        self.sp_ind_bar_w.valueChanged.connect(self._on_style_edited)
        self.sp_ind_count = ScrubbableSpinBox()
        self.sp_ind_count.setRange(1, 12)
        self.sp_ind_count.setValue(4)
        self._fit_compact(self.sp_ind_count)
        self.sp_ind_count.valueChanged.connect(self._on_style_edited)
        self.lbl_ind_width_cnt = QLabel()
        ind_wc_wrap, self.btn_reset_ind_width_cnt = _with_reset_btn(
            _make_subgrid2(ScrubNumberField(self.sp_ind_bar_w), ScrubNumberField(self.sp_ind_count)),
            "ind_width_cnt",
        )
        indf.addWidget(InspectorRow(self.lbl_ind_width_cnt, ind_wc_wrap))

        self.sp_ind_item_sp = ScrubbableDoubleSpinBox()
        self.sp_ind_item_sp.setRange(0.0, 80.0)
        self.sp_ind_item_sp.setValue(10.0)
        self.sp_ind_item_sp.setSuffix(" px")
        self._fit_compact(self.sp_ind_item_sp)
        self.sp_ind_item_sp.valueChanged.connect(self._on_style_edited)
        self.sp_ind_ratio = ScrubbableDoubleSpinBox()
        self.sp_ind_ratio.setRange(0.25, 5.0)
        self.sp_ind_ratio.setSingleStep(0.25)
        self.sp_ind_ratio.setValue(1.0)
        self._fit_compact(self.sp_ind_ratio)
        self.sp_ind_ratio.valueChanged.connect(self._on_style_edited)
        self.lbl_ind_sp_ratio = QLabel()
        ind_sr_wrap, self.btn_reset_ind_sp_ratio = _with_reset_btn(
            _make_subgrid2(ScrubNumberField(self.sp_ind_item_sp), ScrubNumberField(self.sp_ind_ratio)),
            "ind_sp_ratio",
        )
        indf.addWidget(InspectorRow(self.lbl_ind_sp_ratio, ind_sr_wrap))

        self.combo_ind_align = CompactComboBox()
        self.combo_ind_align.addItem("", "left")
        self.combo_ind_align.addItem("", "center")
        self.combo_ind_align.addItem("", "right")
        self._fit_compact(self.combo_ind_align)
        self.combo_ind_align.setFixedHeight(28)
        self.combo_ind_align.currentIndexChanged.connect(self._on_style_edited)
        self.lbl_ind_align = QLabel()
        indf.addWidget(InspectorRow(self.lbl_ind_align, self.combo_ind_align))

        self.combo_ind_direction = CompactComboBox()
        self.combo_ind_direction.addItem("", "rtl")
        self.combo_ind_direction.addItem("", "ltr")
        self._fit_compact(self.combo_ind_direction)
        self.combo_ind_direction.setFixedHeight(28)
        self.combo_ind_direction.currentIndexChanged.connect(self._on_style_edited)
        self.lbl_ind_direction = QLabel()
        indf.addWidget(InspectorRow(self.lbl_ind_direction, self.combo_ind_direction))

        self.ed_ind_fill = _make_color_edit("#FACC15")
        self.ed_ind_stroke = _make_color_edit("#0F172A")
        self.ed_ind_ov_fill = _make_color_edit("#2563EB")
        self.ed_ind_ov_stroke = _make_color_edit("#FFFFFF")
        self.lbl_ind_fill_chip = QLabel(self)
        self.lbl_ind_fill_chip.hide()
        self.lbl_ind_stroke_chip = QLabel(self)
        self.lbl_ind_stroke_chip.hide()
        self.lbl_ind_ov_fill_chip = QLabel(self)
        self.lbl_ind_ov_fill_chip.hide()
        self.lbl_ind_ov_stroke_chip = QLabel(self)
        self.lbl_ind_ov_stroke_chip.hide()

        self.lbl_ind_base_cols = QLabel()
        indf.addWidget(
            InspectorRow(
                self.lbl_ind_base_cols,
                _make_subgrid2(
                    self._make_labeled_color_cell(self.lbl_ind_fill_chip, self.ed_ind_fill),
                    self._make_labeled_color_cell(self.lbl_ind_stroke_chip, self.ed_ind_stroke),
                ),
            )
        )
        self.lbl_ind_ov_cols = QLabel()
        indf.addWidget(
            InspectorRow(
                self.lbl_ind_ov_cols,
                _make_subgrid2(
                    self._make_labeled_color_cell(self.lbl_ind_ov_fill_chip, self.ed_ind_ov_fill),
                    self._make_labeled_color_cell(self.lbl_ind_ov_stroke_chip, self.ed_ind_ov_stroke),
                ),
            )
        )

        self.sp_ind_stroke_w = ScrubbableDoubleSpinBox()
        self.sp_ind_stroke_w.setRange(0.0, 12.0)
        self.sp_ind_stroke_w.setValue(2.0)
        self.sp_ind_stroke_w.setSuffix(" px")
        self._fit_compact(self.sp_ind_stroke_w)
        self.sp_ind_stroke_w.valueChanged.connect(self._on_style_edited)
        self.lbl_ind_stroke_w = QLabel()
        self.lbl_ind_stroke_shadow = self.lbl_ind_stroke_w
        ind_stroke_wrap, self.btn_reset_ind_stroke_w = _with_reset_btn(
            ScrubNumberField(self.sp_ind_stroke_w),
            "ind_stroke_w",
        )
        indf.addWidget(InspectorRow(self.lbl_ind_stroke_w, ind_stroke_wrap))

        self.lbl_ind_shadow_row = QLabel()
        self.chk_ind_shadow = QCheckBox()
        self.chk_ind_shadow.setChecked(True)
        self.chk_ind_shadow.toggled.connect(self._on_ind_shadow_toggled)
        self.sp_ind_shadow_depth = ScrubbableDoubleSpinBox()
        self.sp_ind_shadow_depth.setRange(0.0, 12.0)
        self.sp_ind_shadow_depth.setSingleStep(0.5)
        self.sp_ind_shadow_depth.setValue(2.0)
        self.sp_ind_shadow_depth.setSuffix(" px")
        self._fit_compact(self.sp_ind_shadow_depth)
        self.sp_ind_shadow_depth.valueChanged.connect(self._on_style_edited)
        ind_sh_inner = QWidget()
        ish_hl = QHBoxLayout(ind_sh_inner)
        ish_hl.setContentsMargins(0, 0, 0, 0)
        ish_hl.setSpacing(8)
        ish_hl.addWidget(self.chk_ind_shadow, 0)
        ish_hl.addWidget(ScrubNumberField(self.sp_ind_shadow_depth), 1)
        ind_sh_wrap, self.btn_reset_ind_shadow = _with_reset_btn(ind_sh_inner, "ind_shadow")
        indf.addWidget(InspectorRow(self.lbl_ind_shadow_row, ind_sh_wrap))

        self.lbl_ind_blink = QLabel()
        self.chk_ind_blink = QCheckBox()
        self.chk_ind_blink.setChecked(False)
        self.chk_ind_blink.toggled.connect(self._on_style_edited)
        self.sp_ind_blink_cnt = ScrubbableSpinBox()
        self.sp_ind_blink_cnt.setRange(1, 12)
        self.sp_ind_blink_cnt.setValue(3)
        self._fit_compact(self.sp_ind_blink_cnt)
        self.sp_ind_blink_cnt.valueChanged.connect(self._on_style_edited)
        self.sp_ind_blink_ratio = ScrubbableDoubleSpinBox()
        self.sp_ind_blink_ratio.setRange(10.0, 100.0)
        self.sp_ind_blink_ratio.setSingleStep(10.0)
        self.sp_ind_blink_ratio.setValue(100.0)
        self.sp_ind_blink_ratio.setSuffix(" %")
        self._fit_compact(self.sp_ind_blink_ratio)
        self.sp_ind_blink_ratio.valueChanged.connect(self._on_style_edited)
        ind_bl_inner = QWidget()
        ibl_hl = QHBoxLayout(ind_bl_inner)
        ibl_hl.setContentsMargins(0, 0, 0, 0)
        ibl_hl.setSpacing(6)
        ibl_hl.addWidget(self.chk_ind_blink, 0)
        ibl_hl.addWidget(ScrubNumberField(self.sp_ind_blink_cnt), 1)
        ibl_hl.addWidget(ScrubNumberField(self.sp_ind_blink_ratio), 1)
        ind_bl_wrap, self.btn_reset_ind_blink = _with_reset_btn(ind_bl_inner, "ind_blink")
        indf.addWidget(InspectorRow(self.lbl_ind_blink, ind_bl_wrap))

        layout.addWidget(self.sec_indicator)

        # Backward-compatible attribute aliases (consolidated into sec_transition & sec_indicator)
        self.sp_fade_in = self.sp_tr_in_dur
        self.sp_fade_out = self.sp_tr_out_dur
        self.chk_countdown = self.chk_ind_enabled
        self.lbl_fade_row = self.lbl_tr_scope

        # Legacy hidden labels retained if inspected
        self.lbl_template = QLabel(self)
        self.lbl_template.hide()

        layout.addStretch()
        self._update_style_dependent_states()
        self._refresh_color_swatches()
        return self._wrap_scroll(w)

    def _make_labeled_color_cell(self, lbl: QLabel, line_edit: QLineEdit, compact: bool = False) -> QWidget:
        pill = ColorSwatchPill(label=lbl, line_edit=line_edit, compact=compact)
        pill.clicked.connect(lambda _=False, ed=line_edit: self._pick_color_for_edit(ed))
        self.color_swatches[line_edit] = pill
        return pill

    def _make_color_picker_row(self, line_edit: QLineEdit, compact: bool = False) -> QWidget:
        if line_edit.parent() is None:
            line_edit.setParent(self)
            line_edit.hide()
        pill = ColorSwatchPill(label=None, line_edit=line_edit, compact=True)
        pill.clicked.connect(lambda _=False, ed=line_edit: self._pick_color_for_edit(ed))
        self.color_swatches[line_edit] = pill
        return pill

    def _pick_color_for_edit(self, line_edit: QLineEdit) -> None:
        current = QColor(line_edit.text().strip() or "#FFFFFF")
        dlg = QColorDialog(current, self)
        dlg.setWindowTitle(tr(self.ui_lang, "sec_style_colors").rstrip(":："))
        logo_icon = load_app_logo_icon()
        if not logo_icon.isNull():
            dlg.setWindowIcon(logo_icon)
        dlg.setStyleSheet(build_studio_qss())
        if sys.platform == "win32":
            dlg.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog, True)
        apply_windows_dark_titlebar(dlg)
        if dlg.exec() == QColorDialog.DialogCode.Accepted:
            chosen = dlg.currentColor()
            if chosen.isValid():
                self._set_color_hex(line_edit, chosen.name().upper())

    def _set_color_hex(self, line_edit: QLineEdit, hex_str: str) -> None:
        line_edit.setText(hex_str)
        self._refresh_color_swatches()
        self._on_style_edited()

    def _refresh_color_swatches(self) -> None:
        for ed, btn in self.color_swatches.items():
            txt = ed.text().strip()
            if isinstance(btn, ColorSwatchPill):
                btn.set_color(txt)
            else:
                c = QColor(txt)
                bg = c.name() if c.isValid() else "#232327"
                btn.setStyleSheet(
                    f"QPushButton#ColorSwatchBtn {{ background-color: {bg}; border: none; border-radius: 3px; }}"
                )

    @staticmethod
    def _hbox_pair(w1: QWidget, w2: QWidget) -> QWidget:
        box = QWidget()
        hb = QHBoxLayout(box)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.setSpacing(4)
        hb.addWidget(w1, 1)
        hb.addWidget(w2, 1)
        return box

    def _build_export_tab(self) -> QWidget:
        outer = QWidget()
        outer.setMinimumWidth(0)
        outer_l = QVBoxLayout(outer)
        outer_l.setContentsMargins(0, 0, 0, 0)
        outer_l.setSpacing(0)

        self._render_cancel_requested = False
        self._export_panel_mode = "burn_in"
        self._burn_in_format_key = "mp4_h264"
        self._alpha_format_key = "mov_prores4444"
        self._burn_in_audio_cfg = "dual"
        self._alpha_audio_cfg = "mute"
        self._selected_sub_format = "ass"

        # Hidden compatibility widgets preserved for existing APIs / tests
        self.comp_container = CompactComboBox(self)
        self.comp_container.addItem("", "mp4")
        self.comp_container.addItem("", "mkv")
        self.comp_container.addItem("", "mov")
        self.comp_container.addItem("", "webm")
        self.comp_container.hide()
        self.lbl_container = QLabel(self)
        self.lbl_container.hide()
        self.lbl_export_scope = QLabel(self)
        self.lbl_export_scope.hide()
        self.lbl_proj_deps = QLabel(self)
        self.lbl_proj_deps.hide()
        self.lbl_proj_deps_val = QLabel("-", self)
        self.lbl_proj_deps_val.hide()

        self.ed_bg_media = QLineEdit(self)
        self.ed_bg_media.hide()
        self.ed_bg_media.textChanged.connect(lambda _t: self._sync_export_media_pills())
        self.ed_inst_audio.hide()
        self.ed_inst_audio.textChanged.connect(lambda _t: self._sync_export_media_pills())

        self.btn_export_ass = QPushButton(self)
        self.btn_export_ass.hide()
        self.btn_export_ass.clicked.connect(self._export_ass)
        self.btn_export_srt = QPushButton(self)
        self.btn_export_srt.hide()
        self.btn_export_srt.clicked.connect(self._export_srt)
        self.btn_export_lrc = QPushButton(self)
        self.btn_export_lrc.hide()
        self.btn_export_lrc.clicked.connect(self._export_lrc)
        self.btn_export_elrc = QPushButton(self)
        self.btn_export_elrc.hide()
        self.btn_export_elrc.clicked.connect(self._export_elrc)

        self.btn_prores = QPushButton(self)
        self.btn_prores.hide()
        self.btn_prores.clicked.connect(lambda: self._export_video_mode("prores"))
        self.btn_hevc_alpha = QPushButton(self)
        self.btn_hevc_alpha.hide()
        self.btn_hevc_alpha.clicked.connect(lambda: self._export_video_mode("hevc_alpha"))
        self.btn_qtrle = QPushButton(self)
        self.btn_qtrle.hide()
        self.btn_qtrle.clicked.connect(lambda: self._export_video_mode("qtrle"))
        self.btn_webm_alpha = QPushButton(self)
        self.btn_webm_alpha.hide()
        self.btn_webm_alpha.clicked.connect(lambda: self._export_video_mode("webm"))

        self.btn_exp_kpack = QPushButton(self)
        self.btn_exp_kpack.hide()
        self.btn_exp_kpack.clicked.connect(lambda _=False: self._export_kpack_dialog())
        self.btn_imp_kpack = QPushButton(self)
        self.btn_imp_kpack.hide()
        self.btn_imp_kpack.clicked.connect(lambda _=False: self._import_kpack_dialog())
        self.btn_export_kproj_as = QPushButton(self)
        self.btn_export_kproj_as.hide()
        self.btn_export_kproj_as.clicked.connect(lambda _=False: self._save_project_dialog())

        # Stage 1: Pinned Top Header (3-Mode Segmented Control + Project Packaging '...' Popover)
        self._export_header_bar = QFrame()
        self._export_header_bar.setObjectName("ExportHeaderBar")
        eh_l = QHBoxLayout(self._export_header_bar)
        eh_l.setContentsMargins(12, 10, 12, 10)
        eh_l.setSpacing(8)

        self.export_mode_track = QFrame()
        self.export_mode_track.setObjectName("SegmentedTrack")
        self.export_mode_track.setFixedHeight(30)
        mt_l = QHBoxLayout(self.export_mode_track)
        mt_l.setContentsMargins(2, 2, 2, 2)
        mt_l.setSpacing(2)

        self.export_mode_group = QButtonGroup(self)
        self.export_mode_group.setExclusive(True)
        self.btn_exp_mode_burn = QPushButton()
        self.btn_exp_mode_alpha = QPushButton()
        self.btn_exp_mode_subs = QPushButton()
        for idx_m, (btn_m, mode_k) in enumerate((
            (self.btn_exp_mode_burn, "burn_in"),
            (self.btn_exp_mode_alpha, "alpha"),
            (self.btn_exp_mode_subs, "subtitles"),
        )):
            btn_m.setObjectName("SegmentedTabBtn")
            btn_m.setCheckable(True)
            btn_m.setMinimumWidth(0)
            btn_m.setFixedHeight(24)
            btn_m.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn_m.setCursor(Qt.CursorShape.PointingHandCursor)
            self.export_mode_group.addButton(btn_m, idx_m)
            btn_m.clicked.connect(lambda _=False, mk=mode_k: self._set_export_panel_mode(mk))
            mt_l.addWidget(btn_m, 1)
        self.btn_exp_mode_burn.setChecked(True)

        self.btn_export_utils = QPushButton()
        self.btn_export_utils.setObjectName("InspectorIconBtn")
        self.btn_export_utils.setFixedSize(28, 28)
        self.btn_export_utils.setIcon(make_transport_icon("more_dots"))
        self.btn_export_utils.setIconSize(QSize(14, 14))
        self.btn_export_utils.setCursor(Qt.CursorShape.PointingHandCursor)

        self.export_utils_menu = QMenu(self.btn_export_utils)
        self.act_export_deps_status = self.export_utils_menu.addAction("")
        self.act_export_deps_status.setEnabled(False)
        self.export_utils_menu.addSeparator()
        self.act_utils_kpack = self.export_utils_menu.addAction("")
        self.act_utils_kpack.triggered.connect(lambda _=False: self._export_kpack_dialog())
        self.act_utils_unpack = self.export_utils_menu.addAction("")
        self.act_utils_unpack.triggered.connect(lambda _=False: self._import_kpack_dialog())
        self.act_utils_kproj = self.export_utils_menu.addAction("")
        self.act_utils_kproj.triggered.connect(lambda _=False: self._save_project_dialog())
        self.btn_export_utils.clicked.connect(
            lambda _=False: self.export_utils_menu.exec(
                self.btn_export_utils.mapToGlobal(QPoint(0, self.btn_export_utils.height() + 2))
            )
        )

        eh_l.addWidget(self.export_mode_track, 1)
        eh_l.addWidget(self.btn_export_utils, 0)
        outer_l.addWidget(self._export_header_bar, 0)

        # Stage 2: Scrollable Parameter Sections
        scroll_body = QWidget()
        scroll_body.setMinimumWidth(0)
        layout = QVBoxLayout(scroll_body)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        self._export_main_layout = layout

        def _cfg_sec_body(box: CollapsibleBox) -> QVBoxLayout:
            box.body_layout.setContentsMargins(0, 12, 0, 12)
            box.body_layout.setSpacing(8)
            return box.body_layout

        def _subgrid2(w1: QWidget, w2: QWidget) -> QWidget:
            wrap = QWidget()
            hl = QHBoxLayout(wrap)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(8)
            hl.addWidget(w1, 1)
            hl.addWidget(w2, 1)
            return wrap

        # Section 1: Video Settings (视频规格)
        self.sec_export_video = CollapsibleBox(expanded=True)
        vf = _cfg_sec_body(self.sec_export_video)
        self.comp_box = self.sec_export_video
        self.sec_export_alpha = self.sec_export_video
        self.alpha_box = self.sec_export_video

        self.lbl_render_format = QLabel()
        self.export_format_combo = CompactComboBox()
        self._fit_compact(self.export_format_combo)
        self.export_format_combo.setFixedHeight(28)
        self.export_format_combo.currentIndexChanged.connect(self._on_export_format_changed)
        vf.addWidget(InspectorRow(self.lbl_render_format, self.export_format_combo))

        self.lbl_render_res_fps = QLabel()
        self.export_res_combo = CompactComboBox()
        self.export_res_combo.addItem("", (1920, 1080))
        self.export_res_combo.addItem("", (3840, 2160))
        self.export_res_combo.addItem("", (1280, 720))
        self.export_res_combo.addItem("", (1080, 1920))
        self._fit_compact(self.export_res_combo)
        self.export_res_combo.setFixedHeight(28)
        self.export_res_combo.currentIndexChanged.connect(lambda _i: self._update_export_summary())

        self.export_fps_combo = CompactComboBox()
        for rate in FRAME_RATE_CHOICES:
            self.export_fps_combo.addItem(f"{format_frame_rate(rate)} fps", rate)
        self.export_fps_combo.setCurrentIndex(self.export_fps_combo.findData(60))
        self._fit_compact(self.export_fps_combo)
        self.export_fps_combo.setFixedHeight(28)
        self.export_fps_combo.currentIndexChanged.connect(lambda _i: self._update_export_summary())
        vf.addWidget(InspectorRow(self.lbl_render_res_fps, _subgrid2(self.export_res_combo, self.export_fps_combo)))

        self.lbl_alpha_channel = QLabel()
        alpha_pill = QFrame()
        alpha_pill.setObjectName("AlphaChannelPill")
        alpha_pill.setFixedHeight(28)
        ap_l = QHBoxLayout(alpha_pill)
        ap_l.setContentsMargins(8, 0, 8, 0)
        ap_l.setSpacing(6)
        self.lbl_alpha_icon = QLabel()
        self.lbl_alpha_icon.setFixedSize(14, 14)
        self.lbl_alpha_icon.setPixmap(make_transport_icon("checkerboard").pixmap(14, 14))
        self.lbl_alpha_icon.setStyleSheet("background: transparent;")
        self.lbl_alpha_badge = QLabel()
        self.lbl_alpha_badge.setObjectName("AlphaChannelBadge")
        self.lbl_alpha_badge.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_alpha_badge.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        ap_l.addWidget(self.lbl_alpha_icon, 0)
        ap_l.addWidget(self.lbl_alpha_badge, 1)
        self.row_alpha_channel = InspectorRow(self.lbl_alpha_channel, alpha_pill)
        vf.addWidget(self.row_alpha_channel)
        layout.addWidget(self.sec_export_video)

        # Section 2: Media & Audio (媒体与音轨)
        self.sec_export_media = CollapsibleBox(expanded=True)
        mf = _cfg_sec_body(self.sec_export_media)

        self.lbl_bg_src = QLabel()
        self.bg_file_pill = MediaFilePill("film")
        self.btn_bg_browse = QPushButton()
        self.btn_bg_browse.setFixedHeight(28)
        self.btn_bg_browse.setIcon(make_transport_icon("folder"))
        self.btn_bg_browse.setIconSize(QSize(13, 13))
        self.btn_bg_browse.setStyleSheet("padding: 0px 10px;")
        self.btn_bg_browse.clicked.connect(self._browse_bg_media)
        bg_ctrl = QWidget()
        bg_l = QHBoxLayout(bg_ctrl)
        bg_l.setContentsMargins(0, 0, 0, 0)
        bg_l.setSpacing(6)
        bg_l.addWidget(self.bg_file_pill, 1)
        bg_l.addWidget(self.btn_bg_browse, 0)
        self.row_bg_media = InspectorRow(self.lbl_bg_src, bg_ctrl)
        mf.addWidget(self.row_bg_media)

        self.lbl_render_audio = QLabel()
        self.export_audio_combo = CompactComboBox()
        self.export_audio_combo.addItem("", "dual")
        self.export_audio_combo.addItem("", "inst_only")
        self.export_audio_combo.addItem("", "orig")
        self.export_audio_combo.addItem("", "all_enabled")
        self.export_audio_combo.addItem("", "mute")
        self._fit_compact(self.export_audio_combo)
        self.export_audio_combo.setFixedHeight(28)
        self.export_audio_combo.currentIndexChanged.connect(lambda _i: self._on_export_audio_changed())
        self.row_render_audio = InspectorRow(self.lbl_render_audio, self.export_audio_combo)
        mf.addWidget(self.row_render_audio)

        self.lbl_inst_audio = QLabel()
        self.inst_file_pill = MediaFilePill("audio")
        self.btn_inst_browse = QPushButton()
        self.btn_inst_browse.setFixedHeight(28)
        self.btn_inst_browse.setIcon(make_transport_icon("folder"))
        self.btn_inst_browse.setIconSize(QSize(13, 13))
        self.btn_inst_browse.setStyleSheet("padding: 0px 10px;")
        self.btn_inst_browse.clicked.connect(self._browse_inst_audio)
        inst_ctrl = QWidget()
        inst_l = QHBoxLayout(inst_ctrl)
        inst_l.setContentsMargins(0, 0, 0, 0)
        inst_l.setSpacing(6)
        inst_l.addWidget(self.inst_file_pill, 1)
        inst_l.addWidget(self.btn_inst_browse, 0)
        self.row_inst_audio = InspectorRow(self.lbl_inst_audio, inst_ctrl)
        mf.addWidget(self.row_inst_audio)
        layout.addWidget(self.sec_export_media)

        # Section 3: Output Settings (输出设置)
        self.sec_export_output = CollapsibleBox(expanded=True)
        of = _cfg_sec_body(self.sec_export_output)
        self.lbl_export_scope_title = QLabel()
        self.export_scope_track = QFrame()
        self.export_scope_track.setObjectName("SegmentedTrack")
        self.export_scope_track.setFixedHeight(28)
        sc_l = QHBoxLayout(self.export_scope_track)
        sc_l.setContentsMargins(2, 2, 2, 2)
        sc_l.setSpacing(2)
        self.export_scope_group = QButtonGroup(self)
        self.export_scope_group.setExclusive(True)
        self.btn_scope_full = QPushButton()
        self.btn_scope_range = QPushButton()
        for idx_s, btn_s in enumerate((self.btn_scope_full, self.btn_scope_range)):
            btn_s.setObjectName("SegmentedTabBtn")
            btn_s.setCheckable(True)
            btn_s.setMinimumWidth(0)
            btn_s.setFixedHeight(22)
            btn_s.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn_s.setCursor(Qt.CursorShape.PointingHandCursor)
            self.export_scope_group.addButton(btn_s, idx_s)
            btn_s.clicked.connect(lambda _=False: self._update_export_summary())
            sc_l.addWidget(btn_s, 1)
        self.btn_scope_full.setChecked(True)
        self.btn_scope_range.setEnabled(False)
        self.row_export_scope = InspectorRow(self.lbl_export_scope_title, self.export_scope_track)
        of.addWidget(self.row_export_scope)
        layout.addWidget(self.sec_export_output)

        # Subtitles Mode Section (.ASS / .SRT / .LRC / .ELRC 2x2 Cards)
        self.sub_box = CollapsibleBox(expanded=True)
        sf = _cfg_sec_body(self.sub_box)
        self.sub_format_group = QButtonGroup(self)
        self.sub_format_group.setExclusive(True)
        sg = QGridLayout()
        sg.setHorizontalSpacing(8)
        sg.setVerticalSpacing(8)
        sg.setColumnStretch(0, 1)
        sg.setColumnStretch(1, 1)

        class _SubFormatCard(QPushButton):
            doubleClicked = Signal()

            def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
                super().mouseDoubleClickEvent(event)
                if event.button() == Qt.MouseButton.LeftButton:
                    self.doubleClicked.emit()

        self._sub_card_labels: dict[str, tuple[QLabel, QLabel]] = {}
        self._sub_cards: dict[str, QPushButton] = {}
        for idx_c, fmt_k in enumerate(("ass", "srt", "lrc", "elrc")):
            card = _SubFormatCard()
            card.setObjectName("SubFormatCard")
            card.setCheckable(True)
            card.setMinimumHeight(60)
            card.setMinimumWidth(0)
            card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(10, 8, 10, 8)
            cl.setSpacing(3)
            t_lbl = QLabel()
            t_lbl.setObjectName("SubFormatCardTitle")
            t_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            d_lbl = QLabel()
            d_lbl.setObjectName("SubFormatCardDesc")
            d_lbl.setWordWrap(True)
            d_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            cl.addWidget(t_lbl)
            cl.addWidget(d_lbl)
            cl.addStretch(1)
            self._sub_card_labels[fmt_k] = (t_lbl, d_lbl)
            self._sub_cards[fmt_k] = card
            self.sub_format_group.addButton(card, idx_c)
            card.clicked.connect(lambda _=False, fk=fmt_k: self._select_subtitle_export_format(fk))
            card.doubleClicked.connect(lambda fk=fmt_k: self._export_subtitle_by_key(fk))
            sg.addWidget(card, idx_c // 2, idx_c % 2)
        self._sub_cards["ass"].setChecked(True)
        self.card_sub_ass = self._sub_cards["ass"]
        self.card_sub_srt = self._sub_cards["srt"]
        self.card_sub_lrc = self._sub_cards["lrc"]
        self.card_sub_elrc = self._sub_cards["elrc"]
        sf.addLayout(sg)
        layout.addWidget(self.sub_box)

        layout.addStretch(1)
        self._export_scroll = self._wrap_scroll(scroll_body)
        outer_l.addWidget(self._export_scroll, 1)

        # Stage 3: Bottom Sticky Footer (Live Spec Summary + Dynamic Primary CTA / Progress)
        self.export_footer = QFrame()
        self.export_footer.setObjectName("ExportStickyFooter")
        ef_l = QVBoxLayout(self.export_footer)
        ef_l.setContentsMargins(12, 10, 12, 12)
        ef_l.setSpacing(8)

        sum_row = QHBoxLayout()
        sum_row.setContentsMargins(0, 0, 0, 0)
        sum_row.setSpacing(6)
        self.lbl_export_summary_icon = QLabel()
        self.lbl_export_summary_icon.setFixedSize(14, 14)
        self.lbl_export_summary_icon.setPixmap(make_transport_icon("checkerboard").pixmap(14, 14))
        self.lbl_export_summary_icon.setStyleSheet("background: transparent;")
        self.lbl_export_summary_icon.hide()
        self.lbl_export_summary = QLabel()
        self.lbl_export_summary.setObjectName("ExportSummaryLabel")
        self.lbl_export_summary.setWordWrap(True)
        self.lbl_export_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        sum_row.addWidget(self.lbl_export_summary_icon, 0, Qt.AlignmentFlag.AlignTop)
        sum_row.addWidget(self.lbl_export_summary, 1)
        ef_l.addLayout(sum_row)

        self.btn_burn_in_export = QPushButton()
        self.btn_burn_in_export.setObjectName("PrimaryBtn")
        self.btn_burn_in_export.setMinimumWidth(0)
        self.btn_burn_in_export.setFixedHeight(32)
        self.btn_burn_in_export.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_burn_in_export.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_burn_in_export.clicked.connect(self._run_export_cta)
        ef_l.addWidget(self.btn_burn_in_export)

        self.export_progress_wrap = QWidget()
        prog_l = QVBoxLayout(self.export_progress_wrap)
        prog_l.setContentsMargins(0, 0, 0, 0)
        prog_l.setSpacing(6)
        self.render_progress = QProgressBar()
        self.render_progress.setRange(0, 100)
        self.render_progress.setValue(0)
        self.render_progress.setTextVisible(False)
        self.render_progress.setFixedHeight(6)
        prog_bot = QHBoxLayout()
        prog_bot.setContentsMargins(0, 0, 0, 0)
        prog_bot.setSpacing(8)
        self.lbl_render_status = QLabel()
        self.lbl_render_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_render_status.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; font-size: 11px;"
        )
        self.btn_cancel_render = QPushButton()
        self.btn_cancel_render.setEnabled(False)
        self.btn_cancel_render.setFixedHeight(24)
        self.btn_cancel_render.setStyleSheet("padding: 2px 10px;")
        self.btn_cancel_render.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel_render.clicked.connect(self._cancel_video_render)
        prog_bot.addWidget(self.lbl_render_status, 1)
        prog_bot.addWidget(self.btn_cancel_render, 0)
        prog_l.addWidget(self.render_progress)
        prog_l.addLayout(prog_bot)
        self.export_progress_wrap.hide()
        ef_l.addWidget(self.export_progress_wrap)

        outer_l.addWidget(self.export_footer, 0)
        self._rebuild_export_format_options()
        self._apply_export_mode_visibility()
        return outer

    # --- i18n Retranslation & Dynamic State Indicators ---

    def set_theme(self, theme_id: str, *, persist: bool = True) -> str:
        """Switches active application theme live across stylesheet, inline accents, and icons."""
        spec = apply_theme_tokens(theme_id)
        self.ui_theme = spec.theme_id
        self._apply_theme_styles()
        from app.preferences_runtime import scale_interface
        scale_interface(self, getattr(self, "preferences", {}).get("ui_scale", 100))
        if persist:
            if self._theme_settings_path is not None:
                save_theme_id(self.ui_theme, self._theme_settings_path)
            elif "PYTEST_CURRENT_TEST" not in os.environ:
                save_theme_id(self.ui_theme)
        return self.ui_theme

    def _apply_theme_styles(self) -> None:
        qss = build_studio_qss(self.ui_theme)
        self.setStyleSheet(qss)
        if hasattr(self, "lbl_stage_title"):
            self.lbl_stage_title.setStyleSheet(
                f"font-weight: 600; color: {StudioColors.TEXT_PRIMARY}; font-size: 11px; "
                f"padding: 2px 6px; border-bottom: 2px solid {StudioColors.ACCENT_PRIMARY};"
            )
        if hasattr(self, "lbl_teleprompter_status"):
            self.lbl_teleprompter_status.setStyleSheet(
                f"color: {StudioColors.TEXT_SECONDARY}; font-size: 11px; font-weight: 500;"
            )
        if hasattr(self, "lbl_timecode"):
            self.lbl_timecode.setStyleSheet(
                f"font-family: {mono_font_family()}; font-weight: 700; color: {StudioColors.TEXT_PRIMARY}; "
                f"background: transparent; border: none; padding: 1px 4px; font-size: 12px; letter-spacing: 0.4px;"
            )
        if hasattr(self, "lbl_tl_seq"):
            self.lbl_tl_seq.setStyleSheet(
                f"font-weight: 600; color: {StudioColors.TEXT_PRIMARY}; font-size: 11px; "
                f"padding: 2px 6px; border-bottom: 2px solid {StudioColors.ACCENT_PRIMARY};"
            )
        if hasattr(self, "lbl_tl_timecode"):
            self.lbl_tl_timecode.setStyleSheet(
                f"font-family: {mono_font_family()}; font-weight: 700; color: {StudioColors.TEXT_PRIMARY}; "
                f"font-size: 11px; padding: 0px 4px;"
            )
        if hasattr(self, "lbl_ai_progress"):
            self.lbl_ai_progress.setStyleSheet(f"color: {StudioColors.ACCENT_CYAN}; font-size: 11px;")
        if hasattr(self, "lbl_studio_ai_progress"):
            self.lbl_studio_ai_progress.setStyleSheet(f"color: {StudioColors.TEXT_PRIMARY}; font-size: 11px;")
        if hasattr(self, "lbl_studio_ai_pct"):
            self.lbl_studio_ai_pct.setStyleSheet(
                f"color: {StudioColors.ACCENT_PRIMARY}; font-family: {mono_font_family()}; font-size: 11px; font-weight: 600;"
            )
        if hasattr(self, "ai_queue_header"):
            self.ai_queue_header.setStyleSheet(
                f"border-bottom: 1px solid {StudioColors.ELEVATED_BG}; background: transparent;"
            )
        if hasattr(self, "ai_review_list"):
            self.ai_review_list.viewport().update()
        if hasattr(self, "lbl_media_status"):
            self._mw_apply_theme()
            self._update_media_status_banner()

        self._pm_refresh_monitor_icons()
        self._nle_refresh_theme()
        for attr, kind in (
            ("btn_reopen_left", "left"),
            ("btn_toggle_left", "left"),
            ("btn_reopen_right", "right"),
            ("btn_toggle_right", "right"),
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setIcon(make_panel_toggle_icon(kind))

        for attr, kind in (
            ("btn_tool_select", "select"),
            ("btn_tool_razor", "razor"),
            ("btn_tool_merge", "merge"),
            ("btn_tool_tap", "tap"),
            ("btn_tool_verify", "verify"),
            ("btn_tool_marker", "marker"),
            ("btn_tool_snap", "snap"),
            ("btn_tool_fit", "fit"),
            ("btn_prev_tok", "prev_tok"),
            ("btn_next_tok", "next_tok"),
            ("btn_split_tok", "razor"),
            ("btn_merge_tok", "merge"),
            ("btn_verify_tok", "verify"),
            ("btn_line_left", "line_left"),
            ("btn_line_right", "line_right"),
            ("btn_tl_marker", "marker"),
            ("btn_tl_snap", "snap"),
            ("btn_tl_clear_loop", "loop_clear"),
            ("btn_zoom_out", "zoom_out"),
            ("btn_zoom_in", "zoom_in"),
            ("btn_zoom_fit", "fit"),
            ("btn_tl_tracks", "tracks"),
            ("btn_add_audio_track", "add_audio"),
            ("btn_auto_align", "auto_align"),
            ("btn_ab_switch", "ab_switch"),
            ("btn_ghost_overlay", "ghost_wave"),
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setIcon(make_tool_icon(kind))

        for attr, kind in (
            ("btn_tl_set_in", "loop_in"),
            ("btn_tl_set_out", "loop_out"),
            ("btn_loop_in", "loop_in"),
            ("btn_loop_out", "loop_out"),
            ("btn_loop_toggle", "loop_toggle"),
            ("btn_toggle_teleprompter", "teleprompter"),
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setIcon(make_transport_icon(kind))

        if hasattr(self, "act_settings"):
            self.act_settings.setIcon(make_settings_icon())
        if hasattr(self, "act_project_settings"):
            self.act_project_settings.setIcon(make_project_settings_icon())
        if hasattr(self, "act_console_log"):
            self.act_console_log.setIcon(make_console_log_icon())
        for attr, kind in (
            ("btn_export_utils", "more_dots"),
            ("btn_bg_browse", "folder"),
            ("btn_inst_browse", "folder"),
            ("btn_line_tap", "play_sm"),
            ("btn_add_line", "plus"),
            ("btn_del_line", "trash"),
            ("btn_sync_line_tracks", "link_sync"),
            ("btn_lyrics_more", "more_dots"),
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setIcon(make_transport_icon(kind))
        if hasattr(self, "lbl_conf_summary"):
            self.lbl_conf_summary.setStyleSheet(
                f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; "
                f"font-size: 11px; background: transparent;"
            )
        if hasattr(self, "lbl_lyrics_shortcut_hint"):
            self.lbl_lyrics_shortcut_hint.setStyleSheet(
                f"color: {StudioColors.TEXT_MUTED}; font-size: 11px; background: transparent;"
            )
        if hasattr(self, "lyrics_list"):
            self.lyrics_list.viewport().update()
        for pill_attr in ("bg_file_pill", "inst_file_pill"):
            pill = getattr(self, pill_attr, None)
            if pill is not None:
                pill.refresh_icon()
        for icon_lbl_attr in ("lbl_alpha_icon", "lbl_export_summary_icon"):
            lbl = getattr(self, icon_lbl_attr, None)
            if lbl is not None:
                lbl.setPixmap(make_transport_icon("checkerboard").pixmap(14, 14))
        if hasattr(self, "lbl_render_status"):
            self.lbl_render_status.setStyleSheet(
                f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; font-size: 11px;"
            )
        if getattr(self, "_console_log_dialog", None) is not None:
            self._console_log_dialog.setStyleSheet(qss)
        if hasattr(self, "timeline_widget"):
            self.timeline_widget.update()
        if hasattr(self, "preview_widget"):
            self.preview_widget.update()

    def set_language(self, lang: str) -> None:
        self.ui_lang = normalize_language(lang)
        self.setUpdatesEnabled(False)
        try:
            self.preview_widget.set_ui_lang(self.ui_lang)
            self.timeline_widget.set_ui_lang(self.ui_lang)
            self._retranslate_ui()
            from app.preferences_runtime import install_shortcut_overrides, scale_interface
            install_shortcut_overrides(self, getattr(self, "_preference_shortcuts", {}))
            scale_interface(self, getattr(self, "preferences", {}).get("ui_scale", 100))
            self._refresh_views()
        finally:
            self.setUpdatesEnabled(True)

    def _retranslate_ui(self) -> None:
        L = self.ui_lang
        self.setWindowTitle(tr(L, "window_title"))
        cur_p = self.preset_combo.currentData() if hasattr(self, "preset_combo") else None
        if hasattr(self, "preset_combo"):
            self._reload_preset_combos(select_preset_id=cur_p)

        # Actions & Top App Bar & Menu Bar
        self.act_new.setText(tr(L, "act_new"))
        self.act_open.setText(tr(L, "act_open"))
        self.act_import_video.setText(tr(L, "act_import_video"))
        self.act_save.setText(tr(L, "act_save"))
        self.act_save_as.setText(tr(L, "act_save_as"))
        self.act_undo.setText(tr(L, "act_undo"))
        self.act_redo.setText(tr(L, "act_redo"))
        self.act_models.setText(tr(L, "act_models"))
        self.act_settings.setText(tr(L, "act_settings"))
        self.act_project_settings.setText(tr(L, "act_project_settings"))
        self.act_shortcuts.setText(tr(L, "act_shortcuts"))
        self.act_maximize_stage.setText(tr(L, "btn_stage_maximize"))
        self.act_fullscreen.setText(tr(L, "btn_fullscreen"))

        if hasattr(self, "menu_file"):
            self.menu_file.setTitle(tr(L, "menu_file"))
        if self.project and self.project.get("subtitle_tracks"):
            first_track = self.project["subtitle_tracks"][0]
            if first_track.get("name") in ("字幕轨 1", "字幕軌 1", "Subtitle Track 1"):
                first_track["name"] = tr(L, "sub_track_default_name", n=1)
                if hasattr(self, "_refresh_sub_track_selector"):
                    self._refresh_sub_track_selector()
            self.menu_edit.setTitle(tr(L, "menu_edit"))
            self.menu_lyrics.setTitle(tr(L, "menu_lyrics"))
            self.menu_timeline.setTitle(tr(L, "menu_timeline"))
            self.menu_markers.setTitle(tr(L, "menu_markers"))
            self.menu_style.setTitle(tr(L, "menu_style"))
            self.menu_window.setTitle(tr(L, "menu_window"))
            self.menu_help.setTitle(tr(L, "menu_help"))

            self.menu_export_sub.setTitle(tr(L, "menu_export_sub"))
            self.menu_speed_sub.setTitle(tr(L, "menu_speed_sub"))
            self.menu_tl_view_sub.setTitle(tr(L, "menu_tl_view_sub"))
            self.menu_wf_src_sub.setTitle(tr(L, "menu_wf_src_sub"))
            self.menu_tl_tracks_sub.setTitle(tr(L, "menu_tl_tracks_sub"))
            self.menu_workspaces_sub.setTitle(tr(L, "menu_workspaces_sub"))

            self.act_import_audio.setText(tr(L, "act_import_audio"))
            self.act_import_lyrics.setText(tr(L, "act_import_lyrics"))
            self.act_import_srt.setText(tr(L, "act_import_srt"))
            self.act_export_video.setText(tr(L, "act_export_video"))
            self.act_export_ass.setText(tr(L, "btn_ass"))
            self.act_export_srt.setText(tr(L, "btn_srt"))
            self.act_export_lrc.setText(tr(L, "btn_lrc"))
            self.act_export_elrc.setText(tr(L, "btn_elrc"))
            self.act_export_kpack.setText(tr(L, "btn_exp_kpack"))
            self.act_import_kpack.setText(tr(L, "btn_imp_kpack"))
            self.act_quit.setText(tr(L, "act_quit"))

            self.act_split_tok.setText(tr(L, "btn_split_tok"))
            self.act_merge_tok.setText(tr(L, "btn_merge_tok"))
            self.act_verify_tok.setText(tr(L, "btn_verify_tok"))
            self.act_select_all_tl.setText(tr(L, "act_select_all_tl"))
            self.act_clear_sel_tl.setText(tr(L, "act_clear_sel_tl"))
            self.act_nudge_tok_left.setText(tr(L, "act_nudge_tok_left"))
            self.act_nudge_tok_right.setText(tr(L, "act_nudge_tok_right"))
            self.act_shift_line_left.setText(tr(L, "btn_line_left"))
            self.act_shift_line_right.setText(tr(L, "btn_line_right"))

            self.act_load_lyrics.setText(tr(L, "btn_load_lyrics_to_sheet"))
            self.act_add_line.setText(tr(L, "btn_add_line"))
            self.act_del_line.setText(tr(L, "btn_del_line"))
            self.act_convert_hans.setText(tr(L, "btn_convert_hans"))
            self.act_convert_hant.setText(tr(L, "btn_convert_hant"))
            self.act_ai_align.setText(tr(L, "btn_ai_align"))
            self.act_ai_align_line.setText(tr(L, "btn_ai_align_line"))
            self.act_ai_asr.setText(tr(L, "btn_ai_asr"))
            self.act_cancel_ai.setText(tr(L, "btn_cancel_task"))
            self.act_tap_mode.setText(tr(L, "btn_tap_mode"))
            self.act_tap_line.setText(tr(L, "btn_line_tap"))
            self.act_tap_rest.setText(tr(L, "btn_tap_rest"))
            self.act_tap_back.setText(tr(L, "btn_tap_back"))
            self.act_auto_link_line.setText(tr(L, "act_auto_link_line"))
            self.act_ai_auto_link_line.setText(tr(L, "act_ai_auto_link_line"))
            self.act_tap_countdown.setText(tr(L, "act_tap_countdown"))
            self.act_next_review.setText(tr(L, "btn_jump_review"))
            self.act_prev_review.setText(tr(L, "act_prev_review"))

            self.act_play_pause.setText(tr(L, "btn_pause") if self._is_playing else tr(L, "btn_play"))
            self.act_rewind.setText(tr(L, "btn_rewind"))
            self.lbl_menu_speed_title.setText(tr(L, "lbl_menu_speed_slider"))
            self.menu_speed_slider.setToolTip(tr(L, "tip_speed_slider"))
            self._speed_actions[0.5].setText(tr(L, "speed_05"))
            self._speed_actions[0.75].setText(tr(L, "speed_075"))
            self._speed_actions[1.0].setText(tr(L, "speed_1"))
            self._speed_actions[1.25].setText(tr(L, "speed_125"))
            self._speed_actions[1.5].setText(tr(L, "speed_15"))
            self.act_loop_in.setText(tr(L, "act_loop_in"))
            self.act_loop_out.setText(tr(L, "act_loop_out"))
            self.act_clear_loop.setText(tr(L, "btn_loop_clear"))
            self.act_auto_loop.setText(tr(L, "chk_auto_loop"))
            self.act_beat_grid.setText(tr(L, "chk_beat_grid"))
            self.act_snap_beat.setText(tr(L, "chk_snap_beat"))
            self._tl_view_actions["waveform_and_mel"].setText(tr(L, "view_both"))
            self._tl_view_actions["waveform"].setText(tr(L, "view_wave"))
            self._tl_view_actions["mel"].setText(tr(L, "view_mel"))
            self._wf_src_actions["vocal"].setText(tr(L, "wf_vocal"))
            self._wf_src_actions["mix"].setText(tr(L, "wf_mix"))
            self._wf_src_actions["overlay_both"].setText(tr(L, "wf_both"))
            self.act_zoom_in.setText(tr(L, "timeline_zoom_in"))
            self.act_zoom_out.setText(tr(L, "timeline_zoom_out"))
            self.act_zoom_fit.setText(tr(L, "timeline_fit"))

            self.act_add_marker.setText(tr(L, "btn_add_marker"))
            self.act_remove_marker.setText(tr(L, "act_remove_marker"))
            self.act_next_marker.setText(tr(L, "act_next_marker"))
            self.act_prev_marker.setText(tr(L, "act_prev_marker"))
            self.act_clear_markers.setText(tr(L, "act_clear_markers"))

            self.act_apply_line_style.setText(tr(L, "btn_apply_line_style"))
            self.act_apply_global_style.setText(tr(L, "btn_apply_global_style"))
            self.act_save_preset.setText(tr(L, "btn_save_preset"))
            self.act_dup_preset.setText(tr(L, "btn_dup_preset"))
            self.act_del_preset.setText(tr(L, "btn_del_preset"))
            self.act_export_kstyle.setText(tr(L, "btn_exp_kstyle"))
            self.act_import_kstyle.setText(tr(L, "btn_imp_kstyle"))
            self.act_checker.setText(tr(L, "chk_checker"))
            self.act_safe_guide.setText(tr(L, "chk_safe_guide"))

            self._ws_menu_actions["media"].setText(tr(L, "tab_left_media"))
            self._ws_menu_actions["lyrics"].setText(tr(L, "tab_left_lyrics"))
            self._ws_menu_actions["ai"].setText(tr(L, "tab_left_ai"))
            self._ws_menu_actions["style"].setText(tr(L, "tab_effects"))
            self._ws_menu_actions["export"].setText(tr(L, "tab_export"))
            self.act_view_left_panel.setText(tr(L, "act_view_left_panel"))
            self.act_view_right_panel.setText(tr(L, "act_view_right_panel"))
            self.act_view_timeline.setText(tr(L, "act_view_timeline"))
            self.act_view_teleprompter.setText(tr(L, "act_view_teleprompter"))
            self.act_reset_layout.setText(tr(L, "act_reset_layout"))
            self.act_console_log.setText(tr(L, "act_console_log"))
            self.act_about.setText(tr(L, "act_about"))

        for attr, kind in (
            ("btn_export_utils", "more_dots"),
            ("btn_bg_browse", "folder"),
            ("btn_inst_browse", "folder"),
            ("btn_line_tap", "play_sm"),
            ("btn_add_line", "plus"),
            ("btn_del_line", "trash"),
            ("btn_sync_line_tracks", "link_sync"),
            ("btn_lyrics_more", "more_dots"),
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setIcon(make_transport_icon(kind))
        if hasattr(self, "lbl_conf_summary"):
            self.lbl_conf_summary.setStyleSheet(
                f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; "
                f"font-size: 11px; background: transparent;"
            )
        if hasattr(self, "lbl_lyrics_shortcut_hint"):
            self.lbl_lyrics_shortcut_hint.setStyleSheet(
                f"color: {StudioColors.TEXT_MUTED}; font-size: 11px; background: transparent;"
            )
        if hasattr(self, "lyrics_list"):
            self.lyrics_list.viewport().update()
        for pill_attr in ("bg_file_pill", "inst_file_pill"):
            pill = getattr(self, pill_attr, None)
            if pill is not None:
                pill.refresh_icon()
        for icon_lbl_attr in ("lbl_alpha_icon", "lbl_export_summary_icon"):
            lbl = getattr(self, icon_lbl_attr, None)
            if lbl is not None:
                lbl.setPixmap(make_transport_icon("checkerboard").pixmap(14, 14))
        if hasattr(self, "lbl_render_status"):
            self.lbl_render_status.setStyleSheet(
                f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; font-size: 11px;"
            )
        if getattr(self, "_console_log_dialog", None) is not None:
            self._console_log_dialog.retranslate(L)
        self.btn_toggle_left.setText("")
        self.btn_toggle_right.setText("")
        self.btn_toggle_left.setAccessibleName(tr(L, "toggle_left_btn"))
        self.btn_toggle_right.setAccessibleName(tr(L, "toggle_right_btn"))
        self.btn_toggle_left.setToolTip(tr(L, "toggle_left_panel"))
        self.btn_toggle_right.setToolTip(tr(L, "toggle_right_panel"))
        if hasattr(self, "btn_reopen_left"):
            self.btn_reopen_left.setToolTip(tr(L, "toggle_left_panel"))
            self.btn_reopen_left.setAccessibleName(tr(L, "toggle_left_btn"))
        if hasattr(self, "btn_reopen_right"):
            self.btn_reopen_right.setToolTip(tr(L, "toggle_right_panel"))
            self.btn_reopen_right.setAccessibleName(tr(L, "toggle_right_btn"))

        # Left & Right Tabs
        self.left_dock_tabs.setTabText(0, tr(L, "tab_left_media"))
        self.left_dock_tabs.setTabText(1, tr(L, "tab_left_lyrics"))
        self.left_dock_tabs.setTabText(2, tr(L, "tab_left_ai"))
        self.inspector_tabs.setTabText(0, tr(L, "tab_effects"))
        self.inspector_tabs.setTabText(1, tr(L, "tab_export"))

        # Transport & Teleprompter Bar (pure icon-only Center Transport + Preview Zoom)
        self.btn_rewind.setText("")
        self.btn_rewind.setToolTip(f"{tr(L, 'btn_rewind')} (Home)")
        self.btn_step_back.setToolTip(f"{tr(L, 'tip_step_back')} (←)")
        self.btn_step_fwd.setToolTip(f"{tr(L, 'tip_step_fwd')} (→)")
        self.btn_loop_in.setToolTip(f"{tr(L, 'tip_loop_in')} (I)")
        self.btn_loop_out.setToolTip(f"{tr(L, 'tip_loop_out')} (O)")
        if hasattr(self, "btn_loop_toggle"):
            self.btn_loop_toggle.setText("")
            self.btn_loop_toggle.setToolTip(f"{tr(L, 'chk_auto_loop')} (Ctrl+L)")
        self.btn_toggle_teleprompter.setText("")
        self.btn_toggle_teleprompter.setToolTip(tr(L, "btn_toggle_teleprompter"))
        self.btn_play.setText("")
        self.btn_play.setToolTip(f"{tr(L, 'btn_pause') if self._is_playing else tr(L, 'btn_play')} (Space)")
        self.btn_play.setIcon(make_transport_icon("pause" if self._is_playing else "play"))
        if hasattr(self, "preview_zoom_combo"):
            self.preview_zoom_combo.setItemText(0, tr(L, "zoom_fit"))
            self.preview_zoom_combo.setToolTip(tr(L, "tip_preview_zoom"))
        self.speed_combo.setItemText(0, tr(L, "speed_1"))
        self.speed_combo.setItemText(1, tr(L, "speed_075"))
        self.speed_combo.setItemText(2, tr(L, "speed_05"))
        self.speed_combo.setItemText(3, tr(L, "speed_125"))
        self.speed_combo.setItemText(4, tr(L, "speed_15"))
        self.speed_slider.setToolTip(tr(L, "tip_speed_slider"))
        self.btn_speed_value.setToolTip(tr(L, "tip_speed_reset"))
        self.btn_tap_mode.setText(tr(L, "btn_tap_mode"))
        self.btn_tap_hit.setText(tr(L, "btn_tap_hit"))
        self.btn_tap_rest.setText(tr(L, "btn_tap_rest"))
        self.btn_tap_back.setText(tr(L, "btn_tap_back"))
        self.btn_tp_nudge_left.setText(tr(L, "btn_nudge_left"))
        self.btn_tp_nudge_right.setText(tr(L, "btn_nudge_right"))
        self.tap_mode_combo.setItemText(0, tr(L, "tap_hold"))
        self.tap_mode_combo.setItemText(1, tr(L, "tap_beat"))
        self.tap_mode_visible_combo.setItemText(0, tr(L, "tap_hold_short"))
        self.tap_mode_visible_combo.setItemText(1, tr(L, "tap_beat_short"))

        # Backing settings
        self.chk_vocal_sep.setText(tr(L, "chk_vocal_sep"))
        self.chk_tail_ext.setText(tr(L, "chk_tail_ext"))
        self.chk_checker.setText(tr(L, "chk_checker"))
        self.chk_safe_guide.setText(tr(L, "chk_safe_guide"))
        self.chk_beat_grid.setText(tr(L, "chk_beat_grid"))
        self.chk_snap_beat.setText(tr(L, "chk_snap_beat"))
        self.chk_auto_loop.setText(tr(L, "chk_auto_loop"))
        self.comp_codec_combo.setItemText(0, tr(L, "codec_h264"))
        self.comp_codec_combo.setItemText(1, tr(L, "codec_hevc"))

        # Left Panel — Media & AI
        if hasattr(self, "btn_left_import"):
            self.btn_left_import.setText(tr(L, "btn_import_compact"))
            self.btn_left_help.setToolTip(tr(L, "tip_left_help"))
            self._act_left_imp_audio.setText(tr(L, "act_import_audio"))
            self._act_left_imp_video.setText(tr(L, "act_import_video"))
            self._act_left_imp_txt.setText(tr(L, "act_import_lyrics"))
            self._act_left_imp_srt.setText(tr(L, "act_import_srt"))
        self.meta_box.setTitle(tr(L, "grp_media_src"))
        self.btn_choose_media.setText(tr(L, "btn_import_media_audio"))
        self.btn_import_video_side.setText(tr(L, "btn_import_media_video"))
        self.lbl_song_title.setText(tr(L, "lbl_song_title"))
        self.ed_title.setPlaceholderText(tr(L, "title_ph"))
        self.lbl_artist.setText(tr(L, "lbl_artist"))
        self.ed_artist.setPlaceholderText(tr(L, "artist_ph"))
        self.lbl_media_file.setText(tr(L, "lbl_media_file"))
        self.lbl_audio_path.setPlaceholderText(tr(L, "media_ph"))
        self.lbl_vocal_stem.setText(tr(L, "lbl_vocal_stem"))
        self.lbl_inst_stem.setText(tr(L, "lbl_inst_stem"))
        self.lbl_lang_hint.setText(tr(L, "lbl_lang_hint"))
        self.lang_combo.setItemText(0, tr(L, "lang_auto"))
        self.lang_combo.setItemText(1, tr(L, "lang_zh"))
        self.lang_combo.setItemText(2, tr(L, "lang_yue"))
        self.lang_combo.setItemText(3, tr(L, "lang_ms"))
        self.lang_combo.setItemText(4, tr(L, "lang_en"))

        self.lyr_box.setTitle(tr(L, "grp_official_lyrics"))
        self.btn_import_txt.setText(tr(L, "btn_import_txt"))
        if hasattr(self, "btn_new_sub_track"):
            self.btn_new_sub_track.setToolTip(tr(L, "tip_new_sub_track"))
        if hasattr(self, "btn_sub_link_sync"):
            self.btn_sub_link_sync.setToolTip(tr(L, "tip_sub_link_sync"))
        if hasattr(self, "btn_sub_track_more"):
            self.btn_sub_track_more.setToolTip(tr(L, "tip_sub_track_more"))
        if hasattr(self, "btn_sync_line_tracks"):
            self.btn_sync_line_tracks.setText("")
            self.btn_sync_line_tracks.setToolTip(tr(L, "tip_sync_line_tracks"))
        self.btn_import_srt.setText(tr(L, "btn_import_srt"))
        self.lbl_lyrics_protected.setText(tr(L, "lyrics_protected_note"))
        self.txt_lyrics.setPlaceholderText(tr(L, "lyrics_ph"))
        self.btn_load_lyrics_to_sheet.setText(tr(L, "btn_load_lyrics_to_sheet"))

        # Left Panel — AI Lyrics Sync Studio (NLE Workflow + Full-Height Queue)
        self._refresh_ai_hw_badge()
        self.btn_ai_mode_align.setText(tr(L, "ai_mode_align"))
        self.btn_ai_mode_transcribe.setText(tr(L, "ai_mode_transcribe"))
        self.lbl_ai_source.setText(tr(L, "ai_lbl_source_clean"))
        self.ai_source_combo.setItemText(0, tr(L, "ai_src_official"))
        self.ai_source_combo.setItemText(1, tr(L, "ai_src_transcribe"))
        self.lbl_ai_lang.setText(tr(L, "ai_lbl_lang_clean"))
        self.ai_lang_combo.setItemText(0, tr(L, "lang_auto"))
        self.ai_lang_combo.setItemText(1, tr(L, "lang_zh"))
        self.ai_lang_combo.setItemText(2, tr(L, "lang_yue"))
        self.ai_lang_combo.setItemText(3, tr(L, "lang_ms"))
        self.ai_lang_combo.setItemText(4, tr(L, "lang_en"))
        self.lbl_ai_granularity.setText(tr(L, "ai_lbl_granularity_clean"))
        self.ai_granularity_combo.setItemText(0, tr(L, "ai_gran_cjk_char"))
        self.ai_granularity_combo.setItemText(1, "Phrase / Word Segments")
        self.sec_ai_advanced.set_title(tr(L, "sec_ai_advanced"))
        self.lbl_ai_vocal_src.setText(tr(L, "ai_lbl_vocal_src_clean"))
        self.ai_vocal_source_combo.setItemText(0, tr(L, "ai_vocal_sep_on"))
        self.ai_vocal_source_combo.setItemText(1, tr(L, "ai_vocal_sep_off"))
        self.lbl_ai_engine.setText(tr(L, "ai_lbl_engine_clean"))
        self.ai_engine_combo.setItemText(0, tr(L, "ai_eng_auto"))
        self.ai_engine_combo.setItemText(1, tr(L, "ai_eng_mms"))
        self.ai_engine_combo.setItemText(2, tr(L, "ai_eng_sofa"))
        self.ai_engine_combo.setItemText(3, tr(L, "ai_eng_asr"))
        self._update_ai_advanced_preview()
        self.btn_ai_studio_align_full.setText(tr(L, "btn_ai_align"))
        self.btn_ai_studio_align_line.setText(tr(L, "btn_ai_align_line_compact"))
        self.btn_ai_studio_align_line.setToolTip(tr(L, "btn_ai_align_line"))
        self.btn_ai_studio_transcribe.setText(tr(L, "btn_ai_asr_cta"))
        self.lbl_ai_studio_protect.setText(tr(L, "align_hint"))
        self.lbl_ai_queue_title.setText(tr(L, "ai_review_queue"))
        self._update_ai_queue_header_labels()
        self.btn_ai_align.setText(tr(L, "btn_ai_align"))
        self.btn_ai_asr.setText(tr(L, "btn_ai_asr"))
        self.btn_ai_more.setText(tr(L, "btn_more"))
        self.lbl_ai_align_hint.setText(tr(L, "align_hint"))
        self.btn_ai_cancel.setText(tr(L, "btn_cancel_task"))
        if hasattr(self, "btn_studio_ai_cancel"):
            self.btn_studio_ai_cancel.setText(tr(L, "btn_cancel_short"))
        self.btn_ai_settings.setText(tr(L, "btn_open_settings"))
        self._mw_retranslate()

        # Left Panel — Lyrics Editor (Premiere Pro Text / Captions Style)
        self.btn_line_tap.setText(tr(L, "btn_line_tap_compact"))
        self.btn_line_tap.setToolTip(tr(L, "btn_line_tap"))
        self.btn_next_flag.setText(f"⇥ {tr(L, 'btn_jump_review_compact')}")
        self.btn_next_flag.setToolTip(tr(L, "tip_jump_review_tab"))
        self.btn_add_line.setText("")
        self.btn_add_line.setToolTip(tr(L, "tip_add_line"))
        self.btn_del_line.setText("")
        self.btn_del_line.setToolTip(tr(L, "tip_del_line"))
        self.btn_lyrics_more.setToolTip(tr(L, "tip_lyrics_more"))
        self.act_menu_convert_hans.setText(tr(L, "btn_convert_hans"))
        self.act_menu_convert_hant.setText(tr(L, "btn_convert_hant"))
        self.btn_convert_hans.setText(tr(L, "btn_convert_hans"))
        self.btn_convert_hant.setText(tr(L, "btn_convert_hant"))
        self.lbl_sheet_edit.setText(tr(L, "lbl_sheet_edit"))
        self.ed_sheet_line_text.setPlaceholderText(tr(L, "sheet_line_edit_ph"))
        self.btn_sheet_apply.setText(tr(L, "btn_sheet_apply"))
        self.ed_lyrics_search.setPlaceholderText(tr(L, "lyrics_search_ph"))
        self.lyrics_list.set_inline_hint_text(tr(L, "lyrics_inline_hint"))
        self.lbl_lyrics_shortcut_hint.setText(tr(L, "lyrics_shortcut_hint"))
        self._update_lyrics_filter_and_footer_labels()

        # Right Inspector — Dynamic Context Switcher & Cards
        if hasattr(self, "insp_ctx_word"):
            self.insp_ctx_word.setText(tr(L, "insp_ctx_word"))
            self.insp_ctx_line.setText(tr(L, "insp_ctx_line"))
            self.insp_ctx_style.setText(tr(L, "insp_ctx_style"))
            self.insp_ctx_video.setText(tr(L, "insp_ctx_video"))

        self.btn_stage_checker.setText("")
        self.btn_stage_safe_frame.setText("")
        # Localization must not inflate this icon-only control via a text sizeHint.
        self.btn_stage_safe_frame.setFixedSize(26, 26)
        self.btn_stage_safe_frame.updateGeometry()
        self.btn_stage_safe_frame.setToolTip(f"{tr(L, 'chk_safe_guide')} — {tr(L, 'set_desc_safe_guide')}")

        if hasattr(self, "line_box"):
            self.line_box.setTitle(tr(L, "grp_line_inspector"))
            self.lbl_line_start.setText(tr(L, "lbl_line_start"))
            self.lbl_line_end.setText(tr(L, "lbl_line_end"))
            self.lbl_line_dur.setText(tr(L, "lbl_line_dur"))
            self.btn_insp_line_earlier.setText(tr(L, "btn_line_earlier"))
            self.btn_insp_line_later.setText(tr(L, "btn_line_later"))
            self.lbl_line_role.setText(tr(L, "lbl_role"))
            self.lbl_line_slot.setText(tr(L, "lbl_line_slot"))
            self.line_slot_combo.setItemText(0, tr(L, "slot_auto"))
            self.line_slot_combo.setItemText(1, tr(L, "slot_upper"))
            self.line_slot_combo.setItemText(2, tr(L, "slot_lower"))
            self.lbl_line_text.setText(tr(L, "lbl_line_text"))
            self.ed_line_text.setPlaceholderText(tr(L, "line_text_ph"))
            self.btn_apply_line_text.setText(tr(L, "btn_apply_line_text"))
            self.lbl_line_trans.setText(tr(L, "lbl_trans"))
            self.line_role_combo.setItemText(0, tr(L, "role_default"))
            self.line_role_combo.setItemText(1, tr(L, "role_male"))
            self.line_role_combo.setItemText(2, tr(L, "role_female"))
            self.line_role_combo.setItemText(3, tr(L, "role_chorus"))
            self.ed_line_trans.setPlaceholderText(tr(L, "trans_ph"))

        if hasattr(self, "token_box"):
            self.token_box.setTitle(tr(L, "grp_inspector_token"))
            self.lbl_tok_text.setText(tr(L, "lbl_tok_text"))
            self.lbl_tok_start.setText(tr(L, "lbl_tok_start"))
            self.lbl_tok_end.setText(tr(L, "lbl_tok_end"))
            self.lbl_tok_dur.setText(tr(L, "lbl_tok_dur"))
            self.lbl_tok_conf.setText(tr(L, "lbl_tok_conf"))
            self.btn_apply_tok_time.setText(tr(L, "btn_apply_tok_time"))
            self.btn_mark_reviewed.setText(tr(L, "btn_mark_reviewed"))

        if hasattr(self, "style_inspector_box"):
            self.style_inspector_box.setTitle(tr(L, "insp_ctx_style"))
            self.lbl_insp_style_typo.setText(tr(L, "sec_style_typography"))
            self.lbl_insp_style_colors.setText(tr(L, "sec_style_colors"))
            self.lbl_insp_style_fx.setText(tr(L, "sec_style_fx"))
            self.lbl_insp_style_anim.setText(tr(L, "lbl_wipe"))
            self.btn_insp_open_style.setText(tr(L, "btn_open_style_ws"))

        if hasattr(self, "video_inspector_box"):
            self.video_inspector_box.setTitle(tr(L, "grp_video_inspector"))
            self.lbl_vid_src.setText(tr(L, "lbl_vid_src"))
            self.lbl_vid_res.setText(tr(L, "lbl_vid_res"))
            self.lbl_vid_fps.setText(tr(L, "lbl_vid_fps"))
            self.lbl_vid_sr.setText(tr(L, "lbl_vid_sr"))
            self.lbl_vid_dur.setText(tr(L, "lbl_vid_dur"))
            self.lbl_vid_bpm.setText(tr(L, "lbl_vid_bpm"))

        # Right Inspector — Subtitle Style
        self.sec_basic.set_title(tr(L, "sec_effects_typography"))
        self.sec_colors.set_title(tr(L, "sec_effects_colors"))
        self.sec_stroke.set_title(tr(L, "sec_effects_stroke"))
        self.lbl_micro_track.setText(tr(L, "micro_letter_space"))
        self.lbl_micro_line_h.setText(tr(L, "micro_line_space"))
        self.lbl_micro_mh.setText(tr(L, "micro_margin_h"))
        self.lbl_micro_mv.setText(tr(L, "micro_margin_v"))
        self.lbl_micro_out_w.setText(tr(L, "micro_outer"))
        self.lbl_micro_in_w.setText(tr(L, "micro_inner"))
        self.lbl_micro_glow.setText(tr(L, "micro_glow"))
        self.lbl_micro_shadow.setText(tr(L, "micro_shadow"))
        self._set_insp_label(self.lbl_preset, tr(L, "lbl_preset"))
        self.btn_save_preset.setText("")
        self.btn_save_preset.setToolTip(tr(L, "btn_save_preset"))
        self.btn_dup_preset.setText("")
        self.btn_dup_preset.setToolTip(tr(L, "btn_dup_preset"))
        self.btn_preset_more.setToolTip(tr(L, "tip_preset_more"))
        self.act_menu_del_preset.setText(tr(L, "btn_del_preset"))
        self.act_menu_imp_tpl.setText(tr(L, "btn_imp_kstyle"))
        self.act_menu_exp_tpl.setText(tr(L, "btn_exp_kstyle"))
        self.btn_del_preset.setText(tr(L, "btn_del_preset"))
        self.btn_apply_global_style.setText(tr(L, "btn_apply_global_style"))
        self.btn_apply_line_style.setText(tr(L, "btn_apply_line_style"))
        self._set_insp_label(self.lbl_wipe, tr(L, "lbl_wipe"))
        self._set_insp_label(self.lbl_layout, tr(L, "lbl_layout"))
        self._set_insp_label(self.lbl_font, tr(L, "lbl_font"))
        self._set_insp_label(self.lbl_fontsize, tr(L, "lbl_fontsize"))
        self._set_insp_label(self.lbl_unsung, tr(L, "lbl_unsung_sung"))
        self.lbl_color_unsung_chip.setText(tr(L, "lbl_color_unsung_chip"))
        self.lbl_color_sung_chip.setText(tr(L, "lbl_color_sung_chip"))
        self.lbl_grad_end_chip.setText(tr(L, "lbl_grad_end_chip"))
        self.lbl_sung_stroke_chip.setText(tr(L, "lbl_sung_stroke_chip"))
        self.chk_sung_gradient.setText(tr(L, "chk_sung_gradient"))
        self.lbl_duet_m.setText(tr(L, "lbl_duet_m"))
        self.lbl_duet_f.setText(tr(L, "lbl_duet_f"))
        self.lbl_duet_c.setText(tr(L, "lbl_duet_c"))
        self.lbl_duet_hint.setText(tr(L, "lbl_duet_hint"))
        self.lbl_duet_cols.setToolTip(tr(L, "lbl_duet_hint"))
        self.ed_male_col.setToolTip(tr(L, "lbl_duet_hint"))
        self.ed_female_col.setToolTip(tr(L, "lbl_duet_hint"))
        self.ed_chorus_col.setToolTip(tr(L, "lbl_duet_hint"))
        self.wipe_style_combo.setItemText(0, tr(L, "wipe_feathered"))
        self.wipe_style_combo.setItemText(1, tr(L, "wipe_hard"))
        self.wipe_style_combo.setItemText(2, tr(L, "wipe_outline"))
        self.wipe_style_combo.setItemText(3, tr(L, "wipe_bounce"))
        self.layout_combo.setItemText(0, tr(L, "layout_dual"))
        self.layout_combo.setItemText(1, tr(L, "layout_single"))
        self.layout_combo.setItemText(2, tr(L, "layout_stack"))

        self._set_insp_label(self.lbl_spacing, tr(L, "lbl_spacing"))
        self._set_insp_label(self.lbl_margins, tr(L, "lbl_margins"))
        self._set_insp_label(self.lbl_pos_single, tr(L, "lbl_pos_single"))
        self._set_insp_label(self.lbl_pos_dual_upper, tr(L, "lbl_pos_dual_upper"))
        self._set_insp_label(self.lbl_pos_dual_lower, tr(L, "lbl_pos_dual_lower"))
        self._set_insp_label(self.lbl_pos_stack_main, tr(L, "lbl_pos_stack_main"))
        self._set_insp_label(self.lbl_pos_stack_lr, tr(L, "lbl_pos_stack_lr"))
        rst_txt = tr(L, "btn_pos_reset")
        for b in (
            self.btn_reset_font,
            self.btn_reset_spacing,
            self.btn_reset_margins,
            self.btn_pos_reset_single,
            self.btn_pos_reset_dual,
            self.btn_pos_reset_dual_lower,
            self.btn_pos_reset_stack,
            *getattr(self, "_style_reset_buttons", []),
        ):
            b.setText("")
            b.setToolTip(rst_txt)
        self._set_insp_label(self.lbl_sung_grad, tr(L, "lbl_sung_grad"))
        self._set_insp_label(self.lbl_duet_cols, tr(L, "lbl_duet_cols"))
        self._set_insp_label(self.lbl_out_stroke, tr(L, "lbl_strokes_pair"))
        self._set_insp_label(self.lbl_in_stroke, tr(L, "lbl_in_stroke"))
        self._set_insp_label(self.lbl_sung_stroke, tr(L, "lbl_sung_stroke"))
        self.chk_sung_stroke.setText(tr(L, "chk_sung_stroke_enable"))
        self._set_insp_label(self.lbl_glow_shadow, tr(L, "lbl_glow_shadow"))
        self._set_insp_label(self.lbl_feather_row, tr(L, "lbl_feather_row"))
        self._set_insp_label(self.lbl_fx_options, tr(L, "lbl_fx_options"))

        self.sec_ruby.set_title(tr(L, "sec_effects_ruby"))
        self._set_insp_label(self.lbl_ruby_enable, tr(L, "lbl_ruby_enable"))
        self.chk_ruby.setText(tr(L, "chk_ruby"))
        self._set_insp_label(self.lbl_ruby_anim_row, tr(L, "lbl_ruby_anim_row"))
        self.chk_ruby_animate.setText(tr(L, "chk_ruby_animate"))
        self._set_insp_label(self.lbl_ruby_font, tr(L, "lbl_ruby_font"))
        self.chk_ruby_follow_font.setText(tr(L, "chk_ruby_follow_font"))
        self._set_insp_label(self.lbl_ruby_size_style, tr(L, "lbl_ruby_size_style"))
        self.chk_ruby_bold.setText(tr(L, "chk_ruby_bold"))
        self._set_insp_label(self.lbl_ruby_spacing, tr(L, "lbl_ruby_spacing"))
        self.lbl_micro_ruby_y.setText(tr(L, "micro_ruby_y"))
        self.lbl_micro_ruby_track.setText(tr(L, "micro_ruby_track"))
        self._set_insp_label(self.lbl_ruby_color_mode, tr(L, "lbl_ruby_color_mode"))
        self.chk_ruby_follow_colors.setText(tr(L, "chk_ruby_follow_colors"))
        self._set_insp_label(self.lbl_ruby_fill_cols, tr(L, "lbl_ruby_fill_cols"))
        self.lbl_ruby_unsung_chip.setText(tr(L, "lbl_ruby_unsung_chip"))
        self.lbl_ruby_sung_chip.setText(tr(L, "lbl_ruby_sung_chip"))
        self._set_insp_label(self.lbl_ruby_stroke, tr(L, "lbl_ruby_stroke"))
        self.lbl_micro_ruby_stroke_w.setText(tr(L, "micro_width"))
        self._set_insp_label(self.lbl_ruby_shadow, tr(L, "lbl_ruby_shadow"))
        self.chk_ruby_shadow.setText(tr(L, "chk_ruby_shadow"))
        phonetic_inspector.localize(self)
        self._refresh_color_swatches()

        self.sec_timing.set_title(tr(L, "sec_effects_timing"))
        self._set_insp_label(self.lbl_timing_rolls, tr(L, "lbl_timing_rolls"))
        self._set_insp_label(self.lbl_timing_pre_roll, tr(L, "lbl_timing_pre_roll"))
        self._set_insp_label(self.lbl_timing_post_roll, tr(L, "lbl_timing_post_roll"))
        self._set_insp_label(self.lbl_timing_offset, tr(L, "lbl_timing_offset"))

        self.sec_transition.set_title(tr(L, "sec_effects_transition"))
        self._set_insp_label(self.lbl_tr_enable, tr(L, "sec_effects_transition"))
        self.chk_tr_enabled.setText(tr(L, "tr_enable"))
        self._set_insp_label(self.lbl_tr_scope, tr(L, "tr_scope"))
        for idx_s, skey in enumerate(("tr_scope_all", "tr_scope_first", "tr_scope_para", "tr_scope_non_first")):
            self.combo_tr_scope.setItemText(idx_s, tr(L, skey))
        self._set_insp_label(self.lbl_tr_in_dur, f"{tr(L, 'tr_in_enable')} {tr(L, 'tr_dur')}")
        self.chk_tr_in_enabled.setText(tr(L, "chk_sung_stroke_enable"))
        self._set_insp_label(self.lbl_tr_in_type, f"{tr(L, 'tr_in_enable')} {tr(L, 'tr_type')}")
        self._set_insp_label(self.lbl_tr_in_easing, tr(L, "tr_easing"))
        self._set_insp_label(self.lbl_tr_in_blur, tr(L, "tr_blur"))
        self._set_insp_label(self.lbl_tr_in_spacing, tr(L, "tr_spacing"))
        self._set_insp_label(self.lbl_tr_in_dist_scale, tr(L, "tr_dist_scale"))
        self._set_insp_label(self.lbl_tr_out_dur, f"{tr(L, 'tr_out_enable')} {tr(L, 'tr_dur')}")
        self.chk_tr_out_enabled.setText(tr(L, "chk_sung_stroke_enable"))
        self._set_insp_label(self.lbl_tr_out_type, f"{tr(L, 'tr_out_enable')} {tr(L, 'tr_type')}")
        self._set_insp_label(self.lbl_tr_out_easing, tr(L, "tr_easing"))
        self._set_insp_label(self.lbl_tr_out_blur, tr(L, "tr_blur"))
        self._set_insp_label(self.lbl_tr_out_spacing, tr(L, "tr_spacing"))
        self._set_insp_label(self.lbl_tr_out_dist_scale, tr(L, "tr_dist_scale"))

        tr_type_keys = (
            "tr_type_none",
            "tr_type_fade",
            "tr_type_slide_up",
            "tr_type_slide_down",
            "tr_type_slide_left",
            "tr_type_slide_right",
            "tr_type_zoom_in",
            "tr_type_zoom_out",
            "tr_type_wipe_lr",
            "tr_type_blur_focus",
        )
        for i_t, tk in enumerate(tr_type_keys):
            self.combo_tr_in_type.setItemText(i_t, tr(L, tk))
        self.combo_tr_out_type.setItemText(0, tr(L, "tr_type_same_as_in"))
        for i_t, tk in enumerate(tr_type_keys):
            self.combo_tr_out_type.setItemText(i_t + 1, tr(L, tk))

        for cb in (self.combo_tr_in_easing, self.combo_tr_out_easing):
            for i_e, ek in enumerate(("tr_ease_linear", "tr_ease_out", "tr_ease_in_out", "tr_ease_back")):
                cb.setItemText(i_e, tr(L, ek))
        for cb in (self.combo_tr_in_blur_dir, self.combo_tr_out_blur_dir):
            for i_b, bk in enumerate(("tr_blur_h", "tr_blur_v", "tr_blur_both")):
                cb.setItemText(i_b, tr(L, bk))

        self.sec_indicator.set_title(tr(L, "sec_effects_indicator"))
        self._set_insp_label(self.lbl_ind_enable, tr(L, "sec_effects_indicator"))
        self.chk_ind_enabled.setText(tr(L, "ind_enable"))
        self._set_insp_label(self.lbl_ind_quick, tr(L, "ind_quick"))
        self.btn_ind_quick_bars.setText(tr(L, "ind_quick_bars"))
        self.btn_ind_quick_dots.setText(tr(L, "ind_quick_dots"))
        self.btn_ind_quick_num.setText(tr(L, "ind_quick_num"))
        self.btn_ind_quick_bar.setText(tr(L, "ind_quick_bar"))
        self._set_insp_label(self.lbl_ind_dur, tr(L, "ind_dur_beat"))
        self.chk_ind_beat_sync.setText(tr(L, "ind_beat_sync"))
        self._set_insp_label(self.lbl_ind_para_gap, tr(L, "ind_new_para"))
        self.chk_ind_new_para.setText(tr(L, "chk_sung_stroke_enable"))
        self._set_insp_label(self.lbl_ind_type, tr(L, "ind_type"))
        self._set_insp_label(self.lbl_ind_mode, tr(L, "ind_mode"))
        self._set_insp_label(self.lbl_ind_pos, tr(L, "ind_pos"))
        self._set_insp_label(self.lbl_ind_gap_size, tr(L, "ind_gap_size"))
        self._set_insp_label(self.lbl_ind_width_cnt, tr(L, "ind_width_cnt"))
        self._set_insp_label(self.lbl_ind_sp_ratio, tr(L, "ind_sp_ratio"))
        self._set_insp_label(self.lbl_ind_align, tr(L, "ind_align"))
        self._set_insp_label(self.lbl_ind_direction, tr(L, "ind_direction"))
        self._set_insp_label(self.lbl_ind_base_cols, tr(L, "ind_base_cols"))
        self._set_insp_label(self.lbl_ind_ov_cols, tr(L, "ind_ov_cols"))
        self.lbl_ind_fill_chip.setText(tr(L, "lbl_ind_fill_chip"))
        self.lbl_ind_stroke_chip.setText(tr(L, "lbl_ind_stroke_chip"))
        self.lbl_ind_ov_fill_chip.setText(tr(L, "lbl_ind_fill_chip"))
        self.lbl_ind_ov_stroke_chip.setText(tr(L, "lbl_ind_stroke_chip"))
        self._set_insp_label(self.lbl_ind_stroke_w, tr(L, "ind_stroke_w"))
        self._set_insp_label(self.lbl_ind_shadow_row, tr(L, "ind_shadow_row"))
        self.chk_ind_shadow.setText(tr(L, "chk_sung_stroke_enable"))
        self._set_insp_label(self.lbl_ind_blink, tr(L, "ind_blink_row"))
        self.chk_ind_blink.setText(tr(L, "chk_sung_stroke_enable"))
        self._refresh_color_swatches()

        for i_it, itk in enumerate((
            "ind_type_dots",
            "ind_type_volume_bars",
            "ind_type_numeric",
            "ind_type_stars",
            "ind_type_notes",
            "ind_type_progress_bar",
        )):
            self.combo_ind_type.setItemText(i_it, tr(L, itk))
        self.combo_ind_mode.setItemText(0, tr(L, "ind_mode_vanish"))
        self.combo_ind_mode.setItemText(1, tr(L, "ind_mode_overlay"))
        for i_al, alk in enumerate(("ind_align_left", "ind_align_center", "ind_align_right")):
            self.combo_ind_align.setItemText(i_al, tr(L, alk))
        for i_dr, drk in enumerate(("ind_dir_rtl", "ind_dir_ltr")):
            self.combo_ind_direction.setItemText(i_dr, tr(L, drk))

        self.sec_adv_extra.set_title(tr(L, "sec_effects_anim"))
        self.chk_trans.setText(tr(L, "chk_trans"))
        self.chk_glow.setText(tr(L, "chk_glow"))
        self.chk_sparkles.setText(tr(L, "chk_sparkles"))
        self.btn_export_tpl.setText(tr(L, "btn_exp_kstyle"))
        self.btn_import_tpl.setText(tr(L, "btn_imp_kstyle"))

        # Right Inspector — Export (DaVinci Resolve Deliver Style)
        self.btn_exp_mode_burn.setText(tr(L, "exp_mode_burn"))
        self.btn_exp_mode_alpha.setText(tr(L, "exp_mode_alpha"))
        self.btn_exp_mode_subs.setText(tr(L, "exp_mode_subs"))
        self.btn_export_utils.setToolTip(tr(L, "tip_export_utils"))
        self.act_utils_kpack.setText(tr(L, "btn_exp_kpack"))
        self.act_utils_unpack.setText(tr(L, "btn_imp_kpack"))
        self.act_utils_kproj.setText(tr(L, "btn_exp_kproj"))

        self.sec_export_video.set_title(tr(L, "sec_export_video"))
        self.sec_export_media.set_title(tr(L, "sec_export_media"))
        self.sec_export_output.set_title(tr(L, "sec_export_output"))
        self.sub_box.set_title(tr(L, "sec_export_subtitles"))

        self.lbl_render_format.setText(tr(L, "lbl_render_format"))
        self._rebuild_export_format_options()
        self.lbl_render_res_fps.setText(tr(L, "lbl_render_res"))
        self.export_res_combo.setItemText(0, tr(L, "res_1080p"))
        self.export_res_combo.setItemText(1, tr(L, "res_4k"))
        self.export_res_combo.setItemText(2, tr(L, "res_720p"))
        self.export_res_combo.setItemText(3, tr(L, "res_vertical"))
        for i in range(4, self.export_res_combo.count()):
            if self.export_res_combo.itemData(i, _EXPORT_CUSTOM_ROLE):
                res_pair = self.export_res_combo.itemData(i)
                if isinstance(res_pair, (tuple, list)) and len(res_pair) == 2:
                    self.export_res_combo.setItemText(
                        i, f"{int(res_pair[0])} × {int(res_pair[1])} ({tr(L, 'res_source')})"
                    )
        self.lbl_alpha_channel.setText(tr(L, "lbl_alpha_channel"))
        self.lbl_bg_src.setText(tr(L, "lbl_bg_src"))
        self.btn_bg_browse.setText(tr(L, "btn_bg_browse"))
        self.lbl_render_audio.setText(tr(L, "lbl_render_audio"))
        self.export_audio_combo.setItemText(0, tr(L, "audio_cfg_dual"))
        self.export_audio_combo.setItemText(1, tr(L, "audio_cfg_inst"))
        self.export_audio_combo.setItemText(2, tr(L, "audio_cfg_orig"))
        self.export_audio_combo.setItemText(3, tr(L, "audio_cfg_all"))
        self.export_audio_combo.setItemText(4, tr(L, "audio_cfg_mute"))
        self.lbl_inst_audio.setText(tr(L, "lbl_inst_audio"))
        self.btn_inst_browse.setText(tr(L, "btn_inst_browse"))
        self.lbl_export_scope_title.setText(tr(L, "lbl_export_scope_title"))
        self.btn_scope_full.setText(tr(L, "exp_scope_full_btn"))
        self.btn_scope_range.setText(tr(L, "exp_scope_range_btn"))

        for fmt_k, (t_lbl, d_lbl) in self._sub_card_labels.items():
            t_lbl.setText(tr(L, f"sub_card_{fmt_k}_title"))
            d_lbl.setText(tr(L, f"sub_card_{fmt_k}_desc"))

        self.lbl_container.setText(tr(L, "lbl_container_codec"))
        self.comp_container.setItemText(0, tr(L, "cont_mp4"))
        self.comp_container.setItemText(1, tr(L, "cont_mkv"))
        self.comp_container.setItemText(2, tr(L, "cont_mov"))
        self.comp_container.setItemText(3, tr(L, "cont_webm"))
        self.btn_cancel_render.setText(tr(L, "btn_cancel_short"))
        if not self.btn_cancel_render.isEnabled():
            self.lbl_render_status.setText(tr(L, "msg_render_ready"))
        self._update_export_alpha_badge()
        self._sync_export_media_pills()
        self._update_export_cta_text()

        self.btn_export_ass.setText(tr(L, "btn_ass"))
        self.btn_export_srt.setText(tr(L, "btn_srt"))
        self.btn_export_lrc.setText(tr(L, "btn_lrc"))
        self.btn_export_elrc.setText(tr(L, "btn_elrc"))

        self.btn_prores.setText(tr(L, "btn_prores"))
        self.btn_hevc_alpha.setText(tr(L, "btn_hevc_alpha"))
        self.btn_qtrle.setText(tr(L, "btn_qtrle"))
        self.btn_webm_alpha.setText(tr(L, "btn_webm_alpha"))

        self.lbl_proj_deps.setText(tr(L, "lbl_proj_deps"))
        self.btn_export_kproj_as.setText(tr(L, "btn_exp_kproj"))
        self.btn_exp_kpack.setText(tr(L, "btn_exp_kpack"))
        self.btn_imp_kpack.setText(tr(L, "btn_imp_kpack"))
        self._update_project_deps_summary()
        self._update_export_summary()

        # Timeline Controls & Status Bar (Icon-First 28x28 Toolbar with Shortcut Tooltips)
        self.lbl_tl_view.setText(tr(L, "lbl_view"))
        self.tl_view_combo.setItemText(0, tr(L, "view_both"))
        self.tl_view_combo.setItemText(1, tr(L, "view_wave"))
        self.tl_view_combo.setItemText(2, tr(L, "view_mel"))
        self.lbl_tl_wave.setText(tr(L, "lbl_wave"))
        self.wf_source_combo.setItemText(0, tr(L, "wf_vocal"))
        self.wf_source_combo.setItemText(1, tr(L, "wf_mix"))
        self.wf_source_combo.setItemText(2, tr(L, "wf_both"))
        self.lbl_tl_zoom.setText(tr(L, "lbl_zoom"))
        self.btn_zoom_out.setText("")
        self.btn_zoom_out.setToolTip(f"{tr(L, 'timeline_zoom_out')} (-)")
        self.btn_zoom_in.setText("")
        self.btn_zoom_in.setToolTip(f"{tr(L, 'timeline_zoom_in')} (+)")
        self.btn_zoom_fit.setText("")
        self.btn_zoom_fit.setToolTip(f"{tr(L, 'timeline_fit')} (\\)")
        self.lbl_selection_info.setText(tr(L, "sel_none"))
        self.btn_prev_tok.setText("")
        self.btn_prev_tok.setToolTip(f"{tr(L, 'btn_prev_tok')} (↑)")
        self.btn_next_tok.setText("")
        self.btn_next_tok.setToolTip(f"{tr(L, 'btn_next_tok')} (↓)")
        self.btn_split_tok.setText("")
        self.btn_split_tok.setToolTip(f"{tr(L, 'btn_split_tok')} (S)")
        self.btn_merge_tok.setText("")
        self.btn_merge_tok.setToolTip(f"{tr(L, 'btn_merge_tok')} (M)")
        self.btn_verify_tok.setText("")
        self.btn_verify_tok.setToolTip(f"{tr(L, 'btn_verify_tok')} (Shift+V)")
        self.btn_line_left.setText("")
        self.btn_line_left.setToolTip(f"{tr(L, 'btn_line_left')} (;)")
        self.btn_line_right.setText("")
        self.btn_line_right.setToolTip(f"{tr(L, 'btn_line_right')} (')")
        self.btn_tl_snap.setText("")
        self.btn_tl_snap.setToolTip(f"{tr(L, 'chk_snap_beat')} (G)")
        self.btn_tl_tracks.setText("")
        self.btn_tl_tracks.setToolTip(tr(L, "btn_tl_tracks"))
        self._tl_track_actions["video"].setText(tr(L, "track_video"))
        self._tl_track_actions["audio"].setText(tr(L, "track_audio"))
        self._tl_track_actions["lines"].setText(tr(L, "track_lines"))
        self._tl_track_actions["words"].setText(tr(L, "track_words"))
        self.tl_height_combo.setItemText(0, tr(L, "tl_height_compact"))
        self.tl_height_combo.setItemText(1, tr(L, "tl_height_std"))
        self.tl_height_combo.setItemText(2, tr(L, "tl_height_tall"))
        self.btn_tl_marker.setText("")
        self.btn_tl_marker.setToolTip(f"{tr(L, 'btn_add_marker')} (K)")
        self.btn_tl_set_in.setText("")
        self.btn_tl_set_in.setToolTip(f"{tr(L, 'tip_loop_in')} (I)")
        self.btn_tl_set_out.setText("")
        self.btn_tl_set_out.setToolTip(f"{tr(L, 'tip_loop_out')} (O)")
        self.btn_tl_clear_loop.setText("")
        self.btn_tl_clear_loop.setToolTip(f"{tr(L, 'btn_clear_io')} (Alt+X)")
        if hasattr(self, "btn_panel_restore"):
            self.btn_panel_restore.setText("⤡ " + tr(L, "btn_stage_restore"))
        if hasattr(self, "_refresh_in_out_indicators"):
            self._refresh_in_out_indicators()
        if hasattr(self, "btn_add_audio_track"):
            self.btn_add_audio_track.setText("")
            self.btn_add_audio_track.setToolTip(tr(L, "tip_add_audio_track"))
            self.btn_auto_align.setText("")
            self.btn_auto_align.setToolTip(tr(L, "tip_auto_align"))
            self.btn_ab_switch.setText("")
            self.btn_ab_switch.setToolTip(tr(L, "tip_ab_switch"))
            self.btn_ghost_overlay.setText("")
            self.btn_ghost_overlay.setToolTip(tr(L, "tip_ghost_overlay"))
            self.btn_track_phase.setToolTip(tr(L, "tip_track_phase_btn"))
            self.btn_track_rms_match.setToolTip(tr(L, "tip_track_rms_match"))
        if hasattr(self, "btn_tool_select"):
            self.btn_tool_select.setToolTip(tr(L, "tool_select"))
            self.btn_tool_razor.setToolTip(tr(L, "tool_razor"))
            self.btn_tool_merge.setToolTip(tr(L, "tool_merge"))
            self.btn_tool_tap.setToolTip(tr(L, "tool_tap"))
            self.btn_tool_verify.setToolTip(tr(L, "tool_verify"))
            self.btn_tool_marker.setToolTip(tr(L, "tool_marker"))
            self.btn_tool_snap.setToolTip(tr(L, "tool_snap"))
            self.btn_tool_fit.setToolTip(tr(L, "tool_fit"))
        self.statusBar().showMessage(tr(L, "status_bar_hint"))

        self._update_media_status_banner()
        self._update_workflow_guide()
        self._update_project_badge()
        self._update_stage_maximize_button()
        self._pm_retranslate()
        self._nle_retranslate_toolbar()

    def _panel_for_widget(self, w: Optional[QWidget]) -> Optional[str]:
        cur = w
        left_dock = getattr(self, "left_dock_tabs", None)
        right_dock = getattr(self, "inspector_tabs", None)
        tl_panel = getattr(self, "tl_panel", None)
        stage_panel = getattr(self, "stage_panel", None)
        while cur is not None:
            if left_dock is not None and cur is left_dock:
                return "left"
            if right_dock is not None and cur is right_dock:
                return "right"
            if tl_panel is not None and cur is tl_panel:
                return "timeline"
            if stage_panel is not None and cur is stage_panel:
                return "stage"
            cur = cur.parentWidget()
        return None

    def _update_active_panel_from_widget(self, w: Optional[QWidget]) -> None:
        panel = self._panel_for_widget(w)
        if panel is not None:
            self._last_active_panel = panel

    def _resolve_maximize_target_panel(self) -> str:
        fw = QApplication.focusWidget()
        if fw is not None:
            p = self._panel_for_widget(fw)
            if p is not None:
                return p
        try:
            hover_w = QApplication.widgetAt(QCursor.pos())
            if hover_w is not None and (hover_w is self or hover_w.window() is self):
                p = self._panel_for_widget(hover_w)
                if p is not None:
                    return p
        except Exception:
            pass
        return self._last_active_panel or "stage"

    @staticmethod
    def _set_two_column_split(
        root_layout: Optional[QVBoxLayout],
        key: str,
        left_widgets: list[QWidget],
        right_widgets: list[QWidget],
        active: bool,
        *,
        left_stretch_tail: bool = True,
        right_stretch_tail: bool = True,
        restore_tail_stretch: bool = True,
        footer_widget: Optional[QWidget] = None,
    ) -> None:
        if root_layout is None:
            return
        cache_attr = f"_split_container_{key}"
        split_w = getattr(root_layout, cache_attr, None)

        if active:
            if split_w is not None:
                return
            # Clear items from root_layout (re-adding footer_widget at bottom afterwards)
            while root_layout.count():
                item = root_layout.takeAt(0)
                if item.widget() is not None and item.widget() is footer_widget:
                    pass
            split_w = QWidget()
            split_h = QHBoxLayout(split_w)
            split_h.setContentsMargins(0, 0, 0, 0)
            split_h.setSpacing(10)

            col_l = QWidget()
            col_l.setMinimumWidth(0)
            lv = QVBoxLayout(col_l)
            lv.setContentsMargins(0, 0, 0, 0)
            lv.setSpacing(6)
            for idx_w, w_item in enumerate(left_widgets):
                st = 1 if (not left_stretch_tail and idx_w == len(left_widgets) - 1) else 0
                lv.addWidget(w_item, st)
            if left_stretch_tail:
                lv.addStretch(1)

            col_r = QWidget()
            col_r.setMinimumWidth(0)
            rv = QVBoxLayout(col_r)
            rv.setContentsMargins(0, 0, 0, 0)
            rv.setSpacing(6)
            for idx_w, w_item in enumerate(right_widgets):
                st = 1 if (not right_stretch_tail and idx_w == len(right_widgets) - 1) else 0
                rv.addWidget(w_item, st)
            if right_stretch_tail:
                rv.addStretch(1)

            split_h.addWidget(col_l, 1)
            split_h.addWidget(col_r, 1)
            root_layout.addWidget(split_w, 1)
            if footer_widget is not None:
                root_layout.addWidget(footer_widget)
            setattr(root_layout, cache_attr, split_w)
        else:
            if split_w is None:
                return
            while root_layout.count():
                root_layout.takeAt(0)
            for idx_w, w_item in enumerate(left_widgets):
                st = 1 if (not left_stretch_tail and idx_w == len(left_widgets) - 1) else 0
                root_layout.addWidget(w_item, st)
            for idx_w, w_item in enumerate(right_widgets):
                st = 1 if (not right_stretch_tail and idx_w == len(right_widgets) - 1) else 0
                root_layout.addWidget(w_item, st)
            if restore_tail_stretch:
                root_layout.addStretch(1)
            if footer_widget is not None:
                root_layout.addWidget(footer_widget)
            split_w.hide()
            split_w.setParent(None)
            split_w.deleteLater()
            setattr(root_layout, cache_attr, None)

    def _apply_maximized_panel_layout(self, panel: Optional[str], active: bool) -> None:
        if panel == "left":
            self._set_two_column_split(
                getattr(self, "_media_main_layout", None),
                "media",
                [self._media_header_bar, self.meta_box],
                [self.lyr_box],
                active,
                left_stretch_tail=True,
                right_stretch_tail=False,
                restore_tail_stretch=False,
            )
            self._set_two_column_split(
                getattr(self, "_ai_studio_main_layout", None),
                "ai_studio",
                [self.ai_top_container],
                [self.ai_review_box],
                active,
                left_stretch_tail=True,
                right_stretch_tail=False,
                restore_tail_stretch=False,
            )
        elif panel == "right":
            self._set_two_column_split(
                getattr(self, "_effects_main_layout", None),
                "effects",
                [self.sec_basic, self.sec_colors, self.sec_stroke, self.sec_adv_extra],
                [self.sec_ruby, self.sec_timing, self.sec_transition, self.sec_indicator],
                active,
                left_stretch_tail=True,
                right_stretch_tail=True,
                restore_tail_stretch=True,
            )
            self._set_two_column_split(
                getattr(self, "_export_main_layout", None),
                "export",
                [self.sec_export_video],
                [self.sec_export_media, self.sec_export_output, self.sub_box],
                active,
                left_stretch_tail=True,
                right_stretch_tail=True,
                restore_tail_stretch=True,
            )
        elif panel == "timeline" and hasattr(self, "timeline_widget"):
            self.timeline_widget.updateGeometry()
            QTimer.singleShot(0, lambda: self._sync_timeline_scrollbar(self.timeline_widget.scroll_x_ms))

    def _update_stage_maximize_button(self) -> None:
        L = self.ui_lang
        any_max = self._maximized_panel is not None or self._is_stage_maximized
        if hasattr(self, "btn_stage_maximize"):
            if any_max:
                self.btn_stage_maximize.setText("")
                self.btn_stage_maximize.setToolTip(tr(L, "tip_stage_restore"))
            else:
                self.btn_stage_maximize.setText("")
                self.btn_stage_maximize.setToolTip(tr(L, "tip_stage_maximize"))
        if hasattr(self, "btn_panel_restore"):
            self.btn_panel_restore.setText("⤡ " + tr(L, "btn_stage_restore"))
        if hasattr(self, "lbl_panel_max_title") and self._maximized_panel in ("left", "right", "timeline"):
            name_key = f"panel_name_{self._maximized_panel}"
            self.lbl_panel_max_title.setText(
                tr(L, "msg_panel_maximized", panel=tr(L, name_key))
            )
        if hasattr(self, "btn_stage_fullscreen"):
            self.btn_stage_fullscreen.blockSignals(True)
            self.btn_stage_fullscreen.setChecked(self._is_stage_fullscreen)
            self.btn_stage_fullscreen.blockSignals(False)
            self.btn_stage_fullscreen.setText("")
            self.btn_stage_fullscreen.setToolTip(tr(L, "btn_fullscreen_exit") if self._is_stage_fullscreen else tr(L, "tip_fullscreen"))
        self._pm_refresh_monitor_icons()
        self._nle_refresh_theme()

    def _toggle_stage_fullscreen(self, force: Optional[bool] = None) -> None:
        target = not self._is_stage_fullscreen if force is None else bool(force)
        if target == self._is_stage_fullscreen:
            return
        self._is_stage_fullscreen = target
        if target:
            if self._maximized_panel != "stage":
                self._toggle_stage_maximize(True, panel="stage")
            if hasattr(self, "menuBar") and self.menuBar() is not None and not self.menuBar().isNativeMenuBar():
                self.menuBar().hide()
            self.showFullScreen()
        else:
            self.showNormal()
            if hasattr(self, "menuBar") and self.menuBar() is not None and not self.menuBar().isNativeMenuBar():
                self.menuBar().show()
            if self._maximized_panel is not None or self._is_stage_maximized:
                self._toggle_stage_maximize(False)
        self._update_stage_maximize_button()

    def _toggle_stage_maximize(self, force: Optional[bool] = None, panel: Optional[str] = None) -> None:
        sender = self.sender()
        if isinstance(sender, QAction) and not sender.isCheckable():
            force = None
        was_max = self._maximized_panel is not None or self._is_stage_maximized
        target_state = not was_max if force is None else bool(force)
        if not target_state and not was_max:
            return
        if target_state and was_max and (panel is None or panel == self._maximized_panel):
            return

        if target_state:
            target_panel = panel or self._resolve_maximize_target_panel()
            if target_panel not in ("left", "stage", "right", "timeline"):
                target_panel = "stage"
            if not was_max:
                self._saved_upper_splitter_sizes = list(self.upper_splitter.sizes())
                self._saved_root_splitter_sizes = list(self.root_splitter.sizes())
            elif self._maximized_panel is not None and self._maximized_panel != target_panel:
                self._apply_maximized_panel_layout(self._maximized_panel, False)

            self._maximized_panel = target_panel
            self._is_stage_maximized = target_panel == "stage"

            if target_panel == "timeline":
                self.upper_splitter.hide()
                if hasattr(self, "tl_panel") and self.tl_panel is not None:
                    self.tl_panel.show()
            else:
                self.upper_splitter.show()
                self.left_dock_tabs.setVisible(target_panel == "left")
                self.stage_panel.setVisible(target_panel == "stage")
                self.inspector_tabs.setVisible(target_panel == "right")
                if hasattr(self, "tl_panel") and self.tl_panel is not None:
                    self.tl_panel.hide()

            if hasattr(self, "_panel_max_bar"):
                self._panel_max_bar.setVisible(target_panel in ("left", "right", "timeline"))

            self._apply_maximized_panel_layout(target_panel, True)
            self._update_stage_maximize_button()
            self._sync_panel_toggle_state()
            if target_panel == "stage":
                self.statusBar().showMessage(tr(self.ui_lang, "msg_stage_maximized"), 3000)
            else:
                pname = tr(self.ui_lang, f"panel_name_{target_panel}")
                self.statusBar().showMessage(tr(self.ui_lang, "msg_panel_maximized", panel=pname), 3000)
        else:
            prev_panel = self._maximized_panel
            self._maximized_panel = None
            self._is_stage_maximized = False
            if prev_panel is not None:
                self._apply_maximized_panel_layout(prev_panel, False)
            if hasattr(self, "_panel_max_bar"):
                self._panel_max_bar.hide()

            self.upper_splitter.show()
            self.stage_panel.show()
            self.left_dock_tabs.show()
            self.inspector_tabs.show()
            if hasattr(self, "tl_panel") and self.tl_panel is not None:
                self.tl_panel.show()

            if self._saved_upper_splitter_sizes and len(self._saved_upper_splitter_sizes) == 3:
                self.upper_splitter.setSizes(self._saved_upper_splitter_sizes)
            else:
                self.upper_splitter.setSizes(self._compute_responsive_upper_splitter_sizes())

            if self._saved_root_splitter_sizes and len(self._saved_root_splitter_sizes) == 2:
                self.root_splitter.setSizes(self._saved_root_splitter_sizes)
            else:
                root_h = max(600, self.root_splitter.height() or int(self.height() * 0.92))
                self.root_splitter.setSizes([int(root_h * 0.7), int(root_h * 0.3)])

            self._update_stage_maximize_button()
            self._sync_panel_toggle_state()
            self.statusBar().showMessage(tr(self.ui_lang, "msg_stage_restored"), 2000)

        self.preview_widget.update()
        self.stage_panel.update()

    def _bind_shortcuts(self) -> None:
        # Install a weak-referenced app-level event filter once for Premiere/CapCut NLE shortcuts
        # and KTV hold-release Tap-to-Sync without leaking pointers or blocking text inputs.
        if getattr(self, "_shortcut_filter", None) is not None:
            return
        qapp = QApplication.instance()
        if qapp is not None:
            self._shortcut_filter = _WindowShortcutFilter(self, qapp)
            qapp.installEventFilter(self._shortcut_filter)

    @staticmethod
    def _is_text_input_widget(w: Optional[QWidget]) -> bool:
        return isinstance(w, (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox)) or (
            isinstance(w, QComboBox) and w.isEditable()
        )

    def _has_unsaved_project_changes(self) -> bool:
        return bool(self.project is not None and self._is_dirty)

    def _prompt_save_before_close(self) -> bool:
        """Prompts to save unsaved project changes before closing. Returns True to close, False to abort."""
        if not getattr(self, "_prompt_save_on_close", True):
            return True
        if not self._has_unsaved_project_changes():
            return True
        proj_name = (
            self.ed_title.text().strip()
            or str((self.project or {}).get("title") or "").strip()
            or "Untitled"
        )
        L = self.ui_lang
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(tr(L, "dlg_unsaved_title"))
        box.setText(tr(L, "dlg_unsaved_msg", name=proj_name))
        btn_save = box.addButton(tr(L, "btn_save_close"), QMessageBox.ButtonRole.AcceptRole)
        btn_discard = box.addButton(tr(L, "btn_discard_close"), QMessageBox.ButtonRole.DestructiveRole)
        btn_cancel = box.addButton(tr(L, "btn_cancel_close"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_save)
        box.setEscapeButton(btn_cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_save:
            return bool(self._save_project_quick())
        if clicked is btn_discard:
            return True
        return False

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_dark_titlebar(self)

    def closeEvent(self, event) -> None:
        self._mw_stop_audition()
        if not getattr(self, "_close_pending", False) and not self._prompt_save_before_close():
            event.ignore()
            return
        workers = set(getattr(self, "_background_workers", ())) | set(getattr(self, "_active_media_workers", ()))
        active_ai = getattr(self, "_active_ai_worker", None)
        if active_ai is not None:
            workers.add(active_ai)
        running = [worker for worker in workers if worker.isRunning()]
        if running:
            self._close_pending = True
            self._ai_cancel_requested = True
            for worker in running:
                if hasattr(worker, "cancel"):
                    worker.cancel()
                else:
                    worker.requestInterruption()
            self.statusBar().showMessage(tr(self.ui_lang, "msg_wait_for_tasks"))
            event.ignore()
            # Keep the window and QThread owners alive until cooperative cleanup finishes.
            QTimer.singleShot(150, self.close)
            return
        self._close_pending = False
        self._is_closed = True
        self._close_modal_progress()
        if self._tap_countdown_active:
            self._cancel_tap_countdown(notify=False)
        self._media_import_seq += 1
        self._ai_cancel_requested = True
        if getattr(self, "_active_ai_loop", None) is not None:
            try:
                self._active_ai_loop.quit()
            except Exception:
                pass
        if getattr(self, "_active_ai_worker", None) is not None:
            try:
                self._active_ai_worker.requestInterruption()
                self._active_ai_worker.wait(2000)
            except Exception:
                pass
            self._active_ai_worker = None
        self._ai_elapsed_timer.stop()
        self._sim_timer.stop()
        if getattr(self, "_qt_log_handler", None) is not None:
            for logger_name in ("ai_worker", "app", "lyricpulse"):
                logging.getLogger(logger_name).removeHandler(self._qt_log_handler)
        for worker in list(getattr(self, "_active_media_workers", ())):
            try:
                worker.requestInterruption()
                worker.wait(1500)
            except Exception:
                pass
        self._active_media_workers.clear()
        for player in (self._media_player, self._bg_video_player):
            self._safe_stop_player(player, detach_sink=True)
            if player is not None:
                try:
                    player.setSource(QUrl())
                    player.setAudioOutput(None)
                    player.deleteLater()
                except Exception:
                    pass
        if self._audio_output is not None:
            try:
                self._audio_output.deleteLater()
            except Exception:
                pass
        if self._media_devices is not None:
            try:
                self._media_devices.audioOutputsChanged.disconnect(self._sync_default_audio_output)
            except Exception:
                pass
            try:
                self._media_devices.deleteLater()
            except Exception:
                pass
        self._media_player = None
        self._bg_video_player = None
        self._audio_output = None
        self._media_devices = None
        if getattr(self, "_audio_mixer", None) is not None:
            try:
                self._audio_mixer.clear_tracks()
            except Exception:
                pass
        self.db = None
        qapp = QApplication.instance()
        if qapp is not None:
            qapp.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        flt = getattr(self, "_shortcut_filter", None)
        if qapp is not None and flt is not None:
            qapp.removeEventFilter(flt)
            flt.deleteLater()
            self._shortcut_filter = None
        super().closeEvent(event)

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        try:
            if event is not None and event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
                self._sync_default_audio_output()
        except Exception:
            pass

    def keyPressEvent(self, event) -> None:
        if self._handle_shortcut_key_event(event, is_release=False):
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if self._handle_shortcut_key_event(event, is_release=True):
            event.accept()
            return
        super().keyReleaseEvent(event)

    def _sync_project_metadata_for_save(self) -> None:
        if self.project is None:
            return
        self.project["title"] = self.ed_title.text().strip()
        self.project["artist"] = self.ed_artist.text().strip()
        self.project["background_media_path"] = self.ed_bg_media.text().strip() or None
        self.project["instrumental_audio_path"] = self.ed_inst_audio.text().strip() or None
        if self._audio_path:
            self.project["source_media_path"] = self._audio_path
        self._sync_line_style_overrides()

    def _sync_project_to_db_quietly(self) -> None:
        """Keep the in-memory/SQLite DB snapshot aligned with UI media updates without polluting undo/dirty state."""
        if self.db is not None and self.project is not None:
            self._sync_project_metadata_for_save()
            self.db.save_project(json.dumps(self.project), "sync_media", False)

    def _restore_project_metadata_controls(self) -> None:
        """Restore metadata without emitting edits into the undo/redo snapshot being restored."""
        if self.project is None:
            return
        for widget, key in (
            (self.ed_title, "title"),
            (self.ed_artist, "artist"),
            (self.ed_bg_media, "background_media_path"),
            (self.ed_inst_audio, "instrumental_audio_path"),
        ):
            was_blocked = widget.blockSignals(True)
            try:
                widget.setText(str(self.project.get(key) or ""))
            finally:
                widget.blockSignals(was_blocked)
        self._audio_path = str(self.project.get("source_media_path") or self.project.get("audio_path") or "")
        self._bg_media_path = str(self.project.get("background_media_path") or "")
        self._inst_override_path = str(self.project.get("instrumental_audio_path") or "")

    def _save_project_quick(self) -> bool:
        if self.project_db_path and self.db is not None and self.project is not None:
            self._sync_project_metadata_for_save()
            self.db.save_project(json.dumps(self.project), "manual_save", True)
            self._is_dirty = False
            self._update_project_badge()
            self.statusBar().showMessage(
                tr(self.ui_lang, "msg_project_saved", name=Path(self.project_db_path).name), 3000
            )
            return True
        return self._save_project_dialog()

    def _pause_playback(self) -> None:
        if self._is_playing:
            self._toggle_play()

    def _nudge_playhead(self, delta_ms: int) -> None:
        dur_ms = int((self.project or {}).get("duration_ms", 0) or 0)
        line_max = max((int(l.get("end_ms", 0) or 0) for l in (self.project or {}).get("lines", [])), default=0)
        upper = max(dur_ms, line_max, 15000)
        target = max(0, min(upper, int(self._playhead_ms) + int(delta_ms)))
        self._seek_ms(target)

    def _step_shuttle_speed(self, delta_idx: int) -> None:
        presets = (1.5, 1.25, 1.0, 0.75, 0.5)
        cur_rate = float(getattr(self, "_playback_rate", 1.0) or 1.0)
        nearest_idx = min(range(len(presets)), key=lambda i: abs(presets[i] - cur_rate))
        nxt = max(0, min(len(presets) - 1, nearest_idx + delta_idx))
        if nxt != nearest_idx or abs(presets[nxt] - cur_rate) >= 0.01:
            self.set_playback_speed(presets[nxt])

    def _get_active_in_out_range_ms(self) -> Optional[Tuple[int, int]]:
        tl = getattr(self, "timeline_widget", None)
        if tl is None:
            return None
        s = getattr(tl, "loop_start_ms", None)
        e = getattr(tl, "loop_end_ms", None)
        if s is None or e is None:
            return None
        s_i = max(0, int(s))
        e_i = max(0, int(e))
        if e_i <= s_i + 100:
            return None
        return (s_i, e_i)

    def _refresh_in_out_indicators(self) -> None:
        L = self.ui_lang
        rng = self._get_active_in_out_range_ms()
        if hasattr(self, "lbl_in_out_badge"):
            if rng is not None:
                s_tc = self._format_timecode(rng[0])
                e_tc = self._format_timecode(rng[1])
                dur_s = max(0.0, (rng[1] - rng[0]) / 1000.0)
                self.lbl_in_out_badge.setText(tr(L, "tl_in_out_active", start=s_tc, end=e_tc, dur=dur_s))
                self.lbl_in_out_badge.setStyleSheet(
                    f"color: {StudioColors.ACCENT_CYAN}; background: {StudioColors.ACCENT_PRIMARY_BG}; "
                    f"font-family: {mono_font_family()}; font-size: 10px; font-weight: 600; padding: 2px 6px; border: none; border-radius: 3px;"
                )
            else:
                self.lbl_in_out_badge.setText(tr(L, "tl_in_out_none"))
                self.lbl_in_out_badge.setStyleSheet(
                    f"color: {StudioColors.TEXT_SECONDARY}; background: {StudioColors.ELEVATED_BG}; "
                    f"font-family: {mono_font_family()}; font-size: 10px; padding: 2px 6px; border: none; border-radius: 3px;"
                )
        if hasattr(self, "btn_tl_clear_loop"):
            self.btn_tl_clear_loop.setEnabled(rng is not None)
        had_range = bool(getattr(self, "_last_had_in_out_range", False))
        if hasattr(self, "lbl_export_scope"):
            if rng is not None:
                s_tc = self._format_timecode(rng[0])
                e_tc = self._format_timecode(rng[1])
                dur_s = max(0.0, (rng[1] - rng[0]) / 1000.0)
                self.lbl_export_scope.setText(tr(L, "export_scope_range", start=s_tc, end=e_tc, dur=dur_s))
            else:
                self.lbl_export_scope.setText(tr(L, "export_scope_full"))
        if hasattr(self, "btn_scope_range") and hasattr(self, "btn_scope_full"):
            if rng is not None:
                s_tc = self._format_timecode(rng[0])
                e_tc = self._format_timecode(rng[1])
                dur_s = max(0.0, (rng[1] - rng[0]) / 1000.0)
                self.btn_scope_range.setEnabled(True)
                self.btn_scope_range.setToolTip(tr(L, "export_scope_range", start=s_tc, end=e_tc, dur=dur_s))
                if not had_range:
                    self.btn_scope_range.setChecked(True)
            else:
                self.btn_scope_range.setEnabled(False)
                self.btn_scope_range.setToolTip(tr(L, "tip_exp_scope_disabled"))
                self.btn_scope_full.setChecked(True)
        self._last_had_in_out_range = rng is not None
        if hasattr(self, "lbl_export_summary"):
            self._update_export_summary()

    @Slot(object, object)
    def _on_timeline_in_out_changed(self, _start_ms=None, _end_ms=None) -> None:
        self._refresh_in_out_indicators()

    def _clear_in_out_range(self) -> None:
        self.timeline_widget.clear_audition_loop()
        if hasattr(self, "chk_auto_loop"):
            self.chk_auto_loop.blockSignals(True)
            self.chk_auto_loop.setChecked(False)
            self.chk_auto_loop.blockSignals(False)
        self._refresh_in_out_indicators()
        self.statusBar().showMessage(tr(self.ui_lang, "msg_in_out_cleared"), 2500)

    def _mark_loop_bound(self, is_start: bool) -> None:
        tl = self.timeline_widget
        ms = max(0, int(self._playhead_ms))
        if is_start:
            tl.loop_start_ms = ms
            if tl.loop_end_ms is None or tl.loop_end_ms <= ms + 100:
                dur = max(ms + 2000, int((self.project or {}).get("duration_ms", 0) or 0))
                tl.loop_end_ms = min(dur, ms + 4000) if dur > ms + 100 else ms + 2000
        else:
            start_ms = 0 if tl.loop_start_ms is None else min(int(tl.loop_start_ms), max(0, ms - 100))
            tl.loop_start_ms = start_ms
            tl.loop_end_ms = max(start_ms + 100, ms)
        tl.auto_loop_review = True
        if hasattr(self, "chk_auto_loop"):
            self.chk_auto_loop.blockSignals(True)
            self.chk_auto_loop.setChecked(True)
            self.chk_auto_loop.blockSignals(False)
        tl.update()
        self._refresh_in_out_indicators()
        tc = self._format_timecode(tl.loop_start_ms if is_start else tl.loop_end_ms)
        self.statusBar().showMessage(
            tr(self.ui_lang, "msg_in_point_set" if is_start else "msg_out_point_set", tc=tc),
            2500,
        )

    def _focus_export_workflow(self) -> None:
        self._switch_workflow("export")
        if hasattr(self, "inspector_tabs") and self.inspector_tabs.count() >= 2:
            self.inspector_tabs.setCurrentIndex(1)

    def _handle_shortcut_key_event(
        self, event, is_release: bool = False, target_obj: Optional[QObject] = None
    ) -> bool:
        key = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)

        if QApplication.activePopupWidget() is not None or QApplication.activeModalWidget() is not None:
            return False
        if (
            getattr(self, "_modal_progress_dialog", None) is not None
            and self._modal_progress_dialog.isVisible()
        ):
            return False

        fw = QApplication.focusWidget()
        in_text = self._is_text_input_widget(fw) or (
            isinstance(target_obj, QWidget) and self._is_text_input_widget(target_obj)
        )

        # User bindings participate in the existing NLE event path, never while typing.
        if not in_text:
            from app.preferences_runtime import handle_preference_shortcut
            handled = handle_preference_shortcut(self, event, is_release)
            if handled is not None:
                return handled

        # Release events: handle KTV Tap-to-Sync hold-release key 'J' (or 'Space' when recording is active).
        if is_release:
            if event.isAutoRepeat() or in_text or ctrl or alt:
                return False
            if (
                key in (Qt.Key.Key_J, Qt.Key.Key_Space)
                and self.tap_controller.state.active
                and self.tap_controller.state.tap_mode == "hold_release"
            ):
                self._on_tap_release()
                return True
            return False

        # Escape exits fullscreen/maximized panel, text input focus, stops tap/playback, or clears multi-select.
        if key == Qt.Key.Key_Escape and not ctrl and not alt:
            if self._is_stage_fullscreen:
                self._toggle_stage_fullscreen(False)
                return True
            if self._maximized_panel is not None or self._is_stage_maximized:
                self._toggle_stage_maximize(False)
                return True
            if in_text and fw is not None:
                fw.clearFocus()
                self.timeline_widget.setFocus()
                return True
            if self._tap_countdown_active:
                self._cancel_tap_countdown(notify=True)
                return True
            if self.tap_controller.state.active:
                self._sync_tap_button(False)
                self._toggle_tap_mode(False)
                return True
            if len(self.timeline_widget.selected_token_ids) > 1 or len(self.timeline_widget.selected_line_ids) > 1:
                self.timeline_widget.clear_multi_selection()
                return True
            if self._is_playing:
                self._pause_playback()
                return True
            return False

        # Global Cmd/Ctrl shortcuts (preserve standard text editing inside focused text inputs).
        if ctrl and not alt:
            if in_text and key in (Qt.Key.Key_A, Qt.Key.Key_C, Qt.Key.Key_V, Qt.Key.Key_X, Qt.Key.Key_Z, Qt.Key.Key_Y):
                return False
            if key == Qt.Key.Key_A and not shift:
                self._select_all_timeline_subtitles()
                return True
            if key == Qt.Key.Key_Z:
                if shift:
                    self._redo()
                else:
                    self._undo()
                return True
            if key == Qt.Key.Key_Y and not shift:
                self._redo()
                return True
            if key == Qt.Key.Key_N and not shift:
                self._new_project()
                return True
            if key == Qt.Key.Key_O and not shift:
                self._open_project_dialog()
                return True
            if key == Qt.Key.Key_S:
                if shift:
                    self._save_project_dialog()
                else:
                    self._save_project_quick()
                return True
            if key == Qt.Key.Key_I and not shift:
                self._browse_audio()
                return True
            if key in (Qt.Key.Key_E, Qt.Key.Key_M) and not shift:
                self._focus_export_workflow()
                return True
            if key in (Qt.Key.Key_B, Qt.Key.Key_K) and not shift:
                self.timeline_widget.split_selected_token()
                return True
            if key in (Qt.Key.Key_Equal, Qt.Key.Key_Plus):
                self.timeline_widget.set_zoom(self.timeline_widget.px_per_sec * 1.25)
                return True
            if key == Qt.Key.Key_Minus:
                self.timeline_widget.set_zoom(self.timeline_widget.px_per_sec * 0.8)
                return True
            if key == Qt.Key.Key_BracketLeft:
                self._nudge_selected(-40, "start")
                return True
            if key == Qt.Key.Key_BracketRight:
                self._nudge_selected(40, "start")
                return True
            return False

        if alt and not ctrl:
            if key == Qt.Key.Key_X:
                self._clear_in_out_range()
                return True
            return False

        if key == Qt.Key.Key_F8 and not ctrl and not alt:
            self._jump_next_review(shift)
            return True

        # Premiere Pro style context-aware Panel Maximize/Restore shortcut (` / ~ / ·)
        if not ctrl and not alt:
            ev_text = (event.text() or "").strip()
            is_grave_or_dot = (
                key in (Qt.Key.Key_QuoteLeft, Qt.Key.Key_AsciiTilde)
                or ev_text in ("`", "~", "·", "•")
            )
            if is_grave_or_dot:
                if in_text and self._maximized_panel is None and not self._is_stage_maximized:
                    return False
                self._toggle_stage_maximize()
                return True

        # Never intercept typing or arrow keys while user is editing text/spinboxes.
        if in_text:
            return False

        # Ignore auto-repeat on discrete action/toggle keys (keep repeat enabled on nudge/seek/zoom).
        if event.isAutoRepeat() and key in (
            Qt.Key.Key_QuoteLeft,
            Qt.Key.Key_AsciiTilde,
            Qt.Key.Key_Space,
            Qt.Key.Key_J,
            Qt.Key.Key_K,
            Qt.Key.Key_L,
            Qt.Key.Key_T,
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Backspace,
            Qt.Key.Key_S,
            Qt.Key.Key_M,
            Qt.Key.Key_V,
            Qt.Key.Key_N,
            Qt.Key.Key_I,
            Qt.Key.Key_O,
            Qt.Key.Key_Backslash,
            Qt.Key.Key_Tab,
            Qt.Key.Key_Backtab,
        ):
            return True

        if key == Qt.Key.Key_A and (mods & Qt.KeyboardModifier.ControlModifier) and shift:
            self._on_ab_switch_clicked()
            return True
        if key == Qt.Key.Key_Space:
            if self.tap_controller.state.active:
                self._on_tap_press()
            else:
                self._toggle_play()
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.tap_controller.state.active:
            self._on_tap_rest_or_end()
            return True
        if key == Qt.Key.Key_Backspace and self.tap_controller.state.active:
            self._on_tap_step_back()
            return True
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and not self.tap_controller.state.active:
            if self._delete_selected_timeline_items():
                return True
            return False
        if key == Qt.Key.Key_K:
            self._pause_playback()
            return True
        if key == Qt.Key.Key_L:
            if shift:
                self._step_shuttle_speed(1)
            else:
                if abs(getattr(self, "_playback_rate", 1.0) - 1.0) >= 0.01 and not self._is_playing:
                    self.set_playback_speed(1.0)
                if not self._is_playing:
                    self._toggle_play()
            return True
        if key == Qt.Key.Key_J:
            if shift:
                self._nudge_playhead(-2000)
            else:
                self._on_tap_press()
            return True
        if key == Qt.Key.Key_Left:
            self._nudge_playhead(-200 if shift else -40)
            return True
        if key == Qt.Key.Key_Right:
            self._nudge_playhead(200 if shift else 40)
            return True
        if key == Qt.Key.Key_Home:
            self._seek_ms(0)
            return True
        if key == Qt.Key.Key_End:
            dur_ms = int((self.project or {}).get("duration_ms", 0) or 0)
            line_max = max((int(l.get("end_ms", 0) or 0) for l in (self.project or {}).get("lines", [])), default=0)
            self._seek_ms(max(dur_ms, line_max))
            return True
        if key == Qt.Key.Key_Up:
            self.timeline_widget.select_adjacent_line(-1)
            return True
        if key == Qt.Key.Key_Down:
            self.timeline_widget.select_adjacent_line(1)
            return True
        if key == Qt.Key.Key_Backtab or (key == Qt.Key.Key_Tab and shift):
            self._jump_next_review(True)
            return True
        if key == Qt.Key.Key_Tab:
            self._jump_next_review(False)
            return True
        if key == Qt.Key.Key_I:
            self._mark_loop_bound(True)
            return True
        if key == Qt.Key.Key_O:
            self._mark_loop_bound(False)
            return True
        if key == Qt.Key.Key_N and hasattr(self, "chk_snap_beat"):
            self.chk_snap_beat.toggle()
            return True
        if key in (Qt.Key.Key_Equal, Qt.Key.Key_Plus):
            self.timeline_widget.set_zoom(self.timeline_widget.px_per_sec * 1.25)
            return True
        if key == Qt.Key.Key_Minus:
            self.timeline_widget.set_zoom(self.timeline_widget.px_per_sec * 0.8)
            return True
        if key == Qt.Key.Key_Backslash or (key == Qt.Key.Key_Z and shift):
            self.timeline_widget.zoom_to_fit()
            return True
        if key == Qt.Key.Key_S:
            self.timeline_widget.split_selected_token()
            return True
        if key == Qt.Key.Key_M:
            self.timeline_widget.merge_selected_token_with_next()
            return True
        if key == Qt.Key.Key_C and self._nle_timeline_has_focus():
            self._set_timeline_edit_mode("razor")
            return True
        if key == Qt.Key.Key_V:
            if shift:
                self.timeline_widget.verify_selected_token()
            elif self._nle_timeline_has_focus():
                self._set_timeline_edit_mode("select")
            else:
                self.timeline_widget.verify_selected_token()
            return True
        if key == Qt.Key.Key_T:
            self.btn_tap_mode.toggle()
            return True
        if key == Qt.Key.Key_Comma:
            self.timeline_widget.select_adjacent_token(-1)
            return True
        if key == Qt.Key.Key_Period:
            self.timeline_widget.select_adjacent_token(1)
            return True
        if key == Qt.Key.Key_Semicolon:
            self.timeline_widget.nudge_selected_line(-50)
            return True
        if key == Qt.Key.Key_Apostrophe:
            self.timeline_widget.nudge_selected_line(50)
            return True
        if key == Qt.Key.Key_BraceLeft or (key == Qt.Key.Key_BracketLeft and shift):
            self._nudge_selected(-40, "end")
            return True
        if key == Qt.Key.Key_BraceRight or (key == Qt.Key.Key_BracketRight and shift):
            self._nudge_selected(40, "end")
            return True
        if key == Qt.Key.Key_BracketLeft:
            self._nudge_selected(-40, "both")
            return True
        if key == Qt.Key.Key_BracketRight:
            self._nudge_selected(40, "both")
            return True
        return False

    # --- Project Lifecycle & Progress Helpers ---

    def _new_project(self) -> None:
        self._preference_undo_depth = 0
        self._init_default_project()
        self.project_db_path = None
        self._audio_path = ""
        self._bg_media_path = ""
        self._bg_loaded_path = None
        self._imported_video_info = None
        self._video_sink_owner = None
        self._primary_initial_frame_primed = False
        self._bg_initial_frame_primed = False
        self._inst_override_path = ""
        self._imported_line_anchors = []
        self._playhead_ms = 0
        for player in (self._media_player, self._bg_video_player):
            self._safe_stop_player(player, detach_sink=True, clear_source=True)
        self.preview_widget.clear_live_video_frame()
        self.preview_widget.renderer.clear_cache()
        self.ed_title.clear()
        self.ed_artist.clear()
        self.lbl_audio_path.clear()
        self.ed_bg_media.clear()
        self.ed_inst_audio.clear()
        self.txt_lyrics.clear()
        self.timeline_widget.set_playhead_ms(0)
        self.timeline_widget.waveform_buckets = []
        self.timeline_widget.vocal_waveform_buckets = []
        self.timeline_widget.mix_waveform_buckets = []
        self.timeline_widget.audio_tracks = []
        self.timeline_widget.selected_audio_track_id = None
        self.timeline_widget.mel_image = None
        self.timeline_widget.audio_duration_ms = 0
        self.timeline_widget.scroll_ms = 0
        self.timeline_widget.set_zoom(30.0)
        if getattr(self, "_audio_mixer", None) is not None:
            self._audio_mixer.clear_tracks()
            self._use_multitrack_mixer = False
        if self._tap_countdown_active:
            self._cancel_tap_countdown(notify=False)
        self._reset_media_track_enables()
        self._sync_style_controls_from_project()
        self._refresh_views()

    def _on_project_meta_edited(self) -> None:
        if self.project is None:
            return
        self.project["title"] = self.ed_title.text().strip()
        self.project["artist"] = self.ed_artist.text().strip()
        self._persist_project("edit_metadata")
        self._refresh_views()

    def _update_project_badge(self) -> None:
        L = self.ui_lang
        raw_title = (self.project or {}).get("title") or ""
        name = raw_title.strip()
        if not name or name == "Untitled Song":
            name = tr(L, "proj_untitled")
        status = tr(L, "proj_status_dirty") if self._is_dirty else tr(L, "proj_status_saved")
        disp_name = (name[:32] + "…") if len(name) > 34 else name
        self.setWindowTitle(f"{APP_NAME} — {disp_name} · {status}")

    def _set_ai_buttons_enabled(self, enabled: bool) -> None:
        self._mw_ai_enabled = enabled
        for attr in (
            "btn_ai_align",
            "btn_ai_asr",
            "btn_ai_studio_align_full",
            "btn_ai_studio_align_line",
            "btn_ai_studio_transcribe",
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setEnabled(enabled)
        self._mw_update_state()

    @Slot(str)
    def _append_console_log(self, msg: str) -> None:
        text = str(msg or "").rstrip()
        if not text:
            return
        stamp = time.strftime("%H:%M:%S")
        line = text if text.startswith("[") and len(text) > 10 and text[3] == ":" and text[6] == ":" else f"[{stamp}] {text}"
        self._console_logs.append(line)
        try:
            self._console_log_emitted.emit(line)
        except Exception:
            pass

    def _on_console_log_received(self, line: str) -> None:
        dlg = getattr(self, "_console_log_dialog", None)
        if dlg is not None and dlg.isVisible():
            dlg.append_line(line)

    def _clear_console_logs(self) -> None:
        self._console_logs.clear()

    def _open_console_log_dialog(self) -> None:
        if self._console_log_dialog is None:
            self._console_log_dialog = ConsoleLogDialog(
                ui_lang=self.ui_lang,
                initial_lines=list(self._console_logs),
                on_clear=self._clear_console_logs,
                parent=self,
            )
        else:
            self._console_log_dialog.retranslate(self.ui_lang)
            self._console_log_dialog.set_logs(list(self._console_logs))
        self._console_log_dialog.show()
        self._console_log_dialog.raise_()
        self._console_log_dialog.activateWindow()

    @staticmethod
    def _format_duration_clock(seconds: float) -> str:
        sec = max(0, int(round(seconds)))
        mins, rem = divmod(sec, 60)
        hrs, mins = divmod(mins, 60)
        if hrs > 0:
            return f"{hrs:02d}:{mins:02d}:{rem:02d}"
        return f"{mins:02d}:{rem:02d}"

    def _refresh_ai_elapsed_label(self) -> None:
        if not hasattr(self, "lbl_studio_ai_elapsed") or self._ai_task_start_ts <= 0:
            return
        now = time.monotonic()
        elapsed = max(0.0, now - self._ai_task_start_ts)
        elapsed_str = self._format_duration_clock(elapsed)
        L = self.ui_lang
        self.lbl_studio_ai_elapsed.setText(tr(L, "ai_elapsed_fmt", elapsed=elapsed_str))
        dlg = getattr(self, "_modal_progress_dialog", None)
        rem = dlg._estimate_remaining_seconds(now) if (dlg is not None and dlg.isVisible()) else None
        if rem is not None and rem >= 1.0 and int(self._ai_task_pct) < 100:
            self.lbl_studio_ai_eta.setText(tr(L, "ai_eta_fmt", eta=self._format_duration_clock(rem)))
        else:
            self.lbl_studio_ai_eta.setText("")

    def _ensure_modal_progress_dialog(self) -> StudioProgressDialog:
        if self._modal_progress_dialog is None:
            self._modal_progress_dialog = StudioProgressDialog(self, ui_lang=self.ui_lang)
        return self._modal_progress_dialog

    def _format_modal_task_title(self, key: str, target_name: str = "") -> str:
        base = tr(self.ui_lang, key)
        if target_name:
            return f"{base} · {target_name}"
        raw_title = str((self.project or {}).get("title") or "").strip()
        if raw_title and raw_title != "Untitled Song":
            return f"{base} · {raw_title}"
        return base

    def _show_modal_progress(
        self,
        title: str,
        *,
        initial_pct: int = 0,
        on_cancel=None,
        prevent_sleep: bool = False,
    ) -> StudioProgressDialog:
        if getattr(self, "_is_playing", False):
            self._pause_playback()
        if prevent_sleep:
            set_prevent_system_sleep(True)
        dlg = self._ensure_modal_progress_dialog()
        dlg.start_task(
            title,
            initial_pct=initial_pct,
            on_cancel=on_cancel,
            ui_lang=self.ui_lang,
        )
        return dlg

    def _update_modal_progress(self, pct: int, *, fraction: Optional[float] = None) -> None:
        dlg = getattr(self, "_modal_progress_dialog", None)
        if dlg is not None and dlg.isVisible():
            dlg.update_progress(pct, fraction=fraction)

    def _close_modal_progress(self) -> None:
        set_prevent_system_sleep(False)
        dlg = getattr(self, "_modal_progress_dialog", None)
        if dlg is not None:
            dlg.finish_and_close()

    def _begin_project_open_modal(self, project_name: str) -> None:
        self._project_open_modal_active = True
        self._project_open_workers = {}
        self._project_open_total_workers = 0
        self._project_open_done_workers = 0
        self._show_modal_progress(
            self._format_modal_task_title("prog_title_open_project", target_name=project_name),
            initial_pct=15,
            on_cancel=self._cancel_project_open_loading,
        )

    def _register_project_open_worker(self, worker: _MediaImportWorker) -> None:
        if not getattr(self, "_project_open_modal_active", False):
            return
        self._project_open_workers[worker] = 0
        self._project_open_total_workers += 1
        worker.progress_changed.connect(
            lambda pct, _w=worker: self._on_project_open_worker_progress(_w, pct)
        )
        worker.finished.connect(
            lambda _w=worker: self._on_project_open_worker_finished(_w)
        )

    def _refresh_project_open_modal_progress(self) -> None:
        if not getattr(self, "_project_open_modal_active", False):
            return
        total = max(1, int(getattr(self, "_project_open_total_workers", 1)))
        done = int(getattr(self, "_project_open_done_workers", 0))
        active_sum = sum(self._project_open_workers.values())
        frac = min(1.0, max(0.0, (done * 100.0 + active_sum) / (total * 100.0)))
        overall_pct = 15 + int(round(frac * 85.0))
        self._update_modal_progress(overall_pct, fraction=max(0.15, 0.15 + 0.85 * frac))

    def _on_project_open_worker_progress(self, worker: object, pct: int) -> None:
        if worker not in self._project_open_workers:
            return
        self._project_open_workers[worker] = max(0, min(100, int(pct)))
        self._refresh_project_open_modal_progress()

    def _on_project_open_worker_finished(self, worker: object) -> None:
        if worker in self._project_open_workers:
            self._project_open_workers.pop(worker, None)
            self._project_open_done_workers += 1
        self._refresh_project_open_modal_progress()
        if getattr(self, "_project_open_modal_active", False) and not self._project_open_workers:
            self._project_open_modal_active = False
            self._close_modal_progress()

    def _cancel_project_open_loading(self) -> None:
        workers = list(getattr(self, "_project_open_workers", {}).keys())
        if not workers:
            self._project_open_modal_active = False
            self._close_modal_progress()
            return
        dlg = getattr(self, "_modal_progress_dialog", None)
        if dlg is not None and dlg.isVisible():
            dlg.mark_cancelling()
        for w in workers:
            try:
                w.requestInterruption()
            except Exception:
                pass

    def _begin_busy_task(
        self,
        msg: str,
        value: int = 20,
        *,
        modal_title: Optional[str] = None,
    ) -> None:
        self._ai_cancel_requested = False
        self._ai_task_start_ts = time.monotonic()
        self._ai_task_pct = max(0, min(100, int(value)))
        self.lbl_ai_progress.setText(msg)
        self.ai_progress_bar.setRange(0, 100)
        self.ai_progress_bar.setValue(self._ai_task_pct)
        self.ai_progress_widget.setVisible(True)
        if hasattr(self, "_ai_studio_ops_row_w"):
            self._ai_studio_ops_row_w.setVisible(False)
        if hasattr(self, "btn_ai_studio_transcribe"):
            self.btn_ai_studio_transcribe.setVisible(False)
        if hasattr(self, "studio_ai_progress_widget"):
            self.lbl_studio_ai_progress.setText(msg)
            self.lbl_studio_ai_pct.setText(f"{self._ai_task_pct}%")
            self.studio_ai_progress_bar.setRange(0, 100)
            self.studio_ai_progress_bar.setValue(self._ai_task_pct)
            self.btn_studio_ai_cancel.setEnabled(True)
            self._refresh_ai_elapsed_label()
            self.studio_ai_progress_widget.setVisible(True)
        self._ai_elapsed_timer.start()
        self._set_ai_buttons_enabled(False)
        self._show_modal_progress(
            modal_title or msg,
            initial_pct=self._ai_task_pct,
            on_cancel=self._cancel_ai_task,
        )
        self._append_console_log(f"[Task Start] {msg}")

    def _update_busy_task(self, msg: str, value: int) -> None:
        clamped = max(0, min(100, int(value)))
        self._ai_task_pct = max(self._ai_task_pct, clamped)
        self.lbl_ai_progress.setText(msg)
        self.ai_progress_bar.setValue(self._ai_task_pct)
        if hasattr(self, "studio_ai_progress_widget"):
            self.lbl_studio_ai_progress.setText(msg)
            self.lbl_studio_ai_pct.setText(f"{self._ai_task_pct}%")
            self.studio_ai_progress_bar.setValue(self._ai_task_pct)
            self._refresh_ai_elapsed_label()
        self._update_modal_progress(self._ai_task_pct)

    def _end_busy_task(self) -> None:
        self._ai_elapsed_timer.stop()
        self._ai_task_start_ts = 0.0
        if not self._active_media_workers:
            self.ai_progress_widget.setVisible(False)
        if hasattr(self, "studio_ai_progress_widget"):
            self.studio_ai_progress_widget.setVisible(False)
        self._sync_ai_action_bar_visibility()
        self._close_modal_progress()
        self._set_ai_buttons_enabled(True)

    def _cancel_ai_task(self) -> None:
        self._ai_cancel_requested = True
        cancel_msg = tr(self.ui_lang, "msg_cancelling")
        self.lbl_ai_progress.setText(cancel_msg)
        if hasattr(self, "studio_ai_progress_widget"):
            self.lbl_studio_ai_progress.setText(cancel_msg)
            self.btn_studio_ai_cancel.setEnabled(False)
        dlg = getattr(self, "_modal_progress_dialog", None)
        if dlg is not None and dlg.isVisible():
            dlg.mark_cancelling()
        self._append_console_log("[Task] Cancellation requested by user")
        worker = getattr(self, "_active_ai_worker", None)
        if worker is not None:
            worker.requestInterruption()
        # Do not quit a nested event loop early: it must retain the thread until finished.

    def _format_ai_stage_label(self, stage: str) -> str:
        L = self.ui_lang
        stage_map = {
            "preparing_audio": tr(L, "ai_stage_preparing_audio"),
            "vocal_separation": tr(L, "ai_stage_vocal_separation"),
            "forced_alignment": tr(L, "ai_stage_forced_alignment"),
            "tail_extension": tr(L, "ai_stage_tail_extension"),
            "asr_transcribe": tr(L, "ai_stage_asr_transcribe"),
            "done": tr(L, "msg_ai_updating_tl"),
        }
        return stage_map.get(stage, stage)

    def _launch_ai_worker(
        self,
        kwargs: dict,
        *,
        on_success,
        on_error,
        wait: bool = True,
        pipeline=None,
    ) -> Optional[dict]:
        """Runs the production pipeline (or a stem-only adapter) in the same cancellable worker."""
        worker = _AIProcessWorker(pipeline or self.ai_pipeline, kwargs, parent=self)
        self._register_background_worker(worker)
        self._active_ai_worker = worker
        worker.progress_changed.connect(
            lambda pct, stg: self._update_busy_task(self._format_ai_stage_label(stg), pct)
        )
        worker.log_emitted.connect(self._append_console_log)

        if wait:
            loop = QEventLoop(self)
            self._active_ai_loop = loop
            worker.finished.connect(loop.quit)
            worker.start()
            if worker.isRunning():
                loop.exec()
            if worker.isRunning():
                worker.wait(5000)
            self._active_ai_loop = None
            self._active_ai_worker = None
            try:
                if self._ai_cancel_requested or worker.was_cancelled:
                    self._append_console_log("[Task] Cancelled")
                    return None
                if worker.error is not None:
                    self._append_console_log(f"[Task Error] {worker.error}")
                    on_error(worker.error)
                    return None
                on_success(worker.result_project)
                return worker.result_project
            finally:
                try:
                    worker.deleteLater()
                except RuntimeError:
                    pass
                self._end_busy_task()

        def _handle_ok(res_proj) -> None:
            if getattr(self, "_active_ai_worker", None) is worker:
                self._active_ai_worker = None
            if self._is_closed or self._ai_cancel_requested or res_proj is None:
                self._end_busy_task()
                return
            try:
                on_success(res_proj)
            except Exception as exc:
                self._append_console_log(f"[Task Error] {exc}")
                on_error(exc)
            finally:
                self._end_busy_task()

        def _handle_err(err_msg: str) -> None:
            if getattr(self, "_active_ai_worker", None) is worker:
                self._active_ai_worker = None
            self._append_console_log(f"[Task Error] {err_msg}")
            if not self._is_closed and not self._ai_cancel_requested:
                on_error(RuntimeError(err_msg))
            self._end_busy_task()

        def _handle_cancel() -> None:
            if getattr(self, "_active_ai_worker", None) is worker:
                self._active_ai_worker = None
            self._append_console_log("[Task] Cancelled")
            self._end_busy_task()

        worker.finished_ok.connect(_handle_ok)
        worker.failed_err.connect(_handle_err)
        worker.cancelled.connect(_handle_cancel)
        worker.start()
        return None

    def _run_pipeline_async(self, kwargs: dict) -> Optional[dict]:
        """
        Executes `self.ai_pipeline.process_song(**kwargs)` inside a background QThread while
        pumping Qt events via QEventLoop so programmatic callers get the result synchronously.
        """
        loop = QEventLoop(self)
        worker = _AIProcessWorker(self.ai_pipeline, kwargs, parent=self)
        self._register_background_worker(worker)
        self._active_ai_worker = worker
        self._active_ai_loop = loop
        worker.progress_changed.connect(
            lambda pct, stg: self._update_busy_task(self._format_ai_stage_label(stg), pct)
        )
        worker.log_emitted.connect(self._append_console_log)
        worker.finished.connect(loop.quit)
        worker.start()
        if worker.isRunning():
            loop.exec()
        if worker.isRunning():
            worker.wait(5000)
        self._active_ai_loop = None
        self._active_ai_worker = None
        try:
            worker.deleteLater()
        except RuntimeError:
            pass
        if self._ai_cancel_requested or worker.was_cancelled:
            return None
        if worker.error is not None:
            raise worker.error
        return worker.result_project

    def _sync_preview_onboarding(self) -> None:
        has_media = bool(self._resolve_active_media_path())
        has_raw_lyrics = bool(self.txt_lyrics.toPlainText().strip())
        self.preview_widget.set_onboarding_state(has_media, has_raw_lyrics, media_key=self._resolve_active_media_path())
        self._pm_sync_timing_visibility()
        self._update_workflow_guide()

    def _update_workflow_guide(self) -> None:
        if not hasattr(self, "lbl_workflow_guide"):
            return
        L = self.ui_lang
        has_media = bool(self._resolve_active_media_path())
        lines = (self.project or {}).get("lines", [])
        has_raw = bool(self.txt_lyrics.toPlainText().strip())
        if lines:
            toks = [t for ln in lines for t in ln.get("tokens", [])]
            flagged = sum(1 for t in toks if t.get("status") in ("needs_review", "low_confidence"))
            if flagged > 0:
                self.lbl_workflow_guide.setText(tr(L, "guide_needs_review", count=flagged))
            else:
                self.lbl_workflow_guide.setText(tr(L, "guide_synced_ok"))
        elif not has_media:
            self.lbl_workflow_guide.setText(tr(L, "guide_no_media"))
        elif not has_raw:
            self.lbl_workflow_guide.setText(tr(L, "guide_no_lyrics"))
        else:
            self.lbl_workflow_guide.setText(tr(L, "guide_ready_align"))

    def _sync_timeline_scrollbar(self, _value: Optional[int] = None) -> None:
        if not hasattr(self, "tl_hscroll"):
            return
        dur_ms = max(5000, int(self.timeline_widget.audio_duration_ms or 5000))
        track_w = max(160, self.timeline_widget.width() - self.timeline_widget.HEADER_W)
        view_span_ms = int((track_w / max(0.25, self.timeline_widget.px_per_sec)) * 1000.0)
        max_scroll = max(0, dur_ms - int(view_span_ms * 0.65))
        self.tl_hscroll.blockSignals(True)
        self.tl_hscroll.setRange(0, max_scroll)
        self.tl_hscroll.setPageStep(max(500, view_span_ms))
        self.tl_hscroll.setSingleStep(400)
        self.tl_hscroll.setValue(min(max_scroll, max(0, self.timeline_widget.scroll_ms)))
        self.tl_hscroll.blockSignals(False)

    def _on_zoom_slider_changed(self, slider_val: int) -> None:
        target = float(slider_val)
        if slider_val <= 1:
            min_z = self.timeline_widget.min_zoom_px_per_sec()
            if min_z < 1.0:
                target = min_z
        self.timeline_widget.set_zoom(target)

    def _on_timeline_zoom_changed(self, px_per_sec: float) -> None:
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(max(1, min(420, int(round(px_per_sec)))))
        self.zoom_slider.blockSignals(False)
        self._sync_timeline_scrollbar()

    def _on_timeline_marker_clicked(self) -> None:
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.timeline_widget.jump_to_next_marker(reverse=False)
            return
        removed = self.timeline_widget.remove_nearest_marker(self._playhead_ms, tol_ms=300)
        if removed is None:
            self.timeline_widget.add_marker(self._playhead_ms)

    # --- Media & Lyrics Import ---

    def _last_open_dir(self) -> str:
        cur = str(getattr(self, "_last_dialog_dir", "") or "").strip()
        if cur and Path(cur).is_dir():
            return cur
        loaded = load_saved_last_open_dir()
        if loaded:
            self._last_dialog_dir = loaded
            return loaded
        return ""

    def _remember_open_dir(self, selected_path: Optional[str | Path]) -> None:
        if not selected_path:
            return
        try:
            p = Path(selected_path)
            target_dir = p if p.is_dir() else p.parent
            if str(target_dir):
                self._last_dialog_dir = str(target_dir)
                save_last_open_dir(target_dir)
        except Exception:
            pass

    def _default_dialog_path(self, filename: str = "") -> str:
        base_dir = self._last_open_dir()
        if filename:
            return str(Path(base_dir) / filename) if base_dir else filename
        return base_dir

    def _last_export_dir(self) -> str:
        cur = str(getattr(self, "_last_export_dialog_dir", "") or "").strip()
        if cur and Path(cur).exists():
            return cur
        loaded = load_saved_last_export_dir()
        if loaded:
            self._last_export_dialog_dir = loaded
            return loaded
        return self._last_open_dir()

    def _remember_export_dir(self, selected_path: Optional[str | Path]) -> None:
        if not selected_path:
            return
        try:
            p = Path(selected_path)
            target_dir = p if p.is_dir() else p.parent
            if str(target_dir):
                self._last_export_dialog_dir = str(target_dir)
                save_last_export_dir(target_dir)
        except Exception:
            pass

    def _default_export_path(self, filename: str = "") -> str:
        base_dir = self._last_export_dir()
        if filename:
            return str(Path(base_dir) / filename) if base_dir else filename
        return base_dir

    def _slice_audio_wav_range(self, src_path: str, start_ms: int, end_ms: int, tag: str = "range") -> str:
        """Extracts `[start_ms, end_ms]` from audio/video media to a temporary WAV file for range AI sync."""
        slice_dir = Path(tempfile.gettempdir()) / "lyricpulse_io_slices"
        slice_dir.mkdir(parents=True, exist_ok=True)
        out_wav = slice_dir / f"{tag}_{int(start_ms)}_{int(end_ms)}_{int(time.time() * 1000)}.wav"
        start_s = max(0.0, int(start_ms) / 1000.0)
        dur_s = max(0.1, (int(end_ms) - int(start_ms)) / 1000.0)
        try:
            info = sf.info(str(src_path))
            sr = int(info.samplerate)
            start_frame = min(int(info.frames), max(0, int(round(start_s * sr))))
            frames_count = max(1, min(int(info.frames) - start_frame, int(round(dur_s * sr))))
            data, _ = sf.read(str(src_path), start=start_frame, frames=frames_count, dtype="float32", always_2d=True)
            sf.write(str(out_wav), data, sr, subtype="PCM_16")
            if out_wav.is_file() and out_wav.stat().st_size > 44:
                return str(out_wav)
        except Exception:
            pass
        ffmpeg_bin = getattr(self.ai_pipeline.hw, "ffmpeg_path", None) or "ffmpeg"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{start_s:.3f}",
            "-t",
            f"{dur_s:.3f}",
            "-i",
            str(src_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(out_wav),
        ]
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **subprocess_no_window_kwargs(),
        )
        return str(out_wav)

    @staticmethod
    def _line_overlaps_range(line: dict, in_ms: int, out_ms: int) -> bool:
        s = int(line.get("start_ms", 0) or 0)
        e = int(line.get("end_ms", s) or s)
        mid = 0.5 * (s + e)
        if in_ms <= mid <= out_ms:
            return True
        ov = min(e, out_ms) - max(s, in_ms)
        return ov > max(50, (e - s) * 0.5)

    @staticmethod
    def _shift_project_lines(lines: list, offset_ms: int, existing_ids: Optional[set[str]] = None) -> List[dict]:
        used_ids = set(existing_ids or ())
        out: List[dict] = []
        for idx, raw_ln in enumerate(lines):
            ln = copy.deepcopy(raw_ln)
            orig_lid = str(ln.get("line_id") or f"line_{idx}")
            lid = orig_lid
            if lid in used_ids:
                lid = f"io_{int(offset_ms)}_{idx}_{orig_lid}"
                counter = 1
                while lid in used_ids:
                    lid = f"io_{int(offset_ms)}_{idx}_{counter}_{orig_lid}"
                    counter += 1
            used_ids.add(lid)
            ln["line_id"] = lid
            ln["start_ms"] = max(0, int(ln.get("start_ms", 0)) + int(offset_ms))
            ln["end_ms"] = max(ln["start_ms"] + 20, int(ln.get("end_ms", 0)) + int(offset_ms))
            tok_ids_seen: set[str] = set()
            for t_idx, tok in enumerate(ln.get("tokens", [])):
                tok["start_ms"] = max(0, int(tok.get("start_ms", 0)) + int(offset_ms))
                tok["end_ms"] = max(tok["start_ms"] + 20, int(tok.get("end_ms", 0)) + int(offset_ms))
                tid = str(tok.get("token_id") or f"{lid}_t{t_idx}")
                if tid in tok_ids_seen:
                    tid = f"{lid}_t{t_idx}"
                tok_ids_seen.add(tid)
                tok["token_id"] = tid
            out.append(ln)
        return out

    def _merge_range_lines_into_project(
        self,
        prev_proj: Optional[dict],
        range_proj: dict,
        in_ms: int,
        out_ms: int,
        source_audio_path: str,
    ) -> dict:
        if prev_proj is None:
            merged = copy.deepcopy(range_proj)
            merged["audio_path"] = source_audio_path
            merged["source_media_path"] = source_audio_path
            merged["lines"] = self._shift_project_lines(range_proj.get("lines", []), in_ms)
            merged["duration_ms"] = max(
                int(merged.get("duration_ms", 0) or 0),
                max((int(l.get("end_ms", 0)) for l in merged["lines"]), default=0),
            )
            return merged

        merged = copy.deepcopy(prev_proj)
        kept = [
            copy.deepcopy(ln)
            for ln in prev_proj.get("lines", [])
            if not self._line_overlaps_range(ln, in_ms, out_ms)
        ]
        used_ids = {str(ln.get("line_id", "")) for ln in kept}
        shifted = self._shift_project_lines(range_proj.get("lines", []), in_ms, existing_ids=used_ids)
        combined = kept + shifted
        combined.sort(key=lambda l: (int(l.get("start_ms", 0)), int(l.get("end_ms", 0))))
        merged["lines"] = combined
        # Preserve full-song media references & overrides outside this In/Out slice
        merged["audio_path"] = prev_proj.get("audio_path") or source_audio_path
        merged["source_media_path"] = prev_proj.get("source_media_path") or source_audio_path
        if prev_proj.get("vocal_stem_path"):
            merged["vocal_stem_path"] = prev_proj["vocal_stem_path"]
        if prev_proj.get("instrumental_audio_path"):
            merged["instrumental_audio_path"] = prev_proj["instrumental_audio_path"]
        if prev_proj.get("background_media_path"):
            merged["background_media_path"] = prev_proj["background_media_path"]
        if prev_proj.get("audio_tracks"):
            merged["audio_tracks"] = copy.deepcopy(prev_proj["audio_tracks"])
        merged["duration_ms"] = max(
            int(prev_proj.get("duration_ms", 0) or 0),
            max((int(l.get("end_ms", 0)) for l in combined), default=0),
        )
        return merged

    def _export_media_name_prefix(self) -> str:
        """Returns sanitized `<media_stem>_` prefix for exported files, or '' if unavailable."""
        proj = self.project or {}
        candidates = [
            proj.get("source_media_path"),
            self._audio_path,
            self.lbl_audio_path.text().strip() if hasattr(self, "lbl_audio_path") else "",
            proj.get("background_media_path"),
            self.ed_bg_media.text().strip() if hasattr(self, "ed_bg_media") else "",
            proj.get("audio_path"),
        ]
        stem = ""
        for cand in candidates:
            s = str(cand or "").strip()
            if s:
                stem = Path(s).stem
                if stem:
                    break
        if not stem:
            title = str(proj.get("title") or (self.ed_title.text() if hasattr(self, "ed_title") else "") or "").strip()
            if title and title not in ("Untitled Song", "未命名歌曲"):
                stem = title
        cleaned = sanitize_filename(stem, fallback="") if stem else ""
        return f"{cleaned}_" if cleaned else ""

    def _browse_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr(self.ui_lang, "dlg_imp_media"), self._default_dialog_path(), MEDIA_SOURCE_DIALOG_FILTER
        )
        if path:
            self._remember_open_dir(path)
            self.import_media_file(path, background=True)

    def _browse_video_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr(self.ui_lang, "dlg_imp_video"), self._default_dialog_path(), VIDEO_ONLY_DIALOG_FILTER
        )
        if path:
            self._remember_open_dir(path)
            self.import_media_file(path, background=True)

    def _resolve_active_media_path(self) -> str:
        candidates = [
            self.lbl_audio_path.text().strip() if hasattr(self, "lbl_audio_path") else "",
            (self.project or {}).get("audio_path") or "",
            self._audio_path,
            self.ed_bg_media.text().strip() if hasattr(self, "ed_bg_media") else "",
            (self.project or {}).get("background_media_path") or "",
            self._bg_media_path,
        ]
        for cand in candidates:
            if cand and Path(cand).exists():
                return cand
        for cand in candidates:
            if cand:
                return cand
        return ""

    def _update_media_status_banner(self) -> None:
        if not hasattr(self, "lbl_media_status"):
            return
        L = self.ui_lang
        active = self._resolve_active_media_path()
        bg = self.ed_bg_media.text().strip() if hasattr(self, "ed_bg_media") else ""
        if (active and is_video_file(active)) or (bg and is_video_file(bg)):
            self.lbl_media_status.setText(tr(L, "media_status_video"))
            self.lbl_media_status.setStyleSheet(
                f"color: {StudioColors.TEXT_PRIMARY}; background: {StudioColors.ELEVATED_BG}; "
                "border: none; border-radius: 3px; padding: 4px 8px; font-size: 11px;"
            )
        elif active:
            self.lbl_media_status.setText(tr(L, "media_status_audio"))
            self.lbl_media_status.setStyleSheet(
                f"color: {StudioColors.TEXT_PRIMARY}; background: {StudioColors.ELEVATED_BG}; "
                "border: none; border-radius: 3px; padding: 4px 8px; font-size: 11px;"
            )
        else:
            self.lbl_media_status.setText(tr(L, "media_status_empty"))
            self.lbl_media_status.setStyleSheet(
                f"color: {StudioColors.TEXT_SECONDARY}; background: {StudioColors.ELEVATED_BG}; "
                "border: none; border-radius: 3px; padding: 4px 8px; font-size: 11px;"
            )
        if hasattr(self, "lbl_vocal_stem_val"):
            v_stem = (self.project or {}).get("vocal_stem_path") or ""
            i_stem = (self.project or {}).get("instrumental_audio_path") or self.ed_inst_audio.text().strip()
            self.lbl_vocal_stem_val.setText(Path(str(v_stem)).name if v_stem else tr(L, "stem_none"))
            self.lbl_vocal_stem_val.setToolTip(str(v_stem) if v_stem else "")
            self.lbl_inst_stem_val.setText(Path(str(i_stem)).name if i_stem else tr(L, "stem_none"))
            self.lbl_inst_stem_val.setToolTip(str(i_stem) if i_stem else "")
        if hasattr(self, "lbl_audio_path"):
            ap = self.lbl_audio_path.text().strip()
            self.lbl_audio_path.setToolTip(ap)
            if isinstance(self.lbl_audio_path, MediaFilenameField):
                dur_ms = int((self.project or {}).get("duration_ms", 0) or 0)
                ext = Path(ap).suffix.lstrip(".").upper() if ap else ""
                badge_parts = [p for p in (ext, self._format_timecode(dur_ms)[:5] if dur_ms > 0 else "") if p]
                self.lbl_audio_path.set_meta_badge(" · ".join(badge_parts))
        self._mw_update_assets()

    def import_media_file(self, path: str, background: bool = False) -> None:
        if not path:
            return
        self._audio_path = path
        self.lbl_audio_path.setText(path)
        if self.project is not None:
            self.project["source_media_path"] = path
        if self.ed_title.text().strip() in ("", "Untitled Song", "未命名歌曲"):
            self.ed_title.setText(Path(path).stem)
            if self.project is not None:
                self.project["title"] = Path(path).stem
        is_vid = is_video_file(path)
        if is_vid:
            self._bg_media_path = path
            self.ed_bg_media.setText(path)
            if self.project is not None:
                self.project["background_media_path"] = path
            self.preview_widget.clear_live_video_frame()
        self._is_dirty = True
        self._update_media_status_banner()
        self._sync_project_to_db_quietly()
        self._refresh_views()
        self._load_audio_into_timeline_and_player(
            path,
            source="mix",
            set_as_player_source=True,
            probe_video=is_vid,
            background=background,
        )

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802
        if not event.mimeData().hasUrls():
            return
        handled = False
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            p = url.toLocalFile()
            ext = Path(p).suffix.lower()
            if ext == ".kproj":
                self.open_project_file(p, background=True)
                handled = True
            elif ext in (".txt", ".lrc", ".srt"):
                self.import_lyrics_file(p, show_dialog=False)
                handled = True
            elif is_image_file(p):
                self._bg_media_path = p
                self.ed_bg_media.setText(p)
                if self.project is not None:
                    self.project["background_media_path"] = p
                self.preview_widget.clear_live_video_frame()
                self._apply_playback_speed(self._playback_rate)
                self._update_media_status_banner()
                self._sync_project_to_db_quietly()
                self._refresh_views()
                handled = True
            elif is_video_file(p) or ext in (".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff"):
                has_master = bool((self.project or {}).get("audio_path") or self._audio_path)
                if has_master and not is_video_file(p):
                    self._add_audio_track_from_file(p, background=True)
                else:
                    self.import_media_file(p, background=True)
                handled = True
        if handled:
            event.acceptProposedAction()

    @staticmethod
    def _remove_custom_combo_items(combo: QComboBox) -> None:
        for idx in range(combo.count() - 1, -1, -1):
            if combo.itemData(idx, _EXPORT_CUSTOM_ROLE):
                combo.removeItem(idx)

    def _match_export_quality_to_video(self, video_info: Optional[dict], media_path: Optional[str] = None) -> None:
        """Auto-match project resolution/fps and export quality dropdowns to the imported video format."""
        info = dict(video_info or {})
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        fps_val = float(info.get("fps") or 0.0)
        if w > 0 and h > 0:
            self._imported_video_info = {
                "width": w,
                "height": h,
                "fps": fps_val,
                "path": str(media_path or ""),
            }
        if self.project is not None:
            style = self.project.setdefault("style_preset", {})
            if w > 0 and h > 0:
                style["video_width"] = w
                style["video_height"] = h
            if fps_val > 0.0:
                style["fps"] = normalize_frame_rate(fps_val)

        if w > 0 and h > 0 and hasattr(self, "export_res_combo"):
            combo = self.export_res_combo
            combo.blockSignals(True)
            try:
                self._remove_custom_combo_items(combo)
                matched_idx = -1
                for i in range(combo.count()):
                    data = combo.itemData(i)
                    if isinstance(data, (tuple, list)) and len(data) == 2 and int(data[0]) == w and int(data[1]) == h:
                        matched_idx = i
                        break
                if matched_idx < 0:
                    combo.addItem(f"{w} × {h} ({tr(self.ui_lang, 'res_source')})", (w, h))
                    matched_idx = combo.count() - 1
                    combo.setItemData(matched_idx, True, _EXPORT_CUSTOM_ROLE)
                combo.setCurrentIndex(matched_idx)
            finally:
                combo.blockSignals(False)

        if fps_val > 0.0 and hasattr(self, "export_fps_combo"):
            target_fps = normalize_frame_rate(fps_val)
            fps_combo = self.export_fps_combo
            fps_combo.blockSignals(True)
            try:
                self._remove_custom_combo_items(fps_combo)
                matched_fps_idx = fps_combo.findData(target_fps)
                if matched_fps_idx < 0:
                    fps_combo.addItem(f"{target_fps} fps", target_fps)
                    matched_fps_idx = fps_combo.count() - 1
                    fps_combo.setItemData(matched_fps_idx, True, _EXPORT_CUSTOM_ROLE)
                fps_combo.setCurrentIndex(matched_fps_idx)
            finally:
                fps_combo.blockSignals(False)

        src_path = str(media_path or "").strip()
        if src_path and hasattr(self, "comp_container"):
            ext = Path(src_path).suffix.lower().lstrip(".")
            if ext == "m4v":
                ext = "mp4"
            if ext in ("mp4", "mkv", "mov", "webm"):
                c_idx = self.comp_container.findData(ext)
                if c_idx >= 0:
                    self.comp_container.blockSignals(True)
                    try:
                        self.comp_container.setCurrentIndex(c_idx)
                    finally:
                        self.comp_container.blockSignals(False)

        if self.isVisible() and not self._user_resized_upper_splitter:
            self._apply_responsive_upper_splitter(force=True)
        if hasattr(self, "lbl_export_summary"):
            self._update_export_summary()

    def _apply_loaded_audio_payload(self, payload: dict) -> None:
        if self._is_closed:
            return
        if payload.get("source") == "mix" and payload.get("seq", 0) != self._media_import_seq:
            return
        video_info = payload.get("video_info") or {}
        if self.project is not None and (
            video_info or is_video_file(payload.get("video_media_path") or payload.get("original_path"))
        ):
            self._match_export_quality_to_video(
                video_info,
                media_path=payload.get("video_media_path") or payload.get("original_path") or self._bg_media_path,
            )

        wav_path = payload["wav_path"]
        sr_int = int(payload["sample_rate"])
        dur_ms = int(payload["duration_ms"])
        source = payload["source"]

        self.timeline_widget.set_precomputed_audio_visuals(
            dur_ms,
            source=source,
            buckets=payload.get("buckets"),
            mel_rgba_bytes=payload.get("mel_bytes"),
            mel_dims=payload.get("mel_dims"),
        )
        if source == "mix" and self.project is not None:
            self.project["audio_path"] = wav_path
            self.project["sample_rate"] = sr_int
            self.project["duration_ms"] = dur_ms
            self._upsert_master_audio_track(
                file_path=payload["original_path"],
                wav_path=wav_path,
                duration_ms=dur_ms,
                buckets=payload.get("buckets"),
                mel_bytes=payload.get("mel_bytes"),
                mel_dims=payload.get("mel_dims"),
            )

        bpm = payload.get("bpm")
        beats_ms = payload.get("beats_ms") or []
        if bpm is not None:
            if self.project is not None:
                self.project["bpm"] = float(bpm)
            self.timeline_widget.set_beat_grid(
                float(bpm),
                list(beats_ms),
                show_grid=self.chk_beat_grid.isChecked(),
                snap_to_grid=self.chk_snap_beat.isChecked(),
            )

        if payload.get("set_as_player_source"):
            self._playback_source_path = wav_path
            self._active_playback_path = None
            self._apply_playback_speed(self._playback_rate)

        if payload.get("preserve_clean"):
            self._is_dirty = False
            self._update_project_badge()

        self.ai_progress_bar.setRange(0, 100)
        self.ai_progress_bar.setValue(0)
        if getattr(self, "_active_ai_worker", None) is None:
            self.ai_progress_widget.setVisible(False)
        msg = tr(self.ui_lang, "msg_media_ready", name=Path(payload["original_path"]).name)
        self.lbl_ai_progress.setText(msg)
        self.statusBar().showMessage(msg, 4000)
        self._update_media_status_banner()
        self._sync_project_to_db_quietly()
        self._refresh_views()
        if source == "mix" and dur_ms > 0:
            self.timeline_widget.zoom_to_fit()
            if self.timeline_widget.width() <= self.timeline_widget.HEADER_W + 40:
                QTimer.singleShot(0, lambda: (not self._is_closed) and self.timeline_widget.zoom_to_fit())
        self._sync_timeline_scrollbar()

    def _on_media_import_failed(self, seq: int, err_text: str) -> None:
        if self._is_closed or seq != self._media_import_seq:
            return
        self.ai_progress_bar.setRange(0, 100)
        self.ai_progress_bar.setValue(0)
        if getattr(self, "_active_ai_worker", None) is None:
            self.ai_progress_widget.setVisible(False)
        msg = tr(self.ui_lang, "msg_media_failed", err=err_text)
        self._append_console_log(f"[Media Error] {msg}")
        self.lbl_ai_progress.setText(msg)
        self.statusBar().showMessage(msg, 5000)
        QMessageBox.warning(self, tr(self.ui_lang, "dlg_media_load_fail"), err_text)

    def _load_audio_into_timeline_and_player(
        self,
        path: str,
        source: str = "mix",
        set_as_player_source: bool = True,
        probe_video: bool = False,
        probe_video_path: Optional[str] = None,
        background: bool = False,
        preserve_clean: bool = False,
    ) -> None:
        need_mel = source == "vocal" or self.timeline_widget.mel_image is None
        need_beats = source == "mix" or not self.timeline_widget.beat_times_ms
        if source == "mix":
            self._media_import_seq += 1
        seq = self._media_import_seq

        if background:
            msg = tr(self.ui_lang, "msg_loading_media", name=Path(path).name)
            self.ai_progress_widget.setVisible(True)
            self.ai_progress_bar.setRange(0, 0)
            self.lbl_ai_progress.setText(msg)
            self.statusBar().showMessage(msg, 5000)
            worker = _MediaImportWorker(
                path,
                self._stretch_cache_dir,
                seq=seq,
                source=source,
                set_as_player_source=set_as_player_source,
                probe_video=probe_video,
                probe_video_path=probe_video_path,
                need_mel=need_mel,
                need_beats=need_beats,
                preserve_clean=preserve_clean,
                preload_mixer=getattr(self, "_audio_mixer", None) if source == "mix" else None,
                parent=self,
            )
            self._active_media_workers.add(worker)
            self._register_project_open_worker(worker)
            worker.finished_payload.connect(self._apply_loaded_audio_payload)
            worker.failed_error.connect(self._on_media_import_failed)

            def _cleanup(_w=worker) -> None:
                self._active_media_workers.discard(_w)
                _w.deleteLater()

            worker.finished.connect(_cleanup)
            worker.start()
            return

        try:
            payload = _compute_media_import_payload(
                path,
                self._stretch_cache_dir,
                seq=seq,
                source=source,
                set_as_player_source=set_as_player_source,
                probe_video=probe_video,
                probe_video_path=probe_video_path,
                need_mel=need_mel,
                need_beats=need_beats,
                preserve_clean=preserve_clean,
            )
            self._apply_loaded_audio_payload(payload)
        except Exception as exc:
            self._on_media_import_failed(seq, str(exc))

    def _load_project_audio_tracks(
        self,
        mix_path: str,
        stem_path: Optional[str],
        *,
        probe_video: bool = False,
        probe_video_path: Optional[str] = None,
        background: bool = False,
        preserve_clean: bool = False,
    ) -> None:
        self._load_audio_into_timeline_and_player(
            mix_path,
            source="mix",
            set_as_player_source=True,
            probe_video=probe_video,
            probe_video_path=probe_video_path,
            background=background,
            preserve_clean=preserve_clean,
        )
        if stem_path and Path(stem_path).exists() and Path(stem_path) != Path(mix_path):
            self._load_audio_into_timeline_and_player(
                stem_path,
                source="vocal",
                set_as_player_source=False,
                background=background,
                preserve_clean=preserve_clean,
            )
        elif not background:
            self.timeline_widget.vocal_waveform_buckets = list(self.timeline_widget.mix_waveform_buckets)
            self.timeline_widget.update()

    def _open_subtitle_files_dialog(self, caption: str, file_filter: str) -> List[str]:
        import types as _types

        # Preserve compatibility when tests monkeypatch singular `QFileDialog.getOpenFileName`
        if isinstance(getattr(QFileDialog, "getOpenFileName", None), _types.FunctionType) and not isinstance(
            getattr(QFileDialog, "getOpenFileNames", None), _types.FunctionType
        ):
            path, _ = QFileDialog.getOpenFileName(
                self, caption, self._default_dialog_path(), file_filter
            )
            return [path] if path else []
        paths, _ = QFileDialog.getOpenFileNames(
            self, caption, self._default_dialog_path(), file_filter
        )
        return list(paths or [])

    def _import_lyrics_txt(self) -> None:
        paths = self._open_subtitle_files_dialog(
            tr(self.ui_lang, "dlg_imp_lyrics"),
            "Subtitles & Lyrics (*.txt *.lrc *.elrc *.srt *.ass);;All Files (*)",
        )
        if paths:
            self._remember_open_dir(paths[0])
            self.import_subtitle_files(paths, show_dialog=False)

    def _import_lyrics_srt(self) -> None:
        paths = self._open_subtitle_files_dialog(
            tr(self.ui_lang, "dlg_imp_srt"),
            "Subtitles (*.srt *.lrc *.elrc *.ass);;Text Lyrics (*.txt);;All Files (*)",
        )
        if paths:
            self._remember_open_dir(paths[0])
            self.import_subtitle_files(paths, show_dialog=True)

    def _build_lines_from_cues(
        self,
        cues: List[dict],
        *,
        lang_hint: Optional[str] = None,
        id_prefix: str = "srt",
    ) -> Tuple[List[dict], int]:
        new_lines: List[dict] = []
        max_end_ms = 0
        for l_idx, cue in enumerate(cues):
            l_start = int(cue["start_ms"])
            l_end = max(l_start + 120, int(cue["end_ms"]))
            max_end_ms = max(max_end_ms, l_end)
            tok_timings = cue.get("token_timings") or []
            tokens_out: List[dict] = []
            if tok_timings:
                for t_idx, tt in enumerate(tok_timings):
                    seg_txt = str(tt.get("text") or "")
                    if not seg_txt:
                        continue
                    g2p = tokenize_and_g2p(seg_txt, language_hint=lang_hint)
                    t_s = int(tt["start_ms"])
                    t_e = max(t_s + 20, int(tt["end_ms"]))
                    max_end_ms = max(max_end_ms, t_e)
                    if len(g2p) <= 1:
                        tok_lang = g2p[0].lang if g2p else (lang_hint or "zh")
                        tok_ruby = g2p[0].ruby if g2p else None
                        tokens_out.append(
                            {
                                "token_id": f"{id_prefix}_{l_idx}_{len(tokens_out)}",
                                "text": seg_txt,
                                "ruby": tok_ruby,
                                "lang": tok_lang,
                                "start_ms": t_s,
                                "end_ms": t_e,
                                "confidence": 0.96,
                                "status": "verified",
                                "review_reason": None,
                                "sub_curves": [],
                            }
                        )
                    else:
                        total_w = sum(max(0.25, float(g.phoneme_weight)) for g in g2p) or 1.0
                        cur_t = float(t_s)
                        span_t = float(t_e - t_s)
                        for sub_i, g in enumerate(g2p):
                            share = (max(0.25, float(g.phoneme_weight)) / total_w) * span_t
                            ss = int(round(cur_t))
                            ee = t_e if sub_i == len(g2p) - 1 else max(ss + 20, int(round(cur_t + share)))
                            cur_t = float(ee)
                            tokens_out.append(
                                {
                                    "token_id": f"{id_prefix}_{l_idx}_{len(tokens_out)}",
                                    "text": g.text,
                                    "ruby": g.ruby,
                                    "lang": g.lang,
                                    "start_ms": ss,
                                    "end_ms": ee,
                                    "confidence": 0.95,
                                    "status": "verified",
                                    "review_reason": None,
                                    "sub_curves": [],
                                }
                            )
            else:
                g2p_toks = tokenize_and_g2p(cue["text"], language_hint=lang_hint)
                if not g2p_toks:
                    continue
                total_w = sum(max(0.25, float(t.phoneme_weight)) for t in g2p_toks) or 1.0
                cur_t = float(l_start)
                span_t = float(l_end - l_start)
                for t_idx, tok in enumerate(g2p_toks):
                    share = (max(0.25, float(tok.phoneme_weight)) / total_w) * span_t
                    t_start = int(round(cur_t))
                    t_end = l_end if t_idx == len(g2p_toks) - 1 else max(t_start + 30, int(round(cur_t + share)))
                    cur_t = float(t_end)
                    tokens_out.append(
                        {
                            "token_id": f"{id_prefix}_{l_idx}_{t_idx}",
                            "text": tok.text,
                            "ruby": tok.ruby,
                            "lang": tok.lang,
                            "start_ms": t_start,
                            "end_ms": t_end,
                            "confidence": 0.92,
                            "status": "verified",
                            "review_reason": None,
                            "sub_curves": [],
                        }
                    )
            if not tokens_out:
                continue
            new_lines.append(
                {
                    "line_id": f"{id_prefix}_line_{l_idx}",
                    "role": cue.get("role", "default"),
                    "start_ms": int(tokens_out[0]["start_ms"]),
                    "end_ms": max(int(t["end_ms"]) for t in tokens_out),
                    "translation_text": None,
                    "tokens": tokens_out,
                }
            )
        return new_lines, max_end_ms

    def import_subtitle_files(
        self,
        paths: List[str],
        *,
        show_dialog: bool = False,
        as_new_track: Optional[bool] = None,
    ) -> int:
        """
        Imports one or more subtitle/lyrics files (`.srt`, `.lrc`, `.elrc`, `.ass`, `.txt`),
        supporting up to `MAX_SUBTITLE_TRACKS = 5` simultaneous tracks.
        """
        if not paths:
            return 0
        if self.project is None:
            self._init_default_project()
        assert self.project is not None
        ensure_subtitle_tracks(self.project, default_name=tr(self.ui_lang, "sub_track_default_name", n=1))
        total_imported_lines = 0
        skipped_over_limit: List[str] = []

        for path in paths:
            tracks = ensure_subtitle_tracks(self.project)
            active_trk = get_active_subtitle_track(self.project)
            active_empty = not (self.project.get("lines") or active_trk.get("lines"))
            should_append = as_new_track if as_new_track is not None else (not active_empty)

            if should_append and len(tracks) >= MAX_SUBTITLE_TRACKS:
                skipped_over_limit.append(Path(path).name)
                continue

            if should_append:
                total_imported_lines += self._import_single_file_as_new_track(path)
            else:
                cnt = self.import_lyrics_file(path, show_dialog=False)
                # Name the freshly populated S1 track after the imported file
                active_trk = get_active_subtitle_track(self.project)
                if active_trk.get("name", "").startswith(("Track ", "字幕轨", "字幕軌")):
                    active_trk["name"] = Path(path).stem[:28]
                active_trk["source_path"] = str(path)
                flush_active_track_from_project(self.project, raw_lyrics=self.txt_lyrics.toPlainText())
                self._persist_project("import_subtitle_track")
                self._refresh_views()
                total_imported_lines += cnt

        if skipped_over_limit:
            msg = tr(
                self.ui_lang,
                "warn_max_subtitle_tracks_msg",
                max_tracks=MAX_SUBTITLE_TRACKS,
                skipped=", ".join(skipped_over_limit),
            )
            self.statusBar().showMessage(msg, 6000)
            if show_dialog:
                QMessageBox.warning(self, tr(self.ui_lang, "warn_max_subtitle_tracks_title"), msg)
        elif show_dialog and total_imported_lines > 0:
            QMessageBox.information(
                self,
                tr(self.ui_lang, "info_srt_loaded_title"),
                tr(self.ui_lang, "info_srt_loaded_msg", count=total_imported_lines, path=str(paths[-1])),
            )
        return total_imported_lines

    def _import_single_file_as_new_track(self, path: str) -> int:
        assert self.project is not None
        p = Path(path)
        raw_content = p.read_text(encoding="utf-8", errors="replace")
        suffix = p.suffix.lower()
        lang_hint = self.lang_combo.currentData() if hasattr(self, "lang_combo") else None
        plain_lyrics, cues = parse_srt_or_lrc_lyrics(raw_content, suffix=suffix)
        if cues:
            new_lines, max_end_ms = self._build_lines_from_cues(cues, lang_hint=lang_hint, id_prefix=p.stem[:8] or "sub")
            self.project["duration_ms"] = max(int(self.project.get("duration_ms", 0) or 0), max_end_ms)
            raw_for_track = plain_lyrics
        else:
            new_lines = self._build_lines_from_plain_text(
                raw_content,
                lang_hint=lang_hint,
                inherit_reference_lines=self.project.get("lines") or [],
            )
            raw_for_track = raw_content.strip()

        trk = create_subtitle_track(
            self.project,
            name=p.stem[:28] or "Subtitle",
            lines=new_lines,
            kind="standard",
            lang=lang_hint,
            source_path=str(p),
            raw_lyrics=raw_for_track,
            activate=True,
            current_raw_lyrics=self.txt_lyrics.toPlainText() if hasattr(self, "txt_lyrics") else None,
        )
        if new_lines:
            max_end = max(int(l["end_ms"]) for l in new_lines)
            self.project["duration_ms"] = max(int(self.project.get("duration_ms", 0) or 0), max_end)
        self._load_active_subtitle_track_into_editor(trk)
        self._persist_project("import_new_subtitle_track")
        self._refresh_views()
        return len(new_lines)

    def import_lyrics_file(self, path: str, show_dialog: bool = False, *, _allow_append: bool = False) -> int:
        if _allow_append and self.project is not None and (self.project.get("lines") or []):
            return self.import_subtitle_files([path], show_dialog=show_dialog, as_new_track=True)
        p = Path(path)
        raw_content = p.read_text(encoding="utf-8", errors="replace")
        suffix = p.suffix.lower()
        if suffix in (".srt", ".lrc", ".elrc", ".ass"):
            plain_lyrics, cues = parse_srt_or_lrc_lyrics(raw_content, suffix=suffix)
            self.txt_lyrics.setPlainText(plain_lyrics)
            if suffix in (".lrc", ".elrc") and self.project is not None:
                ti_m = re.search(r"^\s*\[ti:([^\]]+)\]", raw_content, re.IGNORECASE | re.MULTILINE)
                ar_m = re.search(r"^\s*\[ar:([^\]]+)\]", raw_content, re.IGNORECASE | re.MULTILINE)
                cur_title = str(self.project.get("title") or "").strip()
                media_stem = Path(self._audio_path).stem if self._audio_path else ""
                if ti_m and cur_title in ("", "Untitled Song", media_stem):
                    ti_val = ti_m.group(1).strip()
                    if ti_val:
                        self.project["title"] = ti_val
                        self.ed_title.setText(ti_val)
                if ar_m and not str(self.project.get("artist") or "").strip():
                    ar_val = ar_m.group(1).strip()
                    if ar_val:
                        self.project["artist"] = ar_val
                        self.ed_artist.setText(ar_val)
            if cues:
                self._imported_line_anchors = [
                    (str(cue.get("raw_text") or cue["text"]), int(cue["start_ms"]), int(cue["end_ms"]))
                    for cue in cues
                ]
                if self.project is None:
                    self._init_default_project()
                assert self.project is not None
                lang_hint = self.lang_combo.currentData() if hasattr(self, "lang_combo") else None
                new_lines, max_end_ms = self._build_lines_from_cues(cues, lang_hint=lang_hint, id_prefix="srt")
                if new_lines:
                    self.project["lines"] = new_lines
                    self.project["duration_ms"] = max(int(self.project.get("duration_ms", 0) or 0), max_end_ms)
                    flush_active_track_from_project(self.project, raw_lyrics=plain_lyrics)
                    self._persist_project("import_srt_subtitles")
                    self._refresh_views()
            if show_dialog and cues:
                QMessageBox.information(
                    self,
                    tr(self.ui_lang, "info_srt_loaded_title"),
                    tr(self.ui_lang, "info_srt_loaded_msg", count=len(cues), path=str(p)),
                )
            return len(cues)

        self._imported_line_anchors = []
        self.txt_lyrics.setPlainText(raw_content)
        count = len([ln for ln in raw_content.splitlines() if ln.strip()])
        if count > 0 and self.project is not None and not self.project.get("lines"):
            self.load_raw_lyrics_to_project(preserve_existing_times=False)
            if hasattr(self, "left_dock_tabs") and self.left_dock_tabs.count() >= 2:
                self.left_dock_tabs.setCurrentIndex(1)
        return count

    def _run_ai_align(self, wait: bool = True, *, force_full_song: bool = False) -> None:
        if self._active_ai_worker is not None and self._active_ai_worker.isRunning():
            return
        audio_p = self._resolve_active_media_path()
        lyrics = self.txt_lyrics.toPlainText()
        if not audio_p or not Path(audio_p).exists():
            QMessageBox.warning(
                self,
                tr(self.ui_lang, "warn_no_media_title"),
                tr(self.ui_lang, "warn_no_media_msg"),
            )
            return
        if not lyrics.strip():
            if hasattr(self, "ai_source_combo") and self.ai_source_combo.currentData() == "audio_transcribe":
                self._run_ai_asr(confirm_protect=False, wait=wait)
                return
            QMessageBox.warning(
                self,
                tr(self.ui_lang, "warn_no_lyrics_title"),
                tr(self.ui_lang, "warn_no_lyrics_msg"),
            )
            return

        align_lyrics_text = lyrics
        anchor_windows: Optional[List[tuple[int, int]]] = None
        # 1) If raw LRC/SRT timestamps are pasted directly into txt_lyrics, parse & extract cues
        plain_parsed, pasted_cues = parse_srt_or_lrc_lyrics(lyrics, suffix="")
        if pasted_cues:
            align_lyrics_text = plain_parsed
            self._imported_line_anchors = [
                (str(c.get("raw_text") or c["text"]), int(c["start_ms"]), int(c["end_ms"]))
                for c in pasted_cues
            ]
            anchor_windows = [(int(c["start_ms"]), int(c["end_ms"])) for c in pasted_cues]
            self.txt_lyrics.setPlainText(plain_parsed)
        else:
            # 2) Reuse imported LRC/SRT cue anchors when txt_lyrics lines match them 1-to-1
            clean_lines, _roles = parse_lyrics_with_roles(lyrics)
            if self._imported_line_anchors and len(self._imported_line_anchors) == len(clean_lines):
                matched = True
                for (anc_raw, _, _), cur_ln in zip(self._imported_line_anchors, clean_lines):
                    anc_clean, _ = parse_lyrics_with_roles(anc_raw)
                    anc_txt = (anc_clean[0] if anc_clean else anc_raw).strip()
                    if anc_txt != cur_ln.strip() and re.sub(r"\s+", "", anc_txt) != re.sub(r"\s+", "", cur_ln):
                        matched = False
                        break
                if matched:
                    anchor_windows = [(s, e) for _, s, e in self._imported_line_anchors]
            elif self.project:
                proj_lines = self.project.get("lines") or []
                if len(proj_lines) == len(clean_lines) and proj_lines and all(
                    str(ln.get("line_id", "")).startswith("srt_line_") for ln in proj_lines
                ):
                    matched_proj = all(
                        re.sub(r"\s+", "", "".join(str(t.get("text", "")) for t in ln.get("tokens", [])))
                        == re.sub(r"\s+", "", cur_ln)
                        for ln, cur_ln in zip(proj_lines, clean_lines)
                    )
                    if matched_proj:
                        anchor_windows = [
                            (int(ln.get("start_ms", 0)), int(ln.get("end_ms", 0)))
                            for ln in proj_lines
                        ]

        raw_eng = str(self.ai_engine_combo.currentData() or "auto") if hasattr(self, "ai_engine_combo") else "auto"
        engine_pref = raw_eng if raw_eng in ("auto", "mms_fa", "sofa") else "auto"
        granularity = (
            str(self.ai_granularity_combo.currentData() or "cjk_char_en_word")
            if hasattr(self, "ai_granularity_combo")
            else "cjk_char_en_word"
        )
        cache_dir = cache_directory()
        style_override = self.project["style_preset"] if self.project else None
        io_range = None if force_full_song else self._get_active_in_out_range_ms()
        temp_slice_paths: List[str] = []
        target_audio_p = audio_p

        if io_range is not None:
            in_ms, out_ms = io_range
            if self.project and self.project.get("lines"):
                ov_lines = [
                    ln for ln in self.project["lines"] if self._line_overlaps_range(ln, in_ms, out_ms)
                ]
                if ov_lines:
                    role_prefix = {"male": "[M] ", "female": "[F] ", "chorus": "[C] "}
                    align_lyrics_text = "\n".join(
                        role_prefix.get(str(ln.get("role", "")), "")
                        + "".join(str(t.get("text", "")) for t in ln.get("tokens", []))
                        for ln in ov_lines
                    )
                    anchor_windows = [
                        (
                            max(0, int(ln.get("start_ms", 0)) - in_ms),
                            max(50, int(ln.get("end_ms", 0)) - in_ms),
                        )
                        for ln in ov_lines
                    ]
            elif anchor_windows:
                clean_lines, _roles = parse_lyrics_with_roles(align_lyrics_text)
                if len(clean_lines) == len(anchor_windows):
                    role_prefix = {"male": "[M] ", "female": "[F] ", "chorus": "[C] "}
                    kept_txt: List[str] = []
                    kept_win: List[tuple[int, int]] = []
                    for idx_a, ((ws, we), raw_txt) in enumerate(zip(anchor_windows, clean_lines)):
                        if self._line_overlaps_range({"start_ms": ws, "end_ms": we}, in_ms, out_ms):
                            rp = role_prefix.get(_roles[idx_a], "") if idx_a < len(_roles) else ""
                            kept_txt.append(rp + raw_txt)
                            kept_win.append((max(0, ws - in_ms), max(50, we - in_ms)))
                    if kept_txt:
                        align_lyrics_text = "\n".join(kept_txt)
                        anchor_windows = kept_win

            target_audio_p = self._slice_audio_wav_range(audio_p, in_ms, out_ms, tag="align")
            temp_slice_paths.append(target_audio_p)

        def _cleanup_align_slices() -> None:
            for sp in temp_slice_paths:
                try:
                    Path(sp).unlink(missing_ok=True)
                except OSError:
                    pass

        if io_range is not None:
            msg_1 = tr(
                self.ui_lang,
                "msg_ai_range_align",
                start=self._format_timecode(io_range[0]),
                end=self._format_timecode(io_range[1]),
            )
        else:
            msg_1 = tr(self.ui_lang, "msg_ai_preprocessing")
        msg_2 = tr(self.ui_lang, "msg_ai_updating_tl")
        bg_tracks = not wait
        self._begin_busy_task(
            msg_1,
            0,
            modal_title=self._format_modal_task_title("prog_title_align"),
        )

        def _apply_align_result(proj: Optional[dict]) -> None:
            _cleanup_align_slices()
            if proj is None or self._ai_cancel_requested:
                return
            self._update_busy_task(msg_2, 92)
            prev_proj = self.project
            ai_inst_path = proj.get("instrumental_audio_path")
            if io_range is not None:
                merged_proj = self._merge_range_lines_into_project(
                    prev_proj, proj, io_range[0], io_range[1], audio_p
                )
                self._preserve_audio_tracks_on_ai_replace(prev_proj, merged_proj)
                self._preserve_subtitle_tracks_on_ai_replace(prev_proj, merged_proj)
                self.project = merged_proj
                ai_inst_path = None  # Avoid attaching temporary clip stem as song instrumental
            else:
                self._preserve_audio_tracks_on_ai_replace(prev_proj, proj)
                self._preserve_subtitle_tracks_on_ai_replace(prev_proj, proj)
                self.project = proj
            if not self.lbl_audio_path.text().strip():
                self.lbl_audio_path.setText(audio_p)
            if self.project.get("background_media_path"):
                self._bg_media_path = self.project["background_media_path"]
                self.ed_bg_media.setText(self.project["background_media_path"])
            elif self.ed_bg_media.text().strip():
                self.project["background_media_path"] = self.ed_bg_media.text().strip()
            self._load_project_audio_tracks(audio_p, self.project.get("vocal_stem_path"), background=bg_tracks)
            if ai_inst_path and Path(str(ai_inst_path)).is_file():
                if not self.ed_inst_audio.text().strip():
                    self.ed_inst_audio.setText(str(ai_inst_path))
                self._upsert_secondary_stem_track(
                    str(ai_inst_path),
                    role="ai_instrumental",
                    name="Minus-One (AI)",
                    enabled=False,
                    background=bg_tracks,
                )
            self._sync_audio_tracks_to_timeline_and_mixer()
            self._refresh_audio_track_controls()
            self._persist_project("ai_forced_align_range" if io_range is not None else "ai_forced_align")
            self._switch_workflow("lyrics")
            self._refresh_views()
            bk = getattr(self.ai_pipeline, "last_backends", {}) or {}
            if bk:
                sep_b = bk.get("separator", "?")
                aln_b = bk.get("aligner", "?")
                summary = f"AI: {sep_b} | {aln_b}"
                self._append_console_log(f"[Task Done] Full-song alignment complete ({summary})")
                if hasattr(self, "statusBar"):
                    self.statusBar().showMessage(summary, 8000)

        def _handle_align_error(exc: Exception) -> None:
            _cleanup_align_slices()
            QMessageBox.warning(self, tr(self.ui_lang, "err_align_failed"), str(exc))

        self._launch_ai_worker(
            {
                "audio_path": target_audio_p,
                "lyrics_text": align_lyrics_text,
                "cache_dir": cache_dir,
                "title": self.ed_title.text().strip() or Path(audio_p).stem,
                "artist": self.ed_artist.text().strip() or "",
                "language_hint": self.lang_combo.currentData(),
                "enable_vocal_separation": self.chk_vocal_sep.isChecked(),
                "existing_vocal_stem_path": (self.project or {}).get("vocal_stem_path") if io_range is None else None,
                "existing_instrumental_path": (self.project or {}).get("instrumental_audio_path") if io_range is None else None,
                "enable_tail_extension": self.chk_tail_ext.isChecked(),
                "style_preset_override": style_override,
                "line_windows": anchor_windows,
                "engine_preference": engine_pref,
                "granularity": granularity,
                "auto_link_line": self._ai_auto_link_line,
            },
            on_success=_apply_align_result,
            on_error=_handle_align_error,
            wait=wait,
        )

    def _run_ai_asr(self, confirm_protect: bool = False, wait: bool = True) -> None:
        if self._active_ai_worker is not None and self._active_ai_worker.isRunning():
            return
        audio_p = self._resolve_active_media_path()
        if not audio_p or not Path(audio_p).exists():
            QMessageBox.warning(
                self,
                tr(self.ui_lang, "warn_no_media_title"),
                tr(self.ui_lang, "warn_no_media_msg"),
            )
            return
        if confirm_protect and self.txt_lyrics.toPlainText().strip():
            ans = QMessageBox.question(
                self,
                tr(self.ui_lang, "btn_ai_asr"),
                tr(self.ui_lang, "lyrics_protected_note"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        cache_dir = cache_directory()
        io_range = self._get_active_in_out_range_ms()
        temp_slice_paths: List[str] = []
        if io_range is not None:
            msg_1 = tr(
                self.ui_lang,
                "msg_ai_range_asr",
                start=self._format_timecode(io_range[0]),
                end=self._format_timecode(io_range[1]),
            )
        else:
            msg_1 = "正在运行本地 AI 识别歌词..." if self.ui_lang in ("zh", "zh-TW") else "Running local AI transcription..."
        msg_2 = "正在生成波形与时间轴..." if self.ui_lang in ("zh", "zh-TW") else "Updating timeline & waveforms..."
        bg_tracks = not wait
        self._begin_busy_task(
            msg_1,
            0,
            modal_title=self._format_modal_task_title("prog_title_asr"),
        )

        def _cleanup_asr_slices() -> None:
            for sp in temp_slice_paths:
                try:
                    Path(sp).unlink(missing_ok=True)
                except OSError:
                    pass

        def _apply_asr_result(proj: Optional[dict]) -> None:
            _cleanup_asr_slices()
            if proj is None or self._ai_cancel_requested:
                return
            self._update_busy_task(msg_2, 92)
            prev_proj = self.project
            ai_inst_path = proj.get("instrumental_audio_path")
            if io_range is not None:
                merged_proj = self._merge_range_lines_into_project(
                    prev_proj, proj, io_range[0], io_range[1], audio_p
                )
                self._preserve_audio_tracks_on_ai_replace(prev_proj, merged_proj)
                self._preserve_subtitle_tracks_on_ai_replace(prev_proj, merged_proj)
                self.project = merged_proj
                ai_inst_path = None
            else:
                self._preserve_audio_tracks_on_ai_replace(prev_proj, proj)
                self._preserve_subtitle_tracks_on_ai_replace(prev_proj, proj)
                self.project = proj
            recognized_text = "\n".join(
                "".join(t["text"] for t in line["tokens"]) for line in self.project["lines"]
            )
            if io_range is not None or not self.txt_lyrics.toPlainText().strip() or confirm_protect:
                self.txt_lyrics.setPlainText(recognized_text)
            if not self.lbl_audio_path.text().strip():
                self.lbl_audio_path.setText(audio_p)
            if self.project.get("background_media_path"):
                self._bg_media_path = self.project["background_media_path"]
                self.ed_bg_media.setText(self.project["background_media_path"])
            elif self.ed_bg_media.text().strip():
                self.project["background_media_path"] = self.ed_bg_media.text().strip()
            self._load_project_audio_tracks(audio_p, self.project.get("vocal_stem_path"), background=bg_tracks)
            if ai_inst_path and Path(str(ai_inst_path)).is_file():
                if not self.ed_inst_audio.text().strip():
                    self.ed_inst_audio.setText(str(ai_inst_path))
                self._upsert_secondary_stem_track(
                    str(ai_inst_path),
                    role="ai_instrumental",
                    name="Minus-One (AI)",
                    enabled=False,
                    background=bg_tracks,
                )
            self._sync_audio_tracks_to_timeline_and_mixer()
            self._refresh_audio_track_controls()
            self._persist_project("ai_asr_range" if io_range is not None else "ai_asr")
            self._switch_workflow("lyrics")
            self._refresh_views()
            self._append_console_log(f"[Task Done] ASR completed ({len(self.project.get('lines', []))} lines)")

        def _handle_asr_error(exc: Exception) -> None:
            _cleanup_asr_slices()
            QMessageBox.warning(self, tr(self.ui_lang, "err_asr_failed"), str(exc))

        existing_v_stem = None
        existing_i_stem = None
        if self.project is not None:
            proj_media = (
                self.project.get("source_media_path")
                or self.project.get("audio_path")
                or ""
            )
            try:
                same_proj_media = bool(proj_media) and (
                    Path(proj_media).resolve() == Path(audio_p).resolve()
                )
            except OSError:
                same_proj_media = bool(proj_media) and (proj_media == audio_p)
            if same_proj_media:
                cand_v = self.project.get("vocal_stem_path")
                if cand_v and Path(str(cand_v)).is_file():
                    existing_v_stem = str(cand_v)
                cand_i = self.project.get("instrumental_audio_path")
                if cand_i and Path(str(cand_i)).is_file():
                    existing_i_stem = str(cand_i)

        target_audio_p = audio_p
        if io_range is not None:
            target_audio_p = self._slice_audio_wav_range(audio_p, io_range[0], io_range[1], tag="asr")
            temp_slice_paths.append(target_audio_p)
            if existing_v_stem:
                existing_v_stem = self._slice_audio_wav_range(
                    existing_v_stem, io_range[0], io_range[1], tag="asr_vstem"
                )
                temp_slice_paths.append(existing_v_stem)
            if existing_i_stem:
                existing_i_stem = self._slice_audio_wav_range(
                    existing_i_stem, io_range[0], io_range[1], tag="asr_istem"
                )
                temp_slice_paths.append(existing_i_stem)

        self._launch_ai_worker(
            {
                "audio_path": target_audio_p,
                "lyrics_text": None,
                "cache_dir": cache_dir,
                "title": self.ed_title.text().strip() or Path(audio_p).stem,
                "artist": self.ed_artist.text().strip() or "",
                "language_hint": self.lang_combo.currentData(),
                "enable_vocal_separation": self.chk_vocal_sep.isChecked(),
                "enable_tail_extension": self.chk_tail_ext.isChecked(),
                "existing_vocal_stem_path": existing_v_stem,
                "existing_instrumental_path": existing_i_stem,
            },
            on_success=_apply_asr_result,
            on_error=_handle_asr_error,
            wait=wait,
        )

    def _run_ai_align_selected_line(self, wait: bool = True) -> None:
        if self._active_ai_worker is not None and self._active_ai_worker.isRunning():
            return
        if not self.project or not self.project.get("lines"):
            return
        audio_p = self._resolve_active_media_path()
        if not audio_p or not Path(audio_p).exists():
            QMessageBox.warning(
                self,
                tr(self.ui_lang, "warn_no_media_title"),
                tr(self.ui_lang, "warn_no_media_msg"),
            )
            return
        lid = self.timeline_widget.selected_line_id
        line = self._find_line_dict(lid) if lid else None
        if line is None:
            row = self.lyrics_table.currentRow()
            if 0 <= row < len(self.project["lines"]):
                line = self.project["lines"][row]
        if line is None:
            line = self.project["lines"][0]
        line_text = "".join(str(t.get("text", "")) for t in line.get("tokens", [])).strip()
        if not line_text:
            return
        role = line.get("role", "default")
        if self.ui_lang == "en":
            prefix_map = {"male": "[M] ", "female": "[F] ", "chorus": "[C] "}
        else:
            prefix_map = {"male": "[男] ", "female": "[女] ", "chorus": "[合] "}
        tagged_line = prefix_map.get(role, "") + line_text

        raw_eng = str(self.ai_engine_combo.currentData() or "auto") if hasattr(self, "ai_engine_combo") else "auto"
        engine_pref = raw_eng if raw_eng in ("auto", "mms_fa", "sofa") else "auto"
        granularity = (
            str(self.ai_granularity_combo.currentData() or "cjk_char_en_word")
            if hasattr(self, "ai_granularity_combo")
            else "cjk_char_en_word"
        )
        vocal_stem = str(self.project.get("vocal_stem_path") or "")
        src_for_line = vocal_stem if (vocal_stem and Path(vocal_stem).exists()) else audio_p
        need_sep_for_line = (not vocal_stem or not Path(vocal_stem).exists()) and self.chk_vocal_sep.isChecked()

        self._begin_busy_task(
            tr(self.ui_lang, "btn_ai_align_line"),
            0,
            modal_title=self._format_modal_task_title("prog_title_align_line"),
        )
        try:
            wav_p = ensure_processable_wav(src_for_line, self._stretch_cache_dir)
            data, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            total_ms = int(round((len(data) / max(1, sr)) * 1000))
            s_ms = max(0, int(line.get("start_ms", 0)) - 250)
            e_ms = min(total_ms, max(s_ms + 400, int(line.get("end_ms", 0)) + 250))
            s_idx = int((s_ms / 1000.0) * sr)
            e_idx = int((e_ms / 1000.0) * sr)
            clip_path = cache_directory() / f"line_align_{line['line_id']}.wav"
            clip_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(clip_path), data[s_idx:e_idx], sr)
        except Exception as exc:
            self._end_busy_task()
            QMessageBox.warning(self, tr(self.ui_lang, "err_align_failed"), str(exc))
            return

        def _apply_line_result(sub_proj: Optional[dict]) -> None:
            if sub_proj is None or self._ai_cancel_requested:
                return
            aligned_lines = sub_proj.get("lines") or []
            if aligned_lines:
                new_tokens = aligned_lines[0].get("tokens") or []
                for idx_t, tk in enumerate(new_tokens):
                    tk["token_id"] = f"{line['line_id']}_t{idx_t}"
                    tk["start_ms"] = s_ms + int(tk.get("start_ms", 0))
                    tk["end_ms"] = s_ms + int(tk.get("end_ms", 0))
                if new_tokens:
                    line["tokens"] = new_tokens
                    line["start_ms"] = int(new_tokens[0]["start_ms"])
                    line["end_ms"] = int(new_tokens[-1]["end_ms"])
                    self._persist_project("ai_align_selected_line")
                    self._refresh_views()
                    self._append_console_log(f"[Task Done] Selected line {line['line_id']} aligned")

        def _handle_line_error(exc: Exception) -> None:
            QMessageBox.warning(self, tr(self.ui_lang, "err_align_failed"), str(exc))

        self._launch_ai_worker(
            {
                "audio_path": str(clip_path),
                "lyrics_text": tagged_line,
                "cache_dir": clip_path.parent,
                "title": self.project.get("title", ""),
                "language_hint": self.lang_combo.currentData(),
                "enable_vocal_separation": need_sep_for_line,
                "enable_tail_extension": self.chk_tail_ext.isChecked(),
                "engine_preference": engine_pref,
                "granularity": granularity,
                "auto_link_line": self._ai_auto_link_line,
            },
            on_success=_apply_line_result,
            on_error=_handle_line_error,
            wait=wait,
        )

    def _refresh_ai_hw_badge(self) -> None:
        if not hasattr(self, "lbl_ai_hw_info"):
            return
        L = self.ui_lang
        hw = self.ai_pipeline.hw
        backend_tag = "NVIDIA CUDA" if hw.has_nvidia_cuda else ("Apple Metal" if hw.has_metal else "CPU")
        raw_gpu = str(hw.gpu_name or backend_tag).strip()
        short_gpu = raw_gpu
        for prefix in ("NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "Apple "):
            if short_gpu.startswith(prefix):
                short_gpu = short_gpu[len(prefix):].strip()
                break
        if len(short_gpu) > 22:
            short_gpu = short_gpu[:21] + "…"
        if hw.has_nvidia_cuda:
            dot_col = StudioColors.SUCCESS
            txt = tr(L, "ai_hw_cuda_ready", gpu=short_gpu)
        elif hw.has_metal:
            dot_col = StudioColors.SUCCESS
            txt = tr(L, "ai_hw_metal_ready", gpu=short_gpu)
        else:
            dot_col = StudioColors.TEXT_MUTED
            txt = tr(L, "ai_hw_cpu_ready", gpu=short_gpu)
        self.lbl_ai_hw_info.setText(txt)
        tip = f"{backend_tag} ({hw.target_platform}) — {raw_gpu}"
        self.lbl_ai_hw_info.setToolTip(tip)
        if hasattr(self, "ai_hw_bar"):
            self.ai_hw_bar.setToolTip(tip)
        if hasattr(self, "lbl_ai_hw_dot"):
            self.lbl_ai_hw_dot.setStyleSheet(
                f"background-color: {dot_col}; border-radius: 3px; border: none;"
            )

    def _on_ai_vocal_src_changed(self) -> None:
        if hasattr(self, "ai_vocal_source_combo") and hasattr(self, "chk_vocal_sep"):
            self.chk_vocal_sep.setChecked(bool(self.ai_vocal_source_combo.currentData()))
        self._update_ai_advanced_preview()

    def _update_ai_advanced_preview(self) -> None:
        if not hasattr(self, "sec_ai_advanced"):
            return
        L = self.ui_lang
        vocal_on = bool(self.ai_vocal_source_combo.currentData()) if hasattr(self, "ai_vocal_source_combo") else True
        eng_key = str(self.ai_engine_combo.currentData() or "auto") if hasattr(self, "ai_engine_combo") else "auto"
        v_txt = tr(L, "ai_vocal_short_on" if vocal_on else "ai_vocal_short_off")
        e_map = {
            "auto": "ai_eng_short_auto",
            "mms_fa": "ai_eng_short_mms",
            "sofa": "ai_eng_short_sofa",
            "asr": "ai_eng_short_asr",
        }
        e_txt = tr(L, e_map.get(eng_key, "ai_eng_short_auto"))
        self.sec_ai_advanced.set_preview_text(f"{v_txt} · {e_txt}")

    def _sync_ai_action_bar_visibility(self) -> None:
        busy = bool(getattr(self, "studio_ai_progress_widget", None) and self.studio_ai_progress_widget.isVisible())
        if busy:
            return
        is_align = getattr(self, "_ai_workflow_mode", "align") == "align"
        if hasattr(self, "_ai_studio_ops_row_w"):
            self._ai_studio_ops_row_w.setVisible(is_align)
        if hasattr(self, "btn_ai_studio_transcribe"):
            self.btn_ai_studio_transcribe.setVisible(not is_align)

    def _set_ai_workflow_mode(self, mode_key: str) -> None:
        if mode_key not in ("align", "transcribe"):
            mode_key = "align"
        self._ai_workflow_mode = mode_key
        is_align = mode_key == "align"
        if hasattr(self, "btn_ai_mode_align"):
            self.btn_ai_mode_align.setChecked(is_align)
        if hasattr(self, "btn_ai_mode_transcribe"):
            self.btn_ai_mode_transcribe.setChecked(not is_align)
        if hasattr(self, "row_ai_source"):
            self.row_ai_source.setVisible(is_align)
        self._sync_ai_action_bar_visibility()

    def _set_ai_queue_filter_mode(self, mode_key: str) -> None:
        if mode_key not in ("all", "low", "pending"):
            mode_key = "all"
        self._ai_queue_filter_mode = mode_key
        for k, b in (
            ("all", getattr(self, "btn_ai_filter_all", None)),
            ("low", getattr(self, "btn_ai_filter_low", None)),
            ("pending", getattr(self, "btn_ai_filter_pending", None)),
        ):
            if b is not None:
                b.setChecked(k == mode_key)
        self._refresh_ai_review_queue()

    def _update_ai_queue_header_labels(self) -> None:
        L = self.ui_lang
        total, verified, needs_rev, low, flagged_total = getattr(self, "_ai_queue_counts", (0, 0, 0, 0, 0))
        pct = int(round((verified * 100.0) / total)) if total > 0 else 0
        if hasattr(self, "ai_review_progress_bar"):
            self.ai_review_progress_bar.setValue(pct)
        if hasattr(self, "lbl_ai_conf_report"):
            self.lbl_ai_conf_report.setText(
                tr(L, "ai_queue_progress_summary", ok=verified, total=total, pct=pct)
            )
        if hasattr(self, "btn_ai_filter_all"):
            self.btn_ai_filter_all.setText(tr(L, "ai_filter_all", count=flagged_total))
        if hasattr(self, "btn_ai_filter_low"):
            self.btn_ai_filter_low.setText(tr(L, "ai_filter_low", count=low))
        if hasattr(self, "btn_ai_filter_pending"):
            self.btn_ai_filter_pending.setText(tr(L, "ai_filter_pending", count=needs_rev))
        for _b in (
            getattr(self, "btn_ai_filter_all", None),
            getattr(self, "btn_ai_filter_low", None),
            getattr(self, "btn_ai_filter_pending", None),
        ):
            if _b is not None:
                _b.setMinimumWidth(_b.sizeHint().width() + 6)

    def _refresh_ai_review_queue(self) -> None:
        if not hasattr(self, "ai_review_list"):
            return
        L = self.ui_lang
        lines = (self.project or {}).get("lines", [])
        total_tokens = 0
        verified_tokens = 0
        grouped_lines: List[Tuple[int, dict, List[dict], bool, bool, int]] = []
        for l_idx, ln in enumerate(lines):
            toks = ln.get("tokens", [])
            total_tokens += len(toks)
            verified_tokens += sum(1 for t in toks if t.get("status") == "verified")
            flagged_toks = [t for t in toks if t.get("status") in ("low_confidence", "needs_review")]
            if not flagged_toks:
                continue
            has_low = any(t.get("status") == "low_confidence" for t in flagged_toks)
            has_pend = any(t.get("status") == "needs_review" for t in flagged_toks)
            min_pct = min(
                max(0, min(100, int(round(float(t.get("confidence", 0.0)) * 100.0))))
                for t in flagged_toks
            )
            grouped_lines.append((l_idx, ln, flagged_toks, has_low, has_pend, min_pct))

        all_lines_cnt = len(grouped_lines)
        low_lines_cnt = sum(1 for g in grouped_lines if g[3])
        pend_lines_cnt = sum(1 for g in grouped_lines if g[4])
        self._ai_queue_counts = (total_tokens, verified_tokens, pend_lines_cnt, low_lines_cnt, all_lines_cnt)
        self._update_ai_queue_header_labels()

        filter_mode = getattr(self, "_ai_queue_filter_mode", "all")
        if filter_mode == "low":
            shown = [g for g in grouped_lines if g[3]]
        elif filter_mode == "pending":
            shown = [g for g in grouped_lines if g[4]]
        else:
            shown = grouped_lines

        self.ai_review_list.blockSignals(True)
        self.ai_review_list.clear()
        if not shown:
            empty_item = QListWidgetItem(tr(L, "ai_review_empty"))
            empty_item.setFlags(Qt.ItemFlag.NoItemFlags)
            empty_item.setData(AI_QUEUE_IS_EMPTY_ROLE, True)
            self.ai_review_list.addItem(empty_item)
        else:
            vp_w = max(180, self.ai_review_list.viewport().width() or self.ai_review_list.width() or 260)
            sel_lid = getattr(self.timeline_widget, "selected_line_id", None)
            tip_play = tr(L, "tip_qa_play_line")
            tip_realign = tr(L, "tip_qa_realign_line")
            tip_verify = tr(L, "tip_qa_verify_line")
            word_tip_fmt = tr(L, "ai_word_tooltip_fmt")
            for l_idx, ln, flagged_toks, has_low, _has_pend, min_pct in shown:
                lid = str(ln.get("line_id") or "")
                first_tok = flagged_toks[0]
                card = ProofreadingLineCard(
                    l_idx,
                    ln,
                    issue_summary_text=tr(L, "ai_line_issue_summary", count=len(flagged_toks), pct=min_pct),
                    has_low_conf=has_low,
                    tip_play=tip_play,
                    tip_realign=tip_realign,
                    tip_verify=tip_verify,
                    word_tooltip_fmt=word_tip_fmt,
                )
                card.set_selected_state(bool(sel_lid and lid == sel_lid))
                card.cardSelected.connect(self._on_ai_review_card_selected)
                card.wordClicked.connect(self._on_ai_review_word_clicked)
                card.playLineRequested.connect(self._on_ai_review_play_line)
                card.realignLineRequested.connect(self._on_ai_review_realign_line)
                card.verifyLineRequested.connect(self._on_ai_review_verify_line)

                it = QListWidgetItem()
                it.setData(
                    Qt.ItemDataRole.UserRole,
                    (lid, first_tok.get("token_id"), int(first_tok.get("start_ms", 0))),
                )
                it.setData(AI_QUEUE_IS_EMPTY_ROLE, False)
                it.setSizeHint(QSize(vp_w, card.height_for_width(vp_w)))
                self.ai_review_list.addItem(it)
                self.ai_review_list.setItemWidget(it, card)
        self.ai_review_list.blockSignals(False)

    def _sync_ai_review_card_selection(self, line_id: Optional[str]) -> None:
        if not hasattr(self, "ai_review_list"):
            return
        for r in range(self.ai_review_list.count()):
            it = self.ai_review_list.item(r)
            if it is None:
                continue
            w = self.ai_review_list.itemWidget(it)
            if isinstance(w, ProofreadingLineCard):
                is_match = bool(line_id and w._line_id == line_id)
                w.set_selected_state(is_match)
                if is_match:
                    self.ai_review_list.setCurrentRow(r)

    @Slot(str)
    def _on_ai_review_card_selected(self, lid: str) -> None:
        if not self.project or not lid:
            return
        line = self._find_line_dict(str(lid))
        if line is None:
            return
        toks = line.get("tokens", [])
        target_tok = next((t for t in toks if t.get("status") in ("low_confidence", "needs_review")), toks[0] if toks else None)
        self.timeline_widget.selected_line_id = str(lid)
        if target_tok is not None:
            tid = str(target_tok.get("token_id") or "")
            self.timeline_widget.selected_token_id = tid
            self.timeline_widget.selected_token_ids = {tid}
            self._on_token_selected(str(lid), tid)
        self._sync_ai_review_card_selection(str(lid))
        self._seek_ms(int(line.get("start_ms", 0)))
        self.timeline_widget.update()

    @Slot(str, str, int)
    def _on_ai_review_word_clicked(self, lid: str, tid: str, start_ms: int) -> None:
        if not self.project or not lid:
            return
        self.timeline_widget.selected_line_id = str(lid)
        self.timeline_widget.selected_token_id = str(tid)
        self.timeline_widget.selected_token_ids = {str(tid)}
        self._on_token_selected(str(lid), str(tid))
        self._sync_ai_review_card_selection(str(lid))
        self._seek_ms(max(0, int(start_ms) - getattr(self, "preferences", {}).get("preview_pre_roll_ms", 300)))
        self.timeline_widget.update()

    @Slot(str)
    def _on_ai_review_play_line(self, lid: str) -> None:
        if not self.project or not lid:
            return
        line = self._find_line_dict(str(lid))
        if line is None:
            return
        self._on_ai_review_card_selected(str(lid))
        if not getattr(self, "_is_playing", False):
            self._toggle_play()

    @Slot(str)
    def _on_ai_review_realign_line(self, lid: str) -> None:
        if not self.project or not lid:
            return
        self.timeline_widget.selected_line_id = str(lid)
        self._sync_ai_review_card_selection(str(lid))
        self._run_ai_align_selected_line(wait=False)

    @Slot(str)
    def _on_ai_review_verify_line(self, lid: str) -> None:
        if getattr(self, "_export_in_progress", False) or not self.project or not lid:
            return
        line = self._find_line_dict(str(lid))
        if line is None:
            return
        changed = False
        for tok in line.get("tokens", []):
            if tok.get("status") != "verified":
                tok["status"] = "verified"
                tok["confidence"] = max(float(tok.get("confidence", 0.0)), 0.95)
                changed = True
        if changed:
            self._persist_project("verify_line_tokens")
            self._refresh_views()

    @Slot(object)
    def _on_ai_review_play_requested(self, payload: object) -> None:
        if not payload:
            return
        lid, tid, start_ms = payload
        self._on_ai_review_word_clicked(str(lid), str(tid), int(start_ms))
        if not getattr(self, "_is_playing", False):
            self._toggle_play()

    def _on_ai_review_item_clicked(self, item: QListWidgetItem) -> None:
        payload = item.data(Qt.ItemDataRole.UserRole)
        if not payload:
            return
        lid, tid, start_ms = payload
        self._on_ai_review_word_clicked(str(lid), str(tid), int(start_ms))

    def _persist_project(self, action_name: str) -> None:
        self._preference_undo_depth = 0
        self._is_dirty = True
        if self.db is not None and self.project is not None:
            self._sync_project_metadata_for_save()
            self.db.save_project(json.dumps(self.project), action_name, True)
        self._update_project_badge()

    @staticmethod
    def _format_timecode(ms: int) -> str:
        ms = max(0, int(ms))
        total_sec, rem_ms = divmod(ms, 1000)
        mins, secs = divmod(total_sec, 60)
        centis = rem_ms // 10
        return f"{mins:02d}:{secs:02d}.{centis:02d}"

    def _update_transport_readout(self) -> None:
        dur_ms = int((self.project or {}).get("duration_ms", 0) or 0)
        cur_tc = self._format_timecode(self._playhead_ms)
        tot_tc = self._format_timecode(dur_ms)
        self.lbl_timecode.setText(cur_tc)
        if hasattr(self, "lbl_timecode_total"):
            self.lbl_timecode_total.setText(tot_tc)
        if hasattr(self, "lbl_tl_timecode"):
            self.lbl_tl_timecode.setText(cur_tc)
        if hasattr(self, "stage_scrub_slider") and not self.stage_scrub_slider.isSliderDown():
            line_max = max((int(l.get("end_ms", 0) or 0) for l in (self.project or {}).get("lines", [])), default=0)
            upper = max(1, dur_ms, line_max)
            self.stage_scrub_slider.blockSignals(True)
            self.stage_scrub_slider.setRange(0, upper)
            self.stage_scrub_slider.setValue(min(max(0, int(self._playhead_ms)), upper))
            self.stage_scrub_slider.blockSignals(False)
        bpm = float((self.project or {}).get("bpm", 90.0) or 90.0)
        self.lbl_bpm_badge.setText(f"{bpm:.1f} BPM")
        if hasattr(self, "audio_meter"):
            if self._is_playing and getattr(self, "_use_multitrack_mixer", False) and getattr(self, "_audio_mixer", None) is not None:
                lvl_l, lvl_r = self._audio_mixer.current_levels()
                if lvl_l > 0.001 or lvl_r > 0.001:
                    self.audio_meter.set_levels(lvl_l, lvl_r)
                else:
                    self.audio_meter.decay_to_idle()
            elif self._is_playing and self._audio_enabled:
                buckets = (
                    self.timeline_widget.vocal_waveform_buckets
                    or self.timeline_widget.mix_waveform_buckets
                    or self.timeline_widget.waveform_buckets
                )
                if buckets and dur_ms > 0:
                    idx = max(0, min(len(buckets) - 1, int((self._playhead_ms / max(1, dur_ms)) * len(buckets))))
                    mn, mx, rms = buckets[idx]
                    peak = max(abs(float(mn)), abs(float(mx)))
                    base = min(1.0, max(0.04, float(rms) * 1.45 + peak * 0.55))
                    spread = 0.04 * (abs(float(mx)) - abs(float(mn)))
                    self.audio_meter.set_levels(min(1.0, max(0.0, base + spread)), min(1.0, max(0.0, base - spread)))
                else:
                    self.audio_meter.decay_to_idle()
            else:
                self.audio_meter.decay_to_idle()

    def _set_lyrics_filter_mode(self, mode_key: str) -> None:
        if mode_key not in ("all", "pending", "low"):
            mode_key = "all"
        self._lyrics_filter_mode = mode_key
        for k, b in (
            ("all", getattr(self, "btn_filter_all", None)),
            ("pending", getattr(self, "btn_filter_pending", None)),
            ("low", getattr(self, "btn_filter_low", None)),
        ):
            if b is not None:
                b.setChecked(k == mode_key)
        self._refresh_lyrics_table()

    def _update_lyrics_filter_and_footer_labels(self) -> None:
        L = self.ui_lang
        total, verified_cnt, pend_cnt, low_cnt = getattr(self, "_lyrics_counts", (0, 0, 0, 0))
        if hasattr(self, "btn_filter_all"):
            self.btn_filter_all.setText(tr(L, "lyrics_filter_all", count=total))
        if hasattr(self, "btn_filter_pending"):
            self.btn_filter_pending.setText(tr(L, "lyrics_filter_pending", count=pend_cnt))
        if hasattr(self, "btn_filter_low"):
            self.btn_filter_low.setText(tr(L, "lyrics_filter_low", count=low_cnt))
        pct = int(round((verified_cnt * 100.0) / total)) if total > 0 else 0
        if hasattr(self, "lyrics_progress_bar"):
            self.lyrics_progress_bar.setValue(pct)
        if hasattr(self, "lbl_conf_summary"):
            self.lbl_conf_summary.setText(
                tr(L, "lyrics_prog_summary", ok=verified_cnt, total=total, pct=pct)
            )

    def _refresh_lyrics_table(self) -> None:
        lines = (self.project or {}).get("lines", [])
        L = self.ui_lang
        role_map = {
            "default": tr(L, "role_short_default"),
            "male": tr(L, "role_short_male"),
            "female": tr(L, "role_short_female"),
            "chorus": tr(L, "role_short_chorus"),
        }
        filter_mode = getattr(self, "_lyrics_filter_mode", "all")
        search_q = (
            self.ed_lyrics_search.text().strip().lower()
            if hasattr(self, "ed_lyrics_search")
            else ""
        )

        total_lines = len(lines)
        verified_lines = 0
        pending_lines = 0
        low_lines = 0

        self.lyrics_list.blockSignals(True)
        try:
            self.lyrics_list.clear()
            sel_line = self.timeline_widget.selected_line_id
            row_to_select = -1
            for r_idx, line in enumerate(lines):
                toks = line.get("tokens", [])
                text = tokens_to_plain_text(toks)
                slash_text = "/".join(str(t.get("text", "")) for t in toks)
                statuses = {t.get("status", "verified") for t in toks}
                if "low_confidence" in statuses:
                    status_key = "low_confidence"
                    flag = tr(L, "status_low")
                    low_lines += 1
                elif "needs_review" in statuses:
                    status_key = "needs_review"
                    flag = tr(L, "status_review")
                    pending_lines += 1
                else:
                    status_key = "verified"
                    flag = tr(L, "status_ok")
                    verified_lines += 1

                if filter_mode == "pending" and status_key != "needs_review":
                    continue
                if filter_mode == "low" and status_key != "low_confidence":
                    continue

                role_key = line.get("role", "default")
                role_lbl = role_map.get(role_key, role_map["default"])
                if search_q:
                    hay = f"{r_idx + 1:02d} {text} {slash_text} {role_lbl}".lower()
                    if search_q not in hay:
                        continue

                start_ms = int(line.get("start_ms", 0))
                end_ms = int(line.get("end_ms", start_ms))
                tc_range = f"{self._format_timecode(start_ms)} → {self._format_timecode(end_ms)}"

                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, line.get("line_id"))
                item.setData(CAPTION_INDEX_ROLE, r_idx)
                item.setData(CAPTION_TIME_ROLE, tc_range)
                item.setData(CAPTION_START_MS_ROLE, start_ms)
                item.setData(CAPTION_ROLE_KEY_ROLE, role_key)
                item.setData(CAPTION_ROLE_LABEL_ROLE, role_lbl)
                item.setData(CAPTION_STATUS_ROLE, status_key)
                item.setData(CAPTION_STATUS_LABEL_ROLE, flag)
                item.setData(CAPTION_TEXT_ROLE, text)
                item.setData(CAPTION_SLASH_TEXT_ROLE, slash_text)
                self.lyrics_list.addItem(item)
                if sel_line and line.get("line_id") == sel_line:
                    row_to_select = self.lyrics_list.count() - 1
            if row_to_select >= 0:
                self.lyrics_list.setCurrentRow(row_to_select)
                it = self.lyrics_list.item(row_to_select)
                if it is not None:
                    self.lyrics_list.scrollToItem(it)
        finally:
            self.lyrics_list.blockSignals(False)

        self._lyrics_counts = (total_lines, verified_lines, pending_lines, low_lines)
        self._update_lyrics_filter_and_footer_labels()

    def _on_lyrics_table_row_activated(self, row: int) -> None:
        if not self.project:
            return
        lines = self.project.get("lines", [])
        item = self.lyrics_list.item(row) if hasattr(self, "lyrics_list") else None
        actual_idx = item.data(CAPTION_INDEX_ROLE) if item is not None else None
        target_idx = int(actual_idx) if actual_idx is not None else row
        if target_idx < 0 or target_idx >= len(lines):
            return
        line = lines[target_idx]
        lid = line["line_id"]
        self.timeline_widget.selected_line_id = lid
        toks = line.get("tokens", [])
        if toks:
            tid = toks[0]["token_id"]
            self.timeline_widget.selected_token_id = tid
            self._on_token_selected(lid, tid)
        self._set_inspector_context("line")
        self._seek_ms(int(line["start_ms"]))

    @Slot(str)
    def _play_caption_line_by_id(self, lid: str) -> None:
        if not self.project:
            return
        line = self._find_line_dict(str(lid))
        if line is None:
            return
        self.timeline_widget.selected_line_id = str(lid)
        toks = line.get("tokens", [])
        if toks:
            tid = toks[0]["token_id"]
            self.timeline_widget.selected_token_id = tid
            self._on_token_selected(str(lid), tid)
        self._seek_ms(int(line.get("start_ms", 0)))
        if not getattr(self, "_is_playing", False):
            self._toggle_play()

    @Slot(str)
    def _tap_caption_line_by_id(self, lid: str) -> None:
        if not self.project:
            return
        line = self._find_line_dict(str(lid))
        if line is None:
            return
        self.timeline_widget.selected_line_id = str(lid)
        toks = line.get("tokens", [])
        if toks:
            self.timeline_widget.selected_token_id = toks[0]["token_id"]
        self._start_line_tap_with_lead_in()

    @Slot(str, str)
    def _on_caption_inline_edit_committed(self, lid: str, raw_input: str) -> None:
        if not self.project or not lid:
            return
        line = self._find_line_dict(str(lid))
        if line is None:
            return
        cur_plain = tokens_to_plain_text(line.get("tokens", []))
        clean = (raw_input or "").strip()
        if not clean:
            return
        if clean == cur_plain and "/" not in clean:
            return
        self.timeline_widget.selected_line_id = str(lid)
        self._apply_line_text_change(str(lid), clean)

    def _apply_sheet_line_text_edit(self) -> None:
        if not self.project or not hasattr(self, "ed_sheet_line_text"):
            return
        lid = self.timeline_widget.selected_line_id
        if not lid:
            lines = self.project.get("lines", [])
            if not lines:
                return
            lid = lines[0]["line_id"]
            self.timeline_widget.selected_line_id = lid
        self._apply_line_text_change(lid, self.ed_sheet_line_text.text().strip())

    def _convert_lyrics_script(self, target: str) -> None:
        """Convert both raw lyrics text and synced token lines between Simplified and Traditional."""
        raw_box = self.txt_lyrics.toPlainText()
        has_box = bool(raw_box.strip())
        has_lines = bool(self.project and self.project.get("lines"))
        if not has_box and not has_lines:
            msg = tr(self.ui_lang, "msg_no_lyrics_to_convert")
            self.statusBar().showMessage(msg, 3500)
            return

        if has_box:
            converted_rows: List[str] = []
            tag_re = re.compile(r"^(\s*(?:\[[^\]]+\]\s*)*)(.*)$")
            for ln in raw_box.splitlines():
                m = tag_re.match(ln)
                if m:
                    converted_rows.append(m.group(1) + convert_chinese_script(m.group(2), target))
                else:
                    converted_rows.append(convert_chinese_script(ln, target))
            self.txt_lyrics.blockSignals(True)
            self.txt_lyrics.setPlainText("\n".join(converted_rows))
            self.txt_lyrics.blockSignals(False)

        if has_lines and self.project is not None:
            lang_hint = self.lang_combo.currentData() if hasattr(self, "lang_combo") else None
            for line in self.project["lines"]:
                toks = line.get("tokens", [])
                joined = "".join(str(t.get("text", "")) for t in toks)
                converted_joined = convert_chinese_script(joined, target) if joined else ""
                if joined and len(converted_joined) == len(joined):
                    pos = 0
                    for tok in toks:
                        orig = str(tok.get("text", ""))
                        tok["text"] = converted_joined[pos : pos + len(orig)]
                        pos += len(orig)
                        g2p = tokenize_and_g2p(tok["text"], language_hint=lang_hint)
                        tok["ruby"] = g2p[0].ruby if g2p else None
                else:
                    for tok in toks:
                        orig = str(tok.get("text", ""))
                        conv = convert_chinese_script(orig, target)
                        tok["text"] = conv
                        g2p = tokenize_and_g2p(conv, language_hint=lang_hint)
                        tok["ruby"] = g2p[0].ruby if g2p else None
                trans = line.get("translation_text")
                if isinstance(trans, str) and trans.strip():
                    line["translation_text"] = convert_chinese_script(trans, target)

            self._persist_project(f"convert_script_{target}")

        self._refresh_views()
        sel_lid = self.timeline_widget.selected_line_id
        sel_tid = self.timeline_widget.selected_token_id
        if sel_lid and sel_tid:
            self._on_token_selected(sel_lid, sel_tid)
        self._is_dirty = True
        msg_key = "msg_converted_hant" if "hant" in target else "msg_converted_hans"
        self.statusBar().showMessage(tr(self.ui_lang, msg_key), 3500)

    def _sync_line_style_overrides(self) -> None:
        """The project is the source of truth; never retain styles from another project."""
        if self.project is None:
            self._line_style_overrides = {}
            return
        line_ids = {str(line.get("line_id") or "") for line in self.project.get("lines", [])}
        raw = self.project.get("line_style_overrides") or {}
        overrides = {
            str(lid): style for lid, style in raw.items()
            if str(lid) in line_ids and isinstance(style, dict)
        } if isinstance(raw, dict) else {}
        self.project["line_style_overrides"] = overrides
        self._line_style_overrides = overrides

    def _refresh_views(self) -> None:
        if self.project is not None:
            ensure_subtitle_tracks(self.project, default_name=tr(self.ui_lang, "sub_track_default_name", n=1))
        self._sync_line_style_overrides()
        self._sync_audio_tracks_to_timeline_and_mixer()
        self._refresh_subtitle_track_controls()
        self.preview_widget.set_line_style_overrides(self._line_style_overrides)
        self.preview_widget.set_project(self.project)
        self.timeline_widget.set_project(self.project)
        L = self.ui_lang
        if self.project:
            raw_title = (self.project.get("title") or "").strip()
            raw_artist = (self.project.get("artist") or "").strip()
            disp_title = raw_title if (raw_title and raw_title != "Untitled Song") else tr(L, "proj_untitled")
            if raw_artist and raw_artist != "Unknown Artist":
                self.lbl_stage_title.setText(f"{tr(L, 'stage_program_prefix')}{disp_title} — {raw_artist}")
            else:
                self.lbl_stage_title.setText(f"{tr(L, 'stage_program_prefix')}{disp_title}")
            if hasattr(self, "lbl_tl_seq"):
                self.lbl_tl_seq.setText(f"{tr(L, 'tl_sequence_prefix')}{disp_title}")

            style = self.project.get("style_preset") or {}
            w = int(style.get("video_width", 1920))
            h = int(style.get("video_height", 1080))
            fps = format_frame_rate(style.get("fps", 60))
            self.lbl_stage_meta.setText(f"{w}×{h} · {fps}fps")

        self._update_media_status_banner()
        self._sync_preview_onboarding()
        self._update_project_badge()
        self._refresh_lyrics_table()
        self._refresh_ai_review_queue()
        self._update_transport_readout()
        self._sync_timeline_scrollbar()
        self._refresh_teleprompter_bar()
        self._refresh_dynamic_inspector()
        self._refresh_audio_track_controls()
        if hasattr(self, "lbl_proj_deps_val"):
            self._update_project_deps_summary()
        if hasattr(self, "lbl_export_summary"):
            self._update_export_summary()

    # --- Audio Playback & Speed Stretching ---

    def _prepare_stretched_audio(self, rate: float) -> Optional[str]:
        src = self._playback_source_path
        if not src or not Path(src).exists():
            return None
        rate = float(rate)
        if abs(rate - 1.0) < 0.01:
            return src
        if karaoke_pybridge is None:
            return None
        key = (src, round(rate, 3))
        cached = self._stretched_wav_cache.get(key)
        if cached and Path(cached).exists():
            return cached

        stat = Path(src).stat()
        digest = hashlib.md5(f"{src}:{stat.st_mtime_ns}:{rate:.3f}".encode("utf-8")).hexdigest()[:12]
        out_path = self._stretch_cache_dir / f"stretch_{rate:.2f}x_{digest}.wav"
        if out_path.exists() and out_path.stat().st_size > 1024:
            self._stretched_wav_cache[key] = str(out_path)
            return str(out_path)

        ffmpeg_bin = resolve_binary("ffmpeg")
        if ffmpeg_bin and stat.st_size > 16000 * 2 * 15:
            # Fast pitch-preserving time-stretch via FFmpeg atempo for long audio files (~0.25s vs 180s WSOLA)
            r = max(0.25, min(2.0, rate))
            atempo_chain = f"atempo=0.5,atempo={r / 0.5:.4f}" if r < 0.5 else f"atempo={r:.4f}"
            try:
                subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(src),
                        "-vn",
                        "-ac",
                        "1",
                        "-af",
                        atempo_chain,
                        "-c:a",
                        "pcm_s16le",
                        str(out_path),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=60,
                    **subprocess_no_window_kwargs(),
                )
                if out_path.exists() and out_path.stat().st_size > 1024:
                    self._stretched_wav_cache[key] = str(out_path)
                    return str(out_path)
            except Exception:
                pass

        data, sr = sf.read(src, always_2d=False, dtype="float32")
        mono = data.mean(axis=1) if data.ndim > 1 else data
        stretched = karaoke_pybridge.time_stretch_wsola(mono.tolist(), int(sr), rate)
        sf.write(str(out_path), np.asarray(stretched, dtype="float32"), int(sr), subtype="PCM_16")
        self._stretched_wav_cache[key] = str(out_path)
        return str(out_path)

    def _arm_playback_seek_guard(self, song_ms: int, *, primary: bool = True, bg: bool = False) -> None:
        target = max(0, int(song_ms))
        until = time.monotonic() + 1.5
        if primary:
            self._primary_seek_guard_ms = target
            self._primary_seek_guard_until = until
            self._primary_seek_retry_done = False
        if bg:
            self._bg_seek_guard_ms = target
            self._bg_seek_guard_until = until
            self._bg_seek_retry_done = False

    def _flush_pending_player_seek(self, sender) -> None:
        if not HAS_MULTIMEDIA or sender is None:
            return
        if sender is self._media_player:
            pending = self._pending_primary_seek_ms
            if pending is None:
                if (
                    self._video_sink_owner == "primary"
                    and self._is_playing
                    and self._primary_seek_guard_ms is not None
                    and sender.mediaStatus() == QMediaPlayer.MediaStatus.BufferedMedia
                    and not self._primary_seek_retry_done
                ):
                    try:
                        target_ms = int(round(self._playhead_ms / max(0.25, self._active_stretch_rate)))
                        if target_ms >= 500 and int(sender.position()) < 400:
                            sender.setPosition(target_ms)
                            self._primary_seek_retry_done = True
                    except Exception:
                        pass
                elif (
                    self._video_sink_owner == "primary"
                    and not self._is_playing
                    and not self._primary_initial_frame_primed
                    and sender.mediaStatus() == QMediaPlayer.MediaStatus.LoadedMedia
                ):
                    self._primary_initial_frame_primed = True
                    try:
                        target_ms = int(round(self._playhead_ms / max(0.25, self._active_stretch_rate)))
                        sender.setPosition(max(0, target_ms))
                        sender.pause()
                    except Exception:
                        pass
                return
            if sender.mediaStatus() == QMediaPlayer.MediaStatus.LoadingMedia:
                return
            try:
                seekable = bool(sender.isSeekable())
            except Exception:
                seekable = True
            if not seekable and sender.mediaStatus() != QMediaPlayer.MediaStatus.BufferedMedia:
                return
            self._pending_primary_seek_ms = None
            resume_play = self._pending_primary_resume_play
            self._pending_primary_resume_play = False
            self._primary_initial_frame_primed = True
            try:
                expected_rate = 1.0 if abs(self._active_stretch_rate - 1.0) >= 0.01 else float(self._playback_rate or 1.0)
                sender.setPlaybackRate(expected_rate)
                target_pos = max(0, int(pending))
                song_target = int(round(target_pos * self._active_stretch_rate))
                self._arm_playback_seek_guard(song_target, primary=True, bg=False)
                sender.setPosition(target_pos)
                if resume_play and self._is_playing:
                    sender.play()
                elif not self._is_playing:
                    sender.pause()
            except Exception:
                pass
        elif sender is self._bg_video_player:
            pending = self._pending_bg_seek_ms
            if pending is None:
                if (
                    self._video_sink_owner == "bg"
                    and self._is_playing
                    and self._bg_seek_guard_ms is not None
                    and sender.mediaStatus() == QMediaPlayer.MediaStatus.BufferedMedia
                    and not self._bg_seek_retry_done
                ):
                    try:
                        target_ms = max(0, int(self._playhead_ms))
                        if target_ms >= 500 and int(sender.position()) < 400:
                            sender.setPosition(target_ms)
                            self._bg_seek_retry_done = True
                    except Exception:
                        pass
                elif (
                    self._video_sink_owner == "bg"
                    and not self._is_playing
                    and not self._bg_initial_frame_primed
                    and sender.mediaStatus() == QMediaPlayer.MediaStatus.LoadedMedia
                ):
                    self._bg_initial_frame_primed = True
                    try:
                        sender.setPosition(max(0, int(self._playhead_ms)))
                        sender.pause()
                    except Exception:
                        pass
                return
            if sender.mediaStatus() == QMediaPlayer.MediaStatus.LoadingMedia:
                return
            try:
                seekable = bool(sender.isSeekable())
            except Exception:
                seekable = True
            if not seekable and sender.mediaStatus() != QMediaPlayer.MediaStatus.BufferedMedia:
                return
            self._pending_bg_seek_ms = None
            resume_play = self._pending_bg_resume_play
            self._pending_bg_resume_play = False
            self._bg_initial_frame_primed = True
            try:
                sender.setPlaybackRate(float(self._playback_rate or 1.0))
                target_pos = max(0, int(pending))
                self._arm_playback_seek_guard(target_pos, primary=False, bg=True)
                sender.setPosition(target_pos)
                if resume_play and self._is_playing:
                    sender.play()
                elif not self._is_playing:
                    sender.pause()
            except Exception:
                pass

    def _on_player_seekable_changed(self, seekable: bool) -> None:
        if seekable:
            self._flush_pending_player_seek(self.sender())

    def _on_video_media_status_changed(self, status) -> None:
        if not HAS_MULTIMEDIA:
            return
        if status in (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferingMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
        ):
            _configure_qt_ffmpeg_logging()
        if status not in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia):
            return
        self._flush_pending_player_seek(self.sender())

    def _player_ready_for_immediate_seek(self, player, source_switched: bool) -> bool:
        if not HAS_MULTIMEDIA or player is None:
            return False
        try:
            status = player.mediaStatus()
            if status == QMediaPlayer.MediaStatus.LoadingMedia:
                return False
            if not source_switched:
                return True
            ready_status = status in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia)
            return bool(ready_status and player.isSeekable())
        except Exception:
            return False

    def _apply_playback_speed(self, rate: float) -> None:
        rate = float(rate or 1.0)
        self.tap_controller.set_speed_rate(rate)
        was_playing = self._is_playing
        cur_song_ms = max(0, int(self._playhead_ms))

        self._speed_switch_in_progress = True
        try:
            if abs(rate - 1.0) >= 0.01:
                for player in (self._media_player, self._bg_video_player):
                    if player is not None:
                        try:
                            player.pause()
                        except Exception:
                            pass
            stretched_path = self._prepare_stretched_audio(rate)
            self._active_stretch_rate = rate if stretched_path else 1.0
            if getattr(self, "_use_multitrack_mixer", False) and getattr(self, "_audio_mixer", None) is not None:
                wav_map: Dict[str, str] = {}
                for trk in (self.project or {}).get("audio_tracks") or []:
                    base_wav = str(trk.get("wav_path") or trk.get("file_path") or "").strip()
                    if base_wav and Path(base_wav).exists():
                        if abs(rate - 1.0) >= 0.01:
                            s_wav = self._prepare_stretched_audio_path(base_wav, rate)
                            wav_map[trk["track_id"]] = s_wav or base_wav
                        else:
                            wav_map[trk["track_id"]] = base_wav
                self._audio_mixer.set_playback_rate(rate, wav_map)
            if not self._media_player:
                return
            self._sync_default_audio_output()

            sink = self.preview_widget.video_sink if hasattr(self, "preview_widget") else None
            bg_path = ((self.project or {}).get("background_media_path") or self._bg_media_path or "").strip()
            has_bg_video = bool(bg_path and Path(bg_path).exists() and is_video_file(bg_path))
            same_av_source = False
            if has_bg_video and self._audio_path and Path(self._audio_path).exists():
                try:
                    same_av_source = Path(bg_path).resolve() == Path(self._audio_path).resolve()
                except OSError:
                    same_av_source = bg_path == self._audio_path

            if abs(rate - 1.0) < 0.01 and same_av_source:
                # Primary QMediaPlayer streams the original video+audio directly with zero A/V drift
                self._safe_stop_player(self._bg_video_player, detach_sink=True, clear_source=True)
                self._bg_loaded_path = None
                self._pending_bg_seek_ms = None
                self._pending_bg_resume_play = False
                self._bg_initial_frame_primed = False
                if sink is not None:
                    try:
                        self._media_player.setVideoSink(sink)
                    except Exception:
                        pass
                self._video_sink_owner = "primary" if sink is not None else None
                source_switched = bg_path != self._active_playback_path
                if source_switched:
                    self._active_playback_path = bg_path
                    self._pending_primary_seek_ms = cur_song_ms
                    self._pending_primary_resume_play = was_playing
                    self._safe_set_player_source(self._media_player, QUrl.fromLocalFile(bg_path))
                elif not self._player_ready_for_immediate_seek(self._media_player, False):
                    self._pending_primary_seek_ms = cur_song_ms
                    self._pending_primary_resume_play = was_playing
                self._active_stretch_rate = 1.0
                self._arm_playback_seek_guard(cur_song_ms, primary=True, bg=False)
                self._media_player.setPlaybackRate(1.0)
                if self._player_ready_for_immediate_seek(self._media_player, source_switched):
                    self._pending_primary_seek_ms = None
                    self._pending_primary_resume_play = False
                    self._primary_initial_frame_primed = True
                    self._media_player.setPosition(cur_song_ms)
                    if was_playing:
                        self._media_player.play()
                    else:
                        try:
                            self._media_player.pause()
                        except Exception:
                            pass
                return

            # Pitch-preserving WSOLA audio on primary player + optional silent _bg_video_player for video
            try:
                self._media_player.setVideoSink(None)
            except Exception:
                pass

            if stretched_path:
                stretched_switched = stretched_path != self._active_playback_path
                self._active_stretch_rate = 1.0 if abs(rate - 1.0) < 0.01 else rate
                target_audio_ms = int(round(cur_song_ms / self._active_stretch_rate))
                if stretched_switched:
                    self._active_playback_path = stretched_path
                    self._pending_primary_seek_ms = target_audio_ms
                    self._pending_primary_resume_play = was_playing
                    self._safe_set_player_source(self._media_player, QUrl.fromLocalFile(stretched_path))
                self._arm_playback_seek_guard(cur_song_ms, primary=True, bg=False)
                self._media_player.setPlaybackRate(1.0)
                if self._player_ready_for_immediate_seek(self._media_player, stretched_switched):
                    self._pending_primary_seek_ms = None
                    self._pending_primary_resume_play = False
                    self._media_player.setPosition(target_audio_ms)
                    if was_playing:
                        self._media_player.play()
                    else:
                        try:
                            self._media_player.pause()
                        except Exception:
                            pass
            elif self._playback_source_path:
                self._active_stretch_rate = 1.0
                self._pending_primary_seek_ms = None
                self._pending_primary_resume_play = False
                self._arm_playback_seek_guard(cur_song_ms, primary=True, bg=False)
                self._media_player.setPlaybackRate(rate)
                self._media_player.setPosition(cur_song_ms)
                if was_playing:
                    self._media_player.play()

            if has_bg_video and self._bg_video_player is not None:
                if sink is not None:
                    try:
                        self._bg_video_player.setVideoSink(sink)
                    except Exception:
                        pass
                self._video_sink_owner = "bg" if sink is not None else None
                bg_switched = self._bg_loaded_path != bg_path
                if bg_switched:
                    self._bg_loaded_path = bg_path
                    self._pending_bg_seek_ms = cur_song_ms
                    self._pending_bg_resume_play = was_playing
                    self._safe_set_player_source(self._bg_video_player, QUrl.fromLocalFile(bg_path))
                elif not self._player_ready_for_immediate_seek(self._bg_video_player, False):
                    self._pending_bg_seek_ms = cur_song_ms
                    self._pending_bg_resume_play = was_playing
                self._arm_playback_seek_guard(cur_song_ms, primary=False, bg=True)
                self._bg_video_player.setPlaybackRate(rate)
                if self._player_ready_for_immediate_seek(self._bg_video_player, bg_switched):
                    self._pending_bg_seek_ms = None
                    self._pending_bg_resume_play = False
                    self._bg_initial_frame_primed = True
                    self._bg_video_player.setPosition(cur_song_ms)
                    if was_playing:
                        self._bg_video_player.play()
                    else:
                        try:
                            self._bg_video_player.pause()
                        except Exception:
                            pass
            else:
                self._safe_stop_player(self._bg_video_player, detach_sink=True, clear_source=True)
                self._bg_loaded_path = None
                self._pending_bg_seek_ms = None
                self._pending_bg_resume_play = False
                self._bg_initial_frame_primed = False
                self._video_sink_owner = None
        finally:
            self._playhead_ms = cur_song_ms
            self._speed_switch_in_progress = False

    @staticmethod
    def _safe_stop_player(player, detach_sink: bool = False, clear_source: bool = False) -> None:
        """Stop QMediaPlayer via QueuedConnection + processEvents to release PySide6 GIL during QFFmpeg teardown."""
        if player is None:
            return
        try:
            if detach_sink:
                player.setVideoSink(None)
            app = QApplication.instance()
            if HAS_MULTIMEDIA and (
                player.playbackState() != QMediaPlayer.PlaybackState.StoppedState
                or not player.source().isEmpty()
            ):
                if app is not None:
                    QMetaObject.invokeMethod(player, "stop", Qt.ConnectionType.QueuedConnection)
                    app.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
                else:
                    player.stop()
            if clear_source:
                try:
                    player.setSource(QUrl())
                except Exception:
                    pass
        except Exception:
            pass

    def _safe_set_player_source(self, player, url: QUrl) -> None:
        if player is None:
            return
        if player is self._media_player:
            self._primary_initial_frame_primed = False
        elif player is self._bg_video_player:
            self._bg_initial_frame_primed = False
        self._safe_stop_player(player, detach_sink=False)
        player.setSource(url)
        _configure_qt_ffmpeg_logging()

    @staticmethod
    def _recompute_line_bounds(line: dict) -> None:
        toks = line.get("tokens") or []
        if toks:
            line["start_ms"] = min(int(t["start_ms"]) for t in toks)
            line["end_ms"] = max(int(t["end_ms"]) for t in toks)

    def _find_line_dict(self, line_id: str) -> Optional[dict]:
        for line in (self.project or {}).get("lines", []):
            if line.get("line_id") == line_id:
                return line
        return None

    @staticmethod
    def _normalize_sub_curves_py(sub_curves: list, total_dur_ms: int) -> None:
        if not sub_curves:
            return
        sum_dur = sum(max(1.0, float(s.get("duration_ms", 1))) for s in sub_curves)
        cursor = 0
        last = len(sub_curves) - 1
        for idx, seg in enumerate(sub_curves):
            seg["offset_ms"] = cursor
            if idx == last:
                seg["duration_ms"] = max(5, int(total_dur_ms) - cursor)
            else:
                scaled = int(round((max(1.0, float(seg.get("duration_ms", 1))) / sum_dur) * total_dur_ms))
                remain = max(5, int(total_dur_ms) - cursor - (last - idx) * 5)
                dur = max(5, min(remain, scaled))
                seg["duration_ms"] = dur
                cursor += dur

    def _refresh_views_fast(self) -> None:
        """Lightweight 60fps UI refresh used during timeline dragging and live KTV tapping (no DB/table rebuild)."""
        self.preview_widget.set_playhead_ms(self._playhead_ms)
        self._refresh_teleprompter_bar()
        self.preview_widget.update()
        self.timeline_widget.update()
        self._update_transport_readout()
        self._sync_timeline_scrollbar()
        lid = self.timeline_widget.selected_line_id
        tid = self.timeline_widget.selected_token_id
        if lid and tid and self.project and hasattr(self, "sp_tok_start"):
            line = self._find_line_dict(lid)
            if line:
                for t in line.get("tokens", []):
                    if t.get("token_id") == tid:
                        self.sp_tok_start.blockSignals(True)
                        self.sp_tok_end.blockSignals(True)
                        self.sp_tok_start.setValue(int(t.get("start_ms", 0)))
                        self.sp_tok_end.setValue(int(t.get("end_ms", 0)))
                        self.sp_tok_start.blockSignals(False)
                        self.sp_tok_end.blockSignals(False)
                        break

    def _sync_tap_selection(self) -> Tuple[Optional[str], Optional[str], str, int, int]:
        lines = (self.project or {}).get("lines", [])
        target = self.tap_controller.current_target_ids(lines)
        if not target:
            return None, None, "", -1, -1
        lid, tid, text, li, ti = target
        if lid:
            self.timeline_widget.selected_line_id = lid
        if tid:
            self.timeline_widget.selected_token_id = tid
        if lid and hasattr(self, "lyrics_list"):
            self.lyrics_list.blockSignals(True)
            try:
                for vis_r in range(self.lyrics_list.count()):
                    it = self.lyrics_list.item(vis_r)
                    if it is not None and it.data(Qt.ItemDataRole.UserRole) == lid:
                        if self.lyrics_list.currentRow() != vis_r:
                            self.lyrics_list.setCurrentRow(vis_r)
                            self.lyrics_list.scrollToItem(it)
                        break
            finally:
                self.lyrics_list.blockSignals(False)
        return lid, tid, text, li, ti

    def _tokenize_line_with_custom_slashes(
        self, raw_text: str, lang_hint: Optional[str] = None
    ) -> List[G2PToken]:
        """Auto-tokenizes plain lyric text into CJK characters & Latin words (respecting optional `/`)."""
        return auto_tokenize_lyrics(raw_text, language_hint=lang_hint)

    @staticmethod
    def _distribute_tokens_in_span(
        g2p_toks: List[G2PToken],
        line_id_prefix: str,
        start_ms: int,
        end_ms: int,
        status: str = "needs_review",
        review_reason: Optional[str] = "tap_pending",
        confidence: float = 0.5,
    ) -> List[dict]:
        """Create contiguous token dicts across [start_ms, end_ms] weighted by phoneme weight."""
        n = len(g2p_toks)
        safe_start = max(0, int(start_ms))
        safe_end = max(safe_start + n * 40, int(end_ms))
        span = max(n * 40, safe_end - safe_start)
        weights = [max(0.4, float(g.phoneme_weight)) for g in g2p_toks]
        total_w = sum(weights) or float(n)
        cursor = safe_start
        toks_out: List[dict] = []
        for idx, (g, w) in enumerate(zip(g2p_toks, weights)):
            if idx == n - 1:
                e_ms = safe_end
            else:
                remaining_min = (n - 1 - idx) * 40
                dur = max(40, int(round(span * (w / total_w))))
                e_ms = min(safe_end - remaining_min, cursor + dur)
            toks_out.append(
                {
                    "token_id": f"{line_id_prefix}_T{idx + 1}",
                    "text": g.text,
                    "ruby": g.ruby,
                    "start_ms": cursor,
                    "end_ms": max(cursor + 20, e_ms),
                    "confidence": float(confidence),
                    "status": status,
                    "lang": g.lang,
                    "sub_curves": [],
                    "review_reason": review_reason,
                }
            )
            cursor = toks_out[-1]["end_ms"]
        return toks_out

    def load_raw_lyrics_to_project(
        self,
        preserve_existing_times: bool = True,
        anchor_ms: Optional[int] = None,
    ) -> bool:
        """Load raw lyrics text (with `[男]`/`[女]`/`[合]` role prefixes and `/` splits) into project lines."""
        if self.project is None:
            return False
        raw_text = self.txt_lyrics.toPlainText().strip() if hasattr(self, "txt_lyrics") else ""
        if not raw_text:
            msg = tr(self.ui_lang, "msg_enter_lyrics_first")
            self.lbl_selection_info.setText(msg)
            self.statusBar().showMessage(msg, 4000)
            return False

        clean_lines, roles = parse_lyrics_with_roles(raw_text)
        parsed_pairs = [(txt.strip(), role) for txt, role in zip(clean_lines, roles) if txt.strip()]
        if not parsed_pairs:
            msg = tr(self.ui_lang, "msg_enter_lyrics_first")
            self.lbl_selection_info.setText(msg)
            self.statusBar().showMessage(msg, 4000)
            return False

        lang_hint = self.lang_combo.currentData() if hasattr(self, "lang_combo") else None
        old_lines = self.project.get("lines") or []
        can_preserve = bool(preserve_existing_times and len(old_lines) == len(parsed_pairs))

        cursor = max(0, int(anchor_ms)) if anchor_ms is not None else 0
        built_lines: List[dict] = []
        for l_idx, (l_text, role) in enumerate(parsed_pairs):
            g2p_toks = self._tokenize_line_with_custom_slashes(l_text, lang_hint=lang_hint)
            if not g2p_toks:
                continue
            lid = f"tap_line_{l_idx + 1}"
            if can_preserve:
                old = old_lines[l_idx]
                l_start = int(old.get("start_ms", cursor))
                l_end = max(l_start + len(g2p_toks) * 40, int(old.get("end_ms", l_start + 1200)))
                trans = old.get("translation_text")
                toks_out = self._distribute_tokens_in_span(
                    g2p_toks,
                    lid,
                    l_start,
                    l_end,
                    status="needs_review",
                    review_reason="tap_pending",
                    confidence=0.6,
                )
            else:
                line_start = cursor
                toks_out = []
                for t_idx, g in enumerate(g2p_toks):
                    s_ms = cursor
                    e_ms = cursor + 280
                    toks_out.append(
                        {
                            "token_id": f"{lid}_T{t_idx + 1}",
                            "text": g.text,
                            "ruby": g.ruby,
                            "start_ms": s_ms,
                            "end_ms": e_ms,
                            "confidence": 0.5,
                            "status": "needs_review",
                            "lang": g.lang,
                            "sub_curves": [],
                            "review_reason": "tap_pending",
                        }
                    )
                    cursor = e_ms + 20
                l_start = line_start
                l_end = toks_out[-1]["end_ms"]
                trans = None
                cursor += 250

            built_lines.append(
                {
                    "line_id": lid,
                    "role": role or "default",
                    "start_ms": l_start,
                    "end_ms": l_end,
                    "translation_text": trans,
                    "tokens": toks_out,
                }
            )

        if not built_lines:
            return False

        if self.tap_controller.state.active:
            self.tap_controller.stop_session()
            self._sync_tap_button(False)
            self.timeline_widget.set_live_tap_preview(None)

        self.project["lines"] = built_lines
        max_line_end = max(int(l["end_ms"]) for l in built_lines)
        self.project["duration_ms"] = max(int(self.project.get("duration_ms") or 0), max_line_end + 1500)
        self.timeline_widget.selected_line_id = built_lines[0]["line_id"]
        self.timeline_widget.selected_token_id = built_lines[0]["tokens"][0]["token_id"]
        self._persist_project("load_raw_lyrics")
        self._refresh_views()
        self._on_token_selected(built_lines[0]["line_id"], built_lines[0]["tokens"][0]["token_id"])
        msg = tr(self.ui_lang, "msg_loaded_lines_tap", count=len(built_lines))
        self.lbl_selection_info.setText(msg)
        self.statusBar().showMessage(msg, 4500)
        self._mw_loaded_raw[self._mw_track_key()] = self.txt_lyrics.toPlainText()
        self._mw_update_state()
        return True

    def _ensure_lines_for_tap(self) -> bool:
        if self.project is None:
            return False
        if self.project.get("lines"):
            return True
        return self.load_raw_lyrics_to_project(
            preserve_existing_times=False,
            anchor_ms=max(0, int(self._playhead_ms)),
        )

    def _sync_default_audio_output(self) -> bool:
        """Keep QAudioOutput routed to the current OS default Sound Output device (Windows & macOS)."""
        if self._is_closed or self._audio_output is None or QMediaDevices is None:
            return False
        try:
            default_dev = QMediaDevices.defaultAudioOutput()
            preference_id = getattr(self, "preferences", {}).get("audio_device", "")
            if preference_id:
                default_dev = next((dev for dev in QMediaDevices.audioOutputs()
                                    if bytes(dev.id()).hex() == preference_id), default_dev)
            if default_dev is None or default_dev.isNull():
                return False
            cur_dev = self._audio_output.device()
            cur_id = b"" if (cur_dev is None or cur_dev.isNull()) else bytes(cur_dev.id())
            new_id = bytes(default_dev.id())
            if cur_id != new_id:
                self._audio_output.setDevice(default_dev)
                self._apply_audio_mute_state()
                return True
        except Exception:
            pass
        return False

    def _apply_audio_mute_state(self) -> None:
        if self._audio_output is not None:
            try:
                # When multi-track QAudioSink mixer drives audio, mute QMediaPlayer so audio doesn't double-play.
                muted = True if getattr(self, "_use_multitrack_mixer", False) else (not self._audio_enabled)
                self._audio_output.setMuted(muted)
            except Exception:
                pass
        if getattr(self, "_audio_mixer", None) is not None and not self._audio_mixer.has_any_audible_track() and hasattr(self, "audio_meter"):
            self.audio_meter.set_levels(0.0, 0.0)
        elif not self._audio_enabled and not getattr(self, "_use_multitrack_mixer", False) and hasattr(self, "audio_meter"):
            self.audio_meter.set_levels(0.0, 0.0)

    def _reset_media_track_enables(self) -> None:
        self._video_enabled = True
        self._audio_enabled = True
        if hasattr(self, "timeline_widget"):
            self.timeline_widget.set_video_enabled(True, emit=False)
            self.timeline_widget.set_audio_enabled(True, emit=False)
        if hasattr(self, "preview_widget"):
            self.preview_widget.set_video_enabled(True)
        self._apply_audio_mute_state()

    def _on_timeline_video_enabled_changed(self, enabled: bool) -> None:
        self._video_enabled = bool(enabled)
        if hasattr(self, "preview_widget"):
            self.preview_widget.set_video_enabled(self._video_enabled)
        key = "msg_track_video_enabled" if self._video_enabled else "msg_track_video_disabled"
        self.statusBar().showMessage(tr(self.ui_lang, key), 2500)

    def _on_timeline_audio_enabled_changed(self, enabled: bool) -> None:
        self._audio_enabled = bool(enabled)
        tracks = (self.project or {}).get("audio_tracks") or []
        if tracks:
            tracks[0]["enabled"] = self._audio_enabled
            if getattr(self, "_audio_mixer", None) is not None:
                self._audio_mixer.update_track_params(tracks[0]["track_id"], enabled=self._audio_enabled)
        self._apply_audio_mute_state()
        key = "msg_track_audio_enabled" if self._audio_enabled else "msg_track_audio_disabled"
        self.statusBar().showMessage(tr(self.ui_lang, key), 2500)

    def _toggle_play(self) -> None:
        self._mw_stop_audition()
        self._is_playing = not self._is_playing
        self.btn_play.setText("")
        self.btn_play.setToolTip(f"{tr(self.ui_lang, 'btn_pause') if self._is_playing else tr(self.ui_lang, 'btn_play')} (Space)")
        self.btn_play.setIcon(make_transport_icon("pause" if self._is_playing else "play"))
        if hasattr(self, "act_play_pause"):
            self.act_play_pause.setText(tr(self.ui_lang, "btn_pause") if self._is_playing else tr(self.ui_lang, "btn_play"))
        if hasattr(self, "preview_widget"):
            self.preview_widget.set_playing(self._is_playing)
        use_mixer = bool(getattr(self, "_use_multitrack_mixer", False) and getattr(self, "_audio_mixer", None) is not None and self._audio_mixer.track_count() > 0)
        if self._is_playing:
            self._last_tick_mono = time.monotonic()
            rate = float(getattr(self, "_playback_rate", 1.0) or 1.0)
            self._sync_default_audio_output()
            self._apply_audio_mute_state()
            if use_mixer:
                self._audio_mixer.seek_ms(self._playhead_ms)
                self._audio_mixer.play()
            if self._media_player and self._playback_source_path:
                self._apply_playback_speed(rate)
                if self._pending_primary_seek_ms is None:
                    self._media_player.play()
                else:
                    self._pending_primary_resume_play = True
                if self._video_sink_owner == "bg" and self._bg_video_player is not None:
                    if self._pending_bg_seek_ms is None:
                        self._bg_video_player.play()
                    else:
                        self._pending_bg_resume_play = True
            self._sim_timer.start()
        else:
            self._sim_timer.stop()
            if getattr(self, "_audio_mixer", None) is not None:
                self._audio_mixer.pause()
            if self._media_player:
                self._media_player.pause()
            if self._bg_video_player is not None and self._video_sink_owner == "bg":
                self._bg_video_player.pause()
            if hasattr(self, "audio_meter"):
                self.audio_meter.set_levels(0.0, 0.0)

    def _update_playhead_and_loop(self, song_ms: int) -> None:
        song_ms = max(0, int(song_ms))
        tl = self.timeline_widget
        if self._is_playing and tl.auto_loop_review and tl.loop_start_ms is not None and tl.loop_end_ms is not None:
            if song_ms >= tl.loop_end_ms:
                self._seek_ms(tl.loop_start_ms)
                return

        self._playhead_ms = song_ms
        if self.tap_controller.state.active:
            lines = (self.project or {}).get("lines")
            live = self.tap_controller.live_preview_token_end(song_ms, lines=lines)
            tl.set_live_tap_preview(live)
        else:
            tl.set_live_tap_preview(None)
        self.preview_widget.set_playhead_ms(song_ms)
        tl.set_playhead_ms(song_ms)
        self._update_transport_readout()

    def _on_player_pos_changed(self, pos_ms: int) -> None:
        if self._is_playing or self._speed_switch_in_progress or self._pending_primary_seek_ms is not None:
            return
        song_ms = int(round(int(pos_ms) * self._active_stretch_rate))
        if self._primary_seek_guard_ms is not None:
            if time.monotonic() < self._primary_seek_guard_until and abs(song_ms - self._primary_seek_guard_ms) > 1500:
                return
            self._primary_seek_guard_ms = None
        self._update_playhead_and_loop(song_ms)

    def _on_sim_tick(self) -> None:
        if self._in_sim_tick:
            return
        self._in_sim_tick = True
        try:
            if self.sender() is self._sim_timer and not self._is_playing:
                self._sim_timer.stop()
                return
            now = time.monotonic()
            dt_wall_ms = int(round((now - self._last_tick_mono) * 1000.0))
            self._last_tick_mono = now
            rate = float(getattr(self, "_playback_rate", 1.0) or 1.0)
            step_ms = max(1, int(round(max(16, min(80, dt_wall_ms)) * rate)))

            mixer_playing = (
                bool(getattr(self, "_use_multitrack_mixer", False))
                and getattr(self, "_audio_mixer", None) is not None
                and self._audio_mixer.is_playing()
                and self._audio_mixer.track_count() > 0
            )
            player_playing = (
                HAS_MULTIMEDIA
                and not self._speed_switch_in_progress
                and self._pending_primary_seek_ms is None
                and self._media_player is not None
                and bool(self._playback_source_path)
                and self._media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
                and int(self._media_player.duration() or 0) > 0
            )
            if mixer_playing:
                mixer_ms = int(self._audio_mixer.position_ms())
                if abs(mixer_ms - self._playhead_ms) > 90:
                    next_ms = mixer_ms
                else:
                    next_ms = max(self._playhead_ms, min(mixer_ms + 60, self._playhead_ms + step_ms))
                if (
                    self._pending_bg_seek_ms is None
                    and self._video_sink_owner == "bg"
                    and self._bg_video_player is not None
                    and self._bg_video_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
                ):
                    bg_pos = int(self._bg_video_player.position())
                    if abs(bg_pos - next_ms) > 160:
                        self._bg_video_player.setPosition(next_ms)
                elif (
                    self._pending_primary_seek_ms is None
                    and self._video_sink_owner == "primary"
                    and self._media_player is not None
                    and bool(self._playback_source_path)
                    and self._media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
                ):
                    mp_song_ms = int(round(int(self._media_player.position()) * self._active_stretch_rate))
                    if abs(mp_song_ms - next_ms) > 160:
                        self._media_player.setPosition(int(round(next_ms / max(0.25, self._active_stretch_rate))))
            elif player_playing:
                player_song_ms = int(round(int(self._media_player.position()) * self._active_stretch_rate))
                guard_active = False
                if self._primary_seek_guard_ms is not None:
                    if now < self._primary_seek_guard_until:
                        if abs(player_song_ms - self._playhead_ms) <= 1500:
                            self._primary_seek_guard_ms = None
                        else:
                            guard_active = True
                            if (
                                player_song_ms < 400
                                and self._playhead_ms >= 500
                                and not self._primary_seek_retry_done
                            ):
                                self._media_player.setPosition(
                                    int(round(self._playhead_ms / max(0.25, self._active_stretch_rate)))
                                )
                                self._primary_seek_retry_done = True
                    else:
                        self._primary_seek_guard_ms = None

                if guard_active:
                    next_ms = self._playhead_ms + step_ms
                elif abs(player_song_ms - self._playhead_ms) > 90:
                    next_ms = player_song_ms
                else:
                    next_ms = max(self._playhead_ms, min(player_song_ms + 60, self._playhead_ms + step_ms))
                if (
                    self._pending_bg_seek_ms is None
                    and self._video_sink_owner == "bg"
                    and self._bg_video_player is not None
                    and self._bg_video_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
                ):
                    bg_pos = int(self._bg_video_player.position())
                    if self._bg_seek_guard_ms is not None and now < self._bg_seek_guard_until:
                        if abs(bg_pos - next_ms) <= 1500:
                            self._bg_seek_guard_ms = None
                        elif bg_pos < 400 and next_ms >= 500 and not self._bg_seek_retry_done:
                            self._bg_video_player.setPosition(next_ms)
                            self._bg_seek_retry_done = True
                    else:
                        self._bg_seek_guard_ms = None
                        if abs(bg_pos - next_ms) > 260:
                            self._bg_video_player.setPosition(next_ms)
            elif self._speed_switch_in_progress or (
                self._is_playing
                and self._pending_primary_seek_ms is not None
                and self._media_player is not None
                and self._media_player.mediaStatus() == QMediaPlayer.MediaStatus.LoadingMedia
            ):
                next_ms = self._playhead_ms
            else:
                next_ms = self._playhead_ms + step_ms

            line_max = max((int(l.get("end_ms", 0) or 0) for l in (self.project or {}).get("lines", [])), default=0)
            max_ms = max(int((self.project or {}).get("duration_ms", 0) or 0), line_max, 15000)
            tl = self.timeline_widget
            if tl.auto_loop_review and tl.loop_start_ms is not None and tl.loop_end_ms is not None:
                if next_ms >= tl.loop_end_ms:
                    self._seek_ms(tl.loop_start_ms)
                    return
            if next_ms >= max_ms:
                self._playhead_ms = 0
                self._is_playing = False
                if hasattr(self, "preview_widget"):
                    self.preview_widget.set_playing(False)
                self.btn_play.setText("")
                self.btn_play.setToolTip(f"{tr(self.ui_lang, 'btn_play')} (Space)")
                self.btn_play.setIcon(make_transport_icon("play"))
                if hasattr(self, "act_play_pause"):
                    self.act_play_pause.setText(tr(self.ui_lang, "btn_play"))
                self._sim_timer.stop()
                if getattr(self, "_audio_mixer", None) is not None:
                    self._audio_mixer.stop()
                self._safe_stop_player(self._media_player, detach_sink=False)
                self._safe_stop_player(self._bg_video_player, detach_sink=False)
                if self.tap_controller.state.active:
                    self._sync_tap_button(False)
                    self._toggle_tap_mode(False)
                self.preview_widget.set_playhead_ms(0)
                tl.set_playhead_ms(0)
                self._update_transport_readout()
                return
            self._update_playhead_and_loop(next_ms)
        finally:
            self._in_sim_tick = False

    def _apply_player_seek_position(self) -> None:
        if not (self._media_player and self._playback_source_path):
            return
        player_ms = int(round(self._playhead_ms / max(0.25, self._active_stretch_rate)))
        self._media_player.setPosition(player_ms)
        if self._video_sink_owner == "bg" and self._bg_video_player is not None:
            self._bg_video_player.setPosition(self._playhead_ms)
        self._last_seek_audio_ts = time.monotonic()
        self._pending_coalesced_seek = False

    def _flush_coalesced_seek(self) -> None:
        if self._pending_coalesced_seek:
            self._apply_player_seek_position()

    def _seek_ms(self, ms: int) -> None:
        if getattr(self, "_export_in_progress", False):
            return
        self._playhead_ms = max(0, int(ms))
        if getattr(self, "_audio_mixer", None) is not None and getattr(self, "_use_multitrack_mixer", False):
            self._audio_mixer.seek_ms(self._playhead_ms)
        if self._media_player and self._playback_source_path:
            now = time.monotonic()
            elapsed = now - self._last_seek_audio_ts
            min_interval = 0.12
            if elapsed >= min_interval:
                self._seek_coalesce_timer.stop()
                self._apply_player_seek_position()
            else:
                # Coalesce rapid scrub/step seeks so FFmpeg H.264 decoder finishes GOP flush cleanly.
                self._pending_coalesced_seek = True
                remaining_ms = max(25, int(round((min_interval - elapsed) * 1000)))
                if not self._seek_coalesce_timer.isActive():
                    self._seek_coalesce_timer.start(remaining_ms)
        self.preview_widget.set_playhead_ms(self._playhead_ms)
        self.timeline_widget.set_playhead_ms(self._playhead_ms)
        self._update_transport_readout()

    def set_playback_speed(self, rate: float, *, apply_audio: bool = True) -> None:
        clamped = round(max(0.5, min(1.5, float(rate or 1.0))), 2)
        self._playback_rate = clamped
        slider_val = int(round(clamped * 100))
        label_txt = f"{clamped:.2f}x"
        is_modified = abs(clamped - 1.0) >= 0.01

        if hasattr(self, "speed_slider"):
            self.speed_slider.blockSignals(True)
            self.speed_slider.setValue(slider_val)
            self.speed_slider.blockSignals(False)
        if hasattr(self, "menu_speed_slider"):
            self.menu_speed_slider.blockSignals(True)
            self.menu_speed_slider.setValue(slider_val)
            self.menu_speed_slider.blockSignals(False)
        if hasattr(self, "btn_speed_value"):
            self.btn_speed_value.setText(label_txt)
            if bool(self.btn_speed_value.property("speedModified")) != is_modified:
                self.btn_speed_value.setProperty("speedModified", is_modified)
                self.btn_speed_value.style().unpolish(self.btn_speed_value)
                self.btn_speed_value.style().polish(self.btn_speed_value)
        if hasattr(self, "lbl_menu_speed_val"):
            self.lbl_menu_speed_val.setText(label_txt)

        if hasattr(self, "speed_combo"):
            self.speed_combo.blockSignals(True)
            for idx in range(self.speed_combo.count()):
                data = self.speed_combo.itemData(idx)
                if data is not None and abs(float(data) - clamped) < 0.005:
                    self.speed_combo.setCurrentIndex(idx)
                    break
            self.speed_combo.blockSignals(False)

        if hasattr(self, "_speed_actions") and hasattr(self, "_speed_action_group"):
            self._speed_action_group.setExclusive(False)
            for r_key, act in self._speed_actions.items():
                act.blockSignals(True)
                act.setChecked(abs(r_key - clamped) < 0.005)
                act.blockSignals(False)
            self._speed_action_group.setExclusive(True)

        self.tap_controller.set_speed_rate(clamped)
        if apply_audio:
            self._apply_playback_speed(clamped)

    def _on_speed_slider_changed(self, value: int) -> None:
        rate = round(max(50, min(150, int(value))) / 100.0, 2)
        apply_now = not self.speed_slider.isSliderDown()
        self.set_playback_speed(rate, apply_audio=apply_now)

    def _on_menu_speed_slider_changed(self, value: int) -> None:
        rate = round(max(50, min(150, int(value))) / 100.0, 2)
        apply_now = not self.menu_speed_slider.isSliderDown()
        self.set_playback_speed(rate, apply_audio=apply_now)

    def _on_speed_slider_released(self) -> None:
        self._apply_playback_speed(self._playback_rate)

    def _on_speed_changed(self) -> None:
        rate = float(self.speed_combo.currentData() or 1.0)
        self.set_playback_speed(rate, apply_audio=True)

    def _on_beat_grid_toggled(self, checked: bool) -> None:
        self.timeline_widget.set_beat_grid(
            self.timeline_widget.detected_bpm,
            self.timeline_widget.beat_times_ms,
            show_grid=checked,
        )

    def _on_snap_beat_toggled(self, checked: bool) -> None:
        self.timeline_widget.set_beat_grid(
            self.timeline_widget.detected_bpm,
            self.timeline_widget.beat_times_ms,
            snap_to_grid=checked,
        )

    def _on_auto_loop_toggled(self, checked: bool) -> None:
        self.timeline_widget.auto_loop_review = bool(checked)
        if not checked:
            self.timeline_widget.clear_audition_loop()

    def _on_tap_mode_combo_changed(self) -> None:
        mode = self.tap_mode_combo.currentData() or "hold_release"
        self.tap_controller.set_tap_mode(mode)
        if hasattr(self, "tap_mode_visible_combo"):
            v_idx = self.tap_mode_visible_combo.findData(mode)
            if v_idx >= 0 and self.tap_mode_visible_combo.currentIndex() != v_idx:
                self.tap_mode_visible_combo.blockSignals(True)
                self.tap_mode_visible_combo.setCurrentIndex(v_idx)
                self.tap_mode_visible_combo.blockSignals(False)
        mode_name = self.tap_mode_combo.currentText()
        self.lbl_selection_info.setText(tr(self.ui_lang, "msg_tap_mode_changed", mode=mode_name))
        self._refresh_teleprompter_bar()

    def _on_visible_tap_mode_changed(self) -> None:
        if not hasattr(self, "tap_mode_visible_combo"):
            return
        mode = self.tap_mode_visible_combo.currentData() or "hold_release"
        idx = self.tap_mode_combo.findData(mode)
        if idx >= 0 and self.tap_mode_combo.currentIndex() != idx:
            self.tap_mode_combo.setCurrentIndex(idx)
        else:
            self._on_tap_mode_combo_changed()

    def _on_ai_auto_link_line_toggled(self, checked: bool) -> None:
        enabled = bool(checked)
        self._ai_auto_link_line = enabled
        if hasattr(self, "lbl_selection_info"):
            self.lbl_selection_info.setText(
                tr(self.ui_lang, "msg_ai_auto_link_on" if enabled else "msg_ai_auto_link_off")
            )

    def _on_auto_link_line_toggled(self, checked: bool) -> None:
        enabled = bool(checked)
        self.tap_controller.set_auto_link_line(enabled)
        if (
            not enabled
            and self.project
            and self.tap_controller.state.active
            and self.tap_controller.state.tap_mode == "hold_release"
            and self.tap_controller.state.holding_start_ms is not None
        ):
            self.tap_controller.tap_rest_or_end(self._playhead_ms, self.project.get("lines", []))
            self.timeline_widget.set_live_tap_preview(None)
            if not self.tap_controller.state.active:
                self._commit_tap_session()
                self._sync_tap_button(False)
            else:
                self._sync_tap_selection()
        if hasattr(self, "lbl_selection_info"):
            self.lbl_selection_info.setText(
                tr(self.ui_lang, "msg_auto_link_on" if enabled else "msg_auto_link_off")
            )
        self._refresh_teleprompter_bar()
        if self.project:
            self._refresh_views_fast()

    def _refresh_teleprompter_bar(self) -> None:
        if not hasattr(self, "teleprompter_tokens_layout"):
            return
        state = self.tap_controller.state
        if hasattr(self, "tap_mode_visible_combo"):
            v_idx = self.tap_mode_visible_combo.findData(state.tap_mode)
            if v_idx >= 0 and self.tap_mode_visible_combo.currentIndex() != v_idx:
                self.tap_mode_visible_combo.blockSignals(True)
                self.tap_mode_visible_combo.setCurrentIndex(v_idx)
                self.tap_mode_visible_combo.blockSignals(False)

        lines = (self.project or {}).get("lines", [])
        self._pm_sync_timing_visibility()

        if not lines:
            self.preview_widget.set_recording_target(None)
            self.lbl_teleprompter_status.setText(tr(self.ui_lang, "teleprompter_idle"))
            self.lbl_teleprompter_next_line.setText("")
            self._pm_timing_badges()
            sig: tuple = ("empty", self.ui_lang)
            if sig != self._teleprompter_render_sig:
                self._teleprompter_render_sig = sig
                while self.teleprompter_tokens_layout.count() > 0:
                    item = self.teleprompter_tokens_layout.takeAt(0)
                    w = item.widget()
                    if w is not None:
                        w.deleteLater()
                self._teleprompter_token_buttons.clear()
                self.teleprompter_tokens_layout.addStretch()
            return

        if self._tap_countdown_active and lines:
            pending = self._tap_countdown_pending or {}
            cur_li = min(max(0, int(pending.get("line_idx", 0))), len(lines) - 1)
            toks = lines[cur_li].get("tokens", [])
            cur_ti = min(max(0, int(pending.get("tok_idx", 0))), max(0, len(toks) - 1)) if toks else 0
            tok_text = str(toks[cur_ti].get("text", "")) if 0 <= cur_ti < len(toks) else ""
            self.preview_widget.set_recording_target((cur_li, cur_ti, None))
            self.lbl_teleprompter_status.setText(
                tr(
                    self.ui_lang,
                    "tap_cd_teleprompter",
                    sec=max(1, int(self._tap_countdown_remaining)),
                    line=cur_li + 1,
                    total=len(lines),
                    tok=tok_text,
                )
            )
            self.lbl_teleprompter_next_line.setText("")
            self._pm_timing_badges(cur_li, lines, toks)
            return

        if state.active and 0 <= state.line_index < len(lines):
            cur_li = state.line_index
            toks = lines[cur_li].get("tokens", [])
            cur_ti = min(max(0, state.token_index), max(0, len(toks) - 1)) if toks else 0
            open_start = state.holding_start_ms
            is_holding = open_start is not None
            self.preview_widget.set_recording_target((cur_li, cur_ti, open_start))
        else:
            self.preview_widget.set_recording_target(None)
            is_holding = False
            open_start = None
            pos = self.timeline_widget._find_selected_indices()
            if pos and 0 <= pos[0] < len(lines):
                cur_li, cur_ti = pos
            else:
                cur_li, cur_ti = 0, 0
                for li_idx, ln in enumerate(lines):
                    if int(ln.get("end_ms", 0)) >= self._playhead_ms:
                        cur_li = li_idx
                        for ti_idx, tk in enumerate(ln.get("tokens", [])):
                            if int(tk.get("end_ms", 0)) >= self._playhead_ms:
                                cur_ti = ti_idx
                                break
                        break
            toks = lines[cur_li].get("tokens", [])
            if toks:
                cur_ti = min(max(0, cur_ti), len(toks) - 1)
            else:
                cur_ti = 0

        self._pm_timing_badges(cur_li, lines, toks)
        tok_text = str(toks[cur_ti].get("text", "")) if 0 <= cur_ti < len(toks) else ""
        role = lines[cur_li].get("role", "default")
        role_badge = ""
        if role in ("male", "female", "chorus"):
            role_badge = f" [{tr(self.ui_lang, f'role_short_{role}')}]"

        if state.active:
            if is_holding:
                rec_fmt_key = "teleprompter_rec_fmt"
                if state.tap_mode == "hold_release" and state.auto_link_line:
                    is_last_tok = bool(toks) and cur_ti >= len(toks) - 1
                    rec_fmt_key = "teleprompter_rec_last_fmt" if is_last_tok else "teleprompter_rec_link_fmt"
                self.lbl_teleprompter_status.setText(
                    tr(
                        self.ui_lang,
                        rec_fmt_key,
                        line=cur_li + 1,
                        total=len(lines),
                        role=role_badge,
                        tok=tok_text,
                        start=open_start,
                    )
                )
            else:
                self.lbl_teleprompter_status.setText(
                    tr(
                        self.ui_lang,
                        "teleprompter_ready_fmt",
                        line=cur_li + 1,
                        total=len(lines),
                        role=role_badge,
                        tok=tok_text,
                        idx=cur_ti + 1,
                    )
                )
        else:
            verified_cnt = sum(1 for t in toks if t.get("status") == "verified")
            self.lbl_teleprompter_status.setText(
                tr(
                    self.ui_lang,
                    "teleprompter_status_fmt",
                    line=cur_li + 1,
                    total=len(lines),
                    role=role_badge,
                    ok=verified_cnt,
                    cnt=len(toks),
                )
            )

        if cur_li + 1 < len(lines):
            next_txt = "".join(str(t.get("text", "")) for t in lines[cur_li + 1].get("tokens", []))
            self.lbl_teleprompter_next_line.setText(
                tr(self.ui_lang, "teleprompter_next_fmt", text=f"L{cur_li + 2}: {next_txt}")
            )
        else:
            self.lbl_teleprompter_next_line.setText(tr(self.ui_lang, "teleprompter_next_end"))

        sig = (
            "lines",
            self.ui_lang,
            cur_li,
            cur_ti,
            bool(state.active),
            bool(is_holding),
            tuple((t.get("token_id"), t.get("text"), t.get("status"), t.get("confidence"), t.get("start_ms"), t.get("end_ms")) for t in toks),
        )
        if sig != self._teleprompter_render_sig:
            self._teleprompter_render_sig = sig
            while self.teleprompter_tokens_layout.count() > 0:
                item = self.teleprompter_tokens_layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()
            self._teleprompter_token_buttons.clear()
            active_btn: Optional[QPushButton] = None
            for idx_t, tok in enumerate(toks):
                btn = QPushButton(str(tok.get("text", "")))
                btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                status = str(tok.get("status", "verified"))
                conf = float(tok.get("confidence", 1.0))
                if idx_t == cur_ti and is_holding:
                    btn.setObjectName("TpTokenHolding")
                elif idx_t == cur_ti:
                    btn.setObjectName("TpTokenActive")
                elif status == "low_confidence":
                    btn.setObjectName("TpTokenLowConf")
                elif status == "needs_review":
                    btn.setObjectName("TpTokenNeedsReview")
                elif idx_t < cur_ti or status == "verified":
                    btn.setObjectName("TpTokenVerified")
                else:
                    btn.setObjectName("TpTokenPending")
                btn.setToolTip(
                    f"{tok.get('start_ms', 0)}ms ~ {tok.get('end_ms', 0)}ms · conf {conf:.2f} ({status})"
                )
                btn.clicked.connect(
                    lambda _=False, li_arg=cur_li, ti_arg=idx_t: self._on_teleprompter_token_clicked(li_arg, ti_arg)
                )
                self.teleprompter_tokens_layout.addWidget(btn)
                self._teleprompter_token_buttons.append(btn)
                if idx_t == cur_ti:
                    active_btn = btn
            self.teleprompter_tokens_layout.addStretch()
            if active_btn is not None:
                self.teleprompter_tokens_scroll.ensureWidgetVisible(active_btn, 40, 0)

    def _on_teleprompter_token_clicked(self, line_idx: int, tok_idx: int) -> None:
        if not self.project or not self.project.get("lines"):
            return
        lines = self.project["lines"]
        if not (0 <= line_idx < len(lines)):
            return
        toks = lines[line_idx].get("tokens", [])
        if not (0 <= tok_idx < len(toks)):
            return
        tok = toks[tok_idx]
        lid = str(lines[line_idx]["line_id"])
        tid = str(tok["token_id"])
        if self.tap_controller.state.active:
            self.tap_controller.jump_to_target(line_idx, tok_idx, lines)
            self.timeline_widget.set_live_tap_preview(None)
            self._sync_tap_selection()
            if not self._is_playing:
                self._seek_ms(int(tok.get("start_ms", 0)))
            self._refresh_views_fast()
            msg = tr(
                self.ui_lang,
                "msg_tp_jumped",
                line=line_idx + 1,
                tok=tok_idx + 1,
                text=tok.get("text", ""),
            )
            self.lbl_selection_info.setText(msg)
            return

        self.timeline_widget.selected_line_id = lid
        self.timeline_widget.selected_token_id = tid
        self._seek_ms(int(tok.get("start_ms", 0)))
        self._on_token_selected(lid, tid)
        self._refresh_views_fast()

    def _on_tap_rest_or_end(self) -> None:
        if not self.project or not self.project.get("lines"):
            return
        lines = self.project["lines"]
        if not self.tap_controller.state.active:
            self._start_line_tap_with_lead_in()
            return
        res = self.tap_controller.tap_rest_or_end(self._playhead_ms, lines)
        self.timeline_widget.set_live_tap_preview(None)
        if res is None:
            self._refresh_views_fast()
            return
        if not self.tap_controller.state.active:
            self._commit_tap_session()
            self._sync_tap_button(False)
            self._refresh_teleprompter_bar()
        else:
            _, _, tok_text, li, _ = self._sync_tap_selection()
            self.lbl_selection_info.setText(
                tr(self.ui_lang, "msg_tap_rest", ms=self._playhead_ms, line=li + 1, text=tok_text)
            )
            self._refresh_views_fast()

    def _on_tap_step_back(self) -> None:
        if not self.project or not self.project.get("lines"):
            return
        lines = self.project["lines"]
        if not self.tap_controller.state.active:
            pos = self.timeline_widget._find_selected_indices()
            li, ti = pos if pos else (0, 0)
            if ti > 0:
                ti -= 1
            elif li > 0:
                li -= 1
                ti = max(0, len(lines[li].get("tokens", [])) - 1)
            toks = lines[li].get("tokens", [])
            if toks:
                self.timeline_widget.selected_line_id = lines[li]["line_id"]
                self.timeline_widget.selected_token_id = toks[ti]["token_id"]
                self._seek_ms(int(toks[ti].get("start_ms", 0)))
                self._on_token_selected(lines[li]["line_id"], toks[ti]["token_id"])
            return

        rewind_ms = self.tap_controller.step_back_token(lines, lead_in_ms=1200)
        self.timeline_widget.set_live_tap_preview(None)
        _, _, tok_text, li, ti = self._sync_tap_selection()
        if rewind_ms is not None:
            self._seek_ms(rewind_ms)
        self.lbl_selection_info.setText(
            tr(
                self.ui_lang,
                "msg_tap_step_back",
                line=li + 1,
                tok=ti + 1,
                text=tok_text,
                ms=self._playhead_ms,
            )
        )
        self._refresh_views_fast()

    def _sync_tap_button(self, checked: bool) -> None:
        self.btn_tap_mode.blockSignals(True)
        self.btn_tap_mode.setChecked(checked)
        self.btn_tap_mode.blockSignals(False)
        self._pm_update_timing_controls()

    def _commit_tap_session(self) -> None:
        if not self.project:
            return
        recorded_line_ids = list(self.tap_controller.state.session_recorded_timings.keys())
        if self.db is not None and self.tap_controller.state.session_recorded_timings:
            self._sync_project_to_db_quietly()
            committed = self.tap_controller.commit_session_to_db(self.db)
            if committed is not None:
                self.project = committed
                if self._auto_link_subtitle_sync and recorded_line_ids:
                    self._auto_propagate_lines_to_linked_tracks(recorded_line_ids)
                self._refresh_views()
                return
        if self._auto_link_subtitle_sync and recorded_line_ids:
            self._auto_propagate_lines_to_linked_tracks(recorded_line_ids, persist=False)
        self._persist_project("tap_to_sync_session")
        self._refresh_views()

    def _on_tap_countdown_toggled(self, checked: bool) -> None:
        enabled = bool(checked)
        self._tap_countdown_enabled = enabled
        if not enabled and self._tap_countdown_active:
            self._finish_tap_countdown_now()
        if hasattr(self, "lbl_selection_info"):
            self.lbl_selection_info.setText(
                tr(self.ui_lang, "msg_tap_countdown_on" if enabled else "msg_tap_countdown_off")
            )

    def _begin_tap_session_now(self, pending: dict) -> None:
        if not self.project or not self.project.get("lines"):
            self._sync_tap_button(False)
            return
        lines = self.project["lines"]
        kind = pending.get("kind", "full")
        self.tap_controller.set_tap_mode(self.tap_mode_combo.currentData() or "hold_release")
        self._sync_tap_button(True)
        if kind == "line":
            line_idx = max(0, min(len(lines) - 1, int(pending.get("line_idx", 0))))
            lead_ms = self.tap_controller.start_line_session(
                line_idx, lines, lead_in_ms=int(pending.get("lead_in_ms", 1500)), single_line_only=True
            )
            self._sync_tap_selection()
            self.timeline_widget.clear_audition_loop()
            self._seek_ms(lead_ms)
            self._refresh_teleprompter_bar()
            if not self._is_playing:
                self._toggle_play()
            self.lbl_selection_info.setText(
                tr(self.ui_lang, "msg_tap_lead_in", ms=lead_ms, line=line_idx + 1)
            )
        else:
            line_idx = max(0, min(len(lines) - 1, int(pending.get("line_idx", 0))))
            tok_idx = max(0, int(pending.get("tok_idx", 0)))
            self.tap_controller.start_session(line_idx, tok_idx, single_line_only=False)
            _, _, tok_text, li, _ = self._sync_tap_selection()
            self.lbl_selection_info.setText(
                tr(self.ui_lang, "msg_tap_ready", line=li + 1, text=tok_text)
            )
            self._refresh_teleprompter_bar()
            if not self._is_playing:
                self._toggle_play()
            else:
                self._refresh_views_fast()

    def _start_tap_countdown(self, pending: dict) -> None:
        if not self.project or not self.project.get("lines"):
            self._sync_tap_button(False)
            return
        if self._is_playing:
            self._pause_playback()
        lines = self.project["lines"]
        li = max(0, min(len(lines) - 1, int(pending.get("line_idx", 0))))
        toks = lines[li].get("tokens", [])
        ti = min(max(0, int(pending.get("tok_idx", 0))), max(0, len(toks) - 1)) if toks else 0
        tok_text = str(toks[ti].get("text", "")) if 0 <= ti < len(toks) else ""
        if "seek_ms" in pending and pending["seek_ms"] is not None:
            self.timeline_widget.clear_audition_loop()
            self._seek_ms(int(pending["seek_ms"]))
        self.timeline_widget.selected_line_id = lines[li].get("line_id")
        if 0 <= ti < len(toks):
            self.timeline_widget.selected_token_id = toks[ti].get("token_id")
        self._tap_countdown_pending = dict(pending)
        self._tap_countdown_remaining = 3
        self._tap_countdown_active = True
        self._sync_tap_button(True)
        self.preview_widget.set_tap_countdown(3, tok_text, li + 1)
        self._refresh_teleprompter_bar()
        self.lbl_selection_info.setText(
            tr(self.ui_lang, "tap_cd_teleprompter", sec=3, line=li + 1, total=len(lines), tok=tok_text)
        )
        self._tap_countdown_timer.start(1000)

    def _on_tap_countdown_tick(self) -> None:
        if not self._tap_countdown_active:
            self._tap_countdown_timer.stop()
            return
        self._tap_countdown_remaining -= 1
        if self._tap_countdown_remaining <= 0:
            self._finish_tap_countdown_now()
            return
        pending = self._tap_countdown_pending or {}
        lines = (self.project or {}).get("lines", [])
        if lines:
            li = max(0, min(len(lines) - 1, int(pending.get("line_idx", 0))))
            toks = lines[li].get("tokens", [])
            ti = min(max(0, int(pending.get("tok_idx", 0))), max(0, len(toks) - 1)) if toks else 0
            tok_text = str(toks[ti].get("text", "")) if 0 <= ti < len(toks) else ""
        else:
            li, tok_text = 0, ""
        self.preview_widget.set_tap_countdown(self._tap_countdown_remaining, tok_text, li + 1)
        self._refresh_teleprompter_bar()
        self.lbl_selection_info.setText(
            tr(
                self.ui_lang,
                "tap_cd_teleprompter",
                sec=self._tap_countdown_remaining,
                line=li + 1,
                total=max(1, len(lines)),
                tok=tok_text,
            )
        )

    def _finish_tap_countdown_now(self) -> None:
        self._tap_countdown_timer.stop()
        pending = self._tap_countdown_pending or {"kind": "full", "line_idx": 0, "tok_idx": 0}
        self._tap_countdown_pending = None
        self._tap_countdown_active = False
        self._tap_countdown_remaining = 0
        self.preview_widget.set_tap_countdown(None)
        self._begin_tap_session_now(pending)

    def _cancel_tap_countdown(self, notify: bool = True) -> None:
        self._tap_countdown_timer.stop()
        self._tap_countdown_active = False
        self._tap_countdown_remaining = 0
        self._tap_countdown_pending = None
        self.preview_widget.set_tap_countdown(None)
        self._sync_tap_button(False)
        self._refresh_teleprompter_bar()
        if notify and hasattr(self, "lbl_selection_info"):
            self.lbl_selection_info.setText(tr(self.ui_lang, "msg_tap_countdown_cancel"))

    def _toggle_tap_mode(self, checked: bool) -> None:
        if checked:
            if self._tap_countdown_active:
                return
            if not self._ensure_lines_for_tap():
                self._sync_tap_button(False)
                return
            lines = self.project["lines"]
            line_idx, tok_idx = 0, 0
            pos = self.timeline_widget._find_selected_indices()
            if pos:
                line_idx, tok_idx = pos
            else:
                for li, line in enumerate(lines):
                    if int(line["end_ms"]) >= self._playhead_ms:
                        line_idx = li
                        for ti, tok in enumerate(line.get("tokens", [])):
                            if int(tok["end_ms"]) >= self._playhead_ms:
                                tok_idx = ti
                                break
                        break
            pending = {"kind": "full", "line_idx": line_idx, "tok_idx": tok_idx}
            if self._tap_countdown_enabled:
                self._start_tap_countdown(pending)
            else:
                self._begin_tap_session_now(pending)
        else:
            if self._tap_countdown_active:
                self._cancel_tap_countdown(notify=True)
                return
            if self.project:
                if (
                    self.tap_controller.state.tap_mode == "hold_release"
                    and self.tap_controller.state.holding_start_ms is not None
                ):
                    self.tap_controller.tap_up(self._playhead_ms, self.project["lines"])
                elif self.tap_controller.state.tap_mode == "rhythmic_beat":
                    self.tap_controller.finish_rhythmic_line(self._playhead_ms, self.project["lines"])
            self.tap_controller.stop_session()
            self.timeline_widget.set_live_tap_preview(None)
            self._commit_tap_session()
            self._refresh_teleprompter_bar()

    def _start_line_tap_with_lead_in(self) -> None:
        if not self._ensure_lines_for_tap():
            return
        lines = self.project["lines"]
        pos = self.timeline_widget._find_selected_indices()
        line_idx = pos[0] if pos else 0
        if pos is None:
            for idx, line in enumerate(lines):
                if int(line["start_ms"]) <= self._playhead_ms <= int(line["end_ms"]):
                    line_idx = idx
                    break
        lead_ms = max(0, int(lines[line_idx]["start_ms"]) - 1500)
        pending = {
            "kind": "line",
            "line_idx": line_idx,
            "tok_idx": 0,
            "lead_in_ms": 1500,
            "seek_ms": lead_ms,
        }
        if self._tap_countdown_enabled:
            self._start_tap_countdown(pending)
        else:
            self._begin_tap_session_now(pending)

    def _tap_time_ms(self) -> int:
        return max(0, int(self._playhead_ms) - int(getattr(self, "preferences", {}).get("tap_latency_ms", 0)))

    def _on_tap_press(self) -> None:
        if self._tap_countdown_active:
            self._finish_tap_countdown_now()
            return
        if not self._ensure_lines_for_tap():
            return
        lines = self.project["lines"]
        if not self.tap_controller.state.active:
            self._sync_tap_button(True)
            pos = self.timeline_widget._find_selected_indices()
            li, ti = pos if pos else (0, 0)
            if pos is None:
                for idx, line in enumerate(lines):
                    if int(line["end_ms"]) >= self._playhead_ms:
                        li = idx
                        break
            self.tap_controller.set_tap_mode(self.tap_mode_combo.currentData() or "hold_release")
            self.tap_controller.start_session(li, ti, single_line_only=False)
        if not self._is_playing:
            self._toggle_play()

        if self.tap_controller.state.tap_mode == "rhythmic_beat":
            res = self.tap_controller.tap_beat_step(self._tap_time_ms(), lines)
            if not self.tap_controller.state.active:
                self._commit_tap_session()
                self._sync_tap_button(False)
                self.timeline_widget.set_live_tap_preview(None)
                self._refresh_teleprompter_bar()
            elif res:
                _, _, tok_text, li, _ = self._sync_tap_selection()
                self.timeline_widget.set_live_tap_preview(
                    self.tap_controller.live_preview_token_end(self._tap_time_ms(), lines=lines)
                )
                act = res.get("action")
                if act == "finish_line":
                    msg = tr(self.ui_lang, "msg_tap_finish_line", line=li, next_line=li + 1, text=tok_text)
                elif act == "start_token":
                    msg = tr(self.ui_lang, "msg_tap_started", line=li + 1, text=tok_text, ms=self._playhead_ms)
                else:
                    msg = tr(self.ui_lang, "msg_tap_next", line=li + 1, text=tok_text)
                self.lbl_selection_info.setText(msg)
                self._refresh_views_fast()
            return

        if self.tap_controller.state.auto_link_line:
            res = self.tap_controller.tap_auto_link_press(self._tap_time_ms(), lines)
            if not self.tap_controller.state.active:
                self._commit_tap_session()
                self._sync_tap_button(False)
                self.timeline_widget.set_live_tap_preview(None)
                self._refresh_teleprompter_bar()
                return
            if res is None:
                return
            if res.get("action") == "finish_line":
                self.timeline_widget.set_live_tap_preview(None)
                _, _, tok_text, li, _ = self._sync_tap_selection()
                self.lbl_selection_info.setText(
                    tr(self.ui_lang, "msg_tap_finish_line", line=li, next_line=li + 1, text=tok_text)
                )
                self._refresh_views_fast()
                return
            _, _, tok_text, li, _ = self._sync_tap_selection()
            self.timeline_widget.set_live_tap_preview(
                self.tap_controller.live_preview_token_end(self._tap_time_ms(), lines=lines)
            )
            msg_key = "msg_tap_rec_last" if res.get("is_last_in_line") else "msg_tap_rec_link"
            self.lbl_selection_info.setText(tr(self.ui_lang, msg_key, line=li + 1, text=tok_text))
            self._refresh_views_fast()
            return

        self.tap_controller.tap_down(self._tap_time_ms(), lines)
        _, _, tok_text, li, _ = self._sync_tap_selection()
        self.timeline_widget.set_live_tap_preview(
            self.tap_controller.live_preview_token_end(self._tap_time_ms(), lines=lines)
        )
        self.lbl_selection_info.setText(tr(self.ui_lang, "msg_tap_rec", line=li + 1, text=tok_text))
        self._refresh_views_fast()

    def _on_tap_release(self) -> None:
        if (
            not self.project
            or not self.tap_controller.state.active
            or self.tap_controller.state.tap_mode != "hold_release"
        ):
            return
        lines = self.project["lines"]
        target = self.tap_controller.current_target_ids(lines)
        rec_tok_text = target[2] if target else ""
        if self.tap_controller.state.auto_link_line:
            updated = self.tap_controller.tap_auto_link_release(self._tap_time_ms(), lines)
            if updated is None:
                return
            self.timeline_widget.set_live_tap_preview(None)
            if not self.tap_controller.state.active:
                self._commit_tap_session()
                self._sync_tap_button(False)
                self._refresh_teleprompter_bar()
            else:
                _, _, tok_text, li, _ = self._sync_tap_selection()
                self.lbl_selection_info.setText(
                    tr(self.ui_lang, "msg_tap_finish_line", line=li, next_line=li + 1, text=tok_text)
                )
                self._refresh_views_fast()
            return

        updated = self.tap_controller.tap_up(self._tap_time_ms(), lines)
        self.timeline_widget.set_live_tap_preview(None)
        if updated:
            rec_label = str(updated.get("text") or rec_tok_text or updated.get("token_id") or "")
            if not self.tap_controller.state.active:
                self._commit_tap_session()
                self._sync_tap_button(False)
                self._refresh_teleprompter_bar()
            else:
                _, _, tok_text, li, _ = self._sync_tap_selection()
                self.lbl_selection_info.setText(
                    tr(self.ui_lang, "msg_tap_recorded", rec=rec_label, line=li + 1, text=tok_text)
                )
                self._refresh_views_fast()

    def _on_tap_beat(self) -> None:
        if not self._ensure_lines_for_tap():
            return
        if self.tap_controller.state.tap_mode == "rhythmic_beat":
            self._on_tap_press()
            return
        self._on_tap_press()
        self._on_tap_release()

    def _jump_next_review(self, reverse: bool = False) -> None:
        tok = self.timeline_widget.jump_to_next_review_token(reverse=reverse)
        if tok:
            L = self.ui_lang
            direction = tr(L, "dir_prev") if reverse else tr(L, "dir_next")
            self.lbl_selection_info.setText(
                tr(
                    L,
                    "jump_review_fmt",
                    dir=direction,
                    text=tok["text"],
                    conf=tok["confidence"],
                    reason=tok.get("review_reason"),
                )
            )

    def _select_all_timeline_subtitles(self) -> int:
        cnt = self.timeline_widget.select_all_tokens()
        if cnt > 0:
            self._on_timeline_selection_count_changed(cnt)
        return cnt

    @Slot(int)
    def _on_timeline_selection_count_changed(self, count: int) -> None:
        if count > 1:
            line_cnt = len(getattr(self.timeline_widget, "selected_line_ids", set()))
            self.lbl_selection_info.setText(
                tr(self.ui_lang, "msg_tl_selected_count", toks=count, lines=max(1, line_cnt))
            )
        elif count == 0:
            self.lbl_selection_info.setText(tr(self.ui_lang, "sel_none"))

    @Slot(list, int)
    def _on_lines_batch_shifted(self, line_ids: list, delta_ms: int) -> None:
        if getattr(self, "_export_in_progress", False) or not self.project or not line_ids:
            return
        id_set = {str(x) for x in line_ids}
        lines = [ln for ln in self.project.get("lines", []) if str(ln.get("line_id")) in id_set]
        if not lines:
            return
        min_start = min(
            (int(ln["tokens"][0]["start_ms"]) if ln.get("tokens") else int(ln.get("start_ms", 0)))
            for ln in lines
        )
        eff_delta = max(-min_start, int(delta_ms)) if delta_ms < 0 else int(delta_ms)
        if eff_delta == 0:
            return
        for ln in lines:
            toks = ln.get("tokens", [])
            if not toks:
                ln["start_ms"] = max(0, int(ln.get("start_ms", 0)) + eff_delta)
                ln["end_ms"] = max(ln["start_ms"] + 20, int(ln.get("end_ms", 0)) + eff_delta)
            else:
                for tok in toks:
                    tok["start_ms"] = max(0, int(tok.get("start_ms", 0)) + eff_delta)
                    tok["end_ms"] = max(tok["start_ms"] + 20, int(tok.get("end_ms", 0)) + eff_delta)
                self._recompute_line_bounds(ln)
        if self.timeline_widget._drag_mode is not None:
            self._timeline_drag_dirty = True
            self._refresh_views_fast()
        else:
            self._persist_project("batch_shift_lines")
            self._refresh_views()

    @Slot(list)
    def _on_tokens_batch_verify(self, pairs: list) -> None:
        if getattr(self, "_export_in_progress", False) or not self.project or not pairs:
            return
        pair_set = {(str(lid), str(tid)) for lid, tid in pairs}
        changed = False
        for ln in self.project.get("lines", []):
            lid = str(ln.get("line_id"))
            for tok in ln.get("tokens", []):
                if (lid, str(tok.get("token_id"))) in pair_set:
                    tok["status"] = "verified"
                    tok["confidence"] = max(float(tok.get("confidence", 0.0)), 0.95)
                    changed = True
        if changed:
            self._persist_project("batch_verify_tokens")
            self._refresh_views()

    @Slot(list, int, str)
    def _on_tokens_batch_nudged(self, pairs: list, delta_ms: int, edge: str) -> None:
        if getattr(self, "_export_in_progress", False) or not self.project or not pairs:
            return
        pair_set = {(str(lid), str(tid)) for lid, tid in pairs}
        changed = False
        for ln in self.project.get("lines", []):
            lid = str(ln.get("line_id"))
            line_changed = False
            for tok in ln.get("tokens", []):
                if (lid, str(tok.get("token_id"))) not in pair_set:
                    continue
                s = int(tok.get("start_ms", 0))
                e = int(tok.get("end_ms", s + 20))
                if edge == "start":
                    s = max(0, min(e - 20, s + int(delta_ms)))
                elif edge == "end":
                    e = max(s + 20, e + int(delta_ms))
                else:
                    eff = max(-s, int(delta_ms)) if delta_ms < 0 else int(delta_ms)
                    s = max(0, s + eff)
                    e = max(s + 20, e + eff)
                tok["start_ms"] = s
                tok["end_ms"] = e
                line_changed = True
                changed = True
            if line_changed:
                ln["tokens"].sort(key=lambda t: int(t.get("start_ms", 0)))
                self._recompute_line_bounds(ln)
        if changed:
            self._persist_project("batch_nudge_tokens")
            self._refresh_views()

    @Slot(list, list)
    def _delete_selected_timeline_items(
        self, token_pairs: Optional[list] = None, line_ids: Optional[list] = None
    ) -> bool:
        if getattr(self, "_export_in_progress", False) or not self.project:
            return False
        tl = self.timeline_widget
        if token_pairs is None:
            pairs_set = {
                (lid, str(t.get("token_id")))
                for ln in self.project.get("lines", [])
                for lid in (str(ln.get("line_id")),)
                for t in ln.get("tokens", [])
                if str(t.get("token_id")) in tl.selected_token_ids
            }
            if not pairs_set and tl.selected_line_id and tl.selected_token_id:
                pairs_set = {(str(tl.selected_line_id), str(tl.selected_token_id))}
        else:
            pairs_set = {(str(lid), str(tid)) for lid, tid in token_pairs}
        del_line_ids = {str(x) for x in (line_ids or [])}
        # Only delete an entire line if every token in it is selected (or explicitly in del_line_ids)
        lines = self.project.get("lines", [])
        if not pairs_set and not del_line_ids:
            return False
        new_lines = []
        removed_tokens = 0
        removed_lines = 0
        for ln in lines:
            lid = str(ln.get("line_id"))
            toks = ln.get("tokens", [])
            if lid in del_line_ids or (toks and all((lid, str(t.get("token_id"))) in pairs_set for t in toks)):
                removed_lines += 1
                removed_tokens += len(toks)
                continue
            kept_toks = [t for t in toks if (lid, str(t.get("token_id"))) not in pairs_set]
            if len(kept_toks) != len(toks):
                removed_tokens += len(toks) - len(kept_toks)
                ln["tokens"] = kept_toks
                if kept_toks:
                    self._recompute_line_bounds(ln)
                else:
                    removed_lines += 1
                    continue
            new_lines.append(ln)
        if removed_tokens == 0 and removed_lines == 0:
            return False
        self.project["lines"] = new_lines
        tl.clear_multi_selection()
        if new_lines:
            tl.selected_line_id = new_lines[0]["line_id"]
            tl.selected_line_ids = {new_lines[0]["line_id"]}
            if new_lines[0].get("tokens"):
                first_tid = new_lines[0]["tokens"][0]["token_id"]
                tl.selected_token_id = first_tid
                tl.selected_token_ids = {first_tid}
        else:
            tl.selected_line_id = None
            tl.selected_token_id = None
        self._persist_project("delete_selected_subtitles")
        self._refresh_views()
        self.statusBar().showMessage(
            tr(self.ui_lang, "msg_tl_deleted_count", count=(removed_tokens or removed_lines)),
            3000,
        )
        return True

    def _nudge_selected(self, delta_ms: int, edge: str = "both") -> None:
        if getattr(self, "_export_in_progress", False):
            return
        if self.project and self.db:
            self.timeline_widget.nudge_selected_token(delta_ms, edge=edge, legato=True)

    def _apply_db_mutation(self, proj_json: str) -> None:
        prev_proj = self.project
        loaded = json.loads(proj_json)
        if prev_proj is not None:
            bg_fallback = (
                prev_proj.get("background_media_path")
                or (self.ed_bg_media.text().strip() if hasattr(self, "ed_bg_media") else "")
                or self._bg_media_path
                or None
            )
            if not loaded.get("background_media_path") and bg_fallback:
                loaded["background_media_path"] = bg_fallback
            src_fallback = prev_proj.get("source_media_path") or self._audio_path or None
            if not loaded.get("source_media_path") and src_fallback:
                loaded["source_media_path"] = src_fallback
            if not loaded.get("audio_path") and prev_proj.get("audio_path"):
                loaded["audio_path"] = prev_proj["audio_path"]
            if not loaded.get("audio_tracks") and prev_proj.get("audio_tracks"):
                loaded["audio_tracks"] = prev_proj["audio_tracks"]
        self.project = loaded
        self._is_dirty = True
        self._refresh_views()

    def _on_token_selected(self, line_id: str, token_id: str) -> None:
        if not self.project:
            return
        for l in self.project["lines"]:
            if l["line_id"] == line_id:
                if hasattr(self, "line_role_combo"):
                    idx = self.line_role_combo.findData(l.get("role", "default"))
                    if idx >= 0:
                        self.line_role_combo.blockSignals(True)
                        self.line_role_combo.setCurrentIndex(idx)
                        self.line_role_combo.blockSignals(False)
                if hasattr(self, "line_slot_combo"):
                    sidx = self.line_slot_combo.findData(l.get("layout_slot", "auto"))
                    if sidx >= 0:
                        self.line_slot_combo.blockSignals(True)
                        self.line_slot_combo.setCurrentIndex(sidx)
                        self.line_slot_combo.blockSignals(False)
                if hasattr(self, "lbl_line_start_val"):
                    ls = int(l.get("start_ms", 0))
                    le = int(l.get("end_ms", 0))
                    self.lbl_line_start_val.setText(f"{ls} ms")
                    self.lbl_line_end_val.setText(f"{le} ms")
                    self.lbl_line_dur_val.setText(f"{max(0, le - ls)} ms")
                slash_txt = "/".join(str(tk.get("text", "")) for tk in l.get("tokens", []))
                if hasattr(self, "ed_line_text"):
                    self.ed_line_text.blockSignals(True)
                    self.ed_line_text.setText(slash_txt)
                    self.ed_line_text.blockSignals(False)
                if hasattr(self, "ed_sheet_line_text"):
                    self.ed_sheet_line_text.blockSignals(True)
                    self.ed_sheet_line_text.setText(slash_txt)
                    self.ed_sheet_line_text.blockSignals(False)
                if hasattr(self, "ed_line_trans"):
                    self.ed_line_trans.setText(l.get("translation_text") or "")
                if hasattr(self, "lyrics_list") and not self.lyrics_list.is_inline_editing():
                    cur_it = self.lyrics_list.currentItem()
                    cur_lid = cur_it.data(Qt.ItemDataRole.UserRole) if cur_it is not None else None
                    if cur_lid != line_id:
                        self.lyrics_list.blockSignals(True)
                        try:
                            for vis_r in range(self.lyrics_list.count()):
                                it = self.lyrics_list.item(vis_r)
                                if it is not None and it.data(Qt.ItemDataRole.UserRole) == line_id:
                                    self.lyrics_list.setCurrentRow(vis_r)
                                    self.lyrics_list.scrollToItem(it)
                                    break
                        finally:
                            self.lyrics_list.blockSignals(False)
                for t in l["tokens"]:
                    if t["token_id"] == token_id:
                        s_ms = int(t.get("start_ms", 0))
                        e_ms = int(t.get("end_ms", 0))
                        if hasattr(self, "lbl_tok_val"):
                            self.lbl_tok_val.setText(str(t.get("text", "")))
                        if hasattr(self, "sp_tok_start") and hasattr(self, "sp_tok_end"):
                            self.sp_tok_start.blockSignals(True)
                            self.sp_tok_end.blockSignals(True)
                            self.sp_tok_start.setValue(s_ms)
                            self.sp_tok_end.setValue(e_ms)
                            self.sp_tok_start.blockSignals(False)
                            self.sp_tok_end.blockSignals(False)
                            self._update_token_duration_preview()
                        status = str(t.get("status", "verified"))
                        conf = float(t.get("confidence", 1.0))
                        badge_col = (
                            StudioColors.SUCCESS
                            if status == "verified"
                            else StudioColors.ERROR
                            if status == "low_confidence"
                            else StudioColors.WARNING
                        )
                        if hasattr(self, "lbl_tok_conf_val"):
                            self.lbl_tok_conf_val.setText(f"{conf:.2f} ({status})")
                            self.lbl_tok_conf_val.setStyleSheet(f"color: {badge_col}; font-weight: 600;")
                        self.lbl_selection_info.setText(
                            tr(
                                self.ui_lang,
                                "sel_token_fmt",
                                text=t.get("text", ""),
                                start=s_ms,
                                end=e_ms,
                                lang=t.get("lang", "zh"),
                                conf=conf,
                            )
                        )
                        if self._inspector_ctx not in ("style", "video"):
                            self._set_inspector_context("word")
                        self._refresh_teleprompter_bar()
                        return

    def _apply_inspector_token_timing(self) -> None:
        lid = self.timeline_widget.selected_line_id
        tid = self.timeline_widget.selected_token_id
        if not lid or not tid:
            return
        s = int(self.sp_tok_start.value())
        e = max(s + 25, int(self.sp_tok_end.value()))
        self._on_token_timing_edited(lid, tid, s, e)

    def _on_token_timing_edited(self, line_id: str, token_id: str, start_ms: int, end_ms: int) -> None:
        if getattr(self, "_export_in_progress", False):
            return
        if self.timeline_widget._drag_mode is not None and self.project is not None:
            line = self._find_line_dict(line_id)
            if line:
                for tok in line.get("tokens", []):
                    if tok.get("token_id") == token_id:
                        s_ms = max(0, int(start_ms))
                        e_ms = max(s_ms + 20, int(end_ms))
                        tok["start_ms"] = s_ms
                        tok["end_ms"] = e_ms
                        tok["confidence"] = 1.0
                        tok["status"] = "verified"
                        tok["review_reason"] = None
                        self._recompute_line_bounds(line)
                        self._timeline_drag_dirty = True
                        self._refresh_views_fast()
                        return
        if self.db is not None:
            self._apply_db_mutation(self.db.update_token_timing(line_id, token_id, start_ms, end_ms))

    def _on_legato_drag(self, line_id: str, left_id: str, right_id: str, boundary_ms: int) -> None:
        if getattr(self, "_export_in_progress", False):
            return
        if self.timeline_widget._drag_mode is not None and self.project is not None:
            line = self._find_line_dict(line_id)
            if line:
                toks = line.get("tokens", [])
                left_tok = next((t for t in toks if t.get("token_id") == left_id), None)
                right_tok = next((t for t in toks if t.get("token_id") == right_id), None)
                if left_tok is not None and right_tok is not None:
                    min_b = int(left_tok["start_ms"]) + 20
                    max_b = int(right_tok["end_ms"]) - 20
                    if max_b >= min_b:
                        clamped = max(min_b, min(max_b, int(boundary_ms)))
                        left_tok["end_ms"] = clamped
                        left_tok["status"] = "verified"
                        left_tok["confidence"] = 1.0
                        left_tok["review_reason"] = None
                        right_tok["start_ms"] = clamped
                        right_tok["status"] = "verified"
                        right_tok["confidence"] = 1.0
                        right_tok["review_reason"] = None
                        self._recompute_line_bounds(line)
                        self._timeline_drag_dirty = True
                        self._refresh_views_fast()
                        return
        if self.db is not None:
            self._apply_db_mutation(self.db.legato_drag_boundary(line_id, left_id, right_id, boundary_ms))

    def _on_line_shifted(self, line_id: str, delta_ms: int) -> None:
        if getattr(self, "_export_in_progress", False):
            return
        if self.timeline_widget._drag_mode is not None and self.project is not None:
            line = self._find_line_dict(line_id)
            if line:
                toks = line.get("tokens", [])
                min_start = int(toks[0]["start_ms"]) if toks else int(line["start_ms"])
                eff_delta = max(-min_start, int(delta_ms)) if delta_ms < 0 else int(delta_ms)
                if not toks:
                    line["start_ms"] = max(0, int(line["start_ms"]) + eff_delta)
                    line["end_ms"] = max(line["start_ms"] + 20, int(line["end_ms"]) + eff_delta)
                else:
                    for tok in toks:
                        tok["start_ms"] = max(0, int(tok["start_ms"]) + eff_delta)
                        tok["end_ms"] = max(tok["start_ms"] + 20, int(tok["end_ms"]) + eff_delta)
                    self._recompute_line_bounds(line)
                self._timeline_drag_dirty = True
                self._refresh_views_fast()
                return
        if self.db is not None:
            self._apply_db_mutation(self.db.shift_line_timing(line_id, int(delta_ms)))

    def _on_line_scaled(self, line_id: str, new_start_ms: int, new_end_ms: int) -> None:
        if getattr(self, "_export_in_progress", False):
            return
        if self.timeline_widget._drag_mode is not None and self.project is not None:
            line = self._find_line_dict(line_id)
            if line:
                toks = line.get("tokens", [])
                min_span = max(1, len(toks)) * 20
                ns = max(0, int(new_start_ms))
                target_end = max(ns + min_span, int(new_end_ms))
                if not toks:
                    line["start_ms"] = ns
                    line["end_ms"] = target_end
                else:
                    old_start = int(toks[0]["start_ms"])
                    old_end = max(old_start + 1, int(toks[-1]["end_ms"]))
                    old_span = float(old_end - old_start)
                    new_span = float(target_end - ns)
                    n = len(toks)
                    for i in range(n):
                        prev_end = ns if i == 0 else int(toks[i - 1]["end_ms"])
                        t = toks[i]
                        rel_s = max(0, int(t["start_ms"]) - old_start) / old_span
                        rel_e = max(0, int(t["end_ms"]) - old_start) / old_span
                        s = ns + int(round(rel_s * new_span))
                        e = ns + int(round(rel_e * new_span))
                        max_allowed_e = max(prev_end + 20, target_end - (n - 1 - i) * 20)
                        s = max(prev_end, min(max_allowed_e - 20, s))
                        e = target_end if i == n - 1 else max(s + 20, min(max_allowed_e, e))
                        t["start_ms"] = s
                        t["end_ms"] = e
                        if t.get("sub_curves"):
                            self._normalize_sub_curves_py(t["sub_curves"], max(20, e - s))
                    self._recompute_line_bounds(line)
                self._timeline_drag_dirty = True
                self._refresh_views_fast()
                return
        if self.db is not None:
            self._apply_db_mutation(self.db.scale_line_timing(line_id, int(new_start_ms), int(new_end_ms)))

    def _on_sub_curves_edited(self, line_id: str, token_id: str, sub_curves_json: str) -> None:
        if self.timeline_widget._drag_mode is not None and self.project is not None:
            line = self._find_line_dict(line_id)
            if line:
                for tok in line.get("tokens", []):
                    if tok.get("token_id") == token_id:
                        sub_curves = json.loads(sub_curves_json)
                        dur = max(20, int(tok["end_ms"]) - int(tok["start_ms"]))
                        self._normalize_sub_curves_py(sub_curves, dur)
                        tok["sub_curves"] = sub_curves
                        tok["status"] = "verified"
                        tok["confidence"] = 1.0
                        tok["review_reason"] = None
                        self._timeline_drag_dirty = True
                        self._refresh_views_fast()
                        return
        if self.db is not None:
            self._apply_db_mutation(self.db.update_token_sub_curves(line_id, token_id, sub_curves_json))

    def _on_timeline_drag_finished(self, mode: str) -> None:
        if mode == "scrub":
            self._seek_coalesce_timer.stop()
            self._apply_player_seek_position()
            return
        if self._timeline_drag_dirty:
            self._timeline_drag_dirty = False
            lid = self.timeline_widget.selected_line_id
            if self._auto_link_subtitle_sync and lid:
                self._auto_propagate_lines_to_linked_tracks([lid], persist=False)
            self._persist_project(f"drag_{mode}")
            self._refresh_views()
            tid = self.timeline_widget.selected_token_id
            if lid and tid:
                self._on_token_selected(lid, tid)

    def _on_split_token(self, line_id: str, token_id: str, split_ms: int) -> None:
        if getattr(self, "_export_in_progress", False):
            return
        if self.db is not None:
            self._apply_db_mutation(self.db.split_token(line_id, token_id, int(split_ms), None))

    def _on_merge_tokens(self, line_id: str, first_id: str, second_id: str) -> None:
        if getattr(self, "_export_in_progress", False):
            return
        if self.db is not None:
            self._apply_db_mutation(self.db.merge_tokens(line_id, first_id, second_id))

    def _on_verify_token(self, line_id: str, token_id: str) -> None:
        if getattr(self, "_export_in_progress", False):
            return
        if self.db is not None:
            self._apply_db_mutation(self.db.mark_token_verified(line_id, token_id))

    def _attach_preset_delete_delegate(self, combo: QComboBox) -> None:
        view = combo.view()
        if view is None:
            return
        delegate = _PresetDropdownDeleteDelegate(combo, lambda: self.ui_lang, parent=combo)
        delegate.delete_requested.connect(self._delete_custom_preset_by_id)
        combo.setItemDelegate(delegate)
        view.setMouseTracking(True)
        vp = view.viewport()
        if vp is not None:
            vp.setMouseTracking(True)
            vp.installEventFilter(delegate)
        combo._preset_delete_delegate = delegate  # type: ignore[attr-defined]

    def _reload_preset_combos(self, select_preset_id: Optional[str] = None) -> None:
        all_presets = self.preset_store.list_all()
        for combo in (self.preset_combo,):
            view = combo.view()
            if view is not None and view.isVisible():
                combo.hidePopup()
            cur_id = select_preset_id or combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for pid, pdata in all_presets.items():
                key = f"preset_{pid}"
                disp = tr(self.ui_lang, key)
                if disp == key:
                    disp = pdata["name"]
                combo.addItem(disp, pid)
                row_idx = combo.count() - 1
                combo.setItemData(row_idx, pid not in BUILTIN_STYLE_PRESETS, _PRESET_DELETABLE_ROLE)
            if cur_id:
                idx = combo.findData(cur_id)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    def _sync_style_controls_from_project(self) -> None:
        if not self.project:
            return
        preset = normalize_style_preset(self.project.get("style_preset") or {})
        self.project["style_preset"] = preset

        combos = [
            (self.preset_combo, preset.get("preset_id")),
            (self.wipe_style_combo, preset.get("wipe_style", "feathered_wipe")),
            (self.layout_combo, preset.get("layout_mode", "dual_alternating")),
            (self.combo_tr_scope, (preset.get("transition") or {}).get("display_scope", "all_lines")),
            (self.combo_tr_in_type, ((preset.get("transition") or {}).get("in_effect") or {}).get("effect_type", "fade")),
            (self.combo_tr_in_easing, ((preset.get("transition") or {}).get("in_effect") or {}).get("easing", "ease_out_cubic")),
            (self.combo_tr_in_blur_dir, ((preset.get("transition") or {}).get("in_effect") or {}).get("blur_direction", "horizontal")),
            (self.combo_tr_out_type, ((preset.get("transition") or {}).get("out_effect") or {}).get("effect_type", "same_as_in")),
            (self.combo_tr_out_easing, ((preset.get("transition") or {}).get("out_effect") or {}).get("easing", "ease_out_cubic")),
            (self.combo_tr_out_blur_dir, ((preset.get("transition") or {}).get("out_effect") or {}).get("blur_direction", "horizontal")),
            (self.combo_ind_type, (preset.get("indicator") or {}).get("indicator_type", "dots")),
            (self.combo_ind_mode, (preset.get("indicator") or {}).get("countdown_mode", "vanish")),
            (self.combo_ind_align, (preset.get("indicator") or {}).get("align", "left")),
            (self.combo_ind_direction, (preset.get("indicator") or {}).get("direction", "rtl")),
        ]
        for cb, val in combos:
            cb.blockSignals(True)
            idx = cb.findData(val)
            if idx >= 0:
                cb.setCurrentIndex(idx)
            cb.blockSignals(False)

        widgets = [
            self.sp_font_size,
            self.sp_letter_spacing,
            self.sp_line_spacing,
            self.sp_margin_h,
            self.sp_margin_v,
            self.sp_feather,
            self.sp_stroke,
            self.sp_inner_stroke,
            self.sp_glow_radius,
            self.sp_shadow_depth,
            self.chk_ruby,
            self.chk_trans,
            self.chk_glow,
            self.chk_sparkles,
            self.chk_safe_guide,
            self.chk_tr_enabled,
            self.chk_tr_in_enabled,
            self.sp_tr_in_dur,
            self.sp_tr_in_blur,
            self.sp_tr_in_spacing,
            self.sp_tr_in_dist,
            self.sp_tr_in_scale,
            self.chk_tr_out_enabled,
            self.sp_tr_out_dur,
            self.sp_tr_out_blur,
            self.sp_tr_out_spacing,
            self.sp_tr_out_dist,
            self.sp_tr_out_scale,
            self.chk_ind_enabled,
            self.sp_ind_dur,
            self.chk_ind_beat_sync,
            self.chk_ind_new_para,
            self.sp_ind_para_gap,
            self.sp_ind_off_x,
            self.sp_ind_off_y,
            self.sp_ind_gap,
            self.sp_ind_size,
            self.sp_ind_bar_w,
            self.sp_ind_count,
            self.sp_ind_item_sp,
            self.sp_ind_ratio,
            self.ed_ind_fill,
            self.ed_ind_stroke,
            self.ed_ind_ov_fill,
            self.ed_ind_ov_stroke,
            self.sp_ind_stroke_w,
            self.chk_ind_shadow,
            self.sp_ind_shadow_depth,
            self.chk_ind_blink,
            self.sp_ind_blink_cnt,
            self.ed_stroke_col,
            self.ed_inner_stroke_col,
            self.chk_sung_stroke,
            self.ed_sung_stroke_col,
            self.chk_sung_gradient,
            self.chk_ruby_animate,
            self.chk_ruby_follow_font,
            self.ruby_font_combo,
            self.sp_ruby_size,
            self.chk_ruby_bold,
            self.sp_ruby_offset_y,
            self.sp_ruby_letter_spacing,
            self.chk_ruby_follow_colors,
            self.ed_ruby_unsung,
            self.ed_ruby_sung,
            self.ed_ruby_stroke,
            self.sp_ruby_stroke_w,
            self.chk_ruby_shadow,
            self.sp_ruby_shadow_depth,
            self.combo_phonetic_scheme,
            self.combo_pinyin_tones,
            self.combo_bopomofo_layout,
            self.chk_jyutping_tones,
            self.chk_ruby_anti_collision,
            self.chk_ruby_follow_stroke,
            self.chk_ruby_sung_stroke,
            self.ed_ruby_sung_stroke,
            self.sp_timing_pre_roll,
            self.sp_timing_post_roll,
            self.sp_timing_offset,
            self.sp_pos_single_x,
            self.sp_pos_single_y,
            self.sp_pos_dual_ux,
            self.sp_pos_dual_uy,
            self.sp_pos_dual_lx,
            self.sp_pos_dual_ly,
            self.sp_pos_stack_x,
            self.sp_pos_stack_y,
            self.sp_pos_stack_ux,
            self.sp_pos_stack_lx,
            self.sp_ind_blink_ratio,
        ]
        for w in widgets:
            w.blockSignals(True)
        try:
            self.ed_font.setText(str(preset["font_family"]))
            self.sp_font_size.setValue(int(preset["font_size"]))
            self.sp_letter_spacing.setValue(float(preset["letter_spacing"]))
            self.sp_line_spacing.setValue(float(preset["line_spacing"]))
            self.sp_margin_h.setValue(int(preset["safe_margin_h"]))
            self.sp_margin_v.setValue(int(preset["safe_margin_v"]))
            pos_cfg = preset.get("position") or {}
            self.sp_pos_single_x.setValue(int(pos_cfg.get("single_offset_x", 0)))
            self.sp_pos_single_y.setValue(int(pos_cfg.get("single_offset_y", 0)))
            self.sp_pos_dual_ux.setValue(int(pos_cfg.get("dual_upper_offset_x", 0)))
            self.sp_pos_dual_uy.setValue(int(pos_cfg.get("dual_upper_offset_y", 0)))
            self.sp_pos_dual_lx.setValue(int(pos_cfg.get("dual_lower_offset_x", 0)))
            self.sp_pos_dual_ly.setValue(int(pos_cfg.get("dual_lower_offset_y", 0)))
            self.sp_pos_stack_x.setValue(int(pos_cfg.get("stack_offset_x", 0)))
            self.sp_pos_stack_y.setValue(int(pos_cfg.get("stack_offset_y", 0)))
            self.sp_pos_stack_ux.setValue(int(pos_cfg.get("stack_upper_offset_x", 0)))
            self.sp_pos_stack_lx.setValue(int(pos_cfg.get("stack_lower_offset_x", 0)))
            self.ed_unsung.setText(str(preset["unsung_color"]))
            self.ed_sung.setText(str(preset["sung_color"]))
            grad_end_val = str(preset.get("sung_gradient_end") or "").strip()
            self.chk_sung_gradient.setChecked(bool(grad_end_val))
            if grad_end_val:
                self.ed_grad_end.setText(grad_end_val)
            elif not self.ed_grad_end.text().strip():
                self.ed_grad_end.setText("#2563EB")
            self.ed_male_col.setText(str(preset["male_sung_color"]))
            self.ed_female_col.setText(str(preset["female_sung_color"]))
            self.ed_chorus_col.setText(str(preset["chorus_sung_color"]))
            self.ed_stroke_col.setText(str(preset.get("stroke_color", "#0F172A")))
            self.sp_feather.setValue(int(preset["feather_width_px"]))
            self.sp_stroke.setValue(float(preset["stroke_width"]))
            self.sp_inner_stroke.setValue(float(preset.get("inner_stroke_width", 0.0)))
            self.ed_inner_stroke_col.setText(str(preset.get("inner_stroke_color", "#FFFFFF")))
            sung_stroke_val = str(preset.get("sung_stroke_color") or "").strip()
            self.chk_sung_stroke.setChecked(bool(sung_stroke_val))
            self.ed_sung_stroke_col.setText(sung_stroke_val or "#FFFFFF")
            self.sp_glow_radius.setValue(float(preset.get("glow_radius", 8.0)))
            self.sp_shadow_depth.setValue(float(preset.get("shadow_depth", 3.0)))

            ruby_cfg = normalize_phonetic_style(preset.get("ruby"))
            ruby_enabled = bool(preset.get("show_ruby", True)) and bool(ruby_cfg.get("enabled", True))
            self.chk_ruby.setChecked(ruby_enabled)
            self.chk_ruby_animate.setChecked(bool(ruby_cfg.get("animate", True)))
            r_font = str(ruby_cfg.get("font_family") or "").strip()
            self.chk_ruby_follow_font.setChecked(not bool(r_font))
            self.ruby_font_combo.setText(r_font or str(preset["font_family"]))
            self.sp_ruby_size.setValue(int(ruby_cfg.get("font_size", 24)))
            self.chk_ruby_bold.setChecked(bool(ruby_cfg.get("bold", True)))
            self.sp_ruby_offset_y.setValue(float(ruby_cfg.get("offset_y", 8.0)))
            self.sp_ruby_letter_spacing.setValue(float(ruby_cfg.get("letter_spacing", 0.5)))
            self.chk_ruby_follow_colors.setChecked(bool(ruby_cfg.get("follow_lyric_colors", True)))
            self.ed_ruby_unsung.setText(str(ruby_cfg.get("unsung_color", "#FFFFFF")))
            self.ed_ruby_sung.setText(str(ruby_cfg.get("sung_color", "#38BDF8")))
            self.ed_ruby_stroke.setText(str(ruby_cfg.get("stroke_color", "#0F172A")))
            self.sp_ruby_stroke_w.setValue(float(ruby_cfg.get("stroke_width", 2.0)))
            self.chk_ruby_shadow.setChecked(bool(ruby_cfg.get("shadow", True)))
            self.sp_ruby_shadow_depth.setValue(float(ruby_cfg.get("shadow_depth", 1.8)))
            phonetic_inspector.sync_controls(self, ruby_cfg)

            timing_cfg = preset.get("timing") or {}
            self.sp_timing_pre_roll.setValue(int(timing_cfg.get("pre_roll_ms", 2000)))
            self.sp_timing_post_roll.setValue(int(timing_cfg.get("post_roll_ms", 2000)))
            self.sp_timing_offset.setValue(int(timing_cfg.get("offset_ms", -250)))

            self.chk_trans.setChecked(bool(preset["show_translation"]))
            self.chk_glow.setChecked(bool(preset["leading_glow"]))
            self.chk_sparkles.setChecked(bool(preset.get("particle_sparkles", True)))
            self.chk_safe_guide.setChecked(bool(preset.get("safe_title_guide", False)))

            tr_cfg = preset.get("transition") or {}
            in_eff = tr_cfg.get("in_effect") or {}
            out_eff = tr_cfg.get("out_effect") or {}
            self.chk_tr_enabled.setChecked(bool(tr_cfg.get("enabled", True)))
            self.chk_tr_in_enabled.setChecked(bool(in_eff.get("enabled", True)))
            self.sp_tr_in_dur.setValue(int(in_eff.get("duration_ms", 350)))
            self.sp_tr_in_blur.setValue(float(in_eff.get("blur_strength", 0.0)))
            self.sp_tr_in_spacing.setValue(float(in_eff.get("letter_spacing_delta", 0.0)))
            self.sp_tr_in_dist.setValue(float(in_eff.get("distance_px", 42.0)))
            self.sp_tr_in_scale.setValue(float(in_eff.get("scale_pct", 85.0)))
            self.chk_tr_out_enabled.setChecked(bool(out_eff.get("enabled", True)))
            self.sp_tr_out_dur.setValue(int(out_eff.get("duration_ms", 350)))
            self.sp_tr_out_blur.setValue(float(out_eff.get("blur_strength", 0.0)))
            self.sp_tr_out_spacing.setValue(float(out_eff.get("letter_spacing_delta", 0.0)))
            self.sp_tr_out_dist.setValue(float(out_eff.get("distance_px", 42.0)))
            self.sp_tr_out_scale.setValue(float(out_eff.get("scale_pct", 85.0)))

            ind_cfg = preset.get("indicator") or {}
            self.chk_ind_enabled.setChecked(bool(ind_cfg.get("enabled", True)))
            self.sp_ind_dur.setValue(int(ind_cfg.get("duration_ms", 4000)))
            self.chk_ind_beat_sync.setChecked(bool(ind_cfg.get("beat_sync", True)))
            self.chk_ind_new_para.setChecked(bool(ind_cfg.get("show_on_new_paragraph", True)))
            self.sp_ind_para_gap.setValue(int(ind_cfg.get("paragraph_gap_threshold_ms", 4000)))
            self.sp_ind_off_x.setValue(float(ind_cfg.get("offset_x", 0.0)))
            self.sp_ind_off_y.setValue(float(ind_cfg.get("offset_y", 0.0)))
            self.sp_ind_gap.setValue(float(ind_cfg.get("gap_to_lyrics", 14.0)))
            self.sp_ind_size.setValue(float(ind_cfg.get("size", 22.0)))
            self.sp_ind_bar_w.setValue(float(ind_cfg.get("bar_width", 14.0)))
            self.sp_ind_count.setValue(int(ind_cfg.get("count", 4)))
            self.sp_ind_item_sp.setValue(float(ind_cfg.get("item_spacing", 10.0)))
            self.sp_ind_ratio.setValue(float(ind_cfg.get("front_back_ratio", 1.0)))
            self.ed_ind_fill.setText(str(ind_cfg.get("fill_color", "#FACC15")))
            self.ed_ind_stroke.setText(str(ind_cfg.get("stroke_color", "#0F172A")))
            self.ed_ind_ov_fill.setText(str(ind_cfg.get("overlay_fill_color", "#2563EB")))
            self.ed_ind_ov_stroke.setText(str(ind_cfg.get("overlay_stroke_color", "#FFFFFF")))
            self.sp_ind_stroke_w.setValue(float(ind_cfg.get("stroke_width", 2.0)))
            self.chk_ind_shadow.setChecked(bool(ind_cfg.get("shadow", True)))
            self.sp_ind_shadow_depth.setValue(float(ind_cfg.get("shadow_depth", 2.0)))
            self.chk_ind_blink.setChecked(bool(ind_cfg.get("blink_enabled", False)))
            self.sp_ind_blink_cnt.setValue(int(ind_cfg.get("blink_count", 3)))
            self.sp_ind_blink_ratio.setValue(float(ind_cfg.get("blink_duration_ratio", 100.0)))
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._update_transition_out_visibility()
        self._update_style_dependent_states()
        if hasattr(self, "btn_del_preset"):
            pid = str(preset.get("preset_id") or "")
            can_del = pid in self.preset_store.custom_presets
            self.btn_del_preset.setEnabled(can_del)
            if hasattr(self, "act_menu_del_preset"):
                self.act_menu_del_preset.setEnabled(can_del)
        self._refresh_color_swatches()

    def _update_style_dependent_states(self) -> None:
        if hasattr(self, "grad_end_picker") and hasattr(self, "chk_sung_gradient"):
            self.grad_end_picker.setEnabled(self.chk_sung_gradient.isChecked())
        if hasattr(self, "sung_stroke_picker") and hasattr(self, "chk_sung_stroke"):
            self.sung_stroke_picker.setEnabled(self.chk_sung_stroke.isChecked())
        if hasattr(self, "sp_feather") and hasattr(self, "wipe_style_combo"):
            wipe = str(self.wipe_style_combo.currentData() or "feathered_wipe")
            feath_en = wipe == "feathered_wipe"
            self.sp_feather.setEnabled(feath_en)
            if hasattr(self, "btn_reset_feather"):
                self.btn_reset_feather.setEnabled(feath_en)
        if hasattr(self, "sp_ruby_shadow_depth") and hasattr(self, "chk_ruby_shadow"):
            sh_en = self.chk_ruby_shadow.isChecked()
            self.sp_ruby_shadow_depth.setEnabled(sh_en)
            if hasattr(self, "btn_reset_ruby_shadow"):
                self.btn_reset_ruby_shadow.setEnabled(sh_en)
        if hasattr(self, "sp_ind_shadow_depth") and hasattr(self, "chk_ind_shadow"):
            ind_sh_en = self.chk_ind_shadow.isChecked()
            self.sp_ind_shadow_depth.setEnabled(ind_sh_en)
            if hasattr(self, "btn_reset_ind_shadow"):
                self.btn_reset_ind_shadow.setEnabled(ind_sh_en)
        if hasattr(self, "layout_combo") and hasattr(self, "pos_single_wrap"):
            lmode = str(self.layout_combo.currentData() or "dual_alternating")
            if hasattr(self, "_style_pos_rows"):
                vis_map = {
                    self.pos_single_wrap: lmode == "single_line",
                    self.pos_dual_wrap: lmode == "dual_alternating",
                    self.pos_dual_lower_wrap: lmode == "dual_alternating",
                    self.pos_stack_wrap: lmode == "vertical_stack",
                    self.pos_stack_lr_wrap: lmode == "vertical_stack",
                }
                for wrap_w, is_vis in vis_map.items():
                    row_w = self._style_pos_rows.get(wrap_w)
                    if row_w is not None:
                        row_w.setVisible(is_vis)
            elif hasattr(self, "_style_basic_form") and isinstance(self._style_basic_form, QFormLayout):
                pf = self._style_basic_form
                pf.setRowVisible(self.pos_single_wrap, lmode == "single_line")
                pf.setRowVisible(self.pos_dual_wrap, lmode == "dual_alternating")
                pf.setRowVisible(self.pos_dual_lower_wrap, lmode == "dual_alternating")
                pf.setRowVisible(self.pos_stack_wrap, lmode == "vertical_stack")
                pf.setRowVisible(self.pos_stack_lr_wrap, lmode == "vertical_stack")
        if hasattr(self, "ruby_params_wrap") and hasattr(self, "chk_ruby"):
            self.ruby_params_wrap.setEnabled(self.chk_ruby.isChecked())
        if hasattr(self, "ruby_font_combo") and hasattr(self, "chk_ruby_follow_font"):
            self.ruby_font_combo.setEnabled(not self.chk_ruby_follow_font.isChecked())
        if hasattr(self, "ruby_custom_colors_wrap") and hasattr(self, "chk_ruby_follow_colors"):
            follow_cols = self.chk_ruby_follow_colors.isChecked()
            self.ruby_custom_colors_wrap.setVisible(not follow_cols)
        phonetic_inspector.update_states(self)

    def _on_wipe_style_changed(self) -> None:
        self._update_style_dependent_states()
        self._on_style_edited()

    def _on_layout_mode_changed(self) -> None:
        self._update_style_dependent_states()
        self._on_style_edited()

    def _reset_typography_group(self, group: str) -> None:
        pid = str(self.preset_combo.currentData() or "") if hasattr(self, "preset_combo") else ""
        preset = self.preset_store.get(pid) if pid else None
        defaults = normalize_style_preset(preset or {})
        if group == "font":
            self.ed_font.blockSignals(True)
            self.sp_font_size.blockSignals(True)
            try:
                self.ed_font.setText(str(defaults.get("font_family") or default_karaoke_font_name()))
                self.sp_font_size.setValue(int(defaults.get("font_size", 64)))
            finally:
                self.ed_font.blockSignals(False)
                self.sp_font_size.blockSignals(False)
        elif group == "spacing":
            self.sp_letter_spacing.blockSignals(True)
            self.sp_line_spacing.blockSignals(True)
            try:
                self.sp_letter_spacing.setValue(float(defaults.get("letter_spacing", 2.0)))
                self.sp_line_spacing.setValue(float(defaults.get("line_spacing", 18.0)))
            finally:
                self.sp_letter_spacing.blockSignals(False)
                self.sp_line_spacing.blockSignals(False)
        elif group == "margins":
            self.sp_margin_h.blockSignals(True)
            self.sp_margin_v.blockSignals(True)
            try:
                self.sp_margin_h.setValue(int(defaults.get("safe_margin_h", 96)))
                self.sp_margin_v.setValue(int(defaults.get("safe_margin_v", 72)))
            finally:
                self.sp_margin_h.blockSignals(False)
                self.sp_margin_v.blockSignals(False)
        self._on_style_edited()

    def _on_ruby_shadow_toggled(self, _checked: bool) -> None:
        self._update_style_dependent_states()
        self._on_style_edited()

    def _on_ind_shadow_toggled(self, _checked: bool) -> None:
        self._update_style_dependent_states()
        self._on_style_edited()

    def _reset_style_control_group(self, key: str) -> None:
        if key == "pos_stack_lr":
            self._reset_active_layout_position("stack_lr")
            return
        pid = str(self.preset_combo.currentData() or "") if hasattr(self, "preset_combo") else ""
        preset = self.preset_store.get(pid) if pid else None
        d = normalize_style_preset(preset or {})
        rb = d.get("ruby") or {}
        tm = d.get("timing") or {}
        tr_d = d.get("transition") or {}
        tr_in = tr_d.get("in_effect") or {}
        tr_out = tr_d.get("out_effect") or {}
        ind = d.get("indicator") or {}

        reset_map = {
            "strokes": [(self.sp_stroke, float(d.get("stroke_width", 3.5))), (self.sp_inner_stroke, float(d.get("inner_stroke_width", 0.0)))],
            "glow_shadow": [(self.sp_glow_radius, float(d.get("glow_radius", 8.0))), (self.sp_shadow_depth, float(d.get("shadow_depth", 3.0)))],
            "feather": [(self.sp_feather, int(d.get("feather_width_px", 18)))],
            "ruby_size": [(self.sp_ruby_size, int(rb.get("font_size", 24)))],
            "ruby_spacing": [(self.sp_ruby_offset_y, float(rb.get("offset_y", 8.0))), (self.sp_ruby_letter_spacing, float(rb.get("letter_spacing", 0.5)))],
            "ruby_stroke": [(self.sp_ruby_stroke_w, float(rb.get("stroke_width", 2.0)))],
            "ruby_shadow": [(self.sp_ruby_shadow_depth, float(rb.get("shadow_depth", 1.8)))],
            "timing_rolls": [(self.sp_timing_pre_roll, int(tm.get("pre_roll_ms", 2000))), (self.sp_timing_post_roll, int(tm.get("post_roll_ms", 2000)))],
            "timing_offset": [(self.sp_timing_offset, int(tm.get("offset_ms", -250)))],
            "tr_in_dur": [(self.sp_tr_in_dur, int(tr_in.get("duration_ms", 350)))],
            "tr_in_blur": [(self.sp_tr_in_blur, float(tr_in.get("blur_strength", 0.0)))],
            "tr_in_spacing": [(self.sp_tr_in_spacing, float(tr_in.get("letter_spacing_delta", 0.0)))],
            "tr_in_dist_scale": [(self.sp_tr_in_dist, float(tr_in.get("distance_px", 42.0))), (self.sp_tr_in_scale, float(tr_in.get("scale_pct", 85.0)))],
            "tr_out_dur": [(self.sp_tr_out_dur, int(tr_out.get("duration_ms", 350)))],
            "tr_out_blur": [(self.sp_tr_out_blur, float(tr_out.get("blur_strength", 0.0)))],
            "tr_out_spacing": [(self.sp_tr_out_spacing, float(tr_out.get("letter_spacing_delta", 0.0)))],
            "tr_out_dist_scale": [(self.sp_tr_out_dist, float(tr_out.get("distance_px", 42.0))), (self.sp_tr_out_scale, float(tr_out.get("scale_pct", 85.0)))],
            "ind_dur": [(self.sp_ind_dur, int(ind.get("duration_ms", 4000)))],
            "ind_para_gap": [(self.sp_ind_para_gap, int(ind.get("paragraph_gap_threshold_ms", 4000)))],
            "ind_pos": [(self.sp_ind_off_x, float(ind.get("offset_x", 0.0))), (self.sp_ind_off_y, float(ind.get("offset_y", 0.0)))],
            "ind_gap_size": [(self.sp_ind_gap, float(ind.get("gap_to_lyrics", 14.0))), (self.sp_ind_size, float(ind.get("size", 22.0)))],
            "ind_width_cnt": [(self.sp_ind_bar_w, float(ind.get("bar_width", 14.0))), (self.sp_ind_count, int(ind.get("count", 4)))],
            "ind_sp_ratio": [(self.sp_ind_item_sp, float(ind.get("item_spacing", 10.0))), (self.sp_ind_ratio, float(ind.get("front_back_ratio", 1.0)))],
            "ind_stroke_w": [(self.sp_ind_stroke_w, float(ind.get("stroke_width", 2.0)))],
            "ind_shadow": [(self.sp_ind_shadow_depth, float(ind.get("shadow_depth", 2.0)))],
            "ind_blink": [(self.sp_ind_blink_cnt, int(ind.get("blink_count", 3))), (self.sp_ind_blink_ratio, float(ind.get("blink_duration_ratio", 100.0)))],
        }
        pairs = reset_map.get(key, [])
        for sb, val in pairs:
            sb.blockSignals(True)
            try:
                sb.setValue(val)
            finally:
                sb.blockSignals(False)
        self._on_style_edited()

    def _reset_active_layout_position(self, slot: str = "all") -> None:
        lmode = str(self.layout_combo.currentData() or "dual_alternating")
        if lmode == "dual_alternating":
            if slot == "upper":
                targets = (self.sp_pos_dual_ux, self.sp_pos_dual_uy)
            elif slot == "lower":
                targets = (self.sp_pos_dual_lx, self.sp_pos_dual_ly)
            else:
                targets = (
                    self.sp_pos_dual_ux,
                    self.sp_pos_dual_uy,
                    self.sp_pos_dual_lx,
                    self.sp_pos_dual_ly,
                )
        elif lmode == "vertical_stack" and slot == "stack_lr":
            targets = (self.sp_pos_stack_ux, self.sp_pos_stack_lx)
        else:
            targets = {
                "single_line": (self.sp_pos_single_x, self.sp_pos_single_y),
                "vertical_stack": (
                    self.sp_pos_stack_x,
                    self.sp_pos_stack_y,
                    self.sp_pos_stack_ux,
                    self.sp_pos_stack_lx,
                ),
            }.get(lmode, ())
        for sb in targets:
            sb.blockSignals(True)
            sb.setValue(0)
            sb.blockSignals(False)
        self._on_style_edited()

    def _on_sung_gradient_toggled(self, checked: bool) -> None:
        if checked and not self.ed_grad_end.text().strip():
            self.ed_grad_end.setText("#2563EB")
        self._update_style_dependent_states()
        self._on_style_edited()

    def _on_sung_stroke_toggled(self, checked: bool) -> None:
        if checked and not self.ed_sung_stroke_col.text().strip():
            self.ed_sung_stroke_col.setText("#FFFFFF")
        self._update_style_dependent_states()
        self._on_style_edited()

    def _on_ruby_enabled_toggled(self, _checked: bool) -> None:
        self._update_style_dependent_states()
        self._on_style_edited()

    def _on_ruby_follow_font_toggled(self, _checked: bool) -> None:
        self._update_style_dependent_states()
        self._on_style_edited()

    def _on_ruby_follow_colors_toggled(self, _checked: bool) -> None:
        self._update_style_dependent_states()
        self._on_style_edited()

    def _update_transition_out_visibility(self) -> None:
        if hasattr(self, "tr_out_extra_wrap") and hasattr(self, "combo_tr_out_type"):
            out_type = self.combo_tr_out_type.currentData() or "same_as_in"
            self.tr_out_extra_wrap.setVisible(out_type != "same_as_in")

    def _on_transition_out_type_changed(self) -> None:
        self._update_transition_out_visibility()
        self._on_style_edited()

    def _apply_indicator_quick_preset(self, key: str) -> None:
        tpl = INDICATOR_QUICK_PRESETS.get(key)
        if not tpl or not self.project:
            return
        st = normalize_style_preset(self.project.get("style_preset") or {})
        st["indicator"] = dict(tpl)
        st = normalize_style_preset(st)
        self.project["style_preset"] = st
        self._sync_style_controls_from_project()
        self._persist_project(f"indicator_quick_{key}")
        self._refresh_views()

    def _normalize_preset_for_project(self, preset: dict) -> dict:
        normalized = normalize_style_preset(preset)
        if self._imported_video_info:
            vw = int(self._imported_video_info.get("width") or 0)
            vh = int(self._imported_video_info.get("height") or 0)
            vfps = float(self._imported_video_info.get("fps") or 0.0)
            if vw > 0 and vh > 0:
                normalized["video_width"] = vw
                normalized["video_height"] = vh
            if vfps > 0.0:
                normalized["fps"] = normalize_frame_rate(vfps)
        return normalized

    def _apply_selected_preset(self) -> None:
        pid = self.preset_combo.currentData()
        preset = self.preset_store.get(pid) if pid else None
        if not preset or not self.project:
            return
        self.project["style_preset"] = self._normalize_preset_for_project(preset)
        self._sync_style_controls_from_project()
        self._persist_project("apply_preset")
        self._refresh_views()

    def _on_style_edited(self) -> None:
        if not self.project:
            return
        st = normalize_style_preset(self.project.get("style_preset") or {})
        st["wipe_style"] = self.wipe_style_combo.currentData() or "feathered_wipe"
        st["layout_mode"] = self.layout_combo.currentData() or "dual_alternating"
        st["font_family"] = self.ed_font.text().strip() or default_karaoke_font_name()
        st["font_size"] = self.sp_font_size.value()
        st["letter_spacing"] = self.sp_letter_spacing.value()
        st["line_spacing"] = self.sp_line_spacing.value()
        st["safe_margin_h"] = self.sp_margin_h.value()
        st["safe_margin_v"] = self.sp_margin_v.value()
        st["position"] = {
            "single_offset_x": self.sp_pos_single_x.value(),
            "single_offset_y": self.sp_pos_single_y.value(),
            "dual_upper_offset_x": self.sp_pos_dual_ux.value(),
            "dual_upper_offset_y": self.sp_pos_dual_uy.value(),
            "dual_lower_offset_x": self.sp_pos_dual_lx.value(),
            "dual_lower_offset_y": self.sp_pos_dual_ly.value(),
            "stack_offset_x": self.sp_pos_stack_x.value(),
            "stack_offset_y": self.sp_pos_stack_y.value(),
            "stack_upper_offset_x": self.sp_pos_stack_ux.value(),
            "stack_lower_offset_x": self.sp_pos_stack_lx.value(),
        }
        st["unsung_color"] = self.ed_unsung.text().strip() or "#FFFFFF"
        st["sung_color"] = self.ed_sung.text().strip() or "#38BDF8"
        if hasattr(self, "chk_sung_gradient") and not self.chk_sung_gradient.isChecked():
            st["sung_gradient_end"] = None
        else:
            st["sung_gradient_end"] = self.ed_grad_end.text().strip() or None
        st["male_sung_color"] = self.ed_male_col.text().strip() or "#38BDF8"
        st["female_sung_color"] = self.ed_female_col.text().strip() or "#F472B6"
        st["chorus_sung_color"] = self.ed_chorus_col.text().strip() or "#FACC15"
        st["stroke_color"] = self.ed_stroke_col.text().strip() or "#0F172A"
        st["feather_width_px"] = self.sp_feather.value()
        st["stroke_width"] = self.sp_stroke.value()
        st["inner_stroke_width"] = self.sp_inner_stroke.value()
        st["inner_stroke_color"] = self.ed_inner_stroke_col.text().strip() or "#FFFFFF"
        if hasattr(self, "chk_sung_stroke") and not self.chk_sung_stroke.isChecked():
            st["sung_stroke_color"] = ""
        elif hasattr(self, "ed_sung_stroke_col"):
            st["sung_stroke_color"] = self.ed_sung_stroke_col.text().strip() or "#FFFFFF"
        st["glow_radius"] = self.sp_glow_radius.value()
        st["shadow_depth"] = self.sp_shadow_depth.value()
        ruby_enabled = self.chk_ruby.isChecked()
        st["show_ruby"] = ruby_enabled
        st["ruby"] = {
            **(st.get("ruby") or {}),
            **phonetic_inspector.style_fields(self),
            "enabled": ruby_enabled,
            "animate": self.chk_ruby_animate.isChecked() if hasattr(self, "chk_ruby_animate") else True,
            "font_family": "" if (hasattr(self, "chk_ruby_follow_font") and self.chk_ruby_follow_font.isChecked()) else (self.ruby_font_combo.text().strip() if hasattr(self, "ruby_font_combo") else ""),
            "font_size": self.sp_ruby_size.value() if hasattr(self, "sp_ruby_size") else 24,
            "bold": self.chk_ruby_bold.isChecked() if hasattr(self, "chk_ruby_bold") else True,
            "offset_y": self.sp_ruby_offset_y.value() if hasattr(self, "sp_ruby_offset_y") else 8.0,
            "letter_spacing": self.sp_ruby_letter_spacing.value() if hasattr(self, "sp_ruby_letter_spacing") else 0.5,
            "follow_lyric_colors": self.chk_ruby_follow_colors.isChecked() if hasattr(self, "chk_ruby_follow_colors") else True,
            "unsung_color": (self.ed_ruby_unsung.text().strip() or "#FFFFFF") if hasattr(self, "ed_ruby_unsung") else "#FFFFFF",
            "sung_color": (self.ed_ruby_sung.text().strip() or "#38BDF8") if hasattr(self, "ed_ruby_sung") else "#38BDF8",
            "stroke_color": (self.ed_ruby_stroke.text().strip() or "#0F172A") if hasattr(self, "ed_ruby_stroke") else "#0F172A",
            "stroke_width": self.sp_ruby_stroke_w.value() if hasattr(self, "sp_ruby_stroke_w") else 2.0,
            "shadow": self.chk_ruby_shadow.isChecked() if hasattr(self, "chk_ruby_shadow") else True,
            "shadow_depth": self.sp_ruby_shadow_depth.value() if hasattr(self, "sp_ruby_shadow_depth") else 1.8,
        }
        st["timing"] = {
            "pre_roll_ms": self.sp_timing_pre_roll.value() if hasattr(self, "sp_timing_pre_roll") else 2000,
            "post_roll_ms": self.sp_timing_post_roll.value() if hasattr(self, "sp_timing_post_roll") else 2000,
            "offset_ms": self.sp_timing_offset.value() if hasattr(self, "sp_timing_offset") else -250,
        }
        st["show_translation"] = self.chk_trans.isChecked()
        st["leading_glow"] = self.chk_glow.isChecked()
        st["particle_sparkles"] = self.chk_sparkles.isChecked()
        st["safe_title_guide"] = self.chk_safe_guide.isChecked()

        st["transition"] = {
            "enabled": self.chk_tr_enabled.isChecked(),
            "display_scope": self.combo_tr_scope.currentData() or "all_lines",
            "in_effect": {
                "enabled": self.chk_tr_in_enabled.isChecked(),
                "duration_ms": self.sp_tr_in_dur.value(),
                "effect_type": self.combo_tr_in_type.currentData() or "fade",
                "easing": self.combo_tr_in_easing.currentData() or "ease_out_cubic",
                "blur_strength": self.sp_tr_in_blur.value(),
                "blur_direction": self.combo_tr_in_blur_dir.currentData() or "horizontal",
                "letter_spacing_delta": self.sp_tr_in_spacing.value(),
                "distance_px": self.sp_tr_in_dist.value(),
                "scale_pct": self.sp_tr_in_scale.value(),
            },
            "out_effect": {
                "enabled": self.chk_tr_out_enabled.isChecked(),
                "duration_ms": self.sp_tr_out_dur.value(),
                "effect_type": self.combo_tr_out_type.currentData() or "same_as_in",
                "easing": self.combo_tr_out_easing.currentData() or "ease_out_cubic",
                "blur_strength": self.sp_tr_out_blur.value(),
                "blur_direction": self.combo_tr_out_blur_dir.currentData() or "horizontal",
                "letter_spacing_delta": self.sp_tr_out_spacing.value(),
                "distance_px": self.sp_tr_out_dist.value(),
                "scale_pct": self.sp_tr_out_scale.value(),
            },
        }
        st["indicator"] = {
            "enabled": self.chk_ind_enabled.isChecked(),
            "duration_ms": self.sp_ind_dur.value(),
            "beat_sync": self.chk_ind_beat_sync.isChecked(),
            "show_on_new_paragraph": self.chk_ind_new_para.isChecked(),
            "paragraph_gap_threshold_ms": self.sp_ind_para_gap.value(),
            "indicator_type": self.combo_ind_type.currentData() or "dots",
            "countdown_mode": self.combo_ind_mode.currentData() or "vanish",
            "offset_x": self.sp_ind_off_x.value(),
            "offset_y": self.sp_ind_off_y.value(),
            "gap_to_lyrics": self.sp_ind_gap.value(),
            "size": self.sp_ind_size.value(),
            "bar_width": self.sp_ind_bar_w.value(),
            "count": self.sp_ind_count.value(),
            "item_spacing": self.sp_ind_item_sp.value(),
            "align": self.combo_ind_align.currentData() or "left",
            "direction": self.combo_ind_direction.currentData() or "rtl",
            "front_back_ratio": self.sp_ind_ratio.value(),
            "fill_color": self.ed_ind_fill.text().strip() or "#FACC15",
            "stroke_color": self.ed_ind_stroke.text().strip() or "#0F172A",
            "overlay_fill_color": self.ed_ind_ov_fill.text().strip() or "#2563EB",
            "overlay_stroke_color": self.ed_ind_ov_stroke.text().strip() or "#FFFFFF",
            "stroke_width": self.sp_ind_stroke_w.value(),
            "shadow": self.chk_ind_shadow.isChecked(),
            "shadow_depth": self.sp_ind_shadow_depth.value() if hasattr(self, "sp_ind_shadow_depth") else 2.0,
            "blink_enabled": self.chk_ind_blink.isChecked(),
            "blink_count": self.sp_ind_blink_cnt.value(),
            "blink_duration_ratio": self.sp_ind_blink_ratio.value(),
        }

        self.project["style_preset"] = normalize_style_preset(st)
        self._refresh_color_swatches()
        self._persist_project("edit_style")
        self._refresh_views()

    def _save_custom_preset(self, custom_name: Optional[str] = None) -> Optional[dict]:
        if not self.project:
            return None
        L = self.ui_lang
        if custom_name is None:
            name, ok = StudioInputDialog.get_text(
                self,
                tr(L, "dlg_save_preset_title"),
                tr(L, "dlg_save_preset_prompt"),
                text=tr(L, "dlg_save_preset_default"),
                ok_text=tr(L, "btn_save_preset"),
                cancel_text=tr(L, "btn_cancel_close"),
            )
            if not ok or not name.strip():
                return None
            custom_name = name.strip()
        saved = self.preset_store.save_preset(self.project["style_preset"], custom_name)
        self.project["style_preset"] = dict(saved)
        self._reload_preset_combos(saved["preset_id"])
        self._sync_style_controls_from_project()
        self._persist_project("save_custom_preset")
        self._refresh_views()
        return saved

    def _duplicate_custom_preset(self, custom_name: Optional[str] = None) -> Optional[dict]:
        if not self.project:
            return None
        base_style = dict(self.project.get("style_preset") or {})
        base_name = str(base_style.get("name") or tr(self.ui_lang, "dlg_save_preset_default")).strip()
        suffix = tr(self.ui_lang, "preset_copy_suffix")
        new_name = (custom_name or f"{base_name} ({suffix})").strip()
        base_style.pop("preset_id", None)
        saved = self.preset_store.save_preset(base_style, new_name)
        self.project["style_preset"] = dict(saved)
        self._reload_preset_combos(saved["preset_id"])
        self._sync_style_controls_from_project()
        self._persist_project("duplicate_custom_preset")
        self._refresh_views()
        return saved

    def _delete_custom_preset_by_id(self, preset_id: str) -> bool:
        pid = str(preset_id or "").strip()
        if not pid or not self.preset_store.delete_preset(pid):
            return False
        active_pid = self.preset_combo.currentData() if hasattr(self, "preset_combo") else None
        proj_pid = ((self.project or {}).get("style_preset") or {}).get("preset_id")
        was_active = (active_pid == pid) or (proj_pid == pid)
        first_builtin = next(iter(self.preset_store.list_all().keys()), "classic_ktv_dual")
        self._reload_preset_combos(first_builtin if was_active else None)
        if was_active:
            fallback = self.preset_store.get(first_builtin)
            if self.project and fallback:
                self.project["style_preset"] = self._normalize_preset_for_project(fallback)
                self._sync_style_controls_from_project()
                self._persist_project("delete_custom_preset")
                self._refresh_views()
        elif hasattr(self, "btn_del_preset"):
            cur_pid = str(self.preset_combo.currentData() or "")
            can_del = cur_pid in self.preset_store.custom_presets
            self.btn_del_preset.setEnabled(can_del)
            if hasattr(self, "act_menu_del_preset"):
                self.act_menu_del_preset.setEnabled(can_del)
        self.statusBar().showMessage(tr(self.ui_lang, "msg_preset_deleted"), 3000)
        return True

    def _delete_selected_custom_preset(self) -> bool:
        pid = self.preset_combo.currentData() if hasattr(self, "preset_combo") else None
        if not pid:
            return False
        return self._delete_custom_preset_by_id(str(pid))

    def _apply_style_to_selected_line(self) -> bool:
        if not self.project:
            return False
        selected_ids = list(getattr(self.timeline_widget, "selected_line_ids", set()) or [])
        lid = getattr(self.timeline_widget, "selected_line_id", None)
        if not selected_ids and lid:
            selected_ids = [str(lid)]
        if not selected_ids:
            self.statusBar().showMessage(tr(self.ui_lang, "msg_select_line_first"), 3000)
            return False
        self._sync_line_style_overrides()
        style_copy = normalize_style_preset(self.project.get("style_preset") or {})
        for target_lid in selected_ids:
            self.project["line_style_overrides"][str(target_lid)] = copy.deepcopy(style_copy)
        self._persist_project("apply_style_to_line")
        self._refresh_views()
        self.statusBar().showMessage(tr(self.ui_lang, "msg_style_applied_line"), 3000)
        return True

    def _apply_style_globally(self) -> None:
        if not self.project:
            return
        self.project["line_style_overrides"] = {}
        self._sync_line_style_overrides()
        self._on_style_edited()
        self.statusBar().showMessage(tr(self.ui_lang, "msg_style_applied_global"), 3000)

    def _export_style_template(self, out_path: Optional[str] = None) -> Optional[Path]:
        if not self.project:
            return None
        if not out_path:
            out_path, _ = QFileDialog.getSaveFileName(
                self, tr(self.ui_lang, "dlg_exp_kstyle"), self._default_dialog_path("style.kstyle.json"), "Karaoke Style (*.kstyle.json *.json)"
            )
        if not out_path:
            return None
        self._remember_open_dir(out_path)
        return self.preset_store.export_template(self.project["style_preset"], out_path)

    def _import_style_template(self, in_path: Optional[str] = None) -> Optional[dict]:
        if not in_path:
            in_path, _ = QFileDialog.getOpenFileName(
                self, tr(self.ui_lang, "dlg_imp_kstyle"), self._default_dialog_path(), "Karaoke Style (*.kstyle.json *.json)"
            )
        if not in_path:
            return None
        self._remember_open_dir(in_path)
        imported = self.preset_store.import_template(in_path, persist=True)
        self._reload_preset_combos(imported["preset_id"])
        if self.project is not None:
            self.project["style_preset"] = dict(imported)
            self._sync_style_controls_from_project()
            self._persist_project("import_style_template")
            self._refresh_views()
        return imported

    def _next_unique_line_id(self) -> str:
        existing = {str(l.get("line_id", "")) for l in (self.project or {}).get("lines", [])}
        idx = len(existing) + 1
        while f"tap_line_{idx}" in existing:
            idx += 1
        return f"tap_line_{idx}"

    def _insert_lyric_line(self) -> None:
        if not self.project:
            return
        lines = self.project.setdefault("lines", [])
        pos = self.timeline_widget._find_selected_indices()
        if pos is not None:
            insert_at = pos[0] + 1
        elif hasattr(self, "lyrics_list") and self.lyrics_list.currentRow() >= 0:
            cur_it = self.lyrics_list.currentItem()
            idx_data = cur_it.data(CAPTION_INDEX_ROLE) if cur_it is not None else None
            base_idx = int(idx_data) if idx_data is not None else self.lyrics_list.currentRow()
            insert_at = base_idx + 1
        else:
            insert_at = len(lines)
        insert_at = max(0, min(len(lines), insert_at))

        if lines and insert_at > 0:
            prev_end = int(lines[insert_at - 1].get("end_ms", 0))
            if insert_at < len(lines):
                next_start = int(lines[insert_at].get("start_ms", prev_end + 1500))
                if next_start - prev_end >= 400:
                    s_ms = prev_end + 60
                    e_ms = min(next_start - 60, s_ms + 1200)
                else:
                    s_ms = prev_end + 200
                    e_ms = s_ms + 1200
            else:
                s_ms = prev_end + 200
                e_ms = s_ms + 1200
        elif lines and insert_at == 0:
            first_start = int(lines[0].get("start_ms", 1400))
            s_ms = 0
            e_ms = max(400, min(1200, first_start - 80)) if first_start > 480 else 1200
        else:
            s_ms = max(0, int(self._playhead_ms))
            e_ms = s_ms + 1200

        default_text = tr(self.ui_lang, "default_new_line")
        lang_hint = self.lang_combo.currentData() if hasattr(self, "lang_combo") else None
        g2p_toks = self._tokenize_line_with_custom_slashes(default_text, lang_hint=lang_hint)
        lid = self._next_unique_line_id()
        toks_out = self._distribute_tokens_in_span(
            g2p_toks,
            lid,
            s_ms,
            e_ms,
            status="needs_review",
            review_reason="tap_pending",
            confidence=0.5,
        )
        new_line = {
            "line_id": lid,
            "role": "default",
            "start_ms": s_ms,
            "end_ms": toks_out[-1]["end_ms"],
            "translation_text": None,
            "tokens": toks_out,
        }
        lines.insert(insert_at, new_line)
        self.project["duration_ms"] = max(int(self.project.get("duration_ms") or 0), new_line["end_ms"] + 500)
        if self.tap_controller.state.active and insert_at <= self.tap_controller.state.line_index:
            self.tap_controller.state.line_index += 1
        self.timeline_widget.selected_line_id = lid
        self.timeline_widget.selected_token_id = toks_out[0]["token_id"]
        self._persist_project("insert_lyric_line")
        self._refresh_views()
        self._on_token_selected(lid, toks_out[0]["token_id"])

    def _delete_selected_lyric_line(self) -> None:
        if not self.project or not self.project.get("lines"):
            return
        lines = self.project["lines"]
        pos = self.timeline_widget._find_selected_indices()
        if pos is not None:
            del_idx = pos[0]
        elif hasattr(self, "lyrics_list") and self.lyrics_list.currentRow() >= 0:
            cur_it = self.lyrics_list.currentItem()
            idx_data = cur_it.data(CAPTION_INDEX_ROLE) if cur_it is not None else None
            del_idx = int(idx_data) if idx_data is not None else self.lyrics_list.currentRow()
        else:
            return
        if not (0 <= del_idx < len(lines)):
            return

        lines.pop(del_idx)
        if self.tap_controller.state.active:
            if not lines:
                self.tap_controller.stop_session()
                self._sync_tap_button(False)
                self.timeline_widget.set_live_tap_preview(None)
            else:
                if del_idx < self.tap_controller.state.line_index:
                    self.tap_controller.state.line_index = max(
                        0, self.tap_controller.state.line_index - 1
                    )
                elif self.tap_controller.state.line_index >= len(lines):
                    self.tap_controller.state.line_index = len(lines) - 1
                    self.tap_controller.state.token_index = 0

        next_lid: Optional[str] = None
        next_tid: Optional[str] = None
        if lines:
            nxt = min(del_idx, len(lines) - 1)
            next_lid = lines[nxt]["line_id"]
            nxt_toks = lines[nxt].get("tokens", [])
            next_tid = nxt_toks[0]["token_id"] if nxt_toks else None
        self.timeline_widget.selected_line_id = next_lid
        self.timeline_widget.selected_token_id = next_tid
        if not lines and hasattr(self, "ed_line_text"):
            self.ed_line_text.clear()
        if not lines and hasattr(self, "ed_line_trans"):
            self.ed_line_trans.clear()
        if not lines and hasattr(self, "ed_sheet_line_text"):
            self.ed_sheet_line_text.clear()
        self._persist_project("delete_lyric_line")
        self._refresh_views()
        if next_lid and next_tid:
            self._on_token_selected(next_lid, next_tid)

    def _apply_selected_line_text_edit(self) -> None:
        if not self.project or not self.timeline_widget.selected_line_id or not hasattr(self, "ed_line_text"):
            return
        self._apply_line_text_change(self.timeline_widget.selected_line_id, self.ed_line_text.text().strip())

    def _apply_line_text_change(self, lid: Optional[str], raw_input: str) -> None:
        if not self.project or not lid:
            return
        raw_input = (raw_input or "").strip()
        if not raw_input:
            return
        line = self._find_line_dict(lid)
        if line is None:
            return

        parsed_texts, parsed_roles = parse_lyrics_with_roles(raw_input)
        clean_line = parsed_texts[0].strip() if parsed_texts else raw_input
        if not clean_line:
            return
        if parsed_roles and parsed_roles[0] != "default":
            line["role"] = parsed_roles[0]

        lang_hint = self.lang_combo.currentData() if hasattr(self, "lang_combo") else None
        g2p_toks = self._tokenize_line_with_custom_slashes(clean_line, lang_hint=lang_hint)
        if not g2p_toks:
            return

        old_toks = line.get("tokens", [])
        old_plain = tokens_to_plain_text(old_toks)
        new_plain = tokens_to_plain_text(g2p_toks)
        if old_toks and new_plain == old_plain and len(old_toks) == len(g2p_toks):
            return

        if len(old_toks) == len(g2p_toks):
            for tok, g in zip(old_toks, g2p_toks):
                tok["text"] = g.text
                tok["ruby"] = g.ruby
                tok["lang"] = g.lang
        else:
            m_old = len(old_toks)
            n_new = len(g2p_toks)

            def _norm_tok(s: str) -> str:
                return str(s or "").replace("/", "").strip()

            prefix_len = 0
            while prefix_len < min(m_old, n_new):
                if _norm_tok(old_toks[prefix_len].get("text", "")) != _norm_tok(g2p_toks[prefix_len].text):
                    break
                prefix_len += 1

            suffix_len = 0
            while suffix_len < min(m_old - prefix_len, n_new - prefix_len):
                o_t = old_toks[m_old - 1 - suffix_len].get("text", "")
                g_t = g2p_toks[n_new - 1 - suffix_len].text
                if _norm_tok(o_t) != _norm_tok(g_t):
                    break
                suffix_len += 1

            # Ensure pure insertion inside a tight/zero gap borrows cleanly from an adjacent boundary token
            if prefix_len + suffix_len == m_old and n_new > m_old:
                new_mid_cnt = n_new - prefix_len - suffix_len
                if prefix_len > 0 and suffix_len > 0:
                    gap = int(old_toks[m_old - suffix_len]["start_ms"]) - int(old_toks[prefix_len - 1]["end_ms"])
                    if gap < new_mid_cnt * 40:
                        prefix_len -= 1
                elif prefix_len > 0:
                    line_end_ms = int(line.get("end_ms", old_toks[-1]["end_ms"]))
                    gap = line_end_ms - int(old_toks[prefix_len - 1]["end_ms"])
                    if gap < new_mid_cnt * 40:
                        prefix_len -= 1
                elif suffix_len > 0:
                    line_start_ms = int(line.get("start_ms", old_toks[0]["start_ms"]))
                    gap = int(old_toks[m_old - suffix_len]["start_ms"]) - line_start_ms
                    if gap < new_mid_cnt * 40:
                        suffix_len -= 1

            old_mid = old_toks[prefix_len : m_old - suffix_len]
            new_mid = g2p_toks[prefix_len : n_new - suffix_len]

            if old_mid:
                span_start = int(old_mid[0]["start_ms"])
                span_end = int(old_mid[-1]["end_ms"])
            elif prefix_len > 0 and suffix_len > 0:
                span_start = int(old_toks[prefix_len - 1]["end_ms"])
                span_end = int(old_toks[m_old - suffix_len]["start_ms"])
            elif prefix_len > 0:
                prev_end = int(old_toks[prefix_len - 1]["end_ms"])
                span_start = prev_end
                span_end = max(int(line.get("end_ms", prev_end)), prev_end + len(new_mid) * 200)
            elif suffix_len > 0:
                next_start = int(old_toks[m_old - suffix_len]["start_ms"])
                span_end = next_start
                span_start = max(0, min(int(line.get("start_ms", 0)), next_start - len(new_mid) * 200))
            else:
                span_start = int(line.get("start_ms", 0))
                span_end = max(span_start + len(new_mid) * 40, int(line.get("end_ms", span_start + len(new_mid) * 280)))

            prefix_toks: List[dict] = []
            for idx_p in range(prefix_len):
                tok_copy = dict(old_toks[idx_p])
                g_p = g2p_toks[idx_p]
                tok_copy["text"] = g_p.text
                tok_copy["ruby"] = g_p.ruby
                tok_copy["lang"] = g_p.lang
                prefix_toks.append(tok_copy)

            mid_toks: List[dict] = []
            if new_mid:
                self._token_rev_seq = getattr(self, "_token_rev_seq", 0) + 1
                rev_tag = f"{lid}_e{self._token_rev_seq}"
                k_mid = len(new_mid)
                eff_start = max(0, int(span_start))
                eff_end = max(eff_start + k_mid, int(span_end))
                total_span = eff_end - eff_start
                min_step = 40 if total_span >= k_mid * 40 else (20 if total_span >= k_mid * 20 else max(1, total_span // k_mid))
                weights = [max(0.4, float(g.phoneme_weight)) for g in new_mid]
                total_w = sum(weights) or float(k_mid)
                cursor = eff_start
                for idx_m, (g_m, w_m) in enumerate(zip(new_mid, weights)):
                    if idx_m == k_mid - 1:
                        e_ms = eff_end
                    else:
                        rem_min = (k_mid - 1 - idx_m) * min_step
                        dur = max(min_step, int(round(total_span * (w_m / total_w))))
                        e_ms = min(eff_end - rem_min, cursor + dur)
                    mid_toks.append(
                        {
                            "token_id": f"{rev_tag}_M{idx_m + 1}",
                            "text": g_m.text,
                            "ruby": g_m.ruby,
                            "start_ms": cursor,
                            "end_ms": max(cursor + 1, e_ms),
                            "confidence": 0.75,
                            "status": "needs_review",
                            "lang": g_m.lang,
                            "sub_curves": [],
                            "review_reason": "text_edited",
                        }
                    )
                    cursor = mid_toks[-1]["end_ms"]

            suffix_toks: List[dict] = []
            for idx_s in range(suffix_len):
                old_s_idx = m_old - suffix_len + idx_s
                new_s_idx = n_new - suffix_len + idx_s
                tok_copy = dict(old_toks[old_s_idx])
                g_s = g2p_toks[new_s_idx]
                tok_copy["text"] = g_s.text
                tok_copy["ruby"] = g_s.ruby
                tok_copy["lang"] = g_s.lang
                suffix_toks.append(tok_copy)

            final_toks = prefix_toks + mid_toks + suffix_toks
            for idx_f, tk in enumerate(final_toks):
                s_f = max(0, int(tk["start_ms"]))
                if idx_f > 0:
                    s_f = max(s_f, int(final_toks[idx_f - 1]["end_ms"]))
                e_f = max(s_f + 1, int(tk["end_ms"]))
                tk["start_ms"] = s_f
                tk["end_ms"] = e_f

            line["tokens"] = final_toks
            if final_toks:
                line["start_ms"] = final_toks[0]["start_ms"]
                line["end_ms"] = final_toks[-1]["end_ms"]

        new_tid = line["tokens"][0]["token_id"]
        self.timeline_widget.selected_token_id = new_tid
        self._persist_project("edit_line_text_splits")
        self._refresh_views()
        self._on_token_selected(lid, new_tid)

    def _on_selected_line_edited(self) -> None:
        if not self.project or not self.timeline_widget.selected_line_id:
            return
        lid = self.timeline_widget.selected_line_id
        for l in self.project["lines"]:
            if l["line_id"] == lid:
                l["role"] = self.line_role_combo.currentData()
                if hasattr(self, "line_slot_combo"):
                    l["layout_slot"] = self.line_slot_combo.currentData() or "auto"
                trans = self.ed_line_trans.text().strip()
                l["translation_text"] = trans if trans else None
                break
        self._persist_project("edit_line_role_trans")
        self._refresh_views()

    def _undo(self) -> None:
        fw = QApplication.focusWidget()
        if self._is_text_input_widget(fw) and hasattr(fw, "undo"):
            fw.undo()
            return
        if self.db is not None:
            if getattr(self, "_preference_undo_depth", 0) >= getattr(self, "preferences", {}).get("max_undo_steps", 100):
                return
            res = self.db.undo()
            if res:
                self._preference_undo_depth = getattr(self, "_preference_undo_depth", 0) + 1
                self.project = json.loads(res)
                self._is_dirty = True
                self._restore_project_metadata_controls()
                self._sync_style_controls_from_project()
                self._refresh_views()

    def _redo(self) -> None:
        fw = QApplication.focusWidget()
        if self._is_text_input_widget(fw) and hasattr(fw, "redo"):
            fw.redo()
            return
        if self.db is not None:
            res = self.db.redo()
            if res:
                self._preference_undo_depth = max(0, getattr(self, "_preference_undo_depth", 0) - 1)
                self.project = json.loads(res)
                self._is_dirty = True
                self._restore_project_metadata_controls()
                self._sync_style_controls_from_project()
                self._refresh_views()

    @staticmethod
    def _resolve_reopened_media_path(raw_path: Optional[str], kproj_dir: Optional[Path]) -> Optional[str]:
        if not raw_path:
            return None
        raw_str = str(raw_path).strip()
        if not raw_str:
            return None
        p = Path(raw_str)
        # Relative references belong to the project directory, not the process CWD.
        if not p.is_absolute() and kproj_dir is not None:
            relative = kproj_dir / raw_str.replace("\\", "/")
            if relative.is_file():
                return str(relative.resolve())
        if p.is_file():
            return str(p)
        # Extract filename cross-platform so Windows paths (C:\...\x.mov) relink on macOS and vice versa
        fname = raw_str.replace("\\", "/").rsplit("/", 1)[-1]
        if kproj_dir is not None and fname:
            cand = kproj_dir / fname
            if cand.is_file():
                return str(cand)
        return None

    def open_project_file(self, path: str, background: bool = False) -> None:
        if not path or karaoke_pybridge is None:
            return
        # Validate before replacing the current project or stopping its playback.
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        new_db = karaoke_pybridge.PyProjectDatabase(path)
        loaded_project = json.loads(new_db.load_project())
        self._sim_timer.stop()
        self._is_playing = False
        self._playhead_ms = 0
        self._active_playback_path = None
        self._bg_loaded_path = None
        self._playback_source_path = None
        self._video_sink_owner = None
        self._primary_initial_frame_primed = False
        self._bg_initial_frame_primed = False
        self._imported_line_anchors = []
        for player in (self._media_player, self._bg_video_player):
            self._safe_stop_player(player, detach_sink=True, clear_source=True)
        self.preview_widget.clear_live_video_frame()
        self.preview_widget.renderer.clear_cache()
        self.timeline_widget.set_playhead_ms(0)
        self.timeline_widget.waveform_buckets = []
        self.timeline_widget.vocal_waveform_buckets = []
        self.timeline_widget.mix_waveform_buckets = []
        if hasattr(self.timeline_widget, "audio_tracks"):
            self.timeline_widget.audio_tracks = []
        self.timeline_widget.mel_image = None
        self.timeline_widget.audio_duration_ms = 0
        self.timeline_widget.beat_times_ms = []
        if getattr(self, "_audio_mixer", None) is not None:
            self._audio_mixer.clear_tracks()
            self._use_multitrack_mixer = False
        self._reset_media_track_enables()

        self.db = new_db
        self.project = loaded_project
        self.project_db_path = path
        self._preference_undo_depth = 0
        from app.preferences_runtime import remember_project
        remember_project(path)
        kproj_dir = Path(path).resolve().parent

        bg_res = self._resolve_reopened_media_path(self.project.get("background_media_path"), kproj_dir)
        src_res = self._resolve_reopened_media_path(self.project.get("source_media_path"), kproj_dir)
        audio_res = self._resolve_reopened_media_path(self.project.get("audio_path"), kproj_dir)
        inst_res = self._resolve_reopened_media_path(self.project.get("instrumental_audio_path"), kproj_dir)
        vocal_res = self._resolve_reopened_media_path(self.project.get("vocal_stem_path"), kproj_dir)

        video_source = (
            bg_res
            if (bg_res and is_video_file(bg_res))
            else (src_res if (src_res and is_video_file(src_res)) else None)
        )
        display_media = src_res or video_source or audio_res or ""
        mix_load_path = audio_res or src_res or video_source

        if video_source and not bg_res:
            bg_res = video_source
        if bg_res:
            self.project["background_media_path"] = bg_res
        if src_res:
            self.project["source_media_path"] = src_res
        elif display_media and not self.project.get("source_media_path"):
            self.project["source_media_path"] = display_media
        if audio_res:
            self.project["audio_path"] = audio_res
        if vocal_res:
            self.project["vocal_stem_path"] = vocal_res
        if inst_res:
            self.project["instrumental_audio_path"] = inst_res

        for trk in self.project.get("audio_tracks") or []:
            if isinstance(trk, dict):
                f_res = self._resolve_reopened_media_path(trk.get("file_path"), kproj_dir)
                w_res = self._resolve_reopened_media_path(trk.get("wav_path"), kproj_dir)
                if f_res:
                    trk["file_path"] = f_res
                if w_res:
                    trk["wav_path"] = w_res
                elif f_res:
                    trk["wav_path"] = None

        # Keep missing references available for relinking instead of silently replacing them.
        self._audio_path = self.project.get("source_media_path") or display_media
        self._bg_media_path = self.project.get("background_media_path") or ""
        self._inst_override_path = self.project.get("instrumental_audio_path") or ""
        has_updates_toggle = hasattr(self, "setUpdatesEnabled")
        if has_updates_toggle:
            self.setUpdatesEnabled(False)
        try:
            self.ed_title.setText(self.project.get("title") or "")
            self.ed_artist.setText(self.project.get("artist") or "")
            self.lbl_audio_path.setText(display_media)
            self.ed_bg_media.setText(self._bg_media_path)
            self.ed_inst_audio.setText(self._inst_override_path)

            lines = self.project.get("lines") or []
            if lines:
                role_prefix = {"male": "[男]", "female": "[女]", "chorus": "[合]"}
                reconstructed = []
                for ln in lines:
                    tag = role_prefix.get(ln.get("role", "default"), "")
                    txt = "".join(str(t.get("text", "")) for t in ln.get("tokens", []))
                    if txt:
                        reconstructed.append(f"{tag}{txt}")
                self.txt_lyrics.blockSignals(True)
                self.txt_lyrics.setPlainText("\n".join(reconstructed))
                self.txt_lyrics.blockSignals(False)
            else:
                self.txt_lyrics.clear()

            self._is_dirty = False
            self._sync_style_controls_from_project()
            self._update_media_status_banner()
            self._refresh_views()
            self.btn_play.setText("")
            self.btn_play.setToolTip(f"{tr(self.ui_lang, 'btn_play')} (Space)")
        finally:
            if has_updates_toggle:
                self.setUpdatesEnabled(True)

        had_saved_media = bool(
            self.project.get("audio_path")
            or self.project.get("background_media_path")
            or self.project.get("source_media_path")
        )
        if mix_load_path:
            separate_video = (
                video_source
                if (video_source and mix_load_path != video_source and is_video_file(video_source))
                else None
            )
            if background and hasattr(self, "_begin_project_open_modal"):
                self._begin_project_open_modal(Path(path).name)
                try:
                    self._load_project_audio_tracks(
                        mix_load_path,
                        vocal_res,
                        probe_video=bool(video_source and mix_load_path == video_source),
                        probe_video_path=separate_video,
                        background=True,
                        preserve_clean=True,
                    )
                    if hasattr(self, "_load_secondary_project_audio_tracks"):
                        self._load_secondary_project_audio_tracks(background=True)
                finally:
                    if not getattr(self, "_project_open_workers", None):
                        self._project_open_modal_active = False
                        self._close_modal_progress()
            else:
                self._load_project_audio_tracks(
                    mix_load_path,
                    vocal_res,
                    probe_video=bool(video_source and mix_load_path == video_source),
                    background=background,
                    preserve_clean=True,
                )
                if separate_video:
                    try:
                        vinfo = probe_media_info(separate_video)
                    except Exception:
                        vinfo = {}
                    self._match_export_quality_to_video(vinfo, media_path=separate_video)
                if hasattr(self, "_load_secondary_project_audio_tracks"):
                    self._load_secondary_project_audio_tracks(background=background)
            self.statusBar().showMessage(
                tr(self.ui_lang, "msg_project_opened", name=Path(path).name), 4000
            )
        else:
            if self._bg_media_path:
                self._apply_playback_speed(self._playback_rate)
            if had_saved_media:
                self.statusBar().showMessage(tr(self.ui_lang, "msg_project_missing_media"), 6000)
            else:
                self.statusBar().showMessage(
                    tr(self.ui_lang, "msg_project_opened", name=Path(path).name), 4000
                )

    def _open_project_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr(self.ui_lang, "dlg_open_kproj"), self._default_dialog_path(), "Karaoke Project (*.kproj)"
        )
        if path:
            self._remember_open_dir(path)
            self.open_project_file(path, background=True)

    def _save_project_dialog(self) -> bool:
        default_name = f"{sanitize_filename(self.ed_title.text(), 'song')}.kproj"
        path, _ = QFileDialog.getSaveFileName(
            self, tr(self.ui_lang, "dlg_save_kproj"), self._default_dialog_path(default_name), "Karaoke Project (*.kproj)"
        )
        if path and karaoke_pybridge is not None and self.project is not None:
            self._remember_open_dir(path)
            if Path(path).suffix == "":
                path = f"{path}.kproj"
            self._sync_project_metadata_for_save()
            new_db = karaoke_pybridge.PyProjectDatabase(path)
            new_db.save_project(json.dumps(self.project), "save_as", True)
            self.db = new_db
            self.project_db_path = path
            from app.preferences_runtime import remember_project
            remember_project(path)
            self._is_dirty = False
            self._update_project_badge()
            self.statusBar().showMessage(
                tr(self.ui_lang, "msg_project_saved", name=Path(path).name), 3000
            )
            return True
        return False

    def _export_kpack_dialog(self, out_path: Optional[str] = None) -> Optional[Path]:
        if not self.project:
            return None
        if not out_path:
            default_name = f"{sanitize_filename(str(self.project.get('title') or ''), 'project')}.kpack"
            out_path, _ = QFileDialog.getSaveFileName(
                self, "导出工程归档包 (.kpack)", self._default_dialog_path(default_name), "Karaoke Pack (*.kpack)"
            )
        if not out_path:
            return None
        self._remember_open_dir(out_path)
        self._sync_project_metadata_for_save()
        return export_kpack(self.project, out_path, db_path=self.project_db_path)

    def _import_kpack_dialog(
        self,
        kpack_path: Optional[str] = None,
        extract_dir: Optional[str] = None,
    ) -> Optional[dict]:
        if not kpack_path:
            kpack_path, _ = QFileDialog.getOpenFileName(
                self, "导入工程归档包 (.kpack)", self._default_dialog_path(), "Karaoke Pack (*.kpack)"
            )
        if not kpack_path:
            return None
        self._remember_open_dir(kpack_path)
        dest = (
            Path(extract_dir)
            if extract_dir
            else Path(tempfile.gettempdir()) / "lyricpulse_kpack_imports" / Path(kpack_path).stem
        )
        proj = import_kpack(kpack_path, dest)
        kproj = dest / "project.kproj"
        if karaoke_pybridge is not None and kproj.exists():
            self.open_project_file(str(kproj), background=True)
            return self.project
        self.project = proj
        self.db = None
        self.project_db_path = None
        self._restore_project_metadata_controls()
        audio_p = proj.get("audio_path")
        if audio_p and Path(audio_p).exists():
            self.lbl_audio_path.setText(audio_p)
            self._load_project_audio_tracks(audio_p, proj.get("vocal_stem_path"))
        if proj.get("instrumental_audio_path"):
            self.ed_inst_audio.setText(proj["instrumental_audio_path"])
        if proj.get("background_media_path"):
            self.ed_bg_media.setText(proj["background_media_path"])
        self._is_dirty = False
        self._sync_style_controls_from_project()
        self._refresh_views()
        return proj

    def _open_model_manager(self) -> None:
        dlg = SettingsDialog(self, self, initial_page="ai_models")
        dlg.exec()

    def _open_project_settings(self) -> None:
        dlg = ProjectSettingsDialog(self, self)
        dlg.exec()

    def _open_shortcuts_dialog(self) -> None:
        dlg = SettingsDialog(self, self, initial_page="shortcuts")
        dlg.exec()

    # --- Exports ---

    _EXPORT_FORMAT_META = {
        "mp4_h264": ("composite", "mp4", "h264", False),
        "mp4_h265": ("composite", "mp4", "hevc", False),
        "mov_prores422": ("prores_422", "mov", "prores_422", False),
        "mov_prores4444": ("prores", "mov", "prores_4444", True),
        "mov_hevc_alpha": ("hevc_alpha", "mov", "hevc_alpha", True),
        "mov_qtrle": ("qtrle", "mov", "qtrle", True),
        "webm_alpha": ("webm", "webm", "vp9_alpha", True),
        "png_seq": ("png_sequence", "png", "png", True),
    }

    _BURN_IN_FORMAT_KEYS = ("mp4_h264", "mp4_h265", "mov_prores422")
    _ALPHA_FORMAT_KEYS = ("mov_prores4444", "mov_hevc_alpha", "webm_alpha", "mov_qtrle", "png_seq")
    _EXPORT_FORMAT_I18N = {
        "mp4_h264": "fmt_mp4_h264",
        "mp4_h265": "fmt_mp4_h265",
        "mov_prores422": "fmt_mov_prores422",
        "mov_prores4444": "fmt_mov_prores4444",
        "mov_hevc_alpha": "fmt_mov_hevc_alpha",
        "webm_alpha": "fmt_webm_alpha",
        "mov_qtrle": "fmt_mov_qtrle",
        "png_seq": "fmt_png_seq",
    }
    _EXPORT_FORMAT_SHORT = {
        "mp4_h264": "MP4 · H.264",
        "mp4_h265": "MP4 · HEVC",
        "mov_prores422": "MOV · ProRes 422",
        "mov_prores4444": "MOV · ProRes 4444 Alpha",
        "mov_hevc_alpha": "MOV · HEVC Alpha",
        "webm_alpha": "WebM · VP9 Alpha",
        "mov_qtrle": "MOV · QuickTime RLE",
        "png_seq": "PNG · RGBA",
    }

    def _rebuild_export_format_options(self) -> None:
        if not hasattr(self, "export_format_combo"):
            return
        L = self.ui_lang
        mode_k = getattr(self, "_export_panel_mode", "burn_in")
        keys = self._ALPHA_FORMAT_KEYS if mode_k == "alpha" else self._BURN_IN_FORMAT_KEYS
        saved = self._alpha_format_key if mode_k == "alpha" else self._burn_in_format_key
        combo = self.export_format_combo
        combo.blockSignals(True)
        try:
            combo.clear()
            for fk in keys:
                combo.addItem(tr(L, self._EXPORT_FORMAT_I18N[fk]), fk)
            idx = combo.findData(saved)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            combo.blockSignals(False)

    def _sync_inst_row_visibility(self) -> None:
        if not hasattr(self, "row_inst_audio"):
            return
        mode_k = getattr(self, "_export_panel_mode", "burn_in")
        audio_cfg = self.export_audio_combo.currentData() if hasattr(self, "export_audio_combo") else "dual"
        show_inst = (mode_k == "burn_in") or (audio_cfg in ("dual", "inst_only", "all_enabled"))
        self.row_inst_audio.setVisible(show_inst)

    def _apply_export_mode_visibility(self) -> None:
        mode_k = getattr(self, "_export_panel_mode", "burn_in")
        is_video_mode = mode_k in ("burn_in", "alpha")
        for attr in ("sec_export_video", "sec_export_media", "sec_export_output"):
            sec = getattr(self, attr, None)
            if sec is not None:
                sec.setVisible(is_video_mode)
        if hasattr(self, "sub_box"):
            self.sub_box.setVisible(mode_k == "subtitles")
        if hasattr(self, "row_alpha_channel"):
            self.row_alpha_channel.setVisible(mode_k == "alpha")
        if hasattr(self, "row_bg_media"):
            self.row_bg_media.setVisible(mode_k == "burn_in")
        self._sync_inst_row_visibility()

    def _set_export_panel_mode(self, mode_key: str) -> None:
        if mode_key not in ("burn_in", "alpha", "subtitles"):
            mode_key = "burn_in"
        prev_mode = getattr(self, "_export_panel_mode", "burn_in")
        if prev_mode == "burn_in" and hasattr(self, "export_format_combo"):
            cur_f = self.export_format_combo.currentData()
            if cur_f in self._BURN_IN_FORMAT_KEYS:
                self._burn_in_format_key = cur_f
            if hasattr(self, "export_audio_combo") and self.export_audio_combo.currentData():
                self._burn_in_audio_cfg = self.export_audio_combo.currentData()
        elif prev_mode == "alpha" and hasattr(self, "export_format_combo"):
            cur_f = self.export_format_combo.currentData()
            if cur_f in self._ALPHA_FORMAT_KEYS:
                self._alpha_format_key = cur_f
            if hasattr(self, "export_audio_combo") and self.export_audio_combo.currentData():
                self._alpha_audio_cfg = self.export_audio_combo.currentData()

        self._export_panel_mode = mode_key
        btn_map = {
            "burn_in": getattr(self, "btn_exp_mode_burn", None),
            "alpha": getattr(self, "btn_exp_mode_alpha", None),
            "subtitles": getattr(self, "btn_exp_mode_subs", None),
        }
        for k, b in btn_map.items():
            if b is not None:
                b.setChecked(k == mode_key)

        if mode_key in ("burn_in", "alpha"):
            self._rebuild_export_format_options()
            if hasattr(self, "export_audio_combo"):
                target_audio = self._alpha_audio_cfg if mode_key == "alpha" else self._burn_in_audio_cfg
                self.export_audio_combo.blockSignals(True)
                try:
                    a_idx = self.export_audio_combo.findData(target_audio)
                    if a_idx >= 0:
                        self.export_audio_combo.setCurrentIndex(a_idx)
                finally:
                    self.export_audio_combo.blockSignals(False)

        self._apply_export_mode_visibility()
        self._on_export_format_changed()
        self._update_export_cta_text()
        self._update_export_summary()

    def _sync_export_media_pills(self) -> None:
        L = self.ui_lang
        if hasattr(self, "bg_file_pill") and hasattr(self, "ed_bg_media"):
            self.bg_file_pill.set_file_path(
                self.ed_bg_media.text().strip(),
                empty_text=tr(L, "bg_ph"),
            )
        if hasattr(self, "inst_file_pill") and hasattr(self, "ed_inst_audio"):
            self.inst_file_pill.set_file_path(
                self.ed_inst_audio.text().strip(),
                empty_text=tr(L, "inst_ph"),
                is_instrumental=True,
                cache_matched_text=tr(L, "inst_cache_matched"),
            )
        if hasattr(self, "lbl_export_summary"):
            self._update_export_summary()

    def _on_export_audio_changed(self) -> None:
        if hasattr(self, "export_audio_combo"):
            val = self.export_audio_combo.currentData()
            if getattr(self, "_export_panel_mode", "burn_in") == "alpha" and val:
                self._alpha_audio_cfg = val
            elif getattr(self, "_export_panel_mode", "burn_in") == "burn_in" and val:
                self._burn_in_audio_cfg = val
        self._sync_inst_row_visibility()
        self._update_export_summary()

    def _get_export_selected_range_ms(self) -> Optional[Tuple[int, int]]:
        if (
            hasattr(self, "btn_scope_range")
            and self.btn_scope_range.isEnabled()
            and self.btn_scope_range.isChecked()
        ):
            return self._get_active_in_out_range_ms()
        if hasattr(self, "btn_scope_full") and self.btn_scope_full.isChecked():
            return None
        return self._get_active_in_out_range_ms()

    def _select_subtitle_export_format(self, fmt_key: str) -> None:
        self._selected_sub_format = fmt_key
        card = getattr(self, "_sub_cards", {}).get(fmt_key)
        if card is not None:
            card.setChecked(True)
        self._update_export_summary()

    def _export_subtitle_by_key(self, fmt_key: str) -> None:
        self._select_subtitle_export_format(fmt_key)
        dispatch = {
            "ass": self._export_ass,
            "srt": self._export_srt,
            "lrc": self._export_lrc,
            "elrc": self._export_elrc,
        }
        fn = dispatch.get(fmt_key)
        if fn is not None:
            fn()

    def _run_export_cta(self) -> None:
        if getattr(self, "_export_panel_mode", "burn_in") == "subtitles":
            self._export_subtitle_by_key(getattr(self, "_selected_sub_format", "ass"))
        else:
            self._run_selected_video_export()

    def _update_export_cta_text(self) -> None:
        if not hasattr(self, "btn_burn_in_export"):
            return
        L = self.ui_lang
        if getattr(self, "_export_panel_mode", "burn_in") == "subtitles":
            self.btn_burn_in_export.setText(tr(L, "btn_export_sub_cta"))
        else:
            self.btn_burn_in_export.setText(tr(L, "btn_start_render_export"))

    def _update_export_summary(self) -> None:
        if not hasattr(self, "lbl_export_summary"):
            return
        L = self.ui_lang
        mode_k = getattr(self, "_export_panel_mode", "burn_in")
        if mode_k == "subtitles":
            if hasattr(self, "lbl_export_summary_icon"):
                self.lbl_export_summary_icon.hide()
            sub_k = getattr(self, "_selected_sub_format", "ass")
            fmt_tag = tr(L, f"sub_card_{sub_k}_title").lstrip(".")
            desc = tr(L, f"sub_card_{sub_k}_desc").split("·")[0].strip()
            line_count = len((self.project or {}).get("lines") or [])
            self.lbl_export_summary.setText(
                tr(L, "exp_sum_sub_lines", fmt=fmt_tag, desc=desc, count=line_count)
            )
            return

        is_alpha = mode_k == "alpha"
        if hasattr(self, "lbl_export_summary_icon"):
            self.lbl_export_summary_icon.setVisible(is_alpha)
        fmt_key = self.export_format_combo.currentData() if hasattr(self, "export_format_combo") else None
        if not fmt_key:
            fmt_key = self._alpha_format_key if is_alpha else self._burn_in_format_key
        fmt_short = self._EXPORT_FORMAT_SHORT.get(fmt_key, str(fmt_key))

        res_data = self.export_res_combo.currentData() if hasattr(self, "export_res_combo") else (1920, 1080)
        out_w, out_h = res_data if isinstance(res_data, (tuple, list)) and len(res_data) == 2 else (1920, 1080)
        out_fps = self.export_fps_combo.currentData() if hasattr(self, "export_fps_combo") else 60
        fps_str = f"{format_frame_rate(out_fps or 60)}fps"

        parts = [fmt_short, f"{int(out_w)}×{int(out_h)}", fps_str]
        audio_cfg = self.export_audio_combo.currentData() if hasattr(self, "export_audio_combo") else "dual"
        audio_sum_map = {
            "dual": "exp_sum_dual",
            "inst_only": "exp_sum_inst",
            "orig": "exp_sum_orig",
            "all_enabled": "exp_sum_all",
            "mute": "exp_sum_mute",
        }
        if mode_k == "burn_in" or audio_cfg != "mute":
            parts.append(tr(L, audio_sum_map.get(audio_cfg, "exp_sum_dual")))

        io_rng = self._get_export_selected_range_ms()
        if io_rng is not None:
            parts.append(
                tr(
                    L,
                    "exp_sum_range",
                    start=self._format_timecode(io_rng[0])[:5],
                    end=self._format_timecode(io_rng[1])[:5],
                )
            )
        else:
            parts.append(tr(L, "exp_sum_full"))
        self.lbl_export_summary.setText(" · ".join(parts))

    def _set_render_footer_busy(self, rendering: bool) -> None:
        if hasattr(self, "btn_burn_in_export"):
            self.btn_burn_in_export.setVisible(not rendering)
            self.btn_burn_in_export.setEnabled(not rendering)
        if hasattr(self, "export_progress_wrap"):
            self.export_progress_wrap.setVisible(rendering)
        if hasattr(self, "btn_cancel_render"):
            self.btn_cancel_render.setEnabled(rendering)

    def _on_export_format_changed(self) -> None:
        fmt_key = self.export_format_combo.currentData() if hasattr(self, "export_format_combo") else None
        if not fmt_key:
            fmt_key = self._alpha_format_key if getattr(self, "_export_panel_mode", "burn_in") == "alpha" else self._burn_in_format_key
        if fmt_key in self._BURN_IN_FORMAT_KEYS:
            self._burn_in_format_key = fmt_key
        elif fmt_key in self._ALPHA_FORMAT_KEYS:
            self._alpha_format_key = fmt_key
        _kind, cont, codec, _alpha = self._EXPORT_FORMAT_META.get(
            fmt_key, ("composite", "mp4", "h264", False)
        )
        if cont in ("mp4", "mkv", "mov", "webm") and hasattr(self, "comp_container"):
            idx = self.comp_container.findData(cont)
            if idx >= 0:
                self.comp_container.setCurrentIndex(idx)
        if codec in ("h264", "hevc") and hasattr(self, "comp_codec_combo"):
            idx = self.comp_codec_combo.findData(codec)
            if idx >= 0:
                self.comp_codec_combo.setCurrentIndex(idx)
        self._update_export_alpha_badge()
        self._update_export_summary()

    def _update_export_alpha_badge(self) -> None:
        if not hasattr(self, "lbl_alpha_badge") or not hasattr(self, "export_format_combo"):
            return
        L = self.ui_lang
        fmt_key = self.export_format_combo.currentData() or (
            self._alpha_format_key if getattr(self, "_export_panel_mode", "burn_in") == "alpha" else self._burn_in_format_key
        )
        _, _, _, supports_alpha = self._EXPORT_FORMAT_META.get(
            fmt_key, ("composite", "mp4", "h264", False)
        )
        if supports_alpha:
            self.lbl_alpha_badge.setText(tr(L, "lbl_alpha_badge_yes"))
            self.lbl_alpha_badge.setStyleSheet(
                f"color: {StudioColors.TEXT_PRIMARY}; font-size: 11px; font-weight: 500; background: transparent;"
            )
        else:
            self.lbl_alpha_badge.setText(tr(L, "lbl_alpha_badge_no"))
            self.lbl_alpha_badge.setStyleSheet(
                f"color: {StudioColors.TEXT_SECONDARY}; font-size: 11px; background: transparent;"
            )

    def _update_project_deps_summary(self) -> None:
        proj = self.project or {}
        paths: List[str] = []
        for k in ("audio_path", "vocal_stem_path", "instrumental_audio_path", "background_media_path", "source_media_path"):
            v = str(proj.get(k) or "").strip()
            if v and v not in paths:
                paths.append(v)
        ready = sum(1 for p in paths if Path(p).exists())
        missing = len(paths) - ready
        summary_txt = tr(self.ui_lang, "proj_deps_summary", ready=ready, total=len(paths), missing=missing)
        if hasattr(self, "lbl_proj_deps_val"):
            self.lbl_proj_deps_val.setText(summary_txt)
            col = StudioColors.WARNING if missing > 0 else StudioColors.TEXT_SECONDARY
            self.lbl_proj_deps_val.setStyleSheet(f"color: {col}; font-size: 11px;")
        if hasattr(self, "act_export_deps_status"):
            deps_lbl = tr(self.ui_lang, "lbl_proj_deps").rstrip(":：")
            self.act_export_deps_status.setText(f"{deps_lbl}: {summary_txt}")

    def _cancel_video_render(self) -> None:
        self._render_cancel_requested = True
        dlg = getattr(self, "_modal_progress_dialog", None)
        if dlg is not None and dlg.isVisible():
            dlg.mark_cancelling()
        worker = getattr(self, "_active_export_worker", None)
        if worker is not None:
            worker.cancel()
        if hasattr(self, "btn_cancel_render"):
            self.btn_cancel_render.setEnabled(False)

    def _run_selected_video_export(self) -> None:
        fmt_key = self.export_format_combo.currentData() if hasattr(self, "export_format_combo") else "mp4_h264"
        kind, _cont, _codec, _alpha = self._EXPORT_FORMAT_META.get(
            fmt_key, ("composite", "mp4", "h264", False)
        )
        self._export_video_mode(kind)

    @staticmethod
    def _join_line_text_for_export(line: dict) -> str:
        raw = str(line.get("raw_text") or "").strip()
        if raw:
            return raw
        toks = [str(t.get("text") or "") for t in (line.get("tokens") or []) if str(t.get("text") or "")]
        if not toks:
            return ""
        out: List[str] = []
        for tok in toks:
            if out and tok.isascii() and out[-1][-1:].isascii() and not tok[0] in ",.!?;:'\"":
                out.append(" " + tok)
            else:
                out.append(tok)
        return "".join(out)

    @classmethod
    def compile_plain_lrc(cls, project: dict) -> str:
        out: List[str] = []
        title = str(project.get("title") or "").strip()
        artist = str(project.get("artist") or "").strip()
        if title:
            out.append(f"[ti:{title}]")
        if artist:
            out.append(f"[ar:{artist}]")
        for line in project.get("lines") or []:
            ms = max(0, int(line.get("start_ms", 0)))
            mm = ms // 60000
            ss = (ms % 60000) / 1000.0
            txt = cls._join_line_text_for_export(line)
            if txt:
                out.append(f"[{mm:02d}:{ss:05.2f}]{txt}")
        return "\n".join(out) + ("\n" if out else "")

    def _export_ass(self) -> None:
        if not self.project or karaoke_pybridge is None:
            return
        L = self.ui_lang
        prefix = self._export_media_name_prefix()
        path, _ = QFileDialog.getSaveFileName(
            self, tr(L, "dlg_export_ass"), self._default_export_path(f"{prefix}karaoke.ass"), "ASS Subtitles (*.ass)"
        )
        if path:
            self._remember_export_dir(path)
            content = compile_phonetic_ass(json.dumps(self.project))
            Path(path).write_text(content, encoding="utf-8")
            QMessageBox.information(self, tr(L, "dlg_export_complete"), tr(L, "msg_export_saved", path=path))

    def _export_srt(self) -> None:
        if not self.project or karaoke_pybridge is None:
            return
        L = self.ui_lang
        prefix = self._export_media_name_prefix()
        path, _ = QFileDialog.getSaveFileName(
            self, tr(L, "dlg_export_srt"), self._default_export_path(f"{prefix}karaoke.srt"), "SRT Subtitles (*.srt)"
        )
        if path:
            self._remember_export_dir(path)
            content = karaoke_pybridge.compile_srt(json.dumps(self.project))
            Path(path).write_text(content, encoding="utf-8")
            QMessageBox.information(self, tr(L, "dlg_export_complete"), tr(L, "msg_export_saved", path=path))

    def _export_lrc(self) -> None:
        if not self.project:
            return
        L = self.ui_lang
        prefix = self._export_media_name_prefix()
        path, _ = QFileDialog.getSaveFileName(
            self, tr(L, "dlg_export_lrc"), self._default_export_path(f"{prefix}karaoke.lrc"), "LRC Lyrics (*.lrc)"
        )
        if path:
            self._remember_export_dir(path)
            content = self.compile_plain_lrc(self.project)
            Path(path).write_text(content, encoding="utf-8")
            QMessageBox.information(self, tr(L, "dlg_export_complete"), tr(L, "msg_export_saved", path=path))

    def _export_elrc(self) -> None:
        if not self.project or karaoke_pybridge is None:
            return
        L = self.ui_lang
        prefix = self._export_media_name_prefix()
        path, _ = QFileDialog.getSaveFileName(
            self, tr(L, "dlg_export_elrc"), self._default_export_path(f"{prefix}karaoke.lrc"), "Enhanced LRC (*.lrc)"
        )
        if path:
            self._remember_export_dir(path)
            content = karaoke_pybridge.compile_elrc(json.dumps(self.project))
            Path(path).write_text(content, encoding="utf-8")
            QMessageBox.information(self, tr(L, "dlg_export_complete"), tr(L, "msg_export_saved", path=path))

    def _browse_bg_media(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr(self.ui_lang, "dlg_open_bg_title"), self._default_dialog_path(), VIDEO_AND_IMAGE_DIALOG_FILTER
        )
        if path:
            self._remember_open_dir(path)
            self._bg_media_path = path
            self.ed_bg_media.setText(path)
            if self.project is not None:
                self.project["background_media_path"] = path
            self.preview_widget.clear_live_video_frame()
            if not self.lbl_audio_path.text().strip() and is_video_file(path):
                self._audio_path = path
                self.lbl_audio_path.setText(path)
                self._load_audio_into_timeline_and_player(
                    path,
                    source="mix",
                    set_as_player_source=True,
                    probe_video=True,
                    background=True,
                )
            else:
                if is_video_file(path):
                    try:
                        vinfo = probe_media_info(path)
                    except Exception:
                        vinfo = {}
                    self._match_export_quality_to_video(vinfo, media_path=path)
                self._apply_playback_speed(self._playback_rate)
            self._update_media_status_banner()
            self._sync_project_to_db_quietly()
            self._refresh_views()

    def _browse_inst_audio(self) -> None:
        title = tr(self.ui_lang, "lbl_inst_audio").rstrip(":：")
        path, _ = QFileDialog.getOpenFileName(
            self, title, self._default_dialog_path(), "Audio (*.wav *.mp3 *.flac *.m4a)"
        )
        if path:
            self._remember_open_dir(path)
            self.ed_inst_audio.setText(path)
            if self.project is not None:
                self.project["instrumental_audio_path"] = path
                self._upsert_secondary_stem_track(
                    path,
                    role="minus_one",
                    name=Path(path).stem or "Minus-One",
                    enabled=True,
                    background=True,
                )
            self._persist_project("import_instrumental_stem")
            self._refresh_views()

    def _build_composite_mode_dict(
        self,
        proj: dict,
        out_path: str,
        container: str = "mp4",
        codec: str = "h264",
        mode_name: str = "composite_video",
    ) -> dict:
        bg = proj.get("background_media_path") or self.ed_bg_media.text().strip() or None
        orig_audio = proj.get("audio_path") or self._resolve_active_media_path()
        if not bg and orig_audio and is_video_file(orig_audio):
            bg = orig_audio
        if not orig_audio and bg and is_video_file(bg) and Path(bg).exists():
            orig_audio = bg  # Demux in the export worker, never on the GUI thread.
        is_img = bool(bg and is_image_file(bg))
        audio_cfg = self.export_audio_combo.currentData() if hasattr(self, "export_audio_combo") else "dual"
        if audio_cfg == "mute":
            orig_audio = ""
            inst = None
        tracks = list(proj.get("audio_tracks") or [])
        master_trk = next((t for t in tracks if t.get("role") == "master"), tracks[0] if tracks else None)
        inst_trk = (
            next((t for t in tracks if t.get("role") == "minus_one" and t is not master_trk), None)
            or next(
                (t for t in tracks if t is not master_trk and t.get("role") != "ai_instrumental" and t.get("enabled", True)),
                None,
            )
            or next((t for t in tracks if t is not master_trk and t.get("role") != "ai_instrumental"), None)
            or next((t for t in tracks if t.get("role") == "ai_instrumental"), None)
            or (tracks[1] if len(tracks) > 1 else None)
        )

        if audio_cfg != "mute":
            inst = (
                (proj.get("instrumental_audio_path") or self.ed_inst_audio.text().strip() or None)
                if audio_cfg != "orig"
                else None
            )
        inst_offset_ms = int(inst_trk.get("offset_ms", 0)) if inst_trk else 0

        audio_streams: List[dict] = []
        if audio_cfg == "mute":
            audio_streams = []
        elif audio_cfg == "all_enabled" and tracks:
            for idx, trk in enumerate(tracks):
                if not trk.get("enabled", True):
                    continue
                tp = trk.get("wav_path") or trk.get("file_path")
                if tp and Path(str(tp)).exists():
                    audio_streams.append({
                        "path": str(tp),
                        "title": str(trk.get("name") or f"Track {idx + 1}"),
                        "offset_ms": int(trk.get("offset_ms", 0)),
                        "offset_samples_44100": trk.get("offset_samples_44100"),
                        "volume": float(trk.get("volume", 1.0)),
                        "invert_phase": bool(trk.get("invert_phase", False)),
                    })
        elif audio_cfg == "inst_only":
            if inst_trk and (inst_trk.get("wav_path") or inst_trk.get("file_path")):
                tp = str(inst_trk.get("wav_path") or inst_trk.get("file_path"))
                audio_streams.append({
                    "path": tp,
                    "title": "Instrumental",
                    "offset_ms": int(inst_trk.get("offset_ms", 0)),
                    "offset_samples_44100": inst_trk.get("offset_samples_44100"),
                    "volume": float(inst_trk.get("volume", 1.0)),
                    "invert_phase": bool(inst_trk.get("invert_phase", False)),
                })
            elif inst:
                audio_streams.append({
                    "path": str(inst),
                    "title": "Instrumental",
                    "offset_ms": inst_offset_ms,
                    "offset_samples_44100": None,
                    "volume": 1.0,
                    "invert_phase": False,
                })
        elif audio_cfg == "dual":
            m_path = (master_trk.get("wav_path") or master_trk.get("file_path")) if master_trk else orig_audio
            if m_path:
                audio_streams.append({
                    "path": str(m_path),
                    "title": "Original",
                    "offset_ms": int(master_trk.get("offset_ms", 0)) if master_trk else 0,
                    "offset_samples_44100": master_trk.get("offset_samples_44100") if master_trk else None,
                    "volume": float(master_trk.get("volume", 1.0)) if master_trk else 1.0,
                    "invert_phase": bool(master_trk.get("invert_phase", False)) if master_trk else False,
                })
            i_path = (inst_trk.get("wav_path") or inst_trk.get("file_path")) if inst_trk else inst
            if i_path:
                audio_streams.append({
                    "path": str(i_path),
                    "title": "Instrumental",
                    "offset_ms": int(inst_trk.get("offset_ms", 0)) if inst_trk else inst_offset_ms,
                    "offset_samples_44100": inst_trk.get("offset_samples_44100") if inst_trk else None,
                    "volume": float(inst_trk.get("volume", 1.0)) if inst_trk else 1.0,
                    "invert_phase": bool(inst_trk.get("invert_phase", False)) if inst_trk else False,
                })

        return {
            "mode": mode_name,
            "output_path": out_path,
            "background_path": bg,
            "is_background_image": is_img,
            "original_audio_path": orig_audio,
            "instrumental_audio_path": inst,
            "instrumental_offset_ms": inst_offset_ms,
            "audio_streams": audio_streams,
            "container": container,
            "video_codec": codec,
        }

    def _set_export_timeline_locked(self, locked: bool) -> None:
        locked_b = bool(locked)
        self._export_in_progress = locked_b
        if locked_b and getattr(self, "_is_playing", False):
            self._toggle_play()
        if hasattr(self, "timeline_widget"):
            self.timeline_widget.set_locked(locked_b)
        if hasattr(self, "tl_panel"):
            self.tl_panel.setEnabled(not locked_b)
        for btn_attr in ("btn_prores", "btn_hevc_alpha", "btn_qtrle", "btn_webm_alpha"):
            btn = getattr(self, btn_attr, None)
            if btn is not None:
                btn.setEnabled(not locked_b)

    def _export_video_mode(self, kind: str) -> None:
        if not self.project:
            return
        if self._processing_busy():
            self.statusBar().showMessage(tr(self.ui_lang, "batch_busy"), 4000)
            return
        L = self.ui_lang
        prefix = self._export_media_name_prefix()
        if kind == "prores":
            path, _ = QFileDialog.getSaveFileName(
                self,
                tr(L, "fmt_mov_prores4444"),
                self._default_export_path(f"{prefix}overlay_prores4444.mov"),
                "QuickTime MOV (*.mov)",
            )
            if not path:
                return
            self._remember_export_dir(path)
            mode = {"mode": "transparent_pro_res_mov", "output_path": path}
        elif kind == "hevc_alpha":
            path, _ = QFileDialog.getSaveFileName(
                self,
                tr(L, "fmt_mov_hevc_alpha"),
                self._default_export_path(f"{prefix}overlay_hevc_alpha.mov"),
                "QuickTime MOV (*.mov)",
            )
            if not path:
                return
            self._remember_export_dir(path)
            mode = {"mode": "transparent_hevc_alpha_mov", "output_path": path}
        elif kind == "qtrle":
            path, _ = QFileDialog.getSaveFileName(
                self,
                tr(L, "fmt_mov_qtrle"),
                self._default_export_path(f"{prefix}overlay_qtrle.mov"),
                "QuickTime MOV (*.mov)",
            )
            if not path:
                return
            self._remember_export_dir(path)
            mode = {"mode": "transparent_qtrle_mov", "output_path": path}
        elif kind == "webm":
            path, _ = QFileDialog.getSaveFileName(
                self,
                tr(L, "fmt_webm_alpha"),
                self._default_export_path(f"{prefix}overlay.webm"),
                "WebM (*.webm)",
            )
            if not path:
                return
            self._remember_export_dir(path)
            mode = {"mode": "transparent_webm_alpha", "output_path": path}
        elif kind == "png_sequence":
            out_dir = QFileDialog.getExistingDirectory(self, tr(L, "dlg_export_png_dir"), self._default_export_path())
            if not out_dir:
                return
            self._remember_export_dir(out_dir)
            mode = {"mode": "png_sequence", "output_dir": out_dir, "output_path": out_dir}
        elif kind == "prores_422":
            path, _ = QFileDialog.getSaveFileName(
                self,
                tr(L, "fmt_mov_prores422"),
                self._default_export_path(f"{prefix}karaoke_prores422.mov"),
                "QuickTime MOV (*.mov)",
            )
            if not path:
                return
            self._remember_export_dir(path)
            mode = self._build_composite_mode_dict(
                self.project, path, container="mov", codec="prores_422", mode_name="prores_422"
            )
        else:
            ext = self.comp_container.currentData() or "mp4"
            codec = self.comp_codec_combo.currentData() or "h264"
            path, _ = QFileDialog.getSaveFileName(
                self,
                tr(L, "btn_burn_in"),
                self._default_export_path(f"{prefix}karaoke_burn_in.{ext}"),
                f"Video (*.{ext});;All Video (*.mp4 *.mkv *.mov *.webm)",
            )
            if not path:
                return
            self._remember_export_dir(path)
            self.project["background_media_path"] = self.ed_bg_media.text().strip() or self.project.get("background_media_path")
            orig_audio = self.project.get("audio_path") or self._resolve_active_media_path()
            if not orig_audio:
                orig_audio = self.project.get("background_media_path") or self.project.get("source_media_path")
            if not orig_audio and self.export_audio_combo.currentData() != "mute":
                QMessageBox.warning(
                    self,
                    tr(L, "warn_no_media_title"),
                    tr(L, "warn_no_media_msg"),
                )
                return
            mode = self._build_composite_mode_dict(self.project, path, container=ext, codec=codec)

        res_data = self.export_res_combo.currentData() if hasattr(self, "export_res_combo") else None
        out_w, out_h = res_data if isinstance(res_data, (tuple, list)) and len(res_data) == 2 else (None, None)
        out_fps = self.export_fps_combo.currentData() if hasattr(self, "export_fps_combo") else None

        kwargs = {}
        if out_w:
            kwargs["width"] = int(out_w)
        if out_h:
            kwargs["height"] = int(out_h)
        if out_fps:
            kwargs["fps"] = normalize_frame_rate(out_fps)
        self._start_video_export(mode, kwargs)

    def _processing_busy(self) -> bool:
        return bool(getattr(self, "_close_pending", False) or
                    getattr(self, "_active_export_worker", None) or
                    getattr(self, "_active_ai_worker", None) or
                    any(w.isRunning() for w in getattr(self, "_background_workers", ())))

    def _register_background_worker(self, worker) -> None:
        self._background_workers.add(worker)
        worker.finished.connect(self._on_background_thread_finished)

    @Slot()
    def _on_background_thread_finished(self) -> None:
        worker = self.sender()
        self._background_workers.discard(worker)
        QTimer.singleShot(0, self._mw_update_state)
        if self._active_export_worker is worker:
            self._active_export_worker = None
            self._render_cancel_requested = False
            self._set_export_timeline_locked(False)
            self._close_modal_progress()
            self._set_render_footer_busy(False)
        if self._active_ai_worker is worker:
            self._active_ai_worker = None
        worker.deleteLater()
        self._sync_processing_controls()
        from app.preferences_runtime import maintain_cache
        maintain_cache(self)

    def _sync_processing_controls(self) -> None:
        busy = self._processing_busy()
        self._set_ai_buttons_enabled(not busy)

    def _start_video_export(self, mode, kwargs=None):
        if self._processing_busy():
            return None
        self._sync_project_metadata_for_save()
        mode = dict(mode)
        mode["encoder_priority"] = getattr(self, "preferences", {}).get("encoder_priority", "auto")
        eff_kwargs = dict(kwargs or {})
        io_range = self._get_export_selected_range_ms()
        if io_range is not None and "clip_start_ms" not in eff_kwargs and "clip_end_ms" not in eff_kwargs:
            eff_kwargs["clip_start_ms"] = io_range[0]
            eff_kwargs["clip_end_ms"] = io_range[1]
        worker = VideoExportWorker(self.project, mode, eff_kwargs,
                                   exporter_factory=getattr(self, "_video_exporter_factory", None), parent=self)
        self._active_export_worker = worker
        self._register_background_worker(worker)
        self._render_cancel_requested = False
        self._set_export_timeline_locked(True)
        self._set_render_footer_busy(True)
        self.render_progress.setValue(0)
        self.lbl_render_status.setText("0%")
        worker.progress_changed.connect(self._on_video_export_progress)
        worker.completed.connect(self._on_video_export_completed)
        worker.failed.connect(self._on_video_export_failed)
        worker.cancelled.connect(self._on_video_export_cancelled)
        out_raw = str(mode.get("output_path") or mode.get("output_dir") or "").strip()
        out_name = Path(out_raw).name if out_raw else ""
        self._show_modal_progress(
            self._format_modal_task_title("prog_title_export", target_name=out_name),
            initial_pct=0,
            on_cancel=self._cancel_video_render,
            prevent_sleep=True,
        )
        worker.start()
        self._sync_processing_controls()
        return worker

    @Slot(int, int)
    def _on_video_export_progress(self, cur, total) -> None:
        tot = max(1, int(total))
        frac = min(1.0, max(0.0, float(cur) / float(tot)))
        pct = int(round(frac * 100.0))
        self.render_progress.setValue(pct)
        self._update_modal_progress(pct, fraction=frac)
        dlg = getattr(self, "_modal_progress_dialog", None)
        eta_sec = dlg._estimate_remaining_seconds(time.monotonic()) if dlg is not None else None
        if cur >= total:
            self.lbl_render_status.setText(f"{pct}% · {tr(self.ui_lang, 'export_finalizing')}")
        elif eta_sec is not None:
            self.lbl_render_status.setText(
                f"{pct}% · {format_duration_human(eta_sec, self.ui_lang)}"
            )
        else:
            self.lbl_render_status.setText(f"{pct}%")

    @Slot(object)
    def _on_video_export_completed(self, result) -> None:
        self._close_modal_progress()
        self.video_exporter.last_export_stats = result["stats"]
        self.render_progress.setValue(100)
        self.lbl_render_status.setText(tr(self.ui_lang, "msg_export_saved", path=result["output"]).replace("\n", " "))
        self._set_render_footer_busy(False)
        if not self._close_pending:
            from app.preferences_runtime import after_export
            after_export(self, result["output"])
            QMessageBox.information(self, tr(self.ui_lang, "dlg_export_complete"),
                                    tr(self.ui_lang, "msg_export_saved", path=result["output"]))

    @Slot(str)
    def _on_video_export_failed(self, message) -> None:
        self._close_modal_progress()
        self.lbl_render_status.setText(message)
        self._set_render_footer_busy(False)
        if not self._close_pending:
            QMessageBox.critical(self, tr(self.ui_lang, "dlg_export_failed"), message)

    @Slot()
    def _on_video_export_cancelled(self) -> None:
        self._close_modal_progress()
        self.lbl_render_status.setText(tr(self.ui_lang, "msg_render_cancelled"))
        self._set_render_footer_busy(False)
        self.statusBar().showMessage(tr(self.ui_lang, "msg_render_cancelled"), 4000)

    # --- Multi-Track Audio & Auto Align Audio ---

    def _prepare_stretched_audio_path(self, src_path: str, rate: float) -> Optional[str]:
        if not src_path or not Path(src_path).exists():
            return None
        rate = float(rate)
        if abs(rate - 1.0) < 0.01:
            return src_path
        if karaoke_pybridge is None:
            return None
        key = (src_path, round(rate, 3))
        cached = self._stretched_wav_cache.get(key)
        if cached and Path(cached).exists():
            return cached
        stat = Path(src_path).stat()
        digest = hashlib.md5(f"{src_path}:{stat.st_mtime_ns}:{rate:.3f}".encode("utf-8")).hexdigest()[:12]
        out_path = self._stretch_cache_dir / f"stretch_{rate:.2f}x_{digest}.wav"
        if out_path.exists() and out_path.stat().st_size > 1024:
            self._stretched_wav_cache[key] = str(out_path)
            return str(out_path)
        ffmpeg_bin = resolve_binary("ffmpeg")
        if ffmpeg_bin and stat.st_size > 16000 * 2 * 15:
            r = max(0.25, min(2.0, rate))
            atempo_chain = f"atempo=0.5,atempo={r / 0.5:.4f}" if r < 0.5 else f"atempo={r:.4f}"
            try:
                subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-v", "error", "-i", str(src_path),
                        "-vn", "-ac", "2", "-af", atempo_chain, "-c:a", "pcm_s16le", str(out_path),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=60,
                    **subprocess_no_window_kwargs(),
                )
                if out_path.exists() and out_path.stat().st_size > 1024:
                    self._stretched_wav_cache[key] = str(out_path)
                    return str(out_path)
            except Exception:
                pass
        data, sr = sf.read(src_path, always_2d=False, dtype="float32")
        mono = data.mean(axis=1) if data.ndim > 1 else data
        stretched = karaoke_pybridge.time_stretch_wsola(mono.tolist(), int(sr), rate)
        sf.write(str(out_path), np.asarray(stretched, dtype="float32"), int(sr), subtype="PCM_16")
        self._stretched_wav_cache[key] = str(out_path)
        return str(out_path)

    def _preserve_audio_tracks_on_ai_replace(
        self,
        prev_project: Optional[dict],
        new_project: dict,
    ) -> None:
        """Carries user-added audio tracks and alignment offsets across AI alignment/ASR replacement."""
        if not prev_project:
            return
        prev_tracks = list(prev_project.get("audio_tracks") or [])
        if not prev_tracks:
            return

        new_tracks = list(new_project.setdefault("audio_tracks", []))
        prev_master = next(
            (t for t in prev_tracks if isinstance(t, dict) and (t.get("role") == "master" or t.get("track_id") == "A1")),
            None,
        )
        if not new_tracks and prev_master is not None:
            m_copy = copy.deepcopy(prev_master)
            if new_project.get("audio_path"):
                m_copy["wav_path"] = str(new_project["audio_path"])
            if new_project.get("source_media_path"):
                m_copy["file_path"] = str(new_project["source_media_path"])
            if new_project.get("duration_ms"):
                m_copy["duration_ms"] = int(new_project["duration_ms"])
            new_tracks.append(m_copy)

        existing_ids = {str(t.get("track_id")) for t in new_tracks if isinstance(t, dict)}
        user_minus_one_path: Optional[str] = None
        for idx, trk in enumerate(prev_tracks):
            if not isinstance(trk, dict):
                continue
            if idx == 0 and (trk.get("role") == "master" or trk.get("track_id") == "A1"):
                continue
            if trk.get("role") == "ai_instrumental":
                continue
            dup = copy.deepcopy(trk)
            tid = str(dup.get("track_id") or "")
            if not tid or tid in existing_ids:
                n_idx = 2
                while f"A{n_idx}" in existing_ids:
                    n_idx += 1
                tid = f"A{n_idx}"
                dup["track_id"] = tid
            existing_ids.add(tid)
            new_tracks.append(dup)
            if dup.get("role") == "minus_one" and not user_minus_one_path:
                user_minus_one_path = str(dup.get("file_path") or dup.get("wav_path") or "")

        new_project["audio_tracks"] = new_tracks
        if user_minus_one_path:
            new_project["instrumental_audio_path"] = user_minus_one_path
            if hasattr(self, "ed_inst_audio"):
                self.ed_inst_audio.setText(user_minus_one_path)

    def _next_audio_track_id(self) -> str:
        existing = {str(t.get("track_id")) for t in (self.project or {}).get("audio_tracks", [])}
        idx = 1
        while f"A{idx}" in existing:
            idx += 1
        return f"A{idx}"

    def _upsert_master_audio_track(
        self,
        *,
        file_path: str,
        wav_path: str,
        duration_ms: int,
        buckets: Optional[list] = None,
        mel_bytes: Optional[bytes] = None,
        mel_dims: Optional[tuple] = None,
    ) -> None:
        if self.project is None:
            return
        tracks = self.project.setdefault("audio_tracks", [])
        master = next((t for t in tracks if t.get("role") == "master" or t.get("track_id") == "A1"), None)
        if master is None:
            master = {
                "track_id": "A1",
                "name": Path(file_path).stem or "Master",
                "role": "master",
                "file_path": str(file_path),
                "wav_path": str(wav_path),
                "offset_ms": 0,
                "offset_samples_44100": None,
                "duration_ms": int(duration_ms),
                "enabled": bool(self._audio_enabled),
                "solo": False,
                "volume": 1.0,
                "invert_phase": False,
                "locked": True,
                "color": "#27C46B",
                "align_confidence": None,
                "align_drift_ppm": None,
            }
            tracks.insert(0, master)
        else:
            master["name"] = Path(file_path).stem or master.get("name") or "Master"
            master["file_path"] = str(file_path)
            master["wav_path"] = str(wav_path)
            master["duration_ms"] = int(duration_ms)
            master.setdefault("offset_samples_44100", None)
        self._sync_audio_tracks_to_timeline_and_mixer()
        if buckets is not None:
            self.timeline_widget.set_audio_track_visuals(
                master["track_id"], int(duration_ms), buckets=buckets, mel_rgba_bytes=mel_bytes, mel_dims=mel_dims
            )
        self._refresh_audio_track_controls()

    def _upsert_secondary_stem_track(
        self,
        file_path: str,
        *,
        role: str = "minus_one",
        name: Optional[str] = None,
        enabled: bool = False,
        background: bool = True,
    ) -> Optional[str]:
        if self.project is None or not file_path or not Path(file_path).is_file():
            return None
        tracks = self.project.setdefault("audio_tracks", [])
        existing = next(
            (t for t in tracks if t.get("file_path") == str(file_path)),
            None,
        )
        if existing is None:
            existing = next(
                (t for t in tracks if t.get("role") == role),
                None,
            )
        if existing is not None:
            file_changed = existing.get("file_path") != str(file_path)
            existing["file_path"] = str(file_path)
            existing["role"] = role
            if name:
                existing["name"] = name
            if file_changed:
                existing["wav_path"] = None
                existing["offset_ms"] = 0
                existing["offset_samples_44100"] = None
                existing["duration_ms"] = 0
                existing["align_confidence"] = None
                existing["align_drift_ppm"] = None
                existing["enabled"] = bool(enabled)
            tid = existing["track_id"]
        else:
            tid = self._next_audio_track_id()
            tracks.append({
                "track_id": tid,
                "name": name or Path(file_path).stem or tid,
                "role": role,
                "file_path": str(file_path),
                "wav_path": None,
                "offset_ms": 0,
                "offset_samples_44100": None,
                "duration_ms": 0,
                "enabled": bool(enabled),
                "solo": False,
                "volume": 1.0,
                "invert_phase": False,
                "locked": False,
                "color": "#64748B" if role == "ai_instrumental" else ("#38BDF8" if role == "minus_one" else None),
                "align_confidence": None,
                "align_drift_ppm": None,
            })
        self._sync_audio_tracks_to_timeline_and_mixer()
        self._load_audio_track_asset(tid, file_path, background=background)
        self._refresh_audio_track_controls()
        return tid

    def _load_secondary_project_audio_tracks(self, *, background: bool = True) -> None:
        if self.project is None:
            return
        tracks = self.project.get("audio_tracks") or []
        for idx, trk in enumerate(tracks):
            if idx == 0 and trk.get("role") == "master":
                continue
            fpath = trk.get("wav_path") or trk.get("file_path")
            if fpath and Path(str(fpath)).is_file():
                self._load_audio_track_asset(trk["track_id"], str(fpath), background=background)

    def _load_audio_track_asset(self, track_id: str, path: str, *, background: bool = True) -> None:
        seq = self._track_load_seq.get(track_id, 0) + 1
        self._track_load_seq[track_id] = seq

        def _apply_payload(payload: dict) -> None:
            if getattr(self, "_is_closed", False):
                return
            if self._track_load_seq.get(track_id) != payload.get("seq"):
                return
            if self.project is None:
                return
            trk = next((t for t in self.project.get("audio_tracks", []) if t.get("track_id") == track_id), None)
            if trk is None:
                return
            trk["wav_path"] = payload["wav_path"]
            trk["duration_ms"] = int(payload["duration_ms"])
            self._sync_audio_tracks_to_timeline_and_mixer()
            self.timeline_widget.set_audio_track_visuals(
                track_id,
                int(payload["duration_ms"]),
                buckets=payload.get("buckets"),
            )
            self._refresh_audio_track_controls()
            self._sync_timeline_scrollbar()

        if background:
            worker = _MediaImportWorker(
                path,
                self._stretch_cache_dir,
                seq=seq,
                source="track",
                set_as_player_source=False,
                probe_video=False,
                need_mel=False,
                need_beats=False,
                preserve_clean=True,
                preload_mixer=getattr(self, "_audio_mixer", None),
                parent=self,
            )
            self._active_media_workers.add(worker)
            self._register_project_open_worker(worker)
            worker.finished_payload.connect(_apply_payload)

            def _cleanup(_w=worker) -> None:
                self._active_media_workers.discard(_w)
                _w.deleteLater()

            worker.finished.connect(_cleanup)
            worker.start()
            return

        payload = _compute_media_import_payload(
            path,
            self._stretch_cache_dir,
            seq=seq,
            source="track",
            set_as_player_source=False,
            probe_video=False,
            need_mel=False,
            need_beats=False,
            preserve_clean=True,
        )
        _apply_payload(payload)

    def _sync_audio_tracks_to_timeline_and_mixer(self) -> None:
        if self.project is None or not hasattr(self, "timeline_widget"):
            return
        tracks = list(self.project.get("audio_tracks") or [])
        if not tracks and (self.project.get("audio_path") or self.project.get("source_media_path")):
            src_or_audio = str(self.project.get("source_media_path") or self.project.get("audio_path") or "")
            wav_p = str(self.project.get("audio_path") or "")
            tracks = [{
                "track_id": "A1",
                "name": Path(src_or_audio).stem or "Master",
                "role": "master",
                "file_path": src_or_audio,
                "wav_path": wav_p if wav_p and Path(wav_p).is_file() else None,
                "offset_ms": 0,
                "duration_ms": int(self.project.get("duration_ms", 0) or self.timeline_widget.audio_duration_ms),
                "enabled": bool(self._audio_enabled),
                "solo": False,
                "volume": 1.0,
                "invert_phase": False,
                "locked": True,
                "color": "#27C46B",
                "align_confidence": None,
                "align_drift_ppm": None,
            }]
            self.project["audio_tracks"] = tracks

        self.timeline_widget.set_audio_tracks(tracks)
        if tracks:
            self._audio_enabled = bool(tracks[0].get("enabled", True))
            self.timeline_widget.audio_enabled = self._audio_enabled

        self._use_multitrack_mixer = bool(
            len(tracks) >= 2
            or any(
                int(t.get("offset_ms", 0)) != 0
                or bool(t.get("offset_samples_44100"))
                or bool(t.get("invert_phase", False))
                or abs(float(t.get("volume", 1.0)) - 1.0) > 0.01
                for t in tracks
            )
        )

        mixer = getattr(self, "_audio_mixer", None)
        if mixer is not None:
            active_ids = {t["track_id"] for t in tracks}
            # Remove tracks no longer present
            for old_id in list(mixer._tracks.keys()):
                if old_id not in active_ids:
                    mixer.remove_track(old_id)
            rate = float(getattr(self, "_playback_rate", 1.0) or 1.0)
            for trk in tracks:
                tid = trk["track_id"]
                wav_p = str(trk.get("wav_path") or "")
                if not wav_p and trk.get("file_path") and Path(str(trk["file_path"])).suffix.lower() == ".wav":
                    wav_p = str(trk["file_path"])
                if wav_p and Path(wav_p).is_file():
                    eff_wav = self._prepare_stretched_audio_path(wav_p, rate) if abs(rate - 1.0) >= 0.01 else wav_p
                    resolved_wav = eff_wav or wav_p
                    exact_samples = trk.get("offset_samples_44100")
                    existing_mix_trk = mixer._tracks.get(tid)
                    if existing_mix_trk is not None and existing_mix_trk.wav_path == resolved_wav:
                        mixer.update_track_params(
                            tid,
                            offset_ms=int(trk.get("offset_ms", 0)),
                            offset_samples_44100=exact_samples,
                            clear_exact_samples=(exact_samples is None),
                            enabled=bool(trk.get("enabled", True)),
                            solo=bool(trk.get("solo", False)),
                            volume=float(trk.get("volume", 1.0)),
                            invert_phase=bool(trk.get("invert_phase", False)),
                        )
                    else:
                        mixer.set_track(
                            tid,
                            resolved_wav,
                            offset_ms=int(trk.get("offset_ms", 0)),
                            offset_samples_44100=exact_samples,
                            enabled=bool(trk.get("enabled", True)),
                            solo=bool(trk.get("solo", False)),
                            volume=float(trk.get("volume", 1.0)),
                            invert_phase=bool(trk.get("invert_phase", False)),
                            playback_rate=rate,
                        )
            if not self._use_multitrack_mixer and mixer.is_playing():
                mixer.pause()
            elif self._is_playing and self._use_multitrack_mixer and mixer.track_count() > 0 and not mixer.is_playing():
                mixer.seek_ms(self._playhead_ms)
                mixer.play()
        self._apply_audio_mute_state()

    def _add_audio_tracks_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr(self.ui_lang, "dlg_add_audio_tracks"), self._default_dialog_path(), MEDIA_SOURCE_DIALOG_FILTER
        )
        if paths:
            self._remember_open_dir(paths[0])
        for p in paths:
            self._add_audio_track_from_file(p, background=True)

    def _on_audio_files_dropped_to_timeline(self, paths: list) -> None:
        for p in paths:
            if p and Path(p).is_file():
                if not (self.project or {}).get("audio_path") and not (self.project or {}).get("audio_tracks"):
                    self.import_media_file(p, background=True)
                else:
                    self._add_audio_track_from_file(p, background=True)

    def add_audio_track_from_file(
        self,
        path: str,
        *,
        role: Optional[str] = None,
        name: Optional[str] = None,
        enabled: bool = True,
        offset_ms: int = 0,
        background: bool = True,
    ) -> Optional[str]:
        return self._add_audio_track_from_file(
            path, role=role, name=name, enabled=enabled, offset_ms=offset_ms, background=background
        )

    def _add_audio_track_from_file(
        self,
        path: str,
        *,
        role: Optional[str] = None,
        name: Optional[str] = None,
        enabled: bool = True,
        offset_ms: int = 0,
        background: bool = True,
    ) -> Optional[str]:
        if not path or not Path(path).is_file():
            return None
        if self.project is None:
            self._init_default_project()
        assert self.project is not None
        tracks = self.project.setdefault("audio_tracks", [])
        if not tracks:
            # First track becomes Master if none loaded yet
            self.import_media_file(path, background=background)
            return "A1"
        tid = self._next_audio_track_id()
        has_user_mmo = any(t.get("role") == "minus_one" for t in tracks)
        eff_role = role or ("minus_one" if not has_user_mmo else "custom")
        tracks.append({
            "track_id": tid,
            "name": name or Path(path).stem or tid,
            "role": eff_role,
            "file_path": str(path),
            "wav_path": None,
            "offset_ms": int(offset_ms),
            "offset_samples_44100": None,
            "duration_ms": 0,
            "enabled": bool(enabled),
            "solo": False,
            "volume": 1.0,
            "invert_phase": False,
            "locked": False,
            "color": "#38BDF8" if eff_role == "minus_one" else None,
            "align_confidence": None,
            "align_drift_ppm": None,
        })
        if eff_role == "minus_one" and not self.project.get("instrumental_audio_path"):
            self.project["instrumental_audio_path"] = str(path)
            if hasattr(self, "ed_inst_audio"):
                self.ed_inst_audio.setText(str(path))
        self.timeline_widget.selected_audio_track_id = tid
        self._persist_project("add_audio_track")
        self._sync_audio_tracks_to_timeline_and_mixer()
        self._load_audio_track_asset(tid, str(path), background=background)
        self._refresh_audio_track_controls()
        self.statusBar().showMessage(tr(self.ui_lang, "msg_track_added", name=Path(path).name), 3000)
        return tid

    def _find_audio_track(self, track_id: Optional[str]) -> Optional[dict]:
        if not track_id or self.project is None:
            return None
        for trk in self.project.get("audio_tracks") or []:
            if trk.get("track_id") == track_id:
                return trk
        return None

    def _on_audio_track_enabled_changed(self, track_id: str, enabled: bool) -> None:
        trk = self._find_audio_track(track_id)
        if trk is not None:
            trk["enabled"] = bool(enabled)
            if trk.get("track_id") == "A1" or (self.project.get("audio_tracks") or [None])[0] is trk:
                self._audio_enabled = bool(enabled)
            if getattr(self, "_audio_mixer", None) is not None:
                self._audio_mixer.update_track_params(track_id, enabled=bool(enabled))
            self._apply_audio_mute_state()
            self._refresh_audio_track_controls()

    def _on_audio_track_solo_changed(self, track_id: str, solo: bool) -> None:
        trk = self._find_audio_track(track_id)
        if trk is not None:
            trk["solo"] = bool(solo)
            if getattr(self, "_audio_mixer", None) is not None:
                self._audio_mixer.update_track_params(track_id, solo=bool(solo))
            self._apply_audio_mute_state()

    def _on_audio_track_phase_changed(self, track_id: str, invert_phase: bool) -> None:
        trk = self._find_audio_track(track_id)
        if trk is not None:
            trk["invert_phase"] = bool(invert_phase)
            self._persist_project("toggle_track_phase")
            self._sync_audio_tracks_to_timeline_and_mixer()
            self._refresh_audio_track_controls()

    def _on_audio_track_offset_live(self, track_id: str, offset_ms: int) -> None:
        trk = self._find_audio_track(track_id)
        if trk is not None:
            trk["offset_ms"] = int(offset_ms)
            trk["offset_samples_44100"] = None
            if getattr(self, "_audio_mixer", None) is not None:
                self._audio_mixer.update_track_params(
                    track_id,
                    offset_ms=int(offset_ms),
                    clear_exact_samples=True,
                )
            self._refresh_audio_track_controls()

    def _on_audio_track_offset_committed(self, track_id: str, offset_ms: int) -> None:
        trk = self._find_audio_track(track_id)
        if trk is not None:
            trk["offset_ms"] = int(offset_ms)
            trk["offset_samples_44100"] = None
            self._persist_project("move_audio_track_offset")
            self._sync_audio_tracks_to_timeline_and_mixer()
            self._refresh_audio_track_controls()

    def _on_audio_track_selected(self, track_id: str) -> None:
        self._refresh_audio_track_controls()

    def _refresh_audio_track_controls(self) -> None:
        if not hasattr(self, "btn_auto_align"):
            return
        tracks = (self.project or {}).get("audio_tracks") or []
        has_multi = len(tracks) >= 2
        self.btn_auto_align.setEnabled(has_multi)
        self.btn_ab_switch.setEnabled(has_multi)
        self.btn_ghost_overlay.setEnabled(has_multi)
        sel = self._find_audio_track(getattr(self.timeline_widget, "selected_audio_track_id", None))
        if sel is None and len(tracks) >= 2:
            sel = tracks[1]
        can_edit_sel = sel is not None and not bool(sel.get("locked", False))
        for w in (
            self.btn_track_off_m10,
            self.btn_track_off_m1,
            self.sp_track_offset,
            self.btn_track_off_p1,
            self.btn_track_off_p10,
        ):
            w.setEnabled(can_edit_sel)
        self.btn_track_phase.setEnabled(sel is not None)
        self.btn_track_rms_match.setEnabled(has_multi and sel is not None and sel is not tracks[0])
        if sel is not None:
            self.sp_track_offset.blockSignals(True)
            self.sp_track_offset.setValue(int(sel.get("offset_ms", 0)))
            self.sp_track_offset.blockSignals(False)
            self.btn_track_phase.blockSignals(True)
            self.btn_track_phase.setChecked(bool(sel.get("invert_phase", False)))
            self.btn_track_phase.blockSignals(False)

    def _nudge_selected_audio_track_offset(self, delta_ms: int) -> None:
        tracks = (self.project or {}).get("audio_tracks") or []
        sel = self._find_audio_track(getattr(self.timeline_widget, "selected_audio_track_id", None))
        if (sel is None or sel.get("locked")) and len(tracks) >= 2:
            sel = tracks[1]
        if sel is None or sel.get("locked"):
            return
        cur_samp = sel.get("offset_samples_44100")
        if cur_samp is not None:
            new_samp = int(cur_samp) + int(round(int(delta_ms) * 44.1))
            sel["offset_samples_44100"] = new_samp
            sel["offset_ms"] = int(round(new_samp / 44.1))
        else:
            sel["offset_ms"] = int(sel.get("offset_ms", 0)) + int(delta_ms)
        self._persist_project("nudge_audio_track_offset")
        self._sync_audio_tracks_to_timeline_and_mixer()
        self._refresh_audio_track_controls()

    def _on_track_offset_spin_edited(self) -> None:
        tracks = (self.project or {}).get("audio_tracks") or []
        sel = self._find_audio_track(getattr(self.timeline_widget, "selected_audio_track_id", None))
        if sel is None and len(tracks) >= 2:
            sel = tracks[1]
        if sel is None or sel.get("locked"):
            return
        new_off = int(self.sp_track_offset.value())
        if new_off != int(sel.get("offset_ms", 0)):
            sel["offset_ms"] = new_off
            sel["offset_samples_44100"] = None
            self._persist_project("edit_audio_track_offset")
            self._sync_audio_tracks_to_timeline_and_mixer()
            self._refresh_audio_track_controls()

    def _on_selected_track_phase_btn_clicked(self) -> None:
        tracks = (self.project or {}).get("audio_tracks") or []
        sel = self._find_audio_track(getattr(self.timeline_widget, "selected_audio_track_id", None))
        if sel is None and len(tracks) >= 2:
            sel = tracks[1]
        if sel is None:
            return
        self._on_audio_track_phase_changed(sel["track_id"], self.btn_track_phase.isChecked())

    def _on_ab_switch_clicked(self) -> None:
        tracks = (self.project or {}).get("audio_tracks") or []
        if len(tracks) < 2:
            return
        a1 = tracks[0]
        sel_id = getattr(self.timeline_widget, "selected_audio_track_id", None)
        sec = self._find_audio_track(sel_id) if sel_id and sel_id != a1["track_id"] else tracks[1]
        if sec is None:
            sec = tracks[1]
        # Switch exclusively between A1 and secondary track
        a1_on = bool(a1.get("enabled", True))
        if a1_on:
            a1["enabled"] = False
            sec["enabled"] = True
            active_name = sec.get("name", sec["track_id"])
        else:
            a1["enabled"] = True
            sec["enabled"] = False
            active_name = a1.get("name", a1["track_id"])
        self._audio_enabled = bool(a1["enabled"])
        self._sync_audio_tracks_to_timeline_and_mixer()
        self._refresh_audio_track_controls()
        self.statusBar().showMessage(tr(self.ui_lang, "msg_ab_switched", name=active_name), 2200)

    def _match_selected_track_rms(self, target_id: Optional[str] = None) -> None:
        tracks = (self.project or {}).get("audio_tracks") or []
        if len(tracks) < 2:
            return
        ref = tracks[0]
        tgt = self._find_audio_track(target_id or getattr(self.timeline_widget, "selected_audio_track_id", None))
        if tgt is None or tgt is ref:
            tgt = tracks[1]
        ref_p = str(ref.get("wav_path") or ref.get("file_path") or "")
        tgt_p = str(tgt.get("wav_path") or tgt.get("file_path") or "")
        if not ref_p or not tgt_p:
            return
        gain = compute_rms_match_volume(
            ref_p, tgt_p, offset_ms=int(tgt.get("offset_ms", 0)) - int(ref.get("offset_ms", 0))
        )
        tgt["volume"] = round(float(gain), 3)
        self._persist_project("match_track_rms")
        self._sync_audio_tracks_to_timeline_and_mixer()
        self.statusBar().showMessage(
            tr(self.ui_lang, "msg_rms_matched", name=tgt.get("name", tgt["track_id"]), gain=gain),
            3000,
        )

    def _apply_drift_compensation_to_track(self, track_id: str, drift_ppm: float) -> None:
        trk = self._find_audio_track(track_id)
        if trk is None or abs(drift_ppm) <= 5.0:
            return
        src_p = str(trk.get("wav_path") or trk.get("file_path") or "")
        if not src_p or not Path(src_p).is_file():
            return
        digest = hashlib.md5(f"{src_p}:{drift_ppm:.2f}".encode("utf-8")).hexdigest()[:10]
        dst_wav = self._stretch_cache_dir / f"{track_id}_drift_{digest}.wav"
        render_aligned_wav(src_p, dst_wav, offset_ms=0, drift_ppm=drift_ppm)
        trk["wav_path"] = str(dst_wav)
        trk["align_drift_ppm"] = 0.0
        self._persist_project("compensate_track_drift")
        self._load_audio_track_asset(track_id, str(dst_wav), background=False)
        self.statusBar().showMessage(
            tr(self.ui_lang, "msg_drift_compensated", name=trk.get("name", track_id)),
            3500,
        )

    def _open_auto_align_dialog(self, default_target_id: Optional[str] = None) -> None:
        if self.project is None:
            return
        self._sync_audio_tracks_to_timeline_and_mixer()
        tracks = self.project.get("audio_tracks") or []
        if len(tracks) < 2:
            return
        for trk in tracks:
            if not trk.get("wav_path") and trk.get("file_path") and Path(str(trk["file_path"])).is_file():
                trk["wav_path"] = str(ensure_processable_wav(trk["file_path"], self._stretch_cache_dir))

        proxy_path = None
        ai_trk = next((t for t in tracks if t.get("role") == "ai_instrumental"), None)
        if ai_trk:
            cand_p = str(ai_trk.get("wav_path") or ai_trk.get("file_path") or "")
            if cand_p and Path(cand_p).is_file():
                proxy_path = cand_p
        if not proxy_path:
            master_inst = self.project.get("instrumental_audio_path")
            if master_inst and Path(str(master_inst)).is_file():
                # Only treat cached AI instrumental as proxy if it isn't the exact target track being aligned
                t_paths = {str(t.get("file_path")) for t in tracks[1:]}
                if str(master_inst) not in t_paths:
                    proxy_path = str(master_inst)

        dlg = AutoAlignDialog(
            tracks,
            self.ui_lang,
            proxy_instrumental_path=proxy_path,
            default_target_id=default_target_id or getattr(self.timeline_widget, "selected_audio_track_id", None),
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.results:
            return

        opts = dlg.apply_options or {}
        first_aligned_tid: Optional[str] = None
        for tid, res in dlg.results.items():
            trk = self._find_audio_track(tid)
            if trk is None:
                continue
            if first_aligned_tid is None:
                first_aligned_tid = tid
            trk["offset_ms"] = int(res.offset_ms_int)
            trk["offset_samples_44100"] = int(res.offset_samples_at_44100)
            trk["align_confidence"] = float(res.confidence)
            trk["align_drift_ppm"] = float(res.drift_ppm)
            if opts.get("auto_invert_phase", True) and res.polarity_inverted:
                trk["invert_phase"] = True
            if opts.get("match_rms", False):
                trk["volume"] = round(float(res.rms_gain_ratio), 3)
            if opts.get("compensate_drift", False) and abs(res.total_drift_ms) > 15.0:
                src_p = str(trk.get("wav_path") or trk.get("file_path") or "")
                if src_p and Path(src_p).is_file():
                    digest = hashlib.md5(f"{src_p}:{res.drift_ppm:.2f}".encode("utf-8")).hexdigest()[:10]
                    dst_wav = self._stretch_cache_dir / f"{tid}_drift_{digest}.wav"
                    render_aligned_wav(src_p, dst_wav, offset_ms=0, drift_ppm=res.drift_ppm)
                    trk["wav_path"] = str(dst_wav)
                    trk["align_drift_ppm"] = 0.0

        if first_aligned_tid is not None:
            self.timeline_widget.selected_audio_track_id = first_aligned_tid
        self._persist_project("auto_align_audio")
        self._sync_audio_tracks_to_timeline_and_mixer()
        self._refresh_audio_track_controls()
        self._sync_timeline_scrollbar()
        summary_items = []
        for tid, res in dlg.results.items():
            extra = f", Cancel {res.cancel_db:+.1f} dB" if res.cancel_db is not None else ""
            summary_items.append(f"{tid}: {res.offset_ms:+.2f}ms ({res.offset_samples_at_44100:+d} smp{extra})")
        if summary_items:
            self._append_console_log("[Auto Align] Applied -> " + " | ".join(summary_items))
        self.statusBar().showMessage(
            tr(self.ui_lang, "msg_align_applied", count=len(dlg.results)),
            4500,
        )

    def _on_audio_track_context_menu(self, track_id: str, global_pos) -> None:
        trk = self._find_audio_track(track_id)
        if trk is None:
            return
        tracks = (self.project or {}).get("audio_tracks") or []
        L = self.ui_lang
        menu = QMenu(self)
        act_align = None
        if len(tracks) >= 2 and trk is not tracks[0]:
            act_align = menu.addAction(tr(L, "ctx_align_to_master"))
        act_phase = menu.addAction(tr(L, "ctx_invert_phase"))
        act_phase.setCheckable(True)
        act_phase.setChecked(bool(trk.get("invert_phase", False)))
        act_rms = None
        if len(tracks) >= 2 and trk is not tracks[0]:
            act_rms = menu.addAction(tr(L, "ctx_match_rms"))
        act_drift = None
        if abs(float(trk.get("align_drift_ppm") or 0.0)) > 30.0:
            act_drift = menu.addAction(tr(L, "ctx_comp_drift"))
        menu.addSeparator()
        act_lock = menu.addAction(
            tr(L, "ctx_unlock_track") if trk.get("locked") else tr(L, "ctx_lock_track")
        )
        act_reset = menu.addAction(tr(L, "ctx_reset_offset")) if int(trk.get("offset_ms", 0)) != 0 else None
        act_rename = menu.addAction(tr(L, "ctx_rename_track"))
        act_remove = None
        if trk is not tracks[0]:
            menu.addSeparator()
            act_remove = menu.addAction(tr(L, "ctx_remove_track"))

        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen is act_align:
            self._open_auto_align_dialog(default_target_id=track_id)
        elif chosen is act_phase:
            self._on_audio_track_phase_changed(track_id, act_phase.isChecked())
        elif chosen is act_rms:
            self._match_selected_track_rms(target_id=track_id)
        elif chosen is act_drift:
            self._apply_drift_compensation_to_track(track_id, float(trk.get("align_drift_ppm") or 0.0))
        elif chosen is act_lock:
            trk["locked"] = not bool(trk.get("locked", False))
            self._persist_project("toggle_track_lock")
            self._sync_audio_tracks_to_timeline_and_mixer()
            self._refresh_audio_track_controls()
        elif chosen is act_reset:
            trk["offset_ms"] = 0
            trk["offset_samples_44100"] = None
            self._persist_project("reset_track_offset")
            self._sync_audio_tracks_to_timeline_and_mixer()
            self._refresh_audio_track_controls()
        elif chosen is act_rename:
            new_name, ok = StudioInputDialog.getText(
                self, tr(L, "ctx_rename_track"), "", text=str(trk.get("name", ""))
            )
            if ok and new_name.strip():
                trk["name"] = new_name.strip()
                self._persist_project("rename_audio_track")
                self._sync_audio_tracks_to_timeline_and_mixer()
        elif chosen is act_remove:
            self.project["audio_tracks"] = [t for t in tracks if t.get("track_id") != track_id]
            if self.project.get("instrumental_audio_path") == trk.get("file_path"):
                self.project["instrumental_audio_path"] = None
                if hasattr(self, "ed_inst_audio"):
                    self.ed_inst_audio.clear()
            self._persist_project("remove_audio_track")
            self._sync_audio_tracks_to_timeline_and_mixer()
            self._refresh_audio_track_controls()

    # ------------------------------------------------------------------
    # Multi-Subtitle Track Management (S1..S5) & Cross-Track Calibration
    # ------------------------------------------------------------------

    @staticmethod
    def _preserve_subtitle_tracks_on_ai_replace(
        prev_proj: Optional[dict], new_proj: dict
    ) -> None:
        """Preserves inactive subtitle tracks (S2..S5) when AI alignment/ASR replaces `new_proj['lines']`."""
        if not prev_proj:
            return
        prev_tracks = prev_proj.get("subtitle_tracks") or []
        if not prev_tracks:
            return
        import copy as _copy

        copied = _copy.deepcopy(prev_tracks[:MAX_SUBTITLE_TRACKS])
        aid = prev_proj.get("active_subtitle_track_id") or copied[0].get("track_id", "S1")
        for trk in copied:
            if trk.get("track_id") == aid:
                trk["lines"] = _copy.deepcopy(new_proj.get("lines") or [])
                trk["raw_lyrics"] = lines_to_raw_lyrics(trk["lines"])
                break
        new_proj["subtitle_tracks"] = copied
        new_proj["active_subtitle_track_id"] = aid

    def _load_active_subtitle_track_into_editor(self, trk: dict) -> None:
        if hasattr(self, "txt_lyrics"):
            raw = str(trk.get("raw_lyrics") or "")
            if not raw.strip() and trk.get("lines"):
                raw = lines_to_raw_lyrics(trk["lines"])
            self.txt_lyrics.blockSignals(True)
            self.txt_lyrics.setPlainText(raw)
            self.txt_lyrics.blockSignals(False)
        lines = trk.get("lines") or []
        if lines and lines[0].get("tokens"):
            self.timeline_widget.selected_line_id = lines[0]["line_id"]
            self.timeline_widget.selected_token_id = lines[0]["tokens"][0]["token_id"]
        else:
            self.timeline_widget.selected_line_id = None
            self.timeline_widget.selected_token_id = None

    def _refresh_subtitle_track_controls(self) -> None:
        if not hasattr(self, "sub_track_combo") or self.project is None:
            return
        tracks = ensure_subtitle_tracks(
            self.project, default_name=tr(self.ui_lang, "sub_track_default_name", n=1)
        )
        aid = self.project.get("active_subtitle_track_id") or tracks[0]["track_id"]
        self.sub_track_combo.blockSignals(True)
        self.sub_track_combo.clear()
        sel_idx = 0
        for idx, trk in enumerate(tracks):
            tid = str(trk["track_id"])
            lock_s = " 🔒" if trk.get("locked") else ""
            eye_s = "" if trk.get("visible", True) else " (隐藏)"
            label = f"[{tid}] {trk.get('name') or tid}{lock_s}{eye_s}"
            self.sub_track_combo.addItem(label, tid)
            self.sub_track_combo.setItemData(idx, f"{label} · {len(trk.get('lines') or [])}L", Qt.ItemDataRole.ToolTipRole)
            if tid == aid:
                sel_idx = idx
        self.sub_track_combo.setCurrentIndex(sel_idx)
        self.sub_track_combo.blockSignals(False)
        if hasattr(self, "btn_new_sub_track"):
            self.btn_new_sub_track.setEnabled(len(tracks) < MAX_SUBTITLE_TRACKS)
        if hasattr(self, "btn_sub_link_sync"):
            self.btn_sub_link_sync.setEnabled(len(tracks) >= 2)
            if len(tracks) < 2 and self._auto_link_subtitle_sync:
                self._auto_link_subtitle_sync = False
                self.btn_sub_link_sync.blockSignals(True)
                self.btn_sub_link_sync.setChecked(False)
                self.btn_sub_link_sync.blockSignals(False)
        if hasattr(self, "btn_sync_line_tracks"):
            has_lines = bool(self.project.get("lines"))
            self.btn_sync_line_tracks.setEnabled(has_lines and (len(tracks) >= 2 or len(self.project.get("lines") or []) >= 2))

    def _build_lines_from_plain_text(
        self,
        raw_text: str,
        *,
        lang_hint: Optional[str] = None,
        inherit_reference_lines: Optional[List[dict]] = None,
    ) -> List[dict]:
        clean_lines, roles = parse_lyrics_with_roles(raw_text)
        parsed_pairs = [(txt.strip(), role) for txt, role in zip(clean_lines, roles) if txt.strip()]
        if not parsed_pairs:
            return []
        ref_lines = inherit_reference_lines or []
        can_inherit = bool(ref_lines and len(ref_lines) == len(parsed_pairs))
        cursor = 0
        built: List[dict] = []
        for l_idx, (l_text, role) in enumerate(parsed_pairs):
            g2p_toks = self._tokenize_line_with_custom_slashes(l_text, lang_hint=lang_hint)
            if not g2p_toks:
                continue
            lid = f"line_{l_idx + 1}"
            if can_inherit:
                ref_ln = ref_lines[l_idx]
                l_start = int(ref_ln.get("start_ms", cursor))
                l_end = max(l_start + len(g2p_toks) * 40, int(ref_ln.get("end_ms", l_start + 1200)))
                toks_out = self._distribute_tokens_in_span(
                    g2p_toks,
                    lid,
                    l_start,
                    l_end,
                    status="needs_review",
                    review_reason="inherited_line_span",
                    confidence=0.75,
                )
                line_dict = {
                    "line_id": lid,
                    "role": role or ref_ln.get("role", "default"),
                    "start_ms": l_start,
                    "end_ms": l_end,
                    "translation_text": None,
                    "tokens": toks_out,
                }
                # If singable token counts match the reference line, inherit exact per-token timing immediately
                propagate_line_calibration(ref_ln, line_dict, ignore_punctuation=True, copy_sub_curves=True)
            else:
                line_start = cursor
                toks_out = []
                for t_idx, g in enumerate(g2p_toks):
                    s_ms = cursor
                    e_ms = cursor + 280
                    toks_out.append(
                        {
                            "token_id": f"{lid}_T{t_idx + 1}",
                            "text": g.text,
                            "ruby": g.ruby,
                            "start_ms": s_ms,
                            "end_ms": e_ms,
                            "confidence": 0.5,
                            "status": "needs_review",
                            "lang": g.lang,
                            "sub_curves": [],
                            "review_reason": "tap_pending",
                        }
                    )
                    cursor = e_ms + 20
                line_dict = {
                    "line_id": lid,
                    "role": role or "default",
                    "start_ms": line_start,
                    "end_ms": toks_out[-1]["end_ms"],
                    "translation_text": None,
                    "tokens": toks_out,
                }
                cursor += 250
            built.append(line_dict)
        return built

    def create_subtitle_track_from_text(
        self,
        name: str,
        raw_text: str,
        *,
        kind: str = "standard",
        lang: Optional[str] = None,
        inherit_timing: bool = True,
        activate: bool = True,
        auto_solo: bool = False,
        phonetic_scheme: Optional[str] = None,
    ) -> dict:
        """Creates a new subtitle track (up to MAX_SUBTITLE_TRACKS = 5) from pasted text (plain/LRC/ELRC/SRT/ASS)."""
        if self.project is None:
            self._init_default_project()
        assert self.project is not None
        ensure_subtitle_tracks(self.project, default_name=tr(self.ui_lang, "sub_track_default_name", n=1))
        plain_parsed, cues = parse_srt_or_lrc_lyrics(raw_text, suffix="")
        if cues:
            new_lines, max_end_ms = self._build_lines_from_cues(cues, lang_hint=lang, id_prefix="paste")
            self.project["duration_ms"] = max(int(self.project.get("duration_ms", 0) or 0), max_end_ms)
            raw_for_track = plain_parsed
        else:
            ref_lines = (self.project.get("lines") or []) if inherit_timing else []
            new_lines = self._build_lines_from_plain_text(
                raw_text, lang_hint=lang, inherit_reference_lines=ref_lines
            )
            raw_for_track = raw_text.strip()

        if kind == "ruby_only" and phonetic_scheme:
            new_lines = derive_phonetic_only_lines(new_lines, phonetic_scheme=phonetic_scheme,
                                                   **{k: normalize_phonetic_style(self.project.get("style_preset", {}).get("ruby"))[k] for k in ("pinyin_tone_mode", "jyutping_show_tones")})
            raw_for_track = lines_to_raw_lyrics(new_lines)
        trk = create_subtitle_track(
            self.project,
            name=name,
            lines=new_lines,
            kind=kind,
            lang=lang,
            source_path=None,
            raw_lyrics=raw_for_track,
            activate=activate,
            current_raw_lyrics=self.txt_lyrics.toPlainText() if hasattr(self, "txt_lyrics") else None,
        )
        if new_lines:
            max_end = max(int(l["end_ms"]) for l in new_lines)
            self.project["duration_ms"] = max(int(self.project.get("duration_ms", 0) or 0), max_end)
        if phonetic_scheme and kind == "ruby_only":
            trk["style_override"] = {"font_family": default_phonetic_font(), "ruby": {"scheme": phonetic_scheme}}
        if activate:
            self._load_active_subtitle_track_into_editor(trk)
        if auto_solo:
            # Set preview selection in the creation flow, without an extra timing undo command.
            self.project["activeSoloSubtitleTrackId"] = trk["track_id"]
        self._persist_project("create_subtitle_track_from_text")
        self._refresh_views()
        return trk

    def derive_subtitle_track(
        self,
        mode: str,
        *,
        name: Optional[str] = None,
        lang_hint: Optional[str] = None,
        activate: bool = True,
        source_track_id: Optional[str] = None,
        auto_solo: bool = False,
        phonetic_scheme: Optional[str] = None,
    ) -> dict:
        """Derives a new subtitle track from the active or explicitly selected source track."""
        if self.project is None:
            self._init_default_project()
        assert self.project is not None
        tracks = ensure_subtitle_tracks(self.project, default_name=tr(self.ui_lang, "sub_track_default_name", n=1))
        if source_track_id is not None and source_track_id != self.project.get("active_subtitle_track_id"):
            source = next((t for t in tracks if t.get("track_id") == source_track_id), None)
            if source is None:
                raise ValueError("Unknown subtitle source track")
            src_lines = source.get("lines") or []
        else:
            src_lines = self.project.get("lines") or []
        import copy as _copy

        if mode == "derive_ruby":
            new_lines = (derive_phonetic_only_lines(src_lines, phonetic_scheme=phonetic_scheme,
                                                    **{k: normalize_phonetic_style(self.project.get("style_preset", {}).get("ruby"))[k] for k in ("pinyin_tone_mode", "jyutping_show_tones")})
                         if phonetic_scheme else derive_ruby_only_lines(src_lines, lang_hint=lang_hint))
            kind = "ruby_only"
            selected_scheme = phonetic_scheme or ("jyutping" if lang_hint == "yue" or any(t.get("lang") == "yue" for l in src_lines for t in l.get("tokens", [])) else "pinyin")
            default_nm = phonetic_inspector.text(self, *{
                "pinyin": ("汉语拼音轨", "漢語拼音軌", "Hanyu Pinyin track"),
                "bopomofo": ("台湾注音轨", "台灣注音軌", "Taiwan Bopomofo track"),
                "jyutping": ("粤语拼音轨", "粵語拼音軌", "Cantonese Jyutping track"),
            }[selected_scheme])
        elif mode in ("derive_hant", "derive_hans"):
            target_script = "zh-hant" if mode == "derive_hant" else "zh-hans"
            new_lines = _copy.deepcopy(src_lines)
            for ln in new_lines:
                for tok in ln.get("tokens") or []:
                    tok["text"] = convert_chinese_script(str(tok.get("text") or ""), target_script)
                if ln.get("translation_text"):
                    ln["translation_text"] = convert_chinese_script(str(ln["translation_text"]), target_script)
            kind = "regional"
            default_nm = tr(self.ui_lang, "sub_track_hant_name" if mode == "derive_hant" else "sub_track_hans_name")
        else:
            new_lines = _copy.deepcopy(src_lines)
            kind = "standard"
            default_nm = tr(self.ui_lang, "sub_track_copy_name")

        trk = create_subtitle_track(
            self.project,
            name=(name or default_nm),
            lines=new_lines,
            kind=kind,
            lang=lang_hint,
            source_path=None,
            raw_lyrics=lines_to_raw_lyrics(new_lines),
            activate=activate,
            current_raw_lyrics=self.txt_lyrics.toPlainText() if hasattr(self, "txt_lyrics") else None,
        )
        if phonetic_scheme and mode == "derive_ruby":
            trk["style_override"] = {"font_family": default_phonetic_font(), "ruby": {"scheme": phonetic_scheme}}
        if activate:
            self._load_active_subtitle_track_into_editor(trk)
        if auto_solo:
            self.project["activeSoloSubtitleTrackId"] = trk["track_id"]
        self._persist_project(f"subtitle_{mode}")
        self._refresh_views()
        return trk

    def switch_subtitle_track(self, track_id: str) -> Optional[dict]:
        if self.project is None:
            return None
        if self.tap_controller.state.active:
            self._commit_tap_session()
            self.tap_controller.stop_session()
            self._sync_tap_button(False)
            self.timeline_widget.set_live_tap_preview(None)
        cur_raw = self.txt_lyrics.toPlainText() if hasattr(self, "txt_lyrics") else None
        trk = switch_active_subtitle_track(self.project, track_id, current_raw_lyrics=cur_raw)
        self._load_active_subtitle_track_into_editor(trk)
        self._sync_project_to_db_quietly()
        self._refresh_views()
        return trk

    def _on_sub_track_combo_changed(self, idx: int) -> None:
        if idx < 0 or self.project is None:
            return
        tid = self.sub_track_combo.itemData(idx)
        if tid and tid != self.project.get("active_subtitle_track_id"):
            self.switch_subtitle_track(str(tid))

    def _on_subtitle_track_selected(self, track_id: str) -> None:
        if self.project is None:
            return
        if track_id != self.project.get("active_subtitle_track_id"):
            self.switch_subtitle_track(track_id)

    def _on_subtitle_track_visibility_changed(self, track_id: str, visible: bool) -> None:
        if self.project is None:
            return
        for trk in ensure_subtitle_tracks(self.project):
            if trk.get("track_id") == track_id:
                trk["visible"] = bool(visible)
                break
        self._persist_project("toggle_subtitle_track_visibility")
        self._refresh_views()

    def _on_subtitle_track_locked_changed(self, track_id: str, locked: bool) -> None:
        if self.project is None:
            return
        for trk in ensure_subtitle_tracks(self.project):
            if trk.get("track_id") == track_id:
                trk["locked"] = bool(locked)
                break
        self._persist_project("toggle_subtitle_track_lock")
        self._refresh_views()

    def _on_subtitle_files_dropped_to_timeline(self, paths: list) -> None:
        if paths:
            self.import_subtitle_files([str(p) for p in paths], show_dialog=False)

    def _on_sub_link_sync_toggled(self, checked: bool) -> None:
        self._auto_link_subtitle_sync = bool(checked)
        if checked and self.project is not None:
            tracks = ensure_subtitle_tracks(self.project)
            aid = self.project.get("active_subtitle_track_id")
            if not self._linked_subtitle_track_ids:
                self._linked_subtitle_track_ids = {
                    str(t["track_id"]) for t in tracks if t["track_id"] != aid and not t.get("locked")
                }
        msg = tr(
            self.ui_lang,
            "msg_sub_link_sync_on" if checked else "msg_sub_link_sync_off",
        )
        self.statusBar().showMessage(msg, 3500)

    def _open_create_subtitle_track_dialog(self) -> None:
        if self.project is None:
            self._init_default_project()
        assert self.project is not None
        tracks = ensure_subtitle_tracks(self.project)
        if len(tracks) >= MAX_SUBTITLE_TRACKS:
            QMessageBox.warning(
                self,
                tr(self.ui_lang, "warn_max_subtitle_tracks_title"),
                tr(self.ui_lang, "warn_max_subtitle_tracks_msg", max_tracks=MAX_SUBTITLE_TRACKS, skipped=""),
            )
            return
        dlg = CreateSubtitleTrackDialog(
            default_name=tr(self.ui_lang, "sub_track_default_name", n=len(tracks) + 1),
            has_active_lines=bool(self.project.get("lines")),
            subtitle_tracks=tracks,
            active_track_id=self.project.get("active_subtitle_track_id"),
            active_line_count=len(self.project.get("lines") or []),
            ui_lang=self.ui_lang,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        payload = dlg.result_payload()
        mode = payload["mode"]
        if mode == "paste":
            if not payload["raw_text"].strip():
                self.statusBar().showMessage(tr(self.ui_lang, "msg_enter_lyrics_first"), 3500)
                return
            self.create_subtitle_track_from_text(
                payload["name"] or tr(self.ui_lang, "sub_track_default_name", n=len(tracks) + 1),
                payload["raw_text"],
                kind=payload["kind"],
                lang=payload["lang"],
                inherit_timing=payload["inherit_timing"],
                auto_solo=payload.get("auto_solo", True),
                **({"phonetic_scheme": payload["phonetic_scheme"]} if "phonetic_scheme" in payload else {}),
            )
        else:
            self.derive_subtitle_track(
                mode,
                name=payload["name"] or None,
                lang_hint=payload["lang"],
                source_track_id=payload.get("source_track_id"),
                auto_solo=payload.get("auto_solo", True),
                **({"phonetic_scheme": payload["phonetic_scheme"]} if "phonetic_scheme" in payload else {}),
            )

    def _open_sub_track_actions_menu(self) -> None:
        if self.project is None:
            return
        tracks = ensure_subtitle_tracks(self.project)
        aid = str(self.project.get("active_subtitle_track_id") or tracks[0]["track_id"])
        self._on_subtitle_track_context_menu(aid, self.btn_sub_track_more.mapToGlobal(self.btn_sub_track_more.rect().bottomLeft()))

    def _on_subtitle_track_context_menu(self, track_id: str, global_pos) -> None:
        if self.project is None:
            return
        tracks = ensure_subtitle_tracks(self.project)
        trk = next((t for t in tracks if t.get("track_id") == track_id), None)
        if trk is None:
            return
        L = self.ui_lang
        menu = QMenu(self)
        act_rename = menu.addAction(tr(L, "ctx_rename_track"))
        act_solo = menu.addAction(
            "Preview this subtitle track" if L == "en" else "獨佔預覽此字幕軌" if L == "zh-TW" else "独占预览此字幕轨")
        act_solo.setCheckable(True)
        act_solo.setChecked(self.project.get("activeSoloSubtitleTrackId") == track_id)
        act_lock = menu.addAction(
            tr(L, "ctx_unlock_track" if trk.get("locked") else "ctx_lock_track")
        )
        menu.addSeparator()
        act_derive_ruby = menu.addAction(tr(L, "ctx_sub_derive_ruby"))
        act_derive_bopomofo = menu.addAction(phonetic_inspector.text(self, "派生「台湾注音轨」", "派生「台灣注音軌」", "Derive Taiwan Bopomofo track"))
        act_derive_jyutping = menu.addAction(phonetic_inspector.text(self, "派生「粤语拼音轨」", "派生「粵語拼音軌」", "Derive Cantonese Jyutping track"))
        for phonetic_action in (act_derive_bopomofo, act_derive_jyutping):
            phonetic_action.setEnabled(len(tracks) < MAX_SUBTITLE_TRACKS and bool(trk.get("lines")))
        act_derive_hant = menu.addAction(tr(L, "ctx_sub_derive_hant"))
        act_derive_ruby.setEnabled(len(tracks) < MAX_SUBTITLE_TRACKS and bool(trk.get("lines")))
        act_derive_hant.setEnabled(len(tracks) < MAX_SUBTITLE_TRACKS and bool(trk.get("lines")))
        act_sync_all = menu.addAction(tr(L, "ctx_sub_sync_whole_track"))
        act_sync_all.setEnabled(len(tracks) >= 2 and bool(trk.get("lines")))
        act_batch_ass = menu.addAction(tr(L, "ctx_sub_batch_export_ass"))
        act_batch_ass.setEnabled(len(tracks) >= 2)
        menu.addSeparator()
        act_remove = menu.addAction(tr(L, "ctx_remove_track"))
        act_remove.setEnabled(len(tracks) > 1)

        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen is act_rename:
            new_name, ok = StudioInputDialog.getText(
                self, tr(L, "ctx_rename_track"), "", text=str(trk.get("name", ""))
            )
            if ok and new_name.strip():
                trk["name"] = new_name.strip()
                self._persist_project("rename_subtitle_track")
                self._refresh_views()
        elif chosen is act_solo:
            self._on_subtitle_track_solo_changed(track_id)
        elif chosen is act_lock:
            self._on_subtitle_track_locked_changed(track_id, not bool(trk.get("locked", False)))
        elif chosen in (act_derive_ruby, act_derive_bopomofo, act_derive_jyutping):
            scheme = "pinyin" if chosen is act_derive_ruby else "bopomofo" if chosen is act_derive_bopomofo else "jyutping"
            self.derive_subtitle_track("derive_ruby", source_track_id=track_id, phonetic_scheme=scheme)
        elif chosen is act_derive_hant:
            if track_id != self.project.get("active_subtitle_track_id"):
                self.switch_subtitle_track(track_id)
            self.derive_subtitle_track("derive_hant")
        elif chosen is act_sync_all:
            self.propagate_whole_track_calibration(src_track_id=track_id)
        elif chosen is act_batch_ass:
            out_dir = QFileDialog.getExistingDirectory(
                self, tr(L, "ctx_sub_batch_export_ass"), self._last_export_dir()
            )
            if out_dir:
                saved = self.export_all_subtitle_tracks(out_dir, fmt="ass")
                if saved:
                    QMessageBox.information(
                        self,
                        tr(L, "dlg_export_complete"),
                        tr(L, "msg_export_saved", path="\n".join(saved)),
                    )
        elif chosen is act_remove:
            new_act = remove_subtitle_track(self.project, track_id)
            self._linked_subtitle_track_ids.discard(track_id)
            self._load_active_subtitle_track_into_editor(new_act)
            self._persist_project("remove_subtitle_track")
            self._refresh_views()

    def _on_subtitle_line_context_menu(self, line_id: str, global_pos) -> None:
        if self.project is None:
            return
        L = self.ui_lang
        menu = QMenu(self)
        act_sync = menu.addAction(tr(L, "btn_sync_line_tracks"))
        act_tap = menu.addAction(tr(L, "btn_line_tap"))
        chosen = menu.exec(global_pos)
        if chosen is act_sync:
            self._open_propagate_line_dialog(line_id=line_id)
        elif chosen is act_tap:
            self.timeline_widget.selected_line_id = line_id
            self._start_line_tap_with_lead_in()

    def _resolve_selected_line_index(self, line_id: Optional[str] = None) -> Optional[int]:
        if self.project is None:
            return None
        lines = self.project.get("lines") or []
        if not lines:
            return None
        target_id = line_id or self.timeline_widget.selected_line_id
        if target_id:
            for idx, ln in enumerate(lines):
                if ln.get("line_id") == target_id:
                    return idx
        if hasattr(self, "lyrics_list"):
            cur_it = self.lyrics_list.currentItem()
            if cur_it is not None:
                idx_data = cur_it.data(CAPTION_INDEX_ROLE)
                row = int(idx_data) if idx_data is not None else self.lyrics_list.currentRow()
                if 0 <= row < len(lines):
                    return row
        return 0

    def _open_propagate_line_dialog(self, line_id: Optional[str] = None) -> None:
        if self.project is None:
            return
        tracks = ensure_subtitle_tracks(self.project)
        flush_active_track_from_project(self.project)
        src_tid = str(self.project.get("active_subtitle_track_id") or tracks[0]["track_id"])
        l_idx = self._resolve_selected_line_index(line_id)
        if l_idx is None:
            return
        dlg = PropagateCalibrationDialog(
            self.project, src_tid, l_idx, ui_lang=self.ui_lang, parent=self
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        targets = dlg.selected_targets()
        if not targets:
            return
        opts = dlg.options()
        report = self.propagate_line_calibration_to_tracks(
            l_idx,
            targets,
            ignore_punctuation=opts["ignore_punctuation"],
            copy_sub_curves=opts["copy_sub_curves"],
            shift_to_target_start=opts["shift_to_target_start"],
        )
        if report:
            self.statusBar().showMessage(
                tr(self.ui_lang, "msg_line_propagated", count=len(report)), 4500
            )

    def propagate_line_calibration_to_tracks(
        self,
        line_index: int,
        targets: List[Tuple[str, int]],
        *,
        src_track_id: Optional[str] = None,
        ignore_punctuation: bool = True,
        copy_sub_curves: bool = True,
        shift_to_target_start: bool = False,
        persist: bool = True,
    ) -> dict:
        if self.project is None or not targets:
            return {}
        tracks = ensure_subtitle_tracks(self.project)
        src_tid = src_track_id or str(self.project.get("active_subtitle_track_id") or tracks[0]["track_id"])
        report = apply_line_calibration_to_targets(
            self.project,
            src_tid,
            line_index,
            targets,
            ignore_punctuation=ignore_punctuation,
            copy_sub_curves=copy_sub_curves,
            shift_to_target_start=shift_to_target_start,
        )
        if report and persist:
            self._persist_project("propagate_line_calibration")
            self._refresh_views()
        return report

    def propagate_whole_track_calibration(
        self,
        *,
        src_track_id: Optional[str] = None,
        target_track_ids: Optional[List[str]] = None,
    ) -> int:
        """Applies all lines from `src_track_id` to matching lines in other unlocked subtitle tracks."""
        if self.project is None:
            return 0
        tracks = ensure_subtitle_tracks(self.project)
        flush_active_track_from_project(self.project)
        src_tid = src_track_id or str(self.project.get("active_subtitle_track_id") or tracks[0]["track_id"])
        src_trk = next((t for t in tracks if t.get("track_id") == src_tid), None)
        if src_trk is None:
            return 0
        src_lines = src_trk.get("lines") or []
        tgt_tracks = [
            t for t in tracks
            if t.get("track_id") != src_tid
            and not t.get("locked")
            and (target_track_ids is None or t.get("track_id") in target_track_ids)
        ]
        updated = 0
        for l_idx, s_line in enumerate(src_lines):
            targets: List[Tuple[str, int]] = []
            for tt in tgt_tracks:
                m_idx, _ = find_matching_line_index(s_line, l_idx, tt.get("lines") or [])
                if m_idx is not None:
                    targets.append((str(tt["track_id"]), m_idx))
            if targets:
                rep = apply_line_calibration_to_targets(
                    self.project, src_tid, l_idx, targets, ignore_punctuation=True, copy_sub_curves=True
                )
                updated += len(rep)
        if updated > 0:
            self._persist_project("propagate_whole_track_calibration")
            self._refresh_views()
            self.statusBar().showMessage(
                tr(self.ui_lang, "msg_line_propagated", count=updated), 4500
            )
        return updated

    def _auto_propagate_lines_to_linked_tracks(
        self, line_ids: List[str], *, persist: bool = True
    ) -> int:
        """Auto-propagates calibrated lines to unlocked other tracks when 🔗 Link Sync is active."""
        if self.project is None or not line_ids:
            return 0
        tracks = ensure_subtitle_tracks(self.project)
        if len(tracks) < 2:
            return 0
        flush_active_track_from_project(self.project)
        src_tid = str(self.project.get("active_subtitle_track_id") or tracks[0]["track_id"])
        src_lines = self.project.get("lines") or []
        linked_ids = self._linked_subtitle_track_ids or {
            str(t["track_id"]) for t in tracks if t["track_id"] != src_tid and not t.get("locked")
        }
        updated = 0
        for lid in line_ids:
            l_idx = next((i for i, l in enumerate(src_lines) if l.get("line_id") == lid), None)
            if l_idx is None:
                continue
            targets: List[Tuple[str, int]] = []
            for trk in tracks:
                tid = str(trk["track_id"])
                if tid == src_tid or tid not in linked_ids or trk.get("locked"):
                    continue
                m_idx, _ = find_matching_line_index(src_lines[l_idx], l_idx, trk.get("lines") or [])
                if m_idx is not None:
                    targets.append((tid, m_idx))
            if targets:
                rep = apply_line_calibration_to_targets(
                    self.project, src_tid, l_idx, targets, ignore_punctuation=True, copy_sub_curves=True
                )
                updated += len(rep)
        if updated > 0 and persist:
            self._persist_project("auto_link_propagate_calibration")
        return updated

    def export_all_subtitle_tracks(
        self,
        out_dir: str | Path,
        *,
        fmt: str = "ass",
        only_visible: bool = True,
    ) -> List[str]:
        """Batch-exports all (or all visible) subtitle tracks as separate files `<prefix><track_name>.<ext>`."""
        if not self.project:
            return []
        tracks = ensure_subtitle_tracks(self.project)
        flush_active_track_from_project(self.project)
        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        prefix = self._export_media_name_prefix()
        ext = "lrc" if fmt in ("lrc", "elrc") else fmt
        saved: List[str] = []

        for trk in tracks:
            if only_visible and not trk.get("visible", True):
                continue
            if not trk.get("lines"):
                continue
            trk_proj = dict(self.project)
            trk_proj["lines"] = trk["lines"]
            trk_proj["line_style_overrides"] = trk.get("line_style_overrides") or {}
            safe_name = sanitize_filename(str(trk.get("name") or trk["track_id"])) or str(trk["track_id"])
            out_path = dest_dir / f"{prefix}{safe_name}.{ext}"
            if fmt == "ass" and karaoke_pybridge is not None:
                content = compile_phonetic_ass(json.dumps(trk_proj))
            elif fmt == "srt" and karaoke_pybridge is not None:
                content = karaoke_pybridge.compile_srt(json.dumps(trk_proj))
            elif fmt == "elrc" and karaoke_pybridge is not None:
                content = karaoke_pybridge.compile_elrc(json.dumps(trk_proj))
            else:
                content = self.compile_plain_lrc(trk_proj)
            out_path.write_text(content, encoding="utf-8")
            saved.append(str(out_path))
        return saved


# Compatibility alias for existing callers/tests.
KaraokeStudioWindow = LyricPulseWindow
