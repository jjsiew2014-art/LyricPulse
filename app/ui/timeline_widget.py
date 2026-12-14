from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from PySide6.QtCore import QEvent, QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

from app.i18n import normalize_language, tr
from app.ui.theme import StudioColors, default_mono_font_name, default_ui_font_name
from app.subtitle_tracks import ensure_subtitle_tracks
from app.ui.timeline_workspace import TimelineNleMixin, nle_tooltip_html

try:
    import karaoke_pybridge  # type: ignore
except ImportError:
    karaoke_pybridge = None


CONFIDENCE_COLORS = {
    "verified": QColor("#34A853"),
    "needs_review": QColor("#D99B26"),
    "low_confidence": QColor("#D9535F"),
}

ROLE_COLORS = {
    "default": QColor("#4A7AC2"),
    "male": QColor("#4A7AC2"),
    "female": QColor("#9D748E"),
    "chorus": QColor("#B08D57"),
}


def _token_fill_progress(tok: dict, time_ms: int) -> float:
    s = int(tok["start_ms"])
    e = int(tok["end_ms"])
    if time_ms <= s:
        return 0.0
    if time_ms >= e:
        return 1.0
    sub_curves = tok.get("sub_curves") or []
    if not sub_curves:
        return (time_ms - s) / max(1, e - s)
    elapsed = time_ms - s
    total_w = sum(max(0.01, float(seg.get("weight", 1.0))) for seg in sub_curves)
    acc = 0.0
    for seg in sub_curves:
        off = int(seg.get("offset_ms", 0))
        sd = max(1, int(seg.get("duration_ms", 1)))
        w = max(0.01, float(seg.get("weight", 1.0))) / total_w
        if elapsed <= off + sd:
            return max(0.0, min(1.0, acc + w * max(0.0, (elapsed - off) / sd)))
        acc += w
    return 1.0


class LyricsTimelineWidget(TimelineNleMixin, QWidget):
    """
    Phase 2 High-Performance Multi-Track Lyrics Timeline:
    - Dual Waveform sources (Extracted Vocal Stem / Original Mix / Overlay Both) + Mel-Spectrogram
    - BPM Beat Grid overlay & magnetic beat snapping (±35ms)
    - Real-time active lyric banner & live intra-token karaoke wipe fill
    - Audition loop region for rapid red/yellow review inspection
    - Line header bar drag (shift whole line) & edge handles (proportional scale line)
    - Magnetic Legato boundary drag, Alt independent edge, Shift slide, & melisma sub-curve anchor drag
    """

    seek_requested = Signal(int)
    token_selected = Signal(str, str)
    token_timing_edited = Signal(str, str, int, int)
    legato_boundary_dragged = Signal(str, str, str, int)
    line_shifted = Signal(str, int)
    line_scaled = Signal(str, int, int)
    token_sub_curves_edited = Signal(str, str, str)
    token_split_requested = Signal(str, str, int)
    tokens_merge_requested = Signal(str, str, str)
    token_verified_requested = Signal(str, str)
    scroll_changed = Signal(int)
    zoom_changed = Signal(float)
    drag_finished = Signal(str)
    markers_changed = Signal()
    selected_tokens_changed = Signal(int)
    in_out_range_changed = Signal(object, object)
    lines_batch_shifted = Signal(list, int)
    tokens_batch_verify_requested = Signal(list)
    tokens_batch_nudged = Signal(list, int, str)
    timeline_delete_requested = Signal(list, list)
    video_enabled_changed = Signal(bool)
    audio_enabled_changed = Signal(bool)
    audio_track_enabled_changed = Signal(str, bool)
    audio_track_solo_changed = Signal(str, bool)
    audio_track_phase_changed = Signal(str, bool)
    audio_track_offset_changed = Signal(str, int)
    audio_track_offset_drag_finished = Signal(str, int)
    audio_track_selected = Signal(str)
    audio_track_context_requested = Signal(str, object)
    audio_files_dropped = Signal(list)
    subtitle_track_selected = Signal(str)
    subtitle_track_solo_changed = Signal(str)
    subtitle_track_expansion_changed = Signal()
    subtitle_track_visibility_changed = Signal(str, bool)  # legacy API; no Eye button
    subtitle_track_locked_changed = Signal(str, bool)
    subtitle_track_context_requested = Signal(str, object)
    subtitle_line_context_requested = Signal(str, object)
    subtitle_files_dropped = Signal(list)

    HEADER_W = 136
    RULER_H = 26
    VIDEO_H = 24
    LINE_BAR_H = 20

    _TRACK_PALETTE = (
        ("#34A853", "#121815", "#24342B"),  # A1 Master (Desaturated Emerald)
        ("#4E9AB5", "#12191E", "#253844"),  # A2 Minus-One (Muted Teal)
        ("#7C7FA8", "#171720", "#2E3042"),  # A3 Vocal / Guide (Muted Slate Violet)
        ("#B38B4D", "#1B1813", "#383022"),  # A4 Extra (Muted Ochre)
        ("#A66F89", "#1B1518", "#382830"),  # A5 Extra (Muted Dusty Rose)
    )

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(155)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._bg_layer_pixmap: Optional[QPixmap] = None
        self._bg_layer_key: Optional[tuple] = None
        self._bg_rev: int = 0

        # Cached QFont instances to avoid per-frame font allocation during scrolling/dragging
        ui_font = default_ui_font_name()
        mono_font = default_mono_font_name()
        self._font_ruler = QFont(mono_font, 9)
        self._font_loop = QFont(mono_font, 8, QFont.Weight.Bold)
        self._font_video = QFont(ui_font, 8)
        self._font_line = QFont(ui_font, 9, QFont.Weight.Normal)
        self._font_line_bold = QFont(ui_font, 9, QFont.Weight.DemiBold)
        self._font_ruby = QFont(mono_font, 8)
        self._font_tok = QFont(ui_font, 11, QFont.Weight.Medium)
        self._font_tok_sel = QFont(ui_font, 11, QFont.Weight.DemiBold)
        self._font_dur = QFont(mono_font, 7)
        self._font_hdr_title_zh = QFont(ui_font, 8, QFont.Weight.DemiBold)
        self._font_hdr_title_en = QFont(mono_font, 8, QFont.Weight.DemiBold)
        self._font_hdr_zh = QFont(ui_font, 8, QFont.Weight.Medium)
        self._font_hdr_en = QFont(mono_font, 8, QFont.Weight.Medium)
        self._font_banner = QFont(ui_font, 9, QFont.Weight.Medium)

        self.ui_lang: str = "zh"
        self._locked: bool = False
        self.project: Optional[dict] = None
        self.playhead_ms: int = 0
        self.px_per_sec: float = 30.0
        self.scroll_ms: int = 0
        self.view_mode: str = "waveform_and_mel"   # waveform | mel | waveform_and_mel
        self.waveform_source: str = "vocal"        # vocal | mix | overlay_both

        # Dual waveform & mel caches (legacy A1 shortcuts + full multi-track list)
        self.waveform_buckets: List[Tuple[float, float, float]] = []
        self.vocal_waveform_buckets: List[Tuple[float, float, float]] = []
        self.mix_waveform_buckets: List[Tuple[float, float, float]] = []
        self.mel_image: Optional[QImage] = None
        self.audio_duration_ms: int = 0
        self.audio_tracks: List[dict] = []
        self.selected_audio_track_id: Optional[str] = None
        self.waveform_ghost_overlay: bool = False
        self._audio_scroll_y: int = 0
        self._drag_audio_track_id: Optional[str] = None
        self._drag_audio_orig_offset: int = 0

        # Multi-subtitle track state (up to 5 tracks: S1..S5)
        self.subtitle_tracks: List[dict] = []
        self.active_subtitle_track_id: Optional[str] = None
        self._subtitle_scroll_y: int = 0
        self._active_drag_guide_ms: Optional[int] = None

        # BPM beat grid & snapping
        self.detected_bpm: float = 90.0
        self.beat_times_ms: List[int] = []
        self.show_beat_grid: bool = True
        self.snap_to_grid: bool = True

        # Audition loop region
        self.auto_loop_review: bool = True
        self.loop_start_ms: Optional[int] = None
        self.loop_end_ms: Optional[int] = None

        # Live tap-to-sync growing block preview `(line_idx, tok_idx, live_end_ms)`
        self.live_tap_preview: Optional[Tuple[int, int, int]] = None

        self.selected_line_id: Optional[str] = None
        self.selected_token_id: Optional[str] = None
        self.selected_token_ids: set[str] = set()
        self.selected_line_ids: set[str] = set()

        # Track visibility, height scaling, and timeline markers
        self.track_visibility: dict[str, bool] = {
            "video": True,
            "audio": True,
            "lines": True,
            "words": True,
        }
        self.video_enabled: bool = True
        self.audio_enabled: bool = True
        self._hovered_header_btn: Optional[str] = None
        self.track_height_scale: float = 1.0
        self.markers_ms: List[int] = []

        # Drag interaction state
        self._drag_mode: Optional[str] = None
        self._drag_mutated: bool = False
        self._drag_line_id: Optional[str] = None
        self._drag_left_id: Optional[str] = None
        self._drag_right_id: Optional[str] = None
        self._drag_sub_idx: int = 0
        self._drag_orig_start: int = 0
        self._drag_orig_end: int = 0
        self._drag_anchor_ms: int = 0
        self._drag_last_ms: int = 0
        self._drag_line_min_span: int = 40
        self._pan_anchor_x: float = 0.0
        self._pan_orig_scroll_ms: int = 0
        self._marquee_origin: Optional[QPointF] = None
        self._marquee_rect: Optional[QRectF] = None
        self._marquee_base_tokens: set[str] = set()
        self._nle_init()

    def set_project(self, project: Optional[dict]) -> None:
        self.project = project
        if project:
            track_max_end = max(
                (max(0, int(t.get("offset_ms", 0)) + int(t.get("duration_ms", 0))) for t in project.get("audio_tracks", [])),
                default=0,
            )
            self.audio_duration_ms = max(
                int(project.get("duration_ms", 0)),
                track_max_end,
                max((int(l["end_ms"]) for l in project.get("lines", [])), default=5000),
            )
            if "bpm" in project and float(project["bpm"]) > 0:
                self.detected_bpm = float(project["bpm"])
            if project.get("audio_tracks"):
                self.set_audio_tracks(project["audio_tracks"])
            tracks = ensure_subtitle_tracks(project)
            self.set_subtitle_tracks(tracks, active_track_id=project.get("active_subtitle_track_id"))
        else:
            self.subtitle_tracks = []
            self.active_subtitle_track_id = None
            self.activeSoloSubtitleTrackId = None
            self._subtitle_scroll_y = 0
            self.expanded_subtitle_track_ids.clear()
            self._nle_sync_scrollbar()
        self._bg_rev += 1
        self.update()

    def set_subtitle_tracks(
        self,
        tracks: List[dict],
        active_track_id: Optional[str] = None,
    ) -> None:
        """Synchronize multi-subtitle tracks (up to 5: S1..S5) for timeline rendering."""
        self.subtitle_tracks = list(tracks[:5]) if tracks else []
        if active_track_id and any(t.get("track_id") == active_track_id for t in self.subtitle_tracks):
            self.active_subtitle_track_id = active_track_id
        elif self.subtitle_tracks:
            self.active_subtitle_track_id = str(self.subtitle_tracks[0].get("track_id") or "S1")
        else:
            self.active_subtitle_track_id = None
        self._nle_sync_tracks()
        self._bg_rev += 1
        self.update()

    def set_audio_tracks(self, tracks: List[dict]) -> None:
        """Synchronize multi-track audio metadata while preserving existing waveform caches."""
        prev_by_id = {str(t.get("track_id")): t for t in self.audio_tracks}
        new_tracks: List[dict] = []
        for idx, src in enumerate(tracks or []):
            tid = str(src.get("track_id") or f"A{idx + 1}")
            prev = prev_by_id.get(tid) or {}
            prev_fp = str(prev.get("file_path") or "")
            src_fp = str(src.get("file_path") or "")
            prev_wp = prev.get("wav_path")
            src_wp = src.get("wav_path")
            same_file = bool(src_fp and prev_fp == src_fp) and (
                prev_wp == src_wp or prev_wp is None or src_wp is None
            )
            buckets = src.get("buckets")
            if buckets is None and same_file:
                buckets = prev.get("buckets")
            if buckets is None and idx == 0:
                buckets = self.mix_waveform_buckets or self.waveform_buckets or []
            mel_img = src.get("mel_image")
            if mel_img is None and same_file:
                mel_img = prev.get("mel_image")
            dur_ms = int(src.get("duration_ms") or (prev.get("duration_ms") if same_file else 0) or 0)
            entry = {
                "track_id": tid,
                "name": str(src.get("name") or tid),
                "role": str(src.get("role") or ("master" if idx == 0 else "custom")),
                "file_path": str(src.get("file_path") or ""),
                "wav_path": src.get("wav_path"),
                "offset_ms": int(src.get("offset_ms", 0)),
                "offset_samples_44100": src.get("offset_samples_44100"),
                "duration_ms": dur_ms,
                "enabled": bool(src.get("enabled", True)),
                "solo": bool(src.get("solo", False)),
                "volume": float(src.get("volume", 1.0)),
                "invert_phase": bool(src.get("invert_phase", False)),
                "locked": bool(src.get("locked", idx == 0)),
                "color": src.get("color"),
                "align_confidence": src.get("align_confidence"),
                "align_drift_ppm": src.get("align_drift_ppm"),
                "buckets": list(buckets) if buckets else [],
                "mel_image": mel_img,
            }
            new_tracks.append(entry)
        self.audio_tracks = new_tracks
        if self.audio_tracks:
            self.audio_enabled = bool(self.audio_tracks[0].get("enabled", True))
            if self.selected_audio_track_id not in {t["track_id"] for t in self.audio_tracks}:
                self.selected_audio_track_id = self.audio_tracks[0]["track_id"]
            max_end = max(
                (max(0, int(t["offset_ms"]) + int(t["duration_ms"])) for t in self.audio_tracks),
                default=0,
            )
            if max_end > 0:
                self.audio_duration_ms = max(self.audio_duration_ms, max_end)
        base_min_h = max(155, self.RULER_H + self.VIDEO_H + 46 + max(0, len(self.audio_tracks) - 1) * 30 + 2 + 40)
        self.setMinimumHeight(base_min_h)
        self._nle_sync_scrollbar()
        self._bg_rev += 1
        self.update()

    def set_audio_track_visuals(
        self,
        track_id: str,
        duration_ms: int,
        buckets: Optional[List[Tuple[float, float, float]]] = None,
        mel_rgba_bytes: Optional[bytes] = None,
        mel_dims: Optional[Tuple[int, int]] = None,
    ) -> None:
        for idx, trk in enumerate(self.audio_tracks):
            if trk["track_id"] == track_id:
                if int(duration_ms) > 0:
                    trk["duration_ms"] = int(duration_ms)
                    self.audio_duration_ms = max(
                        self.audio_duration_ms,
                        max(0, int(trk.get("offset_ms", 0)) + int(duration_ms)),
                    )
                if buckets is not None:
                    trk["buckets"] = list(buckets)
                    if idx == 0:
                        self.mix_waveform_buckets = list(buckets)
                        if not self.vocal_waveform_buckets:
                            self.waveform_buckets = self.mix_waveform_buckets
                if mel_rgba_bytes is not None and mel_dims is not None:
                    n_frames, n_mels = mel_dims
                    if n_frames > 0 and n_mels > 0 and len(mel_rgba_bytes) >= n_frames * n_mels * 4:
                        qimg = QImage(
                            mel_rgba_bytes,
                            n_frames,
                            n_mels,
                            n_frames * 4,
                            QImage.Format.Format_RGBA8888,
                        ).copy()
                        trk["mel_image"] = qimg
                        if idx == 0:
                            self.mel_image = qimg
                break
        self._bg_rev += 1
        self.update()

    def set_waveform_ghost_overlay(self, enabled: bool) -> None:
        val = bool(enabled)
        if self.waveform_ghost_overlay != val:
            self.waveform_ghost_overlay = val
            self._bg_rev += 1
            self.update()

    def set_audio_samples(
        self,
        samples: List[float],
        sample_rate: int,
        duration_ms: int,
        source: str = "vocal",
    ) -> None:
        if source == "mix" and int(duration_ms) > 0:
            self.audio_duration_ms = int(duration_ms)
        else:
            self.audio_duration_ms = max(self.audio_duration_ms, int(duration_ms))
        if karaoke_pybridge is not None and samples:
            num_buckets = max(200, min(8000, int((max(1, duration_ms) / 1000.0) * 60)))
            buckets = karaoke_pybridge.compute_waveform_peaks(samples, num_buckets)
            mel_bytes: Optional[bytes] = None
            mel_dims: Optional[Tuple[int, int]] = None
            if source == "vocal" or self.mel_image is None:
                hop = max(160, sample_rate // 100, len(samples) // 4000)
                n_frames, n_mels, flat = karaoke_pybridge.compute_mel_spectrogram(
                    samples, sample_rate, 512, hop, 40
                )
                if n_frames > 0 and n_mels > 0:
                    mel_bytes = self.build_mel_rgba_bytes(n_frames, n_mels, flat)
                    if mel_bytes is not None:
                        mel_dims = (n_frames, n_mels)
            self.set_precomputed_audio_visuals(
                duration_ms,
                source=source,
                buckets=buckets,
                mel_rgba_bytes=mel_bytes,
                mel_dims=mel_dims,
            )
            return
        self.update()

    def set_precomputed_audio_visuals(
        self,
        duration_ms: int,
        source: str = "mix",
        buckets: Optional[List[float]] = None,
        mel_rgba_bytes: Optional[bytes] = None,
        mel_dims: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Apply precomputed waveform buckets & RGBA Mel bytes without heavy CPU work on GUI thread."""
        if source == "mix" and int(duration_ms) > 0:
            self.audio_duration_ms = int(duration_ms)
        else:
            self.audio_duration_ms = max(self.audio_duration_ms, int(duration_ms))
        if buckets is not None:
            if source == "mix":
                self.mix_waveform_buckets = list(buckets)
                if not self.vocal_waveform_buckets:
                    self.waveform_buckets = self.mix_waveform_buckets
                if self.audio_tracks:
                    self.audio_tracks[0]["buckets"] = list(buckets)
                    if int(duration_ms) > 0:
                        self.audio_tracks[0]["duration_ms"] = int(duration_ms)
            else:
                self.vocal_waveform_buckets = list(buckets)
                self.waveform_buckets = self.vocal_waveform_buckets
        if mel_rgba_bytes is not None and mel_dims is not None:
            n_frames, n_mels = mel_dims
            if n_frames > 0 and n_mels > 0 and len(mel_rgba_bytes) >= n_frames * n_mels * 4:
                self.mel_image = QImage(
                    mel_rgba_bytes,
                    n_frames,
                    n_mels,
                    n_frames * 4,
                    QImage.Format.Format_RGBA8888,
                ).copy()
                if self.audio_tracks:
                    self.audio_tracks[0]["mel_image"] = self.mel_image
        self._bg_rev += 1
        self.update()

    def set_mix_samples(self, samples: List[float], sample_rate: int, duration_ms: int) -> None:
        self.set_audio_samples(samples, sample_rate, duration_ms, source="mix")

    def set_vocal_samples(self, samples: List[float], sample_rate: int, duration_ms: int) -> None:
        self.set_audio_samples(samples, sample_rate, duration_ms, source="vocal")

    def set_waveform_source(self, source: str) -> None:
        if source in ("vocal", "mix", "overlay_both"):
            self.waveform_source = source
            self._bg_rev += 1
            self.update()

    def set_beat_grid(
        self,
        bpm: float,
        beats_ms: List[int],
        show_grid: Optional[bool] = None,
        snap_to_grid: Optional[bool] = None,
    ) -> None:
        self.detected_bpm = float(bpm)
        self.beat_times_ms = sorted(int(b) for b in beats_ms)
        if show_grid is not None:
            self.show_beat_grid = show_grid
        if snap_to_grid is not None:
            self.snap_to_grid = snap_to_grid
        self._bg_rev += 1
        self.update()

    def set_audition_loop(self, start_ms: Optional[int], end_ms: Optional[int]) -> None:
        if start_ms is not None and end_ms is not None and end_ms > start_ms + 100:
            self.loop_start_ms = int(start_ms)
            self.loop_end_ms = int(end_ms)
        else:
            self.loop_start_ms = None
            self.loop_end_ms = None
        self._bg_rev += 1
        self.in_out_range_changed.emit(self.loop_start_ms, self.loop_end_ms)
        self.update()

    def clear_audition_loop(self) -> None:
        self.set_audition_loop(None, None)

    def set_live_tap_preview(self, preview: Optional[Tuple[int, int, int]]) -> None:
        self.live_tap_preview = preview
        self.update()

    def snap_ms(self, ms: int, bypass_snap: bool = False, threshold_ms: int = 35) -> int:
        ms = max(0, int(ms))
        if bypass_snap or not self.snap_to_grid or not self.beat_times_ms:
            return ms
        idx = bisect.bisect_left(self.beat_times_ms, ms)
        best = ms
        best_dist = threshold_ms + 1
        for cand_idx in (idx - 1, idx):
            if 0 <= cand_idx < len(self.beat_times_ms):
                dist = abs(self.beat_times_ms[cand_idx] - ms)
                if dist <= threshold_ms and dist < best_dist:
                    best = self.beat_times_ms[cand_idx]
                    best_dist = dist
        return best

    @staticmethod
    def build_mel_rgba_bytes(n_frames: int, n_mels: int, flat: List[float]) -> Optional[bytes]:
        if n_frames <= 0 or n_mels <= 0 or len(flat) < n_frames * n_mels:
            return None
        arr = np.asarray(flat[: n_frames * n_mels], dtype=np.float32).reshape(n_frames, n_mels).T[::-1, :]
        arr = np.clip(arr, 0.0, 2.0)
        rgba = np.empty((n_mels, n_frames, 4), dtype=np.uint8)
        rgba[..., 0] = np.clip(arr * 220.0, 0.0, 255.0).astype(np.uint8)
        rgba[..., 1] = np.clip((arr ** 1.4) * 180.0, 0.0, 255.0).astype(np.uint8)
        rgba[..., 2] = np.clip(45.0 + arr * 200.0, 0.0, 255.0).astype(np.uint8)
        rgba[..., 3] = np.clip(35.0 + arr * 150.0, 0.0, 255.0).astype(np.uint8)
        return np.ascontiguousarray(rgba).tobytes()

    @staticmethod
    def _build_mel_qimage(n_frames: int, n_mels: int, flat: List[float]) -> QImage:
        raw = LyricsTimelineWidget.build_mel_rgba_bytes(n_frames, n_mels, flat)
        if raw is None:
            return QImage()
        return QImage(
            raw, n_frames, n_mels, n_frames * 4, QImage.Format.Format_RGBA8888
        ).copy()

    def set_ui_lang(self, lang: str) -> None:
        self.ui_lang = normalize_language(lang)
        self._bg_rev += 1
        self.update()

    @property
    def is_locked(self) -> bool:
        return bool(self._locked)

    def set_locked(self, locked: bool) -> None:
        locked_b = bool(locked)
        if self._locked == locked_b:
            return
        self._locked = locked_b
        if locked_b:
            self._drag_mode = None
            self._drag_mutated = False
            self.setCursor(Qt.CursorShape.ForbiddenCursor)
        else:
            self.unsetCursor()
        self.update()

    def set_track_visibility(self, track: str, visible: bool) -> None:
        if track in self.track_visibility:
            self.track_visibility[track] = bool(visible)
            self._bg_rev += 1
            self.update()

    def set_video_enabled(self, enabled: bool, *, emit: bool = False) -> None:
        val = bool(enabled)
        if self.video_enabled != val:
            self.video_enabled = val
            self._bg_rev += 1
            self.update()
            if emit:
                self.video_enabled_changed.emit(val)

    def set_audio_enabled(self, enabled: bool, *, emit: bool = False) -> None:
        val = bool(enabled)
        changed = self.audio_enabled != val
        self.audio_enabled = val
        if self.audio_tracks and self.audio_tracks[0].get("enabled") != val:
            self.audio_tracks[0]["enabled"] = val
            changed = True
        if changed:
            self._bg_rev += 1
            self.update()
            if emit:
                self.audio_enabled_changed.emit(val)
                if self.audio_tracks:
                    self.audio_track_enabled_changed.emit(self.audio_tracks[0]["track_id"], val)

    def set_audio_track_enabled(self, track_id: str, enabled: bool, *, emit: bool = False) -> None:
        val = bool(enabled)
        for idx, trk in enumerate(self.audio_tracks):
            if trk["track_id"] == track_id:
                if trk.get("enabled") != val:
                    trk["enabled"] = val
                    if idx == 0:
                        self.audio_enabled = val
                    self._bg_rev += 1
                    self.update()
                    if emit:
                        self.audio_track_enabled_changed.emit(track_id, val)
                        if idx == 0:
                            self.audio_enabled_changed.emit(val)
                return
        if track_id == "A1":
            self.set_audio_enabled(val, emit=emit)

    def set_audio_track_solo(self, track_id: str, solo: bool, *, emit: bool = False) -> None:
        val = bool(solo)
        for trk in self.audio_tracks:
            if trk["track_id"] == track_id:
                if trk.get("solo") != val:
                    trk["solo"] = val
                    self._bg_rev += 1
                    self.update()
                    if emit:
                        self.audio_track_solo_changed.emit(track_id, val)
                return

    def set_audio_track_phase(self, track_id: str, invert_phase: bool, *, emit: bool = False) -> None:
        val = bool(invert_phase)
        for trk in self.audio_tracks:
            if trk["track_id"] == track_id:
                if trk.get("invert_phase") != val:
                    trk["invert_phase"] = val
                    self._bg_rev += 1
                    self.update()
                    if emit:
                        self.audio_track_phase_changed.emit(track_id, val)
                return

    def set_track_height_scale(self, scale: float) -> None:
        self.track_height_scale = max(0.7, min(1.6, float(scale)))
        # Retain the compatibility setting, but never inflate compact subtitle lanes.
        base_min_h = max(155, self.RULER_H + self.VIDEO_H + 46 + max(0, len(self.audio_tracks) - 1) * 30 + 2 + 40)
        self.setMinimumHeight(base_min_h)
        self._nle_sync_scrollbar()
        self._bg_rev += 1
        self.update()

    def add_marker(self, ms: Optional[int] = None) -> int:
        target = max(0, int(self.playhead_ms if ms is None else ms))
        if target not in self.markers_ms:
            self.markers_ms.append(target)
            self.markers_ms.sort()
            self.markers_changed.emit()
            self.update()
        return target

    def remove_nearest_marker(self, ms: Optional[int] = None, tol_ms: int = 350) -> Optional[int]:
        if not self.markers_ms:
            return None
        ref = int(self.playhead_ms if ms is None else ms)
        nearest = min(self.markers_ms, key=lambda m: abs(m - ref))
        if abs(nearest - ref) <= tol_ms:
            self.markers_ms.remove(nearest)
            self.markers_changed.emit()
            self.update()
            return nearest
        return None

    def clear_markers(self) -> None:
        if self.markers_ms:
            self.markers_ms.clear()
            self.markers_changed.emit()
            self.update()

    def jump_to_next_marker(self, reverse: bool = False) -> Optional[int]:
        if not self.markers_ms:
            return None
        chosen = None
        if reverse:
            for m in reversed(self.markers_ms):
                if m < self.playhead_ms - 60:
                    chosen = m
                    break
            if chosen is None:
                chosen = self.markers_ms[-1]
        else:
            for m in self.markers_ms:
                if m > self.playhead_ms + 60:
                    chosen = m
                    break
            if chosen is None:
                chosen = self.markers_ms[0]
        self.set_playhead_ms(chosen)
        self.seek_requested.emit(chosen)
        return chosen

    def _sync_selected_lines_from_tokens(self) -> None:
        if not self.project:
            self.selected_line_ids = {self.selected_line_id} if self.selected_line_id else set()
            return
        sel_lines: set[str] = set()
        for line in self.project.get("lines", []):
            lid = line.get("line_id")
            if lid and any(t.get("token_id") in self.selected_token_ids for t in line.get("tokens", [])):
                sel_lines.add(lid)
        if not sel_lines and self.selected_line_id:
            sel_lines.add(self.selected_line_id)
        self.selected_line_ids = sel_lines

    def select_all_tokens(self) -> int:
        if not self.project:
            self.selected_token_ids = set()
            self.selected_line_ids = set()
            self.selected_tokens_changed.emit(0)
            self.update()
            return 0
        all_tids: set[str] = set()
        all_lids: set[str] = set()
        first_lid: Optional[str] = None
        first_tid: Optional[str] = None
        for line in self.project.get("lines", []):
            lid = line.get("line_id")
            if lid:
                all_lids.add(lid)
                if first_lid is None:
                    first_lid = lid
            for tok in line.get("tokens", []):
                tid = tok.get("token_id")
                if tid:
                    all_tids.add(tid)
                    if first_tid is None:
                        first_tid = tid
        self.selected_token_ids = all_tids
        self.selected_line_ids = all_lids
        if self.selected_line_id not in all_lids and first_lid:
            self.selected_line_id = first_lid
        if self.selected_token_id not in all_tids and first_tid:
            self.selected_token_id = first_tid
        self.selected_tokens_changed.emit(len(self.selected_token_ids))
        if self.selected_line_id and self.selected_token_id:
            self.token_selected.emit(self.selected_line_id, self.selected_token_id)
        self.update()
        return len(self.selected_token_ids)

    def clear_multi_selection(self) -> None:
        self.selected_token_ids = {self.selected_token_id} if self.selected_token_id else set()
        self.selected_line_ids = {self.selected_line_id} if self.selected_line_id else set()
        self.selected_tokens_changed.emit(len(self.selected_token_ids))
        self.update()

    def set_playhead_ms(self, ms: int) -> None:
        new_ms = max(0, int(ms))
        if new_ms == self.playhead_ms:
            return
        self.playhead_ms = new_ms
        if self._drag_mode != "scrub" and getattr(self, "follow_mode", "smooth") != "off":
            view_span_ms = int((max(100, self.width() - self.HEADER_W) / max(0.25, self.px_per_sec)) * 1000.0)
            old_scroll = self.scroll_ms
            if getattr(self, "follow_mode", "smooth") == "smooth":
                self.scroll_ms = max(0, self.playhead_ms - int(view_span_ms * 0.5))
            elif self.playhead_ms > self.scroll_ms + int(view_span_ms * 0.85):
                self.scroll_ms = max(0, self.playhead_ms - int(view_span_ms * 0.2))
            elif self.playhead_ms < self.scroll_ms:
                self.scroll_ms = max(0, self.playhead_ms - int(view_span_ms * 0.1))
            if self.scroll_ms != old_scroll:
                self.scroll_changed.emit(self.scroll_ms)
        self.update()

    def set_scroll_ms(self, ms: int) -> None:
        clamped = max(0, min(max(0, self.audio_duration_ms), int(ms)))
        if clamped != self.scroll_ms:
            self.scroll_ms = clamped
            self.scroll_changed.emit(self.scroll_ms)
            self.update()

    def set_view_mode(self, mode: str) -> None:
        self.view_mode = mode
        self._bg_rev += 1
        self.update()

    def min_zoom_px_per_sec(self) -> float:
        """Minimum zoom allowing full-song overview even for multi-minute tracks."""
        dur_ms = max(5000, int(self.audio_duration_ms))
        track_w = max(320, self.width() - self.HEADER_W - 30)
        fit_px = (track_w * 1000.0) / dur_ms
        return max(0.25, min(30.0, fit_px * 0.85))

    def set_zoom(self, px_per_sec: float) -> None:
        min_px = self.min_zoom_px_per_sec()
        new_zoom = max(min_px, min(500.0, float(px_per_sec)))
        if abs(new_zoom - self.px_per_sec) > 0.02:
            self.px_per_sec = new_zoom
            self.zoom_changed.emit(self.px_per_sec)
        self.update()

    def zoom_to_fit(self) -> None:
        dur_ms = max(5000, int(self.audio_duration_ms))
        track_w = max(320, self.width() - self.HEADER_W - 24)
        fit_px = max(self.min_zoom_px_per_sec(), min(300.0, (track_w * 1000.0) / dur_ms))
        self.scroll_ms = 0
        self.scroll_changed.emit(0)
        self.set_zoom(fit_px)
        self.zoom_changed.emit(self.px_per_sec)

    def ms_to_x(self, ms: int) -> float:
        return self.HEADER_W + ((ms - self.scroll_ms) / 1000.0) * self.px_per_sec

    def x_to_ms(self, x: float) -> int:
        return max(0, int(round(self.scroll_ms + ((x - self.HEADER_W) / self.px_per_sec) * 1000.0)))

    # --- Programmatic Navigation & Precision Editing ---

    def _find_selected_indices(self) -> Optional[Tuple[int, int]]:
        if self._drag_mode == "audio_clip_shift" and self._drag_audio_track_id:
            if not self._drag_mutated and abs(event.position().x() - self._pan_anchor_x) < 4.0:
                return
            self._drag_mutated = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            raw_cur_ms = int(round(self.scroll_ms + ((event.position().x() - self.HEADER_W) / max(0.25, self.px_per_sec)) * 1000.0))
            delta_ms = raw_cur_ms - self._drag_anchor_ms
            new_off = self._drag_audio_orig_offset + delta_ms
            # Gentle magnetic snap to 0 ms when within 12 px
            zero_snap_ms = int(round((12.0 / max(0.25, self.px_per_sec)) * 1000.0))
            if abs(new_off) <= max(15, zero_snap_ms) and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
                new_off = 0
            for trk in self.audio_tracks:
                if trk["track_id"] == self._drag_audio_track_id:
                    trk["offset_ms"] = new_off
                    break
            self._bg_rev += 1
            self.update()
            self.audio_track_offset_changed.emit(self._drag_audio_track_id, new_off)
            QToolTip.showText(event.globalPosition().toPoint(), f"Offset: {new_off:+d} ms", self)
            return
        if not self.project:
            return None
        lines = self.project.get("lines", [])
        for l_idx, line in enumerate(lines):
            if line["line_id"] == self.selected_line_id:
                for t_idx, tok in enumerate(line.get("tokens", [])):
                    if tok["token_id"] == self.selected_token_id:
                        return (l_idx, t_idx)
        return None

    def select_adjacent_token(self, step: int) -> Optional[Tuple[str, str]]:
        """Moves token selection by `step` (`-1` previous, `+1` next), crossing lines seamlessly."""
        if self._drag_mode == "audio_clip_shift" and self._drag_audio_track_id:
            if not self._drag_mutated and abs(event.position().x() - self._pan_anchor_x) < 4.0:
                return
            self._drag_mutated = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            raw_cur_ms = int(round(self.scroll_ms + ((event.position().x() - self.HEADER_W) / max(0.25, self.px_per_sec)) * 1000.0))
            delta_ms = raw_cur_ms - self._drag_anchor_ms
            new_off = self._drag_audio_orig_offset + delta_ms
            # Gentle magnetic snap to 0 ms when within 12 px
            zero_snap_ms = int(round((12.0 / max(0.25, self.px_per_sec)) * 1000.0))
            if abs(new_off) <= max(15, zero_snap_ms) and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
                new_off = 0
            for trk in self.audio_tracks:
                if trk["track_id"] == self._drag_audio_track_id:
                    trk["offset_ms"] = new_off
                    break
            self._bg_rev += 1
            self.update()
            self.audio_track_offset_changed.emit(self._drag_audio_track_id, new_off)
            QToolTip.showText(event.globalPosition().toPoint(), f"Offset: {new_off:+d} ms", self)
            return
        if not self.project:
            return None
        flat: List[Tuple[str, dict]] = []
        for line in self.project.get("lines", []):
            for tok in line.get("tokens", []):
                flat.append((line["line_id"], tok))
        if not flat:
            return None

        cur_idx = None
        for idx, (lid, tok) in enumerate(flat):
            if lid == self.selected_line_id and tok["token_id"] == self.selected_token_id:
                cur_idx = idx
                break

        if cur_idx is None:
            target_idx = 0 if step >= 0 else len(flat) - 1
        else:
            target_idx = max(0, min(len(flat) - 1, cur_idx + step))

        lid, tok = flat[target_idx]
        self.selected_line_id = lid
        self.selected_token_id = tok["token_id"]
        self.selected_token_ids = {tok["token_id"]}
        self.selected_line_ids = {lid}
        self.selected_tokens_changed.emit(1)
        self.token_selected.emit(lid, tok["token_id"])
        self.update()
        return (lid, tok["token_id"])

    def select_adjacent_line(self, step: int) -> Optional[str]:
        """Moves selection to previous (`-1`) or next (`+1`) lyric line and seeks to its start."""
        if self._drag_mode == "audio_clip_shift" and self._drag_audio_track_id:
            if not self._drag_mutated and abs(event.position().x() - self._pan_anchor_x) < 4.0:
                return
            self._drag_mutated = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            raw_cur_ms = int(round(self.scroll_ms + ((event.position().x() - self.HEADER_W) / max(0.25, self.px_per_sec)) * 1000.0))
            delta_ms = raw_cur_ms - self._drag_anchor_ms
            new_off = self._drag_audio_orig_offset + delta_ms
            # Gentle magnetic snap to 0 ms when within 12 px
            zero_snap_ms = int(round((12.0 / max(0.25, self.px_per_sec)) * 1000.0))
            if abs(new_off) <= max(15, zero_snap_ms) and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
                new_off = 0
            for trk in self.audio_tracks:
                if trk["track_id"] == self._drag_audio_track_id:
                    trk["offset_ms"] = new_off
                    break
            self._bg_rev += 1
            self.update()
            self.audio_track_offset_changed.emit(self._drag_audio_track_id, new_off)
            QToolTip.showText(event.globalPosition().toPoint(), f"Offset: {new_off:+d} ms", self)
            return
        if not self.project:
            return None
        lines = self.project.get("lines", [])
        if not lines:
            return None
        cur_idx = None
        for idx, line in enumerate(lines):
            if line.get("line_id") == self.selected_line_id:
                cur_idx = idx
                break
        if cur_idx is None:
            target_idx = 0 if step >= 0 else len(lines) - 1
        else:
            target_idx = max(0, min(len(lines) - 1, cur_idx + step))

        line = lines[target_idx]
        lid = line["line_id"]
        self.selected_line_id = lid
        toks = line.get("tokens", [])
        self.selected_line_ids = {lid}
        self.selected_token_ids = {t["token_id"] for t in toks if t.get("token_id")}
        if toks:
            tid = toks[0]["token_id"]
            self.selected_token_id = tid
            self.selected_tokens_changed.emit(len(self.selected_token_ids))
            self.token_selected.emit(lid, tid)
        target_ms = int(line.get("start_ms", 0))
        self.set_playhead_ms(target_ms)
        self.seek_requested.emit(target_ms)
        return lid

    def nudge_selected_token(
        self,
        delta_ms: int,
        edge: str = "both",
        legato: bool = True,
    ) -> Optional[Tuple[int, int]]:
        """
        Nudges selected token(s) timing by `delta_ms`:
        - `edge='both'`: translates token(s) (`start+delta, end+delta`)
        - `edge='end'`: moves end (legato-linked to next token if single and `legato=True`)
        - `edge='start'`: moves start (legato-linked to prev token if single and `legato=True`)
        """
        if not self.project:
            return None
        if len(self.selected_token_ids) > 1:
            pairs: List[Tuple[str, str]] = []
            for line in self.project.get("lines", []):
                lid = line.get("line_id")
                for tok in line.get("tokens", []):
                    if tok.get("token_id") in self.selected_token_ids:
                        pairs.append((lid, tok["token_id"]))
            if len(pairs) > 1:
                self.tokens_batch_nudged.emit(pairs, int(delta_ms), str(edge))
                return (int(delta_ms), int(delta_ms))

        pos = self._find_selected_indices()
        if not pos:
            return None
        l_idx, t_idx = pos
        line = self.project["lines"][l_idx]
        tokens = line["tokens"]
        tok = tokens[t_idx]
        lid, tid = line["line_id"], tok["token_id"]

        if edge == "end":
            new_end = max(int(tok["start_ms"]) + 20, int(tok["end_ms"]) + delta_ms)
            if legato and t_idx + 1 < len(tokens):
                nxt = tokens[t_idx + 1]
                clamped = max(int(tok["start_ms"]) + 20, min(int(nxt["end_ms"]) - 20, new_end))
                self.legato_boundary_dragged.emit(lid, tid, nxt["token_id"], clamped)
                return (int(tok["start_ms"]), clamped)
            self.token_timing_edited.emit(lid, tid, int(tok["start_ms"]), new_end)
            return (int(tok["start_ms"]), new_end)

        if edge == "start":
            new_start = max(0, min(int(tok["end_ms"]) - 20, int(tok["start_ms"]) + delta_ms))
            if legato and t_idx > 0:
                prv = tokens[t_idx - 1]
                clamped = max(int(prv["start_ms"]) + 20, min(int(tok["end_ms"]) - 20, new_start))
                self.legato_boundary_dragged.emit(lid, prv["token_id"], tid, clamped)
                return (clamped, int(tok["end_ms"]))
            self.token_timing_edited.emit(lid, tid, new_start, int(tok["end_ms"]))
            return (new_start, int(tok["end_ms"]))

        dur = max(20, int(tok["end_ms"]) - int(tok["start_ms"]))
        new_s = max(0, int(tok["start_ms"]) + delta_ms)
        new_e = new_s + dur
        self.token_timing_edited.emit(lid, tid, new_s, new_e)
        return (new_s, new_e)

    def nudge_selected_line(self, delta_ms: int) -> Optional[str]:
        if not self.project:
            return None
        if len(self.selected_line_ids) > 1:
            ordered = [
                line["line_id"]
                for line in self.project.get("lines", [])
                if line.get("line_id") in self.selected_line_ids
            ]
            if len(ordered) > 1:
                self.lines_batch_shifted.emit(ordered, int(delta_ms))
                return ordered[0]
        lid = self.selected_line_id
        if not lid:
            for line in self.project.get("lines", []):
                if int(line["start_ms"]) <= self.playhead_ms <= int(line["end_ms"]):
                    lid = line["line_id"]
                    break
        if not lid and self.project.get("lines"):
            lid = self.project["lines"][0]["line_id"]
        if lid:
            self.line_shifted.emit(lid, int(delta_ms))
        return lid

    def split_selected_token(self, split_ms: Optional[int] = None) -> Optional[int]:
        if self._locked:
            return None
        pos = self._find_selected_indices()
        if not pos and self.project:
            # Support Premiere/CapCut razor split directly at playhead if nothing is selected
            for line in self.project.get("lines", []):
                for tok in line.get("tokens", []):
                    if int(tok["start_ms"]) + 12 <= self.playhead_ms <= int(tok["end_ms"]) - 12:
                        self.selected_line_id = line["line_id"]
                        self.selected_token_id = tok["token_id"]
                        pos = self._find_selected_indices()
                        break
                if pos:
                    break
        if not pos or not self.project:
            return None
        l_idx, t_idx = pos
        line = self.project["lines"][l_idx]
        tok = line["tokens"][t_idx]
        s_ms, e_ms = int(tok["start_ms"]), int(tok["end_ms"])
        if e_ms - s_ms < 24:
            return None
        if split_ms is None:
            if s_ms + 12 <= self.playhead_ms <= e_ms - 12:
                split_ms = self.playhead_ms
            else:
                split_ms = (s_ms + e_ms) // 2
        split_ms = max(s_ms + 12, min(e_ms - 12, int(split_ms)))
        self.token_split_requested.emit(line["line_id"], tok["token_id"], split_ms)
        return split_ms

    def merge_selected_token_with_next(self) -> Optional[Tuple[str, str]]:
        if self._locked:
            return None
        pos = self._find_selected_indices()
        if not pos or not self.project:
            return None
        l_idx, t_idx = pos
        line = self.project["lines"][l_idx]
        tokens = line["tokens"]
        if len(self.selected_token_ids) > 1:
            sel_indices = [
                i for i, tk in enumerate(tokens) if tk["token_id"] in self.selected_token_ids
            ]
            if len(sel_indices) >= 2:
                i0, i1 = sel_indices[0], sel_indices[-1]
                if i1 - i0 >= 1:
                    t1 = tokens[i0]["token_id"]
                    t2 = tokens[i0 + 1]["token_id"]
                    self.tokens_merge_requested.emit(line["line_id"], t1, t2)
                    return (t1, t2)
        if t_idx + 1 >= len(tokens):
            return None
        t1 = tokens[t_idx]["token_id"]
        t2 = tokens[t_idx + 1]["token_id"]
        self.tokens_merge_requested.emit(line["line_id"], t1, t2)
        return (t1, t2)

    def verify_selected_token(self) -> Optional[str]:
        if self._locked or not self.project:
            return None
        if len(self.selected_token_ids) > 1:
            pairs: List[Tuple[str, str]] = []
            for line in self.project.get("lines", []):
                for tok in line.get("tokens", []):
                    if tok["token_id"] in self.selected_token_ids:
                        pairs.append((line["line_id"], tok["token_id"]))
            if pairs:
                self.tokens_batch_verify_requested.emit(pairs)
                return pairs[-1][1]
        pos = self._find_selected_indices()
        if not pos:
            return None
        l_idx, t_idx = pos
        line = self.project["lines"][l_idx]
        tok = line["tokens"][t_idx]
        self.token_verified_requested.emit(line["line_id"], tok["token_id"])
        return tok["token_id"]

    def jump_to_next_review_token(self, reverse: bool = False) -> Optional[dict]:
        """Jumps forward (`reverse=False`) or backward (`reverse=True`) to flagged tokens and sets audition loop."""
        if self._drag_mode == "audio_clip_shift" and self._drag_audio_track_id:
            if not self._drag_mutated and abs(event.position().x() - self._pan_anchor_x) < 4.0:
                return
            self._drag_mutated = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            raw_cur_ms = int(round(self.scroll_ms + ((event.position().x() - self.HEADER_W) / max(0.25, self.px_per_sec)) * 1000.0))
            delta_ms = raw_cur_ms - self._drag_anchor_ms
            new_off = self._drag_audio_orig_offset + delta_ms
            # Gentle magnetic snap to 0 ms when within 12 px
            zero_snap_ms = int(round((12.0 / max(0.25, self.px_per_sec)) * 1000.0))
            if abs(new_off) <= max(15, zero_snap_ms) and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
                new_off = 0
            for trk in self.audio_tracks:
                if trk["track_id"] == self._drag_audio_track_id:
                    trk["offset_ms"] = new_off
                    break
            self._bg_rev += 1
            self.update()
            self.audio_track_offset_changed.emit(self._drag_audio_track_id, new_off)
            QToolTip.showText(event.globalPosition().toPoint(), f"Offset: {new_off:+d} ms", self)
            return
        if not self.project:
            return None
        candidates = []
        for line in self.project.get("lines", []):
            for tok in line.get("tokens", []):
                if tok.get("status") in ("low_confidence", "needs_review"):
                    candidates.append((line["line_id"], tok))
        if not candidates:
            return None

        chosen = None
        if reverse:
            for l_id, tok in reversed(candidates):
                if int(tok["start_ms"]) < self.playhead_ms - 280 and tok["token_id"] != self.selected_token_id:
                    chosen = (l_id, tok)
                    break
            if chosen is None:
                chosen = candidates[-1]
        else:
            for l_id, tok in candidates:
                if int(tok["start_ms"]) > self.playhead_ms + 20 and tok["token_id"] != self.selected_token_id:
                    chosen = (l_id, tok)
                    break
            if chosen is None:
                chosen = candidates[0]

        l_id, tok = chosen
        self.selected_line_id = l_id
        self.selected_token_id = tok["token_id"]
        target_ms = max(0, int(tok["start_ms"]) - 250)
        if self.auto_loop_review:
            self.set_audition_loop(
                max(0, int(tok["start_ms"]) - 1200),
                int(tok["end_ms"]) + 1200,
            )
        self.set_playhead_ms(target_ms)
        self.token_selected.emit(l_id, tok["token_id"])
        self.seek_requested.emit(target_ms)
        return tok

    # --- Geometry Helpers & Painting ---

    def _band_metrics(self) -> Tuple[int, int, int]:
        video_h = self.VIDEO_H if self.track_visibility.get("video", True) else 0
        line_h = 28 if self.track_visibility.get("lines", True) else 0
        return video_h, line_h, 46

    def _geometry_bands(self) -> Tuple[int, int, int, int, int]:
        return self._nle_geometry_bands()

    def _effective_audio_tracks_for_render(self) -> List[dict]:
        if self.audio_tracks:
            return self.audio_tracks
        return [
            {
                "track_id": "A1",
                "name": tr(self.ui_lang, "track_mel" if self.view_mode == "mel" else "track_audio"),
                "role": "master",
                "file_path": "",
                "offset_ms": 0,
                "duration_ms": self.audio_duration_ms,
                "enabled": self.audio_enabled,
                "solo": False,
                "volume": 1.0,
                "invert_phase": False,
                "locked": True,
                "color": None,
                "align_confidence": None,
                "align_drift_ppm": None,
                "buckets": self.mix_waveform_buckets or self.waveform_buckets,
                "mel_image": self.mel_image,
            }
        ]

    def _audio_lane_rects(self) -> List[Tuple[int, dict, QRectF]]:
        return self._nle_audio_lane_rects()

    def _video_toggle_rect(self) -> Optional[QRectF]:
        ruler_h, _, _, _, _ = self._geometry_bands()
        video_h, _, _ = self._band_metrics()
        if not (self.track_visibility.get("video", True) and video_h > 0):
            return None
        btn_w = 20.0
        btn_h = min(18.0, max(14.0, video_h - 4.0))
        bx = float(self.HEADER_W) - btn_w - 4.0
        by = float(ruler_h) + (video_h - btn_h) * 0.5
        return QRectF(bx, by, btn_w, btn_h)

    def _audio_track_toggle_rect(self, track_id: str) -> Optional[QRectF]:
        _, wave_top, wave_h, _, _ = self._geometry_bands()
        if not (self.track_visibility.get("audio", True) and wave_h > 0):
            return None
        for _idx, trk, lane_rect in self._audio_lane_rects():
            if trk["track_id"] == track_id:
                cy = lane_rect.center().y()
                if cy < wave_top + 4 or cy > wave_top + wave_h - 4:
                    return None
                btn_w = 20.0
                btn_h = min(18.0, max(14.0, lane_rect.height() - 4.0))
                bx = float(self.HEADER_W) - btn_w - 4.0
                by = lane_rect.top() + (lane_rect.height() - btn_h) * 0.5
                return QRectF(bx, by, btn_w, btn_h)
        return None

    def _audio_track_solo_rect(self, track_id: str) -> Optional[QRectF]:
        if not self.audio_tracks:
            return None
        spk = self._audio_track_toggle_rect(track_id)
        if spk is None:
            return None
        sz = min(16.0, spk.height())
        return QRectF(spk.left() - sz - 3.0, spk.center().y() - sz * 0.5, sz, sz)

    def _audio_track_phase_rect(self, track_id: str) -> Optional[QRectF]:
        tracks = self._effective_audio_tracks_for_render()
        if len(tracks) < 2:
            return None
        for idx, trk in enumerate(tracks):
            if trk["track_id"] == track_id:
                if idx == 0 and not trk.get("invert_phase"):
                    return None
                solo_r = self._audio_track_solo_rect(track_id)
                if solo_r is None:
                    return None
                sz = solo_r.width()
                return QRectF(solo_r.left() - sz - 3.0, solo_r.top(), sz, sz)
        return None

    def _audio_toggle_rect(self) -> Optional[QRectF]:
        tracks = self._effective_audio_tracks_for_render()
        if not tracks:
            return None
        return self._audio_track_toggle_rect(tracks[0]["track_id"])

    _SUBTITLE_PALETTE = (
        "#4A7AC2",  # S1 Slate Blue
        "#6B8299",  # S2 Cool Slate
        "#5D8A82",  # S3 Muted Sage
        "#948360",  # S4 Warm Ochre
        "#846E8C",  # S5 Dusty Plum
    )

    def _is_multi_subtitle_mode(self) -> bool:
        # A single subtitle track uses the same compact capsule/header geometry.
        return bool(self.subtitle_tracks)

    def _subtitle_lane_rects(self) -> List[Tuple[int, dict, QRectF, bool]]:
        return self._nle_subtitle_lane_rects()

    def _active_subtitle_lane_rect(self) -> QRectF:
        _, _, _, track_top, track_h = self._geometry_bands()
        w = float(max(1, self.width()))
        if self._is_multi_subtitle_mode():
            for _idx, _trk, lr, is_act in self._subtitle_lane_rects():
                if is_act:
                    return lr
        return QRectF(0.0, float(track_top), w, float(track_h))

    def _subtitle_track_vis_rect(self, track_id: str) -> Optional[QRectF]:
        return None  # compatibility API; subtitle Eye toggles are removed

    def _subtitle_track_lock_rect(self, track_id: str) -> Optional[QRectF]:
        return self._nle_subtitle_button_rect(track_id, "lock")

    def _hit_test_subtitle_lane(self, y: float) -> Optional[Tuple[int, dict, QRectF, bool]]:
        _, _, _, track_top, track_h = self._geometry_bands()
        if not self._is_multi_subtitle_mode():
            return None
        if not (track_top <= y <= track_top + track_h):
            return None
        for item in self._subtitle_lane_rects():
            if item[2].top() <= y <= item[2].bottom():
                return item
        return None

    @staticmethod
    def _draw_header_btn_shell(p: QPainter, rect: QRectF, enabled: bool, hovered: bool) -> None:
        if enabled:
            bg = QColor("#2E2E34") if hovered else QColor("#232327")
            bd = QColor("#3E3E46") if hovered else QColor("#2E2E34")
        else:
            bg = QColor("#332327") if hovered else QColor("#261B1E")
            bd = QColor("#6E3E46") if hovered else QColor("#543036")
        p.setBrush(bg)
        p.setPen(QPen(bd, 1.0))
        p.drawRoundedRect(rect, 3.0, 3.0)

    def _draw_lock_toggle(self, p: QPainter, rect: QRectF, locked: bool, hovered: bool) -> None:
        bg = QColor(StudioColors.ACCENT_PRIMARY_BG) if locked else (QColor("#2E2E34") if hovered else QColor("#232327"))
        bd = QColor(StudioColors.ACCENT_PRIMARY) if locked else QColor("#2E2E34")
        p.save()
        p.setBrush(bg)
        p.setPen(QPen(bd, 1.0))
        p.drawRoundedRect(rect, 3.0, 3.0)
        cx, cy = rect.center().x(), rect.center().y()
        fg = QColor("#E5E5EA" if locked else "#8E8E93")
        p.setPen(QPen(fg, 1.25))
        p.setBrush(Qt.BrushStyle.NoBrush)
        # Padlock shackle & body
        shackle_y = cy - 4.4 if locked else cy - 5.2
        p.drawArc(QRectF(cx - 2.3, shackle_y, 4.6, 4.6), 0, 180 * 16)
        p.setBrush(fg if locked else Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(cx - 3.3, cy - 0.8, 6.6, 4.8), 1.0, 1.0)
        p.restore()

    def _draw_eye_toggle(self, p: QPainter, rect: QRectF, enabled: bool, hovered: bool) -> None:
        self._draw_header_btn_shell(p, rect, enabled, hovered)
        cx, cy = rect.center().x(), rect.center().y()
        eye = QPainterPath()
        eye.moveTo(cx - 5.8, cy)
        eye.quadTo(cx, cy - 4.4, cx + 5.8, cy)
        eye.quadTo(cx, cy + 4.4, cx - 5.8, cy)
        p.save()
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#E5E5EA" if enabled else "#5A5A60"), 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(eye)
        if enabled:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(StudioColors.ACCENT_PRIMARY))
            p.drawEllipse(QPointF(cx, cy), 1.8, 1.8)
        else:
            p.setPen(QPen(QColor("#8E8E93"), 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(cx - 4.8, cy + 3.8), QPointF(cx + 4.8, cy - 3.8))
        p.restore()

    def _draw_speaker_toggle(self, p: QPainter, rect: QRectF, enabled: bool, hovered: bool) -> None:
        # Compact NLE "M" Mute toggle (active amber/muted highlight when muted, clean monochrome when unmuted)
        muted = not enabled
        bg = QColor("#2D2518") if muted else (QColor("#2E2E34") if hovered else QColor("#232327"))
        bd = QColor("#D99B26") if muted else QColor("#2E2E34")
        p.save()
        p.setBrush(bg)
        p.setPen(QPen(bd, 1.0))
        p.drawRoundedRect(rect, 3.0, 3.0)
        p.setPen(QColor("#FCD34D" if muted else "#8E8E93"))
        f = p.font()
        f.setPointSize(7)
        f.setBold(True)
        p.setFont(f)
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "M")
        p.restore()

    def _render_static_background_pixmap(
        self,
        w: int,
        h: int,
        dpr: float,
        ruler_h: int,
        wave_top: int,
        wave_h: int,
        track_top: int,
        video_h: int,
        line_bar_h: int,
        video_top: int,
        show_video: bool,
        show_audio: bool,
        show_lines: bool,
        show_words: bool,
        track_h: int,
    ) -> QPixmap:
        pm = QPixmap(max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
        pm.setDevicePixelRatio(dpr)
        pm.fill(QColor(StudioColors.MAIN_BG))

        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Clip scrollable track & ruler content strictly to `[HEADER_W .. w]`
        p.save()
        p.setClipRect(QRectF(self.HEADER_W, 0, max(1, w - self.HEADER_W), h))

        # 1. Ruler, Loop Region & Sub-Second Time Grid
        p.fillRect(self.HEADER_W, 0, max(1, w - self.HEADER_W), ruler_h, QColor(StudioColors.PANEL_BG))

        if self.loop_start_ms is not None and self.loop_end_ms is not None:
            lx0 = max(float(self.HEADER_W), self.ms_to_x(self.loop_start_ms))
            lx1 = min(float(w), self.ms_to_x(self.loop_end_ms))
            if lx1 > lx0:
                # Shaded I/O selection range across ruler + tracks
                p.fillRect(QRectF(lx0, ruler_h, lx1 - lx0, max(1, h - ruler_h)), QColor(16, 185, 129, 18))
                p.fillRect(QRectF(lx0, 0, lx1 - lx0, ruler_h), QColor(16, 185, 129, 44))
                p.fillRect(QRectF(lx0, 0, lx1 - lx0, 2.5), QColor("#34D399"))
                p.setPen(QPen(QColor("#34D399"), 1.35))
                p.drawLine(QPointF(lx0, 0), QPointF(lx0, h))
                p.drawLine(QPointF(lx1, 0), QPointF(lx1, h))
                # Draw draggable I / O bracket flags on ruler
                for fx, tag, align_left in ((lx0, "IN", True), (lx1, "OUT", False)):
                    if self.HEADER_W - 2 <= fx <= w + 2:
                        bw = 22 if tag == "IN" else 28
                        bx = fx if align_left else fx - bw
                        p.setBrush(QColor("#059669"))
                        p.setPen(QPen(QColor("#6EE7B7"), 1.0))
                        p.drawRoundedRect(QRectF(bx, 3, bw, ruler_h - 6), 2.5, 2.5)
                        p.setFont(self._font_loop)
                        p.setPen(QColor("#FFFFFF"))
                        p.drawText(QRectF(bx, 3, bw, ruler_h - 6), Qt.AlignmentFlag.AlignCenter, tag)
                        p.setBrush(Qt.BrushStyle.NoBrush)
                if lx1 - lx0 > 84:
                    p.setFont(self._font_loop)
                    p.setPen(QColor("#A7F3D0"))
                    p.drawText(
                        QRectF(lx0 + 26, 2, lx1 - lx0 - 58, ruler_h - 4),
                        Qt.AlignmentFlag.AlignCenter,
                        "I / O",
                    )

        p.setPen(QColor("#2B2B2B"))
        p.drawLine(0, ruler_h, w, ruler_h)

        start_sec = max(0, self.scroll_ms // 1000)
        end_sec = self.x_to_ms(w) // 1000 + 2
        p.setFont(self._font_ruler)
        px_per_s = max(0.25, float(self.px_per_sec))
        min_sec_gap = 62.0 / px_per_s
        sec_step = 300
        for cand in (1, 2, 5, 10, 15, 30, 60, 120, 300):
            if cand >= min_sec_gap:
                sec_step = cand
                break
        first_sec = (start_sec // sec_step) * sec_step
        for sec in range(first_sec, end_sec, sec_step):
            x = self.ms_to_x(sec * 1000)
            if x >= self.HEADER_W:
                p.setPen(QColor("#262626"))
                p.drawLine(QPointF(x, ruler_h), QPointF(x, h))
                p.setPen(QColor("#4A4A4A"))
                p.drawLine(QPointF(x, ruler_h - 9), QPointF(x, ruler_h))
                p.setPen(QColor("#9E9E9E"))
                mins, rem_s = divmod(sec, 60)
                p.drawText(QRectF(x + 4, 2, 56, ruler_h - 4), Qt.AlignmentFlag.AlignVCenter, f"{mins:02d}:{rem_s:02d}")
            if self.px_per_sec >= 65:
                for sub_i in range(1, 5):
                    sub_ms = sec * 1000 + sub_i * 200
                    sx = self.ms_to_x(sub_ms)
                    if self.HEADER_W <= sx <= w:
                        tick_h = 6 if sub_i == 2 else 3
                        p.setPen(QColor("#3E3E3E"))
                        p.drawLine(QPointF(sx, ruler_h - tick_h), QPointF(sx, ruler_h))
            elif sec_step >= 10:
                sub_parts = 5 if sec_step in (10, 30, 60) else 2
                sub_step_ms = (sec_step * 1000) // sub_parts
                if (sub_step_ms / 1000.0) * px_per_s >= 10.0:
                    p.setPen(QColor("#3E3E3E"))
                    for sub_i in range(1, sub_parts):
                        sx = self.ms_to_x(sec * 1000 + sub_i * sub_step_ms)
                        if self.HEADER_W <= sx <= w:
                            p.drawLine(QPointF(sx, ruler_h - 4), QPointF(sx, ruler_h))

        # 1b. Video / Background Track
        if show_video:
            p.fillRect(0, video_top, w, video_h, QColor(StudioColors.MAIN_BG))
            bg_path = (self.project or {}).get("background_media_path") or ""
            clip_end_ms = max(self.audio_duration_ms, 5000 if bg_path else 0)
            if bg_path and clip_end_ms > 0:
                vx0 = max(float(self.HEADER_W + 2), self.ms_to_x(0))
                vx1 = min(float(w - 4), self.ms_to_x(clip_end_ms))
                if vx1 > vx0 + 8:
                    vrect = QRectF(vx0, video_top + 2, vx1 - vx0, video_h - 4)
                    if self.video_enabled:
                        p.setBrush(QColor("#1F2430"))
                        p.setPen(QPen(QColor("#2E2E34"), 1.0))
                        top_bar_col = QColor("#3B4352")
                        txt_col = QColor(StudioColors.TEXT_PRIMARY)
                    else:
                        p.setBrush(QColor("#1C1D21"))
                        p.setPen(QPen(QColor("#2E2E34"), 1.0))
                        top_bar_col = QColor("#5A5A60")
                        txt_col = QColor(StudioColors.TEXT_MUTED)
                    p.drawRoundedRect(vrect, 2.0, 2.0)
                    p.fillRect(QRectF(vrect.left() + 1, vrect.top(), max(2.0, vrect.width() - 2), 2.0), top_bar_col)
                    p.setPen(txt_col)
                    p.setFont(self._font_video)
                    p.drawText(vrect.adjusted(6, 1, -6, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, Path(bg_path).name)
            p.setPen(QColor(StudioColors.BORDER_SUBTLE))
            p.drawLine(0, video_top + video_h, w, video_top + video_h)

        # 2. Mel-Spectrogram & Multi-Track Waveforms (viewport-cropped so zooming stays O(viewport_px))
        if show_audio:
            p.fillRect(0, wave_top, w, wave_h, QColor(StudioColors.MAIN_BG))
            p.save()
            p.setClipRect(QRectF(self.HEADER_W, wave_top, max(1, w - self.HEADER_W), wave_h))
            lanes = self._audio_lane_rects()
            any_solo = any(bool(t.get("solo")) for _, t, _ in lanes)
            ref_track = lanes[0][1] if lanes else None
            for idx, trk, lane_rect in lanes:
                ly = lane_rect.top()
                lh = lane_rect.height()
                if ly + lh < wave_top or ly > wave_top + wave_h:
                    continue
                is_audible = bool(trk.get("enabled", True)) and (not any_solo or bool(trk.get("solo")))
                is_sel_trk = bool(self.selected_audio_track_id and trk["track_id"] == self.selected_audio_track_id)
                pal_wave, _, _ = self._TRACK_PALETTE[idx % len(self._TRACK_PALETTE)]
                pal_bg, pal_bd = "#182226", "#2E2E34"
                t_off = int(trk.get("offset_ms", 0))
                t_dur = int(trk.get("duration_ms") or self.audio_duration_ms or 0)

                if t_dur > 0:
                    ax0 = max(float(self.HEADER_W + 1), self.ms_to_x(t_off))
                    ax1 = min(float(w - 2), self.ms_to_x(t_off + t_dur))
                    if ax1 > ax0 + 6:
                        clip_bg = QColor(pal_bg) if is_audible else QColor("#1B1E22")
                        clip_bd = (
                            QColor(StudioColors.ACCENT_PRIMARY)
                            if is_sel_trk and len(lanes) > 1
                            else (QColor(pal_bd) if is_audible else QColor("#2D3138"))
                        )
                        p.fillRect(QRectF(ax0, ly + 1, ax1 - ax0, lh - 2), clip_bg)
                        p.setPen(QPen(clip_bd, 1.4 if (is_sel_trk and len(lanes) > 1) else 1.0))
                        p.drawRect(QRectF(ax0, ly + 1, ax1 - ax0, lh - 2))

                p.setPen(QPen(QColor("#2A3830") if is_audible else QColor("#282B30"), 1.0))
                p.drawLine(QPointF(self.HEADER_W, ly + lh * 0.5), QPointF(w, ly + lh * 0.5))

                # Mel spectrogram on primary track when requested
                if idx == 0 and self.mel_image is not None and self.view_mode in ("mel", "waveform_and_mel") and t_dur > 0:
                    vis_s = max(t_off, self.scroll_ms)
                    vis_e = min(t_off + t_dur, self.x_to_ms(w))
                    if vis_e > vis_s:
                        src_w = self.mel_image.width()
                        src_x0 = ((vis_s - t_off) / max(1, t_dur)) * src_w
                        src_x1 = ((vis_e - t_off) / max(1, t_dur)) * src_w
                        dst_x0 = max(float(self.HEADER_W), self.ms_to_x(vis_s))
                        dst_x1 = min(float(w), self.ms_to_x(vis_e))
                        if dst_x1 > dst_x0 and src_x1 > src_x0:
                            if not is_audible:
                                p.save()
                                p.setOpacity(0.25)
                            p.drawImage(
                                QRectF(dst_x0, ly, dst_x1 - dst_x0, lh),
                                self.mel_image,
                                QRectF(src_x0, 0.0, src_x1 - src_x0, float(self.mel_image.height())),
                            )
                            if not is_audible:
                                p.restore()

                # Waveform rendering (desaturated emerald rgba(52, 168, 83, 0.7))
                if self.view_mode in ("waveform", "waveform_and_mel"):
                    emerald_wave = QColor(52, 168, 83, 191)
                    muted_wave = QColor(90, 90, 96, 128)
                    if idx == 0 and not self.audio_tracks:
                        if self.waveform_source in ("mix", "overlay_both") and self.mix_waveform_buckets:
                            mix_col = QColor(78, 154, 181, 165) if is_audible else muted_wave
                            self._draw_waveform_buckets_shifted(p, self.mix_waveform_buckets, 0, self.audio_duration_ms, ly, lh, w, mix_col)
                        vocal_b = self.vocal_waveform_buckets or self.waveform_buckets
                        if self.waveform_source in ("vocal", "overlay_both") and vocal_b:
                            col = emerald_wave if is_audible else muted_wave
                            self._draw_waveform_buckets_shifted(p, vocal_b, 0, self.audio_duration_ms, ly, lh, w, col)
                    elif idx == 0:
                        if self.waveform_source in ("mix", "overlay_both"):
                            b_mix = trk.get("buckets") or self.mix_waveform_buckets or self.waveform_buckets
                            if b_mix:
                                col = emerald_wave if is_audible else muted_wave
                                self._draw_waveform_buckets_shifted(p, b_mix, t_off, t_dur, ly, lh, w, col)
                        if self.waveform_source in ("vocal", "overlay_both"):
                            b_voc = self.vocal_waveform_buckets or (trk.get("buckets") if self.waveform_source == "vocal" else None)
                            if b_voc:
                                col = emerald_wave if is_audible else muted_wave
                                self._draw_waveform_buckets_shifted(p, b_voc, t_off, t_dur, ly, lh, w, col)
                    else:
                        b_trk = trk.get("buckets") or []
                        if b_trk:
                            c_base = QColor(pal_wave)
                            c_base.setAlpha(178)
                            col = c_base if is_audible else muted_wave
                            self._draw_waveform_buckets_shifted(p, b_trk, t_off, t_dur, ly, lh, w, col)

                        # A3: Ghost Overlay of reference A1 waveform onto secondary tracks
                        if self.waveform_ghost_overlay and ref_track is not None:
                            ref_b = ref_track.get("buckets") or self.mix_waveform_buckets or self.waveform_buckets
                            ref_dur = int(ref_track.get("duration_ms") or self.audio_duration_ms or 0)
                            ref_off = int(ref_track.get("offset_ms", 0))
                            if ref_b and ref_dur > 0:
                                ghost_col = QColor(248, 250, 252, 85)
                                self._draw_waveform_buckets_shifted(p, ref_b, ref_off, ref_dur, ly, lh, w, ghost_col)

                # Compact clip badge (offset + confidence + polarity)
                if t_dur > 0 and (len(lanes) > 1 or t_off != 0 or trk.get("invert_phase")):
                    ax0 = max(float(self.HEADER_W + 4), self.ms_to_x(t_off) + 4)
                    ax1 = min(float(w - 4), self.ms_to_x(t_off + t_dur) - 4)
                    if ax1 - ax0 > 46:
                        badge_parts = [str(trk.get("name") or trk["track_id"])]
                        t_samp = trk.get("offset_samples_44100")
                        if t_samp is not None and int(t_samp) != 0:
                            badge_parts.append(f"{int(t_samp) / 44.1:+.1f}ms")
                        elif t_off != 0:
                            badge_parts.append(f"{t_off:+d}ms")
                        conf = trk.get("align_confidence")
                        if conf is not None:
                            badge_parts.append(f"✓{int(round(float(conf) * 100))}%")
                        drift_ppm = trk.get("align_drift_ppm")
                        if drift_ppm is not None and abs(float(drift_ppm)) > 60.0:
                            badge_parts.append("⚠Drift")
                        if trk.get("invert_phase"):
                            badge_parts.append("Ø")
                        badge_txt = " · ".join(badge_parts)
                        p.setFont(self._font_dur)
                        p.setPen(QColor("#CBD5E1") if is_audible else QColor("#6B7280"))
                        p.drawText(
                            QRectF(ax0, ly + 2, ax1 - ax0, 13),
                            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                            badge_txt,
                        )

                # Lane separator
                p.setPen(QColor("#252529"))
                p.drawLine(QPointF(self.HEADER_W, ly + lh), QPointF(w, ly + lh))
            p.restore()
            p.setPen(QColor(StudioColors.BORDER_SUBTLE))
            p.drawLine(0, wave_top + wave_h, w, wave_top + wave_h)

        # 2b. BPM Beat Grid Vertical Markers (subtle studio slate)
        if self.show_beat_grid and self.beat_times_ms:
            vis_start = max(0, self.scroll_ms)
            vis_end = self.x_to_ms(w)
            idx = bisect.bisect_left(self.beat_times_ms, vis_start)
            while idx < len(self.beat_times_ms):
                b_ms = self.beat_times_ms[idx]
                if b_ms > vis_end:
                    break
                bx = self.ms_to_x(b_ms)
                is_measure = (idx % 4) == 0
                p.setPen(
                    QPen(
                        QColor(156, 163, 175, 58 if is_measure else 26),
                        1.1 if is_measure else 0.8,
                        Qt.PenStyle.SolidLine if is_measure else Qt.PenStyle.DashLine,
                    )
                )
                p.drawLine(QPointF(bx, ruler_h), QPointF(bx, h))
                idx += 1

        # Track separation line between Line Header Lane and Word Lane
        if show_lines and not self._is_multi_subtitle_mode():
            p.setPen(QColor("#282828"))
            p.drawLine(0, track_top + line_bar_h + 1, w, track_top + line_bar_h + 1)

        p.restore()

        # 6. Fixed Non-Scrolling Track Header Column (`0 .. HEADER_W`) — Clean NLE Track Headers
        is_cjk = self.ui_lang in ("zh", "zh-TW")
        p.fillRect(0, 0, self.HEADER_W, h, QColor(StudioColors.PANEL_BG))
        p.fillRect(0, 0, self.HEADER_W, ruler_h, QColor(StudioColors.PANEL_BG))
        p.setPen(QColor(StudioColors.BORDER_SUBTLE))
        p.drawLine(self.HEADER_W, 0, self.HEADER_W, h)
        p.drawLine(0, ruler_h, self.HEADER_W, ruler_h)
        if show_video:
            p.drawLine(0, video_top + video_h, self.HEADER_W, video_top + video_h)
        if show_audio:
            p.drawLine(0, wave_top + wave_h, self.HEADER_W, wave_top + wave_h)
        if show_lines and not self._is_multi_subtitle_mode():
            p.drawLine(0, track_top + line_bar_h, self.HEADER_W, track_top + line_bar_h)

        p.setFont(self._font_hdr_title_zh if is_cjk else self._font_hdr_title_en)
        p.setPen(QColor(StudioColors.TEXT_MUTED))
        p.drawText(
            QRectF(4, 0, self.HEADER_W - 8, ruler_h),
            Qt.AlignmentFlag.AlignCenter,
            tr(self.ui_lang, "track_header"),
        )

        header_rows = []
        if show_video:
            v_col = QColor(StudioColors.ACCENT_PRIMARY) if self.video_enabled else QColor("#3A3F4B")
            header_rows.append(
                ("V1", tr(self.ui_lang, "track_video"), QRectF(4, video_top, self.HEADER_W - 6, video_h), v_col, "video", self.video_enabled, None)
            )
        if show_audio:
            lanes = self._audio_lane_rects()
            any_solo = any(bool(t.get("solo")) for _, t, _ in lanes)
            for idx, trk, lane_rect in lanes:
                cy = lane_rect.center().y()
                if cy < wave_top + 4 or cy > wave_top + wave_h - 4:
                    continue
                tag = f"A{idx + 1}"
                pal_wave, _, _ = self._TRACK_PALETTE[idx % len(self._TRACK_PALETTE)]
                is_audible = bool(trk.get("enabled", True)) and (not any_solo or bool(trk.get("solo")))
                a_col = QColor(pal_wave) if is_audible else QColor("#3A3F4B")
                if len(lanes) == 1 and not self.audio_tracks:
                    lbl = tr(self.ui_lang, "track_mel" if self.view_mode == "mel" else "track_audio")
                else:
                    lbl = str(trk.get("name") or tag)
                header_rows.append(
                    (tag, lbl, QRectF(4, lane_rect.top(), self.HEADER_W - 6, lane_rect.height()), a_col, f"audio:{trk['track_id']}", bool(trk.get("enabled", True)), trk)
                )
        if not self._is_multi_subtitle_mode():
            if show_lines:
                header_rows.append(
                    ("L1", tr(self.ui_lang, "track_lines"), QRectF(4, track_top, self.HEADER_W - 6, line_bar_h), QColor(StudioColors.ACCENT_AI), "lines", True, None)
                )
            if show_words:
                words_top = track_top + (line_bar_h + 4 if show_lines else 2)
                words_h = max(28, track_h - (line_bar_h + 6 if show_lines else 4))
                header_rows.append(
                    ("T1", tr(self.ui_lang, "track_words"), QRectF(4, words_top, self.HEADER_W - 6, min(32, words_h)), QColor("#38BDF8"), "words", True, None)
                )
        for tag_txt, label_txt, row_rect, accent_col, trk_id, trk_enabled, trk_obj in header_rows:
            is_audio_row = trk_id.startswith("audio:")
            is_sub_row = trk_id.startswith("sub:")
            if is_audio_row and trk_obj is not None and self.selected_audio_track_id == trk_obj["track_id"] and len(self.audio_tracks) > 1:
                p.fillRect(QRectF(0, row_rect.top(), self.HEADER_W, row_rect.height()), QColor(StudioColors.ELEVATED_BG))
            if is_audio_row:
                p.setPen(QColor(StudioColors.BORDER_SUBTLE))
                p.drawLine(QPointF(0, row_rect.bottom()), QPointF(self.HEADER_W, row_rect.bottom()))
            if is_sub_row and trk_obj is not None:
                lr = trk_obj["_lane_rect"]
                if trk_obj["_is_active"]:
                    p.fillRect(QRectF(0, lr.top(), self.HEADER_W, lr.height()), QColor(StudioColors.ELEVATED_BG))
                    p.fillRect(QRectF(0, lr.top(), 2.0, lr.height()), QColor(StudioColors.ACCENT_PRIMARY))
                p.setPen(QColor(StudioColors.BORDER_SUBTLE))
                p.drawLine(QPointF(0, lr.bottom()), QPointF(self.HEADER_W, lr.bottom()))

            # Clean muted monospace track index text (no bright colored square pills)
            tag_rect = QRectF(6.0, row_rect.top(), 22.0, row_rect.height())
            p.setFont(self._font_hdr_en)
            p.setPen(QColor(StudioColors.TEXT_SECONDARY if trk_enabled else StudioColors.TEXT_MUTED))
            p.drawText(tag_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, tag_txt)

            right_reserve = 32.0
            if trk_id == "video":
                right_reserve = 56.0
            elif is_audio_row and trk_obj is not None:
                tid = trk_obj["track_id"]
                if self._audio_track_phase_rect(tid) is not None:
                    right_reserve = 92.0
                elif self._audio_track_solo_rect(tid) is not None:
                    right_reserve = 74.0
                else:
                    right_reserve = 56.0
            elif is_sub_row:
                right_reserve = 74.0

            lbl_rect = QRectF(29.0, row_rect.top(), max(16.0, self.HEADER_W - right_reserve), row_rect.height())
            hdr_font = self._font_hdr_zh if is_cjk else self._font_hdr_en
            p.setFont(hdr_font)
            elided_lbl = p.fontMetrics().elidedText(label_txt, Qt.TextElideMode.ElideRight, int(lbl_rect.width()))
            p.setPen(QColor(StudioColors.TEXT_SECONDARY if trk_enabled else StudioColors.TEXT_MUTED))
            p.drawText(lbl_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided_lbl)

            if trk_id == "video":
                v_btn = self._video_toggle_rect()
                if v_btn is not None:
                    self._draw_eye_toggle(p, v_btn, self.video_enabled, self._hovered_header_btn == "video")
            elif is_audio_row and trk_obj is not None:
                tid = trk_obj["track_id"]
                a_btn = self._audio_track_toggle_rect(tid)
                if a_btn is not None:
                    self._draw_mini_badge_toggle(p, a_btn, "M", not bool(trk_obj.get("enabled", True)), self._hovered_header_btn == f"audio:{tid}", active_bg=QColor(StudioColors.ACCENT_PRIMARY))
                s_btn = self._audio_track_solo_rect(tid)
                if s_btn is not None:
                    self._draw_mini_badge_toggle(p, s_btn, "S", bool(trk_obj.get("solo", False)), self._hovered_header_btn == f"solo:{tid}", active_bg=QColor("#D97706"))
                p_btn = self._audio_track_phase_rect(tid)
                if p_btn is not None:
                    self._draw_mini_badge_toggle(p, p_btn, "Ø", bool(trk_obj.get("invert_phase", False)), self._hovered_header_btn == f"phase:{tid}", active_bg=QColor("#7C3AED"))
            elif is_sub_row and trk_obj is not None:
                sub_trk = trk_obj["_track"]
                tid = str(sub_trk.get("track_id") or "")
                v_btn = self._subtitle_track_vis_rect(tid)
                if v_btn is not None:
                    self._draw_eye_toggle(p, v_btn, bool(sub_trk.get("visible", True)), self._hovered_header_btn == f"sub_vis:{tid}")
                l_btn = self._subtitle_track_lock_rect(tid)
                if l_btn is not None:
                    self._draw_lock_toggle(p, l_btn, bool(sub_trk.get("locked", False)), self._hovered_header_btn == f"sub_lock:{tid}")
        self._nle_paint_headers(p)
        p.end()
        return pm

    def paintEvent(self, event) -> None:  # noqa: N802
        self._nle_sync_scrollbar()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = max(1, self.width()), max(1, self.height())
        dpr = max(1.0, float(self.devicePixelRatioF()))

        ruler_h, wave_top, wave_h, track_top, track_h = self._geometry_bands()
        video_h, line_bar_h, _ = self._band_metrics()
        video_top = ruler_h
        show_video = self.track_visibility.get("video", True) and video_h > 0
        show_audio = self.track_visibility.get("audio", True) and wave_h > 0
        show_lines = self.track_visibility.get("lines", True) and line_bar_h > 0
        show_words = self.track_visibility.get("words", True)
        bg_path = (self.project or {}).get("background_media_path") or ""

        audio_tracks_sig = tuple(
            (
                t["track_id"],
                t["name"],
                t["offset_ms"],
                t["duration_ms"],
                t["enabled"],
                t["solo"],
                t["invert_phase"],
                t["locked"],
                len(t.get("buckets") or []),
                round(float(t.get("align_confidence") or 0.0), 3),
            )
            for t in self.audio_tracks
        )

        subtitle_tracks_sig = tuple(
            (
                str(t.get("track_id") or ""),
                str(t.get("name") or ""),
                bool(t.get("visible", True)),
                bool(t.get("locked", False)),
                str(t.get("color") or ""),
                len(t.get("lines") or []),
            )
            for t in self.subtitle_tracks
        )

        bg_key = (
            w,
            h,
            round(dpr, 3),
            self._bg_rev,
            self.scroll_ms,
            round(float(self.px_per_sec), 3),
            self.audio_duration_ms,
            self.view_mode,
            self.waveform_source,
            self.waveform_ghost_overlay,
            self.selected_audio_track_id,
            self._audio_scroll_y,
            audio_tracks_sig,
            self.active_subtitle_track_id,
            self._subtitle_scroll_y,
            subtitle_tracks_sig,
            self.activeSoloSubtitleTrackId,
            tuple(sorted(self.expanded_subtitle_track_ids)),
            StudioColors.ACCENT_PRIMARY,
            self.ui_lang,
            self.loop_start_ms,
            self.loop_end_ms,
            self.show_beat_grid,
            len(self.beat_times_ms),
            len(self.vocal_waveform_buckets),
            len(self.mix_waveform_buckets),
            len(self.waveform_buckets),
            id(self.mel_image),
            self.track_height_scale,
            tuple(sorted(self.track_visibility.items())),
            self.video_enabled,
            self.audio_enabled,
            self._hovered_header_btn,
            bg_path,
        )
        if self._bg_layer_pixmap is None or self._bg_layer_key != bg_key:
            self._bg_layer_pixmap = self._render_static_background_pixmap(
                w,
                h,
                dpr,
                ruler_h,
                wave_top,
                wave_h,
                track_top,
                video_h,
                line_bar_h,
                video_top,
                show_video,
                show_audio,
                show_lines,
                show_words,
                track_h,
            )
            self._bg_layer_key = bg_key

        p.drawPixmap(0, 0, self._bg_layer_pixmap)

        # Clip dynamic tracks, markers & playhead strictly to `[HEADER_W .. w]`
        p.save()
        p.setClipRect(QRectF(self.HEADER_W, 0, max(1, w - self.HEADER_W), h))

        # Compact/expanded capsules share the original ms_to_x transform and edit signals.
        if self._is_multi_subtitle_mode():
            self._nle_paint_subtitles(p, _token_fill_progress)
        # Compatibility renderer for callers supplying no subtitle-track model.
        active_line_banner = None
        is_overview_zoom = self.px_per_sec < 65.0
        active_lane = self._active_subtitle_lane_rect()
        act_top = active_lane.top()
        act_h = active_lane.height()

        p.save()
        p.setClipRect(QRectF(self.HEADER_W, track_top, max(1, w - self.HEADER_W), max(1, track_h)))

        if self.project and not self._is_multi_subtitle_mode():
            for l_idx, line in enumerate(self.project.get("lines", [])):
                lx0 = self.ms_to_x(int(line["start_ms"]))
                lx1 = self.ms_to_x(int(line["end_ms"]))
                is_active_line = int(line["start_ms"]) <= self.playhead_ms <= int(line["end_ms"])
                if is_active_line:
                    active_line_banner = self._format_active_banner(line)
                if lx1 < -20 or lx0 > w + 20:
                    continue

                role_col = ROLE_COLORS.get(line.get("role", "default"), ROLE_COLORS["default"])
                is_sel_line = (
                    line["line_id"] == self.selected_line_id
                    or line["line_id"] in self.selected_line_ids
                )
                if show_lines:
                    line_rect = QRectF(lx0, act_top, max(12.0, lx1 - lx0), line_bar_h)
                    fill_col = QColor("#2B4C7E")
                    fill_col.setAlpha(210 if is_sel_line else (190 if is_active_line else 145))
                    p.setBrush(fill_col)
                    border_col = QColor(StudioColors.ACCENT_PRIMARY) if is_sel_line else QColor("#36598A")
                    p.setPen(QPen(border_col, 1.4 if is_sel_line else 1.0))
                    p.drawRoundedRect(line_rect, 2.5, 2.5)
                    p.setBrush(Qt.BrushStyle.NoBrush)

                    p.fillRect(QRectF(line_rect.left() + 1, line_rect.top(), max(2.0, line_rect.width() - 2), 2.0), QColor("#4A7AC2"))
                    if line.get("role", "default") != "default":
                        p.fillRect(QRectF(line_rect.left() + 2, line_rect.top() + 3, 2.5, line_bar_h - 6), role_col)
                    if line_rect.width() > 48:
                        p.setPen(QColor("#E5E5EA") if (is_active_line or is_sel_line) else QColor("#C6CBD4"))
                        p.setFont(self._font_line_bold if is_active_line else self._font_line)
                        p.drawText(
                            line_rect.adjusted(8, 0, -8, 0),
                            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                            f"#{l_idx + 1} {''.join(t['text'] for t in line.get('tokens', []))}",
                        )

                if not show_words:
                    continue
                tok_top = act_top + (line_bar_h + 3 if show_lines else 2)
                tok_h = max(28.0, act_h - (line_bar_h + 5 if show_lines else 4))
                for t_idx, tok in enumerate(line.get("tokens", [])):
                    t_start = int(tok["start_ms"])
                    t_end = int(tok["end_ms"])
                    if (
                        self.live_tap_preview
                        and self.live_tap_preview[0] == l_idx
                        and self.live_tap_preview[1] == t_idx
                    ):
                        t_end = max(t_start + 40, int(self.live_tap_preview[2]))

                    tx0 = self.ms_to_x(t_start)
                    tx1 = self.ms_to_x(t_end)
                    if tx1 < -10 or tx0 > w + 10:
                        continue
                    rect = QRectF(tx0, tok_top, max(4.0, tx1 - tx0), tok_h)
                    is_primary_sel = (
                        line["line_id"] == self.selected_line_id
                        and tok["token_id"] == self.selected_token_id
                    )
                    is_multi_sel = tok["token_id"] in self.selected_token_ids
                    is_sel = is_primary_sel or is_multi_sel
                    status = tok.get("status", "verified")
                    conf_col = CONFIDENCE_COLORS.get(status, CONFIDENCE_COLORS["verified"])

                    # Desaturated slate-blue subtitle clip (#2B4C7E) with 2px top highlight (#4A7AC2)
                    if is_primary_sel:
                        p.setBrush(QColor("#2F558D"))
                    elif is_multi_sel:
                        p.setBrush(QColor("#2D5084"))
                    elif is_active_line and int(tok["start_ms"]) <= self.playhead_ms <= int(tok["end_ms"]):
                        p.setBrush(QColor("#2D5084"))
                    else:
                        p.setBrush(QColor("#2B4C7E"))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.drawRoundedRect(rect, 3.0, 3.0)

                    # Crisp 2px top highlight bar
                    p.fillRect(QRectF(rect.x() + 1.0, rect.y(), max(2.0, rect.width() - 2.0), 2.0), QColor("#4A7AC2"))

                    # Subtle karaoke wipe fill inside active/sung token
                    prog = _token_fill_progress(tok, self.playhead_ms)
                    if prog > 0.0:
                        p.setBrush(QColor(45, 140, 255, 86))
                        p.drawRoundedRect(
                            QRectF(rect.x(), rect.y() + 2.0, rect.width() * prog, max(4.0, rect.height() - 6.0)),
                            2.0,
                            2.0,
                        )

                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(QColor(StudioColors.ACCENT_PRIMARY) if is_sel else QColor("#2E2E34"), 1.6 if is_sel else 1.0))
                    p.drawRoundedRect(rect, 3.0, 3.0)

                    # Melisma sub-curve anchors (shown when zoomed in enough)
                    if not is_overview_zoom:
                        sub_curves = tok.get("sub_curves") or []
                        if len(sub_curves) > 1 and (not self._is_multi_subtitle_mode() or self.active_subtitle_track_id in self.expanded_subtitle_track_ids):
                            p.setPen(QPen(QColor(StudioColors.WARNING), 1.3, Qt.PenStyle.DashLine))
                            for seg in sub_curves[1:]:
                                ax = self.ms_to_x(t_start + int(seg["offset_ms"]))
                                p.drawLine(QPointF(ax, rect.top() + 2), QPointF(ax, rect.bottom() - 6))
                                diamond = QPolygonF(
                                    [
                                        QPointF(ax, rect.top() + 2),
                                        QPointF(ax + 4, rect.top() + 6),
                                        QPointF(ax, rect.top() + 10),
                                        QPointF(ax - 4, rect.top() + 6),
                                    ]
                                )
                                p.setBrush(QColor(StudioColors.WARNING))
                                p.drawPolygon(diamond)
                                p.setBrush(Qt.BrushStyle.NoBrush)

                    # Confidence stripe & ruler marker for review tokens
                    p.fillRect(QRectF(rect.x() + 2, rect.bottom() - 3.5, max(2.0, rect.width() - 4), 2.5), conf_col)
                    if status in ("low_confidence", "needs_review"):
                        p.fillRect(QRectF(tx0, 0, 3, 7), conf_col)

                    if not is_overview_zoom and rect.width() >= 14:
                        if tok.get("ruby") and rect.height() >= 48:
                            p.setPen(QColor(StudioColors.ACCENT_CYAN) if is_sel else QColor("#9E9E9E"))
                            p.setFont(self._font_ruby)
                            p.drawText(QRectF(rect.x(), rect.y() + 2, rect.width(), 14), Qt.AlignmentFlag.AlignCenter, str(tok["ruby"]))
                        p.setPen(QColor("#F0F0F0"))
                        p.setFont(self._font_tok_sel if is_sel else self._font_tok)
                        p.drawText(QRectF(rect.x(), rect.y() + 12, rect.width(), rect.height() - 18), Qt.AlignmentFlag.AlignCenter, tok["text"])
                        if rect.width() >= 54:
                            p.setPen(QColor("#787878"))
                            p.setFont(self._font_dur)
                            p.drawText(
                                QRectF(rect.x() + 3, rect.bottom() - 15, rect.width() - 6, 11),
                                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                                f"{t_end - t_start}ms",
                            )

        # Cross-track vertical alignment guide line during token/line dragging
        if self._is_multi_subtitle_mode() and self._active_drag_guide_ms is not None:
            gx = self.ms_to_x(self._active_drag_guide_ms)
            if self.HEADER_W <= gx <= w:
                p.setPen(QPen(QColor("#38BDF8"), 1.2, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(gx, track_top), QPointF(gx, track_top + track_h))

        p.restore()  # end subtitle band clip


        # 4b. User Timeline Markers (AI accent diamonds on ruler + dashed guide lines)
        for m_ms in self.markers_ms:
            mx = self.ms_to_x(m_ms)
            if self.HEADER_W <= mx <= w:
                p.setPen(QPen(QColor(StudioColors.ACCENT_AI), 1.1, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(mx, ruler_h), QPointF(mx, h))
                flag = QPolygonF(
                    [
                        QPointF(mx, 2),
                        QPointF(mx + 5, 8),
                        QPointF(mx, 14),
                        QPointF(mx - 5, 8),
                    ]
                )
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(StudioColors.ACCENT_AI))
                p.drawPolygon(flag)

        # 5. Clean 1px Playhead Line + Minimal Top Cap Handle
        px = self.ms_to_x(self.playhead_ms)
        if px >= self.HEADER_W - 6:
            playhead_col = QColor(StudioColors.ACCENT_PRIMARY)
            p.setPen(QPen(playhead_col, 1.0))
            p.drawLine(QPointF(px, 0), QPointF(px, h))
            cap = QPolygonF(
                [
                    QPointF(px - 4.0, 0),
                    QPointF(px + 4.0, 0),
                    QPointF(px + 4.0, 5.0),
                    QPointF(px, 9.0),
                    QPointF(px - 4.0, 5.0),
                ]
            )
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(playhead_col)
            p.drawPolygon(cap)

        # 5b. Rubber-band marquee box & multi-selection indicator
        if self._drag_mode == "marquee" and self._marquee_rect is not None:
            p.setBrush(QColor(45, 140, 235, 42))
            p.setPen(QPen(QColor(StudioColors.ACCENT_PRIMARY), 1.3, Qt.PenStyle.DashLine))
            p.drawRect(self._marquee_rect)
            p.setBrush(Qt.BrushStyle.NoBrush)

        if len(self.selected_token_ids) > 1:
            sel_txt = f"✓ {len(self.selected_token_ids)} / {max(1, len(self.selected_line_ids))}L"
            p.setFont(self._font_loop)
            fm_s = p.fontMetrics()
            sw = fm_s.horizontalAdvance(sel_txt) + 14
            s_rect = QRectF(self.HEADER_W + 8, ruler_h + 4, sw, 18)
            p.setBrush(QColor(22, 36, 56, 225))
            p.setPen(QPen(QColor(StudioColors.ACCENT_PRIMARY), 1.0))
            p.drawRoundedRect(s_rect, 3.0, 3.0)
            p.setPen(QColor("#E0F2FE"))
            p.drawText(s_rect, Qt.AlignmentFlag.AlignCenter, sel_txt)
            p.setBrush(Qt.BrushStyle.NoBrush)

        p.restore()

        if self._locked:
            p.fillRect(self.rect(), QColor(10, 10, 14, 110))
            badge_txt = tr(self.ui_lang, "timeline_export_locked")
            p.setFont(self._font_banner)
            fm_b = p.fontMetrics()
            bw = fm_b.horizontalAdvance(badge_txt) + 28
            bh = fm_b.height() + 12
            bx = (self.width() - bw) * 0.5
            by = (self.height() - bh) * 0.5
            brect = QRectF(bx, by, bw, bh)
            p.setPen(QPen(QColor("#F59E0B"), 1.2))
            p.setBrush(QColor(22, 22, 28, 230))
            p.drawRoundedRect(brect, 6.0, 6.0)
            p.setPen(QColor("#FDE68A"))
            p.drawText(brect, Qt.AlignmentFlag.AlignCenter, badge_txt)
        p.end()

    def _format_active_banner(self, line: dict) -> str:
        parts = []
        for tok in line.get("tokens", []):
            if int(tok["start_ms"]) <= self.playhead_ms <= int(tok["end_ms"]):
                parts.append(f"[{tok['text'].strip()}]")
            else:
                parts.append(tok["text"])
        return "♪ " + "".join(parts)

    @staticmethod
    def _draw_mini_badge_toggle(
        p: QPainter,
        rect: QRectF,
        text: str,
        active: bool,
        hovered: bool,
        *,
        active_bg: QColor,
    ) -> None:
        bg = active_bg if active else (QColor("#2D323D") if hovered else QColor("#22242A"))
        bd = active_bg.lighter(120) if active else (QColor("#475569") if hovered else QColor("#33363F"))
        p.save()
        p.setBrush(bg)
        p.setPen(QPen(bd, 1.0))
        p.drawRoundedRect(rect, 3.0, 3.0)
        p.setPen(QColor("#FFFFFF" if active else "#94A3B8"))
        f = p.font()
        f.setPointSize(7)
        f.setBold(True)
        p.setFont(f)
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        p.restore()

    def _draw_waveform_buckets(
        self,
        p: QPainter,
        buckets: List[Tuple[float, float, float]],
        wave_top: int,
        wave_h: int,
        w: int,
        color: QColor,
    ) -> None:
        self._draw_waveform_buckets_shifted(
            p, buckets, 0, self.audio_duration_ms, float(wave_top), float(wave_h), w, color
        )

    def _draw_waveform_buckets_shifted(
        self,
        p: QPainter,
        buckets: List[Tuple[float, float, float]],
        offset_ms: int,
        clip_duration_ms: int,
        wave_top: float,
        wave_h: float,
        w: int,
        color: QColor,
    ) -> None:
        if not buckets or clip_duration_ms <= 0:
            return
        mid_y = wave_top + wave_h * 0.5
        half_h = wave_h * 0.42
        p.setPen(QPen(color, 1.15))
        n_b = len(buckets)
        vis_s = max(offset_ms, self.scroll_ms)
        vis_e = min(offset_ms + clip_duration_ms, self.x_to_ms(w) + 50)
        if vis_e <= vis_s:
            return
        i0 = max(0, int(((vis_s - offset_ms) / clip_duration_ms) * n_b) - 1)
        i1 = min(n_b, int(((vis_e - offset_ms) / clip_duration_ms) * n_b) + 2)
        span_b = max(1, i1 - i0)
        max_lines = max(240, max(1, w - self.HEADER_W) * 2)
        stride = max(1, span_b // max_lines)
        lines: List[QLineF] = []
        for idx in range(i0, i1, stride):
            mn, mx, _rms = buckets[idx]
            t_ms = offset_ms + (idx / n_b) * clip_duration_ms
            bx = self.HEADER_W + ((t_ms - self.scroll_ms) / 1000.0) * self.px_per_sec
            lines.append(QLineF(bx, mid_y - mx * half_h, bx, mid_y - mn * half_h))
        if lines:
            p.drawLines(lines)

    # --- Mouse Hit Testing & Dragging ---

    def _hit_test_line_header(self, x: float, y: float) -> Optional[Tuple[dict, str]]:
        if self._is_multi_subtitle_mode():
            return self._nle_hit_line_header(x, y)
        if not self.track_visibility.get("lines", True):
            return None
        active_lane = self._active_subtitle_lane_rect()
        act_top = active_lane.top()
        _, line_bar_h, _ = self._band_metrics()
        if not self.project or not (act_top - 2 <= y <= act_top + line_bar_h + 2):
            return None
        for line in self.project.get("lines", []):
            lx0 = self.ms_to_x(int(line["start_ms"]))
            lx1 = self.ms_to_x(int(line["end_ms"]))
            if lx0 - 7 <= x <= lx1 + 7:
                if abs(x - lx0) <= 7:
                    return (line, "scale_left")
                if abs(x - lx1) <= 7:
                    return (line, "scale_right")
                return (line, "shift")
        return None

    def _hit_test_token(self, x: float, y: float) -> Optional[Tuple[dict, int, dict]]:
        if self._is_multi_subtitle_mode():
            return self._nle_hit_token(x, y)
        if not self.track_visibility.get("words", True):
            return None
        active_lane = self._active_subtitle_lane_rect()
        act_top = active_lane.top()
        act_bottom = active_lane.bottom()
        _, line_bar_h, _ = self._band_metrics()
        min_y = act_top + (line_bar_h if self.track_visibility.get("lines", True) else 0)
        if not self.project or y < min_y or y > act_bottom:
            return None
        for line in self.project.get("lines", []):
            tokens = line.get("tokens", [])
            for idx, tok in enumerate(tokens):
                tx0 = self.ms_to_x(int(tok["start_ms"]))
                tx1 = self.ms_to_x(int(tok["end_ms"]))
                if tx0 - 6 <= x <= tx1 + 6:
                    return (line, idx, tok)
        return None

    def _hit_test_audio_lane(self, y: float) -> Optional[Tuple[int, dict, QRectF]]:
        _, wave_top, wave_h, _, _ = self._geometry_bands()
        if not (self.track_visibility.get("audio", True) and wave_h > 0):
            return None
        if not (wave_top <= y <= wave_top + wave_h):
            return None
        for idx, trk, lane_rect in self._audio_lane_rects():
            if lane_rect.top() <= y <= lane_rect.bottom():
                return (idx, trk, lane_rect)
        return None

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._locked:
            event.accept()
            return
        x = event.position().x()
        y = event.position().y()
        self._drag_mutated = False
        ruler_h, wave_top, wave_h, _, _ = self._geometry_bands()
        mods = event.modifiers()

        # Right-click on audio track header or lane -> context menu
        if event.button() == Qt.MouseButton.RightButton and self.audio_tracks:
            lane_hit = self._hit_test_audio_lane(y)
            if lane_hit is not None:
                _idx, trk, _lr = lane_hit
                self.selected_audio_track_id = trk["track_id"]
                self.audio_track_selected.emit(trk["track_id"])
                self.update()
                self.audio_track_context_requested.emit(
                    trk["track_id"], event.globalPosition().toPoint()
                )
                event.accept()
                return

        # Right-click on subtitle track header (multi-track) or active line header -> context menu
        if event.button() == Qt.MouseButton.RightButton:
            if x < self.HEADER_W and self._is_multi_subtitle_mode():
                sub_hit = self._hit_test_subtitle_lane(y)
                if sub_hit is not None:
                    _idx, trk, _lr, _is_act = sub_hit
                    self.subtitle_track_context_requested.emit(
                        str(trk["track_id"]), event.globalPosition().toPoint()
                    )
                    event.accept()
                    return
            if x >= self.HEADER_W and self.project:
                lh_hit = self._hit_test_line_header(x, y)
                if lh_hit is not None:
                    ln, _ = lh_hit
                    self.selected_line_id = ln["line_id"]
                    self.subtitle_line_context_requested.emit(
                        str(ln["line_id"]), event.globalPosition().toPoint()
                    )
                    event.accept()
                    return

        # Middle mouse drag (or Alt+Left on empty canvas) pans timeline horizontally
        if event.button() == Qt.MouseButton.MiddleButton and x >= self.HEADER_W:
            self._drag_mode = "pan"
            self._pan_anchor_x = x
            self._pan_orig_scroll_ms = self.scroll_ms
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if x < self.HEADER_W:
            if event.button() == Qt.MouseButton.LeftButton:
                pt = QPointF(x, y)
                v_rect = self._video_toggle_rect()
                if v_rect is not None and v_rect.adjusted(-2.0, -2.0, 2.0, 2.0).contains(pt):
                    self.set_video_enabled(not self.video_enabled, emit=True)
                    event.accept()
                    return
                for _idx, trk, _lr in self._audio_lane_rects():
                    tid = trk["track_id"]
                    s_rect = self._audio_track_solo_rect(tid)
                    if s_rect is not None and s_rect.adjusted(-1.5, -1.5, 1.5, 1.5).contains(pt):
                        self.set_audio_track_solo(tid, not bool(trk.get("solo", False)), emit=True)
                        event.accept()
                        return
                    p_rect = self._audio_track_phase_rect(tid)
                    if p_rect is not None and p_rect.adjusted(-1.5, -1.5, 1.5, 1.5).contains(pt):
                        self.set_audio_track_phase(tid, not bool(trk.get("invert_phase", False)), emit=True)
                        event.accept()
                        return
                    a_rect = self._audio_track_toggle_rect(tid)
                    if a_rect is not None and a_rect.adjusted(-2.0, -2.0, 2.0, 2.0).contains(pt):
                        self.set_audio_track_enabled(tid, not bool(trk.get("enabled", True)), emit=True)
                        event.accept()
                        return
                lane_hit = self._hit_test_audio_lane(y)
                if lane_hit is not None and self.audio_tracks:
                    _idx, trk, _lr = lane_hit
                    self.selected_audio_track_id = trk["track_id"]
                    self.audio_track_selected.emit(trk["track_id"])
                    self.update()
                    event.accept()
                    return
                if self._nle_header_click(pt):
                    event.accept()
                    return
                sub_hit = self._hit_test_subtitle_lane(y)
                if sub_hit is not None:
                    tid = str(sub_hit[1]["track_id"])
                    self.active_subtitle_track_id = tid
                    self._bg_rev += 1
                    self.update()
                    self.subtitle_track_selected.emit(tid)
                    event.accept()
                    return
            if y > ruler_h + 4:
                return
        # Left-clicking an inactive compact subtitle lane on the canvas switches active track
        if (
            event.button() == Qt.MouseButton.LeftButton
            and x >= self.HEADER_W
            and self._is_multi_subtitle_mode()
        ):
            sub_hit = self._hit_test_subtitle_lane(y)
            if sub_hit is not None and not sub_hit[3]:
                tid = str(sub_hit[1]["track_id"])
                self.active_subtitle_track_id = tid
                self._bg_rev += 1
                self.update()
                self.subtitle_track_selected.emit(tid)
                event.accept()
                return
        if y <= ruler_h + 4 or not self.project:
            if (
                self.loop_start_ms is not None
                and self.loop_end_ms is not None
                and event.button() == Qt.MouseButton.LeftButton
                and x >= self.HEADER_W
            ):
                in_x = self.ms_to_x(self.loop_start_ms)
                out_x = self.ms_to_x(self.loop_end_ms)
                if abs(x - in_x) <= 9 or (in_x <= x <= in_x + 22):
                    self._drag_mode = "in_point"
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                    return
                if abs(x - out_x) <= 9 or (out_x - 28 <= x <= out_x):
                    self._drag_mode = "out_point"
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                    return
            seek_ms = self.x_to_ms(max(float(self.HEADER_W), x))
            if self.markers_ms:
                nearest_m = min(self.markers_ms, key=lambda m: abs(self.ms_to_x(m) - x))
                if abs(self.ms_to_x(nearest_m) - x) <= 7:
                    seek_ms = nearest_m
            self._drag_mode = "scrub"
            self.set_playhead_ms(seek_ms)
            self.seek_requested.emit(seek_ms)
            return

        # Audio lane interaction (select track, drag unlocked clip offset, or scrub)
        lane_hit = self._hit_test_audio_lane(y)
        if lane_hit is not None and x >= self.HEADER_W:
            idx, trk, _lr = lane_hit
            if self.audio_tracks:
                self.selected_audio_track_id = trk["track_id"]
                self.audio_track_selected.emit(trk["track_id"])
            if not trk.get("locked", idx == 0) and event.button() == Qt.MouseButton.LeftButton and not (mods & Qt.KeyboardModifier.AltModifier):
                t_off = int(trk.get("offset_ms", 0))
                t_dur = int(trk.get("duration_ms") or self.audio_duration_ms or 0)
                ax0 = self.ms_to_x(t_off)
                ax1 = self.ms_to_x(t_off + t_dur)
                if ax0 - 4 <= x <= ax1 + 4:
                    self._drag_mode = "audio_clip_shift"
                    self._drag_audio_track_id = trk["track_id"]
                    self._drag_audio_orig_offset = t_off
                    self._drag_anchor_ms = self.x_to_ms(x)
                    self._pan_anchor_x = x
                    self.setCursor(Qt.CursorShape.OpenHandCursor)
                    self.update()
                    return
            if mods & Qt.KeyboardModifier.AltModifier:
                self._drag_mode = "pan"
                self._pan_anchor_x = x
                self._pan_orig_scroll_ms = self.scroll_ms
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                return
            seek_ms = self.x_to_ms(x)
            self._drag_mode = "scrub"
            self.set_playhead_ms(seek_ms)
            self.seek_requested.emit(seek_ms)
            return

        if event.button() == Qt.MouseButton.LeftButton and self._nle_razor_click(QPointF(x, y)):
            event.accept()
            return
        # Check line header bar drag (shift or scale whole line, or multi-select with Ctrl/Shift)
        line_hit = self._hit_test_line_header(x, y)
        if line_hit is not None:
            line, mode = line_hit
            lid = line["line_id"]
            ctrl_or_meta = bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
            shift_mod = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            lines_list = self.project.get("lines", []) if self.project else []
            if ctrl_or_meta:
                line_tids = {t["token_id"] for t in line.get("tokens", []) if t.get("token_id")}
                if lid in self.selected_line_ids and len(self.selected_line_ids) > 1:
                    self.selected_line_ids.discard(lid)
                    self.selected_token_ids -= line_tids
                else:
                    self.selected_line_ids.add(lid)
                    self.selected_token_ids |= line_tids
            elif shift_mod and self.selected_line_id:
                idx_cur = next((i for i, l in enumerate(lines_list) if l.get("line_id") == lid), 0)
                idx_anc = next((i for i, l in enumerate(lines_list) if l.get("line_id") == self.selected_line_id), idx_cur)
                lo_l, hi_l = min(idx_cur, idx_anc), max(idx_cur, idx_anc)
                self.selected_line_ids = {lines_list[i]["line_id"] for i in range(lo_l, hi_l + 1)}
                self.selected_token_ids = {
                    t["token_id"]
                    for i in range(lo_l, hi_l + 1)
                    for t in lines_list[i].get("tokens", [])
                    if t.get("token_id")
                }
            elif not (mode == "shift" and lid in self.selected_line_ids and len(self.selected_line_ids) > 1):
                self.selected_line_ids = {lid}
                self.selected_token_ids = {t["token_id"] for t in line.get("tokens", []) if t.get("token_id")}

            self.selected_line_id = lid
            if line.get("tokens"):
                tid = line["tokens"][0]["token_id"]
                self.selected_token_id = tid
                self.selected_tokens_changed.emit(len(self.selected_token_ids))
                self.token_selected.emit(lid, tid)
            else:
                self.selected_tokens_changed.emit(len(self.selected_token_ids))
            self._drag_mode = f"line_{mode}"
            self._drag_line_id = lid
            self._drag_orig_start = int(line["start_ms"])
            self._drag_orig_end = int(line["end_ms"])
            self._drag_last_ms = self.x_to_ms(x)
            self._drag_line_min_span = max(40, len(line.get("tokens", [])) * 20)
            self.update()
            return

        hit = self._hit_test_token(x, y)
        if hit is None:
            if mods & Qt.KeyboardModifier.AltModifier:
                self._drag_mode = "pan"
                self._pan_anchor_x = x
                self._pan_orig_scroll_ms = self.scroll_ms
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                return
            _, _, _, track_top, track_h = self._geometry_bands()
            if (
                event.button() == Qt.MouseButton.LeftButton
                and x >= self.HEADER_W
                and track_top <= y <= track_top + track_h
            ):
                ctrl_or_meta = bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
                shift_mod = bool(mods & Qt.KeyboardModifier.ShiftModifier)
                self._drag_mode = "marquee_pending"
                self._marquee_origin = QPointF(x, y)
                self._marquee_rect = QRectF(x, y, 0.0, 0.0)
                self._marquee_base_tokens = set(self.selected_token_ids) if (ctrl_or_meta or shift_mod) else set()
                return
            seek_ms = self.x_to_ms(x)
            self._drag_mode = "scrub"
            self.set_playhead_ms(seek_ms)
            self.seek_requested.emit(seek_ms)
            return

        line, idx, tok = hit
        tokens = line["tokens"]
        prev_line_id = self.selected_line_id
        prev_tok_id = self.selected_token_id
        ctrl_or_meta = bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
        if ctrl_or_meta:
            if tok["token_id"] in self.selected_token_ids and len(self.selected_token_ids) > 1:
                self.selected_token_ids.remove(tok["token_id"])
            else:
                self.selected_token_ids.add(tok["token_id"])
        elif (mods & Qt.KeyboardModifier.ShiftModifier) and prev_tok_id:
            flat_tids = [
                tk["token_id"]
                for ln in (self.project.get("lines", []) if self.project else [])
                for tk in ln.get("tokens", [])
                if tk.get("token_id")
            ]
            if prev_tok_id in flat_tids and tok["token_id"] in flat_tids:
                a_i = flat_tids.index(prev_tok_id)
                b_i = flat_tids.index(tok["token_id"])
                lo, hi = min(a_i, b_i), max(a_i, b_i)
                self.selected_token_ids = set(flat_tids[lo : hi + 1])
            else:
                self.selected_token_ids = {tok["token_id"]}
        else:
            self.selected_token_ids = {tok["token_id"]}

        self.selected_line_id = line["line_id"]
        self.selected_token_id = tok["token_id"]
        self._sync_selected_lines_from_tokens()
        self.selected_tokens_changed.emit(len(self.selected_token_ids))
        self.token_selected.emit(line["line_id"], tok["token_id"])

        # Check melisma internal sub_curve anchor hit
        sub_curves = tok.get("sub_curves") or []
        if len(sub_curves) > 1 and (not self._is_multi_subtitle_mode() or self.active_subtitle_track_id in self.expanded_subtitle_track_ids):
            t_start = int(tok["start_ms"])
            for s_idx in range(1, len(sub_curves)):
                ax = self.ms_to_x(t_start + int(sub_curves[s_idx]["offset_ms"]))
                if abs(x - ax) <= 6:
                    self._drag_mode = "sub_curve"
                    self._drag_line_id = line["line_id"]
                    self._drag_left_id = tok["token_id"]
                    self._drag_sub_idx = s_idx
                    self.update()
                    return

        tx0 = self.ms_to_x(int(tok["start_ms"]))
        tx1 = self.ms_to_x(int(tok["end_ms"]))

        if abs(x - tx1) <= 7 and idx + 1 < len(tokens) and not (mods & Qt.KeyboardModifier.AltModifier):
            self._drag_mode = "legato"
            self._drag_line_id = line["line_id"]
            self._drag_left_id = tok["token_id"]
            self._drag_right_id = tokens[idx + 1]["token_id"]
        elif abs(x - tx0) <= 7 and idx > 0 and not (mods & Qt.KeyboardModifier.AltModifier):
            self._drag_mode = "legato"
            self._drag_line_id = line["line_id"]
            self._drag_left_id = tokens[idx - 1]["token_id"]
            self._drag_right_id = tok["token_id"]
        elif abs(x - tx0) <= 7:
            self._drag_mode = "left_edge"
            self._drag_line_id = line["line_id"]
            self._drag_left_id = tok["token_id"]
            self._drag_orig_start = int(tok["start_ms"])
            self._drag_orig_end = int(tok["end_ms"])
        elif abs(x - tx1) <= 7:
            self._drag_mode = "right_edge"
            self._drag_line_id = line["line_id"]
            self._drag_left_id = tok["token_id"]
            self._drag_orig_start = int(tok["start_ms"])
            self._drag_orig_end = int(tok["end_ms"])
        elif mods & Qt.KeyboardModifier.ShiftModifier:
            self._drag_mode = "slide"
            self._drag_line_id = line["line_id"]
            self._drag_left_id = tok["token_id"]
            self._drag_orig_start = int(tok["start_ms"])
            self._drag_orig_end = int(tok["end_ms"])
            self._drag_anchor_ms = self.x_to_ms(x)
        else:
            self._drag_mode = None
        self.update()

    def _update_hover_cursor(self, x: float, y: float) -> None:
        ruler_h, _, _, _, _ = self._geometry_bands()
        if x < self.HEADER_W:
            pt = QPointF(x, y)
            hovered: Optional[str] = None
            v_rect = self._video_toggle_rect()
            if v_rect is not None and v_rect.adjusted(-2.0, -2.0, 2.0, 2.0).contains(pt):
                hovered = "video"
            else:
                for _idx, trk, _lr in self._audio_lane_rects():
                    tid = trk["track_id"]
                    s_rect = self._audio_track_solo_rect(tid)
                    p_rect = self._audio_track_phase_rect(tid)
                    a_rect = self._audio_track_toggle_rect(tid)
                    if s_rect is not None and s_rect.adjusted(-1.5, -1.5, 1.5, 1.5).contains(pt):
                        hovered = f"solo:{tid}"
                        break
                    if p_rect is not None and p_rect.adjusted(-1.5, -1.5, 1.5, 1.5).contains(pt):
                        hovered = f"phase:{tid}"
                        break
                    if a_rect is not None and a_rect.adjusted(-2.0, -2.0, 2.0, 2.0).contains(pt):
                        hovered = "audio" if tid == "A1" and not self.audio_tracks else f"audio:{tid}"
                        break
            if hovered is None:
                hovered = self._nle_header_hover(pt)
            if self._hovered_header_btn != hovered:
                self._hovered_header_btn = hovered
                self.update()
            self.setCursor(Qt.CursorShape.PointingHandCursor if hovered else Qt.CursorShape.ArrowCursor)
            return
        if self._hovered_header_btn is not None:
            self._hovered_header_btn = None
            self.update()
        if y <= ruler_h + 4:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            return
        lane_hit = self._hit_test_audio_lane(y)
        if lane_hit is not None:
            idx, trk, _lr = lane_hit
            if not trk.get("locked", idx == 0):
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if self.edit_tool == "razor" and self._hit_test_subtitle_lane(y) is not None:
            self.setCursor(Qt.CursorShape.CrossCursor)
            return
        line_hit = self._hit_test_line_header(x, y)
        if line_hit is not None:
            _, mode = line_hit
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if mode == "shift" else Qt.CursorShape.SizeHorCursor
            )
            return
        hit = self._hit_test_token(x, y)
        if hit is not None:
            line, idx, tok = hit
            tokens = line.get("tokens", [])
            sub_curves = tok.get("sub_curves") or []
            if len(sub_curves) > 1 and (not self._is_multi_subtitle_mode() or self.active_subtitle_track_id in self.expanded_subtitle_track_ids):
                t_start = int(tok["start_ms"])
                for s_idx in range(1, len(sub_curves)):
                    if abs(x - self.ms_to_x(t_start + int(sub_curves[s_idx]["offset_ms"]))) <= 6:
                        self.setCursor(Qt.CursorShape.SizeHorCursor)
                        return
            tx0 = self.ms_to_x(int(tok["start_ms"]))
            tx1 = self.ms_to_x(int(tok["end_ms"]))
            if (abs(x - tx1) <= 7 and idx + 1 < len(tokens)) or (abs(x - tx0) <= 7 and idx > 0):
                self.setCursor(Qt.CursorShape.SplitHCursor)
                return
            if abs(x - tx0) <= 7 or abs(x - tx1) <= 7:
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                return
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._locked:
            event.accept()
            return
        if not self._drag_mode:
            self._update_hover_cursor(event.position().x(), event.position().y())
            return
        if self._drag_mode == "pan":
            dx = event.position().x() - self._pan_anchor_x
            delta_ms = int(round((dx / max(0.25, self.px_per_sec)) * 1000.0))
            self.set_scroll_ms(self._pan_orig_scroll_ms - delta_ms)
            return
        if self._drag_mode in ("in_point", "out_point"):
            ms = max(0, self.x_to_ms(max(float(self.HEADER_W), event.position().x())))
            if self._drag_mode == "in_point" and self.loop_end_ms is not None:
                self.loop_start_ms = min(ms, max(0, int(self.loop_end_ms) - 100))
            elif self._drag_mode == "out_point" and self.loop_start_ms is not None:
                self.loop_end_ms = max(ms, int(self.loop_start_ms) + 100)
            self._bg_rev += 1
            self.in_out_range_changed.emit(self.loop_start_ms, self.loop_end_ms)
            self.update()
            return
        if self._drag_mode in ("marquee_pending", "marquee") and self._marquee_origin is not None:
            pos = event.position()
            if self._drag_mode == "marquee_pending":
                if (pos - self._marquee_origin).manhattanLength() < 5.0:
                    return
                self._drag_mode = "marquee"
            x0 = max(float(self.HEADER_W), min(self._marquee_origin.x(), pos.x()))
            x1 = min(float(self.width()), max(self._marquee_origin.x(), pos.x()))
            y0 = min(self._marquee_origin.y(), pos.y())
            y1 = max(self._marquee_origin.y(), pos.y())
            self._marquee_rect = QRectF(x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0))
            ms0 = self.x_to_ms(x0)
            ms1 = self.x_to_ms(x1)
            box_hits: set[str] = set()
            first_hit: Optional[Tuple[str, str]] = None
            if self.project:
                for line in self.project.get("lines", []):
                    for tok in line.get("tokens", []):
                        ts = int(tok.get("start_ms", 0))
                        te = int(tok.get("end_ms", 0))
                        if te >= ms0 and ts <= ms1 and tok.get("token_id"):
                            box_hits.add(tok["token_id"])
                            if first_hit is None:
                                first_hit = (line["line_id"], tok["token_id"])
            self.selected_token_ids = set(self._marquee_base_tokens) | box_hits
            if first_hit is not None:
                self.selected_line_id, self.selected_token_id = first_hit
            self._sync_selected_lines_from_tokens()
            self.selected_tokens_changed.emit(len(self.selected_token_ids))
            self.update()
            return
        if self._drag_mode == "scrub":
            seek_ms = self.x_to_ms(max(float(self.HEADER_W), event.position().x()))
            self.set_playhead_ms(seek_ms)
            self.seek_requested.emit(seek_ms)
            return
        if self._drag_mode == "audio_clip_shift" and self._drag_audio_track_id:
            if not self._drag_mutated and abs(event.position().x() - self._pan_anchor_x) < 4.0:
                return
            self._drag_mutated = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            raw_cur_ms = int(round(self.scroll_ms + ((event.position().x() - self.HEADER_W) / max(0.25, self.px_per_sec)) * 1000.0))
            delta_ms = raw_cur_ms - self._drag_anchor_ms
            new_off = self._drag_audio_orig_offset + delta_ms
            # Gentle magnetic snap to 0 ms when within 12 px
            zero_snap_ms = int(round((12.0 / max(0.25, self.px_per_sec)) * 1000.0))
            if abs(new_off) <= max(15, zero_snap_ms) and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
                new_off = 0
            for trk in self.audio_tracks:
                if trk["track_id"] == self._drag_audio_track_id:
                    trk["offset_ms"] = new_off
                    break
            self._bg_rev += 1
            self.update()
            self.audio_track_offset_changed.emit(self._drag_audio_track_id, new_off)
            QToolTip.showText(event.globalPosition().toPoint(), f"Offset: {new_off:+d} ms", self)
            return
        if not self.project:
            return
        bypass = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        raw_ms = self.x_to_ms(event.position().x())
        cur_ms = self.snap_ms(raw_ms, bypass_snap=bypass)

        if self._drag_mode == "legato" and self._drag_line_id and self._drag_left_id and self._drag_right_id:
            self._drag_mutated = True
            self._active_drag_guide_ms = cur_ms
            self.legato_boundary_dragged.emit(
                self._drag_line_id, self._drag_left_id, self._drag_right_id, cur_ms
            )
        elif self._drag_mode == "left_edge" and self._drag_line_id and self._drag_left_id:
            self._drag_mutated = True
            new_s = min(cur_ms, self._drag_orig_end - 25)
            self._active_drag_guide_ms = new_s
            self.token_timing_edited.emit(self._drag_line_id, self._drag_left_id, new_s, self._drag_orig_end)
        elif self._drag_mode == "right_edge" and self._drag_line_id and self._drag_left_id:
            self._drag_mutated = True
            new_e = max(cur_ms, self._drag_orig_start + 25)
            self._active_drag_guide_ms = new_e
            self.token_timing_edited.emit(self._drag_line_id, self._drag_left_id, self._drag_orig_start, new_e)
        elif self._drag_mode == "slide" and self._drag_line_id and self._drag_left_id:
            self._drag_mutated = True
            delta = cur_ms - self._drag_anchor_ms
            dur = self._drag_orig_end - self._drag_orig_start
            new_s = max(0, self._drag_orig_start + delta)
            self._active_drag_guide_ms = new_s
            self.token_timing_edited.emit(self._drag_line_id, self._drag_left_id, new_s, new_s + dur)
        elif self._drag_mode == "line_shift" and self._drag_line_id:
            delta = cur_ms - self._drag_last_ms
            if delta != 0:
                self._drag_mutated = True
                self._drag_last_ms = cur_ms
                if len(self.selected_line_ids) > 1 and self._drag_line_id in self.selected_line_ids:
                    ordered = [
                        ln["line_id"]
                        for ln in self.project.get("lines", [])
                        if ln.get("line_id") in self.selected_line_ids
                    ]
                    self.lines_batch_shifted.emit(ordered, delta)
                else:
                    self.line_shifted.emit(self._drag_line_id, delta)
        elif self._drag_mode == "line_scale_left" and self._drag_line_id:
            self._drag_mutated = True
            new_s = min(cur_ms, self._drag_orig_end - self._drag_line_min_span)
            self._active_drag_guide_ms = new_s
            self.line_scaled.emit(self._drag_line_id, new_s, self._drag_orig_end)
        elif self._drag_mode == "line_scale_right" and self._drag_line_id:
            self._drag_mutated = True
            new_e = max(cur_ms, self._drag_orig_start + self._drag_line_min_span)
            self._active_drag_guide_ms = new_e
            self.line_scaled.emit(self._drag_line_id, self._drag_orig_start, new_e)
        elif self._drag_mode == "sub_curve" and self._drag_line_id and self._drag_left_id:
            self._drag_mutated = True
            self._active_drag_guide_ms = raw_ms
            self._drag_sub_curve_anchor(raw_ms)

    def _drag_sub_curve_anchor(self, target_ms: int) -> None:
        if not self.project:
            return
        for line in self.project.get("lines", []):
            if line["line_id"] == self._drag_line_id:
                for tok in line.get("tokens", []):
                    if tok["token_id"] == self._drag_left_id:
                        subs = [dict(s) for s in (tok.get("sub_curves") or [])]
                        idx = self._drag_sub_idx
                        if not (1 <= idx < len(subs)):
                            return
                        t_start = int(tok["start_ms"])
                        prev_off = int(subs[idx - 1]["offset_ms"])
                        next_end_off = int(subs[idx]["offset_ms"]) + int(subs[idx]["duration_ms"])
                        new_off = max(prev_off + 10, min(next_end_off - 10, target_ms - t_start))
                        subs[idx - 1]["duration_ms"] = new_off - prev_off
                        subs[idx]["offset_ms"] = new_off
                        subs[idx]["duration_ms"] = next_end_off - new_off
                        self.token_sub_curves_edited.emit(
                            self._drag_line_id, self._drag_left_id, json.dumps(subs)
                        )
                        return

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._locked:
            self._drag_mode = None
            self._drag_mutated = False
            event.accept()
            return
        mode = self._drag_mode
        mutated = self._drag_mutated
        self._drag_mode = None
        self._drag_mutated = False
        if self._active_drag_guide_ms is not None:
            self._active_drag_guide_ms = None
            self.update()
        if mode == "marquee_pending" and self._marquee_origin is not None:
            seek_ms = self.x_to_ms(max(float(self.HEADER_W), self._marquee_origin.x()))
            self._marquee_origin = None
            self._marquee_rect = None
            if not (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.ShiftModifier)):
                self.clear_multi_selection()
            self.set_playhead_ms(seek_ms)
            self.seek_requested.emit(seek_ms)
            return
        if mode == "marquee":
            self._marquee_origin = None
            self._marquee_rect = None
            if self.selected_line_id and self.selected_token_id:
                self.token_selected.emit(self.selected_line_id, self.selected_token_id)
            self.update()
            return
        self._update_hover_cursor(event.position().x(), event.position().y())
        if mutated and mode == "audio_clip_shift" and self._drag_audio_track_id:
            tid = self._drag_audio_track_id
            new_off = self._drag_audio_orig_offset
            for trk in self.audio_tracks:
                if trk["track_id"] == tid:
                    new_off = int(trk.get("offset_ms", 0))
                    break
            self._drag_audio_track_id = None
            QToolTip.hideText()
            self.audio_track_offset_drag_finished.emit(tid, new_off)
            return
        self._drag_audio_track_id = None
        if mutated and mode in (
            "legato",
            "left_edge",
            "right_edge",
            "slide",
            "line_shift",
            "line_scale_left",
            "line_scale_right",
            "sub_curve",
        ):
            self.drag_finished.emit(mode)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self._locked:
            event.accept()
            return
        pos = event.position()
        _, wave_top, wave_h, track_top, track_h = self._geometry_bands()
        in_audio_band = self.track_visibility.get("audio", True) and wave_top <= pos.y() <= wave_top + wave_h
        in_sub_band = track_top <= pos.y() <= track_top + track_h
        if (
            self._is_multi_subtitle_mode()
            and in_sub_band
            and not (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
            and (pos.x() < self.HEADER_W or bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        ):
            dy = event.angleDelta().y()
            if dy != 0:
                self._subtitle_scroll_y = max(0, self._subtitle_scroll_y - int(dy / 4))
                self._nle_sync_scrollbar()
                self.update()
                event.accept()
                return
        if event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            delta = event.angleDelta().y()
            if delta == 0:
                return
            anchor_x = max(float(self.HEADER_W), event.position().x())
            anchor_ms = self.x_to_ms(anchor_x)
            factor = 1.15 if delta > 0 else 0.87
            self.set_zoom(self.px_per_sec * factor)
            new_scroll = max(
                0,
                min(
                    max(0, self.audio_duration_ms),
                    int(round(anchor_ms - ((anchor_x - self.HEADER_W) / self.px_per_sec) * 1000.0)),
                ),
            )
            if new_scroll != self.scroll_ms:
                self.scroll_ms = new_scroll
                self.scroll_changed.emit(self.scroll_ms)
                self.update()
        else:
            px_delta = event.pixelDelta()
            if not px_delta.isNull():
                delta_px = -px_delta.x() if abs(px_delta.x()) > abs(px_delta.y()) else -px_delta.y()
                step_ms = int(round((delta_px / max(0.25, self.px_per_sec)) * 1000.0))
                if step_ms != 0:
                    self.set_scroll_ms(self.scroll_ms + step_ms)
                return
            delta_x = event.angleDelta().x()
            delta_val = -delta_x if abs(delta_x) > abs(event.angleDelta().y()) else -event.angleDelta().y()
            step_ms = int((delta_val / 120.0) * 1200)
            self.set_scroll_ms(self.scroll_ms + step_ms)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hovered_header_btn is not None:
            self._hovered_header_btn = None
            self.update()
        super().leaveEvent(event)

    @staticmethod
    def _is_droppable_audio_path(path_str: str) -> bool:
        return Path(path_str).suffix.lower() in (
            ".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff"
        )

    @staticmethod
    def _is_droppable_subtitle_path(path_str: str) -> bool:
        return Path(path_str).suffix.lower() in (".srt", ".lrc", ".elrc", ".txt", ".ass")

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if not self._locked and event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and (
                    self._is_droppable_audio_path(url.toLocalFile())
                    or self._is_droppable_subtitle_path(url.toLocalFile())
                ):
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        if self._locked or not event.mimeData().hasUrls():
            super().dropEvent(event)
            return
        audio_paths = [
            url.toLocalFile()
            for url in event.mimeData().urls()
            if url.isLocalFile() and self._is_droppable_audio_path(url.toLocalFile())
        ]
        sub_paths = [
            url.toLocalFile()
            for url in event.mimeData().urls()
            if url.isLocalFile() and self._is_droppable_subtitle_path(url.toLocalFile())
        ]
        if audio_paths:
            self.audio_files_dropped.emit(audio_paths)
        if sub_paths:
            self.subtitle_files_dropped.emit(sub_paths)
        if audio_paths or sub_paths:
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def event(self, ev) -> bool:  # noqa: N802
        if ev.type() == QEvent.Type.ToolTip:
            pos = ev.pos()
            pt = QPointF(float(pos.x()), float(pos.y()))
            tip_text = ""
            v_rect = self._video_toggle_rect()
            if v_rect is not None and v_rect.adjusted(-2.0, -2.0, 2.0, 2.0).contains(pt):
                tip_key = "tip_track_video_disable" if self.video_enabled else "tip_track_video_enable"
                tip_text = tr(self.ui_lang, tip_key)
            else:
                for _idx, trk, _lr in self._audio_lane_rects():
                    tid = trk["track_id"]
                    s_rect = self._audio_track_solo_rect(tid)
                    p_rect = self._audio_track_phase_rect(tid)
                    a_rect = self._audio_track_toggle_rect(tid)
                    if s_rect is not None and s_rect.adjusted(-1.5, -1.5, 1.5, 1.5).contains(pt):
                        tip_text = tr(self.ui_lang, "tip_track_solo")
                        break
                    if p_rect is not None and p_rect.adjusted(-1.5, -1.5, 1.5, 1.5).contains(pt):
                        tip_text = tr(self.ui_lang, "tip_track_phase")
                        break
                    if a_rect is not None and a_rect.adjusted(-2.0, -2.0, 2.0, 2.0).contains(pt):
                        tip_key = "tip_track_audio_disable" if trk.get("enabled", True) else "tip_track_audio_enable"
                        tip_text = tr(self.ui_lang, tip_key)
                        break
            if not tip_text:
                tip_text = self._nle_tooltip_at(pt)
            if tip_text:
                QToolTip.showText(ev.globalPos(), nle_tooltip_html(tip_text), self)
                return True
            QToolTip.hideText()
        return super().event(ev)


class AudioLevelMeterWidget(QWidget):
    """Premiere Pro style vertical stereo audio peak meter with dB scale and peak hold."""

    _DB_TICKS = (
        (1.00, "0"),
        (0.84, "-6"),
        (0.68, "-12"),
        (0.52, "-18"),
        (0.38, "-24"),
        (0.24, "-36"),
        (0.12, "-48"),
        (0.02, "-57"),
    )

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(38)
        self.setMinimumHeight(120)
        self._left: float = 0.0
        self._right: float = 0.0
        self._peak_left: float = 0.0
        self._peak_right: float = 0.0
        self._font_scale = QFont(default_mono_font_name(), 7)

    def set_levels(self, left: float, right: float) -> None:
        l_val = max(0.0, min(1.0, float(left)))
        r_val = max(0.0, min(1.0, float(right)))
        self._left = l_val
        self._right = r_val
        self._peak_left = max(l_val, self._peak_left * 0.96)
        self._peak_right = max(r_val, self._peak_right * 0.96)
        self.update()

    def decay_to_idle(self) -> None:
        if self._left > 0.002 or self._right > 0.002 or self._peak_left > 0.002 or self._peak_right > 0.002:
            self._left *= 0.6
            self._right *= 0.6
            self._peak_left *= 0.82
            self._peak_right *= 0.82
            if self._left < 0.003:
                self._left = 0.0
            if self._right < 0.003:
                self._right = 0.0
            if self._peak_left < 0.003:
                self._peak_left = 0.0
            if self._peak_right < 0.003:
                self._peak_right = 0.0
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(StudioColors.PANEL_BG))

        top_pad = 8.0
        bot_pad = 16.0
        bar_h = max(24.0, h - top_pad - bot_pad)
        bar_w = 6.0
        left_x = 4.0
        right_x = 12.0

        # Background meter wells
        for bx in (left_x, right_x):
            p.fillRect(QRectF(bx, top_pad, bar_w, bar_h), QColor(StudioColors.MAIN_BG))

        grad = QLinearGradient(0, top_pad + bar_h, 0, top_pad)
        grad.setColorAt(0.00, QColor("#22C55E"))
        grad.setColorAt(0.65, QColor("#22C55E"))
        grad.setColorAt(0.84, QColor("#EAB308"))
        grad.setColorAt(1.00, QColor("#EF4444"))

        for bx, lvl, pk in (
            (left_x, self._left, self._peak_left),
            (right_x, self._right, self._peak_right),
        ):
            if lvl > 0.002:
                fill_h = bar_h * lvl
                p.fillRect(QRectF(bx, top_pad + bar_h - fill_h, bar_w, fill_h), grad)
            if pk > 0.01:
                py = top_pad + bar_h * (1.0 - pk)
                pk_col = QColor("#EF4444") if pk > 0.90 else (QColor("#EAB308") if pk > 0.72 else QColor("#4ADE80"))
                p.fillRect(QRectF(bx, py, bar_w, 1.5), pk_col)

        # Horizontal LED segmentation hairlines for authentic NLE meter look
        p.setPen(QColor("#1A1A1A"))
        step_y = 3.0
        cur_y = top_pad + step_y
        while cur_y < top_pad + bar_h:
            p.drawLine(QPointF(left_x, cur_y), QPointF(right_x + bar_w, cur_y))
            cur_y += step_y

        # Right-hand dB scale labels
        p.setFont(self._font_scale)
        for norm_y, label in self._DB_TICKS:
            ty = top_pad + bar_h * (1.0 - norm_y)
            p.setPen(QColor("#444444"))
            p.drawLine(QPointF(19.0, ty), QPointF(21.5, ty))
            p.setPen(QColor("#8E8E8E"))
            p.drawText(QRectF(21.0, ty - 6.0, w - 22.0, 12.0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)

        p.setPen(QColor("#787878"))
        p.drawText(QRectF(0, h - bot_pad + 2, w - 2, bot_pad - 2), Qt.AlignmentFlag.AlignCenter, "dB")
        p.end()
