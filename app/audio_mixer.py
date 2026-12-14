from __future__ import annotations

import threading
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

from PySide6.QtCore import QIODevice, QObject, Signal

try:
    from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

    HAS_AUDIO_SINK = True
except ImportError:
    HAS_AUDIO_SINK = False
    QAudioFormat = None  # type: ignore
    QAudioSink = None  # type: ignore
    QMediaDevices = None  # type: ignore


MIXER_SAMPLE_RATE = 44100
MIXER_CHANNELS = 2
_MUTE_RAMP_SAMPLES = 220  # ~5ms anti-click linear ramp


@dataclass
class MixerTrack:
    track_id: str
    wav_path: str
    pcm_stereo: np.ndarray  # float32 (N, 2) at MIXER_SAMPLE_RATE
    offset_ms: int = 0
    offset_samples_44100: Optional[int] = None
    offset_samples: int = 0
    enabled: bool = True
    solo: bool = False
    volume: float = 1.0
    invert_phase: bool = False
    cur_gain: float = 1.0

    def target_gain(self, any_solo: bool) -> float:
        audible = bool(self.enabled) and (not any_solo or bool(self.solo))
        if not audible:
            return 0.0
        sign = -1.0 if self.invert_phase else 1.0
        return float(max(0.0, min(4.0, self.volume))) * sign


def _load_stereo_44k(wav_path: str) -> np.ndarray:
    data, sr = sf.read(wav_path, always_2d=True, dtype="float32")
    if data.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if int(sr) != MIXER_SAMPLE_RATE:
        frac = Fraction(MIXER_SAMPLE_RATE, int(sr)).limit_denominator(2000)
        data = signal.resample_poly(data, frac.numerator, frac.denominator, axis=0).astype(
            np.float32, copy=False
        )
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data, dtype=np.float32)


class _MixerIODevice(QIODevice):
    """Pull-mode QIODevice streaming sample-accurate mixed PCM16 stereo frames."""

    def __init__(self, engine: "MultiTrackAudioEngine", parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._engine = engine
        self._resample_buffer = np.zeros((0, 2), dtype=np.float32)
        self._resample_position = 0.0

    def readData(self, maxlen: int) -> bytes:  # noqa: N802
        bytes_per_frame = MIXER_CHANNELS * 2  # int16 stereo = 4 bytes/frame
        n_frames = max(0, int(maxlen) // bytes_per_frame)
        if n_frames == 0:
            return b""
        output_rate = getattr(self._engine, "_output_rate", MIXER_SAMPLE_RATE)
        if output_rate == MIXER_SAMPLE_RATE:
            mixed = self._engine._pull_mixed_frames(n_frames)
        else:
            # Internal sample time stays 44.1 kHz; continuous fractional resampling drives
            # the hardware at 48 kHz without changing stored per-track sample offsets.
            step = MIXER_SAMPLE_RATE / output_rate
            positions = self._resample_position + np.arange(n_frames) * step
            needed = int(np.floor(positions[-1])) + 2
            missing = max(0, needed - len(self._resample_buffer))
            if missing:
                self._resample_buffer = np.concatenate((self._resample_buffer, self._engine._pull_mixed_frames(missing)))
            indices = positions.astype(np.int64)
            fraction = (positions - indices)[:, None]
            mixed = self._resample_buffer[indices] * (1 - fraction) + self._resample_buffer[indices + 1] * fraction
            end = self._resample_position + n_frames * step
            consumed = int(end)
            self._resample_buffer = self._resample_buffer[consumed:]
            self._resample_position = end - consumed
        pcm_i16 = np.clip(np.rint(mixed * 32767.0), -32768, 32767).astype("<i2")
        return pcm_i16.tobytes()

    def writeData(self, data: bytes) -> int:  # noqa: N802
        return 0

    def bytesAvailable(self) -> int:  # noqa: N802
        return 16384


class MultiTrackAudioEngine(QObject):
    """
    Sample-accurate real-time multi-track mixer powered by `QAudioSink`.
    Guarantees 0-sample inter-track drift and click-free per-track speaker toggling.
    """

    playback_finished = Signal()

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._tracks: Dict[str, MixerTrack] = {}
        self._track_order: List[str] = []
        self._pcm_cache: Dict[str, np.ndarray] = {}
        self._playhead_sample: int = 0
        self._playback_rate: float = 1.0
        self._playing: bool = False
        self._last_levels: Tuple[float, float] = (0.0, 0.0)
        self._sink: Optional[QAudioSink] = None
        self._io_dev: Optional[_MixerIODevice] = None
        self._media_devices = None
        self._output_device_id = ""
        self._output_rate = MIXER_SAMPLE_RATE
        self._requested_output_rate = MIXER_SAMPLE_RATE

        if HAS_AUDIO_SINK and QMediaDevices is not None:
            try:
                self._media_devices = QMediaDevices(self)
                self._media_devices.audioOutputsChanged.connect(self.sync_default_device)
            except Exception:
                self._media_devices = None

    @staticmethod
    def _build_format() -> Optional[QAudioFormat]:
        if not HAS_AUDIO_SINK or QAudioFormat is None:
            return None
        fmt = QAudioFormat()
        fmt.setSampleRate(MIXER_SAMPLE_RATE)
        fmt.setChannelCount(MIXER_CHANNELS)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        return fmt

    def _ensure_sink(self) -> bool:
        if not HAS_AUDIO_SINK or QAudioSink is None or QMediaDevices is None:
            return False
        if self._sink is not None:
            return True
        try:
            dev = QMediaDevices.defaultAudioOutput()
            if self._output_device_id:
                dev = next((d for d in QMediaDevices.audioOutputs() if bytes(d.id()).hex() == self._output_device_id), dev)
            if dev is None or dev.isNull():
                return False
            fmt = self._build_format()
            if fmt is None:
                return False
            self._output_rate = self._requested_output_rate
            fmt.setSampleRate(self._output_rate)
            if not dev.isFormatSupported(fmt):
                # Unsupported output formats fall back safely to the established mixer rate.
                self._output_rate = MIXER_SAMPLE_RATE
                fmt.setSampleRate(MIXER_SAMPLE_RATE)
            self._sink = QAudioSink(dev, fmt, self)
            self._sink.setBufferSize(self._output_rate * 4 // 10)
            self._io_dev = _MixerIODevice(self, self)
            self._io_dev.open(QIODevice.OpenModeFlag.ReadOnly)
            return True
        except Exception:
            self._sink = None
            self._io_dev = None
            return False

    def set_output_preferences(self, device_id: str, sample_rate: int) -> None:
        rate = sample_rate if sample_rate in (44100, 48000) else MIXER_SAMPLE_RATE
        if (device_id, rate) == (self._output_device_id, self._requested_output_rate):
            return
        self._output_device_id, self._requested_output_rate = device_id, rate
        self._output_rate = rate
        self.sync_default_device()

    def sync_default_device(self) -> None:
        if not HAS_AUDIO_SINK or QAudioSink is None or QMediaDevices is None:
            return
        was_playing = self._playing
        if self._sink is not None:
            try:
                self._sink.stop()
            except Exception:
                pass
            self._sink.deleteLater()
            self._sink = None
        if self._io_dev is not None:
            try:
                self._io_dev.close()
            except Exception:
                pass
            self._io_dev.deleteLater()
            self._io_dev = None
        if was_playing and self._ensure_sink() and self._sink is not None and self._io_dev is not None:
            try:
                self._sink.start(self._io_dev)
            except Exception:
                pass

    def preload_pcm(self, wav_path: str) -> None:
        """Decodes and caches 44.1 kHz stereo PCM off the GUI thread."""
        p_str = str(wav_path or "").strip()
        if not p_str or not Path(p_str).is_file():
            return
        with self._lock:
            already_cached = p_str in self._pcm_cache
        if already_cached:
            return
        pcm = _load_stereo_44k(p_str)
        with self._lock:
            self._pcm_cache[p_str] = pcm

    def set_track(
        self,
        track_id: str,
        wav_path: str,
        *,
        offset_ms: int = 0,
        offset_samples_44100: Optional[int] = None,
        enabled: bool = True,
        solo: bool = False,
        volume: float = 1.0,
        invert_phase: bool = False,
        playback_rate: Optional[float] = None,
    ) -> None:
        if playback_rate is not None:
            self._playback_rate = max(0.25, float(playback_rate))
        p_str = str(wav_path or "").strip()
        if not p_str or not Path(p_str).is_file():
            return
        with self._lock:
            pcm = self._pcm_cache.get(p_str)
        if pcm is None:
            pcm = _load_stereo_44k(p_str)
            with self._lock:
                self._pcm_cache[p_str] = pcm

        base_samples = (
            int(offset_samples_44100)
            if offset_samples_44100 is not None
            else int(round((int(offset_ms) / 1000.0) * MIXER_SAMPLE_RATE))
        )
        eff_offset_samples = int(round(base_samples / max(0.25, self._playback_rate)))

        with self._lock:
            existing = self._tracks.get(track_id)
            cur_gain = existing.cur_gain if existing is not None else (
                (float(volume) * (-1.0 if invert_phase else 1.0)) if enabled else 0.0
            )
            self._tracks[track_id] = MixerTrack(
                track_id=track_id,
                wav_path=p_str,
                pcm_stereo=pcm,
                offset_ms=int(offset_ms),
                offset_samples_44100=int(offset_samples_44100) if offset_samples_44100 is not None else None,
                offset_samples=eff_offset_samples,
                enabled=bool(enabled),
                solo=bool(solo),
                volume=float(volume),
                invert_phase=bool(invert_phase),
                cur_gain=cur_gain,
            )
            if track_id not in self._track_order:
                self._track_order.append(track_id)

    def update_track_params(
        self,
        track_id: str,
        *,
        offset_ms: Optional[int] = None,
        offset_samples_44100: Optional[int] = None,
        clear_exact_samples: bool = False,
        enabled: Optional[bool] = None,
        solo: Optional[bool] = None,
        volume: Optional[float] = None,
        invert_phase: Optional[bool] = None,
    ) -> None:
        with self._lock:
            trk = self._tracks.get(track_id)
            if trk is None:
                return
            if offset_samples_44100 is not None:
                trk.offset_samples_44100 = int(offset_samples_44100)
                trk.offset_samples = int(round(trk.offset_samples_44100 / max(0.25, self._playback_rate)))
                trk.offset_ms = int(offset_ms) if offset_ms is not None else int(
                    round((trk.offset_samples_44100 * 1000.0) / float(MIXER_SAMPLE_RATE))
                )
            elif offset_ms is not None:
                trk.offset_ms = int(offset_ms)
                if clear_exact_samples:
                    trk.offset_samples_44100 = None
                if trk.offset_samples_44100 is not None:
                    trk.offset_samples = int(round(trk.offset_samples_44100 / max(0.25, self._playback_rate)))
                else:
                    eff_ms = trk.offset_ms / max(0.25, self._playback_rate)
                    trk.offset_samples = int(round((eff_ms / 1000.0) * MIXER_SAMPLE_RATE))
            if enabled is not None:
                trk.enabled = bool(enabled)
            if solo is not None:
                trk.solo = bool(solo)
            if volume is not None:
                trk.volume = float(volume)
            if invert_phase is not None:
                trk.invert_phase = bool(invert_phase)

    def remove_track(self, track_id: str) -> None:
        with self._lock:
            self._tracks.pop(track_id, None)
            self._track_order = [tid for tid in self._track_order if tid != track_id]

    def clear_tracks(self) -> None:
        self.stop()
        with self._lock:
            self._tracks.clear()
            self._track_order.clear()
            self._pcm_cache.clear()
            self._playhead_sample = 0
            self._last_levels = (0.0, 0.0)

    def set_playback_rate(self, rate: float, wav_paths_by_track: Dict[str, str]) -> None:
        rate_f = max(0.25, float(rate or 1.0))
        with self._lock:
            song_ms = self._position_ms_locked()
            self._playback_rate = rate_f
            for tid, trk in list(self._tracks.items()):
                new_wav = wav_paths_by_track.get(tid)
                if new_wav and Path(new_wav).is_file() and new_wav != trk.wav_path:
                    pcm = self._pcm_cache.get(new_wav)
                    if pcm is None:
                        pcm = _load_stereo_44k(new_wav)
                        self._pcm_cache[new_wav] = pcm
                    trk.wav_path = new_wav
                    trk.pcm_stereo = pcm
                if trk.offset_samples_44100 is not None:
                    trk.offset_samples = int(round(trk.offset_samples_44100 / rate_f))
                else:
                    eff_ms = trk.offset_ms / rate_f
                    trk.offset_samples = int(round((eff_ms / 1000.0) * MIXER_SAMPLE_RATE))
            audio_ms = int(round(song_ms / rate_f))
            self._playhead_sample = max(0, int(round((audio_ms / 1000.0) * MIXER_SAMPLE_RATE)))

    def has_any_audible_track(self) -> bool:
        with self._lock:
            any_solo = any(t.solo for t in self._tracks.values())
            return any(t.enabled and (not any_solo or t.solo) for t in self._tracks.values())

    def track_count(self) -> int:
        with self._lock:
            return len(self._tracks)

    def _position_ms_locked(self) -> int:
        audible_sample = self._playhead_sample
        if self._playing and self._sink is not None:
            try:
                buf_sz = int(self._sink.bufferSize())
                free_sz = int(self._sink.bytesFree())
                if buf_sz > 0 and 0 <= free_sz <= buf_sz:
                    buffered_frames = min(self._playhead_sample, (buf_sz - free_sz) // (MIXER_CHANNELS * 2))
                    audible_sample = max(0, self._playhead_sample - buffered_frames)
            except Exception:
                pass
        audio_ms = (audible_sample / float(MIXER_SAMPLE_RATE)) * 1000.0
        return max(0, int(round(audio_ms * self._playback_rate)))

    def position_ms(self) -> int:
        with self._lock:
            return self._position_ms_locked()

    def is_playing(self) -> bool:
        return self._playing

    def seek_ms(self, song_ms: int) -> None:
        with self._lock:
            audio_ms = max(0, int(song_ms)) / max(0.25, self._playback_rate)
            self._playhead_sample = max(0, int(round((audio_ms / 1000.0) * MIXER_SAMPLE_RATE)))
            if self._io_dev is not None:
                self._io_dev._resample_buffer = np.zeros((0, 2), dtype=np.float32)
                self._io_dev._resample_position = 0.0
        if self._playing and self._sink is not None and self._io_dev is not None:
            try:
                self._sink.reset()
                self._sink.start(self._io_dev)
            except Exception:
                pass

    def play(self) -> None:
        self._playing = True
        if self._ensure_sink() and self._sink is not None and self._io_dev is not None:
            try:
                self._sink.start(self._io_dev)
            except Exception:
                pass

    def pause(self) -> None:
        self._playing = False
        if self._sink is not None:
            try:
                self._sink.stop()
            except Exception:
                pass
        with self._lock:
            self._last_levels = (0.0, 0.0)

    def stop(self) -> None:
        self.pause()
        with self._lock:
            self._playhead_sample = 0

    def current_levels(self) -> Tuple[float, float]:
        with self._lock:
            return self._last_levels

    def mix_block(self, start_sample: int, n_frames: int, *, update_gains: bool = False) -> np.ndarray:
        """
        Deterministically mixes `n_frames` starting at `start_sample` (at 44.1kHz).
        Used directly by real-time audio pull and sample-accuracy unit tests.
        """
        out = np.zeros((n_frames, MIXER_CHANNELS), dtype=np.float32)
        if n_frames <= 0:
            return out
        with self._lock:
            any_solo = any(t.solo for t in self._tracks.values())
            for tid in self._track_order:
                trk = self._tracks.get(tid)
                if trk is None:
                    continue
                target_g = trk.target_gain(any_solo)
                cur_g = trk.cur_gain if update_gains else target_g
                if abs(cur_g) < 1e-6 and abs(target_g) < 1e-6:
                    if update_gains:
                        trk.cur_gain = target_g
                    continue

                src_start = start_sample - trk.offset_samples
                src_end = src_start + n_frames
                pcm = trk.pcm_stereo
                pcm_len = pcm.shape[0]
                if src_end <= 0 or src_start >= pcm_len:
                    if update_gains:
                        trk.cur_gain = target_g
                    continue

                dst_s = max(0, -src_start)
                valid_s = max(0, src_start)
                valid_e = min(pcm_len, src_end)
                count = valid_e - valid_s
                if count <= 0:
                    if update_gains:
                        trk.cur_gain = target_g
                    continue

                seg = pcm[valid_s:valid_e]
                if update_gains and abs(target_g - cur_g) > 1e-5:
                    ramp_len = min(n_frames, _MUTE_RAMP_SAMPLES)
                    gain_vec = np.empty(n_frames, dtype=np.float32)
                    gain_vec[:ramp_len] = np.linspace(cur_g, target_g, ramp_len, dtype=np.float32)
                    if ramp_len < n_frames:
                        gain_vec[ramp_len:] = target_g
                    out[dst_s : dst_s + count] += seg * gain_vec[dst_s : dst_s + count, None]
                    trk.cur_gain = target_g
                else:
                    out[dst_s : dst_s + count] += seg * target_g

        peak = float(np.max(np.abs(out)))
        if peak > 0.95:
            out = np.tanh(out)
        return out

    def _pull_mixed_frames(self, n_frames: int) -> np.ndarray:
        with self._lock:
            start = self._playhead_sample
            self._playhead_sample += n_frames
        mixed = self.mix_block(start, n_frames, update_gains=True)
        if n_frames > 0:
            rms_l = float(np.sqrt(np.mean(mixed[:, 0] ** 2) + 1e-12))
            rms_r = float(np.sqrt(np.mean(mixed[:, 1] ** 2) + 1e-12))
            pk_l = float(np.max(np.abs(mixed[:, 0])))
            pk_r = float(np.max(np.abs(mixed[:, 1])))
            lvl_l = min(1.0, rms_l * 1.45 + pk_l * 0.45) if pk_l > 1e-4 else 0.0
            lvl_r = min(1.0, rms_r * 1.45 + pk_r * 0.45) if pk_r > 1e-4 else 0.0
            with self._lock:
                self._last_levels = (lvl_l, lvl_r)
        return mixed
