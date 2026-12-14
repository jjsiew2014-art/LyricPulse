from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

from ai_worker.media_io import ensure_processable_wav
from ai_worker.process_utils import check_cancel


@dataclass
class AudioAlignOptions:
    working_sr: int = 16000
    max_offset_sec: Optional[float] = None
    use_side_channel: bool = True
    detect_drift: bool = True
    num_segments: int = 8
    segment_sec: float = 3.2
    fine_window_ms: float = 120.0
    proxy_instrumental_path: Optional[str] = None


@dataclass
class SegmentAlignResult:
    time_ms: int
    offset_ms: float
    score: float
    polarity_inverted: bool
    method: str


@dataclass
class AudioAlignResult:
    offset_ms: float
    offset_ms_int: int
    offset_samples_at_44100: int
    confidence: float
    method_used: str
    polarity_inverted: bool = False
    drift_ppm: float = 0.0
    total_drift_ms: float = 0.0
    rms_gain_ratio: float = 1.0
    cancel_db: Optional[float] = None
    overlap_corr_44k: Optional[float] = None
    segment_results: List[SegmentAlignResult] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _next_pow2(n: int) -> int:
    return 1 << max(1, (n - 1).bit_length())


def _resample_audio(audio_2d: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Anti-aliased polyphase resampling of `(N, C)` float32 audio."""
    if orig_sr == target_sr or audio_2d.shape[0] == 0:
        return audio_2d.astype(np.float32, copy=False)
    frac = Fraction(int(target_sr), int(orig_sr)).limit_denominator(2000)
    up, down = frac.numerator, frac.denominator
    out = signal.resample_poly(audio_2d, up, down, axis=0)
    return out.astype(np.float32, copy=False)


def _load_mono_and_side(
    media_path: str | Path,
    target_sr: int,
    *,
    use_side: bool = True,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], int]:
    """Loads any audio/video asset, converts to `target_sr`, and returns `(mono, side_or_none, orig_sr)`."""
    wav_path = ensure_processable_wav(media_path, cancel_cb=cancel_cb)
    check_cancel(cancel_cb)
    data, orig_sr = sf.read(str(wav_path), always_2d=True, dtype="float32")
    if data.shape[0] == 0:
        return np.zeros(0, dtype=np.float32), None, int(orig_sr)

    resampled = _resample_audio(data, int(orig_sr), target_sr)
    if resampled.shape[1] >= 2:
        left = resampled[:, 0]
        right = resampled[:, 1]
        mono = 0.5 * (left + right)
        side_sig: Optional[np.ndarray] = None
        if use_side:
            side = 0.5 * (left - right)
            mono_rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
            side_rms = float(np.sqrt(np.mean(side * side) + 1e-12))
            if side_rms > 0.03 * mono_rms and side_rms > 1e-5:
                side_sig = side.astype(np.float32, copy=False)
        return mono.astype(np.float32, copy=False), side_sig, int(orig_sr)

    return resampled[:, 0].astype(np.float32, copy=False), None, int(orig_sr)


def _build_antivocal_weights(freqs_hz: np.ndarray) -> np.ndarray:
    """
    Frequency weighting tailored for Master vs. Minus-One:
    - 40..280 Hz (kick/bass): 1.5x
    - 350..3500 Hz (lead vocal band): 0.35x
    - 4000..7500 Hz (hi-hats/air): 1.2x
    """
    w = np.full(freqs_hz.shape, 0.1, dtype=np.float32)
    f = freqs_hz
    # Bass anchor
    m_bass = (f >= 40.0) & (f <= 280.0)
    w[m_bass] = 1.5
    # Transition 280 -> 350
    m_t1 = (f > 280.0) & (f < 350.0)
    w[m_t1] = 1.5 - 1.15 * ((f[m_t1] - 280.0) / 70.0)
    # Vocal core attenuation
    m_voc = (f >= 350.0) & (f <= 3500.0)
    w[m_voc] = 0.35
    # Transition 3500 -> 4000
    m_t2 = (f > 3500.0) & (f < 4000.0)
    w[m_t2] = 0.35 + 0.85 * ((f[m_t2] - 3500.0) / 500.0)
    # Percussion / air anchor
    m_hi = (f >= 4000.0) & (f <= 7500.0)
    w[m_hi] = 1.2
    return w


def _local_agc_normalize(feat: np.ndarray, win_frames: int) -> np.ndarray:
    """Local sliding-RMS normalization + zero-mean to prevent chorus-repetition lock."""
    n = len(feat)
    if n < 4:
        return feat - np.mean(feat)
    w = max(5, min(win_frames, n))
    kernel = np.ones(w, dtype=np.float64) / float(w)
    sq = feat.astype(np.float64) ** 2
    local_rms = np.sqrt(np.convolve(sq, kernel, mode="same") + 1e-10)
    normed = feat.astype(np.float64) / local_rms
    normed -= np.mean(normed)
    return normed.astype(np.float32)


def _extract_stft_features(
    samples: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop: int = 256,
    *,
    agc_sec: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts `(weighted_log_spectral_flux, bass_energy_diff)` at `sr / hop` frame rate.
    Both features are phase-invariant.
    """
    if len(samples) < n_fft:
        pad = np.zeros(n_fft, dtype=np.float32)
        pad[: len(samples)] = samples
        samples = pad

    _, _, zxx = signal.stft(
        samples,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary=None,
        padded=False,
    )
    mag = np.abs(zxx).astype(np.float32)  # (F, T)
    if mag.shape[1] < 2:
        z = np.zeros(1, dtype=np.float32)
        return z, z

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    weights = _build_antivocal_weights(freqs)[:, None]

    log_mag = np.log1p(10.0 * mag)
    diff = np.maximum(0.0, log_mag[:, 1:] - log_mag[:, :-1])
    flux = np.sum(weights * diff, axis=0)

    bass_mask = (freqs >= 40.0) & (freqs <= 250.0)
    bass_e = np.log1p(25.0 * np.mean(mag[bass_mask], axis=0))
    bass_diff = np.maximum(0.0, bass_e[1:] - bass_e[:-1])

    agc_frames = max(16, int(round(agc_sec * sr / hop)))
    return _local_agc_normalize(flux, agc_frames), _local_agc_normalize(bass_diff, agc_frames)


def _overlap_normalized_xcorr(
    ref_feat: np.ndarray,
    tgt_feat: np.ndarray,
    min_overlap_frames: int,
    max_lag_frames: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact overlap-energy normalized cross-correlation:
    `cc[lag] = sum_n ref[n] * tgt[n - lag] / sqrt(E_ref * E_tgt)`.
    Returns `(lags, ncc_values)` for valid lags in `[-(len_tgt - min_ov), len_ref - min_ov]`.
    """
    lr = len(ref_feat)
    lt = len(tgt_feat)
    if lr < min_overlap_frames or lt < min_overlap_frames:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)

    n_fft = _next_pow2(lr + lt - 1)
    fr = np.fft.rfft(ref_feat.astype(np.float64), n=n_fft)
    ft = np.fft.rfft(tgt_feat.astype(np.float64), n=n_fft)
    raw_cc = np.fft.irfft(fr * np.conj(ft), n=n_fft)

    min_lag = -(lt - min_overlap_frames)
    max_lag = lr - min_overlap_frames
    if max_lag_frames is not None:
        min_lag = max(min_lag, -abs(int(max_lag_frames)))
        max_lag = min(max_lag, abs(int(max_lag_frames)))
    if min_lag > max_lag:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)

    lags = np.arange(min_lag, max_lag + 1, dtype=np.int64)
    cc_idx = np.mod(lags, n_fft)
    cc_vals = raw_cc[cc_idx]

    ps_ref = np.empty(lr + 1, dtype=np.float64)
    ps_ref[0] = 0.0
    np.cumsum(ref_feat.astype(np.float64) ** 2, out=ps_ref[1:])

    ps_tgt = np.empty(lt + 1, dtype=np.float64)
    ps_tgt[0] = 0.0
    np.cumsum(tgt_feat.astype(np.float64) ** 2, out=ps_tgt[1:])

    n_start = np.maximum(0, lags)
    n_end = np.minimum(lr, lt + lags)
    m_start = np.maximum(0, -lags)
    m_end = np.minimum(lt, lr - lags)

    e_ref = ps_ref[n_end] - ps_ref[n_start]
    e_tgt = ps_tgt[m_end] - ps_tgt[m_start]
    denom = np.sqrt(np.maximum(e_ref * e_tgt, 1e-12))
    ncc = (cc_vals / denom).astype(np.float32)
    return lags, ncc


def _parabolic_peak_offset(arr: np.ndarray, idx: int) -> float:
    """Quadratic sub-sample peak offset around `idx` in `[-0.5, 0.5]`."""
    if idx <= 0 or idx >= len(arr) - 1:
        return 0.0
    y0 = float(arr[idx - 1])
    y1 = float(arr[idx])
    y2 = float(arr[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (y0 - y2) / denom
    return float(max(-0.5, min(0.5, delta)))


def _compute_psr(values: np.ndarray, peak_val: float) -> float:
    """Peak-to-Sidelobe Ratio using robust MAD scale."""
    if len(values) < 8:
        return 0.0
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    scale = max(1e-9, mad * 1.4826)
    return float((peak_val - med) / scale)


def _gcc_phat_segment(
    ref_seg: np.ndarray,
    tgt_seg: np.ndarray,
    sr: int,
    max_lag_samples: int,
) -> Tuple[float, float, bool]:
    """
    Band-weighted GCC-PHAT on a segment pair.
    Returns `(delta_samples, psr, polarity_inverted)`.
    """
    n = max(len(ref_seg), len(tgt_seg))
    if n < 256:
        return 0.0, 0.0, False
    n_fft = _next_pow2(2 * n)
    fr = np.fft.rfft(ref_seg.astype(np.float64), n=n_fft)
    ft = np.fft.rfft(tgt_seg.astype(np.float64), n=n_fft)
    cross = fr * np.conj(ft)
    mag = np.abs(cross)
    max_mag = float(np.max(mag))
    if max_mag < 1e-12:
        return 0.0, 0.0, False

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    weights = _build_antivocal_weights(freqs)
    weights[freqs < 40.0] = 0.0

    phat = (weights * cross) / (mag + 1e-6 * max_mag)
    cc = np.fft.irfft(phat, n=n_fft)

    max_l = max(4, min(max_lag_samples, n_fft // 2 - 2))
    neg_part = cc[n_fft - max_l :]
    pos_part = cc[: max_l + 1]
    win = np.concatenate([neg_part, pos_part])
    abs_win = np.abs(win)

    peak_i = int(np.argmax(abs_win))
    peak_signed = float(win[peak_i])
    polarity_inverted = peak_signed < 0.0

    sub = _parabolic_peak_offset(abs_win, peak_i)
    delta = float(peak_i - max_l) + sub
    psr = _compute_psr(abs_win, float(abs_win[peak_i]))
    return delta, psr, polarity_inverted


def _highres_flux_segment(
    ref_seg: np.ndarray,
    tgt_seg: np.ndarray,
    sr: int,
    max_lag_ms: float,
) -> Tuple[float, float]:
    """
    Phase-incoherent high-resolution (2ms hop) anti-vocal Spectral Flux fallback.
    Returns `(delta_samples, psr)`.
    """
    hop = max(16, int(round(sr * 0.002)))  # 2ms hop
    n_fft = 512
    f_ref, b_ref = _extract_stft_features(ref_seg, sr, n_fft=n_fft, hop=hop, agc_sec=2.0)
    f_tgt, b_tgt = _extract_stft_features(tgt_seg, sr, n_fft=n_fft, hop=hop, agc_sec=2.0)
    if len(f_ref) < 20 or len(f_tgt) < 20:
        return 0.0, 0.0

    max_lag_f = max(4, int(round((max_lag_ms / 1000.0) * sr / hop)))
    min_ov = max(16, min(len(f_ref), len(f_tgt)) - max_lag_f - 2)
    lags, ncc_f = _overlap_normalized_xcorr(f_ref, f_tgt, min_ov, max_lag_frames=max_lag_f)
    _, ncc_b = _overlap_normalized_xcorr(b_ref, b_tgt, min_ov, max_lag_frames=max_lag_f)
    if len(lags) == 0:
        return 0.0, 0.0

    comb = 0.7 * ncc_f + 0.3 * ncc_b
    peak_i = int(np.argmax(comb))
    sub = _parabolic_peak_offset(comb, peak_i)
    lag_frames = float(lags[peak_i]) + sub
    delta_samples = lag_frames * float(hop)
    psr = _compute_psr(comb, float(comb[peak_i]))
    return delta_samples, psr


def _theil_sen_drift(times_sec: np.ndarray, offsets_ms: np.ndarray) -> Tuple[float, float]:
    """Robust Theil-Sen median slope -> `(slope_ms_per_sec, intercept_ms_at_t0)`."""
    n = len(times_sec)
    if n < 2:
        return 0.0, float(offsets_ms[0]) if n == 1 else 0.0
    slopes: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dt = float(times_sec[j] - times_sec[i])
            if abs(dt) >= 3.0:
                slopes.append(float(offsets_ms[j] - offsets_ms[i]) / dt)
    if not slopes:
        return 0.0, float(np.median(offsets_ms))
    slope = float(np.median(slopes))
    intercept = float(np.median(offsets_ms - slope * times_sec))
    return slope, intercept


def compute_rms_match_volume(
    ref_path: str | Path,
    target_path: str | Path,
    offset_ms: int = 0,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> float:
    """Computes recommended linear gain multiplier (`0.25..4.0`) for target to match ref RMS in overlap."""
    sr = 16000
    ref_mono, _, _ = _load_mono_and_side(ref_path, sr, use_side=False, cancel_cb=cancel_cb)
    tgt_mono, _, _ = _load_mono_and_side(target_path, sr, use_side=False, cancel_cb=cancel_cb)
    lag = int(round((offset_ms / 1000.0) * sr))
    n_start = max(0, lag)
    n_end = min(len(ref_mono), len(tgt_mono) + lag)
    if n_end - n_start < sr // 2:
        return 1.0
    r_slice = ref_mono[n_start:n_end]
    t_slice = tgt_mono[n_start - lag : n_end - lag]
    rms_r = float(np.sqrt(np.mean(r_slice * r_slice) + 1e-12))
    rms_t = float(np.sqrt(np.mean(t_slice * t_slice) + 1e-12))
    if rms_t < 1e-6:
        return 1.0
    return float(max(0.25, min(4.0, rms_r / rms_t)))


def align_audio_tracks(
    reference_path: str | Path,
    target_path: str | Path,
    options: Optional[AudioAlignOptions] = None,
    *,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> AudioAlignResult:
    """
    4-Stage Hybrid Master <-> Minus-One Audio Alignment Engine.

    Sign convention:
    Applying `result.offset_ms` to Target places Target at `offset_ms` on Reference's timeline
    (positive = Target starts later on timeline; negative = Target front is trimmed).
    """
    opts = options or AudioAlignOptions()
    sr = int(opts.working_sr)
    warnings: List[str] = []

    if progress_cb:
        progress_cb(5, "Decoding & conditioning audio...")
    ref_mono, ref_side, _ = _load_mono_and_side(
        reference_path, sr, use_side=opts.use_side_channel, cancel_cb=cancel_cb
    )
    check_cancel(cancel_cb)
    tgt_mono, tgt_side, _ = _load_mono_and_side(
        target_path, sr, use_side=opts.use_side_channel, cancel_cb=cancel_cb
    )
    check_cancel(cancel_cb)

    if len(ref_mono) < sr or len(tgt_mono) < sr:
        raise ValueError("Audio tracks are too short for waveform alignment (< 1 second)")

    proxy_mono: Optional[np.ndarray] = None
    if opts.proxy_instrumental_path and Path(opts.proxy_instrumental_path).is_file():
        try:
            pm, _, _ = _load_mono_and_side(
                opts.proxy_instrumental_path, sr, use_side=False, cancel_cb=cancel_cb
            )
            if len(pm) >= sr:
                proxy_mono = pm
        except Exception:
            proxy_mono = None

    if progress_cb:
        progress_cb(25, "Stage 1: Global anti-vocal spectral search...")

    # Stage 1: Global Coarse Search (16ms hop STFT)
    coarse_nfft = 1024
    coarse_hop = 256  # 16ms at 16kHz
    ref_flux, ref_bass = _extract_stft_features(ref_mono, sr, coarse_nfft, coarse_hop)
    tgt_flux, tgt_bass = _extract_stft_features(tgt_mono, sr, coarse_nfft, coarse_hop)
    check_cancel(cancel_cb)

    min_frames = min(len(ref_flux), len(tgt_flux))
    min_ov_frames = max(
        max(12, int(round(1.5 * sr / coarse_hop))),
        min(int(round(15.0 * sr / coarse_hop)), int(round(0.40 * min_frames))),
    )
    min_ov_frames = min(min_ov_frames, max(8, min_frames - 4))
    max_lag_f = (
        int(round((opts.max_offset_sec * sr) / coarse_hop))
        if opts.max_offset_sec is not None
        else None
    )

    lags_f, ncc_flux = _overlap_normalized_xcorr(
        ref_flux, tgt_flux, min_ov_frames, max_lag_frames=max_lag_f
    )
    _, ncc_bass = _overlap_normalized_xcorr(
        ref_bass, tgt_bass, min_ov_frames, max_lag_frames=max_lag_f
    )
    if len(lags_f) == 0:
        raise ValueError("No sufficient audio overlap found between tracks")

    has_both_side = ref_side is not None and tgt_side is not None
    if has_both_side:
        r_s_flux, _ = _extract_stft_features(ref_side, sr, coarse_nfft, coarse_hop)  # type: ignore[arg-type]
        t_s_flux, _ = _extract_stft_features(tgt_side, sr, coarse_nfft, coarse_hop)  # type: ignore[arg-type]
        _, ncc_side = _overlap_normalized_xcorr(
            r_s_flux, t_s_flux, min_ov_frames, max_lag_frames=max_lag_f
        )
        coarse_score = 0.55 * ncc_flux + 0.25 * ncc_bass + 0.20 * ncc_side
    else:
        coarse_score = 0.70 * ncc_flux + 0.30 * ncc_bass

    if proxy_mono is not None:
        p_flux, _ = _extract_stft_features(proxy_mono, sr, coarse_nfft, coarse_hop)
        p_lags, ncc_proxy = _overlap_normalized_xcorr(
            p_flux, tgt_flux, min_ov_frames, max_lag_frames=max_lag_f
        )
        if len(p_lags) == len(lags_f):
            coarse_score = 0.60 * coarse_score + 0.40 * ncc_proxy

    # Extract Top-5 separated coarse lag candidates (min separation >= 200ms)
    sep_frames = max(1, int(round(0.20 * sr / coarse_hop)))
    order = np.argsort(coarse_score)[::-1]
    candidates: List[Tuple[int, float, float]] = []
    for idx in order:
        lag_f = int(lags_f[idx])
        if all(abs(lag_f - c[0]) >= sep_frames for c in candidates):
            sc = float(coarse_score[idx])
            psr = _compute_psr(coarse_score, sc)
            candidates.append((lag_f, sc, psr))
            if len(candidates) >= 5:
                break

    best_coarse_psr = candidates[0][2] if candidates else 0.0
    eval_cands = candidates[:1] if best_coarse_psr >= 14.0 else candidates[:3]

    if progress_cb:
        progress_cb(55, "Stage 2: Sub-ms GCC-PHAT multi-segment refinement...")

    # Stage 2: Multi-Segment Sub-ms Refinement
    fine_win_samp = max(64, int(round((opts.fine_window_ms / 1000.0) * sr)))
    best_cand_eval: Optional[dict] = None

    for cand_lag_f, cand_sc, cand_psr in eval_cands:
        check_cancel(cancel_cb)
        cand_lag_samp = cand_lag_f * coarse_hop
        ov_start = max(0, cand_lag_samp)
        ov_end = min(len(ref_mono), len(tgt_mono) + cand_lag_samp)
        ov_len = ov_end - ov_start
        if ov_len < int(1.0 * sr):
            continue

        seg_len = min(int(round(opts.segment_sec * sr)), max(int(1.2 * sr), ov_len // 4))
        n_segs = min(opts.num_segments, max(1, ov_len // max(1, seg_len)))
        if n_segs == 1:
            centers = [ov_start + ov_len // 2]
        else:
            margin = seg_len // 2
            usable_start = ov_start + margin
            usable_end = ov_end - margin
            if usable_end <= usable_start:
                centers = [ov_start + ov_len // 2]
            else:
                centers = [
                    int(round(usable_start + (i / (n_segs - 1)) * (usable_end - usable_start)))
                    for i in range(n_segs)
                ]

        phat_segments: List[SegmentAlignResult] = []
        flux_segments: List[SegmentAlignResult] = []
        phat_psrs: List[float] = []
        flux_psrs: List[float] = []

        for c_ref in centers:
            check_cancel(cancel_cb)
            s0 = max(0, c_ref - seg_len // 2)
            s1 = min(len(ref_mono), s0 + seg_len)
            t0 = s0 - cand_lag_samp
            t1 = s1 - cand_lag_samp
            if t0 < 0:
                shift = -t0
                s0 += shift
                t0 = 0
            if t1 > len(tgt_mono):
                trim = t1 - len(tgt_mono)
                s1 -= trim
                t1 = len(tgt_mono)
            if s1 - s0 < int(0.8 * sr):
                continue

            r_seg = ref_mono[s0:s1]
            t_seg = tgt_mono[t0:t1]
            d_mono, psr_mono, inv_mono = _gcc_phat_segment(r_seg, t_seg, sr, fine_win_samp)

            chosen_d, chosen_psr, chosen_inv = d_mono, psr_mono, inv_mono
            method_tag = "gcc_phat_multiband"

            if has_both_side and ref_side is not None and tgt_side is not None:
                d_side, psr_side, inv_side = _gcc_phat_segment(
                    ref_side[s0:s1], tgt_side[t0:t1], sr, fine_win_samp
                )
                if psr_side > chosen_psr * 0.92:
                    chosen_d, chosen_psr, chosen_inv = d_side, psr_side, inv_side
                    method_tag = "gcc_phat_stereo_side"

            total_lag_ms = ((cand_lag_samp + chosen_d) / float(sr)) * 1000.0
            phat_psrs.append(chosen_psr)
            phat_segments.append(
                SegmentAlignResult(
                    time_ms=int(round((s0 / float(sr)) * 1000.0)),
                    offset_ms=float(total_lag_ms),
                    score=float(chosen_psr),
                    polarity_inverted=bool(chosen_inv),
                    method=method_tag,
                )
            )

            # Always prepare high-res spectral flux fallback if PHAT coherence is low
            d_flux, psr_flux = _highres_flux_segment(
                r_seg, t_seg, sr, opts.fine_window_ms
            )
            flux_psrs.append(psr_flux)
            flux_segments.append(
                SegmentAlignResult(
                    time_ms=int(round((s0 / float(sr)) * 1000.0)),
                    offset_ms=float(((cand_lag_samp + d_flux) / float(sr)) * 1000.0),
                    score=float(psr_flux),
                    polarity_inverted=False,
                    method="spectral_flux_highres",
                )
            )

        if not phat_segments:
            continue

        med_phat_psr = float(np.median(phat_psrs))
        phat_offs = np.array([s.offset_ms for s in phat_segments], dtype=np.float64)
        phat_med_off = float(np.median(phat_offs))
        phat_spread = float(np.median(np.abs(phat_offs - phat_med_off)))

        use_flux_fallback = med_phat_psr < 6.0 or (phat_spread > 8.0 and med_phat_psr < 10.0)
        if use_flux_fallback and flux_segments:
            flux_offs = np.array([s.offset_ms for s in flux_segments], dtype=np.float64)
            flux_med_off = float(np.median(flux_offs))
            flux_spread = float(np.median(np.abs(flux_offs - flux_med_off)))
            if flux_spread < phat_spread or med_phat_psr < 5.0:
                chosen_segs = flux_segments
                chosen_psr_med = float(np.median(flux_psrs))
                chosen_method = "spectral_flux_highres"
            else:
                chosen_segs = phat_segments
                chosen_psr_med = med_phat_psr
                chosen_method = max(
                    {s.method for s in phat_segments},
                    key=lambda m: sum(1 for s in phat_segments if s.method == m),
                )
        else:
            chosen_segs = phat_segments
            chosen_psr_med = med_phat_psr
            chosen_method = max(
                {s.method for s in phat_segments},
                key=lambda m: sum(1 for s in phat_segments if s.method == m),
            )

        # Rank candidate by combined coarse quality + segment consensus + fine PSR
        offs = np.array([s.offset_ms for s in chosen_segs], dtype=np.float64)
        med_off = float(np.median(offs))
        inliers = [s for s in chosen_segs if abs(s.offset_ms - med_off) <= 8.0]
        inlier_ratio = len(inliers) / max(1, len(chosen_segs))
        rank_score = cand_psr * 0.4 + chosen_psr_med * 0.4 + inlier_ratio * 20.0
        if best_cand_eval is None or rank_score > best_cand_eval["rank_score"]:
            best_cand_eval = {
                "rank_score": rank_score,
                "cand_sc": cand_sc,
                "cand_psr": cand_psr,
                "segs": chosen_segs,
                "fine_psr": chosen_psr_med,
                "method": chosen_method,
                "ov_len_ms": (ov_len / float(sr)) * 1000.0,
            }

    if best_cand_eval is None:
        raise ValueError("Alignment failed: could not refine overlap segments")

    if progress_cb:
        progress_cb(85, "Stage 3: Consensus voting & drift analysis...")

    segs: List[SegmentAlignResult] = best_cand_eval["segs"]
    offs_arr = np.array([s.offset_ms for s in segs], dtype=np.float64)
    times_arr = np.array([s.time_ms / 1000.0 for s in segs], dtype=np.float64)
    med_off = float(np.median(offs_arr))

    # Stage 3: Consensus & Drift
    slope_ms_per_s = 0.0
    drift_ppm = 0.0
    total_drift_ms = 0.0
    if opts.detect_drift and len(segs) >= 3:
        # First pass inliers around rough trend or median (tolerance 35ms to tolerate drift up to ~2000ppm)
        rough_inliers = np.abs(offs_arr - med_off) <= 45.0
        if np.count_nonzero(rough_inliers) >= 3:
            slope_ms_per_s, intercept_ms = _theil_sen_drift(
                times_arr[rough_inliers], offs_arr[rough_inliers]
            )
            residuals = np.abs(offs_arr - (intercept_ms + slope_ms_per_s * times_arr))
            tight_inliers = residuals <= 6.0
            if np.count_nonzero(tight_inliers) >= 3:
                slope_ms_per_s, intercept_ms = _theil_sen_drift(
                    times_arr[tight_inliers], offs_arr[tight_inliers]
                )
                inlier_mask = tight_inliers
            else:
                inlier_mask = rough_inliers
            drift_ppm = slope_ms_per_s * 1000.0
            ov_sec = float(best_cand_eval["ov_len_ms"]) / 1000.0
            total_drift_ms = slope_ms_per_s * ov_sec
            # Align cleanly at median timeline point if drift is small, or start of overlap if drift significant
            if abs(total_drift_ms) > 15.0:
                final_offset_ms = float(intercept_ms + slope_ms_per_s * float(times_arr[inlier_mask][0]))
            else:
                final_offset_ms = float(np.median(offs_arr[inlier_mask]))
        else:
            inlier_mask = np.abs(offs_arr - med_off) <= 8.0
            final_offset_ms = med_off
    else:
        inlier_mask = np.abs(offs_arr - med_off) <= 8.0
        if np.count_nonzero(inlier_mask) >= 1:
            final_offset_ms = float(np.median(offs_arr[inlier_mask]))
        else:
            final_offset_ms = med_off

    inlier_segs = [s for s, ok in zip(segs, inlier_mask) if ok] or segs
    inv_votes = sum(1 for s in inlier_segs if s.polarity_inverted)
    polarity_inverted = inv_votes > len(inlier_segs) / 2.0

    # Stage 4: Confidence calibration
    inlier_ratio = len(inlier_segs) / max(1, len(segs))
    psr_norm = min(1.0, max(0.0, (float(best_cand_eval["fine_psr"]) - 3.5) / 14.0))
    coarse_norm = min(1.0, max(0.0, (float(best_cand_eval["cand_psr"]) - 3.0) / 10.0))
    ncc_norm = min(1.0, max(0.0, float(best_cand_eval["cand_sc"]) / 0.35))
    confidence = float(
        max(0.0, min(0.99, 0.45 * psr_norm + 0.30 * inlier_ratio + 0.15 * coarse_norm + 0.10 * ncc_norm))
    )

    if abs(total_drift_ms) > 15.0:
        warnings.append(
            f"Detected clock/speed drift: {drift_ppm:+.1f} ppm ({total_drift_ms:+.1f} ms across overlap)"
        )
    if polarity_inverted:
        warnings.append("Detected 180 deg polarity inversion between tracks")
    if confidence < 0.55:
        warnings.append("Low alignment confidence — tracks may differ significantly in arrangement")

    # B3: RMS gain ratio over overlapping region + Stage 2b: 44.1 kHz sample-exact refinement
    cancel_db: Optional[float] = None
    overlap_corr_44k: Optional[float] = None
    if abs(total_drift_ms) <= 15.0 and confidence >= 0.40:
        if progress_cb:
            progress_cb(92, "Stage 2b: 44.1kHz sample-exact refinement...")
        try:
            ref_44k = _refine_native_44k_samples(
                reference_path,
                target_path,
                final_offset_ms,
                use_side=opts.use_side_channel,
                cancel_cb=cancel_cb,
            )
        except Exception:
            ref_44k = None
        if ref_44k is not None:
            best_lag_44k, refined_ms, refined_inv, corr_44k, c_db = ref_44k
            lag_44k = best_lag_44k
            final_offset_ms = refined_ms
            offset_ms_int = int(round(final_offset_ms))
            overlap_corr_44k = corr_44k
            cancel_db = c_db
            if corr_44k > 0.70:
                polarity_inverted = refined_inv
        else:
            offset_ms_int = int(round(final_offset_ms))
            lag_44k = int(round((final_offset_ms / 1000.0) * 44100.0))
    else:
        offset_ms_int = int(round(final_offset_ms))
        lag_44k = int(round((final_offset_ms / 1000.0) * 44100.0))

    lag_w = int(round((final_offset_ms / 1000.0) * sr))
    n0, n1 = max(0, lag_w), min(len(ref_mono), len(tgt_mono) + lag_w)
    rms_ratio = 1.0
    if n1 - n0 >= sr // 2:
        rms_r = float(np.sqrt(np.mean(ref_mono[n0:n1] ** 2) + 1e-12))
        rms_t = float(np.sqrt(np.mean(tgt_mono[n0 - lag_w : n1 - lag_w] ** 2) + 1e-12))
        if rms_t > 1e-6:
            rms_ratio = float(max(0.25, min(4.0, rms_r / rms_t)))

    if progress_cb:
        progress_cb(100, "Alignment complete")

    return AudioAlignResult(
        offset_ms=float(final_offset_ms),
        offset_ms_int=offset_ms_int,
        offset_samples_at_44100=lag_44k,
        confidence=confidence,
        method_used=str(best_cand_eval["method"]),
        polarity_inverted=polarity_inverted,
        drift_ppm=float(drift_ppm),
        total_drift_ms=float(total_drift_ms),
        rms_gain_ratio=rms_ratio,
        cancel_db=cancel_db,
        overlap_corr_44k=overlap_corr_44k,
        segment_results=segs,
        warnings=warnings,
    )


def _load_stereo_44k_pair(
    media_path: str | Path,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> np.ndarray:
    """Loads any audio/video asset as `(N, 2)` float32 stereo PCM at 44100 Hz."""
    wav_path = ensure_processable_wav(media_path, cancel_cb=cancel_cb)
    check_cancel(cancel_cb)
    data, orig_sr = sf.read(str(wav_path), always_2d=True, dtype="float32")
    if data.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if int(orig_sr) != 44100:
        data = _resample_audio(data, int(orig_sr), 44100)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data, dtype=np.float32)


def _refine_native_44k_samples(
    ref_path: str | Path,
    tgt_path: str | Path,
    init_offset_ms: float,
    *,
    use_side: bool = True,
    search_window_ms: float = 6.0,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> Optional[Tuple[int, float, bool, float, float]]:
    """
    Stage 2b: Native 44.1 kHz sample-exact refinement around `init_offset_ms`.
    Returns `(best_lag_44k, refined_offset_ms, polarity_inverted, overlap_corr_44k, cancel_db)`
    or `None` if overlap is insufficient or correlation is incoherent.
    """
    sr = 44100
    ref_st = _load_stereo_44k_pair(ref_path, cancel_cb=cancel_cb)
    tgt_st = _load_stereo_44k_pair(tgt_path, cancel_cb=cancel_cb)
    if len(ref_st) < sr or len(tgt_st) < sr:
        return None

    init_lag = int(round((float(init_offset_ms) / 1000.0) * sr))
    ov_s = max(0, init_lag)
    ov_e = min(len(ref_st), len(tgt_st) + init_lag)
    ov_len = ov_e - ov_s
    if ov_len < int(1.0 * sr):
        return None

    seg_len = min(int(4.0 * sr), max(int(1.0 * sr), ov_len // 2))
    n_cands = min(5, max(1, ov_len // max(1, seg_len)))
    if n_cands == 1:
        centers = [ov_s + ov_len // 2]
    else:
        margin = seg_len // 2 + int(0.02 * sr)
        u0 = ov_s + margin
        u1 = ov_e - margin
        if u1 <= u0:
            centers = [ov_s + ov_len // 2]
        else:
            centers = [int(round(u0 + (i / (n_cands - 1)) * (u1 - u0))) for i in range(n_cands)]

    # Score candidate segments by RMS energy, preserving up to 3 active regions
    scored_segs: List[Tuple[float, int, int, int]] = []
    max_lag_samp = max(16, int(round((search_window_ms / 1000.0) * sr)))
    pad_guard = max_lag_samp + 16
    for c_ref in centers:
        check_cancel(cancel_cb)
        s0 = max(pad_guard, c_ref - seg_len // 2)
        s1 = min(len(ref_st) - pad_guard, s0 + seg_len)
        t0 = s0 - init_lag
        t1 = s1 - init_lag
        if t0 < pad_guard:
            shift = pad_guard - t0
            s0 += shift
            t0 += shift
        if t1 > len(tgt_st) - pad_guard:
            trim = t1 - (len(tgt_st) - pad_guard)
            s1 -= trim
            t1 -= trim
        if s1 - s0 < int(0.8 * sr):
            continue
        rms_t = float(np.sqrt(np.mean(tgt_st[t0:t1] ** 2) + 1e-12))
        if rms_t > 1e-4:
            scored_segs.append((rms_t, c_ref, s0, s1))

    if not scored_segs:
        return None
    # Keep top 3 by RMS energy while retaining edge segments if close in energy
    scored_segs.sort(key=lambda x: x[0], reverse=True)
    selected = scored_segs[:3]

    lag_votes: List[int] = []
    inv_votes = 0
    for _rms_t, _c_ref, s0, s1 in selected:
        check_cancel(cancel_cb)
        t0 = s0 - init_lag
        t1 = s1 - init_lag
        r_blk = ref_st[s0:s1]
        t_blk = tgt_st[t0:t1]
        r_mono = 0.5 * (r_blk[:, 0] + r_blk[:, 1])
        t_mono = 0.5 * (t_blk[:, 0] + t_blk[:, 1])
        r_side = 0.5 * (r_blk[:, 0] - r_blk[:, 1])
        t_side = 0.5 * (t_blk[:, 0] - t_blk[:, 1])

        d_m, psr_m, _ = _gcc_phat_segment(r_mono, t_mono, sr, max_lag_samp)
        cand_d = d_m
        if use_side:
            s_rms_r = float(np.sqrt(np.mean(r_side * r_side) + 1e-12))
            s_rms_t = float(np.sqrt(np.mean(t_side * t_side) + 1e-12))
            if s_rms_r > 1e-4 and s_rms_t > 1e-4:
                d_s, psr_s, _ = _gcc_phat_segment(r_side, t_side, sr, max_lag_samp)
                if psr_s > psr_m * 0.85:
                    cand_d = d_s

        # Direct integer-sample time-domain correlation sweep (+/- 8 samples around PHAT peak)
        center_d = int(round(cand_d))
        best_d = center_d
        best_abs_c = -1.0
        best_signed_c = 0.0
        for d in range(center_d - 8, center_d + 9):
            rs0 = s0 + d
            rs1 = s1 + d
            if rs0 < 0 or rs1 > len(ref_st):
                continue
            r_cand = ref_st[rs0:rs1]
            # Combined L/R stereo dot-product correlation (maximizes phase alignment cleanly)
            num = float(np.sum(r_cand * t_blk))
            den = float(np.sqrt(np.sum(r_cand * r_cand) * np.sum(t_blk * t_blk) + 1e-12))
            c = num / max(den, 1e-12)
            if abs(c) > best_abs_c:
                best_abs_c = abs(c)
                best_signed_c = c
                best_d = d
        if best_abs_c >= 0.15:
            lag_votes.append(init_lag + best_d)
            if best_signed_c < 0.0:
                inv_votes += 1

    if not lag_votes:
        return None

    best_lag = int(round(float(np.median(lag_votes))))
    polarity_inv = inv_votes > (len(lag_votes) / 2.0)
    sign = -1.0 if polarity_inv else 1.0

    # Evaluate real stereo correlation & phase-cancellation dB at locked sample lag across selected segments
    best_corr = -1.0
    best_cancel_db = 0.0
    # Also include first/last non-silent centers if not already in selected so instrumental intro/outro is measured
    eval_centers = [x[1] for x in selected]
    for _rms, c_ref, _s0, _s1 in scored_segs:
        if c_ref not in eval_centers:
            eval_centers.append(c_ref)

    for c_ref in eval_centers:
        s0 = max(0, c_ref - seg_len // 2)
        s1 = min(len(ref_st), s0 + seg_len)
        t0 = s0 - best_lag
        t1 = s1 - best_lag
        if t0 < 0:
            shift = -t0
            s0 += shift
            t0 = 0
        if t1 > len(tgt_st):
            trim = t1 - len(tgt_st)
            s1 -= trim
            t1 = len(tgt_st)
        if s1 - s0 < int(0.5 * sr):
            continue
        r_blk = ref_st[s0:s1]
        t_blk = tgt_st[t0:t1]
        num = float(np.sum(r_blk * (sign * t_blk)))
        den = float(np.sqrt(np.sum(r_blk * r_blk) * np.sum(t_blk * t_blk) + 1e-12))
        corr = num / max(den, 1e-12)
        ref_rms = float(np.sqrt(np.mean(r_blk * r_blk) + 1e-12))
        diff_rms = float(np.sqrt(np.mean((r_blk - sign * t_blk) ** 2) + 1e-12))
        cancel_db = 20.0 * math.log10(max(1e-6, diff_rms / max(1e-6, ref_rms)))
        if corr > best_corr:
            best_corr = corr
        if cancel_db < best_cancel_db or best_corr == corr:
            if len(eval_centers) == 1 or cancel_db < best_cancel_db:
                best_cancel_db = cancel_db

    if best_corr < 0.15:
        return None
    refined_ms = (best_lag / float(sr)) * 1000.0
    return best_lag, refined_ms, polarity_inv, float(best_corr), float(best_cancel_db)


def render_aligned_wav(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    offset_ms: int = 0,
    offset_samples_44100: Optional[int] = None,
    target_duration_ms: Optional[int] = None,
    invert_phase: bool = False,
    volume: float = 1.0,
    drift_ppm: float = 0.0,
    target_sr: int = 44100,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> Path:
    """
    Renders a drifted/offset/gain/phase-adjusted WAV file on disk.
    Used for B1 clock-drift compensation and aligned audio rendering.
    """
    wav_in = ensure_processable_wav(src_path, cancel_cb=cancel_cb)
    check_cancel(cancel_cb)
    data, orig_sr = sf.read(str(wav_in), always_2d=True, dtype="float32")
    if int(orig_sr) != int(target_sr):
        data = _resample_audio(data, int(orig_sr), int(target_sr))

    # B1: Apply drift compensation (`drift_ppm > 0` means target lag increases over time,
    # i.e. target is playing slightly too slow or too fast; remember `offset_ms(t) = offset_0 + slope * t`:
    # if `offset_ms(t)` increases over time, target needs to be shifted later as time increases,
    # meaning target was running too FAST and must be stretched by factor `1 + slope_s_per_s`!)
    if abs(drift_ppm) > 5.0 and data.shape[0] > target_sr:
        stretch_factor = 1.0 + (drift_ppm * 1e-6)
        stretch_factor = max(0.95, min(1.05, stretch_factor))
        n_in = data.shape[0]
        n_out = max(1, int(round(n_in * stretch_factor)))
        # High-precision cubic interpolation per channel for fractional ppm stretching
        x_old = np.linspace(0.0, float(n_in - 1), n_in, dtype=np.float64)
        x_new = np.linspace(0.0, float(n_in - 1), n_out, dtype=np.float64)
        from scipy.interpolate import CubicSpline

        stretched = np.empty((n_out, data.shape[1]), dtype=np.float32)
        for ch in range(data.shape[1]):
            check_cancel(cancel_cb)
            cs = CubicSpline(x_old, data[:, ch].astype(np.float64))
            stretched[:, ch] = cs(x_new).astype(np.float32)
        data = stretched

    # Apply exact sample offset when supplied, otherwise millisecond offset
    if offset_samples_44100 is not None:
        shift_samples = int(round(int(offset_samples_44100) * (float(target_sr) / 44100.0)))
    else:
        shift_samples = int(round((offset_ms / 1000.0) * target_sr))
    if shift_samples > 0:
        pad = np.zeros((shift_samples, data.shape[1]), dtype=np.float32)
        data = np.vstack([pad, data])
    elif shift_samples < 0:
        cut = min(data.shape[0], -shift_samples)
        data = data[cut:, :]

    if target_duration_ms is not None and target_duration_ms > 0:
        target_n = max(1, int(round((target_duration_ms / 1000.0) * target_sr)))
        if data.shape[0] < target_n:
            tail = np.zeros((target_n - data.shape[0], data.shape[1]), dtype=np.float32)
            data = np.vstack([data, tail])
        elif data.shape[0] > target_n:
            data = data[:target_n, :]

    if invert_phase:
        data = -data
    if abs(float(volume) - 1.0) > 1e-4:
        data = data * float(volume)
    data = np.clip(data, -1.0, 1.0)

    out_p = Path(dst_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), data, int(target_sr), subtype="PCM_16")
    return out_p
