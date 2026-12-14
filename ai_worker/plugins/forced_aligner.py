from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import soundfile as sf
from scipy import signal

from ai_worker.g2p_polyglot import G2PToken, tokenize_and_g2p
from ai_worker.hardware_probe import HardwareCapabilities
from ai_worker.model_manager import ModelManager
from ai_worker.onnx_runtime_host import ONNXSessionHost, PipelineCancelledError
from ai_worker.plugins.base import AlignedLine, AlignedToken

try:
    import karaoke_pybridge  # type: ignore
except ImportError:
    karaoke_pybridge = None


class ZeroMutationForcedAligner:
    """
    Zero-Mutation Constrained Forced Aligner.
    Guarantees 100% character preservation of user-supplied official TXT lyrics while
    aligning Mandarin (zh), Cantonese (yue), Malay (ms), and English (en) tokens to the vocal stem.
    """

    PRIMARY_MODEL_ID = "mms-fa-300m-onnx"
    SINGING_MODEL_ID = "sofa-singing-aligner"

    def __init__(self, model_manager: ModelManager, hw: HardwareCapabilities) -> None:
        self.model_manager = model_manager
        self.hw = hw
        self._session_host = ONNXSessionHost(hw)
        self._global_session_host = ONNXSessionHost(hw)
        self._ort_session = None
        self.last_backend_used: str = "unloaded"

    def plugin_info(self) -> dict:
        return {
            "name": "Zero-Mutation Constrained Forced Aligner (MMS-FA / SOFA / Acoustic-DP)",
            "primary_model_installed": self.model_manager.is_installed(self.PRIMARY_MODEL_ID),
            "singing_model_installed": self.model_manager.is_installed(self.SINGING_MODEL_ID),
            "backend": self.last_backend_used,
            "languages": ["zh", "yue", "ms", "en"],
        }

    def unload_models(self) -> None:
        """Releases primary and global alignment ONNX/KS sessions to reclaim RAM and VRAM."""
        self._session_host.unload()
        self._global_session_host.unload()
        self._ort_session = None

    def load_model(
        self,
        device: str = "auto",
        compute_type: str = "float16",
        engine_preference: str = "auto",
        language_hint: Optional[str] = None,
    ) -> None:
        if engine_preference == "mms_fa":
            order = (self.PRIMARY_MODEL_ID, self.SINGING_MODEL_ID)
        elif engine_preference == "sofa":
            order = (self.SINGING_MODEL_ID, self.PRIMARY_MODEL_ID)
        elif language_hint == "ms":
            # MMS-FA 1130-language acoustic model handles Malay phonology natively
            order = (self.PRIMARY_MODEL_ID, self.SINGING_MODEL_ID)
        else:
            order = (self.SINGING_MODEL_ID, self.PRIMARY_MODEL_ID)

        for mid in order:
            entry = self.model_manager.get_entry_file(mid)
            if self._session_host.load(
                entry,
                model_type="ctc_aligner",
                device=device,
                compute_type=compute_type,
            ):
                self._ort_session = self._session_host._ort_session
                self.last_backend_used = f"{mid}:{self._session_host.backend_name}"
                return
        self._ort_session = None
        self.last_backend_used = "acoustic_onset_dp"

    def align_lyrics(
        self,
        vocal_audio_path: str | Path,
        raw_lyrics_lines: List[str],
        language_hint: Optional[str] = None,
        roles: Optional[List[str]] = None,
        translations: Optional[List[Optional[str]]] = None,
        enable_tail_extension: bool = True,
        line_windows: Optional[List[tuple[int, int]]] = None,
        engine_preference: str = "auto",
        granularity: str = "cjk_char_en_word",
        auto_link_line: bool = True,
        auto_link_max_silence_ms: int = 1500,
        progress_cb: Any = None,
        cancel_cb: Any = None,
        log_cb: Any = None,
    ) -> List[AlignedLine]:
        """
        Aligns `raw_lyrics_lines` to `vocal_audio_path`.
        Strict invariant: `''.join(t.text for t in aligned_line.tokens) == raw_line` for every line.
        When `line_windows` (e.g. from imported LRC/SRT timestamps) are supplied, each line
        stays anchored within its cue window while refining word/character onset & tail timing.
        """
        samples, sr = sf.read(str(vocal_audio_path), always_2d=False, dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)

        # Resample to 16 kHz for uniform 10ms acoustic analysis
        target_sr = 16000
        if sr != target_sr and len(samples) > 0:
            g = np.gcd(sr, target_sr)
            samples = signal.resample_poly(samples, target_sr // g, sr // g).astype(np.float32)
            sr = target_sr

        frame_ms = 10
        hop = (sr * frame_ms) // 1000
        duration_ms = int(round((len(samples) / sr) * 1000.0))

        # Vocal-band envelope (180Hz-4000Hz) rejects sub-bass kick & hi-hat bleed in full-song mixes
        vocal_samples = self._bandpass_vocal(samples, sr)
        if karaoke_pybridge is not None:
            raw_rms = np.asarray(
                karaoke_pybridge.compute_rms_envelope(samples.tolist(), sr, frame_ms),
                dtype=np.float32,
            )
            band_rms = np.asarray(
                karaoke_pybridge.compute_rms_envelope(vocal_samples.tolist(), sr, frame_ms),
                dtype=np.float32,
            )
        else:
            raw_rms = self._numpy_rms_envelope(samples, hop)
            band_rms = self._numpy_rms_envelope(vocal_samples, hop)

        n_rms = min(len(raw_rms), len(band_rms))
        if n_rms > 0:
            rms_frames = (0.70 * band_rms[:n_rms] + 0.30 * raw_rms[:n_rms]).astype(np.float32)
        else:
            rms_frames = np.zeros(max(1, duration_ms // frame_ms), dtype=np.float32)

        flux_frames = self._compute_vocal_onset_flux(samples, sr, hop, len(rms_frames))
        noise_floor = float(max(1e-4, np.percentile(rms_frames, 15)))
        peak_rms = float(max(noise_floor * 2.0, np.percentile(rms_frames, 95)))

        # Prepare non-empty lyric lines while keeping index mapping
        non_empty_lines = [(i, line) for i, line in enumerate(raw_lyrics_lines) if line.strip()]
        if not non_empty_lines:
            return []

        tokenized_lines: List[tuple[int, str, List[G2PToken]]] = [
            (orig_idx, line, tokenize_and_g2p(line, language_hint=language_hint))
            for orig_idx, line in non_empty_lines
        ]

        if cancel_cb is not None and cancel_cb():
            raise PipelineCancelledError("Forced alignment cancelled by user")

        # Align tokens inside each line window via neural CTC Viterbi (when loaded)
        # or onset-aware constrained dynamic programming fallback.
        self.load_model(engine_preference=engine_preference, language_hint=language_hint)
        if self._session_host.last_provider_warning and log_cb is not None:
            log_cb(f"[ForcedAligner] {self._session_host.last_provider_warning}")
        if log_cb is not None:
            log_cb(f"[ForcedAligner] Selected backend: {self.last_backend_used} (lines={len(tokenized_lines)})")
        ctc_log_probs: Optional[np.ndarray] = None
        song_vocab_lp: Optional[np.ndarray] = None
        song_boundary_probs: Optional[np.ndarray] = None
        emission_step_ms: Optional[float] = None
        use_vocab_ctc = self._session_host.has_ctc_vocab

        def _emit_align_progress(units: int) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(max(0, min(1000, int(units))), 1000)
                except Exception:
                    pass

        _emit_align_progress(20)

        if use_vocab_ctc and tokenized_lines:
            extracted = self._session_host.extract_song_ctc_emissions(
                samples,
                chunk_sec=30.0,
                context_sec=2.0,
                progress_cb=lambda cur, tot: _emit_align_progress(20 + int(280 * (cur / max(1, tot)))),
                cancel_cb=cancel_cb,
                log_cb=log_cb,
            )
            if extracted is not None:
                song_vocab_lp, song_boundary_probs, emission_step_ms = extracted
        elif self._session_host.is_loaded and not use_vocab_ctc and tokenized_lines:
            try:
                max_toks = max(1, max(len(toks) for _, _, toks in tokenized_lines))
                ctc_log_probs = self._session_host.run_ctc_emission_posteriors(
                    samples,
                    n_tokens=max_toks,
                    frame_ms=frame_ms,
                )
            except Exception:
                ctc_log_probs = None
                self.last_backend_used = "acoustic_onset_dp"
        _emit_align_progress(320)

        # Resolve per-line acoustic windows AFTER neural CTC extraction:
        # 1) When LRC/SRT cue anchors exist: auto-calibrate global offset via cross-correlation & refine widely
        # 2) When Plain TXT (no timestamps): run Global CTC line localization (preferring MMS-FA globally)
        # 3) Fallback to RMS vocal-island heuristics only when no neural CTC vocab model is loaded
        has_valid_anchors = False
        valid_anchors: List[tuple[int, int]] = []
        if line_windows is not None and len(line_windows) > 0:
            raw_anchors: List[Optional[tuple[int, int]]] = [
                line_windows[orig_idx] if orig_idx < len(line_windows) else None
                for orig_idx, _, _ in tokenized_lines
            ]
            if all(a is not None for a in raw_anchors):
                has_valid_anchors = True
                valid_anchors = [(int(a[0]), int(a[1])) for a in raw_anchors if a is not None]

        if has_valid_anchors:
            lrc_offset = self._session_host.calibrate_lrc_global_offset(
                valid_anchors,
                rms_frames,
                frame_ms=frame_ms,
                song_vocab_lp=song_vocab_lp,
                emission_step_ms=emission_step_ms,
            )
            if lrc_offset != 0:
                if log_cb is not None:
                    log_cb(f"[ForcedAligner] Auto-calibrated LRC/SRT global offset: {lrc_offset:+d} ms")
                valid_anchors = [
                    (
                        max(0, min(max(0, duration_ms - 80), s + lrc_offset)),
                        max(80, min(duration_ms if duration_ms > 0 else e + lrc_offset + 80, e + lrc_offset)),
                    )
                    for s, e in valid_anchors
                ]
            resolved_windows = self._refine_anchored_windows(
                valid_anchors,
                tokenized_lines,
                rms_frames,
                frame_ms,
                noise_floor,
                duration_ms,
                ctc_active=use_vocab_ctc,
            )
        elif use_vocab_ctc and song_vocab_lp is not None and emission_step_ms is not None and tokenized_lines:
            lines_prons = [
                [t.align_text or t.ruby or t.text for t in toks]
                for _, _, toks in tokenized_lines
            ]
            coarse_windows: Optional[List[tuple[int, int]]] = None
            if (
                engine_preference == "auto"
                and self.last_backend_used.startswith(self.SINGING_MODEL_ID)
                and self.model_manager.is_installed(self.PRIMARY_MODEL_ID)
            ):
                mms_entry = self.model_manager.get_entry_file(self.PRIMARY_MODEL_ID)
                try:
                    if self._global_session_host.load(mms_entry, model_type="ctc_aligner"):
                        if self._global_session_host.last_provider_warning and log_cb is not None:
                            log_cb(f"[ForcedAligner] {self._global_session_host.last_provider_warning}")
                        if self._global_session_host.has_ctc_vocab:
                            if log_cb is not None:
                                log_cb("[ForcedAligner] Running Stage-1 global CTC line anchoring (MMS-FA)")
                            g_ext = self._global_session_host.extract_song_ctc_emissions(
                                samples,
                                chunk_sec=30.0,
                                context_sec=2.0,
                                progress_cb=lambda cur, tot: _emit_align_progress(320 + int(160 * (cur / max(1, tot)))),
                                cancel_cb=cancel_cb,
                                log_cb=log_cb,
                            )
                            if g_ext is not None:
                                _emit_align_progress(490)
                                g_lp, g_bnd, g_step = g_ext
                                coarse_windows = self._global_session_host.align_global_lines_ctc(
                                    lines_prons,
                                    g_lp,
                                    g_step,
                                    duration_ms,
                                    rms_frames=rms_frames,
                                    frame_ms=frame_ms,
                                    boundary_probs=g_bnd,
                                    flux_frames=flux_frames,
                                )
                finally:
                    self._global_session_host.unload()
            if coarse_windows is None:
                if log_cb is not None:
                    log_cb("[ForcedAligner] Running Stage-1 global CTC line anchoring")
                coarse_windows = self._session_host.align_global_lines_ctc(
                    lines_prons,
                    song_vocab_lp,
                    emission_step_ms,
                    duration_ms,
                    rms_frames=rms_frames,
                    frame_ms=frame_ms,
                    boundary_probs=song_boundary_probs,
                    flux_frames=flux_frames,
                )

            if coarse_windows is not None and len(coarse_windows) == len(tokenized_lines):
                # Widen coarse windows within inter-line gaps so Stage-2 fine CTC + boundary.onnx
                # snaps exact onset/end syllables cleanly without crossing neighbor lines.
                widened: List[tuple[int, int]] = []
                prev_e = 0
                for idx_c, (cs, ce) in enumerate(coarse_windows):
                    min_span = max(120, len(tokenized_lines[idx_c][2]) * 45)
                    next_s = coarse_windows[idx_c + 1][0] if idx_c + 1 < len(coarse_windows) else duration_ms
                    ws = max(prev_e, cs - 300)
                    cap_e = min(ce + 300, next_s - 60) if idx_c + 1 < len(coarse_windows) else ce + 350
                    we = min(duration_ms, max(ws + min_span, max(ce, cap_e)))
                    widened.append((ws, max(ws + min_span, we)))
                    prev_e = min(widened[-1][1], next_s - 40) if idx_c + 1 < len(coarse_windows) else widened[-1][1]
                resolved_windows = widened
            else:
                resolved_windows = self._assign_line_windows(
                    tokenized_lines, rms_frames, frame_ms, noise_floor, duration_ms
                )
        else:
            resolved_windows = self._assign_line_windows(
                tokenized_lines, rms_frames, frame_ms, noise_floor, duration_ms
            )

        _emit_align_progress(550)
        aligned_lines: List[AlignedLine] = []
        raw_spans_for_rust: List[dict] = []
        token_flat_refs: List[tuple[int, int]] = []
        total_align_lines = max(1, len(tokenized_lines))

        for line_pos, ((orig_idx, _raw_line, g2p_tokens), (win_start_ms, win_end_ms)) in enumerate(
            zip(tokenized_lines, resolved_windows)
        ):
            if cancel_cb is not None and cancel_cb():
                raise PipelineCancelledError("Forced alignment cancelled by user")
            line_id = f"L{line_pos + 1:03d}"
            role = roles[orig_idx] if roles and orig_idx < len(roles) else "default"
            trans = translations[orig_idx] if translations and orig_idx < len(translations) else None

            tok_spans = None
            if use_vocab_ctc:
                tok_spans = self._session_host.align_tokens_with_ctc_vocab(
                    samples,
                    [t.align_text or t.ruby or t.text for t in g2p_tokens],
                    [t.phoneme_weight for t in g2p_tokens],
                    win_start_ms=win_start_ms,
                    win_end_ms=win_end_ms,
                    frame_ms=frame_ms,
                    flux_frames=flux_frames,
                    rms_frames=rms_frames,
                    song_vocab_lp=song_vocab_lp,
                    song_boundary_probs=song_boundary_probs,
                    emission_step_ms=emission_step_ms,
                    apply_boundary_head=enable_tail_extension,
                )
            if tok_spans is None and ctc_log_probs is not None:
                tok_spans = self._session_host.ctc_viterbi_forced_align(
                    ctc_log_probs,
                    [t.phoneme_weight for t in g2p_tokens],
                    frame_ms=frame_ms,
                    win_start_ms=win_start_ms,
                    win_end_ms=win_end_ms,
                    flux_frames=flux_frames,
                )
            if tok_spans is None:
                tok_spans = self._align_tokens_in_window(
                    g2p_tokens, rms_frames, flux_frames, frame_ms, win_start_ms, win_end_ms, noise_floor
                )

            line_tokens: List[AlignedToken] = []
            for tok_idx, (gtok, (t_start, t_end, acoustic_prob, onset_score)) in enumerate(
                zip(g2p_tokens, tok_spans)
            ):
                tok_id = f"{line_id}_T{tok_idx + 1:03d}"
                conf, status, reason = self._score_confidence(
                    t_start, t_end, gtok.syllables, acoustic_prob, onset_score, peak_rms
                )
                line_tokens.append(
                    AlignedToken(
                        token_id=tok_id,
                        text=gtok.text,
                        ruby=gtok.ruby,
                        lang=gtok.lang,
                        start_ms=t_start,
                        end_ms=t_end,
                        confidence=conf,
                        status=status,
                        review_reason=reason,
                    )
                )
                raw_spans_for_rust.append(
                    {"start_ms": t_start, "end_ms": t_end, "confidence": conf}
                )
                token_flat_refs.append((line_pos, tok_idx))

            aligned_lines.append(
                AlignedLine(
                    line_id=line_id,
                    role=role,
                    start_ms=line_tokens[0].start_ms,
                    end_ms=line_tokens[-1].end_ms,
                    countdown_dots=True,
                    translation_text=trans,
                    tokens=line_tokens,
                )
            )
            _emit_align_progress(550 + int(410 * ((line_pos + 1) / total_align_lines)))

        # Apply Rust singing-voice vowel tail extension across all tokens
        _emit_align_progress(970)
        if enable_tail_extension and karaoke_pybridge is not None and raw_spans_for_rust:
            import json

            extended = karaoke_pybridge.extend_sung_vowel_tails(
                json.dumps(raw_spans_for_rust),
                rms_frames.tolist(),
                frame_ms,
                40,
                0.24,
                2800,
            )
            for (line_pos, tok_idx), (new_start, new_end) in zip(token_flat_refs, extended):
                al = aligned_lines[line_pos]
                tok = al.tokens[tok_idx]
                is_last_tok = tok_idx == len(al.tokens) - 1
                max_end = (
                    (aligned_lines[line_pos + 1].start_ms - 25)
                    if is_last_tok and line_pos + 1 < len(aligned_lines)
                    else (duration_ms if is_last_tok else int(new_end))
                )
                tok.start_ms = int(new_start)
                tok.end_ms = max(tok.start_ms + 20, min(int(new_end), max(tok.start_ms + 20, max_end)))

            for al in aligned_lines:
                if al.tokens:
                    al.start_ms = al.tokens[0].start_ms
                    al.end_ms = al.tokens[-1].end_ms

        if auto_link_line:
            self._apply_intra_line_auto_link(
                aligned_lines,
                rms_frames=rms_frames,
                frame_ms=frame_ms,
                noise_floor=noise_floor,
                max_silence_gap_ms=auto_link_max_silence_ms,
            )

        if granularity == "phrase_word":
            for al in aligned_lines:
                al.tokens = self._merge_phrase_tokens(al.line_id, al.tokens)
                if al.tokens:
                    al.start_ms = al.tokens[0].start_ms
                    al.end_ms = al.tokens[-1].end_ms

        return aligned_lines

    @staticmethod
    def _apply_intra_line_auto_link(
        aligned_lines: List[AlignedLine],
        rms_frames: Optional[np.ndarray] = None,
        frame_ms: int = 10,
        noise_floor: float = 1e-4,
        max_silence_gap_ms: int = 1500,
    ) -> None:
        """
        Seamlessly connects adjacent tokens within each line (`tok[i].end_ms = tok[i+1].start_ms`)
        while protecting long silent pauses inside a line (> max_silence_gap_ms with quiet vocal RMS)
        and keeping each line's final token end_ms anchored to its acoustic vowel tail.
        """
        silent_thresh = None
        if rms_frames is not None and len(rms_frames) > 0:
            silent_thresh = max(float(noise_floor) * 2.2, float(np.percentile(rms_frames, 80)) * 0.14)
        hop_ms = max(1, int(frame_ms))
        max_gap = max(200, int(max_silence_gap_ms))

        for al in aligned_lines:
            toks = al.tokens
            if len(toks) <= 1:
                continue
            for i in range(len(toks) - 1):
                cur_s = int(toks[i].start_ms)
                cur_e = int(toks[i].end_ms)
                nxt_s = int(toks[i + 1].start_ms)
                if nxt_s <= cur_s:
                    toks[i].end_ms = max(cur_s + 20, cur_e)
                    nxt_s = max(toks[i].end_ms, nxt_s)
                    toks[i + 1].start_ms = nxt_s
                    toks[i + 1].end_ms = max(nxt_s + 20, int(toks[i + 1].end_ms))
                    continue

                gap_ms = nxt_s - cur_e
                if gap_ms <= 0:
                    # Clamp overlap cleanly to maintain strictly monotonic contiguous boundaries
                    toks[i].end_ms = max(cur_s + 20, min(cur_e, nxt_s))
                    if toks[i].end_ms > nxt_s:
                        toks[i + 1].start_ms = toks[i].end_ms
                        toks[i + 1].end_ms = max(toks[i + 1].start_ms + 20, int(toks[i + 1].end_ms))
                    continue

                should_link = True
                if gap_ms > max_gap:
                    if silent_thresh is not None and rms_frames is not None and len(rms_frames) > 0:
                        f0 = max(0, cur_e // hop_ms)
                        f1 = min(len(rms_frames), max(f0 + 1, nxt_s // hop_ms))
                        gap_rms = rms_frames[f0:f1]
                        if len(gap_rms) > 0:
                            quiet_ratio = float(np.mean(gap_rms < silent_thresh))
                            if quiet_ratio >= 0.70:
                                should_link = False
                    else:
                        should_link = False

                if should_link:
                    toks[i].end_ms = max(cur_s + 20, nxt_s)

            al.start_ms = toks[0].start_ms
            al.end_ms = toks[-1].end_ms

    @staticmethod
    def _merge_phrase_tokens(line_id: str, tokens: List[AlignedToken]) -> List[AlignedToken]:
        """Merges adjacent tokens within a phrase when phrase/word granularity is requested."""
        if len(tokens) <= 1:
            return tokens
        merged: List[AlignedToken] = []
        buf: List[AlignedToken] = []
        split_chars = set(" \t,，.。!！?？;；、/\\")

        def _flush() -> None:
            if not buf:
                return
            idx = len(merged) + 1
            rubies = [t.ruby for t in buf if t.ruby]
            confs = [t.confidence for t in buf]
            avg_conf = round(sum(confs) / max(1, len(confs)), 3)
            status = "verified" if avg_conf >= 0.80 else ("needs_review" if avg_conf >= 0.55 else "low_confidence")
            merged.append(
                AlignedToken(
                    token_id=f"{line_id}_T{idx:03d}",
                    text="".join(t.text for t in buf),
                    ruby=" ".join(rubies) if rubies else None,
                    lang=buf[0].lang,
                    start_ms=buf[0].start_ms,
                    end_ms=buf[-1].end_ms,
                    confidence=avg_conf,
                    status=status,
                    review_reason=next((t.review_reason for t in buf if t.review_reason), None),
                )
            )
            buf.clear()

        for tok in tokens:
            buf.append(tok)
            if tok.text and tok.text[-1] in split_chars:
                _flush()
        _flush()
        return merged

    @staticmethod
    def _bandpass_vocal(samples: np.ndarray, sr: int) -> np.ndarray:
        if len(samples) < 64 or sr < 8000:
            return samples
        try:
            sos = signal.butter(4, [180.0, min(4000.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
            return signal.sosfiltfilt(sos, samples).astype(np.float32)
        except Exception:
            return samples

    @staticmethod
    def _numpy_rms_envelope(samples: np.ndarray, hop: int) -> np.ndarray:
        n_frames = max(1, len(samples) // hop)
        trimmed = samples[: n_frames * hop].reshape(n_frames, hop)
        return np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12).astype(np.float32)

    @staticmethod
    def _compute_vocal_onset_flux(
        samples: np.ndarray, sr: int, hop: int, target_len: int
    ) -> np.ndarray:
        if len(samples) < 512:
            return np.zeros(target_len, dtype=np.float32)
        freqs, _, z = signal.stft(samples, fs=sr, nperseg=512, noverlap=512 - hop)
        band = (freqs >= 120.0) & (freqs <= 4500.0)
        mag = np.log1p(np.abs(z[band, :]))
        diff = np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1]))
        flux = diff.mean(axis=0)
        if flux.max() > 0:
            flux = flux / flux.max()
        if len(flux) < target_len:
            flux = np.pad(flux, (0, target_len - len(flux)))
        return flux[:target_len].astype(np.float32)

    @staticmethod
    def _detect_vocal_islands(
        rms: np.ndarray, frame_ms: int, noise_floor: float
    ) -> List[tuple[int, int]]:
        thresh = max(noise_floor * 2.5, float(np.percentile(rms, 80)) * 0.18)
        active = rms >= thresh
        # Bridge brief unvoiced consonant pauses up to 350ms inside a phrase
        bridge_frames = max(1, 350 // frame_ms)
        min_island_frames = max(1, 100 // frame_ms)

        islands: List[tuple[int, int]] = []
        in_seg = False
        seg_start = 0
        gap = 0

        for idx, val in enumerate(active):
            if val:
                if not in_seg:
                    in_seg = True
                    seg_start = idx
                gap = 0
            else:
                if in_seg:
                    gap += 1
                    if gap > bridge_frames:
                        seg_end = idx - gap
                        if seg_end - seg_start >= min_island_frames:
                            islands.append((seg_start * frame_ms, (seg_end + 1) * frame_ms))
                        in_seg = False
                        gap = 0

        if in_seg:
            seg_end = len(active) - gap
            if seg_end - seg_start >= min_island_frames:
                islands.append((seg_start * frame_ms, (seg_end + 1) * frame_ms))
        return islands

    @staticmethod
    def _refine_anchored_windows(
        anchors: List[tuple[int, int]],
        tokenized_lines: List[tuple[int, str, List[G2PToken]]],
        rms_frames: np.ndarray,
        frame_ms: int,
        noise_floor: float,
        duration_ms: int,
        ctc_active: bool = False,
    ) -> List[tuple[int, int]]:
        """
        Refines imported LRC/SRT line windows against the vocal RMS envelope so trailing
        interlude gaps inside a cue aren't stretched onto the last character while keeping
        every line anchored to its LRC timestamp and strictly monotonic.
        When `ctc_active=True`, preserves quiet consonant pre-roll instead of RMS-trimming openings.
        """
        refined: List[tuple[int, int]] = []
        n_frames = len(rms_frames)
        prev_end = 0
        for idx, ((raw_s, raw_e), (_, _, toks)) in enumerate(zip(anchors, tokenized_lines)):
            min_span = max(120, len(toks) * 45)
            max_bound = duration_ms if duration_ms > 0 else max(raw_e, raw_s + min_span)
            w_s = max(prev_end, min(max_bound - min_span, int(raw_s)))
            next_s = int(anchors[idx + 1][0]) if idx + 1 < len(anchors) else max_bound
            w_e = max(w_s + min_span, min(max(raw_e, w_s + min_span), max(w_s + min_span, next_s)))

            if ctc_active:
                upper_cap = min(max_bound, next_s - 40) if idx + 1 < len(anchors) else max_bound
                w_s = max(prev_end, int(raw_s) - 450)
                w_e = max(w_s + min_span, min(upper_cap, max(w_e, int(raw_e))))
                refined.append((w_s, max(w_s + min_span, w_e)))
                prev_end = min(refined[-1][1], next_s - 40) if idx + 1 < len(anchors) else refined[-1][1]
                continue

            if n_frames > 0:
                upper_cap = min(max_bound, next_s - 40) if idx + 1 < len(anchors) else max_bound
                search_s = max(prev_end, int(raw_s) - 650)
                search_e = max(search_s + min_span, min(upper_cap, max(w_e, raw_e)))
                f_lo = max(0, min(n_frames - 1, search_s // frame_ms))
                f_hi = max(f_lo + 1, min(n_frames, search_e // frame_ms))
                seg = rms_frames[f_lo:f_hi]
                if len(seg) > 0:
                    local_peak = float(seg.max())
                    if local_peak > noise_floor * 2.0:
                        act_thresh = max(noise_floor * 2.0, local_peak * 0.16)
                        act_idxs = np.where(seg >= act_thresh)[0]
                        if len(act_idxs) > 0:
                            act_start_ms = (f_lo + int(act_idxs[0])) * frame_ms
                            act_end_ms = (f_lo + int(act_idxs[-1]) + 1) * frame_ms + 100
                            tight_s = max(search_s, min(int(raw_s) + 450, act_start_ms))
                            tight_e = min(search_e, max(tight_s + min_span, act_end_ms))
                            if tight_e - tight_s >= min_span:
                                w_s, w_e = tight_s, tight_e

            w_s = max(prev_end, w_s)
            w_e = max(w_s + min_span, w_e)
            refined.append((w_s, w_e))
            prev_end = w_e
        return refined

    @staticmethod
    def _allocate_lines_across_islands(
        islands: List[tuple[int, int]],
        weights: List[float],
        total_w: float,
    ) -> List[tuple[int, int]]:
        """
        Maps cumulative line syllable weights onto the concatenated active vocal time across
        `islands`, jumping over instrumental interludes instead of placing lyrics in silent gaps.
        """
        n_lines = len(weights)
        island_durs = [max(1, e - s) for s, e in islands]
        total_active = max(1, sum(island_durs))

        def _locate_island(pos: float, is_end: bool = False) -> tuple[int, int]:
            rem = max(0.0, min(float(total_active), pos))
            for i_idx, ((s, e), dur) in enumerate(zip(islands, island_durs)):
                if rem < dur or (is_end and rem <= dur):
                    return i_idx, int(round(s + rem))
                rem -= dur
            return len(islands) - 1, int(islands[-1][1])

        windows: List[tuple[int, int]] = []
        acc = 0.0
        prev_end = 0
        for idx, w in enumerate(weights):
            s_active = (acc / total_w) * total_active
            acc += w
            e_active = (acc / total_w) * total_active
            s_isl, raw_ws = _locate_island(s_active, is_end=False)
            e_isl, raw_we = _locate_island(e_active, is_end=True)

            w_s = max(prev_end, raw_ws)
            w_e = raw_we
            if e_isl > s_isl:
                in_first = max(0, islands[s_isl][1] - w_s)
                in_next = max(0, w_e - islands[e_isl][0])
                if in_first >= in_next and in_first >= 200:
                    w_e = islands[s_isl][1]
                else:
                    w_s = max(prev_end, islands[e_isl][0])
                    w_e = max(w_s + 200, raw_we)

            if w_e < w_s + 200:
                w_e = w_s + 200
            windows.append((w_s, w_e))
            prev_end = w_e
        return windows

    def _assign_line_windows(
        self,
        tokenized_lines: List[tuple[int, str, List[G2PToken]]],
        rms_frames: np.ndarray,
        frame_ms: int,
        noise_floor: float,
        duration_ms: int,
    ) -> List[tuple[int, int]]:
        n_lines = len(tokenized_lines)
        islands = self._detect_vocal_islands(rms_frames, frame_ms, noise_floor)
        weights = [sum(t.phoneme_weight for t in toks) for _, _, toks in tokenized_lines]
        total_w = max(1.0, sum(weights))

        # Exact 1-to-1 island match when VAD detects exact phrase boundaries cleanly
        if len(islands) == n_lines:
            return islands

        # Group islands via largest inter-phrase pauses when island count exceeds line count
        if len(islands) > n_lines:
            gaps = [
                (islands[i + 1][0] - islands[i][1], i)
                for i in range(len(islands) - 1)
            ]
            gaps.sort(reverse=True)
            split_indices = sorted(idx for _, idx in gaps[: n_lines - 1])
            merged_groups: List[tuple[int, int]] = []
            g_start = islands[0][0]
            for sp in split_indices:
                merged_groups.append((g_start, islands[sp][1]))
                g_start = islands[sp + 1][0]
            merged_groups.append((g_start, islands[-1][1]))
            if len(merged_groups) == n_lines:
                return merged_groups

        # Distribute across active vocal islands only (skipping instrumental solos/intros)
        if islands:
            return self._allocate_lines_across_islands(islands, weights, total_w)

        # Fallback only when audio is completely quiet (no vocal islands detected)
        active_start = 0
        active_end = max(duration_ms, n_lines * 1000)
        span = max(n_lines * 300, active_end - active_start)
        windows: List[tuple[int, int]] = []
        cursor = active_start
        for idx, w in enumerate(weights):
            if idx == n_lines - 1:
                end_ms = active_start + span
            else:
                alloc = int(round((w / total_w) * span))
                end_ms = min(active_start + span - (n_lines - 1 - idx) * 200, cursor + max(200, alloc))
            windows.append((cursor, max(cursor + 200, end_ms)))
            cursor = end_ms
        return windows

    def _align_tokens_in_window(
        self,
        tokens: List[G2PToken],
        rms: np.ndarray,
        flux: np.ndarray,
        frame_ms: int,
        win_start_ms: int,
        win_end_ms: int,
        noise_floor: float,
    ) -> List[tuple[int, int, float, float]]:
        if not tokens:
            return []

        n_tok = len(tokens)
        # Trim leading/trailing silence inside window before placing anchors
        s_frame = max(0, min(len(rms) - 1, win_start_ms // frame_ms))
        e_frame = max(s_frame + 1, min(len(rms), win_end_ms // frame_ms))
        seg_rms = rms[s_frame:e_frame]
        if len(seg_rms) > 0:
            local_peak = float(max(noise_floor * 2.0, seg_rms.max()))
            act = np.where(seg_rms >= max(noise_floor * 1.8, local_peak * 0.16))[0]
            if len(act) > 0:
                eff_s = (s_frame + int(act[0])) * frame_ms
                eff_e = (s_frame + int(act[-1]) + 1) * frame_ms
                if eff_e - eff_s >= n_tok * 60:
                    win_start_ms = max(win_start_ms, eff_s)
                    win_end_ms = min(win_end_ms, eff_e)
        else:
            local_peak = noise_floor * 2.0

        span_ms = max(n_tok * 80, win_end_ms - win_start_ms)
        total_w = max(1.0, sum(t.phoneme_weight for t in tokens))

        # Initial weight-proportional anchors, then snap boundaries onto local spectral flux peaks
        anchors_ms: List[int] = [win_start_ms]
        acc_w = 0.0
        for idx in range(n_tok - 1):
            acc_w += tokens[idx].phoneme_weight
            nom_ms = win_start_ms + int(round((acc_w / total_w) * span_ms))
            # Search +/- 80ms around nominal boundary for a local syllable onset flux peak
            search_lo = max(anchors_ms[-1] + 50, nom_ms - 80)
            search_hi = min(win_end_ms - (n_tok - 1 - idx) * 50, nom_ms + 80)
            if search_hi > search_lo:
                f_lo = min(len(flux) - 1, search_lo // frame_ms)
                f_hi = min(len(flux), max(f_lo + 1, search_hi // frame_ms))
                local_flux = flux[f_lo:f_hi]
                best_rel = int(np.argmax(local_flux))
                snapped = (f_lo + best_rel) * frame_ms if local_flux[best_rel] > 0.15 else nom_ms
                anchors_ms.append(max(anchors_ms[-1] + 50, min(search_hi, snapped)))
            else:
                anchors_ms.append(max(anchors_ms[-1] + 50, nom_ms))
        anchors_ms.append(max(anchors_ms[-1] + 50, win_end_ms))

        # Trim leading/trailing silence inside window
        s_frame = min(len(rms) - 1, anchors_ms[0] // frame_ms)
        e_frame = min(len(rms), max(s_frame + 1, anchors_ms[-1] // frame_ms))
        local_peak = float(max(noise_floor * 2.0, rms[s_frame:e_frame].max()))

        results: List[tuple[int, int, float, float]] = []
        for idx in range(n_tok):
            ts = anchors_ms[idx]
            te = anchors_ms[idx + 1]
            fs = min(len(rms) - 1, ts // frame_ms)
            fe = min(len(rms), max(fs + 1, te // frame_ms))
            seg_rms = float(rms[fs:fe].mean())
            acoustic_prob = float(np.clip(seg_rms / max(local_peak * 0.55, noise_floor * 3.0), 0.0, 1.0))

            onset_lo = max(0, fs - 2)
            onset_hi = min(len(flux), fs + 3)
            onset_score = float(flux[onset_lo:onset_hi].max()) if onset_hi > onset_lo else 0.3
            results.append((ts, te, acoustic_prob, onset_score))

        return results

    @staticmethod
    def _score_confidence(
        start_ms: int,
        end_ms: int,
        syllables: int,
        acoustic_prob: float,
        onset_score: float,
        global_peak_rms: float,
    ) -> tuple[float, str, Optional[str]]:
        dur = max(1, end_ms - start_ms)
        per_syl = dur / max(1, syllables)

        # Duration sanity: natural sung syllable ranges roughly 100ms ~ 1800ms
        if per_syl < 60:
            dur_score = 0.25
            dur_reason = "abnormal_short_duration"
        elif per_syl > 3200:
            dur_score = 0.45
            dur_reason = "abnormal_long_duration"
        else:
            dur_score = 1.0
            dur_reason = None

        conf = float(np.clip(0.50 * acoustic_prob + 0.30 * dur_score + 0.20 * min(1.0, onset_score + 0.35), 0.0, 1.0))
        conf = round(conf, 3)

        if conf >= 0.80:
            return conf, "verified", None
        if conf >= 0.55:
            reason = dur_reason or ("low_vocal_snr" if acoustic_prob < 0.55 else "onset_ambiguous")
            return conf, "needs_review", reason
        reason = dur_reason or ("low_vocal_snr" if acoustic_prob < 0.45 else "low_acoustic_prob")
        return conf, "low_confidence", reason
