from __future__ import annotations

import gc
import importlib.util
import logging
import re
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

from ai_worker.g2p_polyglot import tokenize_and_g2p
from ai_worker.hardware_probe import HardwareCapabilities
from ai_worker.model_manager import ModelManager
from ai_worker.onnx_runtime_host import ONNXSessionHost, PipelineCancelledError
from ai_worker.platform_utils import register_cuda_dll_directories
from ai_worker.plugins.base import AlignedLine, AlignedToken

logger = logging.getLogger(__name__)

_WHISPER_HALLUCINATION_RE = re.compile(
    r"^(?:"
    r"thank(?:s|\s+you)\s+for\s+watching[.!]*"
    r"|please\s+subscribe[.!]*"
    r"|like\s+and\s+subscribe[.!]*"
    r"|subtitles?\s+by\b.*"
    r"|transcribed\s+by\b.*"
    r"|amara\.org.*"
    r"|www\.\S+"
    r"|感谢收看.*|谢谢观看.*|请不吝点赞.*|欢迎订阅.*|订阅频道.*|字幕.*"
    r")$",
    re.IGNORECASE,
)


class BlindASRPlugin:
    """
    Pluggable blind lyrics recognition plugin (SenseVoice-Small / Faster-Whisper).
    Used only when the user has audio without official TXT lyrics.
    """

    SENSEVOICE_ID = "sensevoice-small-onnx"
    WHISPER_ID = "faster-whisper-large-v3-turbo"

    def __init__(self, model_manager: ModelManager, hw: HardwareCapabilities) -> None:
        self.model_manager = model_manager
        self.hw = hw
        self._session_host = ONNXSessionHost(hw)
        self.last_backend_used: str = "vad_placeholder"

    def plugin_info(self) -> dict:
        return {
            "name": "SenseVoice / Faster-Whisper Multilingual ASR",
            "sensevoice_installed": self.model_manager.is_installed(self.SENSEVOICE_ID),
            "whisper_installed": self.model_manager.is_installed(self.WHISPER_ID),
            "backend": self.last_backend_used,
            "languages": ["zh", "yue", "ms", "en"],
        }

    def unload_model(self) -> None:
        """Releases SenseVoice ONNX/KS session weights to reclaim RAM and VRAM."""
        self._session_host.unload()

    def transcribe(
        self,
        vocal_audio_path: str | Path,
        language_hint: Optional[str] = None,
        progress_cb: Any = None,
        cancel_cb: Any = None,
        log_cb: Any = None,
    ) -> List[AlignedLine]:
        """
        Recognizes lyrics from the vocal stem when local ASR weights are installed.
        If weights have not been downloaded yet, detects active singing segments via VAD
        and generates editable placeholder lines prompting 1-click model download or TXT paste.
        """
        def _log(msg: str) -> None:
            if log_cb is not None:
                try:
                    log_cb(msg)
                except Exception:
                    pass

        data, sr = sf.read(str(vocal_audio_path), always_2d=False, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)

        whisper_entry = self.model_manager.get_entry_file(self.WHISPER_ID)
        has_whisper = (
            importlib.util.find_spec("faster_whisper") is not None
            and whisper_entry is not None
            and whisper_entry.stat().st_size > 1_000_000
        )
        engines = (
            (self._try_faster_whisper, self._try_sensevoice)
            if has_whisper
            else (self._try_sensevoice, self._try_faster_whisper)
        )
        for engine_fn in engines:
            res = engine_fn(
                vocal_audio_path=vocal_audio_path,
                data=data,
                sr=sr,
                language_hint=language_hint,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                log_cb=_log,
            )
            if res:
                return res

        # 3) Energy-VAD structural segmentation fallback when ASR weights are not yet downloaded
        _log("[ASR] Falling back to VAD placeholder segments because no local ASR engine produced output")
        self.last_backend_used = "vad_placeholder"
        hop = max(1, (sr * 20) // 1000)
        n_frames = max(1, len(data) // hop)
        rms = np.sqrt(np.mean(data[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
        thresh = max(float(np.percentile(rms, 15)) * 2.5, float(np.percentile(rms, 80)) * 0.2)

        active = rms >= thresh
        lines: List[AlignedLine] = []
        in_seg = False
        s_idx = 0
        gap = 0
        for i, v in enumerate(active):
            if v:
                if not in_seg:
                    in_seg = True
                    s_idx = i
                gap = 0
            elif in_seg:
                gap += 1
                if gap > 20:
                    e_idx = i - gap
                    if e_idx - s_idx >= 10:
                        lines.append(self._placeholder_line(len(lines) + 1, s_idx * 20, e_idx * 20))
                    in_seg = False
                    gap = 0
        if in_seg:
            lines.append(self._placeholder_line(len(lines) + 1, s_idx * 20, n_frames * 20))
        return lines

    def _try_sensevoice(
        self,
        *,
        vocal_audio_path: str | Path,
        data: np.ndarray,
        sr: int,
        language_hint: Optional[str],
        progress_cb: Any,
        cancel_cb: Any,
        log_cb: Any,
    ) -> Optional[List[AlignedLine]]:
        sv_entry = self.model_manager.get_entry_file(self.SENSEVOICE_ID)
        if sv_entry is None:
            return None
        try:
            if not self._session_host.load(sv_entry, model_type="sensevoice_asr"):
                log_cb(f"[ASR] SenseVoice model load declined for {sv_entry}")
                return None
            if self._session_host.last_provider_warning:
                log_cb(f"[ASR] {self._session_host.last_provider_warning}")
            samples_16k = data
            target_sr = 16000
            if sr != target_sr and len(samples_16k) > 0:
                g = np.gcd(sr, target_sr)
                samples_16k = signal.resample_poly(samples_16k, target_sr // g, sr // g).astype(np.float32)
            sv_segs = self._session_host.run_sensevoice_ctc_transcribe(
                samples_16k,
                sr=target_sr,
                language_hint=language_hint,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                log_cb=log_cb,
            )
            if sv_segs:
                lines = self._sensevoice_segments_to_lines(sv_segs, language_hint)
                if lines:
                    self.last_backend_used = f"{self.SENSEVOICE_ID}:{self._session_host.backend_name}"
                    return lines
            log_cb("[ASR] SenseVoice returned 0 decoded segments")
        except PipelineCancelledError:
            raise
        except Exception as exc:
            logger.warning("SenseVoice ASR failed: %s", exc, exc_info=True)
            log_cb(f"[ASR] SenseVoice inference error: {exc}")
        finally:
            self.unload_model()
        return None

    def _try_faster_whisper(
        self,
        *,
        vocal_audio_path: str | Path,
        data: np.ndarray,
        sr: int,
        language_hint: Optional[str],
        progress_cb: Any,
        cancel_cb: Any,
        log_cb: Any,
    ) -> Optional[List[AlignedLine]]:
        whisper_entry = self.model_manager.get_entry_file(self.WHISPER_ID)
        if whisper_entry is None or whisper_entry.stat().st_size <= 1_000_000:
            return None
        if importlib.util.find_spec("faster_whisper") is None:
            msg = (
                "[ASR] Whisper weights found on disk, but optional package `faster-whisper` "
                "is not installed; using native SenseVoice ONNX instead."
            )
            logger.info(msg)
            log_cb(msg)
            return None
        model = None
        try:
            register_cuda_dll_directories()
            from faster_whisper import WhisperModel  # type: ignore

            if cancel_cb is not None and cancel_cb():
                raise PipelineCancelledError("ASR transcription cancelled by user")

            from app.preferences import load_preferences
            force_cpu = load_preferences()["inference_device"] == "cpu"
            has_ct2_cuda = False
            if self.hw.has_nvidia_cuda and not force_cpu:
                try:
                    import ctranslate2  # type: ignore

                    has_ct2_cuda = ctranslate2.get_cuda_device_count() > 0
                except Exception:
                    has_ct2_cuda = False

            samples_16k = data.astype(np.float32, copy=False)
            if sr != 16000 and len(samples_16k) > 0:
                g = int(np.gcd(sr, 16000))
                samples_16k = signal.resample_poly(samples_16k, 16000 // g, sr // g).astype(np.float32)

            attempts = [("cuda", "float16"), ("cpu", "int8")] if has_ct2_cuda else [("cpu", "int8")]
            hint = str(language_hint or "").lower()
            lang_candidates = ["yue", "zh"] if hint == "yue" else ([hint] if hint in ("zh", "ms", "en") else [None])
            total_s = max(0.1, len(samples_16k) / 16000.0)

            for device, compute in attempts:
                model = None
                try:
                    model = WhisperModel(str(whisper_entry.parent), device=device, compute_type=compute)
                    raw_segments = None
                    for lang_arg in lang_candidates:
                        try:
                            seg_gen, info = model.transcribe(
                                samples_16k,
                                language=lang_arg,
                                beam_size=5,
                                best_of=5,
                                word_timestamps=True,
                                condition_on_previous_text=False,
                                vad_filter=True,
                                vad_parameters={
                                    "min_silence_duration_ms": 500,
                                    "speech_pad_ms": 300,
                                    "threshold": 0.35,
                                },
                                no_speech_threshold=0.6,
                                compression_ratio_threshold=2.2,
                                log_prob_threshold=-1.0,
                            )
                            det_lang = getattr(info, "language", lang_arg)
                            log_cb(
                                f"[ASR] Faster-Whisper decoding ({device}/{compute}, "
                                f"lang={lang_arg or det_lang or 'auto'})"
                            )
                            raw_segments = []
                            for seg in seg_gen:
                                if cancel_cb is not None and cancel_cb():
                                    raise PipelineCancelledError("ASR transcription cancelled by user")
                                raw_segments.append(seg)
                                if progress_cb is not None:
                                    try:
                                        pct = int(min(100, max(1, (float(getattr(seg, "end", 0.0)) / total_s) * 100.0)))
                                        progress_cb(pct, 100)
                                    except Exception:
                                        pass
                            break
                        except PipelineCancelledError:
                            raise
                        except Exception as lang_exc:
                            if lang_arg == "yue" and len(lang_candidates) > 1:
                                log_cb(f"[ASR] Whisper lang='yue' unsupported ({lang_exc}), retrying 'zh'")
                                continue
                            raise

                    if raw_segments:
                        lines = self._segments_to_lines(raw_segments, language_hint)
                        if lines:
                            self.last_backend_used = f"faster_whisper:{device}"
                            return lines
                    break
                except PipelineCancelledError:
                    raise
                except Exception as dev_exc:
                    if device == "cuda" and len(attempts) > 1:
                        log_cb(f"[ASR] Faster-Whisper CUDA error ({dev_exc}), retrying on CPU int8")
                        continue
                    raise
                finally:
                    model = None
                    gc.collect()
        except PipelineCancelledError:
            raise
        except Exception as exc:
            logger.warning("Faster-Whisper ASR failed: %s", exc, exc_info=True)
            log_cb(f"[ASR] Faster-Whisper error: {exc}")
        finally:
            model = None
            gc.collect()
        return None

    @staticmethod
    def _placeholder_line(index: int, start_ms: int, end_ms: int) -> AlignedLine:
        text = f"[人声片段 {index} — 请下载 SenseVoice/Whisper 模型或粘贴官方歌词]"
        return AlignedLine(
            line_id=f"L{index:03d}",
            role="default",
            start_ms=start_ms,
            end_ms=end_ms,
            tokens=[
                AlignedToken(
                    token_id=f"L{index:03d}_T001",
                    text=text,
                    ruby=None,
                    lang="zh",
                    start_ms=start_ms,
                    end_ms=end_ms,
                    confidence=0.4,
                    status="low_confidence",
                    review_reason="asr_weights_not_installed",
                )
            ],
        )

    @staticmethod
    def _is_hallucinated_segment(seg: Any, text: str) -> bool:
        clean = text.strip()
        if not clean:
            return True
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        avg_lp = float(getattr(seg, "avg_logprob", -0.2) or -0.2)
        if no_speech > 0.78:
            return True
        if avg_lp < -1.6 and no_speech > 0.55:
            return True
        if _WHISPER_HALLUCINATION_RE.match(clean):
            return True
        return False

    @staticmethod
    def _build_line_from_words(
        line_id: str,
        words_chunk: List[Tuple[int, int, str, float]],
        language_hint: Optional[str],
    ) -> Optional[AlignedLine]:
        if not words_chunk:
            return None
        joined = re.sub(r"\s+", " ", "".join(w[2] for w in words_chunk)).strip()
        joined = re.sub(r"(?<=[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af])\s+(?=[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af])", "", joined)
        if not joined:
            return None
        g2p = tokenize_and_g2p(joined, language_hint=language_hint)
        if not g2p:
            return None

        line_start = int(words_chunk[0][0])
        line_end = max(line_start + 80, int(words_chunk[-1][1]))
        tokens: List[AlignedToken] = []

        if len(g2p) == len(words_chunk):
            for t_i, (g, (ws, we, _wt, wp)) in enumerate(zip(g2p, words_chunk)):
                ts = max(line_start, int(ws))
                te = max(ts + 40, int(we))
                tokens.append(
                    AlignedToken(
                        token_id=f"{line_id}_T{t_i + 1:03d}",
                        text=g.text,
                        ruby=g.ruby,
                        lang=g.lang,
                        start_ms=ts,
                        end_ms=te,
                        confidence=float(np.clip(wp, 0.50, 0.98)),
                        status="needs_review",
                        review_reason="asr_unverified_text",
                    )
                )
        else:
            # Map g2p tokens across word spans proportionally by non-space character count
            w_spans: List[Tuple[int, int, int, int, float]] = []
            c_pos = 0
            for ws, we, wt, wp in words_chunk:
                clen = max(1, len(re.sub(r"\s+", "", wt)))
                w_spans.append((c_pos, c_pos + clen, int(ws), max(int(ws) + 40, int(we)), float(wp)))
                c_pos += clen
            total_chars = max(1, c_pos)
            g_lens = [max(1, len(re.sub(r"\s+", "", g.text))) for g in g2p]
            g_total = max(1, sum(g_lens))

            cur_g = 0
            for t_i, g in enumerate(g2p):
                gs = int(round((cur_g / g_total) * total_chars))
                cur_g += g_lens[t_i]
                ge = max(gs + 1, int(round((cur_g / g_total) * total_chars)))

                def _lookup_ms(char_idx: int, is_end: bool) -> int:
                    idx_c = max(0, min(total_chars, char_idx))
                    for c0, c1, ms0, ms1, _ in w_spans:
                        if idx_c <= c1:
                            frac = max(0.0, min(1.0, (idx_c - c0) / max(1, c1 - c0)))
                            return int(round(ms0 + frac * (ms1 - ms0)))
                    return w_spans[-1][3] if is_end else w_spans[0][2]

                ts = _lookup_ms(gs, False)
                te = max(ts + 40, _lookup_ms(ge, True))
                overlap_probs = [p for c0, c1, _, _, p in w_spans if c1 > gs and c0 < ge]
                conf = float(np.clip(np.mean(overlap_probs) if overlap_probs else 0.80, 0.50, 0.98))
                tokens.append(
                    AlignedToken(
                        token_id=f"{line_id}_T{t_i + 1:03d}",
                        text=g.text,
                        ruby=g.ruby,
                        lang=g.lang,
                        start_ms=ts,
                        end_ms=te,
                        confidence=conf,
                        status="needs_review",
                        review_reason="asr_unverified_text",
                    )
                )

        # Ensure monotonic non-overlapping token boundaries inside the line
        for t_i in range(len(tokens)):
            if t_i > 0 and tokens[t_i].start_ms < tokens[t_i - 1].end_ms:
                tokens[t_i].start_ms = tokens[t_i - 1].end_ms
            if tokens[t_i].end_ms < tokens[t_i].start_ms + 40:
                tokens[t_i].end_ms = tokens[t_i].start_ms + 40

        return AlignedLine(
            line_id=line_id,
            role="default",
            start_ms=tokens[0].start_ms,
            end_ms=tokens[-1].end_ms,
            tokens=tokens,
        )

    @classmethod
    def _segments_to_lines(cls, segments, language_hint: Optional[str]) -> List[AlignedLine]:
        out: List[AlignedLine] = []
        for seg in segments:
            text = (getattr(seg, "text", "") or "").strip()
            if cls._is_hallucinated_segment(seg, text):
                continue

            raw_words = [
                w for w in (getattr(seg, "words", None) or [])
                if (getattr(w, "word", "") or "").strip()
            ]
            if raw_words:
                seg_words: List[Tuple[int, int, str, float]] = [
                    (
                        max(0, int(round(float(w.start) * 1000.0))),
                        max(0, int(round(float(w.end) * 1000.0))),
                        str(w.word),
                        float(getattr(w, "probability", 0.82) or 0.82),
                    )
                    for w in raw_words
                ]
                phrase: List[Tuple[int, int, str, float]] = [seg_words[0]]
                for w_item in seg_words[1:]:
                    prev_w = phrase[-1]
                    gap_ms = w_item[0] - prev_w[1]
                    cur_str = "".join(p[2] for p in phrase).strip()
                    cjk_cnt = sum(1 for ch in cur_str if "\u4e00" <= ch <= "\u9fff")
                    end_punct = prev_w[2].rstrip().endswith(("。", "！", "？", ".", "!", "?"))
                    too_long = (cjk_cnt >= 18) or (len(cur_str.split()) >= 11)
                    if gap_ms >= 700 or (end_punct and len(cur_str) >= 4) or (too_long and gap_ms >= 220):
                        built = cls._build_line_from_words(f"L{len(out) + 1:03d}", phrase, language_hint)
                        if built is not None:
                            out.append(built)
                        phrase = [w_item]
                    else:
                        phrase.append(w_item)
                built_last = cls._build_line_from_words(f"L{len(out) + 1:03d}", phrase, language_hint)
                if built_last is not None:
                    out.append(built_last)
                continue

            g2p = tokenize_and_g2p(text, language_hint=language_hint)
            if not g2p:
                continue
            line_id = f"L{len(out) + 1:03d}"
            s_ms = int(round(float(seg.start) * 1000.0))
            e_ms = max(s_ms + 100, int(round(float(seg.end) * 1000.0)))
            step = max(40, (e_ms - s_ms) // max(1, len(g2p)))
            tokens = []
            cur = s_ms
            for t_i, g in enumerate(g2p):
                t_end = e_ms if t_i == len(g2p) - 1 else min(e_ms, cur + step)
                tokens.append(
                    AlignedToken(
                        token_id=f"{line_id}_T{t_i + 1:03d}",
                        text=g.text,
                        ruby=g.ruby,
                        lang=g.lang,
                        start_ms=cur,
                        end_ms=t_end,
                        confidence=0.80,
                        status="needs_review",
                        review_reason="asr_unverified_text",
                    )
                )
                cur = t_end
            out.append(
                AlignedLine(
                    line_id=line_id,
                    role="default",
                    start_ms=s_ms,
                    end_ms=e_ms,
                    tokens=tokens,
                )
            )
        return out

    @staticmethod
    def _sensevoice_segments_to_lines(
        segments: List[tuple[int, int, str, float]],
        language_hint: Optional[str],
    ) -> List[AlignedLine]:
        out: List[AlignedLine] = []
        for idx, (s_ms, e_ms, text, conf) in enumerate(segments, start=1):
            clean = text.strip()
            if not clean:
                continue
            g2p = tokenize_and_g2p(clean, language_hint=language_hint)
            if not g2p:
                continue
            line_id = f"L{len(out) + 1:03d}"
            step = max(40, (max(e_ms, s_ms + 80) - s_ms) // max(1, len(g2p)))
            tokens = []
            cur = s_ms
            for t_i, g in enumerate(g2p):
                t_end = max(cur + 40, e_ms if t_i == len(g2p) - 1 else min(e_ms, cur + step))
                tokens.append(
                    AlignedToken(
                        token_id=f"{line_id}_T{t_i + 1:03d}",
                        text=g.text,
                        ruby=g.ruby,
                        lang=g.lang,
                        start_ms=cur,
                        end_ms=t_end,
                        confidence=float(conf),
                        status="needs_review",
                        review_reason="asr_unverified_text",
                    )
                )
                cur = t_end
            out.append(
                AlignedLine(
                    line_id=line_id,
                    role="default",
                    start_ms=tokens[0].start_ms,
                    end_ms=tokens[-1].end_ms,
                    tokens=tokens,
                )
            )
        return out
