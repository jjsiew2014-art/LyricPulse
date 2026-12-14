from __future__ import annotations

import gc
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, List, Optional, Tuple

import soundfile as sf

from ai_worker.hardware_probe import HardwareCapabilities, detect_hardware
from ai_worker.media_io import ensure_processable_wav, is_video_file, parse_srt_or_lrc_lyrics
from ai_worker.model_manager import ModelManager
from ai_worker.onnx_runtime_host import PipelineCancelledError, probe_inference_runtimes
from ai_worker.plugins.asr_transcriber import BlindASRPlugin
from ai_worker.plugins.base import AlignedLine
from ai_worker.plugins.forced_aligner import ZeroMutationForcedAligner
from ai_worker.plugins.vocal_separator import VocalSeparatorPlugin


ROLE_TAG_RE = re.compile(r"^\[(男|女|合|M|F|C|Male|Female|Chorus)\]\s*(.*)$", re.IGNORECASE)


def parse_lyrics_with_roles(raw_text: str) -> Tuple[List[str], List[str]]:
    """
    Parses optional duet tags like `[男]`, `[女]`, `[合]` at line start without altering
    lyrics content after the optional role prefix.
    """
    lines: List[str] = []
    roles: List[str] = []
    for raw in raw_text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        m = ROLE_TAG_RE.match(stripped)
        if m:
            tag = m.group(1).lower()
            lyric = m.group(2)
            if tag in ("男", "m", "male"):
                role = "male"
            elif tag in ("女", "f", "female"):
                role = "female"
            else:
                role = "chorus"
            lines.append(lyric)
            roles.append(role)
        else:
            lines.append(stripped)
            roles.append("default")
    return lines, roles


class KaraokeAIPipeline:
    """
    End-to-end local AI lyrics studio pipeline:
    1) Default Vocal Separation (skippable for acappella)
    2) Zero-Mutation Forced Alignment (zh/yue/ms/en) or Blind ASR
    3) Singing Vowel Tail Extension & Composite Confidence Flagging
    """

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        self.hw: HardwareCapabilities = detect_hardware()
        self.model_manager = ModelManager(models_dir=models_dir)
        self.separator = VocalSeparatorPlugin(self.model_manager, self.hw)
        self.aligner = ZeroMutationForcedAligner(self.model_manager, self.hw)
        self.asr = BlindASRPlugin(self.model_manager, self.hw)
        self.last_backends: dict = {}

    def unload_models(self) -> None:
        """Releases all AI inference sessions (RoFormer / MMS-FA / SOFA / ASR) to minimize idle RAM/VRAM."""
        for fn in (
            getattr(self.separator, "unload_model", None),
            getattr(self.aligner, "unload_models", None),
            getattr(self.asr, "unload_model", None),
        ):
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        gc.collect()

    def verify_runtime_and_models(self) -> dict:
        """Returns hardware inference runtime probes and health verification per model."""
        return {
            "runtime": probe_inference_runtimes(self.hw),
            "models": self.model_manager.verify_all_models(),
        }

    def process_song(
        self,
        audio_path: str | Path,
        lyrics_text: Optional[str],
        cache_dir: str | Path,
        title: str = "Untitled Song",
        artist: str = "Unknown Artist",
        language_hint: Optional[str] = None,
        enable_vocal_separation: bool = True,
        enable_tail_extension: bool = True,
        translations: Optional[List[Optional[str]]] = None,
        style_preset_override: Optional[dict] = None,
        use_sidecar: bool = False,
        line_windows: Optional[List[Tuple[int, int]]] = None,
        engine_preference: str = "auto",
        granularity: str = "cjk_char_en_word",
        auto_link_line: bool = True,
        existing_vocal_stem_path: Optional[str | Path] = None,
        existing_instrumental_path: Optional[str | Path] = None,
        progress_cb: Any = None,
        cancel_cb: Any = None,
        log_cb: Any = None,
    ) -> dict:
        """
        Runs the full AI sync pipeline and returns a `SongProject`-compatible dict.
        When `use_sidecar=True`, executes inside an isolated worker subprocess and releases
        all AI model RAM/VRAM upon completion.
        """
        def _check_cancel() -> None:
            if cancel_cb is not None and cancel_cb():
                raise PipelineCancelledError("AI pipeline cancelled by user")

        _check_cancel()
        if use_sidecar:
            from ai_worker.worker_server import AIWorkerSidecar

            with AIWorkerSidecar() as sidecar:
                result = sidecar.call(
                    "process_song",
                    {
                        "models_dir": str(self.model_manager.models_dir),
                        "audio_path": str(audio_path),
                        "lyrics_text": lyrics_text,
                        "cache_dir": str(cache_dir),
                        "title": title,
                        "artist": artist,
                        "language_hint": language_hint,
                        "enable_vocal_separation": enable_vocal_separation,
                        "enable_tail_extension": enable_tail_extension,
                        "translations": translations,
                        "style_preset_override": style_preset_override,
                        "line_windows": [list(w) for w in line_windows] if line_windows is not None else None,
                        "engine_preference": engine_preference,
                        "granularity": granularity,
                        "auto_link_line": auto_link_line,
                        "existing_vocal_stem_path": str(existing_vocal_stem_path) if existing_vocal_stem_path else None,
                        "existing_instrumental_path": str(existing_instrumental_path) if existing_instrumental_path else None,
                    },
                    cancel_cb=_check_cancel,
                    progress_cb=progress_cb, log_cb=log_cb,
                )
                reported = dict(sidecar.last_backends or {})
            reported["execution_mode"] = "sidecar_subprocess"
            self.last_backends = reported
            return result

        def _emit(pct: int, stage: str) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(pct, stage)
                except Exception:
                    pass

        def _log(msg: str) -> None:
            if log_cb is not None:
                try:
                    log_cb(msg)
                except Exception:
                    pass

        _check_cancel()
        src_audio = Path(audio_path)
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        _emit(2, "preparing_audio")
        _log(f"[Pipeline] Preparing audio: {src_audio.name}")
        processable_audio = ensure_processable_wav(
            src_audio, cache_path, cancel_cb=_check_cancel,
        )
        _check_cancel()

        try:
            # Step 1: Vocal Separation (Default ON)
            _emit(5, "vocal_separation")
            _log(f"[Pipeline] Step 1/3 Vocal separation (enabled={enable_vocal_separation})")
            is_blind_asr = not (lyrics_text is not None and lyrics_text.strip())
            sep_progress_ticks = [0]

            def _on_sep_progress(cur: int, tot: int) -> None:
                sep_progress_ticks[0] += 1
                _emit(5 + int(39 * (cur / max(1, tot))), "vocal_separation")

            sep_res = self.separator.separate(
                processable_audio,
                cache_path,
                skip_separation=not enable_vocal_separation,
                progress_cb=_on_sep_progress,
                cancel_cb=cancel_cb,
                log_cb=_log,
                prefer_fast_cpu=is_blind_asr,
                existing_vocal_stem_path=existing_vocal_stem_path,
                existing_instrumental_path=existing_instrumental_path,
            )
            _log(f"[Pipeline] Vocal separation done: backend={sep_res.backend_used}, duration={sep_res.duration_ms}ms")
            # Release heavy RoFormer model immediately before loading Step 2 alignment/ASR sessions
            self.separator.unload_model()
            gc.collect()
            _check_cancel()

            # Allocate Step 2 range dynamically: if vocal separation was skipped or reused
            # from cache (0 ticks), do not jump straight to 48%; give alignment/ASR 8%..95%.
            step2_start = 45 if sep_progress_ticks[0] > 0 else 8
            step2_span = 95 - step2_start

            # Step 2: Forced Alignment (Official TXT or Timed LRC/SRT) or Blind ASR
            _emit(step2_start, "forced_alignment" if not is_blind_asr else "asr_transcribe")
            if lyrics_text is not None and lyrics_text.strip():
                resolved_windows: Optional[List[Tuple[int, int]]] = line_windows
                parsed_cues: list[dict] = []
                if resolved_windows is None:
                    _plain, parsed_cues = parse_srt_or_lrc_lyrics(lyrics_text, suffix="")
                if parsed_cues:
                    lines_clean = [str(c["text"]) for c in parsed_cues]
                    roles = [str(c.get("role", "default")) for c in parsed_cues]
                    resolved_windows = [(int(c["start_ms"]), int(c["end_ms"])) for c in parsed_cues]
                else:
                    lines_clean, roles = parse_lyrics_with_roles(lyrics_text)
                _log(
                    f"[Pipeline] Step 2/3 Forced alignment ({len(lines_clean)} lines, "
                    f"cues={len(parsed_cues)}, engine={engine_preference}, lang={language_hint or 'auto'})"
                )
                aligned_lines: List[AlignedLine] = self.aligner.align_lyrics(
                    vocal_audio_path=sep_res.vocal_stem_path,
                    raw_lyrics_lines=lines_clean,
                    language_hint=language_hint,
                    roles=roles,
                    translations=translations,
                    enable_tail_extension=enable_tail_extension,
                    line_windows=resolved_windows,
                    engine_preference=engine_preference,
                    granularity=granularity,
                    auto_link_line=auto_link_line,
                    progress_cb=lambda cur, tot: _emit(
                        step2_start + int(step2_span * (cur / max(1, tot))), "forced_alignment"
                    ),
                    cancel_cb=cancel_cb,
                    log_cb=_log,
                )
                _check_cancel()
                _emit(96, "tail_extension")
                _log(f"[Pipeline] Step 3/3 Vowel tail refinement & project build (tail_ext={enable_tail_extension})")
                self.last_backends = {
                    "execution_mode": "in_process",
                    "separator": sep_res.backend_used,
                    "aligner": self.aligner.last_backend_used,
                    "asr": None,
                }
            else:
                _log(f"[Pipeline] Step 2/3 Blind ASR transcription (lang={language_hint or 'auto'})")
                aligned_lines = self.asr.transcribe(
                    vocal_audio_path=sep_res.vocal_stem_path,
                    language_hint=language_hint,
                    progress_cb=lambda cur, tot: _emit(
                        step2_start + int(step2_span * (cur / max(1, tot))), "asr_transcribe"
                    ),
                    cancel_cb=cancel_cb,
                    log_cb=_log,
                )
                _check_cancel()
                _emit(96, "asr_transcribe")
                _log(f"[Pipeline] ASR completed: {len(aligned_lines)} lines, backend={self.asr.last_backend_used}")
                self.last_backends = {
                    "execution_mode": "in_process",
                    "separator": sep_res.backend_used,
                    "aligner": None,
                    "asr": self.asr.last_backend_used,
                }
        finally:
            self.unload_models()

        info = sf.info(str(processable_audio))

        from karaoke_pybridge import default_project_json  # type: ignore

        project = json.loads(default_project_json())
        project["title"] = title
        project["artist"] = artist
        project["audio_path"] = str(processable_audio)
        project["source_media_path"] = str(src_audio)
        project["vocal_stem_path"] = sep_res.vocal_stem_path
        project["instrumental_audio_path"] = sep_res.instrumental_stem_path
        project["sample_rate"] = int(info.samplerate)
        project["duration_ms"] = sep_res.duration_ms
        if is_video_file(src_audio):
            project["background_media_path"] = str(src_audio)

        if style_preset_override:
            project["style_preset"].update(style_preset_override)

        serialized_lines = []
        for idx, al in enumerate(aligned_lines):
            d = asdict(al)
            d["layout_slot"] = "upper_left" if idx % 2 == 0 else "lower_right"
            d["pre_roll_ms"] = 1200
            d["post_roll_ms"] = 450
            serialized_lines.append(d)

        project["lines"] = serialized_lines
        _emit(100, "done")
        return project
