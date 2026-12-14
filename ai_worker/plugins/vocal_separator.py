from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from ai_worker.hardware_probe import HardwareCapabilities
from ai_worker.media_io import ensure_processable_wav
from ai_worker.model_manager import ModelManager
from ai_worker.onnx_runtime_host import ONNXSessionHost, PipelineCancelledError, verify_weight_file
from ai_worker.plugins.base import VocalSeparationResult


class VocalSeparatorPlugin:
    """
    Default-ON vocal separation plugin.
    Uses ONNX Runtime / KS Neural weights (CoreML / CUDA / CPU) when `mel-band-roformer-kim-onnx` is installed,
    and falls back to an offline Mid-Side + Harmonic-Percussive STFT vocal isolator so
    phase-accurate dry vocal stems and instrumental tracks work immediately out of the box.
    """

    MODEL_ID = "mel-band-roformer-kim-onnx"

    def __init__(self, model_manager: ModelManager, hw: HardwareCapabilities) -> None:
        self.model_manager = model_manager
        self.hw = hw
        self._session_host = ONNXSessionHost(hw)
        self._ort_session = None
        self._device = "cpu"
        self.last_backend_used = "unloaded"

    def plugin_info(self) -> dict:
        return {
            "name": "Mel-Band RoFormer / STFT Vocal Isolator",
            "model_id": self.MODEL_ID,
            "onnx_installed": self.model_manager.is_installed(self.MODEL_ID),
            "providers": self.hw.preferred_onnx_providers,
            "backend": self._session_host.backend_name,
            "license": "MIT",
        }

    def unload_model(self) -> None:
        """Releases loaded vocal separation ONNX/KS sessions to free RAM and VRAM."""
        self._session_host.unload()
        self._ort_session = None

    def load_model(self, device: str = "auto", compute_type: str = "float16") -> None:
        self._device = device
        entry = self.model_manager.get_entry_file(self.MODEL_ID)
        loaded = self._session_host.load(
            entry,
            model_type="roformer_stft",
            device=device,
            compute_type=compute_type,
        )
        self._ort_session = self._session_host._ort_session if loaded else None

    def separate(
        self,
        audio_path: str | Path,
        output_dir: str | Path,
        skip_separation: bool = False,
        progress_cb: Any = None,
        cancel_cb: Any = None,
        log_cb: Any = None,
        prefer_fast_cpu: bool = False,
        existing_vocal_stem_path: Optional[str | Path] = None,
        existing_instrumental_path: Optional[str | Path] = None,
    ) -> VocalSeparationResult:
        """
        Extracts `vocal_stem.wav` and `instrumental_stem.wav` from the input song.
        If `skip_separation=True` (acappella mode), passes the input directly as the vocal stem.
        """
        src = Path(audio_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        wav_src = ensure_processable_wav(src, out_dir)
        if existing_vocal_stem_path:
            ex_v = Path(existing_vocal_stem_path)
            if ex_v.is_file() and ex_v.stat().st_size > 44:
                try:
                    info_v = sf.info(str(ex_v))
                    ex_i = Path(existing_instrumental_path) if existing_instrumental_path else None
                    inst_str = str(ex_i) if (ex_i is not None and ex_i.is_file() and ex_i.stat().st_size > 44) else None
                    self.last_backend_used = "reused_project_stem"
                    if log_cb is not None:
                        log_cb(f"[VocalSeparator] Reusing existing vocal stem: {ex_v.name}")
                    return VocalSeparationResult(
                        vocal_stem_path=str(ex_v),
                        instrumental_stem_path=inst_str,
                        backend_used="reused_project_stem",
                        sample_rate=int(info_v.samplerate),
                        duration_ms=int(round((info_v.frames / max(1, info_v.samplerate)) * 1000.0)),
                    )
                except Exception:
                    pass

        data, sr = sf.read(str(wav_src), always_2d=True, dtype="float32")
        duration_ms = int(round((data.shape[0] / sr) * 1000.0))

        if skip_separation:
            mono = data.mean(axis=1)
            vocal_out = out_dir / f"{src.stem}_vocal_raw.wav"
            sf.write(str(vocal_out), mono, sr, subtype="PCM_16")
            self.last_backend_used = "acappella_passthrough"
            return VocalSeparationResult(
                vocal_stem_path=str(vocal_out),
                instrumental_stem_path=None,
                backend_used="acappella_passthrough",
                sample_rate=sr,
                duration_ms=duration_ms,
            )

        # Check cached stems BEFORE loading the heavy 464 MB ONNX model into memory
        entry_f = self.model_manager.get_entry_file(self.MODEL_ID)
        model_tag = f"{entry_f.stat().st_mtime_ns}:{entry_f.stat().st_size}" if entry_f and entry_f.exists() else "dsp"
        st = wav_src.stat()
        cache_key = hashlib.md5(
            f"{wav_src.resolve()}:{st.st_mtime_ns}:{st.st_size}:{model_tag}".encode("utf-8")
        ).hexdigest()[:12]
        vocal_out = out_dir / f"{src.stem}_{cache_key}_vocal_stem.wav"
        inst_out = out_dir / f"{src.stem}_{cache_key}_instrumental_stem.wav"

        if (
            vocal_out.exists()
            and vocal_out.stat().st_size > 44
            and inst_out.exists()
            and inst_out.stat().st_size > 44
        ):
            backend = "roformer_cached"
            self.last_backend_used = backend
            if log_cb is not None:
                log_cb(f"[VocalSeparator] Using cached vocal/instrumental stems ({vocal_out.name})")
            return VocalSeparationResult(
                vocal_stem_path=str(vocal_out),
                instrumental_stem_path=str(inst_out),
                backend_used=backend,
                sample_rate=sr,
                duration_ms=duration_ms,
            )

        # Also check any legacy cache key produced before backend suffix removal
        if entry_f is not None:
            for legacy_v in sorted(out_dir.glob(f"{src.stem}_*_vocal_stem.wav")):
                if legacy_v.name.endswith("_fast_vocal_stem.wav"):
                    continue
                legacy_i = Path(str(legacy_v).replace("_vocal_stem.wav", "_instrumental_stem.wav"))
                if legacy_v.stat().st_size > 44 and legacy_i.exists() and legacy_i.stat().st_size > 44:
                    self.last_backend_used = "roformer_cached"
                    if log_cb is not None:
                        log_cb(f"[VocalSeparator] Using existing cached stem ({legacy_v.name})")
                    return VocalSeparationResult(
                        vocal_stem_path=str(legacy_v),
                        instrumental_stem_path=str(legacy_i),
                        backend_used="roformer_cached",
                        sample_rate=sr,
                        duration_ms=duration_ms,
                    )

        has_gpu_ep = any(
            p in (self.hw.preferred_onnx_providers or ())
            for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "DmlExecutionProvider")
        )
        weight_rep = verify_weight_file(entry_f, fast=True) if entry_f is not None else None
        if (
            prefer_fast_cpu
            and not has_gpu_ep
            and weight_rep is not None
            and weight_rep.format == "onnx_protobuf"
        ):
            fast_vocal_out = out_dir / f"{src.stem}_{cache_key}_fast_vocal_stem.wav"
            fast_inst_out = out_dir / f"{src.stem}_{cache_key}_fast_instrumental_stem.wav"
            if (
                fast_vocal_out.exists()
                and fast_vocal_out.stat().st_size > 44
                and fast_inst_out.exists()
                and fast_inst_out.stat().st_size > 44
            ):
                backend = "fast_cpu_cached"
                self.last_backend_used = backend
                if log_cb is not None:
                    log_cb(f"[VocalSeparator] Using cached fast-CPU vocal/instrumental stems ({fast_vocal_out.name})")
                return VocalSeparationResult(
                    vocal_stem_path=str(fast_vocal_out),
                    instrumental_stem_path=str(fast_inst_out),
                    backend_used=backend,
                    sample_rate=sr,
                    duration_ms=duration_ms,
                )

            if log_cb is not None:
                log_cb("[VocalSeparator] CPU-only environment for ASR: using fast STFT vocal isolator (~1.5s)")
            vocals, inst = self._run_dsp_vocal_isolation(data, sr)
            backend = "stft_harmonic_midside_dsp(fast_cpu)"
            self.last_backend_used = backend
            sf.write(str(fast_vocal_out), vocals, sr, subtype="PCM_16")
            sf.write(str(fast_inst_out), inst, sr, subtype="PCM_16")
            return VocalSeparationResult(
                vocal_stem_path=str(fast_vocal_out),
                instrumental_stem_path=str(fast_inst_out),
                backend_used=backend,
                sample_rate=sr,
                duration_ms=duration_ms,
            )

        self.load_model()
        if self._session_host.last_provider_warning and log_cb is not None:
            log_cb(f"[VocalSeparator] {self._session_host.last_provider_warning}")

        if cancel_cb is not None and cancel_cb():
            raise PipelineCancelledError("Vocal separation cancelled by user")

        if self._session_host.is_loaded:
            # ONNX / KS neural RoFormer inference path when verified weights are installed
            try:
                vocals, inst = self._session_host.run_roformer_stft_separation(
                    data,
                    sr,
                    progress_cb=progress_cb,
                    cancel_cb=cancel_cb,
                    log_cb=log_cb,
                )
                backend = self._session_host.backend_name
            except PipelineCancelledError:
                raise
            except Exception as exc:
                if log_cb is not None:
                    log_cb(f"[VocalSeparator] RoFormer fallback to STFT DSP: {type(exc).__name__}: {exc}")
                vocals, inst = self._run_dsp_vocal_isolation(data, sr)
                backend = f"stft_harmonic_midside_dsp(fallback:{type(exc).__name__})"
        else:
            if log_cb is not None:
                log_cb("[VocalSeparator] Using STFT Mid-Side + HPSS vocal isolation")
            vocals, inst = self._run_dsp_vocal_isolation(data, sr)
            backend = "stft_harmonic_midside_dsp"

        self.last_backend_used = backend

        sf.write(str(vocal_out), vocals, sr, subtype="PCM_16")
        sf.write(str(inst_out), inst, sr, subtype="PCM_16")

        return VocalSeparationResult(
            vocal_stem_path=str(vocal_out),
            instrumental_stem_path=str(inst_out),
            backend_used=backend,
            sample_rate=sr,
            duration_ms=duration_ms,
        )

    def _run_onnx_separation(self, data: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        assert self._ort_session is not None
        inp_name = self._ort_session.get_inputs()[0].name
        stereo = data.T if data.shape[1] >= 2 else np.vstack([data[:, 0], data[:, 0]])
        tensor = stereo[np.newaxis, :2, :].astype(np.float32)
        outputs = self._ort_session.run(None, {inp_name: tensor})
        vocals = np.asarray(outputs[0]).squeeze().mean(axis=0).astype(np.float32)
        mix_mono = data.mean(axis=1)
        inst = (mix_mono[: len(vocals)] - vocals).astype(np.float32)
        return vocals, inst

    @staticmethod
    def _run_dsp_vocal_isolation(data: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Separates center-panned harmonic vocal energy from wide/percussive accompaniment
        using Mid-Side Wiener masking + HPSS median masks in STFT domain.
        """
        n_fft = 2048
        hop = 512

        if data.shape[1] >= 2:
            left = data[:, 0]
            right = data[:, 1]
            mid = 0.5 * (left + right)
            side = 0.5 * (left - right)
            freqs, _, z_mid = signal.stft(mid, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
            _, _, z_side = signal.stft(side, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
            mag_mid = np.abs(z_mid)
            mag_side = np.abs(z_side)
            # Center-pan mask isolates lead vocal from stereo reverb/instruments
            pan_mask = (mag_mid ** 2) / (mag_mid ** 2 + 1.6 * (mag_side ** 2) + 1e-9)
        else:
            mid = data[:, 0]
            freqs, _, z_mid = signal.stft(mid, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
            mag_mid = np.abs(z_mid)
            pan_mask = np.ones_like(mag_mid)

        # Harmonic-Percussive Separation (HPSS) softens drum/hi-hat transients
        harmonic = ndimage.median_filter(mag_mid, size=(1, 15))
        percussive = ndimage.median_filter(mag_mid, size=(15, 1))
        hpss_mask = (harmonic ** 2) / (harmonic ** 2 + percussive ** 2 + 1e-9)

        # Vocal fundamental + formant band emphasis (100 Hz - 7500 Hz)
        band_mask = np.where((freqs >= 100.0) & (freqs <= 7500.0), 1.0, 0.08)[:, np.newaxis]

        vocal_mask = np.clip(pan_mask * (0.45 + 0.55 * hpss_mask) * band_mask, 0.0, 1.0)
        z_vocal = z_mid * vocal_mask
        z_inst = z_mid * (1.0 - vocal_mask)

        _, vocal = signal.istft(z_vocal, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        _, inst = signal.istft(z_inst, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)

        target_len = data.shape[0]
        vocal = vocal[:target_len].astype(np.float32)
        inst = inst[:target_len].astype(np.float32)
        if len(vocal) < target_len:
            vocal = np.pad(vocal, (0, target_len - len(vocal)))
            inst = np.pad(inst, (0, target_len - len(inst)))
        return vocal, inst
