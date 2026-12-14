from __future__ import annotations

import importlib.machinery
import json
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf

from ai_worker.hardware_probe import HardwareCapabilities
from ai_worker.model_manager import ModelManager
from ai_worker.onnx_runtime_host import ONNXSessionHost
from ai_worker.pipeline import KaraokeAIPipeline
from ai_worker.plugins.vocal_separator import VocalSeparatorPlugin


def _make_dummy_onnx(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x08\x07\x12\x00" + b"\x00" * 2048)
    return path


def _make_fake_ort_module(session_cls):
    mod = types.ModuleType("onnxruntime")
    mod.__spec__ = importlib.machinery.ModuleSpec("onnxruntime", loader=None)

    class _GraphOptimizationLevel:
        ORT_ENABLE_ALL = 99

    class _SessionOptions:
        def __init__(self):
            self.intra_op_num_threads = 1
            self.inter_op_num_threads = 1
            self.graph_optimization_level = None

    mod.GraphOptimizationLevel = _GraphOptimizationLevel
    mod.SessionOptions = _SessionOptions
    mod.InferenceSession = session_cls
    mod.get_available_providers = lambda: ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    mod.preload_dlls = lambda *a, **kw: None
    return mod


def test_windows_nvidia_selects_cuda_and_warns_on_fallback(tmp_path: Path, monkeypatch):
    win_nv = HardwareCapabilities(
        os_name="Windows",
        arch="AMD64",
        target_platform="windows_nvidia",
        has_apple_silicon=False,
        has_metal=False,
        has_nvidia_cuda=True,
        gpu_name="NVIDIA GeForce RTX 5070",
        preferred_onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        has_videotoolbox=False,
        has_nvenc=True,
        ffmpeg_path="ffmpeg",
    )

    recorded_calls = []

    class _FakeCudaSession:
        def __init__(self, path, sess_options=None, providers=None):
            recorded_calls.append((Path(path).name, providers))

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self):
            return []

    fake_ort = _make_fake_ort_module(_FakeCudaSession)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    model_p = _make_dummy_onnx(tmp_path / "model.onnx")
    host = ONNXSessionHost(win_nv)
    assert host.load(model_p, model_type="vocal_separator") is True
    assert host.backend_name == "onnx:CUDAExecutionProvider"
    assert host.last_provider_warning is None
    assert len(recorded_calls) == 1
    assert recorded_calls[0][1][0] == ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})

    # Test silent fallback warning when ORT returns CPUExecutionProvider despite requesting CUDA
    class _SilentFallbackSession:
        def __init__(self, path, sess_options=None, providers=None):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_inputs(self):
            return []

    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(_SilentFallbackSession))
    host2 = ONNXSessionHost(win_nv)
    assert host2.load(model_p, model_type="vocal_separator") is True
    assert host2.backend_name == "onnx:CPUExecutionProvider"
    assert host2.last_provider_warning is not None
    assert "CPUExecutionProvider" in host2.last_provider_warning

    # Test exception fallback warning when CUDA provider init raises
    class _RaisingCudaSession:
        def __init__(self, path, sess_options=None, providers=None):
            first = providers[0]
            first_name = first[0] if isinstance(first, tuple) else first
            if first_name == "CUDAExecutionProvider":
                raise RuntimeError("cudaGetDeviceCount failed")

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_inputs(self):
            return []

    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(_RaisingCudaSession))
    host3 = ONNXSessionHost(win_nv)
    assert host3.load(model_p, model_type="vocal_separator") is True
    assert host3.backend_name == "onnx:CPUExecutionProvider"
    assert host3.last_provider_warning is not None
    assert "cudaGetDeviceCount failed" in host3.last_provider_warning


def test_macos_apple_silicon_coreml_options_boundary_cpu_and_runtime_fallback(tmp_path: Path, monkeypatch):
    mac_hw = HardwareCapabilities(
        os_name="Darwin",
        arch="arm64",
        target_platform="macos_apple_silicon",
        has_apple_silicon=True,
        has_metal=True,
        has_nvidia_cuda=False,
        gpu_name="Apple Silicon GPU (Metal / ANE)",
        preferred_onnx_providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
        has_videotoolbox=True,
        has_nvenc=False,
        ffmpeg_path="ffmpeg",
    )

    recorded_calls = []

    class _CoreMLWithRuntimeErrorSession:
        def __init__(self, path, sess_options=None, providers=None):
            self._providers = providers or ["CPUExecutionProvider"]
            recorded_calls.append((Path(path).name, self._providers))

        def get_providers(self):
            first = self._providers[0]
            first_name = first[0] if isinstance(first, tuple) else first
            if first_name == "CoreMLExecutionProvider":
                return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            return ["CPUExecutionProvider"]

        def get_inputs(self):
            return [types.SimpleNamespace(name="audio")]

        def get_modelmeta(self):
            return types.SimpleNamespace(custom_metadata_map={})

        def run(self, _out, feed):
            first = self._providers[0]
            first_name = first[0] if isinstance(first, tuple) else first
            if first_name == "CoreMLExecutionProvider":
                raise RuntimeError("CoreML op not supported at runtime")
            # Return [1, T, V] logits on CPU fallback
            t_len = max(2, len(next(iter(feed.values()))[0]) // 320)
            return [np.zeros((1, t_len, 8), dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(_CoreMLWithRuntimeErrorSession))

    model_dir = tmp_path / "sofa"
    model_p = _make_dummy_onnx(model_dir / "model.onnx")
    _make_dummy_onnx(model_dir / "boundary.onnx")
    (model_dir / "vocab.json").write_text(json.dumps({"<pad>": 0, "a": 1, "b": 2, "c": 3}), encoding="utf-8")

    host = ONNXSessionHost(mac_hw)
    assert host.load(model_p, model_type="ctc_aligner") is True
    assert host.backend_name == "onnx:CoreMLExecutionProvider+boundary"

    # model.onnx used CoreMLExecutionProvider with MLProgram + MLComputeUnits=ALL + ModelCacheDirectory
    main_call = [c for c in recorded_calls if c[0] == "model.onnx"][0]
    ep_entry = main_call[1][0]
    assert isinstance(ep_entry, tuple) and ep_entry[0] == "CoreMLExecutionProvider"
    assert ep_entry[1]["ModelFormat"] == "MLProgram"
    assert ep_entry[1]["MLComputeUnits"] == "ALL"
    assert "ModelCacheDirectory" in ep_entry[1]

    # boundary.onnx on macOS must stay on CPUExecutionProvider
    bnd_call = [c for c in recorded_calls if c[0] == "boundary.onnx"][0]
    assert bnd_call[1] == ["CPUExecutionProvider"]

    # Calling _run_ort triggers clean runtime fallback from CoreML to CPU
    logs = []
    out = host._run_ort({"audio": np.zeros((1, 1600), dtype=np.float32)}, log_cb=logs.append)
    assert len(out) == 1
    assert host.backend_name == "onnx:CPUExecutionProvider+boundary"
    assert host.last_provider_warning is not None
    assert "CoreML op not supported at runtime" in host.last_provider_warning
    assert any("falling back to CPUExecutionProvider" in m for m in logs)


def test_coreml_fixed_shape_ctc_chunk_padding_and_normalization(tmp_path: Path):
    mac_hw = HardwareCapabilities(
        os_name="Darwin",
        arch="arm64",
        target_platform="macos_apple_silicon",
        has_apple_silicon=True,
        has_metal=True,
        has_nvidia_cuda=False,
        gpu_name="Apple Silicon GPU (Metal / ANE)",
        preferred_onnx_providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
        has_videotoolbox=True,
        has_nvenc=False,
        ffmpeg_path="ffmpeg",
    )

    input_lengths = []
    chunk_stds = []

    class _FakeCoreMLCTCSession:
        def get_providers(self):
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self):
            return [types.SimpleNamespace(name="input_values")]

        def run(self, _out, feed):
            wav = feed["input_values"][0]
            input_lengths.append(len(wav))
            nonzero = wav[wav != 0.0]
            chunk_stds.append(float(nonzero.std()) if len(nonzero) else 0.0)
            t_out = max(1, len(wav) // 320)  # 50 Hz (20ms step)
            logits = np.zeros((1, t_out, 6), dtype=np.float32)
            return [logits]

    host = ONNXSessionHost(mac_hw)
    host._ort_session = _FakeCoreMLCTCSession()
    host._ctc_vocab = {"<blank>": 0, "<unk>": 1, "a": 2, "e": 3, "i": 4, "o": 5}
    host._backend_name = "onnx:CoreMLExecutionProvider"
    host._do_normalize_audio = True

    # 12 seconds @ 16kHz -> with chunk_sec=5.0, context_sec=1.0 -> 3 chunks, fixed len = (5+2)*16000 = 112000
    sr = 16000
    samples = (0.25 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr * 12, dtype=np.float32) / sr)).astype(np.float32)
    extracted = host.extract_song_ctc_emissions(samples, chunk_sec=5.0, context_sec=1.0)
    assert extracted is not None
    vocab_lp, bnd, step_ms = extracted
    assert bnd is None
    assert len(input_lengths) == 3
    assert all(n == 112000 for n in input_lengths)
    # 12s @ 50Hz = 600 frames
    assert vocab_lp.shape == (600, 6)
    assert 19.5 <= step_ms <= 20.5


def test_onnx_load_uses_fast_verification_without_throwaway_cpu_session(tmp_path: Path, monkeypatch):
    win_nv = HardwareCapabilities(
        os_name="Windows",
        arch="AMD64",
        target_platform="windows_nvidia",
        has_apple_silicon=False,
        has_metal=False,
        has_nvidia_cuda=True,
        gpu_name="NVIDIA GeForce RTX 5070",
        preferred_onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        has_videotoolbox=False,
        has_nvenc=True,
        ffmpeg_path="ffmpeg",
    )

    session_inits = []

    class _CountingSession:
        def __init__(self, path, sess_options=None, providers=None):
            session_inits.append(providers)

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self):
            return []

    monkeypatch.setitem(sys.modules, "onnxruntime", _make_fake_ort_module(_CountingSession))

    # Spy on hashlib.sha256 to prove verify_weight_file(fast=True) did NOT hash the file
    import ai_worker.onnx_runtime_host as host_mod

    orig_sha = host_mod._compute_sha256

    def _forbid_sha(path):
        raise AssertionError("ONNXSessionHost.load() must use fast=True and avoid full-file SHA-256 hashing")

    monkeypatch.setattr(host_mod, "_compute_sha256", _forbid_sha)
    try:
        model_p = _make_dummy_onnx(tmp_path / "roformer.onnx")
        host = ONNXSessionHost(win_nv)
        assert host.load(model_p, model_type="vocal_separator") is True
        assert len(session_inits) == 1
        assert session_inits[0][0] == ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
    finally:
        monkeypatch.setattr(host_mod, "_compute_sha256", orig_sha)


def test_vocal_separator_treats_coreml_as_gpu_ep(tmp_path: Path, monkeypatch):
    mac_hw = HardwareCapabilities(
        os_name="Darwin",
        arch="arm64",
        target_platform="macos_apple_silicon",
        has_apple_silicon=True,
        has_metal=True,
        has_nvidia_cuda=False,
        gpu_name="Apple Silicon GPU (Metal / ANE)",
        preferred_onnx_providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
        has_videotoolbox=True,
        has_nvenc=False,
        ffmpeg_path="ffmpeg",
    )
    mm = ModelManager(models_dir=tmp_path / "models")
    _make_dummy_onnx(mm.models_dir / "mel-band-roformer-kim-onnx" / "model.onnx")

    sr = 16000
    wav = tmp_path / "src.wav"
    pcm = (0.2 * np.sin(2.0 * np.pi * 300.0 * np.arange(sr, dtype=np.float32) / sr)).astype(np.float32)
    sf.write(str(wav), np.column_stack([pcm, pcm]), sr, subtype="PCM_16")

    plugin = VocalSeparatorPlugin(mm, mac_hw)
    load_calls = 0

    def _fake_load():
        nonlocal load_calls
        load_calls += 1

    monkeypatch.setattr(plugin, "load_model", _fake_load)
    res = plugin.separate(wav, tmp_path / "stems", prefer_fast_cpu=True)
    # Because CoreMLExecutionProvider is a GPU EP, prefer_fast_cpu must NOT bypass load_model()
    assert load_calls == 1
    assert res.backend_used != "stft_harmonic_midside_dsp(fast_cpu)"


def test_sidecar_pipeline_preserves_reported_backends(tmp_path: Path):
    sr = 44100
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    vocal = 0.4 * np.sin(2.0 * np.pi * 240.0 * t)
    wav = tmp_path / "sidecar_backends.wav"
    sf.write(str(wav), np.column_stack([vocal, vocal]).astype(np.float32), sr, subtype="PCM_16")

    mm = ModelManager(models_dir=tmp_path / "models")
    mm.provision_verified_local_weights("mel-band-roformer-kim-onnx")
    mm.provision_verified_local_weights("mms-fa-300m-onnx")

    pipeline = KaraokeAIPipeline(models_dir=mm.models_dir)
    proj = pipeline.process_song(
        audio_path=wav,
        lyrics_text="你好世界\nHello world",
        cache_dir=tmp_path / "cache",
        title="Sidecar Backends",
        use_sidecar=True,
    )
    assert len(proj["lines"]) == 2
    assert pipeline.last_backends["execution_mode"] == "sidecar_subprocess"
    assert pipeline.last_backends["separator"].startswith("ks_neural:")
    assert pipeline.last_backends["aligner"].startswith("mms-fa-300m-onnx:ks_neural:")
