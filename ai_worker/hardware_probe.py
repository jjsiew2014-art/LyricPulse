from __future__ import annotations

import platform
import shutil
import subprocess
import threading
from dataclasses import dataclass, asdict
from typing import List, Optional

from ai_worker.platform_utils import (
    register_cuda_dll_directories,
    resolve_binary,
    subprocess_no_window_kwargs,
)


@dataclass
class HardwareCapabilities:
    os_name: str
    arch: str
    target_platform: str          # macos_apple_silicon | windows_nvidia | windows_cpu | linux_cpu
    has_apple_silicon: bool
    has_metal: bool
    has_nvidia_cuda: bool
    gpu_name: str
    preferred_onnx_providers: List[str]
    has_videotoolbox: bool
    has_nvenc: bool
    ffmpeg_path: str

    def to_dict(self) -> dict:
        return asdict(self)


def _check_nvidia_smi() -> tuple[bool, str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False, ""
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
            encoding="utf-8",
            errors="replace",
            **subprocess_no_window_kwargs(),
        ).strip()
        if out:
            return True, out.splitlines()[0].strip()
    except Exception:
        pass
    return False, ""


def _encoder_can_start(ffmpeg_path: str, encoder: str) -> bool:
    """A compiled encoder is not proof of a compatible GPU/driver on this PC."""
    args = [ffmpeg_path, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "lavfi", "-i", "color=black:size=128x128:rate=25",
            "-frames:v", "1", "-an", "-c:v", encoder]
    if encoder.endswith("videotoolbox"):
        args += ["-allow_sw", "1"]
    args += ["-f", "null", "-"]
    try:
        result = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=4, **subprocess_no_window_kwargs())
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _check_ffmpeg_encoders(ffmpeg_path: str) -> tuple[bool, bool]:
    if not ffmpeg_path:
        return False, False
    try:
        out = subprocess.check_output(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            stderr=subprocess.STDOUT,
            timeout=3,
            text=True,
            encoding="utf-8",
            errors="replace",
            **subprocess_no_window_kwargs(),
        )
        # Probe H.264 AND HEVC: old NVIDIA cards/drivers may advertise NVENC
        # while lacking the driver API or HEVC engine required by auto export.
        has_vt = all(codec in out and _encoder_can_start(ffmpeg_path, codec)
                     for codec in ("h264_videotoolbox", "hevc_videotoolbox"))
        has_nvenc = all(codec in out and _encoder_can_start(ffmpeg_path, codec)
                        for codec in ("h264_nvenc", "hevc_nvenc"))
        return has_vt, has_nvenc
    except Exception:
        return False, False


_HARDWARE_CACHE: Optional[HardwareCapabilities] = None
_HARDWARE_LOCK = threading.Lock()
_WARMUP_LOCK = threading.Lock()
_WARMUP_STARTED = False


def get_cached_hardware() -> Optional[HardwareCapabilities]:
    """Returns cached `HardwareCapabilities` without running subprocesses or blocking."""
    return _HARDWARE_CACHE


def make_placeholder_hardware(gpu_label: str = "Detecting...") -> HardwareCapabilities:
    """Returns an instant zero-subprocess HardwareCapabilities placeholder for immediate UI construction."""
    os_name = platform.system()
    arch = platform.machine().lower()
    is_apple_silicon = os_name == "Darwin" and arch in ("arm64", "aarch64")
    if is_apple_silicon:
        target_platform = "macos_apple_silicon"
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    elif os_name == "Windows":
        target_platform = "windows_cpu"
        providers = ["CPUExecutionProvider"]
    else:
        target_platform = "linux_cpu"
        providers = ["CPUExecutionProvider"]
    return HardwareCapabilities(
        os_name=os_name,
        arch=arch,
        target_platform=target_platform,
        has_apple_silicon=is_apple_silicon,
        has_metal=is_apple_silicon,
        has_nvidia_cuda=False,
        gpu_name=str(gpu_label),
        preferred_onnx_providers=providers,
        has_videotoolbox=is_apple_silicon,
        has_nvenc=False,
        ffmpeg_path="",
    )


def _detect_hardware_uncached() -> HardwareCapabilities:
    """Probes OS, CPU/GPU acceleration backends, ONNX providers, and FFmpeg HW encoders."""
    os_name = platform.system()
    arch = platform.machine().lower()
    is_apple_silicon = os_name == "Darwin" and arch in ("arm64", "aarch64")
    has_cuda, gpu_name = _check_nvidia_smi()

    ffmpeg_path = resolve_binary("ffmpeg") or ""
    has_vt, has_nvenc = _check_ffmpeg_encoders(ffmpeg_path)

    if is_apple_silicon:
        target_platform = "macos_apple_silicon"
        if not gpu_name:
            gpu_name = "Apple Silicon GPU (Metal / ANE)"
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    elif os_name == "Windows" and has_cuda:
        target_platform = "windows_nvidia"
        providers = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    elif os_name == "Windows":
        target_platform = "windows_cpu"
        gpu_name = "Windows CPU (AVX2)"
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        target_platform = "linux_cpu"
        if not gpu_name:
            gpu_name = f"{os_name} {arch} CPU"
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if has_cuda else ["CPUExecutionProvider"]

    # Filter against installed onnxruntime providers if onnxruntime is present
    try:
        register_cuda_dll_directories()
        import onnxruntime as ort  # type: ignore

        avail = set(ort.get_available_providers())
        # CPU ORT's preload_dlls can print diagnostics into the sidecar's JSON
        # channel; CUDA DLL loading is neither needed nor useful in CPU builds.
        if has_cuda and "CUDAExecutionProvider" in avail and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        filtered = [p for p in providers if p in avail]
        if filtered:
            providers = filtered
    except Exception:
        pass

    return HardwareCapabilities(
        os_name=os_name,
        arch=arch,
        target_platform=target_platform,
        has_apple_silicon=is_apple_silicon,
        has_metal=is_apple_silicon,
        has_nvidia_cuda=has_cuda,
        gpu_name=gpu_name,
        preferred_onnx_providers=providers,
        has_videotoolbox=has_vt,
        has_nvenc=has_nvenc,
        ffmpeg_path=ffmpeg_path,
    )


def detect_hardware(force_refresh: bool = False) -> HardwareCapabilities:
    """Probes OS, CPU/GPU acceleration backends, ONNX providers, and FFmpeg HW encoders (cached)."""
    global _HARDWARE_CACHE
    if not force_refresh and _HARDWARE_CACHE is not None:
        return _HARDWARE_CACHE
    with _HARDWARE_LOCK:
        if not force_refresh and _HARDWARE_CACHE is not None:
            return _HARDWARE_CACHE
        caps = _detect_hardware_uncached()
        _HARDWARE_CACHE = caps
        return caps


def start_background_hardware_and_runtime_warmup() -> None:
    """Warms up hardware capabilities and inference runtime caches once in a daemon thread."""
    global _WARMUP_STARTED
    with _WARMUP_LOCK:
        if _WARMUP_STARTED:
            return
        _WARMUP_STARTED = True

    def _worker() -> None:
        try:
            hw = detect_hardware()
            from ai_worker.onnx_runtime_host import probe_inference_runtimes

            probe_inference_runtimes(hw)
        except Exception:
            pass

    t = threading.Thread(target=_worker, name="lyricpulse-hw-warmup", daemon=True)
    t.start()
