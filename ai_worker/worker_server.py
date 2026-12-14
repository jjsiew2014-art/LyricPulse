from __future__ import annotations

import argparse
import json
import os
import queue
import time
import threading
import subprocess
import sys
from dataclasses import asdict, dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ai_worker.onnx_runtime_host import probe_inference_runtimes
from ai_worker.process_utils import (
    LineReader, PipeTail, PipeWriter, check_cancel, close_streams,
    start_owned_process, stop_owned_process,
)
from ai_worker.platform_utils import subprocess_no_window_kwargs


@dataclass
class SharedAudioDescriptor:
    shm_name: str
    shape: Tuple[int, ...]
    dtype: str
    sample_rate: int
    nbytes: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shm_name": self.shm_name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "sample_rate": self.sample_rate,
            "nbytes": self.nbytes,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SharedAudioDescriptor":
        return cls(
            shm_name=str(data["shm_name"]),
            shape=tuple(int(x) for x in data["shape"]),
            dtype=str(data["dtype"]),
            sample_rate=int(data["sample_rate"]),
            nbytes=int(data["nbytes"]),
        )


class SharedAudioBuffer:
    """
    Zero-copy PCM audio transport across processes using `multiprocessing.shared_memory`.
    The producer owns creation & unlink via `cleanup()`; worker readers attach and detach cleanly.
    """

    def __init__(self, shm: shared_memory.SharedMemory, descriptor: SharedAudioDescriptor) -> None:
        self._shm: Optional[shared_memory.SharedMemory] = shm
        self.descriptor = descriptor

    @classmethod
    def create_from_array(
        cls,
        samples: np.ndarray,
        sample_rate: int,
    ) -> Tuple["SharedAudioBuffer", SharedAudioDescriptor]:
        arr = np.ascontiguousarray(samples, dtype=np.float32)
        shm = shared_memory.SharedMemory(create=True, size=max(1, arr.nbytes))
        try:
            view = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
            if arr.size > 0:
                view[:] = arr
            desc = SharedAudioDescriptor(
                shm_name=shm.name,
                shape=arr.shape,
                dtype=str(arr.dtype),
                sample_rate=int(sample_rate),
                nbytes=int(arr.nbytes),
            )
            return cls(shm, desc), desc
        except Exception:
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            raise

    @staticmethod
    def read_from_descriptor(desc: SharedAudioDescriptor) -> Tuple[np.ndarray, int]:
        shm = shared_memory.SharedMemory(name=desc.shm_name)
        try:
            view = np.ndarray(desc.shape, dtype=np.dtype(desc.dtype), buffer=shm.buf)
            copied = np.array(view, copy=True)
            return copied, desc.sample_rate
        finally:
            shm.close()

    def cleanup(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            finally:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass
                self._shm = None

    def __enter__(self) -> "SharedAudioBuffer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()


def _handle_rpc_request(method: str, params: Dict[str, Any]) -> Any:
    if method == "ping":
        return {"status": "ok", "pid": os.getpid()}

    if method == "probe_runtime":
        return probe_inference_runtimes()

    if method == "analyze_shared_audio":
        desc = SharedAudioDescriptor.from_dict(params["descriptor"])
        samples, sr = SharedAudioBuffer.read_from_descriptor(desc)
        mono = samples.mean(axis=1) if samples.ndim > 1 else samples
        rms_peak = float(np.sqrt(np.mean(mono ** 2) + 1e-12)) if len(mono) > 0 else 0.0
        max_abs = float(np.max(np.abs(mono))) if len(mono) > 0 else 0.0
        active_ratio = float(np.mean(np.abs(mono) > max(1e-4, rms_peak * 0.35))) if len(mono) > 0 else 0.0
        return {
            "pid": os.getpid(),
            "sample_rate": sr,
            "num_samples": int(len(mono)),
            "rms_peak": round(rms_peak, 6),
            "max_abs": round(max_abs, 6),
            "active_ratio": round(active_ratio, 4),
        }

    if method == "process_song":
        from ai_worker.pipeline import KaraokeAIPipeline

        models_dir = Path(params["models_dir"]) if params.get("models_dir") else None
        pipeline = KaraokeAIPipeline(models_dir=models_dir)
        raw_lw = params.get("line_windows")
        line_windows = (
            [(int(pair[0]), int(pair[1])) for pair in raw_lw]
            if isinstance(raw_lw, list)
            else None
        )
        result = pipeline.process_song(
            audio_path=params["audio_path"],
            lyrics_text=params.get("lyrics_text"),
            cache_dir=params["cache_dir"],
            title=params.get("title", "Untitled Song"),
            artist=params.get("artist", "Unknown Artist"),
            language_hint=params.get("language_hint"),
            enable_vocal_separation=bool(params.get("enable_vocal_separation", True)),
            enable_tail_extension=bool(params.get("enable_tail_extension", True)),
            translations=params.get("translations"),
            style_preset_override=params.get("style_preset_override"),
            use_sidecar=False,
            progress_cb=params.get("progress_cb"), log_cb=params.get("log_cb"),
            line_windows=line_windows,
            engine_preference=str(params.get("engine_preference", "auto")),
            granularity=str(params.get("granularity", "cjk_char_en_word")),
            auto_link_line=bool(params.get("auto_link_line", True)),
            existing_vocal_stem_path=params.get("existing_vocal_stem_path"),
            existing_instrumental_path=params.get("existing_instrumental_path"),
        )
        backends_cb = params.get("backends_cb")
        if callable(backends_cb):
            backends_cb(dict(pipeline.last_backends or {}))
        return result

    raise ValueError(f"Unknown RPC method: {method}")


class AIWorkerSidecar:
    """
    Isolated AI Sidecar process communicating via line-delimited JSON-RPC over stdio
    plus zero-copy SharedMemory audio buffers. Releasing the sidecar returns 100% of
    model RAM/VRAM back to the OS immediately after batch or song processing.
    """

    def __init__(self, python_executable: Optional[str] = None) -> None:
        self.python_executable = python_executable or sys.executable
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._reader = None
        self._writer = None
        self._stderr = None
        self._call_lock = threading.Lock()
        self._req_id = 0
        self.last_backends: Dict[str, Any] = {}

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self.is_running:
            return
        if self._proc is not None:
            self.shutdown()
        project_root = str(Path(__file__).resolve().parent.parent)
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{project_root}{os.pathsep}{existing_pp}" if existing_pp else project_root
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        command = ([self.python_executable, "--ai-worker-stdio"]
                   if getattr(sys, "frozen", False) and self.python_executable == sys.executable
                   else [self.python_executable, "-m", "ai_worker.worker_server", "--stdio"])
        self._proc = start_owned_process(
            command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0, env=env,
        )
        self._reader = LineReader(self._proc.stdout)
        self._writer = PipeWriter(self._proc)
        self._stderr = PipeTail(self._proc.stderr)

    def call(self, method: str, params: Optional[Dict[str, Any]] = None,
             *, cancel_cb=None, progress_cb=None, log_cb=None, backends_cb=None, timeout=3600.0) -> Any:
        deadline = time.monotonic() + timeout
        while not self._call_lock.acquire(timeout=0.05):
            check_cancel(cancel_cb)
            if time.monotonic() >= deadline:
                raise TimeoutError("AI sidecar is busy")
        try:
            check_cancel(cancel_cb)
            if method == "process_song":
                self.last_backends = {}
            if not self.is_running:
                self.start()
            proc, reader, writer, stderr = self._proc, self._reader, self._writer, self._stderr
            self._req_id += 1
            req_id = self._req_id
            payload = json.dumps({"id": req_id, "method": method, "params": params or {}}, ensure_ascii=False)
            writer.write((payload + "\n").encode("utf-8"), cancel_cb, timeout=10.0)
            while True:
                check_cancel(cancel_cb)
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"AI sidecar timed out on {method}")
                try:
                    line = reader.lines.get(timeout=0.05)
                except queue.Empty:
                    if proc.poll() is not None:
                        raise RuntimeError(f"AIWorkerSidecar exited: {stderr.text}")
                    continue
                if not line:
                    raise RuntimeError(f"AIWorkerSidecar EOF on {method}: {stderr.text}")
                resp = json.loads(line.decode("utf-8"))
                if resp.get("id") != req_id:
                    raise RuntimeError("AIWorkerSidecar RPC response mismatch")
                if resp.get("event") == "progress":
                    if progress_cb:
                        progress_cb(int(resp["pct"]), str(resp["stage"]))
                    continue
                if resp.get("event") == "log":
                    if log_cb:
                        log_cb(str(resp.get("message", "")))
                    continue
                if resp.get("event") == "backends":
                    self.last_backends = dict(resp.get("backends") or {})
                    if backends_cb:
                        backends_cb(dict(self.last_backends))
                    continue
                if resp.get("error"):
                    raise RuntimeError(f"AIWorkerSidecar error: {resp['error']}")
                return resp.get("result")
        except BaseException:
            if self._proc is not None:
                stop_owned_process(self._proc)
            raise
        finally:
            self._call_lock.release()

    def ping(self) -> Dict[str, Any]:
        return self.call("ping")

    def probe_runtime(self) -> Dict[str, Any]:
        return self.call("probe_runtime")

    def analyze_shared_audio(self, samples: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        buf, desc = SharedAudioBuffer.create_from_array(samples, sample_rate)
        with buf:
            return self.call("analyze_shared_audio", {"descriptor": desc.to_dict()})

    def shutdown(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.poll() is None and not self._call_lock.locked():
                try:
                    self.call("shutdown", timeout=1.0)
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        finally:
            stop_owned_process(proc)
            self._writer.join()
            self._reader.join()
            self._stderr.join()
            close_streams(proc)
            self._proc = None
            self._reader = self._writer = self._stderr = None

    def __enter__(self) -> "AIWorkerSidecar":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()


def configure_worker_stdio() -> None:
    """Restore redirected pipes for a frozen windowed executable's worker-only mode."""
    for name, fd, mode in (("stdin", 0, "r"), ("stdout", 1, "w")):
        if getattr(sys, name) is not None:
            continue
        try:
            stream = os.fdopen(fd, mode, encoding="utf-8", closefd=False)
        except OSError:
            if os.name != "nt":
                raise
            import ctypes
            import msvcrt
            from ctypes import wintypes as wt
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetStdHandle.argtypes, kernel.GetStdHandle.restype = [wt.DWORD], wt.HANDLE
            handle = kernel.GetStdHandle(wt.DWORD(-10 if fd == 0 else -11))
            if not handle or handle == ctypes.c_void_p(-1).value:
                raise RuntimeError("AI worker was not launched with redirected stdio")
            crt_fd = msvcrt.open_osfhandle(int(handle), os.O_RDONLY if fd == 0 else os.O_WRONLY)
            stream = os.fdopen(crt_fd, mode, encoding="utf-8")
        setattr(sys, name, stream)
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def worker_main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="LyricPulse AI Sidecar Worker")
    parser.add_argument("--stdio", action="store_true", help="Run JSON-RPC loop over stdio")
    args = parser.parse_args(argv)

    if not args.stdio:
        print(json.dumps(probe_inference_runtimes(), indent=2, ensure_ascii=False))
        return 0

    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    rpc_out = sys.stdout
    # Isolate stdout strictly for JSON-RPC frames; any accidental prints go to stderr
    sys.stdout = sys.stderr

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            method = str(req.get("method", ""))
            params = req.get("params") or {}
            if method == "shutdown":
                rpc_out.write(json.dumps({"id": req_id, "result": {"status": "bye"}}) + "\n")
                rpc_out.flush()
                break
            if method == "process_song":
                def emit_event(event, **values):
                    rpc_out.write(json.dumps({"id": req_id, "event": event, **values}, ensure_ascii=False) + "\n")
                    rpc_out.flush()
                params["progress_cb"] = lambda pct, stage: emit_event("progress", pct=pct, stage=stage)
                params["log_cb"] = lambda message: emit_event("log", message=message)
                params["backends_cb"] = lambda backends: emit_event("backends", backends=backends)
            result = _handle_rpc_request(method, params)
            rpc_out.write(json.dumps({"id": req_id, "result": result}, ensure_ascii=False) + "\n")
        except Exception as exc:
            rpc_out.write(json.dumps({"id": req_id, "error": str(exc)}, ensure_ascii=False) + "\n")
        rpc_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(worker_main())
