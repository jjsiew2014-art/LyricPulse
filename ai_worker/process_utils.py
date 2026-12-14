"""Bounded, cancellable I/O and cleanup for subprocesses owned by LyricPulse."""
from __future__ import annotations

import os
import queue
import shutil
import signal
import subprocess
import threading
import time
from collections import deque

from ai_worker.platform_utils import subprocess_no_window_kwargs


class TaskCancelledError(RuntimeError):
    pass


def check_cancel(cancel_cb=None):
    if cancel_cb and cancel_cb():
        raise TaskCancelledError("Task cancelled by user")


class _WindowsJob:
    def __init__(self, kernel, handle):
        self.kernel, self.handle = kernel, handle

    def terminate(self):
        return bool(self.handle and self.kernel.TerminateJobObject(self.handle, 1))

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


def _attach_windows_job(proc):
    # Kill-on-close also covers descendants when the sidecar parent exits unexpectedly.
    import ctypes
    from ctypes import wintypes as wt
    class BasicLimits(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                    ("flags", wt.DWORD), ("min_working_set", ctypes.c_size_t),
                    ("max_working_set", ctypes.c_size_t), ("active_process_limit", wt.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wt.DWORD), ("scheduling", wt.DWORD)]
    class IOCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]
    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", BasicLimits), ("io", IOCounters),
                    ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                    ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes, kernel.CreateJobObjectW.restype = [ctypes.c_void_p, wt.LPCWSTR], wt.HANDLE
    kernel.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    kernel.SetInformationJobObject.restype = wt.BOOL
    kernel.AssignProcessToJobObject.argtypes, kernel.AssignProcessToJobObject.restype = [wt.HANDLE, wt.HANDLE], wt.BOOL
    kernel.TerminateJobObject.argtypes, kernel.TerminateJobObject.restype = [wt.HANDLE, wt.UINT], wt.BOOL
    kernel.CloseHandle.argtypes, kernel.CloseHandle.restype = [wt.HANDLE], wt.BOOL
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        return None
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(handle, int(proc._handle))):
        kernel.CloseHandle(handle)
        return None
    return _WindowsJob(kernel, handle)


def start_owned_process(command, **kwargs):
    options = subprocess_no_window_kwargs()
    options.update(kwargs)
    if os.name == "nt":
        options["creationflags"] = options.get("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    proc = subprocess.Popen(command, **options)
    proc._lyricpulse_owned_group = True
    proc._lyricpulse_job = _attach_windows_job(proc) if os.name == "nt" else None
    return proc


def stop_owned_process(proc, grace=1.0):
    """Reap our child and its job/process group, never unrelated application processes."""
    owned = getattr(proc, "_lyricpulse_owned_group", False)
    job = getattr(proc, "_lyricpulse_job", None)
    try:
        if job is not None:
            job.terminate()
        elif owned and os.name != "nt":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        elif proc.poll() is None and owned and shutil.which("taskkill"):
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=max(3.0, grace), **subprocess_no_window_kwargs(),
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        else:
            proc.wait()
    finally:
        if job is not None:
            job.close()
        elif owned and os.name != "nt":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


class PipeTail:
    """Drain stderr/stdout concurrently while retaining only a bounded diagnostic tail."""
    def __init__(self, stream, limit=65536):
        self.stream = stream
        self.limit = limit
        self._parts = deque()
        self._size = 0
        self._lock = threading.Lock()
        self.thread = threading.Thread(target=self._read, name="LyricPulse-pipe-drain", daemon=True)
        self.thread.start()

    def _read(self):
        try:
            while True:
                data = self.stream.read(4096)
                if not data:
                    break
                with self._lock:
                    self._parts.append(data)
                    self._size += len(data)
                    while self._size > self.limit and self._parts:
                        excess = self._size - self.limit
                        head = self._parts.popleft()
                        if len(head) > excess:
                            self._parts.appendleft(head[excess:])
                            self._size -= excess
                        else:
                            self._size -= len(head)
        except (OSError, ValueError):
            pass

    @property
    def data(self):
        with self._lock:
            return b"".join(self._parts)

    @property
    def text(self):
        return self.data.decode("utf-8", errors="replace")

    def join(self):
        self.thread.join(timeout=3.0)
        if self.thread.is_alive():
            raise RuntimeError("Subprocess diagnostic pipe did not close")


class LineReader:
    """RPC response queue; the caller can poll cancellation instead of blocking on readline."""
    def __init__(self, stream):
        self.stream = stream
        self.lines = queue.Queue(maxsize=512)
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._read, name="LyricPulse-rpc-reader", daemon=True)
        self.thread.start()

    def _put(self, line):
        while not self.closed.is_set():
            try:
                self.lines.put(line, timeout=0.1)
                return
            except queue.Full:
                pass

    def _read(self):
        try:
            while not self.closed.is_set():
                line = self.stream.readline()
                self._put(line)
                if not line:
                    break
        except (OSError, ValueError):
            self._put(b"")

    def join(self):
        self.closed.set()
        self.thread.join(timeout=3.0)
        if self.thread.is_alive():
            raise RuntimeError("Subprocess RPC pipe did not close")


class PipeWriter:
    """One writer thread; caller-side deadlines also cover a child that stops reading stdin."""
    def __init__(self, proc):
        self.proc = proc
        self.requests = queue.Queue(maxsize=1)
        self.thread = threading.Thread(target=self._run, name="LyricPulse-pipe-writer", daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            request = self.requests.get()
            if request is None:
                return
            data, done, errors = request
            try:
                view = memoryview(data).cast("B")
                offset = 0
                while offset < len(view):
                    written = self.proc.stdin.write(view[offset:])
                    if not written:
                        raise BrokenPipeError("Subprocess stdin closed")
                    offset += written
                self.proc.stdin.flush()
            except Exception as exc:
                errors.append(exc)
            finally:
                done.set()

    def write(self, data, cancel_cb=None, timeout=30.0):
        check_cancel(cancel_cb)
        done, errors = threading.Event(), []
        self.requests.put((data, done, errors))
        deadline = time.monotonic() + timeout
        while not done.wait(0.05):
            check_cancel(cancel_cb)
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Subprocess stdin stalled for {timeout:g}s")
            if self.proc.poll() is not None:
                raise BrokenPipeError(f"Subprocess exited with code {self.proc.returncode}")
        check_cancel(cancel_cb)
        if errors:
            raise errors[0]

    def join(self):
        self.requests.put(None, timeout=3.0)
        self.thread.join(timeout=3.0)
        if self.thread.is_alive():
            raise RuntimeError("Subprocess writer did not stop")


def wait_process(proc, cancel_cb=None, timeout=120.0):
    deadline = time.monotonic() + timeout
    while proc.poll() is None:
        check_cancel(cancel_cb)
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Subprocess did not finish within {timeout:g}s")
        time.sleep(0.05)
    check_cancel(cancel_cb)
    return proc.wait()


def close_streams(proc):
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except (OSError, ValueError):
                pass


def run_cancellable(command, cancel_cb=None, timeout=600.0, text=True, **kwargs):
    check_cancel(cancel_cb)
    proc = start_owned_process(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)
    stdout, stderr = PipeTail(proc.stdout, limit=1048576), PipeTail(proc.stderr)
    try:
        code = wait_process(proc, cancel_cb, timeout)
    finally:
        stop_owned_process(proc)
        stdout.join()
        stderr.join()
        close_streams(proc)
    out, err = stdout.data, stderr.data
    if text:
        out, err = out.decode("utf-8", "replace"), err.decode("utf-8", "replace")
    return subprocess.CompletedProcess(command, code, out, err)


class FFmpegPipe:
    def __init__(self, command, cancel_cb=None, write_timeout=30.0, finish_timeout=120.0):
        check_cancel(cancel_cb)
        self.cancel_cb = cancel_cb
        self.write_timeout = write_timeout
        self.finish_timeout = finish_timeout
        self.proc = start_owned_process(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, bufsize=0,
        )
        self.stderr = PipeTail(self.proc.stderr)
        self.writer = PipeWriter(self.proc)

    def write(self, data):
        self.writer.write(data, self.cancel_cb, self.write_timeout)

    def finish(self):
        self.writer.join()
        self.proc.stdin.close()
        code = wait_process(self.proc, self.cancel_cb, self.finish_timeout)
        self.stderr.join()
        if code:
            raise RuntimeError(f"FFmpeg exited with code {code}: {self.stderr.text}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        stop_owned_process(self.proc)
        if self.writer.thread.is_alive():
            self.writer.join()
        self.stderr.join()
        close_streams(self.proc)
        if exc is not None and not isinstance(exc, TaskCancelledError) and self.stderr.text and self.stderr.text not in str(exc):
            # Keep the encoder diagnostic, not just Python's 'Broken pipe'.
            if hasattr(exc, "add_note"):
                exc.add_note(self.stderr.text)
            else:
                exc.args = (*exc.args, self.stderr.text)
        return False
