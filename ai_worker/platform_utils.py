from __future__ import annotations

import os
import re
import shutil
import site
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_WINDOWS_ILLEGAL_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_CUDA_DLL_DIRS_REGISTERED = False
_CUDA_DLL_HANDLES: List[Any] = []


def register_cuda_dll_directories() -> None:
    """Registers pip-installed NVIDIA CUDA/cuDNN bin folders on Windows before loading ORT/CT2."""
    global _CUDA_DLL_DIRS_REGISTERED
    if _CUDA_DLL_DIRS_REGISTERED or sys.platform != "win32":
        return
    _CUDA_DLL_DIRS_REGISTERED = True

    roots: List[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp = Path(meipass)
        for cand in (mp / "nvidia", mp / "Lib" / "site-packages" / "nvidia"):
            if cand.is_dir():
                roots.append(cand)
    if getattr(sys, "frozen", False):
        exe_internal_nv = Path(sys.executable).resolve().parent / "_internal" / "nvidia"
        if exe_internal_nv.is_dir():
            roots.append(exe_internal_nv)

    site_bases: List[Path] = [Path(sys.prefix)]
    try:
        site_bases.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    for base in site_bases:
        cand_nv = base / "Lib" / "site-packages" / "nvidia"
        if cand_nv.is_dir():
            roots.append(cand_nv)
        cand_direct = base / "nvidia"
        if cand_direct.is_dir():
            roots.append(cand_direct)

    cur_path = os.environ.get("PATH", "")
    prepend_dirs: List[str] = []
    seen: set[str] = set()
    dll_dirs: set[Path] = set()
    cuda_path_env = os.environ.get("CUDA_PATH", "").strip()
    if cuda_path_env:
        for cuda_bin in (Path(cuda_path_env) / "bin", Path(cuda_path_env) / "bin" / "x64"):
            if cuda_bin.is_dir():
                dll_dirs.add(cuda_bin)
    for nv_root in roots:
        for bin_dir in sorted(nv_root.glob("*/bin")):
            if bin_dir.is_dir():
                dll_dirs.add(bin_dir)
        for dll_file in nv_root.rglob("*.dll"):
            dll_dirs.add(dll_file.parent)
    for bin_dir in sorted(dll_dirs):
        d_str = str(bin_dir.resolve())
        if d_str in seen:
            continue
        seen.add(d_str)
        if hasattr(os, "add_dll_directory"):
            try:
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(d_str))
            except OSError:
                pass
        if d_str not in cur_path:
            prepend_dirs.append(d_str)
    if prepend_dirs:
        os.environ["PATH"] = os.pathsep.join(prepend_dirs) + (os.pathsep + cur_path if cur_path else "")


def subprocess_no_window_kwargs() -> Dict[str, Any]:
    """Returns subprocess kwargs to suppress console windows on Windows."""
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def resolve_binary(name: str) -> Optional[str]:
    """Resolves a CLI binary (e.g. ffmpeg, ffprobe) from bundled packaging/bin or PATH."""
    exe = f"{name}.exe" if sys.platform == "win32" and not name.lower().endswith(".exe") else name
    bundled_candidates: List[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled_candidates.append(Path(meipass) / "bin" / exe)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        bundled_candidates.append(exe_dir / "_internal" / "bin" / exe)
        bundled_candidates.append(exe_dir / "bin" / exe)

    if getattr(sys, "frozen", False):
        for cand in bundled_candidates:
            try:
                if cand.is_file():
                    return str(cand)
            except OSError:
                continue

    found = shutil.which(name)
    if found:
        return found

    project_root = Path(__file__).resolve().parent.parent
    bundled_candidates.append(project_root / "packaging" / "bin" / exe)
    for cand in bundled_candidates:
        try:
            if cand.is_file():
                return str(cand)
        except OSError:
            continue
    return None


def sanitize_filename(name: str, fallback: str = "song") -> str:
    """Sanitizes a filename stem/name so it is valid on both Windows and macOS."""
    cleaned = _WINDOWS_ILLEGAL_FILENAME_RE.sub("_", str(name or "")).strip().rstrip(". ")
    return cleaned or fallback
