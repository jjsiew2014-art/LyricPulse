"""Branded Spectrum Dark Crimson Setup Wizard for LyricPulse v0.1.0."""
from __future__ import annotations

import argparse
import base64
import ctypes
import io
import json
import os
import stat
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Dict, List, Optional

from app.first_run import FIRST_RUN_SETTINGS, canonical_language

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

APP_NAME = "LyricPulse"
APP_VERSION = "0.1.0"
APP_SETUP_TITLE = f"{APP_NAME} v{APP_VERSION} Setup"
APP_ID_SETUP = "com.lyricpulse.setup"

# Spectrum Dark Crimson tokens synchronized with app/ui/theme.py
C_MAIN_BG = "#161616"
C_PANEL_BG = "#232323"
C_ELEVATED_BG = "#2D2D2D"
C_SURFACE_DEEP = "#181818"
C_CHROME_BAR = "#1D1D1D"
C_BORDER = "#383838"
C_BORDER_SUBTLE = "#2B2B2B"
C_TEXT_PRIMARY = "#E5E5E5"
C_TEXT_SECONDARY = "#9E9E9E"
C_TEXT_MUTED = "#6E6E6E"
C_ACCENT = "#E82D58"
C_ACCENT_HOVER = "#CF1F48"
C_ACCENT_BG = "#461724"
C_ACCENT_LIGHT = "#FF6B8A"
C_SUCCESS = "#26A96C"
C_SUCCESS_BG = "#153224"
C_ERROR = "#E04F5F"
C_ERROR_BG = "#38181D"

STRINGS: Dict[str, Dict[str, str]] = {
    "zh_CN": {
        "win_title": f"{APP_NAME} v{APP_VERSION} 安装向导",
        "step_1": "1. 安装选项",
        "step_2": "2. 正在安装",
        "step_3": "3. 安装完成",
        "hero_title": f"{APP_NAME} Studio",
        "hero_sub": "AI 智能歌词对齐 · 双行卡拉 OK 字幕制作与渲染工具",
        "badge_ver": f"v{APP_VERSION} · Windows x64",
        "lbl_dir": "安装目录",
        "btn_browse": "浏览...",
        "browse_title": f"选择 {APP_NAME} 安装目录",
        "chk_desktop": "创建桌面快捷方式",
        "chk_startmenu": "创建开始菜单快捷方式",
        "note_no_admin": "默认安装至当前用户本地目录，无需管理员权限；已内置 FFmpeg 与全部运行时组件。",
        "btn_cancel": "取消",
        "btn_install": "立即安装",
        "installing_title": f"正在安装 {APP_NAME} v{APP_VERSION}...",
        "installing_sub": "正在解压核心程序、字幕渲染引擎与音视频组件，请稍候。",
        "status_prepare": "正在准备安装环境...",
        "status_extract": "正在安装：{name}",
        "status_shortcuts": "正在创建快捷方式与卸载信息...",
        "done_title": f"{APP_NAME} 安装完成",
        "done_sub": "所有程序文件与快捷方式已就绪，现在即可开始制作卡拉 OK 歌词视频。",
        "done_path_lbl": "已安装至：",
        "chk_launch": f"立即启动 {APP_NAME}",
        "btn_finish": "完成",
        "err_title": "安装未能完成",
        "err_payload": "未找到有效安装包数据，请重新下载完整安装程序。",
        "btn_close": "关闭",
        "btn_back": "返回",
    },
    "zh_TW": {
        "win_title": f"{APP_NAME} v{APP_VERSION} 安裝精靈",
        "step_1": "1. 安裝選項",
        "step_2": "2. 正在安裝",
        "step_3": "3. 安裝完成",
        "hero_title": f"{APP_NAME} Studio",
        "hero_sub": "AI 智慧歌詞對齊 · 雙行卡拉 OK 字幕製作與算繪工具",
        "badge_ver": f"v{APP_VERSION} · Windows x64",
        "lbl_dir": "安裝資料夾",
        "btn_browse": "瀏覽...",
        "browse_title": f"選擇 {APP_NAME} 安裝資料夾",
        "chk_desktop": "建立桌面捷徑",
        "chk_startmenu": "建立開始功能表捷徑",
        "note_no_admin": "預設安裝至目前使用者本機目錄，無需系統管理員權限；已內建 FFmpeg 與執行元件。",
        "btn_cancel": "取消",
        "btn_install": "立即安裝",
        "installing_title": f"正在安裝 {APP_NAME} v{APP_VERSION}...",
        "installing_sub": "正在解壓縮核心程式、字幕算繪引擎與影音元件，請稍候。",
        "status_prepare": "正在準備安裝環境...",
        "status_extract": "正在安裝：{name}",
        "status_shortcuts": "正在建立捷徑與解除安裝資訊...",
        "done_title": f"{APP_NAME} 安裝完成",
        "done_sub": "所有程式檔案與捷徑皆已就緒，現在即可開始製作卡拉 OK 歌詞影片。",
        "done_path_lbl": "已安裝至：",
        "chk_launch": f"立即啟動 {APP_NAME}",
        "btn_finish": "完成",
        "err_title": "安裝未能完成",
        "err_payload": "找不到有效安裝封裝資料，請重新下載完整安裝程式。",
        "btn_close": "關閉",
        "btn_back": "返回",
    },
    "en_US": {
        "win_title": f"{APP_NAME} v{APP_VERSION} Setup",
        "step_1": "1. Options",
        "step_2": "2. Installing",
        "step_3": "3. Complete",
        "hero_title": f"{APP_NAME} Studio",
        "hero_sub": "AI Lyric Alignment · Karaoke Subtitle Studio & Video Renderer",
        "badge_ver": f"v{APP_VERSION} · Windows x64",
        "lbl_dir": "Install Folder",
        "btn_browse": "Browse...",
        "browse_title": f"Choose {APP_NAME} Install Folder",
        "chk_desktop": "Create Desktop shortcut",
        "chk_startmenu": "Create Start Menu shortcut",
        "note_no_admin": "Installs cleanly into your user folder without UAC elevation; bundles FFmpeg & runtime libraries.",
        "btn_cancel": "Cancel",
        "btn_install": "Install Now",
        "installing_title": f"Installing {APP_NAME} v{APP_VERSION}...",
        "installing_sub": "Extracting core studio binaries, Rust subtitle compiler, and media tools.",
        "status_prepare": "Preparing installation...",
        "status_extract": "Installing: {name}",
        "status_shortcuts": "Creating shortcuts & uninstaller...",
        "done_title": f"{APP_NAME} Setup Complete",
        "done_sub": "All studio files and shortcuts are ready. Launch LyricPulse to get started.",
        "done_path_lbl": "Installed to:",
        "chk_launch": f"Launch {APP_NAME} now",
        "btn_finish": "Finish",
        "err_title": "Installation Failed",
        "err_payload": "Installer payload was not found or is corrupted.",
        "btn_close": "Close",
        "btn_back": "Back",
    },
}


class SubFileReader(io.RawIOBase):
    """Zero-copy seekable binary slice reader over an embedded archive region inside an EXE."""

    def __init__(self, path: Path, offset: int, size: int) -> None:
        super().__init__()
        self._fp = open(path, "rb")
        self._offset = int(offset)
        self._size = int(size)
        self._pos = 0
        self._fp.seek(self._offset, os.SEEK_SET)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        self._pos = min(new_pos, self._size)
        self._fp.seek(self._offset + self._pos, os.SEEK_SET)
        return self._pos

    def read(self, size: int = -1) -> bytes:
        remaining = max(0, self._size - self._pos)
        if size is None or size < 0:
            to_read = remaining
        else:
            to_read = min(int(size), remaining)
        if to_read <= 0:
            return b""
        data = self._fp.read(to_read)
        self._pos += len(data)
        return data

    def readinto(self, buffer) -> int:
        remaining = max(0, self._size - self._pos)
        if remaining <= 0:
            return 0
        mv = memoryview(buffer).cast("B")
        to_read = min(len(mv), remaining)
        chunk = self._fp.read(to_read)
        n = len(chunk)
        mv[:n] = chunk
        self._pos += n
        return n

    def close(self) -> None:
        if not self.closed:
            try:
                self._fp.close()
            finally:
                super().close()


def _resource_path(filename: str) -> Optional[Path]:
    cands = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cands.append(Path(meipass) / filename)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        cands.append(exe_dir / filename)
        cands.append(exe_dir / "_internal" / filename)
    here = Path(__file__).resolve()
    cands.append(here.parent / filename)
    cands.append(here.parent.parent / filename)
    for p in cands:
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def _load_logo_icon() -> QIcon:
    png_path = _resource_path("LyricPulse_logo.png")
    icon = QIcon()
    if png_path is not None:
        img = QImage(str(png_path))
        if not img.isNull():
            for sz in (16, 24, 32, 48, 64, 128, 256):
                canvas = QPixmap(sz, sz)
                canvas.fill(Qt.GlobalColor.transparent)
                scaled = img.scaled(
                    sz,
                    sz,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                p = QPainter(canvas)
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                p.drawImage((sz - scaled.width()) // 2, (sz - scaled.height()) // 2, scaled)
                p.end()
                icon.addPixmap(canvas)
            return icon
    ico_path = _resource_path("LyricPulse.ico")
    if ico_path is not None:
        return QIcon(str(ico_path))
    return icon


def _load_logo_pixmap(size: int) -> QPixmap:
    png_path = _resource_path("LyricPulse_logo.png")
    if png_path is None:
        return QPixmap()
    img = QImage(str(png_path))
    if img.isNull():
        return QPixmap()
    dpr = 2
    px = int(size * dpr)
    scaled = img.scaled(
        px,
        px,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    pm = QPixmap.fromImage(scaled)
    pm.setDevicePixelRatio(float(dpr))
    return pm


def _apply_windows_dark_titlebar(win: QWidget) -> None:
    if sys.platform != "win32":
        return
    try:
        hwnd = int(win.winId())
        val = ctypes.c_int(1)
        dwmapi = ctypes.windll.dwmapi  # type: ignore[attr-defined]
        res = dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
        if res != 0:
            dwmapi.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(val), ctypes.sizeof(val))
    except Exception:
        pass


def _default_install_dir() -> str:
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return str(Path(local_app) / "Programs" / APP_NAME)


def _run_ps_encoded(script: str) -> None:
    if sys.platform != "win32":
        return
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    kwargs: dict = {}
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-EncodedCommand",
            encoded,
        ],
        capture_output=True,
        text=True,
        **kwargs,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f"PowerShell failed ({proc.returncode})")


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


INSTALL_MANIFEST = "lyricpulse-install.json"


def _write_uninstaller(install_dir: Path, output_dir: Optional[Path] = None) -> None:
    output_dir = output_dir or install_dir
    ps1_path = output_dir / "uninstall.ps1"
    cmd_path = output_dir / "Uninstall.cmd"
    # Only installation-owned files may be removed. Never rd /s or recursively
    # delete the user's selected directory, models, projects or cache.
    ps1_content = r"""$ErrorActionPreference = 'Stop'
$InstallDir = __INSTALL_DIR__
$AppName = __APP_NAME__
$ManifestPath = Join-Path $InstallDir 'lyricpulse-install.json'
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($Manifest.app -ne $AppName) { throw 'Invalid installation manifest; uninstall aborted' }
$RootPrefix = [IO.Path]::GetFullPath($InstallDir).TrimEnd('\') + '\'
$ExePath = Join-Path $InstallDir 'LyricPulse.exe'
Get-Process -Name LyricPulse -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $ExePath } | Stop-Process -Force
Start-Sleep -Milliseconds 500
$Dirs = @{}
foreach ($Relative in $Manifest.files) {
    if ([IO.Path]::IsPathRooted($Relative) -or $Relative.Contains(':')) { throw 'Unsafe manifest path' }
    $Target = [IO.Path]::GetFullPath((Join-Path $InstallDir $Relative))
    if (-not $Target.StartsWith($RootPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe manifest path' }
    if (Test-Path -LiteralPath $Target -PathType Leaf) { Remove-Item -LiteralPath $Target -Force -ErrorAction SilentlyContinue }
    $Parent = [IO.Path]::GetDirectoryName($Target)
    while ($Parent.StartsWith($RootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        $Dirs[$Parent] = $true
        $Parent = [IO.Path]::GetDirectoryName($Parent)
    }
}
foreach ($Dir in ($Dirs.Keys | Sort-Object Length -Descending)) {
    try { [IO.Directory]::Delete($Dir, $false) } catch { }
}
$DesktopLink = Join-Path ([Environment]::GetFolderPath('Desktop')) ($AppName + '.lnk')
$StartMenuDir = Join-Path ([Environment]::GetFolderPath('Programs')) $AppName
Remove-Item -LiteralPath $DesktopLink -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath (Join-Path $StartMenuDir ($AppName + '.lnk')) -Force -ErrorAction SilentlyContinue
try { [IO.Directory]::Delete($StartMenuDir, $false) } catch { }
Remove-Item -LiteralPath ('HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\' + $AppName) -Recurse -Force -ErrorAction SilentlyContinue
try { [IO.Directory]::Delete($InstallDir, $false) } catch { }
""".replace("__INSTALL_DIR__", _ps_quote(str(install_dir))).replace("__APP_NAME__", _ps_quote(APP_NAME))
    ps1_path.write_text(ps1_content, encoding="utf-8-sig")
    cmd_content = (
        "@echo off\r\nsetlocal\r\n"
        "powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"%~dp0uninstall.ps1\"\r\n"
        "if errorlevel 1 exit /b 1\r\n"
        "del /q \"%~f0\"\r\n"
    )
    cmd_path.write_text(cmd_content, encoding="utf-8")


def _create_shortcuts(install_dir: Path, desktop: bool, start_menu: bool) -> None:
    exe_path = install_dir / f"{APP_NAME}.exe"
    if not exe_path.is_file():
        return
    if not desktop and not start_menu:
        return
    target_q = _ps_quote(str(exe_path))
    workdir_q = _ps_quote(str(install_dir))
    icon_q = _ps_quote(f"{exe_path},0")
    desc_q = _ps_quote(f"{APP_NAME} v{APP_VERSION}")
    app_q = _ps_quote(APP_NAME)
    lines = [
        "$ErrorActionPreference = 'Stop'",
        "$ws = New-Object -ComObject WScript.Shell",
        "function Make-Shortcut([string]$lnkPath) {",
        "  $parent = Split-Path -Parent $lnkPath",
        "  if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }",
        "  $sc = $ws.CreateShortcut($lnkPath)",
        f"  $sc.TargetPath = {target_q}",
        f"  $sc.WorkingDirectory = {workdir_q}",
        f"  $sc.IconLocation = {icon_q}",
        f"  $sc.Description = {desc_q}",
        "  $sc.Save()",
        "}",
    ]
    if desktop:
        lines.append(f"Make-Shortcut (Join-Path ([Environment]::GetFolderPath('Desktop')) ({app_q} + '.lnk'))")
    if start_menu:
        lines.append(
            f"Make-Shortcut (Join-Path (Join-Path ([Environment]::GetFolderPath('Programs')) {app_q}) ({app_q} + '.lnk'))"
        )
    _run_ps_encoded("\n".join(lines))


def _register_uninstall_entry(install_dir: Path, total_bytes: int) -> None:
    if sys.platform != "win32":
        return
    import winreg

    exe_path = install_dir / f"{APP_NAME}.exe"
    uninstall_cmd = install_dir / "Uninstall.cmd"
    key_path = rf"Software\Microsoft\Windows\CurrentVersion\Uninstall\{APP_NAME}"
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_path) as k:
        winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, APP_NAME)
        winreg.SetValueEx(k, "DisplayVersion", 0, winreg.REG_SZ, APP_VERSION)
        winreg.SetValueEx(k, "Publisher", 0, winreg.REG_SZ, APP_NAME)
        winreg.SetValueEx(k, "DisplayIcon", 0, winreg.REG_SZ, f"{exe_path},0")
        winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ, str(install_dir))
        winreg.SetValueEx(k, "UninstallString", 0, winreg.REG_SZ, f'"{uninstall_cmd}"')
        winreg.SetValueEx(k, "NoModify", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(k, "NoRepair", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(k, "EstimatedSize", 0, winreg.REG_DWORD, max(1, total_bytes // 1024))


def perform_install(
    install_dir: Path,
    payload_exe: Optional[Path],
    payload_offset: int,
    payload_size: int,
    payload_zip: Optional[Path],
    create_desktop: bool,
    create_startmenu: bool,
    register_uninstaller: bool,
    progress_cb=None,
    language: str = "en_US",
) -> None:
    selected_language = canonical_language(language)
    if selected_language is None:
        raise ValueError("Unsupported installer language")
    install_dir = Path(install_dir).resolve()
    if install_dir == Path(install_dir.anchor):
        raise ValueError("Choose a dedicated application folder, not a drive root")
    if install_dir.exists() and any(install_dir.iterdir()):
        marker = install_dir / INSTALL_MANIFEST
        known_install = False
        if marker.is_file():
            try:
                known_install = json.loads(marker.read_text(encoding="utf-8"))["app"] == APP_NAME
            except (ValueError, KeyError):
                pass
        legacy_install = (install_dir.name == APP_NAME and (install_dir / f"{APP_NAME}.exe").is_file()
                          and (install_dir / "Uninstall.cmd").is_file() and (install_dir / "_internal").is_dir())
        if not (known_install or legacy_install):
            raise ValueError("Installation folder is not empty; choose a dedicated empty LyricPulse folder")
    if payload_zip is not None and payload_zip.is_file():
        stream = open(payload_zip, "rb")
    elif payload_exe is not None and payload_exe.is_file() and payload_size > 0:
        stream = SubFileReader(payload_exe, payload_offset, payload_size)
    else:
        raise FileNotFoundError("Installer archive payload not found")

    total_uncompressed = 0
    try:
        with zipfile.ZipFile(stream, "r") as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            validated = []
            seen = set()
            for info in infos:
                name = info.filename.replace("\\", "/")
                rel = PurePosixPath(name)
                win = PureWindowsPath(name)
                if (rel.is_absolute() or win.drive or ".." in rel.parts or ":" in name
                        or stat.S_ISLNK(info.external_attr >> 16) or not rel.parts
                        or any(part.rstrip(". ") != part for part in rel.parts)):
                    raise ValueError(f"Unsafe installer payload entry: {info.filename}")
                key = rel.as_posix().casefold()
                reserved = os.path.isreserved(name) if hasattr(os.path, "isreserved") else win.is_reserved()
                if reserved or key in seen or key in {INSTALL_MANIFEST.casefold(), FIRST_RUN_SETTINGS.casefold(), "uninstall.ps1", "uninstall.cmd"}:
                    raise ValueError(f"Duplicate or reserved installer payload entry: {name}")
                seen.add(key)
                validated.append((info, Path(*rel.parts)))
            if f"{APP_NAME}.exe".casefold() not in seen or not any(name.startswith("_internal/") for name in seen):
                raise ValueError("Payload is missing the standalone executable or its runtime directory")
            total_bytes = sum(info.file_size for info, _ in validated)
            install_dir.parent.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(install_dir.parent).free < total_bytes + 64 * 1024 * 1024:
                raise OSError("Not enough free disk space to stage the installation safely")
            with tempfile.TemporaryDirectory(prefix="LyricPulse-install-", dir=install_dir.parent) as temp:
                stage = Path(temp) / "staged"
                backup = Path(temp) / "backup"
                stage.mkdir()
                for info, rel in validated:
                    target = stage / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src_f, target.open("xb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f, length=256 * 1024)
                    total_uncompressed += info.file_size
                    if progress_cb is not None:
                        progress_cb(min(94, int(total_uncompressed * 94 / max(1, total_bytes))), rel.name)
                (stage / FIRST_RUN_SETTINGS).write_text(
                    json.dumps({"ui_lang": selected_language}, ensure_ascii=False, indent=2), encoding="utf-8")
                owned = [rel.as_posix() for _, rel in validated] + [FIRST_RUN_SETTINGS, "uninstall.ps1", "Uninstall.cmd", INSTALL_MANIFEST]
                (stage / INSTALL_MANIFEST).write_text(json.dumps({"app": APP_NAME, "version": APP_VERSION,
                                                                "files": owned}, ensure_ascii=False, indent=2), encoding="utf-8")
                _write_uninstaller(install_dir, output_dir=stage)
                install_dir.mkdir(parents=True, exist_ok=True)
                committed = []
                try:
                    for relative in owned:
                        rel = Path(relative)
                        target = install_dir / rel
                        target.resolve().relative_to(install_dir)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        saved = None
                        if target.exists():
                            saved = backup / rel
                            saved.parent.mkdir(parents=True, exist_ok=True)
                            os.replace(target, saved)
                        entry = {"target": target, "backup": saved, "published": False}
                        committed.append(entry)
                        os.replace(stage / rel, target)
                        entry["published"] = True
                except Exception as original_error:
                    rollback_errors = []
                    for entry in reversed(committed):
                        try:
                            if entry["published"]:
                                entry["target"].unlink(missing_ok=True)
                            if entry["backup"] is not None:
                                os.replace(entry["backup"], entry["target"])
                        except OSError as rollback_error:
                            rollback_errors.append(str(rollback_error))
                    if rollback_errors and backup.exists():
                        recovery = install_dir.parent / ("LyricPulse-recovery-" + Path(temp).name)
                        os.replace(backup, recovery)
                        raise RuntimeError(f"Installation rollback incomplete; original files preserved at {recovery}") from original_error
                    raise
    finally:
        stream.close()

    if progress_cb is not None:
        progress_cb(96, "__SHORTCUTS__")
    if create_desktop or create_startmenu:
        _create_shortcuts(install_dir, create_desktop, create_startmenu)
    if register_uninstaller:
        _register_uninstall_entry(install_dir, total_uncompressed)
    if progress_cb is not None:
        progress_cb(100, "__DONE__")


class InstallWorker(QThread):
    progressed = Signal(int, str)
    succeeded = Signal()
    failed = Signal(str)

    def __init__(
        self,
        install_dir: Path,
        payload_exe: Optional[Path],
        payload_offset: int,
        payload_size: int,
        payload_zip: Optional[Path],
        create_desktop: bool,
        create_startmenu: bool,
        register_uninstaller: bool,
        language: str = "en_US",
    ) -> None:
        super().__init__()
        self._install_dir = install_dir
        self._payload_exe = payload_exe
        self._payload_offset = payload_offset
        self._payload_size = payload_size
        self._payload_zip = payload_zip
        self._create_desktop = create_desktop
        self._create_startmenu = create_startmenu
        self._register_uninstaller = register_uninstaller
        self._language = language

    def run(self) -> None:
        try:
            perform_install(
                install_dir=self._install_dir,
                payload_exe=self._payload_exe,
                payload_offset=self._payload_offset,
                payload_size=self._payload_size,
                payload_zip=self._payload_zip,
                create_desktop=self._create_desktop,
                create_startmenu=self._create_startmenu,
                register_uninstaller=self._register_uninstaller,
                language=self._language,
                progress_cb=lambda pct, name: self.progressed.emit(pct, name),
            )
            self.succeeded.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


def _make_setup_asset_icons() -> tuple[str, str]:
    """Writes crisp checkmark and chevron-down PNG icons to TEMP for Qt QSS url()."""
    asset_dir = Path(tempfile.gettempdir()) / "lyricpulse_setup_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    chk_path = asset_dir / "chk_white.png"
    chev_path = asset_dir / "chevron_down.png"

    if not chk_path.is_file():
        img = QImage(24, 24, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor("#FFFFFF"), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        path = QPainterPath()
        path.moveTo(5.5, 12.5)
        path.lineTo(10.0, 17.0)
        path.lineTo(18.5, 7.5)
        p.drawPath(path)
        p.end()
        img.save(str(chk_path), "PNG")

    if not chev_path.is_file():
        img = QImage(20, 20, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(C_TEXT_SECONDARY), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        path = QPainterPath()
        path.moveTo(5.0, 7.5)
        path.lineTo(10.0, 12.5)
        path.lineTo(15.0, 7.5)
        p.drawPath(path)
        p.end()
        img.save(str(chev_path), "PNG")

    return chk_path.as_posix(), chev_path.as_posix()


def _make_success_badge(size: int = 56) -> QPixmap:
    dpr = 2.0
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(QColor(C_SUCCESS_BG))
    p.setPen(QPen(QColor(C_SUCCESS), 2.0))
    p.drawEllipse(2, 2, size - 4, size - 4)
    pen = QPen(QColor(C_SUCCESS), 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    path = QPainterPath()
    path.moveTo(size * 0.28, size * 0.52)
    path.lineTo(size * 0.44, size * 0.67)
    path.lineTo(size * 0.72, size * 0.34)
    p.drawPath(path)
    p.end()
    return pm


class LyricPulseSetupWindow(QMainWindow):
    def __init__(
        self,
        payload_exe: Optional[Path],
        payload_offset: int,
        payload_size: int,
        payload_zip: Optional[Path],
        initial_dir: Optional[str],
        no_shortcuts: bool,
        no_registry: bool,
        language: str = "en_US",
    ) -> None:
        super().__init__()
        self._lang = language if language in STRINGS else "en_US"
        self._payload_exe = payload_exe
        self._payload_offset = payload_offset
        self._payload_size = payload_size
        self._payload_zip = payload_zip
        self._no_shortcuts = no_shortcuts
        self._no_registry = no_registry
        self._worker: Optional[InstallWorker] = None

        self.setFixedSize(640, 448)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, False)
        icon = _load_logo_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)

        self._build_ui(initial_dir or _default_install_dir())
        self._apply_stylesheet()
        self._retranslate()
        self._set_step(0)

    def _tr(self, key: str) -> str:
        return STRINGS.get(self._lang, STRINGS["en_US"]).get(key, key)

    def _build_ui(self, initial_dir: str) -> None:
        root = QWidget()
        root.setObjectName("SetupRoot")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header Chrome Bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(52)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(18, 8, 18, 8)
        hl.setSpacing(10)

        hdr_logo = QLabel()
        hdr_logo.setFixedSize(28, 28)
        hdr_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr_pm = _load_logo_pixmap(26)
        if not hdr_pm.isNull():
            hdr_logo.setPixmap(hdr_pm)
        hl.addWidget(hdr_logo)

        self.lbl_hdr_title = QLabel(APP_NAME)
        self.lbl_hdr_title.setObjectName("HeaderBrand")
        hl.addWidget(self.lbl_hdr_title)

        self.lbl_ver_pill = QLabel(f"v{APP_VERSION}")
        self.lbl_ver_pill.setObjectName("VersionPill")
        hl.addWidget(self.lbl_ver_pill)

        hl.addStretch(1)

        # Step indicator pills
        self.step_pills: List[QLabel] = []
        for _ in range(3):
            pill = QLabel()
            pill.setObjectName("StepPill")
            hl.addWidget(pill)
            self.step_pills.append(pill)

        hl.addSpacing(6)
        self.lang_combo = QComboBox()
        self.lang_combo.setObjectName("LangCombo")
        self.lang_combo.addItem("English", "en_US")
        self.lang_combo.addItem("简体中文", "zh_CN")
        self.lang_combo.addItem("繁體中文", "zh_TW")
        self.lang_combo.setCurrentIndex(self.lang_combo.findData(self._lang))
        self.lang_combo.currentIndexChanged.connect(self._on_lang_changed)
        hl.addWidget(self.lang_combo)
        outer.addWidget(header)

        # Main stacked pages
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(20, 18, 20, 18)
        bl.setSpacing(14)

        self.stack = QStackedWidget()
        bl.addWidget(self.stack, 1)

        # Page 0: Welcome & Options
        p0 = QWidget()
        p0_l = QVBoxLayout(p0)
        p0_l.setContentsMargins(0, 0, 0, 0)
        p0_l.setSpacing(14)

        hero_card = QFrame()
        hero_card.setObjectName("StudioCard")
        hero_hl = QHBoxLayout(hero_card)
        hero_hl.setContentsMargins(18, 16, 18, 16)
        hero_hl.setSpacing(16)

        hero_logo = QLabel()
        hero_logo.setFixedSize(76, 76)
        hero_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hero_pm = _load_logo_pixmap(70)
        if not hero_pm.isNull():
            hero_logo.setPixmap(hero_pm)
        hero_hl.addWidget(hero_logo, 0)

        hero_txt_wrap = QWidget()
        hero_txt_wrap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        hero_txt_vl = QVBoxLayout(hero_txt_wrap)
        hero_txt_vl.setContentsMargins(0, 0, 0, 0)
        hero_txt_vl.setSpacing(6)
        self.lbl_hero_title = QLabel()
        self.lbl_hero_title.setObjectName("HeroTitle")
        self.lbl_hero_sub = QLabel()
        self.lbl_hero_sub.setObjectName("HeroSub")
        self.lbl_hero_sub.setWordWrap(True)
        self.lbl_badge_ver = QLabel()
        self.lbl_badge_ver.setObjectName("BadgeInfo")
        self.lbl_badge_ver.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        hero_txt_vl.addWidget(self.lbl_hero_title)
        hero_txt_vl.addWidget(self.lbl_hero_sub)
        hero_txt_vl.addWidget(self.lbl_badge_ver)
        hero_hl.addWidget(hero_txt_wrap, 1)
        p0_l.addWidget(hero_card)

        opt_card = QFrame()
        opt_card.setObjectName("StudioCard")
        opt_vl = QVBoxLayout(opt_card)
        opt_vl.setContentsMargins(18, 15, 18, 15)
        opt_vl.setSpacing(12)

        self.lbl_dir = QLabel()
        self.lbl_dir.setObjectName("FieldLabel")
        opt_vl.addWidget(self.lbl_dir)

        dir_row = QHBoxLayout()
        dir_row.setSpacing(8)
        self.ed_dir = QLineEdit(initial_dir)
        self.ed_dir.setObjectName("PathEdit")
        self.btn_browse = QPushButton()
        self.btn_browse.setObjectName("SecondaryBtn")
        self.btn_browse.clicked.connect(self._browse_dir)
        dir_row.addWidget(self.ed_dir, 1)
        dir_row.addWidget(self.btn_browse, 0)
        opt_vl.addLayout(dir_row)

        chk_row = QHBoxLayout()
        chk_row.setSpacing(22)
        self.chk_desktop = QCheckBox()
        self.chk_desktop.setChecked(not self._no_shortcuts)
        self.chk_startmenu = QCheckBox()
        self.chk_startmenu.setChecked(not self._no_shortcuts)
        chk_row.addWidget(self.chk_desktop)
        chk_row.addWidget(self.chk_startmenu)
        chk_row.addStretch(1)
        opt_vl.addLayout(chk_row)

        self.lbl_note = QLabel()
        self.lbl_note.setObjectName("MutedNote")
        self.lbl_note.setWordWrap(True)
        opt_vl.addWidget(self.lbl_note)
        p0_l.addWidget(opt_card)

        self.err_banner = QFrame()
        self.err_banner.setObjectName("ErrorBanner")
        eb_l = QHBoxLayout(self.err_banner)
        eb_l.setContentsMargins(12, 8, 12, 8)
        self.lbl_err_inline = QLabel()
        self.lbl_err_inline.setObjectName("ErrorText")
        self.lbl_err_inline.setWordWrap(True)
        eb_l.addWidget(self.lbl_err_inline)
        self.err_banner.hide()
        p0_l.addWidget(self.err_banner)

        p0_l.addStretch(1)
        p0_btns = QHBoxLayout()
        p0_btns.addStretch(1)
        self.btn_cancel = QPushButton()
        self.btn_cancel.setObjectName("SecondaryBtn")
        self.btn_cancel.clicked.connect(self.close)
        self.btn_install = QPushButton()
        self.btn_install.setObjectName("PrimaryBtn")
        self.btn_install.setMinimumWidth(142)
        self.btn_install.clicked.connect(self._start_install)
        p0_btns.addWidget(self.btn_cancel)
        p0_btns.addWidget(self.btn_install)
        p0_l.addLayout(p0_btns)
        self.stack.addWidget(p0)

        # Page 1: Installing
        p1 = QWidget()
        p1_l = QVBoxLayout(p1)
        p1_l.setContentsMargins(0, 0, 0, 0)
        p1_l.setSpacing(14)

        prog_card = QFrame()
        prog_card.setObjectName("StudioCard")
        prog_vl = QVBoxLayout(prog_card)
        prog_vl.setContentsMargins(22, 26, 22, 26)
        prog_vl.setSpacing(14)

        self.lbl_inst_title = QLabel()
        self.lbl_inst_title.setObjectName("HeroTitle")
        self.lbl_inst_sub = QLabel()
        self.lbl_inst_sub.setObjectName("HeroSub")
        self.lbl_inst_sub.setWordWrap(True)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(12)
        self.progress_bar.setTextVisible(False)

        stat_row = QHBoxLayout()
        self.lbl_status = QLabel()
        self.lbl_status.setObjectName("MutedNote")
        self.lbl_pct = QLabel("0%")
        self.lbl_pct.setObjectName("PctText")
        stat_row.addWidget(self.lbl_status, 1)
        stat_row.addWidget(self.lbl_pct, 0)

        prog_vl.addWidget(self.lbl_inst_title)
        prog_vl.addWidget(self.lbl_inst_sub)
        prog_vl.addSpacing(8)
        prog_vl.addWidget(self.progress_bar)
        prog_vl.addLayout(stat_row)
        p1_l.addWidget(prog_card)
        p1_l.addStretch(1)
        self.stack.addWidget(p1)

        # Page 2: Complete / Error
        p2 = QWidget()
        p2_l = QVBoxLayout(p2)
        p2_l.setContentsMargins(0, 0, 0, 0)
        p2_l.setSpacing(14)

        done_card = QFrame()
        done_card.setObjectName("StudioCard")
        done_vl = QVBoxLayout(done_card)
        done_vl.setContentsMargins(24, 24, 24, 24)
        done_vl.setSpacing(12)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(16)
        self.lbl_done_badge = QLabel()
        self.lbl_done_badge.setPixmap(_make_success_badge(52))
        badge_row.addWidget(self.lbl_done_badge)

        done_txt_vl = QVBoxLayout()
        done_txt_vl.setSpacing(4)
        self.lbl_done_title = QLabel()
        self.lbl_done_title.setObjectName("HeroTitle")
        self.lbl_done_sub = QLabel()
        self.lbl_done_sub.setObjectName("HeroSub")
        self.lbl_done_sub.setWordWrap(True)
        done_txt_vl.addWidget(self.lbl_done_title)
        done_txt_vl.addWidget(self.lbl_done_sub)
        badge_row.addLayout(done_txt_vl, 1)
        done_vl.addLayout(badge_row)

        path_box = QFrame()
        path_box.setObjectName("PathSummary")
        pb_vl = QVBoxLayout(path_box)
        pb_vl.setContentsMargins(12, 10, 12, 10)
        pb_vl.setSpacing(3)
        self.lbl_done_path_hdr = QLabel()
        self.lbl_done_path_hdr.setObjectName("MutedNote")
        self.lbl_done_path_val = QLabel()
        self.lbl_done_path_val.setObjectName("PathSummaryVal")
        self.lbl_done_path_val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        pb_vl.addWidget(self.lbl_done_path_hdr)
        pb_vl.addWidget(self.lbl_done_path_val)
        done_vl.addWidget(path_box)

        self.chk_launch = QCheckBox()
        self.chk_launch.setChecked(True)
        done_vl.addWidget(self.chk_launch)

        p2_l.addWidget(done_card)
        p2_l.addStretch(1)

        p2_btns = QHBoxLayout()
        p2_btns.addStretch(1)
        self.btn_finish = QPushButton()
        self.btn_finish.setObjectName("PrimaryBtn")
        self.btn_finish.setMinimumWidth(142)
        self.btn_finish.clicked.connect(self._finish_and_launch)
        p2_btns.addWidget(self.btn_finish)
        p2_l.addLayout(p2_btns)
        self.stack.addWidget(p2)

        outer.addWidget(body, 1)

    def _apply_stylesheet(self) -> None:
        chk_white, chevron_down = _make_setup_asset_icons()
        self.setStyleSheet(
            f"""
            QWidget#SetupRoot {{
                background-color: {C_MAIN_BG};
                color: {C_TEXT_PRIMARY};
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
                font-size: 13px;
            }}
            QFrame#HeaderBar {{
                background-color: {C_CHROME_BAR};
                border-bottom: 1px solid {C_BORDER};
            }}
            QLabel#HeaderBrand {{
                color: {C_TEXT_PRIMARY};
                font-size: 15px;
                font-weight: 700;
            }}
            QLabel#VersionPill {{
                background-color: {C_ACCENT_BG};
                color: {C_ACCENT_LIGHT};
                border: 1px solid {C_ACCENT};
                border-radius: 4px;
                padding: 2px 7px;
                font-size: 11px;
                font-weight: 600;
            }}
            QLabel#StepPill {{
                background-color: {C_ELEVATED_BG};
                color: {C_TEXT_SECONDARY};
                border: 1px solid {C_BORDER};
                border-radius: 4px;
                padding: 3px 8px;
                font-size: 11px;
            }}
            QLabel#StepPill[active="true"] {{
                background-color: {C_ACCENT_BG};
                color: {C_TEXT_PRIMARY};
                border: 1px solid {C_ACCENT};
                font-weight: 600;
            }}
            QLabel#StepPill[done="true"] {{
                background-color: {C_SUCCESS_BG};
                color: {C_SUCCESS};
                border: 1px solid {C_SUCCESS};
            }}
            QFrame#StudioCard {{
                background-color: {C_PANEL_BG};
                border: 1px solid {C_BORDER};
                border-radius: 6px;
            }}
            QFrame#PathSummary {{
                background-color: {C_SURFACE_DEEP};
                border: 1px solid {C_BORDER_SUBTLE};
                border-radius: 4px;
            }}
            QLabel#PathSummaryVal {{
                color: {C_TEXT_PRIMARY};
                font-family: Consolas, "Courier New", monospace;
                font-size: 12px;
            }}
            QFrame#ErrorBanner {{
                background-color: {C_ERROR_BG};
                border: 1px solid {C_ERROR};
                border-radius: 4px;
            }}
            QLabel#ErrorText {{
                color: {C_TEXT_PRIMARY};
                font-size: 12px;
            }}
            QLabel#HeroTitle {{
                color: {C_TEXT_PRIMARY};
                font-size: 18px;
                font-weight: 700;
            }}
            QLabel#HeroSub {{
                color: {C_TEXT_SECONDARY};
                font-size: 12.5px;
            }}
            QLabel#BadgeInfo {{
                background-color: {C_ELEVATED_BG};
                color: {C_ACCENT_LIGHT};
                border: 1px solid {C_BORDER};
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 600;
            }}
            QLabel#FieldLabel {{
                color: {C_TEXT_PRIMARY};
                font-weight: 600;
            }}
            QLabel#MutedNote {{
                color: {C_TEXT_SECONDARY};
                font-size: 11.5px;
            }}
            QLabel#PctText {{
                color: {C_ACCENT_LIGHT};
                font-weight: 700;
                font-size: 12.5px;
            }}
            QLineEdit#PathEdit {{
                background-color: {C_SURFACE_DEEP};
                color: {C_TEXT_PRIMARY};
                border: 1px solid {C_BORDER};
                border-radius: 4px;
                padding: 7px 10px;
                font-size: 12.5px;
            }}
            QLineEdit#PathEdit:focus {{
                border: 1px solid {C_ACCENT};
            }}
            QComboBox#LangCombo {{
                background-color: {C_ELEVATED_BG};
                color: {C_TEXT_PRIMARY};
                border: 1px solid {C_BORDER};
                border-radius: 4px;
                padding: 4px 26px 4px 10px;
                font-size: 11.5px;
            }}
            QComboBox#LangCombo::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 22px;
                border-left: 1px solid {C_BORDER_SUBTLE};
                background-color: {C_PANEL_BG};
            }}
            QComboBox#LangCombo::down-arrow {{
                image: url("{chevron_down}");
                width: 10px;
                height: 10px;
            }}
            QComboBox#LangCombo QAbstractItemView {{
                background-color: {C_PANEL_BG};
                color: {C_TEXT_PRIMARY};
                selection-background-color: {C_ACCENT_BG};
                border: 1px solid {C_BORDER};
            }}
            QPushButton#PrimaryBtn {{
                background-color: {C_ACCENT};
                color: #FFFFFF;
                border: none;
                border-radius: 4px;
                padding: 8px 18px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton#PrimaryBtn:hover {{
                background-color: {C_ACCENT_HOVER};
            }}
            QPushButton#SecondaryBtn {{
                background-color: {C_ELEVATED_BG};
                color: {C_TEXT_PRIMARY};
                border: 1px solid {C_BORDER};
                border-radius: 4px;
                padding: 7px 16px;
                font-size: 12.5px;
            }}
            QPushButton#SecondaryBtn:hover {{
                border-color: {C_ACCENT_LIGHT};
            }}
            QCheckBox {{
                color: {C_TEXT_PRIMARY};
                spacing: 8px;
            }}
            QCheckBox::indicator {{
                width: 15px;
                height: 15px;
                border-radius: 3px;
                border: 1.5px solid #5A5A5A;
                background-color: #191919;
            }}
            QCheckBox::indicator:hover {{
                border-color: {C_ACCENT};
                background-color: #212121;
            }}
            QCheckBox::indicator:checked {{
                background-color: {C_ACCENT_BG};
                border: 1.5px solid {C_ACCENT};
                image: url("{chk_white}");
            }}
            QCheckBox::indicator:checked:hover {{
                background-color: {C_ACCENT_BG};
                border: 1.5px solid {C_ACCENT_LIGHT};
                image: url("{chk_white}");
            }}
            QProgressBar {{
                background-color: {C_SURFACE_DEEP};
                border: 1px solid {C_BORDER};
                border-radius: 6px;
            }}
            QProgressBar::chunk {{
                background-color: {C_ACCENT};
                border-radius: 5px;
            }}
            """
        )

    def _on_lang_changed(self) -> None:
        self._lang = str(self.lang_combo.currentData() or "en_US")
        self._retranslate()

    def _retranslate(self) -> None:
        self.setWindowTitle(self._tr("win_title"))
        for idx, key in enumerate(("step_1", "step_2", "step_3")):
            self.step_pills[idx].setText(self._tr(key))
        self.lbl_hero_title.setText(self._tr("hero_title"))
        self.lbl_hero_sub.setText(self._tr("hero_sub"))
        self.lbl_badge_ver.setText(self._tr("badge_ver"))
        self.lbl_dir.setText(self._tr("lbl_dir"))
        self.btn_browse.setText(self._tr("btn_browse"))
        self.chk_desktop.setText(self._tr("chk_desktop"))
        self.chk_startmenu.setText(self._tr("chk_startmenu"))
        self.lbl_note.setText(self._tr("note_no_admin"))
        self.btn_cancel.setText(self._tr("btn_cancel"))
        self.btn_install.setText(self._tr("btn_install"))
        self.lbl_inst_title.setText(self._tr("installing_title"))
        self.lbl_inst_sub.setText(self._tr("installing_sub"))
        self.lbl_status.setText(self._tr("status_prepare"))
        self.lbl_done_title.setText(self._tr("done_title"))
        self.lbl_done_sub.setText(self._tr("done_sub"))
        self.lbl_done_path_hdr.setText(self._tr("done_path_lbl"))
        self.chk_launch.setText(self._tr("chk_launch"))
        self.btn_finish.setText(self._tr("btn_finish"))

    def _set_step(self, step_idx: int) -> None:
        self.stack.setCurrentIndex(step_idx)
        for idx, pill in enumerate(self.step_pills):
            pill.setProperty("active", idx == step_idx)
            pill.setProperty("done", idx < step_idx)
            pill.style().unpolish(pill)
            pill.style().polish(pill)

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, self._tr("browse_title"), self.ed_dir.text().strip())
        if chosen:
            p = Path(chosen)
            if p.name.lower() != APP_NAME.lower():
                p = p / APP_NAME
            self.ed_dir.setText(str(p))

    def _start_install(self) -> None:
        self.err_banner.hide()
        target_text = self.ed_dir.text().strip()
        if not target_text:
            return
        install_dir = Path(target_text)
        has_zip = self._payload_zip is not None and self._payload_zip.is_file()
        has_slice = self._payload_exe is not None and self._payload_exe.is_file() and self._payload_size > 0
        if not has_zip and not has_slice:
            self.lbl_err_inline.setText(self._tr("err_payload"))
            self.err_banner.show()
            return

        self._set_step(1)
        self.progress_bar.setValue(0)
        self.lbl_pct.setText("0%")
        self.lbl_status.setText(self._tr("status_prepare"))
        self.lang_combo.setEnabled(False)

        self._worker = InstallWorker(
            install_dir=install_dir,
            payload_exe=self._payload_exe,
            payload_offset=self._payload_offset,
            payload_size=self._payload_size,
            payload_zip=self._payload_zip,
            create_desktop=self.chk_desktop.isChecked(),
            create_startmenu=self.chk_startmenu.isChecked(),
            register_uninstaller=not self._no_registry,
            language=self._lang,
        )
        self._worker.progressed.connect(self._on_progress)
        self._worker.succeeded.connect(lambda: self._on_done(install_dir))
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, pct: int, name: str) -> None:
        self.progress_bar.setValue(pct)
        self.lbl_pct.setText(f"{pct}%")
        if name == "__SHORTCUTS__":
            self.lbl_status.setText(self._tr("status_shortcuts"))
        elif name != "__DONE__":
            self.lbl_status.setText(self._tr("status_extract").format(name=name))

    def _on_done(self, install_dir: Path) -> None:
        # The selected language is committed with the installation.
        self.lang_combo.setEnabled(False)
        self.lbl_done_path_val.setText(str(install_dir))
        self._set_step(2)

    def _on_failed(self, msg: str) -> None:
        self.lang_combo.setEnabled(True)
        self._set_step(0)
        self.lbl_err_inline.setText(f"{self._tr('err_title')}: {msg}")
        self.err_banner.show()

    def _finish_and_launch(self) -> None:
        if self.chk_launch.isChecked():
            exe_path = Path(self.lbl_done_path_val.text().strip()) / f"{APP_NAME}.exe"
            if exe_path.is_file():
                kwargs: dict = {"cwd": str(exe_path.parent), "close_fds": True}
                if sys.platform == "win32":
                    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                        subprocess, "DETACHED_PROCESS", 0
                    )
                    if flags:
                        kwargs["creationflags"] = flags
                subprocess.Popen([str(exe_path)], **kwargs)
        self.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--payload-exe", default=None)
    parser.add_argument("--payload-offset", type=int, default=0)
    parser.add_argument("--payload-size", type=int, default=0)
    parser.add_argument("--payload-zip", default=None)
    parser.add_argument("--dir", dest="install_dir", default=None)
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--language", choices=tuple(STRINGS), default="en_US")
    parser.add_argument("--no-shortcuts", action="store_true")
    parser.add_argument("--no-registry", action="store_true")
    args, _ = parser.parse_known_args(argv)

    payload_exe = Path(args.payload_exe) if args.payload_exe else None
    payload_zip = Path(args.payload_zip) if args.payload_zip else None
    install_dir = Path(args.install_dir) if args.install_dir else Path(_default_install_dir())

    if args.silent:
        perform_install(
            install_dir=install_dir,
            payload_exe=payload_exe,
            payload_offset=args.payload_offset,
            payload_size=args.payload_size,
            payload_zip=payload_zip,
            create_desktop=not args.no_shortcuts,
            create_startmenu=not args.no_shortcuts,
            register_uninstaller=not args.no_registry,
            language=args.language,
        )
        return 0

    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID_SETUP)  # type: ignore[attr-defined]
        except Exception:
            pass

    app = QApplication(sys.argv)
    from app.bundled_fonts import register_bundled_fonts
    register_bundled_fonts()
    app.setApplicationName(APP_SETUP_TITLE)
    icon = _load_logo_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    win = LyricPulseSetupWindow(
        payload_exe=payload_exe,
        payload_offset=args.payload_offset,
        payload_size=args.payload_size,
        payload_zip=payload_zip,
        initial_dir=str(install_dir) if args.install_dir else None,
        no_shortcuts=args.no_shortcuts,
        no_registry=args.no_registry,
        language=args.language,
    )
    win.show()
    _apply_windows_dark_titlebar(win)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
