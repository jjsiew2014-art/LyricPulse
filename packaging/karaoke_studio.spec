# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller build specification for LyricPulse.
Targets macOS Apple Silicon (arm64 .app bundle) and Windows 10/11 (x64 folder/installer).
"""

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata
import importlib
import platform

AI_BACKEND = os.environ.get("LYRICPULSE_AI_BACKEND", "metal" if sys.platform == "darwin" and platform.machine() == "arm64" else "cpu")
required_runtimes = ("onnxruntime", "mlx_whisper") if AI_BACKEND == "metal" else ("onnxruntime", "ctranslate2", "faster_whisper")
for required in required_runtimes:
    # Missing or unloadable native AI dependencies must fail the build, not be silently omitted.
    importlib.import_module(required)
if AI_BACKEND == "cpu":
    from importlib import metadata
    installed_names = {d.metadata["Name"].lower().replace("_", "-") for d in metadata.distributions()}
    if "onnxruntime-gpu" in installed_names or any(n.startswith("nvidia-") for n in installed_names):
        raise RuntimeError("CPU release must be built in a clean CPU-only environment, not the development venv")

block_cipher = None

SPEC_DIR = Path(SPECPATH).resolve()  # type: ignore[name-defined]
PROJECT_ROOT = SPEC_DIR.parent

hidden_imports = [
    "karaoke_pybridge",
    # Menu ticks use SVG icons and single-instance IPC uses QtNetwork.
    "PySide6.QtSvg",
    "PySide6.QtNetwork",
    "ai_worker",
    "ai_worker.hardware_probe",
    "ai_worker.media_io",
    "ai_worker.model_manager",
    "ai_worker.onnx_runtime_host",
    "ai_worker.platform_utils",
    "ai_worker.pipeline",
    "ai_worker.g2p_polyglot",
    "ai_worker.worker_server",
    "ai_worker.zh_convert",
    "ai_worker.plugins.base",
    "ai_worker.plugins.vocal_separator",
    "ai_worker.plugins.forced_aligner",
    "ai_worker.plugins.asr_transcriber",
    "app.ass_export",
    "app.audio_mixer",
    "app.background_jobs",
    "app.first_run",
    "app.frame_rates",
    "app.i18n",
    "app.i18n_ext_models",
    "app.i18n_ext_shortcuts",
    "app.phonetics",
    "app.preferences",
    "app.preferences_runtime",
    "app.presets",
    "app.project_pack",
    "app.single_instance",
    "app.subtitle_tracks",
    "app.controllers.tap_to_sync",
    "app.ui.auto_align_dialog",
    "app.ui.theme",
    "app.ui.dialogs",
    "app.ui.settings_dialog",
    "app.ui.project_settings_dialog",
    "app.ui.main_window",
    "app.ui.media_workbench",
    "app.ui.model_manager_dialog",
    "app.ui.new_subtitle_track_dialog",
    "app.ui.phonetic_inspector",
    "app.ui.phonetic_rendering",
    "app.ui.preview_monitor",
    "app.ui.progress_dialog",
    "app.ui.subtitle_sync_dialog",
    "app.ui.timeline_widget",
    "app.ui.timeline_workspace",
    "app.ui.karaoke_preview_widget",
]

hidden_imports += collect_submodules("pypinyin")
hidden_imports += collect_submodules("pycantonese")
hidden_imports += collect_submodules("rustling")
hidden_imports += collect_submodules("soundfile")
hidden_imports += ["app.release_selftest", "app.bundled_fonts"]

# Optional runtime backends bundled automatically when installed in build venv
for opt_pkg in ("onnxruntime", "ctranslate2", "faster_whisper", "mlx", "mlx_whisper"):
    try:
        __import__(opt_pkg)
        hidden_imports += collect_submodules(opt_pkg)
    except ImportError:
        pass

datas = []
datas += collect_data_files("pypinyin")
datas += collect_data_files("pycantonese")
datas += collect_data_files("rustling")
for data_pkg in ("faster_whisper", "certifi", "mlx", "mlx_whisper", "huggingface_hub", "tiktoken"):
    if importlib.util.find_spec(data_pkg) is not None:
        datas += collect_data_files(data_pkg)
for distribution in ("onnxruntime-gpu" if AI_BACKEND == "cuda" else "onnxruntime", "ctranslate2", "faster-whisper", "huggingface-hub", "tokenizers", "pycantonese", "rustling", "certifi", "PySide6", "PySide6_Essentials", "PySide6_Addons", "shiboken6", "numpy", "scipy", "soundfile", "pypinyin", "av", "pyinstaller"):
    try:
        datas += copy_metadata(distribution)
    except importlib.metadata.PackageNotFoundError:
        if distribution in ("onnxruntime", "onnxruntime-gpu"):
            raise
fonts_dir = PROJECT_ROOT / "packaging" / "fonts"
licenses_dir = PROJECT_ROOT / "packaging" / "licenses"
if not (fonts_dir / "NotoSansCJKtc-Regular.otf").is_file() or not (licenses_dir / "OFL.txt").is_file():
    raise RuntimeError("Run scripts/prepare_release_assets.py: bundled CJK font and its license are required")
datas += [(str(fonts_dir), "fonts"), (str(licenses_dir), "licenses")]
for legal_doc in ("LICENSE", "THIRD_PARTY_LICENSES.md"):
    doc_path = PROJECT_ROOT / legal_doc
    if doc_path.is_file():
        datas.append((str(doc_path), "licenses"))
assets_manifest = PROJECT_ROOT / "packaging" / "assets-manifest.json"
if assets_manifest.is_file():
    datas.append((str(assets_manifest), "."))
logo_png = PROJECT_ROOT / "LyricPulse_logo.png"
if logo_png.exists():
    datas.append((str(logo_png), "."))
icon_ico = PROJECT_ROOT / "packaging" / "LyricPulse.ico"
if icon_ico.exists():
    datas.append((str(icon_ico), "."))

# Only stage native tools for this target. A Windows .exe is never a macOS tool.
ffmpeg_bin_dir = PROJECT_ROOT / "packaging" / "bin"
binaries = []
for name in ("ffmpeg", "ffprobe"):
    candidate = ffmpeg_bin_dir / (name + ".exe" if sys.platform == "win32" else name)
    if not candidate.is_file():
        raise RuntimeError(f"Missing platform-native release tool: {candidate}")
    binaries.append((str(candidate), "bin"))

for dyn_pkg in ("onnxruntime", "ctranslate2", "soundfile", "av"):
    try:
        binaries += collect_dynamic_libs(dyn_pkg)
    except Exception:
        pass

a = Analysis(
    [str(PROJECT_ROOT / "app" / "main.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "IPython",
        "notebook",
        "pytest",
        *([] if AI_BACKEND == "cuda" else ["nvidia"]),
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.Qt3DInput",
        "PySide6.Qt3DLogic",
        "PySide6.Qt3DExtras",
        "PySide6.QtQuick",
        "PySide6.QtQml",
        "PySide6.QtDesigner",
        "PySide6.QtHelp",
        "PySide6.QtSql",
        "PySide6.QtTest",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtGraphs",
        "PySide6.QtLocation",
        "PySide6.QtPositioning",
        "PySide6.QtSensors",
        "PySide6.QtSerialPort",
        "PySide6.QtBluetooth",
        "PySide6.QtNfc",
        "PySide6.QtRemoteObjects",
        "PySide6.QtScxml",
        "PySide6.QtStateMachine",
        "PySide6.QtTextToSpeech",
        "PySide6.QtWebChannel",
        "PySide6.QtWebSockets",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LyricPulse",
    icon=str(icon_ico) if (sys.platform == "win32" and icon_ico.exists()) else None,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch="arm64" if sys.platform == "darwin" else None,
    codesign_identity=os.environ.get("CODESIGN_IDENTITY"),
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="LyricPulse",
)

if sys.platform == "darwin":
    icns_file = PROJECT_ROOT / "LyricPulse.app" / "Contents" / "Resources" / "LyricPulse.icns"
    app = BUNDLE(
        coll,
        name="LyricPulse.app",
        icon=str(icns_file) if icns_file.exists() else None,
        bundle_identifier="com.lyricpulse.app",
        info_plist={
            "CFBundleName": "LyricPulse",
            "CFBundleDisplayName": "LyricPulse",
            "CFBundleShortVersionString": "0.1.0",
            "CFBundleVersion": "0.1.0",
            "NSHighResolutionCapable": True,
            "LSMultipleInstancesProhibited": False,
            "NSMicrophoneUsageDescription": "LyricPulse requires audio access for live vocal Tap-to-Sync.",
        },
    )
