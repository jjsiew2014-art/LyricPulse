# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-file spec for the branded LyricPulse Setup GUI."""

from pathlib import Path

block_cipher = None

SPEC_DIR = Path(SPECPATH).resolve()  # type: ignore[name-defined]
PROJECT_ROOT = SPEC_DIR.parent

datas = []
fonts_dir = PROJECT_ROOT / "packaging" / "fonts"
font_license = PROJECT_ROOT / "packaging" / "licenses" / "OFL.txt"
if not fonts_dir.is_dir() or not font_license.is_file():
    raise RuntimeError("Prepare licensed CJK fonts before building the installer GUI")
datas += [(str(fonts_dir), "fonts"), (str(font_license), "licenses")]
logo_png = PROJECT_ROOT / "LyricPulse_logo.png"
if logo_png.exists():
    datas.append((str(logo_png), "."))
icon_ico = PROJECT_ROOT / "packaging" / "LyricPulse.ico"
if icon_ico.exists():
    datas.append((str(icon_ico), "."))

a = Analysis(
    [str(PROJECT_ROOT / "packaging" / "installer_gui.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "numpy",
        "scipy",
        "soundfile",
        "pypinyin",
        "onnxruntime",
        "ctranslate2",
        "faster_whisper",
        "av",
        "karaoke_pybridge",
        "nvidia",
        "tkinter",
        "matplotlib",
        "pytest",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtNetwork",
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
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtSvg",
        "PySide6.QtSvgWidgets",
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
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="LyricPulseSetupGUI",
    icon=str(icon_ico) if icon_ico.exists() else None,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
)
