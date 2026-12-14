from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def installer():
    spec = importlib.util.spec_from_file_location("lyricpulse_installer_test", ROOT / "packaging" / "installer_gui.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def payload(tmp_path, entries=None):
    path = tmp_path / "payload.zip"
    files = entries or {"LyricPulse.exe": b"MZnew-app", "_internal/runtime.dll": b"new-runtime"}
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return path


def install(installer, target, archive):
    installer.perform_install(target, None, 0, 0, archive, False, False, False)


def test_installer_empty_unicode_directory_and_manifest(installer, tmp_path):
    target = tmp_path / "字幕软件 test directory"
    install(installer, target, payload(tmp_path))
    manifest = json.loads((target / installer.INSTALL_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["app"] == "LyricPulse"
    assert "_internal/runtime.dll" in manifest["files"]
    assert (target / "LyricPulse.exe").read_bytes() == b"MZnew-app"
    script = (target / "uninstall.ps1").read_text(encoding="utf-8-sig")
    assert "$Manifest.files" in script
    assert "rd /s" not in script
    assert "Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8" in script
    assert "[IO.Directory]::Delete($InstallDir, $false)" in script


def test_installer_refuses_nonempty_user_directory(installer, tmp_path):
    target = tmp_path / "My documents"
    target.mkdir()
    important = target / "song.kproj"
    important.write_bytes(b"user-project")
    with pytest.raises(ValueError, match="not empty"):
        install(installer, target, payload(tmp_path))
    assert important.read_bytes() == b"user-project"
    assert not (target / "LyricPulse.exe").exists()


@pytest.mark.parametrize("unsafe", ["../outside.txt", "C:/outside.txt", "/outside.txt", "foo/../../outside.txt",
                                    "file:stream", "_internal/../outside.txt", "Uninstall.CMD", "CON", "trailing. "])
def test_installer_rejects_unsafe_archive_before_publication(installer, tmp_path, unsafe):
    target = tmp_path / "new-app"
    archive = payload(tmp_path, {"LyricPulse.exe": b"MZ", "_internal/runtime.dll": b"x", unsafe: b"bad"})
    with pytest.raises(ValueError):
        install(installer, target, archive)
    assert not (target / "LyricPulse.exe").exists()


def test_installer_missing_runtime_rejected(installer, tmp_path):
    with pytest.raises(ValueError, match="runtime"):
        install(installer, tmp_path / "app", payload(tmp_path, {"LyricPulse.exe": b"MZ"}))


def test_installer_upgrade_preserves_user_projects(installer, tmp_path):
    target = tmp_path / "app"
    archive = payload(tmp_path)
    install(installer, target, archive)
    user_file = target / "my-song.kproj"
    user_file.write_bytes(b"never delete")
    (target / "LyricPulse.exe").write_bytes(b"old-app")
    install(installer, target, archive)
    assert user_file.read_bytes() == b"never delete"
    assert (target / "LyricPulse.exe").read_bytes() == b"MZnew-app"
    assert "my-song.kproj" not in json.loads((target / installer.INSTALL_MANIFEST).read_text())["files"]


def test_installer_failed_commit_restores_previous_files(installer, tmp_path, monkeypatch):
    target = tmp_path / "app"
    archive = payload(tmp_path)
    install(installer, target, archive)
    (target / "LyricPulse.exe").write_bytes(b"old-app")
    (target / "_internal/runtime.dll").write_bytes(b"old-runtime")
    user = target / "song.kproj"
    user.write_bytes(b"user-data")
    replace = installer.os.replace
    def fail_once(source, destination):
        if "staged" in Path(source).parts and Path(destination) == target / "_internal/runtime.dll":
            raise PermissionError("simulated locked runtime")
        return replace(source, destination)
    monkeypatch.setattr(installer.os, "replace", fail_once)
    with pytest.raises(PermissionError):
        install(installer, target, archive)
    assert (target / "LyricPulse.exe").read_bytes() == b"old-app"
    assert (target / "_internal/runtime.dll").read_bytes() == b"old-runtime"
    assert user.read_bytes() == b"user-data"


def test_installer_corrupt_zip_never_replaces_live_files(installer, tmp_path):
    target = tmp_path / "app"
    archive = payload(tmp_path)
    install(installer, target, archive)
    (target / "LyricPulse.exe").write_bytes(b"old-app")
    broken = tmp_path / "broken.zip"
    broken.write_bytes(b"not-a-valid-zip")
    with pytest.raises(zipfile.BadZipFile):
        install(installer, target, broken)
    assert (target / "LyricPulse.exe").read_bytes() == b"old-app"


def test_importing_entrypoint_does_not_import_gui():
    result = subprocess.run([sys.executable, "-c", "import sys,app.main; assert 'PySide6.QtWidgets' not in sys.modules; assert 'app.ui.main_window' not in sys.modules"],
                            cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_worker_dispatch_runs_freeze_support_before_stdio(monkeypatch):
    import app.main as entry
    events = []
    monkeypatch.setattr(entry.multiprocessing, "freeze_support", lambda: events.append("freeze"))
    fake = SimpleNamespace(configure_worker_stdio=lambda: events.append("stdio"),
                           worker_main=lambda argv: events.append(argv) or 23)
    monkeypatch.setitem(sys.modules, "ai_worker.worker_server", fake)
    monkeypatch.setattr(sys, "argv", ["LyricPulse", "--ai-worker-stdio"])
    assert entry.main() == 23
    assert events == ["freeze", "stdio", ["--stdio"]]


def test_real_cpu_onnx_inference_without_onnx_exporter():
    import onnxruntime
    from app.release_selftest import identity_onnx_model
    session = onnxruntime.InferenceSession(identity_onnx_model(), providers=["CPUExecutionProvider"])
    value = np.array([7], dtype=np.float32)
    assert np.array_equal(session.run(None, {"X": value})[0], value)


@pytest.mark.parametrize("returncode", [0, 1])
def test_encoder_probe_requires_actual_encoder_start(monkeypatch, returncode):
    import ai_worker.hardware_probe as hardware
    calls = []
    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=returncode)
    monkeypatch.setattr(hardware.subprocess, "run", run)
    assert hardware._encoder_can_start("ffmpeg", "h264_nvenc") is (returncode == 0)
    assert "-frames:v" in calls[0][0]
    assert calls[0][1]["timeout"] == 4
    if sys.platform == "win32":
        assert calls[0][1]["creationflags"] & subprocess.CREATE_NO_WINDOW


def test_compiled_nvenc_without_usable_hevc_falls_back_to_cpu(monkeypatch):
    import ai_worker.hardware_probe as hardware
    monkeypatch.setattr(hardware.subprocess, "check_output", lambda *a, **k: "h264_nvenc hevc_nvenc")
    monkeypatch.setattr(hardware, "_encoder_can_start", lambda _path, codec: codec == "h264_nvenc")
    assert hardware._check_ffmpeg_encoders("ffmpeg") == (False, False)


def test_bundled_font_glyphs_and_existing_font_choice_are_preserved():
    from PySide6.QtGui import QFont, QFontDatabase, QRawFont
    from PySide6.QtWidgets import QApplication
    from app.bundled_fonts import FALLBACK_FAMILY, register_bundled_fonts
    application = QApplication.instance() or QApplication([])
    register_bundled_fonts()
    assert FALLBACK_FAMILY in QFontDatabase.families()
    raw = QRawFont.fromFont(QFont(FALLBACK_FAMILY, 24))
    assert all(raw.supportsCharacter(ord(ch)) for ch in "原野层層草如茵ㄩㄢㄧㄝㄘㄥㄠㄖㄨㄣˊˇˋ˙āéǐǒǔǜ")
    assert FALLBACK_FAMILY.casefold() in {name.casefold() for name in QFont.substitutes("Microsoft YaHei")}
    assert QFont("Microsoft YaHei").family() == "Microsoft YaHei"
    application.processEvents()


def test_unicode_font_path_has_real_byte_loader_fallback(tmp_path, monkeypatch):
    import shutil
    from PySide6.QtGui import QFont, QFontDatabase, QRawFont
    from PySide6.QtWidgets import QApplication
    import app.bundled_fonts as fonts
    application = QApplication.instance() or QApplication([])
    target = tmp_path / "安装字体 有空格"
    target.mkdir()
    for path in fonts.bundled_fonts_dir().glob("*.otf"):
        shutil.copyfile(path, target / path.name)
    monkeypatch.setattr(fonts, "bundled_fonts_dir", lambda: target)
    monkeypatch.setattr(fonts, "_loaded_paths", set())
    # Reproduce the Windows native filename-loader rejection while retaining
    # the real Qt byte loader and actual font data/glyph checks.
    monkeypatch.setattr(QFontDatabase, "addApplicationFont", lambda _path: -1)
    assert fonts.FALLBACK_FAMILY in fonts.register_bundled_fonts()
    raw = QRawFont.fromFont(QFont(fonts.FALLBACK_FAMILY, 24))
    assert all(raw.supportsCharacter(ord(ch)) for ch in "原ㄩㄢˊāéǜ")
    application.processEvents()

