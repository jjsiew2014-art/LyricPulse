from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from app.first_run import FIRST_RUN_SETTINGS, initialize_first_run_language
from app import preferences
import importlib.util

_spec = importlib.util.spec_from_file_location("lyricpulse_language_installer", Path(__file__).resolve().parents[1] / "packaging" / "installer_gui.py")
installer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(installer)


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    path = tmp_path / "启动用户" / "settings.json"
    monkeypatch.setattr(preferences, "_theme_settings_file_path", lambda: path)
    return path


def archive(tmp_path):
    path = tmp_path / "application.zip"
    with zipfile.ZipFile(path, "w") as stream:
        stream.writestr("LyricPulse.exe", b"test executable")
        stream.writestr("_internal/runtime.dll", b"test runtime")
    return path


def install(path, payload, language="en_US"):
    installer.perform_install(path, None, 0, 0, payload, False, False, False, language=language)


@pytest.mark.parametrize("language,expected", [("en_US", "en"), ("zh_CN", "zh"), ("zh_TW", "zh-TW")])
def test_install_language_is_applied_on_first_launch(tmp_path, config_file, language, expected):
    root = tmp_path / "安装 有空格" / "LyricPulse"
    install(root, archive(tmp_path), language)
    assert not config_file.exists(), "Installer must not write the installing account's preferences"
    assert json.loads((root / FIRST_RUN_SETTINGS).read_text(encoding="utf-8"))["ui_lang"] == expected
    manifest = json.loads((root / installer.INSTALL_MANIFEST).read_text(encoding="utf-8"))
    assert FIRST_RUN_SETTINGS in manifest["files"]
    assert initialize_first_run_language(root) == expected
    assert preferences.read_config()["ui_lang"] == expected


def test_default_install_language_is_english(tmp_path, config_file):
    root = tmp_path / "LyricPulse"
    install(root, archive(tmp_path))
    assert initialize_first_run_language(root) == "en"


@pytest.mark.parametrize("existing", ["zh", "zh-TW", "en"])
def test_reinstall_does_not_override_existing_language(tmp_path, config_file, existing):
    root = tmp_path / "LyricPulse"
    payload = archive(tmp_path)
    install(root, payload, "en_US")
    preferences.patch_config({"ui_lang": existing, "custom": {"preserve": 9}})
    install(root, payload, "zh_CN")
    assert initialize_first_run_language(root) == existing
    assert preferences.read_config() == {"ui_lang": existing, "custom": {"preserve": 9}}


def test_first_run_preserves_unrelated_preferences_and_later_user_choice(tmp_path, config_file):
    root = tmp_path / "LyricPulse"
    install(root, archive(tmp_path), "zh_TW")
    preferences.patch_config({"ui_theme": "custom", "preferences": {"sample_rate": 48000}})
    assert initialize_first_run_language(root) == "zh-TW"
    preferences.patch_config({"ui_lang": "en"})
    assert initialize_first_run_language(root) == "en"
    assert preferences.read_config()["preferences"]["sample_rate"] == 48000
    assert preferences.read_config()["ui_theme"] == "custom"


def test_unreadable_config_is_not_destroyed(tmp_path, config_file):
    config_file.parent.mkdir(parents=True)
    config_file.write_bytes(b"broken json")
    assert initialize_first_run_language(tmp_path) is None
    assert config_file.read_bytes() == b"broken json"


@pytest.mark.parametrize("seed", [None, "broken", '{"ui_lang":"invalid"}'])
def test_missing_or_invalid_seed_defaults_english(tmp_path, config_file, seed):
    if seed is not None:
        (tmp_path / FIRST_RUN_SETTINGS).write_text(seed, encoding="utf-8")
    assert initialize_first_run_language(tmp_path) == "en"


def test_payload_cannot_override_language_seed(tmp_path):
    payload = archive(tmp_path)
    with zipfile.ZipFile(payload, "a") as stream:
        stream.writestr(FIRST_RUN_SETTINGS, '{"ui_lang":"zh"}')
    with pytest.raises(ValueError, match="reserved"):
        install(tmp_path / "LyricPulse", payload)


def test_setup_defaults_english_and_combo_changes_are_retained():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    window = installer.LyricPulseSetupWindow(None, 0, 0, None, None, True, True)
    try:
        assert window._lang == "en_US"
        assert window.lang_combo.currentData() == "en_US"
        assert window.chk_launch.text() == installer.STRINGS["en_US"]["chk_launch"]
        for language in ("zh_CN", "zh_TW", "en_US"):
            window.lang_combo.setCurrentIndex(window.lang_combo.findData(language))
            assert window._lang == language
            assert window.chk_launch.text() == installer.STRINGS[language]["chk_launch"]
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize("language", ["en_US", "zh_CN", "zh_TW"])
def test_worker_passes_selected_language(monkeypatch, language, tmp_path):
    captured = []
    monkeypatch.setattr(installer, "perform_install", lambda **kwargs: captured.append(kwargs))
    worker = installer.InstallWorker(tmp_path, None, 0, 0, None, False, False, False, language=language)
    worker.run()
    assert captured[0]["language"] == language
