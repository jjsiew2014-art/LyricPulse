from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent

_FORBIDDEN_LOCAL_PATH_PATTERNS = (
    re.compile(r"C:\\\\?Users\\\\?", re.IGNORECASE),
    re.compile(r"C:/Users/", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9_])/Users/[A-Za-z0-9._-]+"),
    re.compile(r"D:\\\\|D:/", re.IGNORECASE),
    re.compile(r"[\\/]Admin[\\/]"),
)


def test_no_hardcoded_local_paths_in_runtime_or_packaging() -> None:
    scan_dirs = [ROOT / "app", ROOT / "ai_worker", ROOT / "packaging", ROOT / "scripts"]
    violations: list[str] = []
    for base in scan_dirs:
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix not in (".py", ".spec", ".ps1", ".sh"):
                continue
            if "target" in path.parts or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                for pat in _FORBIDDEN_LOCAL_PATH_PATTERNS:
                    if pat.search(line):
                        violations.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert not violations, "Hardcoded local paths found:\n" + "\n".join(violations)


def test_spec_never_bundles_user_data_and_covers_runtime_modules() -> None:
    spec_path = ROOT / "packaging" / "karaoke_studio.spec"
    spec_text = spec_path.read_text(encoding="utf-8")
    compile(spec_text, str(spec_path), "exec")

    for forbidden in (
        "settings.json",
        "presets_registry.json",
        ".karaoke_studio",
        "song.kproj",
        "test assets",
        "exports",
    ):
        assert forbidden not in spec_text, f"Spec must not reference user/test artifact: {forbidden}"
    assert not re.search(r"(?<![A-Za-z0-9])\.lyricpulse\b", spec_text)

    for required_mod in (
        "PySide6.QtSvg",
        "PySide6.QtNetwork",
        "app.single_instance",
        "app.first_run",
        "app.preferences",
        "app.preferences_runtime",
        "app.ui.project_settings_dialog",
        "app.ui.media_workbench",
        "app.ui.preview_monitor",
        "app.ui.progress_dialog",
    ):
        assert f'"{required_mod}"' in spec_text, f"Spec hidden_imports missing {required_mod}"


def test_clean_profile_starts_without_local_privacy_leakage(tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QApplication
    from app.presets import CustomPresetStore
    from app.preferences import load_preferences
    from app.ui.project_settings_dialog import load_autosave_settings
    from app.ui.theme import (
        DEFAULT_THEME_ID,
        load_saved_last_export_dir,
        load_saved_last_open_dir,
        load_saved_theme_id,
    )

    profile = tmp_path / "fresh_user"
    profile.mkdir(parents=True, exist_ok=True)
    for env_key in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(env_key, str(profile))

    assert load_saved_theme_id() == DEFAULT_THEME_ID
    assert load_saved_last_open_dir() == ""
    assert load_saved_last_export_dir() == ""
    assert load_autosave_settings()["autosave_enabled"] is False
    prefs = load_preferences()
    assert prefs["reopen_last_project"] is False
    assert prefs["default_project_dir"] == ""
    assert prefs["default_export_dir"] == ""
    assert prefs["cache_dir"] == ""

    store = CustomPresetStore()
    assert store.custom_presets == {}

    app = QApplication.instance() or QApplication(sys.argv[:1])
    from app.ui.main_window import KaraokeStudioWindow

    win = KaraokeStudioWindow()
    try:
        assert win.project["title"] == ""
        assert win.project["artist"] == ""
        assert win.project.get("audio_path") in (None, "")
        assert win.project.get("background_media_path") in (None, "")
    finally:
        win._autosave_timer.stop()
        win.close()
        app.processEvents()
