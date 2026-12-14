"""Transfer the installer's language to each user's first application launch."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

FIRST_RUN_SETTINGS = "lyricpulse-first-run.json"


def canonical_language(value: object) -> str | None:
    from app.i18n import LANGUAGE_ALIASES
    return LANGUAGE_ALIASES.get(value.strip().lower()) if isinstance(value, str) else None


def initialize_first_run_language(install_dir: Path | None = None) -> str | None:
    """Persist a seed only if no valid user language exists; never reset preferences.

    The seed belongs to the installation, not the installing account. Thus an
    elevated installer and a later non-admin launch use the launching user's
    preferences. Retain the seed for other users; do not write into install_dir.
    Source launches without an explicit install_dir retain their existing defaults.
    """
    if install_dir is None:
        if not getattr(sys, "frozen", False):
            return None
        install_dir = Path(sys.executable).resolve().parent
    from app.preferences import patch_config, read_config
    try:
        config = read_config()
    except (OSError, ValueError) as exc:
        logging.warning("Cannot read existing language preferences; leaving them untouched: %s", exc)
        return None
    existing = canonical_language(config.get("ui_lang"))
    if existing is not None:
        return existing
    language = "en"
    seed = Path(install_dir) / FIRST_RUN_SETTINGS
    try:
        data = json.loads(seed.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            language = canonical_language(data.get("ui_lang")) or "en"
    except (OSError, ValueError):
        pass
    try:
        patch_config({"ui_lang": language})
    except (OSError, ValueError) as exc:
        logging.warning("Cannot persist first-run language: %s", exc)
    return language
