from __future__ import annotations

import os
import sys

if sys.platform == "win32":
    # On Windows, Qt's 'offscreen' QPA plugin loads zero system fonts; use the native
    # 'windows' platform plugin with High-DPI scaling disabled so QFontComboBox, DirectWrite metrics,
    # and logical/physical grab() dimensions match 1:1 across DPI settings.
    os.environ.setdefault("QT_QPA_PLATFORM", "windows")
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")
    os.environ.setdefault("QT_SCALE_FACTOR", "1")


import pytest


@pytest.fixture(scope="session", autouse=True)
def windows_offscreen_system_fonts():
    """Give every headless Qt test real font metrics, not missing-glyph rectangles."""
    if sys.platform != "win32" or os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        yield
        return
    from pathlib import Path
    from PySide6.QtGui import QFontDatabase
    from PySide6.QtWidgets import QApplication
    application = QApplication.instance() or QApplication([])
    folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name in ("msyh.ttc", "msyhbd.ttc", "msjh.ttc", "msjhbd.ttc", "arial.ttf", "arialbd.ttf",
                 "segoeui.ttf", "segoeuib.ttf", "simkai.ttf"):
        path = folder / name
        if path.is_file():
            QFontDatabase.addApplicationFont(str(path))
    yield
    # Keep the application alive through the entire session; individual GUI tests
    # intentionally reuse QApplication.instance().
    assert application is not None
