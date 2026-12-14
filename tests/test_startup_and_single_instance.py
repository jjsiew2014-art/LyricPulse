from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

from PySide6.QtCore import QEventLoop, QTimer, Qt
from PySide6.QtWidgets import QApplication, QWidget

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.single_instance import SingleInstanceGuard, activate_window
from app.ui.theme import CollapsibleBox


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    return app


def test_collapsible_box_expanded_never_flashes_top_level_window() -> None:
    _ensure_qapp()
    shown_windows: list[tuple[str, str]] = []
    orig_set_visible = QWidget.setVisible

    def _traced_set_visible(self: QWidget, visible: bool) -> None:
        if visible and self.isWindow():
            shown_windows.append((type(self).__name__, self.objectName()))
        orig_set_visible(self, visible)

    QWidget.setVisible = _traced_set_visible  # type: ignore[method-assign]
    try:
        host = QWidget()
        box = CollapsibleBox("Test Section", expanded=True, parent=host)
        assert box.body.parent() is box
        assert box.toggle_btn.parent() is box
        assert shown_windows == []
        host.deleteLater()
    finally:
        QWidget.setVisible = orig_set_visible  # type: ignore[method-assign]


def test_single_instance_guard_blocks_second_instance_and_notifies_primary(tmp_path: Path) -> None:
    app = _ensure_qapp()
    app_id = f"lyricpulse_test_{uuid.uuid4().hex}"
    primary = SingleInstanceGuard(app_id=app_id, lock_dir=tmp_path)
    secondary = SingleInstanceGuard(app_id=app_id, lock_dir=tmp_path)

    received: list[list[str]] = []
    loop = QEventLoop()
    primary.activation_requested.connect(lambda argv: (received.append(list(argv)), loop.quit()))

    try:
        assert primary.acquire() is True
        assert primary.is_primary is True

        assert secondary.acquire(["--open", "demo.kproj"]) is False
        assert secondary.is_primary is False

        QTimer.singleShot(1000, loop.quit)
        if not received:
            loop.exec()
        app.processEvents()

        assert received == [["--open", "demo.kproj"]]

        primary.release()
        assert primary.is_primary is False

        tertiary = SingleInstanceGuard(app_id=app_id, lock_dir=tmp_path)
        try:
            assert tertiary.acquire() is True
            assert tertiary.is_primary is True
        finally:
            tertiary.release()
    finally:
        secondary.release()
        primary.release()


def test_activate_window_restores_minimized_widget() -> None:
    app = _ensure_qapp()
    win = QWidget()
    win.showMinimized()
    app.processEvents()
    assert win.isMinimized()

    activate_window(win)
    app.processEvents()

    assert not win.isMinimized()
    assert win.isVisible()
    assert not (win.windowState() & Qt.WindowState.WindowMinimized)
    win.close()
    win.deleteLater()
