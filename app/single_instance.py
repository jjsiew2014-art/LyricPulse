from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Sequence

from PySide6.QtCore import QLockFile, QObject, Qt, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QWidget


def _sanitize_instance_id(app_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(app_id or "lyricpulse")).strip("._-")
    return cleaned or "lyricpulse"


def activate_window(win: Optional[QWidget]) -> None:
    """Bring an existing application window to the foreground."""
    if win is None:
        return
    if win.isMinimized():
        win.setWindowState((win.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)
    if not win.isVisible():
        win.show()
    win.raise_()
    win.activateWindow()
    app = QApplication.instance()
    if app is not None:
        try:
            QApplication.alert(win, 0)
        except Exception:
            pass
    if (
        sys.platform == "win32"
        and os.environ.get("QT_QPA_PLATFORM", "").strip().lower() != "offscreen"
        and QApplication.platformName().lower() == "windows"
    ):
        try:
            hwnd = int(win.winId())
            if hwnd:
                ctypes.windll.user32.SetForegroundWindow(ctypes.c_void_p(hwnd))  # type: ignore[attr-defined]
        except Exception:
            pass


class SingleInstanceGuard(QObject):
    """Cross-platform single-instance lock + local IPC activation channel."""

    activation_requested = Signal(list)

    def __init__(
        self,
        app_id: str = "com.lyricpulse.app",
        lock_dir: Optional[Path] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.app_id = _sanitize_instance_id(app_id)
        self.server_name = f"{self.app_id}_ipc"
        base_dir = Path(lock_dir) if lock_dir is not None else Path(tempfile.gettempdir())
        base_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = base_dir / f"{self.app_id}.lock"
        self._lock_file = QLockFile(str(self.lock_path))
        self._lock_file.setStaleLockTime(0)
        self._server: Optional[QLocalServer] = None
        self._acquired: bool = False

    @property
    def is_primary(self) -> bool:
        return self._acquired

    def acquire(self, argv: Sequence[str] = ()) -> bool:
        """Try to become the primary instance; notify the running instance if already active."""
        if self._acquired:
            return True

        if self._lock_file.tryLock(100):
            self._acquired = True
            QLocalServer.removeServer(self.server_name)
            server = QLocalServer(self)
            server.newConnection.connect(self._on_new_connection)
            if server.listen(self.server_name):
                self._server = server
            else:
                server.deleteLater()
            return True

        self._notify_primary(argv)
        return False

    def _notify_primary(self, argv: Sequence[str]) -> bool:
        payload = json.dumps({"action": "activate", "argv": [str(a) for a in argv]}, ensure_ascii=False).encode("utf-8")
        deadline = time.monotonic() + 0.6
        while True:
            sock = QLocalSocket(self)
            sock.connectToServer(self.server_name)
            if sock.waitForConnected(200):
                sock.write(payload + b"\n")
                sock.flush()
                sock.waitForBytesWritten(300)
                sock.disconnectFromServer()
                return True
            sock.abort()
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            if sock is None:
                continue
            sock.readyRead.connect(lambda s=sock: self._read_client_message(s))
            if sock.bytesAvailable() > 0:
                self._read_client_message(sock)

    def _read_client_message(self, sock: QLocalSocket) -> None:
        raw = bytes(sock.readAll()).decode("utf-8", errors="replace").strip()
        if not raw:
            return
        argv: list[str] = []
        for line in raw.splitlines():
            try:
                data = json.loads(line)
                if isinstance(data, dict):
                    raw_argv = data.get("argv", [])
                    if isinstance(raw_argv, list):
                        argv = [str(x) for x in raw_argv]
            except Exception:
                pass
        self.activation_requested.emit(argv)

    def release(self) -> None:
        if self._server is not None:
            try:
                self._server.close()
            except Exception:
                pass
            self._server = None
            QLocalServer.removeServer(self.server_name)
        if self._acquired:
            try:
                self._lock_file.unlock()
            except Exception:
                pass
            self._acquired = False
