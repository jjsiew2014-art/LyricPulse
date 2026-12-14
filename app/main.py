from __future__ import annotations

import ctypes
import multiprocessing
import sys


def main() -> int:
    # PyInstaller must dispatch multiprocessing workers/resource trackers before
    # importing the GUI. Essential for shared-memory AI sidecars on macOS.
    multiprocessing.freeze_support()
    if "--ai-worker-stdio" in sys.argv:
        from ai_worker.worker_server import configure_worker_stdio, worker_main
        configure_worker_stdio()
        return worker_main(["--stdio"])
    if "--self-test" in sys.argv:
        from app.release_selftest import self_test_main
        return self_test_main(sys.argv[1:])
    from PySide6.QtWidgets import QApplication
    from app.single_instance import SingleInstanceGuard, activate_window
    from app.ui.main_window import LyricPulseWindow
    from app.ui.theme import (
        APP_NAME, apply_windows_dark_titlebar, apply_windows_taskbar_icon, load_app_logo_icon,
        register_platform_font_substitutions,
    )
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("com.lyricpulse.app")  # type: ignore[attr-defined]
        except Exception:
            pass
    app = QApplication(sys.argv)
    guard = SingleInstanceGuard("com.lyricpulse.app", parent=app)
    if not guard.acquire(sys.argv[1:]):
        return 0
    app.aboutToQuit.connect(guard.release)
    from app.first_run import initialize_first_run_language
    first_run_language = initialize_first_run_language()

    register_platform_font_substitutions()
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    logo_icon = load_app_logo_icon()
    if not logo_icon.isNull():
        app.setWindowIcon(logo_icon)
    win = LyricPulseWindow()
    if first_run_language is not None and getattr(win, "ui_lang", None) != first_run_language:
        win.set_language(first_run_language)
    guard.activation_requested.connect(lambda _argv, w=win: activate_window(w))
    if not logo_icon.isNull():
        win.setWindowIcon(logo_icon)
    win.showMaximized()
    apply_windows_dark_titlebar(win)
    apply_windows_taskbar_icon(win)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
