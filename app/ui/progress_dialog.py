from __future__ import annotations

import os
import sys
import time
from typing import Callable, Optional

from PySide6.QtCore import QEventLoop, QTimer, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.i18n import normalize_language, tr
from app.ui.theme import (
    StudioColors,
    StudioMessageBox,
    apply_windows_dark_titlebar,
    build_studio_qss,
    load_app_logo_icon,
    mono_font_family,
)


def set_prevent_system_sleep(enabled: bool) -> None:
    """Prevents OS idle sleep during long exports on Windows; safe no-op elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        es_continuous = 0x80000000
        es_system_required = 0x00000001
        flags = (es_continuous | es_system_required) if enabled else es_continuous
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def format_duration_human(seconds: float, ui_lang: str = "zh") -> str:
    """Formats remaining seconds into concise human-readable duration."""
    secs = max(0, int(round(seconds)))
    lang = normalize_language(ui_lang)
    hours, rem = divmod(secs, 3600)
    mins, rem_s = divmod(rem, 60)

    if lang == "en":
        if hours > 0:
            h_u = "hour" if hours == 1 else "hours"
            m_u = "minute" if mins == 1 else "minutes"
            return f"{hours} {h_u}, {mins} {m_u}" if mins > 0 else f"{hours} {h_u}"
        if mins > 0:
            m_u = "minute" if mins == 1 else "minutes"
            s_u = "second" if rem_s == 1 else "seconds"
            return f"{mins} {m_u}, {rem_s} {s_u}"
        s_u = "second" if rem_s == 1 else "seconds"
        return f"{rem_s} {s_u}"

    sec_label = "秒"
    min_label = "分"
    hr_label = "小時" if lang == "zh-TW" else "小时"
    if hours > 0:
        return f"{hours} {hr_label} {mins} {min_label}" if mins > 0 else f"{hours} {hr_label}"
    if mins > 0:
        return f"{mins} {min_label} {rem_s} {sec_label}"
    return f"{rem_s} {sec_label}"


def format_elapsed_mmss(seconds: float) -> str:
    """Formats elapsed seconds as `MM:SS` or `H:MM:SS`."""
    secs = max(0, int(seconds))
    hours, rem = divmod(secs, 3600)
    mins, rem_s = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{rem_s:02d}"
    return f"{mins:02d}:{rem_s:02d}"


class StudioProgressDialog(QDialog):
    """
    Premiere Pro-style window-modal progress dialog for blocking exclusive tasks
    (AI Lyrics ASR, Forced Alignment, and Video Rendering Export).
    Displays only ETA, capsule progress bar + percentage, elapsed time, and Cancel.
    """

    def __init__(self, parent: Optional[QWidget] = None, ui_lang: str = "zh") -> None:
        super().__init__(parent)
        self.ui_lang = normalize_language(ui_lang)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAutoFillBackground(True)
        self.setFixedSize(460, 148)

        logo_icon = load_app_logo_icon()
        if not logo_icon.isNull():
            self.setWindowIcon(logo_icon)

        self._start_ts: float = 0.0
        self._last_progress_ts: float = 0.0
        self._initial_fraction: float = 0.0
        self._last_fraction: float = 0.0
        self._ema_rate: Optional[float] = None
        self._pct: int = 0
        self._cancelling: bool = False
        self._allow_close: bool = True
        self._on_cancel: Optional[Callable[[], None]] = None
        self._confirm_threshold_sec: float = 10.0
        self._confirm_threshold_pct: int = 10
        self.confirm_cancel_enabled: bool = "PYTEST_CURRENT_TEST" not in os.environ

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._refresh_time_labels)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 14)
        root.setSpacing(10)

        self.lbl_eta = QLabel()
        self.lbl_eta.setWordWrap(False)
        root.addWidget(self.lbl_eta)

        bar_row = QHBoxLayout()
        bar_row.setSpacing(10)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(14)

        self.lbl_pct = QLabel("0%")
        self.lbl_pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_pct.setFixedWidth(40)

        bar_row.addWidget(self.progress_bar, 1)
        bar_row.addWidget(self.lbl_pct)
        root.addLayout(bar_row)

        root.addStretch(1)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(10)
        self.lbl_elapsed = QLabel()
        self.btn_cancel = QPushButton()
        self.btn_cancel.setMinimumWidth(84)
        self.btn_cancel.setFixedHeight(28)
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.clicked.connect(self._request_cancel)

        bottom_row.addWidget(self.lbl_elapsed, 1)
        bottom_row.addWidget(self.btn_cancel)
        root.addLayout(bottom_row)

        self._apply_theme_styles()

    def _apply_theme_styles(self) -> None:
        pal = self.palette()
        bg_col = QColor(StudioColors.PANEL_BG)
        fg_col = QColor(StudioColors.TEXT_PRIMARY)
        pal.setColor(QPalette.ColorRole.Window, bg_col)
        pal.setColor(QPalette.ColorRole.Base, bg_col)
        pal.setColor(QPalette.ColorRole.WindowText, fg_col)
        self.setPalette(pal)
        self.setStyleSheet(build_studio_qss())
        self.setAutoFillBackground(True)
        self.lbl_eta.setStyleSheet(
            f"color: {StudioColors.TEXT_PRIMARY}; font-size: 12px; font-weight: 500; background: transparent;"
        )
        self.lbl_pct.setStyleSheet(
            f"color: {StudioColors.TEXT_SECONDARY}; font-family: {mono_font_family()}; "
            "font-size: 12px; font-weight: 600; background: transparent;"
        )
        self.lbl_elapsed.setStyleSheet(
            f"color: {StudioColors.TEXT_MUTED}; font-family: {mono_font_family()}; "
            "font-size: 11px; background: transparent;"
        )
        self.progress_bar.setStyleSheet(
            f"""
            QProgressBar {{
                background-color: {StudioColors.SURFACE_DEEP};
                border: 1px solid {StudioColors.BORDER};
                border-radius: 7px;
            }}
            QProgressBar::chunk {{
                background-color: {StudioColors.ACCENT_PRIMARY};
                border-radius: 6px;
            }}
            """
        )
        self.btn_cancel.setStyleSheet(
            f"""
            QPushButton {{
                background-color: transparent;
                color: {StudioColors.TEXT_PRIMARY};
                border: 1px solid {StudioColors.BORDER};
                border-radius: 14px;
                padding: 4px 16px;
                font-size: 12px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {StudioColors.ELEVATED_BG};
                border-color: {StudioColors.TEXT_SECONDARY};
            }}
            QPushButton:pressed {{
                background-color: {StudioColors.SURFACE_DEEP};
            }}
            QPushButton:disabled {{
                color: {StudioColors.TEXT_MUTED};
                border-color: {StudioColors.BORDER_SUBTLE};
            }}
            """
        )

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_dark_titlebar(self)
        self.repaint()

    def _center_on_parent(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        geo = parent.frameGeometry()
        x = geo.center().x() - (self.width() // 2)
        y = geo.center().y() - (self.height() // 2)
        self.move(x, y)

    def start_task(
        self,
        title: str,
        *,
        initial_pct: int = 0,
        on_cancel: Optional[Callable[[], None]] = None,
        ui_lang: Optional[str] = None,
    ) -> None:
        if ui_lang is not None:
            self.ui_lang = normalize_language(ui_lang)
        self._apply_theme_styles()
        self.setWindowTitle(str(title or ""))
        now = time.monotonic()
        self._start_ts = now
        self._last_progress_ts = now
        self._pct = max(0, min(100, int(initial_pct)))
        self._initial_fraction = self._pct / 100.0
        self._last_fraction = self._initial_fraction
        self._ema_rate = None
        self._cancelling = False
        self._allow_close = False
        self._on_cancel = on_cancel

        self.progress_bar.setValue(self._pct)
        self.lbl_pct.setText(f"{self._pct}%")
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setText(tr(self.ui_lang, "prog_btn_cancel"))
        self._refresh_time_labels()
        self._timer.start()
        self._center_on_parent()
        self.ensurePolished()
        self.show()
        self.raise_()
        self.repaint()
        app = QApplication.instance()
        if app is not None:
            app.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def update_progress(
        self,
        pct: int,
        *,
        fraction: Optional[float] = None,
        now_ts: Optional[float] = None,
    ) -> None:
        clamped_pct = max(0, min(100, int(pct)))
        # Keep task progress monotonic so stage transitions never jump backwards
        self._pct = max(self._pct, clamped_pct)
        raw_frac = (
            max(0.0, min(1.0, float(fraction)))
            if fraction is not None
            else (self._pct / 100.0)
        )
        frac = max(self._last_fraction, raw_frac)
        now = now_ts if now_ts is not None else time.monotonic()
        dt = now - self._last_progress_ts
        df = frac - self._last_fraction
        if df > 1e-6 and dt >= 0.25:
            inst_rate = df / dt
            if self._ema_rate is None:
                self._ema_rate = inst_rate
            else:
                alpha = 0.25
                self._ema_rate = alpha * inst_rate + (1.0 - alpha) * self._ema_rate
            self._last_progress_ts = now
            self._last_fraction = frac
        elif frac > self._last_fraction:
            self._last_fraction = frac
            self._last_progress_ts = now

        self.progress_bar.setValue(self._pct)
        self.lbl_pct.setText(f"{self._pct}%")
        self._refresh_time_labels(now_ts=now)

    def _estimate_remaining_seconds(self, now: float) -> Optional[float]:
        elapsed = max(0.0, now - self._start_ts)
        if self._last_fraction >= 1.0 or self._pct >= 100:
            return 0.0
        work_done = max(0.0, self._last_fraction - self._initial_fraction)
        if elapsed < 2.0 or work_done < 0.03:
            return None
        idle = max(0.0, now - self._last_progress_ts)
        # If no progress update has arrived for >8s, the task is in a heavy stage;
        # avoid displaying a stale/misleading ETA (especially 0s).
        if idle > 8.0:
            return None
        overall_rate = work_done / elapsed
        ema = self._ema_rate
        if ema is not None and ema > 1e-7:
            # Cap overly optimistic burst rates against true overall throughput
            rate = min(ema, overall_rate * 2.5)
            if idle > 2.0:
                rate = min(rate, overall_rate)
        else:
            rate = overall_rate
        if rate <= 1e-7:
            return None
        remaining = (1.0 - self._last_fraction) / rate
        # While still running (<100%), never display "0 seconds remaining"
        return max(1.0, min(remaining, 86400.0))

    def _refresh_time_labels(self, now_ts: Optional[float] = None) -> None:
        now = now_ts if now_ts is not None else time.monotonic()
        elapsed = max(0.0, now - self._start_ts) if self._start_ts > 0 else 0.0
        self.lbl_elapsed.setText(
            tr(self.ui_lang, "prog_elapsed", elapsed=format_elapsed_mmss(elapsed))
        )
        if self._cancelling:
            self.lbl_eta.setText(tr(self.ui_lang, "prog_cancelling"))
            return
        rem = self._estimate_remaining_seconds(now)
        if rem is None:
            self.lbl_eta.setText(tr(self.ui_lang, "prog_eta_estimating"))
        else:
            self.lbl_eta.setText(
                tr(
                    self.ui_lang,
                    "prog_eta_remaining",
                    eta=format_duration_human(rem, self.ui_lang),
                )
            )

    def mark_cancelling(self) -> None:
        self._cancelling = True
        self.btn_cancel.setEnabled(False)
        self.lbl_eta.setText(tr(self.ui_lang, "prog_cancelling"))

    def finish_and_close(self) -> None:
        self._timer.stop()
        self._allow_close = True
        self._on_cancel = None
        if self.isVisible():
            self.close()

    def _request_cancel(self) -> None:
        if self._cancelling:
            return
        elapsed = (time.monotonic() - self._start_ts) if self._start_ts > 0 else 0.0
        if (
            self.confirm_cancel_enabled
            and elapsed > self._confirm_threshold_sec
            and self._pct > self._confirm_threshold_pct
        ):
            ans = StudioMessageBox.question(
                self,
                tr(self.ui_lang, "prog_cancel_confirm_title"),
                tr(self.ui_lang, "prog_cancel_confirm_msg"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        self.mark_cancelling()
        cb = self._on_cancel
        if cb is not None:
            cb()

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self._allow_close:
            event.ignore()
            self._request_cancel()
            return
        self._timer.stop()
        super().closeEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            event.accept()
            self._request_cancel()
            return
        super().keyPressEvent(event)
