from __future__ import annotations

import sys
from typing import Optional

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QMenu,
    QToolButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ai_worker.hardware_probe import (
    HardwareCapabilities,
    detect_hardware,
    get_cached_hardware,
    make_placeholder_hardware,
    start_background_hardware_and_runtime_warmup,
)
from ai_worker.model_manager import BUILTIN_MODEL_CATALOG, ModelManager
from ai_worker.onnx_runtime_host import get_cached_runtime_probe, probe_inference_runtimes
from app.i18n import normalize_language, tr
from app.ui.theme import (
    StudioColors,
    StudioMessageBox as QMessageBox,
    apply_windows_dark_titlebar,
    build_studio_qss,
    load_app_logo_icon,
)


def _format_bytes(num_bytes: int) -> str:
    val = max(0, int(num_bytes))
    if val < 1024:
        return f"{val} B"
    if val < 1024 * 1024:
        return f"{val / 1024.0:.1f} KB"
    if val < 1024 * 1024 * 1024:
        return f"{val / (1024.0 * 1024.0):.1f} MB"
    return f"{val / (1024.0 * 1024.0 * 1024.0):.2f} GB"


class _DownloadWorker(QThread):
    progress = Signal(object, object)
    finished_ok = Signal(str)
    cancelled = Signal(str)
    failed = Signal(str, str)

    def __init__(self, manager: ModelManager, model_id: str, mirror: str) -> None:
        super().__init__()
        self.manager = manager
        self.model_id = model_id
        self.mirror = mirror

    def run(self) -> None:
        try:
            self.manager.download_model(
                self.model_id,
                mirror=self.mirror,
                progress_cb=lambda d, t: self.progress.emit(d, t),
                cancel_cb=self.isInterruptionRequested,
            )
            self.finished_ok.emit(self.model_id)
        except InterruptedError:
            self.cancelled.emit(self.model_id)
        except Exception as exc:
            self.failed.emit(self.model_id, str(exc))


class AIModelManagerWidget(QWidget):
    """
    Reusable AI Model & Inference Runtime management panel.
    Embedded inside SettingsDialog ("AI Models & Engine") and ModelManagerDialog.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        parent: Optional[QWidget] = None,
        ui_lang: Optional[str] = None,
        hw: Optional[HardwareCapabilities] = None,
        hw_is_placeholder: Optional[bool] = None,
    ) -> None:
        super().__init__(parent)
        self.model_manager = model_manager
        self.ui_lang = normalize_language(ui_lang or getattr(parent, "ui_lang", "zh"))
        if hw is not None:
            self.hw = hw
            self._hw_is_placeholder = bool(hw_is_placeholder)
        else:
            cached_hw = get_cached_hardware()
            if cached_hw is not None:
                self.hw = cached_hw
                self._hw_is_placeholder = False
            else:
                self.hw = make_placeholder_hardware(tr(self.ui_lang, "set_hw_detecting"))
                self._hw_is_placeholder = True
        self._rt_cache: Optional[dict] = get_cached_runtime_probe(
            None if self._hw_is_placeholder else self.hw
        )
        self._probe_poll_timer: Optional[QTimer] = None
        self._worker: Optional[_DownloadWorker] = None
        self._active_download_id: Optional[str] = None
        self._download_queue: list[str] = []
        self._batch_succeeded: list[str] = []
        self._batch_failed: list[tuple[str, str]] = []
        self._batch_mode: bool = False
        self._show_dl_popups: bool = True

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(0, 0, 0, 0)

        # Hardware & Inference Runtime telemetry card (structured NLE status chips)
        telemetry_card = QFrame()
        telemetry_card.setObjectName("PrefCard")
        tel_l = QVBoxLayout(telemetry_card)
        tel_l.setContentsMargins(14, 10, 14, 10)
        tel_l.setSpacing(8)

        chips_row = QHBoxLayout()
        chips_row.setSpacing(8)

        self.chip_gpu, self.lbl_chip_gpu_k, self.lbl_chip_gpu_v, self._dot_gpu = self._make_telemetry_chip()
        self.chip_plat, self.lbl_chip_plat_k, self.lbl_chip_plat_v, self._dot_plat = self._make_telemetry_chip()
        self.chip_rt, self.lbl_chip_rt_k, self.lbl_chip_rt_v, self._dot_rt = self._make_telemetry_chip()

        chips_row.addWidget(self.chip_gpu, 2)
        chips_row.addWidget(self.chip_plat, 1)
        chips_row.addWidget(self.chip_rt, 2)
        # Compatibility telemetry objects remain available, but are not repeated as cards.
        self.chip_gpu.hide()
        self.chip_plat.hide()
        self.chip_rt.hide()
        tel_l.addLayout(chips_row)
        telemetry_card.setFixedHeight(32)
        telemetry_card.setStyleSheet("background: #232327; border: none; border-radius: 6px;")
        tel_l.setContentsMargins(8, 0, 8, 0)
        tel_l.setSpacing(0)

        # Hidden compatibility banner + concise runtime line
        self.hw_banner = QLabel()
        self.hw_banner.setVisible(False)
        tel_l.addWidget(self.hw_banner)

        from app.ui.project_settings_dialog import _ElidedLabel
        self.runtime_label = _ElidedLabel()
        self.runtime_label.setWordWrap(False)
        self.runtime_label.setStyleSheet("color: #E5E5EA; font-size: 11px; background: transparent; border: none;")
        tel_l.addWidget(self.runtime_label)
        layout.addWidget(telemetry_card)

        # Download source + local cache bar
        mirror_card = QFrame()
        mirror_card.setObjectName("PrefCard")
        mirror_v = QVBoxLayout(mirror_card)
        mirror_v.setContentsMargins(0, 6, 0, 6)
        mirror_v.setSpacing(6)

        mirror_row = QHBoxLayout()
        mirror_row.setSpacing(10)
        self.lbl_mirror = QLabel()
        self.lbl_mirror.setStyleSheet(f"color: {StudioColors.TEXT_PRIMARY}; font-size: 12px; font-weight: 600;")
        self.mirror_combo = QComboBox()
        self.mirror_combo.addItem("", "huggingface")
        self.mirror_combo.addItem("", "modelscope")
        self.mirror_combo.setMinimumWidth(200)

        self.lbl_disk_usage = QLabel()
        self.lbl_disk_usage.setStyleSheet(
            f"color: {StudioColors.TEXT_PRIMARY}; font-size: 11px; font-weight: 600; "
            f"background: {StudioColors.SURFACE_DEEP}; border: 1px solid {StudioColors.BORDER_SUBTLE}; "
            "border-radius: 5px; padding: 4px 10px;"
        )

        mirror_row.addWidget(self.lbl_mirror)
        mirror_row.addWidget(self.mirror_combo)
        mirror_row.addStretch(1)
        mirror_row.addWidget(self.lbl_disk_usage)
        mirror_v.addLayout(mirror_row)

        dir_div = QFrame()
        dir_div.setObjectName("PrefRowDivider")
        mirror_v.addWidget(dir_div)

        dir_row = QHBoxLayout()
        dir_row.setSpacing(8)
        from app.ui.project_settings_dialog import _ElidedLabel, _tabular
        _tabular(self.lbl_disk_usage)
        _tabular(self.runtime_label)
        self.lbl_dir = _ElidedLabel("")
        self.lbl_dir.setObjectName("PreferencePath")
        self.lbl_dir.setStyleSheet(f"color: {StudioColors.TEXT_SECONDARY}; font-size: 11px;")
        self.lbl_dir.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_dir.setToolTip(str(self.model_manager.models_dir))

        self.btn_change_dir = QPushButton()
        self.btn_change_dir.setStyleSheet("padding: 4px 10px;")
        self.btn_change_dir.clicked.connect(self._choose_models_dir)
        self.btn_open_dir = QPushButton()
        self.btn_open_dir.setStyleSheet("padding: 4px 10px;")
        self.btn_open_dir.clicked.connect(self._open_models_dir)

        dir_row.addWidget(self.lbl_dir, 1)
        dir_row.addWidget(self.btn_change_dir)
        dir_row.addWidget(self.btn_open_dir)
        mirror_v.addLayout(dir_row)
        layout.addWidget(mirror_card)

        # Model catalog table
        self.table = QTableWidget(0, 6)
        _tabular(self.table)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(False)
        self.table.setColumnHidden(1, True)
        self.table.setFrameShape(QFrame.Shape.NoFrame)
        self.table.setShowGrid(False)
        self.table.setWordWrap(True)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setStyleSheet(
            "QTableWidget::item { padding: 4px 8px; border-bottom: 1px solid #232327; }"
        )
        hh = self.table.horizontalHeader()
        hh.setMinimumSectionSize(48)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        for column, width in ((2, 104), (3, 72), (4, 116), (5, 82)):
            hh.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(column, width)
        layout.addWidget(self.table, 1)

        self.dl_progress_row = QWidget()
        dl_v = QVBoxLayout(self.dl_progress_row)
        dl_v.setContentsMargins(0, 2, 0, 2)
        dl_v.setSpacing(4)
        self.lbl_dl_status = QLabel()
        self.lbl_dl_status.setStyleSheet(f"color: {StudioColors.TEXT_PRIMARY}; font-size: 11px; font-weight: 600;")
        dl_v.addWidget(self.lbl_dl_status)

        dl_l = QHBoxLayout()
        dl_l.setContentsMargins(0, 0, 0, 0)
        dl_l.setSpacing(8)
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimumHeight(18)
        self.progress_bar.setMaximumHeight(20)
        self.progress_bar.setTextVisible(True)
        self.btn_cancel_dl = QPushButton()
        self.btn_cancel_dl.setStyleSheet("padding: 3px 10px;")
        self.btn_cancel_dl.clicked.connect(self._cancel_download)
        dl_l.addWidget(self.progress_bar, 1)
        dl_l.addWidget(self.btn_cancel_dl)
        dl_v.addLayout(dl_l)
        self.dl_progress_row.setVisible(False)
        layout.addWidget(self.dl_progress_row)

        # Action toolbar
        actions_row = QHBoxLayout()
        actions_row.setSpacing(8)
        self.btn_download_all = QPushButton()
        self.btn_download_all.setObjectName("PrimaryBtn")
        self.btn_download_all.clicked.connect(self._download_all_missing)
        self.btn_provision = QPushButton()
        self.btn_provision.clicked.connect(lambda: self._provision_all_lightweight_weights(show_popup=True))
        self.btn_verify = QPushButton()
        self.btn_verify.clicked.connect(lambda: self._verify_all_models(show_popup=True))
        actions_row.addStretch()
        actions_row.addWidget(self.btn_download_all)
        actions_row.addWidget(self.btn_verify)
        self.btn_provision.hide()
        tools = QToolButton()
        tools.setText("···")
        tools.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        tools_menu = QMenu(tools)
        self._provision_action = tools_menu.addAction("")
        self._provision_action.triggered.connect(self.btn_provision.click)
        # Lightweight synthetic packs are developer fixtures, not downloaded
        # pretrained models. Do not offer them as an install path in release UI.
        self._provision_action.setVisible(not getattr(sys, "frozen", False))
        if getattr(sys, "frozen", False):
            tools.hide()
        tools.setMenu(tools_menu)
        actions_row.addWidget(tools)
        layout.insertLayout(layout.indexOf(self.table), actions_row)

        self.set_ui_lang(self.ui_lang)
        self._ensure_telemetry_hydrated()

    def _ensure_telemetry_hydrated(self) -> None:
        if not self._hw_is_placeholder and self._rt_cache is not None:
            return
        start_background_hardware_and_runtime_warmup()
        if self._probe_poll_timer is None:
            self._probe_poll_timer = QTimer(self)
            self._probe_poll_timer.setTimerType(Qt.TimerType.CoarseTimer)
            self._probe_poll_timer.setInterval(120)
            self._probe_poll_timer.timeout.connect(self._poll_background_telemetry)
        self._probe_poll_timer.start()

    def _poll_background_telemetry(self) -> None:
        cached_hw = get_cached_hardware()
        cached_rt = get_cached_runtime_probe(cached_hw)
        if cached_hw is not None:
            self.hw = cached_hw
            self._hw_is_placeholder = False
        if cached_rt is not None:
            self._rt_cache = cached_rt
        if not self._hw_is_placeholder and self._rt_cache is not None:
            if self._probe_poll_timer is not None:
                self._probe_poll_timer.stop()
            self._refresh_telemetry_labels()

    def _refresh_telemetry_labels(self) -> None:
        L = self.ui_lang
        gpu_disp = tr(L, "set_hw_detecting") if self._hw_is_placeholder else self.hw.gpu_name
        self.hw_banner.setText(
            tr(
                L,
                "mm_hw_banner",
                gpu=gpu_disp,
                platform=self.hw.target_platform,
                providers=", ".join(self.hw.preferred_onnx_providers),
            )
        )
        self._update_telemetry_chips()
        self.runtime_label.setText(self._format_runtime_banner())
        self.runtime_label.setToolTip(str(self._rt_cache or {}) + "\n" + self.hw.gpu_name + "\n" + ", ".join(self.hw.preferred_onnx_providers))

    @staticmethod
    def _make_telemetry_chip() -> tuple[QFrame, QLabel, QLabel, QFrame]:
        chip = QFrame()
        chip.setObjectName("TelemetryChip")
        lay = QVBoxLayout(chip)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(2)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)
        dot = QFrame()
        dot.setFixedSize(7, 7)
        dot.setStyleSheet(f"background: {StudioColors.SUCCESS}; border-radius: 3px; border: none;")
        lbl_k = QLabel()
        lbl_k.setStyleSheet(f"color: {StudioColors.TEXT_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.4px;")
        top.addWidget(dot)
        top.addWidget(lbl_k, 1)
        lay.addLayout(top)

        lbl_v = QLabel()
        lbl_v.setStyleSheet(f"color: {StudioColors.TEXT_PRIMARY}; font-size: 12px; font-weight: 600;")
        lay.addWidget(lbl_v)
        return chip, lbl_k, lbl_v, dot

    def _update_telemetry_chips(self) -> None:
        L = self.ui_lang
        rt = self._rt_cache or get_cached_runtime_probe(
            None if self._hw_is_placeholder else self.hw
        )
        if rt is not None:
            self._rt_cache = rt
        gpu_disp = tr(L, "set_hw_detecting") if self._hw_is_placeholder else self.hw.gpu_name
        self.lbl_chip_gpu_k.setText(tr(L, "mm_chip_gpu"))
        self.lbl_chip_gpu_v.setText(gpu_disp)
        self.lbl_chip_gpu_v.setToolTip(", ".join(self.hw.preferred_onnx_providers))
        has_gpu = bool(self.hw.has_nvidia_cuda or self.hw.has_apple_silicon or self.hw.has_nvenc or self.hw.has_videotoolbox)
        gpu_dot_col = StudioColors.SUCCESS if has_gpu else StudioColors.ACCENT_PRIMARY
        self._dot_gpu.setStyleSheet(f"background: {gpu_dot_col}; border-radius: 3px; border: none;")

        self.lbl_chip_plat_k.setText(tr(L, "mm_chip_platform"))
        self.lbl_chip_plat_v.setText(self.hw.target_platform)
        self._dot_plat.setStyleSheet(f"background: {StudioColors.ACCENT_PRIMARY}; border-radius: 3px; border: none;")

        self.lbl_chip_rt_k.setText(tr(L, "mm_chip_runtime"))
        providers = self.hw.preferred_onnx_providers
        if rt is None:
            self.lbl_chip_rt_v.setText(tr(L, "set_hw_detecting"))
            rt_dot_col = StudioColors.WARNING
        else:
            ort_ver = f"ONNX {rt['onnxruntime_version']}" if rt["onnxruntime_available"] else "DSP"
            prov_short = providers[0].replace("ExecutionProvider", "") if providers else "CPU"
            self.lbl_chip_rt_v.setText(f"{ort_ver} ({prov_short})")
            rt_dot_col = StudioColors.SUCCESS if rt["onnxruntime_available"] else StudioColors.WARNING
        self._dot_rt.setStyleSheet(f"background: {rt_dot_col}; border-radius: 3px; border: none;")

    def set_ui_lang(self, lang: str) -> None:
        self.ui_lang = normalize_language(lang)
        L = self.ui_lang
        self._refresh_telemetry_labels()
        self.lbl_mirror.setText(tr(L, "mm_mirror"))
        self.mirror_combo.setItemText(0, tr(L, "mm_mirror_hf"))
        self.mirror_combo.setItemText(1, tr(L, "mm_mirror_ms"))
        self.lbl_dir.setText(f"{tr(L, 'mm_dir')} {self.model_manager.models_dir}")
        self.lbl_dir.setToolTip(str(self.model_manager.models_dir))
        self.btn_change_dir.setText(tr(L, "mm_btn_change_dir"))
        self.btn_open_dir.setText(tr(L, "mm_btn_open_dir"))
        self.btn_cancel_dl.setText(tr(L, "mm_btn_cancel_dl"))
        self.table.setHorizontalHeaderLabels(
            [
                tr(L, "mm_col_name"),
                tr(L, "mm_col_cat"),
                tr(L, "mm_col_lang"),
                tr(L, "mm_col_size"),
                tr(L, "mm_col_status"),
                tr(L, "mm_col_actions"),
            ]
        )
        self.btn_download_all.setText(tr(L, "mm_btn_download_all"))
        self.btn_provision.setText(tr(L, "mm_btn_provision"))
        self._provision_action.setText(tr(L, "mm_btn_provision"))
        self.btn_verify.setText(tr(L, "mm_btn_verify").replace("&", "&&"))
        if self._active_download_id:
            self._update_download_status_ui()
        self._refresh_table()

    def _localized_model_name(self, model_id: str, fallback: str) -> str:
        key = f"mm_name_{model_id}"
        val = tr(self.ui_lang, key)
        return fallback if val == key else val

    def _localized_model_category(self, category: str) -> str:
        key = f"mm_cat_{category}"
        val = tr(self.ui_lang, key)
        return category if val == key else val

    def _retranslate_existing_rows(self) -> None:
        L = self.ui_lang
        self.lbl_dir.setText(f"{tr(L, 'mm_dir')} {self.model_manager.models_dir}")
        used = _format_bytes(getattr(self, "_last_disk_usage_bytes", 0))
        self.lbl_disk_usage.setText(tr(L, "mm_disk_usage", size=used))
        models = self.model_manager.list_models()
        for row_idx, m in enumerate(models):
            name_it = self.table.item(row_idx, 0)
            if name_it is not None:
                name_it.setText(self._localized_model_name(m["model_id"], m["display_name"]))
            cat_it = self.table.item(row_idx, 1)
            if cat_it is not None:
                cat_it.setText(self._localized_model_category(m["category"]))
            health = self.model_manager.verify_model_health(m["model_id"], fast=True)
            if not m["installed"]:
                status_text = tr(L, "mm_status_uninstalled")
            elif health["is_valid_weights"]:
                status_text = tr(L, "mm_status_verified", fmt=health["format"])
            elif health["format"] == "offline_stub":
                status_text = tr(L, "mm_status_stub")
            else:
                status_text = tr(L, "mm_status_pending", fmt=health["format"])
            st_it = self.table.item(row_idx, 4)
            if st_it is not None:
                st_it.setText(status_text)
            cell_w = self.table.cellWidget(row_idx, 5)
            if cell_w is not None:
                btns = cell_w.findChildren(QPushButton)
                is_active = m["model_id"] == self._active_download_id
                is_queued = m["model_id"] in self._download_queue
                if len(btns) >= 1:
                    if is_active:
                        btns[0].setText(tr(L, "mm_btn_downloading"))
                    elif is_queued:
                        btns[0].setText(tr(L, "mm_btn_queued"))
                    else:
                        btns[0].setText(tr(L, "mm_btn_download") if not m["installed"] else tr(L, "mm_btn_redownload"))
                if len(btns) >= 2:
                    btns[1].setText(tr(L, "mm_btn_import"))
                if len(btns) >= 3:
                    btns[2].setText(tr(L, "mm_btn_remove"))
        self.table.resizeColumnsToContents()

    def _refresh_storage_labels(self) -> None:
        L = self.ui_lang
        self.lbl_dir.setText(f"{tr(L, 'mm_dir')} {self.model_manager.models_dir}")
        self.lbl_dir.setToolTip(str(self.model_manager.models_dir))
        used_bytes = self.model_manager.get_disk_usage_bytes()
        self._last_disk_usage_bytes = used_bytes
        used = _format_bytes(used_bytes)
        self.lbl_disk_usage.setText(tr(L, "mm_disk_usage", size=used))

    def _format_runtime_banner(self, *, allow_probe: bool = False) -> str:
        L = self.ui_lang
        rt = self._rt_cache or get_cached_runtime_probe(
            None if self._hw_is_placeholder else self.hw
        )
        if rt is None and allow_probe:
            rt = probe_inference_runtimes(self.hw)
            self._rt_cache = rt
        if rt is None:
            return tr(L, "set_hw_detecting")
        ort_tag = f"ONNX Runtime {rt['onnxruntime_version']}" if rt["onnxruntime_available"] else tr(L, "mm_rt_ort_miss")
        providers = rt.get("resolved_providers") or self.hw.preferred_onnx_providers
        accelerated = rt["onnxruntime_available"] and "CUDAExecutionProvider" in providers and self.hw.has_nvidia_cuda
        metal = rt["onnxruntime_available"] and "CoreMLExecutionProvider" in providers and self.hw.has_apple_silicon
        device = "CUDA" if accelerated else ("Metal" if metal else "CPU")
        state = ("已就绪" if L == "zh" else "已就緒") if L != "en" else "ready"
        if not rt["onnxruntime_available"]:
            state = "待校验" if L == "zh" else ("待校驗" if L == "zh-TW" else "needs verification")
        parts = [f"● {device} {state}", self.hw.gpu_name, ort_tag]
        if sys.platform == "darwin" and self.hw.has_apple_silicon:
            parts.append(tr(L, "mm_rt_mlx_ok") if rt["mlx_available"] else tr(L, "mm_rt_mlx_miss"))
        self.runtime_label.setToolTip(str(rt))
        return " · ".join(parts)

    def _refresh_table(self) -> None:
        L = self.ui_lang
        self._refresh_storage_labels()
        for r in range(self.table.rowCount()):
            for c in range(self.table.columnCount()):
                old_w = self.table.cellWidget(r, c)
                if old_w is not None:
                    self.table.removeCellWidget(r, c)
                    old_w.hide()
                    old_w.setParent(None)
                    old_w.deleteLater()
        models = self.model_manager.list_models()
        self.table.setRowCount(len(models))
        for row_idx, m in enumerate(models):
            self.table.setRowHeight(row_idx, 38)
            disp_name = self._localized_model_name(m["model_id"], m["display_name"])
            role = self._localized_model_category(m["category"])
            it_name = QTableWidgetItem(f"{disp_name}  · {role}")
            it_name.setToolTip(f"{disp_name} ({m['model_id']})")
            self.table.setItem(row_idx, 0, it_name)

            cat_txt = self._localized_model_category(m["category"])
            it_cat = QTableWidgetItem(cat_txt)
            it_cat.setForeground(QColor(StudioColors.TEXT_SECONDARY))
            self.table.setItem(row_idx, 1, it_cat)

            lang_txt = ", ".join(m["languages"])
            it_lang = QTableWidgetItem(lang_txt)
            it_lang.setForeground(QColor(StudioColors.TEXT_SECONDARY))
            self.table.setItem(row_idx, 2, it_lang)

            if m["installed"] and m.get("disk_bytes", 0) > 0:
                size_str = _format_bytes(m["disk_bytes"])
            else:
                size_str = f"{m['size_mb']} MB"
            it_size = QTableWidgetItem(size_str)
            it_size.setToolTip(f"{size_str} · {m['license']}")
            it_size.setForeground(QColor(StudioColors.TEXT_SECONDARY))
            self.table.setItem(row_idx, 3, it_size)

            health = self.model_manager.verify_model_health(m["model_id"], fast=True)
            if not m["installed"]:
                status_text = tr(L, "mm_status_uninstalled")
                status_color = QColor(StudioColors.WARNING)
            elif health["is_valid_weights"]:
                status_text = "● Ready" if L == "en" else ("● 已就緒" if L == "zh-TW" else "● 已就绪")
                status_color = QColor(StudioColors.SUCCESS)
            elif health["format"] == "offline_stub":
                status_text = tr(L, "mm_status_stub")
                status_color = QColor(StudioColors.ACCENT_PRIMARY)
            else:
                status_text = "● Needs verification" if L == "en" else ("● 待校驗" if L == "zh-TW" else "● 待校验")
                status_color = QColor(StudioColors.WARNING)
            status_item = QTableWidgetItem(status_text)
            status_item.setToolTip(f"{health.get('format', '')} · {health.get('message', '')}")
            status_item.setForeground(status_color)
            self.table.setItem(row_idx, 4, status_item)

            cell_w = QWidget()
            cell_l = QHBoxLayout(cell_w)
            cell_l.setContentsMargins(6, 5, 6, 5)
            cell_l.setSpacing(5)

            is_active = m["model_id"] == self._active_download_id
            is_queued = m["model_id"] in self._download_queue
            if is_active:
                dl_label = tr(L, "mm_btn_downloading")
            elif is_queued:
                dl_label = tr(L, "mm_btn_queued")
            else:
                dl_label = tr(L, "mm_btn_download") if not m["installed"] else tr(L, "mm_btn_redownload")

            if m["installed"]:
                overflow = QToolButton()
                overflow.setText("···")
                overflow.setAutoRaise(True)
                overflow.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
                overflow.setEnabled(not (is_active or is_queued))
                menu = QMenu(overflow)
                for key, callback in (
                    ("mm_btn_redownload", lambda _, mid=m["model_id"]: self._start_download(mid)),
                    ("mm_btn_import", lambda _, mid=m["model_id"]: self._import_offline(mid)),
                    ("mm_btn_remove", lambda _, mid=m["model_id"]: self._remove_model(mid, confirm=True)),
                ):
                    menu.addAction(tr(L, key)).triggered.connect(callback)
                overflow.setMenu(menu)
                cell_l.addStretch()
                cell_l.addWidget(overflow)
            else:
                btn_dl = QPushButton(dl_label)
                btn_dl.setObjectName("PrimaryBtn")
                btn_dl.setFixedHeight(24)
                btn_dl.setEnabled(not (is_active or is_queued))
                btn_dl.clicked.connect(lambda _=False, mid=m["model_id"]: self._start_download(mid))
                # Offline import stays reachable without adding another button to each row.
                btn_dl.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                btn_dl.customContextMenuRequested.connect(lambda pos, b=btn_dl, mid=m["model_id"]: self._offline_context(b, pos, mid))
                btn_dl.setToolTip(tr(L, "mm_btn_import"))
                cell_l.addWidget(btn_dl)

            self.table.setCellWidget(row_idx, 5, cell_w)
        self.table.resizeColumnsToContents()
        hdr_h = max(28, self.table.horizontalHeader().height())
        rows_h = sum(self.table.rowHeight(r) for r in range(len(models)))
        self.table.setMinimumHeight(min(280, hdr_h + rows_h + 6))

    def _offline_context(self, button, pos, model_id):
        menu = QMenu(button)
        menu.addAction(tr(self.ui_lang, "mm_btn_import")).triggered.connect(lambda: self._import_offline(model_id))
        menu.exec(button.mapToGlobal(pos))

    def _choose_models_dir(self) -> None:
        L = self.ui_lang
        picked = QFileDialog.getExistingDirectory(
            self,
            tr(L, "mm_dlg_pick_dir"),
            str(self.model_manager.models_dir),
        )
        if not picked:
            return
        migrate = False
        if any(self.model_manager.is_installed(s.model_id) for s in BUILTIN_MODEL_CATALOG):
            ans = QMessageBox.question(
                self,
                tr(L, "mm_dlg_migrate_t"),
                tr(L, "mm_dlg_migrate_m", path=picked),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            migrate = ans == QMessageBox.StandardButton.Yes
        new_path = self.model_manager.set_models_dir(picked, migrate_existing=migrate, persist=True)
        self._refresh_table()
        QMessageBox.information(
            self,
            tr(L, "mm_dlg_dir_changed_t"),
            tr(L, "mm_dlg_dir_changed_m", path=str(new_path)),
        )

    def _open_models_dir(self) -> None:
        self.model_manager.models_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.model_manager.models_dir)))

    def _model_display_name(self, model_id: Optional[str]) -> str:
        if not model_id:
            return ""
        spec = self.model_manager.catalog.get(model_id)
        return spec.display_name if spec is not None else model_id

    def _update_download_status_ui(self, downloaded: Optional[int] = None, total: Optional[int] = None) -> None:
        L = self.ui_lang
        name = self._model_display_name(self._active_download_id)
        header = tr(L, "mm_dl_active", name=name)
        if self._download_queue:
            header += tr(L, "mm_dl_queued_tail", count=len(self._download_queue))
        self.lbl_dl_status.setText(header)

        if downloaded is not None and total is not None and int(total) > 0:
            d = max(0, int(downloaded))
            t = max(1, int(total))
            self.progress_bar.setRange(0, 1000)
            self.progress_bar.setValue(min(1000, int((d * 1000) // t)))
            self.progress_bar.setFormat(f"{name} · {_format_bytes(d)} / {_format_bytes(t)} (%p%)")
            self.progress_bar.setTextVisible(True)
        elif downloaded is None and total is None and self.progress_bar.maximum() == 0:
            self.progress_bar.setFormat(header)
        elif downloaded is not None or total is not None:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat(header)

    def _start_download(self, model_id: str) -> None:
        self._enqueue_downloads([model_id])

    def _download_all_missing(self) -> None:
        targets: list[str] = []
        for spec in BUILTIN_MODEL_CATALOG:
            mid = spec.model_id
            if mid == self._active_download_id or mid in self._download_queue:
                continue
            if not self.model_manager.is_installed(mid):
                targets.append(mid)
            else:
                health = self.model_manager.verify_model_health(mid)
                if health.get("format") == "offline_stub":
                    targets.append(mid)
        if not targets:
            if self._show_dl_popups:
                L = self.ui_lang
                QMessageBox.information(self, tr(L, "mm_dlg_dl_all_none_t"), tr(L, "mm_dlg_dl_all_none_m"))
            return
        self._enqueue_downloads(targets)

    def _enqueue_downloads(self, model_ids: list[str]) -> None:
        added: list[str] = []
        for mid in model_ids:
            if mid not in self.model_manager.catalog:
                continue
            if mid == self._active_download_id or mid in self._download_queue or mid in added:
                continue
            added.append(mid)
        if not added:
            return

        if self._worker is not None and self._worker.isRunning():
            self._download_queue.extend(added)
            self._batch_mode = True
            self._update_download_status_ui()
            self._refresh_table()
            return

        self._batch_succeeded.clear()
        self._batch_failed.clear()
        self._batch_mode = len(added) > 1
        first_id = added[0]
        self._download_queue.extend(added[1:])
        self._launch_worker(first_id)

    def _launch_worker(self, model_id: str) -> None:
        mirror = self.mirror_combo.currentData()
        self._active_download_id = model_id
        self.dl_progress_row.setVisible(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.btn_cancel_dl.setEnabled(True)
        self._update_download_status_ui(0, 0)
        self._refresh_table()

        self._worker = _DownloadWorker(self.model_manager, model_id, mirror)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_download_done)
        self._worker.cancelled.connect(self._on_download_cancelled)
        self._worker.failed.connect(self._on_download_fail)
        self._worker.start()

    def _cancel_download(self) -> None:
        self._download_queue.clear()
        self._batch_mode = False
        if self._worker is not None and self._worker.isRunning():
            self.btn_cancel_dl.setEnabled(False)
            self._worker.requestInterruption()

    def _on_progress(self, downloaded: int, total: int) -> None:
        self._update_download_status_ui(downloaded, total)

    def _advance_or_finish_queue(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(500)
        if self._download_queue:
            next_id = self._download_queue.pop(0)
            self._launch_worker(next_id)
            return

        self._active_download_id = None
        self.dl_progress_row.setVisible(False)
        self.progress_bar.setVisible(False)
        self._refresh_table()

        if not self._show_dl_popups:
            return
        L = self.ui_lang
        if self._batch_mode:
            details_lines = [f"[OK] {mid}" for mid in self._batch_succeeded]
            details_lines.extend(f"[ERR] {mid}: {err}" for mid, err in self._batch_failed)
            QMessageBox.information(
                self,
                tr(L, "mm_dlg_batch_done_t"),
                tr(
                    L,
                    "mm_dlg_batch_done_m",
                    ok=len(self._batch_succeeded),
                    fail=len(self._batch_failed),
                    details="\n".join(details_lines),
                ),
            )
        elif self._batch_failed:
            _mid, err = self._batch_failed[-1]
            QMessageBox.warning(self, tr(L, "mm_dlg_dl_fail_t"), tr(L, "mm_dlg_dl_fail_m", err=err))
        elif self._batch_succeeded:
            mid = self._batch_succeeded[-1]
            QMessageBox.information(self, tr(L, "mm_dlg_dl_done_t"), tr(L, "mm_dlg_dl_done_m", model_id=mid))

    def _on_download_done(self, model_id: str) -> None:
        self._batch_succeeded.append(model_id)
        self._advance_or_finish_queue()

    def _on_download_cancelled(self, model_id: str) -> None:
        self._download_queue.clear()
        self._batch_mode = False
        self._active_download_id = None
        self.dl_progress_row.setVisible(False)
        self.progress_bar.setVisible(False)
        self._refresh_table()
        if self._show_dl_popups:
            QMessageBox.information(
                self,
                tr(self.ui_lang, "mm_dlg_dl_cancel_t"),
                tr(self.ui_lang, "mm_dlg_dl_cancel_m", model_id=model_id),
            )

    def _on_download_fail(self, model_id: str, err: str) -> None:
        self._batch_failed.append((model_id, err))
        self._advance_or_finish_queue()

    def _import_offline(self, model_id: str) -> None:
        L = self.ui_lang
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr(L, "mm_dlg_imp_pick", model_id=model_id),
            "",
            "Model Bundles (*.zip *.tar.gz *.tgz *.onnx *.bin *.pt);;All Files (*)",
        )
        if not path:
            return
        try:
            self.model_manager.import_offline_model_bundle(path, model_id)
            self._refresh_table()
            QMessageBox.information(self, tr(L, "mm_dlg_imp_ok_t"), tr(L, "mm_dlg_imp_ok_m", model_id=model_id))
        except Exception as exc:
            QMessageBox.critical(self, tr(L, "mm_dlg_imp_fail_t"), str(exc))

    def _remove_model(self, model_id: str, confirm: bool = False) -> bool:
        if confirm:
            L = self.ui_lang
            ans = QMessageBox.question(
                self,
                tr(L, "mm_dlg_rm_confirm_t"),
                tr(L, "mm_dlg_rm_confirm_m", model_id=model_id),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return False
        self.model_manager.remove_model(model_id)
        self._refresh_table()
        return True

    def _provision_all_lightweight_weights(self, show_popup: bool = True) -> int:
        count = 0
        for spec in BUILTIN_MODEL_CATALOG:
            if not self.model_manager.is_installed(spec.model_id):
                self.model_manager.provision_verified_local_weights(spec.model_id)
                count += 1
        self.runtime_label.setText(self._format_runtime_banner())
        self.runtime_label.setToolTip(str(self._rt_cache or {}) + "\n" + self.hw.gpu_name + "\n" + ", ".join(self.hw.preferred_onnx_providers))
        self._refresh_table()
        if show_popup:
            QMessageBox.information(
                self,
                tr(self.ui_lang, "mm_dlg_prov_t"),
                tr(self.ui_lang, "mm_dlg_prov_m", count=count),
            )
        return count

    def _verify_all_models(self, show_popup: bool = True) -> list[dict]:
        if self._hw_is_placeholder:
            self.hw = get_cached_hardware() or detect_hardware()
            self._hw_is_placeholder = False
        self.runtime_label.setText(self._format_runtime_banner(allow_probe=True))
        self._update_telemetry_chips()
        reports = self.model_manager.verify_all_models()
        self._refresh_table()
        if show_popup:
            lines = []
            for r in reports:
                flag = "OK" if r["is_valid_weights"] else ("STUB" if r["installed"] else "MISSING")
                lines.append(f"[{flag}] {r['model_id']}: {r['message']}")
            QMessageBox.information(self, tr(self.ui_lang, "mm_dlg_verify_t"), "\n".join(lines))
        return reports

    def shutdown_worker(self) -> None:
        if self._probe_poll_timer is not None:
            self._probe_poll_timer.stop()
        self._download_queue.clear()
        self._active_download_id = None
        if self._worker is not None and self._worker.isRunning():
            self._worker.requestInterruption()
            self._worker.wait(1500)


class ModelManagerDialog(QDialog):
    """
    Built-in AI Model Manager standalone dialog (delegating to AIModelManagerWidget).
    Preserved for direct programmatic invocation and tests alongside SettingsDialog embedding.
    """

    def __init__(self, model_manager: ModelManager, parent=None, ui_lang: Optional[str] = None) -> None:
        super().__init__(parent)
        self.model_manager = model_manager
        self.ui_lang = normalize_language(ui_lang or getattr(parent, "ui_lang", "zh"))
        L = self.ui_lang

        self.setWindowTitle(tr(L, "mm_title"))
        self.resize(1000, 580)
        self.setStyleSheet(build_studio_qss())
        logo_icon = load_app_logo_icon()
        if not logo_icon.isNull():
            self.setWindowIcon(logo_icon)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(14, 14, 14, 14)

        self.manager_widget = AIModelManagerWidget(model_manager, self, ui_lang=self.ui_lang)
        self.hw = self.manager_widget.hw
        self.runtime_label = self.manager_widget.runtime_label
        self.mirror_combo = self.manager_widget.mirror_combo
        self.table = self.manager_widget.table
        self.lbl_dl_status = self.manager_widget.lbl_dl_status
        self.progress_bar = self.manager_widget.progress_bar
        self.btn_download_all = self.manager_widget.btn_download_all
        self.btn_provision = self.manager_widget.btn_provision
        self.btn_verify = self.manager_widget.btn_verify
        self.btn_change_dir = self.manager_widget.btn_change_dir
        self.btn_open_dir = self.manager_widget.btn_open_dir
        self.lbl_disk_usage = self.manager_widget.lbl_disk_usage
        self.btn_cancel_dl = self.manager_widget.btn_cancel_dl
        layout.addWidget(self.manager_widget, 1)

        bottom = QHBoxLayout()
        bottom.addStretch()
        btn_close = QPushButton(tr(L, "mm_btn_close"))
        btn_close.clicked.connect(self.accept)
        bottom.addWidget(btn_close)
        layout.addLayout(bottom)

    def _provision_all_lightweight_weights(self, show_popup: bool = True) -> int:
        return self.manager_widget._provision_all_lightweight_weights(show_popup=show_popup)

    def _verify_all_models(self, show_popup: bool = True) -> list[dict]:
        return self.manager_widget._verify_all_models(show_popup=show_popup)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_dark_titlebar(self)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.manager_widget.shutdown_worker()
        super().closeEvent(event)
