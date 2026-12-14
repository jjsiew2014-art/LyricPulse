from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QVBoxLayout,
    QWidget,
)

from ai_worker.audio_aligner import (
    AudioAlignOptions,
    AudioAlignResult,
    align_audio_tracks,
)
from ai_worker.process_utils import TaskCancelledError, check_cancel
from app.background_jobs import CancellableWorker
from app.i18n import normalize_language, tr
from app.ui.theme import (
    StudioColors,
    apply_windows_dark_titlebar,
    build_studio_qss,
    load_app_logo_icon,
    load_app_logo_pixmap,
    mono_font_family,
)


class AutoAlignWorker(CancellableWorker):
    """Runs 4-stage waveform alignment in the background for 1 or all target tracks."""

    progress_changed = Signal(int, str)
    completed = Signal(object)  # Dict[track_id, AudioAlignResult]
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        ref_path: str,
        targets: List[dict],
        options: AudioAlignOptions,
        ref_offset_ms: int = 0,
        ref_offset_samples_44100: Optional[int] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.ref_path = ref_path
        self.targets = list(targets)
        self.options = options
        self.ref_offset_ms = int(ref_offset_ms)
        self.ref_offset_samples_44100 = (
            int(ref_offset_samples_44100) if ref_offset_samples_44100 is not None else None
        )

    def run(self) -> None:
        results: Dict[str, AudioAlignResult] = {}
        try:
            n = max(1, len(self.targets))
            for idx, tgt in enumerate(self.targets):
                check_cancel(self.is_cancelled)
                tid = str(tgt["track_id"])
                t_path = str(tgt.get("wav_path") or tgt.get("file_path") or "")
                if not t_path or not Path(t_path).is_file():
                    continue

                def _sub_prog(pct: int, stage: str, _i=idx, _n=n, _name=tgt.get("name", tid)) -> None:
                    overall = int(((_i + pct / 100.0) / _n) * 100)
                    self.progress_changed.emit(overall, f"[{_name}] {stage}")

                res = align_audio_tracks(
                    self.ref_path,
                    t_path,
                    self.options,
                    progress_cb=_sub_prog,
                    cancel_cb=self.is_cancelled,
                )
                # Shift relative offset onto reference track's timeline offset
                ref_samp = (
                    self.ref_offset_samples_44100
                    if self.ref_offset_samples_44100 is not None
                    else (int(round((self.ref_offset_ms / 1000.0) * 44100.0)) if self.ref_offset_ms != 0 else 0)
                )
                if ref_samp != 0:
                    res.offset_samples_at_44100 += ref_samp
                    res.offset_ms = float(res.offset_samples_at_44100) / 44.1
                    res.offset_ms_int = int(round(res.offset_ms))
                results[tid] = res

            check_cancel(self.is_cancelled)
            self.completed.emit(results)
        except TaskCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class AutoAlignDialog(QDialog):
    """Studio dialog for Master <-> Minus-One waveform alignment, drift check & batch alignment."""

    def __init__(
        self,
        tracks: List[dict],
        ui_lang: str = "zh",
        *,
        proxy_instrumental_path: Optional[str] = None,
        default_target_id: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.ui_lang = normalize_language(ui_lang)
        self.tracks = list(tracks)
        self.proxy_instrumental_path = proxy_instrumental_path
        self.results: Dict[str, AudioAlignResult] = {}
        self._worker: Optional[AutoAlignWorker] = None
        self.apply_options: dict = {}

        L = self.ui_lang
        self.resize(680, 560)
        self.setStyleSheet(build_studio_qss())
        logo_icon = load_app_logo_icon()
        if not logo_icon.isNull():
            self.setWindowIcon(logo_icon)
        self.setWindowTitle(tr(L, "aa_title"))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header
        hdr = QFrame()
        hdr.setObjectName("StudioDialogHeader")
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(18, 12, 18, 12)
        hl.setSpacing(10)
        lbl_logo = QLabel()
        pm = load_app_logo_pixmap(24)
        if not pm.isNull():
            lbl_logo.setPixmap(pm)
        lbl_logo.setFixedSize(24, 24)
        hl.addWidget(lbl_logo)
        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        lbl_t = QLabel(tr(L, "aa_title"))
        lbl_t.setStyleSheet(f"color: {StudioColors.TEXT_PRIMARY}; font-size: 14px; font-weight: 700; background: transparent;")
        lbl_s = QLabel(tr(L, "aa_subtitle"))
        lbl_s.setStyleSheet(f"color: {StudioColors.TEXT_SECONDARY}; font-size: 11px; background: transparent;")
        title_col.addWidget(lbl_t)
        title_col.addWidget(lbl_s)
        hl.addLayout(title_col, 1)
        outer.addWidget(hdr)

        body = QVBoxLayout()
        body.setContentsMargins(18, 14, 18, 14)
        body.setSpacing(12)

        def _make_card(title_txt: str) -> tuple[QFrame, QVBoxLayout]:
            card = QFrame()
            card.setObjectName("PrefCard")
            v = QVBoxLayout(card)
            v.setContentsMargins(14, 12, 14, 12)
            v.setSpacing(8)
            t = QLabel(title_txt)
            t.setObjectName("PrefCardTitle")
            v.addWidget(t)
            return card, v

        # 1. Track Selection & DSP Options
        cfg_card, cfg_v = _make_card(tr(L, "aa_grp_config"))
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(8)

        self.combo_ref = QComboBox()
        self.combo_target = QComboBox()
        for idx, trk in enumerate(self.tracks):
            label = f"A{idx + 1} · {trk.get('name', trk['track_id'])}"
            self.combo_ref.addItem(label, trk["track_id"])
        self.combo_ref.setCurrentIndex(0)
        self.combo_ref.currentIndexChanged.connect(self._rebuild_target_choices)
        self._rebuild_target_choices(default_target_id)

        form.addRow(tr(L, "aa_lbl_ref"), self.combo_ref)
        form.addRow(tr(L, "aa_lbl_target"), self.combo_target)
        cfg_v.addLayout(form)

        self.chk_side = QCheckBox(tr(L, "aa_chk_side"))
        self.chk_side.setChecked(True)
        self.chk_drift = QCheckBox(tr(L, "aa_chk_drift"))
        self.chk_drift.setChecked(True)
        self.chk_proxy = QCheckBox(tr(L, "aa_chk_proxy"))
        has_proxy = bool(self.proxy_instrumental_path and Path(self.proxy_instrumental_path).is_file())
        self.chk_proxy.setChecked(has_proxy)
        self.chk_proxy.setEnabled(has_proxy)
        self.chk_auto_phase = QCheckBox(tr(L, "aa_chk_auto_phase"))
        self.chk_auto_phase.setChecked(True)
        self.chk_match_rms = QCheckBox(tr(L, "aa_chk_match_rms"))
        self.chk_match_rms.setChecked(False)
        self.chk_drift_comp = QCheckBox(tr(L, "aa_chk_drift_comp"))
        self.chk_drift_comp.setChecked(False)

        for chk in (
            self.chk_side,
            self.chk_drift,
            self.chk_proxy,
            self.chk_auto_phase,
            self.chk_match_rms,
            self.chk_drift_comp,
        ):
            cfg_v.addWidget(chk)

        run_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.lbl_status = QLabel(tr(L, "aa_status_ready"))
        self.lbl_status.setStyleSheet(f"color: {StudioColors.TEXT_SECONDARY}; font-size: 11px;")
        self.btn_analyze = QPushButton(tr(L, "aa_btn_analyze"))
        self.btn_analyze.setObjectName("PrimaryBtn")
        self.btn_analyze.clicked.connect(self._start_analysis)
        run_row.addWidget(self.progress_bar, 1)
        run_row.addWidget(self.btn_analyze)
        cfg_v.addLayout(run_row)
        cfg_v.addWidget(self.lbl_status)
        body.addWidget(cfg_card)

        # 2. Diagnostic Results
        res_card, res_v = _make_card(tr(L, "aa_grp_results"))
        self.res_table = QTableWidget(0, 5)
        self.res_table.setHorizontalHeaderLabels([
            tr(L, "aa_col_track"),
            tr(L, "aa_col_offset"),
            tr(L, "aa_col_conf"),
            tr(L, "aa_col_method"),
            tr(L, "aa_col_notes"),
        ])
        self.res_table.verticalHeader().setVisible(False)
        self.res_table.setShowGrid(False)
        self.res_table.setAlternatingRowColors(True)
        hh = self.res_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.res_table.setMinimumHeight(130)
        res_v.addWidget(self.res_table)
        body.addWidget(res_card, 1)
        outer.addLayout(body, 1)

        # Footer
        footer = QFrame()
        footer.setObjectName("PrefFooter")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(18, 10, 18, 10)
        fl.setSpacing(8)
        fl.addStretch()
        self.btn_cancel = QPushButton(tr(L, "ps_btn_cancel"))
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_apply = QPushButton(tr(L, "aa_btn_apply"))
        self.btn_apply.setObjectName("PrimaryBtn")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._on_apply)
        fl.addWidget(self.btn_cancel)
        fl.addWidget(self.btn_apply)
        outer.addWidget(footer)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_windows_dark_titlebar(self)

    def _rebuild_target_choices(self, preferred_id: Optional[str] = None) -> None:
        L = self.ui_lang
        ref_id = self.combo_ref.currentData()
        cur = preferred_id if isinstance(preferred_id, str) else self.combo_target.currentData()
        self.combo_target.clear()
        non_refs = [(idx, t) for idx, t in enumerate(self.tracks) if t["track_id"] != ref_id]
        if len(non_refs) > 1:
            self.combo_target.addItem(tr(L, "aa_target_all_batch"), "__all__")
        for idx, trk in non_refs:
            self.combo_target.addItem(f"A{idx + 1} · {trk.get('name', trk['track_id'])}", trk["track_id"])
        if cur:
            idx = self.combo_target.findData(cur)
            if idx >= 0:
                cur_trk = next((t for _, t in non_refs if t["track_id"] == cur), None)
                has_user_other = any(t.get("role") != "ai_instrumental" for _, t in non_refs)
                if cur_trk is None or cur_trk.get("role") != "ai_instrumental" or not has_user_other:
                    self.combo_target.setCurrentIndex(idx)
                    return
        # Default to first real user Minus-One / custom track (skip ai_instrumental)
        user_non_refs = [
            (i, t) for i, t in non_refs if t.get("role") != "ai_instrumental"
        ]
        user_non_refs.sort(key=lambda pair: 0 if pair[1].get("role") == "minus_one" else 1)
        chosen = user_non_refs[0][1]["track_id"] if user_non_refs else (non_refs[0][1]["track_id"] if non_refs else None)
        if chosen:
            idx = self.combo_target.findData(chosen)
            if idx >= 0:
                self.combo_target.setCurrentIndex(idx)

    def _start_analysis(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            return
        ref_id = self.combo_ref.currentData()
        tgt_sel = self.combo_target.currentData()
        ref_trk = next((t for t in self.tracks if t["track_id"] == ref_id), None)
        if ref_trk is None:
            return
        ref_path = str(ref_trk.get("wav_path") or ref_trk.get("file_path") or "")
        if not ref_path or not Path(ref_path).is_file():
            return

        if tgt_sel == "__all__":
            user_targets = [
                t for t in self.tracks if t["track_id"] != ref_id and t.get("role") != "ai_instrumental"
            ]
            targets = user_targets or [t for t in self.tracks if t["track_id"] != ref_id]
        else:
            targets = [t for t in self.tracks if t["track_id"] == tgt_sel]
        if not targets:
            return

        proxy_p = self.proxy_instrumental_path if self.chk_proxy.isChecked() else None
        if proxy_p:
            target_paths = {str(t.get("wav_path") or t.get("file_path") or "") for t in targets}
            if str(proxy_p) in target_paths:
                proxy_p = None

        opts = AudioAlignOptions(
            use_side_channel=self.chk_side.isChecked(),
            detect_drift=self.chk_drift.isChecked(),
            proxy_instrumental_path=proxy_p,
        )
        self.btn_apply.setEnabled(False)
        self.btn_analyze.setText(tr(self.ui_lang, "aa_btn_stop"))
        self.progress_bar.setValue(0)
        self.lbl_status.setText(tr(self.ui_lang, "aa_status_running"))

        self._worker = AutoAlignWorker(
            ref_path,
            targets,
            opts,
            ref_offset_ms=int(ref_trk.get("offset_ms", 0)),
            ref_offset_samples_44100=ref_trk.get("offset_samples_44100"),
            parent=self,
        )
        self._worker.progress_changed.connect(self._on_progress)
        self._worker.completed.connect(self._on_completed)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.start()

    def _on_progress(self, pct: int, stage: str) -> None:
        self.progress_bar.setValue(max(0, min(100, int(pct))))
        self.lbl_status.setText(stage)

    def _on_completed(self, results: dict) -> None:
        self.results = dict(results)
        self.btn_analyze.setText(tr(self.ui_lang, "aa_btn_analyze"))
        self.progress_bar.setValue(100)
        self.lbl_status.setText(tr(self.ui_lang, "aa_status_done"))
        self._populate_results_table()
        self.btn_apply.setEnabled(bool(self.results))

    def _on_failed(self, err: str) -> None:
        self.btn_analyze.setText(tr(self.ui_lang, "aa_btn_analyze"))
        self.lbl_status.setText(f"Error: {err}")

    def _on_cancelled(self) -> None:
        self.btn_analyze.setText(tr(self.ui_lang, "aa_btn_analyze"))
        self.lbl_status.setText(tr(self.ui_lang, "aa_status_cancelled"))

    def _populate_results_table(self) -> None:
        L = self.ui_lang
        by_id = {t["track_id"]: t for t in self.tracks}
        self.res_table.setRowCount(len(self.results))
        any_drift = False
        for row, (tid, res) in enumerate(self.results.items()):
            self.res_table.setRowHeight(row, 30)
            trk = by_id.get(tid, {})
            name = trk.get("name", tid)
            notes: List[str] = []
            if res.polarity_inverted:
                notes.append(tr(L, "aa_note_polarity"))
            if abs(res.total_drift_ms) > 15.0:
                any_drift = True
                notes.append(tr(L, "aa_note_drift", ppm=f"{res.drift_ppm:+.1f}", ms=f"{res.total_drift_ms:+.1f}"))
            if res.cancel_db is not None:
                notes.append(f"Cancel {res.cancel_db:+.1f} dB")
            if abs(res.rms_gain_ratio - 1.0) > 0.12:
                notes.append(f"Gain x{res.rms_gain_ratio:.2f}")
            if not notes:
                notes.append(tr(L, "aa_note_clean"))

            off_item = QTableWidgetItem(f"{res.offset_ms:+.2f} ms")
            off_item.setToolTip(f"{res.offset_samples_at_44100:+d} samples @ 44.1kHz")
            items = [
                QTableWidgetItem(f"{tid} · {name}"),
                off_item,
                QTableWidgetItem(f"{int(round(res.confidence * 100))}%"),
                QTableWidgetItem(res.method_used),
                QTableWidgetItem("; ".join(notes)),
            ]
            for col, it in enumerate(items):
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.res_table.setItem(row, col, it)
        if any_drift:
            self.chk_drift_comp.setChecked(True)

    def _on_apply(self) -> None:
        self.apply_options = {
            "ref_track_id": self.combo_ref.currentData(),
            "auto_invert_phase": self.chk_auto_phase.isChecked(),
            "match_rms": self.chk_match_rms.isChecked(),
            "compensate_drift": self.chk_drift_comp.isChecked(),
        }
        self.accept()

    def _on_cancel(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1000)
        self.reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1000)
        super().closeEvent(event)
