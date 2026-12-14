from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.subtitle_tracks import (
    _line_plain_text,
    _singable_indices,
    find_matching_line_index,
)


def _lbl(ui_lang: str, zh: str, tw: str, en: str) -> str:
    if ui_lang == "zh-TW":
        return tw
    if ui_lang == "en":
        return en
    return zh


# Public import kept here for existing callers; the creation dialog has its own NLE surface.
from app.ui.new_subtitle_track_dialog import CreateSubtitleTrackDialog


class PropagateCalibrationDialog(QDialog):
    """
    Dialog to apply a calibrated line's karaoke timings to corresponding lines in other
    subtitle tracks (and optionally another line in the same track for repeated choruses).
    """

    def __init__(
        self,
        project: dict,
        src_track_id: str,
        src_line_index: int,
        *,
        ui_lang: str = "zh",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.project = project
        self.src_track_id = src_track_id
        self.src_line_index = src_line_index
        self.ui_lang = ui_lang
        self.setWindowTitle(
            _lbl(
                ui_lang,
                "将单行卡拉校对结果应用到其他字幕行列",
                "將單行卡拉校對結果套用到其他字幕行列",
                "Apply Line Karaoke Calibration to Other Tracks / Lines",
            )
        )
        self.resize(680, 420)

        tracks = project.get("subtitle_tracks") or []
        self._src_track = next((t for t in tracks if t.get("track_id") == src_track_id), tracks[0])
        self._src_line = (self._src_track.get("lines") or [])[src_line_index]

        root = QVBoxLayout(self)
        root.setSpacing(10)

        src_text = _line_plain_text(self._src_line)
        src_sig = len(_singable_indices(self._src_line.get("tokens") or [], True))
        lbl_src = QLabel(
            f"<b>{_lbl(ui_lang, '校对源：', '校對來源：', 'Source:')}</b> "
            f"[{self._src_track.get('track_id')}] {self._src_track.get('name')} · "
            f"#{src_line_index + 1} 「{src_text}」 ({src_sig} {_lbl(ui_lang, '字/词', '字/詞', 'tokens')})"
        )
        lbl_src.setWordWrap(True)
        root.addWidget(lbl_src)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            [
                _lbl(ui_lang, "应用", "套用", "Apply"),
                _lbl(ui_lang, "目标字幕轨", "目標字幕軌", "Target Track"),
                _lbl(ui_lang, "目标行", "目標行", "Target Line"),
                _lbl(ui_lang, "匹配方式预估", "匹配方式預估", "Mapping Preview"),
            ]
        )
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        root.addWidget(self.table, 1)

        self._row_meta: List[Tuple[dict, QCheckBox, QComboBox, QTableWidgetItem]] = []

        # Populate other tracks first (checked by default if unlocked & has lines),
        # then add an optional unchecked row for "Same track (repeated chorus)".
        ordered_tracks = [t for t in tracks if t.get("track_id") != src_track_id]
        if len(self._src_track.get("lines") or []) > 1:
            ordered_tracks.append(self._src_track)

        for trk in ordered_tracks:
            t_lines = trk.get("lines") or []
            if not t_lines:
                continue
            is_same_trk = trk.get("track_id") == src_track_id
            row_idx = self.table.rowCount()
            self.table.insertRow(row_idx)

            chk = QCheckBox()
            is_locked = bool(trk.get("locked", False))
            chk.setEnabled(not is_locked)
            chk.setChecked((not is_same_trk) and (not is_locked))
            chk_wrap = QWidget()
            cl = QHBoxLayout(chk_wrap)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cl.addWidget(chk)
            self.table.setCellWidget(row_idx, 0, chk_wrap)

            trk_title = f"[{trk.get('track_id')}] {trk.get('name')}"
            if is_same_trk:
                trk_title += _lbl(ui_lang, "（同轨复用）", "（同軌複用）", " (Same Track)")
            if is_locked:
                trk_title += " 🔒"
            item_trk = QTableWidgetItem(trk_title)
            item_trk.setFlags(item_trk.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row_idx, 1, item_trk)

            combo = QComboBox()
            for li, ln in enumerate(t_lines):
                if is_same_trk and li == src_line_index:
                    continue
                combo.addItem(f"#{li + 1} {_line_plain_text(ln)}", li)
            if not is_same_trk:
                m_idx, _ = find_matching_line_index(self._src_line, src_line_index, t_lines)
                if m_idx is not None:
                    c_pos = combo.findData(m_idx)
                    if c_pos >= 0:
                        combo.setCurrentIndex(c_pos)
            self.table.setCellWidget(row_idx, 2, combo)

            status_item = QTableWidgetItem("")
            status_item.setFlags(status_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row_idx, 3, status_item)

            self._row_meta.append((trk, chk, combo, status_item))
            combo.currentIndexChanged.connect(self._refresh_match_previews)

        self.chk_ignore_punct = QCheckBox(
            _lbl(ui_lang, "忽略标点/空格差异按有效字 1:1 精确对齐", "忽略標點/空格差異按有效字 1:1 精確對齊", "Ignore punctuation/spaces for 1:1 token alignment")
        )
        self.chk_ignore_punct.setChecked(True)
        self.chk_ignore_punct.toggled.connect(self._refresh_match_previews)
        root.addWidget(self.chk_ignore_punct)

        self.chk_sub_curves = QCheckBox(
            _lbl(ui_lang, "同步转音速度锚点 (sub_curves)", "同步轉音速度錨點 (sub_curves)", "Copy melisma sub-curves")
        )
        self.chk_sub_curves.setChecked(True)
        root.addWidget(self.chk_sub_curves)

        self.chk_shift_start = QCheckBox(
            _lbl(
                ui_lang,
                "保留目标行原起始时间（仅套用相对节奏，适合重复副歌）",
                "保留目標行原起始時間（僅套用相對節奏，適合重複副歌）",
                "Keep target line start time (apply relative rhythm only)",
            )
        )
        self.chk_shift_start.setChecked(False)
        root.addWidget(self.chk_shift_start)

        self._refresh_match_previews()

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

    def _refresh_match_previews(self) -> None:
        ign = bool(self.chk_ignore_punct.isChecked())
        src_cnt = len(_singable_indices(self._src_line.get("tokens") or [], ign))
        for trk, _chk, combo, status_item in self._row_meta:
            t_idx = combo.currentData()
            t_lines = trk.get("lines") or []
            if t_idx is None or not (0 <= int(t_idx) < len(t_lines)):
                status_item.setText("-")
                continue
            t_cnt = len(_singable_indices(t_lines[int(t_idx)].get("tokens") or [], ign))
            if src_cnt > 0 and src_cnt == t_cnt:
                status_item.setText(
                    f"✅ 1:1 {_lbl(self.ui_lang, '精确映射', '精確映射', 'Exact')} ({src_cnt}→{t_cnt})"
                )
            else:
                status_item.setText(
                    f"⚠️ {_lbl(self.ui_lang, '比例映射', '比例映射', 'Proportional')} ({src_cnt}→{t_cnt})"
                )

    def selected_targets(self) -> List[Tuple[str, int]]:
        out: List[Tuple[str, int]] = []
        for trk, chk, combo, _ in self._row_meta:
            if chk.isChecked() and combo.currentData() is not None:
                out.append((str(trk["track_id"]), int(combo.currentData())))
        return out

    def options(self) -> dict:
        return {
            "ignore_punctuation": bool(self.chk_ignore_punct.isChecked()),
            "copy_sub_curves": bool(self.chk_sub_curves.isChecked()),
            "shift_to_target_start": bool(self.chk_shift_start.isChecked()),
        }
