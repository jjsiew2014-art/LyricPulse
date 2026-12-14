from __future__ import annotations

import json
from pathlib import Path

import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

import karaoke_pybridge
from ai_worker.media_io import parse_srt_or_lrc_lyrics
from app.project_pack import export_kpack, import_kpack
from app.subtitle_tracks import (
    MAX_SUBTITLE_TRACKS,
    apply_line_calibration_to_targets,
    create_subtitle_track,
    derive_ruby_only_lines,
    ensure_subtitle_tracks,
    propagate_line_calibration,
)
import app.ui.main_window as mw_mod
from app.ui.subtitle_sync_dialog import CreateSubtitleTrackDialog, PropagateCalibrationDialog


def _sample_srt(lines: list[tuple[str, str, str]]) -> str:
    blocks = []
    for idx, (s, e, text) in enumerate(lines, 1):
        blocks.append(f"{idx}\n{s} --> {e}\n{text}")
    return "\n\n".join(blocks) + "\n"


def test_parse_elrc_and_ass_preserves_token_timings() -> None:
    elrc = "[00:01.00]<00:01.00>今<00:01.40>天<00:02.00>我<00:02.50>\n"
    plain, cues = parse_srt_or_lrc_lyrics(elrc, suffix=".elrc")
    assert "今天我" in plain
    assert len(cues) == 1
    toks = cues[0]["token_timings"]
    assert [t["text"] for t in toks] == ["今", "天", "我"]
    assert toks[0]["start_ms"] == 1000 and toks[0]["end_ms"] == 1400
    assert toks[1]["start_ms"] == 1400 and toks[1]["end_ms"] == 2000
    assert toks[2]["start_ms"] == 2000 and toks[2]["end_ms"] == 2500

    ass = (
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:03.00,0:00:04.50,KTV_Male,,0,0,0,,{\\kf50}海{\\kf40}阔{\\kf60}天\n"
    )
    plain_a, cues_a = parse_srt_or_lrc_lyrics(ass, suffix=".ass")
    assert plain_a == "海阔天"
    assert cues_a[0]["role"] == "male"
    assert len(cues_a[0]["token_timings"]) == 3
    assert cues_a[0]["token_timings"][0]["end_ms"] == 3500
    assert cues_a[0]["token_timings"][1]["end_ms"] == 3900


def test_propagate_calibration_exact_proportional_and_repeated_chorus() -> None:
    # Exact 1:1 with punctuation tolerance & sub_curves copy
    src_line = {
        "line_id": "s1_L001",
        "start_ms": 1000,
        "end_ms": 2600,
        "tokens": [
            {
                "token_id": "t1", "text": "原", "start_ms": 1000, "end_ms": 1400,
                "sub_curves": [{"offset_ms": 0, "duration_ms": 200, "weight": 0.5}, {"offset_ms": 200, "duration_ms": 200, "weight": 0.5}],
            },
            {"token_id": "t2", "text": "谅", "start_ms": 1400, "end_ms": 1900, "sub_curves": []},
            {"token_id": "t3", "text": "，", "start_ms": 1900, "end_ms": 1940, "sub_curves": []},
            {"token_id": "t4", "text": "我", "start_ms": 1940, "end_ms": 2600, "sub_curves": []},
        ],
    }
    # Target HK Traditional (no comma) -> still 3 singable chars -> exact 1:1!
    tgt_hk = {
        "line_id": "s2_L001",
        "start_ms": 0,
        "end_ms": 900,
        "tokens": [
            {"token_id": "h1", "text": "原", "start_ms": 0, "end_ms": 300, "sub_curves": []},
            {"token_id": "h2", "text": "諒", "start_ms": 300, "end_ms": 600, "sub_curves": []},
            {"token_id": "h3", "text": "我", "start_ms": 600, "end_ms": 900, "sub_curves": []},
        ],
    }
    res = propagate_line_calibration(src_line, tgt_hk, ignore_punctuation=True, copy_sub_curves=True)
    assert res["mode"] == "exact_1to1"
    assert [t["start_ms"] for t in tgt_hk["tokens"]] == [1000, 1400, 1940]
    assert [t["end_ms"] for t in tgt_hk["tokens"]] == [1400, 1900, 2600]
    assert len(tgt_hk["tokens"][0]["sub_curves"]) == 2

    # Different token count (English 2 words) -> proportional within calibrated line span
    tgt_en = {
        "line_id": "s3_L001",
        "start_ms": 0,
        "end_ms": 800,
        "tokens": [
            {"token_id": "e1", "text": "Forgive", "start_ms": 0, "end_ms": 400, "sub_curves": []},
            {"token_id": "e2", "text": "me", "start_ms": 400, "end_ms": 800, "sub_curves": []},
        ],
    }
    res_en = propagate_line_calibration(src_line, tgt_en)
    assert res_en["mode"] == "proportional"
    assert tgt_en["start_ms"] == 1000
    assert tgt_en["end_ms"] == 2600
    assert tgt_en["tokens"][0]["end_ms"] == tgt_en["tokens"][1]["start_ms"]

    # Repeated chorus: shift_to_target_start preserves relative rhythm at 30_000ms
    tgt_chorus2 = {
        "line_id": "s1_L010",
        "start_ms": 30000,
        "end_ms": 31000,
        "tokens": [
            {"token_id": "c1", "text": "原", "start_ms": 30000, "end_ms": 30300, "sub_curves": []},
            {"token_id": "c2", "text": "谅", "start_ms": 30300, "end_ms": 30600, "sub_curves": []},
            {"token_id": "c3", "text": "我", "start_ms": 30600, "end_ms": 31000, "sub_curves": []},
        ],
    }
    res_c2 = propagate_line_calibration(src_line, tgt_chorus2, shift_to_target_start=True)
    assert res_c2["mode"] == "exact_1to1"
    assert tgt_chorus2["tokens"][0]["start_ms"] == 30000
    assert tgt_chorus2["tokens"][0]["end_ms"] == 30400
    assert tgt_chorus2["tokens"][2]["end_ms"] == 31600


def test_mainwindow_five_subtitle_tracks_import_paste_derive_sync_and_persistence(tmp_path: Path) -> None:
    assert karaoke_pybridge.MAX_SUBTITLE_TRACKS == 5
    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.resize(1280, 840)
        win.show()

        # 1. Import 2 subtitle files at once (S1 Chinese + S2 HK Traditional)
        p_zh = tmp_path / "中文主轨.srt"
        p_hk = tmp_path / "港式中文.srt"
        p_zh.write_text(
            _sample_srt([("00:00:01,000", "00:00:03,000", "今天我"), ("00:00:04,000", "00:00:06,000", "寒夜里")]),
            encoding="utf-8",
        )
        p_hk.write_text(
            _sample_srt([("00:00:01,000", "00:00:03,000", "今天我"), ("00:00:04,000", "00:00:06,000", "寒夜裡")]),
            encoding="utf-8",
        )
        win.import_subtitle_files([str(p_zh), str(p_hk)], show_dialog=False)
        assert len(win.project["subtitle_tracks"]) == 2
        assert win.project["subtitle_tracks"][0]["track_id"] == "S1"
        assert win.project["subtitle_tracks"][1]["track_id"] == "S2"

        # 2. Switch back to S1 and derive S3 Phonetic/Ruby-Only track
        win.switch_subtitle_track("S1")
        s3 = win.derive_subtitle_track("derive_ruby", name="仅注音")
        assert s3["track_id"] == "S3"
        assert s3["kind"] == "ruby_only"
        assert len(s3["lines"]) == 2
        assert len(s3["lines"][0]["tokens"]) == 3

        # 3. Create S4 & S5 via pasted text (reaches 5-track limit)
        s4 = win.create_subtitle_track_from_text("英文翻译", "Today I\nIn cold night", kind="translation")
        s5 = win.create_subtitle_track_from_text("备用轨", "今天我\n寒夜里", kind="custom")
        assert s4["track_id"] == "S4"
        assert s5["track_id"] == "S5"
        assert len(win.project["subtitle_tracks"]) == MAX_SUBTITLE_TRACKS

        # 4. Attempting to import a 6th file is capped at 5 tracks cleanly
        p_extra = tmp_path / "第6条超限.srt"
        p_extra.write_text(_sample_srt([("00:00:01,000", "00:00:02,000", "超限")]), encoding="utf-8")
        win.import_subtitle_files([str(p_extra)], show_dialog=False)
        assert len(win.project["subtitle_tracks"]) == MAX_SUBTITLE_TRACKS

        # 5. Calibrate line 0 in S1 and propagate to S2 (HK), S3 (Ruby), and S4 (EN)
        win.switch_subtitle_track("S1")
        l0 = win.project["lines"][0]
        l0["tokens"][0]["start_ms"], l0["tokens"][0]["end_ms"] = 1050, 1550
        l0["tokens"][1]["start_ms"], l0["tokens"][1]["end_ms"] = 1550, 2150
        l0["tokens"][2]["start_ms"], l0["tokens"][2]["end_ms"] = 2150, 2950
        l0["start_ms"], l0["end_ms"] = 1050, 2950
        win._persist_project("calibrate_s1_l0")

        rep = win.propagate_line_calibration_to_tracks(
            0, [("S2", 0), ("S3", 0), ("S4", 0)]
        )
        assert rep["S2#1"]["mode"] == "exact_1to1"
        assert rep["S3#1"]["mode"] == "exact_1to1"
        assert rep["S4#1"]["mode"] == "proportional"

        s2_l0 = win.project["subtitle_tracks"][1]["lines"][0]
        s3_l0 = win.project["subtitle_tracks"][2]["lines"][0]
        assert [t["end_ms"] for t in s2_l0["tokens"]] == [1550, 2150, 2950]
        assert [t["end_ms"] for t in s3_l0["tokens"]] == [1550, 2150, 2950]

        # Undo rolls back cross-track propagation atomically
        win._undo()
        assert win.project["subtitle_tracks"][1]["lines"][0]["tokens"][0]["start_ms"] == 1000

        # Redo restores propagation
        win._redo()
        assert win.project["subtitle_tracks"][1]["lines"][0]["tokens"][0]["start_ms"] == 1050

        # 6. Verify TimelineWidget renders all 5 subtitle tracks & clicks switch track
        tl = win.timeline_widget
        assert len(tl.subtitle_tracks) == 5
        assert tl._is_multi_subtitle_mode() is True
        pm = tl.grab()
        assert not pm.isNull() and pm.width() > 200

        # Subtitle Solo replaces visibility and does not switch the editing track.
        tl.subtitle_vscroll.setValue(40)
        assert tl._subtitle_track_vis_rect("S2") is None
        solo_rect = tl._subtitle_track_solo_rect("S2")
        assert solo_rect is not None
        edit_track = win.project["active_subtitle_track_id"]
        pt = QPointF(solo_rect.center())
        tl.mousePressEvent(QMouseEvent(QMouseEvent.Type.MouseButtonPress, pt, pt, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        tl.mouseReleaseEvent(QMouseEvent(QMouseEvent.Type.MouseButtonRelease, pt, pt, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        app.processEvents()
        assert win.project["activeSoloSubtitleTrackId"] == "S2"
        assert win.project["active_subtitle_track_id"] == edit_track

        # 7. Legacy overlay flag must still render the exclusive Solo preview cleanly
        win.preview_widget.set_preview_all_visible_tracks(True)
        win.preview_widget.set_playhead_ms(1600)
        pm_prev = win.preview_widget.grab()
        assert not pm_prev.isNull()

        # 8. Verify dialogs instantiate cleanly
        dlg_create = CreateSubtitleTrackDialog(default_name="New", has_active_lines=True, ui_lang="zh")
        assert dlg_create.result_payload()["mode"] == "paste"
        dlg_create.close()

        dlg_sync = PropagateCalibrationDialog(win.project, "S1", 0, ui_lang="zh")
        assert len(dlg_sync.selected_targets()) >= 4
        dlg_sync.close()

        # 9. Verify batch export of all 5 tracks to ASS
        out_dir = tmp_path / "batch_ass"
        exported = win.export_all_subtitle_tracks(out_dir, fmt="ass")
        assert len(exported) == 5
        for fp in exported:
            assert Path(fp).is_file() and "[Events]" in Path(fp).read_text(encoding="utf-8")

        # 10. Verify AI replacement preserves inactive tracks S2..S5
        ai_new = json.loads(karaoke_pybridge.default_project_json())
        ai_new["lines"] = win.project["lines"]
        win._preserve_subtitle_tracks_on_ai_replace(win.project, ai_new)
        assert len(ai_new["subtitle_tracks"]) == 5

        # 11. Verify .kproj save/reopen & .kpack export/import preserve all 5 tracks
        kproj_p = tmp_path / "multi_sub.kproj"
        db = karaoke_pybridge.PyProjectDatabase(str(kproj_p))
        win._sync_project_metadata_for_save()
        db.save_project(json.dumps(win.project), "save_5_subs", True)
        del db

        win2 = mw_mod.KaraokeStudioWindow()
        try:
            win2._prompt_save_on_close = False
            win2.open_project_file(str(kproj_p), background=False)
            assert len(win2.project["subtitle_tracks"]) == 5
            assert win2.project["subtitle_tracks"][2]["kind"] == "ruby_only"
        finally:
            win2.close()

        kpack_p = tmp_path / "multi_sub.kpack"
        export_kpack(win.project, kpack_p, db_path=kproj_p)
        relinked = import_kpack(kpack_p, tmp_path / "unpacked_sub")
        assert len(relinked["subtitle_tracks"]) == 5
    finally:
        win.close()
