from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import karaoke_pybridge
from app.controllers.tap_to_sync import TapToSyncController


def _make_sample_project(dur_ms: int = 8000) -> dict:
    proj = json.loads(karaoke_pybridge.default_project_json())
    proj["title"] = "Phase 2 Test Song"
    proj["duration_ms"] = dur_ms
    proj["lines"] = [
        {
            "line_id": "L001",
            "role": "male",
            "layout_slot": "upper_left",
            "start_ms": 1000,
            "end_ms": 2600,
            "pre_roll_ms": 1000,
            "post_roll_ms": 400,
            "countdown_dots": True,
            "translation_text": None,
            "tokens": [
                {
                    "token_id": "T001",
                    "text": "海",
                    "ruby": "hai3",
                    "lang": "zh",
                    "start_ms": 1000,
                    "end_ms": 1800,
                    "confidence": 0.94,
                    "status": "verified",
                    "review_reason": None,
                    "sub_curves": [
                        {"offset_ms": 0, "duration_ms": 400, "weight": 0.5},
                        {"offset_ms": 400, "duration_ms": 400, "weight": 0.5},
                    ],
                },
                {
                    "token_id": "T002",
                    "text": "阔",
                    "ruby": "kuo4",
                    "lang": "zh",
                    "start_ms": 1800,
                    "end_ms": 2600,
                    "confidence": 0.42,
                    "status": "low_confidence",
                    "review_reason": "low_energy",
                    "sub_curves": [],
                },
            ],
        },
        {
            "line_id": "L002",
            "role": "female",
            "layout_slot": "lower_right",
            "start_ms": 3400,
            "end_ms": 5000,
            "pre_roll_ms": 1000,
            "post_roll_ms": 400,
            "countdown_dots": True,
            "translation_text": None,
            "tokens": [
                {
                    "token_id": "T003",
                    "text": "天",
                    "ruby": "tian1",
                    "lang": "zh",
                    "start_ms": 3400,
                    "end_ms": 4200,
                    "confidence": 0.72,
                    "status": "needs_review",
                    "review_reason": "sustained_vowel",
                    "sub_curves": [],
                },
                {
                    "token_id": "T004",
                    "text": "空",
                    "ruby": "kong1",
                    "lang": "zh",
                    "start_ms": 4200,
                    "end_ms": 5000,
                    "confidence": 0.91,
                    "status": "verified",
                    "review_reason": None,
                    "sub_curves": [],
                },
            ],
        },
    ]
    return proj


def _synth_120bpm_and_440hz(sr: int = 16000) -> tuple[np.ndarray, np.ndarray]:
    # 120 BPM synthetic pulse train (6.0 seconds, beat every 0.5s)
    dur_beat_s = 6.0
    n_beat = int(sr * dur_beat_s)
    beat_sig = np.zeros(n_beat, dtype=np.float32)
    pulse_len = int(0.03 * sr)
    pulse_env = np.hanning(pulse_len).astype(np.float32)
    t_pulse = np.arange(pulse_len, dtype=np.float32) / sr
    pulse = pulse_env * np.sin(2.0 * np.pi * 150.0 * t_pulse)
    for k in range(12):
        pos = int(k * 0.5 * sr)
        if pos + pulse_len < n_beat:
            beat_sig[pos : pos + pulse_len] = pulse

    # Clean 440 Hz tone (1.0 second) for pitch-preservation WSOLA test
    t_tone = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone_440 = (0.45 * np.sin(2.0 * np.pi * 440.0 * t_tone)).astype(np.float32)
    return beat_sig, tone_440


def _dominant_freq_hz(samples: np.ndarray, sr: int) -> float:
    windowed = samples * np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(windowed), 1.0 / sr)
    return float(freqs[int(np.argmax(spectrum))])


def test_phase2_rust_db_mutations_and_undo_redo(tmp_path: Path) -> None:
    db = karaoke_pybridge.PyProjectDatabase(str(tmp_path / "phase2.kproj"))
    proj = _make_sample_project()
    db.save_project(json.dumps(proj), "init", False)

    # 1. Whole-line shift (+250ms) + Undo
    shifted = json.loads(db.shift_line_timing("L001", 250))
    assert shifted["lines"][0]["start_ms"] == 1250
    assert shifted["lines"][0]["end_ms"] == 2850
    assert shifted["lines"][0]["tokens"][0]["start_ms"] == 1250
    assert shifted["lines"][0]["tokens"][1]["end_ms"] == 2850

    undone = json.loads(db.undo())
    assert undone["lines"][0]["start_ms"] == 1000
    assert undone["lines"][0]["tokens"][0]["start_ms"] == 1000

    # 2. Proportional line scale (1000..2600 -> 900..4100, 2x duration) + Undo
    scaled = json.loads(db.scale_line_timing("L001", 900, 4100))
    l1 = scaled["lines"][0]
    assert l1["start_ms"] == 900 and l1["end_ms"] == 4100
    assert l1["tokens"][0]["start_ms"] == 900
    assert l1["tokens"][0]["end_ms"] == l1["tokens"][1]["start_ms"]
    assert l1["tokens"][1]["end_ms"] == 4100
    assert abs((l1["tokens"][0]["end_ms"] - 900) - 1600) <= 2

    db.undo()

    # 3. Melisma sub-curves update & normalization
    sub_curves = [
        {"offset_ms": 0, "duration_ms": 200, "weight": 1.0},
        {"offset_ms": 200, "duration_ms": 600, "weight": 3.0},
    ]
    sub_updated = json.loads(db.update_token_sub_curves("L001", "T001", json.dumps(sub_curves)))
    tok_sub = sub_updated["lines"][0]["tokens"][0]["sub_curves"]
    assert len(tok_sub) == 2
    assert tok_sub[0]["duration_ms"] == 200 and tok_sub[1]["duration_ms"] == 600

    # 4. Mark token verified (boosts low_confidence token to green verified)
    verified = json.loads(db.mark_token_verified("L001", "T002"))
    t2 = verified["lines"][0]["tokens"][1]
    assert t2["status"] == "verified"
    assert t2["review_reason"] is None
    assert t2["confidence"] >= 0.90

    # 5. Atomic batch line tap timing commit & single-step Undo/Redo
    taps = [["T003", 3500, 4050], ["T004", 4050, 4950]]
    tapped = json.loads(db.apply_line_tap_timings("L002", json.dumps(taps)))
    l2 = tapped["lines"][1]
    assert l2["start_ms"] == 3500 and l2["end_ms"] == 4950
    assert all(t["status"] == "verified" for t in l2["tokens"])

    rolled_back = json.loads(db.undo())
    assert rolled_back["lines"][1]["start_ms"] == 3400
    redone = json.loads(db.redo())
    assert redone["lines"][1]["start_ms"] == 3500


def test_phase2_beat_detector_and_wsola_time_stretch() -> None:
    sr = 16000
    beat_sig, tone_440 = _synth_120bpm_and_440hz(sr)

    bpm, beats_ms = karaoke_pybridge.detect_beats_and_bpm(beat_sig.tolist(), sr)
    assert 112.0 <= bpm <= 128.0
    assert len(beats_ms) >= 6
    intervals = np.diff(np.asarray(beats_ms, dtype=np.float32))
    assert 430.0 <= float(np.median(intervals)) <= 570.0

    # 0.5x half speed: ~2x duration & preserves 440 Hz pitch
    stretched_half = np.asarray(
        karaoke_pybridge.time_stretch_wsola(tone_440.tolist(), sr, 0.5),
        dtype=np.float32,
    )
    ratio_half = len(stretched_half) / len(tone_440)
    assert 1.85 <= ratio_half <= 2.15
    assert abs(_dominant_freq_hz(stretched_half, sr) - 440.0) <= 8.0

    # 0.75x slow speed: ~1.33x duration & preserves 440 Hz pitch
    stretched_075 = np.asarray(
        karaoke_pybridge.time_stretch_wsola(tone_440.tolist(), sr, 0.75),
        dtype=np.float32,
    )
    ratio_075 = len(stretched_075) / len(tone_440)
    assert 1.25 <= ratio_075 <= 1.42
    assert abs(_dominant_freq_hz(stretched_075, sr) - 440.0) <= 8.0


def test_phase2_tap_to_sync_modes_lead_in_and_atomic_commit(tmp_path: Path) -> None:
    db = karaoke_pybridge.PyProjectDatabase(str(tmp_path / "tap_commit.kproj"))
    proj = _make_sample_project()
    db.save_project(json.dumps(proj), "init", False)
    lines = proj["lines"]

    # Mode A: hold_release with single_line_only + lead-in seek
    tap = TapToSyncController()
    for valid_rate in (0.5, 0.85, 1.25, 1.5):
        tap.set_speed_rate(valid_rate)
        assert tap.state.speed_rate == valid_rate
    for invalid_rate in (0.4, 1.6):
        with pytest.raises(ValueError):
            tap.set_speed_rate(invalid_rate)
    tap.set_speed_rate(0.5)
    tap.set_tap_mode("hold_release")
    lead_ms = tap.start_line_session(1, lines, lead_in_ms=1500, single_line_only=True)
    assert lead_ms == 3400 - 1500

    assert tap.tap_down(3420, lines) == (1, 0)
    live = tap.live_preview_token_end(3850)
    assert live == (1, 0, 3850)
    tap.tap_up(3900, lines)
    assert tap.state.active  # still 1 more token in L002

    tap.tap_down(4020, lines)
    tap.tap_up(4880, lines)
    assert not tap.state.active  # single_line_only finished automatically
    # Previous token's end magnetically snaps cleanly on close hold transition
    assert lines[1]["tokens"][0]["end_ms"] == 4020

    committed = tap.commit_session_to_db(db)
    assert committed is not None
    assert committed["lines"][1]["tokens"][0]["start_ms"] == 3420
    assert committed["lines"][1]["tokens"][1]["end_ms"] == 4880
    # Single undo reverts the entire line tap session
    reverted = json.loads(db.undo())
    assert reverted["lines"][1]["tokens"][0]["start_ms"] == 3400

    # Mode B: rhythmic_beat rapid tapping
    proj_b = _make_sample_project()
    lines_b = proj_b["lines"]
    tap.set_tap_mode("rhythmic_beat")
    tap.start_line_session(0, lines_b, lead_in_ms=1000, single_line_only=True)
    tap.tap_beat_step(1050, lines_b)
    tap.tap_beat_step(1650, lines_b)
    # Final end release closes last token
    tap.finish_rhythmic_line(2450, lines_b)
    assert not tap.state.active
    assert lines_b[0]["tokens"][0]["start_ms"] == 1050
    assert lines_b[0]["tokens"][0]["end_ms"] == 1650
    assert lines_b[0]["tokens"][1]["start_ms"] == 1650
    assert lines_b[0]["tokens"][1]["end_ms"] == 2450


def test_tap_to_sync_auto_link_line_controller() -> None:
    lines = [
        {
            "line_id": "L001",
            "start_ms": 0,
            "end_ms": 300,
            "tokens": [
                {"token_id": "T1", "text": "你", "start_ms": 0, "end_ms": 100, "confidence": 0.5, "status": "needs_review", "review_reason": None, "sub_curves": []},
                {"token_id": "T2", "text": "好", "start_ms": 100, "end_ms": 200, "confidence": 0.5, "status": "needs_review", "review_reason": None, "sub_curves": []},
                {"token_id": "T3", "text": "吗", "start_ms": 200, "end_ms": 300, "confidence": 0.5, "status": "needs_review", "review_reason": None, "sub_curves": []},
            ],
        },
        {
            "line_id": "L002",
            "start_ms": 2000,
            "end_ms": 2200,
            "tokens": [
                {"token_id": "T4", "text": "啊", "start_ms": 2000, "end_ms": 2200, "confidence": 0.5, "status": "needs_review", "review_reason": None, "sub_curves": []},
            ],
        },
        {
            "line_id": "L003",
            "start_ms": 3000,
            "end_ms": 3300,
            "tokens": [
                {"token_id": "T5", "text": "再", "start_ms": 3000, "end_ms": 3100, "confidence": 0.5, "status": "needs_review", "review_reason": None, "sub_curves": []},
                {"token_id": "T6", "text": "见", "start_ms": 3100, "end_ms": 3200, "confidence": 0.5, "status": "needs_review", "review_reason": None, "sub_curves": []},
            ],
        },
    ]

    tap = TapToSyncController()
    assert tap.state.auto_link_line is True
    tap.start_session(0, 0)

    # Line 1 token 0 ("你"): press & quick release -> release is ignored, token stays open!
    r1 = tap.tap_auto_link_press(500, lines)
    assert r1 is not None and r1["action"] == "start_token" and r1["is_last_in_line"] is False
    assert tap.tap_auto_link_release(560, lines) is None
    assert tap.state.holding_start_ms == 500
    assert tap.state.token_index == 0

    # Line 1 token 1 ("好"): press commits "你" (500..900) and opens "好" at 900; release ignored
    r2 = tap.tap_auto_link_press(900, lines)
    assert r2 is not None and r2["action"] == "link_next" and r2["is_last_in_line"] is False
    assert lines[0]["tokens"][0]["start_ms"] == 500
    assert lines[0]["tokens"][0]["end_ms"] == 900
    assert lines[0]["tokens"][0]["status"] == "verified"
    assert tap.tap_auto_link_release(950, lines) is None
    assert tap.state.holding_start_ms == 900
    assert tap.state.token_index == 1

    # Line 1 token 2 ("吗" - LAST token in line): press commits "好" (900..1350) and opens "吗"
    r3 = tap.tap_auto_link_press(1350, lines)
    assert r3 is not None and r3["action"] == "link_next" and r3["is_last_in_line"] is True
    assert lines[0]["tokens"][1]["start_ms"] == 900
    assert lines[0]["tokens"][1]["end_ms"] == 1350

    # Release on last token ("吗") commits 1350..1900 and advances to Line 2 idle
    rel_last = tap.tap_auto_link_release(1900, lines)
    assert rel_last is not None and rel_last["action"] == "finish_line"
    assert lines[0]["tokens"][2]["start_ms"] == 1350
    assert lines[0]["tokens"][2]["end_ms"] == 1900
    assert tap.state.holding_start_ms is None
    assert (tap.state.line_index, tap.state.token_index) == (1, 0)

    # Single-token line 2 ("啊"): press opens it as last token; release commits 2600..3100, keeping gap 1900..2600
    r4 = tap.tap_auto_link_press(2600, lines)
    assert r4 is not None and r4["is_last_in_line"] is True
    rel_single = tap.tap_auto_link_release(3100, lines)
    assert rel_single is not None and rel_single["action"] == "finish_line"
    assert lines[1]["tokens"][0]["start_ms"] == 2600
    assert lines[1]["tokens"][0]["end_ms"] == 3100
    assert (tap.state.line_index, tap.state.token_index) == (2, 0)

    # Line 3: Enter rest creates mid-line gap & Backspace cancels an open interior token cleanly
    tap.tap_auto_link_press(4000, lines)
    assert tap.tap_auto_link_release(4050, lines) is None
    rest = tap.tap_rest_or_end(4300, lines)
    assert rest is not None and rest["action"] == "rest_end"
    assert lines[2]["tokens"][0]["end_ms"] == 4300
    assert tap.state.holding_start_ms is None and tap.state.token_index == 1

    # Re-open token 1, then step back -> cancels hold and keeps cursor on token 1
    tap.tap_auto_link_press(4600, lines)
    rewind = tap.step_back_token(lines, lead_in_ms=1000)
    assert rewind is not None
    assert tap.state.holding_start_ms is None
    assert (tap.state.line_index, tap.state.token_index) == (2, 1)
    assert lines[2]["tokens"][1]["status"] == "needs_review"

    tap.tap_auto_link_press(4650, lines)
    tap.tap_auto_link_release(5200, lines)
    assert lines[2]["tokens"][1]["start_ms"] == 4650
    assert lines[2]["tokens"][1]["end_ms"] == 5200
    assert not tap.state.active


def test_phase2_timeline_widget_editing_navigation_snap_and_mouse_drag() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    from app.ui.timeline_widget import LyricsTimelineWidget

    _app = QApplication.instance() or QApplication([])
    tl = LyricsTimelineWidget()
    tl.resize(900, 320)
    proj = _make_sample_project()
    tl.set_project(proj)

    # 1. Dual waveform sources remain independent
    beat_sig, tone_440 = _synth_120bpm_and_440hz(16000)
    tl.set_mix_samples(beat_sig.tolist(), 16000, 6000)
    tl.set_vocal_samples(tone_440.tolist(), 16000, 1000)
    assert len(tl.mix_waveform_buckets) > 0
    assert len(tl.vocal_waveform_buckets) > 0
    assert tl.mix_waveform_buckets != tl.vocal_waveform_buckets
    for src in ("vocal", "mix", "overlay_both"):
        tl.set_waveform_source(src)
        assert tl.waveform_source == src

    # 2. BPM beat grid & magnetic snapping (±35ms)
    tl.set_beat_grid(120.0, [500, 1000, 1500, 2000], show_grid=True, snap_to_grid=True)
    assert tl.snap_ms(980) == 1000
    assert tl.snap_ms(900) == 900
    assert tl.snap_ms(980, bypass_snap=True) == 980

    # 3. Cross-line adjacent selection
    sel1 = tl.select_adjacent_token(1)
    assert sel1 == ("L001", "T001")
    sel2 = tl.select_adjacent_token(1)
    assert sel2 == ("L001", "T002")
    sel3 = tl.select_adjacent_token(1)
    assert sel3 == ("L002", "T003")
    assert tl.select_adjacent_token(-1) == ("L001", "T002")

    # 4. Nudge, Split, Merge, Verify, Line Shift signals
    captured = {"timing": [], "legato": [], "shift": [], "scale": [], "sub": [], "split": [], "merge": [], "verify": []}
    tl.token_timing_edited.connect(lambda *args: captured["timing"].append(args))
    tl.legato_boundary_dragged.connect(lambda *args: captured["legato"].append(args))
    tl.line_shifted.connect(lambda *args: captured["shift"].append(args))
    tl.line_scaled.connect(lambda *args: captured["scale"].append(args))
    tl.token_sub_curves_edited.connect(lambda *args: captured["sub"].append(args))
    tl.token_split_requested.connect(lambda *args: captured["split"].append(args))
    tl.tokens_merge_requested.connect(lambda *args: captured["merge"].append(args))
    tl.token_verified_requested.connect(lambda *args: captured["verify"].append(args))

    tl.nudge_selected_token(-40, edge="both")
    assert captured["timing"][-1] == ("L001", "T002", 1760, 2560)
    tl.nudge_selected_token(40, edge="start", legato=True)
    assert captured["legato"][-1] == ("L001", "T001", "T002", 1840)

    tl.select_adjacent_token(-1)  # T001 (1000..1800)
    assert tl.split_selected_token(1400) == 1400
    assert captured["split"][-1] == ("L001", "T001", 1400)
    assert tl.merge_selected_token_with_next() == ("T001", "T002")
    assert captured["merge"][-1] == ("L001", "T001", "T002")
    assert tl.verify_selected_token() == "T001"
    assert captured["verify"][-1] == ("L001", "T001")
    assert tl.nudge_selected_line(-50) == "L001"
    assert captured["shift"][-1] == ("L001", -50)

    # 5. Forward / Reverse review token jumping + audition loop
    tl.set_playhead_ms(0)
    tok_fwd = tl.jump_to_next_review_token(reverse=False)
    assert tok_fwd is not None and tok_fwd["token_id"] == "T002"
    assert tl.loop_start_ms is not None and tl.loop_end_ms is not None
    tl.set_playhead_ms(6000)
    tok_rev = tl.jump_to_next_review_token(reverse=True)
    assert tok_rev is not None and tok_rev["token_id"] == "T003"

    # 6. Simulated mouse drag on line header bar & melisma sub-curve anchor
    def _mouse_evt(ev_type, pt: QPointF, btn, btns, mods):
        return QMouseEvent(ev_type, pt, pt, btn, btns, mods)

    tl.scroll_ms = 0
    tl.px_per_sec = 100.0
    _, _, _, track_top, _ = tl._geometry_bands()
    # Line L001 spans x=100..260; center at x=180 in header band
    header_y = track_top + tl.LINE_BAR_H * 0.5
    line_x = tl.ms_to_x(1800)
    press_evt = _mouse_evt(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(line_x, header_y),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move_evt = _mouse_evt(
        QMouseEvent.Type.MouseMove,
        QPointF(line_x + 30.0, header_y),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,  # bypass snap for exact pixel delta
    )
    release_evt = _mouse_evt(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(line_x + 30.0, header_y),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    tl.mousePressEvent(press_evt)
    tl.mouseMoveEvent(move_evt)
    tl.mouseReleaseEvent(release_evt)
    assert any(lid == "L001" and delta > 0 for lid, delta in captured["shift"])

    # New NLE lanes start collapsed; internal anchors are editable only in the
    # expanded word band. Derive coordinates from the painted band, not the old row height.
    tl.set_subtitle_track_expanded(tl.active_subtitle_track_id, True)
    word_band = tl._nle_word_band(tl._active_subtitle_lane_rect(), True)
    anchor_y = word_band.bottom() - 4
    anchor_x = tl.ms_to_x(1400)
    tl.mousePressEvent(
        _mouse_evt(
            QMouseEvent.Type.MouseButtonPress,
            QPointF(anchor_x, anchor_y),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    tl.mouseMoveEvent(
        _mouse_evt(
            QMouseEvent.Type.MouseMove,
            QPointF(anchor_x + 10.0, anchor_y),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    tl.mouseReleaseEvent(
        _mouse_evt(
            QMouseEvent.Type.MouseButtonRelease,
            QPointF(anchor_x + 10.0, anchor_y),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert len(captured["sub"]) >= 1
    edited_subs = json.loads(captured["sub"][-1][2])
    assert edited_subs[0]["duration_ms"] > 400

    # 7. Render frame cleanly with live tap preview active
    tl.set_live_tap_preview((0, 0, 1600))
    pixmap = tl.grab()
    assert pixmap.width() == 900 and pixmap.height() == 320


def test_phase2_main_window_integration_wsola_loop_and_precision_ops(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import KaraokeStudioWindow

    _app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    try:
        db_file = tmp_path / "win_p2.kproj"
        win.db = karaoke_pybridge.PyProjectDatabase(str(db_file))
        win.project = _make_sample_project()
        win.db.save_project(json.dumps(win.project), "init", False)
        win._refresh_views()

        # 1. Load synthesized 120 BPM audio -> auto-populates BPM & beat grid
        wav_path = tmp_path / "pulse_120bpm.wav"
        beat_sig, _ = _synth_120bpm_and_440hz(16000)
        sf.write(str(wav_path), beat_sig, 16000, subtype="PCM_16")
        win._load_audio_into_timeline_and_player(str(wav_path), source="mix", set_as_player_source=True)
        assert 110.0 <= float(win.project["bpm"]) <= 130.0
        assert len(win.timeline_widget.beat_times_ms) >= 6

        # 2. Switch speed combo to 0.5x -> prepares cached WSOLA stretched WAV (~2x frames)
        idx_05 = win.speed_combo.findData(0.5)
        assert idx_05 >= 0
        win.speed_combo.setCurrentIndex(idx_05)
        stretched_path = win._prepare_stretched_audio(0.5)
        assert stretched_path is not None and Path(stretched_path).exists()
        stretched_data, sr_out = sf.read(stretched_path, dtype="float32")
        assert sr_out == 16000
        assert 1.85 <= len(stretched_data) / len(beat_sig) <= 2.15
        assert win.tap_controller.state.speed_rate == 0.5
        assert win.speed_slider.value() == 50
        assert win.btn_speed_value.text() == "0.50x"

        # 2b. Continuous 0.5x-1.5x sliders (transport & menu) synchronize rate, readout, and WSOLA stretch
        win.speed_slider.setValue(135)
        assert win._playback_rate == 1.35
        assert win.btn_speed_value.text() == "1.35x"
        assert win.menu_speed_slider.value() == 135
        assert win.tap_controller.state.speed_rate == 1.35
        stretched_fast = win._prepare_stretched_audio(1.35)
        assert stretched_fast is not None and Path(stretched_fast).exists()
        fast_data, sr_fast = sf.read(stretched_fast, dtype="float32")
        assert sr_fast == 16000
        assert 0.68 <= len(fast_data) / len(beat_sig) <= 0.82

        win.menu_speed_slider.setValue(85)
        assert win._playback_rate == 0.85
        assert win.speed_slider.value() == 85
        assert win.btn_speed_value.text() == "0.85x"
        assert win.tap_controller.state.speed_rate == 0.85

        win.btn_speed_value.click()
        assert win._playback_rate == 1.0
        assert win.speed_slider.value() == 100
        assert win.btn_speed_value.text() == "1.00x"

        # 3. Audition loop wraparound
        win.timeline_widget.auto_loop_review = True
        win.timeline_widget.set_audition_loop(1000, 1500)
        win._playhead_ms = 1495
        win._on_sim_tick()
        assert win._playhead_ms == 1000

        # 4. Precision UI actions -> DB round-trip
        win.timeline_widget.select_adjacent_token(1)  # T001
        win.timeline_widget.select_adjacent_token(1)  # T002 (low_confidence)
        assert win.timeline_widget.selected_token_id == "T002"
        win.timeline_widget.verify_selected_token()
        assert win.project["lines"][0]["tokens"][1]["status"] == "verified"

        # 1-char melisma split on T002 ("阔", 1800..2600) -> 2 sub-curve segments
        win.timeline_widget.split_selected_token(2100)
        t2_subs = win.project["lines"][0]["tokens"][1]["sub_curves"]
        assert len(t2_subs) == 2
        assert t2_subs[0]["duration_ms"] == 300
        assert t2_subs[1]["duration_ms"] == 500

        # Merge T001 + T002 -> 1 token "海阔", then multi-char split back into "海" & "阔"
        win.timeline_widget.select_adjacent_token(-1)  # T001
        win.timeline_widget.merge_selected_token_with_next()
        assert len(win.project["lines"][0]["tokens"]) == 1
        assert win.project["lines"][0]["tokens"][0]["text"] == "海阔"

        win.timeline_widget.selected_token_id = win.project["lines"][0]["tokens"][0]["token_id"]
        win.timeline_widget.split_selected_token(1800)
        assert len(win.project["lines"][0]["tokens"]) == 2
        assert [t["text"] for t in win.project["lines"][0]["tokens"]] == ["海", "阔"]

        # 5. Start line tap with lead-in & commit (disable 3s prep countdown to test immediate arming)
        win.act_tap_countdown.setChecked(False)
        win._start_line_tap_with_lead_in()
        assert win.tap_controller.state.active
        assert win.tap_controller.state.single_line_only
        assert win._playhead_ms <= win.project["lines"][0]["start_ms"]
        if win._is_playing:
            win._toggle_play()
        win.btn_tap_mode.setChecked(False)
    finally:
        if win._is_playing:
            win._toggle_play()
        win.close()



def test_nle_premiere_capcut_shortcuts_and_typing_safety(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import KaraokeStudioWindow

    qapp = QApplication.instance() or QApplication([])

    proj = _make_sample_project()
    proj["lines"][0]["tokens"] = [
        {
            "token_id": "T_MULTI",
            "text": "海阔",
            "ruby": "hai3 kuo4",
            "lang": "zh",
            "start_ms": 1000,
            "end_ms": 2200,
            "confidence": 0.9,
            "status": "verified",
            "review_reason": None,
            "sub_curves": [],
        }
    ]
    proj["lines"][0]["end_ms"] = 2200

    db_path = tmp_path / "nle_shortcuts.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(db_path))
    db.save_project(json.dumps(proj), "seed", True)

    win = KaraokeStudioWindow()
    win.db = db
    win.project = json.loads(db.load_project())
    win.project_db_path = str(db_path)
    win._refresh_views()
    win.show()
    qapp.processEvents()

    try:
        win.timeline_widget.setFocus()
        qapp.processEvents()

        # Frame step (Left / Right / Shift+Left / Shift+Right / Home / End)
        win._seek_ms(1000)
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_Right)
        assert win._playhead_ms == 1040
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_Left)
        assert win._playhead_ms == 1000
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        assert win._playhead_ms == 1200
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
        assert win._playhead_ms == 1000
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_End)
        assert win._playhead_ms >= 5000
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_Home)
        assert win._playhead_ms == 0

        # Adjacent line navigation (Down / Up)
        win.timeline_widget.selected_line_id = "L001"
        win.timeline_widget.selected_token_id = "T_MULTI"
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_Down)
        assert win.timeline_widget.selected_line_id == "L002"
        assert win._playhead_ms == 3400
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_Up)
        assert win.timeline_widget.selected_line_id == "L001"
        assert win._playhead_ms == 1000

        # Loop In / Out / Clear (I / O / Alt+X)
        win._seek_ms(1200)
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_I)
        win._seek_ms(2000)
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_O)
        assert win.timeline_widget.loop_start_ms == 1200
        assert win.timeline_widget.loop_end_ms == 2000
        assert win.timeline_widget.auto_loop_review is True
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_X, Qt.KeyboardModifier.AltModifier)
        assert win.timeline_widget.loop_start_ms is None
        assert win.timeline_widget.loop_end_ms is None

        # Zoom In / Out / Fit (= / - / \)
        z0 = win.timeline_widget.px_per_sec
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_Equal)
        assert win.timeline_widget.px_per_sec > z0
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_Minus)
        assert win.timeline_widget.px_per_sec < z0 * 1.15
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_Backslash)
        qapp.processEvents()

        # Razor Split at Playhead (Ctrl+B / Ctrl+K)
        win._seek_ms(1600)
        assert len(win.project["lines"][0]["tokens"]) == 1
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_B, Qt.KeyboardModifier.ControlModifier)
        assert len(win.project["lines"][0]["tokens"]) == 2
        assert win.project["lines"][0]["tokens"][0]["end_ms"] == 1600
        assert win.project["lines"][0]["tokens"][1]["start_ms"] == 1600

        # Premiere Ctrl+K split on L002 single-char token creates melisma sub_curves
        win.timeline_widget.selected_line_id = "L002"
        win.timeline_widget.selected_token_id = "T003"
        win._seek_ms(3800)
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
        assert len(win.project["lines"][1]["tokens"][0]["sub_curves"]) == 2

        # Typing safety: QLineEdit and QPlainTextEdit must NOT trigger playback, tap, or split shortcuts
        win.ed_title.clear()
        win.ed_title.setFocus()
        qapp.processEvents()
        for ch, key in [
            (" ", Qt.Key.Key_Space),
            ("j", Qt.Key.Key_J),
            ("k", Qt.Key.Key_K),
            ("s", Qt.Key.Key_S),
            ("m", Qt.Key.Key_M),
            ("v", Qt.Key.Key_V),
            ("t", Qt.Key.Key_T),
        ]:
            QTest.keyClick(win.ed_title, key)
        assert win.ed_title.text() == " jksmvt"
        assert not win._is_playing
        assert not win.tap_controller.state.active

        win.txt_lyrics.clear()
        win.txt_lyrics.setFocus()
        qapp.processEvents()
        QTest.keyClick(win.txt_lyrics, Qt.Key.Key_S)
        QTest.keyClick(win.txt_lyrics, Qt.Key.Key_J)
        assert win.txt_lyrics.toPlainText() == "sj"
        assert not win.tap_controller.state.active
    finally:
        win._pause_playback()
        win.close()


def test_timeline_drag_batched_in_memory_and_atomic_undo(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import KaraokeStudioWindow

    qapp = QApplication.instance() or QApplication([])

    proj = _make_sample_project()
    db_path = tmp_path / "drag_batch.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(db_path))
    db.save_project(json.dumps(proj), "seed", True)

    save_calls = []

    class _SpyDb:
        def __init__(self, inner) -> None:
            self._inner = inner

        def save_project(self, proj_json, action_name, push_undo):
            save_calls.append(action_name)
            return self._inner.save_project(proj_json, action_name, push_undo)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    win = KaraokeStudioWindow()
    win.db = _SpyDb(db)  # type: ignore
    win.project = json.loads(db.load_project())
    win.project_db_path = str(db_path)
    win._refresh_views()
    win.show()
    qapp.processEvents()

    try:
        # Simulate 10px continuous legato drag: must mutate in-memory ONLY, zero SQLite writes during drag
        win.timeline_widget._drag_mode = "legato"
        for b_ms in range(1820, 2020, 20):
            win._on_legato_drag("L001", "T001", "T002", b_ms)

        assert len(save_calls) == 0
        assert win.project["lines"][0]["tokens"][0]["end_ms"] == 2000
        assert win.project["lines"][0]["tokens"][1]["start_ms"] == 2000

        # Release mouse -> exactly 1 atomic undoable DB commit
        win.timeline_widget._drag_mode = None
        win._on_timeline_drag_finished("legato")
        assert len(save_calls) == 1

        # A single Undo must restore pre-drag boundary (1800ms), not intermediate 1980ms
        win._undo()
        assert win.project["lines"][0]["tokens"][0]["end_ms"] == 1800
        assert win.project["lines"][0]["tokens"][1]["start_ms"] == 1800
    finally:
        win._pause_playback()
        win.close()


def test_ktv_keyboard_hold_release_and_auto_tokenize_tap_sync(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import KaraokeStudioWindow

    qapp = QApplication.instance() or QApplication([])

    proj = json.loads(karaoke_pybridge.default_project_json())
    proj["duration_ms"] = 10000
    proj["lines"] = []

    db_path = tmp_path / "ktv_tap.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(db_path))
    db.save_project(json.dumps(proj), "seed", True)

    win = KaraokeStudioWindow()
    win.db = db
    win.project = json.loads(db.load_project())
    win.project_db_path = str(db_path)
    win.txt_lyrics.setPlainText("你好\n世界")
    win._refresh_views()
    win.show()
    qapp.processEvents()

    try:
        win.timeline_widget.setFocus()
        qapp.processEvents()

        # Pure hold-release test disables the default-on auto-link mode first
        assert win.act_auto_link_line.isChecked() is True
        win.act_auto_link_line.setChecked(False)
        assert win.tap_controller.state.auto_link_line is False

        # Pressing J directly from plain lyrics auto-tokenizes, arms tap mode, and starts playback
        win._seek_ms(500)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_J)
        assert win.tap_controller.state.active is True
        assert win.btn_tap_mode.isChecked() is True
        assert win._is_playing is True
        assert len(win.project["lines"]) == 2

        # Live preview & active token end_ms sweep forward while J is held
        win._update_playhead_and_loop(920)
        assert win.timeline_widget.live_tap_preview is not None
        assert win.project["lines"][0]["tokens"][0]["start_ms"] == 500
        assert win.project["lines"][0]["tokens"][0]["end_ms"] >= 920

        # Releasing J finalizes token 1 and advances target to token 2 ("好")
        QTest.keyRelease(win.timeline_widget, Qt.Key.Key_J)
        assert win.timeline_widget.live_tap_preview is None
        t1 = win.project["lines"][0]["tokens"][0]
        assert t1["start_ms"] == 500
        assert t1["end_ms"] == 920
        _, _, next_text, _, _ = win.tap_controller.current_target_ids(win.project["lines"])
        assert next_text == "好"

        # Hold/release J on token 2 ("好") with >100ms breathing gap so legato auto-bridge leaves 920ms intact
        win._seek_ms(1100)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_J)
        win._update_playhead_and_loop(1450)
        QTest.keyRelease(win.timeline_widget, Qt.Key.Key_J)
        t2 = win.project["lines"][0]["tokens"][1]
        assert t2["start_ms"] == 1100
        assert t2["end_ms"] == 1450

        # Toggling T stops tap mode and persists recorded timings (including intra-line legato bridge) atomically to DB
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_T)
        assert not win.tap_controller.state.active
        persisted = json.loads(db.load_project())
        assert persisted["lines"][0]["tokens"][0]["start_ms"] == 500
        assert persisted["lines"][0]["tokens"][0]["end_ms"] == 1100
        assert persisted["lines"][0]["tokens"][1]["start_ms"] == 1100
        assert persisted["lines"][0]["tokens"][1]["end_ms"] == 1450
    finally:
        win._pause_playback()
        win.close()


def test_sayatoo_core_workflow_n_plus_1_teleprompter_and_line_crud(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from app.ui.karaoke_preview_widget import KaraokeFrameRenderer
    from app.ui.main_window import KaraokeStudioWindow

    qapp = QApplication.instance() or QApplication([])
    proj = json.loads(karaoke_pybridge.default_project_json())
    proj["duration_ms"] = 25000
    proj["lines"] = []

    db_path = tmp_path / "sayatoo_flow.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(db_path))
    db.save_project(json.dumps(proj), "seed", True)

    win = KaraokeStudioWindow()
    win.db = db
    win.project = json.loads(db.load_project())
    win.project_db_path = str(db_path)
    win._refresh_views()
    win.show()
    qapp.processEvents()

    try:
        # 1. Import TXT with [男]/[女] duet role tags & `/` custom grouping -> auto-loads into Lyrics Sheet & Teleprompter
        lyr_file = tmp_path / "sayatoo_lyrics.txt"
        lyr_file.write_text("[男]海阔/天空\n[女]星辰大海\n", encoding="utf-8")
        imported_count = win.import_lyrics_file(str(lyr_file), show_dialog=False)
        assert imported_count == 2
        assert len(win.project["lines"]) == 2
        l1, l2 = win.project["lines"]
        assert l1["role"] == "male"
        assert [t["text"] for t in l1["tokens"]] == ["海阔", "天空"]
        assert l2["role"] == "female"
        assert [t["text"] for t in l2["tokens"]] == ["星", "辰", "大", "海"]
        assert win.lyrics_table.rowCount() == 2
        assert [b.text() for b in win._teleprompter_token_buttons] == ["海阔", "天空"]

        # Load directly from editor button with updated `/` split
        win.txt_lyrics.setPlainText("[男]海阔/天空\n[女]星辰/大海")
        win.btn_load_lyrics_to_sheet.click()
        qapp.processEvents()
        assert [t["text"] for t in win.project["lines"][1]["tokens"]] == ["星辰", "大海"]

        # Reload 4-char line 2 cleanly for word-by-word N+1 Beat + Rest + Step-back test
        win.txt_lyrics.setPlainText("[男]海阔/天空\n[女]星辰大海")
        win.load_raw_lyrics_to_project(preserve_existing_times=False)
        qapp.processEvents()

        # 2. Switch visible tap mode selector to Sayatoo N+1 rhythmic beat mode
        rb_idx = win.tap_mode_visible_combo.findData("rhythmic_beat")
        assert rb_idx >= 0
        win.tap_mode_visible_combo.setCurrentIndex(rb_idx)
        assert win.tap_mode_combo.currentData() == "rhythmic_beat"
        assert win.tap_controller.state.tap_mode == "rhythmic_beat"

        win.timeline_widget.setFocus()
        qapp.processEvents()

        # Beat 1: arm & start "海阔" at 1000ms using J (once active, Spacebar also taps)
        win._seek_ms(1000)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_J)
        assert win.tap_controller.state.active is True
        assert win.tap_controller.state.holding_start_ms == 1000
        assert win.preview_widget.recording_target == (0, 0, 1000)

        # Beat 2: commit "海阔" (1000..1400) and open "天空" at 1400ms
        win._update_playhead_and_loop(1400)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Space)
        assert win.project["lines"][0]["tokens"][0]["end_ms"] == 1400
        assert win.tap_controller.state.token_index == 1
        assert win.tap_controller.state.holding_start_ms == 1400

        # Beat 3 (N+1 line close): close "天空" (1400..1950) WITHOUT immediately opening Line 2!
        win._update_playhead_and_loop(1950)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Space)
        assert win.project["lines"][0]["tokens"][1]["start_ms"] == 1400
        assert win.project["lines"][0]["tokens"][1]["end_ms"] == 1950
        assert win.project["lines"][0]["end_ms"] == 1950
        assert win.tap_controller.state.line_index == 1
        assert win.tap_controller.state.token_index == 0
        assert win.tap_controller.state.holding_start_ms is None

        # 3. Stage Live Pinning check: even at playhead 18000ms (past placeholder range), Line 2 stays rendered on stage!
        win._seek_ms(18000)
        win._refresh_teleprompter_bar()
        assert win.preview_widget.recording_target == (1, 0, None)
        canvas = QImage(640, 360, QImage.Format.Format_ARGB32)
        canvas.fill(Qt.GlobalColor.black)
        painter = QPainter(canvas)
        win.preview_widget.renderer.render_to_painter(
            painter,
            win.project,
            18000,
            640,
            360,
            recording_target=win.preview_widget.recording_target,
        )
        painter.end()
        assert any(
            canvas.pixelColor(x, y).value() > 0
            for x in range(40, 600, 10)
            for y in range(40, 340, 10)
        )

        # Resume after >3000ms instrumental interlude -> Line 2 starts cleanly at 5000ms
        win._seek_ms(5000)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Space)  # Start "星" at 5000
        assert win.project["lines"][1]["tokens"][0]["start_ms"] == 5000
        assert 5000 - win.project["lines"][0]["end_ms"] >= 3000
        win._update_playhead_and_loop(5300)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Space)  # Close "星" 5000..5300, open "辰" 5300

        # 4. Mid-line breath rest with Enter -> closes "辰" at 5700 without opening "大"
        win._update_playhead_and_loop(5700)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Return)
        assert win.project["lines"][1]["tokens"][1]["start_ms"] == 5300
        assert win.project["lines"][1]["tokens"][1]["end_ms"] == 5700
        assert win.tap_controller.state.holding_start_ms is None
        assert win.tap_controller.state.token_index == 2

        # 5. Backspace step-back 1 word -> returns to L2#1 "辰" with lead-in & re-taps cleanly
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Backspace)
        assert win.tap_controller.state.line_index == 1
        assert win.tap_controller.state.token_index == 1
        assert win._playhead_ms <= 5300
        win._seek_ms(5350)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Space)
        win._update_playhead_and_loop(5850)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Return)
        assert win.project["lines"][1]["tokens"][1]["start_ms"] == 5350
        assert win.project["lines"][1]["tokens"][1]["end_ms"] == 5850

        # 6. Teleprompter word click jumps target directly
        assert [b.text() for b in win._teleprompter_token_buttons] == ["星", "辰", "大", "海"]
        win._teleprompter_token_buttons[3].click()
        qapp.processEvents()
        assert win.tap_controller.state.line_index == 1
        assert win.tap_controller.state.token_index == 3
        assert win.timeline_widget.selected_token_id == win.project["lines"][1]["tokens"][3]["token_id"]

        # Toggle Tap Mode off -> commits session atomically and clears preview pinning
        QTest.keyClick(win.timeline_widget, Qt.Key.Key_T)
        assert not win.tap_controller.state.active
        assert win.preview_widget.recording_target is None
        persisted = json.loads(db.load_project())
        assert persisted["lines"][0]["end_ms"] == 1950
        assert persisted["lines"][1]["tokens"][0]["start_ms"] == 5000
        assert persisted["lines"][1]["tokens"][1]["end_ms"] == 5850

        # 7. Inspector line text/`/` re-tokenization + Lyrics Sheet Insert/Delete CRUD + Undo/Redo
        l1_id = win.project["lines"][0]["line_id"]
        l1_t1 = win.project["lines"][0]["tokens"][0]["token_id"]
        win.timeline_widget.selected_line_id = l1_id
        win.timeline_widget.selected_token_id = l1_t1
        win._on_token_selected(l1_id, l1_t1)
        assert win.ed_line_text.text() == "海阔/天空"
        win.ed_line_text.setText("大海/宽广")
        win.btn_apply_line_text.click()
        qapp.processEvents()
        assert [t["text"] for t in win.project["lines"][0]["tokens"]] == ["大海", "宽广"]

        # Insert line -> 3 lines; Delete inserted line -> 2 lines; Undo -> 3; Redo -> 2
        win.timeline_widget.selected_line_id = win.project["lines"][1]["line_id"]
        win.timeline_widget.selected_token_id = win.project["lines"][1]["tokens"][0]["token_id"]
        win.btn_add_line.click()
        qapp.processEvents()
        assert len(win.project["lines"]) == 3
        win.btn_del_line.click()
        qapp.processEvents()
        assert len(win.project["lines"]) == 2
        win._undo()
        assert len(win.project["lines"]) == 3
        win._redo()
        assert len(win.project["lines"]) == 2
    finally:
        win._pause_playback()
        win.close()


def test_ktv_auto_link_line_default_on_space_and_menu(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import KaraokeStudioWindow

    qapp = QApplication.instance() or QApplication([])

    proj = json.loads(karaoke_pybridge.default_project_json())
    proj["duration_ms"] = 12000
    proj["lines"] = []

    db_path = tmp_path / "ktv_autolink.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(db_path))
    db.save_project(json.dumps(proj), "seed", True)

    win = KaraokeStudioWindow()
    win.db = db
    win.project = json.loads(db.load_project())
    win.project_db_path = str(db_path)
    win.txt_lyrics.setPlainText("你好吗\n世界")
    win._refresh_views()
    win.show()
    qapp.processEvents()

    try:
        # Menu item exists inside Lyrics menu, checkable, and enabled by default
        assert win.act_auto_link_line in win.menu_lyrics.actions()
        assert win.act_auto_link_line.isCheckable() is True
        assert win.act_auto_link_line.isChecked() is True
        assert win.tap_controller.state.auto_link_line is True

        win.act_tap_countdown.setChecked(False)
        win.timeline_widget.setFocus()
        win.btn_tap_mode.setChecked(True)
        qapp.processEvents()

        # Word 1 ("你", non-last): quick Space tap & release stays open/sweeping!
        win._seek_ms(500)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Space)
        win._update_playhead_and_loop(580)
        QTest.keyRelease(win.timeline_widget, Qt.Key.Key_Space)
        assert win.tap_controller.state.holding_start_ms == 500
        assert win.timeline_widget.live_tap_preview is not None

        # Word 2 ("好", non-last): Space press links "你" -> 500..900 and opens "好"; release keeps open
        win._update_playhead_and_loop(900)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Space)
        assert win.project["lines"][0]["tokens"][0]["start_ms"] == 500
        assert win.project["lines"][0]["tokens"][0]["end_ms"] == 900
        assert win.tap_controller.state.token_index == 1
        win._update_playhead_and_loop(970)
        QTest.keyRelease(win.timeline_widget, Qt.Key.Key_Space)
        assert win.tap_controller.state.holding_start_ms == 900
        assert win.timeline_widget.live_tap_preview is not None

        # Word 3 ("吗", LAST word in line 1): Space press commits "好" 900..1300; hold to 1850 and release finishes line 1
        win._update_playhead_and_loop(1300)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Space)
        assert win.project["lines"][0]["tokens"][1]["start_ms"] == 900
        assert win.project["lines"][0]["tokens"][1]["end_ms"] == 1300
        assert win.tap_controller.state.token_index == 2
        win._update_playhead_and_loop(1850)
        QTest.keyRelease(win.timeline_widget, Qt.Key.Key_Space)
        assert win.timeline_widget.live_tap_preview is None
        assert win.tap_controller.state.holding_start_ms is None
        assert (win.tap_controller.state.line_index, win.tap_controller.state.token_index) == (1, 0)
        assert win.project["lines"][0]["tokens"][2]["start_ms"] == 1300
        assert win.project["lines"][0]["tokens"][2]["end_ms"] == 1850

        # Line 2 ("世", "界") after instrumental gap at 2500ms -> Space tap "世", hold-release "界" completes session
        win._seek_ms(2500)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Space)
        win._update_playhead_and_loop(2560)
        QTest.keyRelease(win.timeline_widget, Qt.Key.Key_Space)
        assert win.tap_controller.state.holding_start_ms == 2500

        win._update_playhead_and_loop(2900)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_Space)
        win._update_playhead_and_loop(3400)
        QTest.keyRelease(win.timeline_widget, Qt.Key.Key_Space)
        assert not win.tap_controller.state.active
        assert win.timeline_widget.live_tap_preview is None

        persisted = json.loads(db.load_project())
        assert [(t["start_ms"], t["end_ms"]) for t in persisted["lines"][0]["tokens"]] == [
            (500, 900),
            (900, 1300),
            (1300, 1850),
        ]
        assert [(t["start_ms"], t["end_ms"]) for t in persisted["lines"][1]["tokens"]] == [
            (2500, 2900),
            (2900, 3400),
        ]

        # Toggling Auto-Link off mid-hold on an interior word closes cleanly without stuck live preview
        win.timeline_widget.selected_line_id = persisted["lines"][0]["line_id"]
        win.timeline_widget.selected_token_id = persisted["lines"][0]["tokens"][0]["token_id"]
        win._seek_ms(600)
        QTest.keyPress(win.timeline_widget, Qt.Key.Key_J)
        win._update_playhead_and_loop(800)
        QTest.keyRelease(win.timeline_widget, Qt.Key.Key_J)
        assert win.timeline_widget.live_tap_preview is not None
        win.act_auto_link_line.setChecked(False)
        assert win.tap_controller.state.auto_link_line is False
        assert win.tap_controller.state.holding_start_ms is None
        assert win.timeline_widget.live_tap_preview is None

        # Verify split Manual Tap vs AI Forced Align auto-link menu items & default True
        assert win.act_ai_auto_link_line in win.menu_lyrics.actions()
        assert win.act_ai_auto_link_line.isCheckable() is True
        assert win.act_ai_auto_link_line.isChecked() is True
        assert win._ai_auto_link_line is True
        win.act_ai_auto_link_line.setChecked(False)
        assert win._ai_auto_link_line is False
        win.act_ai_auto_link_line.setChecked(True)
        assert win._ai_auto_link_line is True
    finally:
        win._pause_playback()
        win.close()


def test_ai_forced_align_auto_link_with_silence_guard(tmp_path: Path):
    import numpy as np
    import soundfile as sf
    from ai_worker.hardware_probe import detect_hardware
    from ai_worker.model_manager import ModelManager
    from ai_worker.plugins.base import AlignedLine, AlignedToken
    from ai_worker.plugins.forced_aligner import ZeroMutationForcedAligner

    # 1. Unit test silence guard (> 1500ms silent pause preserved; <= 1500ms gaps seamlessly linked)
    rms = np.full(600, 0.002, dtype=np.float32)  # 6000ms at 10ms/frame
    rms[20:80] = 0.25   # 200-800ms active singing
    rms[290:360] = 0.25  # 2900-3600ms active singing after >2s silent interlude
    lines = [
        AlignedLine(
            line_id="L001",
            role="default",
            start_ms=200,
            end_ms=3500,
            tokens=[
                AlignedToken("L001_T1", "夜", "ye4", "zh", 200, 420, 0.9, "verified"),
                AlignedToken("L001_T2", "空", "kong1", "zh", 600, 820, 0.9, "verified"),   # 180ms gap -> links!
                AlignedToken("L001_T3", "亮", "liang4", "zh", 2900, 3500, 0.9, "verified"),  # 2080ms quiet gap -> preserved!
            ],
        ),
        AlignedLine(
            line_id="L002",
            role="default",
            start_ms=4200,
            end_ms=4800,
            tokens=[
                AlignedToken("L002_T1", "星", "xing1", "zh", 4200, 4800, 0.9, "verified"),
            ],
        ),
    ]
    ZeroMutationForcedAligner._apply_intra_line_auto_link(
        lines, rms_frames=rms, frame_ms=10, noise_floor=0.002, max_silence_gap_ms=1500
    )
    assert lines[0].tokens[0].end_ms == 600   # seamlessly connected to T2
    assert lines[0].tokens[1].end_ms == 820   # long >1.5s silent gap protected
    assert lines[0].tokens[2].end_ms == 3500  # final token tail preserved, never bridged to L002

    # Active vocal melisma over >1.5s gap IS linked instead of split
    rms[82:290] = 0.22
    lines[0].tokens[1].end_ms = 820
    ZeroMutationForcedAligner._apply_intra_line_auto_link(
        lines, rms_frames=rms, frame_ms=10, noise_floor=0.002, max_silence_gap_ms=1500
    )
    assert lines[0].tokens[1].end_ms == 2900

    # 2. End-to-end align_lyrics test toggling auto_link_line=True vs False
    sr = 16000
    audio = np.zeros(sr * 3, dtype=np.float32)
    t = np.arange(sr * 2, dtype=np.float32) / sr
    audio[int(0.2 * sr) : int(2.2 * sr)] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    wav_p = tmp_path / "vocal.wav"
    sf.write(str(wav_p), audio, sr)

    mm = ModelManager(tmp_path / "models")
    hw = detect_hardware()
    aligner = ZeroMutationForcedAligner(mm, hw)

    # Simulate CTC blank gaps inside align_lyrics to verify auto_link_line=True vs False end-to-end
    def _mock_ctc_gapped_tokens(tokens, *_args, **_kwargs):
        return [
            (200, 420, 0.9, 0.8),
            (860, 1080, 0.9, 0.8),
            (1530, 1750, 0.9, 0.8),
        ][: len(tokens)]

    aligner._align_tokens_in_window = _mock_ctc_gapped_tokens  # type: ignore[method-assign]
    res_linked = aligner.align_lyrics(
        wav_p,
        ["小星星"],
        enable_tail_extension=True,
        line_windows=[(200, 2200)],
        auto_link_line=True,
    )
    toks_linked = res_linked[0].tokens
    assert toks_linked[0].end_ms == toks_linked[1].start_ms
    assert toks_linked[1].end_ms == toks_linked[2].start_ms
    assert toks_linked[2].end_ms > 1750  # final token still gets tail extension

    res_gap = aligner.align_lyrics(
        wav_p,
        ["小星星"],
        enable_tail_extension=True,
        line_windows=[(200, 2200)],
        auto_link_line=False,
    )
    toks_gap = res_gap[0].tokens
    # Rust extend_sung_vowel_tails preserves min_gap_ms=40 when auto_link_line=False
    assert toks_gap[0].end_ms < toks_gap[1].start_ms
    assert toks_gap[1].end_ms < toks_gap[2].start_ms


def test_speed_switch_preserves_playhead_and_video_position(tmp_path: Path):
    from PySide6.QtMultimedia import QMediaPlayer
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import KaraokeStudioWindow

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    media_file = tmp_path / "mv.mp4"
    media_file.write_bytes(b"\x00" * 64)
    win._audio_path = str(media_file)
    win._bg_media_path = str(media_file)
    win._playback_source_path = str(media_file)
    win._active_playback_path = str(media_file)
    win.project = json.loads(karaoke_pybridge.default_project_json())
    win.project["background_media_path"] = str(media_file)
    win.project["duration_ms"] = 120000

    class _FakePlayer:
        def __init__(self):
            self.calls = []
            self._pos = 45000
            self._status = QMediaPlayer.MediaStatus.LoadingMedia
            self._seekable = False
            self._state = QMediaPlayer.PlaybackState.StoppedState
            self._duration = 120000

        def mediaStatus(self):
            return self._status

        def isSeekable(self):
            return self._seekable

        def playbackState(self):
            return self._state

        def duration(self):
            return self._duration

        def position(self):
            return self._pos

        def setSource(self, url):
            self.calls.append(("setSource", url.toLocalFile()))
            self._pos = 0
            self._status = QMediaPlayer.MediaStatus.LoadingMedia
            self._seekable = False
            # Simulate Qt resetting positionChanged(0) on setSource
            win._on_player_pos_changed(0)

        def setPosition(self, ms):
            self.calls.append(("setPosition", int(ms)))
            self._pos = int(ms)

        def setPlaybackRate(self, r):
            self.calls.append(("setPlaybackRate", float(r)))

        def setVideoSink(self, sink):
            self.calls.append(("setVideoSink", sink))

        def play(self):
            self.calls.append(("play", self._pos))
            self._state = QMediaPlayer.PlaybackState.PlayingState

        def pause(self):
            self.calls.append(("pause", self._pos))
            self._state = QMediaPlayer.PlaybackState.PausedState

        def stop(self):
            self.calls.append(("stop", self._pos))
            self._state = QMediaPlayer.PlaybackState.StoppedState

        def source(self):
            from PySide6.QtCore import QUrl
            return QUrl.fromLocalFile(str(media_file))

    fake_primary = _FakePlayer()
    fake_bg = _FakePlayer()
    stretched_wav = tmp_path / "stretched_080.wav"
    stretched_wav.write_bytes(b"\x00" * 64)

    orig_media = win._media_player
    orig_bg = win._bg_video_player
    orig_prepare = win._prepare_stretched_audio
    win._media_player = fake_primary
    win._bg_video_player = fake_bg
    win._prepare_stretched_audio = lambda rate: str(stretched_wav) if abs(rate - 1.0) >= 0.01 else None

    try:
        # 1. Playing at 45000ms -> switch to 0.8x: must NOT reset playhead to 0 and must seek before play()
        win._is_playing = True
        win._playhead_ms = 45000
        win.set_playback_speed(0.8, apply_audio=True)
        assert win._playhead_ms == 45000
        assert win._pending_primary_seek_ms == int(round(45000 / 0.8))
        assert win._pending_bg_seek_ms == 45000
        # Calling sim tick while source is LoadingMedia must hold playhead steady at 45000
        win._on_sim_tick()
        assert win._playhead_ms == 45000
        assert not any(c[0] == "play" for c in fake_primary.calls)

        # Now backend finishes loading and becomes seekable -> seeks to target BEFORE play()
        fake_primary._status = QMediaPlayer.MediaStatus.LoadedMedia
        fake_primary._seekable = True
        win._flush_pending_player_seek(fake_primary)
        fake_bg._status = QMediaPlayer.MediaStatus.LoadedMedia
        fake_bg._seekable = True
        win._flush_pending_player_seek(fake_bg)

        p_pos_idx = next(i for i, c in enumerate(fake_primary.calls) if c[0] == "setPosition")
        p_play_idx = next(i for i, c in enumerate(fake_primary.calls) if c[0] == "play")
        assert p_pos_idx < p_play_idx
        assert fake_primary._pos == int(round(45000 / 0.8))
        assert fake_bg._pos == 45000

        # 2. Paused at 45000ms -> switch back to 1.0x: playhead must still stay 45000 even with positionChanged(0)
        win._is_playing = False
        win._playhead_ms = 45000
        win.set_playback_speed(1.0, apply_audio=True)
        assert win._playhead_ms == 45000
        fake_primary._status = QMediaPlayer.MediaStatus.BufferedMedia
        fake_primary._seekable = True
        win._flush_pending_player_seek(fake_primary)
        assert fake_primary._pos == 45000
        assert win._playhead_ms == 45000
    finally:
        win._media_player = orig_media
        win._bg_video_player = orig_bg
        win._prepare_stretched_audio = orig_prepare
        win.close()


def test_timeline_initial_zoom_and_auto_fit_on_media_import(tmp_path: Path):
    import numpy as np
    import soundfile as sf
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import KaraokeStudioWindow

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    win.show()
    app.processEvents()

    try:
        # 1. Fresh startup uses sensible 30 px/s default instead of over-zoomed 115 px/s
        assert win.timeline_widget.px_per_sec == 30.0
        assert win.zoom_slider.value() == 30

        # 2. Importing a 180s song automatically zooms timeline to fit the entire song
        sr = 16000
        long_wav = tmp_path / "long_song.wav"
        # Use float32 silence + brief tone (fast write)
        long_sig = np.zeros(sr * 180, dtype=np.float32)
        long_sig[:sr] = 0.2
        sf.write(str(long_wav), long_sig, sr, subtype="PCM_16")
        win.import_media_file(str(long_wav), background=False)
        app.processEvents()

        tl = win.timeline_widget
        assert tl.audio_duration_ms >= 179000
        assert tl.scroll_ms == 0
        track_w = max(320, tl.width() - tl.HEADER_W - 24)
        expected_fit = max(tl.min_zoom_px_per_sec(), min(300.0, (track_w * 1000.0) / max(5000, tl.audio_duration_ms)))
        assert abs(tl.px_per_sec - expected_fit) < 0.2
        assert tl.ms_to_x(tl.audio_duration_ms) <= tl.width() + 2

        # 3. Importing a shorter 30s song afterward replaces stale 180s duration & re-fits cleanly
        short_wav = tmp_path / "short_song.wav"
        short_sig = np.zeros(sr * 30, dtype=np.float32)
        short_sig[:sr] = 0.2
        sf.write(str(short_wav), short_sig, sr, subtype="PCM_16")
        win.import_media_file(str(short_wav), background=False)
        app.processEvents()

        assert 29000 <= tl.audio_duration_ms <= 31000
        assert tl.scroll_ms == 0
        assert tl.px_per_sec > expected_fit * 3.0
        assert tl.ms_to_x(tl.audio_duration_ms) <= tl.width() + 2
    finally:
        win.close()


def test_tap_3s_countdown_hud_and_menu_toggle():
    from PySide6.QtWidgets import QApplication
    from app.i18n import tr
    from app.ui.main_window import KaraokeStudioWindow

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    win.txt_lyrics.setPlainText("海阔天空\n光辉岁月")
    assert win._ensure_lines_for_tap()
    win.show()
    app.processEvents()

    try:
        # 1. Menu toggle exists inside Lyrics menu and defaults ON
        assert win.act_tap_countdown in win.menu_lyrics.actions()
        assert win.act_tap_countdown.isCheckable() is True
        assert win.act_tap_countdown.isChecked() is True
        assert win._tap_countdown_enabled is True
        assert win.act_tap_countdown.text() == tr(win.ui_lang, "act_tap_countdown")

        # 2. Toggling tap mode ON initiates 3-second preparation countdown with on-screen HUD
        win.btn_tap_mode.setChecked(True)
        app.processEvents()
        assert win._tap_countdown_active is True
        assert win._tap_countdown_remaining == 3
        assert win.tap_controller.state.active is False
        assert win._is_playing is False
        assert win.preview_widget._tap_countdown_state is not None
        assert win.preview_widget._tap_countdown_state[0] == 3
        assert "3" in win.lbl_teleprompter_status.text()

        img_cd = win.preview_widget.grab().toImage()
        win.preview_widget.set_tap_countdown(None)
        app.processEvents()
        img_clear = win.preview_widget.grab().toImage()
        assert img_cd != img_clear
        win.preview_widget.set_tap_countdown(3, "海", 1)

        # 3. Countdown ticks 3 -> 2 -> 1 -> 0 and then automatically starts playback & tap session
        win._on_tap_countdown_tick()
        assert win._tap_countdown_active is True
        assert win._tap_countdown_remaining == 2
        assert win.preview_widget._tap_countdown_state[0] == 2

        win._on_tap_countdown_tick()
        assert win._tap_countdown_active is True
        assert win._tap_countdown_remaining == 1
        assert win.preview_widget._tap_countdown_state[0] == 1

        win._on_tap_countdown_tick()
        assert win._tap_countdown_active is False
        assert win.preview_widget._tap_countdown_state is None
        assert win.tap_controller.state.active is True
        assert win._is_playing is True

        # Stop tap session before testing cancel flow
        win.btn_tap_mode.setChecked(False)
        if win._is_playing:
            win._toggle_play()

        # 4. Cancelling during countdown cleanly aborts without starting playback
        win.btn_tap_mode.setChecked(True)
        assert win._tap_countdown_active is True
        win.btn_tap_mode.setChecked(False)
        assert win._tap_countdown_active is False
        assert win.preview_widget._tap_countdown_state is None
        assert win.tap_controller.state.active is False
        assert win._is_playing is False
    finally:
        if win._is_playing:
            win._toggle_play()
        win.close()
