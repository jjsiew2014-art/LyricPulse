from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

import karaoke_pybridge
from ai_worker.audio_aligner import (
    AudioAlignOptions,
    align_audio_tracks,
    render_aligned_wav,
)
from app.audio_mixer import MIXER_SAMPLE_RATE, MultiTrackAudioEngine
from app.project_pack import export_kpack, import_kpack


def _synth_realistic_song(
    duration_sec: float = 24.0,
    sr: int = 44100,
    seed: int = 42,
    *,
    repeat_chorus: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesizes realistic `(master_stereo, minus_one_stereo)` audio at `sr`:
    - Stereo instrumental: punchy kick (55-120Hz), bassline (70-180Hz), crisp hi-hats (5-7kHz),
      and stereo-panned synth chords (L/R phase-spread arpeggios).
    - Master adds a loud centered lead vocal simulation (380-2200Hz vibrato formants, +3.5dB).
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    inst_l = np.zeros(n, dtype=np.float64)
    inst_r = np.zeros(n, dtype=np.float64)

    def _add_section(s_sec: float, e_sec: float, root_hz: float, pattern_seed: int, hat_density: int) -> None:
        s_i = max(0, int(round(s_sec * sr)))
        e_i = min(n, int(round(e_sec * sr)))
        if e_i <= s_i:
            return
        sec_rng = np.random.default_rng(pattern_seed)
        # Beat grid at 120 BPM (0.5s per beat) with unique rhythmic variations per section
        beat_sec = 0.5
        cur = s_sec
        step_idx = 0
        while cur < e_sec - 0.05:
            pos = int(round(cur * sr))
            # Kick on beats (or syncopated pattern)
            if step_idx % 2 == 0 or sec_rng.random() < 0.35:
                k_len = min(int(0.14 * sr), n - pos)
                if k_len > 20:
                    tk = np.arange(k_len, dtype=np.float64) / sr
                    f_sweep = 135.0 * np.exp(-tk * 22.0) + 52.0
                    kick = 0.36 * np.sin(2.0 * np.pi * f_sweep * tk) * np.exp(-tk * 16.0)
                    inst_l[pos : pos + k_len] += kick
                    inst_r[pos : pos + k_len] += kick

            # Bass note
            b_len = min(int(0.23 * sr), n - pos)
            if b_len > 20:
                tb = np.arange(b_len, dtype=np.float64) / sr
                bf = root_hz * (1.0 + 0.25 * (sec_rng.integers(0, 3)))
                bass = 0.22 * (np.sin(2.0 * np.pi * bf * tb) + 0.4 * np.sin(4.0 * np.pi * bf * tb)) * np.exp(-tb * 6.0)
                inst_l[pos : pos + b_len] += bass
                inst_r[pos : pos + b_len] += bass

            # Stereo hi-hat bursts
            for sub in range(hat_density):
                h_pos = pos + int(round((sub / max(1, hat_density)) * 0.25 * sr))
                if h_pos < n - 300:
                    h_len = min(int(0.045 * sr), n - h_pos)
                    th = np.arange(h_len, dtype=np.float64) / sr
                    noise = sec_rng.normal(0.0, 1.0, h_len)
                    # High-pass emphasize 4.5-7kHz
                    hat_raw = noise * np.sin(2.0 * np.pi * 5800.0 * th) * np.exp(-th * 45.0)
                    pan = 0.65 if (step_idx + sub) % 2 == 0 else 0.35
                    inst_l[h_pos : h_pos + h_len] += 0.16 * pan * hat_raw
                    inst_r[h_pos : h_pos + h_len] += 0.16 * (1.0 - pan) * hat_raw

            # Stereo wide pad/arp (strong L-R side channel)
            p_len = min(int(0.24 * sr), n - pos)
            if p_len > 20:
                tp = np.arange(p_len, dtype=np.float64) / sr
                arp_f = root_hz * 4.0 * (1.0 + 0.125 * ((step_idx + pattern_seed) % 5))
                env = np.hanning(p_len)
                inst_l[pos : pos + p_len] += 0.14 * np.sin(2.0 * np.pi * arp_f * tp) * env
                inst_r[pos : pos + p_len] += 0.14 * np.cos(2.0 * np.pi * (arp_f * 1.5) * tp) * env

            cur += beat_sec * 0.5
            step_idx += 1

    if repeat_chorus:
        # Intro (0-5s) -> Chorus 1 (5-12s) -> Unique Bridge (12-17s) -> Chorus 2 (17-24s) -> Outro (24-28s)
        _add_section(0.0, 5.0, 65.0, 101, 1)
        _add_section(5.0, 12.0, 82.0, 202, 2)
        _add_section(12.0, 17.0, 98.0, 303, 1)
        _add_section(17.0, 24.0, 82.0, 202, 2)  # Exact duplicate chorus!
        _add_section(24.0, duration_sec, 73.0, 404, 1)
    else:
        _add_section(0.0, duration_sec * 0.35, 65.0, 11, 1)
        _add_section(duration_sec * 0.35, duration_sec * 0.70, 82.0, 22, 2)
        _add_section(duration_sec * 0.70, duration_sec, 73.0, 33, 2)

    minus_one = np.column_stack([inst_l, inst_r]).astype(np.float32)

    # Loud centered lead vocal in Master (380-2200 Hz) with vibrato + phrase modulation
    vocal_env = np.maximum(0.0, np.sin(2.0 * np.pi * 0.55 * t) * np.sin(2.0 * np.pi * 0.17 * t + 0.4))
    vibrato = 1.0 + 0.018 * np.sin(2.0 * np.pi * 5.6 * t)
    f0 = 330.0 * vibrato * (1.0 + 0.3 * np.sin(2.0 * np.pi * 0.4 * t))
    phase = np.cumsum(2.0 * np.pi * f0 / sr)
    vocal = vocal_env * (
        0.38 * np.sin(phase)
        + 0.28 * np.sin(2.0 * phase)
        + 0.18 * np.sin(3.0 * phase)
        + 0.05 * rng.normal(0.0, 0.2, n)
    )
    master = minus_one.copy()
    master[:, 0] += vocal.astype(np.float32)
    master[:, 1] += vocal.astype(np.float32)

    # Normalize safely
    peak = max(float(np.max(np.abs(master))), float(np.max(np.abs(minus_one))), 1e-6)
    if peak > 0.9:
        scale = 0.85 / peak
        master *= scale
        minus_one *= scale
    return master, minus_one


def test_auto_align_positive_offset_with_loud_vocal(tmp_path: Path) -> None:
    sr = 44100
    master, minus = _synth_realistic_song(24.0, sr=sr, seed=1)
    # Trim 1370 ms from front of minus_one -> needs +1370 ms timeline offset to match master
    cut = int(round(1.370 * sr))
    minus_shifted = minus[cut:, :]

    ref_p = tmp_path / "master.wav"
    tgt_p = tmp_path / "minus_pos.wav"
    sf.write(str(ref_p), master, sr, subtype="PCM_16")
    sf.write(str(tgt_p), minus_shifted, sr, subtype="PCM_16")

    res = align_audio_tracks(ref_p, tgt_p)
    assert abs(res.offset_ms - 1370.0) <= 2.0, f"got {res.offset_ms} ms"
    assert res.confidence >= 0.75
    assert res.polarity_inverted is False


def test_auto_align_negative_offset_extra_intro(tmp_path: Path) -> None:
    sr = 44100
    master, minus = _synth_realistic_song(24.0, sr=sr, seed=2)
    # Prepend 2450 ms of unrelated intro noise/chime to minus_one -> needs -2450 ms offset
    extra = int(round(2.450 * sr))
    rng = np.random.default_rng(99)
    intro = (0.04 * rng.normal(0.0, 1.0, (extra, 2))).astype(np.float32)
    minus_prepended = np.vstack([intro, minus])

    ref_p = tmp_path / "master.wav"
    tgt_p = tmp_path / "minus_neg.wav"
    sf.write(str(ref_p), master, sr, subtype="PCM_16")
    sf.write(str(tgt_p), minus_prepended, sr, subtype="PCM_16")

    res = align_audio_tracks(ref_p, tgt_p)
    assert abs(res.offset_ms - (-2450.0)) <= 2.0, f"got {res.offset_ms} ms"
    assert res.confidence >= 0.70


def test_auto_align_detects_polarity_inversion(tmp_path: Path) -> None:
    sr = 44100
    master, minus = _synth_realistic_song(22.0, sr=sr, seed=3)
    cut = int(round(0.820 * sr))
    minus_inv = -minus[cut:, :]

    ref_p = tmp_path / "master.wav"
    tgt_p = tmp_path / "minus_inv.wav"
    sf.write(str(ref_p), master, sr, subtype="PCM_16")
    sf.write(str(tgt_p), minus_inv, sr, subtype="PCM_16")

    res = align_audio_tracks(ref_p, tgt_p)
    assert abs(res.offset_ms - 820.0) <= 2.0, f"got {res.offset_ms} ms"
    assert res.polarity_inverted is True


def test_auto_align_phase_distorted_eq_quiet_minus_one(tmp_path: Path) -> None:
    sr = 44100
    master, minus = _synth_realistic_song(22.0, sr=sr, seed=4)
    cut = int(round(0.640 * sr))
    m = minus[cut:, :].copy()
    # Apply 1st-order all-pass phase shift + mild lowpass EQ tilt + 0.5x loudness
    b_ap = np.array([-0.6, 1.0], dtype=np.float64)
    a_ap = np.array([1.0, -0.6], dtype=np.float64)
    m[:, 0] = signal.lfilter(b_ap, a_ap, m[:, 0]).astype(np.float32) * 0.5
    m[:, 1] = signal.lfilter(b_ap, a_ap, m[:, 1]).astype(np.float32) * 0.5

    ref_p = tmp_path / "master.wav"
    tgt_p = tmp_path / "minus_eq.wav"
    sf.write(str(ref_p), master, sr, subtype="PCM_16")
    sf.write(str(tgt_p), m, sr, subtype="PCM_16")

    res = align_audio_tracks(ref_p, tgt_p)
    assert abs(res.offset_ms - 640.0) <= 4.0, f"got {res.offset_ms} ms ({res.method_used})"
    assert 1.5 <= res.rms_gain_ratio <= 3.2


def test_auto_align_repetitive_chorus_locks_globally(tmp_path: Path) -> None:
    sr = 44100
    master, minus = _synth_realistic_song(28.0, sr=sr, seed=5, repeat_chorus=True)
    cut = int(round(1.100 * sr))
    minus_shifted = minus[cut:, :]

    ref_p = tmp_path / "master_rep.wav"
    tgt_p = tmp_path / "minus_rep.wav"
    sf.write(str(ref_p), master, sr, subtype="PCM_16")
    sf.write(str(tgt_p), minus_shifted, sr, subtype="PCM_16")

    res = align_audio_tracks(ref_p, tgt_p)
    assert abs(res.offset_ms - 1100.0) <= 3.0, f"got {res.offset_ms} ms (chorus lock failure?)"


def test_auto_align_drift_detection_and_compensation(tmp_path: Path) -> None:
    sr = 44100
    master, minus = _synth_realistic_song(24.0, sr=sr, seed=6)
    # Inject +500 ppm drift (minus_one runs slightly fast: factor 1 / 1.0005)
    n_in = minus.shape[0]
    n_fast = int(round(n_in / 1.0005))
    x_old = np.linspace(0.0, float(n_in - 1), n_in)
    x_new = np.linspace(0.0, float(n_in - 1), n_fast)
    minus_fast = np.column_stack([
        np.interp(x_new, x_old, minus[:, 0]),
        np.interp(x_new, x_old, minus[:, 1]),
    ]).astype(np.float32)

    ref_p = tmp_path / "master_drift.wav"
    tgt_p = tmp_path / "minus_drift.wav"
    sf.write(str(ref_p), master, sr, subtype="PCM_16")
    sf.write(str(tgt_p), minus_fast, sr, subtype="PCM_16")

    res = align_audio_tracks(ref_p, tgt_p, AudioAlignOptions(detect_drift=True))
    assert 380.0 <= res.drift_ppm <= 620.0, f"got drift_ppm={res.drift_ppm}"

    # B1: Compensate drift and re-verify
    comp_p = tmp_path / "minus_comp.wav"
    render_aligned_wav(tgt_p, comp_p, offset_ms=0, drift_ppm=res.drift_ppm)
    res2 = align_audio_tracks(ref_p, comp_p, AudioAlignOptions(detect_drift=True))
    assert abs(res2.total_drift_ms) <= 5.0, f"post-compensation drift={res2.total_drift_ms}"


def test_multitrack_mixer_sample_accurate_mute_solo_phase(tmp_path: Path) -> None:
    sr = MIXER_SAMPLE_RATE
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    tone_a = np.column_stack([0.4 * np.sin(2 * np.pi * 440.0 * t)] * 2).astype(np.float32)
    tone_b = np.column_stack([0.3 * np.sin(2 * np.pi * 880.0 * t)] * 2).astype(np.float32)

    p1 = tmp_path / "a1.wav"
    p2 = tmp_path / "a2.wav"
    p3 = tmp_path / "a3.wav"
    sf.write(str(p1), tone_a, sr, subtype="PCM_16")
    sf.write(str(p2), tone_a, sr, subtype="PCM_16")
    sf.write(str(p3), tone_b, sr, subtype="PCM_16")

    eng = MultiTrackAudioEngine()
    eng.set_track("A1", str(p1), offset_ms=0, enabled=True)
    # Shift A2 by +100ms (4410 samples) and invert phase -> at t>=100ms, A1 + inverted A2?
    # Wait: if A2 has same tone delayed by 100ms, for exact cancellation test put A2 at offset 0 first:
    eng.set_track("A2", str(p2), offset_ms=0, enabled=True, invert_phase=True)
    eng.set_track("A3", str(p3), offset_ms=500, enabled=False)

    # A1 + (-A2) = 0 (since A3 is muted)
    blk_cancel = eng.mix_block(1000, 2048)
    assert float(np.max(np.abs(blk_cancel))) < 2e-4

    # Enable A3 and check sample-accurate onset at 500ms (22050 samples)
    eng.update_track_params("A3", enabled=True)
    blk_before = eng.mix_block(21000, 512)
    blk_after = eng.mix_block(22500, 1024)
    assert float(np.max(np.abs(blk_before))) < 2e-4
    assert float(np.max(np.abs(blk_after))) > 0.25

    # Mute A3 -> back to zero; Solo A1 -> only A1 audible
    eng.update_track_params("A1", solo=True)
    blk_solo = eng.mix_block(22500, 1024)
    assert abs(float(np.max(np.abs(blk_solo))) - 0.4) < 0.02

    # Mute A1 while soloed -> silence
    eng.update_track_params("A1", enabled=False)
    blk_all_muted = eng.mix_block(22500, 1024)
    assert float(np.max(np.abs(blk_all_muted))) == 0.0


def test_timeline_and_mainwindow_multitrack_persistence_and_export(tmp_path: Path) -> None:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication
    import app.ui.main_window as mw_mod

    sr = 44100
    master, minus = _synth_realistic_song(10.0, sr=sr, seed=7)
    guide = (0.2 * np.ones((sr * 4, 2), dtype=np.float32)) * np.sin(
        2 * np.pi * 523.25 * (np.arange(sr * 4, dtype=np.float32)[:, None] / sr)
    )

    p_m = tmp_path / "master.wav"
    p_i = tmp_path / "minus_one.wav"
    p_g = tmp_path / "guide.wav"
    sf.write(str(p_m), master, sr, subtype="PCM_16")
    sf.write(str(p_i), minus[int(0.450 * sr) :, :], sr, subtype="PCM_16")
    sf.write(str(p_g), guide, sr, subtype="PCM_16")

    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.resize(1280, 820)
        win.show()
        win.import_media_file(str(p_m), background=False)
        t2 = win.add_audio_track_from_file(str(p_i), role="minus_one", enabled=True, offset_ms=450, background=False)
        t3 = win.add_audio_track_from_file(str(p_g), role="guide", enabled=False, offset_ms=-120, background=False)
        assert t2 == "A2" and t3 == "A3"
        app.processEvents()

        tl = win.timeline_widget
        assert len(tl.audio_tracks) == 3

        def _click_rect(rect) -> None:
            assert rect is not None
            pt = QPointF(rect.center())
            ev_p = QMouseEvent(QMouseEvent.Type.MouseButtonPress, pt, pt, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            ev_r = QMouseEvent(QMouseEvent.Type.MouseButtonRelease, pt, pt, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
            tl.mousePressEvent(ev_p)
            tl.mouseReleaseEvent(ev_r)
            app.processEvents()

        # Click speaker toggles on A2 and A3 independently
        _click_rect(tl._audio_track_toggle_rect("A2"))
        assert win.project["audio_tracks"][1]["enabled"] is False
        assert win.project["audio_tracks"][0]["enabled"] is True

        _click_rect(tl._audio_track_toggle_rect("A3"))
        assert win.project["audio_tracks"][2]["enabled"] is True

        # Test A/B instant audition toggle between A1 and A2
        tl.selected_audio_track_id = "A2"
        win._on_ab_switch_clicked()
        assert win.project["audio_tracks"][0]["enabled"] is False
        assert win.project["audio_tracks"][1]["enabled"] is True

        # Test Ghost Overlay rendering cleanly
        tl.set_waveform_ghost_overlay(True)
        pm = tl.grab()
        assert not pm.isNull() and pm.width() > 200

        # Nudge A2 offset +10ms and Undo back to 450ms
        tl.selected_audio_track_id = "A2"
        win._nudge_selected_audio_track_offset(10)
        assert win.project["audio_tracks"][1]["offset_ms"] == 460
        win._undo()
        assert win.project["audio_tracks"][1]["offset_ms"] == 450

        # Verify FFmpeg export args apply aligned offsets
        mode = win._build_composite_mode_dict(win.project, str(tmp_path / "out.mp4"), container="mp4", codec="h264")
        assert mode["instrumental_offset_ms"] == 450
        assert len(mode["audio_streams"]) == 2
        ff_args = karaoke_pybridge.build_ffmpeg_export_args(
            "windows_cpu", json.dumps(mode), 1920, 1080, 60, False, False
        )
        fc = ff_args[ff_args.index("-filter_complex") + 1]
        assert "adelay=450|450" in fc

        # Save .kproj and reopen in fresh window
        kproj_p = tmp_path / "multi.kproj"
        db = karaoke_pybridge.PyProjectDatabase(str(kproj_p))
        win._sync_project_metadata_for_save()
        db.save_project(json.dumps(win.project), "save_multi", True)
        del db

        win2 = mw_mod.KaraokeStudioWindow()
        try:
            win2._prompt_save_on_close = False
            win2.open_project_file(str(kproj_p), background=False)
            assert len(win2.project["audio_tracks"]) == 3
            assert win2.project["audio_tracks"][1]["offset_ms"] == 450
            assert win2.project["audio_tracks"][2]["offset_ms"] == -120
        finally:
            win2.close()

        # Verify .kpack export/import bundles and relinks all 3 tracks
        kpack_p = tmp_path / "multi.kpack"
        unpack_dir = (tmp_path / "unpacked").resolve()
        export_kpack(win.project, kpack_p, db_path=kproj_p)
        relinked = import_kpack(kpack_p, unpack_dir)
        assert len(relinked["audio_tracks"]) == 3
        for trk in relinked["audio_tracks"]:
            fp = Path(trk["file_path"]).resolve()
            assert unpack_dir in fp.parents
            assert fp.is_file()
    finally:
        win.close()


def test_auto_align_worker_and_multistream_export_args(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    from app.ui.auto_align_dialog import AutoAlignDialog

    sr = 44100
    master, minus = _synth_realistic_song(14.0, sr=sr, seed=11)
    p_m = tmp_path / "m.wav"
    p_i = tmp_path / "i.wav"
    sf.write(str(p_m), master, sr, subtype="PCM_16")
    sf.write(str(p_i), minus[int(0.320 * sr) :, :], sr, subtype="PCM_16")

    app = QApplication.instance() or QApplication([])
    tracks = [
        {"track_id": "A1", "name": "Master", "role": "master", "file_path": str(p_m), "wav_path": str(p_m), "offset_ms": 0},
        {"track_id": "A2", "name": "Minus-One", "role": "minus_one", "file_path": str(p_i), "wav_path": str(p_i), "offset_ms": 0},
    ]
    dlg = AutoAlignDialog(tracks, ui_lang="en")
    try:
        dlg._start_analysis()
        assert dlg._worker is not None
        assert dlg._worker.wait(15000)
        app.processEvents()
        assert "A2" in dlg.results
        assert abs(dlg.results["A2"].offset_ms - 320.0) <= 2.5
        assert dlg.btn_apply.isEnabled()
    finally:
        dlg.close()

    # Verify negative offset + phase invert + volume multi-stream FFmpeg args
    mode = {
        "mode": "composite_video",
        "output_path": str(tmp_path / "out.mp4"),
        "background_path": None,
        "is_background_image": False,
        "original_audio_path": str(p_m),
        "instrumental_audio_path": str(p_i),
        "instrumental_offset_ms": 0,
        "audio_streams": [
            {"path": str(p_m), "title": "Master", "offset_ms": 0, "volume": 1.0, "invert_phase": False},
            {"path": str(p_i), "title": "Minus-One", "offset_ms": -240, "volume": 0.9, "invert_phase": True},
        ],
        "container": "mp4",
        "video_codec": "h264",
    }
    ff_args = karaoke_pybridge.build_ffmpeg_export_args(
        "windows_cpu", json.dumps(mode), 1920, 1080, 60, False, False
    )
    fc = ff_args[ff_args.index("-filter_complex") + 1]
    assert "atrim=start=0.240000,asetpts=PTS-STARTPTS" in fc
    assert "aeval=-val(0)|-val(1)" in fc
    assert "volume=0.9000" in fc
    assert "title=Master" in ff_args
    assert "title=Minus-One" in ff_args


def test_subms_48k_to_44k_sample_exact_alignment_and_cancellation(tmp_path: Path) -> None:
    # Synthesize 44.1 kHz master (with 4s instrumental outro) and 48 kHz minus-one trimmed by
    # exact fractional-ms (1.3705 s = 60439 samples @ 44.1kHz)
    sr44 = 44100
    sr48 = 48000
    master, minus44 = _synth_realistic_song(16.0, sr=sr44, seed=77)
    master[11 * sr44 :, :] = minus44[11 * sr44 :, :]
    cut_samp_44 = int(round(1.3705 * sr44))
    minus44_cut = minus44[cut_samp_44:, :]
    minus48 = signal.resample_poly(minus44_cut, 160, 147, axis=0).astype(np.float32)

    p_m = tmp_path / "master44.wav"
    p_i = tmp_path / "minus48.wav"
    sf.write(str(p_m), master, sr44, subtype="PCM_16")
    sf.write(str(p_i), minus48, sr48, subtype="PCM_16")

    res = align_audio_tracks(p_m, p_i)
    assert abs(res.offset_samples_at_44100 - cut_samp_44) <= 1, (
        f"expected ~{cut_samp_44}, got {res.offset_samples_at_44100} ({res.offset_ms} ms)"
    )
    assert res.overlap_corr_44k is not None and res.overlap_corr_44k >= 0.95
    assert res.cancel_db is not None and res.cancel_db <= -14.0

    # Verify mixer using offset_samples_44100 matches cleanly and cancels instrumental outro
    eng = MultiTrackAudioEngine()
    eng.set_track("A1", str(p_m), offset_ms=0, enabled=True)
    eng.set_track(
        "A2",
        str(p_i),
        offset_ms=res.offset_ms_int,
        offset_samples_44100=res.offset_samples_at_44100,
        enabled=True,
        invert_phase=True,
    )
    assert eng._tracks["A2"].offset_samples == res.offset_samples_at_44100
    blk_cancel = eng.mix_block(int(12.0 * sr44), 44100)
    eng.update_track_params("A2", enabled=False)
    blk_ref = eng.mix_block(int(12.0 * sr44), 44100)
    cancel_db = 20.0 * float(np.log10(np.sqrt(np.mean(blk_cancel ** 2)) / np.sqrt(np.mean(blk_ref ** 2))))
    assert cancel_db <= -18.0, f"expected <= -18 dB cancellation, got {cancel_db:.2f} dB"


def test_ai_align_preserves_user_mmo_track_role_separation_and_play_add(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    import app.ui.main_window as mw_mod
    from app.ui.auto_align_dialog import AutoAlignDialog

    sr = 44100
    master, minus = _synth_realistic_song(10.0, sr=sr, seed=88)
    p_m = tmp_path / "master.wav"
    p_i = tmp_path / "user_mmo.wav"
    p_ai = tmp_path / "ai_inst.wav"
    sf.write(str(p_m), master, sr, subtype="PCM_16")
    sf.write(str(p_i), minus[int(0.350 * sr) :, :], sr, subtype="PCM_16")
    sf.write(str(p_ai), minus * 0.5, sr, subtype="PCM_16")

    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.import_media_file(str(p_m), background=False)
        # Start playback before adding A2 -> adding A2 while playing must start mixer immediately
        win._toggle_play()
        t2 = win.add_audio_track_from_file(str(p_i), role="minus_one", enabled=True, offset_ms=350, background=False)
        assert t2 == "A2"
        assert win._use_multitrack_mixer is True
        assert win._audio_mixer.is_playing() is True
        win._toggle_play()

        # Verify timeline waveform bucket preservation when wav_path transitions from None -> wav
        win.timeline_widget.audio_tracks[1]["buckets"] = [(-0.5, 0.5, 0.25)] * 10
        win.timeline_widget.audio_tracks[1]["wav_path"] = None
        tracks_copy = [dict(t) for t in win.project["audio_tracks"]]
        tracks_copy[1].pop("buckets", None)
        win.timeline_widget.set_audio_tracks(tracks_copy)
        assert len(win.timeline_widget.audio_tracks[1]["buckets"]) == 10

        # Set exact sample offset and simulate AI forced alignment project replacement
        win.project["audio_tracks"][1]["offset_samples_44100"] = 15435
        ai_proj = json.loads(karaoke_pybridge.default_project_json())
        ai_proj["audio_path"] = str(p_m)
        ai_proj["source_media_path"] = str(p_m)
        ai_proj["instrumental_audio_path"] = str(p_ai)
        ai_proj["duration_ms"] = 10000
        win._preserve_audio_tracks_on_ai_replace(win.project, ai_proj)
        win.project = ai_proj
        win._upsert_secondary_stem_track(str(p_ai), role="ai_instrumental", name="Minus-One (AI)", enabled=False, background=False)
        win._sync_audio_tracks_to_timeline_and_mixer()

        # User's MMO A2 MUST survive with its aligned offset and role="minus_one"
        assert len(win.project["audio_tracks"]) == 3
        a2 = next(t for t in win.project["audio_tracks"] if t["track_id"] == "A2")
        a3 = next(t for t in win.project["audio_tracks"] if t["role"] == "ai_instrumental")
        assert a2["role"] == "minus_one"
        assert a2["offset_ms"] == 350
        assert a2["offset_samples_44100"] == 15435
        assert a3["enabled"] is False

        # Dual export must select user's real MMO A2, not Minus-One (AI) A3
        mode = win._build_composite_mode_dict(win.project, str(tmp_path / "out.mp4"), container="mp4", codec="h264")
        assert len(mode["audio_streams"]) == 2
        assert Path(mode["audio_streams"][1]["path"]) == p_i
        assert mode["audio_streams"][1]["offset_samples_44100"] == 15435

        # AutoAlignDialog must default target to user MMO A2, skipping ai_instrumental
        dlg = AutoAlignDialog(win.project["audio_tracks"], ui_lang="en")
        try:
            assert dlg.combo_target.currentData() == "A2"
        finally:
            dlg.close()
    finally:
        win.close()


def test_real_assets_full_audio_alignment_and_export_pipeline(tmp_path: Path) -> None:
    import subprocess
    from ai_worker.media_io import ensure_processable_wav
    from ai_worker.platform_utils import resolve_binary

    project_root = Path(__file__).resolve().parent.parent
    ref = project_root / "test assets" / "新年快乐多一点_Master MV (Clean).mp4"
    tgt = project_root / "test assets" / "新年快樂多一點（MMO）.wav"
    if not (ref.is_file() and tgt.is_file()):
        pytest.skip("Real test assets not present")

    res = align_audio_tracks(ref, tgt, AudioAlignOptions())
    assert 152076 <= res.offset_samples_at_44100 <= 152080, (
        f"unexpected sample lag: {res.offset_samples_at_44100} ({res.offset_ms} ms)"
    )
    assert abs(res.offset_ms - 3448.481) <= 0.10
    assert res.confidence >= 0.90
    assert res.overlap_corr_44k is not None and res.overlap_corr_44k >= 0.99
    assert res.cancel_db is not None and res.cancel_db <= -14.0

    # Verify MultiTrackAudioEngine 44.1kHz sample-exact mixing + phase cancellation
    ref_wav = ensure_processable_wav(ref)
    eng = MultiTrackAudioEngine()
    eng.set_track("A1", str(ref_wav), offset_ms=0, enabled=True)
    eng.set_track(
        "A2",
        str(tgt),
        offset_ms=res.offset_ms_int,
        offset_samples_44100=res.offset_samples_at_44100,
        enabled=True,
        invert_phase=False,
    )
    t_samp = int(235.0 * MIXER_SAMPLE_RATE)
    blk_sum = eng.mix_block(t_samp, 44100)
    eng.update_track_params("A2", invert_phase=True)
    blk_cancel = eng.mix_block(t_samp, 44100)
    eng.update_track_params("A1", enabled=False)
    eng.update_track_params("A2", invert_phase=False)
    blk_a2 = eng.mix_block(t_samp, 44100)
    eng.update_track_params("A1", enabled=True)
    eng.update_track_params("A2", enabled=False)
    blk_a1 = eng.mix_block(t_samp, 44100)

    corr_l = float(np.corrcoef(blk_a1[:, 0], blk_a2[:, 0])[0, 1])
    corr_r = float(np.corrcoef(blk_a1[:, 1], blk_a2[:, 1])[0, 1])
    assert corr_l >= 0.99 and corr_r >= 0.99, f"mixer corr too low: L={corr_l}, R={corr_r}"
    cancel_db = 20.0 * float(np.log10(np.sqrt(np.mean(blk_cancel ** 2)) / np.sqrt(np.mean(blk_a1 ** 2))))
    assert cancel_db <= -14.0, f"mixer cancellation insufficient: {cancel_db:.2f} dB"

    # Verify FFmpeg sample-exact export produces >= 0.99 correlation with Master WAV
    mode = {
        "mode": "composite_video",
        "output_path": str(tmp_path / "out.mp4"),
        "background_path": None,
        "is_background_image": False,
        "original_audio_path": str(ref_wav),
        "instrumental_audio_path": str(tgt),
        "instrumental_offset_ms": res.offset_ms_int,
        "audio_streams": [
            {"path": str(ref_wav), "title": "Original", "offset_ms": 0, "offset_samples_44100": None, "volume": 1.0, "invert_phase": False},
            {"path": str(tgt), "title": "Instrumental", "offset_ms": res.offset_ms_int, "offset_samples_44100": res.offset_samples_at_44100, "volume": 1.0, "invert_phase": False},
        ],
        "container": "mp4",
        "video_codec": "h264",
    }
    ff_args = karaoke_pybridge.build_ffmpeg_export_args(
        "windows_cpu", json.dumps(mode), 1920, 1080, 60, False, False
    )
    fc = ff_args[ff_args.index("-filter_complex") + 1]
    assert f"aresample=44100,adelay={res.offset_samples_at_44100}S|{res.offset_samples_at_44100}S" in fc

    ffmpeg = resolve_binary("ffmpeg") or "ffmpeg"
    exported_wav = tmp_path / "exported_mmo.wav"
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(tgt),
            "-filter_complex",
            f"[0:a]aformat=channel_layouts=stereo,aresample=44100,adelay={res.offset_samples_at_44100}S|{res.offset_samples_at_44100}S[aout]",
            "-map", "[aout]", "-t", "12", str(exported_wav),
        ],
        check=True,
    )
    dr, _ = sf.read(str(ref_wav), start=5 * 44100, stop=12 * 44100, always_2d=True, dtype="float32")
    dm, _ = sf.read(str(exported_wav), start=5 * 44100, stop=12 * 44100, always_2d=True, dtype="float32")
    assert float(np.corrcoef(dr[:, 0], dm[:, 0])[0, 1]) >= 0.99
    assert float(np.corrcoef(dr[:, 1], dm[:, 1])[0, 1]) >= 0.99


def test_open_auto_align_dialog_modal_apply_updates_timeline_and_mixer(tmp_path: Path) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    import app.ui.main_window as mw_mod
    from app.ui.auto_align_dialog import AutoAlignDialog

    sr = 44100
    master, minus = _synth_realistic_song(12.0, sr=sr, seed=105)
    cut = int(round(0.485 * sr))
    p_m = tmp_path / "master.wav"
    p_i = tmp_path / "mmo.wav"
    sf.write(str(p_m), master, sr, subtype="PCM_16")
    sf.write(str(p_i), minus[cut:, :], sr, subtype="PCM_16")

    app = QApplication.instance() or QApplication([])
    win = mw_mod.KaraokeStudioWindow()
    try:
        win._prompt_save_on_close = False
        win.import_media_file(str(p_m), background=False)
        win.add_audio_track_from_file(str(p_i), role="minus_one", enabled=True, offset_ms=0, background=False)

        state = {"started": False, "applied": False}

        def _drive_modal() -> None:
            for w in app.topLevelWidgets():
                if isinstance(w, AutoAlignDialog) and w.isVisible():
                    if not state["started"]:
                        state["started"] = True
                        w.btn_analyze.click()
                    elif not state["applied"] and w.btn_apply.isEnabled():
                        state["applied"] = True
                        w.btn_apply.click()

        timer = QTimer()
        timer.timeout.connect(_drive_modal)
        timer.start(40)
        try:
            win._open_auto_align_dialog()
        finally:
            timer.stop()
        app.processEvents()

        assert state["applied"] is True
        a2_proj = win.project["audio_tracks"][1]
        a2_tl = win.timeline_widget.audio_tracks[1]
        assert abs(a2_proj["offset_ms"] - 485) <= 2
        assert abs(a2_proj["offset_samples_44100"] - cut) <= 2
        assert a2_tl["offset_ms"] == a2_proj["offset_ms"]
        assert a2_tl["offset_samples_44100"] == a2_proj["offset_samples_44100"]
        assert win._audio_mixer._tracks["A2"].offset_samples == a2_proj["offset_samples_44100"]
        assert win.sp_track_offset.value() == a2_proj["offset_ms"]
    finally:
        win.close()
