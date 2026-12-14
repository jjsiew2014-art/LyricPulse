from __future__ import annotations

import json
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import karaoke_pybridge
from ai_worker.g2p_polyglot import tokenize_and_g2p
from ai_worker.hardware_probe import detect_hardware
from ai_worker.model_manager import ModelManager
from ai_worker.pipeline import KaraokeAIPipeline
from app.controllers.tap_to_sync import TapToSyncController


def _synthesize_test_song(path: Path, sr: int = 16000, duration_s: float = 7.5) -> None:
    """
    Synthesizes a stereo song mix:
    - Center-panned harmonic vocal-like formants (active at 0.3s..1.8s, 2.3s..3.8s, 4.3s..6.8s)
      with a sustained vowel tail on the last phrase
    - Wide stereo accompaniment (left/right out-of-phase bass + hi-hat pulse)
    """
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    vocal = np.zeros_like(t)

    # Phrase envelopes simulating sung syllables + sustained final vowel
    phrases = [
        (0.30, 1.70, 260.0),
        (2.20, 3.60, 330.0),
        (4.20, 6.70, 294.0),  # long sustained tail
    ]
    for s_sec, e_sec, f0 in phrases:
        mask = (t >= s_sec) & (t <= e_sec)
        local_t = t[mask] - s_sec
        env = np.maximum(0.0, np.sin(np.pi * np.clip(local_t / (e_sec - s_sec), 0.0, 1.0))) ** 0.35
        # Syllabic amplitude modulation for onset flux peaks
        syl_mod = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 3.2 * local_t))
        harm = (
            0.55 * np.sin(2 * np.pi * f0 * local_t)
            + 0.30 * np.sin(2 * np.pi * (f0 * 2.0) * local_t)
            + 0.15 * np.sin(2 * np.pi * (f0 * 3.0) * local_t)
        )
        vocal[mask] += (0.45 * env * syl_mod * harm).astype(np.float32)

    # Stereo accompaniment (panned wide)
    accomp_base = 0.12 * np.sin(2 * np.pi * 90.0 * t) + 0.05 * np.sin(2 * np.pi * 520.0 * t)
    left = vocal + accomp_base
    right = vocal - accomp_base
    stereo = np.stack([left, right], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_16")


def test_rust_sqlite_wal_project_and_undo_redo(tmp_path: Path) -> None:
    db_file = tmp_path / "song.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(db_file))
    proj = json.loads(karaoke_pybridge.default_project_json())
    proj["title"] = "测试歌曲"
    proj["lines"] = [
        {
            "line_id": "L001",
            "role": "male",
            "layout_slot": "upper_left",
            "start_ms": 1000,
            "end_ms": 2200,
            "pre_roll_ms": 1000,
            "post_roll_ms": 400,
            "countdown_dots": True,
            "translation_text": "Hello world",
            "tokens": [
                {
                    "token_id": "T001",
                    "text": "今",
                    "ruby": "gam1",
                    "lang": "yue",
                    "start_ms": 1000,
                    "end_ms": 1600,
                    "confidence": 0.92,
                    "status": "verified",
                    "review_reason": None,
                    "sub_curves": [],
                },
                {
                    "token_id": "T002",
                    "text": "天",
                    "ruby": "tin1",
                    "lang": "yue",
                    "start_ms": 1600,
                    "end_ms": 2200,
                    "confidence": 0.65,
                    "status": "needs_review",
                    "review_reason": "sustained_vowel",
                    "sub_curves": [],
                },
            ],
        }
    ]

    db.save_project(json.dumps(proj), "initial", True)
    assert db_file.exists()

    # Magnetic legato boundary drag
    edited = json.loads(db.legato_drag_boundary("L001", "T001", "T002", 1780))
    assert edited["lines"][0]["tokens"][0]["end_ms"] == 1780
    assert edited["lines"][0]["tokens"][1]["start_ms"] == 1780
    assert db.can_undo()

    # Single-char melisma split into sub_curves
    split_proj = json.loads(db.split_token("L001", "T002", 1950))
    assert len(split_proj["lines"][0]["tokens"][1]["sub_curves"]) == 2

    # Undo & Redo roundtrip
    undone = json.loads(db.undo())
    assert undone["lines"][0]["tokens"][1]["sub_curves"] == []
    undone2 = json.loads(db.undo())
    assert undone2["lines"][0]["tokens"][0]["end_ms"] == 1600
    assert db.can_redo()
    redone = json.loads(db.redo())
    assert redone["lines"][0]["tokens"][0]["end_ms"] == 1780


def test_polyglot_g2p_zero_mutation_and_ruby() -> None:
    samples = [
        "今天我寒夜裡看雪飄過，",          # Mandarin / CJK
        "唔好咁樣放棄佢嘅夢想！",          # Cantonese with Jyutping markers
        "Aku cinta padamu selamanya",     # Malay
        "Oh I love you forever!",         # English
        "今夜 I miss 嘅 cinta 心",         # Mixed 4-way code-switching
    ]
    for line in samples:
        toks = tokenize_and_g2p(line)
        reconstructed = "".join(t.text for t in toks)
        assert reconstructed == line, f"Exact text mutated: {reconstructed!r} != {line!r}"

    cantonese_toks = tokenize_and_g2p("唔好咁樣睇佢")
    assert all(t.lang == "yue" for t in cantonese_toks)
    assert cantonese_toks[0].ruby == "m4"

    malay_toks = tokenize_and_g2p("Aku cinta hati kamu")
    assert all(t.lang == "ms" for t in malay_toks)

    mandarin_toks = tokenize_and_g2p("海阔天空")
    assert all(t.lang == "zh" and t.ruby for t in mandarin_toks)


def test_ai_pipeline_default_vocal_sep_and_zero_mutation(tmp_path: Path) -> None:
    audio_path = tmp_path / "test_song.wav"
    _synthesize_test_song(audio_path)

    raw_lyrics = (
        "[男] 今天我寒夜裡看雪飄過\n"
        "[女] 唔好咁樣 I love you\n"
        "[合] Aku cinta padamu 天空"
    )
    expected_lines = [
        "今天我寒夜裡看雪飄過",
        "唔好咁樣 I love you",
        "Aku cinta padamu 天空",
    ]

    pipeline = KaraokeAIPipeline(models_dir=tmp_path / "models")
    project = pipeline.process_song(
        audio_path=audio_path,
        lyrics_text=raw_lyrics,
        cache_dir=tmp_path / "cache",
        title="Test Multi-Lang Duet",
        artist="Tester",
        enable_vocal_separation=True,
        enable_tail_extension=True,
        translations=["Watching snow drift tonight", "Don't give up", "I love you forever"],
    )

    assert Path(project["vocal_stem_path"]).exists()
    assert Path(project["instrumental_audio_path"]).exists()
    assert len(project["lines"]) == 3
    assert [l["role"] for l in project["lines"]] == ["male", "female", "chorus"]

    # Strict 100% original text preservation check + monotonic timestamp invariants
    prev_end = 0
    for line_obj, expected_text in zip(project["lines"], expected_lines):
        reconstructed = "".join(t["text"] for t in line_obj["tokens"])
        assert reconstructed == expected_text
        for tok in line_obj["tokens"]:
            assert 0 <= tok["start_ms"] < tok["end_ms"]
            assert tok["start_ms"] >= prev_end or tok["start_ms"] >= line_obj["start_ms"]
            assert 0.0 <= tok["confidence"] <= 1.0
            assert tok["status"] in ("verified", "needs_review", "low_confidence")
        prev_end = line_obj["end_ms"]


def test_tap_to_sync_slow_motion_and_model_manager_offline(tmp_path: Path) -> None:
    # 1. Slow-motion Tap-to-Sync (0.5x)
    tap = TapToSyncController()
    tap.set_speed_rate(0.5)
    lines = [
        {
            "line_id": "L001",
            "start_ms": 0,
            "end_ms": 0,
            "tokens": [
                {"token_id": "T1", "text": "海", "start_ms": 0, "end_ms": 100, "confidence": 0.5, "status": "low_confidence", "sub_curves": []},
                {"token_id": "T2", "text": "阔", "start_ms": 100, "end_ms": 200, "confidence": 0.5, "status": "low_confidence", "sub_curves": []},
            ],
        }
    ]
    tap.start_session(0, 0)
    tap.tap_down(1000, lines)
    tap.tap_up(1450, lines)
    tap.tap_down(1500, lines)
    tap.tap_up(2200, lines)

    assert lines[0]["tokens"][0]["start_ms"] == 1000
    # Magnetic legato snapped previous token end to 1500 when tapped within 220ms
    assert lines[0]["tokens"][0]["end_ms"] == 1500
    assert lines[0]["tokens"][1]["status"] == "verified"
    assert not tap.state.active

    # 2. Built-in Model Manager Offline Bundle Import
    mm = ModelManager(models_dir=tmp_path / "registry")
    bundle_zip = tmp_path / "sofa_offline_bundle.zip"
    with zipfile.ZipFile(bundle_zip, "w") as zf:
        zf.writestr("model.onnx", b"FAKE_ONNX_HEADER_FOR_OFFLINE_IMPORT_TEST")

    mm.import_offline_model_bundle(bundle_zip, "sofa-singing-aligner")
    assert mm.is_installed("sofa-singing-aligner")
    assert mm.get_entry_file("sofa-singing-aligner").exists()


def test_ass_srt_elrc_and_real_ffmpeg_video_exports(tmp_path: Path) -> None:
    audio_path = tmp_path / "song_orig.wav"
    _synthesize_test_song(audio_path, duration_s=2.0)

    pipeline = KaraokeAIPipeline(models_dir=tmp_path / "models")
    project = pipeline.process_song(
        audio_path=audio_path,
        lyrics_text="[男] 海阔天空\n[女] 唔好放弃",
        cache_dir=tmp_path / "cache",
        title="海阔天空",
        artist="Beyond",
        translations=["Boundless oceans", "Never give up"],
    )
    # Force a long intro gap on line 0 so countdown dots trigger in ASS
    project["lines"][0]["start_ms"] = 4500
    project["lines"][0]["tokens"][0]["start_ms"] = 4500
    project["lines"][0]["tokens"][0]["end_ms"] = 4900
    project["lines"][0]["tokens"][1]["start_ms"] = 4900
    project["lines"][0]["tokens"][1]["end_ms"] = 5300
    project["lines"][0]["tokens"][2]["start_ms"] = 5300
    project["lines"][0]["tokens"][2]["end_ms"] = 5600
    project["lines"][0]["tokens"][3]["start_ms"] = 5600
    project["lines"][0]["tokens"][3]["end_ms"] = 6000
    project["lines"][0]["end_ms"] = 6000
    project["duration_ms"] = 1200

    # 1. Verify ASS / SRT / ELRC compilation
    ass_str = karaoke_pybridge.compile_ass(json.dumps(project))
    assert "KTV_Male" in ass_str
    assert "KTV_Female" in ass_str
    assert "KTV_Ruby" in ass_str
    assert "KTV_Translation" in ass_str
    assert "KTV_Countdown" in ass_str
    assert "\\kf" in ass_str
    assert "● ● ● ●" in ass_str

    srt_str = karaoke_pybridge.compile_srt(json.dumps(project))
    assert "海阔天空" in srt_str
    assert "Boundless oceans" in srt_str

    elrc_str = karaoke_pybridge.compile_elrc(json.dumps(project))
    assert "[ti:海阔天空]" in elrc_str
    assert "<" in elrc_str

    # 2. Verify PySide6 GUI & VideoRenderPipeline in offscreen mode
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.ui.karaoke_preview_widget import VideoRenderPipeline
    from app.ui.main_window import KaraokeStudioWindow

    app = QApplication.instance() or QApplication([])
    win = KaraokeStudioWindow()
    assert win.windowTitle().startswith("LyricPulse")
    win.close()

    # Keep render fast in test using 640x360 @ 15fps for 1.0 second
    project["duration_ms"] = 1000
    project["style_preset"]["video_width"] = 640
    project["style_preset"]["video_height"] = 360
    project["style_preset"]["fps"] = 15

    exporter = VideoRenderPipeline()

    # Verify WYSIWYG RGBA frame actually renders transparent background + opaque glyphs
    frame_img = exporter.renderer.render_rgba_image(project, 4950, 640, 360)
    assert frame_img.pixelColor(0, 0).alpha() == 0
    raw_alpha = bytes(frame_img.constBits())[3::4]
    assert max(raw_alpha) > 200

    # Export A: Transparent ProRes 4444 MOV
    mov_out = tmp_path / "overlay_alpha.mov"
    exporter.export_video(
        project,
        {"mode": "transparent_pro_res_mov", "output_path": str(mov_out)},
        width=640,
        height=360,
        fps=15,
        duration_ms_override=1000,
    )
    assert mov_out.exists() and mov_out.stat().st_size > 1000
    probe_mov = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt", "-of", "json", str(mov_out)],
        text=True,
    )
    mov_info = json.loads(probe_mov)
    assert mov_info["streams"][0]["codec_name"] == "prores"
    assert "a" in mov_info["streams"][0]["pix_fmt"]  # alpha channel verified

    # Export B: Direct Composite Background + Dual Audio (Original + Instrumental) MP4
    bg_png = tmp_path / "bg.png"
    from PySide6.QtGui import QColor, QImage

    bg_img = QImage(640, 360, QImage.Format.Format_RGB888)
    bg_img.fill(QColor("#1E1B4B"))
    bg_img.save(str(bg_png))

    mp4_out = tmp_path / "final_ktv_dual_audio.mp4"
    exporter.export_video(
        project,
        {
            "mode": "composite_video",
            "output_path": str(mp4_out),
            "background_path": str(bg_png),
            "is_background_image": True,
            "original_audio_path": str(audio_path),
            "instrumental_audio_path": project["instrumental_audio_path"],
            "container": "mp4",
        },
        width=640,
        height=360,
        fps=15,
        duration_ms_override=1000,
    )
    assert mp4_out.exists() and mp4_out.stat().st_size > 2000
    probe_mp4 = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name", "-of", "json", str(mp4_out)],
        text=True,
    )
    mp4_streams = json.loads(probe_mp4)["streams"]
    video_streams = [s for s in mp4_streams if s["codec_type"] == "video"]
    audio_streams = [s for s in mp4_streams if s["codec_type"] == "audio"]
    assert len(video_streams) == 1 and video_streams[0]["codec_name"] == "h264"
    assert len(audio_streams) == 2  # Original + Instrumental dual tracks verified!
