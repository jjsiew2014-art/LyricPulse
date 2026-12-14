from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

import karaoke_pybridge
from app.presets import CustomPresetStore
from app.project_pack import export_kpack, import_kpack


def _synth_vocal_song(path: Path, sr: int = 16000, duration_s: float = 2.6) -> None:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    sig = np.zeros_like(t)
    mask = (t >= 0.4) & (t <= 2.1)
    lt = t[mask] - 0.4
    env = np.maximum(0.0, np.sin(np.pi * np.clip(lt / 1.7, 0.0, 1.0))) ** 0.4
    sig[mask] = (
        0.45
        * env
        * (0.65 * np.sin(2.0 * np.pi * 280.0 * lt) + 0.35 * np.sin(2.0 * np.pi * 560.0 * lt))
    ).astype(np.float32)
    sf.write(str(path), sig, sr, subtype="PCM_16")


def _sample_phase3_project(duration_ms: int = 2400) -> dict:
    proj = json.loads(karaoke_pybridge.default_project_json())
    proj["title"] = "Phase 3 Effect Showcase"
    proj["artist"] = "LyricPulse"
    proj["duration_ms"] = duration_ms
    proj["style_preset"]["video_width"] = 640
    proj["style_preset"]["video_height"] = 360
    proj["style_preset"]["fps"] = 15
    proj["style_preset"]["font_size"] = 36
    proj["style_preset"]["safe_margin_h"] = 32
    proj["style_preset"]["safe_margin_v"] = 24
    proj["style_preset"]["glow_radius"] = 10.0
    proj["style_preset"]["inner_stroke_width"] = 2.0
    proj["style_preset"]["inner_stroke_color"] = "#FFFFFF"
    proj["style_preset"]["wipe_style"] = "bounce_pop"
    proj["style_preset"]["particle_sparkles"] = True
    proj["style_preset"]["safe_title_guide"] = True
    proj["lines"] = [
        {
            "line_id": "L001",
            "role": "male",
            "layout_slot": "upper_left",
            "start_ms": 800,
            "end_ms": 2000,
            "pre_roll_ms": 200,
            "post_roll_ms": 200,
            "countdown_dots": False,
            "translation_text": "Bright starlight",
            "tokens": [
                {
                    "token_id": "T001",
                    "text": "星",
                    "ruby": "sing1",
                    "lang": "yue",
                    "start_ms": 800,
                    "end_ms": 1400,
                    "confidence": 0.96,
                    "status": "verified",
                    "review_reason": None,
                    "sub_curves": [],
                },
                {
                    "token_id": "T002",
                    "text": "光",
                    "ruby": "gwong1",
                    "lang": "yue",
                    "start_ms": 1400,
                    "end_ms": 2000,
                    "confidence": 0.62,
                    "status": "needs_review",
                    "review_reason": "sustained_vowel",
                    "sub_curves": [],
                },
            ],
        }
    ]
    return proj


def test_phase3_ass_multi_layer_glow_inner_stroke_and_wipe_styles() -> None:
    proj = _sample_phase3_project()

    proj["style_preset"]["wipe_style"] = "feathered_wipe"
    ass_feathered = karaoke_pybridge.compile_ass(json.dumps(proj))
    assert "Style: KTV_Glow" in ass_feathered
    assert "Style: KTV_InnerStroke" in ass_feathered
    assert "\\blur5.5" in ass_feathered
    assert "{\\kf60}星" in ass_feathered

    proj["style_preset"]["wipe_style"] = "hard_clip"
    ass_hard = karaoke_pybridge.compile_ass(json.dumps(proj))
    assert "{\\k60}星" in ass_hard

    proj["style_preset"]["wipe_style"] = "outline_sweep"
    ass_outline = karaoke_pybridge.compile_ass(json.dumps(proj))
    assert "{\\ko60}星" in ass_outline

    proj["style_preset"]["wipe_style"] = "bounce_pop"
    ass_bounce = karaoke_pybridge.compile_ass(json.dumps(proj))
    assert "{\\kf60}星" in ass_bounce


def test_phase3_ffmpeg_matrix_and_splice_rgba_band() -> None:
    mac_hevc_alpha = karaoke_pybridge.build_ffmpeg_export_args(
        "macos_apple_silicon",
        json.dumps({"mode": "transparent_hevc_alpha_mov", "output_path": "alpha.mov"}),
        1920,
        1080,
        60,
        False,
        True,
    )
    assert "hevc_videotoolbox" in mac_hevc_alpha
    assert "0.75" in mac_hevc_alpha

    win_qtrle = karaoke_pybridge.build_ffmpeg_export_args(
        "windows_cpu",
        json.dumps({"mode": "transparent_qtrle_mov", "output_path": "qtrle.mov"}),
        1280,
        720,
        30,
        False,
        False,
    )
    assert "qtrle" in win_qtrle

    win_nvenc_hevc = karaoke_pybridge.build_ffmpeg_export_args(
        "windows_nvidia",
        json.dumps(
            {
                "mode": "composite_video",
                "output_path": "mv.mkv",
                "background_path": None,
                "is_background_image": False,
                "original_audio_path": "orig.wav",
                "instrumental_audio_path": "inst.wav",
                "container": "mkv",
                "video_codec": "hevc",
            }
        ),
        1920,
        1080,
        60,
        True,
        False,
    )
    assert "hevc_nvenc" in win_nvenc_hevc
    assert "title=Instrumental" in win_nvenc_hevc

    band = bytes([42, 128, 255, 220]) * (8 * 3)  # 8x3 RGBA pixels
    full = karaoke_pybridge.splice_rgba_band(8, 10, 4, band)
    assert len(full) == 8 * 10 * 4
    row_bytes = 8 * 4
    assert full[: 4 * row_bytes] == b"\x00" * (4 * row_bytes)
    assert full[4 * row_bytes : 7 * row_bytes] == band
    assert full[7 * row_bytes :] == b"\x00" * (3 * row_bytes)


def test_phase3_advanced_renderer_and_sparse_dirty_rect_video_export(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QColor, QImage, QPainter
    from PySide6.QtWidgets import QApplication
    from app.ui.karaoke_preview_widget import KaraokeFrameRenderer, VideoRenderPipeline

    _app = QApplication.instance() or QApplication([])
    proj = _sample_phase3_project(duration_ms=2400)
    proj["style_preset"].setdefault("indicator", {})["enabled"] = False
    proj["style_preset"].setdefault("timing", {}).update({"pre_roll_ms": 200, "post_roll_ms": 200, "offset_ms": 0})
    renderer = KaraokeFrameRenderer()

    band_y, band_h = renderer.compute_subtitle_band(proj, 640, 360)
    assert 0 <= band_y < 360
    assert 20 <= band_h < 340

    # Render mid-sweep frame with bounce_pop + dual stroke + star sparkles
    frame_img = renderer.render_rgba_image(proj, 1100, 640, 360)
    assert frame_img.pixelColor(0, 0).alpha() == 0
    raw = bytes(frame_img.constBits()[: frame_img.sizeInBytes()])
    assert max(raw[3::4]) > 200
    # Verify actual rendered alpha pixels stay strictly inside the computed sparse band (zero clipping)
    row_stride = 640 * 4
    active_ys = [
        y for y in range(360)
        if any(raw[y * row_stride + 3 : (y + 1) * row_stride : 4])
    ]
    assert active_ys and band_y <= active_ys[0] and active_ys[-1] < band_y + band_h

    # Preview widget draws safe guide when draw_guides=True
    guide_img = QImage(640, 360, QImage.Format.Format_RGBA8888)
    guide_img.fill(0)
    p = QPainter(guide_img)
    renderer.render_to_painter(p, proj, 1100, 640, 360, draw_guides=True)
    p.end()
    assert guide_img.pixelColor(32, 24).alpha() > 0

    # Sparse dirty-rect ProRes 4444 MOV export across empty intro + active lyrics
    mov_out = tmp_path / "phase3_sparse_alpha.mov"
    exporter = VideoRenderPipeline()
    exporter.export_video(
        proj,
        {"mode": "transparent_pro_res_mov", "output_path": str(mov_out)},
        width=640,
        height=360,
        fps=15,
        duration_ms_override=1600,
    )
    assert mov_out.exists() and mov_out.stat().st_size > 1000
    assert exporter.last_export_stats["zero_copy_empty_frames"] > 0
    assert exporter.last_export_stats["rendered_dirty_bands"] > 0
    assert exporter.last_export_stats["dirty_band_h"] < 360

    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt", "-of", "json", str(mov_out)],
            text=True,
        )
    )
    assert probe["streams"][0]["codec_name"] == "prores"
    assert "a" in probe["streams"][0]["pix_fmt"]


def test_phase3_custom_preset_store_and_kpack_roundtrip(tmp_path: Path) -> None:
    store_file = tmp_path / "presets.json"
    store = CustomPresetStore(store_path=store_file)

    proj = _sample_phase3_project()
    proj["style_preset"]["sung_color"] = "#10B981"
    saved = store.save_preset(proj["style_preset"], "翡翠霓虹定制")
    assert saved["preset_id"].startswith("custom_")
    assert saved["preset_id"] in store.list_all()

    kstyle_path = tmp_path / "emerald.kstyle.json"
    store.export_template(saved, kstyle_path)
    assert kstyle_path.exists()

    store2 = CustomPresetStore(store_path=tmp_path / "presets2.json")
    imported_tpl = store2.import_template(kstyle_path, persist=True)
    assert imported_tpl["sung_color"] == "#10B981"
    assert imported_tpl["wipe_style"] == "bounce_pop"

    # Build real audio + background image + SQLite WAL .kproj and export to .kpack
    wav_path = tmp_path / "song.wav"
    _synth_vocal_song(wav_path)
    from PySide6.QtGui import QColor, QImage

    bg_path = tmp_path / "cover.png"
    bg_img = QImage(320, 180, QImage.Format.Format_RGB888)
    bg_img.fill(QColor("#0F172A"))
    bg_img.save(str(bg_path))

    proj["audio_path"] = str(wav_path)
    proj["background_media_path"] = str(bg_path)
    kproj_path = tmp_path / "source.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(kproj_path))
    db.save_project(json.dumps(proj), "kpack_ready", False)

    kpack_path = tmp_path / "bundle.kpack"
    export_kpack(proj, kpack_path, db_path=kproj_path)
    assert kpack_path.exists()

    extract_dir = tmp_path / "extracted_song"
    relinked = import_kpack(kpack_path, extract_dir)
    assert Path(relinked["audio_path"]).parent.parent == extract_dir.resolve()
    assert Path(relinked["audio_path"]).exists()
    assert Path(relinked["background_media_path"]).exists()
    restored_db = karaoke_pybridge.PyProjectDatabase(str(extract_dir / "project.kproj"))
    loaded = json.loads(restored_db.load_project())
    assert loaded["title"] == "Phase 3 Effect Showcase"
    assert loaded["style_preset"]["inner_stroke_width"] == 2.0


# Note: test_phase3_batch_triage_editor_approval_and_multi_format_export was retired
# after the right-panel batch UI workflow was removed from KaraokeStudioWindow.
