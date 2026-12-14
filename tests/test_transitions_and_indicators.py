from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

import karaoke_pybridge
from app.i18n import TRANSLATIONS, tr
from app.presets import (
    BUILTIN_STYLE_PRESETS,
    DEFAULT_INDICATOR_STYLE,
    INDICATOR_QUICK_PRESETS,
    normalize_style_preset,
)
from app.ui.karaoke_preview_widget import KaraokeFrameRenderer
from app.ui.main_window import KaraokeStudioWindow


def _ensure_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _make_two_line_project() -> dict:
    proj = json.loads(karaoke_pybridge.default_project_json())
    proj["duration_ms"] = 18000
    proj["bpm"] = 120.0
    proj["style_preset"]["timing"] = {
        "pre_roll_ms": 1200,
        "post_roll_ms": 400,
        "offset_ms": 0,
    }
    proj["lines"] = [
        {
            "line_id": "L001",
            "role": "default",
            "layout_slot": "auto",
            "start_ms": 5000,
            "end_ms": 7000,
            "pre_roll_ms": 1200,
            "post_roll_ms": 400,
            "countdown_dots": True,
            "translation_text": None,
            "tokens": [
                {
                    "token_id": "T001",
                    "text": "海",
                    "ruby": None,
                    "lang": "zh",
                    "start_ms": 5000,
                    "end_ms": 6000,
                    "confidence": 1.0,
                    "status": "verified",
                    "review_reason": None,
                    "sub_curves": [],
                },
                {
                    "token_id": "T002",
                    "text": "阔",
                    "ruby": None,
                    "lang": "zh",
                    "start_ms": 6000,
                    "end_ms": 7000,
                    "confidence": 1.0,
                    "status": "verified",
                    "review_reason": None,
                    "sub_curves": [],
                },
            ],
        },
        {
            "line_id": "L002",
            "role": "male",
            "layout_slot": "auto",
            "start_ms": 13000,
            "end_ms": 15000,
            "pre_roll_ms": 1000,
            "post_roll_ms": 400,
            "countdown_dots": True,
            "translation_text": None,
            "tokens": [
                {
                    "token_id": "T003",
                    "text": "天",
                    "ruby": None,
                    "lang": "zh",
                    "start_ms": 13000,
                    "end_ms": 14000,
                    "confidence": 1.0,
                    "status": "verified",
                    "review_reason": None,
                    "sub_curves": [],
                },
                {
                    "token_id": "T004",
                    "text": "空",
                    "ruby": None,
                    "lang": "zh",
                    "start_ms": 14000,
                    "end_ms": 15000,
                    "confidence": 1.0,
                    "status": "verified",
                    "review_reason": None,
                    "sub_curves": [],
                },
            ],
        },
    ]
    return proj


def _img_nonzero_alpha(img) -> int:
    buf = img.constBits()
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((img.height(), img.bytesPerLine()))[:, : img.width() * 4]
    alpha = arr.reshape((img.height(), img.width(), 4))[:, :, 3]
    return int(np.count_nonzero(alpha > 10))


def _img_arr(img) -> np.ndarray:
    buf = img.constBits()
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((img.height(), img.bytesPerLine()))[:, : img.width() * 4]
    return arr.reshape((img.height(), img.width(), 4)).copy()


def test_default_preset_and_transition_effects_render() -> None:
    _ensure_app()
    proj = _make_two_line_project()
    st = normalize_style_preset(proj["style_preset"])
    assert st["transition"]["in_effect"]["effect_type"] == "fade"
    assert st["transition"]["in_effect"]["duration_ms"] == 350
    assert st["transition"]["out_effect"]["effect_type"] == "same_as_in"
    assert st["indicator"]["indicator_type"] == "dots"
    assert st["indicator"]["enabled"] is True

    renderer = KaraokeFrameRenderer()
    effects = (
        "none",
        "fade",
        "slide_up",
        "slide_down",
        "slide_left",
        "slide_right",
        "zoom_in",
        "zoom_out",
        "wipe_lr",
        "blur_focus",
    )
    for eff in effects:
        p = _make_two_line_project()
        p["style_preset"]["transition"] = {
            "enabled": True,
            "display_scope": "all_lines",
            "in_effect": {
                "enabled": True,
                "duration_ms": 400,
                "effect_type": eff,
                "blur_strength": 6.0 if eff == "blur_focus" else 2.5,
                "blur_direction": "horizontal",
                "letter_spacing_delta": 10.0 if eff == "blur_focus" else 0.0,
                "distance_px": 50.0,
                "scale_pct": 80.0,
                "easing": "ease_out_cubic",
            },
            "out_effect": {
                "enabled": True,
                "duration_ms": 400,
                "effect_type": "same_as_in",
            },
        }
        # Mid-entrance (d_start = 3800 -> time 3950) and steady singing (time 5400)
        img_in = renderer.render_rgba_image(p, 3950, 640, 360)
        img_mid = renderer.render_rgba_image(p, 5400, 640, 360)
        img_out = renderer.render_rgba_image(p, 7250, 640, 360)
        assert _img_nonzero_alpha(img_mid) > 100
        assert _img_nonzero_alpha(img_in) > 0
        if eff != "none":
            assert not np.array_equal(_img_arr(img_in), _img_arr(img_mid))
            assert not np.array_equal(_img_arr(img_out), _img_arr(img_mid))

    # display_scope = "first_line_only" skips transition on line 2
    p_scope = _make_two_line_project()
    p_scope["style_preset"]["transition"]["display_scope"] = "first_line_only"
    p_scope["style_preset"]["transition"]["in_effect"]["duration_ms"] = 500
    st_list = renderer.compute_active_lines(p_scope, 12100)  # L2 d_start = 12000
    assert len(st_list) == 1
    assert st_list[0].line_idx == 1
    assert st_list[0].transition_applies is False


def test_intro_indicators_all_types_window_and_new_paragraph() -> None:
    _ensure_app()
    renderer = KaraokeFrameRenderer()

    # 1. Indicator is visible at t=3200ms BEFORE L1 pre_roll_ms (3800ms) when duration is 4000ms!
    p = _make_two_line_project()
    p["style_preset"]["indicator"] = dict(INDICATOR_QUICK_PRESETS["volume_bars"])
    p["style_preset"]["indicator"]["duration_ms"] = 4000
    p["style_preset"]["indicator"]["beat_sync"] = False

    states_early = renderer.compute_active_lines(p, 3200)
    assert len(states_early) == 1
    assert states_early[0].indicator_active is True
    assert states_early[0].line_visible is False
    img_early = renderer.render_rgba_image(p, 3200, 640, 360)
    assert _img_nonzero_alpha(img_early) > 20

    # 2. All 6 indicator types render visible non-empty frames & band includes indicator
    for itype in ("volume_bars", "dots", "numeric", "stars", "notes", "progress_bar"):
        pi = _make_two_line_project()
        pi["style_preset"]["indicator"]["enabled"] = True
        pi["style_preset"]["indicator"]["indicator_type"] = itype
        pi["style_preset"]["indicator"]["countdown_mode"] = "overlay_sweep" if itype == "volume_bars" else "vanish"
        pi["style_preset"]["indicator"]["beat_sync"] = False
        pi["style_preset"]["indicator"]["duration_ms"] = 4000
        img_cue = renderer.render_rgba_image(pi, 2200, 640, 360)
        assert _img_nonzero_alpha(img_cue) > 15, f"Indicator {itype} did not render pixels"
        zero_buf = bytes(640 * 360 * 4)
        sparse = renderer.render_sparse_rgba_frame(pi, 2200, 640, 360, zero_buf)
        assert any(sparse), f"Sparse renderer clipped indicator {itype}"

    # 3. Overlay sweep color progression changes pixel colors across steps
    p_ov = _make_two_line_project()
    p_ov["style_preset"]["indicator"] = dict(INDICATOR_QUICK_PRESETS["volume_bars"])
    p_ov["style_preset"]["indicator"]["blink_enabled"] = False
    img_step0 = renderer.render_rgba_image(p_ov, 1200, 640, 360)
    img_step2 = renderer.render_rgba_image(p_ov, 4200, 640, 360)
    assert not np.array_equal(_img_arr(img_step0), _img_arr(img_step2))

    # 4. show_on_new_paragraph toggle controls L2 indicator (L1 ends 7000, L2 starts 13000 -> gap 6000 >= 4000)
    p_para_on = _make_two_line_project()
    p_para_on["style_preset"]["indicator"]["show_on_new_paragraph"] = True
    st_on = renderer.compute_active_lines(p_para_on, 11200)
    assert any(s.line_idx == 1 and s.indicator_active for s in st_on)

    p_para_off = _make_two_line_project()
    p_para_off["style_preset"]["indicator"]["show_on_new_paragraph"] = False
    st_off = renderer.compute_active_lines(p_para_off, 11200)
    assert not any(s.indicator_active for s in st_off)


def test_transition_and_indicator_sqlite_roundtrip_and_ui(tmp_path: Path) -> None:
    app = _ensure_app()
    proj = _make_two_line_project()
    db_path = tmp_path / "tr_ind.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(db_path))
    db.save_project(json.dumps(proj), "seed", True)

    win = KaraokeStudioWindow()
    win.db = db
    win.project = json.loads(db.load_project())
    win.project_db_path = str(db_path)
    win._refresh_views()
    win.show()
    app.processEvents()

    try:
        # 1. Verify Style tab structure & consolidated sections (no duplicate fade/countdown)
        assert hasattr(win, "sec_transition")
        assert hasattr(win, "sec_indicator")
        assert win.sp_fade_in is win.sp_tr_in_dur
        assert win.sp_fade_out is win.sp_tr_out_dur
        assert win.chk_countdown is win.chk_ind_enabled

        # 2. Configure blur_focus transition + quick Sayatoo volume_bars indicator via UI
        win._switch_workflow("style")
        win.sec_transition.set_expanded(True)
        win.btn_ind_quick_bars.click()
        assert win.project["style_preset"]["indicator"]["indicator_type"] == "volume_bars"
        assert win.project["style_preset"]["indicator"]["front_back_ratio"] == 3.0
        assert win.combo_ind_type.currentData() == "volume_bars"

        idx_blur = win.combo_tr_in_type.findData("blur_focus")
        assert idx_blur >= 0
        win.combo_tr_in_type.setCurrentIndex(idx_blur)
        win.sp_tr_in_blur.setValue(8.5)
        win.sp_tr_in_spacing.setValue(12.0)

        idx_out_slide = win.combo_tr_out_type.findData("slide_down")
        assert idx_out_slide >= 0
        win.combo_tr_out_type.setCurrentIndex(idx_out_slide)
        app.processEvents()
        assert win.tr_out_extra_wrap.isVisible()
        assert not win.tr_out_extra_wrap.isHidden()

        # 3. Reload from SQLite DB -> verify full round-trip fidelity
        reloaded = json.loads(db.load_project())
        assert reloaded["style_preset"]["transition"]["in_effect"]["effect_type"] == "blur_focus"
        assert reloaded["style_preset"]["transition"]["in_effect"]["blur_strength"] == 8.5
        assert reloaded["style_preset"]["transition"]["in_effect"]["letter_spacing_delta"] == 12.0
        assert reloaded["style_preset"]["transition"]["out_effect"]["effect_type"] == "slide_down"
        assert reloaded["style_preset"]["indicator"]["indicator_type"] == "volume_bars"
        assert reloaded["style_preset"]["indicator"]["countdown_mode"] == "overlay_sweep"
        assert reloaded["style_preset"]["indicator"]["front_back_ratio"] == 3.0
        assert reloaded["style_preset"]["indicator"]["blink_enabled"] is True

        # 4. Verify 3-locale switching updates new Transition/Indicator controls cleanly
        assert set(TRANSLATIONS["zh"]) == set(TRANSLATIONS["zh-TW"]) == set(TRANSLATIONS["en"])
        for lang in ("en", "zh-TW", "zh"):
            win.set_language(lang)
            app.processEvents()
            assert win.sec_transition._title == tr(lang, "sec_effects_transition")
            assert win.sec_indicator._title == tr(lang, "sec_effects_indicator")
            assert win.btn_ind_quick_bars.text() == tr(lang, "ind_quick_bars")
    finally:
        win.close()


def test_all_indicator_presets_default_to_top_left() -> None:
    assert DEFAULT_INDICATOR_STYLE["align"] == "left"
    assert DEFAULT_INDICATOR_STYLE["offset_x"] == 0.0
    assert DEFAULT_INDICATOR_STYLE["offset_y"] == 0.0
    assert DEFAULT_INDICATOR_STYLE["gap_to_lyrics"] > 0.0

    for key, tpl in INDICATOR_QUICK_PRESETS.items():
        assert tpl["align"] == "left", f"Quick preset {key!r} should default to 'left' align"
        assert tpl["offset_x"] == 0.0, f"Quick preset {key!r} should have offset_x == 0.0"
        assert tpl["offset_y"] == 0.0, f"Quick preset {key!r} should have offset_y == 0.0"
        assert tpl["gap_to_lyrics"] > 0.0, f"Quick preset {key!r} should sit above lyrics"

    for pid, preset in BUILTIN_STYLE_PRESETS.items():
        norm = normalize_style_preset(preset)
        ind = norm["indicator"]
        assert ind["align"] == "left", f"Built-in preset {pid!r} indicator align should be 'left'"
        assert ind["offset_x"] == 0.0, f"Built-in preset {pid!r} indicator offset_x should be 0.0"
        assert ind["offset_y"] == 0.0, f"Built-in preset {pid!r} indicator offset_y should be 0.0"
        assert ind["gap_to_lyrics"] > 0.0, f"Built-in preset {pid!r} indicator should sit above lyrics"


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    assert len(xs) > 0 and len(ys) > 0, "Expected non-empty pixel mask"
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def test_indicator_renders_top_left_above_lyric_across_presets_and_layouts() -> None:
    _ensure_app()
    renderer = KaraokeFrameRenderer()

    def _make_english_line_project(layout_mode: str) -> dict:
        proj = json.loads(karaoke_pybridge.default_project_json())
        proj["duration_ms"] = 18000
        proj["bpm"] = 120.0
        st = normalize_style_preset(proj.get("style_preset") or {})
        st["layout_mode"] = layout_mode
        st["transition"]["enabled"] = False
        st["show_ruby"] = False
        st["ruby"]["enabled"] = False
        st["show_translation"] = False
        st["timing"] = {"pre_roll_ms": 4200, "post_roll_ms": 400, "offset_ms": 0}
        proj["style_preset"] = st
        proj["lines"] = [
            {
                "line_id": "L001",
                "role": "default",
                "layout_slot": "auto",
                "start_ms": 5000,
                "end_ms": 7500,
                "pre_roll_ms": 4200,
                "post_roll_ms": 400,
                "countdown_dots": True,
                "translation_text": None,
                "tokens": [
                    {
                        "token_id": "T001",
                        "text": "I heard that you're settled down",
                        "ruby": None,
                        "lang": "en",
                        "start_ms": 5000,
                        "end_ms": 7500,
                        "confidence": 1.0,
                        "status": "verified",
                        "review_reason": None,
                        "sub_curves": [],
                    }
                ],
            },
            {
                "line_id": "L002",
                "role": "male",
                "layout_slot": "auto",
                "start_ms": 13000,
                "end_ms": 15500,
                "pre_roll_ms": 4200,
                "post_roll_ms": 400,
                "countdown_dots": True,
                "translation_text": None,
                "tokens": [
                    {
                        "token_id": "T002",
                        "text": "That you found a girl and you're married now",
                        "ruby": None,
                        "lang": "en",
                        "start_ms": 13000,
                        "end_ms": 15500,
                        "confidence": 1.0,
                        "status": "verified",
                        "review_reason": None,
                        "sub_curves": [],
                    }
                ],
            },
        ]
        return proj

    cases: list[tuple[str, dict]] = [
        (f"quick:{k}", dict(v)) for k, v in INDICATOR_QUICK_PRESETS.items()
    ] + [
        (f"type:{itype}", {**DEFAULT_INDICATOR_STYLE, "indicator_type": itype, "enabled": True})
        for itype in ("stars", "notes")
    ]

    for layout_mode, line_start_ms in (
        ("dual_alternating", 5000),
        ("dual_alternating", 13000),
        ("single_line", 5000),
        ("vertical_stack", 5000),
    ):
        base_proj = _make_english_line_project(layout_mode)
        base_proj["style_preset"]["indicator"]["enabled"] = False
        base_proj["style_preset"]["show_countdown_dots"] = False

        for label, ind_cfg in cases:
            # Sample at step 0 of the countdown (within pre_roll_ms=4200) so vanish-mode items are all present
            lead_ms = 1900 if ind_cfg.get("beat_sync", False) else 3800
            sample_ms = line_start_ms - lead_ms

            base_arr = _img_arr(renderer.render_rgba_image(base_proj, sample_ms, 1280, 720)).astype(np.int16)
            l_min_x, l_min_y, l_max_x, _ = _bbox_from_mask(base_arr[:, :, 3] > 20)
            lyric_mid_x = 0.5 * (l_min_x + l_max_x)

            p = _make_english_line_project(layout_mode)
            p["style_preset"]["indicator"] = dict(ind_cfg)
            p["style_preset"]["show_countdown_dots"] = True
            with_arr = _img_arr(renderer.render_rgba_image(p, sample_ms, 1280, 720)).astype(np.int16)
            diff_mask = np.max(np.abs(with_arr - base_arr), axis=-1) > 15
            i_min_x, _i_min_y, _i_max_x, i_max_y = _bbox_from_mask(diff_mask)

            assert i_max_y < l_min_y, (
                f"{label} on {layout_mode}@{sample_ms}ms: indicator bottom y={i_max_y} "
                f"must sit strictly above lyric top y={l_min_y}"
            )
            assert abs(i_min_x - l_min_x) <= 14, (
                f"{label} on {layout_mode}@{sample_ms}ms: indicator left x={i_min_x} "
                f"should align with lyric start x={l_min_x}"
            )
            assert i_min_x < lyric_mid_x, (
                f"{label} on {layout_mode}@{sample_ms}ms: indicator left x={i_min_x} "
                f"should sit on left side (< lyric mid {lyric_mid_x:.1f})"
            )


def test_subtitle_timing_card_defaults_rendering_and_persistence(tmp_path: Path) -> None:
    app = _ensure_app()

    # 1. Preset defaults: 2000 ms lead-in, 2000 ms linger, -250 ms offset
    norm = normalize_style_preset({})
    assert norm["timing"] == {
        "pre_roll_ms": 2000,
        "post_roll_ms": 2000,
        "offset_ms": -250,
    }

    # 2. UI Timing card sits directly below Ruby card, above Transition card, and translates cleanly
    win = KaraokeStudioWindow()
    try:
        style_layout = win.sec_ruby.parentWidget().layout()
        ruby_idx = style_layout.indexOf(win.sec_ruby)
        timing_idx = style_layout.indexOf(win.sec_timing)
        tr_idx = style_layout.indexOf(win.sec_transition)
        assert ruby_idx >= 0
        assert timing_idx == ruby_idx + 1
        assert tr_idx > timing_idx

        assert win.sp_timing_pre_roll.value() == 2000
        assert win.sp_timing_post_roll.value() == 2000
        assert win.sp_timing_offset.value() == -250

        for lang in ("zh", "zh-TW", "en"):
            win.set_language(lang)
            app.processEvents()
            assert win.sec_timing.toggle_btn.text().strip()
            assert win.lbl_timing_pre_roll.text().strip()
            assert win.lbl_timing_post_roll.text().strip()
            assert win.lbl_timing_offset.text().strip()

        # Editing controls updates project["style_preset"]["timing"]
        win.sp_timing_pre_roll.setValue(1500)
        win.sp_timing_post_roll.setValue(2400)
        win.sp_timing_offset.setValue(300)
        app.processEvents()
        assert win.project["style_preset"]["timing"] == {
            "pre_roll_ms": 1500,
            "post_roll_ms": 2400,
            "offset_ms": 300,
        }
    finally:
        win.close()

    # 3. Renderer & Rust ASS export apply global timing defaults (pre_roll=2000, post_roll=2000, offset=-250)
    renderer = KaraokeFrameRenderer()
    proj = json.loads(karaoke_pybridge.default_project_json())
    assert proj["style_preset"]["timing"] == {
        "pre_roll_ms": 2000,
        "post_roll_ms": 2000,
        "offset_ms": -250,
    }
    proj["lines"] = [
        {
            "line_id": "L001",
            "role": "default",
            "layout_slot": "auto",
            "start_ms": 5000,
            "end_ms": 7000,
            "pre_roll_ms": 500,
            "post_roll_ms": 200,
            "countdown_dots": False,
            "translation_text": None,
            "tokens": [
                {
                    "token_id": "T001",
                    "text": "歌",
                    "ruby": None,
                    "lang": "zh",
                    "start_ms": 5000,
                    "end_ms": 7000,
                    "confidence": 1.0,
                    "status": "verified",
                    "review_reason": None,
                    "sub_curves": [],
                }
            ],
        }
    ]
    # Shifted line window: start=5000-250=4750 -> display_start=4750-2000=2750;
    # end=7000-250=6750 -> display_end=6750+2000=8750
    assert not [s for s in renderer.compute_active_lines(proj, 2740) if s.line_visible]
    st_enter = renderer.compute_active_lines(proj, 2750)
    assert len(st_enter) == 1 and st_enter[0].display_start == 2750 and st_enter[0].display_end == 8750
    st_exit = renderer.compute_active_lines(proj, 8750)
    assert len(st_exit) == 1 and st_exit[0].line_visible is True
    assert not renderer.compute_active_lines(proj, 8760)

    # At time_ms=5750 with offset=-250, effective wipe time is 6000 (50% of 5000..7000)
    sig_mid = renderer.frame_signature(proj, 5750)
    assert sig_mid[0][-1] == (0.5,)

    ass_txt = karaoke_pybridge.compile_ass(json.dumps(proj, ensure_ascii=False))
    # 2750ms -> 0:00:02.75, 8750ms -> 0:00:08.75, leading silence (4750 - 2750) / 10 = \k200
    assert "0:00:02.75,0:00:08.75," in ass_txt
    assert "{\\k200}{\\kf200}歌" in ass_txt

    # 4. SQLite .kproj roundtrip preserves custom timing values
    proj["style_preset"]["timing"] = {
        "pre_roll_ms": 1800,
        "post_roll_ms": 2200,
        "offset_ms": -400,
    }
    db_file = tmp_path / "timing_roundtrip.kproj"
    db = karaoke_pybridge.PyProjectDatabase(str(db_file))
    db.save_project(json.dumps(proj, ensure_ascii=False))
    del db
    db2 = karaoke_pybridge.PyProjectDatabase(str(db_file))
    reloaded = json.loads(db2.load_project())
    assert reloaded["style_preset"]["timing"] == {
        "pre_roll_ms": 1800,
        "post_roll_ms": 2200,
        "offset_ms": -400,
    }


