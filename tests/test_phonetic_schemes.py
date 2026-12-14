from __future__ import annotations

import copy
import json
import pytest
import karaoke_pybridge
from PySide6.QtGui import QColor, QFont, QFontDatabase, QRawFont, QFontMetricsF, QImage, QPainter
from PySide6.QtWidgets import QApplication
from app.phonetics import (SCHEMES, PhoneticScheme, cantonese_engine_available, generate_phonetics, normalize_phonetic_style, sanitize_syllable,
                           split_bopomofo, token_phonetics, default_phonetic_font)
from ai_worker.media_io import parse_srt_or_lrc_lyrics
from app.presets import normalize_style_preset
from app.subtitle_tracks import derive_phonetic_only_lines
from app.ui.phonetic_rendering import build_phonetic_slots, resolve_phonetic_config, token_advance, phonetic_color
from app.ui.karaoke_preview_widget import KaraokeFrameRenderer, _token_progress
from app.ass_export import compile_ass, _curve, _interpolate, _visual_fx, _color_fx


@pytest.fixture(scope="module")
def app():
    # Real fonts for Windows offscreen tests are loaded once by conftest.py.
    return QApplication.instance() or QApplication([])


def project(text="原野層層草如茵"):
    p = json.loads(karaoke_pybridge.default_project_json())
    p["style_preset"].update(font_family=default_phonetic_font(), font_size=72,
                            show_ruby=True, letter_spacing=0.0, sung_color="#FF0000",
                            unsung_color="#00FF00", stroke_color="#101010", sung_stroke_color="#FFFFFF",
                            inner_stroke_width=0.0)
    p["style_preset"]["ruby"] = normalize_phonetic_style({"shadow": False})
    p["style_preset"]["timing"] = {"pre_roll_ms": 0, "post_roll_ms": 0, "offset_ms": 0}
    p["lines"] = [{"line_id": "L1", "role": "default", "layout_slot": "upper_left",
                   "start_ms": 1000, "end_ms": 1000+800*len(text), "countdown_dots": False,
                   "pre_roll_ms": 0, "post_roll_ms": 0, "translation_text": None,
                   "tokens": [{"token_id": f"T{i}", "text": c, "ruby": None, "lang": "zh",
                               "start_ms": 1000+i*800, "end_ms": 1800+i*800,
                               "status": "verified", "confidence": 1.0,
                               "sub_curves": [{"offset_ms": 0, "duration_ms": 800, "weight": 1.0}]}
                              for i, c in enumerate(text)]}]
    p["duration_ms"] = p["lines"][0]["end_ms"]+1000
    return p


@pytest.mark.parametrize("scheme,expected", [
    ("pinyin", ("yuán", "yě", "céng", "céng", "cǎo", "rú", "yīn")),
    ("bopomofo", ("ㄩㄢˊ", "ㄧㄝˇ", "ㄘㄥˊ", "ㄘㄥˊ", "ㄘㄠˇ", "ㄖㄨˊ", "ㄧㄣ")),
    ("jyutping", ("jyun4", "je5", "cang4", "cang4", "cou2", "jyu4", "jan1")),
])
def test_three_authentic_schemes(scheme, expected):
    assert generate_phonetics("原野層層草如茵", scheme) == expected


def test_tone_options_and_non_han_index_preservation():
    assert generate_phonetics("原野", "pinyin", "plain") == ("yuan", "ye")
    assert generate_phonetics("原野", "jyutping", jyutping_show_tones=False) == ("jyun", "je")
    text = "A1，原 B野!"
    values = generate_phonetics(text)
    assert len(values) == len(text)
    assert values[3] == "yuán" and values[6] == "yě"
    assert all(not value for i, value in enumerate(values) if i not in (3, 6))
    assert sanitize_syllable("  c é n g \t") == "céng"
    assert split_bopomofo("ㄉㄜ˙") == ("ㄉㄜ", "˙")


def test_legacy_preset_migration_retains_values_and_canonicalizes_alias():
    raw = {"ruby": {"enabled": True, "font_family": "KaiTi", "font_size": 24,
                    "letter_spacing": -2.0, "follow_lyric_colors": False, "custom": "kept"}}
    before = copy.deepcopy(raw)
    result = normalize_style_preset(raw)["ruby"]
    assert raw == before
    assert result["scheme"] == "pinyin" and result["font_family"] == "KaiTi"
    assert result["font_size"] == 24 and result["letter_spacing"] == -2.0
    assert not result["follow_main_color"] and result["custom"] == "kept"
    alias = normalize_phonetic_style({"phonetic_scheme": "bopomofo"})
    assert alias["scheme"] == "bopomofo" and "phonetic_scheme" not in alias
    defaults = normalize_phonetic_style()
    assert defaults["font_family"] != "KaiTi"
    assert not defaults["follow_main_font"] and defaults["anti_collision"]
    assert defaults["letter_spacing"] == 0.0 and defaults["stroke_width"] == 2.0


def test_existing_manual_mandarin_readings_remain_sanitized():
    tokens = [{"text": "层", "ruby": " c é n g ", "lang": "zh"}]
    cfg = normalize_phonetic_style()
    assert token_phonetics(tokens, cfg) == [["céng"]]
    cfg["pinyin_tone_mode"] = "plain"
    assert token_phonetics(tokens, cfg) == [["ceng"]]


def slots_for(p, font_size=72):
    style = p["style_preset"]
    font = QFont(style["font_family"])
    font.setPixelSize(font_size)
    font.setBold(True)
    cfg = resolve_phonetic_config(style, font.family(), font_size)
    spans, x = [], 20.0
    for token in p["lines"][0]["tokens"]:
        width = token_advance(font, token["text"], cfg)
        spans.append((x, x+width))
        x += width
    return build_phonetic_slots(style, p["lines"][0]["tokens"], spans, 160, QFontMetricsF(font).ascent(), font, cfg), spans, cfg, font


def test_long_syllables_fit_character_slots_with_one_baseline(app):
    p = project("層層草如茵")
    p["style_preset"]["sung_stroke_color"] = None
    slots, spans, cfg, font = slots_for(p, 24)
    assert len(slots) == 5
    assert len({slot.baseline_y for slot in slots}) == 1
    for slot in slots:
        assert abs(slot.path.boundingRect().center().x()-slot.center_x) < 0.01
        assert slot.hard_clip is not None
        assert slot.path.boundingRect().width()+2*cfg["stroke_width"] <= slot.hard_clip.width()+0.1
    for left, right in zip(slots, slots[1:]):
        assert left.hard_clip.right() < right.hard_clip.left()


def test_vertical_bopomofo_reserves_right_columns_and_preserves_latin_kerning(app):
    p = project("原野")
    p["style_preset"]["ruby"].update(scheme="bopomofo", bopomofo_layout="vertical_right")
    slots, spans, cfg, font = slots_for(p)
    assert slots[0].text == "ㄩㄢˊ"
    assert slots[0].path.boundingRect().height() > slots[0].path.boundingRect().width()
    char_width = QFontMetricsF(font).horizontalAdvance("原")
    assert slots[0].path.boundingRect().left() > spans[0][0]+char_width
    assert slots[0].path.boundingRect().right()+cfg["stroke_width"] < spans[1][0]
    assert token_advance(font, "AV", cfg) == pytest.approx(QFontMetricsF(font).horizontalAdvance("AV"))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_derivation_copies_timing_curves_ids_and_non_han_tokens(scheme):
    original = project("原A，野")["lines"]
    snapshot = copy.deepcopy(original)
    derived = derive_phonetic_only_lines(original, phonetic_scheme=scheme)
    assert original == snapshot
    assert derived[0]["tokens"][1]["text"] == "A"
    assert derived[0]["tokens"][2]["text"] == "，"
    for old, new in zip(original[0]["tokens"], derived[0]["tokens"]):
        for field in ("token_id", "start_ms", "end_ms", "sub_curves", "status", "confidence"):
            assert new[field] == old[field]
    assert derived[0]["start_ms"] == original[0]["start_ms"]
    assert derived[0]["end_ms"] == original[0]["end_ms"]


def test_fill_and_sung_stroke_share_progressive_clip(app):
    p = project("原")
    style, token = p["style_preset"], p["lines"][0]["tokens"][0]
    renderer = KaraokeFrameRenderer()
    def draw(progress):
        image = QImage(180, 180, QImage.Format.Format_RGBA8888)
        image.fill(0)
        painter = QPainter(image)
        renderer._draw_ruby_track(painter, style, [token], [(20, 110)], [progress], 160, 70,
                                  default_phonetic_font(), 72, "hard_wipe", 1, 0,
                                  QColor("#FF0000"), QColor("#00FF00"), QColor("#101010"), QColor("#000000"))
        painter.end()
        white = red = 0
        for y in range(image.height()):
            for x in range(image.width()):
                c = image.pixelColor(x, y)
                if c.alpha() > 200:
                    white += c.red() > 235 and c.green() > 235 and c.blue() > 235
                    red += c.red() > 200 and c.green() < 40 and c.blue() < 40
        return white, red
    unsung, partial, full = draw(0), draw(0.5), draw(1)
    assert unsung[0] == 0
    assert full[0] > partial[0] > 0
    assert full[1] > partial[1] > 0


@pytest.mark.parametrize("curves", [
    [{"offset_ms": 0, "duration_ms": 400, "weight": 1}, {"offset_ms": 600, "duration_ms": 400, "weight": 2}],
    [{"offset_ms": 0, "duration_ms": 600, "weight": 1}, {"offset_ms": 400, "duration_ms": 600, "weight": 1}],
])
def test_ass_sweep_matches_existing_weighted_timing_math(curves):
    token = {"start_ms": 1000, "end_ms": 2000, "sub_curves": curves}
    points = _curve(token)
    for time in range(1000, 2001, 25):
        assert _interpolate(points, time) == pytest.approx(_token_progress(token, time))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_ass_keeps_main_timing_and_embeds_white_stroke_outline_slots(app, scheme):
    p = project("原野")
    p["style_preset"]["ruby"]["scheme"] = scheme
    before = copy.deepcopy(p)
    native = karaoke_pybridge.compile_ass(json.dumps(p))
    rendered = compile_ass(p)
    assert p == before
    def main_rows(ass):
        return [r for r in ass.splitlines() if r.startswith("Dialogue:") and r.split(",", 9)[3] == "KTV_Default"]
    assert main_rows(rendered) == main_rows(native)
    ruby_rows = [r for r in rendered.splitlines() if r.startswith("Dialogue:") and r.split(",", 9)[3] == "KTV_Ruby"]
    assert len(ruby_rows) >= 4
    assert all("\\p1" in r and "\\clip(" in r for r in ruby_rows)
    assert any("\\3c&HFFFFFF&" in r and "\\t(" in r for r in ruby_rows)
    assert all(r.split(",", 9)[1:3] == main_rows(native)[0].split(",", 9)[1:3] for r in ruby_rows)


def test_default_phonetic_font_contains_real_diacritic_and_bopomofo_glyphs(app):
    font = QFont(default_phonetic_font())
    font.setPixelSize(28)
    raw = QRawFont.fromFont(font)
    assert raw.isValid()
    assert all(raw.supportsCharacter(ch) for ch in "céngㄩㄢˊㄧㄣ")


def test_rgba_colors_and_native_opacity_fades_are_both_preserved():
    assert phonetic_color("#FF000080").getRgb() == (255, 0, 0, 128)
    fx = _color_fx(r"\alpha&HFF&\t(0,350,\alpha&H00&)", "#FF000080", "#FFFFFF", "#000000AA")
    assert r"\1a&HFF&\2a&HFF&\3a&HFF&\4a&HFF&" in fx
    assert r"\t(0,350,\1a&H7F&\2a&H7F&\3a&H00&\4a&H55&)" in fx


def test_enum_scheme_normalizes_to_serializable_value():
    assert normalize_phonetic_style({"scheme": PhoneticScheme.BOPOMOFO})["scheme"] == "bopomofo"


def test_full_cantonese_dictionary_dependency_is_available():
    assert cantonese_engine_available(), "Install the declared pycantonese dependency; the limited fallback is not a full dictionary"


def test_render_uses_actual_main_font_for_animated_tracking(app, monkeypatch):
    from app.ui import phonetic_rendering
    seen = []
    def capture(style, tokens, spans, baseline, ascent, font, cfg):
        seen.append(QFont(font))
        return []
    monkeypatch.setattr(phonetic_rendering, "build_phonetic_slots", capture)
    actual = QFont(default_phonetic_font())
    actual.setPixelSize(48)
    actual.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 8)
    p = project("原")
    image = QImage(10, 10, QImage.Format.Format_RGBA8888)
    image.fill(0)
    painter = QPainter(image)
    try:
        KaraokeFrameRenderer()._draw_ruby_track(
            painter, p["style_preset"], p["lines"][0]["tokens"], [(0, 56)], [0], 80, 48,
            default_phonetic_font(), 72, "hard_wipe", 1, 0,
            QColor("red"), QColor("white"), QColor("black"), QColor("black"), main_font=actual)
    finally:
        painter.end()
    assert seen[0].pixelSize() == 48
    assert seen[0].letterSpacing() == 8


def test_outline_ass_import_skips_only_internal_graphics(app):
    rendered = compile_ass(project("原野"))
    assert "LyricPulse_PhoneticOutline" in rendered
    clean, cues = parse_srt_or_lrc_lyrics(rendered, ".ass")
    baseline = "\n".join(line for line in rendered.splitlines()
                         if not (line.startswith("Dialogue:") and line.split(",", 9)[4] == "LyricPulse_PhoneticOutline"))
    assert cues
    assert any(cue["text"] == "原野" for cue in cues)
    assert (clean, cues) == parse_srt_or_lrc_lyrics(baseline, ".ass")
    legacy = r"Dialogue: 0,0:00:01.00,0:00:02.00,KTV_Ruby,,0,0,0,,{\kf100}yuan"
    assert parse_srt_or_lrc_lyrics(legacy, ".ass")[1][0]["text"] == "yuan"


def test_ass_preserves_timed_blur_instead_of_flattening_transform():
    fx = r"\an2\pos(500,700)\blur8\t(0,350,\blur0\fscx100)\fad(100,100)"
    clean = _visual_fx(fx)
    assert r"\t(0,350,\blur0)" in clean
    assert r"\blur8" in clean and r"\fad(100,100)" in clean
    assert r"\pos" not in clean and r"\fscx" not in clean


@pytest.mark.parametrize("scheme,layout", [("pinyin", "horizontal_above"), ("bopomofo", "horizontal_above"),
                                           ("jyutping", "horizontal_above"), ("bopomofo", "vertical_right")])
def test_libass_renders_sung_white_phonetic_strokes(app, tmp_path, scheme, layout):
    import subprocess
    from ai_worker.media_io import _resolve_ffmpeg
    try:
        ffmpeg = _resolve_ffmpeg()
    except RuntimeError:
        pytest.skip("FFmpeg is unavailable")
    p = project("原野層層草如茵")
    p["style_preset"]["sung_color"] = "#FF3030"
    p["style_preset"]["ruby"].update(scheme=scheme, bopomofo_layout=layout)
    rendered = compile_ass(p)
    # Isolate annotation events so main lyrics cannot falsely satisfy the pixel checks.
    rendered = "\n".join(line for line in rendered.splitlines()
                         if not line.startswith("Dialogue:") or line.split(",", 9)[3] == "KTV_Ruby")
    (tmp_path / "phonetics.ass").write_text(rendered, encoding="utf-8")
    result = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                             "color=c=black:s=1920x1080:r=10:d=4", "-vf", "ass=phonetics.ass", "-ss", "2.5",
                             "-frames:v", "1", "-y", "outline.png"], cwd=tmp_path, capture_output=True, text=True,
                            encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stderr
    image = QImage(str(tmp_path / "outline.png"))
    assert not image.isNull()
    red = white = 0
    for y in range(image.height()):
        for x in range(image.width()):
            c = image.pixelColor(x, y)
            red += c.red() > 180 and c.green() < 100 and c.blue() < 100
            white += c.red() > 235 and c.green() > 235 and c.blue() > 235
    assert red > 10 and white > 10


@pytest.mark.parametrize("scheme", SCHEMES)
def test_native_project_serialization_retains_new_phonetic_settings(scheme, tmp_path):
    p = project("原")
    p["style_preset"]["ruby"].update(scheme=scheme, follow_main_stroke=False,
                                     sung_stroke_enabled=True, sung_stroke_color="#FFFFFF")
    db = karaoke_pybridge.PyProjectDatabase(str(tmp_path / "phonetics.kproj"))
    db.save_project(json.dumps(p), "phonetic_settings", True)
    loaded = json.loads(db.load_project())["style_preset"]["ruby"]
    assert loaded["scheme"] == scheme
    assert loaded["sung_stroke_enabled"] is True and loaded["sung_stroke_color"] == "#FFFFFF"
