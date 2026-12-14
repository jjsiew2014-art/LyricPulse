"""Display-only phonetic schemes. Alignment romanization and karaoke timing are untouched."""
from __future__ import annotations

import copy
import re
import sys
from enum import Enum
from functools import lru_cache

from pypinyin import Style, pinyin
from pypinyin.contrib.tone_convert import to_normal, to_tone
from ai_worker.g2p_polyglot import JYUTPING_DICT, is_han_char


class PhoneticScheme(str, Enum):
    PINYIN = "pinyin"
    BOPOMOFO = "bopomofo"
    JYUTPING = "jyutping"


SCHEMES = tuple(s.value for s in PhoneticScheme)
FONT_FALLBACKS = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK TC", "PingFang SC", "Arial Unicode MS")


def default_phonetic_font():
    return "Microsoft YaHei" if sys.platform == "win32" else "PingFang SC" if sys.platform == "darwin" else "Noto Sans CJK SC"


DEFAULT_PHONETIC_STYLE = {
    "enabled": True, "animate": True, "scheme": "pinyin",
    "pinyin_tone_mode": "toned", "bopomofo_layout": "horizontal_above", "jyutping_show_tones": True,
    "font_family": default_phonetic_font(), "follow_main_font": False,
    "font_size": 28, "bold": True, "offset_y": 10.0, "letter_spacing": 0.0,
    "anti_collision": True, "follow_main_color": True, "follow_lyric_colors": True,
    "follow_main_stroke": True, "unsung_color": "#FFFFFF", "sung_color": "#38BDF8",
    "stroke_color": "#0F172A", "stroke_width": 2.0,
    "sung_stroke_enabled": False, "sung_stroke_color": "#FFFFFF",
    "shadow": True, "shadow_depth": 1.8,
}


def normalize_phonetic_style(raw=None):
    """Additive migration: retain legacy values/unknown keys, and map missing scheme to pinyin."""
    raw = raw if isinstance(raw, dict) else {}
    result = copy.deepcopy(DEFAULT_PHONETIC_STYLE)
    result.update(copy.deepcopy(raw))
    scheme = raw.get("scheme", raw.get("phonetic_scheme", "pinyin"))
    result["scheme"] = str(getattr(scheme, "value", scheme)).lower()
    result.pop("phonetic_scheme", None)  # Canonicalize the known alias before Rust serde sees it.
    if result["scheme"] not in SCHEMES:
        result["scheme"] = "pinyin"
    result["pinyin_tone_mode"] = "plain" if raw.get("pinyin_tone_mode") in ("plain", "none", "no_tone") else "toned"
    result["bopomofo_layout"] = "vertical_right" if raw.get("bopomofo_layout") in ("vertical_right", "vertical") else "horizontal_above"
    follow = raw.get("follow_main_color")
    result["follow_main_color"] = bool(raw.get("follow_lyric_colors", True) if follow is None else follow)
    result["follow_lyric_colors"] = result["follow_main_color"]  # Old readers remain usable.
    if not result.get("font_family") and not result.get("follow_main_font"):
        result["font_family"] = default_phonetic_font()
    return result


def sanitize_syllable(value):
    return re.sub(r"\s+", "", str(value or ""))


def canonical_bopomofo(value):
    value = sanitize_syllable(value)
    if "˙" in value:
        value = "˙" + value.replace("˙", "")
    return value


def split_bopomofo(value):
    value = canonical_bopomofo(value)
    return "".join(c for c in value if "\u3105" <= c <= "\u312f"), next((c for c in value if c in "ˊˇˋ˙"), "")


# The embedded fallback is intentionally Cantonese-only: never substitute Mandarin for missing Jyutping.
_JYUTPING_EXTRA = {"野": "je5", "層": "cang4", "层": "cang4", "茵": "jan1", "原": "jyun4", "如": "jyu4", "草": "cou2"}


@lru_cache(maxsize=1)
def _cantonese_engine():
    try:
        from pycantonese import characters_to_jyutping
        return characters_to_jyutping
    except ImportError:
        return None


def cantonese_engine_available():
    return _cantonese_engine() is not None


@lru_cache(maxsize=4096)
def generate_phonetics(text, scheme="pinyin", pinyin_tone_mode="toned", jyutping_show_tones=True):
    """Exactly one output slot per Unicode character, including empty non-Han slots."""
    scheme = scheme if scheme in SCHEMES else "pinyin"
    result = [""] * len(text)
    han_indices = [i for i, ch in enumerate(text) if is_han_char(ch)]
    if not han_indices:
        return tuple(result)
    if scheme == "jyutping":
        engine = _cantonese_engine()
        # A list preserves the requested per-character segmentation across package versions.
        readings = {}
        if engine is not None:
            for ch, reading in engine([text[i] for i in han_indices]):
                syllables = re.findall(r"[a-z]+[1-6]", str(reading or "").lower())
                if len(ch) == len(syllables):
                    readings.update(zip(ch, syllables))
        for i in han_indices:
            ch = text[i]
            syllable = readings.get(ch) or _JYUTPING_EXTRA.get(ch) or JYUTPING_DICT.get(ch, "")
            result[i] = syllable if jyutping_show_tones else re.sub(r"[1-6]$", "", syllable)
        return tuple(result)
    style = Style.BOPOMOFO if scheme == "bopomofo" else Style.NORMAL if pinyin_tone_mode == "plain" else Style.TONE
    # Keep punctuation boundaries so contextual Mandarin readings are not joined across non-Han text.
    for match in re.finditer(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+", text):
        syllables = pinyin(match.group(), style=style, heteronym=False, errors=lambda chars: [""] * len(chars))
        for offset, row in enumerate(syllables):
            value = sanitize_syllable(row[0] if row else "")
            if scheme == "bopomofo":
                value = canonical_bopomofo(value)
            if value and not any(is_han_char(c) for c in value):
                result[match.start()+offset] = value
    return tuple(result)


def token_phonetics(tokens, cfg, *, preserve_pinyin=True):
    """Return per-token character arrays without editing project tokens, IDs, or timing."""
    texts = [str(t.get("text") or "") for t in tokens]
    generated = generate_phonetics("".join(texts), cfg["scheme"], cfg["pinyin_tone_mode"], cfg["jyutping_show_tones"])
    output, cursor = [], 0
    for token, text in zip(tokens, texts):
        values = list(generated[cursor:cursor+len(text)])
        cursor += len(text)
        # Preserve existing user-edited Mandarin readings for one-character karaoke tokens.
        indices = [i for i, ch in enumerate(text) if is_han_char(ch)]
        stored = sanitize_syllable(token.get("ruby"))
        if preserve_pinyin and cfg["scheme"] == "pinyin" and len(indices) == 1 and stored and token.get("lang") != "yue":
            value = to_normal(stored) if cfg["pinyin_tone_mode"] == "plain" else to_tone(stored)
            if re.fullmatch(r"[a-züāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜêńňǹḿ]+", value.lower()):
                values[indices[0]] = value
        output.append(values)
    return output


def fit_phonetic_slot(width, slot_width, font_size, stroke_width=0.0, enabled=True):
    """A 0.72 horizontal floor plus uniform shrink when necessary guarantees a hard no-touch bound."""
    if not enabled or width <= 0:
        return 1.0, 1.0
    clearance = max(4.0, font_size * 0.14)
    safe = max(1.0, slot_width-clearance)
    ratio = min(1.0, max(1.0, safe-2*stroke_width) / max(1.0, width))
    scale_x = max(0.72, ratio)
    uniform = min(1.0, ratio/scale_x)
    return scale_x, uniform
