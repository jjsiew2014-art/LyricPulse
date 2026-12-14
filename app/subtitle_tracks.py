from __future__ import annotations

import copy
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ai_worker.g2p_polyglot import tokenize_and_g2p

MAX_SUBTITLE_TRACKS = 5

SUBTITLE_TRACK_COLORS: Tuple[str, ...] = (
    "#38BDF8",  # S1 Cyan
    "#A78BFA",  # S2 Violet
    "#34D399",  # S3 Emerald
    "#FBBF24",  # S4 Amber
    "#FB7185",  # S5 Rose
)

TRACK_KIND_PRESETS: Tuple[str, ...] = (
    "standard",
    "ruby_only",
    "regional",
    "translation",
    "custom",
)


def is_punctuation_or_space(text: str) -> bool:
    """Returns True if `text` contains only whitespace or punctuation/symbol characters."""
    s = str(text or "").strip()
    if not s:
        return True
    for ch in s:
        cat = unicodedata.category(ch)
        if not (cat.startswith("P") or cat.startswith("Z") or cat.startswith("S")):
            return False
    return True


def _recompute_line_bounds(line: dict) -> None:
    toks = line.get("tokens") or []
    if toks:
        line["start_ms"] = int(toks[0]["start_ms"])
        line["end_ms"] = max(int(t["end_ms"]) for t in toks)


def _line_plain_text(line: dict) -> str:
    toks = line.get("tokens") or []
    if not toks:
        return str(line.get("raw_text") or "")
    out: List[str] = []
    for t in toks:
        txt = str(t.get("text") or "")
        if not txt:
            continue
        if out and txt.isascii() and out[-1][-1:].isascii() and txt[0] not in ",.!?;:'\"":
            out.append(" " + txt)
        else:
            out.append(txt)
    return "".join(out)


def lines_to_raw_lyrics(lines: Sequence[dict]) -> str:
    rows: List[str] = []
    role_prefix = {"male": "[男]", "female": "[女]", "chorus": "[合]"}
    for ln in lines or []:
        txt = _line_plain_text(ln).strip()
        if not txt:
            continue
        pref = role_prefix.get(str(ln.get("role") or "default"), "")
        rows.append(f"{pref}{txt}" if pref else txt)
    return "\n".join(rows)


def next_subtitle_track_id(project: dict) -> str:
    existing = {str(t.get("track_id") or "") for t in (project.get("subtitle_tracks") or [])}
    for i in range(1, MAX_SUBTITLE_TRACKS + 1):
        cand = f"S{i}"
        if cand not in existing:
            return cand
    raise ValueError(f"Maximum subtitle tracks limit ({MAX_SUBTITLE_TRACKS}) reached")


def color_for_track_id(track_id: str, fallback_idx: int = 0) -> str:
    m = re.match(r"^S(\d+)$", str(track_id or "").strip(), re.IGNORECASE)
    idx = (int(m.group(1)) - 1) if m else fallback_idx
    return SUBTITLE_TRACK_COLORS[idx % len(SUBTITLE_TRACK_COLORS)]


def ensure_subtitle_tracks(project: dict, *, default_name: str = "Track 1") -> List[dict]:
    """
    Ensures `project["subtitle_tracks"]` and `project["active_subtitle_track_id"]` exist
    and are synchronized with `project["lines"]`. Safe for legacy single-track projects.
    """
    tracks = project.get("subtitle_tracks")
    if not isinstance(tracks, list) or len(tracks) == 0:
        lines = project.get("lines") or []
        lso = project.get("line_style_overrides") or {}
        s1 = {
            "track_id": "S1",
            "name": default_name,
            "kind": "standard",
            "lang": None,
            "source_path": None,
            "raw_lyrics": lines_to_raw_lyrics(lines),
            "visible": True,
            "locked": False,
            "color": SUBTITLE_TRACK_COLORS[0],
            "lines": copy.deepcopy(lines),
            "style_override": None,
            "line_style_overrides": copy.deepcopy(lso),
        }
        project["subtitle_tracks"] = [s1]
        project["active_subtitle_track_id"] = "S1"
        project["activeSoloSubtitleTrackId"] = "S1"
        return project["subtitle_tracks"]

    if len(tracks) > MAX_SUBTITLE_TRACKS:
        tracks = tracks[:MAX_SUBTITLE_TRACKS]
        project["subtitle_tracks"] = tracks

    for idx, trk in enumerate(tracks):
        if not trk.get("track_id"):
            trk["track_id"] = f"S{idx + 1}"
        if not trk.get("color"):
            trk["color"] = color_for_track_id(trk["track_id"], idx)
        trk.setdefault("name", f"Track {idx + 1}")
        trk.setdefault("kind", "standard")
        trk.setdefault("lang", None)
        trk.setdefault("source_path", None)
        trk.setdefault("raw_lyrics", lines_to_raw_lyrics(trk.get("lines") or []))
        trk.setdefault("visible", True)
        trk.setdefault("locked", False)
        trk.setdefault("lines", [])
        trk.setdefault("style_override", None)
        trk.setdefault("line_style_overrides", {})

    active_id = project.get("active_subtitle_track_id")
    active = next((t for t in tracks if t["track_id"] == active_id), None)
    if active is None:
        active = tracks[0]
        project["active_subtitle_track_id"] = active["track_id"]

    # Keep active track's lines synced with top-level project["lines"]
    top_lines = project.get("lines")
    if isinstance(top_lines, list) and (top_lines or not active.get("lines")):
        active["lines"] = copy.deepcopy(top_lines)
        active["line_style_overrides"] = copy.deepcopy(project.get("line_style_overrides") or {})
    elif active.get("lines"):
        project["lines"] = copy.deepcopy(active["lines"])
        project["line_style_overrides"] = copy.deepcopy(active.get("line_style_overrides") or {})

    project["activeSoloSubtitleTrackId"] = solo_subtitle_track_id(project)
    return tracks


def solo_subtitle_track_id(project: dict) -> Optional[str]:
    """Resolve exactly one preview track without mutating editor data or history."""
    tracks = project.get("subtitle_tracks") or []
    if not tracks:
        return None
    requested = project.get("activeSoloSubtitleTrackId")
    return next(
        (str(t["track_id"]) for t in tracks if t.get("track_id") == requested),
        str(tracks[0]["track_id"]),
    )


def subtitle_preview_project(project: dict) -> dict:
    """Select only Solo lines; live editor lines are authoritative for the edit track."""
    tid = solo_subtitle_track_id(project)
    if tid is None:
        return project
    track = next(t for t in project["subtitle_tracks"] if str(t.get("track_id")) == tid)
    preview = dict(project)
    editing = tid == project.get("active_subtitle_track_id")
    preview["lines"] = project.get("lines", []) if editing else (track.get("lines") or [])
    preview["line_style_overrides"] = (
        project.get("line_style_overrides") or {} if editing
        else track.get("line_style_overrides") or {}
    )
    preview["style_preset"] = {**(project.get("style_preset") or {}), **(track.get("style_override") or {})}
    return preview


def get_active_subtitle_track(project: dict) -> dict:
    tracks = ensure_subtitle_tracks(project)
    aid = project.get("active_subtitle_track_id")
    return next((t for t in tracks if t["track_id"] == aid), tracks[0])


def flush_active_track_from_project(project: dict, *, raw_lyrics: Optional[str] = None) -> dict:
    """Copies top-level `project["lines"]` and `line_style_overrides` back into the active track."""
    tracks = ensure_subtitle_tracks(project)
    aid = project.get("active_subtitle_track_id")
    active = next((t for t in tracks if t["track_id"] == aid), tracks[0])
    active["lines"] = copy.deepcopy(project.get("lines") or [])
    active["line_style_overrides"] = copy.deepcopy(project.get("line_style_overrides") or {})
    if raw_lyrics is not None:
        active["raw_lyrics"] = raw_lyrics
    elif active["lines"] and not str(active.get("raw_lyrics") or "").strip():
        active["raw_lyrics"] = lines_to_raw_lyrics(active["lines"])
    return active


def switch_active_subtitle_track(
    project: dict,
    target_track_id: str,
    *,
    current_raw_lyrics: Optional[str] = None,
) -> dict:
    """Flushes current active track, switches to `target_track_id`, and mirrors its lines to top-level."""
    tracks = ensure_subtitle_tracks(project)
    flush_active_track_from_project(project, raw_lyrics=current_raw_lyrics)
    target = next((t for t in tracks if t["track_id"] == target_track_id), None)
    if target is None:
        raise KeyError(f"Subtitle track not found: {target_track_id}")
    project["active_subtitle_track_id"] = target["track_id"]
    project["lines"] = copy.deepcopy(target.get("lines") or [])
    project["line_style_overrides"] = copy.deepcopy(target.get("line_style_overrides") or {})
    return target


def create_subtitle_track(
    project: dict,
    name: str,
    lines: List[dict],
    *,
    kind: str = "standard",
    lang: Optional[str] = None,
    source_path: Optional[str] = None,
    raw_lyrics: Optional[str] = None,
    activate: bool = True,
    current_raw_lyrics: Optional[str] = None,
) -> dict:
    """Creates and appends a new subtitle track (up to MAX_SUBTITLE_TRACKS = 5)."""
    tracks = ensure_subtitle_tracks(project)
    flush_active_track_from_project(project, raw_lyrics=current_raw_lyrics)
    if len(tracks) >= MAX_SUBTITLE_TRACKS:
        raise ValueError(f"Cannot create track: max {MAX_SUBTITLE_TRACKS} subtitle tracks allowed")

    tid = next_subtitle_track_id(project)
    clean_lines = _namespace_track_ids(copy.deepcopy(lines), tid)
    trk = {
        "track_id": tid,
        "name": (name or tid).strip() or tid,
        "kind": kind if kind in TRACK_KIND_PRESETS else "custom",
        "lang": lang,
        "source_path": source_path,
        "raw_lyrics": raw_lyrics if raw_lyrics is not None else lines_to_raw_lyrics(clean_lines),
        "visible": True,
        "locked": False,
        "color": color_for_track_id(tid, len(tracks)),
        "lines": clean_lines,
        "style_override": None,
        "line_style_overrides": {},
    }
    tracks.append(trk)
    if activate:
        project["active_subtitle_track_id"] = tid
        project["lines"] = copy.deepcopy(clean_lines)
        project["line_style_overrides"] = {}
    return trk


def remove_subtitle_track(project: dict, track_id: str) -> dict:
    """Removes a subtitle track (keeps at least 1 track) and returns the newly active track."""
    tracks = ensure_subtitle_tracks(project)
    if len(tracks) <= 1:
        raise ValueError("Cannot delete the last remaining subtitle track")
    flush_active_track_from_project(project)
    idx = next((i for i, t in enumerate(tracks) if t["track_id"] == track_id), None)
    if idx is None:
        raise KeyError(f"Subtitle track not found: {track_id}")
    was_active = project.get("active_subtitle_track_id") == track_id
    tracks.pop(idx)
    project["activeSoloSubtitleTrackId"] = solo_subtitle_track_id(project)
    if was_active:
        new_active = tracks[min(idx, len(tracks) - 1)]
        project["active_subtitle_track_id"] = new_active["track_id"]
        project["lines"] = copy.deepcopy(new_active.get("lines") or [])
        project["line_style_overrides"] = copy.deepcopy(new_active.get("line_style_overrides") or {})
        return new_active
    return get_active_subtitle_track(project)


def _namespace_track_ids(lines: List[dict], track_id: str) -> List[dict]:
    """Ensures line_id and token_id are unique within the track and clean."""
    prefix = track_id.lower()
    for l_idx, ln in enumerate(lines):
        lid = str(ln.get("line_id") or f"line_{l_idx + 1}")
        if not lid.startswith(f"{prefix}_"):
            lid = f"{prefix}_L{l_idx + 1:03d}"
        ln["line_id"] = lid
        for t_idx, tok in enumerate(ln.get("tokens") or []):
            tok["token_id"] = f"{lid}_T{t_idx + 1:02d}"
            tok.setdefault("sub_curves", [])
    return lines


def derive_phonetic_only_lines(source_lines, *, phonetic_scheme="pinyin", pinyin_tone_mode="toned", jyutping_show_tones=True):
    """Explicit scheme derivation; copy all timing/curve/line metadata and preserve non-Han indices."""
    from app.phonetics import generate_phonetics, is_han_char
    result = copy.deepcopy(list(source_lines or []))
    for line in result:
        tokens = line.get("tokens") or []
        text = "".join(str(t.get("text") or "") for t in tokens)
        readings = generate_phonetics(text, phonetic_scheme, pinyin_tone_mode, jyutping_show_tones)
        offset = 0
        for index, token in enumerate(tokens):
            original = str(token.get("text") or "")
            values = readings[offset:offset+len(original)]
            offset += len(original)
            pieces = [reading if is_han_char(char) and reading else char for char, reading in zip(original, values)]
            converted = "".join(pieces)
            if converted and original and is_han_char(original[-1]) and index+1 < len(tokens):
                following = str(tokens[index+1].get("text") or "")
                if following and is_han_char(following[0]):
                    converted += " "
            token["text"] = converted
            token["ruby"] = None
            token["lang"] = "yue" if phonetic_scheme == "jyutping" else "zh"
    return result


def derive_ruby_only_lines(
    source_lines: Sequence[dict],
    *,
    lang_hint: Optional[str] = None,
) -> List[dict]:
    """
    Derives a phonetic-only (Ruby / Pinyin / Jyutping) subtitle track from `source_lines`,
    promoting each token's phonetic reading to its primary `text` while preserving exact
    per-token karaoke timings and melisma `sub_curves`.
    """
    derived: List[dict] = []
    for l_idx, src_line in enumerate(source_lines or []):
        new_toks: List[dict] = []
        for t_idx, tok in enumerate(src_line.get("tokens") or []):
            orig_txt = str(tok.get("text") or "")
            ruby = str(tok.get("ruby") or "").strip()
            if not ruby and orig_txt and not is_punctuation_or_space(orig_txt):
                g2p = tokenize_and_g2p(orig_txt, language_hint=lang_hint or tok.get("lang"))
                ruby = " ".join(str(g.ruby or g.text) for g in g2p if (g.ruby or g.text)).strip()
            out_txt = ruby if ruby else orig_txt
            new_toks.append(
                {
                    "token_id": f"ruby_L{l_idx + 1:03d}_T{t_idx + 1:02d}",
                    "text": out_txt,
                    "ruby": None,
                    "lang": str(tok.get("lang") or lang_hint or "zh"),
                    "start_ms": int(tok.get("start_ms", 0)),
                    "end_ms": int(tok.get("end_ms", 0)),
                    "confidence": float(tok.get("confidence", 1.0)),
                    "status": str(tok.get("status", "verified")),
                    "review_reason": tok.get("review_reason"),
                    "sub_curves": copy.deepcopy(tok.get("sub_curves") or []),
                }
            )
        ln_copy = {
            "line_id": f"ruby_L{l_idx + 1:03d}",
            "role": str(src_line.get("role") or "default"),
            "layout_slot": str(src_line.get("layout_slot") or "auto"),
            "start_ms": int(src_line.get("start_ms", 0)),
            "end_ms": int(src_line.get("end_ms", 0)),
            "pre_roll_ms": int(src_line.get("pre_roll_ms", 1200)),
            "post_roll_ms": int(src_line.get("post_roll_ms", 450)),
            "countdown_dots": bool(src_line.get("countdown_dots", True)),
            "translation_text": None,
            "tokens": new_toks,
        }
        _recompute_line_bounds(ln_copy)
        derived.append(ln_copy)
    return derived


@dataclass
class LineMatchInfo:
    target_track_id: str
    target_track_name: str
    target_line_index: int
    target_line_id: str
    target_text: str
    src_singable_count: int
    target_singable_count: int
    exact_token_match: bool
    match_reason: str  # "same_index" | "time_overlap" | "fallback"


def _singable_indices(tokens: Sequence[dict], ignore_punctuation: bool) -> List[int]:
    if not ignore_punctuation:
        return list(range(len(tokens)))
    idxs = [i for i, t in enumerate(tokens) if not is_punctuation_or_space(str(t.get("text") or ""))]
    return idxs if idxs else list(range(len(tokens)))


def find_matching_line_index(
    src_line: dict,
    src_line_index: int,
    target_lines: Sequence[dict],
) -> Tuple[Optional[int], str]:
    """
    Finds the best matching line index in `target_lines` for `src_line`:
    1. Prefer same index when target has that index and either line counts match or overlap is non-zero.
    2. Otherwise pick the line with highest time-interval overlap (IoU / intersection).
    3. Fallback to clamped `src_line_index`.
    """
    if not target_lines:
        return None, "empty"

    s0 = int(src_line.get("start_ms", 0))
    s1 = max(s0 + 1, int(src_line.get("end_ms", s0 + 1)))

    if 0 <= src_line_index < len(target_lines):
        cand = target_lines[src_line_index]
        c0 = int(cand.get("start_ms", 0))
        c1 = max(c0 + 1, int(cand.get("end_ms", c0 + 1)))
        inter = max(0, min(s1, c1) - max(s0, c0))
        if inter > 0:
            return src_line_index, "same_index"

    best_idx: Optional[int] = None
    best_score = 0.0
    for idx, cand in enumerate(target_lines):
        c0 = int(cand.get("start_ms", 0))
        c1 = max(c0 + 1, int(cand.get("end_ms", c0 + 1)))
        inter = max(0, min(s1, c1) - max(s0, c0))
        if inter <= 0:
            continue
        union = max(1, max(s1, c1) - min(s0, c0))
        score = inter / float(union)
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx is not None:
        return best_idx, "time_overlap"

    if 0 <= src_line_index < len(target_lines):
        return src_line_index, "same_index"
    return len(target_lines) - 1, "fallback"


def preview_line_matches(
    project: dict,
    src_track_id: str,
    src_line_index: int,
    *,
    ignore_punctuation: bool = True,
) -> List[LineMatchInfo]:
    """Computes default line match previews across all other subtitle tracks."""
    tracks = ensure_subtitle_tracks(project)
    src_trk = next((t for t in tracks if t["track_id"] == src_track_id), None)
    if src_trk is None:
        return []
    src_lines = src_trk.get("lines") or []
    if not (0 <= src_line_index < len(src_lines)):
        return []
    src_line = src_lines[src_line_index]
    src_cnt = len(_singable_indices(src_line.get("tokens") or [], ignore_punctuation))

    results: List[LineMatchInfo] = []
    for trk in tracks:
        if trk["track_id"] == src_track_id:
            continue
        t_lines = trk.get("lines") or []
        m_idx, reason = find_matching_line_index(src_line, src_line_index, t_lines)
        if m_idx is None:
            continue
        t_line = t_lines[m_idx]
        t_cnt = len(_singable_indices(t_line.get("tokens") or [], ignore_punctuation))
        results.append(
            LineMatchInfo(
                target_track_id=trk["track_id"],
                target_track_name=str(trk.get("name") or trk["track_id"]),
                target_line_index=m_idx,
                target_line_id=str(t_line.get("line_id") or ""),
                target_text=_line_plain_text(t_line),
                src_singable_count=src_cnt,
                target_singable_count=t_cnt,
                exact_token_match=(src_cnt > 0 and src_cnt == t_cnt),
                match_reason=reason,
            )
        )
    return results


def _estimate_token_weight(tok: dict) -> float:
    txt = str(tok.get("text") or "").strip()
    if not txt:
        return 0.2
    if is_punctuation_or_space(txt):
        return 0.15
    # ASCII word (English / Malay / Pinyin syllable) vs single CJK char
    if txt.isascii():
        return max(0.6, min(3.0, len(txt) * 0.35))
    return max(1.0, float(len(txt)))


def propagate_line_calibration(
    src_line: dict,
    target_line: dict,
    *,
    ignore_punctuation: bool = True,
    copy_sub_curves: bool = True,
    shift_to_target_start: bool = False,
) -> dict:
    """
    Applies karaoke calibration timings from `src_line` onto `target_line` (in-place)
    and returns a summary dict `{"mode": "exact_1to1" | "proportional", "tokens_updated": int}`.

    - If singable token counts match: 1:1 exact per-token timing & sub_curves copy,
      with punctuation tokens attached smoothly to adjacent singable boundaries.
    - If token counts differ: inherits source line span (or shifts relative rhythm to
      `target_line["start_ms"]` when `shift_to_target_start=True`) and distributes target
      tokens monotonically by phoneme/character weight.
    """
    src_toks = src_line.get("tokens") or []
    tgt_toks = target_line.get("tokens") or []
    if not src_toks or not tgt_toks:
        return {"mode": "skipped", "tokens_updated": 0}

    src_start = int(src_toks[0]["start_ms"])
    src_end = max(src_start + len(tgt_toks) * 20, max(int(t["end_ms"]) for t in src_toks))
    anchor_delta = (int(target_line.get("start_ms", src_start)) - src_start) if shift_to_target_start else 0

    src_sig = _singable_indices(src_toks, ignore_punctuation)
    tgt_sig = _singable_indices(tgt_toks, ignore_punctuation)

    if len(src_sig) == len(tgt_sig) and len(src_sig) > 0:
        # 1:1 exact singable token mapping
        sig_pos_map: Dict[int, int] = {t_i: s_i for s_i, t_i in zip(src_sig, tgt_sig)}
        for t_idx, tok in enumerate(tgt_toks):
            if t_idx in sig_pos_map:
                st = src_toks[sig_pos_map[t_idx]]
                ns = max(0, int(st["start_ms"]) + anchor_delta)
                ne = max(ns + 20, int(st["end_ms"]) + anchor_delta)
                tok["start_ms"] = ns
                tok["end_ms"] = ne
                tok["confidence"] = 1.0
                tok["status"] = "verified"
                tok["review_reason"] = None
                if copy_sub_curves:
                    tok["sub_curves"] = copy.deepcopy(st.get("sub_curves") or [])
                else:
                    tok["sub_curves"] = []

        # Attach non-singable (punctuation/space) tokens cleanly between neighbors
        for t_idx, tok in enumerate(tgt_toks):
            if t_idx in sig_pos_map:
                continue
            prev_sig = max((i for i in tgt_sig if i < t_idx), default=None)
            next_sig = min((i for i in tgt_sig if i > t_idx), default=None)
            if prev_sig is not None:
                ps = int(tgt_toks[prev_sig]["end_ms"])
                pe = int(tgt_toks[next_sig]["start_ms"]) if next_sig is not None else ps + 40
                tok["start_ms"] = ps
                tok["end_ms"] = max(ps + 20, min(pe, ps + 60)) if pe > ps + 20 else ps + 20
            elif next_sig is not None:
                ne = int(tgt_toks[next_sig]["start_ms"])
                tok["start_ms"] = max(0, ne - 40)
                tok["end_ms"] = max(tok["start_ms"] + 20, ne)
            tok["confidence"] = 1.0
            tok["status"] = "verified"
            tok["review_reason"] = None
            tok["sub_curves"] = []

        _recompute_line_bounds(target_line)
        return {"mode": "exact_1to1", "tokens_updated": len(tgt_toks)}

    # Proportional distribution across calibrated line span
    out_start = max(0, src_start + anchor_delta)
    out_end = max(out_start + len(tgt_toks) * 20, src_end + anchor_delta)
    total_span = float(out_end - out_start)
    weights = [_estimate_token_weight(t) for t in tgt_toks]
    total_w = sum(weights) or 1.0

    cursor = float(out_start)
    n = len(tgt_toks)
    for idx, (tok, w) in enumerate(zip(tgt_toks, weights)):
        s_ms = int(round(cursor))
        if idx == n - 1:
            e_ms = max(s_ms + 20, out_end)
        else:
            remain_min = (n - 1 - idx) * 20
            raw_e = int(round(cursor + (w / total_w) * total_span))
            e_ms = max(s_ms + 20, min(out_end - remain_min, raw_e))
        tok["start_ms"] = s_ms
        tok["end_ms"] = e_ms
        tok["confidence"] = 0.92
        tok["status"] = "verified"
        tok["review_reason"] = None
        tok["sub_curves"] = []
        cursor = float(e_ms)

    _recompute_line_bounds(target_line)
    return {"mode": "proportional", "tokens_updated": len(tgt_toks)}


def apply_line_calibration_to_targets(
    project: dict,
    src_track_id: str,
    src_line_index: int,
    targets: Sequence[Tuple[str, int]],
    *,
    ignore_punctuation: bool = True,
    copy_sub_curves: bool = True,
    shift_to_target_start: bool = False,
) -> Dict[str, dict]:
    """
    Propagates `src_track_id`'s `src_line_index` calibration to each `(target_track_id, target_line_index)`
    in `targets`, keeping `project["lines"]` mirrored if the active track was modified.
    """
    tracks = ensure_subtitle_tracks(project)
    flush_active_track_from_project(project)
    src_trk = next((t for t in tracks if t["track_id"] == src_track_id), None)
    if src_trk is None:
        return {}
    src_lines = src_trk.get("lines") or []
    if not (0 <= src_line_index < len(src_lines)):
        return {}
    src_line = copy.deepcopy(src_lines[src_line_index])

    report: Dict[str, dict] = {}
    active_id = project.get("active_subtitle_track_id")
    for tgt_tid, tgt_lidx in targets:
        if tgt_tid == src_track_id and tgt_lidx == src_line_index:
            continue
        tgt_trk = next((t for t in tracks if t["track_id"] == tgt_tid), None)
        if tgt_trk is None or tgt_trk.get("locked"):
            continue
        t_lines = tgt_trk.get("lines") or []
        if not (0 <= tgt_lidx < len(t_lines)):
            continue
        # When applying within the same track to another line (e.g. repeated chorus),
        # automatically shift to target line's start time unless explicitly overridden.
        eff_shift = True if tgt_tid == src_track_id else shift_to_target_start
        res = propagate_line_calibration(
            src_line,
            t_lines[tgt_lidx],
            ignore_punctuation=ignore_punctuation,
            copy_sub_curves=copy_sub_curves,
            shift_to_target_start=eff_shift,
        )
        report[f"{tgt_tid}#{tgt_lidx + 1}"] = res
        if tgt_tid == active_id:
            project["lines"] = copy.deepcopy(t_lines)

    return report
