from __future__ import annotations

import hashlib
import json
import os
import uuid
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from ai_worker.process_utils import check_cancel, run_cancellable
from ai_worker.platform_utils import resolve_binary, subprocess_no_window_kwargs

VIDEO_EXTENSIONS = (
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".flv",
    ".m4v",
    ".wmv",
    ".ts",
    ".mts",
    ".m2ts",
    ".mpg",
    ".mpeg",
    ".3gp",
    ".ogv",
)
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aiff")

_VIDEO_GLOB = " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)
_IMAGE_GLOB = " ".join(f"*{ext}" for ext in IMAGE_EXTENSIONS)
_AUDIO_GLOB = " ".join(f"*{ext}" for ext in AUDIO_EXTENSIONS)

MEDIA_SOURCE_DIALOG_FILTER = (
    f"Audio & Video ({_AUDIO_GLOB} {_VIDEO_GLOB});;"
    f"Video ({_VIDEO_GLOB});;"
    f"Audio ({_AUDIO_GLOB});;"
    "All Files (*)"
)
VIDEO_AND_IMAGE_DIALOG_FILTER = (
    f"Video & Image ({_VIDEO_GLOB} {_IMAGE_GLOB});;"
    f"Video ({_VIDEO_GLOB});;"
    f"Image ({_IMAGE_GLOB});;"
    "All Files (*)"
)
VIDEO_ONLY_DIALOG_FILTER = f"Video ({_VIDEO_GLOB});;All Files (*)"
LYRICS_SUBTITLE_DIALOG_FILTER = (
    "Lyrics & Subtitles (*.txt *.srt *.lrc);;"
    "SRT Subtitles (*.srt);;"
    "Text / LRC (*.txt *.lrc);;"
    "All Files (*)"
)

_SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_LRC_TIME_RE = re.compile(r"^\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]\s*(.*)$")
_ROLE_PREFIX_RE = re.compile(r"^\[(男|女|合|M|F|C|Male|Female|Chorus)\]\s*(.*)$", re.IGNORECASE)
_HTML_ASS_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]*\}")

_DEFAULT_MEDIA_CACHE = Path(tempfile.gettempdir()) / "lyricpulse_media_cache"


def _resolve_ffmpeg() -> str:
    ffmpeg_bin = resolve_binary("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary was not found on PATH")
    return ffmpeg_bin


def is_video_file(path: str | Path | None) -> bool:
    if not path:
        return False
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def is_image_file(path: str | Path | None) -> bool:
    if not path:
        return False
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            den = float(den_s)
            return float(num_s) / den if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def probe_media_info(media_path: str | Path, cancel_cb=None) -> dict:
    check_cancel(cancel_cb)
    """Probes video/audio stream presence, resolution, fps, and duration_ms via ffprobe/ffmpeg."""
    src = Path(media_path)
    info = {
        "has_video": False,
        "has_audio": False,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "duration_ms": 0,
    }
    if not src.exists():
        return info

    ffprobe_bin = resolve_binary("ffprobe")
    if ffprobe_bin:
        proc = run_cancellable(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate",
                "-of",
                "json",
                str(src),
            ],
            cancel_cb=cancel_cb, timeout=30.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
                fmt_dur = parsed.get("format", {}).get("duration")
                if fmt_dur is not None:
                    info["duration_ms"] = max(0, int(round(float(fmt_dur) * 1000.0)))
                for stream in parsed.get("streams", []):
                    ctype = stream.get("codec_type")
                    if ctype == "video":
                        info["has_video"] = True
                        if not info["width"]:
                            info["width"] = int(stream.get("width") or 0)
                            info["height"] = int(stream.get("height") or 0)
                        if not info["fps"]:
                            fps = _parse_fps(str(stream.get("avg_frame_rate") or ""))
                            if fps <= 0.0:
                                fps = _parse_fps(str(stream.get("r_frame_rate") or ""))
                            info["fps"] = round(fps, 3)
                    elif ctype == "audio":
                        info["has_audio"] = True
                return info
            except Exception:
                pass

    ffmpeg_bin = resolve_binary("ffmpeg")
    if not ffmpeg_bin:
        return info

    proc = run_cancellable(
        [ffmpeg_bin, "-hide_banner", "-i", str(src)],
        cancel_cb=cancel_cb, timeout=30.0,
    )
    stderr = proc.stderr or ""
    dur_m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if dur_m:
        hrs, mins, secs = int(dur_m.group(1)), int(dur_m.group(2)), float(dur_m.group(3))
        info["duration_ms"] = max(0, int(round((hrs * 3600 + mins * 60 + secs) * 1000.0)))
    vid_m = re.search(r"Stream #.*Video:.*?,\s*(\d+)x(\d+)", stderr)
    if vid_m:
        info["has_video"] = True
        info["width"] = int(vid_m.group(1))
        info["height"] = int(vid_m.group(2))
        fps_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:fps|tbr)", stderr[vid_m.start() :])
        if fps_m:
            info["fps"] = float(fps_m.group(1))
    if re.search(r"Stream #.*Audio:", stderr):
        info["has_audio"] = True
    return info


def _media_cache_key(src: Path, extra: str) -> str:
    st = src.stat()
    raw = f"{src.resolve()}:{st.st_mtime_ns}:{st.st_size}:{extra}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


def ensure_processable_wav(
    media_path: str | Path,
    cache_dir: Optional[str | Path] = None,
    target_sr: int = 44100,
    cancel_cb=None,
) -> Path:
    """
    Ensures any audio or mainstream video file can be read by soundfile/AI models.
    Audio files already supported by soundfile are returned as-is; video files or exotic
    containers are demuxed/transcoded to cached PCM_16 stereo WAV via FFmpeg.
    Silent videos automatically yield a zero-amplitude WAV matching video duration.
    """
    check_cancel(cancel_cb)
    src = Path(media_path)
    if not src.exists():
        raise FileNotFoundError(f"Media file not found: {src}")

    if not is_video_file(src):
        try:
            sf.info(str(src))
            return src
        except Exception:
            pass

    out_dir = Path(cache_dir) if cache_dir is not None else _DEFAULT_MEDIA_CACHE
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = _media_cache_key(src, f"wav:{target_sr}")
    safe_stem = src.stem[:64] or "audio"
    out_wav = out_dir / f"{safe_stem}_{digest}.wav"
    if out_wav.exists() and out_wav.stat().st_size > 44:
        return out_wav

    ffmpeg_bin = _resolve_ffmpeg()
    partial = out_dir / f".{safe_stem}_{uuid.uuid4().hex}.partial.wav"
    try:
        proc = run_cancellable(
            [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
             "-vn", "-acodec", "pcm_s16le", "-ar", str(target_sr), "-ac", "2", str(partial)],
            cancel_cb=cancel_cb,
        )
        check_cancel(cancel_cb)
        if proc.returncode == 0 and partial.exists() and partial.stat().st_size > 44:
            os.replace(partial, out_wav)
            return out_wav
        media_meta = probe_media_info(src, cancel_cb=cancel_cb)
        if media_meta.get("has_video") and not media_meta.get("has_audio"):
            dur_ms = max(1000, int(media_meta.get("duration_ms") or 5000))
            num_frames = max(1, int(round((dur_ms / 1000.0) * target_sr)))
            silence = np.zeros((num_frames, 2), dtype=np.float32)
            sf.write(str(partial), silence, target_sr, subtype="PCM_16")
            check_cancel(cancel_cb)
            os.replace(partial, out_wav)
            return out_wav
        err = (proc.stderr or "").strip() or f"ffmpeg exited with code {proc.returncode}"
        raise RuntimeError(f"Failed to extract audio from media '{src}': {err}")
    finally:
        partial.unlink(missing_ok=True)


def extract_video_preview_frame(
    video_path: str | Path,
    time_ms: int = 300,
    cache_dir: Optional[str | Path] = None,
) -> Optional[Path]:
    """Extracts and caches a single PNG frame from a video file for preview stage backdrop."""
    src = Path(video_path)
    if not src.exists():
        return None

    out_dir = Path(cache_dir) if cache_dir is not None else _DEFAULT_MEDIA_CACHE
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = _media_cache_key(src, f"frame:{int(time_ms)}")
    safe_stem = src.stem[:64] or "frame"
    out_png = out_dir / f"{safe_stem}_{digest}.png"
    if out_png.exists() and out_png.stat().st_size > 0:
        return out_png

    ffmpeg_bin = resolve_binary("ffmpeg")
    if not ffmpeg_bin:
        return None

    sec_str = f"{max(0, int(time_ms)) / 1000.0:.3f}"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            sec_str,
            "-i",
            str(src),
            "-frames:v",
            "1",
            str(out_png),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **subprocess_no_window_kwargs(),
    )
    if proc.returncode == 0 and out_png.exists() and out_png.stat().st_size > 0:
        return out_png

    # Fallback to first frame when seek timestamp exceeds short clip duration
    proc_zero = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            "0",
            "-i",
            str(src),
            "-frames:v",
            "1",
            str(out_png),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **subprocess_no_window_kwargs(),
    )
    if proc_zero.returncode == 0 and out_png.exists() and out_png.stat().st_size > 0:
        return out_png
    return None


def _srt_hms_to_ms(h: str, m: str, s: str, ms: str) -> int:
    ms_padded = int(ms.ljust(3, "0")[:3])
    return ((int(h) * 3600 + int(m) * 60 + int(s)) * 1000) + ms_padded


def _extract_role_prefix(line: str) -> tuple[str, str]:
    m = _ROLE_PREFIX_RE.match(line.strip())
    if not m:
        return "default", line.strip()
    tag = m.group(1).lower()
    if tag in ("男", "m", "male"):
        role = "male"
    elif tag in ("女", "f", "female"):
        role = "female"
    else:
        role = "chorus"
    return role, m.group(2).strip()


def _ass_time_to_ms(t: str) -> int:
    m = re.match(r"^\s*(\d+):(\d{2}):(\d{2})[.:](\d{1,3})\s*$", t)
    if not m:
        return 0
    hh, mm, ss, frac = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
    ms = int(frac) * 10 if len(frac) == 2 else int(frac.ljust(3, "0")[:3])
    return ((hh * 3600 + mm * 60 + ss) * 1000) + ms


def _parse_elrc_inline_tokens(raw_body: str, line_start_ms: int, offset_ms: int = 0) -> tuple[str, list[dict]]:
    """Parses `<mm:ss.xx>` enhanced-LRC inline token timestamps into `(clean_text, token_timings)`."""
    tag_re = re.compile(r"<(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?>")
    matches = list(tag_re.finditer(raw_body))
    if not matches:
        return raw_body, []

    def _m_to_ms(m: re.Match) -> int:
        mins, secs = int(m.group(1)), int(m.group(2))
        frac = m.group(3) or "0"
        ms_val = int(frac.ljust(3, "0")[:3]) if len(frac) != 2 else int(frac) * 10
        return max(0, ((mins * 60 + secs) * 1000) + ms_val + offset_ms)

    spans: list[tuple[int, str]] = []
    # Leading text before first <tag> if any
    prefix = raw_body[: matches[0].start()]
    if prefix:
        spans.append((line_start_ms, prefix))
    trailing_end: Optional[int] = None
    for idx, m in enumerate(matches):
        t_ms = _m_to_ms(m)
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_body)
        seg_txt = raw_body[m.end() : seg_end]
        if seg_txt:
            spans.append((t_ms, seg_txt))
        elif idx == len(matches) - 1:
            trailing_end = t_ms

    tok_timings: list[dict] = []
    for i, (ts, seg_txt) in enumerate(spans):
        if i + 1 < len(spans):
            te = max(ts + 20, spans[i + 1][0])
        elif trailing_end is not None and trailing_end > ts:
            te = trailing_end
        else:
            te = ts + 300
        tok_timings.append({"text": seg_txt, "start_ms": ts, "end_ms": te})
    clean = "".join(t["text"] for t in tok_timings).strip()
    return clean, tok_timings


def parse_srt_or_lrc_lyrics(raw_content: str, suffix: str = ".srt") -> tuple[str, list[dict]]:
    """
    Parses `.srt` subtitles, `[mm:ss.xx]` `.lrc`/`.elrc` lyrics, `.ass` dialogues, or plain `.txt` lyrics.
    Returns `(clean_lyrics_text, cues)` where each cue is:
    `{"start_ms": int, "end_ms": int, "text": str, "role": str, ...}` and optional `"token_timings"`.
    """
    text = raw_content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    ext = (suffix or "").lower()

    if ext == ".ass" or any(ln.lstrip().startswith("Dialogue:") for ln in text.splitlines()):
        cues: list[dict] = []
        clean_lines: list[str] = []
        k_tag_re = re.compile(r"\{[^}]*\\(?:kf|ko|k)(\d+)[^}]*\}", re.IGNORECASE)
        for ln in text.splitlines():
            st = ln.strip()
            if not st.startswith("Dialogue:"):
                continue
            parts = st[len("Dialogue:") :].split(",", 9)
            if len(parts) < 10:
                continue
            start_ms = _ass_time_to_ms(parts[1])
            end_ms = max(start_ms + 200, _ass_time_to_ms(parts[2]))
            style_name = parts[3].strip().lower()
            raw_dialogue = parts[9].replace("\\N", " ").replace("\\n", " ").strip()
            if not raw_dialogue:
                continue
            # Internal phonetic outlines are graphics, not lyric cues. The legacy parsing
            # path below remains unchanged for every ordinary text/karaoke event.
            if parts[4].strip() == "LyricPulse_PhoneticOutline" and style_name == "ktv_ruby" and r"\p1" in raw_dialogue:
                continue

            # Extract \k/\kf/\ko karaoke segments if present
            token_timings: list[dict] = []
            k_matches = list(k_tag_re.finditer(raw_dialogue))
            if k_matches:
                cur_ms = start_ms
                for i, km in enumerate(k_matches):
                    dur_ms = max(20, int(km.group(1)) * 10)
                    seg_end = k_matches[i + 1].start() if i + 1 < len(k_matches) else len(raw_dialogue)
                    seg_txt = _HTML_ASS_TAG_RE.sub("", raw_dialogue[km.end() : seg_end])
                    if seg_txt:
                        token_timings.append(
                            {"text": seg_txt, "start_ms": cur_ms, "end_ms": cur_ms + dur_ms}
                        )
                    cur_ms += dur_ms

            body = _HTML_ASS_TAG_RE.sub("", raw_dialogue).strip()
            if not body:
                continue
            role, body_no_role = _extract_role_prefix(body)
            if role == "default":
                if "male" in style_name and "female" not in style_name:
                    role = "male"
                elif "female" in style_name:
                    role = "female"
                elif "chorus" in style_name:
                    role = "chorus"
            clean_lines.append(body)
            cue_item: dict = {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": body_no_role or body,
                "raw_text": body,
                "role": role,
            }
            if token_timings:
                cue_item["token_timings"] = token_timings
            cues.append(cue_item)
        if cues:
            cues.sort(key=lambda c: c["start_ms"])
            return "\n".join(clean_lines), cues

    has_srt_timestamps = bool(_SRT_TIME_RE.search(text))

    if ext == ".srt" or has_srt_timestamps:
        blocks = re.split(r"\n\s*\n", text.strip())
        cues: list[dict] = []
        clean_lines: list[str] = []
        for blk in blocks:
            raw_lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            if not raw_lines:
                continue
            ts_idx = -1
            ts_match = None
            for idx, ln in enumerate(raw_lines):
                m = _SRT_TIME_RE.search(ln)
                if m:
                    ts_idx = idx
                    ts_match = m
                    break
            if ts_match is None:
                continue
            start_ms = _srt_hms_to_ms(ts_match.group(1), ts_match.group(2), ts_match.group(3), ts_match.group(4))
            end_ms = _srt_hms_to_ms(ts_match.group(5), ts_match.group(6), ts_match.group(7), ts_match.group(8))
            body_lines = [
                _HTML_ASS_TAG_RE.sub("", ln).strip()
                for ln in raw_lines[ts_idx + 1 :]
            ]
            body = " ".join(ln for ln in body_lines if ln).strip()
            if not body:
                continue
            role, body_no_role = _extract_role_prefix(body)
            clean_lines.append(body)
            cues.append(
                {
                    "start_ms": start_ms,
                    "end_ms": max(start_ms + 250, end_ms),
                    "text": body_no_role or body,
                    "raw_text": body,
                    "role": role,
                }
            )
        return "\n".join(clean_lines), cues

    if ext in (".lrc", ".elrc") or any(_LRC_TIME_RE.match(ln.strip()) for ln in text.splitlines()):
        cues = []
        offset_ms = 0
        seq_counter = 0
        multi_tag_re = re.compile(r"^\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]\s*")
        offset_tag_re = re.compile(r"^\[offset\s*:\s*([+-]?\d+)\]$", re.IGNORECASE)
        meta_tag_re = re.compile(r"^\[[a-zA-Z]{1,12}:[^\]]*\]$")

        for ln in text.splitlines():
            st = ln.strip()
            if not st:
                continue
            off_m = offset_tag_re.match(st)
            if off_m:
                try:
                    offset_ms = int(off_m.group(1))
                except ValueError:
                    pass
                continue

            ts_list: list[int] = []
            rem = st
            while True:
                tm = multi_tag_re.match(rem)
                if not tm:
                    break
                mins = int(tm.group(1))
                secs = int(tm.group(2))
                frac = tm.group(3) or "0"
                ms_val = int(frac.ljust(3, "0")[:3]) if len(frac) != 2 else int(frac) * 10
                t_ms = max(0, ((mins * 60 + secs) * 1000) + ms_val + offset_ms)
                ts_list.append(t_ms)
                rem = rem[tm.end() :]

            if ts_list:
                elrc_clean, elrc_toks = _parse_elrc_inline_tokens(rem, ts_list[0], offset_ms=offset_ms)
                body = _HTML_ASS_TAG_RE.sub("", elrc_clean if elrc_toks else rem).strip()
                if not body:
                    # Trailing / instrumental blank LRC timestamp marker (e.g. "[02:33.99] ")
                    if cues:
                        mark_ms = max(ts_list)
                        if mark_ms > cues[-1]["start_ms"] + 250:
                            prev_end = cues[-1].get("explicit_end_ms")
                            cues[-1]["explicit_end_ms"] = (
                                mark_ms if prev_end is None else min(prev_end, mark_ms)
                            )
                    continue
                role, body_no_role = _extract_role_prefix(body)
                for t_ms in ts_list:
                    seq_counter += 1
                    cue_end = max(t_ms + 3000, elrc_toks[-1]["end_ms"]) if elrc_toks else (t_ms + 3000)
                    cue_dict: dict = {
                        "start_ms": t_ms,
                        "end_ms": cue_end,
                        "text": body_no_role or body,
                        "raw_text": body,
                        "role": role,
                        "_seq": seq_counter,
                    }
                    if elrc_toks:
                        cue_dict["token_timings"] = elrc_toks
                        cue_dict["explicit_end_ms"] = elrc_toks[-1]["end_ms"]
                    cues.append(cue_dict)
            elif not meta_tag_re.match(st) and not (st.startswith("[") and st.endswith("]")):
                # Non-timestamped non-metadata fallback line
                continue

        cues.sort(key=lambda c: (c["start_ms"], c["_seq"]))
        clean_lines = [c.get("raw_text", c["text"]) for c in cues]
        for i, cue in enumerate(cues):
            cue.pop("_seq", None)
            explicit_end = cue.pop("explicit_end_ms", None)
            if i < len(cues) - 1:
                next_s = cues[i + 1]["start_ms"]
                if explicit_end is not None and explicit_end > cue["start_ms"] + 250:
                    upper = next_s - 40 if next_s > cue["start_ms"] + 290 else explicit_end
                    cue["end_ms"] = min(cue["start_ms"] + 12000, explicit_end, upper)
                elif next_s > cue["start_ms"] + 250:
                    cue["end_ms"] = min(cue["start_ms"] + 7500, next_s - 40)
            elif explicit_end is not None and explicit_end > cue["start_ms"] + 250:
                cue["end_ms"] = min(cue["start_ms"] + 12000, explicit_end)
        return "\n".join(clean_lines), cues

    return text.strip(), []

