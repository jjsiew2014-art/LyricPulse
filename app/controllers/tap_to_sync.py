from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class TapSessionState:
    active: bool = False
    speed_rate: float = 0.75              # 0.50 .. 1.50
    tap_mode: str = "hold_release"        # hold_release | rhythmic_beat
    auto_link_line: bool = True           # interior words link automatically; only last word holds & releases
    line_index: int = 0
    token_index: int = 0
    single_line_only: bool = False
    target_line_index: Optional[int] = None
    holding_start_ms: Optional[int] = None
    last_committed_end_ms: Optional[int] = None
    session_recorded_timings: Dict[str, List[Tuple[str, int, int]]] = field(default_factory=dict)


class TapToSyncController:
    """
    Live Tap-to-Sync Controller with pitch-preserved slow-motion
    (0.5x / 0.75x / 1.0x) re-recording for tricky rap, melisma, or fast verses.
    Supports both hold-and-release and single-key rhythmic beat stepping.
    """

    MIN_SPEED = 0.5
    MAX_SPEED = 1.5
    VALID_SPEEDS = (0.5, 0.75, 1.0, 1.25, 1.5)
    VALID_MODES = ("hold_release", "rhythmic_beat")

    def __init__(self) -> None:
        self.state = TapSessionState()

    def set_speed_rate(self, rate: float) -> None:
        r = round(float(rate), 2)
        if r < self.MIN_SPEED - 1e-6 or r > self.MAX_SPEED + 1e-6:
            raise ValueError(
                f"Unsupported playback speed {rate}; choose within [{self.MIN_SPEED}, {self.MAX_SPEED}]"
            )
        self.state.speed_rate = max(self.MIN_SPEED, min(self.MAX_SPEED, r))

    def set_tap_mode(self, mode: str) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported tap mode {mode}; choose from {self.VALID_MODES}")
        self.state.tap_mode = mode

    def set_auto_link_line(self, enabled: bool) -> None:
        self.state.auto_link_line = bool(enabled)

    def is_last_token_in_line(self, lines: List[dict]) -> bool:
        """Returns True if the active cursor points to the final token of its lyric line."""
        if not lines or not (0 <= self.state.line_index < len(lines)):
            return False
        tokens = lines[self.state.line_index].get("tokens", [])
        if not tokens:
            return False
        return self.state.token_index >= len(tokens) - 1

    def start_session(
        self,
        line_index: int = 0,
        token_index: int = 0,
        single_line_only: bool = False,
    ) -> None:
        self.state.active = True
        self.state.line_index = max(0, line_index)
        self.state.token_index = max(0, token_index)
        self.state.single_line_only = single_line_only
        self.state.target_line_index = line_index if single_line_only else None
        self.state.holding_start_ms = None
        self.state.last_committed_end_ms = None
        self.state.session_recorded_timings.clear()

    def start_line_session(
        self,
        line_index: int,
        lines: List[dict],
        lead_in_ms: int = 1500,
        single_line_only: bool = False,
    ) -> int:
        """
        Starts a Tap-to-Sync session anchored at `line_index` and returns the
        recommended seek position (`max(0, line_start_ms - lead_in_ms)`) so the user
        hears a lead-in before tapping the first word.
        """
        clamped_idx = max(0, min(line_index, max(0, len(lines) - 1)))
        self.start_session(clamped_idx, 0, single_line_only=single_line_only)
        if not lines:
            return 0
        line_start = int(lines[clamped_idx].get("start_ms", 0))
        return max(0, line_start - max(0, lead_in_ms))

    def stop_session(self) -> None:
        self.state.active = False
        self.state.holding_start_ms = None

    @staticmethod
    def _shift_following_tokens(tokens: List[dict], from_idx: int, min_ms: int) -> None:
        """Keeps untried following tokens monotonic in-place during live re-recording."""
        cursor = int(min_ms)
        for k in range(from_idx + 1, len(tokens)):
            nt = tokens[k]
            ns = int(nt.get("start_ms", 0))
            ne = int(nt.get("end_ms", ns + 40))
            if ns >= cursor:
                break
            dur = max(40, ne - ns)
            nt["start_ms"] = cursor
            nt["end_ms"] = cursor + dur
            cursor = nt["end_ms"]

    def current_target_ids(self, lines: List[dict]) -> Optional[Tuple[str, str, str, int, int]]:
        """Returns `(line_id, token_id, token_text, line_index, token_index)` for the active target."""
        if not self.state.active or not lines:
            return None
        if not (0 <= self.state.line_index < len(lines)):
            return None
        line = lines[self.state.line_index]
        tokens = line.get("tokens", [])
        if not (0 <= self.state.token_index < len(tokens)):
            return None
        tok = tokens[self.state.token_index]
        return (
            str(line.get("line_id", "")),
            str(tok.get("token_id", "")),
            str(tok.get("text", "")),
            self.state.line_index,
            self.state.token_index,
        )

    def live_preview_token_end(
        self, song_ms: int, lines: Optional[List[dict]] = None
    ) -> Optional[Tuple[int, int, int]]:
        """
        Returns `(line_index, token_index, live_end_ms)` while a tap key is held.
        When `lines` is passed, updates the held token's live end timestamp in-place so the
        KTV stage preview sweeps in real time while the key is held down.
        """
        if not self.state.active or self.state.holding_start_ms is None:
            return None
        live_end = max(self.state.holding_start_ms + 40, int(song_ms))
        if lines is not None and 0 <= self.state.line_index < len(lines):
            line = lines[self.state.line_index]
            tokens = line.get("tokens", [])
            if 0 <= self.state.token_index < len(tokens):
                tok = tokens[self.state.token_index]
                tok["start_ms"] = self.state.holding_start_ms
                tok["end_ms"] = live_end
                self._shift_following_tokens(tokens, self.state.token_index, live_end)
                line["start_ms"] = int(tokens[0]["start_ms"])
                line["end_ms"] = max(int(t["end_ms"]) for t in tokens)
        return (self.state.line_index, self.state.token_index, live_end)

    def tap_down(self, song_ms: int, lines: List[dict]) -> Optional[tuple[int, int]]:
        """Marks the start timestamp of the current token while holding the tap key."""
        if not self.state.active or not lines:
            return None
        if self.state.line_index >= len(lines):
            self.stop_session()
            return None

        cur_line = lines[self.state.line_index]
        tokens = cur_line.get("tokens", [])
        if self.state.token_index >= len(tokens):
            self._advance_pointer(lines)
            if not self.state.active:
                return None
            cur_line = lines[self.state.line_index]
            tokens = cur_line.get("tokens", [])

        start_ms = max(0, int(song_ms))
        # Magnetic legato link if tapping shortly after previous token in the same line
        if self.state.last_committed_end_ms is not None and self.state.token_index > 0:
            prev_tok = tokens[self.state.token_index - 1]
            if 0 < start_ms - prev_tok["end_ms"] <= 220:
                prev_tok["end_ms"] = start_ms
                line_id = cur_line.get("line_id")
                if line_id and line_id in self.state.session_recorded_timings:
                    rec_list = self.state.session_recorded_timings[line_id]
                    if rec_list and rec_list[-1][0] == prev_tok["token_id"]:
                        tid, p_start, _ = rec_list[-1]
                        rec_list[-1] = (tid, p_start, start_ms)

        self.state.holding_start_ms = start_ms
        tok = tokens[self.state.token_index]
        tok["start_ms"] = start_ms
        tok["end_ms"] = max(start_ms + 40, start_ms)
        tok["sub_curves"] = []
        self._shift_following_tokens(tokens, self.state.token_index, tok["end_ms"])
        cur_line["start_ms"] = int(tokens[0]["start_ms"])
        cur_line["end_ms"] = max(int(t["end_ms"]) for t in tokens)
        return (self.state.line_index, self.state.token_index)

    def tap_up(self, song_ms: int, lines: List[dict]) -> Optional[dict]:
        """Commits the end timestamp of the held token and advances to the next token."""
        if not self.state.active or self.state.holding_start_ms is None:
            return None
        if self.state.line_index >= len(lines):
            self.stop_session()
            return None

        line = lines[self.state.line_index]
        tokens = line.get("tokens", [])
        if self.state.token_index >= len(tokens):
            return None

        start_ms = self.state.holding_start_ms
        end_ms = max(start_ms + 40, int(song_ms))

        tok = tokens[self.state.token_index]
        tok["start_ms"] = start_ms
        tok["end_ms"] = end_ms
        tok["confidence"] = 1.0
        tok["status"] = "verified"
        tok["review_reason"] = None
        tok["sub_curves"] = []
        self._shift_following_tokens(tokens, self.state.token_index, end_ms)

        line["start_ms"] = int(tokens[0]["start_ms"])
        line["end_ms"] = max(int(t["end_ms"]) for t in tokens)

        line_id = line.get("line_id", f"L{self.state.line_index + 1:03d}")
        rec = self.state.session_recorded_timings.setdefault(line_id, [])
        rec.append((tok["token_id"], start_ms, end_ms))

        self.state.holding_start_ms = None
        self.state.last_committed_end_ms = end_ms
        committed = {
            "line_index": self.state.line_index,
            "token_index": self.state.token_index,
            "token": tok,
        }
        self._advance_pointer(lines)
        return committed

    def tap_beat_step(self, song_ms: int, lines: List[dict]) -> Optional[dict]:
        """
        N+1 continuous beat tap mode:
        - When idle (start of song, after line end, or after a breath rest), pressing opens the target token.
        - On interior tokens of a line, pressing closes the previous token at `song_ms` (legato-linked)
          and immediately opens the next token in the same line.
        - On the LAST token of a line (the N+1th tap), pressing closes that token at `song_ms`
          and stops holding (`holding_start_ms = None`) so the instrumental gap before the next line is preserved.
        """
        if not self.state.active or not lines:
            return None
        song_ms = max(0, int(song_ms))
        if self.state.holding_start_ms is None:
            started = self.tap_down(song_ms, lines)
            if not started:
                return None
            li, ti = started
            tok = lines[li]["tokens"][ti]
            return {
                "action": "start_token",
                "line_index": li,
                "token_index": ti,
                "token": tok,
            }

        cur_li = self.state.line_index
        cur_ti = self.state.token_index
        was_last_token_in_line = False
        if 0 <= cur_li < len(lines):
            toks = lines[cur_li].get("tokens", [])
            was_last_token_in_line = cur_ti >= max(0, len(toks) - 1)

        committed = self.tap_up(song_ms, lines)
        if committed is None:
            return None
        if was_last_token_in_line:
            committed["action"] = "finish_line"
            return committed
        if self.state.active:
            self.tap_down(song_ms, lines)
        committed["action"] = "step_token"
        return committed

    def tap_auto_link_press(self, song_ms: int, lines: List[dict]) -> Optional[dict]:
        """
        Auto-Link Intra-Line Tap-to-Sync key press handler:
        - When idle (`holding_start_ms is None`): opens the current target token at `song_ms`.
        - When an interior token is already open: commits it up to `song_ms` and immediately
          links into the next token of the same line (`prev.end_ms == next.start_ms`).
        - Defensive fallback if the previous token was already the last token in the line:
          finishes the line without auto-opening the next line, preserving inter-line gaps.
        """
        if not self.state.active or not lines:
            return None
        song_ms = max(0, int(song_ms))
        if self.state.holding_start_ms is None:
            started = self.tap_down(song_ms, lines)
            if not started:
                return None
            li, ti = started
            tok = lines[li]["tokens"][ti]
            return {
                "action": "start_token",
                "line_index": li,
                "token_index": ti,
                "token": tok,
                "is_last_in_line": self.is_last_token_in_line(lines),
            }

        was_last = self.is_last_token_in_line(lines)
        committed = self.tap_up(song_ms, lines)
        if committed is None:
            return None
        if was_last:
            committed["action"] = "finish_line"
            committed["is_last_in_line"] = True
            return committed
        if self.state.active:
            next_start_ms = max(song_ms, int(committed["token"]["end_ms"]))
            started = self.tap_down(next_start_ms, lines)
            if started:
                li, ti = started
                next_tok = lines[li]["tokens"][ti]
                return {
                    "action": "link_next",
                    "committed": committed,
                    "line_index": li,
                    "token_index": ti,
                    "token": next_tok,
                    "is_last_in_line": self.is_last_token_in_line(lines),
                }
        committed["action"] = "finish_line"
        committed["is_last_in_line"] = True
        return committed

    def tap_auto_link_release(self, song_ms: int, lines: List[dict]) -> Optional[dict]:
        """
        Auto-Link Intra-Line Tap-to-Sync key release handler:
        - Releasing on any non-last token in the line is a no-op so the word continues
          sweeping until the user taps the next word.
        - Releasing on the last token of the line commits its end timestamp and moves
          the cursor to wait idle at the start of the next line.
        """
        if not self.state.active or self.state.holding_start_ms is None:
            return None
        if not self.is_last_token_in_line(lines):
            return None
        committed = self.tap_up(song_ms, lines)
        if committed is not None:
            committed["action"] = "finish_line"
            committed["is_last_in_line"] = True
        return committed

    def tap_rest_or_end(self, song_ms: int, lines: List[dict]) -> Optional[dict]:
        """
        Phrase-end / mid-line breath rest key (Enter / 收尾断拍):
        Closes the currently active/held token at `song_ms` without opening the next token yet,
        preserving any vocal pause before the singer starts the next word or line.
        """
        if not self.state.active or self.state.holding_start_ms is None:
            return None
        committed = self.tap_up(song_ms, lines)
        if committed is not None:
            committed["action"] = "rest_end"
        return committed

    def step_back_token(self, lines: List[dict], lead_in_ms: int = 1200) -> Optional[int]:
        """
        Steps the recording cursor back one token (or cancels an active hold on the current token),
        resets its state for re-recording, and returns the recommended rewind position in ms.
        """
        if not lines:
            return None
        li = max(0, min(self.state.line_index, len(lines) - 1))
        toks = lines[li].get("tokens", [])
        if self.state.holding_start_ms is not None and 0 <= self.state.token_index < len(toks):
            tok = toks[self.state.token_index]
            self.state.holding_start_ms = None
            tok["status"] = "needs_review"
            tok["review_reason"] = "retap_pending"
            return max(0, int(tok.get("start_ms", 0)) - max(0, int(lead_in_ms)))

        ti = self.state.token_index
        if ti > 0:
            ti -= 1
        else:
            prev_li = li - 1
            while prev_li >= 0 and not lines[prev_li].get("tokens"):
                prev_li -= 1
            if prev_li >= 0:
                li = prev_li
                toks = lines[li].get("tokens", [])
                ti = max(0, len(toks) - 1)
            else:
                li = 0
                toks = lines[0].get("tokens", [])
                ti = 0

        if not toks or ti >= len(toks):
            return 0

        self.state.line_index = li
        self.state.token_index = ti
        self.state.holding_start_ms = None
        self.state.last_committed_end_ms = int(toks[ti - 1]["end_ms"]) if ti > 0 else None

        tok = toks[ti]
        line_id = lines[li].get("line_id")
        if line_id and line_id in self.state.session_recorded_timings:
            rec_list = self.state.session_recorded_timings[line_id]
            for idx in range(len(rec_list) - 1, -1, -1):
                if rec_list[idx][0] == tok.get("token_id"):
                    rec_list.pop(idx)
                    break
        tok["status"] = "needs_review"
        tok["review_reason"] = "retap_pending"
        return max(0, int(tok.get("start_ms", 0)) - max(0, int(lead_in_ms)))

    def jump_to_target(self, line_index: int, token_index: int, lines: List[dict]) -> bool:
        """Moves the active tap cursor directly to `(line_index, token_index)` without tapping yet."""
        if not lines:
            return False
        li = max(0, min(int(line_index), len(lines) - 1))
        toks = lines[li].get("tokens", [])
        if not toks:
            return False
        ti = max(0, min(int(token_index), len(toks) - 1))
        self.state.line_index = li
        self.state.token_index = ti
        self.state.holding_start_ms = None
        self.state.last_committed_end_ms = int(toks[ti - 1]["end_ms"]) if ti > 0 else None
        return True

    def finish_rhythmic_line(self, song_ms: int, lines: List[dict]) -> Optional[dict]:
        """Closes any currently open token at `song_ms` (used at phrase end in rhythmic mode)."""
        if not self.state.active or self.state.holding_start_ms is None:
            return None
        return self.tap_up(song_ms, lines)

    def commit_session_to_db(self, db) -> Optional[dict]:
        """
        Persists all recorded per-line tap timings to `PyProjectDatabase` as atomic
        undoable transactions and clears the session buffer.
        """
        if db is None or not self.state.session_recorded_timings:
            return None
        latest_proj = None
        for line_id, entries in self.state.session_recorded_timings.items():
            if entries:
                proj_json = db.apply_line_tap_timings(line_id, json.dumps(entries))
                latest_proj = json.loads(proj_json)
        self.state.session_recorded_timings.clear()
        return latest_proj

    def _advance_pointer(self, lines: List[dict]) -> None:
        while self.state.line_index < len(lines):
            tokens = lines[self.state.line_index].get("tokens", [])
            if self.state.token_index + 1 < len(tokens):
                self.state.token_index += 1
                return
            if self.state.single_line_only and self.state.line_index == self.state.target_line_index:
                self.stop_session()
                return
            self.state.line_index += 1
            self.state.token_index = -1
            self.state.last_committed_end_ms = None
        self.stop_session()
