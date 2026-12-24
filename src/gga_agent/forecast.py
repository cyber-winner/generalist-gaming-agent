"""Visual outcome verification (`EXPECT:`) for settled board/card turns.

When GGA_FORECAST=1, the Coach may append one `EXPECT: X Y | none|click X Y|drag X Y X2 Y2`
line in turn-based board/card games. After the move lands and the screen settles, this module
verifies that the predicted local region changed, records concise feedback for the next Coach
turn, and runs an optional independent follow-up move only when both the prediction holds and
the follow-up target stayed untouched.
"""
from __future__ import annotations

import os
import re
from typing import Any, Callable

import numpy as np

FORECAST_RULE = """
For MODE turns, append one line after ACT and before CODE:
EXPECT: X Y | none
X Y is a point on the board that should visibly change AFTER the move settles (same 0..999 coordinates). Use EXPECT: none if uncertain.
Only if you know another independent move now, replace none after | by click X Y or drag X Y X2 Y2. It runs ONCE if the prediction holds and its targets stayed unchanged. Do not duplicate that move in ACT. Never propose a reset, menu choice, purchase, shot or speculative follow-up. For dependent gestures keep them together in ACT."""

_BOARD_RE = re.compile(
    r"\b(?:puzzles?|boards?|cards?|tiles?|grid|turn[- ]based|pieces?|decks?|match[- ]?3|board[- ]game|card[- ]game|tabletop)\b"
)
_PHYSICS_RE = re.compile(
    r"\b(?:aim(?:ing)?|shoot(?:ing)?|shots?|balls?|launch(?:ing)?|power meter|trajectory|velocity|physics|gravity|real[- ]time|runner|rhythm|racing|jump(?:ing)?|waves?|survive|falling)\b"
)
_EXPECT_LINE_RE = re.compile(r"(?im)^[ \t]*EXPECT:[ \t]*([^\r\n]+)")
_EXPECT_BODY_RE = re.compile(
    r"(\d{1,3})\s+(\d{1,3})\s*\|\s*(none|click(?:\s+\d{1,3}){2}|drag(?:\s+\d{1,3}){4})"
)


def forecast_enabled() -> bool:
    return os.environ.get("GGA_FORECAST", "0").strip().lower() in ("1", "true", "yes", "on")


def is_board_task(info: dict[str, Any] | None) -> bool:
    """Return True when the public description/controls indicate a settled board/card turn task."""
    if not info:
        return False
    brief = (str(info.get("description") or "") + " " + str(info.get("controls") or "")).lower()
    return bool(_BOARD_RE.search(brief) and not _PHYSICS_RE.search(brief))


def parse_expect(out: str, parse_program_fn: Callable[[str], list[dict[str, Any]]]) -> tuple[tuple[int, int], list[dict[str, Any]]] | None:
    """Parse a single `EXPECT: X Y | none|click ...|drag ...` line outside fenced code blocks."""
    hits = _EXPECT_LINE_RE.findall(out.split("```", 1)[0])
    if len(hits) != 1:
        return None
    m = _EXPECT_BODY_RE.fullmatch(hits[0].strip().lower())
    if not m:
        return None
    pt = (int(m.group(1)), int(m.group(2)))
    if pt[0] > 999 or pt[1] > 999:
        return None
    tail = m.group(3)
    ops = [] if tail == "none" else list(parse_program_fn("ACT: " + tail) or [])
    return pt, ops


def local_change_frac(before: np.ndarray, after: np.ndarray, pt: tuple[int, int], radius: float = 0.034) -> float:
    """Fraction of pixels near normalized 0..999 `pt` differing by >36 RGB levels."""
    h, w = before.shape[:2]
    x = round(pt[0] * (w - 1) / 999)
    y = round(pt[1] * (h - 1) / 999)
    r = max(3, round(radius * min(h, w)))
    patch_a = before[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].astype(np.int16)
    patch_b = after[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].astype(np.int16)
    if patch_a.size == 0 or patch_a.shape != patch_b.shape:
        return 0.0
    return float((np.max(np.abs(patch_a - patch_b), axis=2) > 36).mean())


class ForecastTracker:
    """Per-game state machine tracking one pending EXPECT check and optional follow-up move."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.stats: dict[str, int] = {}
        self._offer: tuple[tuple[int, int], list[dict[str, Any]]] | None = None
        self._check: dict[str, Any] | None = None
        self._feedback = ""
        self._asked = False

    def _count(self, key: str) -> None:
        self.stats[key] = self.stats.get(key, 0) + 1

    def maybe_augment_prompt(
        self,
        system: str,
        info: dict[str, Any] | None,
        *,
        turn_hold: bool,
        turn_still: int,
        ctl_on: bool,
        stale_scene: bool = False,
    ) -> str:
        self._asked = bool(
            forecast_enabled()
            and turn_hold
            and is_board_task(info)
            and turn_still >= 3
            and not stale_scene
            and not ctl_on
        )
        if not self._asked:
            return system
        self._count("asked")
        return system + FORECAST_RULE

    def pop_feedback(self, *, turn_hold: bool) -> str:
        note, self._feedback = self._feedback, ""
        return note if (turn_hold and note) else ""

    def read_advice(
        self,
        out: str,
        *,
        allow_actions: bool,
        turn_hold: bool,
        turn_ops: list[dict[str, Any]] | None,
        turn_still: int,
        parse_program_fn: Callable[[str], list[dict[str, Any]]],
    ) -> None:
        self._offer = None
        if (
            self._asked
            and allow_actions
            and turn_hold
            and turn_ops
            and turn_still >= 3
            and len(turn_ops) == 1
            and turn_ops[0].get("op") in ("click", "drag")
        ):
            offer = parse_expect(out, parse_program_fn)
            if offer is not None:
                self._offer = offer
                self._count("predictions")
                if offer[1]:
                    self._count("proposed")
        self._asked = False

    def on_send(
        self,
        *,
        mode: str,
        tool: str,
        ops: list[dict[str, Any]],
        vnow: np.ndarray | None,
        box: Any,
        el: float,
    ) -> None:
        offer, self._offer = self._offer, None
        self._check = None
        if (
            offer is not None
            and mode == "turn"
            and tool in ("click", "drag", "sequence")
            and vnow is not None
            and len(ops) == 1
        ):
            self._check = {
                "before": vnow.copy(),
                "box": box,
                "tool": tool,
                "point": offer[0],
                "extra": offer[1],
                "action": ops[0],
                "landed": None,
                "at": el,
            }

    def observe_receipt(self, receipt: dict[str, Any] | None, *, turn_hold: bool) -> None:
        p = self._check
        if p is None:
            return
        r = receipt or {}
        if (
            not turn_hold
            or r.get("dropped")
            or r.get("notice")
            or not r.get("ok")
            or (p["landed"] is None and (r.get("tool") != p["tool"] or r.get("frame") is None))
            or (p["landed"] is not None and r.get("tool") != "skip")
        ):
            self._count("invalid")
            self._check = None
        elif p["landed"] is None:
            p["landed"] = r["frame"]

    def verify(
        self,
        *,
        obs: Any,
        after: np.ndarray | None,
        box: Any,
        el: float,
        turn_hold: bool,
        turn_still: int,
        turn_live: float,
        ctl_on: bool,
        stale_scene: bool = False,
    ) -> tuple[list[dict[str, Any]] | None, str]:
        """Verify pending check once settled; returns (optional_followup_ops, outcome_tag)."""
        p, self._check = self._check, None
        if p is None or not turn_hold:
            return None, "none"
        before = p["before"]
        running = getattr(obs, "program", None) or []
        frame = getattr(obs, "frame", None)
        if (
            p["landed"] is None
            or frame is None
            or frame <= p["landed"]
            or turn_still < 3
            or box != p["box"]
            or after is None
            or before.shape != after.shape
            or stale_scene
            or el - p["at"] > 6.0
            or turn_live > 0.0
            or ctl_on
            or len(running) > 1
            or any(s.get("keys") or s.get("buttons") or s.get("start_frame", frame) > frame for s in running)
        ):
            self._count("unstable")
            return None, "unstable"
        changed = float((np.max(np.abs(before.astype(np.int16) - after.astype(np.int16)), axis=2) > 36).mean())
        if changed > 0.18:
            self._count("scene")
            return None, "scene"
        pt, extra = p["point"], p["extra"]
        visible = local_change_frac(before, after, pt)
        matched = visible >= 0.09 and changed >= 0.0006
        self._count("match" if matched else "miss")
        self._feedback = (
            f"Visual check at {pt} after ACT: "
            + (
                "a local change is visible. Check the actual result."
                if matched
                else "no clear lasting change. Recheck the rule and target before retrying."
            )
        )
        if not extra:
            return None, ("match" if matched else "miss")
        self._feedback += " The optional move did not run."
        if not matched or len(extra) != 1:
            return None, ("match_no_followup" if matched else "miss")
        op = extra[0]
        old_pts = [v for k, v in p["action"].items() if k in ("xy", "xy2")] + [pt]
        targets = [v for k, v in op.items() if k in ("xy", "xy2")]
        if (
            op.get("op") not in ("click", "drag")
            or not targets
            or any((x - u) ** 2 + (y - v) ** 2 < 80 ** 2 for x, y in targets for u, v in old_pts)
            or any(local_change_frac(before, after, xy, 0.038) > 0.015 for xy in targets)
        ):
            self._count("target_veto")
            return None, "target_veto"
        self._feedback = (
            f"The predicted change at {pt} was visible and the independent move was requested. Check both."
        )
        self._count("followup")
        return extra, "followup"
