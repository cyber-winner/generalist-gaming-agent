"""Compact 0-999 command DSL compiler for fast, low-token VLM action generation."""
from __future__ import annotations

import re
from typing import Any

from gga.protocol import Action, MAX_HOLD_MS, MAX_STEPS

from .perception import map_grid_999_to_px
from .protocol_utils import build_sequence, clamp_xy, sanitize_keys

_LMB_TOKENS = {"mouse", "lmb", "leftmouse", "mouseleft", "mouse1", "leftbutton", "lclick"}
_RMB_TOKENS = {"rmb", "rightmouse", "mouseright", "mouse2", "rightbutton", "rclick"}
_OPPOSING_KEYS = {
    "w": "s",
    "s": "w",
    "a": "d",
    "d": "a",
    "ArrowUp": "ArrowDown",
    "ArrowDown": "ArrowUp",
    "ArrowLeft": "ArrowRight",
    "ArrowRight": "ArrowLeft",
}
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _is_num(tok: str) -> bool:
    return bool(_NUM_RE.match(tok))


def _grid_to_px(
    x_999: float,
    y_999: float,
    width: int,
    height: int,
    crop_box: tuple[int, int, int, int] | None = None,
) -> tuple[int, int]:
    return map_grid_999_to_px(x_999, y_999, width, height, crop_box=crop_box)


def _parse_keys_and_buttons(spec: str) -> tuple[list[str], list[str]]:
    keys: list[str] = []
    buttons: list[str] = []
    for part in spec.split("+"):
        p = part.strip()
        if not p:
            continue
        low = p.lower()
        if low in _LMB_TOKENS:
            if "left" not in buttons:
                buttons.append("left")
        elif low in _RMB_TOKENS:
            if "right" not in buttons:
                buttons.append("right")
        else:
            keys.extend(sanitize_keys([p]))
    cleaned = sanitize_keys(keys)
    filtered: list[str] = []
    for k in cleaned:
        opp = _OPPOSING_KEYS.get(k)
        if opp and opp in filtered:
            continue
        filtered.append(k)
    return filtered, buttons


_BARE_CONTROL_KEYS = {
    "space",
    "spacebar",
    "enter",
    "return",
    "tab",
    "arrowup",
    "arrowdown",
    "arrowleft",
    "arrowright",
    "up",
    "down",
    "left",
    "right",
}


def has_opposing_dirs(line: str) -> bool:
    """Return True when opposing movement keys appear across clauses of one command."""
    found: set[str] = set()
    for clause in line.split(";"):
        clean = re.sub(r"[,()=]", " ", clause).strip()
        parts = clean.split()
        if not parts:
            continue
        cmd = parts[0].lower()
        if cmd in ("tap", "hold", "press", "key") and len(parts) >= 2:
            keys, _ = _parse_keys_and_buttons(parts[1])
            found.update(keys)
    return any((a in found and b in found) for a, b in _OPPOSING_KEYS.items())


def compile_dsl(
    line: str,
    width: int,
    height: int,
    default_hold_ms: int = 1200,
    meta: dict[str, Any] | None = None,
    crop_box: tuple[int, int, int, int] | None = None,
) -> Action | None:
    """Compile a semicolon-separated command string into a validated sequence Action.

    Returns None if no valid command could be parsed.
    """
    text = line.strip()
    if not text:
        return None
    # Strip optional leading "ACT:" prefix or markdown backtick fences if echoed by model
    if text.upper().startswith("ACT:"):
        text = text[4:].strip()
    text = re.sub(r"^```[A-Za-z0-9_-]*\s*|\s*```$", "", text).strip("`").strip()
    if not text or text.lower() == "skip":
        return Action("skip", {}, meta or {})

    clauses = [c.strip() for c in text.split(";") if c.strip()]
    steps: list[dict[str, Any]] = []
    end_release_needed = False

    for idx, clause in enumerate(clauses):
        is_last = idx == len(clauses) - 1
        head = (clause.split(None, 1)[0] if clause else "").lower()
        if head != "type":
            clause = re.sub(r"[,()=]", " ", clause)
        parts = clause.split()
        if not parts:
            continue
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("click", "lclick", "rclick", "rightclick") and len(args) >= 2 and _is_num(args[0]) and _is_num(args[1]):
            px, py = _grid_to_px(float(args[0]), float(args[1]), width, height, crop_box)
            btn = "right" if cmd in ("rclick", "rightclick") else "left"
            steps.append({"x": px, "y": py, "duration_frames": 1})
            steps.append({"buttons": [btn], "x": px, "y": py, "duration_frames": 2})
            steps.append({"keys": [], "buttons": [], "duration_frames": 1})
            end_release_needed = False

        elif cmd in ("clicks", "dblclick", "doubleclick") and len(args) >= 2 and _is_num(args[0]) and _is_num(args[1]):
            px, py = _grid_to_px(float(args[0]), float(args[1]), width, height, crop_box)
            default_cnt = 2 if cmd in ("dblclick", "doubleclick") else 6
            count = int(float(args[2])) if len(args) >= 3 and _is_num(args[2]) else default_cnt
            count = max(1, min(40, count))
            steps.append({"x": px, "y": py, "duration_frames": 1})
            for _ in range(count):
                steps.append({"buttons": ["left"], "x": px, "y": py, "duration_frames": 1})
                steps.append({"keys": [], "buttons": [], "x": px, "y": py, "duration_frames": 1})
            end_release_needed = False

        elif cmd in ("move", "hover", "aim") and len(args) >= 2 and _is_num(args[0]) and _is_num(args[1]):
            px, py = _grid_to_px(float(args[0]), float(args[1]), width, height, crop_box)
            ms = int(float(args[2])) if len(args) >= 3 and _is_num(args[2]) else 450
            ms = max(50, min(MAX_HOLD_MS, ms))
            steps.append({"x": px, "y": py, "duration_ms": ms})
            end_release_needed = False

        elif cmd in ("drag", "swipe") and len(args) >= 4 and all(_is_num(a) for a in args[:4]):
            x1, y1 = _grid_to_px(float(args[0]), float(args[1]), width, height, crop_box)
            x2, y2 = _grid_to_px(float(args[2]), float(args[3]), width, height, crop_box)
            steps.append({"x": x1, "y": y1, "duration_frames": 1})
            steps.append({"buttons": ["left"], "x": x1, "y": y1, "duration_frames": 2})
            n_seg = 5
            for s in range(1, n_seg + 1):
                ix = round(x1 + (x2 - x1) * s / n_seg)
                iy = round(y1 + (y2 - y1) * s / n_seg)
                steps.append({"buttons": ["left"], "x": ix, "y": iy, "duration_frames": 2})
            steps.append({"keys": [], "buttons": [], "duration_frames": 1})
            end_release_needed = False

        elif cmd in ("tap", "press", "key") and len(args) >= 1:
            if args[0].lower() in ("key", "keys") and len(args) >= 2:
                args = args[1:]
            keys, _ = _parse_keys_and_buttons(args[0])
            if not keys:
                continue
            arg_val = int(float(args[1])) if len(args) >= 2 and _is_num(args[1]) else 1
            if arg_val >= 80:
                # Model passed duration in ms to `tap KEY 500`; treat as timed hold.
                steps.append({"keys": keys, "duration_ms": min(MAX_HOLD_MS, arg_val)})
                steps.append({"keys": [], "buttons": [], "duration_frames": 1})
            else:
                count = max(1, min(20, arg_val))
                for _ in range(count):
                    steps.append({"keys": keys, "duration_frames": 2})
                    steps.append({"keys": [], "buttons": [], "duration_frames": 2})
            end_release_needed = False

        elif cmd in _BARE_CONTROL_KEYS and not args:
            keys, _ = _parse_keys_and_buttons(parts[0])
            if keys:
                steps.append({"keys": keys, "duration_frames": 2})
                steps.append({"keys": [], "buttons": [], "duration_frames": 2})
                end_release_needed = False

        elif cmd == "hold" and len(args) >= 1:
            if args[0].lower() in ("key", "keys") and len(args) >= 2:
                args = args[1:]
            keys, buttons = _parse_keys_and_buttons(args[0])
            if not keys and not buttons:
                continue
            rest = args[1:]
            px: int | None = None
            py: int | None = None
            ms: int | None = None
            if len(rest) >= 2 and _is_num(rest[0]) and _is_num(rest[1]):
                px, py = _grid_to_px(float(rest[0]), float(rest[1]), width, height, crop_box)
                if len(rest) >= 3 and _is_num(rest[2]):
                    ms = int(float(rest[2]))
            elif len(rest) >= 1 and _is_num(rest[0]):
                ms = int(float(rest[0]))

            open_end = ms is None and is_last
            dur_ms = default_hold_ms if open_end else max(50, min(MAX_HOLD_MS, ms if ms is not None else 400))

            if px is not None and py is not None and buttons:
                # Move pointer cleanly on its own frame before pressing mouse button
                steps.append({"keys": keys, "x": px, "y": py, "duration_frames": 1})
                step: dict[str, Any] = {"buttons": buttons, "x": px, "y": py, "duration_ms": dur_ms}
                if keys:
                    step["keys"] = keys
                steps.append(step)
            else:
                step = {"duration_ms": dur_ms}
                if keys:
                    step["keys"] = keys
                if buttons:
                    step["buttons"] = buttons
                if px is not None and py is not None:
                    step["x"] = px
                    step["y"] = py
                steps.append(step)
            end_release_needed = True

        elif cmd == "wait":
            ms = int(float(args[0])) if args and _is_num(args[0]) else 400
            steps.append({"keys": [], "buttons": [], "duration_ms": max(50, min(MAX_HOLD_MS, 2500, ms))})
            end_release_needed = False

        elif cmd == "scroll" and len(args) >= 2 and _is_num(args[0]) and _is_num(args[1]):
            px, py = _grid_to_px(float(args[0]), float(args[1]), width, height, crop_box)
            dy_val = int(round(float(args[2]))) if len(args) >= 3 and _is_num(args[2]) else 300
            dy_val = max(-3000, min(3000, dy_val or 300))
            if len(clauses) == 1:
                return Action("scroll", {"x": px, "y": py, "dx": 0, "dy": dy_val}, meta or {})
            steps.append({"x": px, "y": py, "duration_frames": 1})
            skey = "PageDown" if dy_val >= 0 else "PageUp"
            steps.append({"keys": [skey], "x": px, "y": py, "duration_frames": 2})
            steps.append({"keys": [], "buttons": [], "duration_frames": 1})
            end_release_needed = False

        elif cmd == "clear":
            steps.append({"keys": ["Control", "a"], "duration_frames": 2})
            steps.append({"keys": [], "buttons": [], "duration_frames": 1})
            for _ in range(4):
                steps.append({"keys": ["Backspace"], "duration_frames": 1})
                steps.append({"keys": [], "buttons": [], "duration_frames": 1})
            end_release_needed = False

        elif cmd == "release":
            steps.append({"keys": [], "buttons": [], "duration_frames": 1})
            end_release_needed = False

        elif cmd == "type" and args:
            raw_txt = clause.split(None, 1)[1]
            for ch in raw_txt[:24]:
                if ch == " ":
                    k_list = ["Space"]
                elif "A" <= ch <= "Z":
                    k_list = ["Shift", ch.lower()]
                else:
                    k_list = sanitize_keys([ch])
                if not k_list:
                    continue
                steps.append({"keys": k_list, "duration_frames": 2})
                steps.append({"keys": [], "buttons": [], "duration_frames": 1})
            end_release_needed = False

        if len(steps) >= MAX_STEPS - 1:
            break

    if not steps:
        return None
    if end_release_needed and len(steps) < MAX_STEPS:
        steps.append({"keys": [], "buttons": [], "duration_ms": 0})
    return build_sequence(steps[:MAX_STEPS], width, height, meta=meta)
