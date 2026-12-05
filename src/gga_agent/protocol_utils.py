"""Protocol helpers: safe action construction, key parsing, and coordinate clamping."""
from __future__ import annotations

import re
from typing import Any

from gga.protocol import Action, MAX_HOLD_MS, MAX_KEYS, MAX_STEPS, NAMED_KEYS, normalize_key, valid_key

_CONTROL_ALIASES = [
    (re.compile(r"\bwasd\b", re.I), ["w", "a", "s", "d"]),
    (re.compile(r"\barrow\s*keys?\b|\barrows\b", re.I), ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]),
    (re.compile(r"\bspace(?:bar)?\b", re.I), ["Space"]),
    (re.compile(r"\benter\b|\breturn\b", re.I), ["Enter"]),
    (re.compile(r"\bshift\b", re.I), ["Shift"]),
    (re.compile(r"\besc(?:ape)?\b", re.I), ["Escape"]),
    (re.compile(r"\btab\b", re.I), ["Tab"]),
    (re.compile(r"\bup\b", re.I), ["ArrowUp"]),
    (re.compile(r"\bdown\b", re.I), ["ArrowDown"]),
    (re.compile(r"\bleft\b", re.I), ["ArrowLeft"]),
    (re.compile(r"\bright\b", re.I), ["ArrowRight"]),
]
_SINGLE_KEY_RE = re.compile(r"(?<![A-Za-z0-9])(?<![A-Za-z0-9]')([A-Za-z0-9])(?![A-Za-z0-9])(?!'[A-Za-z])")
_TRAP_CLAUSE_RE = re.compile(
    r"\b(?:resets?|pauses?|mutes?|toggles?\s+(?:help|pause|audio|sound|music|controls?)|surrenders?)\b",
    re.I,
)
_ACTIVE_PLAY_CLAUSE_RE = re.compile(
    r"\b(?:to\s+start|to\s+begin|continue|after\s+(?:a\s+)?game\s*over|game\s*over|jump|fire|shoot|bomb|reverse|swap|toggle\s+(?:gravity|colou?r))\b",
    re.I,
)


def clamp_xy(x: float | int, y: float | int, width: int, height: int) -> tuple[int, int]:
    """Clamp pointer coordinates strictly within viewport bounds [0, w-1] x [0, h-1]."""
    cx = max(0, min(max(1, width) - 1, int(round(x))))
    cy = max(0, min(max(1, height) - 1, int(round(y))))
    return cx, cy


def sanitize_keys(keys: list[str] | tuple[str, ...] | None) -> list[str]:
    """Normalize, validate, deduplicate, and bound a list of keys to MAX_KEYS."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in keys or ():
        if not isinstance(raw, str):
            continue
        k = normalize_key(raw)
        if valid_key(k) and k not in seen:
            seen.add(k)
            out.append(k)
            if len(out) >= MAX_KEYS:
                break
    return out


def _strip_spatial_and_negated(text: str) -> str:
    cleaned = re.sub(r"[^.;\n]*\b(do nothing|not used|unused|no effect)\b[^.;\n]*", " ", text, flags=re.I)
    return re.sub(
        r"\b(?:left|right)[\s-]+click(?:ing|s)?\b"
        r"|\b(?:left|right)\s+(?:mouse\s+)?(?:button|edge|corner|side)\b"
        r"|\b(?:top|bottom)\s+(?:left|right)\b"
        r"|\b(?:lay\s+it|upside|slows?)\s+down\b"
        r"|\b(?:picks?|speeds?)\s+up\b"
        r"|\bpower[\s-]+ups?\b"
        r"|\b(?:two|other|another|each|switch(?:ing)?|between|outer|deep)\s+spaces?\b"
        r"|\b(?:move|steer)\s+(?:the\s+)?(?:mouse|pointer|cursor)\s+(?:left|right|up|down)(?:\s*(?:,|or|and)\s*(?:left|right|up|down))*\b",
        " ",
        cleaned,
        flags=re.I,
    )


def _scan_keys_in_text(cleaned_ctrl: str) -> list[str]:
    """Scan sanitized control text for canonical key tokens without adding fallback keys."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(k: str) -> None:
        nk = normalize_key(k)
        if valid_key(nk) and nk not in seen:
            seen.add(nk)
            found.append(nk)

    # Handle explicit directional arrow pairs before generic 'arrow keys' expands all 4 directions.
    lr_pat = re.compile(r"\bleft\s*(?:and|or|/)\s*right\s+arrows?(?:\s*keys?)?\b", re.I)
    ud_pat = re.compile(r"\bup\s*(?:and|or|/)\s*down\s+arrows?(?:\s*keys?)?\b", re.I)
    if lr_pat.search(cleaned_ctrl):
        for k in ("ArrowLeft", "ArrowRight"):
            _add(k)
        cleaned_ctrl = lr_pat.sub(" ", cleaned_ctrl)
    if ud_pat.search(cleaned_ctrl):
        for k in ("ArrowUp", "ArrowDown"):
            _add(k)
        cleaned_ctrl = ud_pat.sub(" ", cleaned_ctrl)

    for pattern, mapped in _CONTROL_ALIASES:
        if pattern.search(cleaned_ctrl):
            for k in mapped:
                _add(k)

    # Catch explicit named keys (e.g. F5, KeyW, Backspace)
    for token in re.findall(r"[A-Za-z0-9]+", cleaned_ctrl):
        if token in NAMED_KEYS:
            _add(token)

    # Catch single-letter/digit keys mentioned specifically in controls text (skip English articles & counts).
    for m in _SINGLE_KEY_RE.finditer(cleaned_ctrl):
        ch = m.group(1)
        if ch.lower() == "i":
            continue
        before = cleaned_ctrl[max(0, m.start() - 12) : m.start()]
        after = cleaned_ctrl[m.end() : m.end() + 14]
        if ch.isdigit():
            if re.match(r"^\s*(?:s|sec|second|seconds|ms|fps|px|lives|kinds|levels|buildings|tiles|enemy|enemies|points|to\s+\d)\b", after, re.I):
                continue
            if not re.search(r"(?:[,/+\-'\"]\s*|\b(?:key|keys|press|hold|tap)\s+)$", before, re.I) and not re.match(r"^\s*[,/+\-'\"]", after):
                continue
        elif ch.lower() == "a":
            verb_after = re.match(
                r"^\s+(?:turns?|rotates?|moves?|steers?|speeds?|accelerates?|slows?|flips?|fires?|shoots?|jumps?|attacks?|dashes?|buys?|drops?|bombs?|uses?|picks?|activates?|switches?|toggles?|controls?)\b",
                cleaned_ctrl[m.end() :],
            )
            in_brackets = (
                m.start() > 0
                and cleaned_ctrl[m.start() - 1] == "["
                and cleaned_ctrl[m.end() : m.end() + 1] == "]"
            )
            if not (
                in_brackets
                or (ch == "A" and verb_after)
                or re.search(r"(?:[,/+\-'\"]\s*|\b(?:key|keys|press|hold|tap)\s+)$", before, re.I)
                or re.match(r"^(?:\s*(?:,|/|\bor\b|\band\b)|['\"])", after, re.I)
            ):
                continue
        _add(ch)

    return found


def _split_trap_clauses(text: str) -> tuple[list[str], list[str]]:
    trap_clauses: list[str] = []
    play_clauses: list[str] = []
    for sentence in re.split(r"[.;\n]+", text):
        if not sentence.strip():
            continue
        sub = re.split(r"(?:,\s*|\s+\band\b\s+)", sentence, flags=re.I) if _TRAP_CLAUSE_RE.search(sentence) else [sentence]
        for raw_clause in sub:
            clause = raw_clause.strip()
            if not clause:
                continue
            if _TRAP_CLAUSE_RE.search(clause) and not _ACTIVE_PLAY_CLAUSE_RE.search(clause):
                trap_clauses.append(clause)
            else:
                play_clauses.append(clause)
    return trap_clauses, play_clauses


def extract_trap_keys(controls_text: str, description_text: str = "") -> list[str]:
    """Extract mid-game trap keys (reset/pause/mute/help/surrender) that are not start/play controls."""
    if re.search(r"\bno keyboard\b", controls_text, re.I):
        return []
    source = controls_text.strip() or description_text
    if not source:
        return []
    trap_clauses, play_clauses = _split_trap_clauses(source)
    if not trap_clauses:
        return []
    play_keys = set(_scan_keys_in_text(_strip_spatial_and_negated(" ; ".join(play_clauses))))
    trap_keys = _scan_keys_in_text(_strip_spatial_and_negated(" ; ".join(trap_clauses)))
    return [k for k in trap_keys if k not in play_keys]


def extract_candidate_keys(controls_text: str, description_text: str = "") -> list[str]:
    """Extract likely gameplay keys from obs.info['controls'] (falling back to description if empty)."""
    if re.search(r"\bno keyboard\b", controls_text, re.I):
        return []
    raw_ctrl = controls_text.strip()
    source = raw_ctrl if raw_ctrl else description_text
    trap_keys = set(extract_trap_keys(controls_text, description_text))
    _, play_clauses = _split_trap_clauses(source)
    cleaned_ctrl = _strip_spatial_and_negated(" ; ".join(play_clauses)) if play_clauses else _strip_spatial_and_negated(source)
    found = [k for k in _scan_keys_in_text(cleaned_ctrl) if k not in trap_keys]

    if not found:
        if controls_mention_mouse(controls_text):
            return []
        for fallback in ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space", "w", "a", "s", "d"):
            nk = normalize_key(fallback)
            if nk not in trap_keys and nk not in found:
                found.append(nk)
    return found


_WORD_NUMS = {"a": 1.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0}


def controls_intro_wait_s(controls_text: str, description_text: str = "") -> float:
    """Return declared pre-play intro/countdown duration in seconds (0.0 if none)."""
    combined = f"{controls_text} {description_text}"
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\s+(?:intro|countdown)\b", combined, re.I)
    if m:
        return min(12.0, max(0.0, float(m.group(1))))
    m2 = re.search(r"\bwait\s+(\d+(?:\.\d+)?|a|one|two|three|four|five)\s*(?:s|sec|seconds?)\b", combined, re.I)
    if m2:
        tok = m2.group(1).lower()
        val = _WORD_NUMS.get(tok, float(tok) if tok not in _WORD_NUMS else _WORD_NUMS[tok])
        return min(12.0, max(0.0, val))
    return 0.0


def controls_mention_mouse(controls_text: str, description_text: str = "") -> bool:
    """Return True if the brief mentions non-negated mouse/pointer/aim/click/drag."""
    combined = f"{controls_text} {description_text}"
    cleaned = re.sub(
        r"\b(?:there\s+is\s+)?no\s+(?:[\w/,'-]+\s+){0,4}?(?:mouse|pointer|cursor|click|clicking|drag|dragging)\b[^.!?\n;,]*",
        " ",
        combined,
        flags=re.I,
    )
    cleaned = re.sub(
        r"\b(?:without|not\s+use|don't\s+use|do\s+not\s+use)\s+(?:a|the)?\s*(?:mouse|pointer|cursor)\b[^.!?\n;,]*",
        " ",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(
        r"\b(?:mouse|pointer|cursor|clicking)\s+(?:is\s+not|are\s+not|not\s+used|does\s+nothing|has\s+no\s+effect|disabled)\b[^.!?\n;,]*",
        " ",
        cleaned,
        flags=re.I,
    )
    if re.search(r"\b(mouse|click|aim|pointer|cursor|drag|hover)\b", cleaned, re.I):
        return True
    # Only treat 'scroll' as wheel mouse input when mentioned in controls (and not 'arrow keys scroll' / camera scroll).
    ctrl_scroll = re.sub(r"\b(?:arrow\s+keys?|keys?|camera|screen|map|view)\s+scroll\b", " ", controls_text, flags=re.I)
    return bool(re.search(r"\b(?:mouse\s+wheel|scroll\s+wheel|scroll)\b", ctrl_scroll, re.I))


def controls_require_click_start(controls_text: str, description_text: str = "") -> bool:
    """Return True if the brief explicitly tells the player to click a menu/start button."""
    combined = f"{controls_text} {description_text}"
    return bool(
        re.search(
            r"\bclick\b.{0,45}\b(play|start|new\s+game|begin|continue|easy|medium|hard|mode|button|cadet|ok|retry)\b",
            combined,
            re.I,
        )
    )


def controls_mention_drag(controls_text: str, description_text: str = "") -> bool:
    """Return True if the brief mentions dragging with the mouse."""
    combined = f"{controls_text} {description_text}"
    return bool(re.search(r"\bdrag\b", combined, re.I))


def build_sequence(
    steps: list[dict[str, Any]],
    width: int,
    height: int,
    meta: dict[str, Any] | None = None,
) -> Action:
    """Sanitize a sequence of steps against protocol limits and return an Action."""
    clean_steps: list[dict[str, Any]] = []
    for raw in steps[:MAX_STEPS]:
        step: dict[str, Any] = {}
        if "keys" in raw and raw["keys"] is not None:
            step["keys"] = sanitize_keys(raw["keys"])
        if "buttons" in raw and raw["buttons"] is not None:
            btns = [b for b in raw["buttons"] if b in ("left", "middle", "right")]
            if btns:
                step["buttons"] = btns[:3]
        if "x" in raw and "y" in raw and raw["x"] is not None and raw["y"] is not None:
            cx, cy = clamp_xy(raw["x"], raw["y"], width, height)
            step["x"] = cx
            step["y"] = cy
        if "duration_frames" in raw and raw["duration_frames"] is not None:
            df = max(0, min(200, int(raw["duration_frames"])))
            step["duration_frames"] = df
        else:
            dm = max(0, min(MAX_HOLD_MS, int(raw.get("duration_ms", 200))))
            step["duration_ms"] = dm
        clean_steps.append(step)

    if not clean_steps:
        return Action("skip", {}, meta or {})
    return Action("sequence", {"steps": clean_steps}, meta or {})


def make_click_sequence(
    x: float | int,
    y: float | int,
    width: int,
    height: int,
    button: str = "left",
    hold_frames: int = 2,
    release: bool = True,
    meta: dict[str, Any] | None = None,
) -> Action:
    """Move pointer then click safely within a sequence (respecting move+press frame rule)."""
    cx, cy = clamp_xy(x, y, width, height)
    btn = button if button in ("left", "middle", "right") else "left"
    steps: list[dict[str, Any]] = [
        {"x": cx, "y": cy, "duration_frames": 1},
        {"buttons": [btn], "x": cx, "y": cy, "duration_frames": max(1, hold_frames)},
    ]
    if release:
        steps.append({"keys": [], "buttons": [], "duration_ms": 0})
    return build_sequence(steps, width, height, meta=meta)


def validate_safe_action(
    tool: str,
    params: dict[str, Any],
    width: int,
    height: int,
    meta: dict[str, Any] | None = None,
) -> Action:
    """Clamp and sanitize a single Action before returning it to the harness."""
    p = dict(params or {})
    if tool in ("click", "move", "drag", "scroll") and "x" in p and "y" in p:
        p["x"], p["y"] = clamp_xy(p["x"], p["y"], width, height)
    if tool == "drag" and "x2" in p and "y2" in p:
        p["x2"], p["y2"] = clamp_xy(p["x2"], p["y2"], width, height)
    if tool in ("click", "drag") and p.get("button") not in (None, "left", "middle", "right"):
        p["button"] = "left"
    if tool in ("press_key", "key_down", "key_up"):
        keys = sanitize_keys([str(p.get("key", ""))])
        if not keys:
            return Action("skip", {}, meta or {})
        p["key"] = keys[0]
        if tool == "press_key" and "hold_ms" in p:
            p["hold_ms"] = max(1, min(MAX_HOLD_MS, int(p["hold_ms"])))
    elif tool == "hold_keys":
        keys = sanitize_keys(p.get("keys"))
        if not keys:
            return Action("skip", {}, meta or {})
        p["keys"] = keys
        p["duration_ms"] = max(1, min(MAX_HOLD_MS, int(p.get("duration_ms", 200))))
    elif tool == "wait":
        p["duration_ms"] = max(1, min(MAX_HOLD_MS, int(p.get("duration_ms", 200))))
    elif tool == "sequence":
        return build_sequence(list(p.get("steps") or []), width, height, meta=meta)
    elif tool == "skip":
        p = {}
    elif tool == "scroll":
        dx = max(-3000, min(3000, int(p.get("dx", 0))))
        dy = max(-3000, min(3000, int(p.get("dy", -100))))
        if dx == 0 and dy == 0:
            dy = -100
        p["dx"], p["dy"] = dx, dy
    else:
        if tool not in ("click", "move", "drag"):
            return Action("skip", {}, meta or {})

    return Action(tool, p, meta or {})
