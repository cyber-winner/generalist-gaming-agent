"""The Lab: background Python analysis & open-loop replay worker for pixel controllers.

Runs on an idle SGLang slot (when GGA_LAB=1) over a snapshot of the last ~30 s of
recorded 256px frames and optional `Looks` appearance views. The model can inspect
frames with ```analyze blocks, refine `OBJECTS:` boxes, and test draft `def control(s):`
controllers with open-loop replay before handing a verified controller back to QwenAgent.
"""
from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import json
import math
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np

try:
    from .looks import Looks, look_names
except ImportError:
    from looks import Looks, look_names

LAB_MIN_FRAMES = 25
LAB_REC_MAX = 150
LAB_VIEWS_MAX = 90
LAB_REPLAY_FRAMES = 75
LAB_STEPS = 4
LAB_THINK = 700
LAB_OUT = 1400
LAB_STALE_S = 75.0
LAB_GAP_S = 6.0
LAB_SETTLE_S = 10.0

_NP_BAD = frozenset({"tofile", "fromfile", "save", "savez", "savez_compressed", "load", "memmap", "ctypes"})
_BLOCK_RE = re.compile(r"```(analyze|control|python)\s*\n(.*?)```", re.S | re.I)
_OBJ_LINE_RE = re.compile(
    r"(?im)^[ \t*#]*OBJECTS[ \t*]*:(.*(?:\n(?![ \t*#]*(?:SCREEN|SCORE|LEARNED|REFLECT|PLAN|MODE|ACT|CODE|SUBMIT)[ \t*]*:|\s*```|\s*def ).*){0,6})"
)

SYSTEM_LAB = """You are a controller engineer debugging a real-time browser game from recorded frames.
You have a Python sandbox connected to the last ~30 seconds of recorded observations (5 Hz, 0-999 grid).
Your job is to inspect the recording, verify object tracking, and write a clean `def control(s):` that passes open-loop replay.

Tools (write ONE fenced block per turn; you get up to 4 turns):
1. Optional `OBJECTS: player x1 y1 x2 y2; enemy x1 y1 x2 y2` line (tight boxes on NOW image, 0-999 grid) to create/fix named objects for `s.see(name)` / `s.all(name)`.
2. ```analyze
   # Sandbox vars: frames=[(t, img_256_uint8, cmd), ...], n=len(frames), np, math, random
   # Helpers: colours(idx=-1), blobs(rgb, tol=30, idx=-1), moving(idx=-1, tol=24), path(rgb, tol=30), track(name)
   # Always use print(...) to see results.
   ```
3. ```control
   def control(s):
       ...  # returns command string on 0-999 grid, '' to keep, or 'DONE'
   ```
   A ```control block is replayed open-loop on the last 15 s of recorded frames.
   Check the replay report: fix errors, dead searches (0 hits), or idle outputs.
   When a ```control block PASSES replay, start your reply with `SUBMIT:` and include no further code blocks (or write an improved ```control block to replace it).

Constraints: no imports, no while loops, no private attributes (`_`), keep controllers fast and concise.
Return the whole input state every call (e.g. `hold ArrowRight+Space` or `hold Space+Mouse 500 300`)."""


def build_lab_system_prompt(commands_doc: str = "", ctl_doc: str = "") -> str:
    """Build SYSTEM_LAB enriched with the engine's exact command and CtlState API reference."""
    parts = [SYSTEM_LAB]
    if commands_doc:
        parts.append("\n" + commands_doc.strip())
    if ctl_doc:
        parts.append("\nCONTROLLER API REFERENCE:\n" + ctl_doc.strip())
    return "\n".join(parts)


def lab_enabled() -> bool:
    return os.environ.get("GGA_LAB", "0").strip().lower() in ("1", "true", "yes", "on")


def lab_stall_s() -> float:
    return float(os.environ.get("GGA_LAB_STALL_S", "25.0") or 25.0)


@dataclasses.dataclass
class LabResult:
    epoch: int
    started_t: float
    src: str
    fn: Callable[..., Any]
    boxes: dict[str, tuple[float, float, float, float]]
    report: str
    turns: int
    ok: bool


def _clone_looks(src_looks: Looks | None, views: list[tuple[float, np.ndarray]]) -> Looks:
    """Create an isolated Looks copy seeded with the snapshot's learned appearance models."""
    lk = Looks()
    if src_looks is not None:
        cloned_items = {}
        for name, k in src_looks.items.items():
            ck = copy.copy(k)
            ck.scen = None
            ck.seen = collections.deque(k.seen, maxlen=k.seen.maxlen)
            cloned_items[name] = ck
        lk.items = cloned_items
    if views:
        for t, v in views:
            lk.update(v, t)
    return lk


def _make_analyze_helpers(
    rec: list[tuple[float, np.ndarray, str]],
    views: list[tuple[float, np.ndarray]],
    lk: Looks,
    ctl_blobs_fn: Callable[..., Any],
    ctl_palette_fn: Callable[..., Any],
    ctl_motion_mask_fn: Callable[..., Any],
) -> dict[str, Any]:
    def _frame_at(idx: int = -1) -> tuple[float, np.ndarray, str]:
        return rec[max(-len(rec), min(len(rec) - 1, int(idx)))]

    def colours(idx: int = -1) -> str:
        _, img, _ = _frame_at(idx)
        prev = _frame_at(idx - 1)[1] if len(rec) >= 2 else None
        return ctl_palette_fn(img.astype(np.int16), prev.astype(np.int16) if prev is not None else None)

    def blobs(rgb: tuple[int, int, int], tol: int = 30, idx: int = -1, min_n: int = 1) -> list[Any]:
        _, img, _ = _frame_at(idx)
        target = np.array(list(rgb)[:3], dtype=np.int16)
        mask = np.abs(img.astype(np.int16) - target).max(-1) <= int(tol)
        return ctl_blobs_fn(mask, min_n=int(min_n), img=img.astype(np.int16))

    def moving(idx: int = -1, tol: int = 24, min_n: int = 1) -> list[Any]:
        if len(rec) < 2:
            return []
        i = int(idx)
        if i < 0:
            i += len(rec)
        i = max(1, min(len(rec) - 1, i))
        cur = rec[i][1].astype(np.int16)
        prev = rec[i - 1][1].astype(np.int16)
        if cur.shape != prev.shape:
            return []
        return ctl_blobs_fn(ctl_motion_mask_fn(cur, prev, int(tol)), min_n=int(min_n), img=cur)

    def track(name: str) -> list[tuple[float, int | None, int | None]]:
        key = str(name).strip().lower().replace(" ", "_")
        if key not in lk.items:
            return []
        tlk = _clone_looks(lk, [])
        out: list[tuple[float, int | None, int | None]] = []
        for t, v in views:
            tlk.update(v, t)
            g = tlk.get(key)
            out.append((round(t, 1), g[0][0] if g else None, g[0][1] if g else None))
        return out

    def path(rgb: tuple[int, int, int], tol: int = 30, min_n: int = 2) -> list[tuple[float, int | None, int | None, str]]:
        """Track the largest blob of `rgb` across all recorded frames as [(t, x, y, cmd), ...]."""
        target = np.array(list(rgb)[:3], dtype=np.int16)
        out: list[tuple[float, int | None, int | None, str]] = []
        for t, img, cmd in rec:
            cur = img.astype(np.int16)
            mask = np.abs(cur - target).max(-1) <= int(tol)
            bs = ctl_blobs_fn(mask, min_n=int(min_n), img=cur)
            if bs:
                out.append((round(t, 1), bs[0].x, bs[0].y, cmd))
            else:
                out.append((round(t, 1), None, None, cmd))
        return out

    return {"colours": colours, "colors": colours, "blobs": blobs, "moving": moving, "path": path, "track": track}


def run_analyze(
    code: str,
    rec: list[tuple[float, np.ndarray, str]],
    views: list[tuple[float, np.ndarray]],
    lk: Looks,
    *,
    safe_builtins: dict[str, Any],
    bad_names: set[str],
    bad_nodes: tuple[type, ...],
    math_names: dict[str, Any],
    limited_fn: Callable[..., Any],
    ctl_file: str,
    ctl_blobs_fn: Callable[..., Any],
    ctl_palette_fn: Callable[..., Any],
    ctl_motion_mask_fn: Callable[..., Any],
) -> str:
    """Execute a sandboxed ```analyze snippet against recorded frames and return captured stdout."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError line {e.lineno}: {e.msg}"
    for node in ast.walk(tree):
        if isinstance(node, bad_nodes):
            return f"{type(node).__name__} is not allowed here"
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in _NP_BAD):
            return f"attribute {node.attr} is not allowed here"
        if isinstance(node, ast.Name) and (node.id in bad_names or node.id.startswith("__")):
            return f"{node.id} is not allowed here"
    lines: list[str] = []
    size = [0]

    def out(*args: Any, **kwargs: Any) -> None:
        if size[0] < 2400:
            s = str(kwargs.get("sep", " ")).join(str(x) for x in args)
            lines.append(s)
            size[0] += len(s) + 1

    env: dict[str, Any] = dict(math_names)
    env.update(
        {
            "__builtins__": dict(safe_builtins, print=out),
            "math": math,
            "random": random,
            "np": np,
            "frames": rec,
            "n": len(rec),
        }
    )
    env.update(_make_analyze_helpers(rec, views, lk, ctl_blobs_fn, ctl_palette_fn, ctl_motion_mask_fn))
    try:
        limited_fn(exec, (compile(tree, ctl_file, "exec"), env), 120000)
    except BaseException as e:  # noqa: BLE001
        lines.append(f"{type(e).__name__}: {str(e)[:200]}")
    txt = "\n".join(lines).strip()
    return (txt[:2000] + " ...(cut)") if len(txt) > 2000 else (txt or "(no output: use print)")


def replay_controller(
    code: str,
    rec: list[tuple[float, np.ndarray, str]],
    views: list[tuple[float, np.ndarray]],
    lk_src: Looks | None,
    *,
    ctl_source_fn: Callable[[str], str],
    ctl_compile_fn: Callable[[str], tuple[Any, str]],
    controller_cls: type,
    tracker_cls: type,
    parse_program_fn: Callable[[str], list[Any]],
) -> tuple[bool, str, str, Any]:
    """Open-loop replay of a draft controller across the last ~15 s of recorded frames."""
    src = ctl_source_fn(code)
    fn, err = ctl_compile_fn(src)
    if fn is None:
        return False, f"REJECTED: {err}", src, None
    sub = rec[-LAB_REPLAY_FRAMES:]
    if not sub:
        return False, "REJECTED: no recorded frames", src, None
    ctrl = controller_cls(fn, src, sub[0][0])
    tracker = tracker_cls()
    lk = _clone_looks(lk_src, [])
    view_map = {round(t, 2): v for t, v in views}
    for t, v in views:
        if t < sub[0][0]:
            lk.update(v, t)
    tracker.looks = lk

    cmds: list[tuple[float, str]] = []
    bad: list[tuple[float, str]] = []
    hits: collections.Counter[Any] = collections.Counter()
    total: collections.Counter[Any] = collections.Counter()
    seen_at: dict[Any, list[str]] = collections.defaultdict(list)
    prev = None
    for t, img, cmd in sub:
        cur = img.astype(np.int16)
        if prev is not None and prev.shape != cur.shape:
            prev = None
        tracker.update(cur, t, cmd or None)
        rt = round(t, 2)
        if rt in view_map:
            lk.update(view_map[rt], t)
        text, fail = ctrl.call(cur, prev, t, tracker)
        prev = cur
        if not fail and text and not text.upper().startswith("DONE") and not parse_program_fn(text):
            fail = f"unreadable command {text[:60]!r}"
        if fail:
            bad.append((round(t, 1), fail))
        elif text:
            ctrl.last = text
        cmds.append((round(t, 1), "(error)" if fail else (text or "(keep)")))
        for q, found in ctrl.last_seen.items():
            total[q] += 1
            hits[q] += int(bool(found))
            if q[0] == "see" and found:
                seen_at[q].append(f"{t:.0f}s {found[0].x},{found[0].y}")

    rep = [
        f"REPLAY on {len(sub)} frames (t={sub[0][0]:.0f}-{sub[-1][0]:.0f}s, open-loop): {len(bad)} failing calls"
    ]
    if bad:
        rep.append("  failures: " + " | ".join(f"t={t}: {e}" for t, e in bad[:3]))
    for q in list(total)[:8]:
        if q[0] in ("see", "all"):
            qname = f"s.{q[0]}('{q[1]}')"
        elif q[0] == "find":
            qname = f"s.find({q[1]}, tol={q[2]})"
        elif q[0] == "me":
            qname = "s.me()"
        else:
            qname = f"s.{q[0]}"
        pts = seen_at.get(q, [])
        sample = (" at " + " | ".join(pts[:: max(1, len(pts) // 5)][:6])) if pts else ""
        rep.append(f"  {qname}: hit {hits[q]}/{total[q]}{sample}")
    kinds = collections.Counter(c for _, c in cmds)
    rep.append(
        f"  {len(kinds)} unique commands; top: "
        + ", ".join(f"{k[:44]} x{v}" for k, v in kinds.most_common(4))
    )
    sent = sum(v for k, v in kinds.items() if k not in ("(keep)", "(error)"))
    ok = len(bad) <= len(sub) // 10 and sent >= max(2, len(sub) // 20)
    if not ok and len(bad) <= len(sub) // 10:
        rep.append(f"  REJECTED: only sent commands on {sent}/{len(sub)} calls (must act actively).")
    else:
        rep.append("  PASS: replay clean." if ok else "  REJECTED: too many failing calls.")
    return ok, "\n".join(rep), src, fn


class BackgroundLab:
    """Single-slot background Lab runner sharing SGLang's Coach endpoint."""

    def __init__(self) -> None:
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current = None
        self.last_done_t = -999.0

    def available(self) -> bool:
        return self.current is None or self.current.done()

    def start(self, fn: Callable[[], LabResult]) -> Any:
        self.current = self.pool.submit(fn)
        return self.current


def call_lab_chat(
    url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    think_toks: int = LAB_THINK,
    max_out: int = LAB_OUT,
    timeout: float = 90.0,
) -> tuple[str, str]:
    """Post a single Lab chat completion request; returns (visible_content, reasoning_text)."""
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.4,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": int(think_toks) + int(max_out),
        "skip_special_tokens": True,
        "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": False},
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        msg = json.loads(r.read())["choices"][0].get("message") or {}
    content = re.sub(r"(?s)<think>.*?</think>", "", msg.get("content") or "").strip()
    thought = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    return content, thought


def run_lab_round(
    *,
    epoch: int,
    started_t: float,
    url: str,
    model: str,
    brief_text: str,
    images_data_urls: list[str],
    rec: list[tuple[float, np.ndarray, str]],
    views: list[tuple[float, np.ndarray]],
    lk_src: Looks | None,
    look_snap: tuple[Any, ...] | None,
    engine_ops: dict[str, Any],
    system_prompt: str = SYSTEM_LAB,
    chat_fn: Callable[..., tuple[str, str]] = call_lab_chat,
) -> LabResult | None:
    """Run up to LAB_STEPS analyze/replay turns against recorded frames and return the best passing controller."""
    lk = _clone_looks(lk_src, views)
    boxes: dict[str, tuple[float, float, float, float]] = {}
    user_content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": u}} for u in images_data_urls
    ]
    user_content.append({"type": "text", "text": brief_text})
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    best: LabResult | None = None
    for step_idx in range(1, LAB_STEPS + 1):
        try:
            reply, _ = chat_fn(url, model, messages)
        except Exception:
            break
        if not reply:
            break
        messages.append({"role": "assistant", "content": reply})

        om = _OBJ_LINE_RE.search(reply)
        if om and look_snap is not None:
            for name, box in list(look_names(om.group(1)).items())[:8]:
                try:
                    lk.learn(name, look_snap, box)
                    boxes[name] = box
                except Exception:
                    pass

        blocks = _BLOCK_RE.findall(reply)
        if not blocks:
            if "SUBMIT" in reply.upper() and best is not None:
                return best
            break

        feedback_parts: list[str] = []
        for kind, code in blocks[:2]:
            k_low = kind.lower()
            if k_low == "analyze":
                res = run_analyze(
                    code,
                    rec,
                    views,
                    lk,
                    safe_builtins=engine_ops["safe_builtins"],
                    bad_names=engine_ops["bad_names"],
                    bad_nodes=engine_ops["bad_nodes"],
                    math_names=engine_ops["math_names"],
                    limited_fn=engine_ops["limited_fn"],
                    ctl_file=engine_ops["ctl_file"],
                    ctl_blobs_fn=engine_ops["ctl_blobs_fn"],
                    ctl_palette_fn=engine_ops["ctl_palette_fn"],
                    ctl_motion_mask_fn=engine_ops["ctl_motion_mask_fn"],
                )
                feedback_parts.append("ANALYZE OUTPUT:\n" + res)
            else:
                ok, rep, src, fn = replay_controller(
                    code,
                    rec,
                    views,
                    lk,
                    ctl_source_fn=engine_ops["ctl_source_fn"],
                    ctl_compile_fn=engine_ops["ctl_compile_fn"],
                    controller_cls=engine_ops["controller_cls"],
                    tracker_cls=engine_ops["tracker_cls"],
                    parse_program_fn=engine_ops["parse_program_fn"],
                )
                feedback_parts.append(rep)
                if ok and fn is not None:
                    best = LabResult(
                        epoch=epoch,
                        started_t=started_t,
                        src=src,
                        fn=fn,
                        boxes=dict(boxes),
                        report=rep,
                        turns=step_idx,
                        ok=True,
                    )
                    if "SUBMIT:" in reply.upper():
                        return best
        messages.append({"role": "user", "content": "\n\n".join(feedback_parts)})
    return best
