"""Closed-loop pixel micro-controller & object tracker (AutoPILOT-style 200ms execution)."""
from __future__ import annotations

import ast
import builtins
import collections
from dataclasses import dataclass, field
import io
import math
import random
import re
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

CTL_SIDE = 256
CTL_CELL = 4
CTL_TOL = 30
CTL_MAX_S = 75.0
CTL_MAX_ERR = 3
CTL_SLOW_S = 0.12
CTL_MAX_LINES = 20000
CTL_RESEND_S = 1.0
CTL_SRC_MAX = 3000
CTL_STILL = 6
CTL_STILL_PX = 4
CTL_TRACE = 50
CTL_STATIC_S = 5.0
CTL_TRACK_R = 120.0
CTL_ME_N = 10
CTL_ME_EV = 3
CTL_ME_R = 0.75
CTL_SHIFT_MIN = 0.12

_SAFE_BUILTINS: dict[str, Any] = {
    k: getattr(builtins, k)
    for k in (
        "abs",
        "min",
        "max",
        "len",
        "range",
        "sorted",
        "enumerate",
        "zip",
        "int",
        "float",
        "round",
        "sum",
        "any",
        "all",
        "list",
        "dict",
        "tuple",
        "set",
        "bool",
        "str",
        "isinstance",
        "reversed",
        "map",
        "filter",
        "divmod",
        "pow",
        "hasattr",
        "callable",
        "next",
        "iter",
        "ord",
        "chr",
        "repr",
        "format",
        "frozenset",
        "slice",
        "hex",
        "bin",
        "Exception",
        "ValueError",
        "IndexError",
        "KeyError",
        "ZeroDivisionError",
        "TypeError",
    )
}
_SAFE_BUILTINS["print"] = lambda *a, **k: None

_BAD_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "memoryview",
    "type",
    "object",
    "super",
    "dir",
}
_BAD_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.While,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.Global,
    ast.Nonlocal,
    ast.ClassDef,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFor,
)
_MATH_NAMES = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
_IMPORT_OK_RE = re.compile(
    r"^\s*(import\s+(math|random)(\s+as\s+\w+)?|from\s+(math|random)\s+import\s+[\w\s,*]+)\s*$"
)
_FIELD_RE = re.compile(r"^\s*\**\s*(SCREEN|SCORE|LEARNED|PLAN|ACT|CODE)\s*\**\s*:")
_CTL_FILE = "<controller>"
_DIRS = {
    "a": (-1, 0),
    "arrowleft": (-1, 0),
    "left": (-1, 0),
    "d": (1, 0),
    "arrowright": (1, 0),
    "right": (1, 0),
    "w": (0, -1),
    "arrowup": (0, -1),
    "up": (0, -1),
    "s": (0, 1),
    "arrowdown": (0, 1),
    "down": (0, 1),
}
_HANN_CACHE: dict[tuple[int, int], np.ndarray] = {}


@dataclass(slots=True)
class Blob:
    """Connected pixel patch in 0-999 game-area coordinates."""

    x: int
    y: int
    w: int
    h: int
    n: int
    x0: int
    y0: int
    x1: int
    y1: int
    r: int = 0
    g: int = 0
    b: int = 0
    static: bool = False

    @property
    def rgb(self) -> tuple[int, int, int]:
        return (self.r, self.g, self.b)

    def __repr__(self) -> str:
        return f"({self.x},{self.y} {self.w}x{self.h}{' static' if self.static else ''})"

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, str):
            if key not in Blob.__slots__ and key != "rgb":
                raise KeyError(key)
            return getattr(self, key)
        return (self.x, self.y, self.w, self.h)[key]

    def __iter__(self):
        return iter((self.x, self.y))


def ctl_view_from_bytes(
    image_bytes: bytes,
    crop_box: tuple[int, int, int, int] | None = None,
    max_side: int = CTL_SIDE,
) -> np.ndarray | None:
    """Decode JPEG (optionally cropped) and shrink to <=max_side preserving high-contrast sprites."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if crop_box is None and max(img.size) > 2 * max_side:
                draft_side = max(64, (max_side * 3) // 4)
                img.draft("RGB", (draft_side, draft_side))
            work = img if img.mode == "RGB" else img.convert("RGB")
            if crop_box is not None and len(crop_box) == 4:
                cw, ch = work.size
                x0 = max(0, min(cw - 1, int(crop_box[0])))
                y0 = max(0, min(ch - 1, int(crop_box[1])))
                x1 = max(x0 + 1, min(cw, int(crop_box[2])))
                y1 = max(y0 + 1, min(ch, int(crop_box[3])))
                work = work.crop((x0, y0, x1, y1))
            a = np.asarray(work, dtype=np.int16)
    except Exception:
        return None
    h, w, _ = a.shape
    k = max(1, -(-max(w, h) // max(16, max_side)))
    if k == 1:
        return a
    h2, w2 = (h // k) * k, (w // k) * k
    a = a[:h2, :w2]
    samp = a[:: 2 * k, :: 2 * k].reshape(-1, 3)
    if samp.size == 0:
        return a[::k, ::k]
    q = samp >> 4
    code = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    vals, cnt = np.unique(code, return_counts=True)
    bg = samp[code == vals[cnt.argmax()]].mean(axis=0).astype(np.int16)
    diff = np.abs(a[..., 0] - bg[0]) + np.abs(a[..., 1] - bg[1]) + np.abs(a[..., 2] - bg[2])
    blocks = diff.reshape(h2 // k, k, w2 // k, k).transpose(0, 2, 1, 3).reshape(h2 // k, w2 // k, k * k)
    by, bx = np.divmod(blocks.argmax(axis=-1), k)
    yy = np.arange(h2 // k)[:, None] * k + by
    xx = np.arange(w2 // k)[None, :] * k + bx
    return a[yy, xx]


def ctl_blobs(
    mask: np.ndarray,
    limit: int = 40,
    min_n: int = 1,
    img: np.ndarray | None = None,
    static: np.ndarray | None = None,
) -> list[Blob]:
    """Extract connected 8-adjacent cell blobs from boolean mask sorted largest-first."""
    if limit <= 0:
        return []
    ys, xs = np.nonzero(mask)
    if xs.size < min_n:
        return []
    h, w = mask.shape
    c_sz = CTL_CELL
    ch, cw = -(-h // c_sz), -(-w // c_sz)
    # Flat 1-cell border eliminates bounds checks and tuple hashing during 8-connected DFS.
    pw = cw + 2
    cy = ys // c_sz
    cx = xs // c_sz
    c_idx = (cy + 1) * pw + (cx + 1)
    border = np.zeros((ch + 2) * pw, dtype=np.uint8)
    border[c_idx] = 1
    avail = bytearray(border.tobytes())
    lab_flat = [0] * len(avail)
    comp_id = 0
    offsets = (-pw - 1, -pw, -pw + 1, -1, 1, pw - 1, pw, pw + 1)
    for idx in np.flatnonzero(border).tolist():
        if not avail[idx]:
            continue
        comp_id += 1
        avail[idx] = 0
        lab_flat[idx] = comp_id
        stack = [idx]
        while stack:
            cur = stack.pop()
            for off in offsets:
                nb = cur + off
                if avail[nb]:
                    avail[nb] = 0
                    lab_flat[nb] = comp_id
                    stack.append(nb)

    gx, gy = 1000.0 / w, 1000.0 / h
    if comp_id == 1:
        pix_n = int(xs.size)
        bx0, bx1 = int(xs.min()), int(xs.max())
        by0, by1 = int(ys.min()), int(ys.max())
        if img is not None and img.shape[:2] == (h, w):
            m_rgb = img[ys, xs].mean(axis=0)
            rgb = (int(m_rgb[0]), int(m_rgb[1]), int(m_rgb[2]))
        else:
            rgb = (0, 0, 0)
        is_stc = bool(static is not None and static.shape == (h, w) and int(static[ys, xs].sum()) >= 0.9 * pix_n)
        return [
            Blob(
                x=int((float(xs.mean()) + 0.5) * gx),
                y=int((float(ys.mean()) + 0.5) * gy),
                w=max(1, int((bx1 - bx0 + 1) * gx)),
                h=max(1, int((by1 - by0 + 1) * gy)),
                n=pix_n,
                x0=int(bx0 * gx),
                y0=int(by0 * gy),
                x1=max(0, int((bx1 + 1) * gx) - 1),
                y1=max(0, int((by1 + 1) * gy) - 1),
                r=rgb[0],
                g=rgb[1],
                b=rgb[2],
                static=is_stc,
            )
        ]

    lb = np.asarray(lab_flat, dtype=np.int32)[c_idx]
    cnt = np.bincount(lb, minlength=comp_id + 1)
    order = [int(i) for i in np.argsort(-cnt[1:], kind="stable") + 1 if cnt[i] >= min_n][:limit]
    if not order:
        return []

    sx = np.bincount(lb, weights=xs, minlength=comp_id + 1)
    sy = np.bincount(lb, weights=ys, minlength=comp_id + 1)
    x0 = np.full(comp_id + 1, w)
    y0 = np.full(comp_id + 1, h)
    x1 = np.zeros(comp_id + 1, dtype=int)
    y1 = np.zeros(comp_id + 1, dtype=int)
    np.minimum.at(x0, lb, xs)
    np.minimum.at(y0, lb, ys)
    np.maximum.at(x1, lb, xs)
    np.maximum.at(y1, lb, ys)

    if img is not None and img.shape[:2] == (h, w):
        px = img[ys, xs]
        cols = [np.bincount(lb, weights=px[:, ch_i], minlength=comp_id + 1) for ch_i in range(3)]
    else:
        cols = None
    stc = (
        np.bincount(lb, weights=static[ys, xs].astype(np.float64), minlength=comp_id + 1)
        if static is not None and static.shape == (h, w)
        else None
    )

    out: list[Blob] = []
    for i in order:
        pix_n = int(cnt[i])
        rgb = (int(cols[0][i] / pix_n), int(cols[1][i] / pix_n), int(cols[2][i] / pix_n)) if cols is not None else (0, 0, 0)
        is_stc = bool(stc is not None and stc[i] >= 0.9 * pix_n)
        out.append(
            Blob(
                x=int((sx[i] / pix_n + 0.5) * gx),
                y=int((sy[i] / pix_n + 0.5) * gy),
                w=max(1, int((x1[i] - x0[i] + 1) * gx)),
                h=max(1, int((y1[i] - y0[i] + 1) * gy)),
                n=pix_n,
                x0=int(x0[i] * gx),
                y0=int(y0[i] * gy),
                x1=max(0, int((x1[i] + 1) * gx) - 1),
                y1=max(0, int((y1[i] + 1) * gy) - 1),
                r=rgb[0],
                g=rgb[1],
                b=rgb[2],
                static=is_stc,
            )
        )
    return out


def ctl_still(cur: np.ndarray | None, prev: np.ndarray | None) -> bool:
    """Return True if practically no pixels changed between cur and prev."""
    if cur is None or prev is None or cur.shape != prev.shape:
        return False
    return int((np.abs(cur - prev).max(axis=-1) > CTL_TOL).sum()) < CTL_STILL_PX


def ctl_keys_dir(cmd: str | None) -> tuple[float, float] | None:
    """Return unit movement vector (x, y) on 0-999 grid for keys in cmd, or None."""
    if not cmd:
        return None
    dirs = {_DIRS[tok] for tok in re.split(r"[\s;+,]+", str(cmd).lower()) if tok in _DIRS}
    ux = sum(d[0] for d in dirs)
    uy = sum(d[1] for d in dirs)
    if ux == 0 and uy == 0:
        return None
    mag = math.hypot(ux, uy)
    return (ux / mag, uy / mag)


def _near_rgb(a: tuple[int, int, int], b: tuple[int, int, int], tol: int = 48) -> bool:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tol


def _gray_f32(v: np.ndarray) -> np.ndarray:
    return (v[..., 0] * 0.299 + v[..., 1] * 0.587 + v[..., 2] * 0.114).astype(np.float32)


def ctl_scene_shift(
    prev: np.ndarray | None,
    cur: np.ndarray | None,
    static: np.ndarray | None = None,
) -> tuple[int, int, float]:
    """Estimate camera scroll (dx, dy, strength) via FFT phase correlation excluding static HUD."""
    if prev is None or cur is None or prev.shape != cur.shape:
        return 0, 0, 0.0
    h, w = cur.shape[:2]
    area = h * w
    live = np.ones((h, w), dtype=bool) if static is None or static.shape != (h, w) else ~static
    changed = int(((np.abs(cur - prev).max(axis=-1) > CTL_TOL) & live).sum())
    if changed < max(20, int(0.03 * area)):
        return 0, 0, 1.0
    big_unknown = 0.0 if changed >= int(0.25 * area) else 1.0
    a, b = _gray_f32(prev), _gray_f32(cur)
    if not live.all() and live.any():
        a[~live] = a[live].mean()
        b[~live] = b[live].mean()
    win = _HANN_CACHE.get((h, w))
    if win is None:
        win = _HANN_CACHE[(h, w)] = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    cross = fb * np.conj(fa)
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.irfft2(cross, s=(h, w))
    corr[0, 0] = -1.0
    best: tuple[int, int, int, float] | None = None
    for idx in np.argpartition(corr.ravel(), -5)[-5:]:
        dy, dx = divmod(int(idx), w)
        dy = dy - h if dy > h // 2 else dy
        dx = dx - w if dx > w // 2 else dx
        if abs(dx) >= w // 3 or abs(dy) >= h // 3:
            continue
        ys = slice(max(0, dy), h + min(0, dy))
        xs = slice(max(0, dx), w + min(0, dx))
        ys0 = slice(max(0, -dy), h + min(0, -dy))
        xs0 = slice(max(0, -dx), w + min(0, -dx))
        patch, m = cur[ys, xs], live[ys, xs]
        shifted_err = int(((np.abs(patch - prev[ys0, xs0]).max(axis=-1) > CTL_TOL) & m).sum())
        zero_err = int(((np.abs(patch - prev[ys, xs]).max(axis=-1) > CTL_TOL) & m).sum())
        if shifted_err <= 0.5 * zero_err and (zero_err - shifted_err) >= int(0.03 * area):
            gain = zero_err - shifted_err
            if best is None or gain > best[0]:
                best = (gain, dx, dy, 1.0 - shifted_err / max(1, zero_err))
    if best is None:
        return 0, 0, big_unknown
    return best[1], best[2], best[3]


def _key_events(hist: collections.deque | list) -> int:
    return sum(1 for p, q in zip(hist, list(hist)[1:]) if (p[0], p[1]) != (q[0], q[1]))


def _responses(hist: collections.deque | list) -> int:
    rows = list(hist)
    n = 0
    for i in range(1, len(rows)):
        ux, uy = rows[i][0], rows[i][1]
        if (ux, uy) == (rows[i - 1][0], rows[i - 1][1]) or (ux, uy) == (0.0, 0.0):
            continue
        if any(
            rows[j][2] * ux + rows[j][3] * uy >= max(3.0, abs(rows[j][2] * uy - rows[j][3] * ux))
            for j in (i, i + 1)
            if j < len(rows) and (rows[j][0], rows[j][1]) == (ux, uy)
        ):
            n += 1
    return n


def _is_sprite_shape(b: Blob) -> bool:
    return max(b.w, b.h) <= 3.5 * max(1, min(b.w, b.h)) and max(b.w, b.h) <= 180


def _is_worldly_motion(hist: collections.deque | list) -> bool:
    mov = [s for s in hist if abs(s[2]) + abs(s[3]) >= 3]
    shared = sum(1 for s in mov if len(s) > 6 and s[6])
    return shared >= 3 and shared >= 0.4 * len(mov)


class CtlTracker:
    """Tracks moving color blobs across ticks to automatically identify the player (`s.me()`)."""

    def __init__(self) -> None:
        self.prior: tuple[tuple[int, int, int], int] | None = None
        self.reset()

    def reset(self) -> None:
        self.view: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.changed_t: np.ndarray | None = None
        self.tracks: list[dict[str, Any]] = []
        self.t: float = 0.0
        self.moves: int = 0
        self.u_prev: tuple[float, float] = (0.0, 0.0)
        self.shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.ghist: collections.deque = collections.deque(maxlen=40)
        self.follow: bool = False
        self.follow_known: bool = False
        self.me_ref: dict[str, Any] | None = None
        self._me: tuple[float | None, dict[str, Any] | None] = (None, None)

    def static_mask(self) -> np.ndarray | None:
        if self.changed_t is None:
            return None
        return (self.t - self.changed_t) >= CTL_STATIC_S

    def update(self, view: np.ndarray | None, elapsed_s: float, cmd: str | None = None, scene_change: bool = False) -> None:
        if view is None:
            return
        if self.view is not None and view.shape != self.view.shape:
            self.reset()
        static = self.static_mask()
        self.prev, self.view, self.t = self.view, view, float(elapsed_s)
        if self.changed_t is None:
            self.changed_t = np.full(view.shape[:2], self.t, dtype=np.float32)
        elif self.prev is not None:
            self.changed_t[np.abs(view - self.prev).max(axis=-1) > CTL_TOL] = self.t

        if scene_change:
            self.tracks.clear()
            self.ghist.clear()
            self.follow = self.follow_known = False
            self.me_ref = None
            self._me = (None, None)
            self.changed_t = np.full(view.shape[:2], self.t, dtype=np.float32)

        u = ctl_keys_dir(cmd) or (0.0, 0.0)
        self.moves += int(u != (0.0, 0.0))
        h, w = view.shape[:2]
        if self.prev is not None and not scene_change:
            dx, dy, pk = ctl_scene_shift(self.prev, view, static)
            self.shift = (dx * 1000.0 / w, dy * 1000.0 / h, pk)
        else:
            self.shift = (0.0, 0.0, 0.0)

        gx, gy, pk = self.shift
        if pk >= CTL_SHIFT_MIN:
            self.ghist.append((u[0], u[1], -gx, -gy, self.u_prev[0], self.u_prev[1]))
            if len(self.ghist) >= 10 and _key_events(self.ghist) >= CTL_ME_EV:
                r, gain = self._fit(self.ghist)
                self.follow = (r >= 0.6 and gain >= 2.0) or (self.follow and r >= 0.35)
                self.follow_known = True

        self._match(self._extract_objects(view), u)
        self.u_prev = u

    def _extract_objects(self, view: np.ndarray) -> list[Blob]:
        h, w, _ = view.shape
        q = (view >> 5).astype(np.int32)
        code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
        counts = np.bincount(code.ravel(), minlength=512)
        total = float(h * w)
        order = np.argsort(-counts, kind="stable")
        out: list[Blob] = []
        static = self.static_mask()
        cand_codes = list(order[:32])
        if self.prior is not None:
            pr_rgb = self.prior[0]
            tc = ((int(pr_rgb[0]) >> 5) << 6) | ((int(pr_rgb[1]) >> 5) << 3) | (int(pr_rgb[2]) >> 5)
            if 0 <= tc < len(counts) and counts[tc] >= 3 and tc not in cand_codes:
                cand_codes.append(tc)
        for c in cand_codes:
            nc = int(counts[c])
            if nc < 3:
                continue
            if nc > 0.2 * total:
                continue
            out.extend(
                b
                for b in ctl_blobs(code == c, limit=12, min_n=2, img=view, static=static)
                if b.n <= 0.04 * total and b.w <= 300 and b.h <= 300
            )
            if len(out) >= 80:
                break
        return out

    def _match(self, objs: list[Blob], u: tuple[float, float]) -> None:
        t = self.t
        gx, gy, pk = self.shift
        known_shift = pk >= CTL_SHIFT_MIN
        cand: dict[int, list[tuple[float, int]]] = {}
        for i, tr in enumerate(self.tracks):
            for j, b in enumerate(objs):
                ratio = b.n / max(1, tr["n"])
                if 0.5 <= ratio <= 2.0 and _near_rgb(b.rgb, tr["rgb"]):
                    d = math.hypot(b.x - tr["x"], b.y - tr["y"])
                    if known_shift:
                        d = min(d, math.hypot(b.x - tr["x"] - gx, b.y - tr["y"] - gy))
                    if d <= CTL_TRACK_R:
                        cand.setdefault(i, []).append((d, j))
        pairs = sorted((d, i, j) for i, lst in cand.items() for d, j in sorted(lst))
        ti: set[int] = set()
        oj: set[int] = set()
        matched: list[tuple[dict[str, Any], Blob, bool]] = []
        for _, i, j in pairs:
            if i in ti or j in oj:
                continue
            ti.add(i)
            oj.add(j)
            lst = cand[i]
            amb = len(lst) > 1 and lst[1][0] < max(1.5 * lst[0][0], lst[0][0] + 15.0)
            matched.append((self.tracks[i], objs[j], amb))

        mv_arr = np.array(
            [(b.x, b.y, b.x - tr["x"], b.y - tr["y"], max(b.w, b.h)) for tr, b, _ in matched if not b.static],
            dtype=np.float32,
        ).reshape(-1, 5)
        for tr, b, amb in matched:
            if not amb and known_shift:
                dx, dy = b.x - tr["x"], b.y - tr["y"]
                rx, ry = dx - gx, dy - gy
                shared = False
                mag = math.hypot(dx, dy)
                if mag >= 4 and len(mv_arr) > 2:
                    far = np.hypot(mv_arr[:, 0] - b.x, mv_arr[:, 1] - b.y) > np.maximum(
                        120.0, 0.75 * (mv_arr[:, 4] + max(b.w, b.h))
                    )
                    same = np.hypot(mv_arr[:, 2] - dx, mv_arr[:, 3] - dy) <= max(5.0, 0.25 * mag)
                    shared = int((far & same).sum()) >= 2
                tr["hist"].append((u[0], u[1], rx, ry, self.u_prev[0], self.u_prev[1], shared))
            dt = t - tr["seen"]
            if dt > 0.85:
                tr.pop("sv", None)
                tr.pop("vel", None)
            if not amb:
                last_sv = tr.pop("sv", None)
                tr.pop("vel", None)
                if 0.08 <= dt <= 0.85:
                    vx, vy = (b.x - tr["x"]) / dt, (b.y - tr["y"]) / dt
                    tr["sv"] = (vx, vy)
                    if last_sv is not None:
                        dv = math.hypot(vx - last_sv[0], vy - last_sv[1])
                        sp = math.hypot(vx, vy)
                        if dv <= max(24.0, 0.55 * sp):
                            tr["vel"] = ((2.0 * vx + last_sv[0]) / 3.0, (2.0 * vy + last_sv[1]) / 3.0)
            tr.update(x=b.x, y=b.y, n=b.n, rgb=b.rgb, blob=b, seen=t)

        pr = self.prior
        for j, b in enumerate(objs):
            if j in oj:
                continue
            known = pr is not None and _near_rgb(b.rgb, pr[0]) and 0.5 <= b.n / max(1, pr[1]) <= 2.0
            self.tracks.append(
                {
                    "x": b.x,
                    "y": b.y,
                    "n": b.n,
                    "rgb": b.rgb,
                    "blob": b,
                    "seen": t,
                    "known": known,
                    "hist": collections.deque(maxlen=24),
                }
            )
        self.tracks = [tr for tr in self.tracks if t - tr["seen"] <= 1.0][-150:]

    @staticmethod
    def _fit(hist: collections.deque | list) -> tuple[float, float]:
        n = len(hist)
        best = (0.0, 0.0)
        for k in (0, 4):
            mux = sum(s[k] for s in hist) / n
            muy = sum(s[k + 1] for s in hist) / n
            mdx = sum(s[2] for s in hist) / n
            mdy = sum(s[3] for s in hist) / n
            cov = vu = vd = 0.0
            for s in hist:
                ax, ay, bx, by = s[k] - mux, s[k + 1] - muy, s[2] - mdx, s[3] - mdy
                cov += ax * bx + ay * by
                vu += ax * ax + ay * ay
                vd += bx * bx + by * by
            if vu < 0.5 or vd < 1e-6:
                continue
            r = cov / math.sqrt(vu * vd)
            if r > best[0]:
                best = (r, cov / vu)
        return best

    def me_track(self) -> dict[str, Any] | None:
        if self._me[0] == self.t:
            return self._me[1]
        best: dict[str, Any] | None = None
        scrolls = sum(1 for g in self.ghist if g[2] or g[3])
        if not self.follow and (self.follow_known or scrolls < 2):
            cands = []
            for tr in self.tracks:
                h, kn, b = tr["hist"], tr["known"], tr["blob"]
                if (
                    tr["seen"] != self.t
                    or b.static
                    or len(h) < (4 if kn else CTL_ME_N)
                    or _key_events(h) < (1 if kn else CTL_ME_EV)
                    or _responses(h) < (1 if kn else 2)
                    or not _is_sprite_shape(b)
                    or _is_worldly_motion(h)
                ):
                    continue
                r, gain = self._fit(h)
                tr["r"] = r
                if r >= (CTL_ME_R - 0.1 if kn else CTL_ME_R) and gain >= 2.0:
                    cands.append(tr)
            if cands:
                top = max(cands, key=lambda tr: tr["r"])
                near = [tr for tr in cands if math.hypot(tr["x"] - top["x"], tr["y"] - top["y"]) < 60.0]
                best = max(near, key=lambda tr: tr["n"])
                self.prior = (best["rgb"], best["n"])
            else:
                last = self.me_ref
                if (
                    last is not None
                    and self.t - last["seen"] <= 0.6
                    and not last["blob"].static
                    and _is_sprite_shape(last["blob"])
                    and not _is_worldly_motion(last["hist"])
                    and any(tr is last for tr in self.tracks)
                ):
                    h = last["hist"]
                    if _key_events(h) < CTL_ME_EV or self._fit(h)[0] >= 0.3:
                        best = last
        self.me_ref = best
        self._me = (self.t, best)
        return best

    def me(self) -> Blob | None:
        tr = self.me_track()
        return tr["blob"] if tr is not None else None

    def describe(self) -> str:
        tr = self.me_track()
        if tr is not None:
            b = tr["blob"]
            return f"  player ({len(tr['hist'])} obs): {b!r} rgb({b.r},{b.g},{b.b}) = s.me()"
        if self.moves < 8:
            return "  player: not identified yet (s.me() None until keys move it)"
        if self.follow:
            return "  player: camera follows player near center (s.me() is None; steer by scene)"
        return "  player: none matched movement keys (find by colour)"

    def moving_velocities(self, limit: int = 4) -> str:
        """Summarize up to `limit` steadily moving non-static tracked colors per 0.2s tick."""
        chosen: list[tuple[tuple[int, int, int], str]] = []
        for tr in sorted(self.tracks, key=lambda a: -len(a["hist"])):
            b = tr["blob"]
            vel = tr.get("vel")
            if tr["seen"] != self.t or vel is None or b.static or math.hypot(vel[0], vel[1]) < 15.0:
                continue
            if any(_near_rgb(b.rgb, c) for c, _ in chosen):
                continue
            dx, dy = int(round(vel[0] * 0.2)), int(round(vel[1] * 0.2))
            chosen.append((b.rgb, f"{b.rgb} at ({b.x},{b.y}) moves ({dx:+},{dy:+})"))
            if len(chosen) >= limit:
                break
        return " / ".join(line for _, line in chosen)


def ctl_palette(cur: np.ndarray | None, prev: np.ndarray | None = None, k: int = 8, tracker: CtlTracker | None = None) -> str:
    """Summarize dominant object colors, moving objects, and detected player blob for Coach."""
    if cur is None:
        return "  (no controller view yet)"
    h, w, _ = cur.shape
    static = tracker.static_mask() if tracker is not None else None
    q = (cur >> 5).astype(np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = np.bincount(code.ravel(), minlength=512)
    total = float(h * w)
    lines: list[str] = []
    bg: tuple[int, int, int] | None = None
    shown = 0
    for c in np.argsort(-counts, kind="stable"):
        nc = int(counts[c])
        if nc < max(4, int(total * 0.0002)) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(axis=0))
        share = nc / total
        if not lines and share >= 0.25:
            lines.append(f"  background ({r},{g},{b}) {share:.0%}")
            bg = (r, g, b)
            continue
        if bg is not None and _near_rgb((r, g, b), bg, tol=CTL_TOL - 1):
            continue
        bl = ctl_blobs(mask, limit=200, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        more = f" (+{len(bl) - 5} more)" if len(bl) > 5 else ""
        lines.append(f"  ({r},{g},{b}) {100 * share:.1f}%: " + " ".join(map(repr, bl[:5])) + more)
    if prev is not None and prev.shape == cur.shape:
        mv = ctl_blobs(np.abs(cur - prev).max(axis=-1) > CTL_TOL, limit=5, min_n=2)
        lines.append("  moving now: " + (" ".join(map(repr, mv)) if mv else "nothing"))
    if tracker is not None:
        lines.append(tracker.describe())
        mv_vel = tracker.moving_velocities()
        if mv_vel:
            lines.append(f"  velocities (/0.2s): {mv_vel}")
    return "\n".join(lines)


class CtlState:
    """Safe pixel query API exposed as `s` inside Coach-generated `control(s)` functions."""

    def __init__(
        self,
        cur: np.ndarray,
        prev: np.ndarray | None,
        mem: dict[str, Any],
        elapsed_in_ctl: float,
        call_n: int,
        last_cmd: str,
        tracker: CtlTracker | None = None,
    ) -> None:
        self._cur = cur
        self._prev = prev
        self._cache: dict[tuple[Any, ...], Any] = {}
        self.mem = mem
        self.t = elapsed_in_ctl
        self.n = call_n
        self.last = last_cmd
        self.W = 1000
        self.H = 1000
        self.seen: dict[tuple[Any, ...], list[Blob]] = {}
        self._tracker = tracker if tracker is not None and tracker.view is cur else None
        self._static = self._tracker.static_mask() if self._tracker is not None else None
        sh = self._tracker.shift if self._tracker is not None else (0.0, 0.0, 0.0)
        self.shift = (int(round(sh[0])), int(round(sh[1]))) if sh[2] >= CTL_SHIFT_MIN else (0, 0)

    def find(self, rgb: tuple[int, int, int] | list[int], tol: int = CTL_TOL, min_n: int = 1) -> list[Blob]:
        rgb_t = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        key = ("f", rgb_t, int(tol), int(min_n))
        if key not in self._cache:
            d = np.abs(self._cur - np.array(rgb_t, dtype=np.int16)).max(axis=-1)
            self._cache[key] = ctl_blobs(d <= int(tol), min_n=int(min_n), img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[("find", rgb_t, int(tol))] = self._cache[key]
        return list(self._cache[key])

    def moving(self, tol: int = CTL_TOL, min_n: int = 1) -> list[Blob]:
        key = ("m", int(tol), int(min_n))
        if key not in self._cache:
            if self._prev is None or self._prev.shape != self._cur.shape:
                self._cache[key] = []
            else:
                mask = np.abs(self._cur - self._prev).max(axis=-1) > int(tol)
                self._cache[key] = ctl_blobs(mask, min_n=int(min_n), img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[("moving", int(tol))] = self._cache[key]
        return list(self._cache[key])

    def me(self) -> Blob | None:
        if "me" not in self._cache:
            self._cache["me"] = self._tracker.me() if self._tracker is not None else None
        if len(self.seen) < 12:
            b = self._cache["me"]
            self.seen[("me",)] = [b] if b is not None else []
        return self._cache["me"]

    @staticmethod
    def _xy(a: Blob | tuple[float, float]) -> tuple[float, float]:
        return (float(a.x), float(a.y)) if isinstance(a, Blob) else (float(a[0]), float(a[1]))

    def dist(self, a: Blob | tuple[float, float], b: Blob | tuple[float, float]) -> float:
        ax, ay = self._xy(a)
        bx, by = self._xy(b)
        return math.hypot(ax - bx, ay - by)

    def nearest(self, blobs: list[Blob], x: Blob | float, y: float | None = None) -> Blob | None:
        px, py = self._xy(x) if y is None else (float(x), float(y))  # type: ignore[arg-type]
        valid = [b for b in (blobs or []) if isinstance(b, Blob)]
        return min(valid, key=lambda b: (b.x - px) ** 2 + (b.y - py) ** 2) if valid else None

    def lead(self, blob: Blob | tuple[float, float], seconds: float = 0.2) -> tuple[int, int]:
        """Predict next (x, y) on 0-999 grid after `seconds` using tracked velocity, clamped to +/-100."""
        px, py = self._xy(blob)
        tr = self._tracker
        if tr is None or not isinstance(blob, Blob):
            return int(round(max(0.0, min(999.0, px)))), int(round(max(0.0, min(999.0, py))))
        matches = [
            t
            for t in tr.tracks
            if t["seen"] == tr.t
            and "vel" in t
            and _near_rgb(t["rgb"], blob.rgb)
            and abs(t["x"] - blob.x) + abs(t["y"] - blob.y) <= 14
        ]
        if not matches:
            return int(round(max(0.0, min(999.0, px)))), int(round(max(0.0, min(999.0, py))))
        best = min(matches, key=lambda t: (abs(t["x"] - blob.x) + abs(t["y"] - blob.y), -int(t["n"])))
        vx, vy = best["vel"]
        dt = min(0.45, max(0.0, float(seconds)))
        dx = max(-100.0, min(100.0, dt * vx))
        dy = max(-100.0, min(100.0, dt * vy))
        return (
            int(round(max(0.0, min(999.0, px + dx)))),
            int(round(max(0.0, min(999.0, py + dy)))),
        )

    def pixel(self, x: float, y: float) -> tuple[int, int, int]:
        h, w, _ = self._cur.shape
        px = int(min(w - 1, max(0, x * w / 1000.0)))
        py = int(min(h - 1, max(0, y * h / 1000.0)))
        return tuple(int(v) for v in self._cur[py, px])


class _BudgetExceeded(Exception):
    pass


def _run_limited(fn: Any, args: tuple[Any, ...], max_lines: int = CTL_MAX_LINES) -> Any:
    left = [max_lines]

    def _tracer(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code.co_filename != _CTL_FILE:
            return None
        if event == "line":
            left[0] -= 1
            if left[0] < 0:
                raise _BudgetExceeded("execution step limit exceeded")
        return _tracer

    old = sys.gettrace()
    sys.settrace(_tracer)
    try:
        return fn(*args)
    finally:
        sys.settrace(old)


def extract_controller_source(text: str) -> str:
    """Extract `def control(s):` Python snippet from Coach output."""
    t = text.strip()
    in_fence = "```" in t
    if in_fence:
        parts = t.split("```")
        if len(parts) >= 2:
            t = re.sub(r"^\s*(?:python|py)\b", "", parts[1].lstrip(), count=1, flags=re.I)
    lines = [ln.rstrip() for ln in t.splitlines()]
    ctrl_idx = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("def control")), None)
    if ctrl_idx is None:
        return ""
    if in_fence:
        start = next((i for i, ln in enumerate(lines[: ctrl_idx + 1]) if ln.strip()), ctrl_idx)
    else:
        start = ctrl_idx
        while start > 0:
            prev = lines[start - 1]
            if re.match(r"^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|#)", prev) or prev.startswith((" ", "\t")):
                start -= 1
            elif not prev.strip() and start >= 2 and (
                re.match(r"^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|#)", lines[start - 2])
                or lines[start - 2].startswith((" ", "\t"))
            ):
                start -= 1
            else:
                break
        while start < ctrl_idx and not lines[start].strip():
            start += 1
    end = next((i for i in range(ctrl_idx + 1, len(lines)) if _FIELD_RE.match(lines[i])), len(lines))
    body = lines[start:end]
    lead = min((len(ln) - len(ln.lstrip()) for ln in body if ln.strip()), default=0)
    body = [ln[lead:] for ln in body]
    while body and not body[-1].strip():
        body.pop()
    for cut in range(min(12, len(body))):
        src = "\n".join(body[: len(body) - cut]).rstrip()
        try:
            ast.parse(src)
            return src
        except SyntaxError:
            continue
    return "\n".join(body)


def compile_controller(src: str) -> tuple[Any | None, str]:
    """AST-validate and compile `control(s)` inside a restricted sandbox."""
    if not src or "def control" not in src:
        return None, "missing def control(s)"
    src = "\n".join(
        ln for ln in src.splitlines() if not _IMPORT_OK_RE.match(ln) and not ln.lstrip().startswith("#")
    )
    if len(src) > CTL_SRC_MAX:
        return None, f"too long ({len(src)} chars)"
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return None, f"syntax error line {exc.lineno}: {exc.msg}"
    for node in ast.walk(tree):
        if isinstance(node, _BAD_NODES):
            return None, f"{type(node).__name__} not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return None, f"private attribute {node.attr} not allowed"
        if isinstance(node, ast.Name) and (node.id in _BAD_NAMES or node.id.startswith("__")):
            return None, f"{node.id} not allowed"
    ns: dict[str, Any] = dict(_MATH_NAMES)
    ns.update({"__builtins__": _SAFE_BUILTINS, "math": math, "random": random})
    try:
        _run_limited(exec, (compile(tree, _CTL_FILE, "exec"), ns), max_lines=5000)
    except BaseException as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {str(exc)[:80]}"
    fn = ns.get("control")
    if not callable(fn):
        return None, "control not callable"
    return fn, ""


@dataclass
class Controller:
    """Running Coach-synthesized pixel controller with execution telemetry."""

    fn: Any
    src: str
    t0: float
    renewed: float = field(init=False)
    mem: dict[str, Any] = field(default_factory=dict)
    n: int = 0
    errors: int = 0
    dsl_errors: int = 0
    still: int = 0
    same_n: int = 0
    idle_ticks: int = 0
    last: str = ""
    last_t: float = -1e9
    err: str = ""
    on: bool = True
    stopped: str = ""
    last_progress: float = field(init=False)
    cycle: collections.deque = field(default_factory=lambda: collections.deque(maxlen=4))
    cycle_n: int = 0
    trace: collections.deque = field(default_factory=lambda: collections.deque(maxlen=CTL_TRACE))
    last_seen: dict[tuple[Any, ...], list[Blob]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.renewed = self.t0
        self.last_progress = self.t0

    def call(
        self,
        cur: np.ndarray,
        prev: np.ndarray | None,
        elapsed_s: float,
        tracker: CtlTracker | None = None,
    ) -> tuple[str | None, str]:
        state = CtlState(cur, prev, self.mem, elapsed_s - self.t0, self.n, self.last, tracker)
        t_start = time.perf_counter()
        why = ""
        out: Any = None
        try:
            out = _run_limited(self.fn, (state,))
        except BaseException as exc:  # noqa: BLE001
            why = f"{type(exc).__name__}: {str(exc)[:100]}"
        dt = time.perf_counter() - t_start
        self.n += 1
        if not why and dt > CTL_SLOW_S:
            why = f"slow call ({dt * 1000:.0f}ms)"
        if not why and out is not None and not isinstance(out, str):
            why = f"returned {type(out).__name__}, expected str"
        self.last_seen = state.seen
        if why:
            self.errors += 1
            self.err = why
            self.trace.append(("(error)", {q: len(b) for q, b in state.seen.items()}))
            return None, why
        self.errors = 0
        out_str = (out or "").strip()
        line = out_str.splitlines()[0].strip() if out_str else ""
        self.trace.append((line, {q: len(b) for q, b in state.seen.items()}))
        return line, ""

    def status(self, elapsed_s: float) -> str:
        head = (
            f"running for {elapsed_s - self.t0:.0f}s ({self.n} calls)"
            if self.on
            else f"paused ({self.stopped}) after {self.n} calls; CODE: keep resumes"
        )
        out = [head]
        if self.trace:
            hits: collections.Counter = collections.Counter()
            total: collections.Counter = collections.Counter()
            for _, seen in self.trace:
                for q, cnt in seen.items():
                    total[q] += 1
                    hits[q] += int(cnt > 0)
            for q in list(total)[:8]:
                qname = (
                    f"s.find({q[1]}, tol={q[2]})"
                    if q[0] == "find"
                    else ("s.me()" if q[0] == "me" else f"s.moving(tol={q[1]})")
                )
                last_b = self.last_seen.get(q)
                shown = (
                    " ".join(f"{b!r} rgb({b.r},{b.g},{b.b})" for b in last_b[:4])
                    if last_b
                    else "nothing"
                )
                out.append(f"  {qname}: hit {hits[q]}/{total[q]}; last={shown}")
            cmds = collections.Counter(c for c, _ in self.trace)
            out.append(
                f"  cmds (last {len(self.trace)}): "
                + ", ".join(f"{(c or '(keep)')[:50]} x{k}" for c, k in cmds.most_common(4))
            )
        if self.err:
            out.append(f"  last_error: {self.err}")
        return "\n".join(out)


def trial_controller(
    fn: Any,
    src: str,
    samples: list[tuple[float, np.ndarray]],
    tracker: CtlTracker | None,
    width: int,
    height: int,
    crop_box: tuple[int, int, int, int] | None = None,
) -> str:
    """Dry-run a compiled controller on up to 3 recent frames before installing it; returns '' if healthy."""
    if not samples:
        return ""
    from .dsl import compile_dsl, has_opposing_dirs

    shadow = Controller(fn=fn, src=src, t0=samples[0][0])
    prev: np.ndarray | None = None
    outputs: list[str] = []
    for t, view in samples:
        line, err = shadow.call(view, prev, t, tracker)
        if err:
            shadow = Controller(fn=fn, src=src, t0=t)
            line2, err2 = shadow.call(view, None, t, tracker)
            if err2:
                return err2
            line = line2
        if line is None:
            return "returned None"
        up = line.upper()
        if line and up != "DONE" and not up.startswith("DONE"):
            if has_opposing_dirs(line):
                return f"opposing directions: {line[:40]}"
            if compile_dsl(line, width, height, default_hold_ms=1400, crop_box=crop_box) is None:
                return f"unreadable DSL: {line[:40]}"
        outputs.append(line)
        if line:
            shadow.last = line
        prev = view
    # Reject blind open-loop keyboard scripts that ignore pixels, timer, tick count, and memory.
    used_pixels = any(bool(q) for _, q in shadow.trace) or (".pixel" in src)
    has_mouse_or_state = any(
        k in outputs[0].lower() for k in ("mouse", "click", "drag", "move", "rclick", "clicks")
    ) or bool(re.search(r"\bs\.(?:t|n|mem)\b", src))
    if (
        len(outputs) >= 3
        and outputs[0]
        and len(set(outputs)) == 1
        and not has_mouse_or_state
        and not used_pixels
        and any(float(np.abs(samples[i][1].astype(np.int16) - samples[0][1].astype(np.int16)).max(-1).mean()) > 1.5 for i in range(1, len(samples)))
    ):
        return f"constant open-loop cmd {outputs[0]!r} with no pixel queries; branch on pixels"
    return ""
