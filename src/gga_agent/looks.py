"""Appearance-based object tracking (`Looks`) for closed-loop pixel controllers.

The Coach names objects once using bounding boxes on its screenshot (`OBJECTS: player x1 y1 x2 y2; ...`).
Each object is modeled by colors that distinguish it from the background plus its mirrored/rotated
pixel pattern, allowing `s.see(name)` / `s.all(name)` to re-locate sprites at 5 Hz on CPU (~4 ms/call)
even when single-color `s.find()` hits background clutter.
"""
from __future__ import annotations

import collections
import re
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2 as _cv2
except Exception:
    _cv2 = None

LOOK_SIDE = 400
LOOK_MIN = 6
LOOK_MAX = 0.45
LOOK_KEEP = 0.50
LOOK_ROT = True
LOOK_OUT = 0.15

_RESAMPLE_BOX = getattr(getattr(Image, "Resampling", Image), "BOX", 4)
_RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR", 2)

_OBJ_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_ ]{0,23}?)\s*[=:\-]?\s*[\[(<]?\s*"
    r"(\d{1,4})\s*[, ]\s*(\d{1,4})\s*[, ]\s*(\d{1,4})\s*[, ]\s*(\d{1,4})\s*[\])>]?"
)


def look_view(frame: Image.Image, fbox: tuple[float, float, float, float] | None = None) -> np.ndarray:
    """Return the game area as an RGB uint8 array with longest side <= LOOK_SIDE."""
    im = frame.crop(fbox) if fbox else frame
    k = LOOK_SIDE / max(1, max(im.size))
    if k < 1.0:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), _RESAMPLE_BOX)
    return np.asarray(im.convert("RGB"))


def _hist(px: np.ndarray) -> np.ndarray:
    """Smoothed 16x16x16 RGB color histogram tolerant to JPEG compression noise."""
    if px.size == 0:
        return np.zeros((16, 16, 16), dtype=np.float32)
    q = px.reshape(-1, 3).astype(np.int32) >> 4
    h = np.bincount((q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2], minlength=4096).astype(np.float32).reshape(16, 16, 16)
    for ax in range(3):
        p = np.pad(h, [(1, 1) if a == ax else (0, 0) for a in range(3)])
        h = (
            np.take(p, range(0, 16), ax)
            + 2.0 * np.take(p, range(1, 17), ax)
            + np.take(p, range(2, 18), ax)
        ) / 4.0
    return h


def _resize_patch(patch: np.ndarray, w: int, h: int) -> np.ndarray:
    if patch.shape[1] == w and patch.shape[0] == h:
        return np.ascontiguousarray(patch)
    if _cv2 is not None:
        return np.ascontiguousarray(_cv2.resize(patch, (w, h)))
    return np.ascontiguousarray(np.asarray(Image.fromarray(patch).resize((w, h), _RESAMPLE_BILINEAR)))


def _ncc_peak(roi: np.ndarray, tpl: np.ndarray) -> tuple[float, int, int]:
    """Best normalized cross-correlation (score, top_left_x, top_left_y) inside roi."""
    rh, rw = roi.shape[:2]
    th, tw = tpl.shape[:2]
    if rh < th or rw < tw:
        return 0.0, 0, 0
    if _cv2 is not None:
        r = _cv2.matchTemplate(roi, tpl, _cv2.TM_CCOEFF_NORMED)
        _, v, _, (px, py) = _cv2.minMaxLoc(r)
        return (float(v), int(px), int(py)) if np.isfinite(v) and v <= 1.01 else (0.0, 0, 0)
    # Pure NumPy fallback when OpenCV is unavailable (strided sliding_window_view bounds cost even for large boxes).
    step = max(1, (max(th, tw) + 19) // 20)
    rf = roi[::step, ::step].astype(np.float32)
    tf = tpl[::step, ::step].astype(np.float32)
    sh, sw = tf.shape[:2]
    if rf.shape[0] < sh or rf.shape[1] < sw:
        return 0.0, 0, 0
    t_zm = tf - tf.mean()
    t_norm = float(np.sqrt((t_zm * t_zm).sum()))
    if t_norm < 1e-4:
        return 0.0, 0, 0
    win = np.lib.stride_tricks.sliding_window_view(rf, (sh, sw, 3))[:, :, 0]
    w_mean = win.mean(axis=(2, 3, 4), keepdims=True)
    w_zm = win - w_mean
    num = (w_zm * t_zm).sum(axis=(2, 3, 4))
    den = np.sqrt((w_zm * w_zm).sum(axis=(2, 3, 4))) * t_norm + 1e-6
    corr = num / den
    flat_idx = int(np.argmax(corr))
    py, px = divmod(flat_idx, corr.shape[1])
    v = float(corr[py, px])
    return (v, int(px * step), int(py * step)) if np.isfinite(v) and v <= 1.01 else (0.0, 0, 0)


class Look:
    """Appearance model for one object named on the 0-999 grid."""

    def __init__(self, view: np.ndarray, x: float, y: float, w: float, h: float, still: np.ndarray | None = None):
        H, W = view.shape[:2]
        self.w = int(min(W * LOOK_MAX, max(LOOK_MIN, round(w * W / 1000.0))))
        self.h = int(min(H * LOOK_MAX, max(LOOK_MIN, round(h * H / 1000.0))))
        self.x0 = int(min(W - self.w, max(0, round(x * W / 1000.0 - self.w / 2.0))))
        self.y0 = int(min(H - self.h, max(0, round(y * H / 1000.0 - self.h / 2.0))))
        box = np.zeros((H, W), bool)
        box[self.y0:self.y0 + self.h, self.x0:self.x0 + self.w] = True
        own = box
        self.fixed = True
        if still is not None and still.shape == (H, W):
            moved = box & ~still
            self.fixed = int(moved.sum()) < 0.1 * int(box.sum())
            if int(moved.sum()) >= max(8, 0.25 * int(box.sum())):
                own = moved
        hin = _hist(view[own])
        hout = _hist(view[~box])
        m = max(4, self.w // 2, self.h // 2)
        ring = np.zeros((H, W), bool)
        ring[max(0, self.y0 - m):self.y0 + self.h + m, max(0, self.x0 - m):self.x0 + self.w + m] = True
        hr = _hist(view[ring & ~box])
        near = hr / max(1.0, float(hr.sum()))
        hin_n = hin / max(1.0, float(hin.sum()))
        hout_n = hout / max(1.0, float(hout.sum()))
        self.stands_out = 1.0 - float(np.minimum(hin_n, near).sum())
        self.lut = (hin_n / (hin_n + 4.0 * hout_n + 1e-6)).astype(np.float32)
        self.patch = np.ascontiguousarray(view[self.y0:self.y0 + self.h, self.x0:self.x0 + self.w].copy())
        px = self.patch.reshape(-1, 3).astype(np.int32)
        p = self.lut[px[:, 0] >> 4, px[:, 1] >> 4, px[:, 2] >> 4] + 1e-6
        self.rgb = tuple(int(v) for v in (px * p[:, None]).sum(0) / p.sum())
        bg_sample = view[~box][::7]
        self.bg = [float(b) for b in (np.median(bg_sample, 0) if bg_sample.size else (0.0, 0.0, 0.0))]
        self.tpl: list[np.ndarray] = [self.patch, np.ascontiguousarray(self.patch[:, ::-1].copy())]
        if LOOK_ROT and 0.5 < (self.w / max(1, self.h)) < 2.0:
            for k in (1, 3, 2):
                r = np.rot90(self.patch, k)
                self.tpl.append(_resize_patch(r, self.w, self.h))
        self.scen: np.ndarray | None = None
        self.seen: collections.deque[bool] = collections.deque(maxlen=50)
        cmap = self._colour(view, None if self.fixed else still)
        cy = min(H - 1, max(0, self.y0 + self.h // 2))
        cx = min(W - 1, max(0, self.x0 + self.w // 2))
        self.ref = max(1e-6, float(cmap[cy, cx]))

    def _colour(self, view: np.ndarray, still: np.ndarray | None = None) -> np.ndarray:
        """Per-pixel fraction of own-colored pixels inside a (w, h) window."""
        w, h = self.w, self.h
        H, W = view.shape[:2]
        l, u = w // 2, h // 2
        q = view.astype(np.int32) >> 4
        p = self.lut.ravel()[(q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]]
        if still is not None and still.shape == (H, W):
            p = np.where(still, 0.0, p)
        padded = np.pad(p, ((u, h - u), (l, w - l)))
        ii = np.pad(padded.cumsum(0, dtype=np.float32).cumsum(1, dtype=np.float32), ((1, 0), (1, 0)))
        return ((ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]) / max(1, w * h))[:H, :W]

    def _pattern(self, view: np.ndarray, x: int, y: int) -> tuple[float, int, int]:
        """Best template match score and centered (x, y) near (x, y)."""
        w, h = self.w, self.h
        H, W = view.shape[:2]
        m = 3 + max(w, h) // 3
        x0, y0 = x - w // 2 - m, y - h // 2 - m
        x1, y1 = x0 + w + 2 * m, y0 + h + 2 * m
        roi = view[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
        pad_top = max(0, -y0)
        pad_bot = max(0, y1 - H)
        pad_left = max(0, -x0)
        pad_right = max(0, x1 - W)
        if pad_top or pad_bot or pad_left or pad_right:
            bg_val = tuple(int(round(v)) for v in self.bg)
            if _cv2 is not None:
                roi = _cv2.copyMakeBorder(roi, pad_top, pad_bot, pad_left, pad_right, _cv2.BORDER_CONSTANT, value=bg_val)
            else:
                bg_arr = np.full((y1 - y0, x1 - x0, 3), bg_val, dtype=np.uint8)
                bg_arr[pad_top:pad_top + roi.shape[0], pad_left:pad_left + roi.shape[1]] = roi
                roi = bg_arr
        best = (0.0, x, y)
        for tp in self.tpl:
            v, px, py = _ncc_peak(roi, tp)
            if v > best[0]:
                best = (v, x0 + px + w // 2, y0 + py + h // 2)
        return best

    def find(
        self,
        view: np.ndarray,
        limit: int = 12,
        near: tuple[float, float] | None = None,
        static: np.ndarray | None = None,
        leash: float = 0.3,
        keep: float = LOOK_KEEP,
    ) -> list[tuple[int, int, float]]:
        """Return [(cx, cy, score), ...] in pixels, sorted best first."""
        SH, SW = view.shape[:2]
        if SH <= self.h or SW <= self.w:
            return []
        s = np.minimum(1.0, self._colour(view, static) / self.ref)
        if near is not None:
            yy, xx = np.ogrid[:s.shape[0], :s.shape[1]]
            s = s - leash * np.minimum(1.0, np.hypot((xx - near[0]) / SW, (yy - near[1]) / SH) / 0.3)
        else:
            s = s.copy()
        out: list[tuple[int, int, float]] = []
        rx, ry = max(2, self.w * 2 // 3), max(2, self.h * 2 // 3)
        use_tpl = bool(self.tpl)
        # Keep pure-NumPy NCC fast by running template check only on top candidates.
        max_iters = limit + 4 if _cv2 is not None else min(limit + 2, 8)
        while len(out) < max_iters:
            y, x = divmod(int(s.argmax()), s.shape[1])
            v = float(s[y, x])
            if v < keep * (0.8 if use_tpl else 1.0):
                break
            s[max(0, y - ry):y + ry + 1, max(0, x - rx):x + rx + 1] = -1.0
            if use_tpl:
                t_score, tx, ty = self._pattern(view, x, y)
                v = 0.6 * v + 0.4 * t_score
                if t_score > 0.6:
                    x, y = tx, ty
            if v >= keep and all(abs(x - o[0]) > self.w // 2 or abs(y - o[1]) > self.h // 2 for o in out):
                out.append((min(SW - 1, max(0, x)), min(SH - 1, max(0, y)), v))
        out.sort(key=lambda c: -c[2])
        return out[:limit]


class Looks:
    """Tracks up to MAX named objects across frames."""

    MAX = 8

    def __init__(self) -> None:
        self.items: dict[str, Look] = {}
        self.pos: dict[str, tuple[int, int, float]] = {}
        self.hist: dict[tuple[str, bool], tuple[float, list[tuple[int, int]]]] = {}
        self.memo: dict[tuple[str, bool], list[tuple[int, int, int, int, float, tuple[float, float]]]] = {}
        self.said: dict[str, str] = {}
        self.moved: dict[str, float] = {}
        self.view: np.ndarray | None = None
        self.t: float = 0.0
        self.changed: np.ndarray | None = None

    def on_scene_change(self) -> None:
        """Clear last positions after a big scene change while preserving learned sprite appearances."""
        self.pos = {}
        self.hist = {}
        self.memo = {}

    def update(self, view: np.ndarray, t: float) -> None:
        self.memo = {}
        if self.view is None or self.view.shape != view.shape or t < self.t:
            self.changed = np.full(view.shape[:2], t, np.float32)
            self.pos = {}
        else:
            diff_mask = np.abs(view.astype(np.int16) - self.view.astype(np.int16)).max(-1) > 24
            self.changed[diff_mask] = t
        self.view = view
        self.t = t

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, float, dict[str, tuple[int, int, int, int]]] | None:
        if self.view is None or self.changed is None:
            return None
        where = {n: (g[0][0], g[0][1], g[0][2], g[0][3]) for n in self.items for g in [self.get(n)] if g}
        return (self.view, self.changed.copy(), self.t, where)

    def learn(self, name: str, snap: tuple[Any, ...], box: tuple[float, float, float, float]) -> str:
        """Learn an object from its box (cx, cy, w, h) in a snapshot."""
        view, changed, t, where = snap
        old = self.items.get(name)
        was = where.get(name)
        if (
            old is not None
            and was is not None
            and abs(was[0] - box[0]) <= max(15.0, 0.6 * max(was[2], box[2]))
            and abs(was[1] - box[1]) <= max(15.0, 0.6 * max(was[3], box[3]))
        ):
            self.said[name] = "same"
            return "same"
        still = (t - changed) > 4.0
        k = Look(view, *box, still=still)
        k.scen = None if k.fixed else still
        if k.stands_out < LOOK_OUT:
            self.said[name] = "empty"
            return "empty"
        self.items.pop(name, None)
        while len(self.items) >= self.MAX:
            self.items.pop(next(iter(self.items)))
        self.items[name] = k
        self.pos[name] = (k.x0 + k.w // 2, k.y0 + k.h // 2, t)
        self.moved[name] = self.t
        self.memo = {}
        self.said[name] = "new" if old is None or was is None else "moved"
        return self.said[name]

    def _still(self, k: Look) -> np.ndarray | None:
        return None if k.fixed or self.changed is None else (self.t - self.changed > 4.0)

    def _see(self, name: str) -> list[tuple[int, int, float]]:
        k = self.items[name]
        p = self.pos.get(name)
        gone = self.t - p[2] if p is not None else 9.0
        still = self._still(k)
        if still is not None:
            still = still.copy()
            old = k.scen & still if k.scen is not None and k.scen.shape == still.shape else np.zeros_like(still)
            if p is not None:
                still[max(0, p[1] - k.h):p[1] + k.h + 1, max(0, p[0] - k.w):p[0] + k.w + 1] = False
            still = k.scen = still | old
        c = k.find(
            self.view,
            1,
            near=p[:2] if (p is not None and gone < 3.0) else None,
            static=still,
            leash=0.5 if gone < 1.0 else 0.25,
            keep=0.38 if gone < 1.0 else LOOK_KEEP,
        )
        k.seen.append(bool(c))
        if c:
            if p is None or abs(c[0][0] - p[0]) + abs(c[0][1] - p[1]) > 4:
                self.moved[name] = self.t
            self.pos[name] = (c[0][0], c[0][1], self.t)
        return c

    def get(self, name: str, every: bool = False) -> list[tuple[int, int, int, int, float, tuple[float, float]]]:
        """Return [(cx, cy, w, h, score, (vx, vy))] on the 0-999 grid."""
        key = (name, bool(every))
        if key not in self.memo:
            if self.view is None or name not in self.items:
                return []
            k = self.items[name]
            H, W = self.view.shape[:2]
            c = k.find(self.view, 12, static=self._still(k)) if every else self._see(name)
            now = [(int(x * 1000 / W), int(y * 1000 / H)) for x, y, _ in c]
            t0, before = self.hist.get(key, (None, []))
            out = []
            for (gx, gy), (_, _, v) in zip(now, c):
                vel = (0.0, 0.0)
                if before and t0 is not None and 0.08 < (self.t - t0) < 0.85:
                    q = min(before, key=lambda q_: (q_[0] - gx) ** 2 + (q_[1] - gy) ** 2)
                    if abs(q[0] - gx) + abs(q[1] - gy) < 160:
                        dt = self.t - t0
                        vel = ((gx - q[0]) / dt, (gy - q[1]) / dt)
                out.append((gx, gy, max(1, int(k.w * 1000 / W)), max(1, int(k.h * 1000 / H)), round(v, 2), vel))
            self.hist[key] = (self.t, now)
            self.memo[key] = out
        return self.memo[key]

    def describe(self) -> str:
        """Summarize tracking quality for the Coach (without echoing positions to prevent blind copying)."""
        rows = []
        for name, k in self.items.items():
            one = self.get(name)
            many = self.get(name, True)
            n = len(k.seen)
            if n >= 5:
                r = f"  {name}: s.see finds it in {sum(k.seen)} of the last {n} looks"
            elif one:
                r = f"  {name}: s.see finds it"
            else:
                r = f"  {name}: s.see does not find it now"
            if one and (self.t - self.moved.get(name, self.t)) >= 5.0:
                r += f", standing still on screen for {self.t - self.moved[name]:.0f} s"
            r += f"; s.all finds {len(many)} now"
            status_note = {
                "same": "; your last box agrees with it",
                "moved": "; your last box was elsewhere, so it now follows what you pointed at",
            }.get(self.said.get(name, ""), "")
            r += status_note
            if k.ref < 0.06:
                r += "; its box had almost no colours of its own: a tighter box, or s.find"
            rows.append(r)
        for name, status in self.said.items():
            if status == "empty":
                rows.append(
                    f"  {name}: your last box showed only background, nothing learned from it: "
                    "read its place off the NOW screenshot again"
                )
        return "\n".join(rows)


def look_names(text: str) -> dict[str, tuple[float, float, float, float]]:
    """Parse 'player 590 640 650 700; enemy [300, 180, 340, 230]' -> {name: (cx, cy, w, h)}."""
    out: dict[str, tuple[float, float, float, float]] = {}
    for m in _OBJ_RE.finditer(text or ""):
        name = re.sub(r"\s+", "_", m.group(1).strip().lower()).strip("_")
        a, b, c, d = (int(v) for v in m.groups()[1:])
        if c > a and d > b:
            a, b, c, d = (a + c) / 2.0, (b + d) / 2.0, c - a, d - b
        if name and 4 <= c <= 450 and 4 <= d <= 450 and a < 1000 and b < 1000:
            out[name] = (a, b, c, d)
    return out


_LOOK_DOC = (
    "  s.see('player') -> the object you named 'player', where it is now (a blob) or None;  "
    "s.all('enemy') -> every object that looks like the one you named 'enemy', best match first. "
    "Name them in the OBJECTS line: each name with its box x1 y1 x2 y2 (left top right bottom on the 0-999 grid), "
    "read off the NOW screenshot and tight around ONE object. They are found again by their looks (all their colours "
    "and their pattern, also mirrored or turned) while they move; s.find with a single colour often hits the background. "
    "So use s.see and s.all for the player, threats and targets, and s.find only for plain coloured areas\n"
)
_LOOK_EX = (
    "The same with named objects (better):\n"
    "OBJECTS: player 590 640 650 700; enemy 300 180 340 230\n"
    "def control(s):\n"
    "    p = s.see('player')\n"
    "    foes = s.all('enemy')\n"
    "    if not p or not foes:\n"
    "        return 'hold Space'\n"
    "    f = s.nearest(foes, p.x, p.y)\n"
    "    x, y = s.lead(f, 0.2)\n"
    "    return f'hold Space+Mouse {int(x)} {int(y)}'\n"
)
_LOOK_LINE = (
    "\nOBJECTS: for a controller: the player and one of each kind of thing it must see, as "
    "name x1 y1 x2 y2; name x1 y1 x2 y2 (boxes from the NOW screenshot). While a controller plays, "
    "give the player's box in EVERY reply: look at the NOW screenshot and measure it there, do not repeat "
    "an earlier one or trust the controller; it is compared with what s.see follows, and corrects it. "
    "The other names stay known: box them again only when they look different or are not found. No controller: none"
)


def looks_prompt(prompt: str) -> str:
    """Inject OBJECTS / s.see / s.all guidance into SYSTEM_PLAN without changing default prompt text."""
    out = prompt
    replacements = (
        ("  s.find((r, g, b), tol=30) ->", _LOOK_DOC + "  s.find((r, g, b), tol=30) ->"),
        ("Paddle / catcher / steering:", _LOOK_EX + "Paddle / catcher / steering:"),
        ("\nCODE: none, keep, or a controller", _LOOK_LINE + "\nCODE: none, keep, or a controller"),
        ("Use s.me() when COLOURS names the player, else its colour;", "Find the player with s.see, or s.me() when COLOURS names it, else its colour;"),
    )
    for target, repl in replacements:
        if target in out:
            out = out.replace(target, repl, 1)
    return out
