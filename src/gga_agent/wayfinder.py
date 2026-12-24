"""Tile-grid navigator (`GGA_WAYFINDER=1`) for single-step arrow-key grid games.

Detects repeating tile pitch via 2D edge autocorrelation (FFT), identifies the player sprite
by matching appearance changes along the delivered `obs.program` step direction, tracks
visited and blocked cells, and navigates toward unvisited / salient tiles with BFS.
"""
from __future__ import annotations

from collections import Counter, deque
import os
import re
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2 as _cv2
except Exception:
    _cv2 = None

try:
    from .looks import _ncc_peak
except ImportError:
    from looks import _ncc_peak

_ARROWS = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")
_COMPASS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_KEY_TO_VEC = dict(zip(_ARROWS, _COMPASS))
_RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR", 2)


def wayfinder_enabled() -> bool:
    return os.environ.get("GGA_WAYFINDER", "0").strip().lower() in ("1", "true", "yes", "on")


def played_direction(program: list[dict[str, Any]] | None, first_frame: int | None, last_frame: int | None) -> tuple[int, int] | None:
    """Return single unambiguous arrow direction delivered between two frame indices, or None."""
    if not program or first_frame is None or last_frame is None or last_frame <= first_frame:
        return None
    dirs: list[tuple[int, int]] = []
    for item in program:
        a = max(int(first_frame), int(item.get("start_frame", 0)))
        b = min(int(last_frame), int(item.get("end_frame", 0)))
        if b <= a:
            continue
        keys = set(item.get("keys") or ())
        matched = [_KEY_TO_VEC[k] for k in _ARROWS if k in keys]
        if len(matched) == 1:
            dirs.append(matched[0])
        elif len(matched) > 1:
            return None
    if not dirs:
        return None
    return dirs[-1] if all(d == dirs[0] for d in dirs) else None


def navigable(info: dict[str, Any] | None) -> bool:
    """Return True when public description/controls describe a single-step arrow-key grid game."""
    if not info:
        return False
    c = str(info.get("controls", "")).lower()
    d = str(info.get("description", "")).lower()
    both = c + " " + d
    if not ("arrow" in c and any(w in both for w in ("step", "grid", "tile", "move", "maze"))):
        return False
    if any(w in both for w in (
        "first-person", "turn 90", "select", "units", "whole row", "rotate",
        "hold left", "slide it", "jump", "falling", "drag", "merge", "swap", "shoot", "aim",
    )):
        return False
    return any(w in both for w in ("tap", "each press", "per press", "one tile", "one step", "turn-based", "adjacent"))


def grid_pitch(view: np.ndarray) -> int | None:
    """Estimate square tile pitch (pixels) using edge autocorrelation across rows and columns."""
    if view.ndim != 3 or min(view.shape[:2]) < 24:
        return None
    gray = (0.299 * view[..., 0] + 0.587 * view[..., 1] + 0.114 * view[..., 2]).astype(np.float32)
    short = min(gray.shape)
    low, high = max(7, short // 38), short // 5
    if high < low + 2:
        return None
    values = []
    for a in (gray, gray.T):
        edge = np.abs(np.diff(a[::3], axis=1))
        edge -= edge.mean(1, keepdims=True)
        fft = np.fft.rfft(edge, n=2 * edge.shape[1], axis=1)
        corr = np.fft.irfft(np.sum((fft * fft.conj()).real, axis=0))[:high]
        values.append(corr / max(1e-4, float(corr[0])))
    both = np.minimum(*values)
    peaks = [i for i in range(low, high - 1) if both[i] > both[i - 1] and both[i] >= both[i + 1]]
    if not peaks:
        return None
    peak = max(peaks, key=lambda i: both[i])
    if both[peak] < 0.105:
        return None
    return next(i for i in peaks if both[i] >= 0.84 * both[peak])


def _approx_grid(pic: Image.Image) -> np.ndarray:
    im = pic.convert("RGB").copy()
    im.thumbnail((840, 840), _RESAMPLE_BILINEAR)
    return np.asarray(im)


def _box_sum(arr: np.ndarray, k: int) -> np.ndarray:
    """2D box sum with zero padding via integral image (returns same shape as arr)."""
    pad = k // 2
    padded = np.pad(arr.astype(np.float32), ((pad, k - 1 - pad), (pad, k - 1 - pad)))
    ii = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]) / max(1, k * k)


class Wayfinder:
    """Grid-cell tracker and BFS explorer for single-step tile games."""

    def __init__(self) -> None:
        self.pitch: int | None = None
        self.previous: np.ndarray | None = None
        self.where: tuple[int, int] | None = None
        self.pattern: np.ndarray | None = None
        self.ground: np.ndarray | None = None
        self.tiles: Counter[tuple[int, int]] = Counter()
        self.blocked: set[tuple[int, int]] = set()
        self.decisions = 0
        self.probes = 0
        self.confidence = 0
        self.moves = 0
        self.bumps = 0
        self.unseen = 0
        self.failures = 0
        self.cell: tuple[int, int] = (0, 0)
        self.past_time = 0.0
        self.note = "looking for a grid"

    def _identify(self, view: np.ndarray, vector: tuple[int, int]) -> None:
        p = self.pitch
        dx, dy = vector
        if not p or not (dx or dy) or self.previous is None:
            return
        x, y = p * dx, p * dy
        prev = self.previous
        st = np.abs(view.astype(np.int16) - prev.astype(np.int16)).max(-1)
        if (st > 34).mean() > 0.04:
            return
        moved = np.roll(st, (y, x), (0, 1))
        shift = np.roll(prev, (y, x), (0, 1))
        distance = np.abs(view.astype(np.int16) - shift.astype(np.int16)).mean(-1)
        similarity = np.clip((100.0 - distance) / 74.0, 0.0, 1.0)
        w = (np.minimum(st, moved) > 34) * similarity
        r = max(3, round(0.44 * p))
        k = 2 * r + 1
        patch = _box_sum(w, k)
        h, wd = patch.shape
        if h <= p or wd <= p:
            return
        patch[: p // 2, :] = 0
        patch[-p // 2 :, :] = 0
        patch[:, : p // 2] = 0
        patch[:, -p // 2 :] = 0
        if x > 0:
            patch[:, : min(wd, p + r)] = 0
        if y > 0:
            patch[: min(h, p + r), :] = 0
        if x < 0:
            patch[:, max(0, wd - p - r) :] = 0
        if y < 0:
            patch[max(0, h - p - r) :, :] = 0
        flat = int(np.argmax(patch))
        yy, xx = divmod(flat, wd)
        peak = float(patch[yy, xx])
        if peak < 0.08:
            return
        if yy - r < 0 or yy + r + 1 > view.shape[0] or xx - r < 0 or xx + r + 1 > view.shape[1]:
            return
        self.pattern = np.ascontiguousarray(view[yy - r : yy + r + 1, xx - r : xx + r + 1].copy())
        self.where = (xx, yy)
        by0 = max(0, yy - y - r)
        bx0 = max(0, xx - x - r)
        bg = view[by0 : min(view.shape[0], yy - y + r + 1), bx0 : min(view.shape[1], xx - x + r + 1)]
        self.ground = np.median(bg.reshape(-1, 3), 0) if bg.size else np.zeros(3)
        self.confidence = 1
        self.failures = 0
        self.cell = (0, 0)
        self.blocked.clear()
        self.tiles.clear()
        self.tiles[self.cell] = 1
        self.note = "sprite acquired"

    def _relocate(self, view: np.ndarray, vector: tuple[int, int]) -> bool:
        if self.where is None or self.pattern is None or not self.pitch:
            return False
        x, y = self.where
        p = self.pitch
        ph, pw = self.pattern.shape[:2]
        x0, y0 = max(0, x - 2 * p), max(0, y - 2 * p)
        crop = view[y0 : y + 2 * p + 1, x0 : x + 2 * p + 1]
        if crop.shape[0] < ph or crop.shape[1] < pw:
            return False
        score, px, py = _ncc_peak(crop, self.pattern)
        xx = x0 + px + pw // 2
        yy = y0 + py + ph // 2
        if not (0.45 < score <= 1.01):
            self.unseen += 1
            if self.unseen > 1:
                self.pattern = self.where = None
                self.confidence = 0
            return False
        self.unseen = 0
        step = (round((xx - x) / p), round((yy - y) / p))
        self.where = (xx, yy)
        start = self.cell
        end = (start[0] + step[0], start[1] + step[1])
        if step == vector and step != (0, 0):
            self.confidence = min(15, self.confidence + 1)
            self.moves += 1
            self.failures = 0
            self.blocked.discard(end)
        elif step == (0, 0) and vector != (0, 0):
            self.bumps += 1
            self.blocked.add((start[0] + vector[0], start[1] + vector[1]))
            self.failures += 1
            if self.failures >= (2 if self.confidence < 3 else 5):
                self.confidence = 0
                self.pattern = self.where = None
                self.probes = 0
                return False
        elif step != (0, 0):
            self.confidence -= 1
            if self.confidence <= 0:
                self.pattern = self.where = None
                return False
        self.cell = end
        self.tiles[end] += 1
        return True

    def _route(self) -> int | None:
        """Choose direction index (0..3) toward nearest unvisited or least-visited non-blocked neighbor."""
        cx, cy = self.cell
        best_idx: int | None = None
        best_key = (999999, 999999)
        # BFS up to depth 6 for the closest unvisited cell.
        q: deque[tuple[tuple[int, int], int, int]] = deque()
        seen = {(cx, cy)}
        for idx, (dx, dy) in enumerate(_COMPASS):
            nb = (cx + dx, cy + dy)
            if nb in self.blocked:
                continue
            if self.tiles.get(nb, 0) == 0:
                return idx
            seen.add(nb)
            q.append((nb, idx, 1))
        while q:
            (ux, uy), first_dir, dist = q.popleft()
            if dist >= 6:
                continue
            for dx, dy in _COMPASS:
                nb = (ux + dx, uy + dy)
                if nb in seen or nb in self.blocked:
                    continue
                if self.tiles.get(nb, 0) == 0:
                    return first_dir
                seen.add(nb)
                q.append((nb, first_dir, dist + 1))
        for idx, (dx, dy) in enumerate(_COMPASS):
            nb = (cx + dx, cy + dy)
            if nb in self.blocked:
                continue
            k = (self.tiles.get(nb, 0), idx)
            if k < best_key:
                best_key = k
                best_idx = idx
        return best_idx

    def step(self, pic: Image.Image, t: float, ran: tuple[int, int]) -> str | None:
        self.decisions += 1
        im = _approx_grid(pic)
        if self.previous is not None and (
            im.shape != self.previous.shape
            or t - self.past_time > 2.0
            or float(np.abs(im.astype(np.int16) - self.previous.astype(np.int16)).mean()) > 16.0
        ):
            self.pattern = self.where = self.previous = self.pitch = None
            self.probes = self.confidence = self.unseen = 0
        self.past_time = t
        try:
            if self.previous is None or (self.confidence < 2 and self.decisions % 4 == 0):
                proposed = grid_pitch(im)
                if proposed and proposed != self.pitch:
                    self.pitch = proposed
                    self.where = self.pattern = None
                    self.confidence = self.probes = 0
            if not self.pitch:
                return None
            if self.pattern is None:
                self._identify(im, ran)
            else:
                self._relocate(im, ran)
            if self.where and self.confidence >= 2 and not self.unseen:
                j = self._route()
                if j is not None:
                    return _ARROWS[j]
            self.probes += 1
            if self.probes > 12:
                return None
            return _ARROWS[(self.probes // 2) % 4]
        finally:
            self.previous = im
