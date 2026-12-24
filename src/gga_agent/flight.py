"""Short-horizon reactive pilot (`GGA_FLIGHT=1`) for fixed-direction shooters.

Reads only the public description/controls text to detect fixed-direction scroll shooters
(arrows/WASD movement + Space fire, no rotation/mouse aiming). Rotates horizontal shooters
into vertical coordinates, estimates lateral step speed from delivered `obs.program` receipts,
tracks incoming obstacles/targets, and evaluates 5 steering lanes while firing continuously.
"""
from __future__ import annotations

from collections import deque
import os
import re
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2 as _cv2
except Exception:
    _cv2 = None

_RESAMPLE_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR", 2)


def flight_enabled() -> bool:
    return os.environ.get("GGA_FLIGHT", "0").strip().lower() in ("1", "true", "yes", "on")


def flight_controls(info: dict[str, Any] | None) -> tuple[bool, str, tuple[str, str], str | None] | None:
    """Return (is_horizontal, fire_key, (neg_key, pos_key), optional_bomb_key) or None."""
    if not info:
        return None
    text = str(info.get("description", "")).lower()
    keys = str(info.get("controls", "")).lower()
    if not ("space" in keys and re.search(r"fire|shoot|laser|gun|overdrive", keys)):
        return None
    if not re.search(r"arrows?|wasd", keys) or not re.search(r"shoot|starfighter|spacecraft|bullet|laser", text):
        return None
    if re.search(r"rotat(?:e|ion)|thrust|steer|cursor|mouse to aim", keys):
        return None
    if re.search(r"(\bhorizontal\b|side[ -]?scroll)", text):
        side = True
    elif re.search(r"\bvertical\b|bullet[ -]?hell", text):
        side = False
    else:
        return None
    fire = "Space"
    bomb = re.search(r"(?:press|tap|use)\s+([a-z])\b[^.]{0,40}(?:bomb|clear the screen)", keys)
    arrows = ("ArrowUp", "ArrowDown") if side else ("ArrowLeft", "ArrowRight")
    move = arrows if "arrow" in keys else (("w", "s") if side else ("a", "d"))
    return side, fire, move, (bomb.group(1) if bomb else None)


def _resize_rgb(frame: Image.Image, w: int, h: int) -> np.ndarray:
    arr = np.asarray(frame.convert("RGB"))
    if _cv2 is not None:
        return _cv2.resize(arr, (w, h), interpolation=_cv2.INTER_AREA)
    return np.asarray(frame.convert("RGB").resize((w, h), _RESAMPLE_BILINEAR))


def _components(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (stats[x,y,w,h,area], centroids[cx,cy]) for foreground components."""
    if _cv2 is not None:
        _, _, rows, centres = _cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        return rows[1:], centres[1:]
    # Pure NumPy fallback (4-connected BFS on bool grid).
    H, W = mask.shape
    vis = np.zeros((H, W), dtype=bool)
    ys, xs = np.nonzero(mask)
    rows_list: list[list[int]] = []
    cent_list: list[list[float]] = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if vis[y0, x0]:
            continue
        stack = [(y0, x0)]
        vis[y0, x0] = True
        min_x = max_x = x0
        min_y = max_y = y0
        sx = sy = area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            sx += cx
            sy += cy
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not vis[ny, nx]:
                    vis[ny, nx] = True
                    stack.append((ny, nx))
        rows_list.append([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area])
        cent_list.append([sx / area, sy / area])
    if not rows_list:
        return np.zeros((0, 5), dtype=np.int32), np.zeros((0, 2), dtype=np.float64)
    return np.array(rows_list, dtype=np.int32), np.array(cent_list, dtype=np.float64)


class FlightMemory:
    """Per-game reactive pilot memory using delivered obs.program receipts."""

    def __init__(self, bindings: tuple[bool, str, tuple[str, str], str | None]) -> None:
        self.side, self.fire, self.move, self.bomb = bindings
        self.last: tuple[int, list[dict[str, Any]]] | None = None
        self.scale: deque[float] = deque(maxlen=13)
        self.old: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.boss: tuple[float, float] | None = None
        self.missing = 0
        self.seen = 0
        self.used = -100.0
        self.n = 0
        self.stats: dict[str, Any] = {}
        self.last_blob: tuple[int, int] | None = None

    def reset_tracking(self) -> None:
        self.last_blob = None
        self.old = None
        self.boss = None
        self.seen = 0
        self.last = None

    def _lateral(self, program: list[dict[str, Any]], start: int, end: int) -> float:
        span = max(end - start, 1)
        total = 0.0
        for item in program:
            a = max(start, int(item.get("start_frame", 0)))
            b = min(end, int(item.get("end_frame", 0)))
            if b <= a:
                continue
            keys = item.get("keys") or ()
            sign = int(self.move[1] in keys) - int(self.move[0] in keys)
            total += sign * (b - a)
        return total / span

    def _detect(self, im: np.ndarray) -> tuple[int, int] | None:
        h, w = im.shape[:2]
        light = im.min(2)
        binary = (light > 171).astype(np.uint8)
        if _cv2 is not None:
            binary = _cv2.morphologyEx(binary, _cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
        rows, centres = _components(binary > 0)
        if not len(rows):
            return None
        _, _, b, d, a = rows.T
        u, v = centres.T
        ok = (
            (b >= 0.013 * w)
            & (b <= 0.102 * w)
            & (d >= 0.013 * h)
            & (d <= 0.105 * h)
            & (a >= 0.00015 * w * h)
            & (u > (0.05 if self.side else 0.018) * w)
            & (u < 0.98 * w)
            & (v > (0.55 if self.side else 0.10) * h)
            & (v < 0.976 * h)
            & (b / np.maximum(d, 1) > 0.39)
            & (b / np.maximum(d, 1) < 3.2)
        )
        if not ok.any():
            return None
        expected = self.last_blob or (w * 0.5, h * 0.81)
        bias = 1.9 if self.last_blob else 0.45
        merit = np.log1p(a) - bias * (np.abs(v - expected[1]) / h * 5.0 + np.abs(u - expected[0]) / w * 2.0)
        i = int(np.where(ok, merit, -1e9).argmax())
        return int(round(float(u[i]))), int(round(float(v[i])))

    def decide(self, frame: Image.Image, obs: Any) -> str | None:
        im = _resize_rgb(frame, 480, 360)
        if self.side:
            im = np.ascontiguousarray(np.rot90(im))
        h, w = im.shape[:2]
        when = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        idx = int(getattr(obs, "frame", 0) or 0)
        pg = list(getattr(obs, "program", None) or [])
        info = getattr(obs, "info", None) or {}
        step = max(1, int(info.get("grid_frames", 4) or 4))

        current = self._detect(im)
        self.n += 1
        self.stats = {"t": round(when, 2), "ship": current}
        if current is None:
            self.missing += 1
            if self.missing >= 4:
                self.reset_tracking()
                return None
            return f"hold {self.fire}" if self.seen else None

        x, y = current
        if self.last_blob is not None and self.last is not None:
            fi, played = self.last
            dt = (idx - fi) / step
            before = self._lateral(played, fi, idx)
            du = x - self.last_blob[0]
            if 0.9 <= dt <= 3.0 and abs(before) > 0.22 and before * du > 0:
                rate = abs(du / (before * dt))
                if w * 0.028 < rate < w * 0.21:
                    self.scale.append(rate)
        self.last_blob = current
        self.missing = 0
        self.seen += 1
        self.last = (idx, pg)

        speed = float(np.median(self.scale)) if self.scale else 0.094 * w
        x0 = float(np.clip(x + speed * self._lateral(pg, idx, idx + step), 0.02 * w, 0.98 * w))

        gray = (0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]).astype(np.float32)
        bg = float(np.percentile(gray[::8, ::8], 32))
        occ = gray > max(29.0, bg + 22.0)
        boxes, xy = _components(occ)
        if not len(boxes):
            return f"hold {self.fire}"

        bx, by, bw, bh, area = boxes.T
        ox, oy = xy.T
        if not self.side:
            target = (bw > w * 0.11) & (bh > 0.11 * h) & (oy < h * 0.53) & (oy > h * 0.09) & (area > 0.003 * w * h)
        else:
            target = (
                (bw > w * 0.023)
                & (bh > 0.019 * h)
                & (oy < y - 0.12 * h)
                & (by > 2)
                & (bx > 0.09 * w)
                & (bx + bw < 0.91 * w)
                & (area > 0.00035 * w * h)
            )
        aim = w * 0.5
        tracking = False
        if target.any():
            if self.side:
                pref = (0.8 + oy / h) ** 3 / (1.0 + np.abs(ox - x) / w * 6.0)
                pref = pref * (1.0 + 3.0 * ((np.abs(bw - bh) < 3) & (area > 0.76 * bw * bh)))
            else:
                pref = area / (1.0 + np.abs(ox - x) / w)
            i = int(np.argmax(np.where(target, pref, -1.0)))
            aim = float(ox[i])
            tracking = True
            if self.boss is not None and 0.0 < when - self.boss[0] < 0.46:
                vx_b = (aim - self.boss[1]) / (when - self.boss[0])
                if abs(vx_b) < 0.55 * w:
                    aim += vx_b * (0.17 if self.side else 0.63)
            self.boss = (when, float(ox[i]))

        near = (
            (bw > 0.008 * w)
            & (bh > 0.007 * h)
            & (bw < w * 0.16)
            & (bh < h * 0.19)
            & (area > 12)
            & (bw * 2.7 > bh)
            & (oy > 0.095 * h)
            & (oy <= y + 0.082 * h)
            & ((np.abs(ox - x) > 0.038 * w) | (np.abs(oy - y) > 0.057 * h))
        )
        px = ox[near].astype(np.float64)
        py = oy[near].astype(np.float64)
        radius = np.clip(np.sqrt(area[near]) * 0.55, 3.0, 0.06 * w)
        vx = np.zeros(len(px), dtype=np.float64)
        vy = np.full(len(py), (0.29 if self.side else 0.26) * h, dtype=np.float64)
        if self.old is not None and 0.0 < when - self.old[0] < 0.44 and len(self.old[1]) and 0 < len(px) < 330:
            t_old, prev_x, prev_y, prev_r = self.old
            dt_s = when - t_old
            dx = px[:, None] - prev_x
            dy = py[:, None] - prev_y
            diff = dx * dx + (dy - 0.21 * h * dt_s) ** 2 + 15.0 * (radius[:, None] - prev_r) ** 2
            j = diff.argmin(1)
            k = np.arange(len(j))
            good = diff[k, j] < (dt_s * h * 0.35) ** 2
            vx[good] = dx[k, j][good] / dt_s
            vy[good] = dy[k, j][good] / dt_s
        self.old = (when, px, py, radius)

        signs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        paths = np.clip(x0 + speed * signs, 0.018 * w, 0.982 * w)
        costs = 0.12 * np.abs(signs) + np.abs(paths - w * 0.5) / w * 0.92
        costs += np.clip(1.0 - np.minimum(paths, w - paths) / (0.096 * w), 0.0, 1.0) * 2.0
        if tracking:
            costs += np.minimum(3.2, np.maximum(0.0, np.abs(paths - aim) / w - 0.034) * (8.0 if self.side else 18.0))
        near_hit = np.zeros(len(paths), dtype=np.float64)
        for t_h in (0.23, 0.32, 0.43, 0.55):
            xx = x0 + (paths - x0) * np.clip((t_h - 0.2) / 0.2, 0.0, 1.0)
            a = (xx[:, None] - (px + vx * t_h)) / (radius + 0.016 * w)
            b = (y - (py + vy * t_h)) / (radius + 0.022 * h)
            near_hit += np.exp(-0.58 * (a * a + b * b)).sum(1)
        costs += near_hit * (1.9 if self.side else 1.15)

        if self.side and _cv2 is not None:
            big = _cv2.morphologyEx((gray > bg + 9.0).astype(np.uint8), _cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            mask = _cv2.morphologyEx(big, _cv2.MORPH_OPEN, np.ones((11, 23), np.uint8))
            over = mask[max(0, y - round(h * 0.29)):min(h, y + 10)]
            if over.size:
                profile = np.mean(over, axis=0)
                for i, u in enumerate(paths):
                    lo = max(0, int(u - w * 0.05))
                    hi = min(w, int(u + w * 0.05))
                    costs[i] += 14.0 * float(profile[lo:hi].mean()) + 3.0 * max(0.0, abs(u / w - 0.5) - 0.16)

        chosen = int(np.argmin(costs))
        shift = float(signs[chosen])
        command = f"hold {self.fire}"
        if shift:
            lead = self.move[int(shift > 0)]
            command = f"hold {lead}+{self.fire}"
            if abs(shift) < 0.8:
                command += f" 100; hold {self.fire}"
        if self.bomb and near_hit[chosen] > 0.9 and when - self.used > 3.0:
            command = f"tap {self.bomb}; {command}"
            self.used = when
        self.stats.update(
            step=round(speed, 1),
            aim=round(aim),
            tracked=tracking,
            obstacles=len(px),
            risk=round(float(near_hit[chosen]), 2),
            shift=shift,
        )
        return command
