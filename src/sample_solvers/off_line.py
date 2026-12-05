"""Off Line: stay on the line, dodge orange squares, collect blue ones.

Rules from the game's source: a 512x512 canvas, a 32 px player moving 4 px a
game tick per held arrow, a 5 px line, squares falling speed px a tick
(truncated to whole px) with speed = 4 * 1.0001**ticks since the attempt
began. When and where is perceived, not assumed: the canvas and the line from
the pixels, the attempt's start from where the Space press landed
(last_action), game ticks per frame from the player's measured step, and the
delay until a reply lands from last_action. The speed rule predicts the
squares' fall and is checked every turn against their fall measured between
obs.frames: after consistent disagreement it is re-anchored (its tick count
inverted from the measured speed), or replaced by the measurement if nothing
fits. Each decision detects the squares and the player, then plans the next
frames by dynamic programming over a lattice of player positions one step
apart, scoring health lost (squares: 1 a tick, off the line: 0.2 a tick),
score lost off the line and health gained from blue squares.
"""
from __future__ import annotations

import io
from collections import deque

import numpy as np
from PIL import Image

from gga.protocol import Action

W = 512                   # canvas px
PLAYER = 32
PLAYER_TICK = 4           # player px per tick per held arrow
LINE_HW = 2.5             # the line's half-width
SPEED0, GROWTH = 4.0, 1.0001   # squares' speed at an attempt's start and its growth a tick
MISMATCHES = 3            # consecutive disagreements before the speed rule is re-anchored
NAVAJO = (255, 222, 173)  # the canvas background
HORIZON = 24              # planned frames after that
REACH = 16                # lattice half-width in steps
# the controller keeps one axis: the last arrow pressed zeroes the other, so no diagonals
ACTIONS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
KEYS = {(-1, 0): ["ArrowLeft"], (1, 0): ["ArrowRight"], (0, -1): ["ArrowUp"], (0, 1): ["ArrowDown"], (0, 0): []}


def components(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x0, y0, x1, y1), exclusive ends, of 4-connected blobs."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    boxes = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        q = deque([(y, x)])
        x0 = x1 = x
        y0 = y1 = y
        while q:
            cy, cx = q.popleft()
            x0, x1, y0, y1 = min(x0, cx), max(x1, cx), min(y0, cy), max(y1, cy)
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        boxes.append((x0, y0, x1 + 1, y1 + 1))
    return boxes


def decode(jpeg: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=np.int16)


def orange_boxes(c: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Orange squares in a W x W canvas crop, canvas px."""
    s = c[::2, ::2]
    r2, g2, b2 = s[..., 0], s[..., 1], s[..., 2]
    orange = (r2 > 200) & (g2 > 125) & (g2 < 205) & (b2 < 100)
    return [(2 * x0, 2 * y0, 2 * x1, 2 * y1) for x0, y0, x1, y1 in components(orange)
            if (x1 - x0) >= 6]                    # particles are at most 8 px


class Solver:
    def __init__(self):
        self.start_frame = None      # episode frame the current attempt began
        self.space_frame = -999      # when Space was last sent
        self.plan = {}               # episode frame -> (dx, dy) the running program holds
        self.player = None           # last seen (x, y), canvas coords
        self.ticks = 3.0             # game ticks per frame; measured from the player's step
        self.steps_seen = []         # measured player px per frame per held arrow
        self.gap = 4                 # frames until a reply lands; measured from last_action
        self.sent_frame = None       # observation frame of the last sequence sent
        self.prev = None             # (frame, x, y) of the player at the last observation
        self.space_land = None       # frame the last Space press landed
        self.tick0 = 0.0             # the speed rule's ticks at start_frame (re-anchoring moves it)
        self.mismatch = 0            # consecutive turns the rule disagreed with the measurement
        self.anchors = 0             # re-anchorings this attempt
        self.measured = None         # the squares' measured fall per frame, smoothed
        self.rule_ok = True          # False: the rule does not fit this build; use the measurement
        self.canvas = None           # (x0, y0, size) of the canvas in the image
        self.line_cx = 256.0

    @property
    def step_px(self):
        return PLAYER_TICK * self.ticks

    def find_canvas(self, img):
        nav = ((np.abs(img[..., 0] - NAVAJO[0]) < 14) & (np.abs(img[..., 1] - NAVAJO[1]) < 14)
               & (np.abs(img[..., 2] - NAVAJO[2]) < 18))
        cols, rows = np.nonzero(nav.any(axis=0))[0], np.nonzero(nav.any(axis=1))[0]
        if len(cols) < 64 or len(rows) < 64:
            return self.canvas
        return int(cols[0]), int(rows[0]), int(max(cols[-1] + 1 - cols[0], rows[-1] + 1 - rows[0]))

    def crop(self, img):
        """The canvas, resampled to W x W canvas px (nearest pixel) if it is drawn scaled."""
        x0, y0, size = self.canvas
        c = img[y0:y0 + W, x0:x0 + W]
        if abs(size - W) <= 2 and c.shape[:2] == (W, W):
            return c
        idx = (np.arange(W) * size / W).astype(int)
        return img[np.clip(y0 + idx, 0, img.shape[0] - 1)][:, np.clip(x0 + idx, 0, img.shape[1] - 1)]

    # -- perception ---------------------------------------------------------------
    def perceive(self, img):
        c = self.crop(img)
        green = (c[..., 1] > 170) & (c[..., 0] > 110) & (c[..., 0] < 200) & (c[..., 2] < 110)
        slate = (c[..., 2] > 170) & (c[..., 0] < 140) & (c[..., 1] < 120)
        line_cols = (green | slate).mean(axis=0)     # the line runs the canvas's full height
        hits = np.nonzero(line_cols > 0.5)[0]
        playing = len(hits) > 0
        if playing:
            self.line_cx = float(hits.mean() + 0.5)
        s = c[::2, ::2]
        r2, g2, b2 = s[..., 0], s[..., 1], s[..., 2]
        blue = (b2 > 190) & (r2 < 110) & (g2 > 100) & (g2 < 190)
        slatep = (b2 > 170) & (r2 > 70) & (r2 < 140) & (g2 > 60) & (g2 < 120)
        black = (r2 < 70) & (g2 < 70) & (b2 < 70)
        obstacles = orange_boxes(c)
        body = blue | slatep | black
        lc = int(self.line_cx) // 2
        body[:, lc - 2:lc + 2] = False                   # the line, which can be slateblue
        body[:32, :100] = False                          # the score text
        boxes = components(body)
        player = None
        big = [bx for bx in boxes if (bx[3] - bx[1]) >= 11]
        # merge the player's halves split by the line columns
        if big:
            merged = []
            for bx in sorted(big):
                if merged and bx[0] - merged[-1][2] <= 6 and bx[1] < merged[-1][3] and bx[3] > merged[-1][1]:
                    m = merged[-1]
                    merged[-1] = (min(m[0], bx[0]), min(m[1], bx[1]), max(m[2], bx[2]), max(m[3], bx[3]))
                else:
                    merged.append(bx)
            cands = [m for m in merged if 12 <= m[2] - m[0] <= 22 and 12 <= m[3] - m[1] <= 22]
            if cands:
                if self.player is not None:
                    px, py = self.player
                    m = min(cands, key=lambda m: abs(m[0] + m[2] - 16 - px) + abs(m[1] + m[3] - 16 - py))
                else:
                    m = max(cands, key=lambda m: m[3])
                cx, cy = (m[0] + m[2]), (m[1] + m[3])          # centre in canvas px (2x)
                player = (cx - 16.0, cy - 16.0)
                inner_rows = (blue | slatep)[m[1]:m[3], m[0]:m[2]].any(axis=1).sum() * 2
                self.health = float(min(32, inner_rows))
        potions = []
        for x0, y0, x1, y1 in components(blue):
            w_, h_ = x1 - x0, y1 - y0
            if 6 <= w_ <= 10 and h_ <= 10 and not (y0 < 30 and x0 < 100):
                bx = (2 * x0, 2 * y0, 2 * x1, 2 * y1)
                if player is None or not (bx[0] >= player[0] - 4 and bx[2] <= player[0] + 36
                                          and bx[1] >= player[1] - 4 and bx[3] <= player[1] + 36):
                    potions.append(bx)
        return playing, player, obstacles, potions

    # -- measuring ----------------------------------------------------------------
    def measure_fall(self, obs, obstacles):
        """The squares' fall per frame: the same squares (same columns) in the oldest of obs.frames."""
        fps = obs.info.get("fps", 20)
        if len(obs.frames) < 2 or not obstacles:
            return None
        (t0, jpeg), t1 = obs.frames[0], obs.frames[-1][0]
        dt = (t1 - t0) * fps
        if dt < 0.5:
            return None
        before = orange_boxes(self.crop(decode(jpeg)))
        shifts = []
        for a in obstacles:
            best = None
            for b in before:
                if abs(a[0] - b[0]) > 2 or abs(a[2] - b[2]) > 2:
                    continue
                if a[3] < W - 2 and b[3] < W - 2:
                    d = a[3] - b[3]                     # bottoms are whole unless leaving
                elif a[1] > 0 and b[1] > 0:
                    d = a[1] - b[1]                     # tops are whole unless entering
                else:
                    continue
                if d >= -1 and (best is None or d < best):
                    best = d
            if best is not None:
                shifts.append(best)
        if not shifts:
            return None
        return max(0.0, float(np.median(shifts))) / dt

    def learn(self, obs, f, player):
        """The landing delay of our last reply, and ticks per frame from the player's step."""
        la = obs.last_action or {}
        if self.sent_frame is not None and la.get("tool") == "sequence" and la.get("ok") and la.get("frame") is not None:
            self.gap = max(1, int(la["frame"]) - self.sent_frame)
        if player is not None and self.prev is not None:
            pf, ppx, ppy = self.prev
            held = [self.plan.get(k, (0, 0)) for k in range(pf, f)]
            nx, ny = sum(m[0] for m in held), sum(m[1] for m in held)
            hi = W - PLAYER
            # only one-way moves of at least 2 frames along one axis, away from the walls
            xs, ys = [m[0] for m in held if m[0]], [m[1] for m in held if m[1]]
            if abs(nx) >= 2 and not ys and abs(nx) == len(xs) and 2 < player[0] < hi - 2 and 2 < ppx < hi - 2:
                self.steps_seen.append((player[0] - ppx) / nx)
            if abs(ny) >= 2 and not xs and abs(ny) == len(ys) and 2 < player[1] < hi - 2 and 2 < ppy < hi - 2:
                self.steps_seen.append((player[1] - ppy) / ny)
            self.steps_seen = [s_ for s_ in self.steps_seen if 1.0 <= s_ <= 80.0][-21:]
            if len(self.steps_seen) >= 5:
                t = float(np.median(self.steps_seen)) / PLAYER_TICK
                self.ticks = float(round(t)) if abs(t - round(t)) < 0.25 and round(t) >= 1 else t
        self.prev = (f, player[0], player[1]) if player is not None else None

    def speed_at(self, frame):
        """The rule's squares' speed (px a tick, before truncation) at an episode frame."""
        return SPEED0 * GROWTH ** (self.tick0 + max(0, frame - (self.start_frame or frame)) * self.ticks)

    def check_rule(self, f, fall):
        """Compare the measured fall with the rule's truncated speed; re-anchor the rule's
        tick count after consistent disagreement, or give it up if nothing fits."""
        per_tick = fall / self.ticks
        self.mismatch = self.mismatch + 1 if abs(per_tick - int(self.speed_at(f))) > 0.5 else 0
        if self.mismatch < MISMATCHES:
            return
        self.mismatch, self.anchors = 0, self.anchors + 1
        k = round(per_tick)
        if per_tick < SPEED0 - 0.5 or self.anchors > 4:
            self.rule_ok = False
            return
        # a whole-px speed is truncated: it has just reached k; otherwise invert it as it is
        target = k if abs(per_tick - k) < 0.3 else per_tick
        ticks = np.log(max(target, SPEED0) / SPEED0) / np.log(GROWTH)
        self.tick0 = ticks - max(0, f - self.start_frame) * self.ticks

    # -- acting -------------------------------------------------------------------
    def step(self, obs, tools):
        f = obs.frame if obs.frame is not None else round(obs.elapsed_s * obs.info.get("fps", 20))
        img = decode(obs.image)
        self.canvas = self.find_canvas(img)
        if self.canvas is None:
            return Action("skip", {})
        playing, player, obstacles, potions = self.perceive(img)
        la = obs.last_action or {}
        if la.get("tool") == "press_key" and la.get("ok") and la.get("frame") is not None:
            self.space_land = int(la["frame"])
        if not playing:
            self.start_frame = None
            self.plan = {}
            self.player = self.prev = self.sent_frame = None
            if f - self.space_frame >= 2 * obs.info.get("grid_frames", 4):
                self.space_frame = f
                return Action("press_key", {"key": "Space"})
            return Action("skip", {})
        if self.start_frame is None:            # a new attempt: it began where Space landed
            known = self.space_land is not None and self.space_land <= f
            self.start_frame = self.space_land if known else f
            self.tick0, self.mismatch, self.anchors, self.rule_ok = 0.0, 0, 0, True
        self.learn(obs, f, player)
        fall = self.measure_fall(obs, obstacles)
        if fall is not None:
            self.measured = fall if self.measured is None else 0.5 * self.measured + 0.5 * fall
            self.check_rule(f, fall)
        if player is None:
            player = self.player if self.player is not None else (W / 2 - PLAYER / 2, W - 2 * PLAYER)
        # the running program moves the player until our reply lands
        hi = W - PLAYER
        px, py = player
        for k in range(f, f + self.gap):
            dx, dy = self.plan.get(k, (0, 0))
            px = min(hi, max(0.0, px + dx * self.step_px))
            py = min(hi, max(0.0, py + dy * self.step_px))
        self.player = player
        health = getattr(self, "health", 32.0)
        moves = self.solve(f + self.gap, px, py, obstacles, potions, health)
        self.plan.update({f + self.gap + i: m for i, m in enumerate(moves)})
        self.sent_frame = f
        for k in [k for k in self.plan if k < f - 64]:
            del self.plan[k]
        steps, i = [], 0
        while i < len(moves):
            j = i
            while j < len(moves) and moves[j] == moves[i]:
                j += 1
            steps.append({"keys": KEYS[moves[i]], "duration_frames": j - i})
            i = j
        steps.append({"keys": [], "duration_frames": 0})
        return Action("sequence", {"steps": steps})

    def solve(self, f0, px, py, obstacles, potions, health):
        n = 2 * REACH + 1
        STEP, TICKS, GAP, hi = self.step_px, self.ticks, self.gap, W - PLAYER
        offs = (np.arange(n) - REACH) * STEP
        X = np.clip(px + offs[None, :], 0, hi) * np.ones((n, 1))      # [iy, ix]
        Y = np.clip(py + offs[:, None], 0, hi) * np.ones((1, n))
        valid = ((px + offs[None, :] > -STEP) & (px + offs[None, :] < hi + STEP)
                 & (py + offs[:, None] > -STEP) & (py + offs[:, None] < hi + STEP))
        wh = 32.0 / max(health, 3.0)       # health matters more as it runs low
        # frames seen so far: the image is frame f0 - GAP
        costs = []
        fall = 0.0
        rate = (self.speed_at if self.rule_ok or self.measured is None
                else lambda frame: self.measured / TICKS)   # px a tick
        speed0 = rate(f0 - GAP)
        for k in range(GAP):
            fall += speed0 * TICKS
        for t in range(HORIZON):
            sp = rate(f0 + t)
            fall += sp * TICKS
            cost = np.zeros((n, n))
            pcx, pcy = X + 16, Y + 16
            off = np.abs(pcx - self.line_cx) >= PLAYER / 2 + LINE_HW
            cost += off * (0.2 * TICKS * wh + 1.0)
            for x0, y0, x1, y1 in obstacles:
                hw, hh = (x1 - x0) / 2, max(y1 - y0, 16) / 2
                ocx = (x0 + x1) / 2
                ocy = (y1 - hh) + fall                     # bottom edge is reliable when entering
                hit = (np.abs(pcx - ocx) < 16 + hw + 2) & (np.abs(pcy - ocy) < 16 + hh + 2)
                cost += hit * (1.0 * TICKS * wh * 1.5)
            for x0, y0, x1, y1 in potions:
                ocx, ocy = (x0 + x1) / 2, (y1 - 8) + fall
                got = (np.abs(pcx - ocx) < 24) & (np.abs(pcy - ocy) < 24)
                cost -= got * min(8.0, 32.0 - health) * wh * 0.5 / 3   # spread over ~3 frames of contact
            cost += np.maximum(0, hi * 0.75 - Y) * 0.01              # stay low: see what comes
            cost[~valid] = 1e6
            costs.append(cost)
        # backward DP over the lattice; a move shifts the lattice index by (dy, dx)
        V = np.zeros((n, n))
        best = []
        for t in range(HORIZON - 1, -1, -1):
            cands = []
            for dx, dy in ACTIONS:
                sh = np.full((n, n), 1e7)
                ys = slice(max(0, -dy), n - max(0, dy))
                yd = slice(max(0, dy), n - max(0, -dy))
                xs = slice(max(0, -dx), n - max(0, dx))
                xd = slice(max(0, dx), n - max(0, -dx))
                sh[ys, xs] = (costs[t] + V)[yd, xd]
                cands.append(sh + 0.01 * (dx != 0 or dy != 0))
            cands = np.stack(cands)
            best.append(cands.argmin(axis=0))
            V = cands.min(axis=0)
        best.reverse()
        iy = ix = REACH
        moves = []
        for t in range(HORIZON):
            a = ACTIONS[best[t][iy, ix]]
            moves.append(a)
            ix = min(n - 1, max(0, ix + a[0]))
            iy = min(n - 1, max(0, iy + a[1]))
        return moves
