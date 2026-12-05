"""Cavebots: seal the Core into a dug pocket behind a barricade so mutants can never reach it.

The game (quasilyte/cavebots-game, Ebitengine) scores how long the Core survives. Mutants path with
A* over the 32 px cave grid; buildings block their cell. So the Core digs a short pocket off a flat
("hard") cell next to the starting tunnel, walks to its far end, and a barricade built on the flat
cell cuts the pocket off. Attackers then stop at the reachable cell closest to the Core, which the
pocket keeps two cells away with rock in between (no melee reach, no line of fire).

Screen geometry (1600x900 viewport, 960x540 world camera, so 5/3 px per world px): the camera
centres on the spawn cell, so world x 768 is screen x 0 and the tunnel row is found from pixels.
The 4 iron that pays for the barricade lies next to the Core; the harvester bot that carries it is
always the first cell the game revealed below the tunnel, found by replaying the reveal order.
"""
from __future__ import annotations

import io
import os

import numpy as np
from PIL import Image

from gga.protocol import Action

SCALE = 5 / 3
CELL = 32 * SCALE                  # 53.33 screen px per cell
CAM_X = 768                        # world x at screen x 0 (spawn x 1248 - 480)
NEUTRAL = (1200, 150)              # a grass point: no tooltip, far from the edge-pan border
TUNNEL = list(range(39, 31, -1))   # the initial tunnel's cells, in the game's order

# mean cell colours (RGB) of each terrain kind as rendered
KINDS = {
    "hidden": (47, 52, 74), "base": (96, 104, 149), "weak": (83, 89, 123),
    "iron": (151, 146, 167), "unit": (87, 126, 94), "flat": (67, 55, 122),
    "rocky": (120, 83, 90), "mud": (40, 40, 71), "hard": (63, 57, 98), "hard": (63, 57, 98), "outer": (130, 125, 119), "grass": (2, 80, 2),
}
MOUNTAIN = {"hidden", "base", "weak", "iron", "unit", "flat", "rocky"}
SAFE_UNTIL = 48.0                  # battle seconds the Core may leave R: the first attack is ordered at 50 s or later,
                                   # and one sent while the Core is in the branch lodges mutants in the tunnel by the plug
LOG = os.environ.get("CAVEBOTS_LOG")
DUMP = os.environ.get("CAVEBOTS_DUMP")
DUMP = os.environ.get("CAVEBOTS_DUMP")


def cell_xy(cx, cy, ytop, r):
    """Screen centre of grid cell (cx, cy) given the tunnel row r's top screen y."""
    return int((cx * 32 + 16 - CAM_X) * SCALE), int(ytop + (cy - r + 0.5) * CELL)


class Solver:
    def __init__(self):
        self.t0 = None
        self.battle_since = None
        self.plan = None
        self.step_i = 0
        self.wait_until = 0.0
        self.last_try = -99.0
        self.seal_cell = None
        self.last_seal = -99.0
        self.confirm = 0
        self.stood = False
        self.presses = 0
        self.branch, self.dug_branch, self.burst_since, self.down, self.fled = None, 0, None, 0, False
        self.battles = 0
        self.scene = None

    # ---------- perception ----------
    def log(self, t, msg):
        if LOG:
            with open(LOG, "a") as f:
                f.write(f"{t:7.2f} {msg}\n")

    @staticmethod
    def detect_scene(im):
        grass = im[60:780:60, 1000:1580:60].reshape(-1, 3)
        if (np.mean((grass[:, 1] > 60) & (grass[:, 0] < 40)) > 0.5):
            return "battle"
        def cyan(y0, y1):
            band = im[y0:y1, 600:1000].reshape(-1, 3)
            return np.mean((band[:, 2] > 150) & (band[:, 0] < 150))
        if cyan(250, 300) > 0.01:
            return "results"
        if cyan(110, 170) > 0.01:
            return "menu"
        if cyan(70, 125) > 0.01:
            return "settings"
        return "other"

    def cell_mean(self, im, cx, cy):
        x, y = cell_xy(cx, cy, self.ytop, self.r)
        return im[y - 15:y + 15, x - 15:x + 15].reshape(-1, 3).mean(0)

    def classify(self, im, cx, cy):
        c = self.cell_mean(im, cx, cy)
        return min(KINDS, key=lambda k: float(np.sum((c - np.array(KINDS[k])) ** 2)))

    def find_tunnel(self, im):
        """Top screen y of the tunnel row: the gap in the beige outer column (cell x 39)."""
        x = int((39 * 32 + 16 - CAM_X) * SCALE)
        col = im[:800, x - 10:x + 10].mean(1)
        beige = (np.abs(col - np.array(KINDS["outer"])).sum(1) < 60)
        gap = np.where(~beige)[0]
        if len(gap) < 30:
            return None
        # the gap is one cell tall; its centre is the row centre
        runs = np.split(gap, np.where(np.diff(gap) > 1)[0] + 1)
        run = max(runs, key=len)
        centre = (run[0] + run[-1]) / 2
        return centre - CELL / 2

    # ---------- planning ----------
    def infer_harvester(self, kinds, r):
        """Replay the game's reveal order (randIterate over the tunnel) to find the seq-0 cell.
        Fixed loot: seq 0 harvester, 3 flat, 6 iron, 8 patrol, 11 generator bot."""
        need = {0: "unit", 3: "flat", 6: "iron", 8: "unit", 11: "unit"}
        found = set()
        for start in range(8):
            for inc in (True, False):
                seen, order, i = set(), [], start
                for _ in range(8):
                    x = TUNNEL[i]
                    for c in ((x + 1, r), (x, r + 1), (x - 1, r), (x, r - 1)):
                        if c in kinds and c not in seen:
                            seen.add(c)
                            order.append(c)
                    i = (i + 1) % 8 if inc else (i - 1) % 8
                if all(s < len(order) and kinds[order[s]] == k for s, k in need.items()):
                    found.add((order[0], order[6]))
        return found

    def make_plan(self, im):
        r = self.r
        kinds = {}
        for x in range(32, 39):
            for dy in (-1, 1):
                kinds[(x, r + dy)] = self.classify(im, x, r + dy)
        kinds[(31, r)] = self.classify(im, 31, r)
        found = self.infer_harvester(kinds, r)
        if len(found) == 1:
            (h, _), = found
            harv = {h}
            options = [{h}, set()]
        else:
            harv = {c for c, k in kinds.items() if k == "unit" and c[1] != r}
            options = [harv, set()]
        flats = [c for c, k in kinds.items() if k == "flat"]
        best = None
        # the harvester carries the barricade's iron; a plan without it only if none fits with it
        for hs in options:
            for f in flats:
                plan = self.plan_pocket(f, hs, kinds)
                if plan and (best is None or plan[0] < best[0]):
                    best = plan
            if best:
                break
        self.log(0, f"r={r} kinds={kinds} harv={harv} flats={flats} best={best}")
        if best is None:
            return None
        cost, steps, f = best
        return steps

    def plan_pocket(self, f, harv, kinds):
        """BFS a pocket from flat cell f through rock to a resting cell P for the Core.

        Attack orders aim at the Core's position, 40% of the time offset by up to 64 px (2 cells).
        The A* then stops at the reachable cell nearest that target, so for every target within
        2 cells of P the nearest reachable cells must sit 2+ cells from both P and the plug f."""
        r = self.r
        if any(max(abs(h[0] - f[0]), abs(h[1] - f[1])) <= 1 for h in harv):
            return None
        open_ = {(x, r) for x in range(32, 40)} | set(harv)

        def reachable(c):
            return c in open_ or c[0] >= 40

        def ok_cell(c):
            x, y = c
            if not (1 <= x <= 38 and r - 8 <= y <= r + 8) or c == f or reachable(c):
                return False
            return not any(reachable((x + dx, y + dy)) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))

        def cheb(a, b):
            return max(abs(a[0] - b[0]), abs(a[1] - b[1]))

        cands = [(x, y) for x in range(28, 44) for y in range(r - 11, r + 12) if reachable((x, y))]

        def nearest(p):
            d = min(abs(x - p[0]) + abs(y - p[1]) for x, y in cands)
            return [c for c in cands if abs(c[0] - p[0]) + abs(c[1] - p[1]) == d]

        # cells mutants reach from the forest without passing next to the plug
        clear = {c for c in cands if c[0] >= 40}
        todo = list(clear)
        while todo:
            x, y = todo.pop()
            for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if n in open_ and n not in clear and cheb(n, f) >= 2:
                    clear.add(n)
                    todo.append(n)

        def safe(p):
            if any(cheb(n, p) < 2 for n in nearest(p)):
                return False
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    if any(n not in clear for n in nearest((p[0] + dx, p[1] + dy))):
                        return False
            return True

        start = [c for c in ((f[0] + 1, f[1]), (f[0] - 1, f[1]), (f[0], f[1] + 1), (f[0], f[1] - 1))
                 if ok_cell(c)]
        prev = {c: None for c in start}
        frontier = list(start)
        best = None
        while frontier and best is None:
            nxt = []
            for c in frontier:
                if safe(c):
                    path = []
                    p = c
                    while p is not None:
                        path.append(p)
                        p = prev[p]
                    path.reverse()
                    if len(path) >= 2 and (best is None or len(path) < len(best)):
                        best = path
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    n = (c[0] + dx, c[1] + dy)
                    if n not in prev and ok_cell(n):
                        prev[n] = c
                        nxt.append(n)
            frontier = nxt
        if best is None:
            return None
        path = best
        steps = [("dig", h) for h in sorted(harv, key=lambda h: (kinds.get(h) != "unit", abs(h[0] - 36)))]
        steps += [("dig", f), ("dig", path[0]), ("dig", path[1]), ("seal", f)]
        steps += [("dig", c) for c in path[2:]] + [("move", path[-1])]
        return len(harv) + 1 + len(path), steps, f

    # ---------- acting ----------
    def click(self, x, y, button="left"):
        nx, ny = NEUTRAL
        return Action("sequence", {"steps": [
            {"x": x, "y": y, "duration_frames": 1},
            {"x": x, "y": y, "buttons": [button], "duration_frames": 2},
            {"x": x, "y": y, "duration_frames": 1},
            {"x": nx, "y": ny, "duration_frames": 0},
        ]})

    def press_at(self, x, y, key):
        nx, ny = NEUTRAL
        return Action("sequence", {"steps": [
            {"x": x, "y": y, "duration_frames": 2},
            {"x": x, "y": y, "keys": [key], "duration_frames": 2},
            {"x": x, "y": y, "duration_frames": 1},
            {"x": nx, "y": ny, "duration_frames": 0},
        ]})

    def walled(self, im, c):
        """A barricade's bright outline covers ~40% of its cell; a bare flat cell has none."""
        x, y = cell_xy(c[0], c[1], self.ytop, self.r)
        a = im[y - 18:y + 18, x - 18:x + 18].reshape(-1, 3).astype(int)
        return float(np.mean(a.sum(1) > 350)) > 0.25

    def branch_cells(self):
        """A 1-wide serpentine off the Core's resting cell R = (38, row): along R's row, then rows 2 and
        4 cells toward the tunnel, between columns 26 and 36, cut at the first cell that would touch
        open ground other than its predecessor or come within 2 cells of anything mutants reach."""
        kind, rest = self.plan[-1]
        if kind != "move" or rest[0] != 38:
            return []
        r, y0 = self.r, rest[1]
        s = 1 if y0 > r else -1                 # the pocket's side of the tunnel
        rows = [y0, y0 - 2 * s, y0 - 4 * s]
        cells = [(37, y0)]
        for i, y in enumerate(rows):
            xs = range(36, 25, -1) if i % 2 == 0 else range(26, 37)
            cells += [(x, y) for x in xs]
            if i + 1 < len(rows):
                cells.append((cells[-1][0], y - s))
        digs = {c for k, c in self.plan if k == "dig"}
        open_ = {(x, r) for x in range(32, 40)} | digs
        reach = {(x, r) for x in range(32, 40)} | {c for c in digs if abs(c[1] - r) <= 1 and c != self.seal_cell}
        out, prev = [], rest
        for c in cells:
            nbrs = [(c[0] + dx, c[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            x, y = cell_xy(c[0], c[1], self.ytop, r)
            if (c in open_ or not (40 <= y <= 770 and x >= 40)
                    or any(n in open_ and n != prev for n in nbrs)
                    or min(max(abs(c[0] - q[0]), abs(c[1] - q[1])) for q in reach) < 2
                    or max(abs(c[0] - self.seal_cell[0]), abs(c[1] - self.seal_cell[1])) < 2):
                break
            out.append(c)
            open_.add(c)
            prev = c
        return out

    def extend(self, im, t):
        """After sealing, until SAFE_UNTIL: dig a retreat branch while energy lasts, then return to R
        (attacks aim where the Core is, and R's nearest reachable cell is the grass). When the plug
        falls, run to the branch's far end: mutants must then walk the whole branch."""
        if self.branch is None:
            self.branch = self.branch_cells()
            self.dug_branch = 0
            self.log(t, f"branch {len(self.branch)} cells: {self.branch[:3]}...")
        if not self.branch:
            return Action("skip", {})
        rest = self.plan[-1][1]
        walled = self.walled(im, self.seal_cell)
        self.down = 0 if walled else self.down + 1
        if self.stood and self.down >= 10 and self.dug_branch and not self.fled:
            self.fled = True
            end = self.branch[self.dug_branch - 1]
            self.log(t, f"plug down: fleeing to {end}")
            self.burst_since, self.last_try, self.confirm = t, t, 0
            x, y = cell_xy(end[0], end[1], self.ytop, self.r)
            return self.click(x, y, "right")
        # after fleeing, keep digging the branch ahead of the mutants with the energy saved all game
        early = t - self.battle_since < SAFE_UNTIL or self.fled
        if self.burst_since is None:
            if early and self.dug_branch < len(self.branch):
                self.burst_since, self.last_try, self.confirm = t, -99.0, 0
            return Action("skip", {})
        if self.dug_branch >= len(self.branch):
            return Action("skip", {})
        c = self.branch[self.dug_branch]
        k = self.classify(im, *c)
        self.confirm = self.confirm + 1 if k not in MOUNTAIN and t - self.last_seal > 2.0 else 0
        if self.confirm >= 3:
            self.confirm = 0
            self.dug_branch += 1
            self.log(t, f"branch dug {c} -> {k} ({self.dug_branch}/{len(self.branch)})")
            self.last_try = -99.0
            if self.dug_branch < len(self.branch):
                return Action("skip", {})
        elif early and (self.last_try < 0 or t - self.last_try < 4.0 or self.fled):
            if self.last_try < 0 or (self.fled and t - self.last_try > 3.0):
                self.last_try = t
                x, y = cell_xy(c[0], c[1], self.ytop, self.r)
                return self.click(x, y)
            return Action("skip", {})
        if self.fled:
            return Action("skip", {})
        # out of energy (no dig within 4 s) or branch done: back to R
        self.burst_since = None
        x, y = cell_xy(rest[0], rest[1], self.ytop, self.r)
        return self.click(x, y, "right")

    def step(self, obs, tools):
        t = obs.elapsed_s
        im = np.asarray(Image.open(io.BytesIO(obs.image)).convert("RGB"))
        scene = self.detect_scene(im)
        if DUMP and int(t * 5) % 10 == 0:
            Image.fromarray(im).save(f"{DUMP}/t{t:06.1f}.jpg")
        if scene != self.scene:
            self.log(t, f"scene {scene}")
            self.scene = scene
        if scene != "battle":
            self.battle_since = None
            if t < self.wait_until:
                return Action("skip", {})
            self.wait_until = t + 1.0
            if scene == "results":
                return self.click(800, 595)
            if scene == "menu":
                return self.click(800, 335)
            if scene == "settings":
                return self.click(800, 770)
            return Action("skip", {})

        if self.battle_since is None:
            self.battle_since = t
            self.plan, self.step_i, self.seal_cell, self.last_seal = None, 0, None, -99.0
            self.stood, self.presses = False, 0
            self.branch, self.dug_branch, self.burst_since, self.down, self.fled = None, 0, None, 0, False
            self.battles += 1
            self.log(t, f"battle {self.battles} starts")
        if t - self.battle_since < 0.6:
            return Action("skip", {})
        if self.plan is None:
            ytop = self.find_tunnel(im)
            if ytop is None:
                return Action("skip", {})
            self.ytop = ytop
            self.r = 0
            self.plan = self.make_plan(im) or []
            self.log(t, f"plan {self.plan}")
        # once sealing starts, keep pressing W on the plug: refused without iron, a no-op once
        # built, a rebuild if mutants break it
        if self.seal_cell and self.walled(im, self.seal_cell):
            self.stood = True
        elif self.seal_cell and t - self.last_seal > 2.5 and not self.fled:
            self.last_seal = t
            sx, sy = cell_xy(self.seal_cell[0], self.seal_cell[1], self.ytop, self.r)
            # once the barricade (W: 3 iron) has stood and fallen, iron is short: alternate with a
            # generator (Q: 1 iron + 6 stone), a weaker plug but one the leftover iron still buys
            self.presses += 1
            key = "q" if self.stood and self.presses % 2 == 0 else "w"
            return self.press_at(sx, sy, key)
        if self.step_i >= len(self.plan):
            return self.extend(im, t)

        kind, c = self.plan[self.step_i]
        if kind == "seal":
            self.seal_cell = c
            self.log(t, f"sealing {c}")
            self.step_i += 1
            return self.step(obs, tools)
        x, y = cell_xy(c[0], c[1], self.ytop, self.r)
        if kind == "dig":
            k = self.classify(im, *c)
            # the "not enough iron" text that a refused build floats over the pocket can pass
            # for an open cell: trust only 3 frames in a row, clear of recent build presses
            self.confirm = self.confirm + 1 if k not in MOUNTAIN and t - self.last_seal > 2.0 else 0
            if self.confirm >= 3:
                self.confirm = 0
                self.log(t, f"dug {c} -> {k}")
                self.step_i += 1
                self.last_try = -99
                return self.step(obs, tools) if self.step_i < len(self.plan) else Action("skip", {})
            if t - self.last_try > 2.0:
                self.last_try = t
                return self.click(x, y)
            return Action("skip", {})
        if kind == "move":
            if self.last_try < 0:
                self.last_try = t
                return self.click(x, y, "right")
            if t - self.last_try > 2.0:
                self.step_i += 1
                self.last_try = -99
            return Action("skip", {})
        return Action("skip", {})
