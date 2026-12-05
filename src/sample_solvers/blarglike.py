"""Blarglike: parse the 30x20 grid from pixels, plan a battery-aware tour of flowers and
batteries, then take the exit.

The game canvas (1024x704, 32 px tiles, map offset 32,32) is scaled to fit the
viewport height and centred. A move animates in 2 frames and presses every 2
frames all register, so each decision sends up to MAX_MOVES moves as one timed
program and skips until it has played out; the frame after it shows the settled
grid. Every move (a wall bump too) costs 1 battery, so battery, not time, limits
the run. Flowers ("enemies" in the code) step randomly after every player move;
walking into one collects it. The battery is read from the HUD; at 0, R restarts.
"""
from __future__ import annotations

import io
from collections import deque

import numpy as np
from PIL import Image

from gga.protocol import Action

COLS, ROWS = 30, 20
MAX_MOVES = 8
BATTERY_MAX = 50
BATTERY_GAIN = 5            # recharge per battery (a flower gives twice that)
FLOWER_GAIN = 10
RESERVE = 20                # battery to carry into the next floor
CHASE = 2                   # extra moves to expect when catching a wandering flower
PURSUIT = 6                 # from this distance on, chase a flower move by move (expectimax)
GLYPHS = {      # the HUD font at the 1600x1000 viewport: 10x16 cells, 1 bit per pixel, packed
    " ": "0000000000000000000000000000000000000000",
    "/": "0000000000000040300806010040200804010080",
    "0": "0000000000000001c0c823084210842108c32070",
    "1": "0000000000000001c0f00c0300c0300c0300c0fc",
    "2": "0000000000000001c0880300c020180c060301fc",
    "3": "0000000000000001e088030080c01803004430f0",
    "4": "0000000000000000603816058260987f0180603c",
    "5": "0000000000000003e080200803e08c01004031f0",
    "6": "0000000000000000f060300803e0cc2108433078",
    "7": "0000000000000003f00402008060100403008020",
    "8": "0000000000000001e08c2108c1c08c2108423078",
    "9": "0000000000000001c0882308c2307403008060e0",
    "|": "0000000000080200802008020080200802008020",
}
TEMPLATES = {ch: np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))[:160].reshape(16, 10).astype(bool)
             for ch, h in GLYPHS.items()}
KEYS = {(0, -1): "ArrowUp", (0, 1): "ArrowDown", (-1, 0): "ArrowLeft", (1, 0): "ArrowRight"}


class Grid:
    """Per-tile sample indices for the map rectangle found on screen."""

    def __init__(self, left, top, tile_w, tile_h, width, height):
        self.box = (left, top, tile_w, tile_h)
        k = np.linspace(0.12, 0.88, 12)
        xs = np.array([[left + (c + f) * tile_w for f in k] for c in range(COLS)])
        ys = np.array([[top + (r + f) * tile_h for f in k] for r in range(ROWS)])
        self.xi = np.clip(xs.round().astype(int), 0, width - 1)      # (COLS, 12)
        self.yi = np.clip(ys.round().astype(int), 0, height - 1)     # (ROWS, 12)

    @classmethod
    def find(cls, rgb):
        """The map's 30x20 tiles from the frame: the rectangle of navy/blue pixels (map
        floors and walls; the canvas around it is black, the HUD text white), or None."""
        h, w, _ = rgb.shape
        r, b = rgb[..., 0].astype(np.int16), rgb[..., 2].astype(np.int16)
        mask = (b > 40) & (r < 160)
        cols = np.nonzero(mask.mean(0) > 0.5)[0]
        rows = np.nonzero(mask.mean(1) > 0.5)[0]
        if len(cols) < COLS * 4 or len(rows) < ROWS * 4:
            return None
        x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
        tw, th = (x1 - x0) / COLS, (y1 - y0) / ROWS
        if not 0.85 < tw / th < 1.15:
            return None
        return cls(x0, y0, tw, th, w, h)

    def parse(self, rgb):
        t = rgb[self.yi[:, None, :, None], self.xi[None, :, None, :]]    # (ROWS, COLS, 12, 12, 3)
        t = t.reshape(ROWS, COLS, -1, 3).astype(np.int16)
        r, g, b = t[..., 0], t[..., 1], t[..., 2]
        n = t.shape[2]
        yel = ((r > 200) & (g > 180) & (b < 140)).sum(-1) / n
        red = (r > 180) & (g > 80) & (g < 170)
        nred = red.sum(-1) / n
        redb = np.where(red, b, 0).sum(-1) / np.maximum(red.sum(-1), 1)
        lite = ((b > 200) & (r > 130)).sum(-1) / n
        blue = (b > 130).sum(-1) / n
        grid = np.full((ROWS, COLS), ".")
        grid[blue > 0.3] = "#"
        grid[lite > 0.25] = "X"
        grid[(nred > 0.03) & (redb <= 100)] = "A"
        grid[(nred > 0.03) & (redb > 100)] = "E"
        player = None
        if yel.max() > 0.04:
            player = tuple(int(v) for v in np.unravel_index(yel.argmax(), yel.shape)[::-1])  # (x, y)
            grid[player[1], player[0]] = "@"
        return grid, player


def read_hud(gray, box):
    """The HUD's "Battery: 40 / 50" as (40, 50), or None when it cannot be read.

    The text is drawn at canvas (10, 10) in 7 px cells, one map tile left of and above the
    map (the map sits at canvas (32, 32)); the glyph templates fit the 1600x1000 viewport's
    scale only, so other scales read nothing (the solver then estimates its battery)."""
    left, top, tw, th = box
    s = tw / 32
    if abs(s - 1000 / 704) > 0.02:
        return None
    cx, cy = left - 32 * s, top - 32 * s          # the canvas origin, give or take a pixel
    best = None
    for dy in (-1, 0, 1):
        for dx in (-2, -1, 0, 1, 2):
            y0 = int(round(cy + 10 * s)) - 8 + dy
            text, total = "", 0
            for i in range(9, 17):
                x0 = int(round(cx + (10 + 7 * i) * s)) - 3 + dx
                cell = gray[max(y0, 0):y0 + 16, max(x0, 0):x0 + 10] > 110
                if cell.shape != (16, 10):
                    return None
                ch, err = min(((c, int((t != cell).sum())) for c, t in TEMPLATES.items()), key=lambda e: e[1])
                text, total = text + ch, total + err
            if best is None or total < best[0]:
                best = (total, text)
    total, text = best
    if total > 8 * 10:
        return None
    parts = text.split("/")
    if len(parts) < 2 or not parts[0].strip().isdigit():
        return None
    top_part = parts[1].strip().split(" ")[0]
    return int(parts[0].strip()), (int(top_part) if top_part.isdigit() and len(top_part) >= 2 else None)


def bfs(grid, start):
    """Distances and parents over non-wall tiles; the exit is a goal, never passed through."""
    dist = {start: 0}
    parent = {}
    q = deque([start])
    while q:
        x, y = q.popleft()
        if grid[y, x] == "X" and (x, y) != start:
            continue
        for dx, dy in KEYS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < COLS and 0 <= ny < ROWS and grid[ny, nx] != "#" and (nx, ny) not in dist:
                dist[(nx, ny)] = dist[(x, y)] + 1
                parent[(nx, ny)] = (x, y)
                q.append((nx, ny))
    return dist, parent


def path_to(parent, start, goal):
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path[::-1][1:]


def chase(grid, me, fl, depth=3):
    """The move that catches a wandering flower soonest in expectation.

    Expectimax over my move and the flower's reply: after each player move (a wall bump
    leaves the player in place) the flower steps uniformly to a free neighbouring floor
    tile, if it has one; moving into it catches it. Leaves are scored by the distance
    left, plus one when it is even (an even distance cannot close without a bump)."""
    dists = {}

    def d(a, b):
        if b not in dists:
            dists[b] = bfs(grid, b)[0]
        return dists[b].get(a, 99)

    def free(p, me):
        x, y = p
        return 0 <= x < COLS and 0 <= y < ROWS and grid[y, x] in ".@" and p != me

    def value(me, fl, depth):
        if depth == 0:
            h = d(me, fl)
            return h + (h % 2 == 0)
        best = None
        for dx, dy in KEYS:
            nxt = (me[0] + dx, me[1] + dy)
            if nxt == fl:
                return 1
            if not (0 <= nxt[0] < COLS and 0 <= nxt[1] < ROWS) or grid[nxt[1], nxt[0]] == "#":
                nxt = me
            elif grid[nxt[1], nxt[0]] == "X":
                continue
            moves = [(fl[0] + ex, fl[1] + ey) for ex, ey in KEYS if free((fl[0] + ex, fl[1] + ey), nxt)]
            v = 1 + sum(value(nxt, f, depth - 1) for f in moves or [fl]) / max(len(moves), 1)
            best = v if best is None else min(best, v)
        return best if best is not None else 99

    def score(k):
        dx, dy = k
        nxt = (me[0] + dx, me[1] + dy)
        if nxt == fl:
            return -1
        if not (0 <= nxt[0] < COLS and 0 <= nxt[1] < ROWS) or grid[nxt[1], nxt[0]] == "#":
            nxt = me
        elif grid[nxt[1], nxt[0]] == "X":
            return 999
        moves = [(fl[0] + ex, fl[1] + ey) for ex, ey in KEYS if free((fl[0] + ex, fl[1] + ey), nxt)]
        return sum(value(nxt, f, depth - 1) for f in moves or [fl]) / max(len(moves), 1)

    return min(KEYS, key=score)


class Solver:
    def __init__(self):
        self.grid = None
        self.candidate = None       # a map rectangle seen once, adopted when seen again
        self.turn = 0
        self.idle = 0               # consecutive settled observations without a move to make
        self.battery = None         # read from the HUD, else estimated from the moves made
        self.bmax = BATTERY_MAX
        self.gap = 1                # frames between key presses; widened if presses get dropped
        self.sent = None            # (start, expected end, whether the moves change position)
        self.stalls = 0

    def step(self, obs, tools):
        self.turn += 1
        if self.turn == 1:
            return Action("press_key", {"key": "Space"})
        if obs.program_left_s > 0.05:
            return Action("skip", {})
        img = Image.open(io.BytesIO(obs.image))
        rgb = np.asarray(img.convert("RGB"))
        if self.grid is None:
            found = Grid.find(rgb)
            if found and self.candidate and all(abs(a - b) <= 1 for a, b in zip(found.box, self.candidate.box)):
                self.grid = found
            self.candidate = found
            if self.grid is None:
                return self._idle(None)
        hud = read_hud(np.asarray(img.convert("L")), self.grid.box)
        if hud:
            self.battery = hud[0]
            self.bmax = hud[1] or self.bmax
        grid, player = self.grid.parse(rgb)
        self._check(player)
        if player is None or self.battery == 0 or (hud is None and self.stalls >= 3):
            return self._idle(hud)
        b = self.battery if self.battery is not None else self.bmax
        moves = self._plan(grid, player, b)
        if not moves:
            return self._idle(hud)
        self.idle = 0
        end, moved = player, False
        for dx, dy in moves:
            nxt = (end[0] + dx, end[1] + dy)
            if not (0 <= nxt[0] < COLS and 0 <= nxt[1] < ROWS) or grid[nxt[1], nxt[0]] in "#E":
                break               # a bump, or a flower: catching one leaves the player in place
            end, moved = nxt, True
        self.sent = (player, end, moved)
        if hud is None and self.battery is not None:
            self.battery = max(self.battery - len(moves), 0)
        steps = []
        for dx, dy in moves:
            steps.append({"keys": [KEYS[(dx, dy)]], "duration_frames": 1})
            steps.append({"keys": [], "duration_frames": self.gap})
        steps.append({"keys": [], "duration_frames": 0})
        return Action("sequence", {"steps": steps}, {"battery": b, "player": list(player), "gap": self.gap})

    def _check(self, player):
        """Compare where the last program should have left the player with where it is: still
        at the start means its presses were dropped (press slower) or the run is over."""
        if self.sent is None:
            return
        start, end, moved = self.sent
        self.sent = None
        if player == start and moved:
            self.stalls += 1
            if self.stalls >= 2:
                self.gap = min(self.gap + 1, 4)
        elif player is not None:
            self.stalls = 0

    def _idle(self, hud):
        """The title screen ("any key"), a finished run (R restarts it) or a transition."""
        self.idle += 1
        if self.idle % 5 == 1 and self.turn > 2:
            over = self.battery == 0 or self.stalls >= 3
            if over and self.idle > 1:
                self.stalls = 0
                self.battery = None
            return Action("press_key", {"key": "r" if over else "Space"})
        return Action("skip", {})

    def _plan(self, grid, player, b):
        dist, parent = bfs(grid, player)
        exits = [p for p in dist if grid[p[1], p[0]] == "X"]
        items = [p for p in dist if grid[p[1], p[0]] in "EA"]
        if not exits and not items:
            return []
        goal = self._tour(grid, player, b, dist, items, min(exits, key=dist.get) if exits else None)
        flower = grid[goal[1], goal[0]] == "E"
        if flower and dist[goal] <= PURSUIT:
            return [chase(grid, player, goal)]
        path = path_to(parent, player, goal)
        n = max(1, dist[goal] - 3) if flower else MAX_MOVES   # it wanders: close in, then step by step
        moves = []
        prev = player
        for p in path[:n]:
            moves.append((p[0] - prev[0], p[1] - prev[1]))
            prev = p
        return moves

    @staticmethod
    def _walls_near(grid, x, y):
        return sum(not (0 <= x + dx < COLS and 0 <= y + dy < ROWS) or grid[y + dy, x + dx] == "#"
                   for dx, dy in KEYS)

    def _tour(self, grid, player, b, dist, items, ex):
        """The first item of the best order to visit a subset of items and then the exit.

        Plans are ranked by (battery left at the exit capped at RESERVE, flowers taken, battery
        left): keep enough charge for the next floor, then take every flower that fits."""
        n = len(items)
        flower = [grid[p[1], p[0]] == "E" for p in items]
        # a flower at an even distance needs a wall bump first; a wandering one costs a few extra moves
        extra = [(1 + CHASE) if flower[i] and dist[p] % 2 == 0 else (CHASE if flower[i] else 0)
                 for i, p in enumerate(items)]
        from_item = [bfs(grid, p)[0] for p in items]
        big = 10 ** 6

        def d(a, j):                       # a: -1 for the player, else an item index
            src = dist if a < 0 else from_item[a]
            return src.get(items[j], big) + extra[j]

        def collect(h, k, j):              # battery after walking k moves into item j
            h -= k - 1
            if h <= 0:
                return None
            g = FLOWER_GAIN if flower[j] else BATTERY_GAIN
            return (self.bmax if h + g >= self.bmax else h + g + 1) - 1

        best = {}                          # (mask, last) -> battery
        frontier = {(0, -1): b}
        first = {(0, -1): None}
        plans = []
        while frontier:
            nxt = {}
            for (mask, last), h in frontier.items():
                end = (dist if last < 0 else from_item[last]).get(ex, big) if ex else big
                nf = sum(flower[i] for i in range(n) if mask >> i & 1)
                left = h - end
                if left >= 1:
                    plans.append(((min(left, RESERVE), nf, left), first[(mask, last)]))
                else:
                    plans.append(((left - big, nf, 0), first[(mask, last)]))
                for j in range(n):
                    if mask >> j & 1:
                        continue
                    h2 = collect(h, d(last, j), j)
                    if h2 is None:
                        continue
                    key = (mask | 1 << j, j)
                    if h2 > nxt.get(key, -1) and h2 > best.get(key, -1):
                        nxt[key] = best[key] = h2
                        first[key] = first[(mask, last)] if last >= 0 else j
            frontier = nxt
        _, j = max(plans, key=lambda e: e[0])
        if j is None:
            return ex if ex else min(items, key=dist.get)
        return items[j]
