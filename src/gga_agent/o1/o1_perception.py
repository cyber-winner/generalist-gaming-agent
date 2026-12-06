"""Generic perception from pixels, with no model: one Scene per frame.

A Scene is the frame reduced to GRID cells. From it, code answers four questions:
  - did the screen change (colour_signature / signature_distance: scrolling keeps it, a new screen changes it);
  - is this a known menu screen (ink_match: do the menu's non-background cells still show);
  - where are the things that stand out (salient: rare-colour blobs);
  - where is a named colour, and which way is it from the player (colour cells, direction_keys).
It knows no game and no object, only colours and positions.
"""
import colorsys
import io
from collections import Counter

from PIL import Image

# Tuning numbers, in one block.
GRID = (96, 60)                # the frame is reduced to this many cells
RARE_SHARE = 0.04              # a colour bucket covering less of the frame than this is "rare" (salient)
CENTRE_HOLE = 0.06             # salient-near ignores blobs closer to the centre than this (the player itself)
INK_SHARE = 0.10               # a colour bucket covering less of the frame than this is layout ("ink")
MIN_INK = 0.01                 # a frame with less non-background than this has no layout to match
PLAYER_HOLE = 0.06             # cells this close to the player are the player, when it shares the colour
TOUCH = 0.025                  # closer than this to a colour counts as on it: no key is pressed
AXIS_SHARE = 0.4               # an axis gets a key when its part of the direction is at least this share

COLOURS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white", "black")
# hue limits as shares of the colour circle: orange from 15 degrees, yellow from 45, green from 68, cyan from 165 ...
_HUES = ((0.042, "red"), (0.125, "orange"), (0.19, "yellow"), (0.46, "green"), (0.53, "cyan"), (0.70, "blue"),
         (0.80, "purple"), (0.93, "pink"), (1.01, "red"))


def colour_name(r, g, b):
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    if v < 0.16:
        return "black"
    if s < 0.18:
        return "white" if v > 0.85 else None
    if s < 0.35 or v < 0.3:
        return None
    return next(name for limit, name in _HUES if h < limit)


class Scene:
    def __init__(self, jpeg):
        image = Image.open(io.BytesIO(jpeg))
        image.draft("RGB", (GRID[0] * 4, GRID[1] * 4))      # the JPEG decoder does most of the shrinking
        # NEAREST keeps a thin line's own colour; averaging would blend it into the background
        self.pixels = list(image.convert("RGB").resize(GRID, Image.NEAREST).getdata())
        self.buckets = [(r >> 5, g >> 5, b >> 5) for r, g, b in self.pixels]
        self._counts = Counter(self.buckets)
        self.background = self._counts.most_common(1)[0][0]
        self._signature = self._salient = self._colours = self._ink = None

    # ---- did the screen change ----
    def signature(self):
        if self._signature is None:
            counts = Counter((r >> 1, g >> 1, b >> 1) for r, g, b in self.buckets)    # 64 buckets
            self._signature = {k: n / len(self.buckets) for k, n in counts.items()}
        return self._signature

    def distance(self, other):
        a, b = self.signature(), other.signature()
        return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2

    # ---- is this a known menu screen ----
    def ink(self):
        """The cells that make up the screen's layout: text, buttons, small objects. Large even areas
        (the background, a page margin around the canvas) are left out: they stay when the menu goes."""
        if self._ink is None:
            limit = INK_SHARE * len(self.buckets)
            self._ink = [i for i, bucket in enumerate(self.buckets) if self._counts[bucket] < limit]
        return self._ink

    def ink_match(self, menu):
        """Share of `menu`'s non-background cells that this frame still shows; 0 when the menu has no layout."""
        ink = menu.ink()
        if len(ink) < MIN_INK * len(menu.buckets):
            return 0.0
        return sum(self.buckets[i] == menu.buckets[i] for i in ink) / len(ink)

    # ---- what stands out ----
    def _blobs(self, wanted):
        cols, rows = GRID
        blobs, seen = [], set()
        for start in range(len(wanted)):
            if not wanted[start] or start in seen:
                continue
            stack, cells = [start], []
            seen.add(start)
            while stack:
                cell = stack.pop()
                cells.append(cell)
                x, y = cell % cols, cell // cols
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    neighbour = ny * cols + nx
                    if 0 <= nx < cols and 0 <= ny < rows and wanted[neighbour] and neighbour not in seen:
                        seen.add(neighbour)
                        stack.append(neighbour)
            blobs.append((len(cells), sum(c % cols + 0.5 for c in cells) / len(cells) / cols,
                          sum(c // cols + 0.5 for c in cells) / len(cells) / rows))
        return blobs

    def salient(self):
        """{'salient-near': (x, y), 'salient-big': (x, y)} as frame fractions; {} when nothing stands out."""
        if self._salient is None:
            limit = RARE_SHARE * len(self.buckets)
            blobs = self._blobs([self._counts[b] < limit for b in self.buckets])
            out = {}
            if blobs:
                out["salient-big"] = max(blobs)[1:]
                away = [(((x - 0.5) ** 2 + (y - 0.5) ** 2) ** 0.5, x, y) for _, x, y in blobs]
                away = [blob for blob in away if blob[0] >= CENTRE_HOLE]
                if away:
                    out["salient-near"] = min(away)[1:]
            self._salient = out
        return self._salient

    # ---- named colours ----
    def colours(self):
        """{colour name: [(x, y), ...]} cell centres as frame fractions; the background colour is left out."""
        if self._colours is None:
            cols, rows = GRID
            out = {}
            for i, (pixel, bucket) in enumerate(zip(self.pixels, self.buckets)):
                if bucket == self.background:
                    continue
                name = colour_name(*pixel)
                if name:
                    out.setdefault(name, []).append(((i % cols + 0.5) / cols, (i // cols + 0.5) / rows))
            self._colours = out
        return self._colours

    def player(self, colour, previous):
        """The player's position: the cell of `colour` nearest where it was (the centre at first)."""
        anchor = previous or (0.5, 0.5)
        cells = self.colours().get(colour) if colour else None
        if not cells:
            return anchor
        near = min(cells, key=lambda c: (c[0] - anchor[0]) ** 2 + (c[1] - anchor[1]) ** 2)
        group = [c for c in cells if abs(c[0] - near[0]) < 0.04 and abs(c[1] - near[1]) < 0.06]
        return (sum(c[0] for c in group) / len(group), sum(c[1] for c in group) / len(group))

    def nearest(self, colour, origin, hole=0.0):
        """(distance, dx, dy) from `origin` to the nearest cell of `colour`, or None when it is not on screen.
        Cells closer than `hole` are left out: the player's own cells, when it has that colour."""
        cells = self.colours().get(colour)
        if cells and hole:
            cells = [c for c in cells if (c[0] - origin[0]) ** 2 + (c[1] - origin[1]) ** 2 >= hole * hole]
        if not cells:
            return None
        x, y = min(cells, key=lambda c: (c[0] - origin[0]) ** 2 + (c[1] - origin[1]) ** 2)
        dx, dy = x - origin[0], y - origin[1]
        return ((dx * dx + dy * dy) ** 0.5, dx, dy)


def direction_keys(dx, dy, keys4):
    """The direction keys for a move along (dx, dy); keys4 is (left, right, up, down)."""
    length = (dx * dx + dy * dy) ** 0.5
    if length < TOUCH:
        return []
    left, right, up, down = keys4
    out = []
    if abs(dx) >= AXIS_SHARE * length:
        out.append(right if dx > 0 else left)
    if abs(dy) >= AXIS_SHARE * length:
        out.append(down if dy > 0 else up)
    return out



