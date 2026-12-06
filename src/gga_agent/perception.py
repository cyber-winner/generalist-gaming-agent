"""Fast CPU visual perception (System 0): frame diffs, stall detection, and UI target extraction."""
from __future__ import annotations

import collections
import hashlib
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw


@dataclass(slots=True)
class VisualMetrics:
    """Fast per-step visual diagnostics computed in a few milliseconds."""

    step_diff: float
    intra_diff: float
    opening_diff: float
    is_static: bool
    is_scene_change: bool
    frame_hash: str
    motion_centroid: tuple[int, int] | None
    diff_bbox_999: tuple[int, int, int, int] | None = None
    screen_key: str = ""


def map_grid_999_to_px(
    gx: float,
    gy: float,
    width: int,
    height: int,
    crop_box: tuple[int, int, int, int] | None = None,
) -> tuple[int, int]:
    """Map 0-999 coordinates (optionally crop-relative) to clamped viewport pixel coordinates."""
    cx = max(0.0, min(999.0, float(gx)))
    cy = max(0.0, min(999.0, float(gy)))
    if crop_box is not None and len(crop_box) == 4:
        x0, y0, x1, y1 = crop_box
        px = int(round(x0 + cx * max(1, x1 - x0 - 1) / 999.0))
        py = int(round(y0 + cy * max(1, y1 - y0 - 1) / 999.0))
    else:
        px = int(round(cx * max(1, width - 1) / 999.0))
        py = int(round(cy * max(1, height - 1) / 999.0))
    return max(0, min(max(1, width) - 1, px)), max(0, min(max(1, height) - 1, py))


def px_to_grid_999(
    px: float,
    py: float,
    width: int,
    height: int,
    crop_box: tuple[int, int, int, int] | None = None,
) -> tuple[int, int]:
    """Map viewport pixel coordinates to clamped 0-999 coordinates (optionally crop-relative)."""
    if crop_box is not None and len(crop_box) == 4:
        x0, y0, x1, y1 = crop_box
        gx = int(round((float(px) - x0) * 999.0 / max(1, x1 - x0 - 1)))
        gy = int(round((float(py) - y0) * 999.0 / max(1, y1 - y0 - 1)))
    else:
        gx = int(round(float(px) * 999.0 / max(1, width - 1)))
        gy = int(round(float(py) * 999.0 / max(1, height - 1)))
    return max(0, min(999, gx)), max(0, min(999, gy))


def inspect_game_crop(
    image_bytes: bytes,
    tol: int = 20,
    min_cut: float = 0.15,
    min_side: float = 0.20,
    margin: float = 0.03,
) -> tuple[str, tuple[int, int, int, int] | None]:
    """Classify frame margins into ('box', (x0,y0,x1,y1)), ('blank', None), or ('full', None)."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        fw, fh = img.size
        if fw < 32 or fh < 32:
            return "full", None
        k = 4 if min(fw, fh) >= 400 else 1
        small = img.convert("RGB").reduce(k) if k > 1 else img.convert("RGB")
        a = np.asarray(small, dtype=np.int16)
        h, w, _ = a.shape
        if h < 6 or w < 6:
            return "full", None
        ring = np.concatenate(
            [a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3), a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)]
        )
        bg = np.median(ring, axis=0)
        if float((np.abs(ring - bg).max(axis=1) > tol).mean()) > 0.03:
            return "full", None
        mask = np.abs(a - bg).max(axis=2) > tol
        rows = np.flatnonzero(mask.sum(axis=1) >= 2)
        cols = np.flatnonzero(mask.sum(axis=0) >= 2)
        if rows.size == 0 or cols.size == 0:
            return "blank", None
        sx, sy = fw / w, fh / h
        x0 = max(0, int(round(cols[0] * sx - margin * fw)))
        y0 = max(0, int(round(rows[0] * sy - margin * fh)))
        x1 = min(fw, int(round((cols[-1] + 1) * sx + margin * fw)))
        y1 = min(fh, int(round((rows[-1] + 1) * sy + margin * fh)))
        cw, ch = x1 - x0, y1 - y0
        if cw < min_side * fw or ch < min_side * fh:
            return "blank", None
        if cw * ch > (1.0 - min_cut) * fw * fh:
            return "full", None
        return "box", (x0, y0, x1, y1)


def detect_game_crop_box(
    image_bytes: bytes,
    tol: int = 20,
    min_cut: float = 0.15,
    min_side: float = 0.20,
    margin: float = 0.03,
) -> tuple[int, int, int, int] | None:
    """Detect uniform outer webpage margins around a game canvas and return (x0, y0, x1, y1) in px, or None."""
    kind, box = inspect_game_crop(image_bytes, tol=tol, min_cut=min_cut, min_side=min_side, margin=margin)
    return box if kind == "box" else None


def decode_small_gray(jpeg_bytes: bytes, size: tuple[int, int] = (96, 64)) -> np.ndarray:
    """Decode JPEG bytes into a downsampled float32 grayscale array."""
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        gray = img.convert("L").resize(size, Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32)


def decode_rgb_array(jpeg_bytes: bytes, max_side: int = 320) -> tuple[np.ndarray, float, float]:
    """Decode JPEG bytes to an RGB array scaled down for target detection, returning scale factors."""
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        w, h = img.size
        scale = min(1.0, max_side / max(w, h))
        nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        resized = img.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32), w / nw, h / nh


def compute_visual_metrics(
    image_bytes: bytes,
    frames: list[tuple[float, bytes]] | None,
    prev_vec: np.ndarray | None,
    opening_vec: np.ndarray | None,
    static_thresh: float = 0.8,
    scene_thresh: float = 18.0,
    crop_box: tuple[int, int, int, int] | None = None,
    viewport_size: tuple[int, int] | None = None,
) -> tuple[VisualMetrics, np.ndarray]:
    """Compute step-to-step diff, changed bbox, screen key, and scene change flags."""
    cur_vec = decode_small_gray(image_bytes)
    frame_hash = hashlib.md5(cur_vec.astype(np.uint8).tobytes()).hexdigest()[:12]
    # Coarse quantized screen key groups identical states despite cursor/timer flicker.
    coarse = (cur_vec.astype(np.uint8)[::8, ::12] >> 5).tobytes()
    screen_key = hashlib.md5(coarse).hexdigest()[:8]

    diff_bbox_999: tuple[int, int, int, int] | None = None
    if prev_vec is None or prev_vec.shape != cur_vec.shape:
        step_diff = 0.0
        centroid = None
    else:
        diff = np.abs(cur_vec - prev_vec)
        step_diff = float(diff.mean())
        mask = diff > 12.0
        if mask.any():
            ys, xs = np.where(mask)
            gh, gw = cur_vec.shape
            centroid = (int(xs.mean() * 100 / gw), int(ys.mean() * 100 / gh))
            if float(mask.mean()) < 0.70 and viewport_size is not None:
                vw, vh = max(1, viewport_size[0]), max(1, viewport_size[1])
                gx0, gy0 = px_to_grid_999(xs.min() * vw / gw, ys.min() * vh / gh, vw, vh, crop_box)
                gx1, gy1 = px_to_grid_999((xs.max() + 1) * vw / gw, (ys.max() + 1) * vh / gh, vw, vh, crop_box)
                if gx1 > gx0 or gy1 > gy0:
                    diff_bbox_999 = (gx0, gy0, gx1, gy1)
        else:
            centroid = None

    intra_diff = 0.0
    if frames and len(frames) >= 2:
        first_vec = decode_small_gray(frames[0][1])
        intra_diff = float(np.abs(cur_vec - first_vec).mean())

    opening_diff = float(np.abs(cur_vec - opening_vec).mean()) if opening_vec is not None else 0.0
    is_static = prev_vec is not None and step_diff < static_thresh and intra_diff < static_thresh
    is_scene_change = prev_vec is not None and step_diff >= scene_thresh

    return (
        VisualMetrics(
            step_diff=step_diff,
            intra_diff=intra_diff,
            opening_diff=opening_diff,
            is_static=is_static,
            is_scene_change=is_scene_change,
            frame_hash=frame_hash,
            motion_centroid=centroid,
            diff_bbox_999=diff_bbox_999,
            screen_key=screen_key,
        ),
        cur_vec,
    )


def find_salient_targets(
    image_bytes: bytes,
    width: int,
    height: int,
    max_targets: int = 8,
) -> list[tuple[int, int]]:
    """Find candidate clickable UI / salient object coordinates using local edge + contrast energy."""
    rgb, sx, sy = decode_rgb_array(image_bytes, max_side=240)
    gray = rgb.mean(axis=2)
    # Horizontal/vertical edge + color saturation energy favors UI buttons and game entities.
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    energy = gx + gy + 0.5 * sat

    # Grid-pool into 8x6 cells so targets stay well separated across the viewport.
    gh, gw = energy.shape
    rows, cols = 6, 8
    ch, cw = max(1, gh // rows), max(1, gw // cols)
    candidates: list[tuple[float, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * ch, min(gh, (r + 1) * ch)
            x0, x1 = c * cw, min(gw, (c + 1) * cw)
            patch = energy[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            score = float(patch.mean())
            # Mild center/lower-center preference for Play/Start/Retry buttons.
            dist_center = ((r + 0.5) / rows - 0.55) ** 2 + ((c + 0.5) / cols - 0.5) ** 2
            score *= 1.0 / (1.0 + 1.2 * dist_center)
            ly, lx = np.unravel_index(np.argmax(patch), patch.shape)
            px = int((x0 + lx + 0.5) * sx)
            py = int((y0 + ly + 0.5) * sy)
            candidates.append((score, max(0, min(width - 1, px)), max(0, min(height - 1, py))))

    candidates.sort(reverse=True)
    selected: list[tuple[int, int]] = [(width // 2, int(height * 0.55))]
    min_sep_sq = (min(width, height) * 0.12) ** 2
    for _, px, py in candidates:
        if all((px - sx0) ** 2 + (py - sy0) ** 2 >= min_sep_sq for sx0, sy0 in selected):
            selected.append((px, py))
            if len(selected) >= max_targets:
                break
    return selected


def annotate_grid_999_jpeg(
    image_bytes: bytes,
    max_side: int = 896,
    quality: int = 88,
    cursor_xy_999: tuple[int, int] | None = None,
    crop_box: tuple[int, int, int, int] | None = None,
) -> bytes:
    """Crop (optional), upscale tiny canvases, resize JPEG, and draw 0-999 magenta coordinate grid."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        work = img.convert("RGB")
        if crop_box is not None and len(crop_box) == 4:
            cw, ch = work.size
            x0 = max(0, min(cw - 1, int(crop_box[0])))
            y0 = max(0, min(ch - 1, int(crop_box[1])))
            x1 = max(x0 + 1, min(cw, int(crop_box[2])))
            y1 = max(y0 + 1, min(ch, int(crop_box[3])))
            work = work.crop((x0, y0, x1, y1))
            side = max(work.size)
            if side < 448:
                k = min(3, -(-448 // max(1, side)))
                if k > 1:
                    work = work.resize((work.size[0] * k, work.size[1] * k), Image.Resampling.NEAREST)
        w, h = work.size
        scale = min(1.0, max_side / max(1, max(w, h)))
        nw, nh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        canvas = work.resize((nw, nh), Image.Resampling.BILINEAR) if (nw, nh) != (w, h) else work
        canvas = _apply_grid_999(canvas, cursor_xy_999=cursor_xy_999)
        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


_GRID_LAYER_CACHE: dict[tuple[int, int], tuple[Image.Image, Image.Image]] = {}


def _get_grid_layer(nw: int, nh: int) -> tuple[Image.Image, Image.Image]:
    """Build or fetch cached (RGB, alpha-mask) 0-999 magenta coordinate overlay for resolution (nw, nh)."""
    key = (nw, nh)
    cached = _GRID_LAYER_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_GRID_LAYER_CACHE) >= 8:
        _GRID_LAYER_CACHE.pop(next(iter(_GRID_LAYER_CACHE)))
    layer = Image.new("RGBA", (nw, nh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for val in range(100, 1000, 100):
        gx = int(round(nw * val / 999.0))
        gy = int(round(nh * val / 999.0))
        draw.line([(gx, 0), (gx, nh)], fill=(235, 80, 210, 165), width=1)
        draw.line([(0, gy), (nw, gy)], fill=(235, 80, 210, 165), width=1)
        draw.rectangle([(gx + 1, 1), (gx + 24, 12)], fill=(15, 15, 20, 220))
        draw.text((gx + 2, 1), str(val), fill=(255, 220, 80, 245))
        draw.rectangle([(1, gy + 1), (24, gy + 12)], fill=(15, 15, 20, 220))
        draw.text((2, gy + 1), str(val), fill=(255, 220, 80, 245))
    pair = (layer.convert("RGB"), layer.getchannel("A"))
    _GRID_LAYER_CACHE[key] = pair
    return pair


def _apply_grid_999(
    canvas: Image.Image,
    cursor_xy_999: tuple[int, int] | None = None,
) -> Image.Image:
    """Composite cached 0-999 coordinate grid and optional cyan cursor reticle onto RGB image."""
    nw, nh = canvas.size
    out = canvas.copy() if canvas.mode == "RGB" else canvas.convert("RGB")
    layer_rgb, layer_alpha = _get_grid_layer(nw, nh)
    out.paste(layer_rgb, (0, 0), layer_alpha)
    if cursor_xy_999 is not None:
        draw = ImageDraw.Draw(out)
        cx = max(0, min(nw - 1, int(round(nw * max(0, min(999, cursor_xy_999[0])) / 999.0))))
        cy = max(0, min(nh - 1, int(round(nh * max(0, min(999, cursor_xy_999[1])) / 999.0))))
        r = 8
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(0, 0, 0), width=3)
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(0, 245, 255), width=2)
        draw.line([(cx - r - 3, cy), (cx + r + 3, cy)], fill=(0, 245, 255), width=2)
        draw.line([(cx, cy - r - 3), (cx, cy + r + 3)], fill=(0, 245, 255), width=2)
    return out


def make_diff_image_jpeg(
    prev_bytes: bytes,
    cur_bytes: bytes,
    crop_box: tuple[int, int, int, int] | None = None,
    eps: int = 24,
    min_share: float = 0.0005,
    max_side: int = 896,
    quality: int = 85,
    draw_grid: bool = True,
) -> bytes | None:
    """Highlight pixels that changed between prev and cur in full color over darkened grey."""
    try:
        with Image.open(io.BytesIO(prev_bytes)) as im_p, Image.open(io.BytesIO(cur_bytes)) as im_c:
            wp, wc = im_p.convert("RGB"), im_c.convert("RGB")
            if crop_box is not None and len(crop_box) == 4:
                cw, ch = wc.size
                box = (
                    max(0, min(cw - 1, int(crop_box[0]))),
                    max(0, min(ch - 1, int(crop_box[1]))),
                    max(1, min(cw, int(crop_box[2]))),
                    max(1, min(ch, int(crop_box[3]))),
                )
                if box[2] > box[0] and box[3] > box[1]:
                    wp, wc = wp.crop(box), wc.crop(box)
            a = np.asarray(wp, dtype=np.int16)
            b = np.asarray(wc, dtype=np.int16)
    except Exception:
        return None
    if a.shape != b.shape or a.size == 0:
        return None
    mask = np.abs(a - b).max(axis=2) > eps
    if float(mask.mean()) < min_share:
        return None
    out = (b.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.18 + 12.0).astype(np.uint8)
    out[mask] = b[mask].astype(np.uint8)
    vis = Image.fromarray(out)
    side = max(vis.size)
    if crop_box is not None and side < 448:
        k = min(3, -(-448 // max(1, side)))
        if k > 1:
            vis = vis.resize((vis.width * k, vis.height * k), Image.Resampling.NEAREST)
    scale = min(1.0, max_side / max(1, max(vis.size)))
    if scale < 1.0:
        vis = vis.resize(
            (max(32, int(round(vis.width * scale))), max(32, int(round(vis.height * scale)))),
            Image.Resampling.BILINEAR,
        )
    if draw_grid:
        vis = _apply_grid_999(vis)
    buf = io.BytesIO()
    vis.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def annotate_grid_jpeg(image_bytes: bytes, max_side: int = 768, quality: int = 85) -> bytes:
    """Backward-compatible alias returning the 0-999 annotated grid JPEG."""
    return annotate_grid_999_jpeg(image_bytes, max_side=max_side, quality=quality)


class ScreenTrail:
    """Detect repeated 2-to-5-step ping-pong cycles across non-static visual states."""

    def __init__(self, maxlen: int = 11) -> None:
        self.rows: collections.deque[tuple[float, np.ndarray, str]] = collections.deque(maxlen=maxlen)

    def clear(self) -> None:
        self.rows.clear()

    def observe(self, t: float, vec: np.ndarray, cmd: str) -> None:
        if self.rows and (t < self.rows[-1][0] or (t - self.rows[-1][0]) > 10.0 or vec.shape != self.rows[-1][1].shape):
            self.rows.clear()
        if not self.rows:
            self.rows.append((t, vec, ""))
            return
        if float(np.abs(vec - self.rows[-1][1]).mean()) < 1.0:
            return
        self.rows.append((t, vec, cmd or ""))

    def route(self, t: float) -> str:
        a = list(self.rows)
        if not a or (t - a[-1][0]) > 4.0:
            return ""
        for k in range(2, 6):
            if len(a) < 2 * k + 1:
                break
            cmds = [x[2] for x in a[-k:]]
            if not all(cmds) or cmds != [x[2] for x in a[-2 * k : -k]]:
                continue
            if all(float(np.abs(a[-1 - i][1] - a[-1 - i - k][1]).mean()) < 0.8 for i in range(k + 1)):
                return " -> ".join(c[:36] for c in cmds)
        return ""


@dataclass
class MenuSignature:
    """Quantized non-background layout ('ink') of a menu or game-over screen."""

    buckets: np.ndarray
    ink_idx: np.ndarray
    is_opening: bool = False
    first_seen_s: float = 0.0
    was_left: bool = False
    worked: tuple[Any, str] | None = None
    revisit_fails: int = 0
    last_replay_s: float = -1.0


class MenuMemory:
    """Remember menu/game-over screens via ink layout matching and replay actions that escaped them."""

    GRID_W = 96
    GRID_H = 60
    INK_SHARE = 0.10
    MIN_INK = 0.01
    MATCH_THRESH = 0.60
    MAX_MENUS = 3

    def __init__(self) -> None:
        self.menus: list[MenuSignature] = []
        self.opening_captured: bool = False
        self.active_menu: MenuSignature | None = None
        self.menu_since: float = 0.0
        self.replays_here: int = 0
        self.last_replay_turn: int = -99
        self.visit_confirmed: bool = False
        self.force_coach: bool = False
        self._cur_elapsed_s: float = 0.0

    def reset(self) -> None:
        self.menus.clear()
        self.opening_captured = False
        self.active_menu = None
        self.menu_since = 0.0
        self.replays_here = 0
        self.last_replay_turn = -99
        self.visit_confirmed = False
        self.force_coach = False
        self._cur_elapsed_s = 0.0

    @classmethod
    def _extract_sig(cls, image_bytes: bytes) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            with Image.open(io.BytesIO(image_bytes)) as im:
                im.draft("RGB", (cls.GRID_W * 4, cls.GRID_H * 4))
                small = im.convert("RGB").resize((cls.GRID_W, cls.GRID_H), Image.Resampling.NEAREST)
                arr = np.asarray(small, dtype=np.uint16)
        except Exception:  # noqa: BLE001
            return None
        q = arr >> 5
        buckets = ((q[:, :, 0] << 10) | (q[:, :, 1] << 5) | q[:, :, 2]).reshape(-1)
        counts = np.bincount(buckets, minlength=32768)
        limit = cls.INK_SHARE * len(buckets)
        ink_idx = np.flatnonzero(counts[buckets] < limit)
        return buckets, ink_idx

    @classmethod
    def _ink_match(cls, cur_buckets: np.ndarray, menu: MenuSignature) -> float:
        if len(menu.ink_idx) < cls.MIN_INK * len(cur_buckets):
            return 0.0
        return float((cur_buckets[menu.ink_idx] == menu.buckets[menu.ink_idx]).mean())

    def observe(
        self,
        image_bytes: bytes,
        elapsed_s: float,
        last_active_act: Any | None,
        last_active_label: str = "",
        *,
        is_static: bool = False,
        is_scene_change: bool = False,
        confirmed_menu: bool = False,
    ) -> MenuSignature | None:
        sig = self._extract_sig(image_bytes)
        if sig is None:
            return None
        self._cur_elapsed_s = elapsed_s
        buckets, ink_idx = sig
        if not self.opening_captured and confirmed_menu and elapsed_s <= 3.0 and len(ink_idx) >= self.MIN_INK * len(buckets):
            self.opening_captured = True
            self.menus.append(
                MenuSignature(buckets=buckets, ink_idx=ink_idx, is_opening=True, first_seen_s=elapsed_s)
            )

        matched = next((m for m in self.menus if self._ink_match(buckets, m) >= self.MATCH_THRESH), None)
        if self.active_menu is not None and matched is None:
            self.active_menu.was_left = True
            if last_active_act is not None and getattr(last_active_act, "tool", "skip") != "skip":
                self.active_menu.worked = (last_active_act, last_active_label)

        # Require an actual still menu/game-over screen on return (never mid-animation gameplay).
        if matched is not None and matched is not self.active_menu:
            self.menu_since = elapsed_s
            self.replays_here = 0
            self.last_replay_turn = -99
            self.visit_confirmed = is_static and ((not matched.is_opening) or is_scene_change or confirmed_menu)
            if matched.last_replay_s >= 0 and (elapsed_s - matched.last_replay_s) <= 8.0:
                matched.revisit_fails += 1
                if matched.revisit_fails >= 2:
                    matched.worked = None
                    self.force_coach = True
            else:
                matched.revisit_fails = 0
        elif matched is not None and is_static and ((not matched.is_opening) or is_scene_change or confirmed_menu):
            self.visit_confirmed = True

        reentered = (
            is_static
            and matched is not None
            and (not matched.is_opening or matched.was_left)
            and self.visit_confirmed
        )

        if matched is not None and not matched.is_opening and matched is self.active_menu:
            if (elapsed_s - self.menu_since) >= 8.0:
                if matched in self.menus:
                    self.menus.remove(matched)
                matched = None
                reentered = False

        if matched is None:
            self.visit_confirmed = False
        self.active_menu = matched
        return matched if reentered else None

    def learn_menu(self, image_bytes: bytes, elapsed_s: float, static_steps: int) -> bool:
        if static_steps < 3 or len(self.menus) >= self.MAX_MENUS:
            return False
        sig = self._extract_sig(image_bytes)
        if sig is None:
            return False
        buckets, ink_idx = sig
        if len(ink_idx) < self.MIN_INK * len(buckets):
            return False
        if any(self._ink_match(buckets, m) >= self.MATCH_THRESH for m in self.menus):
            return False
        self.menus.append(
            MenuSignature(buckets=buckets, ink_idx=ink_idx, is_opening=False, first_seen_s=elapsed_s)
        )
        return True

    def next_replay(self, turn: int) -> tuple[Any, str] | None:
        m = self.active_menu
        if m is None or m.worked is None:
            return None
        if self.replays_here < 2 and (turn - self.last_replay_turn) >= 2:
            self.replays_here += 1
            self.last_replay_turn = turn
            m.last_replay_s = self._cur_elapsed_s
            return m.worked
        if self.replays_here >= 2 and (turn - self.last_replay_turn) >= 3:
            m.worked = None
        return None
