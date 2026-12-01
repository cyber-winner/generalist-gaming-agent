"""Fast CPU visual perception (System 0): frame diffs, stall detection, and UI target extraction."""
from __future__ import annotations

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
) -> tuple[VisualMetrics, np.ndarray]:
    """Compute step-to-step diff, intra-grid animation diff, and scene change flags."""
    cur_vec = decode_small_gray(image_bytes)
    frame_hash = hashlib.md5(cur_vec.astype(np.uint8).tobytes()).hexdigest()[:12]

    if prev_vec is None or prev_vec.shape != cur_vec.shape:
        step_diff = 0.0
        centroid = None
    else:
        diff = np.abs(cur_vec - prev_vec)
        step_diff = float(diff.mean())
        mask = diff > 12.0
        if mask.any():
            ys, xs = np.where(mask)
            centroid = (int(xs.mean() * 100 / cur_vec.shape[1]), int(ys.mean() * 100 / cur_vec.shape[0]))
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
) -> bytes:
    """Resize JPEG and draw a faint 0-999 coordinate grid (lines every 100 units) for VLM grounding."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        w, h = img.size
        scale = min(1.0, max_side / max(w, h))
        nw, nh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        canvas = img.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(canvas)
        for val in range(100, 1000, 100):
            gx = int(round(nw * val / 999.0))
            gy = int(round(nh * val / 999.0))
            draw.line([(gx, 0), (gx, nh)], fill=(235, 80, 210), width=1)
            draw.line([(0, gy), (nw, gy)], fill=(235, 80, 210), width=1)
            draw.rectangle([(gx + 1, 1), (gx + 24, 12)], fill=(15, 15, 20))
            draw.text((gx + 2, 1), str(val), fill=(255, 220, 80))
            draw.rectangle([(1, gy + 1), (24, gy + 12)], fill=(15, 15, 20))
            draw.text((2, gy + 1), str(val), fill=(255, 220, 80))
        if cursor_xy_999 is not None:
            cx = max(0, min(nw - 1, int(round(nw * max(0, min(999, cursor_xy_999[0])) / 999.0))))
            cy = max(0, min(nh - 1, int(round(nh * max(0, min(999, cursor_xy_999[1])) / 999.0))))
            r = 8
            draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(0, 0, 0), width=3)
            draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(0, 245, 255), width=2)
            draw.line([(cx - r - 3, cy), (cx + r + 3, cy)], fill=(0, 245, 255), width=2)
            draw.line([(cx, cy - r - 3), (cx, cy + r + 3)], fill=(0, 245, 255), width=2)
        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


def annotate_grid_jpeg(image_bytes: bytes, max_side: int = 768, quality: int = 85) -> bytes:
    """Backward-compatible alias returning the 0-999 annotated grid JPEG."""
    return annotate_grid_999_jpeg(image_bytes, max_side=max_side, quality=quality)
