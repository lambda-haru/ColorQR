"""Stage 3 ideal sRGB PNG rendering and clean image-to-RGB-grid sampling."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from colorqr.spec import MIN_AUDIO_VERSION, audio_pilot_coords, version_from_size
from colorqr.types import ColorQRMatrix, DecodeError


def render_png(
    matrix: ColorQRMatrix,
    module_size: int = 10,
    quiet_zone: int = 4,
) -> Image.Image:
    """Render a ColorQRMatrix as an sRGB PIL Image."""
    if module_size < 1:
        raise ValueError(f"module_size must be >= 1, got {module_size}")
    if quiet_zone < 0:
        raise ValueError(f"quiet_zone must be >= 0, got {quiet_zone}")

    n = matrix.size
    if matrix.audio_pixels is not None:
        sub_px = max(1, int(matrix.audio_sub_px))
        strip_u8 = np.rint(np.clip(matrix.audio_pixels, 0.0, 1.0) * 255.0).astype(np.uint8)
        if module_size != sub_px:
            target_h = n * module_size
            row_idx = np.floor(
                (np.arange(target_h, dtype=np.float64) + 0.5) * (sub_px / float(module_size))
            ).astype(np.intp)
            strip_u8 = strip_u8[np.clip(row_idx, 0, strip_u8.shape[0] - 1)]
        core_img = np.repeat(strip_u8, module_size, axis=1)
        if quiet_zone > 0:
            qz_px = quiet_zone * module_size
            out_h = core_img.shape[0] + 2 * qz_px
            out_w = core_img.shape[1] + 2 * qz_px
            img_arr = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
            img_arr[qz_px : qz_px + core_img.shape[0], qz_px : qz_px + core_img.shape[1], :] = core_img
        else:
            img_arr = core_img
        return Image.fromarray(img_arr, mode="RGB")

    rgb = matrix.to_rgb_array()
    if quiet_zone > 0:
        total = n + 2 * quiet_zone
        padded = np.full((total, total, 3), 255, dtype=np.uint8)
        padded[quiet_zone : quiet_zone + n, quiet_zone : quiet_zone + n, :] = rgb
    else:
        padded = rgb

    if module_size > 1:
        img_arr = np.repeat(np.repeat(padded, module_size, axis=0), module_size, axis=1)
    else:
        img_arr = padded

    return Image.fromarray(img_arr, mode="RGB")


def _load_rgb_array(
    image_or_path: Image.Image | str | os.PathLike[str] | NDArray[np.uint8],
) -> NDArray[np.float64]:
    if isinstance(image_or_path, (str, os.PathLike)):
        path = Path(image_or_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
            return np.asarray(rgb_img, dtype=np.float64)
    if isinstance(image_or_path, Image.Image):
        return np.asarray(image_or_path.convert("RGB"), dtype=np.float64)
    arr = np.asarray(image_or_path, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise DecodeError(f"Expected (H, W, 3) RGB image array, got shape {arr.shape}")
    return arr


def _find_11311_unit(luma_row: NDArray[np.float64]) -> float | None:
    """Check if the leading dark/light runs near x=0 form a 1:1:3:1:1 finder pattern."""
    dark = luma_row < 128.0
    if dark.size < 7:
        return None
    # Allow a small leading light margin (e.g. 1-2px from JPEG ringing on another edge)
    dark_idx = np.flatnonzero(dark)
    if dark_idx.size == 0:
        return None
    start = int(dark_idx[0])
    if start > max(2, dark.size // 25):
        return None
    dark = dark[start:]
    if dark.size < 7:
        return None
    # Compute run lengths starting from the first dark pixel
    changes = np.flatnonzero(dark[1:] != dark[:-1]) + 1
    boundaries = np.empty(changes.size + 2, dtype=np.intp)
    boundaries[0] = 0
    boundaries[1:-1] = changes
    boundaries[-1] = dark.size
    runs = np.diff(boundaries)
    if runs.size < 6:
        # Must have at least 5 finder runs + following white separator
        return None
    w0, w1, w2, w3, w4 = (float(runs[i]) for i in range(5))
    total = w0 + w1 + w2 + w3 + w4
    unit = total / 7.0
    if unit < 0.9:
        return None
    tol = 0.55 if unit < 3.0 else 0.45 * unit
    tol3 = 0.8 if unit < 3.0 else 1.35 * unit
    if (
        abs(w0 - unit) <= tol
        and abs(w1 - unit) <= tol
        and abs(w2 - 3.0 * unit) <= tol3
        and abs(w3 - unit) <= tol
        and abs(w4 - unit) <= tol
    ):
        return unit
    return None


def image_to_rgb_grid_and_box(
    image_or_path: Image.Image | str | os.PathLike[str] | NDArray[np.uint8],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract both (N, N, 3) module-averaged RGB grid and cropped symbol RGB pixel box."""
    arr = _load_rgb_array(image_or_path)
    # All 7 non-white MCY colors have min(R,G,B) == 0 ideally, while white is 255.
    # Thresholding at 128 aligns with the 50% edge midpoint under resize/JPEG blur.
    non_white = np.min(arr, axis=2) < 128.0
    rows = np.flatnonzero(np.any(non_white, axis=1))
    cols = np.flatnonzero(np.any(non_white, axis=0))
    if rows.size == 0 or cols.size == 0:
        raise DecodeError("No ColorQR symbol detected in image (all pixels near white)")

    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    box = arr[r0:r1, c0:c1, :]
    box_h, box_w = box.shape[:2]
    if box_h < 21 or box_w < 21:
        raise DecodeError(f"Detected symbol region {box_w}x{box_h} is smaller than 21x21")

    luma = 0.299 * box[:, :, 0] + 0.587 * box[:, :, 1] + 0.114 * box[:, :, 2]
    scan_rows = min(box_h // 2, max(10, box_h // 3))
    scan_cols = min(box_w, max(21, int(box_w * 0.45)))

    units: list[float] = []
    started = False
    for y in range(scan_rows):
        u = _find_11311_unit(luma[y, :scan_cols])
        if u is not None:
            units.append(u)
            started = True
        elif started:
            # Finished scanning the 3-row central core of the TL finder
            break

    if not units:
        raise DecodeError("Failed to locate Top-Left finder 1:1:3:1:1 scanline")

    est_unit = float(np.median(units))
    raw_n = box_w / est_unit
    # Snap to nearest valid QR grid size 21 + 4*k in 21..177
    k = int(round((raw_n - 21.0) / 4.0))
    k = max(0, min(39, k))
    n = 21 + 4 * k
    version_from_size(n)

    if abs(raw_n - n) > 2.0 or abs(box_h - box_w) > max(3.0, 0.05 * box_w):
        raise DecodeError(
            f"Inconsistent symbol dimensions: box={box_w}x{box_h}, unit={est_unit:.2f}, snapped N={n}"
        )

    cell_h = box_h / float(n)
    cell_w = box_w / float(n)
    rgb_grid = np.empty((n, n, 3), dtype=np.float64)

    for r in range(n):
        y0 = r * cell_h
        iy0 = max(0, min(box_h - 1, int(np.floor(y0 + 0.25 * cell_h))))
        iy1 = max(iy0 + 1, min(box_h, int(np.ceil(y0 + 0.75 * cell_h))))
        for c in range(n):
            x0 = c * cell_w
            ix0 = max(0, min(box_w - 1, int(np.floor(x0 + 0.25 * cell_w))))
            ix1 = max(ix0 + 1, min(box_w, int(np.ceil(x0 + 0.75 * cell_w))))
            rgb_grid[r, c] = np.mean(box[iy0:iy1, ix0:ix1], axis=(0, 1))

    return rgb_grid, box


def image_to_rgb_grid(
    image_or_path: Image.Image | str | os.PathLike[str] | NDArray[np.uint8],
) -> NDArray[np.float64]:
    """Extract an (N, N, 3) module-averaged RGB grid from a clean ColorQR image."""
    rgb_grid, _ = image_to_rgb_grid_and_box(image_or_path)
    return rgb_grid


def sample_audio_strips_from_box(
    box: NDArray[np.float64],
    n: int,
    strip_rows: NDArray[np.intp],
    strip_cols: NDArray[np.intp],
    is_down: NDArray[np.bool_],
    sub_px: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Sample continuous 1px vertical strips inside box along serpentine columns."""
    box_h, box_w = box.shape[:2]
    cell_h = box_h / float(n)
    cell_w = box_w / float(n)

    # Horizontally average interior 50% of each column once to suppress noise without vertical blur
    col_means = np.empty((n, box_h, 3), dtype=np.float64)
    for c in range(n):
        x0 = c * cell_w
        ix0 = max(0, min(box_w - 1, int(np.floor(x0 + 0.25 * cell_w))))
        ix1 = max(ix0 + 1, min(box_w, int(np.ceil(x0 + 0.75 * cell_w))))
        col_means[c] = np.mean(box[:, ix0:ix1, :], axis=1)

    m = strip_rows.size
    steps = np.arange(sub_px, dtype=np.float64)
    down_frac = (steps + 0.5) / float(sub_px)
    up_frac = (sub_px - 1.0 - steps + 0.5) / float(sub_px)

    r_coords = np.empty(m * sub_px, dtype=np.float64)
    c_coords = np.empty(m * sub_px, dtype=np.float64)
    samples = np.empty((m * sub_px, 3), dtype=np.float64)

    for i in range(m):
        r = int(strip_rows[i])
        c = int(strip_cols[i])
        fracs = down_frac if bool(is_down[i]) else up_frac
        rc = r + fracs
        y_px = np.clip(rc * cell_h - 0.5, 0.0, float(box_h - 1))
        y0 = np.floor(y_px).astype(np.intp)
        y1 = np.minimum(box_h - 1, y0 + 1)
        wy = (y_px - y0)[:, None]
        strip_c = col_means[c]

        dst0 = i * sub_px
        dst1 = dst0 + sub_px
        r_coords[dst0:dst1] = rc
        c_coords[dst0:dst1] = float(c)
        samples[dst0:dst1] = (1.0 - wy) * strip_c[y0] + wy * strip_c[y1]

    return samples, r_coords, c_coords


def measure_box_focus_sharpness(box: NDArray[np.float64], n: int) -> float:
    """Estimate vertical timing-edge MTF focus sharpness in [0, 1] from cropped QR box."""
    box_h, box_w = box.shape[:2]
    cell_h = box_h / float(n)
    cell_w = box_w / float(n)
    if cell_h < 2.5 or n < 21:
        return 1.0

    # Sample horizontal center of vertical timing column c = 6
    x0 = max(0, min(box_w - 1, int(np.floor(6.25 * cell_w))))
    x1 = max(x0 + 1, min(box_w, int(np.ceil(6.75 * cell_w))))
    col_luma = np.mean(box[:, x0:x1, :] * np.array([0.299, 0.587, 0.114]), axis=(1, 2))

    step_px = max(0.3, min(1.0, 0.7))
    span_px = max(1.2, min(2.4, 2.0))
    stride = max(1, (n - 18) // 20)
    scores: list[float] = []

    for r in range(8, n - 9, stride):
        y_prev = min(box_h - 1, max(0, int(round((r + 0.5) * cell_h - 0.5))))
        y_next = min(box_h - 1, max(0, int(round((r + 1.5) * cell_h - 0.5))))
        full_c = abs(float(col_luma[y_next]) - float(col_luma[y_prev]))
        if full_c < 0.05:
            continue

        y_edge = (r + 1.0) * cell_h - 0.5
        half_w = min(0.28 * cell_h, 3.0)
        ys = np.arange(y_edge - half_w, y_edge + half_w + 1e-6, step_px)
        if ys.size < 3:
            continue
        ys_clip = np.clip(ys, 0.0, float(box_h - 1))
        y0 = np.floor(ys_clip).astype(np.intp)
        y1 = np.minimum(box_h - 1, y0 + 1)
        wy = ys_clip - y0
        prof = (1.0 - wy) * col_luma[y0] + wy * col_luma[y1]

        span_idx = max(1, min(prof.size - 1, int(round(span_px / step_px))))
        max_jump = float(np.max(np.abs(prof[span_idx:] - prof[:-span_idx])))
        scores.append(min(1.0, max_jump / full_c))

    if not scores:
        return 1.0
    return float(np.median(scores))


def measure_box_strip_noise(box: NDArray[np.float64], n: int, version: int) -> float:
    """Estimate 1px vertical strip sensor noise RMS (normalized by corner contrast) on uniform pilots."""
    box_h, box_w = box.shape[:2]
    cell_h = box_h / float(n)
    cell_w = box_w / float(n)
    if cell_h < 4.0 or version < MIN_AUDIO_VERSION:
        return 0.0

    # Normalize by TL finder black-white contrast span so dim images do not mask noise
    w_r = max(0, min(box_h - 1, int(round(1.5 * cell_h - 0.5))))
    w_c = max(0, min(box_w - 1, int(round(3.5 * cell_w - 0.5))))
    k_r = max(0, min(box_h - 1, int(round(3.5 * cell_h - 0.5))))
    span = max(32.0, float(np.mean(box[w_r, w_c] - box[k_r, w_c])))

    tl_pts, _, _ = audio_pilot_coords(version)
    diffs: list[NDArray[np.float64]] = []
    for r, c in tl_pts[1:8]:
        y0 = max(0, int(np.ceil((r + 0.22) * cell_h)))
        y1 = min(box_h, int(np.floor((r + 0.78) * cell_h)))
        x0 = max(0, min(box_w - 1, int(np.floor((c + 0.25) * cell_w))))
        x1 = max(x0 + 1, min(box_w, int(np.ceil((c + 0.75) * cell_w))))
        if y1 - y0 >= 3 and x1 > x0:
            rows = np.mean(box[y0:y1, x0:x1], axis=1) / span
            diffs.append(np.diff(rows, axis=0))
    if not diffs:
        return 0.0
    cat = np.concatenate(diffs, axis=0)
    return float(np.sqrt(np.mean(cat**2)) / np.sqrt(2.0))
