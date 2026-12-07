"""Stage 3 ideal sRGB PNG rendering and clean image-to-RGB-grid sampling."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from colorqr.spec import version_from_size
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


def image_to_rgb_grid(
    image_or_path: Image.Image | str | os.PathLike[str] | NDArray[np.uint8],
) -> NDArray[np.float64]:
    """Extract an (N, N, 3) module-averaged RGB grid from a clean ColorQR image.

    Automatically detects quiet-zone margins and module pixel size using the
    Top-Left finder pattern's 1:1:3:1:1 horizontal scanlines.
    """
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

    return rgb_grid
