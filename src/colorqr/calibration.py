"""Stage 2 color calibration and CMY classification from module-averaged RGB grids."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from colorqr.spec import (
    CANONICAL_CMY,
    CANONICAL_RGB,
    version_from_size,
)
from colorqr.types import DecodeError

# All 16 modules of the pure-white 5x5 inner ring of a standard 7x7 finder pattern.
_INNER_WHITE_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (dr, dc)
    for dr in range(1, 6)
    for dc in range(1, 6)
    if not (2 <= dr <= 4 and 2 <= dc <= 4)
)


def _finder_white_black(
    arr: NDArray[np.float64], top: int, left: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    white = np.mean([arr[top + dr, left + dc] for dr, dc in _INNER_WHITE_OFFSETS], axis=0)
    black = np.mean(arr[top + 2 : top + 5, left + 2 : left + 5], axis=(0, 1))
    return white, black


def _measure_corner_white_black(
    arr: NDArray[np.float64],
) -> tuple[
    tuple[NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64]],
]:
    n = arr.shape[0]
    w_tl, k_tl = _finder_white_black(arr, 0, 0)
    w_tr, k_tr = _finder_white_black(arr, 0, n - 7)
    w_bl, k_bl = _finder_white_black(arr, n - 7, 0)

    corners_wk = np.stack([w_tl, w_tr, w_bl, k_tl, k_tr, k_bl], axis=0)
    wk_diff = np.stack([w_tl - k_tl, w_tr - k_tr, w_bl - k_bl], axis=0)
    if np.ptp(corners_wk) <= 1e-6 or float(np.max(np.abs(wk_diff))) <= 1e-6:
        raise DecodeError("Finder white/black patches have zero dynamic range")

    return (w_tl, k_tl), (w_tr, k_tr), (w_bl, k_bl)


def _normalize_rgb_grid(
    arr: NDArray[np.float64],
    corners: tuple[
        tuple[NDArray[np.float64], NDArray[np.float64]],
        tuple[NDArray[np.float64], NDArray[np.float64]],
        tuple[NDArray[np.float64], NDArray[np.float64]],
    ],
    *,
    spatial_interpolation: bool,
) -> NDArray[np.float64]:
    (w_tl, k_tl), (w_tr, k_tr), (w_bl, k_bl) = corners
    n = arr.shape[0]

    if spatial_interpolation:
        span = float(n - 7)
        r_idx = np.arange(n, dtype=np.float64)[:, None]
        c_idx = np.arange(n, dtype=np.float64)[None, :]
        u = (c_idx - 3.0) / span
        v = (r_idx - 3.0) / span
        w_grid = (
            w_tl[None, None, :]
            + u[:, :, None] * (w_tr - w_tl)[None, None, :]
            + v[:, :, None] * (w_bl - w_tl)[None, None, :]
        )
        k_grid = (
            k_tl[None, None, :]
            + u[:, :, None] * (k_tr - k_tl)[None, None, :]
            + v[:, :, None] * (k_bl - k_tl)[None, None, :]
        )
    else:
        w_grid = ((w_tl + w_tr + w_bl) / 3.0)[None, None, :]
        k_grid = ((k_tl + k_tr + k_bl) / 3.0)[None, None, :]

    span_grid = w_grid - k_grid
    safe_span = np.where(np.abs(span_grid) > 1e-3, span_grid, 1.0)
    return 255.0 * (arr - k_grid) / safe_span


def _fit_kmeans_centroids(
    norm_rgb: NDArray[np.float64],
    *,
    iterations: int = 4,
    prior_weight: float = 1.0,
) -> NDArray[np.float64]:
    """Run prior-damped 8-color K-means initialized at CANONICAL_RGB in [0, 255] space."""
    prior = CANONICAL_RGB.astype(np.float64)
    centroids = prior.copy()
    pts = norm_rgb.reshape(-1, 3)

    for _ in range(iterations):
        diff = pts[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        labels = np.argmin(dist2, axis=-1)
        for k in range(8):
            mask = labels == k
            count = int(np.count_nonzero(mask))
            if count > 0:
                centroids[k] = (
                    prior_weight * prior[k] + np.sum(pts[mask], axis=0)
                ) / (prior_weight + count)
            else:
                centroids[k] = prior[k]

    return centroids


def _validate_rgb_grid(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
) -> NDArray[np.float64]:
    arr = np.asarray(rgb_grid, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1] or arr.shape[2] != 3:
        raise DecodeError(
            f"Expected square (N, N, 3) RGB grid, got shape {arr.shape}"
        )
    try:
        version_from_size(arr.shape[0])
    except ValueError as exc:
        raise DecodeError(str(exc)) from exc
    return arr


def extract_finder_palettes(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Reconstruct the 8-color reference palettes at TL, TR, and BL corners.

    Measures each finder's pure inner 5x5 white ring (16 modules) and 3x3 black
    core (9 modules), normalizes the grid via 3-corner affine white/black
    interpolation, fits prior-damped 8-color K-means centroids, and maps those
    centroids back onto each corner's white/black endpoints.
    """
    arr = _validate_rgb_grid(rgb_grid)
    corners = _measure_corner_white_black(arr)
    norm_rgb = _normalize_rgb_grid(arr, corners, spatial_interpolation=True)
    centroids = _fit_kmeans_centroids(norm_rgb)

    (w_tl, k_tl), (w_tr, k_tr), (w_bl, k_bl) = corners
    norm_pal = centroids / 255.0
    p_tl = k_tl[None, :] + norm_pal * (w_tl - k_tl)[None, :]
    p_tr = k_tr[None, :] + norm_pal * (w_tr - k_tr)[None, :]
    p_bl = k_bl[None, :] + norm_pal * (w_bl - k_bl)[None, :]
    return p_tl, p_tr, p_bl


def classify_rgb_grid(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
    *,
    spatial_interpolation: bool = True,
) -> NDArray[np.uint8]:
    """Convert an (N, N, 3) RGB module grid into (N, N, 3) binary CMY bits.

    Uses 3-corner white/black illumination normalization from the three pure B/W
    finders (TL, TR, BL) paired with prior-damped 8-color K-means clustering.
    """
    arr = _validate_rgb_grid(rgb_grid)
    corners = _measure_corner_white_black(arr)
    norm_rgb = _normalize_rgb_grid(arr, corners, spatial_interpolation=spatial_interpolation)
    centroids = _fit_kmeans_centroids(norm_rgb)

    diff = norm_rgb[:, :, None, :] - centroids[None, None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    color_indices = np.argmin(dist2, axis=-1)
    return CANONICAL_CMY[color_indices].astype(np.uint8, copy=False)
