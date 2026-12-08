"""Multi-level continuous floating-point calibration and 6-bit Gray quantization."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from colorqr.spec import (
    AUDIO_CHANNEL_LEVELS,
    AUDIO_PILOT_FLOAT_RGB,
    MIN_AUDIO_VERSION,
    audio_pilot_coords,
    version_from_size,
)
from colorqr.types import DecodeError

# 16 inner 5x5 pure-white ring cells of a standard 7x7 finder pattern.
_INNER_WHITE_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (dr, dc)
    for dr in range(1, 6)
    for dc in range(1, 6)
    if not (2 <= dr <= 4 and 2 <= dc <= 4)
)

# Pilot color index groups matching AUDIO_PILOT_FLOAT_RGB (0..15)
# Pure G ramp indices for levels 0..7
_PILOT_G_PURE_IDX: tuple[int, ...] = (0, 1, 2, 3, 7, 6, 5, 4)
# R level pilot indices: 0 -> [0, 4, 14], 1/3 -> [8, 10, 11], 2/3 -> [9, 12], 1 -> [13, 15]
_PILOT_R_GROUPS: tuple[tuple[int, ...], ...] = (
    (0, 4, 14),
    (8, 10, 11),
    (9, 12),
    (13, 15),
)
# B level pilot indices: 0 -> [0..7, 10..13], 1 -> [8, 9, 14, 15]
_PILOT_B_GROUPS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13),
    (8, 9, 14, 15),
)


def _finder_white_black(
    arr: NDArray[np.float64], top: int, left: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    white = np.mean([arr[top + dr, left + dc] for dr, dc in _INNER_WHITE_OFFSETS], axis=0)
    black = np.mean(arr[top + 2 : top + 5, left + 2 : left + 5], axis=(0, 1))
    return white, black


def _alignment_white_black(
    arr: NDArray[np.float64], cr: int, cc: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    whites = []
    blacks = []
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            dist = max(abs(dr), abs(dc))
            val = arr[cr + dr, cc + dc]
            if dist == 1:
                whites.append(val)
            else:
                blacks.append(val)
    return np.mean(whites, axis=0), np.mean(blacks, axis=0)


def measure_corner_white_black(
    arr: NDArray[np.float64],
) -> tuple[
    tuple[NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64]],
]:
    n = arr.shape[0]
    tl = _finder_white_black(arr, 0, 0)
    tr = _finder_white_black(arr, 0, n - 7)
    bl = _finder_white_black(arr, n - 7, 0)
    corners_wk = np.stack([tl[0], tr[0], bl[0], tl[1], tr[1], bl[1]], axis=0)
    wk_diff = np.stack([tl[0] - tl[1], tr[0] - tr[1], bl[0] - bl[1]], axis=0)
    if np.ptp(corners_wk) <= 1e-6 or float(np.max(np.abs(wk_diff))) <= 1e-6:
        raise DecodeError("Finder white/black patches have zero dynamic range")
    return tl, tr, bl


def binarize_grid_with_corners(arr: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Classify pure B/W functional cells (Format/Version Info) via 3-corner affine midpoints."""
    (w_tl, k_tl), (w_tr, k_tr), (w_bl, k_bl) = measure_corner_white_black(arr)
    n = arr.shape[0]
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
    mid = 0.5 * (w_grid + k_grid)
    return (arr < mid).astype(np.uint8)


def _normalize_with_corners(
    arr: NDArray[np.float64],
    *,
    use_br_alignment: bool = True,
) -> NDArray[np.float64]:
    (w_tl, k_tl), (w_tr, k_tr), (w_bl, k_bl) = measure_corner_white_black(arr)
    n = arr.shape[0]
    span = float(n - 7)
    r_idx = np.arange(n, dtype=np.float64)[:, None]
    c_idx = np.arange(n, dtype=np.float64)[None, :]
    u = (c_idx - 3.0) / span
    v = (r_idx - 3.0) / span

    used_bilinear = False
    if use_br_alignment and n >= 25:
        w_br_raw, k_br_raw = _alignment_white_black(arr, n - 7, n - 7)
        tl_span = float(np.min(w_tl - k_tl))
        br_span = float(np.min(w_br_raw - k_br_raw))
        if tl_span > 1.0 and br_span > 0.35 * tl_span:
            # Map alignment center (n - 6.5) onto affineBR corner (n - 3.5)
            # Estimate BR endpoint slightly extrapolated from (n-7, n-7) -> (n-3.5) vs (n-6.5)
            # Alignment center is at u_a = v_a = (n - 6.5 - 3.0) / span = (n - 9.5) / span
            u_a = (n - 9.5) / span
            w_aff_a = w_tl + u_a * (w_tr - w_tl) + u_a * (w_bl - w_tl)
            k_aff_a = k_tl + u_a * (k_tr - k_tl) + u_a * (k_bl - k_tl)
            scale_a = 1.0 / max(0.2, u_a * u_a)
            w_br = w_tr + w_bl - w_tl + (w_br_raw - w_aff_a) * scale_a
            k_br = k_tr + k_bl - k_tl + (k_br_raw - k_aff_a) * scale_a

            u0 = 1.0 - u
            v0 = 1.0 - v
            w_grid = (
                (u0 * v0)[:, :, None] * w_tl[None, None, :]
                + (u * v0)[:, :, None] * w_tr[None, None, :]
                + (u0 * v)[:, :, None] * w_bl[None, None, :]
                + (u * v)[:, :, None] * w_br[None, None, :]
            )
            k_grid = (
                (u0 * v0)[:, :, None] * k_tl[None, None, :]
                + (u * v0)[:, :, None] * k_tr[None, None, :]
                + (u0 * v)[:, :, None] * k_bl[None, None, :]
                + (u * v)[:, :, None] * k_br[None, None, :]
            )
            used_bilinear = True

    if not used_bilinear:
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

    span_grid = w_grid - k_grid
    safe_span = np.where(np.abs(span_grid) > 1e-3, span_grid, 1.0)
    return (arr - k_grid) / safe_span


def _estimate_psf_alpha(norm: NDArray[np.float64]) -> float:
    n = norm.shape[0]
    hi = min(n - 8, 22)
    if hi <= 9:
        return 0.0
    dark_vals = []
    light_vals = []
    for i in range(8, hi):
        v_h = float(np.mean(norm[6, i]))
        v_v = float(np.mean(norm[i, 6]))
        if (i & 1) == 0:
            dark_vals.extend((v_h, v_v))
        else:
            light_vals.extend((v_h, v_v))
    swing = float(np.mean(light_vals) - np.mean(dark_vals))
    if swing >= 0.94:
        return 0.0
    return float(max(0.0, min(0.24, (0.98 - swing) * 0.42)))


def _apply_deblur(norm: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    if alpha <= 0.02:
        return norm
    padded = np.pad(norm, ((1, 1), (1, 1), (0, 0)), mode="edge")
    mean4 = 0.25 * (
        padded[:-2, 1:-1, :]
        + padded[2:, 1:-1, :]
        + padded[1:-1, :-2, :]
        + padded[1:-1, 2:, :]
    )
    return norm + alpha * (norm - mean4)


def _extract_averaged_pilots(norm: NDArray[np.float64], version: int) -> NDArray[np.float64]:
    tl, tr, bl = audio_pilot_coords(version)
    accum = np.zeros((16, 3), dtype=np.float64)
    for corner in (tl, tr, bl):
        for idx, (r, c) in enumerate(corner):
            accum[idx] += norm[r, c]
    return accum / 3.0


def _solve_crosstalk_unmix(
    pilots: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute (inv_M, offset_k) from pure Black/Red/Green/Blue pilots."""
    k = pilots[0]
    v_r = pilots[13] - k
    v_g = pilots[4] - k
    v_b = pilots[14] - k
    m = np.column_stack([v_r, v_g, v_b])
    det = float(np.linalg.det(m))
    if abs(det) < 0.05:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    try:
        cond = float(np.linalg.cond(m))
        if cond > 12.0 or not np.isfinite(cond):
            return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        inv_m = np.linalg.inv(m)
    except np.linalg.LinAlgError:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    return inv_m, k


def _enforce_monotone_centroids(
    vals: list[float], canonical: list[float]
) -> NDArray[np.float64]:
    """Ensure empirical centroids remain strictly increasing while preserving display gamma."""
    k = len(canonical)
    out = list(vals)
    if out[-1] - out[0] < 0.20:
        return np.array(canonical, dtype=np.float64)
    span = out[-1] - out[0]
    min_eps = 0.002 * span
    for i in range(1, k):
        if out[i] < out[i - 1] + min_eps:
            out[i] = out[i - 1] + min_eps
    return np.array(out, dtype=np.float64)


def _fit_pilot_luts(
    unmixed_pilots: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r_raw = [
        float(np.mean([unmixed_pilots[idx, 0] for idx in grp]))
        for grp in _PILOT_R_GROUPS
    ]
    g_raw = [float(unmixed_pilots[idx, 1]) for idx in _PILOT_G_PURE_IDX]
    b_raw = [
        float(np.mean([unmixed_pilots[idx, 2] for idx in grp]))
        for grp in _PILOT_B_GROUPS
    ]

    r_lut = _enforce_monotone_centroids(r_raw, [i / 3.0 for i in range(4)])
    g_lut = _enforce_monotone_centroids(g_raw, [i / 7.0 for i in range(8)])
    b_lut = _enforce_monotone_centroids(b_raw, [0.0, 1.0])
    return r_lut, g_lut, b_lut


def calibrate_rgb_grid_to_audio_levels(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
    *,
    deblur: bool = True,
    use_br_alignment: bool = True,
    use_pilot_lut: bool = True,
) -> NDArray[np.uint8]:
    """Calibrate an (N, N, 3) RGB grid into quantized (N, N, 3) integer levels."""
    arr = np.asarray(rgb_grid, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1] or arr.shape[2] != 3:
        raise DecodeError(f"Expected square (N, N, 3) RGB grid, got shape {arr.shape}")
    n = arr.shape[0]
    try:
        version = version_from_size(n)
    except ValueError as exc:
        raise DecodeError(str(exc)) from exc
    if version < MIN_AUDIO_VERSION:
        raise DecodeError(
            f"Audio ColorQR requires version >= {MIN_AUDIO_VERSION}, got V{version}"
        )

    norm = _normalize_with_corners(arr, use_br_alignment=use_br_alignment)
    if deblur:
        alpha = _estimate_psf_alpha(norm)
        norm = _apply_deblur(norm, alpha)

    if use_pilot_lut:
        pilots = _extract_averaged_pilots(norm, version)
        inv_m, k_off = _solve_crosstalk_unmix(pilots)
        unmixed_pilots = (pilots - k_off[None, :]) @ inv_m.T
        r_lut, g_lut, b_lut = _fit_pilot_luts(unmixed_pilots)
        unmixed = (norm - k_off[None, None, :]) @ inv_m.T
    else:
        unmixed = norm
        r_lut = np.array([i / 3.0 for i in range(4)], dtype=np.float64)
        g_lut = np.array([i / 7.0 for i in range(8)], dtype=np.float64)
        b_lut = np.array([0.0, 1.0], dtype=np.float64)

    r_lvl = np.argmin(np.abs(unmixed[:, :, 0:1] - r_lut[None, None, :]), axis=-1)
    g_lvl = np.argmin(np.abs(unmixed[:, :, 1:2] - g_lut[None, None, :]), axis=-1)
    b_lvl = np.argmin(np.abs(unmixed[:, :, 2:3] - b_lut[None, None, :]), axis=-1)
    return np.stack([r_lvl, g_lvl, b_lvl], axis=-1).astype(np.uint8)
