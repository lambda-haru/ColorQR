"""Continuous floating-point spatial + crosstalk + multi-knot gamma calibration."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from colorqr.spec import (
    MIN_AUDIO_VERSION,
    alignment_centers,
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

# Canonical knots & matching pilot indices in AUDIO_PILOT_FLOAT_RGB:
# R: (0, 1/3, 0.5, 2/3, 1.0) -> pilots (0, 11, 14, 12, 13)
# G: (0, 1/7..1.0)           -> pilots (0, 1, 2, 3, 7, 6, 5, 4)
# B: (0, 1/3, 0.5, 2/3, 1.0) -> pilots (0, 8, 14, 9, 10)
_R_PILOT_IDX: tuple[int, ...] = (0, 11, 14, 12, 13)
_R_CANONICAL: tuple[float, ...] = (0.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0)

_G_PILOT_IDX: tuple[int, ...] = (0, 1, 2, 3, 7, 6, 5, 4)
_G_CANONICAL: tuple[float, ...] = tuple(i / 7.0 for i in range(8))

_B_PILOT_IDX: tuple[int, ...] = (0, 8, 14, 9, 10)
_B_CANONICAL: tuple[float, ...] = (0.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0)


@dataclass(frozen=True)
class AudioCalibrationModel:
    """Calibrated affine/bilinear corner illumination, 3x3 unmixing, and inverse gamma LUTs."""

    size: int
    version: int
    w_tl: NDArray[np.float64]
    k_tl: NDArray[np.float64]
    w_tr: NDArray[np.float64]
    k_tr: NDArray[np.float64]
    w_bl: NDArray[np.float64]
    k_bl: NDArray[np.float64]
    w_br: NDArray[np.float64]
    k_br: NDArray[np.float64]
    use_br_alignment: bool
    inv_m: NDArray[np.float64]
    k_off: NDArray[np.float64]
    r_emp: NDArray[np.float64]
    g_emp: NDArray[np.float64]
    b_emp: NDArray[np.float64]
    psf_alpha: float
    is_degraded: bool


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


def _normalize_at_coords(
    samples: NDArray[np.float64],
    r_coords: NDArray[np.float64],
    c_coords: NDArray[np.float64],
    n: int,
    w_tl: NDArray[np.float64],
    k_tl: NDArray[np.float64],
    w_tr: NDArray[np.float64],
    k_tr: NDArray[np.float64],
    w_bl: NDArray[np.float64],
    k_bl: NDArray[np.float64],
    w_br: NDArray[np.float64],
    k_br: NDArray[np.float64],
    use_br_alignment: bool,
) -> NDArray[np.float64]:
    span = float(n - 7)
    u = (c_coords - 3.0) / span
    v = (r_coords - 3.0) / span
    if use_br_alignment:
        uc = np.clip(u, 0.0, 1.2)
        vc = np.clip(v, 0.0, 1.2)
        om_u = 1.0 - uc
        om_v = 1.0 - vc
        w_local = (
            (om_u * om_v)[:, None] * w_tl[None, :]
            + (uc * om_v)[:, None] * w_tr[None, :]
            + (om_u * vc)[:, None] * w_bl[None, :]
            + (uc * vc)[:, None] * w_br[None, :]
        )
        k_local = (
            (om_u * om_v)[:, None] * k_tl[None, :]
            + (uc * om_v)[:, None] * k_tr[None, :]
            + (om_u * vc)[:, None] * k_bl[None, :]
            + (uc * vc)[:, None] * k_br[None, :]
        )
    else:
        w_local = (
            w_tl[None, :]
            + u[:, None] * (w_tr - w_tl)[None, :]
            + v[:, None] * (w_bl - w_tl)[None, :]
        )
        k_local = (
            k_tl[None, :]
            + u[:, None] * (k_tr - k_tl)[None, :]
            + v[:, None] * (k_bl - k_tl)[None, :]
        )
    span_local = w_local - k_local
    safe_span = np.where(np.abs(span_local) > 1e-3, span_local, 1.0)
    return (samples - k_local) / safe_span


def _estimate_psf_alpha(norm: NDArray[np.float64]) -> float:
    n = norm.shape[0]
    diffs: list[float] = []
    for k in range(8, n - 8):
        val_r = float(np.mean(norm[6, k]))
        exp_r = 0.0 if (k & 1) == 0 else 1.0
        diffs.append(exp_r - val_r if exp_r > 0.5 else val_r - exp_r)
        val_c = float(np.mean(norm[k, 6]))
        diffs.append(exp_r - val_c if exp_r > 0.5 else val_c - exp_r)
    if not diffs:
        return 0.0
    med_att = max(0.0, min(0.38, float(np.median(diffs))))
    return float(med_att / 2.0)


def _solve_crosstalk_unmix(
    pilots: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Compute (inv_M, offset_k, offdiag_strength) from pure Black/Red/Green/Blue pilots."""
    k = pilots[0]
    v_r = pilots[13] - k
    v_g = pilots[4] - k
    v_b = pilots[10] - k
    m = np.column_stack([v_r, v_g, v_b])
    det = float(np.linalg.det(m))
    if abs(det) < 0.05:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0.0
    try:
        cond = float(np.linalg.cond(m))
        if cond > 12.0 or not np.isfinite(cond):
            return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0.0
        inv_m = np.linalg.inv(m)
    except np.linalg.LinAlgError:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0.0
    offdiag = float(np.max(np.abs(m - np.eye(3, dtype=np.float64))))
    return inv_m, k, offdiag


def _enforce_monotone_centroids(
    vals: list[float], canonical: tuple[float, ...]
) -> NDArray[np.float64]:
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


def fit_audio_calibration_model(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
    *,
    use_br_alignment: bool = True,
) -> AudioCalibrationModel:
    """Fit full corner illumination + 3x3 crosstalk + continuous inverse LUTs from coarse grid."""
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

    (w_tl, k_tl), (w_tr, k_tr), (w_bl, k_bl) = measure_corner_white_black(arr)
    w_br = w_tr + w_bl - w_tl
    k_br = k_tr + k_bl - k_tl

    br_ok = False
    if use_br_alignment:
        centers = alignment_centers(version)
        if centers:
            cr, cc = centers[-1]
            w_cand, k_cand = _alignment_white_black(arr, cr, cc)
            avg_span = float(np.mean((w_tl - k_tl) + (w_tr - k_tr) + (w_bl - k_bl)) / 3.0)
            cand_span = float(np.mean(w_cand - k_cand))
            if cand_span > 0.35 * avg_span:
                w_br = w_cand
                k_br = k_cand
                br_ok = True

    r_idx, c_idx = np.indices((n, n), dtype=np.float64)
    norm_flat = _normalize_at_coords(
        arr.reshape(-1, 3),
        r_idx.ravel(),
        c_idx.ravel(),
        n,
        w_tl,
        k_tl,
        w_tr,
        k_tr,
        w_bl,
        k_bl,
        w_br,
        k_br,
        br_ok,
    )
    norm = norm_flat.reshape(n, n, 3)
    psf_alpha = _estimate_psf_alpha(norm)

    tl_pts, tr_pts, bl_pts = audio_pilot_coords(version)
    corner_pilots = np.empty((3, 16, 3), dtype=np.float64)
    for ci, pts in enumerate((tl_pts, tr_pts, bl_pts)):
        for idx, (r, c) in enumerate(pts):
            corner_pilots[ci, idx] = norm[r, c]
    pilots = np.mean(corner_pilots, axis=0)
    pilot_noise_rms = float(np.sqrt(np.mean((corner_pilots - pilots[None, :, :]) ** 2)))

    inv_m, k_off, offdiag = _solve_crosstalk_unmix(pilots)
    unmixed_pilots = (pilots - k_off[None, :]) @ inv_m.T

    r_emp = _enforce_monotone_centroids(
        [float(unmixed_pilots[i, 0]) for i in _R_PILOT_IDX], _R_CANONICAL
    )
    g_emp = _enforce_monotone_centroids(
        [float(unmixed_pilots[i, 1]) for i in _G_PILOT_IDX], _G_CANONICAL
    )
    b_emp = _enforce_monotone_centroids(
        [float(unmixed_pilots[i, 2]) for i in _B_PILOT_IDX], _B_CANONICAL
    )

    corner_spread = float(
        np.ptp(np.stack([w_tl, w_tr, w_bl, w_br], axis=0), axis=0).max()
        / max(1e-3, float(np.mean(w_tl - k_tl)))
    )
    gamma_dev = max(
        float(np.max(np.abs(r_emp - np.array(_R_CANONICAL)))),
        float(np.max(np.abs(g_emp - np.array(_G_CANONICAL)))),
        float(np.max(np.abs(b_emp - np.array(_B_CANONICAL)))),
    )
    is_degraded = (
        (psf_alpha > 0.015)
        or (corner_spread > 0.03)
        or (offdiag > 0.03)
        or (gamma_dev > 0.03)
        or (pilot_noise_rms > 0.008)
    )

    return AudioCalibrationModel(
        size=n,
        version=version,
        w_tl=w_tl,
        k_tl=k_tl,
        w_tr=w_tr,
        k_tr=k_tr,
        w_bl=w_bl,
        k_bl=k_bl,
        w_br=w_br,
        k_br=k_br,
        use_br_alignment=br_ok,
        inv_m=inv_m,
        k_off=k_off,
        r_emp=r_emp,
        g_emp=g_emp,
        b_emp=b_emp,
        psf_alpha=psf_alpha,
        is_degraded=is_degraded,
    )


def apply_audio_calibration(
    samples_rgb: NDArray[np.float64],
    r_coords: NDArray[np.float64],
    c_coords: NDArray[np.float64],
    model: AudioCalibrationModel,
) -> NDArray[np.float64]:
    """Calibrate (M, 3) continuous RGB samples using spatial + unmixing + piecewise inverse LUTs."""
    norm = _normalize_at_coords(
        samples_rgb,
        r_coords,
        c_coords,
        model.size,
        model.w_tl,
        model.k_tl,
        model.w_tr,
        model.k_tr,
        model.w_bl,
        model.k_bl,
        model.w_br,
        model.k_br,
        model.use_br_alignment,
    )
    unmixed = (norm - model.k_off[None, :]) @ model.inv_m.T

    out = np.empty_like(unmixed)
    out[:, 0] = np.interp(unmixed[:, 0], model.r_emp, _R_CANONICAL)
    out[:, 1] = np.interp(unmixed[:, 1], model.g_emp, _G_CANONICAL)
    out[:, 2] = np.interp(unmixed[:, 2], model.b_emp, _B_CANONICAL)
    return out


def calibrate_header_to_cmy_bits(
    rgb_grid: NDArray[np.float64],
    header_rows: NDArray[np.intp],
    header_cols: NDArray[np.intp],
    model: AudioCalibrationModel,
) -> NDArray[np.uint8]:
    """Classify the 80 MCY header modules into (80, 3) CMY bits {0, 1}."""
    hdr_rgb = rgb_grid[header_rows, header_cols]
    lin_rgb = apply_audio_calibration(
        hdr_rgb,
        header_rows.astype(np.float64),
        header_cols.astype(np.float64),
        model,
    )
    return (lin_rgb < 0.5).astype(np.uint8)
