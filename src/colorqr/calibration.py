"""Stage 2 optical calibration: 4-corner normalization, 3x3 unmixing, PSF deblur, and soft 8-color LLRs."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from colorqr.layout import build_base_grid, color_pilot_samples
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

# Pure B/W cross offsets of a hybrid 5x5 alignment pattern (unchanged by 8-color diagonals).
_ALIGN_WHITE_CROSS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_ALIGN_BLACK_CROSS: tuple[tuple[int, int], ...] = ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2))

_CANON_RGB_F = CANONICAL_RGB.astype(np.float64)
_CH_MASK0 = [CANONICAL_CMY[:, ch] == 0 for ch in range(3)]


@dataclass(frozen=True)
class CalibratedGridLLR:
    """Calibrated 8-color log-likelihoods, hard CMY bits, and bit LLRs for an (N, N, 3) grid."""

    logp8: NDArray[np.float64]
    llr_cmy: NDArray[np.float64]
    cmy_hard: NDArray[np.uint8]
    centroids: NDArray[np.float64]
    var_rgb: NDArray[np.float64]


def _finder_white_black(
    arr: NDArray[np.float64], top: int, left: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    white = np.mean([arr[top + dr, left + dc] for dr, dc in _INNER_WHITE_OFFSETS], axis=0)
    black = np.mean(arr[top + 2 : top + 5, left + 2 : left + 5], axis=(0, 1))
    return white, black


def _alignment_white_black_cross(
    arr: NDArray[np.float64], cr: int, cc: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    white = np.mean([arr[cr + dr, cc + dc] for dr, dc in _ALIGN_WHITE_CROSS], axis=0)
    black = np.mean([arr[cr + dr, cc + dc] for dr, dc in _ALIGN_BLACK_CROSS], axis=0)
    return white, black


def _measure_4corner_white_black(
    arr: NDArray[np.float64],
    version: int,
) -> tuple[
    tuple[NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64]] | None,
]:
    n = arr.shape[0]
    tl = _finder_white_black(arr, 0, 0)
    tr = _finder_white_black(arr, 0, n - 7)
    bl = _finder_white_black(arr, n - 7, 0)

    corners_wk = np.stack([tl[0], tr[0], bl[0], tl[1], tr[1], bl[1]], axis=0)
    wk_diff = np.stack([tl[0] - tl[1], tr[0] - tr[1], bl[0] - bl[1]], axis=0)
    if np.ptp(corners_wk) <= 1e-6 or float(np.max(np.abs(wk_diff))) <= 1e-6:
        raise DecodeError("Finder white/black patches have zero dynamic range")

    br: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    if version >= 2:
        w_br, k_br = _alignment_white_black_cross(arr, n - 7, n - 7)
        min_ref = max(1e-3, float(np.min(np.maximum(wk_diff, 0.0))))
        if float(np.min(w_br - k_br)) >= 0.12 * min_ref:
            br = (w_br, k_br)
    return tl, tr, bl, br


def _normalize_rgb_grid(
    arr: NDArray[np.float64],
    corners: tuple[
        tuple[NDArray[np.float64], NDArray[np.float64]],
        tuple[NDArray[np.float64], NDArray[np.float64]],
        tuple[NDArray[np.float64], NDArray[np.float64]],
        tuple[NDArray[np.float64], NDArray[np.float64]] | None,
    ],
    *,
    spatial_interpolation: bool,
) -> NDArray[np.float64]:
    (w_tl, k_tl), (w_tr, k_tr), (w_bl, k_bl), br = corners
    n = arr.shape[0]

    if spatial_interpolation:
        r_idx = np.arange(n, dtype=np.float64)[:, None]
        c_idx = np.arange(n, dtype=np.float64)[None, :]
        if br is not None:
            w_br, k_br = br
            # Bilinear anchors between TL/TR/BL centers (3, n-4) and BR center (n-7)
            span_x = float(max(1, n - 10))
            u = np.clip((c_idx - 3.0) / span_x, -0.25, 1.25)
            v = np.clip((r_idx - 3.0) / span_x, -0.25, 1.25)
            # Interpolate exact plane aligned cleanly at (3,3), (3,n-4), (n-4,3), (n-7,n-7)
            # Project using exact corner blend weights adjusted for BR offset (n-7 vs n-4)
            u_br = (n - 7.0 - 3.0) / float(n - 7.0)
            u_raw = (c_idx - 3.0) / float(n - 7.0)
            v_raw = (r_idx - 3.0) / float(n - 7.0)
            # Evaluate 3-corner affine first, then correct nonlinear corner curvature at BR using uv!
            w_aff = (
                w_tl[None, None, :]
                + u_raw[:, :, None] * (w_tr - w_tl)[None, None, :]
                + v_raw[:, :, None] * (w_bl - w_tl)[None, None, :]
            )
            k_aff = (
                k_tl[None, None, :]
                + u_raw[:, :, None] * (k_tr - k_tl)[None, None, :]
                + v_raw[:, :, None] * (k_bl - k_tl)[None, None, :]
            )
            w_br_pred = w_tl + u_br * (w_tr - w_tl) + u_br * (w_bl - w_tl)
            k_br_pred = k_tl + u_br * (k_tr - k_tl) + u_br * (k_bl - k_tl)
            uv = (u_raw / max(u_br, 1e-3)) * (v_raw / max(u_br, 1e-3))
            w_grid = w_aff + uv[:, :, None] * (w_br - w_br_pred)[None, None, :]
            k_grid = k_aff + uv[:, :, None] * (k_br - k_br_pred)[None, None, :]
        else:
            span = float(n - 7)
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


def _fit_crosstalk_unmixing(
    norm_rgb: NDArray[np.float64],
    ref_rows: NDArray[np.intp],
    ref_cols: NDArray[np.intp],
    ref_idx: NDArray[np.uint8],
) -> NDArray[np.float64]:
    """Fit regularized 3x4 affine unmixing against known 8-color pilot swatches and unmix."""
    y_obs = norm_rgb[ref_rows, ref_cols]  # (M, 3)
    x_tgt = _CANON_RGB_F[ref_idx]  # (M, 3)

    def _solve_affine(xs: NDArray[np.float64], ys: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        m = xs.shape[0]
        # Build normalized features [x/255, 1] -> [y/255]
        xn = xs / 255.0
        yn = ys / 255.0
        design = np.empty((m, 4), dtype=np.float64)
        design[:, :3] = xn
        design[:, 3] = 1.0

        prior_w = np.zeros((4, 3), dtype=np.float64)
        prior_w[:3, :3] = np.eye(3, dtype=np.float64) * 2.5
        lhs = design.T @ design + np.diag([2.5, 2.5, 2.5, 2.5])
        rhs = design.T @ yn + prior_w
        coef = np.linalg.solve(lhs, rhs)  # (4, 3): x * A^T + b = y
        a_t = coef[:3, :]
        b = coef[3, :] * 255.0
        return a_t, b

    a_t, b = _solve_affine(x_tgt, y_obs)
    # Robust trimmed refit: ignore top 12% worst residual pilots (smudge protection)
    if x_tgt.shape[0] >= 24:
        pred = (x_tgt @ a_t) + b[None, :]
        err2 = np.sum((y_obs - pred) ** 2, axis=1)
        keep_n = max(16, int(x_tgt.shape[0] * 0.88))
        keep_idx = np.argpartition(err2, keep_n - 1)[:keep_n]
        a_t, b = _solve_affine(x_tgt[keep_idx], y_obs[keep_idx])

    a_mat = a_t.T
    try:
        cond = float(np.linalg.cond(a_mat))
        if not np.isfinite(cond) or cond > 20.0:
            return norm_rgb
        inv_a_t = np.linalg.inv(a_mat).T
    except np.linalg.LinAlgError:
        return norm_rgb

    unmixed = (norm_rgb - b[None, None, :]) @ inv_a_t
    return np.clip(unmixed, -60.0, 315.0)


def _fit_kmeans_centroids(
    unmixed_rgb: NDArray[np.float64],
    ref_rows: NDArray[np.intp],
    ref_cols: NDArray[np.intp],
    ref_idx: NDArray[np.uint8],
    *,
    iterations: int = 4,
    prior_weight: float = 2.0,
    pilot_weight: float = 4.0,
) -> NDArray[np.float64]:
    """Refine 8 canonical centroids in [0, 255]^3 using prior + pilots + EM data clustering."""
    prior = _CANON_RGB_F
    centroids = prior.copy()
    pts = unmixed_rgb.reshape(-1, 3)

    pilot_pts = unmixed_rgb[ref_rows, ref_cols]
    pilot_sums = np.zeros((8, 3), dtype=np.float64)
    pilot_cnts = np.zeros(8, dtype=np.float64)
    for k in range(8):
        mk = ref_idx == k
        if np.any(mk):
            pilot_sums[k] = np.sum(pilot_pts[mk], axis=0) * pilot_weight
            pilot_cnts[k] = float(np.count_nonzero(mk)) * pilot_weight

    for _ in range(iterations):
        diff = pts[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        labels = np.argmin(dist2, axis=-1)
        for k in range(8):
            mask = labels == k
            count = float(np.count_nonzero(mask))
            num = prior_weight * prior[k] + pilot_sums[k]
            den = prior_weight + pilot_cnts[k] + count
            if count > 0:
                num = num + np.sum(pts[mask], axis=0)
            centroids[k] = num / den
    return centroids


def _estimate_psf_and_deblur(
    norm_rgb: NDArray[np.float64], version: int
) -> NDArray[np.float64]:
    """Estimate symmetric optical blur from known function pattern edges and run Wiener deblur."""
    base_cmy, func_mask = build_base_grid(version, hybrid_color_pilots=True)
    n = norm_rgb.shape[0]
    # Use inner 7x7 Finders + Timing + Alignments away from Format Info (known sharp ideal grid)
    known = func_mask.copy()
    from colorqr.format_info import format_info_coords

    c1, c2 = format_info_coords(n)
    for r_f, c_f in c1 + c2:
        known[r_f, c_f] = False
    interior_known = (
        known[1:-1, 1:-1]
        & known[:-2, 1:-1]
        & known[2:, 1:-1]
        & known[1:-1, :-2]
        & known[1:-1, 2:]
        & known[:-2, :-2]
        & known[:-2, 2:]
        & known[2:, :-2]
        & known[2:, 2:]
    )
    if not np.any(interior_known):
        return norm_rgb

    ideal = ((1.0 - base_cmy) * 255.0).astype(np.float64)
    # 5-point axial + diagonal weighted blur model: center = 1 - 5*alpha, axial = alpha each, diag = 0.25*alpha each
    axial = (
        ideal[:-2, 1:-1] + ideal[2:, 1:-1] + ideal[1:-1, :-2] + ideal[1:-1, 2:]
    )
    diag = 0.25 * (
        ideal[:-2, :-2] + ideal[:-2, 2:] + ideal[2:, :-2] + ideal[2:, 2:]
    )
    center = ideal[1:-1, 1:-1]
    diff_term = (axial + diag - 5.0 * center)[interior_known]
    obs_res = (norm_rgb[1:-1, 1:-1] - center)[interior_known]

    denom = float(np.sum(diff_term * diff_term))
    if denom <= 1e-6:
        return norm_rgb
    alpha = float(np.clip(np.sum(diff_term * obs_res) / denom, 0.0, 0.16))
    if alpha < 0.025:
        return norm_rgb

    # Build 3x3 PSF kernel padded to (N, N) for exact edge-replicated Wiener FFT inverse
    pad = 4
    pn = n + 2 * pad
    psf = np.zeros((pn, pn), dtype=np.float64)
    psf[0, 0] = 1.0 - 5.0 * alpha
    psf[0, 1] = alpha
    psf[0, pn - 1] = alpha
    psf[1, 0] = alpha
    psf[pn - 1, 0] = alpha
    diag_w = 0.25 * alpha
    psf[1, 1] = diag_w
    psf[1, pn - 1] = diag_w
    psf[pn - 1, 1] = diag_w
    psf[pn - 1, pn - 1] = diag_w

    fk = np.fft.rfft2(psf)
    gamma = 0.04
    wiener = np.conj(fk) / (np.abs(fk) ** 2 + gamma)

    padded = np.pad(norm_rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(norm_rgb)
    for ch in range(3):
        deconv = np.fft.irfft2(np.fft.rfft2(padded[:, :, ch]) * wiener, s=(pn, pn))
        out[:, :, ch] = deconv[pad : pad + n, pad : pad + n]
    return np.clip(out, -60.0, 315.0)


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


def calibrate_rgb_to_llr(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
    *,
    spatial_interpolation: bool = True,
    deblur_psf: bool = False,
    extra_ref_coords: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.uint8]] | None = None,
) -> CalibratedGridLLR:
    """Calibrate an RGB module grid into 8-color log-likelihoods and CMY bit LLRs."""
    arr = _validate_rgb_grid(rgb_grid)
    n = arr.shape[0]
    version = version_from_size(n)
    corners = _measure_4corner_white_black(arr, version)
    norm_rgb = _normalize_rgb_grid(arr, corners, spatial_interpolation=spatial_interpolation)
    if deblur_psf:
        norm_rgb = _estimate_psf_and_deblur(norm_rgb, version)

    ref_rows, ref_cols, ref_idx = color_pilot_samples(version)
    if extra_ref_coords is not None and extra_ref_coords[0].size > 0:
        ref_rows = np.concatenate([ref_rows, extra_ref_coords[0]])
        ref_cols = np.concatenate([ref_cols, extra_ref_coords[1]])
        ref_idx = np.concatenate([ref_idx, extra_ref_coords[2]])

    unmixed_rgb = _fit_crosstalk_unmixing(norm_rgb, ref_rows, ref_cols, ref_idx)
    centroids = _fit_kmeans_centroids(unmixed_rgb, ref_rows, ref_cols, ref_idx)

    # Estimate per-channel robust noise variance blending known-pilot residuals and cluster MAD
    pts = unmixed_rgb.reshape(-1, 3)
    diff_all = pts[:, None, :] - centroids[None, :, :]
    labels = np.argmin(np.sum(diff_all * diff_all, axis=-1), axis=-1)
    res_data = pts - centroids[labels]
    mad_data = np.median(np.abs(res_data), axis=0)

    res_pilot = unmixed_rgb[ref_rows, ref_cols] - centroids[ref_idx]
    mad_pilot = np.median(np.abs(res_pilot), axis=0)
    sigma_ch = np.clip(1.4826 * np.maximum(mad_data, mad_pilot), 18.0, 115.0)
    var_rgb = sigma_ch * sigma_ch

    diff_grid = unmixed_rgb[:, :, None, :] - centroids[None, None, :, :]
    logp8 = -0.5 * np.sum((diff_grid * diff_grid) / var_rgb[None, None, None, :], axis=-1)

    lp_shifted = logp8 - np.max(logp8, axis=-1, keepdims=True)
    probs = np.exp(lp_shifted)
    llr_cmy = np.empty((n, n, 3), dtype=np.float64)
    for ch in range(3):
        is0 = _CH_MASK0[ch]
        p0 = np.sum(probs[:, :, is0], axis=-1) + 1e-30
        p1 = np.sum(probs[:, :, ~is0], axis=-1) + 1e-30
        llr_cmy[:, :, ch] = np.clip(np.log(p0 / p1), -25.0, 25.0)

    color_indices = np.argmax(logp8, axis=-1)
    cmy_hard = CANONICAL_CMY[color_indices].astype(np.uint8, copy=False)
    return CalibratedGridLLR(
        logp8=logp8,
        llr_cmy=llr_cmy,
        cmy_hard=cmy_hard,
        centroids=centroids,
        var_rgb=var_rgb,
    )


def extract_finder_palettes(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Reconstruct the 8-color reference palettes at TL, TR, and BL corners."""
    arr = _validate_rgb_grid(rgb_grid)
    version = version_from_size(arr.shape[0])
    corners = _measure_4corner_white_black(arr, version)
    norm_rgb = _normalize_rgb_grid(arr, corners, spatial_interpolation=True)
    ref_rows, ref_cols, ref_idx = color_pilot_samples(version)
    unmixed = _fit_crosstalk_unmixing(norm_rgb, ref_rows, ref_cols, ref_idx)
    centroids = _fit_kmeans_centroids(unmixed, ref_rows, ref_cols, ref_idx)

    (w_tl, k_tl), (w_tr, k_tr), (w_bl, k_bl), _ = corners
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
    """Convert an (N, N, 3) RGB module grid into calibrated (N, N, 3) hard CMY bits."""
    return calibrate_rgb_to_llr(
        rgb_grid, spatial_interpolation=spatial_interpolation
    ).cmy_hard
