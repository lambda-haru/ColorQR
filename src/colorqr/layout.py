"""Grid geometry, hybrid color pilots, S-random 3D interleaving, and 128-mask optimization."""

from __future__ import annotations

from functools import lru_cache
import numpy as np
from numpy.typing import NDArray

from colorqr.format_info import (
    _FORMAT_MASK,
    AUDIO_FORMAT_MASK,
    encode_format_bits,
    encode_unified_format_45,
    encode_version_bits,
    format_info_coords,
    version_info_coords,
)
from colorqr.ldpc import SplitMix32
from colorqr.spec import (
    AUDIO_HEADER_MODULE_COUNT,
    AUDIO_PILOT_FLOAT_RGB,
    CANONICAL_CMY,
    alignment_centers,
    audio_pilot_coords,
    grid_size,
)

# Luminance false-finder patterns (1:1:3:1:1 with 4 white modules before or after)
_FALSE_FINDER_PAT1 = np.array([1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0], dtype=np.uint8)
_FALSE_FINDER_PAT2 = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1], dtype=np.uint8)

# Optical vulnerability weights for (C, M, Y): Y (blue luma 11.4%) is weakest
_CHANNEL_WEIGHTS: tuple[int, int, int] = (2, 1, 4)


def _draw_finder(
    cmy: NDArray[np.uint8],
    func_mask: NDArray[np.bool_],
    top: int,
    left: int,
) -> None:
    """Draw pure B/W 7x7 finder pattern and 1-module white separator."""
    n = cmy.shape[0]
    # 1-module white separator covering 8x8 bounding region
    r0 = max(0, top - 1)
    r1 = min(n, top + 8)
    c0 = max(0, left - 1)
    c1 = min(n, left + 8)
    cmy[r0:r1, c0:c1, :] = 0
    func_mask[r0:r1, c0:c1] = True

    # Standard 7x7 B/W finder pattern
    for dr in range(7):
        for dc in range(7):
            is_dark = (
                dr in (0, 6)
                or dc in (0, 6)
                or (2 <= dr <= 4 and 2 <= dc <= 4)
            )
            cmy[top + dr, left + dc, :] = 1 if is_dark else 0


def _draw_alignment(
    cmy: NDArray[np.uint8],
    func_mask: NDArray[np.bool_],
    cr: int,
    cc: int,
    *,
    hybrid_color: bool = True,
) -> None:
    """Draw 5x5 alignment pattern centered at (cr, cc).

    When hybrid_color=True, keeps the central cross (dr==0 or dc==0) and outer
    edge pairs purely B/W while embedding all 8 canonical colors at the four inner
    diagonals (G=255: W,Y,C,G) and four outer corners (G=0: K,R,B,M).
    """
    _inner_diag_colors = {
        (-1, -1): 0,  # White
        (-1, 1): 3,   # Yellow
        (1, -1): 1,   # Cyan
        (1, 1): 5,    # Green
    }
    _outer_corner_colors = {
        (-2, -2): 7,  # Black
        (-2, 2): 6,   # Red
        (2, -2): 4,   # Blue
        (2, 2): 2,    # Magenta
    }
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            dist = max(abs(dr), abs(dc))
            if hybrid_color and (dr, dc) in _inner_diag_colors:
                cmy[cr + dr, cc + dc] = CANONICAL_CMY[_inner_diag_colors[(dr, dc)]]
            elif hybrid_color and (dr, dc) in _outer_corner_colors:
                cmy[cr + dr, cc + dc] = CANONICAL_CMY[_outer_corner_colors[(dr, dc)]]
            else:
                val = 1 if dist in (0, 2) else 0
                cmy[cr + dr, cc + dc, :] = val
            func_mask[cr + dr, cc + dc] = True


def _assign_hybrid_timing(
    cmy: NDArray[np.uint8], func_mask: NDArray[np.bool_], n: int
) -> None:
    """Populate Timing Patterns (row 6, col 6) keeping G strictly alternating 0/255."""
    dark_slots: list[tuple[int, int]] = []
    light_slots: list[tuple[int, int]] = []
    for i in range(8, n - 8):
        if (i % 2) == 0:
            dark_slots.append((6, i))
            dark_slots.append((i, 6))
        else:
            light_slots.append((6, i))
            light_slots.append((i, 6))

    # Even i (M == 1, G == 0): anchor endpoints in pure Black, cycle Red/Blue/Magenta/Black inside
    dark_cycle = (6, 4, 2, 7)
    nd = len(dark_slots)
    for idx, (r, c) in enumerate(dark_slots):
        if idx < 2 or idx == nd - 1 or (nd >= 8 and idx == nd - 2):
            c_idx = 7
        else:
            c_idx = dark_cycle[(idx - 2) % 4]
        cmy[r, c] = CANONICAL_CMY[c_idx]
        func_mask[r, c] = True

    # Odd i (M == 0, G == 255): ensure White anchors + Yellow/Cyan/Green across all V1..40
    nl = len(light_slots)
    light_cycle = (3, 1, 5, 0)
    for idx, (r, c) in enumerate(light_slots):
        if nl == 4:
            c_idx = (0, 3, 1, 5)[idx]
        elif idx < 2 or idx == nl - 1:
            c_idx = 0
        else:
            c_idx = light_cycle[(idx - 2) % 4]
        cmy[r, c] = CANONICAL_CMY[c_idx]
        func_mask[r, c] = True


def build_base_grid(
    version: int, *, hybrid_color_pilots: bool = True
) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """Build function-pattern CMY grid and boolean mask of reserved function modules."""
    n = grid_size(version)
    cmy = np.zeros((n, n, 3), dtype=np.uint8)
    func_mask = np.zeros((n, n), dtype=np.bool_)

    # 3 pure B/W Finder patterns (TL, TR, BL)
    _draw_finder(cmy, func_mask, 0, 0)
    _draw_finder(cmy, func_mask, 0, n - 7)
    _draw_finder(cmy, func_mask, n - 7, 0)

    # Alignment patterns
    for cr, cc in alignment_centers(version):
        _draw_alignment(cmy, func_mask, cr, cc, hybrid_color=hybrid_color_pilots)

    # Timing patterns (row 6 and col 6)
    if hybrid_color_pilots:
        _assign_hybrid_timing(cmy, func_mask, n)
    else:
        for i in range(8, n - 8):
            bit = 1 if (i % 2 == 0) else 0
            cmy[6, i, :] = bit
            cmy[i, 6, :] = bit
            func_mask[6, i] = True
            func_mask[i, 6] = True

    # Dark module at (4*version + 9, 8)
    cmy[4 * version + 9, 8, :] = 1
    func_mask[4 * version + 9, 8] = True

    # Reserve Format Info positions
    f_copy1, f_copy2 = format_info_coords(n)
    for r, c in f_copy1:
        func_mask[r, c] = True
    for r, c in f_copy2:
        func_mask[r, c] = True

    # Version Info (V >= 7, monochrome across all 3 channels)
    if version >= 7:
        v_bits = encode_version_bits(version)
        v_copy1, v_copy2 = version_info_coords(n)
        for i in range(18):
            bit = (v_bits >> i) & 1
            r1, c1 = v_copy1[i]
            r2, c2 = v_copy2[i]
            cmy[r1, c1, :] = bit
            cmy[r2, c2, :] = bit
            func_mask[r1, c1] = True
            func_mask[r2, c2] = True

    return cmy, func_mask


def _zigzag_coords_from_func_mask(
    func_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    n = func_mask.shape[0]
    rows: list[int] = []
    cols: list[int] = []
    col = n - 1
    going_up = True
    while col > 0:
        if col == 6:
            col -= 1
        row_range = range(n - 1, -1, -1) if going_up else range(n)
        for row in row_range:
            if not func_mask[row, col]:
                rows.append(row)
                cols.append(col)
            if not func_mask[row, col - 1]:
                rows.append(row)
                cols.append(col - 1)
        col -= 2
        going_up = not going_up
    return np.array(rows, dtype=np.intp), np.array(cols, dtype=np.intp)


@lru_cache(maxsize=40)
def data_module_coords(version: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return (rows, cols) arrays of data module coordinates in zigzag scan order."""
    _, func_mask = build_base_grid(version)
    return _zigzag_coords_from_func_mask(func_mask)


def build_audio_base_grid(
    version: int,
) -> tuple[NDArray[np.uint8], NDArray[np.float64], NDArray[np.bool_]]:
    """Build (cmy, rgb_float, func_mask) base grid with 48 multi-level pilot patches."""
    cmy, func_mask = build_base_grid(version, hybrid_color_pilots=False)
    rgb_float = (1.0 - cmy).astype(np.float64)
    tl, tr, bl = audio_pilot_coords(version)
    for corner_pts in (tl, tr, bl):
        for idx, (r, c) in enumerate(corner_pts):
            rgb_float[r, c] = AUDIO_PILOT_FLOAT_RGB[idx]
            func_mask[r, c] = True
    return cmy, rgb_float, func_mask


@lru_cache(maxsize=40)
def audio_serpentine_coords(
    version: int,
) -> tuple[
    tuple[NDArray[np.intp], NDArray[np.intp]],
    tuple[
        NDArray[np.intp],
        NDArray[np.intp],
        NDArray[np.bool_],
        NDArray[np.bool_],
        NDArray[np.bool_],
    ],
]:
    """Return left-to-right serpentine column coords split into (header_80, strip_modules).

    `strip_modules` is (rows, cols, is_down, touches_enter_func, touches_exit_func),
    where even columns walk top-to-bottom (`is_down=True`) and odd columns walk
    bottom-to-top (`is_down=False`).
    """
    _, _, func_mask = build_audio_base_grid(version)
    n = func_mask.shape[0]

    avail_r: list[int] = []
    avail_c: list[int] = []
    for c in range(n):
        r_iter = range(n) if (c & 1) == 0 else range(n - 1, -1, -1)
        for r in r_iter:
            if not func_mask[r, c]:
                avail_r.append(r)
                avail_c.append(c)

    hdr_r = np.array(avail_r[:AUDIO_HEADER_MODULE_COUNT], dtype=np.intp)
    hdr_c = np.array(avail_c[:AUDIO_HEADER_MODULE_COUNT], dtype=np.intp)

    occupied = func_mask.copy()
    occupied[hdr_r, hdr_c] = True

    strip_r_list = avail_r[AUDIO_HEADER_MODULE_COUNT:]
    strip_c_list = avail_c[AUDIO_HEADER_MODULE_COUNT:]
    m = len(strip_r_list)
    strip_r = np.array(strip_r_list, dtype=np.intp)
    strip_c = np.array(strip_c_list, dtype=np.intp)
    is_down = (strip_c & 1) == 0

    touches_enter = np.zeros(m, dtype=np.bool_)
    touches_exit = np.zeros(m, dtype=np.bool_)
    for i in range(m):
        r = int(strip_r[i])
        c = int(strip_c[i])
        step = 1 if is_down[i] else -1
        r_prev = r - step
        r_next = r + step
        if r_prev < 0 or r_prev >= n or occupied[r_prev, c]:
            touches_enter[i] = True
        if r_next < 0 or r_next >= n or occupied[r_next, c]:
            touches_exit[i] = True

    return (hdr_r, hdr_c), (strip_r, strip_c, is_down, touches_enter, touches_exit)


def apply_audio_format_info(
    rgb_float: NDArray[np.float64],
    ec_level,
    mask_idx: int = 0,
) -> None:
    """Write BCH(15,5) Format Info with AUDIO_FORMAT_MASK across R, G, B planes (no data mask)."""
    n = rgb_float.shape[0]
    tmp_plane = np.zeros((n, n), dtype=np.uint8)
    place_format_info_channel(
        tmp_plane,
        ec_level,
        mask_idx,
        format_mask=AUDIO_FORMAT_MASK,
        light_val=1,
        dark_val=0,
    )
    c1, c2 = format_info_coords(n)
    for r_f, c_f in c1 + c2:
        val = float(tmp_plane[r_f, c_f])
        rgb_float[r_f, c_f, :] = val


@lru_cache(maxsize=40)
def mask_patterns(version: int) -> NDArray[np.uint8]:
    """Return precomputed 8 custom low-frequency ColorQR masks of shape (8, N, N)."""
    n = grid_size(version)
    r, c = np.indices((n, n), dtype=np.int32)
    patterns = np.empty((8, n, n), dtype=np.uint8)
    patterns[0] = 0
    patterns[1] = 1
    patterns[2] = (((r // 2) + (c // 2)) % 2 == 0).astype(np.uint8)
    patterns[3] = (((r // 2) + (c // 3)) % 2 == 0).astype(np.uint8)
    patterns[4] = (((r // 3) + (c // 2)) % 2 == 0).astype(np.uint8)
    patterns[5] = (((r // 4) + (c // 4)) % 2 == 0).astype(np.uint8)
    patterns[6] = ((r // 2) % 2 == 0).astype(np.uint8)
    patterns[7] = ((c // 2) % 2 == 0).astype(np.uint8)
    return patterns


def place_format_info_channel(
    plane: NDArray[np.uint8],
    ec_level,
    mask_idx: int,
    *,
    format_mask: int = _FORMAT_MASK,
    light_val: int = 0,
    dark_val: int = 1,
) -> None:
    """Write 15-bit BCH format info into both format info regions of a single channel plane."""
    n = plane.shape[0]
    code15 = encode_format_bits(ec_level, mask_idx, format_mask=format_mask)
    copy1, copy2 = format_info_coords(n)
    for idx in range(15):
        bit = (code15 >> (14 - idx)) & 1
        val = dark_val if bit else light_val
        r1, c1 = copy1[idx]
        r2, c2 = copy2[idx]
        plane[r1, c1] = val
        plane[r2, c2] = val


def read_format_info_samples(
    cmy: NDArray[np.uint8],
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Extract ((c1, c2), (m1, m2), (y1, y2)) 15-bit format integers from CMY grid."""
    n = cmy.shape[0]
    copy1, copy2 = format_info_coords(n)
    out: list[tuple[int, int]] = []
    for ch in range(3):
        v1 = 0
        v2 = 0
        for (r1, c1), (r2, c2) in zip(copy1, copy2):
            v1 = (v1 << 1) | int(cmy[r1, c1, ch] & 1)
            v2 = (v2 << 1) | int(cmy[r2, c2, ch] & 1)
        out.append((v1, v2))
    return (out[0], out[1], out[2])


def read_version_info_samples(cmy: NDArray[np.uint8]) -> list[int]:
    """Extract 6 18-bit version info integers (2 locations x 3 channels)."""
    n = cmy.shape[0]
    copy1, copy2 = version_info_coords(n)
    samples: list[int] = []
    for ch in range(3):
        v1 = 0
        v2 = 0
        for i in range(18):
            r1, c1 = copy1[i]
            r2, c2 = copy2[i]
            v1 |= (int(cmy[r1, c1, ch]) & 1) << i
            v2 |= (int(cmy[r2, c2, ch]) & 1) << i
        samples.append(v1)
        samples.append(v2)
    return samples


def _long_runs_1d(plane: NDArray[np.uint8], data_region: NDArray[np.bool_]) -> int:
    """Penalize runs of >= 6 identical bits inside data_region along axis 1."""
    n = plane.shape[0]
    padded = np.full((n, plane.shape[1] + 1), 2, dtype=np.uint8)
    padded[:, :-1] = np.where(data_region, plane, 2)
    flat = padded.ravel()
    diff_idx = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.empty(diff_idx.size + 2, dtype=np.intp)
    boundaries[0] = 0
    boundaries[1:-1] = diff_idx
    boundaries[-1] = flat.size
    runs = np.diff(boundaries)
    run_vals = flat[boundaries[:-1]]
    mask = (runs >= 6) & (run_vals != 2)
    if not np.any(mask):
        return 0
    return int(np.sum(runs[mask] - 5))


def _count_false_finders_1d(plane: NDArray[np.uint8]) -> int:
    """Count occurrences of 10111010000 or 00001011101 along axis 1."""
    if plane.shape[1] < 11:
        return 0
    windows = np.lib.stride_tricks.sliding_window_view(plane, 11, axis=1)
    m1 = np.all(windows == _FALSE_FINDER_PAT1, axis=-1)
    m2 = np.all(windows == _FALSE_FINDER_PAT2, axis=-1)
    return int(np.count_nonzero(m1)) + int(np.count_nonzero(m2))


def _single_channel_score(
    plane: NDArray[np.uint8],
    ch: int,
    data_region: NDArray[np.bool_],
    h_ok: NDArray[np.bool_],
    v_ok: NDArray[np.bool_],
    inner_ok: NDArray[np.bool_],
) -> int:
    """Compute weighted single-channel optical penalty for channel ch (0=C, 1=M, 2=Y)."""
    edge_flips = int(
        np.count_nonzero((plane[:, 1:] != plane[:, :-1]) & h_ok)
        + np.count_nonzero((plane[1:, :] != plane[:-1, :]) & v_ok)
    )
    center = plane[1:-1, 1:-1]
    diff4 = (
        (center != plane[:-2, 1:-1]).astype(np.uint8)
        + (center != plane[2:, 1:-1]).astype(np.uint8)
        + (center != plane[1:-1, :-2]).astype(np.uint8)
        + (center != plane[1:-1, 2:]).astype(np.uint8)
    )
    isolated_spikes = int(
        np.count_nonzero((diff4 >= 3) & inner_ok)
        + 2 * np.count_nonzero((diff4 == 4) & inner_ok)
    )
    long_runs = _long_runs_1d(plane, data_region) + _long_runs_1d(
        plane.T, data_region.T
    )
    balance_dev = int(abs(float(np.mean(plane[data_region])) - 0.5) * 1000)
    # In the 8-color MCY palette, luminance < 128 is mathematically identical to M == 1.
    luma_ff = (
        _count_false_finders_1d(plane) + _count_false_finders_1d(plane.T)
        if ch == 1
        else 0
    )
    return (
        _CHANNEL_WEIGHTS[ch] * (edge_flips + 3 * isolated_spikes + 2 * long_runs)
        + 10 * balance_dev
        + 40 * luma_ff
    )


def evaluate_color_optical_penalty(
    cmy: NDArray[np.uint8], func_mask: NDArray[np.bool_]
) -> int:
    """Evaluate the 3-channel joint color-optical penalty on a complete (N, N, 3) grid."""
    data_region = ~func_mask
    h_ok = data_region[:, 1:] & data_region[:, :-1]
    v_ok = data_region[1:, :] & data_region[:-1, :]
    inner_ok = data_region[1:-1, 1:-1]

    score = 0
    for ch in range(3):
        score += _single_channel_score(
            cmy[:, :, ch], ch, data_region, h_ok, v_ok, inner_ok
        )

    pc, pm, py = cmy[:, :, 0], cmy[:, :, 1], cmy[:, :, 2]
    dc_h = pc[:, 1:][h_ok] != pc[:, :-1][h_ok]
    dm_h = pm[:, 1:][h_ok] != pm[:, :-1][h_ok]
    dy_h = py[:, 1:][h_ok] != py[:, :-1][h_ok]
    dc_v = pc[1:, :][v_ok] != pc[:-1, :][v_ok]
    dm_v = pm[1:, :][v_ok] != pm[:-1, :][v_ok]
    dy_v = py[1:, :][v_ok] != py[:-1, :][v_ok]

    h3 = int(np.count_nonzero(dc_h & dm_h & dy_h) + np.count_nonzero(dc_v & dm_v & dy_v))

    cm00_h = (pc[:, 1:][h_ok] == 0) & (pc[:, :-1][h_ok] == 0) & (pm[:, 1:][h_ok] == 0) & (pm[:, :-1][h_ok] == 0)
    cm00_v = (pc[1:, :][v_ok] == 0) & (pc[:-1, :][v_ok] == 0) & (pm[1:, :][v_ok] == 0) & (pm[:-1, :][v_ok] == 0)
    wy = int(np.count_nonzero(cm00_h & dy_h) + np.count_nonzero(cm00_v & dy_v))

    cm11_h = (pc[:, 1:][h_ok] == 1) & (pc[:, :-1][h_ok] == 1) & (pm[:, 1:][h_ok] == 1) & (pm[:, :-1][h_ok] == 1)
    cm11_v = (pc[1:, :][v_ok] == 1) & (pc[:-1, :][v_ok] == 1) & (pm[1:, :][v_ok] == 1) & (pm[:-1, :][v_ok] == 1)
    bk = int(np.count_nonzero(cm11_h & dy_h) + np.count_nonzero(cm11_v & dy_v))

    return score + 4 * h3 + 4 * wy + 2 * bk


@lru_cache(maxsize=40)
def color_pilot_samples(
    version: int,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.uint8]]:
    """Return (rows, cols, color_idx) of known canonical reference modules (excl. format info)."""
    cmy, func_mask = build_base_grid(version, hybrid_color_pilots=True)
    n = cmy.shape[0]
    ref_mask = np.zeros((n, n), dtype=np.bool_)

    # Finder inner 5x5 rings and 3x3 cores (shielded from unknown neighbor data bleed)
    for top, left in ((0, 0), (0, n - 7), (n - 7, 0)):
        ref_mask[top + 1 : top + 6, left + 1 : left + 6] = True

    # Hybrid Timing patterns
    for i in range(8, n - 8):
        ref_mask[6, i] = True
        ref_mask[i, 6] = True

    # All 5x5 Alignment patterns (including BR & interior 8-color swatches)
    for cr, cc in alignment_centers(version):
        ref_mask[cr - 2 : cr + 3, cc - 2 : cc + 3] = True

    # Dark module & Version Info (V >= 7)
    ref_mask[4 * version + 9, 8] = True
    if version >= 7:
        v1, v2 = version_info_coords(n)
        for r_v, c_v in v1 + v2:
            ref_mask[r_v, c_v] = True

    ref_mask &= func_mask
    rows, cols = np.nonzero(ref_mask)
    cmy_vals = cmy[rows, cols]
    c_idx = (cmy_vals[:, 0] << 2) | (cmy_vals[:, 1] << 1) | cmy_vals[:, 2]
    # Note: CANONICAL_CMY ordering is [0:W(000), 1:C(100), 2:M(010), 3:Y(001), 4:B(110), 5:G(101), 6:R(011), 7:K(111)]
    _cmy_bits_to_idx = np.array([0, 3, 2, 6, 1, 5, 4, 7], dtype=np.uint8)
    return rows, cols, _cmy_bits_to_idx[c_idx]


@lru_cache(maxsize=40)
def s_random_interleave_3d(
    version: int, num_tx_px: int
) -> tuple[NDArray[np.intp], NDArray[np.uint8]]:
    """Deterministic S-random 3D permutation mapping tx_bit -> (px_idx * 3 + ch)."""
    data_rows, data_cols = data_module_coords(version)
    if num_tx_px > data_rows.size:
        raise ValueError(f"num_tx_px={num_tx_px} exceeds {data_rows.size} modules")
    n = grid_size(version)
    rows_l = data_rows[:num_tx_px].tolist()
    cols_l = data_cols[:num_tx_px].tolist()

    win = min(6, max(1, num_tx_px // 4))
    min_manh = max(2, min(8, n // 4))
    tries = 4 if num_tx_px > 4000 else 10

    ch_perms: list[list[int]] = []
    for ch in range(3):
        rng = SplitMix32((0x494E5433 ^ (version << 8) ^ ch) & 0xFFFFFFFF)
        perm = list(range(num_tx_px))
        for i in range(num_tx_px):
            rem = num_tx_px - i
            j = i + rng.randbelow(rem)
            if rem > 20:
                start_k = max(0, i - win)
                for _ in range(tries):
                    cand = perm[j]
                    rc = rows_l[cand]
                    cc = cols_l[cand]
                    ok = True
                    for k in range(start_k, i):
                        pk = perm[k]
                        if abs(rc - rows_l[pk]) + abs(cc - cols_l[pk]) < min_manh:
                            ok = False
                            break
                    if ok:
                        break
                    j = i + rng.randbelow(rem)
            perm[i], perm[j] = perm[j], perm[i]
        ch_perms.append(perm)

    n_tx = num_tx_px * 3
    tx_to_slot = np.empty(n_tx, dtype=np.intp)
    tx_channels = np.empty(n_tx, dtype=np.uint8)
    for ch in range(3):
        p_arr = np.array(ch_perms[ch], dtype=np.intp)
        tx_to_slot[ch::3] = p_arr * 3 + ch
        tx_channels[ch::3] = ch
    return tx_to_slot, tx_channels


def place_unified_format_info(
    cmy: NDArray[np.uint8], ec_level, mask_id: int
) -> None:
    """Write unified 45-bit Format Info identically into both regions (90 bits total)."""
    n = cmy.shape[0]
    c45 = encode_unified_format_45(ec_level, mask_id)
    copy1, copy2 = format_info_coords(n)
    for idx in range(15):
        r1, c1 = copy1[idx]
        r2, c2 = copy2[idx]
        for ch in range(3):
            bit_pos = idx * 3 + ch
            val = (c45 >> (44 - bit_pos)) & 1
            cmy[r1, c1, ch] = val
            cmy[r2, c2, ch] = val


def read_unified_format_binary(cmy: NDArray[np.uint8]) -> tuple[int, int]:
    """Read two packed 45-bit Format Info integers (copy1_45, copy2_45) from CMY grid."""
    n = cmy.shape[0]
    copy1, copy2 = format_info_coords(n)
    v1 = 0
    v2 = 0
    for r1, c1 in copy1:
        for ch in range(3):
            v1 = (v1 << 1) | int(cmy[r1, c1, ch] & 1)
    for r2, c2 in copy2:
        for ch in range(3):
            v2 = (v2 << 1) | int(cmy[r2, c2, ch] & 1)
    return v1, v2


def read_unified_format_llr(llr_cmy_grid: NDArray[np.float64]) -> NDArray[np.float64]:
    """Extract 90 bit LLRs for unified Format Info from an (N, N, 3) LLR grid."""
    n = llr_cmy_grid.shape[0]
    copy1, copy2 = format_info_coords(n)
    llr90 = np.empty(90, dtype=np.float64)
    pos = 0
    for r1, c1 in copy1:
        llr90[pos : pos + 3] = llr_cmy_grid[r1, c1]
        pos += 3
    for r2, c2 in copy2:
        llr90[pos : pos + 3] = llr_cmy_grid[r2, c2]
        pos += 3
    return llr90


@lru_cache(maxsize=40)
def mask_patterns_128(version: int) -> NDArray[np.uint8]:
    """Build 128 deterministic unified masks (N, N, 3) = 8 (2x2 whitener bases) x 16 low-freq combos."""
    n = grid_size(version)
    lf_pats = mask_patterns(version)  # (8, N, N)
    # 16 curated 3-channel combinations using distinct spatial frequencies
    _lf_triples: tuple[tuple[int, int, int], ...] = (
        (0, 0, 0),
        (2, 3, 4),
        (3, 4, 2),
        (4, 2, 5),
        (5, 6, 7),
        (6, 7, 3),
        (7, 5, 6),
        (2, 6, 3),
        (3, 7, 4),
        (4, 5, 7),
        (5, 2, 6),
        (6, 3, 2),
        (7, 4, 5),
        (1, 2, 3),
        (2, 1, 4),
        (3, 4, 1),
    )

    tile_h = (n + 1) // 2
    tile_w = (n + 1) // 2
    r_idx = np.arange(n, dtype=np.intp)[:, None] // 2
    c_idx = np.arange(n, dtype=np.intp)[None, :] // 2

    bases = np.empty((8, n, n, 3), dtype=np.uint8)
    for seed_idx in range(8):
        rng = SplitMix32((0x4D534B32 ^ (version << 8) ^ seed_idx) & 0xFFFFFFFF)
        tile_bits = np.empty((tile_h, tile_w, 3), dtype=np.uint8)
        for tr in range(tile_h):
            for tc in range(tile_w):
                v = rng.next_u32()
                tile_bits[tr, tc, 0] = v & 1
                tile_bits[tr, tc, 1] = (v >> 1) & 1
                tile_bits[tr, tc, 2] = (v >> 2) & 1
        bases[seed_idx] = tile_bits[r_idx, c_idx]

    out = np.empty((128, n, n, 3), dtype=np.uint8)
    for s_idx in range(8):
        b = bases[s_idx]
        for l_idx, (mc, mm, my) in enumerate(_lf_triples):
            m = s_idx * 16 + l_idx
            out[m, :, :, 0] = b[:, :, 0] ^ lf_pats[mc]
            out[m, :, :, 1] = b[:, :, 1] ^ lf_pats[mm]
            out[m, :, :, 2] = b[:, :, 2] ^ lf_pats[my]
    return out


def select_best_mask_and_apply(
    base_cmy: NDArray[np.uint8],
    func_mask: NDArray[np.bool_],
    ec_level,
    forced_mask_id: int | None = None,
) -> tuple[NDArray[np.uint8], int]:
    """Select optimal unified mask_id in 0..127 (8-color uniformity + crosstalk avoidance) and apply."""
    n = base_cmy.shape[0]
    version = (n - 21) // 4 + 1
    pats128 = mask_patterns_128(version)
    data_region = ~func_mask

    if forced_mask_id is not None:
        if not (0 <= forced_mask_id <= 127):
            raise ValueError(f"mask_id must be in 0..127, got {forced_mask_id}")
        out = base_cmy.copy()
        out[data_region] ^= pats128[forced_mask_id][data_region]
        place_unified_format_info(out, ec_level, forced_mask_id)
        return out, forced_mask_id

    data_idx = np.flatnonzero(data_region)
    h_ok = data_region[:, 1:] & data_region[:, :-1]
    v_ok = data_region[1:, :] & data_region[:-1, :]
    hr, hc = np.nonzero(h_ok)
    h1 = hr * n + hc
    vr, vc = np.nonzero(v_ok)
    v1 = vr * n + vc
    p1 = np.concatenate([h1, v1])
    p2 = np.concatenate([h1 + 1, v1 + n])

    base_c = ((base_cmy[:, :, 0] << 2) | (base_cmy[:, :, 1] << 1) | base_cmy[:, :, 2]).ravel()
    base_d = base_c[data_idx]
    base_p1 = base_c[p1]
    base_p2 = base_c[p2]

    pats_c = (pats128[:, :, :, 0] << 2) | (pats128[:, :, :, 1] << 1) | pats128[:, :, :, 2]
    ideal_count = data_idx.size * 0.125

    best_score = 10**18
    best_mask_id = 0
    cand_m_planes: list[NDArray[np.uint8]] = []

    scores = np.empty(128, dtype=np.int64)
    for m in range(128):
        pf = pats_c[m].ravel()
        cols = base_d ^ pf[data_idx]
        hist = np.bincount(cols, minlength=8)
        hist_pen = int(np.sum((hist - ideal_count) ** 2)) // 8

        c1 = base_p1 ^ pf[p1]
        c2 = base_p2 ^ pf[p2]
        xd = c1 ^ c2
        h3 = int(np.count_nonzero(xd == 7))
        h2 = int(np.count_nonzero((xd == 3) | (xd == 5) | (xd == 6)))
        wy = int(np.count_nonzero((xd == 1) & (((c1 & c2) & 6) == 0)))
        bk = int(np.count_nonzero((xd == 1) & (((c1 & c2) & 6) == 6)))
        m_flips = int(np.count_nonzero((xd >> 1) & 1))

        scores[m] = 8 * h3 + 3 * h2 + 6 * wy + 3 * bk + m_flips + 2 * hist_pen

    # Refine top-16 candidates with M-channel false-finder and long-run penalties
    top_k = np.argsort(scores, kind="stable")[:16]
    m_base = base_cmy[:, :, 1]
    for m_np in top_k:
        m = int(m_np)
        m_plane = m_base.copy()
        m_plane[data_region] ^= pats128[m, :, :, 1][data_region]
        luma_ff = _count_false_finders_1d(m_plane) + _count_false_finders_1d(m_plane.T)
        long_r = _long_runs_1d(m_plane, data_region) + _long_runs_1d(m_plane.T, data_region.T)
        total = int(scores[m]) + 40 * luma_ff + 8 * long_r
        if total < best_score:
            best_score = total
            best_mask_id = m

    out = base_cmy.copy()
    out[data_region] ^= pats128[best_mask_id][data_region]
    place_unified_format_info(out, ec_level, best_mask_id)
    return out, best_mask_id


def pack_codewords_to_cmy_bits(codewords: bytes, num_data_modules: int) -> NDArray[np.uint8]:
    """Unpack interleaved codewords MSB-first into (num_data_modules, 3) CMY bits (Audio header helper)."""
    cw_arr = np.frombuffer(codewords, dtype=np.uint8)
    bits = np.unpackbits(cw_arr, bitorder="big")
    needed = num_data_modules * 3
    if bits.size > needed:
        raise ValueError(f"Codewords ({bits.size} bits) exceed {needed} module bits")
    if bits.size < needed:
        padded = np.zeros(needed, dtype=np.uint8)
        padded[: bits.size] = bits
        bits = padded
    return bits.reshape(num_data_modules, 3)


def unpack_cmy_bits_to_codewords(cmy_bits: NDArray[np.uint8], total_codewords: int) -> bytes:
    """Pack (num_data_modules, 3) CMY bits MSB-first into total_codewords bytes."""
    flat = cmy_bits.reshape(-1)
    needed_bits = total_codewords * 8
    if flat.size < needed_bits:
        raise ValueError(f"Not enough bits ({flat.size}) for {total_codewords} codewords")
    packed = np.packbits(flat[:needed_bits], bitorder="big")
    return packed.tobytes()


def select_best_masks_and_apply(
    base_cmy: NDArray[np.uint8],
    func_mask: NDArray[np.bool_],
    ec_level,
    forced_masks: tuple[int, int, int] | None = None,
) -> tuple[NDArray[np.uint8], tuple[int, int, int]]:
    """Select optimal (mask_C, mask_M, mask_Y) jointly across 512 candidates and apply."""
    n = base_cmy.shape[0]
    version = (n - 21) // 4 + 1
    patterns = mask_patterns(version)
    data_region = ~func_mask

    if forced_masks is not None:
        out = base_cmy.copy()
        for ch, m in enumerate(forced_masks):
            plane = out[:, :, ch]
            plane[data_region] ^= patterns[m][data_region]
            place_format_info_channel(plane, ec_level, m)
        return out, forced_masks

    h_ok = data_region[:, 1:] & data_region[:, :-1]
    v_ok = data_region[1:, :] & data_region[:-1, :]
    inner_ok = data_region[1:-1, 1:-1]

    planes = np.empty((3, 8, n, n), dtype=np.uint8)
    ch_scores = np.empty((3, 8), dtype=np.int64)
    # Packed 1D edge-flip bool vectors along valid data-region edges (h_ok + v_ok)
    d_edges: list[list[NDArray[np.bool_]]] = [[], [], []]
    c_zero_edges: list[NDArray[np.bool_]] = []
    c_one_edges: list[NDArray[np.bool_]] = []
    m_zero_edges: list[NDArray[np.bool_]] = []
    m_one_edges: list[NDArray[np.bool_]] = []

    for ch in range(3):
        plane_unmasked = base_cmy[:, :, ch]
        for m in range(8):
            cand = plane_unmasked.copy()
            cand[data_region] ^= patterns[m][data_region]
            place_format_info_channel(cand, ec_level, m)
            planes[ch, m] = cand
            ch_scores[ch, m] = _single_channel_score(
                cand, ch, data_region, h_ok, v_ok, inner_ok
            )
            dh = cand[:, 1:][h_ok] != cand[:, :-1][h_ok]
            dv = cand[1:, :][v_ok] != cand[:-1, :][v_ok]
            d_edges[ch].append(np.concatenate([dh, dv]))
            if ch == 0:
                zh = (cand[:, 1:][h_ok] == 0) & (cand[:, :-1][h_ok] == 0)
                zv = (cand[1:, :][v_ok] == 0) & (cand[:-1, :][v_ok] == 0)
                c_zero_edges.append(np.concatenate([zh, zv]))
                oh = (cand[:, 1:][h_ok] == 1) & (cand[:, :-1][h_ok] == 1)
                ov = (cand[1:, :][v_ok] == 1) & (cand[:-1, :][v_ok] == 1)
                c_one_edges.append(np.concatenate([oh, ov]))
            elif ch == 1:
                zh = (cand[:, 1:][h_ok] == 0) & (cand[:, :-1][h_ok] == 0)
                zv = (cand[1:, :][v_ok] == 0) & (cand[:-1, :][v_ok] == 0)
                m_zero_edges.append(np.concatenate([zh, zv]))
                oh = (cand[:, 1:][h_ok] == 1) & (cand[:, :-1][h_ok] == 1)
                ov = (cand[1:, :][v_ok] == 1) & (cand[:-1, :][v_ok] == 1)
                m_one_edges.append(np.concatenate([oh, ov]))

    best_score = 10**18
    best_masks = (0, 0, 0)
    dy_list = d_edges[2]

    for mc in range(8):
        dc = d_edges[0][mc]
        cz = c_zero_edges[mc]
        co = c_one_edges[mc]
        sc_c = int(ch_scores[0, mc])
        for mm in range(8):
            dcm = dc & d_edges[1][mm]
            cm00 = cz & m_zero_edges[mm]
            cm11 = co & m_one_edges[mm]
            sc_cm = sc_c + int(ch_scores[1, mm])
            for my in range(8):
                dy = dy_list[my]
                h3 = int(np.count_nonzero(dcm & dy))
                wy = int(np.count_nonzero(cm00 & dy))
                bk = int(np.count_nonzero(cm11 & dy))
                total = sc_cm + int(ch_scores[2, my]) + 4 * h3 + 4 * wy + 2 * bk
                if total < best_score:
                    best_score = total
                    best_masks = (mc, mm, my)

    out = np.stack(
        [
            planes[0, best_masks[0]],
            planes[1, best_masks[1]],
            planes[2, best_masks[2]],
        ],
        axis=-1,
    )
    return out, best_masks
