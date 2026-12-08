"""Grid geometry, function patterns, zigzag bit placement, and per-channel masking."""

from __future__ import annotations

from functools import lru_cache
import numpy as np
from numpy.typing import NDArray

from colorqr.format_info import (
    _FORMAT_MASK,
    AUDIO_FORMAT_MASK,
    encode_format_bits,
    encode_version_bits,
    format_info_coords,
    version_info_coords,
)
from colorqr.spec import (
    AUDIO_CHANNEL_LEVELS,
    AUDIO_PILOT_FLOAT_RGB,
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
    cmy: NDArray[np.uint8], func_mask: NDArray[np.bool_], cr: int, cc: int
) -> None:
    """Draw 5x5 monochrome alignment pattern centered at (cr, cc)."""
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            dist = max(abs(dr), abs(dc))
            val = 1 if dist in (0, 2) else 0
            cmy[cr + dr, cc + dc, :] = val
            func_mask[cr + dr, cc + dc] = True


def build_base_grid(version: int) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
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
        _draw_alignment(cmy, func_mask, cr, cc)

    # Timing patterns (row 6 and col 6, alternating B/W)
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
    cmy, func_mask = build_base_grid(version)
    rgb_float = (1.0 - cmy).astype(np.float64)
    tl, tr, bl = audio_pilot_coords(version)
    for corner_pts in (tl, tr, bl):
        for idx, (r, c) in enumerate(corner_pts):
            rgb_float[r, c] = AUDIO_PILOT_FLOAT_RGB[idx]
            func_mask[r, c] = True
    return cmy, rgb_float, func_mask


@lru_cache(maxsize=40)
def audio_data_module_coords(version: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return (rows, cols) arrays of 6-bit audio module coordinates in zigzag order."""
    _, _, func_mask = build_audio_base_grid(version)
    return _zigzag_coords_from_func_mask(func_mask)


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


def pack_codewords_to_cmy_bits(codewords: bytes, num_data_modules: int) -> NDArray[np.uint8]:
    """Unpack interleaved codewords MSB-first into (num_data_modules, 3) CMY bits."""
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


_AUDIO_LEVEL_SCALES: tuple[int, int, int] = (7, 3, 21)


def pack_codewords_to_audio_levels(
    codewords: bytes, num_audio_modules: int
) -> NDArray[np.uint8]:
    """Unpack RS codewords MSB-first into Gray-coded (R:0..3, G:0..7, B:0..1) levels."""
    cw_arr = np.frombuffer(codewords, dtype=np.uint8)
    bits = np.unpackbits(cw_arr, bitorder="big")
    needed = num_audio_modules * 6
    if bits.size > needed:
        raise ValueError(f"Codewords ({bits.size} bits) exceed {needed} audio module bits")
    if bits.size < needed:
        padded = np.zeros(needed, dtype=np.uint8)
        padded[: bits.size] = bits
        bits = padded
    mat = bits.reshape(num_audio_modules, 6)

    r_g1 = mat[:, 0]
    r_g0 = mat[:, 1]
    r_lvl = (r_g1 << 1) | (r_g1 ^ r_g0)

    g_b2 = mat[:, 2]
    g_b1 = g_b2 ^ mat[:, 3]
    g_b0 = g_b1 ^ mat[:, 4]
    g_lvl = (g_b2 << 2) | (g_b1 << 1) | g_b0

    b_lvl = mat[:, 5]
    return np.stack([r_lvl, g_lvl, b_lvl], axis=-1).astype(np.uint8)


def unpack_audio_levels_to_codewords(
    levels: NDArray[np.uint8], total_codewords: int
) -> bytes:
    """Pack Gray-coded (num_audio_modules, 3) integer levels into RS codewords."""
    r_lvl = levels[:, 0] & 3
    g_lvl = levels[:, 1] & 7
    b_lvl = levels[:, 2] & 1

    r_gray = r_lvl ^ (r_lvl >> 1)
    g_gray = g_lvl ^ (g_lvl >> 1)

    bits = np.empty((levels.shape[0], 6), dtype=np.uint8)
    bits[:, 0] = (r_gray >> 1) & 1
    bits[:, 1] = r_gray & 1
    bits[:, 2] = (g_gray >> 2) & 1
    bits[:, 3] = (g_gray >> 1) & 1
    bits[:, 4] = g_gray & 1
    bits[:, 5] = b_lvl

    flat = bits.reshape(-1)
    needed_bits = total_codewords * 8
    if flat.size < needed_bits:
        raise ValueError(f"Not enough audio bits ({flat.size}) for {total_codewords} codewords")
    return np.packbits(flat[:needed_bits], bitorder="big").tobytes()


def _audio_channel_optical_score(
    level_plane: NDArray[np.uint8],
    ch: int,
    num_levels: int,
    data_region: NDArray[np.bool_],
    h_ok: NDArray[np.bool_],
    v_ok: NDArray[np.bool_],
) -> int:
    max_lvl = num_levels - 1
    p_i = level_plane.astype(np.int64)
    diff_sum = int(
        np.sum(np.abs(p_i[:, 1:][h_ok] - p_i[:, :-1][h_ok]))
        + np.sum(np.abs(p_i[1:, :][v_ok] - p_i[:-1, :][v_ok]))
    )
    edge_cost = diff_sum * _AUDIO_LEVEL_SCALES[ch] * _CHANNEL_WEIGHTS[ch]
    data_count = int(np.count_nonzero(data_region))
    sum_lvl = int(np.sum(p_i[data_region]))
    balance_dev = (abs(2 * sum_lvl - max_lvl * data_count) * 1000) // (2 * max_lvl * data_count)
    luma_ff = 0
    if ch == 1:
        dark_bin = (level_plane < (num_levels // 2)).astype(np.uint8)
        luma_ff = _count_false_finders_1d(dark_bin) + _count_false_finders_1d(dark_bin.T)
    return edge_cost + 10 * balance_dev + 40 * luma_ff


def select_best_audio_masks_and_apply(
    base_rgb_float: NDArray[np.float64],
    base_levels: NDArray[np.uint8],
    func_mask: NDArray[np.bool_],
    ec_level,
    forced_masks: tuple[int, int, int] | None = None,
) -> tuple[NDArray[np.float64], tuple[int, int, int]]:
    """Select best per-channel Gray-polarity mask (0..7) and place AUDIO_FORMAT_MASK info."""
    n = base_rgb_float.shape[0]
    version = (n - 21) // 4 + 1
    patterns = mask_patterns(version)
    data_region = ~func_mask
    h_ok = data_region[:, 1:] & data_region[:, :-1]
    v_ok = data_region[1:, :] & data_region[:-1, :]

    fmt_mask = np.zeros((n, n), dtype=np.bool_)
    c1, c2 = format_info_coords(n)
    for r_f, c_f in c1 + c2:
        fmt_mask[r_f, c_f] = True
    write_mask = data_region | fmt_mask

    out_float = base_rgb_float.copy()
    chosen: list[int] = []

    for ch, num_levels in enumerate(AUDIO_CHANNEL_LEVELS):
        max_lvl = num_levels - 1
        plane_unmasked = base_levels[:, :, ch]
        if forced_masks is not None:
            best_m = forced_masks[ch]
        else:
            best_m = 0
            best_score = 10**18
            for m in range(8):
                cand = plane_unmasked.copy()
                cand_mask = data_region & (patterns[m] == 1)
                cand[cand_mask] = max_lvl - cand[cand_mask]
                place_format_info_channel(
                    cand,
                    ec_level,
                    m,
                    format_mask=AUDIO_FORMAT_MASK,
                    light_val=max_lvl,
                    dark_val=0,
                )
                sc = _audio_channel_optical_score(
                    cand, ch, num_levels, data_region, h_ok, v_ok
                )
                if sc < best_score:
                    best_score = sc
                    best_m = m

        chosen.append(best_m)
        final_lvl = plane_unmasked.copy()
        cand_mask = data_region & (patterns[best_m] == 1)
        final_lvl[cand_mask] = max_lvl - final_lvl[cand_mask]
        place_format_info_channel(
            final_lvl,
            ec_level,
            best_m,
            format_mask=AUDIO_FORMAT_MASK,
            light_val=max_lvl,
            dark_val=0,
        )
        out_float[:, :, ch][write_mask] = final_lvl[write_mask].astype(np.float64) / float(max_lvl)

    return out_float, (chosen[0], chosen[1], chosen[2])
