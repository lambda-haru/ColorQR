"""BCH(15,5) Audio Format Info, Unified (45,9)x2 ColorQR Format Info, and Version Info."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from colorqr.types import ECLevel, FormatError

# ISO/IEC 18004 EC level 2-bit codes
EC_TO_BITS: dict[ECLevel, int] = {
    ECLevel.L: 0b01,
    ECLevel.M: 0b00,
    ECLevel.Q: 0b11,
    ECLevel.H: 0b10,
}
_BITS_TO_EC: dict[int, ECLevel] = {v: k for k, v in EC_TO_BITS.items()}

_FORMAT_POLY = 0x537
_FORMAT_MASK = 0x5412
AUDIO_FORMAT_MASK = 0x2B2A  # Balanced coset for Continuous Audio ColorQR

# Optimized systematic (45, 9) linear code generators (d_min = 17 per 45b copy, 34 over 90b)
# Encodes data9 = (EC_TO_BITS[ec] << 7) | mask_id (mask_id in 0..127).
_UNIFIED_FORMAT_GEN45: tuple[int, ...] = (
    0x100A882E627B,
    0x0809C104FB19,
    0x0403356CBF2B,
    0x020DC47C90F4,
    0x0103B61467E8,
    0x008A2FF0027C,
    0x0044A7B6BE79,
    0x0028E0F76D3F,
    0x00103CA3C475,
)
_UNIFIED_FORMAT_MASK45 = 0x0370CFC13955

_VERSION_POLY = 0x1F25


def encode_format_bits(
    ec_level: ECLevel,
    mask_idx: int,
    *,
    format_mask: int = _FORMAT_MASK,
) -> int:
    """Encode (ec_level, mask_idx in 0..7) into 15-bit BCH(15,5) integer."""
    if not (0 <= mask_idx <= 7):
        raise ValueError(f"Mask index must be in 0..7, got {mask_idx}")
    data5 = (EC_TO_BITS[ec_level] << 3) | mask_idx
    rem = data5 << 10
    for bit in range(14, 9, -1):
        if (rem >> bit) & 1:
            rem ^= _FORMAT_POLY << (bit - 10)
    return ((data5 << 10) | rem) ^ format_mask


_FORMAT_TABLE: dict[ECLevel, tuple[int, ...]] = {
    ec: tuple(encode_format_bits(ec, m, format_mask=_FORMAT_MASK) for m in range(8))
    for ec in ECLevel
}
_AUDIO_FORMAT_TABLE: dict[ECLevel, tuple[int, ...]] = {
    ec: tuple(encode_format_bits(ec, m, format_mask=AUDIO_FORMAT_MASK) for m in range(8))
    for ec in ECLevel
}


def decode_format_info_channels(
    channel_pairs: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    *,
    format_mask: int = _FORMAT_MASK,
) -> tuple[ECLevel, tuple[int, int, int], int]:
    """Jointly decode Format Info across C, M, Y channels (2x15 bits each)."""
    if format_mask == _FORMAT_MASK:
        table = _FORMAT_TABLE
    elif format_mask == AUDIO_FORMAT_MASK:
        table = _AUDIO_FORMAT_TABLE
    else:
        table = {
            ec: tuple(encode_format_bits(ec, m, format_mask=format_mask) for m in range(8))
            for ec in ECLevel
        }

    best_ec: ECLevel | None = None
    best_masks: tuple[int, int, int] = (0, 0, 0)
    best_total_dist = 999
    best_max_ch_dist = 999

    for ec, codes in table.items():
        ch_masks: list[int] = []
        ch_dists: list[int] = []
        for copy1, copy2 in channel_pairs:
            min_d = 999
            min_m = 0
            for m, code in enumerate(codes):
                d = (copy1 ^ code).bit_count() + (copy2 ^ code).bit_count()
                if d < min_d:
                    min_d = d
                    min_m = m
            ch_masks.append(min_m)
            ch_dists.append(min_d)

        total_d = sum(ch_dists)
        max_ch_d = max(ch_dists)
        if (total_d < best_total_dist) or (
            total_d == best_total_dist and max_ch_d < best_max_ch_dist
        ):
            best_ec = ec
            best_masks = (ch_masks[0], ch_masks[1], ch_masks[2])
            best_total_dist = total_d
            best_max_ch_dist = max_ch_d

    # BCH(15,5) has d_min = 7 -> 2 copies have d_min = 14 -> max 6 correctable bits/channel.
    if best_ec is None or best_max_ch_dist > 6:
        raise FormatError(
            f"Unable to decode format info reliably (worst channel bit distance={best_max_ch_dist})"
        )

    return best_ec, best_masks, best_total_dist


def encode_unified_format_45(ec_level: ECLevel, mask_id: int) -> int:
    """Encode (ec_level, mask_id in 0..127) into 45-bit high-distance codeword."""
    if not (0 <= mask_id <= 127):
        raise ValueError(f"mask_id must be in 0..127, got {mask_id}")
    data9 = (EC_TO_BITS[ec_level] << 7) | mask_id
    c45 = _UNIFIED_FORMAT_MASK45
    for b in range(9):
        if (data9 >> b) & 1:
            c45 ^= _UNIFIED_FORMAT_GEN45[b]
    return c45


def _build_unified_table() -> tuple[tuple[int, ...], NDArray[np.float64]]:
    codes: list[int] = []
    signs = np.empty((512, 45), dtype=np.float64)
    for data9 in range(512):
        c45 = _UNIFIED_FORMAT_MASK45
        for b in range(9):
            if (data9 >> b) & 1:
                c45 ^= _UNIFIED_FORMAT_GEN45[b]
        codes.append(c45)
        for bit_pos in range(45):
            bit = (c45 >> (44 - bit_pos)) & 1
            signs[data9, bit_pos] = -1.0 if bit else 1.0
    return tuple(codes), signs


_UNIFIED_CODES45, _UNIFIED_SIGNS45 = _build_unified_table()


def decode_unified_format_llr(
    llr90: NDArray[np.float64],
    *,
    hard_mode: bool = False,
) -> tuple[ECLevel, int, int]:
    """Decode unified 90-bit Format Info using soft Maximum Likelihood over 512 codewords."""
    if llr90.size != 90:
        raise FormatError(f"Expected 90 Format Info LLRs, got {llr90.size}")

    clipped = np.clip(llr90, -12.0, 12.0)
    energy = float(np.sum(np.abs(clipped)))
    combined45 = clipped[:45] + clipped[45:]
    scores = _UNIFIED_SIGNS45 @ combined45

    order = np.argsort(scores)
    best_idx = int(order[-1])
    best_score = float(scores[best_idx])
    second_score = float(scores[int(order[-2])])

    hard_bits = (llr90 < 0.0).astype(np.float64)
    best_bits = (1.0 - _UNIFIED_SIGNS45[best_idx]) * 0.5
    bit_errs = int(np.count_nonzero(hard_bits[:45] != best_bits)) + int(
        np.count_nonzero(hard_bits[45:] != best_bits)
    )

    if hard_mode:
        # d_min = 34 across 90 bits -> up to 16 unconditionally unique; allow 17..18 if strict gap
        if bit_errs > 18 or (bit_errs >= 17 and (best_score - second_score) < 6.0):
            raise FormatError(
                f"Unable to decode unified format info reliably (bit_errors={bit_errs})"
            )
    else:
        norm_score = best_score / max(energy, 1e-9)
        norm_margin = (best_score - second_score) / max(energy, 1e-9)
        if energy < 4.0 or bit_errs > 27 or norm_score < 0.40 or norm_margin < 0.05:
            raise FormatError(
                f"Unable to decode unified format info reliably (soft bit_errors={bit_errs}, norm={norm_score:.2f})"
            )

    ec_bits = (best_idx >> 7) & 0b11
    mask_id = best_idx & 0x7F
    return _BITS_TO_EC[ec_bits], mask_id, bit_errs


def decode_unified_format_binary(copy1_45: int, copy2_45: int) -> tuple[ECLevel, int, int]:
    """Decode unified 90-bit Format Info from two packed 45-bit integer copies."""
    llr = np.empty(90, dtype=np.float64)
    for i in range(45):
        shift = 44 - i
        llr[i] = -1.0 if ((copy1_45 >> shift) & 1) else 1.0
        llr[45 + i] = -1.0 if ((copy2_45 >> shift) & 1) else 1.0
    return decode_unified_format_llr(llr, hard_mode=True)


def try_decode_audio_format_samples(
    channel_pairs: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> tuple[ECLevel, tuple[int, int, int], int] | None:
    """Return Audio format decode if samples match AUDIO_FORMAT_MASK closely, else None."""
    try:
        ec, masks, total_dist = decode_format_info_channels(
            channel_pairs, format_mask=AUDIO_FORMAT_MASK
        )
    except FormatError:
        return None
    if masks != (0, 0, 0) and total_dist > 8:
        return None
    # Verify closer to Audio than Unified Standard 90-bit format
    copy1_45 = 0
    copy2_45 = 0
    for idx in range(15):
        shift = 14 - idx
        c1 = ((channel_pairs[0][0] >> shift) & 1) << 2 | ((channel_pairs[1][0] >> shift) & 1) << 1 | ((channel_pairs[2][0] >> shift) & 1)
        c2 = ((channel_pairs[0][1] >> shift) & 1) << 2 | ((channel_pairs[1][1] >> shift) & 1) << 1 | ((channel_pairs[2][1] >> shift) & 1)
        copy1_45 = (copy1_45 << 3) | c1
        copy2_45 = (copy2_45 << 3) | c2
    try:
        _, _, std_dist = decode_unified_format_binary(copy1_45, copy2_45)
        if std_dist <= total_dist:
            return None
    except FormatError:
        pass
    return ec, masks, total_dist


def decode_format_info_auto(
    channel_pairs: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> tuple[ECLevel, tuple[int, int, int], int, bool]:
    """Try legacy/audio format masks cleanly, prioritizing Float Audio vs Standard."""
    aud = try_decode_audio_format_samples(channel_pairs)
    if aud is not None:
        return aud[0], aud[1], aud[2], True
    ec, masks, dist = decode_format_info_channels(
        channel_pairs, format_mask=_FORMAT_MASK
    )
    return ec, masks, dist, False


def encode_version_bits(version: int) -> int:
    """Encode version (7..40) into 18-bit BCH(18,6) integer."""
    if not (7 <= version <= 40):
        raise ValueError(f"Version info applies only to versions 7..40, got {version}")
    rem = version << 12
    for bit in range(17, 11, -1):
        if (rem >> bit) & 1:
            rem ^= _VERSION_POLY << (bit - 12)
    return (version << 12) | rem


_VERSION_TABLE: dict[int, int] = {v: encode_version_bits(v) for v in range(7, 41)}


def decode_version_info(samples18: list[int], expected_version: int | None = None) -> tuple[int, int]:
    """Decode Version Info across multiple 18-bit samples (e.g., 2 copies x 3 channels).

    Returns:
        (version, total_bit_errors)
    """
    if not samples18:
        raise FormatError("No version info samples provided")

    best_v = -1
    best_dist = 999999
    for v, code in _VERSION_TABLE.items():
        d = sum((s ^ code).bit_count() for s in samples18)
        if d < best_dist:
            best_dist = d
            best_v = v

    # 6 copies x 18 bits = 108 bits; BCH(18,6) has d_min=8 -> 6 copies have d_min=48
    max_allowed = 3 * len(samples18)
    if best_dist > max_allowed:
        raise FormatError(
            f"Unable to decode version info reliably (bit distance={best_dist})"
        )
    if expected_version is not None and best_v != expected_version:
        raise FormatError(
            f"Decoded version {best_v} disagrees with grid geometry version {expected_version}"
        )
    return best_v, best_dist


def format_info_coords(size: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return (copy1_coords, copy2_coords) ordered from bit 14 (MSB) down to bit 0 (LSB)."""
    # Copy 1: around top-left finder
    copy1 = [
        (8, 0),
        (8, 1),
        (8, 2),
        (8, 3),
        (8, 4),
        (8, 5),
        # skip (8, 6) timing
        (8, 7),
        (8, 8),
        (7, 8),
        # skip (6, 8) timing
        (5, 8),
        (4, 8),
        (3, 8),
        (2, 8),
        (1, 8),
        (0, 8),
    ]
    # Copy 2: bottom-left (bits 14..8) and top-right (bits 7..0)
    copy2 = [
        (size - 1, 8),
        (size - 2, 8),
        (size - 3, 8),
        (size - 4, 8),
        (size - 5, 8),
        (size - 6, 8),
        (size - 7, 8),
        # (size - 8, 8) is the dark module
        (8, size - 8),
        (8, size - 7),
        (8, size - 6),
        (8, size - 5),
        (8, size - 4),
        (8, size - 3),
        (8, size - 2),
        (8, size - 1),
    ]
    return copy1, copy2


def version_info_coords(size: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return (copy1_coords, copy2_coords) ordered from bit 0 (LSB) to bit 17 (MSB)."""
    copy1 = [(size - 11 + (i % 3), i // 3) for i in range(18)]
    copy2 = [(i // 3, size - 11 + (i % 3)) for i in range(18)]
    return copy1, copy2
