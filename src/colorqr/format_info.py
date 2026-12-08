"""BCH(15,5) per-channel Format Info and BCH(18,6) monochrome Version Info."""

from __future__ import annotations

from colorqr.types import ECLevel, FormatError

# ISO/IEC 18004 EC level 2-bit codes
EC_TO_BITS: dict[ECLevel, int] = {
    ECLevel.L: 0b01,
    ECLevel.M: 0b00,
    ECLevel.Q: 0b11,
    ECLevel.H: 0b10,
}

_FORMAT_POLY = 0x537
_FORMAT_MASK = 0x5412
AUDIO_FORMAT_MASK = 0x2B2A  # Balanced coset (d_min >= 5 per copy / 30 bits across 3 channels)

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


def decode_format_info_auto(
    channel_pairs: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> tuple[ECLevel, tuple[int, int, int], int, bool]:
    """Try standard (0x5412) and audio-float (0x2BED) format masks automatically."""
    try:
        ec, masks, dist = decode_format_info_channels(
            channel_pairs, format_mask=_FORMAT_MASK
        )
        return ec, masks, dist, False
    except FormatError:
        ec, masks, dist = decode_format_info_channels(
            channel_pairs, format_mask=AUDIO_FORMAT_MASK
        )
        return ec, masks, dist, True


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
