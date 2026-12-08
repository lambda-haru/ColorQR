"""ISO/IEC 18004 geometry, RS block tables, and ColorQR 3-bit/module specification."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from colorqr.types import ECLevel, Mode

# ---------------------------------------------------------------------------
# Subtractive Color Palette: Channel order (C, M, Y) <-> sRGB (R, G, B)
# ---------------------------------------------------------------------------

CANONICAL_CMY: NDArray[np.uint8] = np.array(
    [
        [0, 0, 0],  # 0: White   (255, 255, 255)
        [1, 0, 0],  # 1: Cyan    (  0, 255, 255)
        [0, 1, 0],  # 2: Magenta (255,   0, 255)
        [0, 0, 1],  # 3: Yellow  (255, 255,   0)
        [1, 1, 0],  # 4: Blue    (  0,   0, 255)
        [1, 0, 1],  # 5: Green   (  0, 255,   0)
        [0, 1, 1],  # 6: Red     (255,   0,   0)
        [1, 1, 1],  # 7: Black   (  0,   0,   0)
    ],
    dtype=np.uint8,
)

CANONICAL_RGB: NDArray[np.uint8] = ((1 - CANONICAL_CMY) * 255).astype(np.uint8)

COLOR_NAMES: tuple[str, ...] = (
    "White",
    "Cyan",
    "Magenta",
    "Yellow",
    "Blue",
    "Green",
    "Red",
    "Black",
)

# ---------------------------------------------------------------------------
# Version & Geometry Helpers
# ---------------------------------------------------------------------------

MIN_VERSION = 1
MAX_VERSION = 40


def grid_size(version: int) -> int:
    """Return grid width/height N for QR version 1..40."""
    if not (MIN_VERSION <= version <= MAX_VERSION):
        raise ValueError(f"Version must be in 1..40, got {version}")
    return 21 + 4 * (version - 1)


def version_from_size(size: int) -> int:
    """Return QR version for grid size N, or raise ValueError if invalid."""
    if size < 21 or size > 177 or (size - 21) % 4 != 0:
        raise ValueError(f"Invalid QR grid size: {size}")
    return (size - 21) // 4 + 1


# ISO/IEC 18004 Table E.1 — Alignment pattern coordinate centers (1-indexed by version)
ALIGNMENT_COORDS: tuple[tuple[int, ...], ...] = (
    (),  # placeholder for 0
    (),  # V1
    (6, 18),  # V2
    (6, 22),  # V3
    (6, 26),  # V4
    (6, 30),  # V5
    (6, 34),  # V6
    (6, 22, 38),  # V7
    (6, 24, 42),  # V8
    (6, 26, 46),  # V9
    (6, 28, 50),  # V10
    (6, 30, 54),  # V11
    (6, 32, 58),  # V12
    (6, 34, 62),  # V13
    (6, 26, 46, 66),  # V14
    (6, 26, 48, 70),  # V15
    (6, 26, 50, 74),  # V16
    (6, 30, 54, 78),  # V17
    (6, 30, 56, 82),  # V18
    (6, 30, 58, 86),  # V19
    (6, 34, 62, 90),  # V20
    (6, 28, 50, 72, 94),  # V21
    (6, 26, 50, 74, 98),  # V22
    (6, 30, 54, 78, 102),  # V23
    (6, 28, 54, 80, 106),  # V24
    (6, 32, 58, 84, 110),  # V25
    (6, 30, 58, 86, 114),  # V26
    (6, 34, 62, 90, 118),  # V27
    (6, 26, 50, 74, 98, 122),  # V28
    (6, 30, 54, 78, 102, 126),  # V29
    (6, 26, 52, 78, 104, 130),  # V30
    (6, 30, 56, 82, 108, 134),  # V31
    (6, 34, 60, 86, 112, 138),  # V32
    (6, 30, 58, 86, 114, 142),  # V33
    (6, 34, 62, 90, 118, 146),  # V34
    (6, 30, 54, 78, 102, 126, 150),  # V35
    (6, 24, 50, 76, 102, 128, 154),  # V36
    (6, 28, 54, 80, 106, 132, 158),  # V37
    (6, 32, 58, 84, 110, 136, 162),  # V38
    (6, 26, 54, 82, 110, 138, 166),  # V39
    (6, 30, 58, 86, 114, 142, 170),  # V40
)


def alignment_centers(version: int) -> list[tuple[int, int]]:
    """Return all valid (row, col) alignment pattern centers for a version."""
    coords = ALIGNMENT_COORDS[version]
    if not coords:
        return []
    n = grid_size(version)
    centers: list[tuple[int, int]] = []
    for r in coords:
        for c in coords:
            # Skip overlap with the three 8x8 finder + separator regions
            if (r <= 8 and c <= 8) or (r <= 8 and c >= n - 8) or (r >= n - 8 and c <= 8):
                continue
            centers.append((r, c))
    return centers


def data_module_count(version: int) -> int:
    """Exact number of data/EC modules in a QR grid of given version."""
    n = grid_size(version)
    total = n * n
    # 3 finders + separators: 3 * 64 = 192
    # Timing patterns: 2 * (n - 16)
    # Dark module: 1
    # Format info: 31 (15 + 15 + 1 dark module already counted, wait: 15 + 15 = 30)
    # Alignment patterns: 25 each, except those overlapping timing patterns lose 5 modules!
    # Easier and exact: count directly or use formula:
    # Alignments along row 6 and col 6 share 5 modules each with timing patterns.
    # For k = len(ALIGNMENT_COORDS[version]):
    #   num_alignments = k*k - 3 (if k >= 2 else 0)
    #   alignments on timing = 2*(k - 2) (row 6 except ends, col 6 except ends)
    #   Wait: Version info = 36 modules for V >= 7.
    k = len(ALIGNMENT_COORDS[version])
    func = 192 + 2 * (n - 16) + 1 + 30
    if k >= 2:
        num_align = k * k - 3
        overlap_timing = 2 * (k - 2)
        func += num_align * 25 - overlap_timing * 5
    if version >= 7:
        func += 36
    return total - func


# ---------------------------------------------------------------------------
# Expanded Character Count Indicator (CCI) Bit Widths
# ---------------------------------------------------------------------------
# Standard QR CCI widths overflow at 3x capacity (especially V1-9 BYTE=8 bits
# can only express 255 bytes while V6-L has 408 bytes, V9-L has 696 bytes).
# Expanding CCI by +2 bits where needed prevents overflow across V1..40.

def version_group(version: int) -> int:
    """Return version group index 0 (V1-9), 1 (V10-26), or 2 (V27-40)."""
    if 1 <= version <= 9:
        return 0
    if 10 <= version <= 26:
        return 1
    if 27 <= version <= 40:
        return 2
    raise ValueError(f"Version must be in 1..40, got {version}")


_CCI_TABLE: dict[Mode, tuple[int, int, int]] = {
    Mode.NUMERIC: (12, 14, 16),
    Mode.ALPHANUMERIC: (11, 13, 15),
    Mode.BYTE: (10, 16, 16),
    Mode.KANJI: (10, 12, 14),
    Mode.ZLIB: (10, 16, 16),
    Mode.META: (8, 8, 8),
}


def cci_bits(mode: Mode, version: int) -> int:
    """Return Character Count Indicator bit width for mode and version."""
    return _CCI_TABLE[mode][version_group(version)]


# ---------------------------------------------------------------------------
# ISO/IEC 18004 Table 9 — Standard RS Block Specs & ColorQR 3x Unified Blocks
# ---------------------------------------------------------------------------
# Each entry: (ec_codewords_per_block, g1_blocks, g1_data_cw, g2_blocks, g2_data_cw)
# Note: ColorQR uses 3 * g1_blocks and 3 * g2_blocks per symbol.

_STD_RS_TABLE: dict[tuple[int, ECLevel], tuple[int, int, int, int, int]] = {
    # Version 1
    (1, ECLevel.L): (7, 1, 19, 0, 0),
    (1, ECLevel.M): (10, 1, 16, 0, 0),
    (1, ECLevel.Q): (13, 1, 13, 0, 0),
    (1, ECLevel.H): (17, 1, 9, 0, 0),
    # Version 2
    (2, ECLevel.L): (10, 1, 34, 0, 0),
    (2, ECLevel.M): (16, 1, 28, 0, 0),
    (2, ECLevel.Q): (22, 1, 22, 0, 0),
    (2, ECLevel.H): (28, 1, 16, 0, 0),
    # Version 3
    (3, ECLevel.L): (15, 1, 55, 0, 0),
    (3, ECLevel.M): (26, 1, 44, 0, 0),
    (3, ECLevel.Q): (18, 2, 17, 0, 0),
    (3, ECLevel.H): (22, 2, 13, 0, 0),
    # Version 4
    (4, ECLevel.L): (20, 1, 80, 0, 0),
    (4, ECLevel.M): (18, 2, 32, 0, 0),
    (4, ECLevel.Q): (26, 2, 24, 0, 0),
    (4, ECLevel.H): (16, 4, 9, 0, 0),
    # Version 5
    (5, ECLevel.L): (26, 1, 108, 0, 0),
    (5, ECLevel.M): (24, 2, 43, 0, 0),
    (5, ECLevel.Q): (18, 2, 15, 2, 16),
    (5, ECLevel.H): (22, 2, 11, 2, 12),
    # Version 6
    (6, ECLevel.L): (18, 2, 68, 0, 0),
    (6, ECLevel.M): (16, 4, 27, 0, 0),
    (6, ECLevel.Q): (24, 4, 19, 0, 0),
    (6, ECLevel.H): (28, 4, 15, 0, 0),
    # Version 7
    (7, ECLevel.L): (20, 2, 78, 0, 0),
    (7, ECLevel.M): (18, 4, 31, 0, 0),
    (7, ECLevel.Q): (18, 2, 14, 4, 15),
    (7, ECLevel.H): (26, 4, 13, 1, 14),
    # Version 8
    (8, ECLevel.L): (24, 2, 97, 0, 0),
    (8, ECLevel.M): (22, 2, 38, 2, 39),
    (8, ECLevel.Q): (22, 4, 18, 2, 19),
    (8, ECLevel.H): (26, 4, 14, 2, 15),
    # Version 9
    (9, ECLevel.L): (30, 2, 116, 0, 0),
    (9, ECLevel.M): (22, 3, 36, 2, 37),
    (9, ECLevel.Q): (20, 4, 16, 4, 17),
    (9, ECLevel.H): (24, 4, 12, 4, 13),
    # Version 10
    (10, ECLevel.L): (18, 2, 68, 2, 69),
    (10, ECLevel.M): (26, 4, 43, 1, 44),
    (10, ECLevel.Q): (24, 6, 19, 2, 20),
    (10, ECLevel.H): (28, 6, 15, 2, 16),
    # Version 11
    (11, ECLevel.L): (20, 4, 81, 0, 0),
    (11, ECLevel.M): (30, 1, 50, 4, 51),
    (11, ECLevel.Q): (28, 4, 22, 4, 23),
    (11, ECLevel.H): (24, 3, 12, 8, 13),
    # Version 12
    (12, ECLevel.L): (24, 2, 92, 2, 93),
    (12, ECLevel.M): (22, 6, 36, 2, 37),
    (12, ECLevel.Q): (26, 4, 20, 6, 21),
    (12, ECLevel.H): (28, 7, 14, 4, 15),
    # Version 13
    (13, ECLevel.L): (26, 4, 107, 0, 0),
    (13, ECLevel.M): (22, 8, 37, 1, 38),
    (13, ECLevel.Q): (24, 8, 20, 4, 21),
    (13, ECLevel.H): (22, 12, 11, 4, 12),
    # Version 14
    (14, ECLevel.L): (30, 3, 115, 1, 116),
    (14, ECLevel.M): (24, 4, 40, 5, 41),
    (14, ECLevel.Q): (20, 11, 16, 5, 17),
    (14, ECLevel.H): (24, 11, 12, 5, 13),
    # Version 15
    (15, ECLevel.L): (22, 5, 87, 1, 88),
    (15, ECLevel.M): (24, 5, 41, 5, 42),
    (15, ECLevel.Q): (30, 5, 24, 7, 25),
    (15, ECLevel.H): (24, 11, 12, 7, 13),
    # Version 16
    (16, ECLevel.L): (24, 5, 98, 1, 99),
    (16, ECLevel.M): (28, 7, 45, 3, 46),
    (16, ECLevel.Q): (24, 15, 19, 2, 20),
    (16, ECLevel.H): (30, 3, 15, 13, 16),
    # Version 17
    (17, ECLevel.L): (28, 1, 107, 5, 108),
    (17, ECLevel.M): (28, 10, 46, 1, 47),
    (17, ECLevel.Q): (28, 1, 22, 15, 23),
    (17, ECLevel.H): (28, 2, 14, 17, 15),
    # Version 18
    (18, ECLevel.L): (30, 5, 120, 1, 121),
    (18, ECLevel.M): (26, 9, 43, 4, 44),
    (18, ECLevel.Q): (28, 17, 22, 1, 23),
    (18, ECLevel.H): (28, 2, 14, 19, 15),
    # Version 19
    (19, ECLevel.L): (28, 3, 113, 4, 114),
    (19, ECLevel.M): (26, 3, 44, 11, 45),
    (19, ECLevel.Q): (26, 17, 21, 4, 22),
    (19, ECLevel.H): (26, 9, 13, 16, 14),
    # Version 20
    (20, ECLevel.L): (28, 3, 107, 5, 108),
    (20, ECLevel.M): (26, 3, 41, 13, 42),
    (20, ECLevel.Q): (30, 15, 24, 5, 25),
    (20, ECLevel.H): (28, 15, 15, 10, 16),
    # Version 21
    (21, ECLevel.L): (28, 4, 116, 4, 117),
    (21, ECLevel.M): (26, 17, 42, 0, 0),
    (21, ECLevel.Q): (28, 17, 22, 6, 23),
    (21, ECLevel.H): (30, 19, 16, 6, 17),
    # Version 22
    (22, ECLevel.L): (28, 2, 111, 7, 112),
    (22, ECLevel.M): (28, 17, 46, 0, 0),
    (22, ECLevel.Q): (30, 7, 24, 16, 25),
    (22, ECLevel.H): (24, 34, 13, 0, 0),
    # Version 23
    (23, ECLevel.L): (30, 4, 121, 5, 122),
    (23, ECLevel.M): (28, 4, 47, 14, 48),
    (23, ECLevel.Q): (30, 11, 24, 14, 25),
    (23, ECLevel.H): (30, 16, 15, 14, 16),
    # Version 24
    (24, ECLevel.L): (30, 6, 117, 4, 118),
    (24, ECLevel.M): (28, 6, 45, 14, 46),
    (24, ECLevel.Q): (30, 11, 24, 16, 25),
    (24, ECLevel.H): (30, 30, 16, 2, 17),
    # Version 25
    (25, ECLevel.L): (26, 8, 106, 4, 107),
    (25, ECLevel.M): (28, 8, 47, 13, 48),
    (25, ECLevel.Q): (30, 7, 24, 22, 25),
    (25, ECLevel.H): (30, 22, 15, 13, 16),
    # Version 26
    (26, ECLevel.L): (28, 10, 114, 2, 115),
    (26, ECLevel.M): (28, 19, 46, 4, 47),
    (26, ECLevel.Q): (28, 28, 22, 6, 23),
    (26, ECLevel.H): (30, 33, 16, 4, 17),
    # Version 27
    (27, ECLevel.L): (30, 8, 122, 4, 123),
    (27, ECLevel.M): (28, 22, 45, 3, 46),
    (27, ECLevel.Q): (30, 8, 23, 26, 24),
    (27, ECLevel.H): (30, 12, 15, 28, 16),
    # Version 28
    (28, ECLevel.L): (30, 3, 117, 10, 118),
    (28, ECLevel.M): (28, 3, 45, 23, 46),
    (28, ECLevel.Q): (30, 4, 24, 31, 25),
    (28, ECLevel.H): (30, 11, 15, 31, 16),
    # Version 29
    (29, ECLevel.L): (30, 7, 116, 7, 117),
    (29, ECLevel.M): (28, 21, 45, 7, 46),
    (29, ECLevel.Q): (30, 1, 23, 37, 24),
    (29, ECLevel.H): (30, 19, 15, 26, 16),
    # Version 30
    (30, ECLevel.L): (30, 5, 115, 10, 116),
    (30, ECLevel.M): (28, 19, 47, 10, 48),
    (30, ECLevel.Q): (30, 15, 24, 25, 25),
    (30, ECLevel.H): (30, 23, 15, 25, 16),
    # Version 31
    (31, ECLevel.L): (30, 13, 115, 3, 116),
    (31, ECLevel.M): (28, 2, 46, 29, 47),
    (31, ECLevel.Q): (30, 42, 24, 1, 25),
    (31, ECLevel.H): (30, 23, 15, 28, 16),
    # Version 32
    (32, ECLevel.L): (30, 17, 115, 0, 0),
    (32, ECLevel.M): (28, 10, 46, 23, 47),
    (32, ECLevel.Q): (30, 10, 24, 35, 25),
    (32, ECLevel.H): (30, 19, 15, 35, 16),
    # Version 33
    (33, ECLevel.L): (30, 17, 115, 1, 116),
    (33, ECLevel.M): (28, 14, 46, 21, 47),
    (33, ECLevel.Q): (30, 29, 24, 19, 25),
    (33, ECLevel.H): (30, 11, 15, 46, 16),
    # Version 34
    (34, ECLevel.L): (30, 13, 115, 6, 116),
    (34, ECLevel.M): (28, 14, 46, 23, 47),
    (34, ECLevel.Q): (30, 44, 24, 7, 25),
    (34, ECLevel.H): (30, 59, 16, 1, 17),
    # Version 35
    (35, ECLevel.L): (30, 12, 121, 7, 122),
    (35, ECLevel.M): (28, 12, 47, 26, 48),
    (35, ECLevel.Q): (30, 39, 24, 14, 25),
    (35, ECLevel.H): (30, 22, 15, 41, 16),
    # Version 36
    (36, ECLevel.L): (30, 6, 121, 14, 122),
    (36, ECLevel.M): (28, 6, 47, 34, 48),
    (36, ECLevel.Q): (30, 46, 24, 10, 25),
    (36, ECLevel.H): (30, 2, 15, 64, 16),
    # Version 37
    (37, ECLevel.L): (30, 17, 122, 4, 123),
    (37, ECLevel.M): (28, 29, 46, 14, 47),
    (37, ECLevel.Q): (30, 49, 24, 10, 25),
    (37, ECLevel.H): (30, 24, 15, 46, 16),
    # Version 38
    (38, ECLevel.L): (30, 4, 122, 18, 123),
    (38, ECLevel.M): (28, 13, 46, 32, 47),
    (38, ECLevel.Q): (30, 48, 24, 14, 25),
    (38, ECLevel.H): (30, 42, 15, 32, 16),
    # Version 39
    (39, ECLevel.L): (30, 20, 117, 4, 118),
    (39, ECLevel.M): (28, 40, 47, 7, 48),
    (39, ECLevel.Q): (30, 43, 24, 22, 25),
    (39, ECLevel.H): (30, 10, 15, 67, 16),
    # Version 40
    (40, ECLevel.L): (30, 19, 118, 6, 119),
    (40, ECLevel.M): (28, 18, 47, 31, 48),
    (40, ECLevel.Q): (30, 34, 24, 34, 25),
    (40, ECLevel.H): (30, 20, 15, 61, 16),
}


@dataclass(frozen=True)
class RSSpec:
    """Reed-Solomon block configuration for a ColorQR (version, ec_level)."""

    version: int
    ec_level: ECLevel
    ec_per_block: int
    g1_blocks: int
    g1_data: int
    g2_blocks: int
    g2_data: int

    @property
    def total_blocks(self) -> int:
        return self.g1_blocks + self.g2_blocks

    @property
    def total_data_codewords(self) -> int:
        return self.g1_blocks * self.g1_data + self.g2_blocks * self.g2_data

    @property
    def total_ec_codewords(self) -> int:
        return self.total_blocks * self.ec_per_block

    @property
    def total_codewords(self) -> int:
        return self.total_data_codewords + self.total_ec_codewords

    @property
    def std_data_codewords(self) -> int:
        """Equivalent standard monochrome QR data codewords (1/3 of ColorQR)."""
        return self.total_data_codewords // 3

    @property
    def std_total_codewords(self) -> int:
        """Equivalent standard monochrome QR total codewords (1/3 of ColorQR)."""
        return self.total_codewords // 3


def get_rs_spec(version: int, ec_level: ECLevel | str) -> RSSpec:
    """Return ColorQR unified 3-channel RSSpec for (version, ec_level)."""
    ec = ECLevel.parse(ec_level)
    if not (MIN_VERSION <= version <= MAX_VERSION):
        raise ValueError(f"Version must be in 1..40, got {version}")
    ec_per_blk, g1_b, g1_d, g2_b, g2_d = _STD_RS_TABLE[(version, ec)]
    return RSSpec(
        version=version,
        ec_level=ec,
        ec_per_block=ec_per_blk,
        g1_blocks=3 * g1_b,
        g1_data=g1_d,
        g2_blocks=3 * g2_b,
        g2_data=g2_d,
    )


# ---------------------------------------------------------------------------
# Multi-Level Continuous Float Audio ColorQR Specification (6 bits/module)
# ---------------------------------------------------------------------------

MIN_AUDIO_VERSION = 4
AUDIO_BITS_PER_MODULE = 6
AUDIO_CHANNEL_LEVELS: tuple[int, int, int] = (4, 8, 2)  # (R=4, G=8, B=2)

# 16 canonical floating-point pilot colors placed at TL, TR, and BL (48 total).
# Covers full R(4), G(8), B(2) tone curves plus pure R/G/B/W/K for 3x3 crosstalk.
AUDIO_PILOT_FLOAT_RGB: NDArray[np.float64] = np.array(
    [
        [0.0, 0.0, 0.0],       #  0: Black / G0 / R0 / B0
        [0.0, 1.0 / 7, 0.0],   #  1: G1
        [0.0, 2.0 / 7, 0.0],   #  2: G2
        [0.0, 3.0 / 7, 0.0],   #  3: G3
        [0.0, 1.0, 0.0],       #  4: Green / G7
        [0.0, 6.0 / 7, 0.0],   #  5: G6
        [0.0, 5.0 / 7, 0.0],   #  6: G5
        [0.0, 4.0 / 7, 0.0],   #  7: G4
        [1.0 / 3, 5.0 / 7, 1.0],  #  8: Mix R1+G5+B1
        [2.0 / 3, 5.0 / 7, 1.0],  #  9: Mix R2+G5+B1
        [1.0 / 3, 2.0 / 7, 0.0],  # 10: Mix R1+G2+B0
        [1.0 / 3, 0.0, 0.0],   # 11: R1
        [2.0 / 3, 0.0, 0.0],   # 12: R2
        [1.0, 0.0, 0.0],       # 13: Red / R3
        [0.0, 0.0, 1.0],       # 14: Blue / B1
        [1.0, 1.0, 1.0],       # 15: White / R3+G7+B1
    ],
    dtype=np.float64,
)

AUDIO_PILOT_COUNT = 48

_AUDIO_PARITY_RATIO: dict[ECLevel, float] = {
    ECLevel.L: 0.20,
    ECLevel.M: 0.34,
    ECLevel.Q: 0.46,
    ECLevel.H: 0.56,
}


def audio_pilot_coords(
    version: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Return (tl_16, tr_16, bl_16) 4x4 pilot reference coordinates for version >= 4."""
    if version < MIN_AUDIO_VERSION or version > MAX_VERSION:
        raise ValueError(
            f"Audio ColorQR requires version in {MIN_AUDIO_VERSION}..{MAX_VERSION}, got {version}"
        )
    n = grid_size(version)
    tl = [(9 + dr, 9 + dc) for dr in range(4) for dc in range(4)]
    tr = [(9 + dr, n - 13 + dc) for dr in range(4) for dc in range(4)]
    bl = [(n - 13 + dr, 9 + dc) for dr in range(4) for dc in range(4)]
    return tl, tr, bl


def audio_data_module_count(version: int) -> int:
    """Number of payload-carrying modules in an Audio ColorQR symbol."""
    if version < MIN_AUDIO_VERSION or version > MAX_VERSION:
        raise ValueError(
            f"Audio ColorQR requires version in {MIN_AUDIO_VERSION}..{MAX_VERSION}, got {version}"
        )
    return data_module_count(version) - AUDIO_PILOT_COUNT


def get_audio_rs_spec(version: int, ec_level: ECLevel | str) -> RSSpec:
    """Return GF(2^8) Reed-Solomon block spec for 6-bit/module Audio ColorQR."""
    ec = ECLevel.parse(ec_level)
    audio_mods = audio_data_module_count(version)
    total_bytes = (audio_mods * AUDIO_BITS_PER_MODULE) // 8
    max_block_total = 240
    total_blocks = max(1, (total_bytes + max_block_total - 1) // max_block_total)
    base_len, rem = divmod(total_bytes, total_blocks)
    g2_blocks = rem
    g1_blocks = total_blocks - rem

    raw_ec = round(base_len * _AUDIO_PARITY_RATIO[ec])
    ec_per_blk = max(6, (raw_ec // 2) * 2)
    ec_per_blk = min(ec_per_blk, max(6, base_len - 8))
    if (ec_per_blk & 1) == 1:
        ec_per_blk -= 1

    g1_data = base_len - ec_per_blk
    g2_data = (base_len + 1 - ec_per_blk) if g2_blocks > 0 else 0
    return RSSpec(
        version=version,
        ec_level=ec,
        ec_per_block=ec_per_blk,
        g1_blocks=g1_blocks,
        g1_data=g1_data,
        g2_blocks=g2_blocks,
        g2_data=g2_data,
    )
