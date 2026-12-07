"""Tests for ColorQR geometry, finder integrity, and 160 RS block specifications."""

import numpy as np
import pytest

from colorqr.layout import build_base_grid, data_module_coords
from colorqr.spec import (
    CANONICAL_CMY,
    CANONICAL_RGB,
    alignment_centers,
    data_module_count,
    get_rs_spec,
    grid_size,
    version_from_size,
)
from colorqr.types import ECLevel


def test_all_160_rs_entries_algebraic_invariants() -> None:
    for v in range(1, 41):
        dm = data_module_count(v)
        expected_std_cw = dm // 8
        for ec in ECLevel:
            spec = get_rs_spec(v, ec)
            assert spec.std_total_codewords == expected_std_cw, (v, ec)
            assert spec.total_codewords == 3 * expected_std_cw
            assert spec.total_data_codewords == 3 * spec.std_data_codewords
            if spec.g2_blocks > 0:
                assert spec.g2_data == spec.g1_data + 1
            assert spec.g1_data + spec.ec_per_block <= 255
            if spec.g2_blocks > 0:
                assert spec.g2_data + spec.ec_per_block <= 255


def test_canonical_color_palette_bijection() -> None:
    assert CANONICAL_CMY.shape == (8, 3)
    assert CANONICAL_RGB.shape == (8, 3)
    # 8 unique 3-bit triples
    unique_cmy = {tuple(row.tolist()) for row in CANONICAL_CMY}
    assert len(unique_cmy) == 8
    np.testing.assert_array_equal(CANONICAL_RGB, (1 - CANONICAL_CMY) * 255)


@pytest.mark.parametrize("version", [1, 2, 6, 7, 20, 40])
def test_data_module_coords_matches_formula(version: int) -> None:
    rows, cols = data_module_coords(version)
    expected = data_module_count(version)
    assert rows.size == expected
    assert cols.size == expected
    coords = set(zip(rows.tolist(), cols.tolist()))
    assert len(coords) == expected


@pytest.mark.parametrize("version", [1, 7, 40])
def test_finder_scanline_and_reference_patch_integrity(version: int) -> None:
    cmy, func_mask = build_base_grid(version)
    n = grid_size(version)
    expected_scan = np.array([1, 0, 1, 1, 1, 0, 1], dtype=np.uint8)

    bw_finder = np.zeros((7, 7, 3), dtype=np.uint8)
    for dr in range(7):
        for dc in range(7):
            if dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4):
                bw_finder[dr, dc, :] = 1

    # All 3 finders (TL, TR, BL) are 100% pure B/W 7x7 patterns across all 3 channels
    for top, left in [(0, 0), (0, n - 7), (n - 7, 0)]:
        block = cmy[top : top + 7, left : left + 7]
        assert np.all(func_mask[top : top + 7, left : left + 7])
        np.testing.assert_array_equal(block, bw_finder)

        # 1:1:3:1:1 scanlines and 45-deg diagonals hold on every channel (C, M, Y)
        for ch in range(3):
            plane = block[:, :, ch]
            for offset in (2, 3, 4):
                np.testing.assert_array_equal(plane[offset, :], expected_scan)
                np.testing.assert_array_equal(plane[:, offset], expected_scan)
            np.testing.assert_array_equal(np.diag(plane), expected_scan)
            np.testing.assert_array_equal(np.diag(np.fliplr(plane)), expected_scan)

    # Three outer corners of the symbol are guaranteed Black (1,1,1)
    for r, c in [(0, 0), (0, n - 1), (n - 1, 0)]:
        np.testing.assert_array_equal(cmy[r, c], np.array([1, 1, 1], dtype=np.uint8))


def test_version_and_alignment_helpers() -> None:
    assert alignment_centers(1) == []
    assert alignment_centers(2) == [(18, 18)]
    assert len(alignment_centers(7)) == 6
    assert version_from_size(21) == 1
    assert version_from_size(177) == 40
    with pytest.raises(ValueError):
        version_from_size(22)
