"""Tests for custom low-frequency ColorQR masks and 3-channel color-optical scoring."""

import io
import time
import numpy as np
import pytest
from PIL import Image, ImageFilter

from colorqr import ECLevel, decode_image, encode_matrix, render_png
from colorqr.layout import (
    build_base_grid,
    color_pilot_samples,
    mask_patterns,
    mask_patterns_128,
)
from colorqr.spec import CANONICAL_CMY, CANONICAL_RGB, grid_size


def test_custom_8_mask_pattern_definitions_and_min_feature_width() -> None:
    version = 3
    n = grid_size(version)
    pats = mask_patterns(version)
    assert pats.shape == (8, n, n)
    assert pats.dtype == np.uint8
    assert set(np.unique(pats).tolist()).issubset({0, 1})

    r, c = np.indices((n, n), dtype=np.int32)
    np.testing.assert_array_equal(pats[0], np.zeros((n, n), dtype=np.uint8))
    np.testing.assert_array_equal(pats[1], np.ones((n, n), dtype=np.uint8))
    np.testing.assert_array_equal(pats[2], ((r // 2 + c // 2) % 2 == 0).astype(np.uint8))
    np.testing.assert_array_equal(pats[3], ((r // 2 + c // 3) % 2 == 0).astype(np.uint8))
    np.testing.assert_array_equal(pats[4], ((r // 3 + c // 2) % 2 == 0).astype(np.uint8))
    np.testing.assert_array_equal(pats[5], ((r // 4 + c // 4) % 2 == 0).astype(np.uint8))
    np.testing.assert_array_equal(pats[6], ((r // 2) % 2 == 0).astype(np.uint8))
    np.testing.assert_array_equal(pats[7], ((c // 2) % 2 == 0).astype(np.uint8))

    # Every pattern must have zero completely isolated 1x1 interior spikes (diff4 == 4)
    for m in range(8):
        p = pats[m]
        center = p[1:-1, 1:-1]
        diff4 = (
            (center != p[:-2, 1:-1]).astype(np.uint8)
            + (center != p[2:, 1:-1]).astype(np.uint8)
            + (center != p[1:-1, :-2]).astype(np.uint8)
            + (center != p[1:-1, 2:]).astype(np.uint8)
        )
        assert int(np.count_nonzero(diff4 == 4)) == 0, f"Pattern {m} has 1x1 spikes"


def test_128_masks_shape_and_hybrid_pilots() -> None:
    version = 3
    n = grid_size(version)
    pats128 = mask_patterns_128(version)
    assert pats128.shape == (128, n, n, 3)
    assert pats128.dtype == np.uint8
    assert set(np.unique(pats128).tolist()).issubset({0, 1})

    # Verify all 8 canonical colors appear in reference pilots even at Version 1 and Version 3
    for v in (1, 3, 7):
        rows, cols, idx = color_pilot_samples(v)
        assert rows.size > 0 and rows.size == cols.size
        assert set(idx.tolist()) == set(range(8))


def test_low_entropy_all_zero_payload_safety() -> None:
    payload = b"\x00" * 50
    matrix = encode_matrix(payload, ec_level=ECLevel.M, compress="off")
    assert 0 <= matrix.mask_id <= 127

    _, func_mask = build_base_grid(matrix.version)
    data_reg = ~func_mask
    data_cmy = matrix.cmy[data_reg]
    colors = (data_cmy[:, 0] << 2) | (data_cmy[:, 1] << 1) | data_cmy[:, 2]
    hist = np.bincount(colors, minlength=8)
    # Every single one of the 8 colors must be well-represented (~12.5% each) even for all-zero payload
    for count in hist:
        ratio = float(count) / float(colors.size)
        assert 0.08 <= ratio <= 0.17

    res = decode_image(render_png(matrix, module_size=4, quiet_zone=4))
    assert res.data == payload


def test_luminance_equals_m_channel_identity() -> None:
    rgb = CANONICAL_RGB.astype(np.float64)
    luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    is_dark_luma = luma < 128.0
    is_m_one = CANONICAL_CMY[:, 1] == 1
    np.testing.assert_array_equal(is_dark_luma, is_m_one)


def test_v27_v40_encode_performance_and_blur_jpeg_roundtrip() -> None:
    t0 = time.perf_counter()
    mat27 = encode_matrix("日本語パフォーマンステスト" * 100, ec_level=ECLevel.M, version=27, compress="off")
    t27 = time.perf_counter() - t0
    assert t27 < 1.0

    t0 = time.perf_counter()
    encode_matrix("ColorQR V40 benchmark " * 150, ec_level=ECLevel.M, version=40, compress="off")
    t40 = time.perf_counter() - t0
    assert t40 < 1.0

    # Roundtrip V27 dense payload under Gaussian blur + JPEG compression
    img = render_png(mat27, module_size=6, quiet_zone=4)
    blurred = img.filter(ImageFilter.GaussianBlur(radius=1.4))
    buf = io.BytesIO()
    blurred.save(buf, format="JPEG", quality=75)
    buf.seek(0)
    res = decode_image(Image.open(buf))
    assert res.text == "日本語パフォーマンステスト" * 100
