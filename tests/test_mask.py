"""Tests for custom low-frequency ColorQR masks and 3-channel color-optical scoring."""

import io
import time
import numpy as np
import pytest
from PIL import Image, ImageFilter

from colorqr import ECLevel, decode_image, encode_matrix, render_png
from colorqr.data_encoding import select_version_and_encode_data
from colorqr.layout import (
    build_base_grid,
    data_module_coords,
    evaluate_color_optical_penalty,
    mask_patterns,
    pack_codewords_to_cmy_bits,
    place_format_info_channel,
    select_best_masks_and_apply,
)
from colorqr.rs import rs_encode_and_interleave
from colorqr.spec import CANONICAL_CMY, CANONICAL_RGB, get_rs_spec, grid_size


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


@pytest.mark.parametrize(
    "version,payload",
    [
        (1, "ColorQR V1 Mask Equivalence 123"),
        (3, "ColorQR V3 日本語マルチモード Equivalence Test 456789"),
    ],
)
def test_fast_512_search_matches_bruteforce_reference(version: int, payload: str) -> None:
    ec = ECLevel.M
    v, data_cw, _, _ = select_version_and_encode_data(
        payload, ec, version=version, compress="off"
    )
    spec = get_rs_spec(v, ec)
    cw = rs_encode_and_interleave(data_cw, spec)
    base_cmy, func_mask = build_base_grid(v)
    dr, dc = data_module_coords(v)
    base_cmy[dr, dc] = pack_codewords_to_cmy_bits(cw, dr.size)

    fast_cmy, fast_masks = select_best_masks_and_apply(base_cmy, func_mask, ec)
    fast_score = evaluate_color_optical_penalty(fast_cmy, func_mask)

    patterns = mask_patterns(v)
    data_reg = ~func_mask
    best_bf_score = 10**18
    best_bf_masks = (0, 0, 0)

    # Pre-build per-channel candidates so brute-force evaluates all 512 combinations directly
    ch_planes = []
    for ch in range(3):
        planes_m = []
        for m in range(8):
            p = base_cmy[:, :, ch].copy()
            p[data_reg] ^= patterns[m][data_reg]
            place_format_info_channel(p, ec, m)
            planes_m.append(p)
        ch_planes.append(planes_m)

    for mc in range(8):
        for mm in range(8):
            for my in range(8):
                cand = np.stack([ch_planes[0][mc], ch_planes[1][mm], ch_planes[2][my]], axis=-1)
                sc = evaluate_color_optical_penalty(cand, func_mask)
                if sc < best_bf_score:
                    best_bf_score = sc
                    best_bf_masks = (mc, mm, my)

    assert fast_score == best_bf_score
    assert fast_masks == best_bf_masks


def test_low_entropy_all_zero_payload_safety() -> None:
    payload = b"\x00" * 50
    matrix = encode_matrix(payload, ec_level=ECLevel.M, compress="off")
    # Must not leave all-zero data completely unmasked across all 3 channels
    assert matrix.masks != (0, 0, 0)

    _, func_mask = build_base_grid(matrix.version)
    data_reg = ~func_mask
    for ch in range(3):
        ratio = float(np.mean(matrix.cmy[:, :, ch][data_reg]))
        assert 0.30 <= ratio <= 0.70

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
