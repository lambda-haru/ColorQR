"""Comprehensive error-correction, 3D interleaving, hybrid pilot, and optical stress tests."""

from __future__ import annotations

import io
import numpy as np
from PIL import Image, ImageFilter
import pytest

from colorqr import (
    ECLevel,
    decode_image,
    decode_matrix,
    decode_rgb_grid,
    encode_matrix,
    render_png,
)
from colorqr.format_info import (
    AUDIO_FORMAT_MASK,
    encode_format_bits,
    encode_unified_format_45,
    try_decode_audio_format_samples,
)
from colorqr.layout import (
    build_base_grid,
    color_pilot_samples,
    data_module_coords,
)
from colorqr.ldpc import get_ldpc_spec
from colorqr.spec import get_rs_spec, grid_size


def test_ldpc_preserves_exact_capacity_across_all_160_specs() -> None:
    for v in range(1, 41):
        for ec in ECLevel:
            rs = get_rs_spec(v, ec)
            ld = get_ldpc_spec(v, ec)
            assert ld.data_bytes == rs.total_data_codewords
            assert ld.ec_bytes == rs.total_ec_codewords
            assert ld.total_bytes == rs.total_codewords
            assert ld.m_bits >= 152


def test_hybrid_timing_keeps_green_alternation_and_all_8_colors_v1_to_v40() -> None:
    for v in (1, 2, 5, 7, 15, 40):
        cmy, _ = build_base_grid(v, hybrid_color_pilots=True)
        n = grid_size(v)
        for i in range(8, n - 8):
            expected_m = 1 if (i % 2 == 0) else 0
            assert int(cmy[6, i, 1]) == expected_m
            assert int(cmy[i, 6, 1]) == expected_m

        _, _, idx = color_pilot_samples(v)
        assert set(idx.tolist()) == set(range(8))


def test_unified_format_never_collides_with_float_audio_format() -> None:
    # Audio encode -> never rejected as standard
    for ec in ECLevel:
        c15 = encode_format_bits(ec, 0, format_mask=AUDIO_FORMAT_MASK)
        assert try_decode_audio_format_samples(((c15, c15), (c15, c15), (c15, c15))) is not None

    # Every Standard (ec, mask_id) -> never mistaken for Float Audio
    for ec in ECLevel:
        for mask_id in range(0, 128, 7):
            c45 = encode_unified_format_45(ec, mask_id)
            ch_vals = [0, 0, 0]
            for idx in range(15):
                for ch in range(3):
                    bit = (c45 >> (44 - (idx * 3 + ch))) & 1
                    ch_vals[ch] = (ch_vals[ch] << 1) | bit
            pairs = (
                (ch_vals[0], ch_vals[0]),
                (ch_vals[1], ch_vals[1]),
                (ch_vals[2], ch_vals[2]),
            )
            assert try_decode_audio_format_samples(pairs) is None


def test_ldpc_stage1_survives_100_percent_yellow_channel_wipeout() -> None:
    payload = "100% Yellow channel destruction survived in binary Stage-1 decode!"
    mat = encode_matrix(payload, ec_level=ECLevel.H, version=6, compress="off")
    corrupted = mat.cmy.copy()
    dr, dc = data_module_coords(6)
    corrupted[dr, dc, 2] ^= 1  # Invert ALL Yellow bits across entire data region

    spec = get_ldpc_spec(6, ECLevel.H)
    num_tx_px = spec.total_bits // 3
    res = decode_matrix(corrupted)
    assert res.text == payload
    assert res.corrected_errors == num_tx_px


def test_ldpc_bicm_id_survives_high_gaussian_rgb_noise() -> None:
    rng = np.random.default_rng(31415)
    payload = "Soft BICM-ID QC-LDPC excels under severe AWGN RGB noise!"
    mat = encode_matrix(payload, ec_level=ECLevel.M, version=5, compress="off")
    rgb = mat.to_rgb_array().astype(np.float64)

    for sigma in (62.0, 74.0):
        noisy = np.clip(rgb + rng.normal(0.0, sigma, size=rgb.shape), 0.0, 255.0)
        res = decode_rgb_grid(noisy)
        assert res.text == payload


def test_optical_yellow_crush_crosstalk_nonlinear_vignette_and_burst_smudge() -> None:
    rng = np.random.default_rng(27182)
    payload = "ColorQR optical crosstalk, BR vignette, and contiguous smudge test!"
    mat = encode_matrix(payload, ec_level=ECLevel.M, version=6, compress="off")
    rgb = mat.to_rgb_array().astype(np.float64)
    n = mat.size

    # 1. Strong crosstalk + warm offset + 65% Blue/Yellow attenuation + asymmetric noise
    mix = np.array(
        [
            [0.82, 0.14, 0.04],
            [0.06, 0.80, 0.14],
            [0.10, 0.22, 0.36],
        ],
        dtype=np.float64,
    )
    xtalk = rgb @ mix.T + np.array([15.0, 8.0, 12.0])
    xtalk += rng.normal(0.0, [16.0, 12.0, 38.0], size=rgb.shape)
    res1 = decode_rgb_grid(np.clip(xtalk, 0.0, 255.0))
    assert res1.text == payload

    # 2. Nonlinear bottom-right vignette darkening corner to ~28% brightness
    r, c = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n), indexing="ij")
    vignette = 1.0 - 0.72 * (r * c)
    vig_rgb = np.clip(rgb * vignette[:, :, None] + 15.0 * (r * c)[:, :, None], 0.0, 255.0)
    res2 = decode_rgb_grid(vig_rgb)
    assert res2.text == payload

    # 3. Contiguous 8x8 neutral grey burst smudge (64 modules = 192 bits erased)
    smudged = rgb.copy()
    smudged[15:23, 15:23, :] = 128.0
    res3 = decode_rgb_grid(smudged)
    assert res3.text == payload


def test_pass2_wiener_psf_deconvolution_rescues_heavy_blur_and_jpeg() -> None:
    payload = "Wiener PSF Pass-2 rescues heavy optical defocus + JPEG artifacts!"
    mat = encode_matrix(payload, ec_level=ECLevel.M, version=5, compress="off")
    img = render_png(mat, module_size=8, quiet_zone=4)

    blurred = img.filter(ImageFilter.GaussianBlur(radius=2.2))
    buf = io.BytesIO()
    blurred.save(buf, format="JPEG", quality=65)
    buf.seek(0)
    res = decode_image(Image.open(buf))
    assert res.text == payload
