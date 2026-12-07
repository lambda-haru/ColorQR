"""Tests for Stage 2 color calibration and Stage 3 PNG rendering / image sampling."""

import io
import numpy as np
import pytest
from PIL import Image

from colorqr import (
    ECLevel,
    decode_image,
    decode_rgb_grid,
    encode_matrix,
    encode_to_png,
    render_png,
)


def test_stage2_calibration_under_channel_crosstalk_and_color_cast() -> None:
    payload = "Color calibration test with crosstalk & warm cast 日本語123"
    matrix = encode_matrix(payload, ec_level=ECLevel.M, version=3)
    ideal_rgb = matrix.to_rgb_array().astype(np.float64)

    # Apply realistic print/camera channel crosstalk + warm tint + offset
    mix = np.array(
        [
            [0.80, 0.12, 0.05],
            [0.08, 0.78, 0.14],
            [0.04, 0.15, 0.72],
        ],
        dtype=np.float64,
    )
    shifted = ideal_rgb @ mix.T + np.array([18.0, 12.0, 5.0])
    shifted = np.clip(shifted, 0.0, 255.0)

    res = decode_rgb_grid(shifted, spatial_interpolation=False)
    assert res.text == payload


def test_stage2_spatial_affine_interpolation_handles_lighting_gradient() -> None:
    payload = "Affine 3-corner calibration beats strong lighting gradient across grid!"
    matrix = encode_matrix(payload, ec_level=ECLevel.M, version=5)
    ideal_rgb = matrix.to_rgb_array().astype(np.float64)
    n = matrix.size

    r, c = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n), indexing="ij")
    # Strong linear illumination falloff + warm-to-cool color temperature shift
    gain = np.stack(
        [
            1.0 - 0.45 * c - 0.20 * r,
            0.85 - 0.25 * c - 0.30 * r,
            0.60 + 0.35 * c - 0.15 * r,
        ],
        axis=2,
    )
    bias = np.stack(
        [
            30.0 * r,
            15.0 * c,
            25.0 * (1.0 - c),
        ],
        axis=2,
    )
    degraded = np.clip(ideal_rgb * gain + bias, 0.0, 255.0)

    # Spatial interpolation should decode cleanly with 0 errors
    res = decode_rgb_grid(degraded, spatial_interpolation=True)
    assert res.text == payload
    assert res.corrected_errors == 0


@pytest.mark.parametrize("module_size", [1, 2, 5, 10])
@pytest.mark.parametrize("quiet_zone", [0, 4])
def test_png_roundtrip_various_sizes_and_quiet_zones(
    tmp_path, module_size: int, quiet_zone: int
) -> None:
    payload = f"PNG test ms={module_size} qz={quiet_zone} 日本語"
    out_file = tmp_path / f"qr_{module_size}_{quiet_zone}.png"
    img = encode_to_png(
        payload,
        out_file,
        ec_level=ECLevel.M,
        module_size=module_size,
        quiet_zone=quiet_zone,
    )
    assert out_file.exists()
    assert img.mode == "RGB"

    res = decode_image(out_file)
    assert res.text == payload
    assert res.corrected_errors == 0


def test_image_roundtrip_non_integer_resize_and_jpeg_compression() -> None:
    payload = "Resized and JPEG-compressed ColorQR test 2026!"
    matrix = encode_matrix(payload, ec_level=ECLevel.Q, version=4)
    img = render_png(matrix, module_size=10, quiet_zone=4)

    # Non-integer resize (e.g. 330x330 -> 397x397 -> module_size ~ 9.68)
    resized = img.resize((397, 397), resample=Image.Resampling.BILINEAR)
    # Save & reload as lossy JPEG quality=75
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=75)
    buf.seek(0)
    jpeg_img = Image.open(buf)

    res = decode_image(jpeg_img)
    assert res.text == payload
