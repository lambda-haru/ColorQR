"""High-level ColorQR encode and 3-stage decode orchestration API."""

from __future__ import annotations

import os
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from colorqr.calibration import classify_rgb_grid
from colorqr.data_encoding import (
    decode_data_codewords_with_meta,
    select_version_and_encode_data,
)
from colorqr.format_info import decode_format_info_channels, decode_version_info
from colorqr.image_io import image_to_rgb_grid, render_png
from colorqr.layout import (
    build_base_grid,
    data_module_coords,
    mask_patterns,
    pack_codewords_to_cmy_bits,
    read_format_info_samples,
    read_version_info_samples,
    select_best_masks_and_apply,
    unpack_cmy_bits_to_codewords,
)
from colorqr.rs import rs_deinterleave_and_decode, rs_encode_and_interleave
from colorqr.spec import data_module_count, get_rs_spec, grid_size, version_from_size
from colorqr.types import ColorQRMatrix, DecodeError, DecodeResult, ECLevel


def encode_matrix(
    data: str | bytes,
    ec_level: ECLevel | str = ECLevel.M,
    version: int | None = None,
    compress: str = "auto",
    masks: tuple[int, int, int] | None = None,
    *,
    extension: str | None = None,
) -> ColorQRMatrix:
    """Encode a string or byte payload into a ColorQRMatrix."""
    ec = ECLevel.parse(ec_level)
    if masks is not None:
        if len(masks) != 3 or any(not (0 <= m <= 7) for m in masks):
            raise ValueError(f"masks must be a 3-tuple of ints in 0..7, got {masks!r}")

    sel_version, data_cw, _, _ = select_version_and_encode_data(
        data, ec, version=version, compress=compress, extension=extension
    )
    spec = get_rs_spec(sel_version, ec)
    codewords = rs_encode_and_interleave(data_cw, spec)

    base_cmy, func_mask = build_base_grid(sel_version)
    data_rows, data_cols = data_module_coords(sel_version)
    cmy_bits = pack_codewords_to_cmy_bits(codewords, data_rows.size)
    base_cmy[data_rows, data_cols] = cmy_bits

    final_cmy, chosen_masks = select_best_masks_and_apply(
        base_cmy, func_mask, ec, forced_masks=masks
    )
    return ColorQRMatrix(
        version=sel_version,
        ec_level=ec,
        masks=chosen_masks,
        cmy=final_cmy,
    )


def encode_to_png(
    data: str | bytes,
    output_path: str | os.PathLike[str] | None = None,
    *,
    ec_level: ECLevel | str = ECLevel.M,
    version: int | None = None,
    compress: str = "auto",
    module_size: int = 10,
    quiet_zone: int = 4,
    masks: tuple[int, int, int] | None = None,
    extension: str | None = None,
) -> Image.Image:
    """Encode payload into a ColorQR symbol and render/optionally save as sRGB PNG."""
    matrix = encode_matrix(
        data,
        ec_level=ec_level,
        version=version,
        compress=compress,
        masks=masks,
        extension=extension,
    )
    img = render_png(matrix, module_size=module_size, quiet_zone=quiet_zone)
    if output_path is not None:
        img.save(output_path, format="PNG")
    return img


def decode_matrix(cmy_grid: NDArray[np.uint8] | NDArray[np.integer]) -> DecodeResult:
    """Stage 1 decoder: decode directly from an (N, N, 3) binary CMY bit array."""
    cmy = np.asarray(cmy_grid)
    if cmy.ndim != 3 or cmy.shape[0] != cmy.shape[1] or cmy.shape[2] != 3:
        raise DecodeError(f"Expected square (N, N, 3) CMY grid, got shape {cmy.shape}")
    if np.any((cmy != 0) & (cmy != 1)):
        raise DecodeError("CMY matrix values must be strictly 0 or 1")

    cmy_u8 = cmy.astype(np.uint8, copy=False)
    try:
        version = version_from_size(cmy_u8.shape[0])
    except ValueError as exc:
        raise DecodeError(str(exc)) from exc

    if version >= 7:
        v_samples = read_version_info_samples(cmy_u8)
        decode_version_info(v_samples, expected_version=version)

    fmt_samples = read_format_info_samples(cmy_u8)
    ec_level, masks, fmt_bit_errors = decode_format_info_channels(fmt_samples)

    spec = get_rs_spec(version, ec_level)
    data_rows, data_cols = data_module_coords(version)
    patterns = mask_patterns(version)

    unmasked_bits = np.empty((data_rows.size, 3), dtype=np.uint8)
    for ch in range(3):
        unmasked_bits[:, ch] = (
            cmy_u8[data_rows, data_cols, ch] ^ patterns[masks[ch], data_rows, data_cols]
        )

    codewords = unpack_cmy_bits_to_codewords(unmasked_bits, spec.total_codewords)
    data_cw, corrected_errors = rs_deinterleave_and_decode(codewords, spec)
    raw_bytes, modes, compressed, extension = decode_data_codewords_with_meta(
        data_cw, version
    )

    return DecodeResult(
        data=raw_bytes,
        version=version,
        ec_level=ec_level,
        masks=masks,
        modes=modes,
        compressed=compressed,
        corrected_errors=corrected_errors,
        format_bit_errors=fmt_bit_errors,
        extension=extension,
    )


def decode_rgb_grid(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
    *,
    spatial_interpolation: bool = True,
) -> DecodeResult:
    """Stage 2 decoder: calibrate (N, N, 3) module RGB samples via finder patches and decode."""
    cmy_grid = classify_rgb_grid(rgb_grid, spatial_interpolation=spatial_interpolation)
    return decode_matrix(cmy_grid)


def decode_image(
    image_or_path: Image.Image | str | os.PathLike[str] | NDArray[np.uint8],
    *,
    spatial_interpolation: bool = True,
) -> DecodeResult:
    """Stage 3 decoder: extract module grid from a clean image/PNG and decode."""
    rgb_grid = image_to_rgb_grid(image_or_path)
    return decode_rgb_grid(rgb_grid, spatial_interpolation=spatial_interpolation)


def capacity_info(version: int, ec_level: ECLevel | str) -> dict[str, int | str]:
    """Return capacity and RS block comparison between ColorQR and standard QR."""
    ec = ECLevel.parse(ec_level)
    spec = get_rs_spec(version, ec)
    return {
        "version": version,
        "size": grid_size(version),
        "ec_level": ec.value,
        "data_modules": data_module_count(version),
        "colorqr_data_bytes": spec.total_data_codewords,
        "standard_qr_data_bytes": spec.std_data_codewords,
        "colorqr_total_bytes": spec.total_codewords,
        "standard_qr_total_bytes": spec.std_total_codewords,
        "ec_per_block": spec.ec_per_block,
        "total_blocks": spec.total_blocks,
    }
