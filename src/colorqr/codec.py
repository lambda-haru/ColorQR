"""High-level ColorQR encode and 3-stage decode orchestration API."""

from __future__ import annotations

import os
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from colorqr.audio_codec import (
    decode_audio_payload_with_plc,
    encode_audio_payload,
    encode_pcm16_wav,
    load_wav_file,
    select_audio_version_and_pack,
)
from colorqr.calibration import classify_rgb_grid
from colorqr.data_encoding import (
    decode_data_codewords_with_meta,
    select_version_and_encode_data,
)
from colorqr.float_calibration import (
    binarize_grid_with_corners,
    calibrate_rgb_grid_to_audio_levels,
)
from colorqr.format_info import (
    AUDIO_FORMAT_MASK,
    decode_format_info_auto,
    decode_format_info_channels,
    decode_version_info,
)
from colorqr.image_io import image_to_rgb_grid, render_png
from colorqr.layout import (
    audio_data_module_coords,
    build_audio_base_grid,
    build_base_grid,
    data_module_coords,
    mask_patterns,
    pack_codewords_to_audio_levels,
    pack_codewords_to_cmy_bits,
    read_format_info_samples,
    read_version_info_samples,
    select_best_audio_masks_and_apply,
    select_best_masks_and_apply,
    unpack_audio_levels_to_codewords,
    unpack_cmy_bits_to_codewords,
)
from colorqr.rs import (
    rs_deinterleave_and_decode,
    rs_deinterleave_and_decode_tolerant,
    rs_encode_and_interleave,
)
from colorqr.spec import (
    AUDIO_CHANNEL_LEVELS,
    MIN_AUDIO_VERSION,
    data_module_count,
    get_audio_rs_spec,
    get_rs_spec,
    grid_size,
    version_from_size,
)
from colorqr.types import (
    AudioDecodeInfo,
    AudioProfile,
    ColorQRMatrix,
    DecodeError,
    DecodeResult,
    ECLevel,
    FormatError,
    ReedSolomonError,
)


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


def _load_audio_input(
    audio: str | os.PathLike[str] | bytes | NDArray[np.int16] | NDArray[np.floating],
    sample_rate: int | None,
) -> tuple[NDArray[np.int16], int]:
    if isinstance(audio, (str, os.PathLike, bytes, bytearray)):
        if isinstance(audio, (bytes, bytearray)):
            return load_wav_file(bytes(audio))
        return load_wav_file(audio)
    if sample_rate is None:
        raise ValueError("sample_rate is required when encoding a PCM numpy array")
    arr = np.asarray(audio)
    if np.issubdtype(arr.dtype, np.floating):
        pcm16 = np.rint(np.clip(arr.reshape(-1), -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        pcm16 = np.asarray(arr.reshape(-1), dtype=np.int16)
    return pcm16, int(sample_rate)


def encode_audio_matrix(
    audio: str | os.PathLike[str] | bytes | NDArray[np.int16] | NDArray[np.floating],
    sample_rate: int | None = None,
    *,
    ec_level: ECLevel | str = ECLevel.M,
    version: int | None = None,
    profile: AudioProfile | str = AudioProfile.BALANCED,
    target_sample_rate: int | None = None,
    bits_per_sample: int | None = None,
    masks: tuple[int, int, int] | None = None,
) -> ColorQRMatrix:
    """Encode PCM/WAV audio into a 6-bit/module continuous-float Audio ColorQRMatrix."""
    ec = ECLevel.parse(ec_level)
    if masks is not None:
        if len(masks) != 3 or any(not (0 <= m <= 7) for m in masks):
            raise ValueError(f"masks must be a 3-tuple of ints in 0..7, got {masks!r}")

    pcm16, src_rate = _load_audio_input(audio, sample_rate)
    payload, _, _, _ = encode_audio_payload(
        pcm16,
        src_rate,
        profile=profile,
        target_sample_rate=target_sample_rate,
        bits_per_sample=bits_per_sample,
    )
    sel_version, data_cw = select_audio_version_and_pack(payload, ec, version=version)
    spec = get_audio_rs_spec(sel_version, ec)
    codewords = rs_encode_and_interleave(data_cw, spec)

    base_cmy, base_rgb_float, func_mask = build_audio_base_grid(sel_version)
    data_rows, data_cols = audio_data_module_coords(sel_version)
    levels = pack_codewords_to_audio_levels(codewords, data_rows.size)

    n = base_cmy.shape[0]
    base_levels = np.zeros((n, n, 3), dtype=np.uint8)
    base_levels[data_rows, data_cols] = levels

    final_rgb_float, chosen_masks = select_best_audio_masks_and_apply(
        base_rgb_float,
        base_levels,
        func_mask,
        ec,
        forced_masks=masks,
    )
    final_cmy = (final_rgb_float < 0.5).astype(np.uint8)
    return ColorQRMatrix(
        version=sel_version,
        ec_level=ec,
        masks=chosen_masks,
        cmy=final_cmy,
        is_audio=True,
        rgb_float=final_rgb_float.astype(np.float32),
    )


def encode_audio_to_png(
    audio: str | os.PathLike[str] | bytes | NDArray[np.int16] | NDArray[np.floating],
    output_path: str | os.PathLike[str] | None = None,
    *,
    sample_rate: int | None = None,
    ec_level: ECLevel | str = ECLevel.M,
    version: int | None = None,
    profile: AudioProfile | str = AudioProfile.BALANCED,
    target_sample_rate: int | None = None,
    bits_per_sample: int | None = None,
    module_size: int = 10,
    quiet_zone: int = 4,
    masks: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Encode audio into a continuous-float ColorQR symbol and render/optionally save PNG."""
    matrix = encode_audio_matrix(
        audio,
        sample_rate=sample_rate,
        ec_level=ec_level,
        version=version,
        profile=profile,
        target_sample_rate=target_sample_rate,
        bits_per_sample=bits_per_sample,
        masks=masks,
    )
    img = render_png(matrix, module_size=module_size, quiet_zone=quiet_zone)
    if output_path is not None:
        img.save(output_path, format="PNG")
    return img


def _decode_audio_levels_grid(
    levels_grid: NDArray[np.uint8],
    version: int,
    ec_level: ECLevel,
    masks: tuple[int, int, int],
    fmt_bit_errors: int,
) -> DecodeResult:
    spec = get_audio_rs_spec(version, ec_level)
    data_rows, data_cols = audio_data_module_coords(version)
    patterns = mask_patterns(version)

    unmasked = np.empty((data_rows.size, 3), dtype=np.uint8)
    for ch, num_levels in enumerate(AUDIO_CHANNEL_LEVELS):
        max_lvl = num_levels - 1
        raw_lvl = levels_grid[data_rows, data_cols, ch].astype(np.uint8)
        mask_bits = patterns[masks[ch], data_rows, data_cols] == 1
        unmasked[:, ch] = np.where(mask_bits, max_lvl - raw_lvl, raw_lvl)

    codewords = unpack_audio_levels_to_codewords(unmasked, spec.total_codewords)
    data_cw, valid_mask, corrected_errors, failed_blocks = (
        rs_deinterleave_and_decode_tolerant(codewords, spec)
    )
    (
        pcm16,
        sample_rate,
        bits_per_sample,
        profile,
        total_frames,
        plc_frames,
        audio_bytes,
    ) = decode_audio_payload_with_plc(data_cw, valid_mask)
    wav_bytes = encode_pcm16_wav(pcm16, sample_rate)
    audio_info = AudioDecodeInfo(
        sample_rate=sample_rate,
        bits_per_sample=bits_per_sample,
        profile=profile,
        pcm16=pcm16,
        duration_sec=float(pcm16.size) / float(sample_rate),
        total_frames=total_frames,
        plc_frames=plc_frames,
        failed_rs_blocks=failed_blocks,
        total_rs_blocks=spec.total_blocks,
        audio_data_bytes=audio_bytes,
    )
    return DecodeResult(
        data=wav_bytes,
        version=version,
        ec_level=ec_level,
        masks=masks,
        modes=(),
        compressed=False,
        corrected_errors=corrected_errors,
        format_bit_errors=fmt_bit_errors,
        extension="wav",
        audio=audio_info,
    )


def decode_audio_matrix(rgb_float: NDArray[np.floating]) -> DecodeResult:
    """Decode an ideal (N, N, 3) normalized [0, 1] float Audio ColorQR matrix."""
    arr = np.asarray(rgb_float, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1] or arr.shape[2] != 3:
        raise DecodeError(f"Expected square (N, N, 3) RGB float grid, got shape {arr.shape}")
    try:
        version = version_from_size(arr.shape[0])
    except ValueError as exc:
        raise DecodeError(str(exc)) from exc
    if version < MIN_AUDIO_VERSION:
        raise DecodeError(
            f"Audio ColorQR requires version >= {MIN_AUDIO_VERSION}, got V{version}"
        )

    bin_cmy = (arr < 0.5).astype(np.uint8)
    if version >= 7:
        v_samples = read_version_info_samples(bin_cmy)
        decode_version_info(v_samples, expected_version=version)

    fmt_samples = read_format_info_samples(bin_cmy)
    ec_level, masks, fmt_bit_errors = decode_format_info_channels(
        fmt_samples, format_mask=AUDIO_FORMAT_MASK
    )

    levels_grid = np.empty_like(bin_cmy, dtype=np.uint8)
    for ch, num_levels in enumerate(AUDIO_CHANNEL_LEVELS):
        max_lvl = num_levels - 1
        levels_grid[:, :, ch] = np.rint(
            np.clip(arr[:, :, ch], 0.0, 1.0) * float(max_lvl)
        ).astype(np.uint8)

    return _decode_audio_levels_grid(levels_grid, version, ec_level, masks, fmt_bit_errors)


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


_AUDIO_CALIBRATION_STRATEGIES: tuple[tuple[bool, bool, bool], ...] = (
    (True, True, True),
    (False, True, True),
    (True, False, True),
    (False, False, True),
)


def decode_audio_rgb_grid(rgb_grid: NDArray[np.floating] | NDArray[np.integer]) -> DecodeResult:
    """Calibrate an (N, N, 3) Audio ColorQR RGB grid and decode WAV audio with PLC."""
    arr = np.asarray(rgb_grid, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1] or arr.shape[2] != 3:
        raise DecodeError(f"Expected square (N, N, 3) RGB grid, got shape {arr.shape}")
    try:
        version = version_from_size(arr.shape[0])
    except ValueError as exc:
        raise DecodeError(str(exc)) from exc
    if version < MIN_AUDIO_VERSION:
        raise DecodeError(
            f"Audio ColorQR requires version >= {MIN_AUDIO_VERSION}, got V{version}"
        )

    bin_cmy = binarize_grid_with_corners(arr)
    if version >= 7:
        v_samples = read_version_info_samples(bin_cmy)
        decode_version_info(v_samples, expected_version=version)

    fmt_samples = read_format_info_samples(bin_cmy)
    ec_level, masks, fmt_bit_errors = decode_format_info_channels(
        fmt_samples, format_mask=AUDIO_FORMAT_MASK
    )

    best_res: DecodeResult | None = None
    best_score: tuple[int, int, int] | None = None
    last_exc: Exception | None = None

    for deblur, use_br, use_lut in _AUDIO_CALIBRATION_STRATEGIES:
        try:
            levels_grid = calibrate_rgb_grid_to_audio_levels(
                arr,
                deblur=deblur,
                use_br_alignment=use_br,
                use_pilot_lut=use_lut,
            )
            res = _decode_audio_levels_grid(
                levels_grid, version, ec_level, masks, fmt_bit_errors
            )
            assert res.audio is not None
            score = (
                res.audio.failed_rs_blocks,
                res.audio.plc_frames,
                res.corrected_errors,
            )
            if score == (0, 0, 0):
                return res
            if best_score is None or score < best_score:
                best_score = score
                best_res = res
        except (DecodeError, FormatError, ReedSolomonError) as exc:
            last_exc = exc

    if best_res is not None:
        return best_res
    assert last_exc is not None
    raise last_exc


def decode_rgb_grid(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
    *,
    spatial_interpolation: bool = True,
) -> DecodeResult:
    """Stage 2 decoder: auto-detect standard or float-audio ColorQR and decode."""
    arr = np.asarray(rgb_grid, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1] or arr.shape[2] != 3:
        raise DecodeError(f"Expected square (N, N, 3) RGB grid, got shape {arr.shape}")

    bin_cmy = binarize_grid_with_corners(arr)
    try:
        _, _, _, is_audio = decode_format_info_auto(read_format_info_samples(bin_cmy))
    except (DecodeError, FormatError):
        is_audio = False

    if is_audio:
        return decode_audio_rgb_grid(arr)

    try:
        cmy_grid = classify_rgb_grid(arr, spatial_interpolation=spatial_interpolation)
        return decode_matrix(cmy_grid)
    except (DecodeError, FormatError, ReedSolomonError) as std_exc:
        try:
            return decode_audio_rgb_grid(arr)
        except (DecodeError, FormatError, ReedSolomonError):
            raise std_exc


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
