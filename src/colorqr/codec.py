"""High-level ColorQR encode and 3-stage decode orchestration API."""

from __future__ import annotations

import os
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from colorqr.audio_codec import (
    decode_audio_header_rs,
    encode_pcm16_wav,
    load_wav_file,
    prepare_continuous_audio_samples,
    reconstruct_pcm16_from_calibrated_strips,
)
from colorqr.calibration import classify_rgb_grid
from colorqr.data_encoding import (
    decode_data_codewords_with_meta,
    select_version_and_encode_data,
)
from colorqr.float_calibration import (
    apply_audio_calibration,
    binarize_grid_with_corners,
    calibrate_header_to_cmy_bits,
    fit_audio_calibration_model,
)
from colorqr.format_info import (
    AUDIO_FORMAT_MASK,
    decode_format_info_auto,
    decode_format_info_channels,
    decode_version_info,
)
from colorqr.image_io import (
    image_to_rgb_grid_and_box,
    render_png,
    sample_audio_strips_from_box,
)
from colorqr.layout import (
    apply_audio_format_info,
    audio_serpentine_coords,
    build_audio_base_grid,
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
from colorqr.spec import (
    AUDIO_DEFAULT_SUB_PX,
    AUDIO_STRIP_SCALE,
    MIN_AUDIO_VERSION,
    data_module_count,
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
    sub_px: int = AUDIO_DEFAULT_SUB_PX,
) -> ColorQRMatrix:
    """Encode PCM/WAV audio into an unmasked 1px continuous RGB column strip ColorQRMatrix."""
    ec = ECLevel.parse(ec_level)
    pcm16, src_rate = _load_audio_input(audio, sample_rate)

    sel_version, hdr_rs30, s_norm, _, _, total_samples, _ = (
        prepare_continuous_audio_samples(
            pcm16,
            src_rate,
            profile=profile,
            target_sample_rate=target_sample_rate,
            sub_px=sub_px,
            version=version,
        )
    )

    _, base_rgb_float, _ = build_audio_base_grid(sel_version)
    apply_audio_format_info(base_rgb_float, ec, mask_idx=0)
    (hdr_r, hdr_c), (strip_r, strip_c, is_down, _, _) = audio_serpentine_coords(sel_version)

    hdr_cmy = pack_codewords_to_cmy_bits(hdr_rs30, hdr_r.size)
    base_rgb_float[hdr_r, hdr_c] = (1.0 - hdr_cmy).astype(np.float64)

    n = base_rgb_float.shape[0]
    audio_pixels = np.repeat(base_rgb_float, sub_px, axis=0)

    n_strip_mods = strip_r.size
    row_triplets = np.full((n_strip_mods * sub_px, 3), 0.5, dtype=np.float64)
    flat_triplets = row_triplets.reshape(-1)
    flat_triplets[:total_samples] = np.clip(0.5 + AUDIO_STRIP_SCALE * s_norm, 0.0, 1.0)

    for i in range(n_strip_mods):
        r = int(strip_r[i])
        c = int(strip_c[i])
        seg = row_triplets[i * sub_px : (i + 1) * sub_px]
        if not bool(is_down[i]):
            seg = seg[::-1]
        audio_pixels[r * sub_px : (r + 1) * sub_px, c] = seg
        base_rgb_float[r, c] = np.mean(seg, axis=0)

    final_cmy = (base_rgb_float < 0.5).astype(np.uint8)
    return ColorQRMatrix(
        version=sel_version,
        ec_level=ec,
        masks=(0, 0, 0),
        cmy=final_cmy,
        is_audio=True,
        rgb_float=base_rgb_float.astype(np.float32),
        audio_pixels=audio_pixels.astype(np.float32),
        audio_sub_px=sub_px,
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
    sub_px: int | None = None,
    module_size: int = AUDIO_DEFAULT_SUB_PX,
    quiet_zone: int = 4,
) -> Image.Image:
    """Encode audio into a continuous 1px column strip ColorQR PNG image."""
    eff_sub_px = sub_px if sub_px is not None else max(1, min(63, int(module_size)))
    matrix = encode_audio_matrix(
        audio,
        sample_rate=sample_rate,
        ec_level=ec_level,
        version=version,
        profile=profile,
        target_sample_rate=target_sample_rate,
        sub_px=eff_sub_px,
    )
    img = render_png(matrix, module_size=module_size, quiet_zone=quiet_zone)
    if output_path is not None:
        img.save(output_path, format="PNG")
    return img


def decode_audio_matrix(matrix: ColorQRMatrix) -> DecodeResult:
    """Stage 1 decoder: decode directly from a continuous ColorQRMatrix with audio_pixels."""
    if not matrix.is_audio or matrix.audio_pixels is None:
        raise DecodeError("Matrix is not a continuous Audio ColorQRMatrix")
    arr = np.asarray(matrix.audio_pixels, dtype=np.float64)
    n = matrix.size
    sub_px = max(1, int(matrix.audio_sub_px))
    if arr.shape != (n * sub_px, n, 3):
        raise DecodeError(
            f"Expected audio_pixels shape {(n * sub_px, n, 3)}, got {arr.shape}"
        )

    bin_cmy = np.asarray(matrix.cmy, dtype=np.uint8)
    if matrix.version >= 7:
        decode_version_info(read_version_info_samples(bin_cmy), expected_version=matrix.version)
    ec_level, masks, fmt_bit_errors = decode_format_info_channels(
        read_format_info_samples(bin_cmy), format_mask=AUDIO_FORMAT_MASK
    )

    (hdr_r, hdr_c), (strip_r, strip_c, is_down, touches_enter, touches_exit) = (
        audio_serpentine_coords(matrix.version)
    )
    hdr_cmy = bin_cmy[hdr_r, hdr_c]
    hdr_cw = unpack_cmy_bits_to_codewords(hdr_cmy, 30)
    profile, hdr_sub_px, sample_rate, total_samples, peak_pcm16, hdr_err = (
        decode_audio_header_rs(hdr_cw)
    )
    if hdr_sub_px != sub_px:
        raise DecodeError(f"Matrix audio_sub_px={sub_px} != header sub_px={hdr_sub_px}")

    n_mods = strip_r.size
    strips = np.empty((n_mods * sub_px, 3), dtype=np.float64)
    for i in range(n_mods):
        r = int(strip_r[i])
        c = int(strip_c[i])
        seg = arr[r * sub_px : (r + 1) * sub_px, c]
        if not bool(is_down[i]):
            seg = seg[::-1]
        strips[i * sub_px : (i + 1) * sub_px] = seg

    pcm16 = reconstruct_pcm16_from_calibrated_strips(
        strips,
        touches_enter,
        touches_exit,
        sub_px,
        sample_rate,
        total_samples,
        peak_pcm16,
        psf_alpha=0.0,
        apply_highpass=False,
    )
    wav_bytes = encode_pcm16_wav(pcm16, sample_rate)
    audio_info = AudioDecodeInfo(
        sample_rate=sample_rate,
        profile=profile,
        pcm16=pcm16,
        duration_sec=float(pcm16.size) / float(sample_rate),
        sub_px=sub_px,
        total_samples=total_samples,
        peak_pcm16=peak_pcm16,
        header_corrected_errors=hdr_err,
    )
    return DecodeResult(
        data=wav_bytes,
        version=matrix.version,
        ec_level=ec_level,
        masks=masks,
        modes=(),
        compressed=False,
        corrected_errors=hdr_err,
        format_bit_errors=fmt_bit_errors,
        extension="wav",
        audio=audio_info,
    )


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


def decode_audio_from_grid_and_box(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
    box: NDArray[np.floating] | NDArray[np.integer] | None = None,
) -> DecodeResult:
    """Calibrate and decode a Continuous 1px Column Audio ColorQR from (rgb_grid, box)."""
    arr = np.asarray(rgb_grid, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1] or arr.shape[2] != 3:
        raise DecodeError(f"Expected square (N, N, 3) RGB grid, got shape {arr.shape}")
    n = arr.shape[0]
    try:
        version = version_from_size(n)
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

    ec_level, masks, fmt_bit_errors = decode_format_info_channels(
        read_format_info_samples(bin_cmy), format_mask=AUDIO_FORMAT_MASK
    )

    (hdr_r, hdr_c), (strip_r, strip_c, is_down, touches_enter, touches_exit) = (
        audio_serpentine_coords(version)
    )

    model = None
    last_exc: Exception | None = None
    decoded_hdr = None
    for use_br in (True, False):
        try:
            cand_model = fit_audio_calibration_model(arr, use_br_alignment=use_br)
            for hdr_cmy in (
                calibrate_header_to_cmy_bits(arr, hdr_r, hdr_c, cand_model),
                bin_cmy[hdr_r, hdr_c],
            ):
                try:
                    hdr_cw = unpack_cmy_bits_to_codewords(hdr_cmy, 30)
                    decoded_hdr = decode_audio_header_rs(hdr_cw)
                    model = cand_model
                    break
                except (DecodeError, FormatError, ReedSolomonError) as exc:
                    last_exc = exc
            if decoded_hdr is not None:
                break
        except (DecodeError, FormatError, ReedSolomonError) as exc:
            last_exc = exc

    if decoded_hdr is None or model is None:
        raise (last_exc if last_exc is not None else DecodeError("Failed to decode audio header"))

    profile, sub_px, sample_rate, total_samples, peak_pcm16, hdr_err = decoded_hdr

    if box is not None:
        box_arr = np.asarray(box, dtype=np.float64)
        raw_rgb, r_coords, c_coords = sample_audio_strips_from_box(
            box_arr, n, strip_r, strip_c, is_down, sub_px
        )
    elif sub_px == 1:
        raw_rgb = arr[strip_r, strip_c]
        r_coords = strip_r.astype(np.float64)
        c_coords = strip_c.astype(np.float64)
    else:
        raise DecodeError(
            "Continuous 1px audio symbol (sub_px > 1) requires image/pixel sampling (use decode_image)"
        )

    calibrated_rows = apply_audio_calibration(raw_rgb, r_coords, c_coords, model)
    pcm16 = reconstruct_pcm16_from_calibrated_strips(
        calibrated_rows,
        touches_enter,
        touches_exit,
        sub_px,
        sample_rate,
        total_samples,
        peak_pcm16,
        psf_alpha=model.psf_alpha,
        apply_highpass=model.is_degraded,
    )
    wav_bytes = encode_pcm16_wav(pcm16, sample_rate)
    audio_info = AudioDecodeInfo(
        sample_rate=sample_rate,
        profile=profile,
        pcm16=pcm16,
        duration_sec=float(pcm16.size) / float(sample_rate),
        sub_px=sub_px,
        total_samples=total_samples,
        peak_pcm16=peak_pcm16,
        header_corrected_errors=hdr_err,
    )
    return DecodeResult(
        data=wav_bytes,
        version=version,
        ec_level=ec_level,
        masks=masks,
        modes=(),
        compressed=False,
        corrected_errors=hdr_err,
        format_bit_errors=fmt_bit_errors,
        extension="wav",
        audio=audio_info,
    )


def decode_rgb_grid(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
    *,
    spatial_interpolation: bool = True,
) -> DecodeResult:
    """Stage 2 decoder: auto-detect standard ColorQR (or sub_px=1 audio grid) and decode."""
    arr = np.asarray(rgb_grid, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1] or arr.shape[2] != 3:
        raise DecodeError(f"Expected square (N, N, 3) RGB grid, got shape {arr.shape}")

    bin_cmy = binarize_grid_with_corners(arr)
    try:
        _, _, _, is_audio = decode_format_info_auto(read_format_info_samples(bin_cmy))
    except (DecodeError, FormatError):
        is_audio = False

    if is_audio:
        return decode_audio_from_grid_and_box(arr, box=None)

    try:
        cmy_grid = classify_rgb_grid(arr, spatial_interpolation=spatial_interpolation)
        return decode_matrix(cmy_grid)
    except (DecodeError, FormatError, ReedSolomonError) as std_exc:
        try:
            return decode_audio_from_grid_and_box(arr, box=None)
        except (DecodeError, FormatError, ReedSolomonError):
            raise std_exc


def decode_image(
    image_or_path: Image.Image | str | os.PathLike[str] | NDArray[np.uint8],
    *,
    spatial_interpolation: bool = True,
) -> DecodeResult:
    """Stage 3 decoder: extract grid + full-resolution strips from an image and decode."""
    rgb_grid, box = image_to_rgb_grid_and_box(image_or_path)
    bin_cmy = binarize_grid_with_corners(rgb_grid)
    try:
        _, _, _, is_audio = decode_format_info_auto(read_format_info_samples(bin_cmy))
    except (DecodeError, FormatError):
        is_audio = False

    if is_audio:
        return decode_audio_from_grid_and_box(rgb_grid, box=box)

    try:
        cmy_grid = classify_rgb_grid(rgb_grid, spatial_interpolation=spatial_interpolation)
        return decode_matrix(cmy_grid)
    except (DecodeError, FormatError, ReedSolomonError) as std_exc:
        try:
            return decode_audio_from_grid_and_box(rgb_grid, box=box)
        except (DecodeError, FormatError, ReedSolomonError):
            raise std_exc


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
