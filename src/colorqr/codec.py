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
from colorqr.calibration import calibrate_rgb_to_llr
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
    decode_format_info_channels,
    decode_unified_format_binary,
    decode_unified_format_llr,
    decode_version_info,
    encode_unified_format_45,
    encode_version_bits,
    format_info_coords,
    try_decode_audio_format_samples,
    version_info_coords,
)
from colorqr.image_io import (
    image_to_rgb_grid_and_box,
    measure_box_focus_sharpness,
    measure_box_strip_noise,
    render_png,
    sample_audio_strips_from_box,
)
from colorqr.layout import (
    apply_audio_format_info,
    audio_serpentine_coords,
    build_audio_base_grid,
    build_base_grid,
    data_module_coords,
    mask_patterns_128,
    pack_codewords_to_cmy_bits,
    read_format_info_samples,
    read_unified_format_binary,
    read_unified_format_llr,
    read_version_info_samples,
    s_random_interleave_3d,
    select_best_mask_and_apply,
    unpack_cmy_bits_to_codewords,
)
from colorqr.ldpc import (
    get_ldpc_spec,
    ldpc_decode_bicm_id,
    ldpc_decode_binary,
    ldpc_encode_codewords,
)
from colorqr.spec import (
    AUDIO_DEFAULT_SUB_PX,
    AUDIO_STRIP_SCALE,
    CANONICAL_CMY,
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
    LDPCDecodeError,
    ReedSolomonError,
)

# Maps (mask_bits_3 in 0..7 [C<<2|M<<1|Y], unmasked_canon_idx in 0..7) -> masked_canon_idx
_CMY_BITS_TO_CANON_IDX = np.array([0, 3, 2, 6, 1, 5, 4, 7], dtype=np.intp)
_PERM_MASK_XOR = np.empty((8, 8), dtype=np.intp)
for _mc in range(8):
    _mvec = np.array([(_mc >> 2) & 1, (_mc >> 1) & 1, _mc & 1], dtype=np.uint8)
    for _ku in range(8):
        _vis = CANONICAL_CMY[_ku] ^ _mvec
        _PERM_MASK_XOR[_mc, _ku] = _CMY_BITS_TO_CANON_IDX[
            (int(_vis[0]) << 2) | (int(_vis[1]) << 1) | int(_vis[2])
        ]


def encode_matrix(
    data: str | bytes,
    ec_level: ECLevel | str = ECLevel.M,
    version: int | None = None,
    compress: str = "auto",
    mask_id: int | None = None,
    *,
    extension: str | None = None,
) -> ColorQRMatrix:
    """Encode a string or byte payload into a ColorQRMatrix."""
    ec = ECLevel.parse(ec_level)
    if mask_id is not None and not (0 <= mask_id <= 127):
        raise ValueError(f"mask_id must be in 0..127, got {mask_id!r}")

    sel_version, data_cw, _, _ = select_version_and_encode_data(
        data, ec, version=version, compress=compress, extension=extension
    )
    codewords = ldpc_encode_codewords(data_cw, sel_version, ec)
    tx_bits = np.unpackbits(np.frombuffer(codewords, dtype=np.uint8), bitorder="big")
    num_tx_px = tx_bits.size // 3

    base_cmy, func_mask = build_base_grid(sel_version, hybrid_color_pilots=True)
    data_rows, data_cols = data_module_coords(sel_version)
    tx_to_slot, _ = s_random_interleave_3d(sel_version, num_tx_px)

    grid_data_cmy = np.empty((data_rows.size, 3), dtype=np.uint8)
    tx_flat = np.empty(num_tx_px * 3, dtype=np.uint8)
    tx_flat[tx_to_slot] = tx_bits
    grid_data_cmy[:num_tx_px] = tx_flat.reshape(num_tx_px, 3)

    # Deterministic balanced canonical colors in remainder modules (0..7)
    rem = data_rows.size - num_tx_px
    if rem > 0:
        for j in range(rem):
            grid_data_cmy[num_tx_px + j] = CANONICAL_CMY[j & 7]

    base_cmy[data_rows, data_cols] = grid_data_cmy

    final_cmy, chosen_mask_id = select_best_mask_and_apply(
        base_cmy, func_mask, ec, forced_mask_id=mask_id
    )
    return ColorQRMatrix(
        version=sel_version,
        ec_level=ec,
        mask_id=chosen_mask_id,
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
    mask_id: int | None = None,
    extension: str | None = None,
) -> Image.Image:
    """Encode payload into a ColorQR symbol and render/optionally save as sRGB PNG."""
    matrix = encode_matrix(
        data,
        ec_level=ec_level,
        version=version,
        compress=compress,
        mask_id=mask_id,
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
        mask_id=0,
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
        mask_id=0,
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

    copy1_45, copy2_45 = read_unified_format_binary(cmy_u8)
    ec_level, mask_id, fmt_bit_errors = decode_unified_format_binary(copy1_45, copy2_45)

    spec = get_ldpc_spec(version, ec_level)
    num_tx_px = spec.total_bits // 3
    data_rows, data_cols = data_module_coords(version)
    pats128 = mask_patterns_128(version)

    dr_tx = data_rows[:num_tx_px]
    dc_tx = data_cols[:num_tx_px]
    unmasked_px = cmy_u8[dr_tx, dc_tx] ^ pats128[mask_id, dr_tx, dc_tx]
    tx_to_slot, tx_channels = s_random_interleave_3d(version, num_tx_px)
    rx_tx_bits = unmasked_px.reshape(-1)[tx_to_slot]

    data_cw, corrected_errors = ldpc_decode_binary(rx_tx_bits, tx_channels, version, ec_level)
    raw_bytes, modes, compressed, extension = decode_data_codewords_with_meta(
        data_cw, version
    )

    return DecodeResult(
        data=raw_bytes,
        version=version,
        ec_level=ec_level,
        mask_id=mask_id,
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
        focus_score = measure_box_focus_sharpness(box_arr, n)
        strip_noise = measure_box_strip_noise(box_arr, n, version)
    elif sub_px == 1:
        raw_rgb = arr[strip_r, strip_c]
        r_coords = strip_r.astype(np.float64)
        c_coords = strip_c.astype(np.float64)
        focus_score = 1.0
        strip_noise = 0.0
    else:
        raise DecodeError(
            "Continuous 1px audio symbol (sub_px > 1) requires image/pixel sampling (use decode_image)"
        )

    use_lowpass = model.is_degraded or (strip_noise > 0.0022)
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
        apply_lowpass=use_lowpass,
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
        psf_alpha=model.psf_alpha,
        focus_score=focus_score,
        noise_filtered=use_lowpass,
    )
    return DecodeResult(
        data=wav_bytes,
        version=version,
        ec_level=ec_level,
        mask_id=0,
        modes=(),
        compressed=False,
        corrected_errors=hdr_err,
        format_bit_errors=fmt_bit_errors,
        extension="wav",
        audio=audio_info,
    )


def _build_format_ref_coords(
    n: int, ec_level: ECLevel, mask_id: int
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.uint8]]:
    c45 = encode_unified_format_45(ec_level, mask_id)
    copy1, copy2 = format_info_coords(n)
    rows: list[int] = []
    cols: list[int] = []
    idxs: list[int] = []
    for idx in range(15):
        c_bit = (c45 >> (44 - idx * 3)) & 1
        m_bit = (c45 >> (44 - (idx * 3 + 1))) & 1
        y_bit = (c45 >> (44 - (idx * 3 + 2))) & 1
        col_idx = int(_CMY_BITS_TO_CANON_IDX[(c_bit << 2) | (m_bit << 1) | y_bit])
        for r_f, c_f in (copy1[idx], copy2[idx]):
            rows.append(r_f)
            cols.append(c_f)
            idxs.append(col_idx)
    return np.array(rows, dtype=np.intp), np.array(cols, dtype=np.intp), np.array(idxs, dtype=np.uint8)


def _decode_calibrated_llr_pass(
    cal,
    version: int,
    *,
    deep: bool,
) -> tuple[DecodeResult, tuple[ECLevel, int] | None]:
    ec_level, mask_id, fmt_bit_errors = decode_unified_format_llr(
        read_unified_format_llr(cal.llr_cmy)
    )
    spec = get_ldpc_spec(version, ec_level)
    num_tx_px = spec.total_bits // 3
    data_rows, data_cols = data_module_coords(version)
    dr_tx = data_rows[:num_tx_px]
    dc_tx = data_cols[:num_tx_px]

    pats128 = mask_patterns_128(version)
    mask_px = pats128[mask_id, dr_tx, dc_tx]
    mask_code = (mask_px[:, 0] << 2) | (mask_px[:, 1] << 1) | mask_px[:, 2]

    logp8_vis = cal.logp8[dr_tx, dc_tx]
    logp8_unmasked = logp8_vis[np.arange(num_tx_px)[:, None], _PERM_MASK_XOR[mask_code]]

    tx_to_slot, _ = s_random_interleave_3d(version, num_tx_px)
    hard_unmasked = (cal.cmy_hard[dr_tx, dc_tx] ^ mask_px).reshape(-1)[tx_to_slot]

    data_cw, corrected_errors = ldpc_decode_bicm_id(
        logp8_unmasked, tx_to_slot, version, ec_level, hard_init_tx=hard_unmasked, deep=deep
    )
    raw_bytes, modes, compressed, extension = decode_data_codewords_with_meta(
        data_cw, version
    )
    res = DecodeResult(
        data=raw_bytes,
        version=version,
        ec_level=ec_level,
        mask_id=mask_id,
        modes=modes,
        compressed=compressed,
        corrected_errors=corrected_errors,
        format_bit_errors=fmt_bit_errors,
        extension=extension,
    )
    return res, (ec_level, mask_id)


def _decode_rgb_grid_standard(
    arr: NDArray[np.float64],
    *,
    spatial_interpolation: bool = True,
) -> DecodeResult:
    """2-pass soft optical ColorQR decoder (4-corner + 3x3 unmix -> Pass 2 Wiener PSF + deep BICM-ID)."""
    n = arr.shape[0]
    try:
        version = version_from_size(n)
    except ValueError as exc:
        raise DecodeError(str(exc)) from exc

    known_fmt: tuple[ECLevel, int] | None = None
    last_exc: Exception | None = None

    # Pass 1: Fast 4-corner normalization + 3x3 unmixing + channel variance LLRs + BICM-ID
    try:
        cal1 = calibrate_rgb_to_llr(
            arr, spatial_interpolation=spatial_interpolation, deblur_psf=False
        )
        try:
            known_fmt = decode_unified_format_llr(read_unified_format_llr(cal1.llr_cmy))[:2]
        except FormatError:
            known_fmt = None
        res, _ = _decode_calibrated_llr_pass(cal1, version, deep=False)
        return res
    except (DecodeError, FormatError, LDPCDecodeError) as exc:
        last_exc = exc

    # Pass 2: Wiener PSF deblurring + extra Format Info self-recalibration + deep BICM-ID
    fmt_ok = known_fmt is not None
    for sp_flag in (spatial_interpolation, not spatial_interpolation):
        if sp_flag != spatial_interpolation and not fmt_ok:
            break
        try:
            extra_ref = (
                _build_format_ref_coords(n, known_fmt[0], known_fmt[1])
                if known_fmt is not None
                else None
            )
            cal2 = calibrate_rgb_to_llr(
                arr,
                spatial_interpolation=sp_flag,
                deblur_psf=True,
                extra_ref_coords=extra_ref,
            )
            if known_fmt is None:
                ec2, m2, _ = decode_unified_format_llr(read_unified_format_llr(cal2.llr_cmy))
                fmt_ok = True
                cal2 = calibrate_rgb_to_llr(
                    arr,
                    spatial_interpolation=sp_flag,
                    deblur_psf=True,
                    extra_ref_coords=_build_format_ref_coords(n, ec2, m2),
                )
            res, _ = _decode_calibrated_llr_pass(cal2, version, deep=True)
            return res
        except (DecodeError, FormatError, LDPCDecodeError) as exc:
            last_exc = exc

    raise (last_exc if last_exc is not None else DecodeError("Failed to decode standard ColorQR"))


def decode_rgb_grid(
    rgb_grid: NDArray[np.floating] | NDArray[np.integer],
    *,
    spatial_interpolation: bool = True,
) -> DecodeResult:
    """Stage 2 decoder: auto-detect standard ColorQR (or sub_px=1 audio grid) and decode."""
    arr = np.asarray(rgb_grid, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1] or arr.shape[2] != 3:
        raise DecodeError(f"Expected square (N, N, 3) RGB grid, got shape {arr.shape}")

    n = arr.shape[0]
    try:
        version = version_from_size(n)
    except ValueError as exc:
        raise DecodeError(str(exc)) from exc

    is_audio = False
    if version >= MIN_AUDIO_VERSION:
        bin_cmy = binarize_grid_with_corners(arr)
        is_audio = try_decode_audio_format_samples(read_format_info_samples(bin_cmy)) is not None

    if is_audio:
        return decode_audio_from_grid_and_box(arr, box=None)

    try:
        return _decode_rgb_grid_standard(arr, spatial_interpolation=spatial_interpolation)
    except (DecodeError, FormatError, LDPCDecodeError) as std_exc:
        if version >= MIN_AUDIO_VERSION:
            try:
                return decode_audio_from_grid_and_box(arr, box=None)
            except (DecodeError, FormatError, ReedSolomonError):
                pass
        raise std_exc


def decode_image(
    image_or_path: Image.Image | str | os.PathLike[str] | NDArray[np.uint8],
    *,
    spatial_interpolation: bool = True,
) -> DecodeResult:
    """Stage 3 decoder: extract grid + full-resolution strips from an image and decode."""
    rgb_grid, box = image_to_rgb_grid_and_box(image_or_path)
    n = rgb_grid.shape[0]
    version = version_from_size(n)

    is_audio = False
    if version >= MIN_AUDIO_VERSION:
        bin_cmy = binarize_grid_with_corners(rgb_grid)
        is_audio = try_decode_audio_format_samples(read_format_info_samples(bin_cmy)) is not None

    if is_audio:
        return decode_audio_from_grid_and_box(rgb_grid, box=box)

    try:
        return _decode_rgb_grid_standard(rgb_grid, spatial_interpolation=spatial_interpolation)
    except (DecodeError, FormatError, LDPCDecodeError) as std_exc:
        if version >= MIN_AUDIO_VERSION:
            try:
                return decode_audio_from_grid_and_box(rgb_grid, box=box)
            except (DecodeError, FormatError, ReedSolomonError):
                pass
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
