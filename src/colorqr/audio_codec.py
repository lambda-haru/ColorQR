"""Continuous 1px Analog Column RGB waveform codec, WAV I/O, and drift/bleed filtering."""

from __future__ import annotations

import io
import math
import os
from pathlib import Path
import struct
import wave
import numpy as np
from numpy.typing import NDArray

from colorqr.rs import rs_deinterleave_and_decode, rs_encode_and_interleave
from colorqr.spec import (
    AUDIO_DEFAULT_SUB_PX,
    AUDIO_HEADER_MODULE_COUNT,
    AUDIO_SAMPLES_PER_ROW,
    AUDIO_STRIP_SCALE,
    MAX_VERSION,
    MIN_AUDIO_VERSION,
    audio_max_samples,
    get_audio_header_rs_spec,
)
from colorqr.types import AudioProfile, CapacityError, DecodeError

AUDIO_MAGIC = b"CA"
AUDIO_HEADER_BYTES = 12

_PROFILE_RATES: dict[AudioProfile, int] = {
    AudioProfile.LONG: 4000,
    AudioProfile.BALANCED: 6000,
    AudioProfile.CLEAR: 8000,
}

_PROFILE_TO_ID: dict[AudioProfile, int] = {
    AudioProfile.LONG: 0,
    AudioProfile.BALANCED: 1,
    AudioProfile.CLEAR: 2,
}
_ID_TO_PROFILE: dict[int, AudioProfile] = {v: k for k, v in _PROFILE_TO_ID.items()}


def profile_default_rate(profile: AudioProfile | str) -> int:
    """Return target sample rate (Hz) for an AudioProfile."""
    return _PROFILE_RATES[AudioProfile.parse(profile)]


def _crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def decode_wav_bytes(wav_bytes: bytes) -> tuple[NDArray[np.int16], int]:
    """Read uncompressed PCM WAV bytes (8/16/24/32-bit, mono/multi-channel) into mono int16."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        arr_f = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        arr_f = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr_f = signed.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        arr_f = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        arr_f = np.mean(arr_f.reshape(-1, n_channels), axis=1)

    pcm16 = np.floor(np.clip(arr_f * 32768.0, -32768.0, 32767.0) + 0.5).astype(np.int16)
    return pcm16, sample_rate


def load_wav_file(path_or_bytes: str | os.PathLike[str] | bytes) -> tuple[NDArray[np.int16], int]:
    """Load a WAV file path or raw WAV bytes into mono int16 PCM and sample rate."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return decode_wav_bytes(bytes(path_or_bytes))
    raw = Path(path_or_bytes).read_bytes()
    return decode_wav_bytes(raw)


def encode_pcm16_wav(pcm16: NDArray[np.int16], sample_rate: int) -> bytes:
    """Encode mono int16 PCM samples into a standard WAV container."""
    arr = np.asarray(pcm16, dtype="<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


def resample_pcm16(
    pcm16: NDArray[np.int16], src_rate: int, dst_rate: int
) -> NDArray[np.int16]:
    """Resample mono PCM16 using anti-aliasing box averaging when downsampling."""
    arr = np.asarray(pcm16, dtype=np.float64)
    if arr.size == 0 or src_rate == dst_rate:
        return pcm16.astype(np.int16, copy=True)

    dst_len = max(1, int(math.floor(arr.size * dst_rate / float(src_rate) + 0.5)))
    if dst_rate < src_rate:
        ratio = src_rate / float(dst_rate)
        out = np.empty(dst_len, dtype=np.float64)
        for i in range(dst_len):
            s0 = max(0, int(math.floor(i * ratio)))
            s1 = min(arr.size, max(s0 + 1, int(math.ceil((i + 1) * ratio))))
            out[i] = float(np.mean(arr[s0:s1]))
    else:
        pos = np.arange(dst_len, dtype=np.float64) * (src_rate / float(dst_rate))
        pos = np.clip(pos, 0.0, float(arr.size - 1))
        idx0 = np.floor(pos).astype(np.intp)
        idx1 = np.minimum(arr.size - 1, idx0 + 1)
        frac = pos - idx0
        out = arr[idx0] * (1.0 - frac) + arr[idx1] * frac

    return np.floor(np.clip(out, -32768.0, 32767.0) + 0.5).astype(np.int16)


def pack_audio_header_rs(
    profile: AudioProfile,
    sub_px: int,
    sample_rate: int,
    total_samples: int,
    peak_pcm16: int,
) -> bytes:
    """Pack 12-byte analog header and encode via RS(30, 12) into 30 bytes (80 MCY modules)."""
    if not (1 <= sub_px <= 63):
        raise ValueError(f"sub_px must be in 1..63, got {sub_px}")
    if not (1000 <= sample_rate <= 65535):
        raise ValueError(f"sample_rate out of uint16 range: {sample_rate}")
    if not (1 <= total_samples < (1 << 24)):
        raise CapacityError("total_samples must be in 1..16777215")
    peak_clamped = max(1, min(32768, int(peak_pcm16)))

    prof_id = _PROFILE_TO_ID.get(profile, 3)
    if sample_rate != _PROFILE_RATES.get(profile, -1):
        prof_id = 3
    prof_subpx = ((prof_id & 0x03) << 6) | (sub_px & 0x3F)

    body10 = (
        struct.pack(">2sBH", AUDIO_MAGIC, prof_subpx, sample_rate)
        + total_samples.to_bytes(3, "big")
        + struct.pack(">H", peak_clamped)
    )
    crc = _crc16_ccitt(body10)
    hdr12 = body10 + struct.pack(">H", crc)
    return rs_encode_and_interleave(hdr12, get_audio_header_rs_spec())


def decode_audio_header_rs(codewords30: bytes) -> tuple[AudioProfile, int, int, int, int, int]:
    """Decode 30 RS bytes -> (profile, sub_px, sample_rate, total_samples, peak_pcm16, corrected)."""
    if len(codewords30) != 30:
        raise DecodeError(f"Expected 30 header RS bytes, got {len(codewords30)}")
    hdr12, corrected = rs_deinterleave_and_decode(codewords30, get_audio_header_rs_spec())
    if hdr12[:2] != AUDIO_MAGIC:
        raise DecodeError("Invalid analog audio header magic")
    expected_crc = struct.unpack(">H", hdr12[10:12])[0]
    if _crc16_ccitt(hdr12[:10]) != expected_crc:
        raise DecodeError("Analog audio header CRC mismatch")

    prof_subpx, sample_rate = struct.unpack(">BH", hdr12[2:5])
    prof_id = (prof_subpx >> 6) & 0x03
    sub_px = prof_subpx & 0x3F
    total_samples = int.from_bytes(hdr12[5:8], "big")
    peak_pcm16 = struct.unpack(">H", hdr12[8:10])[0]

    if sub_px < 1 or sample_rate < 1000 or total_samples == 0 or peak_pcm16 == 0:
        raise DecodeError("Corrupted analog audio header fields")

    profile = _ID_TO_PROFILE.get(prof_id, AudioProfile.BALANCED)
    return profile, sub_px, sample_rate, total_samples, peak_pcm16, corrected


def prepare_continuous_audio_samples(
    pcm16: NDArray[np.int16],
    src_sample_rate: int,
    *,
    profile: AudioProfile | str = AudioProfile.BALANCED,
    target_sample_rate: int | None = None,
    sub_px: int = AUDIO_DEFAULT_SUB_PX,
    version: int | None = None,
) -> tuple[int, bytes, NDArray[np.float64], AudioProfile, int, int, int]:
    """Resample PCM16, pick QR version, encode header RS, and build normalized RGB float triplets.

    Returns:
        (version, rs_header_30bytes, waveform_norm_float, profile, sample_rate, total_samples, peak)
    """
    prof = AudioProfile.parse(profile)
    dst_rate = target_sample_rate if target_sample_rate is not None else _PROFILE_RATES[prof]
    if not (2000 <= dst_rate <= 48000):
        raise ValueError(f"target_sample_rate must be in 2000..48000, got {dst_rate}")
    if not (1 <= sub_px <= 63):
        raise ValueError(f"sub_px must be in 1..63, got {sub_px}")

    res = resample_pcm16(pcm16, src_sample_rate, dst_rate)
    if res.size == 0:
        raise ValueError("Cannot encode empty audio")

    total_samples = int(res.size)
    if version is not None:
        if not (MIN_AUDIO_VERSION <= version <= MAX_VERSION):
            raise ValueError(
                f"Audio ColorQR version must be in {MIN_AUDIO_VERSION}..{MAX_VERSION}, got {version}"
            )
        max_samp = audio_max_samples(version, sub_px)
        if total_samples > max_samp:
            raise CapacityError(
                f"Audio ({total_samples} samples) exceeds V{version} capacity ({max_samp} samples)"
            )
        sel_version = version
    else:
        sel_version = -1
        for v in range(MIN_AUDIO_VERSION, MAX_VERSION + 1):
            if total_samples <= audio_max_samples(v, sub_px):
                sel_version = v
                break
        if sel_version < 0:
            raise CapacityError(
                f"Audio ({total_samples} samples) exceeds V40 maximum ({audio_max_samples(40, sub_px)})"
            )

    res_i32 = res.astype(np.int32)
    peak = max(1, int(np.max(np.abs(res_i32))))
    s_norm = np.clip(res_i32.astype(np.float64) / float(peak), -1.0, 1.0)
    hdr_rs30 = pack_audio_header_rs(prof, sub_px, dst_rate, total_samples, peak)
    return sel_version, hdr_rs30, s_norm, prof, dst_rate, total_samples, peak


def _highpass_zero_phase(x: NDArray[np.float64], sample_rate: int, cutoff_hz: float = 55.0) -> NDArray[np.float64]:
    """Zero-phase forward-backward 1st-order high-pass filter to remove camera lighting drift."""
    if x.size < 4 or sample_rate <= cutoff_hz * 2.5:
        return x - float(np.mean(x))
    dt = 1.0 / float(sample_rate)
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    alpha = rc / (rc + dt)

    def _run_1d(sig: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.empty_like(sig)
        out[0] = 0.0
        for i in range(1, sig.size):
            out[i] = alpha * (out[i - 1] + sig[i] - sig[i - 1])
        return out

    centered = x - float(np.mean(x))
    fwd = _run_1d(centered)
    bwd = _run_1d(fwd[::-1])[::-1]
    return bwd


def _df2t_biquad(
    x: NDArray[np.float64],
    b0: float,
    b1: float,
    b2: float,
    a1: float,
    a2: float,
) -> NDArray[np.float64]:
    """Run Direct Form II Transposed 2nd-order IIR filter with DC steady-state init."""
    out = np.empty_like(x)
    s0 = float(x[0])
    z1 = (1.0 - b0) * s0
    z2 = (b2 - a2) * s0
    for i in range(x.size):
        xi = float(x[i])
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        out[i] = yi
    return out


def lowpass_zero_phase(
    x: NDArray[np.float64],
    sample_rate: int,
    cutoff_hz: float,
) -> NDArray[np.float64]:
    """Zero-phase 4th-order Butterworth low-pass cutoff to strip high-frequency sensor/PSF noise."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size < 6 or sample_rate <= 0 or cutoff_hz >= 0.48 * float(sample_rate):
        return arr.copy()
    wn = min(0.45, max(0.04, float(cutoff_hz) / float(sample_rate)))
    omega = math.tan(math.pi * wn)
    omega2 = omega * omega
    k2 = math.sqrt(2.0) * omega
    inv_d = 1.0 / (1.0 + k2 + omega2)
    b0 = omega2 * inv_d
    b1 = 2.0 * b0
    b2 = b0
    a1 = 2.0 * (omega2 - 1.0) * inv_d
    a2 = (1.0 - k2 + omega2) * inv_d

    pad = min(int(arr.size) - 1, 24)
    if pad > 0:
        left = 2.0 * arr[0] - arr[pad:0:-1]
        right = 2.0 * arr[-1] - arr[-2 : -pad - 2 : -1]
        padded = np.concatenate([left, arr, right])
    else:
        padded = arr.copy()

    fwd = _df2t_biquad(padded, b0, b1, b2, a1, a2)
    bwd = _df2t_biquad(fwd[::-1], b0, b1, b2, a1, a2)[::-1]
    return bwd[pad : pad + arr.size].copy()


def reconstruct_pcm16_from_calibrated_strips(
    calibrated_rows: NDArray[np.float64],
    touches_enter: NDArray[np.bool_],
    touches_exit: NDArray[np.bool_],
    sub_px: int,
    sample_rate: int,
    total_samples: int,
    peak_pcm16: int,
    *,
    psf_alpha: float = 0.0,
    apply_highpass: bool = False,
    apply_lowpass: bool | None = None,
    lowpass_cutoff_hz: float | None = None,
) -> NDArray[np.int16]:
    """Convert calibrated (M_audio * sub_px, 3) strips in [0, 1] back into PCM16 audio."""
    rows = np.asarray(calibrated_rows, dtype=np.float64).copy()
    n_rows = rows.shape[0]
    n_mods = n_rows // sub_px
    if n_mods * sub_px * AUDIO_SAMPLES_PER_ROW < total_samples:
        raise DecodeError("Not enough strip rows to cover header total_samples")

    # 1. Mitigate 1px edge bleed where strip rows touch high-contrast B/W functional cells
    if psf_alpha > 0.02 and sub_px >= 4:
        for i in range(n_mods):
            base = i * sub_px
            if touches_enter[i]:
                rows[base] = 0.65 * rows[base + 1] + 0.35 * rows[base]
            if touches_exit[i]:
                rows[base + sub_px - 1] = (
                    0.65 * rows[base + sub_px - 2] + 0.35 * rows[base + sub_px - 1]
                )

    # 2. Gentle per-channel 1D vertical deconvolution along contiguous rows (R-to-R, G-to-G, B-to-B)
    if psf_alpha > 0.03 and n_rows >= 3:
        w = min(0.45, psf_alpha * 0.7)
        deblurred = rows.copy()
        mid = rows[1:-1]
        deblurred[1:-1] = mid + w * (mid - 0.5 * (rows[:-2] + rows[2:]))
        rows = deblurred

    flat = rows.reshape(-1)[:total_samples]
    wave_norm = (flat - 0.5) / AUDIO_STRIP_SCALE
    if apply_highpass:
        wave_norm = _highpass_zero_phase(wave_norm, sample_rate, cutoff_hz=55.0)
    use_lowpass = apply_highpass if apply_lowpass is None else apply_lowpass
    if use_lowpass:
        lp_hz = (
            float(lowpass_cutoff_hz)
            if lowpass_cutoff_hz is not None
            else min(2800.0, 0.31 * float(sample_rate))
        )
        wave_norm = lowpass_zero_phase(wave_norm, sample_rate, cutoff_hz=lp_hz)

    pcm_f = wave_norm * float(peak_pcm16)
    return np.floor(np.clip(pcm_f, -32768.0, 32767.0) + 0.5).astype(np.int16)
