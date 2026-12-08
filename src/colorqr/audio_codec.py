"""Cross-platform variable-bitrate frame ADPCM audio codec, WAV I/O, and PLC."""

from __future__ import annotations

import io
import math
import os
from pathlib import Path
import struct
import wave
import numpy as np
from numpy.typing import NDArray

from colorqr.spec import MAX_VERSION, MIN_AUDIO_VERSION, get_audio_rs_spec
from colorqr.types import AudioProfile, CapacityError, DecodeError, ECLevel

AUDIO_MAGIC = b"CQA1"
AUDIO_HEADER_BYTES = 14
AUDIO_FRAME_SAMPLES = 240

_PROFILE_PARAMS: dict[AudioProfile, tuple[int, int]] = {
    AudioProfile.LONG: (6000, 2),
    AudioProfile.BALANCED: (6000, 3),
    AudioProfile.CLEAR: (8000, 4),
}

_PROFILE_TO_ID: dict[AudioProfile, int] = {
    AudioProfile.LONG: 0,
    AudioProfile.BALANCED: 1,
    AudioProfile.CLEAR: 2,
}
_ID_TO_PROFILE: dict[int, AudioProfile] = {v: k for k, v in _PROFILE_TO_ID.items()}

# Standard IMA-ADPCM 89-entry step table (0..88)
_IMA_STEP_TABLE: tuple[int, ...] = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
    19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
)

_INDEX_ADJUST: dict[int, tuple[int, ...]] = {
    2: (-1, 3),
    3: (-1, -1, 2, 5),
    4: (-1, -1, -1, -1, 2, 4, 6, 8),
}


def profile_defaults(profile: AudioProfile | str) -> tuple[int, int]:
    """Return (sample_rate, bits_per_sample) for an AudioProfile."""
    p = AudioProfile.parse(profile)
    return _PROFILE_PARAMS[p]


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

    pcm16 = np.rint(np.clip(arr_f * 32768.0, -32768.0, 32767.0)).astype(np.int16)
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
    """Resample mono PCM16 using windowed box averaging when downsampling and linear interpolation."""
    arr = np.asarray(pcm16, dtype=np.float64)
    if arr.size == 0 or src_rate == dst_rate:
        return pcm16.astype(np.int16, copy=True)

    dst_len = max(1, int(math.floor(arr.size * dst_rate / float(src_rate) + 0.5)))
    if dst_rate < src_rate:
        # Anti-aliasing box filter across each destination bin before sampling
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


def _frame_byte_size(n_samples: int, bits: int) -> int:
    codes = max(0, n_samples - 1)
    return 3 + (codes * bits + 7) // 8


def _encode_adpcm_frame(
    samples: NDArray[np.int16], bits: int, init_step_idx: int
) -> tuple[bytes, int, int]:
    """Encode 1..frame_samples PCM16 samples into 3B header + MSB-packed ADPCM codes."""
    n = int(samples.size)
    init_pred = int(samples[0])
    step_idx = max(0, min(88, init_step_idx))

    pred = init_pred
    sign_bit = 1 << (bits - 1)
    max_mag = sign_bit - 1
    adj_table = _INDEX_ADJUST[bits]

    code_bytes = bytearray((max(0, n - 1) * bits + 7) // 8)
    bit_pos = 0

    for i in range(1, n):
        step = _IMA_STEP_TABLE[step_idx]
        diff = int(samples[i]) - pred
        sign = sign_bit if diff < 0 else 0
        abs_diff = -diff if diff < 0 else diff

        mag = (abs_diff << (bits - 2)) // step if bits >= 2 else 0
        if mag > max_mag:
            mag = max_mag
        code = sign | mag

        # Write `bits` MSB-first
        for sh in range(bits - 1, -1, -1):
            if (code >> sh) & 1:
                code_bytes[bit_pos >> 3] |= 1 << (7 - (bit_pos & 7))
            bit_pos += 1

        delta = ((2 * mag + 1) * step) >> (bits - 1)
        pred = pred - delta if sign else pred + delta
        if pred > 32767:
            pred = 32767
        elif pred < -32768:
            pred = -32768

        step_idx += adj_table[mag]
        if step_idx < 0:
            step_idx = 0
        elif step_idx > 88:
            step_idx = 88

    hdr = struct.pack(">hB", init_pred, init_step_idx)
    return hdr + bytes(code_bytes), pred, step_idx


def _decode_adpcm_frame(frame_bytes: bytes, n_samples: int, bits: int) -> NDArray[np.int16]:
    """Decode one frame back into `n_samples` PCM16 values."""
    init_pred, step_idx = struct.unpack(">hB", frame_bytes[:3])
    if step_idx > 88:
        step_idx = 88
    pred = init_pred
    out = np.empty(n_samples, dtype=np.int16)
    out[0] = pred

    sign_bit = 1 << (bits - 1)
    mag_mask = sign_bit - 1
    adj_table = _INDEX_ADJUST[bits]
    code_bytes = frame_bytes[3:]
    bit_pos = 0

    for i in range(1, n_samples):
        code = 0
        for _ in range(bits):
            b = (code_bytes[bit_pos >> 3] >> (7 - (bit_pos & 7))) & 1
            code = (code << 1) | b
            bit_pos += 1

        step = _IMA_STEP_TABLE[step_idx]
        sign = (code & sign_bit) != 0
        mag = code & mag_mask
        delta = ((2 * mag + 1) * step) >> (bits - 1)
        pred = pred - delta if sign else pred + delta
        if pred > 32767:
            pred = 32767
        elif pred < -32768:
            pred = -32768
        out[i] = pred

        step_idx += adj_table[mag]
        if step_idx < 0:
            step_idx = 0
        elif step_idx > 88:
            step_idx = 88

    return out


def encode_audio_payload(
    pcm16: NDArray[np.int16],
    src_sample_rate: int,
    *,
    profile: AudioProfile | str = AudioProfile.BALANCED,
    target_sample_rate: int | None = None,
    bits_per_sample: int | None = None,
) -> tuple[bytes, int, int, AudioProfile]:
    """Resample and encode PCM16 audio into framed CQA1 payload bytes."""
    prof = AudioProfile.parse(profile)
    def_rate, def_bits = _PROFILE_PARAMS[prof]
    dst_rate = target_sample_rate if target_sample_rate is not None else def_rate
    bits = bits_per_sample if bits_per_sample is not None else def_bits
    if bits not in (2, 3, 4):
        raise ValueError(f"bits_per_sample must be 2, 3, or 4, got {bits}")
    if not (2000 <= dst_rate <= 48000):
        raise ValueError(f"target_sample_rate must be in 2000..48000, got {dst_rate}")

    res = resample_pcm16(pcm16, src_sample_rate, dst_rate)
    if res.size == 0:
        raise ValueError("Cannot encode empty audio")
    if res.size >= (1 << 24):
        raise CapacityError("Audio length exceeds 24-bit sample limit")

    prof_id = _PROFILE_TO_ID[prof] if (dst_rate == def_rate and bits == def_bits) else 3
    bits_and_prof = (prof_id << 4) | bits
    total_samples = int(res.size)
    body12 = struct.pack(
        ">4sBHH",
        AUDIO_MAGIC,
        bits_and_prof,
        dst_rate,
        AUDIO_FRAME_SAMPLES,
    ) + total_samples.to_bytes(3, "big")
    crc = _crc16_ccitt(body12)
    header = body12 + struct.pack(">H", crc)

    out = bytearray(header)
    step_idx = 0
    for start in range(0, total_samples, AUDIO_FRAME_SAMPLES):
        chunk = res[start : start + AUDIO_FRAME_SAMPLES]
        f_bytes, _, step_idx = _encode_adpcm_frame(chunk, bits, step_idx)
        out.extend(f_bytes)

    return bytes(out), dst_rate, bits, prof


def pack_audio_payload_for_rs(payload: bytes, spec) -> bytes:
    """Pad audio payload to RS data capacity, appending backup header copy #2 when space permits."""
    cap = spec.total_data_codewords
    if len(payload) > cap:
        raise CapacityError(
            f"Audio payload ({len(payload)} B) exceeds capacity ({cap} B)"
        )
    out = bytearray(cap)
    out[: len(payload)] = payload
    if len(payload) < cap:
        # Fill unused middle bytes with deterministic PRNG-like alternating pad
        for i in range(len(payload), cap):
            out[i] = 0xEC if ((i - len(payload)) & 1) == 0 else 0x11
    if spec.total_blocks >= 2 and len(payload) <= cap - AUDIO_HEADER_BYTES:
        out[cap - AUDIO_HEADER_BYTES : cap] = payload[:AUDIO_HEADER_BYTES]
    return bytes(out)


def max_audio_payload_bytes(version: int, ec_level: ECLevel | str) -> int:
    """Return usable audio payload bytes (accounting for redundant tail header on V5+)."""
    spec = get_audio_rs_spec(version, ec_level)
    if spec.total_blocks >= 2 and spec.total_data_codewords > AUDIO_HEADER_BYTES * 2:
        return spec.total_data_codewords - AUDIO_HEADER_BYTES
    return spec.total_data_codewords


def select_audio_version_and_pack(
    payload: bytes,
    ec_level: ECLevel,
    version: int | None = None,
) -> tuple[int, bytes]:
    """Choose smallest valid audio QR version >= 4 and pack into RS data codewords."""
    if version is not None:
        if not (MIN_AUDIO_VERSION <= version <= MAX_VERSION):
            raise ValueError(
                f"Audio ColorQR version must be in {MIN_AUDIO_VERSION}..{MAX_VERSION}, got {version}"
            )
        spec = get_audio_rs_spec(version, ec_level)
        if len(payload) > max_audio_payload_bytes(version, ec_level):
            raise CapacityError(
                f"Audio requires {len(payload)} B, exceeds V{version}-{ec_level.value} "
                f"capacity ({max_audio_payload_bytes(version, ec_level)} B)"
            )
        return version, pack_audio_payload_for_rs(payload, spec)

    for v in range(MIN_AUDIO_VERSION, MAX_VERSION + 1):
        if len(payload) <= max_audio_payload_bytes(v, ec_level):
            return v, pack_audio_payload_for_rs(payload, get_audio_rs_spec(v, ec_level))

    raise CapacityError(
        f"Audio payload ({len(payload)} B) exceeds maximum V40-{ec_level.value} audio capacity "
        f"({max_audio_payload_bytes(40, ec_level)} B)"
    )


def _parse_audio_header(hdr: bytes) -> tuple[int, int, AudioProfile, int, int]:
    if len(hdr) != AUDIO_HEADER_BYTES or hdr[:4] != AUDIO_MAGIC:
        raise DecodeError("Invalid audio header magic")
    if struct.unpack(">H", hdr[12:14])[0] != _crc16_ccitt(hdr[:12]):
        raise DecodeError("Audio header CRC mismatch")
    bits_and_prof, sample_rate, frame_samples = struct.unpack(">BHH", hdr[4:9])
    bits = bits_and_prof & 0x0F
    prof_id = (bits_and_prof >> 4) & 0x0F
    if bits not in (2, 3, 4) or sample_rate < 1000 or frame_samples == 0:
        raise DecodeError("Unsupported audio header parameters")
    total_samples = int.from_bytes(hdr[9:12], "big")
    if total_samples == 0:
        raise DecodeError("Empty total_samples in audio header")
    profile = _ID_TO_PROFILE.get(prof_id, AudioProfile.BALANCED)
    return bits, sample_rate, profile, frame_samples, total_samples


def decode_audio_payload_with_plc(
    data_cw: bytes,
    valid_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.int16], int, int, AudioProfile, int, int, int]:
    """Decode CQA1 framed audio bytes with per-frame erasure concealment (PLC).

    Returns:
        (pcm16, sample_rate, bits_per_sample, profile, total_frames, plc_frames, audio_bytes)
    """
    n = len(data_cw)
    if n < AUDIO_HEADER_BYTES:
        raise DecodeError("Decoded data too short for audio header")

    parsed = None
    if bool(np.all(valid_mask[:AUDIO_HEADER_BYTES])):
        try:
            parsed = _parse_audio_header(data_cw[:AUDIO_HEADER_BYTES])
        except DecodeError:
            parsed = None

    if parsed is None and n >= AUDIO_HEADER_BYTES * 2:
        if bool(np.all(valid_mask[n - AUDIO_HEADER_BYTES :])):
            try:
                parsed = _parse_audio_header(data_cw[n - AUDIO_HEADER_BYTES :])
            except DecodeError:
                parsed = None

    if parsed is None:
        # Last chance: parse even if valid_mask was partially uncertain if CRC matches
        for cand in (data_cw[:AUDIO_HEADER_BYTES], data_cw[n - AUDIO_HEADER_BYTES :]):
            try:
                parsed = _parse_audio_header(cand)
                break
            except DecodeError:
                continue

    if parsed is None:
        raise DecodeError("Unable to recover CQA1 audio header")

    bits, sample_rate, profile, frame_samples, total_samples = parsed
    total_frames = (total_samples + frame_samples - 1) // frame_samples

    decoded_frames: list[NDArray[np.int16] | None] = []
    pos = AUDIO_HEADER_BYTES
    for f_idx in range(total_frames):
        n_samp = min(frame_samples, total_samples - f_idx * frame_samples)
        f_len = _frame_byte_size(n_samp, bits)
        if pos + f_len > n:
            raise DecodeError("Audio frames exceed decoded data length")
        if bool(np.all(valid_mask[pos : pos + f_len])):
            decoded_frames.append(_decode_adpcm_frame(data_cw[pos : pos + f_len], n_samp, bits))
        else:
            decoded_frames.append(None)
        pos += f_len

    # Packet Loss Concealment for any missing/corrupt RS block frames
    plc_frames = sum(1 for fr in decoded_frames if fr is None)
    pcm_out = np.empty(total_samples, dtype=np.int16)

    # Identify sample start/end offsets per frame and fill missing spans smoothly
    frame_starts = [i * frame_samples for i in range(total_frames)]
    frame_lens = [min(frame_samples, total_samples - s) for s in frame_starts]

    i = 0
    while i < total_frames:
        fr = decoded_frames[i]
        if fr is not None:
            s = frame_starts[i]
            pcm_out[s : s + frame_lens[i]] = fr
            i += 1
            continue

        # Run of consecutive lost frames [i .. j)
        j = i + 1
        while j < total_frames and decoded_frames[j] is None:
            j += 1

        prev_frame = decoded_frames[i - 1] if i > 0 else None
        next_frame = decoded_frames[j] if j < total_frames else None
        left_val = float(prev_frame[-1]) if prev_frame is not None else 0.0
        right_val = float(next_frame[0]) if next_frame is not None else 0.0

        gap_start = frame_starts[i]
        gap_end = frame_starts[j - 1] + frame_lens[j - 1]
        gap_len = gap_end - gap_start

        for k in range(gap_len):
            t = (k + 1) / float(gap_len + 1)
            # Cosine ramp between endpoints, attenuated smoothly in long gaps
            fade = 0.5 * (1.0 - math.cos(math.pi * t))
            if prev_frame is not None and next_frame is not None and (j - i) <= 2:
                val = left_val * (1.0 - fade) + right_val * fade
            else:
                decay_l = math.exp(-3.0 * k / max(1, frame_samples)) if prev_frame is not None else 0.0
                decay_r = (
                    math.exp(-3.0 * (gap_len - 1 - k) / max(1, frame_samples))
                    if next_frame is not None
                    else 0.0
                )
                val = left_val * decay_l + right_val * decay_r
            pcm_out[gap_start + k] = int(round(max(-32768.0, min(32767.0, val))))

        i = j

    return pcm_out, sample_rate, bits, profile, total_frames, plc_frames, pos
