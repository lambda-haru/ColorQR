"""Tests for Float Audio ColorQR codec, float calibration, PLC recovery, and CLI."""

from __future__ import annotations

import io
import math
import numpy as np
from PIL import Image

from colorqr import (
    AudioProfile,
    ECLevel,
    decode_audio_matrix,
    decode_image,
    encode_audio_matrix,
    encode_audio_to_png,
    encode_to_png,
)
from colorqr.audio_codec import (
    decode_audio_payload_with_plc,
    decode_wav_bytes,
    encode_audio_payload,
    encode_pcm16_wav,
    load_wav_file,
    select_audio_version_and_pack,
)
from colorqr.cli import main
from colorqr.format_info import (
    AUDIO_FORMAT_MASK,
    decode_format_info_auto,
    encode_format_bits,
)
from colorqr.layout import (
    audio_data_module_coords,
    build_base_grid,
)
from colorqr.rs import (
    _deinterleave_blocks,
    rs_deinterleave_and_decode_tolerant,
    rs_encode_and_interleave,
)
from colorqr.spec import (
    MAX_VERSION,
    MIN_AUDIO_VERSION,
    audio_data_module_count,
    audio_pilot_coords,
    get_audio_rs_spec,
)


def _synth_voice_music_pcm(duration_sec: float, rate: int = 16000) -> np.ndarray:
    n = int(round(duration_sec * rate))
    t = np.arange(n, dtype=np.float64) / float(rate)
    # Mix fundamental + harmonics + gentle amplitude envelope (speech/music blend)
    env = 0.65 + 0.35 * np.sin(2.0 * math.pi * 2.5 * t)
    sig = env * (
        0.45 * np.sin(2.0 * math.pi * 260.0 * t)
        + 0.25 * np.sin(2.0 * math.pi * 520.0 * t + 0.4)
        + 0.15 * np.sin(2.0 * math.pi * 780.0 * t + 1.1)
    )
    return np.rint(np.clip(sig, -0.95, 0.95) * 28000.0).astype(np.int16)


def _snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    r = ref.astype(np.float64)
    e = est.astype(np.float64)
    # Remove any sub-sample latency or align length
    m = min(r.size, e.size)
    noise = r[:m] - e[:m]
    p_sig = float(np.mean(r[:m] ** 2))
    p_noise = max(1e-9, float(np.mean(noise**2)))
    return 10.0 * math.log10(p_sig / p_noise)


def test_audio_spec_and_pilot_non_overlap_all_versions() -> None:
    for v in range(MIN_AUDIO_VERSION, MAX_VERSION + 1):
        _, func_base = build_base_grid(v)
        tl, tr, bl = audio_pilot_coords(v)
        all_pilots = tl + tr + bl
        assert len(all_pilots) == 48
        assert len(set(all_pilots)) == 48
        for r, c in all_pilots:
            assert not func_base[r, c], f"Pilot overlaps functional module at V{v} ({r},{c})"

        rows, cols = audio_data_module_coords(v)
        assert rows.size == audio_data_module_count(v)
        for ec in ECLevel:
            spec = get_audio_rs_spec(v, ec)
            assert spec.version == v
            assert spec.total_codewords <= (audio_data_module_count(v) * 6) // 8
            assert spec.ec_per_block >= 6 and spec.ec_per_block % 2 == 0
            assert spec.g1_data > 0


def test_format_mask_orthogonality() -> None:
    std_codes = [encode_format_bits(ec, m) for ec in ECLevel for m in range(8)]
    for ec in ECLevel:
        for mask in range(8):
            std_code = encode_format_bits(ec, mask)
            aud_code = encode_format_bits(ec, mask, format_mask=AUDIO_FORMAT_MASK)
            assert min((aud_code ^ s).bit_count() for s in std_codes) >= 5

            d_ec, d_masks, err, is_aud = decode_format_info_auto(
                ((std_code, std_code), (std_code, std_code), (std_code, std_code))
            )
            assert not is_aud and d_ec == ec and d_masks == (mask, mask, mask) and err == 0

            a_ec, a_masks, err2, is_aud2 = decode_format_info_auto(
                ((aud_code, aud_code), (aud_code, aud_code), (aud_code, aud_code))
            )
            assert is_aud2 and a_ec == ec and a_masks == (mask, mask, mask) and err2 == 0


def test_adpcm_profiles_wav_and_snr() -> None:
    pcm = _synth_voice_music_pcm(0.8, rate=16000)
    wav_in = encode_pcm16_wav(pcm, 16000)
    loaded, sr = load_wav_file(wav_in)
    assert sr == 16000
    assert np.array_equal(loaded, pcm)

    min_snr = {
        AudioProfile.LONG: 8.5,
        AudioProfile.BALANCED: 13.0,
        AudioProfile.CLEAR: 19.0,
    }
    for prof, thresh in min_snr.items():
        payload, rate_out, bits, p_parsed = encode_audio_payload(pcm, 16000, profile=prof)
        assert p_parsed == prof
        valid = np.ones(len(payload), dtype=np.bool_)
        dec_pcm, dec_rate, dec_bits, dec_prof, n_frames, plc, _ = decode_audio_payload_with_plc(
            payload, valid
        )
        assert dec_rate == rate_out
        assert dec_bits == bits
        assert dec_prof == prof
        assert plc == 0
        assert n_frames >= 1

        # Compare against 16->rate_out resampled reference
        from colorqr.audio_codec import resample_pcm16

        ref = resample_pcm16(pcm, 16000, rate_out)
        snr = _snr_db(ref, dec_pcm)
        assert snr > thresh, f"{prof.value} SNR {snr:.2f} dB < {thresh}"


def test_audio_matrix_and_png_roundtrip_with_unified_decoder() -> None:
    pcm_short = _synth_voice_music_pcm(0.35, rate=8000)
    pcm_med = _synth_voice_music_pcm(1.5, rate=8000)

    # Clear profile on short clip (forced V4 -> auto bump or V6+)
    mat = encode_audio_matrix(pcm_short, 8000, ec_level=ECLevel.M, profile=AudioProfile.CLEAR)
    assert mat.is_audio
    assert mat.rgb_float is not None
    assert mat.version >= MIN_AUDIO_VERSION
    res_mat = decode_audio_matrix(mat.rgb_float)
    assert res_mat.is_audio
    assert res_mat.audio is not None
    assert res_mat.extension == "wav"
    assert res_mat.text is None
    assert res_mat.audio.profile == AudioProfile.CLEAR
    assert res_mat.audio.failed_rs_blocks == 0
    assert res_mat.audio.plc_frames == 0

    # Balanced profile -> PNG -> unified decode_image
    png = encode_audio_to_png(
        pcm_med, sample_rate=8000, ec_level=ECLevel.M, profile=AudioProfile.BALANCED, module_size=6
    )
    res_img = decode_image(png)
    assert res_img.is_audio and res_img.audio is not None
    assert res_img.audio.sample_rate == 6000
    assert res_img.audio.bits_per_sample == 3
    wav_pcm, wav_sr = decode_wav_bytes(res_img.data)
    assert wav_sr == 6000
    assert np.array_equal(wav_pcm, res_img.audio.pcm16)

    # Verify standard 8-color ColorQR still decodes seamlessly alongside Audio
    std_png = encode_to_png("Standard ColorQR check 日本語", ec_level=ECLevel.M, module_size=6)
    res_std = decode_image(std_png)
    assert not res_std.is_audio
    assert res_std.audio is None
    assert res_std.text == "Standard ColorQR check 日本語"


def test_audio_camera_degradation_gamma_crosstalk_vignette_blur_jpeg() -> None:
    import cv2

    pcm = _synth_voice_music_pcm(1.2, rate=8000)
    mat = encode_audio_matrix(pcm, 8000, ec_level=ECLevel.M, profile=AudioProfile.BALANCED)
    png_img = encode_audio_to_png(
        pcm, sample_rate=8000, ec_level=ECLevel.M, profile=AudioProfile.BALANCED, module_size=10
    )
    arr = np.asarray(png_img, dtype=np.float64) / 255.0
    h, w, _ = arr.shape

    # 1. Optical Gaussian blur (camera defocus)
    blurred = cv2.GaussianBlur(arr, (0, 0), sigmaX=0.65, sigmaY=0.65)

    # 2. Nonlinear tone curve (screen gamma=1.95)
    curved = np.power(np.clip(blurred, 0.0, 1.0), 1.95)

    # 3. 3x3 sensor/display channel crosstalk + black pedestal lift
    crosstalk = np.array(
        [
            [0.91, 0.07, 0.02],
            [0.05, 0.89, 0.06],
            [0.02, 0.06, 0.90],
        ],
        dtype=np.float64,
    )
    mixed = curved @ crosstalk.T + np.array([0.03, 0.025, 0.03])

    # 4. Corner vignette & lighting gradient across image
    yy = np.linspace(0.0, 1.0, h)[:, None]
    xx = np.linspace(0.0, 1.0, w)[None, :]
    illum = (0.76 + 0.28 * (1.0 - 0.55 * xx - 0.35 * yy))[:, :, None]
    lit = np.clip(mixed * illum, 0.0, 1.0)

    # 5. Sensor shot noise + JPEG compression artifacts (Q=88)
    rng = np.random.default_rng(42)
    noisy = np.clip(lit + rng.normal(0.0, 0.008, size=lit.shape), 0.0, 1.0)
    u8 = np.rint(noisy * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="JPEG", quality=88)
    buf.seek(0)
    degraded = Image.open(buf).convert("RGB")

    res = decode_image(degraded)
    assert res.is_audio and res.audio is not None
    assert res.version == mat.version
    assert res.audio.failed_rs_blocks == 0
    assert res.audio.plc_frames == 0

    clean_res = decode_audio_matrix(mat.rgb_float)  # type: ignore[arg-type]
    assert clean_res.audio is not None
    assert np.array_equal(res.audio.pcm16, clean_res.audio.pcm16)


def test_audio_plc_recovery_on_uncorrectable_rs_block() -> None:
    pcm = _synth_voice_music_pcm(1.6, rate=8000)
    payload, _, _, _ = encode_audio_payload(pcm, 8000, profile=AudioProfile.BALANCED)
    ec = ECLevel.M
    version, data_cw = select_audio_version_and_pack(payload, ec)
    spec = get_audio_rs_spec(version, ec)
    assert spec.total_blocks >= 3

    codewords = bytearray(rs_encode_and_interleave(data_cw, spec))
    block_lengths, data_blocks, _ = _deinterleave_blocks(bytes(codewords), spec)

    # Corrupt every byte belonging to RS block 1 (interleaved stride = spec.total_blocks)
    corrupt_target_blk = 1
    max_d = max(block_lengths)
    for row in range(block_lengths[corrupt_target_blk]):
        cw_idx = row * spec.total_blocks + corrupt_target_blk
        codewords[cw_idx] ^= 0xA5
    # Also corrupt its EC bytes
    ec_start = spec.total_data_codewords
    for row in range(spec.ec_per_block):
        cw_idx = ec_start + row * spec.total_blocks + corrupt_target_blk
        codewords[cw_idx] ^= 0x5A

    decoded_cw, valid_mask, _, failed_blocks = rs_deinterleave_and_decode_tolerant(
        bytes(codewords), spec
    )
    assert failed_blocks == 1
    assert not bool(np.all(valid_mask))

    dec_pcm, sr, _, _, total_frames, plc_frames, _ = decode_audio_payload_with_plc(
        decoded_cw, valid_mask
    )
    assert sr == 6000
    assert plc_frames > 0
    assert plc_frames < total_frames
    assert dec_pcm.dtype == np.int16
    assert dec_pcm.size == len(dec_pcm)

    # Also corrupt RS block 0 and verify tail backup header copy #2 still recovers header!
    cw_blk0 = bytearray(rs_encode_and_interleave(data_cw, spec))
    for row in range(block_lengths[0]):
        cw_blk0[row * spec.total_blocks] ^= 0xFF
    for row in range(spec.ec_per_block):
        cw_blk0[spec.total_data_codewords + row * spec.total_blocks] ^= 0xFF

    dec0, mask0, _, failed0 = rs_deinterleave_and_decode_tolerant(bytes(cw_blk0), spec)
    assert failed0 == 1
    dec_pcm0, sr0, _, _, _, plc0, _ = decode_audio_payload_with_plc(dec0, mask0)
    assert sr0 == 6000
    assert plc0 > 0
    assert dec_pcm0.size > 0


def test_cli_encode_audio_and_decode(tmp_path, capsys) -> None:
    pcm = _synth_voice_music_pcm(0.6, rate=8000)
    wav_in = tmp_path / "in.wav"
    png_out = tmp_path / "audio.png"
    wav_out = tmp_path / "out.wav"
    wav_in.write_bytes(encode_pcm16_wav(pcm, 8000))

    rc = main(
        [
            "encode-audio",
            str(wav_in),
            "-o",
            str(png_out),
            "--profile",
            "long",
            "-e",
            "M",
            "--module-size",
            "6",
        ]
    )
    assert rc == 0
    assert png_out.exists()
    out_enc = capsys.readouterr().out
    assert "Encoded Audio" in out_enc

    rc2 = main(["decode", str(png_out), "-o", str(wav_out), "--info"])
    assert rc2 == 0
    out_dec = capsys.readouterr().out
    assert "audio=long" in out_dec
    assert "rate=6000hz" in out_dec
    assert wav_out.exists()
    dec_pcm, dec_sr = decode_wav_bytes(wav_out.read_bytes())
    assert dec_sr == 6000
    assert dec_pcm.size > 0
