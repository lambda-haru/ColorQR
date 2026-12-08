"""Tests for Unmasked Continuous 1px Column Audio ColorQR codec, calibration, and CLI."""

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
    decode_audio_header_rs,
    decode_wav_bytes,
    encode_pcm16_wav,
    pack_audio_header_rs,
    resample_pcm16,
)
from colorqr.cli import main
from colorqr.format_info import (
    AUDIO_FORMAT_MASK,
    decode_format_info_auto,
    encode_format_bits,
)
from colorqr.layout import (
    audio_serpentine_coords,
    build_base_grid,
)
from colorqr.spec import (
    AUDIO_HEADER_MODULE_COUNT,
    MAX_VERSION,
    MIN_AUDIO_VERSION,
    audio_data_module_count,
    audio_pilot_coords,
)


def _synth_voice_music_pcm(duration_sec: float, rate: int = 16000) -> np.ndarray:
    n = int(round(duration_sec * rate))
    t = np.arange(n, dtype=np.float64) / float(rate)
    env = 0.65 + 0.35 * np.sin(2.0 * math.pi * 2.2 * t)
    sig = env * (
        0.45 * np.sin(2.0 * math.pi * 260.0 * t)
        + 0.25 * np.sin(2.0 * math.pi * 520.0 * t + 0.4)
        + 0.15 * np.sin(2.0 * math.pi * 780.0 * t + 1.1)
    )
    return np.rint(np.clip(sig, -0.95, 0.95) * 28000.0).astype(np.int16)


def _snr_and_corr(ref: np.ndarray, est: np.ndarray) -> tuple[float, float]:
    r = ref.astype(np.float64)
    e = est.astype(np.float64)
    m = min(r.size, e.size)
    r, e = r[:m], e[:m]
    noise = r - e
    p_sig = float(np.mean(r**2))
    p_noise = max(1e-9, float(np.mean(noise**2)))
    snr = 10.0 * math.log10(p_sig / p_noise)
    corr = float(np.corrcoef(r, e)[0, 1])
    return snr, corr


def test_audio_spec_pilots_and_serpentine_layout() -> None:
    for v in range(MIN_AUDIO_VERSION, MAX_VERSION + 1):
        _, func_base = build_base_grid(v)
        tl, tr, bl = audio_pilot_coords(v)
        all_pilots = tl + tr + bl
        assert len(all_pilots) == 48
        assert len(set(all_pilots)) == 48
        for r, c in all_pilots:
            assert not func_base[r, c], f"Pilot overlaps functional cell at V{v} ({r},{c})"

        (hdr_r, hdr_c), (strip_r, strip_c, is_down, _, _) = audio_serpentine_coords(v)
        assert hdr_r.size == AUDIO_HEADER_MODULE_COUNT
        assert strip_r.size == audio_data_module_count(v)
        # Left-to-right column order
        assert np.all(np.diff(strip_c) >= 0)
        # Alternating top->down / bottom->up orientation per column
        assert np.all(is_down == ((strip_c & 1) == 0))

    # Header RS(30, 12) survives up to 9 byte errors (30% header damage)
    cw30 = bytearray(pack_audio_header_rs(AudioProfile.BALANCED, 10, 6000, 18000, 27500))
    assert len(cw30) == 30
    for idx in (0, 3, 7, 11, 14, 18, 21, 25, 29):
        cw30[idx] ^= 0xA5
    prof, sub_px, sr, total_s, peak, n_err = decode_audio_header_rs(bytes(cw30))
    assert prof == AudioProfile.BALANCED
    assert sub_px == 10
    assert sr == 6000
    assert total_s == 18000
    assert peak == 27500
    assert n_err == 9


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


def test_continuous_1px_matrix_and_png_high_snr_roundtrip() -> None:
    pcm = _synth_voice_music_pcm(2.5, rate=16000)

    for prof, expected_sr in (
        (AudioProfile.LONG, 4000),
        (AudioProfile.BALANCED, 6000),
        (AudioProfile.CLEAR, 8000),
    ):
        mat = encode_audio_matrix(pcm, 16000, profile=prof, sub_px=10)
        assert mat.is_audio
        assert mat.masks == (0, 0, 0)
        assert mat.audio_pixels is not None
        assert mat.audio_sub_px == 10

        # Verify 1px vertical variation exists INSIDE individual 10px module cells (no blocks!)
        _, (strip_r, strip_c, _, _, _) = audio_serpentine_coords(mat.version)
        r0, c0 = int(strip_r[0]), int(strip_c[0])
        col_slice = mat.audio_pixels[r0 * 10 : (r0 + 1) * 10, c0]
        assert np.ptp(col_slice) > 0.01

        res_mat = decode_audio_matrix(mat)
        assert res_mat.is_audio and res_mat.audio is not None
        assert res_mat.extension == "wav"
        assert res_mat.text is None
        assert res_mat.audio.sample_rate == expected_sr
        assert res_mat.audio.profile == prof

        ref = resample_pcm16(pcm, 16000, expected_sr)
        snr_m, corr_m = _snr_and_corr(ref, res_mat.audio.pcm16)
        assert snr_m > 50.0 and corr_m > 0.999

        png = encode_audio_to_png(pcm, sample_rate=16000, profile=prof, module_size=10)
        res_img = decode_image(png)
        assert res_img.is_audio and res_img.audio is not None
        snr_p, corr_p = _snr_and_corr(ref, res_img.audio.pcm16)
        assert snr_p > 38.0 and corr_p > 0.9999

        wav_pcm, wav_sr = decode_wav_bytes(res_img.data)
        assert wav_sr == expected_sr
        assert np.array_equal(wav_pcm, res_img.audio.pcm16)

    # Verify standard 8-color ColorQR decodes seamlessly alongside continuous audio
    std_png = encode_to_png("Standard ColorQR check 日本語", ec_level=ECLevel.M, module_size=6)
    res_std = decode_image(std_png)
    assert not res_std.is_audio and res_std.audio is None
    assert res_std.text == "Standard ColorQR check 日本語"


def test_audio_camera_degradation_gamma_crosstalk_vignette_blur_jpeg() -> None:
    import cv2

    pcm = _synth_voice_music_pcm(3.0, rate=8000)
    png_img = encode_audio_to_png(
        pcm, sample_rate=8000, ec_level=ECLevel.M, profile=AudioProfile.BALANCED, module_size=10
    )
    arr = np.asarray(png_img, dtype=np.float64) / 255.0
    h, w, _ = arr.shape

    # Optical Gaussian blur, display gamma, 3x3 crosstalk + pedestal, lighting gradient, sensor noise + JPEG
    blurred = cv2.GaussianBlur(arr, (0, 0), sigmaX=0.6, sigmaY=0.6)
    curved = np.power(np.clip(blurred, 0.0, 1.0), 1.95)
    crosstalk = np.array(
        [
            [0.91, 0.07, 0.02],
            [0.05, 0.89, 0.06],
            [0.02, 0.06, 0.90],
        ],
        dtype=np.float64,
    )
    mixed = curved @ crosstalk.T + np.array([0.03, 0.025, 0.03])
    yy = np.linspace(0.0, 1.0, h)[:, None]
    xx = np.linspace(0.0, 1.0, w)[None, :]
    illum = (0.76 + 0.27 * (1.0 - 0.55 * xx - 0.35 * yy))[:, :, None]
    lit = np.clip(mixed * illum, 0.0, 1.0)

    rng = np.random.default_rng(7)
    noisy = np.clip(lit + rng.normal(0.0, 0.006, size=lit.shape), 0.0, 1.0)
    u8 = np.rint(noisy * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="JPEG", quality=88)
    buf.seek(0)
    degraded = Image.open(buf).convert("RGB")

    res = decode_image(degraded)
    assert res.is_audio and res.audio is not None
    assert res.audio.sample_rate == 6000
    assert res.audio.sub_px == 10

    ref = resample_pcm16(pcm, 8000, 6000)
    snr, corr = _snr_and_corr(ref, res.audio.pcm16)
    assert corr > 0.90, f"Low degraded audio correlation: {corr:.3f}"
    assert snr > 8.0, f"Low degraded audio SNR: {snr:.2f} dB"


def test_cli_encode_audio_and_decode(tmp_path, capsys) -> None:
    pcm = _synth_voice_music_pcm(1.5, rate=8000)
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
            "10",
        ]
    )
    assert rc == 0
    assert png_out.exists()
    out_enc = capsys.readouterr().out
    assert "Encoded Audio" in out_enc
    assert "sub_px=10" in out_enc

    rc2 = main(["decode", str(png_out), "-o", str(wav_out), "--info"])
    assert rc2 == 0
    out_dec = capsys.readouterr().out
    assert "audio=long" in out_dec
    assert "rate=4000hz" in out_dec
    assert "sub_px=10" in out_dec
    assert wav_out.exists()
    dec_pcm, dec_sr = decode_wav_bytes(wav_out.read_bytes())
    assert dec_sr == 4000
    ref = resample_pcm16(pcm, 8000, 4000)
    snr, corr = _snr_and_corr(ref, dec_pcm)
    assert snr > 38.0 and corr > 0.9999
