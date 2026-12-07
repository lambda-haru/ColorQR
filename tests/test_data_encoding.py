"""Tests for multi-mode bitstream encoding, DP segmentation, CCI expansion, and zlib."""

import pytest

from colorqr.data_encoding import (
    decode_data_codewords,
    optimal_segment_str,
    select_version_and_encode_data,
)
from colorqr.types import CapacityError, DecodeError, ECLevel, Mode


@pytest.mark.parametrize(
    "payload,expected_mode",
    [
        ("01234567890123456789", Mode.NUMERIC),
        ("HTTPS://EXAMPLE.COM/AB12", Mode.ALPHANUMERIC),
        ("日本語漢字記号", Mode.KANJI),
        ("hello lower utf8 😀", Mode.BYTE),
    ],
)
def test_mode_selection_and_roundtrip(payload: str, expected_mode: Mode) -> None:
    v, cw, modes, compressed = select_version_and_encode_data(
        payload, ECLevel.M, compress="off"
    )
    assert not compressed
    assert expected_mode in modes
    raw, dec_modes, dec_comp = decode_data_codewords(cw, v)
    assert raw.decode("utf-8") == payload
    assert dec_modes == modes
    assert not dec_comp


def test_mixed_multi_mode_segmentation_roundtrip() -> None:
    payload = "123456789012345HTTPS://COLORQR.DEV/日本語文字列😀絵文字abc987654321098"
    segs, bit_len = optimal_segment_str(payload, version=1)
    mode_set = {s.mode for s in segs}
    assert {Mode.NUMERIC, Mode.ALPHANUMERIC, Mode.KANJI, Mode.BYTE}.issubset(mode_set)
    # Optimal segmentation should strictly beat pure UTF-8 byte mode
    byte_only_bits = 4 + 10 + 8 * len(payload.encode("utf-8"))
    assert bit_len < byte_only_bits

    v, cw, modes, _ = select_version_and_encode_data(payload, ECLevel.M, compress="off")
    raw, dec_modes, _ = decode_data_codewords(cw, v)
    assert raw.decode("utf-8") == payload
    assert dec_modes == modes


def test_expanded_cci_allows_over_255_bytes_in_v6() -> None:
    # V6-L ColorQR capacity is 408 bytes (> 255 bytes where standard 8-bit BYTE CCI overflows)
    payload = bytes(i % 251 for i in range(380))
    v, cw, modes, _ = select_version_and_encode_data(
        payload, ECLevel.L, version=6, compress="off"
    )
    assert v == 6
    assert modes == (Mode.BYTE,)
    raw, _, _ = decode_data_codewords(cw, 6)
    assert raw == payload


def test_zlib_auto_on_off() -> None:
    repetitive = "ColorQR-MCY-3bit-" * 80
    v_off, _, _, comp_off = select_version_and_encode_data(
        repetitive, ECLevel.M, compress="off"
    )
    v_auto, cw_auto, modes_auto, comp_auto = select_version_and_encode_data(
        repetitive, ECLevel.M, compress="auto"
    )
    assert not comp_off
    assert comp_auto
    assert modes_auto == (Mode.ZLIB,)
    assert v_auto < v_off

    raw, dec_modes, dec_comp = decode_data_codewords(cw_auto, v_auto)
    assert raw.decode("utf-8") == repetitive
    assert dec_modes == (Mode.ZLIB,)
    assert dec_comp

    # Short non-compressible string should stay uncompressed under auto
    short = "12345678"
    _, _, _, comp_short = select_version_and_encode_data(short, ECLevel.M, compress="auto")
    assert not comp_short


def test_empty_and_binary_roundtrip() -> None:
    for payload in ("", b"", bytes(range(256))):
        v, cw, _, _ = select_version_and_encode_data(payload, ECLevel.M, compress="off")
        raw, _, _ = decode_data_codewords(cw, v)
        expected = payload.encode("utf-8") if isinstance(payload, str) else payload
        assert raw == expected


def test_capacity_overflow_raises() -> None:
    oversized = bytes(i % 251 for i in range(9000))  # > V40-L 8,868 bytes, incompressible-ish
    # Make incompressible high-entropy bytes
    import random
    rng = random.Random(123)
    incompressible = bytes(rng.randrange(256) for _ in range(9000))
    with pytest.raises(CapacityError):
        select_version_and_encode_data(incompressible, ECLevel.L, compress="auto")


def test_corrupt_zlib_stream_raises_decode_error() -> None:
    # Craft valid header for Mode.ZLIB (0b1001) + count=4 + garbage bytes
    # V1 ZLIB CCI = 10 bits: 1001 0000000100 <4 bytes> -> 10010000 000100xx ...
    bad_bits = (0b1001 << 10) | 4  # 14 bits
    b0 = (bad_bits >> 6) & 0xFF
    b1 = ((bad_bits & 0x3F) << 2)
    cw = bytes([b0, b1, 0xFF, 0xFE, 0xFD, 0xFC, 0x00])
    with pytest.raises(DecodeError):
        decode_data_codewords(cw, 1)
