"""Tests for per-channel BCH(15,5) Format Info and monochrome BCH(18,6) Version Info."""

import pytest

from colorqr.format_info import (
    decode_format_info_channels,
    decode_version_info,
    encode_format_bits,
    encode_version_bits,
)
from colorqr.types import ECLevel, FormatError


def test_format_info_known_vectors() -> None:
    # ISO/IEC 18004 EC=M (00), Mask=0 (000) -> 0x5412
    assert encode_format_bits(ECLevel.M, 0) == 0x5412
    # EC=M (00), Mask=5 (101) -> 0x40CE (ISO/IEC 18004 Table C.1)
    assert encode_format_bits(ECLevel.M, 5) == 0x40CE
    # EC=L (01), Mask=0 (000) -> 0x77C4
    assert encode_format_bits(ECLevel.L, 0) == 0x77C4


def test_per_channel_format_info_roundtrip_and_noise_tolerance() -> None:
    for ec in ECLevel:
        masks = (0, 3, 7)
        codes = [encode_format_bits(ec, m) for m in masks]
        # Flip up to 3 bits on each copy of channel 2 (6 errors out of 30 bits)
        c_pair = (codes[0], codes[0] ^ 0b000000000000011)
        m_pair = (codes[1] ^ 0b000010000010000, codes[1])
        y_pair = (codes[2] ^ 0b101000000000001, codes[2] ^ 0b000101000000100)
        dec_ec, dec_masks, bit_errs = decode_format_info_channels((c_pair, m_pair, y_pair))
        assert dec_ec == ec
        assert dec_masks == masks
        assert bit_errs == 10  # 2 + 2 + 6


def test_format_info_rejects_excessive_corruption() -> None:
    c0 = encode_format_bits(ECLevel.L, 2)
    # Invert all 15 bits on copy 1 of channel 0 (15 errors in 30 bits > threshold 6)
    bad = c0 ^ 0x7FFF
    with pytest.raises(FormatError):
        decode_format_info_channels(((bad, c0), (c0, c0), (c0, c0)))


def test_version_info_known_vector_and_roundtrip() -> None:
    assert encode_version_bits(7) == 0x07C94
    for v in range(7, 41):
        code = encode_version_bits(v)
        samples = [code ^ 0b11, code, code ^ 0b10101, code, code, code ^ 0b10000]
        dec_v, errs = decode_version_info(samples, expected_version=v)
        assert dec_v == v
        assert errs == 6
