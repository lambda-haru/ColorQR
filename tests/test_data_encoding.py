"""Tests for multi-mode bitstream encoding, DP segmentation, CCI expansion, and zlib."""

import pytest

from colorqr.data_encoding import (
    _BitWriter,
    decode_data_codewords,
    decode_data_codewords_with_meta,
    decode_meta_tlv,
    encode_meta_tlv,
    extract_extension_from_filename,
    normalize_extension,
    optimal_segment_str,
    select_version_and_encode_data,
)
from colorqr.types import CapacityError, DecodeError, ECLevel, MetaTag, Mode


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


def test_meta_extension_roundtrip_and_backward_compatibility() -> None:
    payload = b"\x89PNG\r\n\x1a\n" + bytes(range(64)) * 3
    for compress in ("off", "auto", "on"):
        v, cw, modes, comp = select_version_and_encode_data(
            payload, ECLevel.M, compress=compress, extension="png"
        )
        assert Mode.META in modes
        raw, dec_modes, dec_comp, dec_ext = decode_data_codewords_with_meta(cw, v)
        assert raw == payload
        assert dec_modes == modes
        assert dec_comp == comp
        assert dec_ext == "png"

    # Backward compatibility: None and empty string emit no Mode.META and stay identical
    v_none, cw_none, modes_none, _ = select_version_and_encode_data(
        payload, ECLevel.M, compress="off", extension=None
    )
    v_empty, cw_empty, modes_empty, _ = select_version_and_encode_data(
        payload, ECLevel.M, compress="off", extension="  .  "
    )
    assert Mode.META not in modes_none
    assert (v_none, cw_none, modes_none) == (v_empty, cw_empty, modes_empty)
    raw, _, _, dec_ext = decode_data_codewords_with_meta(cw_none, v_none)
    assert raw == payload
    assert dec_ext is None


def test_extension_normalization_and_validation() -> None:
    assert normalize_extension(" .PNG ") == "png"
    assert normalize_extension(".tar.gz") == "tar.gz"
    assert normalize_extension(None) is None
    assert normalize_extension("...") is None

    assert extract_extension_from_filename("photo.PNG") == "png"
    assert extract_extension_from_filename("dir.v1/file") is None
    assert extract_extension_from_filename(".env") is None

    for bad in ("../etc", "a/b", "a\\b", "a\x00b", "a" * 65):
        with pytest.raises(ValueError):
            normalize_extension(bad)


def test_meta_tlv_skips_unknown_future_tags_and_rejects_truncation() -> None:
    body = (
        bytes([0x02, 10])
        + b"report.pdf"
        + bytes([int(MetaTag.EXTENSION), 3])
        + b"pdf"
        + bytes([0x7F, 2])
        + b"\xde\xad"
    )
    assert decode_meta_tlv(body) == "pdf"
    assert encode_meta_tlv("pdf") == bytes([int(MetaTag.EXTENSION), 3]) + b"pdf"

    # Build a full bitstream containing Mode.META with future tags followed by Mode.BYTE
    writer = _BitWriter()
    writer.write_bits(int(Mode.META), 4)
    writer.write_bits(len(body), 8)
    for b in body:
        writer.write_bits(b, 8)
    data_payload = b"%PDF-1.7 test"
    writer.write_bits(int(Mode.BYTE), 4)
    writer.write_bits(len(data_payload), 10)
    for b in data_payload:
        writer.write_bits(b, 8)
    cw = writer.to_padded_codewords(57)

    raw, modes, compressed, dec_ext = decode_data_codewords_with_meta(cw, version=1)
    assert raw == data_payload
    assert modes == (Mode.META, Mode.BYTE)
    assert not compressed
    assert dec_ext == "pdf"

    # Truncated TLV header or value must raise DecodeError
    with pytest.raises(DecodeError):
        decode_meta_tlv(bytes([0x01]))
    with pytest.raises(DecodeError):
        decode_meta_tlv(bytes([0x01, 5, ord("p"), ord("d")]))
