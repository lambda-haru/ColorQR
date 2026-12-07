"""Tests for the ColorQR CLI (`encode`, `decode`, `info`, `compare`)."""

import random
from PIL import Image

from colorqr.cli import main
from colorqr.codec import decode_image
from colorqr.types import Mode


def test_cli_encode_decode_text_roundtrip(tmp_path, capsys) -> None:
    out_png = tmp_path / "msg.png"
    rc = main(["encode", "CLI Test 日本語 12345", "-o", str(out_png), "-e", "Q"])
    assert rc == 0
    assert out_png.exists()

    capsys.readouterr()
    rc = main(["decode", str(out_png), "--info"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "CLI Test 日本語 12345" in captured.out
    assert "ec=Q" in captured.out


def test_cli_encode_decode_binary_file(tmp_path) -> None:
    src_bin = tmp_path / "payload.bin"
    dst_bin = tmp_path / "decoded.bin"
    out_png = tmp_path / "bin.png"
    raw = bytes(range(256)) * 2
    src_bin.write_bytes(raw)

    assert main(["encode", "--from-file", str(src_bin), "-o", str(out_png), "-q"]) == 0
    assert main(["decode", str(out_png), "-o", str(dst_bin)]) == 0
    assert dst_bin.read_bytes() == raw


def test_cli_info_output(capsys) -> None:
    rc = main(["info", "--version", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "19" in out
    assert "57" in out
    assert "3.0x" in out


def test_cli_encode_standard_text_and_binary(tmp_path, capsys) -> None:
    std_png = tmp_path / "std.png"
    rc = main(["encode", "Standard QR test 日本語 12345", "-o", str(std_png), "--standard", "-e", "M"])
    assert rc == 0
    assert std_png.exists()
    out = capsys.readouterr().out
    assert "Encoded standard QR" in out

    with Image.open(std_png) as img:
        assert img.mode == "RGB"
        assert img.width == img.height

    src_bin = tmp_path / "std.bin"
    src_bin.write_bytes(b"\x00\x01\xff" * 15)
    std_bin_png = tmp_path / "std_bin.png"
    assert main(["encode", "--from-file", str(src_bin), "-o", str(std_bin_png), "--standard", "-q"]) == 0
    assert std_bin_png.exists()


def test_cli_compare_text_and_options(tmp_path, capsys) -> None:
    out_dir = tmp_path / "cmp"
    payload = "ColorQR vs Standard QR comparison payload 日本語テスト 0123456789 " * 6
    rc = main(["compare", payload, "-o", str(out_dir), "--compress", "off", "-e", "M"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ColorQR" in out
    assert "Standard QR" in out
    assert "Module area:" in out

    color_png = out_dir / "colorqr.png"
    std_png = out_dir / "standard.png"
    cmp_png = out_dir / "comparison.png"
    assert color_png.exists()
    assert std_png.exists()
    assert cmp_png.exists()

    assert decode_image(color_png).text == payload

    with Image.open(color_png) as ci, Image.open(std_png) as si, Image.open(cmp_png) as mi:
        assert ci.width < si.width
        assert mi.width > si.width

    # Test --match-image-size and --no-side-by-side
    out_matched = tmp_path / "cmp_matched"
    assert main(["compare", payload, "-o", str(out_matched), "--compress", "off", "--match-image-size", "-q"]) == 0
    assert (out_matched / "comparison.png").exists()

    out_nosbs = tmp_path / "cmp_nosbs"
    assert main(["compare", payload, "-o", str(out_nosbs), "--no-side-by-side", "-q"]) == 0
    assert (out_nosbs / "colorqr.png").exists()
    assert (out_nosbs / "standard.png").exists()
    assert not (out_nosbs / "comparison.png").exists()


def test_cli_compare_standard_overflow_still_writes_colorqr(tmp_path, capsys) -> None:
    # 3,500 random incompressible bytes exceed Standard QR V40-M (2,334B) while fitting ColorQR (7,002B)
    rng = random.Random(2026)
    src_bin = tmp_path / "large.bin"
    raw = bytes(rng.randrange(256) for _ in range(3500))
    src_bin.write_bytes(raw)

    out_dir = tmp_path / "cmp_overflow"
    rc = main(["compare", "--from-file", str(src_bin), "-o", str(out_dir), "-e", "M"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "OVERFLOW" in out
    assert (out_dir / "colorqr.png").exists()
    assert not (out_dir / "standard.png").exists()
    assert not (out_dir / "comparison.png").exists()
    assert decode_image(out_dir / "colorqr.png").data == raw


def test_cli_binary_extension_metadata_auto_override_and_no_ext(tmp_path, capsys) -> None:
    src_png = tmp_path / "sample.png"
    payload = b"\x89PNG\r\n\x1a\n" + bytes(range(128))
    src_png.write_bytes(payload)

    # 1. Auto-detect extension from --from-file
    qr_auto = tmp_path / "qr_auto.png"
    assert main(["encode", "--from-file", str(src_png), "-o", str(qr_auto), "-q"]) == 0
    dec_auto = decode_image(qr_auto)
    assert dec_auto.data == payload
    assert dec_auto.extension == "png"
    assert Mode.META in dec_auto.modes

    capsys.readouterr()
    assert main(["decode", str(qr_auto), "--info"]) == 0
    out_auto = capsys.readouterr().out
    assert "(.png)" in out_auto
    assert "ext=png" in out_auto

    # 2. Override extension with --ext
    qr_override = tmp_path / "qr_override.png"
    assert (
        main(
            [
                "encode",
                "--from-file",
                str(src_png),
                "--ext",
                "pdf",
                "-o",
                str(qr_override),
                "-q",
            ]
        )
        == 0
    )
    dec_override = decode_image(qr_override)
    assert dec_override.data == payload
    assert dec_override.extension == "pdf"

    # 3. Suppress extension with --no-ext
    qr_noext = tmp_path / "qr_noext.png"
    assert (
        main(["encode", "--from-file", str(src_png), "--no-ext", "-o", str(qr_noext), "-q"])
        == 0
    )
    dec_noext = decode_image(qr_noext)
    assert dec_noext.data == payload
    assert dec_noext.extension is None
    assert Mode.META not in dec_noext.modes
