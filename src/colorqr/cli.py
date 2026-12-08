"""Command-line interface for ColorQR."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from colorqr.codec import (
    capacity_info,
    decode_image,
    encode_audio_matrix,
    encode_matrix,
)
from colorqr.compare import build_comparison_image, compare_qr, encode_standard_qr
from colorqr.image_io import render_png
from colorqr.types import AudioProfile, ColorQRError, ECLevel


def _read_payload(args: argparse.Namespace) -> str | bytes | None:
    if args.from_file:
        path = Path(args.from_file)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        return path.read_bytes()
    if args.data is not None:
        return args.data
    print("Error: provide positional data or --from-file", file=sys.stderr)
    return None


def _resolve_extension(args: argparse.Namespace) -> str | None:
    if args.no_ext:
        return None
    if args.ext is not None:
        return args.ext
    if args.from_file:
        return Path(args.from_file).suffix or None
    return None


def _add_extension_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--ext",
        default=None,
        help="Explicit file extension metadata (e.g. png, pdf)",
    )
    subparser.add_argument(
        "--no-ext",
        action="store_true",
        help="Do not auto-attach extension metadata when reading --from-file",
    )


def _cmd_encode(args: argparse.Namespace) -> int:
    payload = _read_payload(args)
    if payload is None:
        return 2

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.standard:
        res = encode_standard_qr(
            payload,
            ec_level=args.ec,
            version=args.version,
            module_size=args.module_size,
            quiet_zone=args.quiet_zone,
        )
        res.image.save(out_path, format="PNG")
        if not args.quiet:
            print(
                f"Encoded standard QR -> {out_path} "
                f"(V{res.version}-{res.ec_level.value}, "
                f"{res.size}x{res.size} modules, "
                f"image={res.image.width}x{res.image.height}px)"
            )
        return 0

    matrix = encode_matrix(
        payload,
        ec_level=args.ec,
        version=args.version,
        compress=args.compress,
        extension=_resolve_extension(args),
    )
    img = render_png(
        matrix,
        module_size=args.module_size,
        quiet_zone=args.quiet_zone,
    )
    img.save(out_path, format="PNG")
    if not args.quiet:
        print(
            f"Encoded -> {out_path} "
            f"(V{matrix.version}-{matrix.ec_level.value}, "
            f"{matrix.size}x{matrix.size} modules, masks={matrix.masks}, "
            f"image={img.width}x{img.height}px)"
        )
    return 0


def _cmd_encode_audio(args: argparse.Namespace) -> int:
    wav_path = Path(args.wav_file)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    matrix = encode_audio_matrix(
        wav_path,
        ec_level=args.ec,
        version=args.version,
        profile=args.profile,
        target_sample_rate=args.rate,
        bits_per_sample=args.bits,
    )
    img = render_png(
        matrix,
        module_size=args.module_size,
        quiet_zone=args.quiet_zone,
    )
    img.save(out_path, format="PNG")
    if not args.quiet:
        print(
            f"Encoded Audio -> {out_path} "
            f"(V{matrix.version}-{matrix.ec_level.value}, profile={args.profile}, "
            f"{matrix.size}x{matrix.size} modules, masks={matrix.masks}, "
            f"image={img.width}x{img.height}px)"
        )
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    res = decode_image(
        args.image,
        spatial_interpolation=not args.no_spatial_interp,
    )
    if args.output_file:
        Path(args.output_file).write_bytes(res.data)
    elif args.raw:
        sys.stdout.buffer.write(res.data)
        sys.stdout.buffer.flush()
    else:
        if res.audio is not None:
            a = res.audio
            print(
                f"<audio: {a.duration_sec:.2f}s, {a.sample_rate}Hz, "
                f"{a.bits_per_sample}-bit ADPCM ({a.profile.value}), "
                f"plc={a.plc_frames}/{a.total_frames}, "
                f"rs_failed={a.failed_rs_blocks}/{a.total_rs_blocks}>"
            )
        else:
            text = res.text
            if text is not None:
                print(text)
            else:
                ext_part = f" (.{res.extension})" if res.extension else ""
                print(f"<binary {len(res.data)} bytes{ext_part}: {res.data[:32].hex()}...>")

    if args.info:
        modes_str = ",".join(m.name for m in res.modes) if res.modes else "NONE"
        ext_info = f" ext={res.extension}" if res.extension is not None else ""
        audio_info = ""
        if res.audio is not None:
            a = res.audio
            audio_info = (
                f" audio={a.profile.value} rate={a.sample_rate}hz "
                f"duration={a.duration_sec:.2f}s plc={a.plc_frames}/{a.total_frames} "
                f"rs_failed={a.failed_rs_blocks}/{a.total_rs_blocks}"
            )
        print(
            f"[info] version={res.version} ec={res.ec_level.value} "
            f"masks={res.masks} modes={modes_str} compressed={res.compressed} "
            f"bytes={len(res.data)} rs_errors={res.corrected_errors} "
            f"fmt_bit_errors={res.format_bit_errors}{ext_info}{audio_info}",
            file=sys.stderr if args.raw else sys.stdout,
        )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    ecs = [ECLevel.parse(args.ec)] if args.ec else list(ECLevel)
    if args.version is not None:
        versions = [args.version]
    elif args.all:
        versions = list(range(1, 41))
    else:
        versions = [1, 2, 3, 5, 7, 10, 15, 20, 27, 35, 40]

    header = (
        f"{'Ver':>3}  {'Grid':>7}  {'EC':>2}  "
        f"{'StdQR(B)':>8}  {'ColorQR(B)':>10}  {'Ratio':>5}  {'Blocks':>6}"
    )
    print(header)
    print("-" * len(header))
    for v in versions:
        for ec in ecs:
            c = capacity_info(v, ec)
            print(
                f"{c['version']:>3}  {c['size']:>3}x{c['size']:<3}  {c['ec_level']:>2}  "
                f"{c['standard_qr_data_bytes']:>8}  {c['colorqr_data_bytes']:>10}  "
                f"{'3.0x':>5}  {c['total_blocks']:>6}"
            )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    payload = _read_payload(args)
    if payload is None:
        return 2

    report = compare_qr(
        payload,
        ec_level=args.ec,
        version=args.version,
        compress=args.compress,
        module_size=args.module_size,
        quiet_zone=args.quiet_zone,
        extension=_resolve_extension(args),
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    color_path = out_dir / "colorqr.png"
    report.colorqr_image.save(color_path, format="PNG")

    std_path: Path | None = None
    cmp_path: Path | None = None
    c_mat = report.colorqr_matrix
    c_img = report.colorqr_image

    if report.standard_qr is not None:
        std = report.standard_qr
        std_path = out_dir / "standard.png"
        std.image.save(std_path, format="PNG")
        if not args.no_side_by_side:
            cmp_img = build_comparison_image(
                c_img,
                std.image,
                color_label=f"ColorQR V{c_mat.version}-{c_mat.ec_level.value} ({c_mat.size}x{c_mat.size})",
                std_label=f"Standard QR V{std.version}-{std.ec_level.value} ({std.size}x{std.size})",
                match_image_size=args.match_image_size,
            )
            cmp_path = out_dir / "comparison.png"
            cmp_img.save(cmp_path, format="PNG")

    if not args.quiet:
        c_mods = c_mat.size * c_mat.size
        print(f"Payload: {report.payload_bytes} bytes | EC: {report.ec_level.value}")
        print(
            f"{'Symbol':<12}  {'Ver':>4}  {'Grid':>9}  {'Modules':>8}  {'Image':>13}"
        )
        print("-" * 54)
        print(
            f"{'ColorQR':<12}  {'V' + str(c_mat.version):>4}  "
            f"{str(c_mat.size) + 'x' + str(c_mat.size):>9}  {c_mods:>8}  "
            f"{str(c_img.width) + 'x' + str(c_img.height) + 'px':>13}"
        )
        if report.standard_qr is not None:
            std = report.standard_qr
            s_mods = std.size * std.size
            area_ratio = c_mods / s_mods
            reduction = (1.0 - area_ratio) * 100.0
            print(
                f"{'Standard QR':<12}  {'V' + str(std.version):>4}  "
                f"{str(std.size) + 'x' + str(std.size):>9}  {s_mods:>8}  "
                f"{str(std.image.width) + 'x' + str(std.image.height) + 'px':>13}"
            )
            print(
                f"Module area: {area_ratio:.2f}x ({-reduction:+.1f}% modules vs Standard QR)"
            )
        else:
            print(f"{'Standard QR':<12}  OVERFLOW ({report.standard_error})")

        print(f"Saved ColorQR -> {color_path}")
        if std_path is not None:
            print(f"Saved Standard QR -> {std_path}")
        if cmp_path is not None:
            print(f"Saved Side-by-Side -> {cmp_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colorqr",
        description="ColorQR: 3-bit per module MCY Color QR code encoder & decoder",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_enc = sub.add_parser("encode", help="Encode text or file to a ColorQR (or standard QR) PNG")
    p_enc.add_argument("data", nargs="?", help="Input string to encode")
    p_enc.add_argument("-f", "--from-file", help="Read raw binary payload from file")
    p_enc.add_argument("-o", "--output", required=True, help="Output PNG file path")
    p_enc.add_argument("-e", "--ec", default="M", choices=["L", "M", "Q", "H"], help="EC level")
    p_enc.add_argument("-v", "--version", type=int, default=None, help="Force QR version (1..40)")
    p_enc.add_argument(
        "--compress",
        default="auto",
        choices=["auto", "on", "off"],
        help="zlib compression mode (default: auto, ColorQR only)",
    )
    p_enc.add_argument("--module-size", type=int, default=10, help="Pixels per module (default: 10)")
    p_enc.add_argument("--quiet-zone", type=int, default=4, help="Quiet zone in modules (default: 4)")
    p_enc.add_argument(
        "--standard",
        action="store_true",
        help="Generate a standard monochrome QR code using the qrcode module",
    )
    _add_extension_args(p_enc)
    p_enc.add_argument("-q", "--quiet", action="store_true", help="Suppress status output")
    p_enc.set_defaults(func=_cmd_encode)

    p_aud = sub.add_parser("encode-audio", help="Encode a WAV audio file to a Float ColorQR PNG")
    p_aud.add_argument("wav_file", help="Input WAV audio file path")
    p_aud.add_argument("-o", "--output", required=True, help="Output PNG file path")
    p_aud.add_argument("-e", "--ec", default="M", choices=["L", "M", "Q", "H"], help="EC level")
    p_aud.add_argument("-v", "--version", type=int, default=None, help="Force QR version (4..40)")
    p_aud.add_argument(
        "--profile",
        default="balanced",
        choices=[p.value for p in AudioProfile],
        help="Audio bitrate/quality preset (default: balanced)",
    )
    p_aud.add_argument("--rate", type=int, default=None, help="Override target sample rate (Hz)")
    p_aud.add_argument(
        "--bits",
        type=int,
        default=None,
        choices=[2, 3, 4],
        help="Override ADPCM bits per sample (2, 3, or 4)",
    )
    p_aud.add_argument("--module-size", type=int, default=10, help="Pixels per module (default: 10)")
    p_aud.add_argument("--quiet-zone", type=int, default=4, help="Quiet zone in modules (default: 4)")
    p_aud.add_argument("-q", "--quiet", action="store_true", help="Suppress status output")
    p_aud.set_defaults(func=_cmd_encode_audio)

    p_dec = sub.add_parser("decode", help="Decode a ColorQR PNG image")
    p_dec.add_argument("image", help="Input PNG image path")
    p_dec.add_argument("--info", action="store_true", help="Print symbol metadata")
    p_dec.add_argument("--raw", action="store_true", help="Write raw decoded bytes to stdout")
    p_dec.add_argument("-o", "--output-file", help="Write decoded bytes to file")
    p_dec.add_argument(
        "--no-spatial-interp",
        action="store_true",
        help="Disable 3-corner affine color interpolation",
    )
    p_dec.set_defaults(func=_cmd_decode)

    p_info = sub.add_parser("info", help="Show capacity table (ColorQR vs standard QR)")
    p_info.add_argument("-v", "--version", type=int, default=None, help="QR version (1..40)")
    p_info.add_argument("-e", "--ec", default=None, choices=["L", "M", "Q", "H"], help="Filter EC level")
    p_info.add_argument("--all", action="store_true", help="Show all 40 versions")
    p_info.set_defaults(func=_cmd_info)

    p_cmp = sub.add_parser(
        "compare",
        help="Generate both ColorQR and standard QR codes and compare size/density",
    )
    p_cmp.add_argument("data", nargs="?", help="Input string to encode")
    p_cmp.add_argument("-f", "--from-file", help="Read raw binary payload from file")
    p_cmp.add_argument(
        "-o",
        "--output-dir",
        required=True,
        help="Output directory for colorqr.png, standard.png, and comparison.png",
    )
    p_cmp.add_argument("-e", "--ec", default="M", choices=["L", "M", "Q", "H"], help="EC level")
    p_cmp.add_argument("-v", "--version", type=int, default=None, help="Force QR version (1..40)")
    p_cmp.add_argument(
        "--compress",
        default="auto",
        choices=["auto", "on", "off"],
        help="zlib compression mode for ColorQR (default: auto)",
    )
    p_cmp.add_argument("--module-size", type=int, default=10, help="Pixels per module (default: 10)")
    p_cmp.add_argument("--quiet-zone", type=int, default=4, help="Quiet zone in modules (default: 4)")
    p_cmp.add_argument(
        "--no-side-by-side",
        action="store_true",
        help="Skip generating comparison.png",
    )
    p_cmp.add_argument(
        "--match-image-size",
        action="store_true",
        help="Scale ColorQR in comparison.png to match Standard QR pixel dimensions",
    )
    _add_extension_args(p_cmp)
    p_cmp.add_argument("-q", "--quiet", action="store_true", help="Suppress comparison summary")
    p_cmp.set_defaults(func=_cmd_compare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ColorQRError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
