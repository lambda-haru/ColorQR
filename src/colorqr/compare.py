"""Standard monochrome QR encoding and side-by-side comparison helpers."""

from __future__ import annotations

from dataclasses import dataclass
from PIL import Image, ImageDraw, ImageFont

from colorqr.codec import encode_matrix
from colorqr.image_io import render_png
from colorqr.types import CapacityError, ColorQRMatrix, ECLevel


@dataclass(frozen=True)
class StandardQRResult:
    """Encoded standard monochrome QR symbol generated via `qrcode`."""

    version: int
    size: int
    ec_level: ECLevel
    image: Image.Image


@dataclass(frozen=True)
class ComparisonReport:
    """Side-by-side metrics and rendered images comparing ColorQR vs standard QR."""

    payload_bytes: int
    ec_level: ECLevel
    colorqr_matrix: ColorQRMatrix
    colorqr_image: Image.Image
    standard_qr: StandardQRResult | None
    standard_error: str | None


def _import_qrcode():
    try:
        import qrcode
        import qrcode.exceptions
    except ImportError as exc:
        raise RuntimeError(
            "The 'qrcode' package is required for standard QR generation and comparison. "
            "Install it with `pip install qrcode`."
        ) from exc
    return qrcode


def encode_standard_qr(
    data: str | bytes,
    *,
    ec_level: ECLevel | str = ECLevel.M,
    version: int | None = None,
    module_size: int = 10,
    quiet_zone: int = 4,
) -> StandardQRResult:
    """Encode payload into a standard monochrome QR code using the `qrcode` library."""
    qrcode = _import_qrcode()
    ec = ECLevel.parse(ec_level)
    if version is not None and not (1 <= version <= 40):
        raise ValueError(f"Version must be in 1..40, got {version}")
    if module_size < 1:
        raise ValueError(f"module_size must be >= 1, got {module_size}")
    if quiet_zone < 0:
        raise ValueError(f"quiet_zone must be >= 0, got {quiet_zone}")

    ec_map = {
        ECLevel.L: qrcode.ERROR_CORRECT_L,
        ECLevel.M: qrcode.ERROR_CORRECT_M,
        ECLevel.Q: qrcode.ERROR_CORRECT_Q,
        ECLevel.H: qrcode.ERROR_CORRECT_H,
    }
    qr = qrcode.QRCode(
        version=version,
        error_correction=ec_map[ec],
        box_size=module_size,
        border=quiet_zone,
    )
    qr.add_data(data)
    try:
        qr.make(fit=(version is None))
    except qrcode.exceptions.DataOverflowError as exc:
        raise CapacityError(f"Standard QR overflow: {exc}") from exc
    except ValueError as exc:
        if "Invalid version" in str(exc):
            raise CapacityError(
                f"Payload exceeds maximum standard QR V40-{ec.value} capacity"
            ) from exc
        raise

    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    return StandardQRResult(
        version=int(qr.version),
        size=int(qr.modules_count),
        ec_level=ec,
        image=img,
    )


def compare_qr(
    data: str | bytes,
    *,
    ec_level: ECLevel | str = ECLevel.M,
    version: int | None = None,
    compress: str = "auto",
    module_size: int = 10,
    quiet_zone: int = 4,
    extension: str | None = None,
) -> ComparisonReport:
    """Encode payload with both ColorQR and standard QR and gather metrics."""
    ec = ECLevel.parse(ec_level)
    payload_bytes = len(data.encode("utf-8")) if isinstance(data, str) else len(data)

    c_matrix = encode_matrix(
        data,
        ec_level=ec,
        version=version,
        compress=compress,
        extension=extension,
    )
    c_img = render_png(c_matrix, module_size=module_size, quiet_zone=quiet_zone)

    std_res: StandardQRResult | None = None
    std_err: str | None = None
    try:
        std_res = encode_standard_qr(
            data,
            ec_level=ec,
            version=version,
            module_size=module_size,
            quiet_zone=quiet_zone,
        )
    except CapacityError as exc:
        std_err = str(exc)

    return ComparisonReport(
        payload_bytes=payload_bytes,
        ec_level=ec,
        colorqr_matrix=c_matrix,
        colorqr_image=c_img,
        standard_qr=std_res,
        standard_error=std_err,
    )


def build_comparison_image(
    color_img: Image.Image,
    std_img: Image.Image,
    *,
    color_label: str,
    std_label: str,
    match_image_size: bool = False,
) -> Image.Image:
    """Compose a side-by-side RGB comparison image with clean ASCII headers."""
    c_panel = color_img.convert("RGB")
    s_panel = std_img.convert("RGB")

    if match_image_size and c_panel.size != s_panel.size:
        c_panel = c_panel.resize(s_panel.size, resample=Image.Resampling.NEAREST)

    font = ImageFont.load_default(size=16)
    pad = 24
    gap = 32
    header_h = 44

    # Ensure each column is wide enough for its header label
    dummy_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    c_text_w = dummy_draw.textbbox((0, 0), color_label, font=font)[2]
    s_text_w = dummy_draw.textbbox((0, 0), std_label, font=font)[2]

    col_w1 = max(c_panel.width, c_text_w + 8)
    col_w2 = max(s_panel.width, s_text_w + 8)
    body_h = max(c_panel.height, s_panel.height)

    canvas_w = pad + col_w1 + gap + col_w2 + pad
    canvas_h = pad + header_h + body_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    x1 = pad
    x2 = pad + col_w1 + gap

    c_tx = x1 + (col_w1 - c_text_w) // 2
    s_tx = x2 + (col_w2 - s_text_w) // 2
    draw.text((c_tx, pad), color_label, fill=(15, 23, 42), font=font)
    draw.text((s_tx, pad), std_label, fill=(15, 23, 42), font=font)

    c_ix = x1 + (col_w1 - c_panel.width) // 2
    c_iy = pad + header_h + (body_h - c_panel.height) // 2
    s_ix = x2 + (col_w2 - s_panel.width) // 2
    s_iy = pad + header_h + (body_h - s_panel.height) // 2

    canvas.paste(c_panel, (c_ix, c_iy))
    canvas.paste(s_panel, (s_ix, s_iy))
    return canvas
