"""ColorQR: 3-bit per module MCY Color QR Code encoder and decoder."""

from colorqr.calibration import classify_rgb_grid, extract_finder_palettes
from colorqr.codec import (
    capacity_info,
    decode_image,
    decode_matrix,
    decode_rgb_grid,
    encode_matrix,
    encode_to_png,
)
from colorqr.compare import (
    ComparisonReport,
    StandardQRResult,
    build_comparison_image,
    compare_qr,
    encode_standard_qr,
)
from colorqr.image_io import image_to_rgb_grid, render_png
from colorqr.types import (
    CapacityError,
    ColorQRError,
    ColorQRMatrix,
    DecodeError,
    DecodeResult,
    ECLevel,
    FormatError,
    MetaTag,
    Mode,
    ReedSolomonError,
)

__all__ = [
    "CapacityError",
    "ColorQRError",
    "ColorQRMatrix",
    "ComparisonReport",
    "DecodeError",
    "DecodeResult",
    "ECLevel",
    "FormatError",
    "MetaTag",
    "Mode",
    "ReedSolomonError",
    "StandardQRResult",
    "build_comparison_image",
    "capacity_info",
    "classify_rgb_grid",
    "compare_qr",
    "decode_image",
    "decode_matrix",
    "decode_rgb_grid",
    "encode_matrix",
    "encode_standard_qr",
    "encode_to_png",
    "extract_finder_palettes",
    "image_to_rgb_grid",
    "render_png",
]
