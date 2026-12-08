"""Core types, enums, dataclasses, and exceptions for ColorQR."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
import numpy as np
from numpy.typing import NDArray


class ColorQRError(Exception):
    """Base exception for all ColorQR errors."""


class CapacityError(ColorQRError):
    """Raised when input data exceeds maximum ColorQR capacity."""


class FormatError(ColorQRError):
    """Raised when Format Info or Version Info cannot be reliably decoded."""


class ReedSolomonError(ColorQRError):
    """Raised when Reed-Solomon error correction fails (uncorrectable errors)."""


class DecodeError(ColorQRError):
    """Raised when decoding an image, grid, or bitstream fails."""


class LDPCDecodeError(DecodeError):
    """Raised when QC-LDPC decoding or CRC verification fails."""


class ECLevel(str, Enum):
    """Error correction levels matching ISO/IEC 18004."""

    L = "L"
    M = "M"
    Q = "Q"
    H = "H"

    @classmethod
    def parse(cls, value: str | ECLevel) -> ECLevel:
        if isinstance(value, ECLevel):
            return value
        try:
            return cls(value.upper())
        except ValueError as exc:
            raise ValueError(f"Invalid EC level: {value!r} (expected L, M, Q, or H)") from exc


class AudioProfile(str, Enum):
    """Preset sample-rate bandwidth profiles for Continuous 1px Column Audio ColorQR."""

    LONG = "long"          # 4000 Hz continuous time-interleaved RGB
    BALANCED = "balanced"  # 6000 Hz continuous time-interleaved RGB
    CLEAR = "clear"        # 8000 Hz continuous time-interleaved RGB

    @classmethod
    def parse(cls, value: str | AudioProfile) -> AudioProfile:
        if isinstance(value, AudioProfile):
            return value
        try:
            return cls(value.lower())
        except ValueError as exc:
            raise ValueError(
                f"Invalid audio profile: {value!r} (expected long, balanced, or clear)"
            ) from exc


class Mode(IntEnum):
    """4-bit mode indicators for ColorQR data encoding."""

    TERMINATOR = 0b0000
    NUMERIC = 0b0001
    ALPHANUMERIC = 0b0010
    BYTE = 0b0100
    KANJI = 0b1000
    ZLIB = 0b1001
    META = 0b1010


class MetaTag(IntEnum):
    """TLV metadata tags stored inside Mode.META segments.

    Reserved future tags include 0x02 (filename) and 0x03 (MIME type).
    Decoders skip unrecognized tags cleanly so newer tags remain forward-compatible.
    """

    EXTENSION = 0x01


@dataclass(frozen=True)
class ColorQRMatrix:
    """Encoded ColorQR symbol matrix.

    Attributes:
        version: QR version in 1..40.
        ec_level: Error correction level (L, M, Q, H).
        mask_id: Unified mask pattern index (0..127 for standard, 0 for audio).
        cmy: Binary CMY module grid of shape (N, N, 3) with channel order (C, M, Y)
            and values 0 or 1 (dtype uint8).
    """

    version: int
    ec_level: ECLevel
    mask_id: int
    cmy: NDArray[np.uint8]
    is_audio: bool = False
    rgb_float: NDArray[np.float32] | None = None
    audio_pixels: NDArray[np.float32] | None = None
    audio_sub_px: int = 10

    @property
    def size(self) -> int:
        """Grid width/height N = 21 + 4 * (version - 1)."""
        return int(self.cmy.shape[0])

    def to_rgb_array(self) -> NDArray[np.uint8]:
        """Convert matrix to ideal (N, N, 3) sRGB uint8 array."""
        if self.rgb_float is not None:
            return np.rint(np.clip(self.rgb_float, 0.0, 1.0) * 255.0).astype(np.uint8)
        return ((1 - self.cmy) * 255).astype(np.uint8)


@dataclass(frozen=True)
class AudioDecodeInfo:
    """Decoded audio metadata and waveform samples for Continuous Column Audio ColorQR."""

    sample_rate: int
    profile: AudioProfile
    pcm16: NDArray[np.int16]
    duration_sec: float
    sub_px: int
    total_samples: int
    peak_pcm16: int
    header_corrected_errors: int
    psf_alpha: float = 0.0
    focus_score: float = 1.0
    noise_filtered: bool = False


@dataclass(frozen=True)
class DecodeResult:
    """Decoded payload and metadata from a ColorQR symbol."""

    data: bytes
    version: int
    ec_level: ECLevel
    mask_id: int
    modes: tuple[Mode, ...]
    compressed: bool
    corrected_errors: int
    format_bit_errors: int
    extension: str | None = None
    audio: AudioDecodeInfo | None = None

    @property
    def is_audio(self) -> bool:
        return self.audio is not None

    @property
    def text(self) -> str | None:
        """Decode payload bytes as UTF-8 if valid non-audio payload, otherwise None."""
        if self.audio is not None:
            return None
        try:
            return self.data.decode("utf-8")
        except UnicodeDecodeError:
            return None
