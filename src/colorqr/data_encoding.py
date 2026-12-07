"""Multi-mode bitstream encoder/decoder with O(N) DP segmentation and zlib compression."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import zlib

from colorqr.spec import MAX_VERSION, MIN_VERSION, cci_bits, get_rs_spec, version_group
from colorqr.types import CapacityError, DecodeError, ECLevel, MetaTag, Mode

MAX_EXTENSION_BYTES = 64


def normalize_extension(extension: str | None) -> str | None:
    """Normalize a file extension (lowercase, no leading dot) or return None if empty."""
    if extension is None:
        return None
    cleaned = extension.strip().lstrip(".").lower()
    if not cleaned:
        return None
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid file extension: {extension!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ValueError(f"Control characters are not allowed in file extension: {extension!r}")
    if len(cleaned.encode("utf-8")) > MAX_EXTENSION_BYTES:
        raise ValueError(
            f"File extension exceeds {MAX_EXTENSION_BYTES} UTF-8 bytes: {extension!r}"
        )
    return cleaned


def extract_extension_from_filename(filename: str) -> str | None:
    """Extract normalized extension from a filename or path, returning None for empty/dotfiles."""
    return normalize_extension(Path(filename).suffix)


def encode_meta_tlv(extension: str | None) -> bytes:
    """Encode optional metadata into a Mode.META TLV body."""
    ext = normalize_extension(extension)
    if ext is None:
        return b""
    ext_bytes = ext.encode("utf-8")
    return bytes([int(MetaTag.EXTENSION), len(ext_bytes)]) + ext_bytes


def decode_meta_tlv(body: bytes) -> str | None:
    """Decode a Mode.META TLV body into an optional normalized extension, skipping unknown tags."""
    pos = 0
    n = len(body)
    extension: str | None = None
    while pos < n:
        if pos + 2 > n:
            raise DecodeError("Truncated META TLV entry")
        tag = body[pos]
        val_len = body[pos + 1]
        pos += 2
        if pos + val_len > n:
            raise DecodeError("Truncated META TLV entry")
        val_bytes = body[pos : pos + val_len]
        pos += val_len
        if tag == int(MetaTag.EXTENSION):
            try:
                raw_ext = val_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise DecodeError("Invalid UTF-8 in META extension tag") from exc
            try:
                extension = normalize_extension(raw_ext)
            except ValueError as exc:
                raise DecodeError(str(exc)) from exc
    return extension

ALPHANUMERIC_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
_ALNUM_INDEX: dict[str, int] = {ch: idx for idx, ch in enumerate(ALPHANUMERIC_CHARS)}


@dataclass(frozen=True)
class Segment:
    """A single encoded mode segment."""

    mode: Mode
    data: str | bytes


def _kanji_code13(ch: str) -> int | None:
    """Return 13-bit QR Kanji code if ch round-trips losslessly via Shift-JIS, else None."""
    if ord(ch) < 0x80:
        return None
    try:
        sj = ch.encode("shift_jis")
    except UnicodeEncodeError:
        return None
    if len(sj) != 2:
        return None
    val = (sj[0] << 8) | sj[1]
    if 0x8140 <= val <= 0x9FFC:
        adj = val - 0x8140
    elif 0xE040 <= val <= 0xEBBF:
        adj = val - 0xC140
    else:
        return None
    # Verify exact lossless roundtrip back to the original Unicode character
    try:
        if sj.decode("shift_jis") != ch:
            return None
    except UnicodeDecodeError:
        return None
    return ((adj >> 8) * 0xC0) + (adj & 0xFF)


def _decode_kanji_code13(code13: int) -> str:
    """Decode a 13-bit QR Kanji symbol back into a single Unicode character."""
    msb, lsb = divmod(code13, 0xC0)
    adj = (msb << 8) | lsb
    val = adj + 0x8140 if adj < 0x1F00 else adj + 0xC140
    raw = bytes([(val >> 8) & 0xFF, val & 0xFF])
    try:
        return raw.decode("shift_jis")
    except UnicodeDecodeError as exc:
        raise DecodeError(f"Invalid Shift-JIS Kanji code 0x{val:04X}") from exc


class _BitWriter:
    __slots__ = ("_bits",)

    def __init__(self) -> None:
        self._bits: list[int] = []

    def write_bits(self, value: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            self._bits.append((value >> shift) & 1)

    def __len__(self) -> int:
        return len(self._bits)

    def to_padded_codewords(self, total_data_codewords: int) -> bytes:
        total_bits = total_data_codewords * 8
        if len(self._bits) > total_bits:
            raise CapacityError(
                f"Bitstream length {len(self._bits)} bits exceeds capacity {total_bits} bits"
            )
        # Terminator: up to 4 zero bits
        term_len = min(4, total_bits - len(self._bits))
        if term_len:
            self._bits.extend([0] * term_len)
        # Pad to byte boundary
        rem = len(self._bits) % 8
        if rem:
            self._bits.extend([0] * (8 - rem))
        out = bytearray()
        bits = self._bits
        for i in range(0, len(bits), 8):
            b = (
                (bits[i] << 7)
                | (bits[i + 1] << 6)
                | (bits[i + 2] << 5)
                | (bits[i + 3] << 4)
                | (bits[i + 4] << 3)
                | (bits[i + 5] << 2)
                | (bits[i + 6] << 1)
                | bits[i + 7]
            )
            out.append(b)
        pad_idx = 0
        while len(out) < total_data_codewords:
            out.append(0xEC if pad_idx % 2 == 0 else 0x11)
            pad_idx += 1
        return bytes(out)


class _BitReader:
    __slots__ = ("_data", "_bit_pos", "_total_bits")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._bit_pos = 0
        self._total_bits = len(data) * 8

    @property
    def remaining(self) -> int:
        return self._total_bits - self._bit_pos

    def read_bits(self, width: int) -> int:
        if width == 0:
            return 0
        if self._bit_pos + width > self._total_bits:
            raise DecodeError("Unexpected end of data bitstream")
        val = 0
        for _ in range(width):
            byte_idx = self._bit_pos >> 3
            bit_idx = 7 - (self._bit_pos & 7)
            val = (val << 1) | ((self._data[byte_idx] >> bit_idx) & 1)
            self._bit_pos += 1
        return val

    def read_bytes(self, count: int) -> bytes:
        if (self._bit_pos & 7) == 0:
            byte_start = self._bit_pos >> 3
            byte_end = byte_start + count
            if byte_end > len(self._data):
                raise DecodeError("Unexpected end of data bitstream")
            self._bit_pos += count * 8
            return self._data[byte_start:byte_end]
        return bytes(self.read_bits(8) for _ in range(count))


# DP states for O(N) optimal multi-mode segmentation of str
_S_NUM0 = 0
_S_NUM1 = 1
_S_NUM2 = 2
_S_ALNUM0 = 3
_S_ALNUM1 = 4
_S_BYTE = 5
_S_KANJI = 6

_STATE_TO_MODE = (
    Mode.NUMERIC,
    Mode.NUMERIC,
    Mode.NUMERIC,
    Mode.ALPHANUMERIC,
    Mode.ALPHANUMERIC,
    Mode.BYTE,
    Mode.KANJI,
)

_INF = 10**12


def optimal_segment_str(text: str, version: int) -> tuple[list[Segment], int]:
    """Compute minimum-bit mode segmentation for a Unicode string at a given version."""
    if not text:
        return [Segment(Mode.BYTE, b"")], 4 + cci_bits(Mode.BYTE, version)

    cci_num = cci_bits(Mode.NUMERIC, version)
    cci_alnum = cci_bits(Mode.ALPHANUMERIC, version)
    cci_byte = cci_bits(Mode.BYTE, version)
    cci_kanji = cci_bits(Mode.KANJI, version)

    hdr_num = 4 + cci_num
    hdr_alnum = 4 + cci_alnum
    hdr_byte = 4 + cci_byte
    hdr_kanji = 4 + cci_kanji

    n = len(text)
    costs = [_INF] * 7
    # Backpointers per position: store prev_state (0..6, or -1 if new segment)
    prev_states: list[list[int]] = [[-1] * 7 for _ in range(n)]

    # Pre-classify characters once
    for i, ch in enumerate(text):
        is_num = "0" <= ch <= "9"
        is_alnum = ch in _ALNUM_INDEX
        kanji_code = _kanji_code13(ch)
        byte_len = 1 if ord(ch) < 0x80 else len(ch.encode("utf-8"))

        new_costs = [_INF] * 7
        ps = prev_states[i]

        if i == 0:
            if is_num:
                new_costs[_S_NUM1] = hdr_num + 4
                ps[_S_NUM1] = -1
            if is_alnum:
                new_costs[_S_ALNUM1] = hdr_alnum + 6
                ps[_S_ALNUM1] = -1
            new_costs[_S_BYTE] = hdr_byte + 8 * byte_len
            ps[_S_BYTE] = -1
            if kanji_code is not None:
                new_costs[_S_KANJI] = hdr_kanji + 13
                ps[_S_KANJI] = -1
            costs = new_costs
            continue

        # Best overall cost to start a brand-new segment from any valid previous state
        best_prev_state = 0
        best_prev_cost = costs[0]
        for s in range(1, 7):
            if costs[s] < best_prev_cost:
                best_prev_cost = costs[s]
                best_prev_state = s

        # Numeric transitions
        if is_num:
            # Continuing NUM0 -> NUM1 vs starting a new NUM1 segment
            c_cont = costs[_S_NUM0] + 4
            c_new = best_prev_cost + hdr_num + 4
            if c_cont <= c_new:
                new_costs[_S_NUM1] = c_cont
                ps[_S_NUM1] = _S_NUM0
            else:
                new_costs[_S_NUM1] = c_new
                ps[_S_NUM1] = best_prev_state

            if costs[_S_NUM1] < _INF:
                new_costs[_S_NUM2] = costs[_S_NUM1] + 3
                ps[_S_NUM2] = _S_NUM1
            if costs[_S_NUM2] < _INF:
                new_costs[_S_NUM0] = costs[_S_NUM2] + 3
                ps[_S_NUM0] = _S_NUM2

        # Alphanumeric transitions
        if is_alnum:
            c_cont = costs[_S_ALNUM0] + 6
            c_new = best_prev_cost + hdr_alnum + 6
            if c_cont <= c_new:
                new_costs[_S_ALNUM1] = c_cont
                ps[_S_ALNUM1] = _S_ALNUM0
            else:
                new_costs[_S_ALNUM1] = c_new
                ps[_S_ALNUM1] = best_prev_state

            if costs[_S_ALNUM1] < _INF:
                new_costs[_S_ALNUM0] = costs[_S_ALNUM1] + 5
                ps[_S_ALNUM0] = _S_ALNUM1

        # Byte transition
        c_cont_b = costs[_S_BYTE] + 8 * byte_len
        c_new_b = best_prev_cost + hdr_byte + 8 * byte_len
        if c_cont_b <= c_new_b:
            new_costs[_S_BYTE] = c_cont_b
            ps[_S_BYTE] = _S_BYTE
        else:
            new_costs[_S_BYTE] = c_new_b
            ps[_S_BYTE] = best_prev_state

        # Kanji transition
        if kanji_code is not None:
            c_cont_k = costs[_S_KANJI] + 13
            c_new_k = best_prev_cost + hdr_kanji + 13
            if c_cont_k <= c_new_k:
                new_costs[_S_KANJI] = c_cont_k
                ps[_S_KANJI] = _S_KANJI
            else:
                new_costs[_S_KANJI] = c_new_k
                ps[_S_KANJI] = best_prev_state

        costs = new_costs

    # Backtrack optimal mode sequence
    best_end_state = min(range(7), key=lambda s: costs[s])
    total_bits = costs[best_end_state]

    modes_per_char: list[Mode] = [Mode.BYTE] * n
    cur_state = best_end_state
    for i in range(n - 1, -1, -1):
        modes_per_char[i] = _STATE_TO_MODE[cur_state]
        cur_state = prev_states[i][cur_state]

    # Coalesce adjacent identical modes into segments
    segments: list[Segment] = []
    seg_start = 0
    cur_mode = modes_per_char[0]
    for i in range(1, n):
        if modes_per_char[i] != cur_mode:
            chunk = text[seg_start:i]
            segments.append(
                Segment(cur_mode, chunk.encode("utf-8") if cur_mode == Mode.BYTE else chunk)
            )
            seg_start = i
            cur_mode = modes_per_char[i]
    chunk = text[seg_start:]
    segments.append(
        Segment(cur_mode, chunk.encode("utf-8") if cur_mode == Mode.BYTE else chunk)
    )
    return segments, total_bits


def _segment_bit_cost(seg: Segment, version: int) -> int:
    hdr = 4 + cci_bits(seg.mode, version)
    if seg.mode == Mode.NUMERIC:
        n = len(seg.data)
        q, r = divmod(n, 3)
        return hdr + 10 * q + (7 if r == 2 else (4 if r == 1 else 0))
    if seg.mode == Mode.ALPHANUMERIC:
        n = len(seg.data)
        q, r = divmod(n, 2)
        return hdr + 11 * q + (6 if r == 1 else 0)
    if seg.mode in (Mode.BYTE, Mode.ZLIB, Mode.META):
        assert isinstance(seg.data, (bytes, bytearray))
        return hdr + 8 * len(seg.data)
    if seg.mode == Mode.KANJI:
        return hdr + 13 * len(seg.data)
    raise ValueError(f"Unsupported segment mode: {seg.mode}")


def _write_segment(writer: _BitWriter, seg: Segment, version: int) -> None:
    writer.write_bits(int(seg.mode), 4)
    cci_w = cci_bits(seg.mode, version)
    if seg.mode == Mode.NUMERIC:
        assert isinstance(seg.data, str)
        writer.write_bits(len(seg.data), cci_w)
        i = 0
        n = len(seg.data)
        while i + 3 <= n:
            writer.write_bits(int(seg.data[i : i + 3]), 10)
            i += 3
        rem = n - i
        if rem == 2:
            writer.write_bits(int(seg.data[i : i + 2]), 7)
        elif rem == 1:
            writer.write_bits(int(seg.data[i]), 4)
    elif seg.mode == Mode.ALPHANUMERIC:
        assert isinstance(seg.data, str)
        writer.write_bits(len(seg.data), cci_w)
        i = 0
        n = len(seg.data)
        while i + 2 <= n:
            v = _ALNUM_INDEX[seg.data[i]] * 45 + _ALNUM_INDEX[seg.data[i + 1]]
            writer.write_bits(v, 11)
            i += 2
        if i < n:
            writer.write_bits(_ALNUM_INDEX[seg.data[i]], 6)
    elif seg.mode in (Mode.BYTE, Mode.ZLIB, Mode.META):
        assert isinstance(seg.data, (bytes, bytearray))
        if len(seg.data) >= (1 << cci_w):
            raise ValueError(
                f"Segment length {len(seg.data)} exceeds {cci_w}-bit CCI for {seg.mode.name}"
            )
        writer.write_bits(len(seg.data), cci_w)
        for b in seg.data:
            writer.write_bits(b, 8)
    elif seg.mode == Mode.KANJI:
        assert isinstance(seg.data, str)
        writer.write_bits(len(seg.data), cci_w)
        for ch in seg.data:
            code13 = _kanji_code13(ch)
            if code13 is None:
                raise ValueError(f"Character {ch!r} is not valid QR Kanji")
            writer.write_bits(code13, 13)
    else:
        raise ValueError(f"Unsupported segment mode: {seg.mode}")


def build_segments_for_group(
    data: str | bytes,
    rep_version: int,
    compress: str = "auto",
    *,
    extension: str | None = None,
) -> tuple[list[Segment], int]:
    """Select optimal segments (uncompressed vs zlib) for a version group."""
    if compress not in ("auto", "on", "off"):
        raise ValueError(f"Invalid compress option: {compress!r} (expected auto, on, off)")

    meta_bytes = encode_meta_tlv(extension)
    prefix_segs: list[Segment] = []
    prefix_bits = 0
    if meta_bytes:
        meta_seg = Segment(Mode.META, meta_bytes)
        prefix_segs.append(meta_seg)
        prefix_bits = _segment_bit_cost(meta_seg, rep_version)

    raw_bytes = data.encode("utf-8") if isinstance(data, str) else bytes(data)

    if compress == "on":
        compressed = zlib.compress(raw_bytes, level=9)
        seg = Segment(Mode.ZLIB, compressed)
        return prefix_segs + [seg], prefix_bits + _segment_bit_cost(seg, rep_version)

    if isinstance(data, str):
        uncomp_segs, uncomp_bits = optimal_segment_str(data, rep_version)
    else:
        seg = Segment(Mode.BYTE, raw_bytes)
        uncomp_segs = [seg]
        uncomp_bits = _segment_bit_cost(seg, rep_version)

    if compress == "off":
        return prefix_segs + uncomp_segs, prefix_bits + uncomp_bits

    # compress == "auto": compare exact bit lengths
    compressed = zlib.compress(raw_bytes, level=9)
    zlib_seg = Segment(Mode.ZLIB, compressed)
    zlib_bits = _segment_bit_cost(zlib_seg, rep_version)
    if zlib_bits < uncomp_bits:
        return prefix_segs + [zlib_seg], prefix_bits + zlib_bits
    return prefix_segs + uncomp_segs, prefix_bits + uncomp_bits


def select_version_and_encode_data(
    data: str | bytes,
    ec_level: ECLevel,
    version: int | None = None,
    compress: str = "auto",
    *,
    extension: str | None = None,
) -> tuple[int, bytes, tuple[Mode, ...], bool]:
    """Select version (if None) and encode payload into padded RS data codewords.

    Returns:
        (selected_version, data_codewords, modes_used, compressed_flag)
    """
    if version is not None:
        if not (MIN_VERSION <= version <= MAX_VERSION):
            raise ValueError(f"Version must be in 1..40, got {version}")
        segs, bit_len = build_segments_for_group(
            data, version, compress=compress, extension=extension
        )
        spec = get_rs_spec(version, ec_level)
        if bit_len > spec.total_data_codewords * 8:
            raise CapacityError(
                f"Data requires {bit_len} bits, exceeds V{version}-{ec_level.value} "
                f"capacity ({spec.total_data_codewords * 8} bits)"
            )
        writer = _BitWriter()
        for seg in segs:
            _write_segment(writer, seg, version)
        codewords = writer.to_padded_codewords(spec.total_data_codewords)
        modes = tuple(seg.mode for seg in segs)
        return version, codewords, modes, (Mode.ZLIB in modes)

    # Auto-select smallest version: evaluate segmentation once per version group
    group_cache: dict[int, tuple[list[Segment], int]] = {}
    for v in range(MIN_VERSION, MAX_VERSION + 1):
        grp = version_group(v)
        if grp not in group_cache:
            group_cache[grp] = build_segments_for_group(
                data, v, compress=compress, extension=extension
            )
        segs, bit_len = group_cache[grp]
        spec = get_rs_spec(v, ec_level)
        if bit_len <= spec.total_data_codewords * 8:
            writer = _BitWriter()
            for seg in segs:
                _write_segment(writer, seg, v)
            codewords = writer.to_padded_codewords(spec.total_data_codewords)
            modes = tuple(seg.mode for seg in segs)
            return v, codewords, modes, (Mode.ZLIB in modes)

    raise CapacityError(
        f"Payload exceeds maximum V40-{ec_level.value} ColorQR capacity "
        f"({get_rs_spec(40, ec_level).total_data_codewords} bytes)"
    )


def decode_data_codewords_with_meta(
    data_codewords: bytes, version: int
) -> tuple[bytes, tuple[Mode, ...], bool, str | None]:
    """Decode padded data codewords back into (raw_bytes, modes_used, compressed_flag, extension)."""
    reader = _BitReader(data_codewords)
    out = bytearray()
    modes: list[Mode] = []
    compressed = False
    extension: str | None = None

    while reader.remaining >= 4:
        mode_val = reader.read_bits(4)
        if mode_val == Mode.TERMINATOR:
            break
        try:
            mode = Mode(mode_val)
        except ValueError as exc:
            raise DecodeError(f"Unknown mode indicator 0b{mode_val:04b}") from exc
        if mode == Mode.TERMINATOR:
            break

        modes.append(mode)
        count = reader.read_bits(cci_bits(mode, version))

        if mode == Mode.NUMERIC:
            q, r = divmod(count, 3)
            for _ in range(q):
                val = reader.read_bits(10)
                if val >= 1000:
                    raise DecodeError(f"Invalid 3-digit numeric value {val}")
                out.extend(f"{val:03d}".encode("ascii"))
            if r == 2:
                val = reader.read_bits(7)
                if val >= 100:
                    raise DecodeError(f"Invalid 2-digit numeric value {val}")
                out.extend(f"{val:02d}".encode("ascii"))
            elif r == 1:
                val = reader.read_bits(4)
                if val >= 10:
                    raise DecodeError(f"Invalid 1-digit numeric value {val}")
                out.extend(f"{val:01d}".encode("ascii"))

        elif mode == Mode.ALPHANUMERIC:
            q, r = divmod(count, 2)
            for _ in range(q):
                val = reader.read_bits(11)
                if val >= 45 * 45:
                    raise DecodeError(f"Invalid alphanumeric pair value {val}")
                c1, c2 = divmod(val, 45)
                out.append(ord(ALPHANUMERIC_CHARS[c1]))
                out.append(ord(ALPHANUMERIC_CHARS[c2]))
            if r == 1:
                val = reader.read_bits(6)
                if val >= 45:
                    raise DecodeError(f"Invalid single alphanumeric value {val}")
                out.append(ord(ALPHANUMERIC_CHARS[val]))

        elif mode == Mode.BYTE:
            out.extend(reader.read_bytes(count))

        elif mode == Mode.KANJI:
            kanji_chars = [_decode_kanji_code13(reader.read_bits(13)) for _ in range(count)]
            out.extend("".join(kanji_chars).encode("utf-8"))

        elif mode == Mode.ZLIB:
            compressed = True
            comp_bytes = reader.read_bytes(count)
            try:
                out.extend(zlib.decompress(comp_bytes))
            except zlib.error as exc:
                raise DecodeError("Corrupt zlib compressed payload") from exc

        elif mode == Mode.META:
            ext = decode_meta_tlv(reader.read_bytes(count))
            if ext is not None:
                extension = ext

        else:
            raise DecodeError(f"Unsupported mode {mode}")

    return bytes(out), tuple(modes), compressed, extension


def decode_data_codewords(
    data_codewords: bytes, version: int
) -> tuple[bytes, tuple[Mode, ...], bool]:
    """Decode padded data codewords back into (raw_bytes, modes_used, compressed_flag)."""
    raw_bytes, modes, compressed, _ = decode_data_codewords_with_meta(data_codewords, version)
    return raw_bytes, modes, compressed
