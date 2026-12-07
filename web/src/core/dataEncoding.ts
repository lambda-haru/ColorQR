import {
  MAX_VERSION,
  MIN_VERSION,
  cciBits,
  getRSSpec,
  versionGroup,
} from "./spec.ts";
import {
  CapacityError,
  type CompressMode,
  DecodeError,
  type ECLevel,
  MetaTag,
  Mode,
} from "./types.ts";

const MAX_EXTENSION_BYTES = 64;

export const ALPHANUMERIC_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

const ALNUM_INDEX = new Map<string, number>();
for (let i = 0; i < ALPHANUMERIC_CHARS.length; i++) {
  ALNUM_INDEX.set(ALPHANUMERIC_CHARS[i], i);
}

const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder("utf-8", { fatal: true });

export function normalizeExtension(extension: string | null | undefined): string | null {
  if (extension === null || extension === undefined) return null;
  const cleaned = extension.trim().replace(/^\.+/, "").toLowerCase();
  if (cleaned.length === 0) return null;
  if (cleaned.includes("/") || cleaned.includes("\\") || cleaned.includes("..")) {
    throw new Error(`Invalid file extension: ${extension}`);
  }
  for (let i = 0; i < cleaned.length; i++) {
    const code = cleaned.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) {
      throw new Error(`Control characters are not allowed in file extension: ${extension}`);
    }
  }
  const encoded = utf8Encoder.encode(cleaned);
  if (encoded.length > MAX_EXTENSION_BYTES) {
    throw new Error(`File extension exceeds ${MAX_EXTENSION_BYTES} UTF-8 bytes: ${extension}`);
  }
  return cleaned;
}

export function extractExtensionFromFilename(filename: string): string | null {
  const lastSlash = Math.max(filename.lastIndexOf("/"), filename.lastIndexOf("\\"));
  const base = lastSlash >= 0 ? filename.slice(lastSlash + 1) : filename;
  const dotIdx = base.lastIndexOf(".");
  if (dotIdx <= 0 || dotIdx >= base.length - 1) {
    return null;
  }
  return normalizeExtension(base.slice(dotIdx + 1));
}

export function encodeMetaTlv(extension: string | null | undefined): Uint8Array {
  const ext = normalizeExtension(extension);
  if (ext === null) {
    return new Uint8Array(0);
  }
  const extBytes = utf8Encoder.encode(ext);
  const out = new Uint8Array(2 + extBytes.length);
  out[0] = MetaTag.EXTENSION;
  out[1] = extBytes.length;
  out.set(extBytes, 2);
  return out;
}

export function decodeMetaTlv(body: Uint8Array): string | null {
  let pos = 0;
  let extension: string | null = null;
  while (pos < body.length) {
    if (pos + 2 > body.length) {
      throw new DecodeError("Truncated META TLV entry");
    }
    const tag = body[pos];
    const valLen = body[pos + 1];
    pos += 2;
    if (pos + valLen > body.length) {
      throw new DecodeError("Truncated META TLV entry");
    }
    const valBytes = body.subarray(pos, pos + valLen);
    pos += valLen;
    if (tag === MetaTag.EXTENSION) {
      let rawExt: string;
      try {
        rawExt = utf8Decoder.decode(valBytes);
      } catch {
        throw new DecodeError("Invalid UTF-8 in META extension tag");
      }
      try {
        extension = normalizeExtension(rawExt);
      } catch (err) {
        throw new DecodeError((err as Error).message);
      }
    }
  }
  return extension;
}
let sjisDecoder: TextDecoder | null = null;
let charToKanji13Map: Map<string, number> | null = null;

function getSjisDecoder(): TextDecoder {
  if (sjisDecoder === null) {
    sjisDecoder = new TextDecoder("shift_jis", { fatal: true });
  }
  return sjisDecoder;
}

function getCharToKanji13Map(): Map<string, number> {
  if (charToKanji13Map !== null) return charToKanji13Map;
  const map = new Map<string, number>();
  const dec = getSjisDecoder();
  const buf = new Uint8Array(2);

  const scanRange = (hStart: number, hEnd: number) => {
    for (let high = hStart; high <= hEnd; high++) {
      buf[0] = high;
      for (let low = 0x40; low <= 0xfc; low++) {
        if (low === 0x7f) continue;
        const val = (high << 8) | low;
        if (high === 0x9f && low > 0xfc) continue;
        if (high === 0xeb && low > 0xbf) continue;
        buf[1] = low;
        let ch: string;
        try {
          ch = dec.decode(buf);
        } catch {
          continue;
        }
        if (ch.length !== 1) continue;
        if (map.has(ch)) continue;
        const adj = val <= 0x9ffc ? val - 0x8140 : val - 0xc140;
        const code13 = ((adj >> 8) * 0xc0) + (adj & 0xff);
        map.set(ch, code13);
      }
    }
  };

  scanRange(0x81, 0x9f);
  scanRange(0xe0, 0xeb);
  charToKanji13Map = map;
  return map;
}

export function kanjiCode13(ch: string): number | null {
  if (ch.length !== 1) return null;
  if (ch.charCodeAt(0) < 0x80) return null;
  const code = getCharToKanji13Map().get(ch);
  return code !== undefined ? code : null;
}

export function decodeKanjiCode13(code13: number): string {
  const msb = (code13 / 0xc0) | 0;
  const lsb = code13 % 0xc0;
  const adj = (msb << 8) | lsb;
  const val = adj < 0x1f00 ? adj + 0x8140 : adj + 0xc140;
  const raw = new Uint8Array([(val >> 8) & 0xff, val & 0xff]);
  try {
    return getSjisDecoder().decode(raw);
  } catch {
    throw new DecodeError(`Invalid Shift-JIS Kanji code 0x${val.toString(16).toUpperCase()}`);
  }
}

export async function zlibCompress(input: Uint8Array): Promise<Uint8Array> {
  const cs = new CompressionStream("deflate");
  const writer = cs.writable.getWriter();
  const copy = new Uint8Array(input.byteLength);
  copy.set(input);
  writer.write(copy).catch(() => {});
  writer.close().catch(() => {});
  const buf = await new Response(cs.readable).arrayBuffer();
  return new Uint8Array(buf);
}

export async function zlibDecompress(compressed: Uint8Array): Promise<Uint8Array> {
  try {
    const ds = new DecompressionStream("deflate");
    const writer = ds.writable.getWriter();
    const copy = new Uint8Array(compressed.byteLength);
    copy.set(compressed);
    writer.write(copy).catch(() => {});
    writer.close().catch(() => {});
    const buf = await new Response(ds.readable).arrayBuffer();
    return new Uint8Array(buf);
  } catch {
    throw new DecodeError("Corrupt zlib compressed payload");
  }
}

export interface Segment {
  readonly mode: Mode;
  readonly data: string | Uint8Array;
}

class BitWriter {
  private readonly bits: number[] = [];

  writeBits(value: number, width: number): void {
    for (let shift = width - 1; shift >= 0; shift--) {
      this.bits.push((value >>> shift) & 1);
    }
  }

  get length(): number {
    return this.bits.length;
  }

  toPaddedCodewords(totalDataCodewords: number): Uint8Array {
    const totalBits = totalDataCodewords * 8;
    if (this.bits.length > totalBits) {
      throw new CapacityError(
        `Bitstream length ${this.bits.length} bits exceeds capacity ${totalBits} bits`,
      );
    }
    const termLen = Math.min(4, totalBits - this.bits.length);
    for (let i = 0; i < termLen; i++) this.bits.push(0);
    const rem = this.bits.length % 8;
    if (rem !== 0) {
      for (let i = 0; i < 8 - rem; i++) this.bits.push(0);
    }

    const out = new Uint8Array(totalDataCodewords);
    const numDataBytes = this.bits.length / 8;
    for (let i = 0; i < numDataBytes; i++) {
      const base = i * 8;
      out[i] =
        (this.bits[base] << 7) |
        (this.bits[base + 1] << 6) |
        (this.bits[base + 2] << 5) |
        (this.bits[base + 3] << 4) |
        (this.bits[base + 4] << 3) |
        (this.bits[base + 5] << 2) |
        (this.bits[base + 6] << 1) |
        this.bits[base + 7];
    }
    for (let i = numDataBytes, padIdx = 0; i < totalDataCodewords; i++, padIdx++) {
      out[i] = padIdx % 2 === 0 ? 0xec : 0x11;
    }
    return out;
  }
}

class BitReader {
  private readonly data: Uint8Array;
  private bitPos = 0;
  private readonly totalBits: number;

  constructor(data: Uint8Array) {
    this.data = data;
    this.totalBits = data.length * 8;
  }

  get remaining(): number {
    return this.totalBits - this.bitPos;
  }

  readBits(width: number): number {
    if (width === 0) return 0;
    if (this.bitPos + width > this.totalBits) {
      throw new DecodeError("Unexpected end of data bitstream");
    }
    let val = 0;
    for (let i = 0; i < width; i++) {
      const byteIdx = this.bitPos >> 3;
      const bitIdx = 7 - (this.bitPos & 7);
      val = (val << 1) | ((this.data[byteIdx] >> bitIdx) & 1);
      this.bitPos++;
    }
    return val;
  }

  readBytes(count: number): Uint8Array {
    if ((this.bitPos & 7) === 0) {
      const start = this.bitPos >> 3;
      const end = start + count;
      if (end > this.data.length) {
        throw new DecodeError("Unexpected end of data bitstream");
      }
      this.bitPos += count * 8;
      return this.data.slice(start, end);
    }
    const out = new Uint8Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = this.readBits(8);
    }
    return out;
  }
}

const S_NUM0 = 0;
const S_NUM1 = 1;
const S_NUM2 = 2;
const S_ALNUM0 = 3;
const S_ALNUM1 = 4;
const S_BYTE = 5;
const S_KANJI = 6;

const STATE_TO_MODE: readonly Mode[] = [
  Mode.NUMERIC,
  Mode.NUMERIC,
  Mode.NUMERIC,
  Mode.ALPHANUMERIC,
  Mode.ALPHANUMERIC,
  Mode.BYTE,
  Mode.KANJI,
];

const INF = 1e12;

export function optimalSegmentStr(
  text: string,
  version: number,
): { readonly segments: Segment[]; readonly bitLength: number } {
  const chars = Array.from(text);
  const n = chars.length;
  if (n === 0) {
    return {
      segments: [{ mode: Mode.BYTE, data: new Uint8Array(0) }],
      bitLength: 4 + cciBits(Mode.BYTE, version),
    };
  }

  const hdrNum = 4 + cciBits(Mode.NUMERIC, version);
  const hdrAlnum = 4 + cciBits(Mode.ALPHANUMERIC, version);
  const hdrByte = 4 + cciBits(Mode.BYTE, version);
  const hdrKanji = 4 + cciBits(Mode.KANJI, version);

  let costs = new Float64Array(7).fill(INF);
  const prevStates = new Int8Array(n * 7).fill(-1);

  for (let i = 0; i < n; i++) {
    const ch = chars[i];
    const cp = ch.codePointAt(0) ?? 0;
    const isNum = cp >= 0x30 && cp <= 0x39;
    const isAlnum = ALNUM_INDEX.has(ch);
    const k13 = kanjiCode13(ch);
    const byteLen = cp < 0x80 ? 1 : utf8Encoder.encode(ch).length;

    const newCosts = new Float64Array(7).fill(INF);
    const psOff = i * 7;

    if (i === 0) {
      if (isNum) {
        newCosts[S_NUM1] = hdrNum + 4;
        prevStates[psOff + S_NUM1] = -1;
      }
      if (isAlnum) {
        newCosts[S_ALNUM1] = hdrAlnum + 6;
        prevStates[psOff + S_ALNUM1] = -1;
      }
      newCosts[S_BYTE] = hdrByte + 8 * byteLen;
      prevStates[psOff + S_BYTE] = -1;
      if (k13 !== null) {
        newCosts[S_KANJI] = hdrKanji + 13;
        prevStates[psOff + S_KANJI] = -1;
      }
      costs = newCosts;
      continue;
    }

    let bestPrevState = 0;
    let bestPrevCost = costs[0];
    for (let s = 1; s < 7; s++) {
      if (costs[s] < bestPrevCost) {
        bestPrevCost = costs[s];
        bestPrevState = s;
      }
    }

    if (isNum) {
      const cCont = costs[S_NUM0] + 4;
      const cNew = bestPrevCost + hdrNum + 4;
      if (cCont <= cNew) {
        newCosts[S_NUM1] = cCont;
        prevStates[psOff + S_NUM1] = S_NUM0;
      } else {
        newCosts[S_NUM1] = cNew;
        prevStates[psOff + S_NUM1] = bestPrevState;
      }
      if (costs[S_NUM1] < INF) {
        newCosts[S_NUM2] = costs[S_NUM1] + 3;
        prevStates[psOff + S_NUM2] = S_NUM1;
      }
      if (costs[S_NUM2] < INF) {
        newCosts[S_NUM0] = costs[S_NUM2] + 3;
        prevStates[psOff + S_NUM0] = S_NUM2;
      }
    }

    if (isAlnum) {
      const cCont = costs[S_ALNUM0] + 6;
      const cNew = bestPrevCost + hdrAlnum + 6;
      if (cCont <= cNew) {
        newCosts[S_ALNUM1] = cCont;
        prevStates[psOff + S_ALNUM1] = S_ALNUM0;
      } else {
        newCosts[S_ALNUM1] = cNew;
        prevStates[psOff + S_ALNUM1] = bestPrevState;
      }
      if (costs[S_ALNUM1] < INF) {
        newCosts[S_ALNUM0] = costs[S_ALNUM1] + 5;
        prevStates[psOff + S_ALNUM0] = S_ALNUM1;
      }
    }

    const cContB = costs[S_BYTE] + 8 * byteLen;
    const cNewB = bestPrevCost + hdrByte + 8 * byteLen;
    if (cContB <= cNewB) {
      newCosts[S_BYTE] = cContB;
      prevStates[psOff + S_BYTE] = S_BYTE;
    } else {
      newCosts[S_BYTE] = cNewB;
      prevStates[psOff + S_BYTE] = bestPrevState;
    }

    if (k13 !== null) {
      const cContK = costs[S_KANJI] + 13;
      const cNewK = bestPrevCost + hdrKanji + 13;
      if (cContK <= cNewK) {
        newCosts[S_KANJI] = cContK;
        prevStates[psOff + S_KANJI] = S_KANJI;
      } else {
        newCosts[S_KANJI] = cNewK;
        prevStates[psOff + S_KANJI] = bestPrevState;
      }
    }

    costs = newCosts;
  }

  let bestEndState = 0;
  for (let s = 1; s < 7; s++) {
    if (costs[s] < costs[bestEndState]) bestEndState = s;
  }
  const bitLength = costs[bestEndState];

  const modesPerChar = new Array<Mode>(n);
  let curState = bestEndState;
  for (let i = n - 1; i >= 0; i--) {
    modesPerChar[i] = STATE_TO_MODE[curState];
    curState = prevStates[i * 7 + curState];
  }

  const segments: Segment[] = [];
  let segStart = 0;
  let curMode = modesPerChar[0];
  for (let i = 1; i < n; i++) {
    if (modesPerChar[i] !== curMode) {
      const chunk = chars.slice(segStart, i).join("");
      segments.push({
        mode: curMode,
        data: curMode === Mode.BYTE ? utf8Encoder.encode(chunk) : chunk,
      });
      segStart = i;
      curMode = modesPerChar[i];
    }
  }
  const tail = chars.slice(segStart).join("");
  segments.push({
    mode: curMode,
    data: curMode === Mode.BYTE ? utf8Encoder.encode(tail) : tail,
  });

  return { segments, bitLength };
}

function segmentBitCost(seg: Segment, version: number): number {
  const hdr = 4 + cciBits(seg.mode, version);
  if (seg.mode === Mode.NUMERIC) {
    const n = (seg.data as string).length;
    const q = (n / 3) | 0;
    const r = n % 3;
    return hdr + 10 * q + (r === 2 ? 7 : r === 1 ? 4 : 0);
  }
  if (seg.mode === Mode.ALPHANUMERIC) {
    const n = (seg.data as string).length;
    const q = (n / 2) | 0;
    const r = n % 2;
    return hdr + 11 * q + (r === 1 ? 6 : 0);
  }
  if (seg.mode === Mode.BYTE || seg.mode === Mode.ZLIB || seg.mode === Mode.META) {
    return hdr + 8 * (seg.data as Uint8Array).length;
  }
  if (seg.mode === Mode.KANJI) {
    return hdr + 13 * Array.from(seg.data as string).length;
  }
  throw new Error(`Unsupported segment mode: ${seg.mode}`);
}

function writeSegment(writer: BitWriter, seg: Segment, version: number): void {
  writer.writeBits(seg.mode, 4);
  const cciW = cciBits(seg.mode, version);

  if (seg.mode === Mode.NUMERIC) {
    const s = seg.data as string;
    writer.writeBits(s.length, cciW);
    let i = 0;
    while (i + 3 <= s.length) {
      writer.writeBits(Number.parseInt(s.slice(i, i + 3), 10), 10);
      i += 3;
    }
    const rem = s.length - i;
    if (rem === 2) {
      writer.writeBits(Number.parseInt(s.slice(i, i + 2), 10), 7);
    } else if (rem === 1) {
      writer.writeBits(Number.parseInt(s[i], 10), 4);
    }
  } else if (seg.mode === Mode.ALPHANUMERIC) {
    const s = seg.data as string;
    writer.writeBits(s.length, cciW);
    let i = 0;
    while (i + 2 <= s.length) {
      const v1 = ALNUM_INDEX.get(s[i])!;
      const v2 = ALNUM_INDEX.get(s[i + 1])!;
      writer.writeBits(v1 * 45 + v2, 11);
      i += 2;
    }
    if (i < s.length) {
      writer.writeBits(ALNUM_INDEX.get(s[i])!, 6);
    }
  } else if (seg.mode === Mode.BYTE || seg.mode === Mode.ZLIB || seg.mode === Mode.META) {
    const bytes = seg.data as Uint8Array;
    if (bytes.length >= 1 << cciW) {
      throw new Error(`Segment length ${bytes.length} exceeds ${cciW}-bit CCI`);
    }
    writer.writeBits(bytes.length, cciW);
    for (let i = 0; i < bytes.length; i++) {
      writer.writeBits(bytes[i], 8);
    }
  } else if (seg.mode === Mode.KANJI) {
    const chars = Array.from(seg.data as string);
    writer.writeBits(chars.length, cciW);
    for (const ch of chars) {
      const k13 = kanjiCode13(ch);
      if (k13 === null) {
        throw new Error(`Character ${ch} is not valid QR Kanji`);
      }
      writer.writeBits(k13, 13);
    }
  } else {
    throw new Error(`Unsupported segment mode: ${seg.mode}`);
  }
}

export async function buildSegmentsForGroup(
  data: string | Uint8Array,
  repVersion: number,
  compress: CompressMode = "auto",
  extension: string | null = null,
): Promise<{ readonly segments: Segment[]; readonly bitLength: number }> {
  const metaBytes = encodeMetaTlv(extension);
  const prefixSegs: Segment[] = [];
  let prefixBits = 0;
  if (metaBytes.length > 0) {
    const metaSeg: Segment = { mode: Mode.META, data: metaBytes };
    prefixSegs.push(metaSeg);
    prefixBits = segmentBitCost(metaSeg, repVersion);
  }

  const rawBytes = typeof data === "string" ? utf8Encoder.encode(data) : data;

  if (compress === "on") {
    const compressed = await zlibCompress(rawBytes);
    const seg: Segment = { mode: Mode.ZLIB, data: compressed };
    return {
      segments: [...prefixSegs, seg],
      bitLength: prefixBits + segmentBitCost(seg, repVersion),
    };
  }

  let uncompSegs: Segment[];
  let uncompBits: number;
  if (typeof data === "string") {
    const opt = optimalSegmentStr(data, repVersion);
    uncompSegs = opt.segments;
    uncompBits = opt.bitLength;
  } else {
    const seg: Segment = { mode: Mode.BYTE, data: rawBytes };
    uncompSegs = [seg];
    uncompBits = segmentBitCost(seg, repVersion);
  }

  if (compress === "off") {
    return {
      segments: [...prefixSegs, ...uncompSegs],
      bitLength: prefixBits + uncompBits,
    };
  }

  const compressed = await zlibCompress(rawBytes);
  const zSeg: Segment = { mode: Mode.ZLIB, data: compressed };
  const zBits = segmentBitCost(zSeg, repVersion);
  if (zBits < uncompBits) {
    return {
      segments: [...prefixSegs, zSeg],
      bitLength: prefixBits + zBits,
    };
  }
  return {
    segments: [...prefixSegs, ...uncompSegs],
    bitLength: prefixBits + uncompBits,
  };
}

export async function selectVersionAndEncodeData(
  data: string | Uint8Array,
  ecLevel: ECLevel,
  version: number | null = null,
  compress: CompressMode = "auto",
  extension: string | null = null,
): Promise<{
  readonly version: number;
  readonly codewords: Uint8Array;
  readonly modes: readonly Mode[];
  readonly compressed: boolean;
}> {
  if (version !== null) {
    if (version < MIN_VERSION || version > MAX_VERSION) {
      throw new Error(`Version must be in 1..40, got ${version}`);
    }
    const { segments, bitLength } = await buildSegmentsForGroup(
      data,
      version,
      compress,
      extension,
    );
    const spec = getRSSpec(version, ecLevel);
    if (bitLength > spec.totalDataCodewords * 8) {
      throw new CapacityError(
        `Data requires ${bitLength} bits, exceeds V${version}-${ecLevel} capacity (${spec.totalDataCodewords * 8} bits)`,
      );
    }
    const writer = new BitWriter();
    for (const seg of segments) writeSegment(writer, seg, version);
    const codewords = writer.toPaddedCodewords(spec.totalDataCodewords);
    const modes = segments.map((s) => s.mode);
    return {
      version,
      codewords,
      modes,
      compressed: modes.includes(Mode.ZLIB),
    };
  }

  const groupCache = new Map<number, { readonly segments: Segment[]; readonly bitLength: number }>();
  for (let v = MIN_VERSION; v <= MAX_VERSION; v++) {
    const grp = versionGroup(v);
    let cached = groupCache.get(grp);
    if (!cached) {
      cached = await buildSegmentsForGroup(data, v, compress, extension);
      groupCache.set(grp, cached);
    }
    const spec = getRSSpec(v, ecLevel);
    if (cached.bitLength <= spec.totalDataCodewords * 8) {
      const writer = new BitWriter();
      for (const seg of cached.segments) writeSegment(writer, seg, v);
      const codewords = writer.toPaddedCodewords(spec.totalDataCodewords);
      const modes = cached.segments.map((s) => s.mode);
      return {
        version: v,
        codewords,
        modes,
        compressed: modes.includes(Mode.ZLIB),
      };
    }
  }

  throw new CapacityError(
    `Payload exceeds maximum V40-${ecLevel} ColorQR capacity (${getRSSpec(40, ecLevel).totalDataCodewords} bytes)`,
  );
}

export async function decodeDataCodewords(
  dataCodewords: Uint8Array,
  version: number,
): Promise<{
  readonly data: Uint8Array;
  readonly modes: readonly Mode[];
  readonly compressed: boolean;
  readonly extension: string | null;
}> {
  const reader = new BitReader(dataCodewords);
  const chunks: Uint8Array[] = [];
  const modes: Mode[] = [];
  let compressed = false;
  let extension: string | null = null;

  while (reader.remaining >= 4) {
    const modeVal = reader.readBits(4);
    if (modeVal === Mode.TERMINATOR) break;

    if (
      modeVal !== Mode.NUMERIC &&
      modeVal !== Mode.ALPHANUMERIC &&
      modeVal !== Mode.BYTE &&
      modeVal !== Mode.KANJI &&
      modeVal !== Mode.ZLIB &&
      modeVal !== Mode.META
    ) {
      throw new DecodeError(`Unknown mode indicator 0b${modeVal.toString(2).padStart(4, "0")}`);
    }

    const mode = modeVal as Mode;
    modes.push(mode);
    const count = reader.readBits(cciBits(mode, version));

    if (mode === Mode.NUMERIC) {
      const out = new Uint8Array(count);
      let pos = 0;
      const q = (count / 3) | 0;
      const r = count % 3;
      for (let i = 0; i < q; i++) {
        const val = reader.readBits(10);
        if (val >= 1000) throw new DecodeError(`Invalid 3-digit numeric value ${val}`);
        const s = val.toString().padStart(3, "0");
        out[pos++] = s.charCodeAt(0);
        out[pos++] = s.charCodeAt(1);
        out[pos++] = s.charCodeAt(2);
      }
      if (r === 2) {
        const val = reader.readBits(7);
        if (val >= 100) throw new DecodeError(`Invalid 2-digit numeric value ${val}`);
        const s = val.toString().padStart(2, "0");
        out[pos++] = s.charCodeAt(0);
        out[pos++] = s.charCodeAt(1);
      } else if (r === 1) {
        const val = reader.readBits(4);
        if (val >= 10) throw new DecodeError(`Invalid 1-digit numeric value ${val}`);
        out[pos++] = 0x30 + val;
      }
      chunks.push(out);
    } else if (mode === Mode.ALPHANUMERIC) {
      const out = new Uint8Array(count);
      let pos = 0;
      const q = (count / 2) | 0;
      const r = count % 2;
      for (let i = 0; i < q; i++) {
        const val = reader.readBits(11);
        if (val >= 45 * 45) throw new DecodeError(`Invalid alphanumeric pair value ${val}`);
        const c1 = (val / 45) | 0;
        const c2 = val % 45;
        out[pos++] = ALPHANUMERIC_CHARS.charCodeAt(c1);
        out[pos++] = ALPHANUMERIC_CHARS.charCodeAt(c2);
      }
      if (r === 1) {
        const val = reader.readBits(6);
        if (val >= 45) throw new DecodeError(`Invalid single alphanumeric value ${val}`);
        out[pos++] = ALPHANUMERIC_CHARS.charCodeAt(val);
      }
      chunks.push(out);
    } else if (mode === Mode.BYTE) {
      chunks.push(reader.readBytes(count));
    } else if (mode === Mode.KANJI) {
      let str = "";
      for (let i = 0; i < count; i++) {
        str += decodeKanjiCode13(reader.readBits(13));
      }
      chunks.push(utf8Encoder.encode(str));
    } else if (mode === Mode.ZLIB) {
      compressed = true;
      const compBytes = reader.readBytes(count);
      chunks.push(await zlibDecompress(compBytes));
    } else if (mode === Mode.META) {
      const ext = decodeMetaTlv(reader.readBytes(count));
      if (ext !== null) {
        extension = ext;
      }
    }
  }

  let totalLen = 0;
  for (const ch of chunks) totalLen += ch.length;
  const result = new Uint8Array(totalLen);
  let off = 0;
  for (const ch of chunks) {
    result.set(ch, off);
    off += ch.length;
  }

  return { data: result, modes, compressed, extension };
}

export function tryDecodeUtf8(data: Uint8Array): string | null {
  try {
    return utf8Decoder.decode(data);
  } catch {
    return null;
  }
}
