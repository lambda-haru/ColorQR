export class ColorQRError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ColorQRError";
  }
}

export class CapacityError extends ColorQRError {
  constructor(message: string) {
    super(message);
    this.name = "CapacityError";
  }
}

export class FormatError extends ColorQRError {
  constructor(message: string) {
    super(message);
    this.name = "FormatError";
  }
}

export class ReedSolomonError extends ColorQRError {
  constructor(message: string) {
    super(message);
    this.name = "ReedSolomonError";
  }
}

export class DecodeError extends ColorQRError {
  constructor(message: string) {
    super(message);
    this.name = "DecodeError";
  }
}

export class LDPCDecodeError extends DecodeError {
  constructor(message: string) {
    super(message);
    this.name = "LDPCDecodeError";
  }
}

export const ECLevel = {
  L: "L",
  M: "M",
  Q: "Q",
  H: "H",
} as const;

export type ECLevel = (typeof ECLevel)[keyof typeof ECLevel];

export const AudioProfile = {
  LONG: "long",
  BALANCED: "balanced",
  CLEAR: "clear",
} as const;

export type AudioProfile = (typeof AudioProfile)[keyof typeof AudioProfile];

export function parseAudioProfile(value: string): AudioProfile {
  const lower = value.toLowerCase();
  if (lower === "long" || lower === "balanced" || lower === "clear") {
    return lower;
  }
  throw new Error(`Invalid audio profile: ${value} (expected long, balanced, or clear)`);
}

export function parseECLevel(value: string): ECLevel {
  const upper = value.toUpperCase();
  if (upper === "L" || upper === "M" || upper === "Q" || upper === "H") {
    return upper;
  }
  throw new Error(`Invalid EC level: ${value} (expected L, M, Q, or H)`);
}

export const Mode = {
  TERMINATOR: 0b0000,
  NUMERIC: 0b0001,
  ALPHANUMERIC: 0b0010,
  BYTE: 0b0100,
  KANJI: 0b1000,
  ZLIB: 0b1001,
  META: 0b1010,
} as const;

export type Mode = (typeof Mode)[keyof typeof Mode];

export const MetaTag = {
  EXTENSION: 0x01,
} as const;

export type MetaTag = (typeof MetaTag)[keyof typeof MetaTag];

export function modeName(mode: Mode): string {
  switch (mode) {
    case Mode.TERMINATOR:
      return "TERMINATOR";
    case Mode.NUMERIC:
      return "NUMERIC";
    case Mode.ALPHANUMERIC:
      return "ALPHANUMERIC";
    case Mode.BYTE:
      return "BYTE";
    case Mode.KANJI:
      return "KANJI";
    case Mode.ZLIB:
      return "ZLIB";
    case Mode.META:
      return "META";
  }
}

export interface ColorQRMatrix {
  readonly version: number;
  readonly ecLevel: ECLevel;
  readonly maskId: number;
  readonly size: number;
  /** Row-major (size * size * 3) binary CMY values (0 or 1), channel order (C, M, Y). */
  readonly cmy: Uint8Array;
  readonly isAudio?: boolean;
  /** Optional row-major (size * size * 3) floating-point sRGB values in [0, 1]. */
  readonly rgbFloat?: Float32Array | null;
  /** Optional continuous strip pixel buffer of shape ((size * subPx) * size * 3) in [0, 1]. */
  readonly audioPixels?: Float32Array | null;
  readonly audioSubPx?: number;
}

export interface AudioDecodeInfo {
  readonly sampleRate: number;
  readonly profile: AudioProfile;
  readonly pcm16: Int16Array;
  readonly durationSec: number;
  readonly subPx: number;
  readonly totalSamples: number;
  readonly peakPcm16: number;
  readonly headerCorrectedErrors: number;
  readonly psfAlpha?: number;
  readonly focusScore?: number;
  readonly noiseFiltered?: boolean;
}

export interface DecodeResult {
  readonly data: Uint8Array;
  readonly text: string | null;
  readonly version: number;
  readonly ecLevel: ECLevel;
  readonly maskId: number;
  readonly modes: readonly Mode[];
  readonly compressed: boolean;
  readonly correctedErrors: number;
  readonly formatBitErrors: number;
  readonly extension: string | null;
  readonly audio?: AudioDecodeInfo | null;
}

export type CompressMode = "auto" | "on" | "off";

export type SubRowSampler = (
  stripRows: Int32Array,
  stripCols: Int32Array,
  isDown: Uint8Array,
  subPx: number,
) => {
  readonly samplesRgb: Float64Array;
  readonly sampleRowCoords: Float64Array;
  readonly sampleColCoords: Float64Array;
};
