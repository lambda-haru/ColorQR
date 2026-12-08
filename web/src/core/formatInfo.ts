import { ECLevel, FormatError } from "./types.ts";

const EC_TO_BITS: Record<ECLevel, number> = {
  L: 0b01,
  M: 0b00,
  Q: 0b11,
  H: 0b10,
};

const ALL_EC_LEVELS: readonly ECLevel[] = [ECLevel.L, ECLevel.M, ECLevel.Q, ECLevel.H];

const FORMAT_POLY = 0x537;
export const FORMAT_MASK = 0x5412;
export const AUDIO_FORMAT_MASK = 0x2b2a; // Balanced coset (d_min >= 5 per copy / 30 bits total)
const VERSION_POLY = 0x1f25;

function popcount32(x: number): number {
  let v = x | 0;
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return ((((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24) & 0xff;
}

export function encodeFormatBits(
  ecLevel: ECLevel,
  maskIdx: number,
  formatMask = FORMAT_MASK,
): number {
  if (maskIdx < 0 || maskIdx > 7 || !Number.isInteger(maskIdx)) {
    throw new Error(`Mask index must be in 0..7, got ${maskIdx}`);
  }
  const data5 = (EC_TO_BITS[ecLevel] << 3) | maskIdx;
  let rem = data5 << 10;
  for (let bit = 14; bit >= 10; bit--) {
    if ((rem >> bit) & 1) {
      rem ^= FORMAT_POLY << (bit - 10);
    }
  }
  return ((data5 << 10) | rem) ^ formatMask;
}

function buildFormatTable(formatMask: number): Record<ECLevel, readonly number[]> {
  return {
    L: Array.from({ length: 8 }, (_, m) => encodeFormatBits(ECLevel.L, m, formatMask)),
    M: Array.from({ length: 8 }, (_, m) => encodeFormatBits(ECLevel.M, m, formatMask)),
    Q: Array.from({ length: 8 }, (_, m) => encodeFormatBits(ECLevel.Q, m, formatMask)),
    H: Array.from({ length: 8 }, (_, m) => encodeFormatBits(ECLevel.H, m, formatMask)),
  };
}

const FORMAT_TABLE = buildFormatTable(FORMAT_MASK);
const AUDIO_FORMAT_TABLE = buildFormatTable(AUDIO_FORMAT_MASK);

export function decodeFormatInfoChannels(
  channelPairs: readonly [
    readonly [number, number],
    readonly [number, number],
    readonly [number, number],
  ],
  formatMask = FORMAT_MASK,
): {
  readonly ecLevel: ECLevel;
  readonly masks: readonly [number, number, number];
  readonly totalBitErrors: number;
} {
  const table =
    formatMask === FORMAT_MASK
      ? FORMAT_TABLE
      : formatMask === AUDIO_FORMAT_MASK
        ? AUDIO_FORMAT_TABLE
        : buildFormatTable(formatMask);
  let bestEc: ECLevel | null = null;
  let bestMasks: [number, number, number] = [0, 0, 0];
  let bestTotalDist = 999;
  let bestMaxChDist = 999;

  for (const ec of ALL_EC_LEVELS) {
    const codes = table[ec];
    const chMasks: [number, number, number] = [0, 0, 0];
    let totalD = 0;
    let maxChD = 0;

    for (let ch = 0; ch < 3; ch++) {
      const [copy1, copy2] = channelPairs[ch];
      let minD = 999;
      let minM = 0;
      for (let m = 0; m < 8; m++) {
        const code = codes[m];
        const d = popcount32(copy1 ^ code) + popcount32(copy2 ^ code);
        if (d < minD) {
          minD = d;
          minM = m;
        }
      }
      chMasks[ch] = minM;
      totalD += minD;
      if (minD > maxChD) maxChD = minD;
    }

    if (
      totalD < bestTotalDist ||
      (totalD === bestTotalDist && maxChD < bestMaxChDist)
    ) {
      bestEc = ec;
      bestMasks = chMasks;
      bestTotalDist = totalD;
      bestMaxChDist = maxChD;
    }
  }

  if (bestEc === null || bestMaxChDist > 6) {
    throw new FormatError(
      `Unable to decode format info reliably (worst channel bit distance=${bestMaxChDist})`,
    );
  }

  return {
    ecLevel: bestEc,
    masks: bestMasks,
    totalBitErrors: bestTotalDist,
  };
}

export function decodeFormatInfoAuto(
  channelPairs: readonly [
    readonly [number, number],
    readonly [number, number],
    readonly [number, number],
  ],
): {
  readonly ecLevel: ECLevel;
  readonly masks: readonly [number, number, number];
  readonly totalBitErrors: number;
  readonly isAudio: boolean;
} {
  try {
    const std = decodeFormatInfoChannels(channelPairs, FORMAT_MASK);
    return { ...std, isAudio: false };
  } catch {
    const aud = decodeFormatInfoChannels(channelPairs, AUDIO_FORMAT_MASK);
    return { ...aud, isAudio: true };
  }
}

export function encodeVersionBits(version: number): number {
  if (version < 7 || version > 40 || !Number.isInteger(version)) {
    throw new Error(`Version info applies only to versions 7..40, got ${version}`);
  }
  let rem = version << 12;
  for (let bit = 17; bit >= 12; bit--) {
    if ((rem >> bit) & 1) {
      rem ^= VERSION_POLY << (bit - 12);
    }
  }
  return (version << 12) | rem;
}

const VERSION_TABLE: readonly [number, number][] = Array.from(
  { length: 34 },
  (_, idx) => [7 + idx, encodeVersionBits(7 + idx)] as const,
);

export function decodeVersionInfo(
  samples18: readonly number[],
  expectedVersion?: number,
): { readonly version: number; readonly totalBitErrors: number } {
  if (samples18.length === 0) {
    throw new FormatError("No version info samples provided");
  }

  let bestV = -1;
  let bestDist = 999999;
  for (const [v, code] of VERSION_TABLE) {
    let d = 0;
    for (let i = 0; i < samples18.length; i++) {
      d += popcount32(samples18[i] ^ code);
    }
    if (d < bestDist) {
      bestDist = d;
      bestV = v;
    }
  }

  const maxAllowed = 3 * samples18.length;
  if (bestDist > maxAllowed) {
    throw new FormatError(`Unable to decode version info reliably (bit distance=${bestDist})`);
  }
  if (expectedVersion !== undefined && bestV !== expectedVersion) {
    throw new FormatError(
      `Decoded version ${bestV} disagrees with grid geometry version ${expectedVersion}`,
    );
  }
  return { version: bestV, totalBitErrors: bestDist };
}

export function formatInfoCoords(
  size: number,
): readonly [readonly [number, number][], readonly [number, number][]] {
  const copy1: [number, number][] = [
    [8, 0],
    [8, 1],
    [8, 2],
    [8, 3],
    [8, 4],
    [8, 5],
    [8, 7],
    [8, 8],
    [7, 8],
    [5, 8],
    [4, 8],
    [3, 8],
    [2, 8],
    [1, 8],
    [0, 8],
  ];
  const copy2: [number, number][] = [
    [size - 1, 8],
    [size - 2, 8],
    [size - 3, 8],
    [size - 4, 8],
    [size - 5, 8],
    [size - 6, 8],
    [size - 7, 8],
    [8, size - 8],
    [8, size - 7],
    [8, size - 6],
    [8, size - 5],
    [8, size - 4],
    [8, size - 3],
    [8, size - 2],
    [8, size - 1],
  ];
  return [copy1, copy2];
}

export function versionInfoCoords(
  size: number,
): readonly [readonly [number, number][], readonly [number, number][]] {
  const copy1: [number, number][] = [];
  const copy2: [number, number][] = [];
  for (let i = 0; i < 18; i++) {
    copy1.push([size - 11 + (i % 3), (i / 3) | 0]);
    copy2.push([(i / 3) | 0, size - 11 + (i % 3)]);
  }
  return [copy1, copy2];
}
