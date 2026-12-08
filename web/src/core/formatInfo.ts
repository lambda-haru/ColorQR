import { ECLevel, FormatError } from "./types.ts";

const EC_TO_BITS: Record<ECLevel, number> = {
  L: 0b01,
  M: 0b00,
  Q: 0b11,
  H: 0b10,
};

const BITS_TO_EC: Record<number, ECLevel> = {
  [0b01]: ECLevel.L,
  [0b00]: ECLevel.M,
  [0b11]: ECLevel.Q,
  [0b10]: ECLevel.H,
};

const ALL_EC_LEVELS: readonly ECLevel[] = [ECLevel.L, ECLevel.M, ECLevel.Q, ECLevel.H];

const FORMAT_POLY = 0x537;
export const FORMAT_MASK = 0x5412;
export const AUDIO_FORMAT_MASK = 0x2b2a; // Balanced coset for Continuous Audio ColorQR
const VERSION_POLY = 0x1f25;

// Optimized (45, 9) linear code generators (d_min = 17 per 45b copy, 34 across 90b)
const UNIFIED_FORMAT_GEN45: readonly bigint[] = [
  0x100a882e627bn,
  0x0809c104fb19n,
  0x0403356cbf2bn,
  0x020dc47c90f4n,
  0x0103b61467e8n,
  0x008a2ff0027cn,
  0x0044a7b6be79n,
  0x0028e0f76d3fn,
  0x00103ca3c475n,
];
const UNIFIED_FORMAT_MASK45 = 0x0370cfc13955n;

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

export function encodeUnifiedFormat45(ecLevel: ECLevel, maskId: number): bigint {
  if (maskId < 0 || maskId > 127 || !Number.isInteger(maskId)) {
    throw new Error(`maskId must be in 0..127, got ${maskId}`);
  }
  const data9 = (EC_TO_BITS[ecLevel] << 7) | maskId;
  let c45 = UNIFIED_FORMAT_MASK45;
  for (let b = 0; b < 9; b++) {
    if ((data9 >> b) & 1) c45 ^= UNIFIED_FORMAT_GEN45[b];
  }
  return c45;
}

const UNIFIED_SIGNS45 = (() => {
  const signs = new Float64Array(512 * 45);
  for (let data9 = 0; data9 < 512; data9++) {
    let c45 = UNIFIED_FORMAT_MASK45;
    for (let b = 0; b < 9; b++) {
      if ((data9 >> b) & 1) c45 ^= UNIFIED_FORMAT_GEN45[b];
    }
    const rowOff = data9 * 45;
    for (let bitPos = 0; bitPos < 45; bitPos++) {
      const bit = Number((c45 >> BigInt(44 - bitPos)) & 1n);
      signs[rowOff + bitPos] = bit ? -1.0 : 1.0;
    }
  }
  return signs;
})();

export function decodeUnifiedFormatLlr(
  llr90: Float64Array,
  hardMode = false,
): { readonly ecLevel: ECLevel; readonly maskId: number; readonly totalBitErrors: number } {
  if (llr90.length !== 90) {
    throw new FormatError(`Expected 90 Format Info LLRs, got ${llr90.length}`);
  }
  const comb45 = new Float64Array(45);
  let energy = 0;
  for (let i = 0; i < 45; i++) {
    let l1 = llr90[i];
    let l2 = llr90[45 + i];
    if (l1 > 12.0) l1 = 12.0;
    else if (l1 < -12.0) l1 = -12.0;
    if (l2 > 12.0) l2 = 12.0;
    else if (l2 < -12.0) l2 = -12.0;
    comb45[i] = l1 + l2;
    energy += Math.abs(l1) + Math.abs(l2);
  }

  let bestIdx = 0;
  let bestScore = -Infinity;
  let secondScore = -Infinity;

  for (let data9 = 0; data9 < 512; data9++) {
    const off = data9 * 45;
    let sc = 0;
    for (let i = 0; i < 45; i++) {
      sc += UNIFIED_SIGNS45[off + i] * comb45[i];
    }
    if (sc > bestScore) {
      secondScore = bestScore;
      bestScore = sc;
      bestIdx = data9;
    } else if (sc > secondScore) {
      secondScore = sc;
    }
  }

  let bitErrs = 0;
  const bestOff = bestIdx * 45;
  for (let i = 0; i < 45; i++) {
    const expectedBit = UNIFIED_SIGNS45[bestOff + i] < 0 ? 1 : 0;
    const h1 = llr90[i] < 0 ? 1 : 0;
    const h2 = llr90[45 + i] < 0 ? 1 : 0;
    if (h1 !== expectedBit) bitErrs++;
    if (h2 !== expectedBit) bitErrs++;
  }

  if (hardMode) {
    if (bitErrs > 18 || (bitErrs >= 17 && bestScore - secondScore < 6.0)) {
      throw new FormatError(`Unable to decode unified format info reliably (bitErrors=${bitErrs})`);
    }
  } else {
    const normScore = bestScore / Math.max(energy, 1e-9);
    const normMargin = (bestScore - secondScore) / Math.max(energy, 1e-9);
    if (energy < 4.0 || bitErrs > 27 || normScore < 0.4 || normMargin < 0.05) {
      throw new FormatError(
        `Unable to decode unified format info reliably (soft bitErrors=${bitErrs})`,
      );
    }
  }

  const ecBits = (bestIdx >> 7) & 0b11;
  const maskId = bestIdx & 0x7f;
  return { ecLevel: BITS_TO_EC[ecBits], maskId, totalBitErrors: bitErrs };
}

export function decodeUnifiedFormatBinary(
  copy1_45: bigint,
  copy2_45: bigint,
): { readonly ecLevel: ECLevel; readonly maskId: number; readonly totalBitErrors: number } {
  const llr = new Float64Array(90);
  for (let i = 0; i < 45; i++) {
    const shift = BigInt(44 - i);
    llr[i] = (copy1_45 >> shift) & 1n ? -1.0 : 1.0;
    llr[45 + i] = (copy2_45 >> shift) & 1n ? -1.0 : 1.0;
  }
  return decodeUnifiedFormatLlr(llr, true);
}

export function tryDecodeAudioFormatSamples(
  channelPairs: readonly [
    readonly [number, number],
    readonly [number, number],
    readonly [number, number],
  ],
): {
  readonly ecLevel: ECLevel;
  readonly masks: readonly [number, number, number];
  readonly totalBitErrors: number;
} | null {
  try {
    const res = decodeFormatInfoChannels(channelPairs, AUDIO_FORMAT_MASK);
    if (
      (res.masks[0] !== 0 || res.masks[1] !== 0 || res.masks[2] !== 0) &&
      res.totalBitErrors > 8
    ) {
      return null;
    }
    let copy1_45 = 0n;
    let copy2_45 = 0n;
    for (let idx = 0; idx < 15; idx++) {
      const sh = 14 - idx;
      const c1 =
        (((channelPairs[0][0] >> sh) & 1) << 2) |
        (((channelPairs[1][0] >> sh) & 1) << 1) |
        ((channelPairs[2][0] >> sh) & 1);
      const c2 =
        (((channelPairs[0][1] >> sh) & 1) << 2) |
        (((channelPairs[1][1] >> sh) & 1) << 1) |
        ((channelPairs[2][1] >> sh) & 1);
      copy1_45 = (copy1_45 << 3n) | BigInt(c1);
      copy2_45 = (copy2_45 << 3n) | BigInt(c2);
    }
    try {
      const std = decodeUnifiedFormatBinary(copy1_45, copy2_45);
      if (std.totalBitErrors <= res.totalBitErrors) return null;
    } catch {
      // Standard doesn't match cleanly -> Audio match holds
    }
    return res;
  } catch {
    return null;
  }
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
  const aud = tryDecodeAudioFormatSamples(channelPairs);
  if (aud !== null) {
    return { ...aud, isAudio: true };
  }
  const std = decodeFormatInfoChannels(channelPairs, FORMAT_MASK);
  return { ...std, isAudio: false };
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
