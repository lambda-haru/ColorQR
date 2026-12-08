import { ECLevel, Mode, parseECLevel } from "./types.ts";

export const MIN_VERSION = 1;
export const MAX_VERSION = 40;

export const CANONICAL_CMY: readonly (readonly [number, number, number])[] = [
  [0, 0, 0], // 0: White   (255, 255, 255)
  [1, 0, 0], // 1: Cyan    (  0, 255, 255)
  [0, 1, 0], // 2: Magenta (255,   0, 255)
  [0, 0, 1], // 3: Yellow  (255, 255,   0)
  [1, 1, 0], // 4: Blue    (  0,   0, 255)
  [1, 0, 1], // 5: Green   (  0, 255,   0)
  [0, 1, 1], // 6: Red     (255,   0,   0)
  [1, 1, 1], // 7: Black   (  0,   0,   0)
];

export const CANONICAL_RGB: readonly (readonly [number, number, number])[] = CANONICAL_CMY.map(
  ([c, m, y]) => [(1 - c) * 255, (1 - m) * 255, (1 - y) * 255] as const,
);

export function gridSize(version: number): number {
  if (version < MIN_VERSION || version > MAX_VERSION || !Number.isInteger(version)) {
    throw new Error(`Version must be an integer in 1..40, got ${version}`);
  }
  return 21 + 4 * (version - 1);
}

export function versionFromSize(size: number): number {
  if (size < 21 || size > 177 || (size - 21) % 4 !== 0) {
    throw new Error(`Invalid QR grid size: ${size}`);
  }
  return ((size - 21) >> 2) + 1;
}

export const ALIGNMENT_COORDS: readonly (readonly number[])[] = [
  [], // 0 placeholder
  [], // V1
  [6, 18], // V2
  [6, 22], // V3
  [6, 26], // V4
  [6, 30], // V5
  [6, 34], // V6
  [6, 22, 38], // V7
  [6, 24, 42], // V8
  [6, 26, 46], // V9
  [6, 28, 50], // V10
  [6, 30, 54], // V11
  [6, 32, 58], // V12
  [6, 34, 62], // V13
  [6, 26, 46, 66], // V14
  [6, 26, 48, 70], // V15
  [6, 26, 50, 74], // V16
  [6, 30, 54, 78], // V17
  [6, 30, 56, 82], // V18
  [6, 30, 58, 86], // V19
  [6, 34, 62, 90], // V20
  [6, 28, 50, 72, 94], // V21
  [6, 26, 50, 74, 98], // V22
  [6, 30, 54, 78, 102], // V23
  [6, 28, 54, 80, 106], // V24
  [6, 32, 58, 84, 110], // V25
  [6, 30, 58, 86, 114], // V26
  [6, 34, 62, 90, 118], // V27
  [6, 26, 50, 74, 98, 122], // V28
  [6, 30, 54, 78, 102, 126], // V29
  [6, 26, 52, 78, 104, 130], // V30
  [6, 30, 56, 82, 108, 134], // V31
  [6, 34, 60, 86, 112, 138], // V32
  [6, 30, 58, 86, 114, 142], // V33
  [6, 34, 62, 90, 118, 146], // V34
  [6, 30, 54, 78, 102, 126, 150], // V35
  [6, 24, 50, 76, 102, 128, 154], // V36
  [6, 28, 54, 80, 106, 132, 158], // V37
  [6, 32, 58, 84, 110, 136, 162], // V38
  [6, 26, 54, 82, 110, 138, 166], // V39
  [6, 30, 58, 86, 114, 142, 170], // V40
];

export function alignmentCenters(version: number): [number, number][] {
  const coords = ALIGNMENT_COORDS[version];
  if (!coords || coords.length === 0) return [];
  const n = gridSize(version);
  const centers: [number, number][] = [];
  for (const r of coords) {
    for (const c of coords) {
      if ((r <= 8 && c <= 8) || (r <= 8 && c >= n - 8) || (r >= n - 8 && c <= 8)) {
        continue;
      }
      centers.push([r, c]);
    }
  }
  return centers;
}

export function dataModuleCount(version: number): number {
  const n = gridSize(version);
  const total = n * n;
  const k = ALIGNMENT_COORDS[version].length;
  let func = 192 + 2 * (n - 16) + 1 + 30;
  if (k >= 2) {
    const numAlign = k * k - 3;
    const overlapTiming = 2 * (k - 2);
    func += numAlign * 25 - overlapTiming * 5;
  }
  if (version >= 7) {
    func += 36;
  }
  return total - func;
}

export function versionGroup(version: number): 0 | 1 | 2 {
  if (version >= 1 && version <= 9) return 0;
  if (version >= 10 && version <= 26) return 1;
  if (version >= 27 && version <= 40) return 2;
  throw new Error(`Version must be in 1..40, got ${version}`);
}

const CCI_TABLE: Record<number, readonly [number, number, number]> = {
  [Mode.NUMERIC]: [12, 14, 16],
  [Mode.ALPHANUMERIC]: [11, 13, 15],
  [Mode.BYTE]: [10, 16, 16],
  [Mode.KANJI]: [10, 12, 14],
  [Mode.ZLIB]: [10, 16, 16],
  [Mode.META]: [8, 8, 8],
};

export function cciBits(mode: Mode, version: number): number {
  const row = CCI_TABLE[mode];
  if (!row) {
    throw new Error(`No CCI width defined for mode ${mode}`);
  }
  return row[versionGroup(version)];
}

type RSEntry = readonly [number, number, number, number, number];

// ISO/IEC 18004 Table 9: [ec_per_block, g1_blocks, g1_data, g2_blocks, g2_data]
// Indexed by version 1..40, EC level L/M/Q/H
const STD_RS_TABLE: readonly Record<ECLevel, RSEntry>[] = [
  // Placeholder index 0
  { L: [0, 0, 0, 0, 0], M: [0, 0, 0, 0, 0], Q: [0, 0, 0, 0, 0], H: [0, 0, 0, 0, 0] },
  // V1
  { L: [7, 1, 19, 0, 0], M: [10, 1, 16, 0, 0], Q: [13, 1, 13, 0, 0], H: [17, 1, 9, 0, 0] },
  // V2
  { L: [10, 1, 34, 0, 0], M: [16, 1, 28, 0, 0], Q: [22, 1, 22, 0, 0], H: [28, 1, 16, 0, 0] },
  // V3
  { L: [15, 1, 55, 0, 0], M: [26, 1, 44, 0, 0], Q: [18, 2, 17, 0, 0], H: [22, 2, 13, 0, 0] },
  // V4
  { L: [20, 1, 80, 0, 0], M: [18, 2, 32, 0, 0], Q: [26, 2, 24, 0, 0], H: [16, 4, 9, 0, 0] },
  // V5
  { L: [26, 1, 108, 0, 0], M: [24, 2, 43, 0, 0], Q: [18, 2, 15, 2, 16], H: [22, 2, 11, 2, 12] },
  // V6
  { L: [18, 2, 68, 0, 0], M: [16, 4, 27, 0, 0], Q: [24, 4, 19, 0, 0], H: [28, 4, 15, 0, 0] },
  // V7
  { L: [20, 2, 78, 0, 0], M: [18, 4, 31, 0, 0], Q: [18, 2, 14, 4, 15], H: [26, 4, 13, 1, 14] },
  // V8
  { L: [24, 2, 97, 0, 0], M: [22, 2, 38, 2, 39], Q: [22, 4, 18, 2, 19], H: [26, 4, 14, 2, 15] },
  // V9
  { L: [30, 2, 116, 0, 0], M: [22, 3, 36, 2, 37], Q: [20, 4, 16, 4, 17], H: [24, 4, 12, 4, 13] },
  // V10
  { L: [18, 2, 68, 2, 69], M: [26, 4, 43, 1, 44], Q: [24, 6, 19, 2, 20], H: [28, 6, 15, 2, 16] },
  // V11
  { L: [20, 4, 81, 0, 0], M: [30, 1, 50, 4, 51], Q: [28, 4, 22, 4, 23], H: [24, 3, 12, 8, 13] },
  // V12
  { L: [24, 2, 92, 2, 93], M: [22, 6, 36, 2, 37], Q: [26, 4, 20, 6, 21], H: [28, 7, 14, 4, 15] },
  // V13
  { L: [26, 4, 107, 0, 0], M: [22, 8, 37, 1, 38], Q: [24, 8, 20, 4, 21], H: [22, 12, 11, 4, 12] },
  // V14
  { L: [30, 3, 115, 1, 116], M: [24, 4, 40, 5, 41], Q: [20, 11, 16, 5, 17], H: [24, 11, 12, 5, 13] },
  // V15
  { L: [22, 5, 87, 1, 88], M: [24, 5, 41, 5, 42], Q: [30, 5, 24, 7, 25], H: [24, 11, 12, 7, 13] },
  // V16
  { L: [24, 5, 98, 1, 99], M: [28, 7, 45, 3, 46], Q: [24, 15, 19, 2, 20], H: [30, 3, 15, 13, 16] },
  // V17
  { L: [28, 1, 107, 5, 108], M: [28, 10, 46, 1, 47], Q: [28, 1, 22, 15, 23], H: [28, 2, 14, 17, 15] },
  // V18
  { L: [30, 5, 120, 1, 121], M: [26, 9, 43, 4, 44], Q: [28, 17, 22, 1, 23], H: [28, 2, 14, 19, 15] },
  // V19
  { L: [28, 3, 113, 4, 114], M: [26, 3, 44, 11, 45], Q: [26, 17, 21, 4, 22], H: [26, 9, 13, 16, 14] },
  // V20
  { L: [28, 3, 107, 5, 108], M: [26, 3, 41, 13, 42], Q: [30, 15, 24, 5, 25], H: [28, 15, 15, 10, 16] },
  // V21
  { L: [28, 4, 116, 4, 117], M: [26, 17, 42, 0, 0], Q: [28, 17, 22, 6, 23], H: [30, 19, 16, 6, 17] },
  // V22
  { L: [28, 2, 111, 7, 112], M: [28, 17, 46, 0, 0], Q: [30, 7, 24, 16, 25], H: [24, 34, 13, 0, 0] },
  // V23
  { L: [30, 4, 121, 5, 122], M: [28, 4, 47, 14, 48], Q: [30, 11, 24, 14, 25], H: [30, 16, 15, 14, 16] },
  // V24
  { L: [30, 6, 117, 4, 118], M: [28, 6, 45, 14, 46], Q: [30, 11, 24, 16, 25], H: [30, 30, 16, 2, 17] },
  // V25
  { L: [26, 8, 106, 4, 107], M: [28, 8, 47, 13, 48], Q: [30, 7, 24, 22, 25], H: [30, 22, 15, 13, 16] },
  // V26
  { L: [28, 10, 114, 2, 115], M: [28, 19, 46, 4, 47], Q: [28, 28, 22, 6, 23], H: [30, 33, 16, 4, 17] },
  // V27
  { L: [30, 8, 122, 4, 123], M: [28, 22, 45, 3, 46], Q: [30, 8, 23, 26, 24], H: [30, 12, 15, 28, 16] },
  // V28
  { L: [30, 3, 117, 10, 118], M: [28, 3, 45, 23, 46], Q: [30, 4, 24, 31, 25], H: [30, 11, 15, 31, 16] },
  // V29
  { L: [30, 7, 116, 7, 117], M: [28, 21, 45, 7, 46], Q: [30, 1, 23, 37, 24], H: [30, 19, 15, 26, 16] },
  // V30
  { L: [30, 5, 115, 10, 116], M: [28, 19, 47, 10, 48], Q: [30, 15, 24, 25, 25], H: [30, 23, 15, 25, 16] },
  // V31
  { L: [30, 13, 115, 3, 116], M: [28, 2, 46, 29, 47], Q: [30, 42, 24, 1, 25], H: [30, 23, 15, 28, 16] },
  // V32
  { L: [30, 17, 115, 0, 0], M: [28, 10, 46, 23, 47], Q: [30, 10, 24, 35, 25], H: [30, 19, 15, 35, 16] },
  // V33
  { L: [30, 17, 115, 1, 116], M: [28, 14, 46, 21, 47], Q: [30, 29, 24, 19, 25], H: [30, 11, 15, 46, 16] },
  // V34
  { L: [30, 13, 115, 6, 116], M: [28, 14, 46, 23, 47], Q: [30, 44, 24, 7, 25], H: [30, 59, 16, 1, 17] },
  // V35
  { L: [30, 12, 121, 7, 122], M: [28, 12, 47, 26, 48], Q: [30, 39, 24, 14, 25], H: [30, 22, 15, 41, 16] },
  // V36
  { L: [30, 6, 121, 14, 122], M: [28, 6, 47, 34, 48], Q: [30, 46, 24, 10, 25], H: [30, 2, 15, 64, 16] },
  // V37
  { L: [30, 17, 122, 4, 123], M: [28, 29, 46, 14, 47], Q: [30, 49, 24, 10, 25], H: [30, 24, 15, 46, 16] },
  // V38
  { L: [30, 4, 122, 18, 123], M: [28, 13, 46, 32, 47], Q: [30, 48, 24, 14, 25], H: [30, 42, 15, 32, 16] },
  // V39
  { L: [30, 20, 117, 4, 118], M: [28, 40, 47, 7, 48], Q: [30, 43, 24, 22, 25], H: [30, 10, 15, 67, 16] },
  // V40
  { L: [30, 19, 118, 6, 119], M: [28, 18, 47, 31, 48], Q: [30, 34, 24, 34, 25], H: [30, 20, 15, 61, 16] },
];

export interface RSSpec {
  readonly version: number;
  readonly ecLevel: ECLevel;
  readonly ecPerBlock: number;
  readonly g1Blocks: number;
  readonly g1Data: number;
  readonly g2Blocks: number;
  readonly g2Data: number;
  readonly totalBlocks: number;
  readonly totalDataCodewords: number;
  readonly totalEcCodewords: number;
  readonly totalCodewords: number;
}

export function getRSSpec(version: number, ecLevelInput: ECLevel | string): RSSpec {
  const ecLevel = parseECLevel(ecLevelInput);
  if (version < MIN_VERSION || version > MAX_VERSION || !Number.isInteger(version)) {
    throw new Error(`Version must be in 1..40, got ${version}`);
  }
  const [ecPerBlock, g1b, g1Data, g2b, g2Data] = STD_RS_TABLE[version][ecLevel];
  const g1Blocks = 3 * g1b;
  const g2Blocks = 3 * g2b;
  const totalBlocks = g1Blocks + g2Blocks;
  const totalDataCodewords = g1Blocks * g1Data + g2Blocks * g2Data;
  const totalEcCodewords = totalBlocks * ecPerBlock;
  return {
    version,
    ecLevel,
    ecPerBlock,
    g1Blocks,
    g1Data,
    g2Blocks,
    g2Data,
    totalBlocks,
    totalDataCodewords,
    totalEcCodewords,
    totalCodewords: totalDataCodewords + totalEcCodewords,
  };
}

export const MIN_AUDIO_VERSION = 4;
export const AUDIO_BITS_PER_MODULE = 6;
export const AUDIO_CHANNEL_LEVELS: readonly [number, number, number] = [4, 8, 2];
export const AUDIO_PILOT_COUNT = 48;

export const AUDIO_PILOT_FLOAT_RGB: readonly (readonly [number, number, number])[] = [
  [0.0, 0.0, 0.0],
  [0.0, 1.0 / 7, 0.0],
  [0.0, 2.0 / 7, 0.0],
  [0.0, 3.0 / 7, 0.0],
  [0.0, 1.0, 0.0],
  [0.0, 6.0 / 7, 0.0],
  [0.0, 5.0 / 7, 0.0],
  [0.0, 4.0 / 7, 0.0],
  [1.0 / 3, 5.0 / 7, 1.0],
  [2.0 / 3, 5.0 / 7, 1.0],
  [1.0 / 3, 2.0 / 7, 0.0],
  [1.0 / 3, 0.0, 0.0],
  [2.0 / 3, 0.0, 0.0],
  [1.0, 0.0, 0.0],
  [0.0, 0.0, 1.0],
  [1.0, 1.0, 1.0],
];

const AUDIO_PARITY_RATIO: Record<ECLevel, number> = {
  L: 0.2,
  M: 0.34,
  Q: 0.46,
  H: 0.56,
};

export function audioPilotCoords(version: number): readonly [
  readonly [number, number][],
  readonly [number, number][],
  readonly [number, number][],
] {
  if (version < MIN_AUDIO_VERSION || version > MAX_VERSION || !Number.isInteger(version)) {
    throw new Error(`Audio ColorQR requires version in ${MIN_AUDIO_VERSION}..${MAX_VERSION}, got ${version}`);
  }
  const n = gridSize(version);
  const tl: [number, number][] = [];
  const tr: [number, number][] = [];
  const bl: [number, number][] = [];
  for (let dr = 0; dr < 4; dr++) {
    for (let dc = 0; dc < 4; dc++) {
      tl.push([9 + dr, 9 + dc]);
      tr.push([9 + dr, n - 13 + dc]);
      bl.push([n - 13 + dr, 9 + dc]);
    }
  }
  return [tl, tr, bl];
}

export function audioDataModuleCount(version: number): number {
  if (version < MIN_AUDIO_VERSION || version > MAX_VERSION || !Number.isInteger(version)) {
    throw new Error(`Audio ColorQR requires version in ${MIN_AUDIO_VERSION}..${MAX_VERSION}, got ${version}`);
  }
  return dataModuleCount(version) - AUDIO_PILOT_COUNT;
}

export function getAudioRSSpec(version: number, ecLevelInput: ECLevel | string): RSSpec {
  const ecLevel = parseECLevel(ecLevelInput);
  const audioMods = audioDataModuleCount(version);
  const totalBytes = Math.floor((audioMods * AUDIO_BITS_PER_MODULE) / 8);
  const maxBlockTotal = 240;
  const totalBlocks = Math.max(1, Math.ceil(totalBytes / maxBlockTotal));
  const baseLen = Math.floor(totalBytes / totalBlocks);
  const rem = totalBytes % totalBlocks;
  const g2Blocks = rem;
  const g1Blocks = totalBlocks - rem;

  const rawEc = Math.round(baseLen * AUDIO_PARITY_RATIO[ecLevel]);
  let ecPerBlock = Math.max(6, Math.floor(rawEc / 2) * 2);
  ecPerBlock = Math.min(ecPerBlock, Math.max(6, baseLen - 8));
  if ((ecPerBlock & 1) === 1) ecPerBlock--;

  const g1Data = baseLen - ecPerBlock;
  const g2Data = g2Blocks > 0 ? baseLen + 1 - ecPerBlock : 0;
  const totalDataCodewords = g1Blocks * g1Data + g2Blocks * g2Data;
  const totalEcCodewords = totalBlocks * ecPerBlock;

  return {
    version,
    ecLevel,
    ecPerBlock,
    g1Blocks,
    g1Data,
    g2Blocks,
    g2Data,
    totalBlocks,
    totalDataCodewords,
    totalEcCodewords,
    totalCodewords: totalDataCodewords + totalEcCodewords,
  };
}
