import {
  AUDIO_FORMAT_MASK,
  FORMAT_MASK,
  encodeFormatBits,
  encodeUnifiedFormat45,
  encodeVersionBits,
  formatInfoCoords,
  versionInfoCoords,
} from "./formatInfo.ts";
import { SplitMix32 } from "./ldpc.ts";
import {
  AUDIO_HEADER_MODULE_COUNT,
  AUDIO_PILOT_FLOAT_RGB,
  CANONICAL_CMY,
  alignmentCenters,
  audioPilotCoords,
  gridSize,
} from "./spec.ts";
import type { ECLevel } from "./types.ts";

// Optical vulnerability weights for (C, M, Y): Y (blue luma 11.4%) is weakest
const CHANNEL_WEIGHTS: readonly [number, number, number] = [2, 1, 4];

// 11-bit luminance false-finder patterns
const FF_PAT1 = 0b10111010000;
const FF_PAT2 = 0b00001011101;

function popcount32(x: number): number {
  let v = x | 0;
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return ((((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24) & 0xff;
}

function drawFinder(
  cmy: Uint8Array,
  funcMask: Uint8Array,
  n: number,
  top: number,
  left: number,
): void {
  const r0 = Math.max(0, top - 1);
  const r1 = Math.min(n, top + 8);
  const c0 = Math.max(0, left - 1);
  const c1 = Math.min(n, left + 8);
  for (let r = r0; r < r1; r++) {
    for (let c = c0; c < c1; c++) {
      const idx = (r * n + c) * 3;
      cmy[idx] = 0;
      cmy[idx + 1] = 0;
      cmy[idx + 2] = 0;
      funcMask[r * n + c] = 1;
    }
  }

  for (let dr = 0; dr < 7; dr++) {
    for (let dc = 0; dc < 7; dc++) {
      const isDark =
        dr === 0 || dr === 6 || dc === 0 || dc === 6 || (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4);
      const val = isDark ? 1 : 0;
      const idx = ((top + dr) * n + (left + dc)) * 3;
      cmy[idx] = val;
      cmy[idx + 1] = val;
      cmy[idx + 2] = val;
    }
  }
}

const ALIGN_INNER_DIAG: ReadonlyMap<number, number> = new Map([
  [(-1 + 2) * 5 + (-1 + 2), 0], // White
  [(-1 + 2) * 5 + (1 + 2), 3],  // Yellow
  [(1 + 2) * 5 + (-1 + 2), 1],  // Cyan
  [(1 + 2) * 5 + (1 + 2), 5],   // Green
]);
const ALIGN_OUTER_CORNER: ReadonlyMap<number, number> = new Map([
  [(-2 + 2) * 5 + (-2 + 2), 7], // Black
  [(-2 + 2) * 5 + (2 + 2), 6],  // Red
  [(2 + 2) * 5 + (-2 + 2), 4],  // Blue
  [(2 + 2) * 5 + (2 + 2), 2],   // Magenta
]);

function drawAlignment(
  cmy: Uint8Array,
  funcMask: Uint8Array,
  n: number,
  cr: number,
  cc: number,
  hybridColor = true,
): void {
  for (let dr = -2; dr <= 2; dr++) {
    for (let dc = -2; dc <= 2; dc++) {
      const dist = Math.max(Math.abs(dr), Math.abs(dc));
      const key = (dr + 2) * 5 + (dc + 2);
      const idx = ((cr + dr) * n + (cc + dc)) * 3;
      const innerCol = hybridColor ? ALIGN_INNER_DIAG.get(key) : undefined;
      const outerCol = hybridColor ? ALIGN_OUTER_CORNER.get(key) : undefined;
      if (innerCol !== undefined) {
        const rgb = CANONICAL_CMY[innerCol];
        cmy[idx] = rgb[0];
        cmy[idx + 1] = rgb[1];
        cmy[idx + 2] = rgb[2];
      } else if (outerCol !== undefined) {
        const rgb = CANONICAL_CMY[outerCol];
        cmy[idx] = rgb[0];
        cmy[idx + 1] = rgb[1];
        cmy[idx + 2] = rgb[2];
      } else {
        const val = dist === 0 || dist === 2 ? 1 : 0;
        cmy[idx] = val;
        cmy[idx + 1] = val;
        cmy[idx + 2] = val;
      }
      funcMask[(cr + dr) * n + (cc + dc)] = 1;
    }
  }
}

function assignHybridTiming(cmy: Uint8Array, funcMask: Uint8Array, n: number): void {
  const darkSlots: [number, number][] = [];
  const lightSlots: [number, number][] = [];
  for (let i = 8; i < n - 8; i++) {
    if ((i & 1) === 0) {
      darkSlots.push([6, i], [i, 6]);
    } else {
      lightSlots.push([6, i], [i, 6]);
    }
  }

  const darkCycle = [6, 4, 2, 7];
  const nd = darkSlots.length;
  for (let idx = 0; idx < nd; idx++) {
    const [r, c] = darkSlots[idx];
    let cIdx: number;
    if (idx < 2 || idx === nd - 1 || (nd >= 8 && idx === nd - 2)) {
      cIdx = 7;
    } else {
      cIdx = darkCycle[(idx - 2) % 4];
    }
    const col = CANONICAL_CMY[cIdx];
    const base = (r * n + c) * 3;
    cmy[base] = col[0];
    cmy[base + 1] = col[1];
    cmy[base + 2] = col[2];
    funcMask[r * n + c] = 1;
  }

  const nl = lightSlots.length;
  const lightCycle = [3, 1, 5, 0];
  const v1Lights = [0, 3, 1, 5];
  for (let idx = 0; idx < nl; idx++) {
    const [r, c] = lightSlots[idx];
    let cIdx: number;
    if (nl === 4) {
      cIdx = v1Lights[idx];
    } else if (idx < 2 || idx === nl - 1) {
      cIdx = 0;
    } else {
      cIdx = lightCycle[(idx - 2) % 4];
    }
    const col = CANONICAL_CMY[cIdx];
    const base = (r * n + c) * 3;
    cmy[base] = col[0];
    cmy[base + 1] = col[1];
    cmy[base + 2] = col[2];
    funcMask[r * n + c] = 1;
  }
}

export function buildBaseGrid(
  version: number,
  hybridColorPilots = true,
): {
  readonly cmy: Uint8Array;
  readonly funcMask: Uint8Array;
  readonly size: number;
} {
  const n = gridSize(version);
  const cmy = new Uint8Array(n * n * 3);
  const funcMask = new Uint8Array(n * n);

  drawFinder(cmy, funcMask, n, 0, 0);
  drawFinder(cmy, funcMask, n, 0, n - 7);
  drawFinder(cmy, funcMask, n, n - 7, 0);

  for (const [cr, cc] of alignmentCenters(version)) {
    drawAlignment(cmy, funcMask, n, cr, cc, hybridColorPilots);
  }

  if (hybridColorPilots) {
    assignHybridTiming(cmy, funcMask, n);
  } else {
    for (let i = 8; i < n - 8; i++) {
      const bit = i % 2 === 0 ? 1 : 0;
      const hIdx = (6 * n + i) * 3;
      cmy[hIdx] = bit;
      cmy[hIdx + 1] = bit;
      cmy[hIdx + 2] = bit;
      funcMask[6 * n + i] = 1;

      const vIdx = (i * n + 6) * 3;
      cmy[vIdx] = bit;
      cmy[vIdx + 1] = bit;
      cmy[vIdx + 2] = bit;
      funcMask[i * n + 6] = 1;
    }
  }

  const darkRow = 4 * version + 9;
  const darkIdx = (darkRow * n + 8) * 3;
  cmy[darkIdx] = 1;
  cmy[darkIdx + 1] = 1;
  cmy[darkIdx + 2] = 1;
  funcMask[darkRow * n + 8] = 1;

  const [fCopy1, fCopy2] = formatInfoCoords(n);
  for (const [r, c] of fCopy1) funcMask[r * n + c] = 1;
  for (const [r, c] of fCopy2) funcMask[r * n + c] = 1;

  if (version >= 7) {
    const vBits = encodeVersionBits(version);
    const [vCopy1, vCopy2] = versionInfoCoords(n);
    for (let i = 0; i < 18; i++) {
      const bit = (vBits >> i) & 1;
      const [r1, c1] = vCopy1[i];
      const [r2, c2] = vCopy2[i];
      const i1 = (r1 * n + c1) * 3;
      const i2 = (r2 * n + c2) * 3;
      cmy[i1] = bit;
      cmy[i1 + 1] = bit;
      cmy[i1 + 2] = bit;
      cmy[i2] = bit;
      cmy[i2 + 1] = bit;
      cmy[i2 + 2] = bit;
      funcMask[r1 * n + c1] = 1;
      funcMask[r2 * n + c2] = 1;
    }
  }

  return { cmy, funcMask, size: n };
}

function zigzagIndicesFromFuncMask(funcMask: Uint8Array, n: number): Int32Array {
  const indices: number[] = [];
  let col = n - 1;
  let goingUp = true;
  while (col > 0) {
    if (col === 6) col--;
    if (goingUp) {
      for (let row = n - 1; row >= 0; row--) {
        if (funcMask[row * n + col] === 0) indices.push(row * n + col);
        if (funcMask[row * n + (col - 1)] === 0) indices.push(row * n + (col - 1));
      }
    } else {
      for (let row = 0; row < n; row++) {
        if (funcMask[row * n + col] === 0) indices.push(row * n + col);
        if (funcMask[row * n + (col - 1)] === 0) indices.push(row * n + (col - 1));
      }
    }
    col -= 2;
    goingUp = !goingUp;
  }
  return Int32Array.from(indices);
}

const dataCoordCache = new Map<number, Int32Array>();

export function dataModuleIndices(version: number): Int32Array {
  const cached = dataCoordCache.get(version);
  if (cached) return cached;
  const { funcMask, size: n } = buildBaseGrid(version);
  const arr = zigzagIndicesFromFuncMask(funcMask, n);
  dataCoordCache.set(version, arr);
  return arr;
}

export function buildAudioBaseGrid(version: number): {
  readonly cmy: Uint8Array;
  readonly rgbFloat: Float64Array;
  readonly funcMask: Uint8Array;
  readonly size: number;
} {
  const { cmy, funcMask, size: n } = buildBaseGrid(version, false);
  const rgbFloat = new Float64Array(n * n * 3);
  for (let i = 0; i < rgbFloat.length; i++) {
    rgbFloat[i] = 1 - cmy[i];
  }
  const [tl, tr, bl] = audioPilotCoords(version);
  for (const pts of [tl, tr, bl]) {
    for (let idx = 0; idx < pts.length; idx++) {
      const [r, c] = pts[idx];
      const cell = r * n + c;
      const [pr, pg, pb] = AUDIO_PILOT_FLOAT_RGB[idx];
      rgbFloat[cell * 3] = pr;
      rgbFloat[cell * 3 + 1] = pg;
      rgbFloat[cell * 3 + 2] = pb;
      funcMask[cell] = 1;
    }
  }
  return { cmy, rgbFloat, funcMask, size: n };
}

export interface AudioSerpentineLayout {
  readonly size: number;
  readonly headerRows: Int32Array;
  readonly headerCols: Int32Array;
  readonly stripRows: Int32Array;
  readonly stripCols: Int32Array;
  readonly isDown: Uint8Array;
  readonly touchesEnter: Uint8Array;
  readonly touchesExit: Uint8Array;
}

const audioSerpentineCache = new Map<number, AudioSerpentineLayout>();

export function audioSerpentineCoords(version: number): AudioSerpentineLayout {
  const cached = audioSerpentineCache.get(version);
  if (cached) return cached;
  const { funcMask, size: n } = buildAudioBaseGrid(version);
  const availR: number[] = [];
  const availC: number[] = [];
  for (let c = 0; c < n; c++) {
    const down = (c & 1) === 0;
    for (let step = 0; step < n; step++) {
      const r = down ? step : n - 1 - step;
      if (funcMask[r * n + c] === 0) {
        availR.push(r);
        availC.push(c);
      }
    }
  }

  const headerRows = new Int32Array(AUDIO_HEADER_MODULE_COUNT);
  const headerCols = new Int32Array(AUDIO_HEADER_MODULE_COUNT);
  const occupied = new Uint8Array(funcMask);
  for (let i = 0; i < AUDIO_HEADER_MODULE_COUNT; i++) {
    headerRows[i] = availR[i];
    headerCols[i] = availC[i];
    occupied[availR[i] * n + availC[i]] = 1;
  }

  const m = availR.length - AUDIO_HEADER_MODULE_COUNT;
  const stripRows = new Int32Array(m);
  const stripCols = new Int32Array(m);
  const isDown = new Uint8Array(m);
  const touchesEnter = new Uint8Array(m);
  const touchesExit = new Uint8Array(m);

  for (let i = 0; i < m; i++) {
    const r = availR[AUDIO_HEADER_MODULE_COUNT + i];
    const c = availC[AUDIO_HEADER_MODULE_COUNT + i];
    const down = (c & 1) === 0;
    stripRows[i] = r;
    stripCols[i] = c;
    isDown[i] = down ? 1 : 0;

    const dirStep = down ? 1 : -1;
    const rPrev = r - dirStep;
    const rNext = r + dirStep;
    if (rPrev < 0 || rPrev >= n || occupied[rPrev * n + c] !== 0) {
      touchesEnter[i] = 1;
    }
    if (rNext < 0 || rNext >= n || occupied[rNext * n + c] !== 0) {
      touchesExit[i] = 1;
    }
  }

  const layout: AudioSerpentineLayout = {
    size: n,
    headerRows,
    headerCols,
    stripRows,
    stripCols,
    isDown,
    touchesEnter,
    touchesExit,
  };
  audioSerpentineCache.set(version, layout);
  return layout;
}

export function applyAudioFormatInfo(
  rgbFloat: Float64Array,
  n: number,
  ecLevel: ECLevel,
  maskIdx = 0,
): void {
  const tmpPlane = new Uint8Array(n * n);
  placeFormatInfoPlane(tmpPlane, n, ecLevel, maskIdx, AUDIO_FORMAT_MASK, 1, 0);
  const [c1, c2] = formatInfoCoords(n);
  for (const [r, c] of [...c1, ...c2]) {
    const val = tmpPlane[r * n + c];
    const base = (r * n + c) * 3;
    rgbFloat[base] = val;
    rgbFloat[base + 1] = val;
    rgbFloat[base + 2] = val;
  }
}

const maskPatternCache = new Map<number, readonly Uint8Array[]>();

/**
 * Custom low-frequency 8 mask patterns defined in docs/mask_spec.md Section 5.
 */
export function maskPatterns(version: number): readonly Uint8Array[] {
  const cached = maskPatternCache.get(version);
  if (cached) return cached;
  const n = gridSize(version);
  const nn = n * n;
  const patterns: Uint8Array[] = Array.from({ length: 8 }, () => new Uint8Array(nn));
  patterns[1].fill(1);
  for (let r = 0; r < n; r++) {
    const r2 = (r / 2) | 0;
    const r3 = (r / 3) | 0;
    const r4 = (r / 4) | 0;
    const rowOff = r * n;
    for (let c = 0; c < n; c++) {
      const c2 = (c / 2) | 0;
      const c3 = (c / 3) | 0;
      const c4 = (c / 4) | 0;
      const idx = rowOff + c;
      patterns[2][idx] = ((r2 + c2) & 1) === 0 ? 1 : 0;
      patterns[3][idx] = (r2 + c3) % 2 === 0 ? 1 : 0;
      patterns[4][idx] = (r3 + c2) % 2 === 0 ? 1 : 0;
      patterns[5][idx] = ((r4 + c4) & 1) === 0 ? 1 : 0;
      patterns[6][idx] = (r2 & 1) === 0 ? 1 : 0;
      patterns[7][idx] = (c2 & 1) === 0 ? 1 : 0;
    }
  }
  maskPatternCache.set(version, patterns);
  return patterns;
}

export function placeFormatInfoPlane(
  plane: Uint8Array,
  n: number,
  ecLevel: ECLevel,
  maskIdx: number,
  formatMask = FORMAT_MASK,
  lightVal = 0,
  darkVal = 1,
): void {
  const code15 = encodeFormatBits(ecLevel, maskIdx, formatMask);
  const [copy1, copy2] = formatInfoCoords(n);
  for (let idx = 0; idx < 15; idx++) {
    const bit = (code15 >> (14 - idx)) & 1;
    const val = bit ? darkVal : lightVal;
    const [r1, c1] = copy1[idx];
    const [r2, c2] = copy2[idx];
    plane[r1 * n + c1] = val;
    plane[r2 * n + c2] = val;
  }
}

export function readFormatInfoSamples(
  cmy: Uint8Array,
  n: number,
): readonly [
  readonly [number, number],
  readonly [number, number],
  readonly [number, number],
] {
  const [copy1, copy2] = formatInfoCoords(n);
  const out: [number, number][] = [];
  for (let ch = 0; ch < 3; ch++) {
    let v1 = 0;
    let v2 = 0;
    for (let i = 0; i < 15; i++) {
      const [r1, c1] = copy1[i];
      const [r2, c2] = copy2[i];
      v1 = (v1 << 1) | (cmy[(r1 * n + c1) * 3 + ch] & 1);
      v2 = (v2 << 1) | (cmy[(r2 * n + c2) * 3 + ch] & 1);
    }
    out.push([v1, v2]);
  }
  return [out[0], out[1], out[2]];
}

export function readVersionInfoSamples(cmy: Uint8Array, n: number): number[] {
  const [copy1, copy2] = versionInfoCoords(n);
  const samples: number[] = [];
  for (let ch = 0; ch < 3; ch++) {
    let v1 = 0;
    let v2 = 0;
    for (let i = 0; i < 18; i++) {
      const [r1, c1] = copy1[i];
      const [r2, c2] = copy2[i];
      v1 |= (cmy[(r1 * n + c1) * 3 + ch] & 1) << i;
      v2 |= (cmy[(r2 * n + c2) * 3 + ch] & 1) << i;
    }
    samples.push(v1, v2);
  }
  return samples;
}

function countFalseFindersPlane(plane: Uint8Array, n: number): number {
  if (n < 11) return 0;
  let count = 0;
  for (let r = 0; r < n; r++) {
    const off = r * n;
    let win = 0;
    for (let c = 0; c < n; c++) {
      win = ((win << 1) | plane[off + c]) & 0x7ff;
      if (c >= 10 && (win === FF_PAT1 || win === FF_PAT2)) {
        count++;
      }
    }
  }
  for (let c = 0; c < n; c++) {
    let win = 0;
    for (let r = 0; r < n; r++) {
      win = ((win << 1) | plane[r * n + c]) & 0x7ff;
      if (r >= 10 && (win === FF_PAT1 || win === FF_PAT2)) {
        count++;
      }
    }
  }
  return count;
}

function singleChannelScore(
  plane: Uint8Array,
  ch: number,
  funcMask: Uint8Array,
  n: number,
  dataCount: number,
): number {
  let edgeFlips = 0;
  let longRuns = 0;
  let ones = 0;

  // Horizontal edges + horizontal long runs + ones count
  for (let r = 0; r < n; r++) {
    const rowOff = r * n;
    let runVal = 2;
    let runLen = 0;
    for (let c = 0; c < n; c++) {
      const idx = rowOff + c;
      if (funcMask[idx] === 0) {
        const val = plane[idx];
        ones += val;
        if (c + 1 < n && funcMask[idx + 1] === 0 && val !== plane[idx + 1]) {
          edgeFlips++;
        }
        if (val === runVal) {
          runLen++;
        } else {
          if (runLen >= 6 && runVal !== 2) longRuns += runLen - 5;
          runVal = val;
          runLen = 1;
        }
      } else {
        if (runLen >= 6 && runVal !== 2) longRuns += runLen - 5;
        runVal = 2;
        runLen = 0;
      }
    }
    if (runLen >= 6 && runVal !== 2) longRuns += runLen - 5;
  }

  // Vertical edges + vertical long runs
  for (let c = 0; c < n; c++) {
    let runVal = 2;
    let runLen = 0;
    for (let r = 0; r < n; r++) {
      const idx = r * n + c;
      if (funcMask[idx] === 0) {
        const val = plane[idx];
        if (r + 1 < n && funcMask[idx + n] === 0 && val !== plane[idx + n]) {
          edgeFlips++;
        }
        if (val === runVal) {
          runLen++;
        } else {
          if (runLen >= 6 && runVal !== 2) longRuns += runLen - 5;
          runVal = val;
          runLen = 1;
        }
      } else {
        if (runLen >= 6 && runVal !== 2) longRuns += runLen - 5;
        runVal = 2;
        runLen = 0;
      }
    }
    if (runLen >= 6 && runVal !== 2) longRuns += runLen - 5;
  }

  // Interior 1x1 isolated spikes matching layout.py lines 252-262
  let isolatedSpikes = 0;
  for (let r = 1; r < n - 1; r++) {
    const rowOff = r * n;
    for (let c = 1; c < n - 1; c++) {
      const idx = rowOff + c;
      if (funcMask[idx] !== 0) continue;
      const v = plane[idx];
      const diff4 =
        (v !== plane[idx - n] ? 1 : 0) +
        (v !== plane[idx + n] ? 1 : 0) +
        (v !== plane[idx - 1] ? 1 : 0) +
        (v !== plane[idx + 1] ? 1 : 0);
      if (diff4 >= 3) {
        isolatedSpikes += diff4 === 4 ? 3 : 1;
      }
    }
  }

  const balanceDev = Math.trunc(Math.abs(ones / dataCount - 0.5) * 1000);
  const lumaFf = ch === 1 ? countFalseFindersPlane(plane, n) : 0;

  return (
    CHANNEL_WEIGHTS[ch] * (edgeFlips + 3 * isolatedSpikes + 2 * longRuns) +
    10 * balanceDev +
    40 * lumaFf
  );
}

export function evaluateColorOpticalPenalty(
  cmy: Uint8Array,
  funcMask: Uint8Array,
  n: number,
): number {
  const planes = [new Uint8Array(n * n), new Uint8Array(n * n), new Uint8Array(n * n)];
  let dataCount = 0;
  for (let i = 0; i < n * n; i++) {
    if (funcMask[i] === 0) dataCount++;
    const base = i * 3;
    planes[0][i] = cmy[base];
    planes[1][i] = cmy[base + 1];
    planes[2][i] = cmy[base + 2];
  }

  let score = 0;
  for (let ch = 0; ch < 3; ch++) {
    score += singleChannelScore(planes[ch], ch, funcMask, n, dataCount);
  }

  let h3 = 0;
  let wy = 0;
  let bk = 0;
  const pc = planes[0];
  const pm = planes[1];
  const py = planes[2];

  const checkEdge = (a: number, b: number) => {
    const dc = pc[a] !== pc[b];
    const dm = pm[a] !== pm[b];
    const dy = py[a] !== py[b];
    if (dc && dm && dy) h3++;
    if (dy) {
      if (pc[a] === 0 && pc[b] === 0 && pm[a] === 0 && pm[b] === 0) wy++;
      if (pc[a] === 1 && pc[b] === 1 && pm[a] === 1 && pm[b] === 1) bk++;
    }
  };

  for (let r = 0; r < n; r++) {
    const rowOff = r * n;
    for (let c = 0; c < n; c++) {
      const idx = rowOff + c;
      if (funcMask[idx] !== 0) continue;
      if (c + 1 < n && funcMask[idx + 1] === 0) checkEdge(idx, idx + 1);
      if (r + 1 < n && funcMask[idx + n] === 0) checkEdge(idx, idx + n);
    }
  }

  return score + 4 * h3 + 4 * wy + 2 * bk;
}

const CMY_BITS_TO_CANON_IDX = new Uint8Array([0, 3, 2, 6, 1, 5, 4, 7]);

export interface ColorPilotSamples {
  readonly rows: Int32Array;
  readonly cols: Int32Array;
  readonly colorIdx: Uint8Array;
}

const colorPilotCache = new Map<number, ColorPilotSamples>();

export function colorPilotSamples(version: number): ColorPilotSamples {
  const cached = colorPilotCache.get(version);
  if (cached) return cached;

  const { cmy, funcMask, size: n } = buildBaseGrid(version, true);
  const refMask = new Uint8Array(n * n);

  for (const [top, left] of [
    [0, 0],
    [0, n - 7],
    [n - 7, 0],
  ] as const) {
    for (let r = top + 1; r < top + 6; r++) {
      for (let c = left + 1; c < left + 6; c++) refMask[r * n + c] = 1;
    }
  }
  for (let i = 8; i < n - 8; i++) {
    refMask[6 * n + i] = 1;
    refMask[i * n + 6] = 1;
  }
  for (const [cr, cc] of alignmentCenters(version)) {
    for (let r = cr - 2; r <= cr + 2; r++) {
      for (let c = cc - 2; c <= cc + 2; c++) refMask[r * n + c] = 1;
    }
  }
  refMask[(4 * version + 9) * n + 8] = 1;
  if (version >= 7) {
    const [v1, v2] = versionInfoCoords(n);
    for (const [r, c] of [...v1, ...v2]) refMask[r * n + c] = 1;
  }

  let count = 0;
  for (let i = 0; i < n * n; i++) {
    if (refMask[i] && funcMask[i]) count++;
  }
  const rows = new Int32Array(count);
  const cols = new Int32Array(count);
  const colorIdx = new Uint8Array(count);
  let p = 0;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const idx = r * n + c;
      if (refMask[idx] && funcMask[idx]) {
        const c3 = (cmy[idx * 3] << 2) | (cmy[idx * 3 + 1] << 1) | cmy[idx * 3 + 2];
        rows[p] = r;
        cols[p] = c;
        colorIdx[p] = CMY_BITS_TO_CANON_IDX[c3];
        p++;
      }
    }
  }
  const res: ColorPilotSamples = { rows, cols, colorIdx };
  colorPilotCache.set(version, res);
  return res;
}

const sRandomCache = new Map<string, { readonly txToSlot: Int32Array; readonly txChannels: Uint8Array }>();

export function sRandomInterleave3d(
  version: number,
  numTxPx: number,
): { readonly txToSlot: Int32Array; readonly txChannels: Uint8Array } {
  const key = `${version}-${numTxPx}`;
  const cached = sRandomCache.get(key);
  if (cached) return cached;

  const dataIdx = dataModuleIndices(version);
  if (numTxPx > dataIdx.length) {
    throw new Error(`numTxPx=${numTxPx} exceeds ${dataIdx.length} modules`);
  }
  const n = gridSize(version);
  const rowsL = new Int32Array(numTxPx);
  const colsL = new Int32Array(numTxPx);
  for (let i = 0; i < numTxPx; i++) {
    const cell = dataIdx[i];
    rowsL[i] = (cell / n) | 0;
    colsL[i] = cell % n;
  }

  const win = Math.min(6, Math.max(1, numTxPx >> 2));
  const minManh = Math.max(2, Math.min(8, n >> 2));
  const tries = numTxPx > 4000 ? 4 : 10;

  const chPerms: Int32Array[] = [];
  for (let ch = 0; ch < 3; ch++) {
    const seed = (0x494e5433 ^ (version << 8) ^ ch) >>> 0;
    const rng = new SplitMix32(seed);
    const perm = new Int32Array(numTxPx);
    for (let i = 0; i < numTxPx; i++) perm[i] = i;

    for (let i = 0; i < numTxPx; i++) {
      const rem = numTxPx - i;
      let j = i + rng.randbelow(rem);
      if (rem > 20) {
        const startK = Math.max(0, i - win);
        for (let t = 0; t < tries; t++) {
          const cand = perm[j];
          const rc = rowsL[cand];
          const cc = colsL[cand];
          let ok = true;
          for (let k = startK; k < i; k++) {
            const pk = perm[k];
            if (Math.abs(rc - rowsL[pk]) + Math.abs(cc - colsL[pk]) < minManh) {
              ok = false;
              break;
            }
          }
          if (ok) break;
          j = i + rng.randbelow(rem);
        }
      }
      const tmp = perm[i];
      perm[i] = perm[j];
      perm[j] = tmp;
    }
    chPerms.push(perm);
  }

  const nTx = numTxPx * 3;
  const txToSlot = new Int32Array(nTx);
  const txChannels = new Uint8Array(nTx);
  for (let ch = 0; ch < 3; ch++) {
    const pArr = chPerms[ch];
    for (let k = 0; k < numTxPx; k++) {
      txToSlot[k * 3 + ch] = pArr[k] * 3 + ch;
      txChannels[k * 3 + ch] = ch;
    }
  }
  const out = { txToSlot, txChannels };
  sRandomCache.set(key, out);
  return out;
}

export function placeUnifiedFormatInfo(
  cmy: Uint8Array,
  n: number,
  ecLevel: ECLevel,
  maskId: number,
): void {
  const c45 = encodeUnifiedFormat45(ecLevel, maskId);
  const [copy1, copy2] = formatInfoCoords(n);
  for (let idx = 0; idx < 15; idx++) {
    const [r1, c1] = copy1[idx];
    const [r2, c2] = copy2[idx];
    const b1 = (r1 * n + c1) * 3;
    const b2 = (r2 * n + c2) * 3;
    for (let ch = 0; ch < 3; ch++) {
      const val = Number((c45 >> BigInt(44 - (idx * 3 + ch))) & 1n);
      cmy[b1 + ch] = val;
      cmy[b2 + ch] = val;
    }
  }
}

export function readUnifiedFormatBinary(
  cmy: Uint8Array,
  n: number,
): { readonly copy1: bigint; readonly copy2: bigint } {
  const [copy1Coords, copy2Coords] = formatInfoCoords(n);
  let v1 = 0n;
  let v2 = 0n;
  for (const [r, c] of copy1Coords) {
    const b = (r * n + c) * 3;
    for (let ch = 0; ch < 3; ch++) v1 = (v1 << 1n) | BigInt(cmy[b + ch] & 1);
  }
  for (const [r, c] of copy2Coords) {
    const b = (r * n + c) * 3;
    for (let ch = 0; ch < 3; ch++) v2 = (v2 << 1n) | BigInt(cmy[b + ch] & 1);
  }
  return { copy1: v1, copy2: v2 };
}

export function readUnifiedFormatLlr(llrCmyGrid: Float64Array, n: number): Float64Array {
  const [copy1Coords, copy2Coords] = formatInfoCoords(n);
  const llr90 = new Float64Array(90);
  let pos = 0;
  for (const [r, c] of copy1Coords) {
    const b = (r * n + c) * 3;
    llr90[pos++] = llrCmyGrid[b];
    llr90[pos++] = llrCmyGrid[b + 1];
    llr90[pos++] = llrCmyGrid[b + 2];
  }
  for (const [r, c] of copy2Coords) {
    const b = (r * n + c) * 3;
    llr90[pos++] = llrCmyGrid[b];
    llr90[pos++] = llrCmyGrid[b + 1];
    llr90[pos++] = llrCmyGrid[b + 2];
  }
  return llr90;
}

const LF_TRIPLES: readonly (readonly [number, number, number])[] = [
  [0, 0, 0],
  [2, 3, 4],
  [3, 4, 2],
  [4, 2, 5],
  [5, 6, 7],
  [6, 7, 3],
  [7, 5, 6],
  [2, 6, 3],
  [3, 7, 4],
  [4, 5, 7],
  [5, 2, 6],
  [6, 3, 2],
  [7, 4, 5],
  [1, 2, 3],
  [2, 1, 4],
  [3, 4, 1],
];

const masks128Cache = new Map<number, Uint8Array>();

export function maskPatterns128(version: number): Uint8Array {
  const cached = masks128Cache.get(version);
  if (cached) return cached;

  const n = gridSize(version);
  const nn = n * n;
  const lfPats = maskPatterns(version);
  const tileH = (n + 1) >> 1;
  const tileW = (n + 1) >> 1;

  const bases = new Uint8Array(8 * nn * 3);
  const tileBits = new Uint8Array(tileH * tileW * 3);
  for (let sIdx = 0; sIdx < 8; sIdx++) {
    const seed = (0x4d534b32 ^ (version << 8) ^ sIdx) >>> 0;
    const rng = new SplitMix32(seed);
    for (let tr = 0; tr < tileH; tr++) {
      for (let tc = 0; tc < tileW; tc++) {
        const v = rng.nextU32();
        const tb = (tr * tileW + tc) * 3;
        tileBits[tb] = v & 1;
        tileBits[tb + 1] = (v >> 1) & 1;
        tileBits[tb + 2] = (v >> 2) & 1;
      }
    }
    const bOff = sIdx * nn * 3;
    for (let r = 0; r < n; r++) {
      const tr = r >> 1;
      for (let c = 0; c < n; c++) {
        const tc = c >> 1;
        const tb = (tr * tileW + tc) * 3;
        const dst = bOff + (r * n + c) * 3;
        bases[dst] = tileBits[tb];
        bases[dst + 1] = tileBits[tb + 1];
        bases[dst + 2] = tileBits[tb + 2];
      }
    }
  }

  // Packed (128 * nn) byte array storing (C<<2 | M<<1 | Y) bitmask codes cleanly (3x less memory & faster!)
  const out = new Uint8Array(128 * nn);
  for (let sIdx = 0; sIdx < 8; sIdx++) {
    const bOff = sIdx * nn * 3;
    for (let lIdx = 0; lIdx < 16; lIdx++) {
      const [mc, mm, my] = LF_TRIPLES[lIdx];
      const patC = lfPats[mc];
      const patM = lfPats[mm];
      const patY = lfPats[my];
      const mOff = (sIdx * 16 + lIdx) * nn;
      for (let i = 0; i < nn; i++) {
        const i3 = bOff + i * 3;
        const c = bases[i3] ^ patC[i];
        const m = bases[i3 + 1] ^ patM[i];
        const y = bases[i3 + 2] ^ patY[i];
        out[mOff + i] = (c << 2) | (m << 1) | y;
      }
    }
  }
  masks128Cache.set(version, out);
  return out;
}

export function selectBestMaskAndApply(
  baseCmy: Uint8Array,
  funcMask: Uint8Array,
  n: number,
  ecLevel: ECLevel,
  forcedMaskId: number | null = null,
): { readonly cmy: Uint8Array; readonly maskId: number } {
  const version = ((n - 21) >> 2) + 1;
  const pats128 = maskPatterns128(version);
  const nn = n * n;

  if (forcedMaskId !== null) {
    if (forcedMaskId < 0 || forcedMaskId > 127 || !Number.isInteger(forcedMaskId)) {
      throw new Error(`maskId must be in 0..127, got ${forcedMaskId}`);
    }
    const out = new Uint8Array(baseCmy);
    const mOff = forcedMaskId * nn;
    for (let i = 0; i < nn; i++) {
      if (funcMask[i] === 0) {
        const mc = pats128[mOff + i];
        const i3 = i * 3;
        out[i3] ^= (mc >> 2) & 1;
        out[i3 + 1] ^= (mc >> 1) & 1;
        out[i3 + 2] ^= mc & 1;
      }
    }
    placeUnifiedFormatInfo(out, n, ecLevel, forcedMaskId);
    return { cmy: out, maskId: forcedMaskId };
  }

  let dataCount = 0;
  for (let i = 0; i < nn; i++) {
    if (funcMask[i] === 0) dataCount++;
  }
  const dataIdx = new Int32Array(dataCount);
  const baseC = new Uint8Array(nn);
  let dp = 0;
  for (let i = 0; i < nn; i++) {
    const i3 = i * 3;
    baseC[i] = (baseCmy[i3] << 2) | (baseCmy[i3 + 1] << 1) | baseCmy[i3 + 2];
    if (funcMask[i] === 0) dataIdx[dp++] = i;
  }

  const edgeP1: number[] = [];
  const edgeP2: number[] = [];
  for (let r = 0; r < n; r++) {
    const ro = r * n;
    for (let c = 0; c < n; c++) {
      const idx = ro + c;
      if (funcMask[idx] === 0 && c + 1 < n && funcMask[idx + 1] === 0) {
        edgeP1.push(idx);
        edgeP2.push(idx + 1);
      }
    }
  }
  for (let r = 0; r < n - 1; r++) {
    const ro = r * n;
    for (let c = 0; c < n; c++) {
      const idx = ro + c;
      if (funcMask[idx] === 0 && funcMask[idx + n] === 0) {
        edgeP1.push(idx);
        edgeP2.push(idx + n);
      }
    }
  }
  const p1 = Int32Array.from(edgeP1);
  const p2 = Int32Array.from(edgeP2);
  const numEdges = p1.length;
  const idealCount = dataCount * 0.125;

  const scores = new Float64Array(128);
  const hist = new Int32Array(8);

  for (let m = 0; m < 128; m++) {
    const mOff = m * nn;
    hist.fill(0);
    for (let i = 0; i < dataCount; i++) {
      const cell = dataIdx[i];
      hist[baseC[cell] ^ pats128[mOff + cell]]++;
    }
    let sumSq = 0;
    for (let k = 0; k < 8; k++) {
      const d = hist[k] - idealCount;
      sumSq += d * d;
    }
    const histPen = Math.trunc(sumSq / 8.0);

    let h3 = 0;
    let h2 = 0;
    let wy = 0;
    let bk = 0;
    let mFlips = 0;
    for (let e = 0; e < numEdges; e++) {
      const a = p1[e];
      const b = p2[e];
      const c1 = baseC[a] ^ pats128[mOff + a];
      const c2 = baseC[b] ^ pats128[mOff + b];
      const xd = c1 ^ c2;
      if (xd === 7) h3++;
      else if (xd === 3 || xd === 5 || xd === 6) h2++;
      else if (xd === 1) {
        const bothCm = (c1 & c2) & 6;
        if (bothCm === 0) wy++;
        else if (bothCm === 6) bk++;
      }
      if ((xd >> 1) & 1) mFlips++;
    }
    scores[m] = 8 * h3 + 3 * h2 + 6 * wy + 3 * bk + mFlips + 2 * histPen;
  }

  // Stable sort indices ascending and refine top-16 with M-plane false finders & long runs
  const indices = Array.from({ length: 128 }, (_, i) => i).sort((a, b) =>
    scores[a] !== scores[b] ? scores[a] - scores[b] : a - b,
  );
  let bestScore = Infinity;
  let bestMaskId = 0;
  const mPlane = new Uint8Array(nn);

  for (let r = 0; r < 16; r++) {
    const m = indices[r];
    const mOff = m * nn;
    for (let i = 0; i < nn; i++) {
      const mBase = (baseC[i] >> 1) & 1;
      const mMask = funcMask[i] === 0 ? (pats128[mOff + i] >> 1) & 1 : 0;
      mPlane[i] = mBase ^ mMask;
    }
    const lumaFf = countFalseFindersPlane(mPlane, n);
    let longRuns = 0;
    // Count horizontal and vertical runs >= 6 inside data region identically to Python _long_runs_1d
    for (let row = 0; row < n; row++) {
      const ro = row * n;
      let runVal = 2;
      let runLen = 0;
      for (let col = 0; col < n; col++) {
        const idx = ro + col;
        const v = funcMask[idx] === 0 ? mPlane[idx] : 2;
        if (v === runVal) runLen++;
        else {
          if (runLen >= 6 && runVal !== 2) longRuns += runLen - 5;
          runVal = v;
          runLen = 1;
        }
      }
      if (runLen >= 6 && runVal !== 2) longRuns += runLen - 5;
    }
    for (let col = 0; col < n; col++) {
      let runVal = 2;
      let runLen = 0;
      for (let row = 0; row < n; row++) {
        const idx = row * n + col;
        const v = funcMask[idx] === 0 ? mPlane[idx] : 2;
        if (v === runVal) runLen++;
        else {
          if (runLen >= 6 && runVal !== 2) longRuns += runLen - 5;
          runVal = v;
          runLen = 1;
        }
      }
      if (runLen >= 6 && runVal !== 2) longRuns += runLen - 5;
    }
    const total = scores[m] + 40 * lumaFf + 8 * longRuns;
    if (total < bestScore) {
      bestScore = total;
      bestMaskId = m;
    }
  }

  const out = new Uint8Array(baseCmy);
  const bestOff = bestMaskId * nn;
  for (let i = 0; i < nn; i++) {
    if (funcMask[i] === 0) {
      const mc = pats128[bestOff + i];
      const i3 = i * 3;
      out[i3] ^= (mc >> 2) & 1;
      out[i3 + 1] ^= (mc >> 1) & 1;
      out[i3 + 2] ^= mc & 1;
    }
  }
  placeUnifiedFormatInfo(out, n, ecLevel, bestMaskId);
  return { cmy: out, maskId: bestMaskId };
}

export function packCodewordsToCmyBits(codewords: Uint8Array, numDataModules: number): Uint8Array {
  const neededBits = numDataModules * 3;
  if (codewords.length * 8 > neededBits) {
    throw new Error(`Codewords (${codewords.length * 8} bits) exceed ${neededBits} module bits`);
  }
  const out = new Uint8Array(neededBits);
  let bitIdx = 0;
  for (let i = 0; i < codewords.length; i++) {
    const b = codewords[i];
    for (let shift = 7; shift >= 0; shift--) {
      out[bitIdx++] = (b >> shift) & 1;
    }
  }
  return out;
}

export function unpackCmyBitsToCodewords(
  cmyBits: Uint8Array,
  totalCodewords: number,
): Uint8Array {
  const neededBits = totalCodewords * 8;
  if (cmyBits.length < neededBits) {
    throw new Error(`Not enough bits (${cmyBits.length}) for ${totalCodewords} codewords`);
  }
  const out = new Uint8Array(totalCodewords);
  for (let i = 0; i < totalCodewords; i++) {
    const base = i * 8;
    out[i] =
      (cmyBits[base] << 7) |
      (cmyBits[base + 1] << 6) |
      (cmyBits[base + 2] << 5) |
      (cmyBits[base + 3] << 4) |
      (cmyBits[base + 4] << 3) |
      (cmyBits[base + 5] << 2) |
      (cmyBits[base + 6] << 1) |
      cmyBits[base + 7];
  }
  return out;
}

export function selectBestMasksAndApply(
  baseCmy: Uint8Array,
  funcMask: Uint8Array,
  n: number,
  ecLevel: ECLevel,
  forcedMasks: readonly [number, number, number] | null = null,
): { readonly cmy: Uint8Array; readonly masks: readonly [number, number, number] } {
  const version = ((n - 21) >> 2) + 1;
  const patterns = maskPatterns(version);
  const nn = n * n;

  if (forcedMasks !== null) {
    const out = new Uint8Array(baseCmy);
    for (let ch = 0; ch < 3; ch++) {
      const m = forcedMasks[ch];
      const pat = patterns[m];
      const plane = new Uint8Array(nn);
      for (let i = 0; i < nn; i++) {
        plane[i] = baseCmy[i * 3 + ch] ^ (funcMask[i] === 0 ? pat[i] : 0);
      }
      placeFormatInfoPlane(plane, n, ecLevel, m);
      for (let i = 0; i < nn; i++) {
        out[i * 3 + ch] = plane[i];
      }
    }
    return { cmy: out, masks: forcedMasks };
  }

  let dataCount = 0;
  for (let i = 0; i < nn; i++) {
    if (funcMask[i] === 0) dataCount++;
  }

  // Collect all valid orthogonal edge index pairs (a, b) inside data region
  const edgeA: number[] = [];
  const edgeB: number[] = [];
  for (let r = 0; r < n; r++) {
    const rowOff = r * n;
    for (let c = 0; c < n; c++) {
      const idx = rowOff + c;
      if (funcMask[idx] !== 0) continue;
      if (c + 1 < n && funcMask[idx + 1] === 0) {
        edgeA.push(idx);
        edgeB.push(idx + 1);
      }
    }
  }
  for (let r = 0; r < n - 1; r++) {
    const rowOff = r * n;
    for (let c = 0; c < n; c++) {
      const idx = rowOff + c;
      if (funcMask[idx] === 0 && funcMask[idx + n] === 0) {
        edgeA.push(idx);
        edgeB.push(idx + n);
      }
    }
  }

  const numEdges = edgeA.length;
  const words = Math.ceil(numEdges / 32);

  const planes: Uint8Array[][] = [[], [], []];
  const chScores = [new Int32Array(8), new Int32Array(8), new Int32Array(8)];
  const dEdges: Uint32Array[][] = [[], [], []];
  const cZeroEdges: Uint32Array[] = [];
  const cOneEdges: Uint32Array[] = [];
  const mZeroEdges: Uint32Array[] = [];
  const mOneEdges: Uint32Array[] = [];

  for (let ch = 0; ch < 3; ch++) {
    for (let m = 0; m < 8; m++) {
      const pat = patterns[m];
      const cand = new Uint8Array(nn);
      for (let i = 0; i < nn; i++) {
        cand[i] = baseCmy[i * 3 + ch] ^ (funcMask[i] === 0 ? pat[i] : 0);
      }
      placeFormatInfoPlane(cand, n, ecLevel, m);
      planes[ch].push(cand);
      chScores[ch][m] = singleChannelScore(cand, ch, funcMask, n, dataCount);

      const de = new Uint32Array(words);
      const ze = ch < 2 ? new Uint32Array(words) : null;
      const oe = ch < 2 ? new Uint32Array(words) : null;

      for (let e = 0; e < numEdges; e++) {
        const va = cand[edgeA[e]];
        const vb = cand[edgeB[e]];
        const wIdx = e >> 5;
        const bit = 1 << (e & 31);
        if (va !== vb) de[wIdx] |= bit;
        if (ze !== null && va === 0 && vb === 0) ze[wIdx] |= bit;
        if (oe !== null && va === 1 && vb === 1) oe[wIdx] |= bit;
      }
      dEdges[ch].push(de);
      if (ch === 0) {
        cZeroEdges.push(ze!);
        cOneEdges.push(oe!);
      } else if (ch === 1) {
        mZeroEdges.push(ze!);
        mOneEdges.push(oe!);
      }
    }
  }

  const dcm = new Uint32Array(words);
  const cm00 = new Uint32Array(words);
  const cm11 = new Uint32Array(words);
  const dyList = dEdges[2];

  let bestScore = Number.MAX_SAFE_INTEGER;
  let bestMasks: [number, number, number] = [0, 0, 0];

  for (let mc = 0; mc < 8; mc++) {
    const dc = dEdges[0][mc];
    const cz = cZeroEdges[mc];
    const co = cOneEdges[mc];
    const scC = chScores[0][mc];
    for (let mm = 0; mm < 8; mm++) {
      const dm = dEdges[1][mm];
      const mz = mZeroEdges[mm];
      const mo = mOneEdges[mm];
      for (let w = 0; w < words; w++) {
        dcm[w] = dc[w] & dm[w];
        cm00[w] = cz[w] & mz[w];
        cm11[w] = co[w] & mo[w];
      }
      const scCm = scC + chScores[1][mm];
      for (let my = 0; my < 8; my++) {
        const dy = dyList[my];
        let h3 = 0;
        let wy = 0;
        let bk = 0;
        for (let w = 0; w < words; w++) {
          const dyw = dy[w];
          h3 += popcount32(dcm[w] & dyw);
          wy += popcount32(cm00[w] & dyw);
          bk += popcount32(cm11[w] & dyw);
        }
        const total = scCm + chScores[2][my] + 4 * h3 + 4 * wy + 2 * bk;
        if (total < bestScore) {
          bestScore = total;
          bestMasks = [mc, mm, my];
        }
      }
    }
  }

  const out = new Uint8Array(nn * 3);
  const pC = planes[0][bestMasks[0]];
  const pM = planes[1][bestMasks[1]];
  const pY = planes[2][bestMasks[2]];
  for (let i = 0; i < nn; i++) {
    const base = i * 3;
    out[base] = pC[i];
    out[base + 1] = pM[i];
    out[base + 2] = pY[i];
  }

  return { cmy: out, masks: bestMasks };
}
