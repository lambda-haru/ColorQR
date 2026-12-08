import {
  AUDIO_FORMAT_MASK,
  FORMAT_MASK,
  encodeFormatBits,
  encodeVersionBits,
  formatInfoCoords,
  versionInfoCoords,
} from "./formatInfo.ts";
import {
  AUDIO_CHANNEL_LEVELS,
  AUDIO_PILOT_FLOAT_RGB,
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

function drawAlignment(
  cmy: Uint8Array,
  funcMask: Uint8Array,
  n: number,
  cr: number,
  cc: number,
): void {
  for (let dr = -2; dr <= 2; dr++) {
    for (let dc = -2; dc <= 2; dc++) {
      const dist = Math.max(Math.abs(dr), Math.abs(dc));
      const val = dist === 0 || dist === 2 ? 1 : 0;
      const idx = ((cr + dr) * n + (cc + dc)) * 3;
      cmy[idx] = val;
      cmy[idx + 1] = val;
      cmy[idx + 2] = val;
      funcMask[(cr + dr) * n + (cc + dc)] = 1;
    }
  }
}

export function buildBaseGrid(version: number): {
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
    drawAlignment(cmy, funcMask, n, cr, cc);
  }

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
  const { cmy, funcMask, size: n } = buildBaseGrid(version);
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

const audioDataCoordCache = new Map<number, Int32Array>();

export function audioDataModuleIndices(version: number): Int32Array {
  const cached = audioDataCoordCache.get(version);
  if (cached) return cached;
  const { funcMask, size: n } = buildAudioBaseGrid(version);
  const arr = zigzagIndicesFromFuncMask(funcMask, n);
  audioDataCoordCache.set(version, arr);
  return arr;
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

export function packCodewordsToCmyBits(
  codewords: Uint8Array,
  numDataModules: number,
): Uint8Array {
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

const AUDIO_LEVEL_SCALES: readonly [number, number, number] = [7, 3, 21];

export function packCodewordsToAudioLevels(
  codewords: Uint8Array,
  numAudioModules: number,
): Uint8Array {
  const needed = numAudioModules * 6;
  if (codewords.length * 8 > needed) {
    throw new Error(`Codewords (${codewords.length * 8} bits) exceed ${needed} audio module bits`);
  }
  const levels = new Uint8Array(numAudioModules * 3);
  const totalBits = codewords.length * 8;
  const getBit = (idx: number): number => {
    if (idx >= totalBits) return 0;
    return (codewords[idx >> 3] >> (7 - (idx & 7))) & 1;
  };

  for (let i = 0; i < numAudioModules; i++) {
    const b0 = getBit(i * 6);
    const b1 = getBit(i * 6 + 1);
    const b2 = getBit(i * 6 + 2);
    const b3 = getBit(i * 6 + 3);
    const b4 = getBit(i * 6 + 4);
    const b5 = getBit(i * 6 + 5);

    const rLvl = (b0 << 1) | (b0 ^ b1);
    const gB2 = b2;
    const gB1 = gB2 ^ b3;
    const gB0 = gB1 ^ b4;
    const gLvl = (gB2 << 2) | (gB1 << 1) | gB0;
    const dst = i * 3;
    levels[dst] = rLvl;
    levels[dst + 1] = gLvl;
    levels[dst + 2] = b5;
  }
  return levels;
}

export function unpackAudioLevelsToCodewords(
  levels: Uint8Array,
  totalCodewords: number,
): Uint8Array {
  const numModules = (levels.length / 3) | 0;
  const neededBits = totalCodewords * 8;
  if (numModules * 6 < neededBits) {
    throw new Error(`Not enough audio bits (${numModules * 6}) for ${totalCodewords} codewords`);
  }
  const out = new Uint8Array(totalCodewords);
  let bitPos = 0;
  const writeBit = (b: number) => {
    if (bitPos >= neededBits) return;
    if (b) {
      out[bitPos >> 3] |= 1 << (7 - (bitPos & 7));
    }
    bitPos++;
  };

  for (let i = 0; i < numModules && bitPos < neededBits; i++) {
    const base = i * 3;
    const rLvl = levels[base] & 3;
    const gLvl = levels[base + 1] & 7;
    const bLvl = levels[base + 2] & 1;

    const rGray = rLvl ^ (rLvl >> 1);
    const gGray = gLvl ^ (gLvl >> 1);

    writeBit((rGray >> 1) & 1);
    writeBit(rGray & 1);
    writeBit((gGray >> 2) & 1);
    writeBit((gGray >> 1) & 1);
    writeBit(gGray & 1);
    writeBit(bLvl);
  }
  return out;
}

function audioChannelOpticalScore(
  levelPlane: Uint8Array,
  ch: number,
  numLevels: number,
  funcMask: Uint8Array,
  n: number,
): number {
  const maxLvl = numLevels - 1;
  let diffSum = 0;
  let dataCount = 0;
  let sumLvl = 0;

  for (let r = 0; r < n; r++) {
    const rowOff = r * n;
    for (let c = 0; c < n; c++) {
      const idx = rowOff + c;
      if (funcMask[idx] === 0) {
        const val = levelPlane[idx];
        dataCount++;
        sumLvl += val;
        if (c + 1 < n && funcMask[idx + 1] === 0) {
          diffSum += Math.abs(val - levelPlane[idx + 1]);
        }
        if (r + 1 < n && funcMask[idx + n] === 0) {
          diffSum += Math.abs(val - levelPlane[idx + n]);
        }
      }
    }
  }

  const edgeCost = diffSum * AUDIO_LEVEL_SCALES[ch] * CHANNEL_WEIGHTS[ch];
  const balanceDev = Math.floor(
    (Math.abs(2 * sumLvl - maxLvl * dataCount) * 1000) / (2 * maxLvl * dataCount),
  );
  let lumaFf = 0;
  if (ch === 1) {
    const half = numLevels >> 1;
    const darkBin = new Uint8Array(n * n);
    for (let i = 0; i < n * n; i++) {
      darkBin[i] = levelPlane[i] < half ? 1 : 0;
    }
    lumaFf = countFalseFindersPlane(darkBin, n);
  }
  return edgeCost + 10 * balanceDev + 40 * lumaFf;
}

export function selectBestAudioMasksAndApply(
  baseRgbFloat: Float64Array,
  baseLevels: Uint8Array,
  funcMask: Uint8Array,
  n: number,
  ecLevel: ECLevel,
  forcedMasks: readonly [number, number, number] | null = null,
): { readonly rgbFloat: Float32Array; readonly masks: readonly [number, number, number] } {
  const version = ((n - 21) >> 2) + 1;
  const patterns = maskPatterns(version);
  const nn = n * n;

  const fmtMask = new Uint8Array(nn);
  const [c1, c2] = formatInfoCoords(n);
  for (const [r, c] of c1) fmtMask[r * n + c] = 1;
  for (const [r, c] of c2) fmtMask[r * n + c] = 1;

  const outFloat = new Float32Array(nn * 3);
  for (let i = 0; i < outFloat.length; i++) outFloat[i] = baseRgbFloat[i];

  const chosen: [number, number, number] = [0, 0, 0];

  for (let ch = 0; ch < 3; ch++) {
    const numLevels = AUDIO_CHANNEL_LEVELS[ch];
    const maxLvl = numLevels - 1;

    const buildCand = (m: number): Uint8Array => {
      const cand = new Uint8Array(nn);
      const pat = patterns[m];
      for (let i = 0; i < nn; i++) {
        const v = baseLevels[i * 3 + ch];
        cand[i] = funcMask[i] === 0 && pat[i] === 1 ? maxLvl - v : v;
      }
      placeFormatInfoPlane(cand, n, ecLevel, m, AUDIO_FORMAT_MASK, maxLvl, 0);
      return cand;
    };

    let bestM = 0;
    if (forcedMasks !== null) {
      bestM = forcedMasks[ch];
    } else {
      let bestScore = Number.MAX_SAFE_INTEGER;
      for (let m = 0; m < 8; m++) {
        const cand = buildCand(m);
        const sc = audioChannelOpticalScore(cand, ch, numLevels, funcMask, n);
        if (sc < bestScore) {
          bestScore = sc;
          bestM = m;
        }
      }
    }

    chosen[ch] = bestM;
    const finalLvl = buildCand(bestM);
    for (let i = 0; i < nn; i++) {
      if (funcMask[i] === 0 || fmtMask[i] === 1) {
        outFloat[i * 3 + ch] = finalLvl[i] / maxLvl;
      }
    }
  }

  return { rgbFloat: outFloat, masks: chosen };
}
