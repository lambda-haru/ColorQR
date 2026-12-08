import {
  MIN_AUDIO_VERSION,
  audioPilotCoords,
  versionFromSize,
} from "./spec.ts";
import { DecodeError } from "./types.ts";

const INNER_WHITE_OFFSETS: readonly (readonly [number, number])[] = (() => {
  const offsets: [number, number][] = [];
  for (let dr = 1; dr <= 5; dr++) {
    for (let dc = 1; dc <= 5; dc++) {
      if (!(dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4)) {
        offsets.push([dr, dc]);
      }
    }
  }
  return offsets;
})();

const PILOT_G_PURE_IDX = [0, 1, 2, 3, 7, 6, 5, 4] as const;
const PILOT_R_GROUPS: readonly (readonly number[])[] = [
  [0, 4, 14],
  [8, 10, 11],
  [9, 12],
  [13, 15],
];
const PILOT_B_GROUPS: readonly (readonly number[])[] = [
  [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13],
  [8, 9, 14, 15],
];

type Vec3 = [number, number, number];

interface CornerWK {
  readonly tl: readonly [Vec3, Vec3];
  readonly tr: readonly [Vec3, Vec3];
  readonly bl: readonly [Vec3, Vec3];
}

function finderWhiteBlack(
  rgbGrid: Float64Array,
  n: number,
  top: number,
  left: number,
): readonly [Vec3, Vec3] {
  let br = 0;
  let bg = 0;
  let bb = 0;
  for (let dr = 2; dr <= 4; dr++) {
    for (let dc = 2; dc <= 4; dc++) {
      const src = ((top + dr) * n + (left + dc)) * 3;
      br += rgbGrid[src];
      bg += rgbGrid[src + 1];
      bb += rgbGrid[src + 2];
    }
  }

  let wr = 0;
  let wg = 0;
  let wb = 0;
  const wLen = INNER_WHITE_OFFSETS.length;
  for (let i = 0; i < wLen; i++) {
    const [dr, dc] = INNER_WHITE_OFFSETS[i];
    const src = ((top + dr) * n + (left + dc)) * 3;
    wr += rgbGrid[src];
    wg += rgbGrid[src + 1];
    wb += rgbGrid[src + 2];
  }
  return [
    [wr / wLen, wg / wLen, wb / wLen],
    [br / 9.0, bg / 9.0, bb / 9.0],
  ];
}

function alignmentWhiteBlack(
  rgbGrid: Float64Array,
  n: number,
  cr: number,
  cc: number,
): readonly [Vec3, Vec3] {
  let wr = 0;
  let wg = 0;
  let wb = 0;
  let br = 0;
  let bg = 0;
  let bb = 0;
  for (let dr = -2; dr <= 2; dr++) {
    for (let dc = -2; dc <= 2; dc++) {
      const dist = Math.max(Math.abs(dr), Math.abs(dc));
      const src = ((cr + dr) * n + (cc + dc)) * 3;
      if (dist === 1) {
        wr += rgbGrid[src];
        wg += rgbGrid[src + 1];
        wb += rgbGrid[src + 2];
      } else {
        br += rgbGrid[src];
        bg += rgbGrid[src + 1];
        bb += rgbGrid[src + 2];
      }
    }
  }
  return [
    [wr / 8.0, wg / 8.0, wb / 8.0],
    [br / 17.0, bg / 17.0, bb / 17.0],
  ];
}

function measureCornerWhiteBlack(rgbGrid: Float64Array, n: number): CornerWK {
  const tl = finderWhiteBlack(rgbGrid, n, 0, 0);
  const tr = finderWhiteBlack(rgbGrid, n, 0, n - 7);
  const bl = finderWhiteBlack(rgbGrid, n, n - 7, 0);

  let minVal = Infinity;
  let maxVal = -Infinity;
  let maxDiff = 0;
  for (const [w, k] of [tl, tr, bl]) {
    for (let ch = 0; ch < 3; ch++) {
      if (w[ch] < minVal) minVal = w[ch];
      if (k[ch] < minVal) minVal = k[ch];
      if (w[ch] > maxVal) maxVal = w[ch];
      if (k[ch] > maxVal) maxVal = k[ch];
      const d = Math.abs(w[ch] - k[ch]);
      if (d > maxDiff) maxDiff = d;
    }
  }
  if (maxVal - minVal <= 1e-6 || maxDiff <= 1e-6) {
    throw new DecodeError("Finder white/black patches have zero dynamic range");
  }
  return { tl, tr, bl };
}

export function binarizeGridWithCorners(rgbGrid: Float64Array, n: number): Uint8Array {
  const { tl, tr, bl } = measureCornerWhiteBlack(rgbGrid, n);
  const span = n - 7.0;
  const out = new Uint8Array(n * n * 3);

  for (let r = 0; r < n; r++) {
    const v = (r - 3.0) / span;
    for (let c = 0; c < n; c++) {
      const u = (c - 3.0) / span;
      const base = (r * n + c) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const w = tl[0][ch] + u * (tr[0][ch] - tl[0][ch]) + v * (bl[0][ch] - tl[0][ch]);
        const k = tl[1][ch] + u * (tr[1][ch] - tl[1][ch]) + v * (bl[1][ch] - tl[1][ch]);
        out[base + ch] = rgbGrid[base + ch] < 0.5 * (w + k) ? 1 : 0;
      }
    }
  }
  return out;
}

function normalizeWithCorners(
  rgbGrid: Float64Array,
  n: number,
  useBrAlignment: boolean,
): Float64Array {
  const { tl, tr, bl } = measureCornerWhiteBlack(rgbGrid, n);
  const span = n - 7.0;

  let useBilinear = false;
  const wBr: Vec3 = [0, 0, 0];
  const kBr: Vec3 = [0, 0, 0];

  if (useBrAlignment && n >= 25) {
    const [wBrRaw, kBrRaw] = alignmentWhiteBlack(rgbGrid, n, n - 7, n - 7);
    const tlSpan = Math.min(tl[0][0] - tl[1][0], tl[0][1] - tl[1][1], tl[0][2] - tl[1][2]);
    const brSpan = Math.min(
      wBrRaw[0] - kBrRaw[0],
      wBrRaw[1] - kBrRaw[1],
      wBrRaw[2] - kBrRaw[2],
    );
    if (tlSpan > 1.0 && brSpan > 0.35 * tlSpan) {
      const uA = (n - 9.5) / span;
      const scaleA = 1.0 / Math.max(0.2, uA * uA);
      for (let ch = 0; ch < 3; ch++) {
        const wAffA = tl[0][ch] + uA * (tr[0][ch] - tl[0][ch] + (bl[0][ch] - tl[0][ch]));
        const kAffA = tl[1][ch] + uA * (tr[1][ch] - tl[1][ch] + (bl[1][ch] - tl[1][ch]));
        wBr[ch] = tr[0][ch] + bl[0][ch] - tl[0][ch] + (wBrRaw[ch] - wAffA) * scaleA;
        kBr[ch] = tr[1][ch] + bl[1][ch] - tl[1][ch] + (kBrRaw[ch] - kAffA) * scaleA;
      }
      useBilinear = true;
    }
  }

  const norm = new Float64Array(n * n * 3);
  for (let r = 0; r < n; r++) {
    const v = (r - 3.0) / span;
    const v0 = 1.0 - v;
    for (let c = 0; c < n; c++) {
      const u = (c - 3.0) / span;
      const u0 = 1.0 - u;
      const base = (r * n + c) * 3;
      for (let ch = 0; ch < 3; ch++) {
        let wVal: number;
        let kVal: number;
        if (useBilinear) {
          wVal =
            u0 * v0 * tl[0][ch] +
            u * v0 * tr[0][ch] +
            u0 * v * bl[0][ch] +
            u * v * wBr[ch];
          kVal =
            u0 * v0 * tl[1][ch] +
            u * v0 * tr[1][ch] +
            u0 * v * bl[1][ch] +
            u * v * kBr[ch];
        } else {
          wVal = tl[0][ch] + u * (tr[0][ch] - tl[0][ch]) + v * (bl[0][ch] - tl[0][ch]);
          kVal = tl[1][ch] + u * (tr[1][ch] - tl[1][ch]) + v * (bl[1][ch] - tl[1][ch]);
        }
        const diff = wVal - kVal;
        const denom = Math.abs(diff) > 1e-3 ? diff : 1.0;
        norm[base + ch] = (rgbGrid[base + ch] - kVal) / denom;
      }
    }
  }
  return norm;
}

function estimatePsfAlpha(norm: Float64Array, n: number): number {
  const hi = Math.min(n - 8, 22);
  if (hi <= 9) return 0;
  let darkSum = 0;
  let darkCnt = 0;
  let lightSum = 0;
  let lightCnt = 0;
  for (let i = 8; i < hi; i++) {
    const bh = (6 * n + i) * 3;
    const bv = (i * n + 6) * 3;
    const vh = (norm[bh] + norm[bh + 1] + norm[bh + 2]) / 3.0;
    const vv = (norm[bv] + norm[bv + 1] + norm[bv + 2]) / 3.0;
    if ((i & 1) === 0) {
      darkSum += vh + vv;
      darkCnt += 2;
    } else {
      lightSum += vh + vv;
      lightCnt += 2;
    }
  }
  const swing = lightSum / lightCnt - darkSum / darkCnt;
  if (swing >= 0.94) return 0;
  return Math.max(0.0, Math.min(0.24, (0.98 - swing) * 0.42));
}

function applyDeblur(norm: Float64Array, n: number, alpha: number): Float64Array {
  if (alpha <= 0.02) return norm;
  const out = new Float64Array(n * n * 3);
  for (let r = 0; r < n; r++) {
    const rUp = Math.max(0, r - 1);
    const rDn = Math.min(n - 1, r + 1);
    for (let c = 0; c < n; c++) {
      const cLt = Math.max(0, c - 1);
      const cRt = Math.min(n - 1, c + 1);
      const b0 = (r * n + c) * 3;
      const bu = (rUp * n + c) * 3;
      const bd = (rDn * n + c) * 3;
      const bl = (r * n + cLt) * 3;
      const br = (r * n + cRt) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const cur = norm[b0 + ch];
        const m4 = 0.25 * (norm[bu + ch] + norm[bd + ch] + norm[bl + ch] + norm[br + ch]);
        out[b0 + ch] = cur + alpha * (cur - m4);
      }
    }
  }
  return out;
}

function extractAveragedPilots(
  norm: Float64Array,
  n: number,
  version: number,
): Float64Array {
  const [tl, tr, bl] = audioPilotCoords(version);
  const accum = new Float64Array(16 * 3);
  for (const corner of [tl, tr, bl]) {
    for (let idx = 0; idx < 16; idx++) {
      const [r, c] = corner[idx];
      const src = (r * n + c) * 3;
      const dst = idx * 3;
      accum[dst] += norm[src];
      accum[dst + 1] += norm[src + 1];
      accum[dst + 2] += norm[src + 2];
    }
  }
  for (let i = 0; i < accum.length; i++) accum[i] /= 3.0;
  return accum;
}

function solveCrosstalkUnmix(pilots: Float64Array): {
  readonly invM: Float64Array;
  readonly kOff: Vec3;
} {
  const identity = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const zeroOff: Vec3 = [0, 0, 0];

  const k0 = pilots[0];
  const k1 = pilots[1];
  const k2 = pilots[2];

  // columns: vR (idx 13), vG (idx 4), vB (idx 14)
  const a00 = pilots[13 * 3] - k0;
  const a10 = pilots[13 * 3 + 1] - k1;
  const a20 = pilots[13 * 3 + 2] - k2;

  const a01 = pilots[4 * 3] - k0;
  const a11 = pilots[4 * 3 + 1] - k1;
  const a21 = pilots[4 * 3 + 2] - k2;

  const a02 = pilots[14 * 3] - k0;
  const a12 = pilots[14 * 3 + 1] - k1;
  const a22 = pilots[14 * 3 + 2] - k2;

  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;
  const det = a00 * c00 + a01 * c01 + a02 * c02;

  if (!Number.isFinite(det) || Math.abs(det) < 0.05) {
    return { invM: identity, kOff: zeroOff };
  }

  const c10 = -(a01 * a22 - a02 * a21);
  const c11 = a00 * a22 - a02 * a20;
  const c12 = -(a00 * a21 - a01 * a20);
  const c20 = a01 * a12 - a02 * a11;
  const c21 = -(a00 * a12 - a02 * a10);
  const c22 = a00 * a11 - a01 * a10;

  const invDet = 1.0 / det;
  const invM = new Float64Array([
    c00 * invDet, c10 * invDet, c20 * invDet,
    c01 * invDet, c11 * invDet, c21 * invDet,
    c02 * invDet, c12 * invDet, c22 * invDet,
  ]);

  let maxEntry = 0;
  for (let i = 0; i < 9; i++) {
    const av = Math.abs(invM[i]);
    if (!Number.isFinite(av)) return { invM: identity, kOff: zeroOff };
    if (av > maxEntry) maxEntry = av;
  }
  if (maxEntry > 8.0) {
    return { invM: identity, kOff: zeroOff };
  }

  return { invM, kOff: [k0, k1, k2] };
}

function enforceMonotoneCentroids(vals: number[], canonical: number[]): Float64Array {
  const k = canonical.length;
  const out = vals.slice();
  if (out[k - 1] - out[0] < 0.20) {
    return Float64Array.from(canonical);
  }
  const span = out[k - 1] - out[0];
  const minEps = 0.002 * span;
  for (let i = 1; i < k; i++) {
    if (out[i] < out[i - 1] + minEps) {
      out[i] = out[i - 1] + minEps;
    }
  }
  return Float64Array.from(out);
}

function fitPilotLuts(unmixedPilots: Float64Array): {
  readonly rLut: Float64Array;
  readonly gLut: Float64Array;
  readonly bLut: Float64Array;
} {
  const rRaw = PILOT_R_GROUPS.map((grp) => {
    let s = 0;
    for (const idx of grp) s += unmixedPilots[idx * 3];
    return s / grp.length;
  });
  const gRaw = PILOT_G_PURE_IDX.map((idx) => unmixedPilots[idx * 3 + 1]);
  const bRaw = PILOT_B_GROUPS.map((grp) => {
    let s = 0;
    for (const idx of grp) s += unmixedPilots[idx * 3 + 2];
    return s / grp.length;
  });

  return {
    rLut: enforceMonotoneCentroids(rRaw, [0, 1 / 3, 2 / 3, 1]),
    gLut: enforceMonotoneCentroids(gRaw, Array.from({ length: 8 }, (_, i) => i / 7)),
    bLut: enforceMonotoneCentroids(bRaw, [0, 1]),
  };
}

function nearestLutIndex(val: number, lut: Float64Array): number {
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let k = 0; k < lut.length; k++) {
    const d = Math.abs(val - lut[k]);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = k;
    }
  }
  return bestIdx;
}

export interface FloatCalibrationOptions {
  readonly deblur?: boolean;
  readonly useBrAlignment?: boolean;
  readonly usePilotLut?: boolean;
}

export function calibrateRgbGridToAudioLevels(
  rgbGrid: Float64Array,
  n: number,
  options: FloatCalibrationOptions = {},
): Uint8Array {
  if (rgbGrid.length !== n * n * 3) {
    throw new DecodeError(`Expected ${n * n * 3} RGB values, got ${rgbGrid.length}`);
  }
  let version: number;
  try {
    version = versionFromSize(n);
  } catch (err) {
    throw new DecodeError((err as Error).message);
  }
  if (version < MIN_AUDIO_VERSION) {
    throw new DecodeError(
      `Audio ColorQR requires version >= ${MIN_AUDIO_VERSION}, got V${version}`,
    );
  }

  const deblur = options.deblur ?? true;
  const useBrAlignment = options.useBrAlignment ?? true;
  const usePilotLut = options.usePilotLut ?? true;

  let norm = normalizeWithCorners(rgbGrid, n, useBrAlignment);
  if (deblur) {
    const alpha = estimatePsfAlpha(norm, n);
    norm = applyDeblur(norm, n, alpha);
  }

  const nn = n * n;
  let invM: Float64Array = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  let kOff: Vec3 = [0, 0, 0];
  let rLut: Float64Array = Float64Array.from([0, 1 / 3, 2 / 3, 1]);
  let gLut: Float64Array = Float64Array.from(Array.from({ length: 8 }, (_, i) => i / 7));
  let bLut: Float64Array = Float64Array.from([0, 1]);

  if (usePilotLut) {
    const pilots = extractAveragedPilots(norm, n, version);
    const solved = solveCrosstalkUnmix(pilots);
    invM = solved.invM;
    kOff = solved.kOff;

    const unmixedPilots = new Float64Array(16 * 3);
    for (let i = 0; i < 16; i++) {
      const base = i * 3;
      const dx = pilots[base] - kOff[0];
      const dy = pilots[base + 1] - kOff[1];
      const dz = pilots[base + 2] - kOff[2];
      unmixedPilots[base] = invM[0] * dx + invM[1] * dy + invM[2] * dz;
      unmixedPilots[base + 1] = invM[3] * dx + invM[4] * dy + invM[5] * dz;
      unmixedPilots[base + 2] = invM[6] * dx + invM[7] * dy + invM[8] * dz;
    }
    const luts = fitPilotLuts(unmixedPilots);
    rLut = luts.rLut;
    gLut = luts.gLut;
    bLut = luts.bLut;
  }

  const outLevels = new Uint8Array(nn * 3);
  for (let i = 0; i < nn; i++) {
    const base = i * 3;
    const dx = norm[base] - kOff[0];
    const dy = norm[base + 1] - kOff[1];
    const dz = norm[base + 2] - kOff[2];
    const ur = invM[0] * dx + invM[1] * dy + invM[2] * dz;
    const ug = invM[3] * dx + invM[4] * dy + invM[5] * dz;
    const ub = invM[6] * dx + invM[7] * dy + invM[8] * dz;

    outLevels[base] = nearestLutIndex(ur, rLut);
    outLevels[base + 1] = nearestLutIndex(ug, gLut);
    outLevels[base + 2] = nearestLutIndex(ub, bLut);
  }

  return outLevels;
}
