import { formatInfoCoords } from "./formatInfo.ts";
import { buildBaseGrid, colorPilotSamples } from "./layout.ts";
import {
  CANONICAL_CMY,
  CANONICAL_RGB,
  versionFromSize,
} from "./spec.ts";
import { DecodeError } from "./types.ts";

export type CalibrationMode =
  | "kmeans-lab"
  | "wb-channel"
  | "kmeans-rgb"
  | "kmeans-lab-chroma"
  | "norm-lab"
  | "kmeans-lab-global";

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

const ALIGN_WHITE_CROSS: readonly (readonly [number, number])[] = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
];
const ALIGN_BLACK_CROSS: readonly (readonly [number, number])[] = [
  [0, 0],
  [-2, 0],
  [2, 0],
  [0, -2],
  [0, 2],
];

function srgbToLinear(u255: number): number {
  const s = Math.max(0, Math.min(255, u255)) / 255.0;
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

function labF(t: number): number {
  return t > 0.008856451679035631 ? Math.cbrt(t) : 7.787037037037037 * t + 16.0 / 116.0;
}

export function rgbToLab(
  r255: number,
  g255: number,
  b255: number,
): [number, number, number] {
  const r = srgbToLinear(r255);
  const g = srgbToLinear(g255);
  const b = srgbToLinear(b255);

  const x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
  const y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b;
  const z = (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883;

  const fx = labF(x);
  const fy = labF(y);
  const fz = labF(z);
  return [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)];
}

export interface CalibratedGridLLR {
  readonly logp8: Float64Array;
  readonly llrCmy: Float64Array;
  readonly cmyHard: Uint8Array;
  readonly centroids: Float64Array;
  readonly varRgb: readonly [number, number, number];
}

export interface CalibrateOptions {
  readonly spatialInterpolation?: boolean;
  readonly deblurPsf?: boolean;
  readonly extraRefCoords?: {
    readonly rows: Int32Array;
    readonly cols: Int32Array;
    readonly colorIdx: Uint8Array;
  } | null;
}

type Vec3 = [number, number, number];

interface Corner4WhiteBlack {
  readonly wTl: Vec3;
  readonly kTl: Vec3;
  readonly wTr: Vec3;
  readonly kTr: Vec3;
  readonly wBl: Vec3;
  readonly kBl: Vec3;
  readonly wBr: Vec3 | null;
  readonly kBr: Vec3 | null;
}

function meanOffsets(
  rgbGrid: Float64Array,
  n: number,
  r0: number,
  c0: number,
  offsets: readonly (readonly [number, number])[],
): Vec3 {
  let sr = 0;
  let sg = 0;
  let sb = 0;
  for (const [dr, dc] of offsets) {
    const idx = ((r0 + dr) * n + (c0 + dc)) * 3;
    sr += rgbGrid[idx];
    sg += rgbGrid[idx + 1];
    sb += rgbGrid[idx + 2];
  }
  const inv = 1.0 / offsets.length;
  return [sr * inv, sg * inv, sb * inv];
}

function finderWhiteBlack(
  rgbGrid: Float64Array,
  n: number,
  top: number,
  left: number,
): [Vec3, Vec3] {
  const white = meanOffsets(rgbGrid, n, top, left, INNER_WHITE_OFFSETS);
  let br = 0;
  let bg = 0;
  let bb = 0;
  for (let dr = 2; dr <= 4; dr++) {
    for (let dc = 2; dc <= 4; dc++) {
      const idx = ((top + dr) * n + (left + dc)) * 3;
      br += rgbGrid[idx];
      bg += rgbGrid[idx + 1];
      bb += rgbGrid[idx + 2];
    }
  }
  const inv = 1.0 / 9.0;
  return [white, [br * inv, bg * inv, bb * inv]];
}

function measure4CornerWhiteBlack(
  rgbGrid: Float64Array,
  n: number,
  version: number,
): Corner4WhiteBlack {
  const [wTl, kTl] = finderWhiteBlack(rgbGrid, n, 0, 0);
  const [wTr, kTr] = finderWhiteBlack(rgbGrid, n, 0, n - 7);
  const [wBl, kBl] = finderWhiteBlack(rgbGrid, n, n - 7, 0);

  let minV = Infinity;
  let maxV = -Infinity;
  let maxDiff = 0;
  let minRefPosDiff = Infinity;
  for (const [w, k] of [
    [wTl, kTl],
    [wTr, kTr],
    [wBl, kBl],
  ] as const) {
    for (let ch = 0; ch < 3; ch++) {
      minV = Math.min(minV, w[ch], k[ch]);
      maxV = Math.max(maxV, w[ch], k[ch]);
      const d = w[ch] - k[ch];
      maxDiff = Math.max(maxDiff, Math.abs(d));
      minRefPosDiff = Math.min(minRefPosDiff, Math.max(0.0, d));
    }
  }
  if (maxV - minV <= 1e-6 || maxDiff <= 1e-6) {
    throw new DecodeError("Finder white/black patches have zero dynamic range");
  }

  let wBr: Vec3 | null = null;
  let kBr: Vec3 | null = null;
  if (version >= 2) {
    const cr = n - 7;
    const candW = meanOffsets(rgbGrid, n, cr, cr, ALIGN_WHITE_CROSS);
    const candK = meanOffsets(rgbGrid, n, cr, cr, ALIGN_BLACK_CROSS);
    const minBr = Math.min(candW[0] - candK[0], candW[1] - candK[1], candW[2] - candK[2]);
    if (minBr >= 0.12 * Math.max(1e-3, minRefPosDiff)) {
      wBr = candW;
      kBr = candK;
    }
  }
  return { wTl, kTl, wTr, kTr, wBl, kBl, wBr, kBr };
}

function normalizeRgbGrid(
  rgbGrid: Float64Array,
  n: number,
  corners: Corner4WhiteBlack,
  spatialInterpolation: boolean,
): Float64Array {
  const { wTl, kTl, wTr, kTr, wBl, kBl, wBr, kBr } = corners;
  const out = new Float64Array(n * n * 3);

  if (!spatialInterpolation) {
    const wAvg: Vec3 = [
      (wTl[0] + wTr[0] + wBl[0]) / 3,
      (wTl[1] + wTr[1] + wBl[1]) / 3,
      (wTl[2] + wTr[2] + wBl[2]) / 3,
    ];
    const kAvg: Vec3 = [
      (kTl[0] + kTr[0] + kBl[0]) / 3,
      (kTl[1] + kTr[1] + kBl[1]) / 3,
      (kTl[2] + kTr[2] + kBl[2]) / 3,
    ];
    for (let i = 0; i < n * n; i++) {
      const b = i * 3;
      for (let ch = 0; ch < 3; ch++) {
        const span = wAvg[ch] - kAvg[ch];
        const safe = Math.abs(span) > 1e-3 ? span : 1.0;
        out[b + ch] = (255.0 * (rgbGrid[b + ch] - kAvg[ch])) / safe;
      }
    }
    return out;
  }

  const span = n - 7.0;
  const uBr = (n - 7.0 - 3.0) / span;
  const invUBr = 1.0 / Math.max(uBr, 1e-3);

  for (let r = 0; r < n; r++) {
    const vRaw = (r - 3.0) / span;
    for (let c = 0; c < n; c++) {
      const uRaw = (c - 3.0) / span;
      const uv = uRaw * invUBr * (vRaw * invUBr);
      const base = (r * n + c) * 3;
      for (let ch = 0; ch < 3; ch++) {
        let wLoc = wTl[ch] + uRaw * (wTr[ch] - wTl[ch]) + vRaw * (wBl[ch] - wTl[ch]);
        let kLoc = kTl[ch] + uRaw * (kTr[ch] - kTl[ch]) + vRaw * (kBl[ch] - kTl[ch]);
        if (wBr !== null && kBr !== null) {
          const wPred = wTl[ch] + uBr * (wTr[ch] - wTl[ch]) + uBr * (wBl[ch] - wTl[ch]);
          const kPred = kTl[ch] + uBr * (kTr[ch] - kTl[ch]) + uBr * (kBl[ch] - kTl[ch]);
          wLoc += uv * (wBr[ch] - wPred);
          kLoc += uv * (kBr[ch] - kPred);
        }
        const sp = wLoc - kLoc;
        const safe = Math.abs(sp) > 1e-3 ? sp : 1.0;
        out[base + ch] = (255.0 * (rgbGrid[base + ch] - kLoc)) / safe;
      }
    }
  }
  return out;
}

function solveLinearSystem(aIn: Float64Array, bIn: Float64Array, dim: number): Float64Array | null {
  const a = new Float64Array(aIn);
  const b = new Float64Array(bIn);
  for (let col = 0; col < dim; col++) {
    let piv = col;
    let maxAbs = Math.abs(a[col * dim + col]);
    for (let row = col + 1; row < dim; row++) {
      const v = Math.abs(a[row * dim + col]);
      if (v > maxAbs) {
        maxAbs = v;
        piv = row;
      }
    }
    if (maxAbs < 1e-12) return null;
    if (piv !== col) {
      for (let k = col; k < dim; k++) {
        const tmp = a[col * dim + k];
        a[col * dim + k] = a[piv * dim + k];
        a[piv * dim + k] = tmp;
      }
      const tb = b[col];
      b[col] = b[piv];
      b[piv] = tb;
    }
    const invPiv = 1.0 / a[col * dim + col];
    for (let k = col; k < dim; k++) a[col * dim + k] *= invPiv;
    b[col] *= invPiv;

    for (let row = 0; row < dim; row++) {
      if (row === col) continue;
      const factor = a[row * dim + col];
      if (factor === 0) continue;
      for (let k = col; k < dim; k++) {
        a[row * dim + k] -= factor * a[col * dim + k];
      }
      b[row] -= factor * b[col];
    }
  }
  return b;
}

function invert3x3(m: Float64Array): Float64Array | null {
  const inv = new Float64Array(9);
  for (let col = 0; col < 3; col++) {
    const rhs = new Float64Array(3);
    rhs[col] = 1.0;
    const sol = solveLinearSystem(m, rhs, 3);
    if (!sol) return null;
    inv[col] = sol[0];
    inv[3 + col] = sol[1];
    inv[6 + col] = sol[2];
  }
  let normM = 0;
  let normInv = 0;
  for (let i = 0; i < 9; i++) {
    normM += m[i] * m[i];
    normInv += inv[i] * inv[i];
  }
  const condApprox = Math.sqrt(normM * normInv);
  if (!Number.isFinite(condApprox) || condApprox > 60.0) return null;
  return inv;
}

function fitCrosstalkUnmixing(
  normRgb: Float64Array,
  n: number,
  refRows: Int32Array,
  refCols: Int32Array,
  refIdx: Uint8Array,
): Float64Array {
  const m = refRows.length;

  const solveAffineSubset = (
    indices: Int32Array,
    count: number,
  ): { readonly aT: Float64Array; readonly bias: Vec3 } | null => {
    const lhs = new Float64Array(16);
    const rhs0 = new Float64Array(4);
    const rhs1 = new Float64Array(4);
    const rhs2 = new Float64Array(4);

    for (let i = 0; i < count; i++) {
      const ri = indices[i];
      const cell = (refRows[ri] * n + refCols[ri]) * 3;
      const col = CANONICAL_RGB[refIdx[ri]];
      const x = [col[0] / 255.0, col[1] / 255.0, col[2] / 255.0, 1.0];
      const y0 = normRgb[cell] / 255.0;
      const y1 = normRgb[cell + 1] / 255.0;
      const y2 = normRgb[cell + 2] / 255.0;

      for (let a = 0; a < 4; a++) {
        for (let b = 0; b < 4; b++) {
          lhs[a * 4 + b] += x[a] * x[b];
        }
        rhs0[a] += x[a] * y0;
        rhs1[a] += x[a] * y1;
        rhs2[a] += x[a] * y2;
      }
    }
    for (let d = 0; d < 4; d++) lhs[d * 4 + d] += 2.5;
    rhs0[0] += 2.5;
    rhs1[1] += 2.5;
    rhs2[2] += 2.5;

    const c0 = solveLinearSystem(lhs, rhs0, 4);
    const c1 = solveLinearSystem(lhs, rhs1, 4);
    const c2 = solveLinearSystem(lhs, rhs2, 4);
    if (!c0 || !c1 || !c2) return null;

    // A^T in row-major 3x3: row i is x_i -> (c0[i], c1[i], c2[i])
    const aT = new Float64Array([
      c0[0], c1[0], c2[0],
      c0[1], c1[1], c2[1],
      c0[2], c1[2], c2[2],
    ]);
    return { aT, bias: [c0[3] * 255.0, c1[3] * 255.0, c2[3] * 255.0] };
  };

  let subset = new Int32Array(m);
  for (let i = 0; i < m; i++) subset[i] = i;
  let fit = solveAffineSubset(subset, m);
  if (!fit) return normRgb;

  if (m >= 24) {
    const errs = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      const cell = (refRows[i] * n + refCols[i]) * 3;
      const col = CANONICAL_RGB[refIdx[i]];
      let e2 = 0;
      for (let outC = 0; outC < 3; outC++) {
        const pred =
          col[0] * fit.aT[outC] +
          col[1] * fit.aT[3 + outC] +
          col[2] * fit.aT[6 + outC] +
          fit.bias[outC];
        const d = normRgb[cell + outC] - pred;
        e2 += d * d;
      }
      errs[i] = e2;
    }
    const keepN = Math.max(16, Math.floor(m * 0.88));
    const order = Array.from({ length: m }, (_, i) => i).sort((a, b) => errs[a] - errs[b]);
    subset = Int32Array.from(order.slice(0, keepN));
    fit = solveAffineSubset(subset, keepN) ?? fit;
  }

  // Matrix A = (aT)^T -> invert A and apply inv(A)^T = inv(aT)
  const invAt = invert3x3(fit.aT);
  if (!invAt) return normRgb;

  const nn = n * n;
  const out = new Float64Array(nn * 3);
  const [b0, b1, b2] = fit.bias;
  for (let i = 0; i < nn; i++) {
    const p = i * 3;
    const d0 = normRgb[p] - b0;
    const d1 = normRgb[p + 1] - b1;
    const d2 = normRgb[p + 2] - b2;
    for (let outC = 0; outC < 3; outC++) {
      let v = d0 * invAt[outC] + d1 * invAt[3 + outC] + d2 * invAt[6 + outC];
      if (v < -60.0) v = -60.0;
      else if (v > 315.0) v = 315.0;
      out[p + outC] = v;
    }
  }
  return out;
}

// Compact in-place Radix-2 Cooley-Tukey 1D FFT for Wiener PSF deconvolution
function fft1d(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  const sign = inverse ? 1.0 : -1.0;
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (sign * 2.0 * Math.PI) / len;
    const wLenR = Math.cos(ang);
    const wLenI = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wr = 1.0;
      let wi = 0.0;
      for (let j = 0; j < half; j++) {
        const uIdx = i + j;
        const vIdx = uIdx + half;
        const vr = re[vIdx] * wr - im[vIdx] * wi;
        const vi = re[vIdx] * wi + im[vIdx] * wr;
        re[vIdx] = re[uIdx] - vr;
        im[vIdx] = im[uIdx] - vi;
        re[uIdx] += vr;
        im[uIdx] += vi;
        const nextWr = wr * wLenR - wi * wLenI;
        wi = wr * wLenI + wi * wLenR;
        wr = nextWr;
      }
    }
  }
  if (inverse) {
    const inv = 1.0 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= inv;
      im[i] *= inv;
    }
  }
}

function fft2d(re: Float64Array, im: Float64Array, n: number, inverse: boolean): void {
  const rowRe = new Float64Array(n);
  const rowIm = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    const off = r * n;
    rowRe.set(re.subarray(off, off + n));
    rowIm.set(im.subarray(off, off + n));
    fft1d(rowRe, rowIm, inverse);
    re.set(rowRe, off);
    im.set(rowIm, off);
  }
  for (let c = 0; c < n; c++) {
    for (let r = 0; r < n; r++) {
      rowRe[r] = re[r * n + c];
      rowIm[r] = im[r * n + c];
    }
    fft1d(rowRe, rowIm, inverse);
    for (let r = 0; r < n; r++) {
      re[r * n + c] = rowRe[r];
      im[r * n + c] = rowIm[r];
    }
  }
}

function estimatePsfAndDeblur(normRgb: Float64Array, n: number, version: number): Float64Array {
  const { cmy: baseCmy, funcMask } = buildBaseGrid(version, true);
  const known = new Uint8Array(funcMask);
  const [c1, c2] = formatInfoCoords(n);
  for (const [r, c] of [...c1, ...c2]) known[r * n + c] = 0;

  let num = 0;
  let den = 0;
  for (let r = 1; r < n - 1; r++) {
    for (let c = 1; c < n - 1; c++) {
      const idx = r * n + c;
      if (
        !known[idx] ||
        !known[idx - n] ||
        !known[idx + n] ||
        !known[idx - 1] ||
        !known[idx + 1] ||
        !known[idx - n - 1] ||
        !known[idx - n + 1] ||
        !known[idx + n - 1] ||
        !known[idx + n + 1]
      ) {
        continue;
      }
      for (let ch = 0; ch < 3; ch++) {
        const ctr = (1 - baseCmy[idx * 3 + ch]) * 255.0;
        const ax =
          (1 - baseCmy[(idx - n) * 3 + ch]) * 255.0 +
          (1 - baseCmy[(idx + n) * 3 + ch]) * 255.0 +
          (1 - baseCmy[(idx - 1) * 3 + ch]) * 255.0 +
          (1 - baseCmy[(idx + 1) * 3 + ch]) * 255.0;
        const dg =
          0.25 *
          ((1 - baseCmy[(idx - n - 1) * 3 + ch]) * 255.0 +
            (1 - baseCmy[(idx - n + 1) * 3 + ch]) * 255.0 +
            (1 - baseCmy[(idx + n - 1) * 3 + ch]) * 255.0 +
            (1 - baseCmy[(idx + n + 1) * 3 + ch]) * 255.0);
        const diffTerm = ax + dg - 5.0 * ctr;
        const obsRes = normRgb[idx * 3 + ch] - ctr;
        den += diffTerm * diffTerm;
        num += diffTerm * obsRes;
      }
    }
  }
  if (den <= 1e-6) return normRgb;
  const alpha = Math.max(0.0, Math.min(0.16, num / den));
  if (alpha < 0.025) return normRgb;

  const pad = 4;
  let pn = 1;
  while (pn < n + 2 * pad) pn <<= 1;

  const psfRe = new Float64Array(pn * pn);
  const psfIm = new Float64Array(pn * pn);
  psfRe[0] = 1.0 - 5.0 * alpha;
  psfRe[1] = alpha;
  psfRe[pn - 1] = alpha;
  psfRe[pn] = alpha;
  psfRe[(pn - 1) * pn] = alpha;
  const diagW = 0.25 * alpha;
  psfRe[pn + 1] = diagW;
  psfRe[pn + (pn - 1)] = diagW;
  psfRe[(pn - 1) * pn + 1] = diagW;
  psfRe[(pn - 1) * pn + (pn - 1)] = diagW;
  fft2d(psfRe, psfIm, pn, false);

  const gamma = 0.04;
  const wRe = new Float64Array(pn * pn);
  const wIm = new Float64Array(pn * pn);
  for (let i = 0; i < pn * pn; i++) {
    const kr = psfRe[i];
    const ki = psfIm[i];
    const mag2 = kr * kr + ki * ki + gamma;
    wRe[i] = kr / mag2;
    wIm[i] = -ki / mag2;
  }

  const out = new Float64Array(n * n * 3);
  const chRe = new Float64Array(pn * pn);
  const chIm = new Float64Array(pn * pn);

  for (let ch = 0; ch < 3; ch++) {
    chRe.fill(0);
    chIm.fill(0);
    for (let pr = 0; pr < pn; pr++) {
      const sr = Math.max(0, Math.min(n - 1, pr - pad));
      for (let pc = 0; pc < pn; pc++) {
        const sc = Math.max(0, Math.min(n - 1, pc - pad));
        chRe[pr * pn + pc] = normRgb[(sr * n + sc) * 3 + ch];
      }
    }
    fft2d(chRe, chIm, pn, false);
    for (let i = 0; i < pn * pn; i++) {
      const ar = chRe[i];
      const ai = chIm[i];
      const wr = wRe[i];
      const wi = wIm[i];
      chRe[i] = ar * wr - ai * wi;
      chIm[i] = ar * wi + ai * wr;
    }
    fft2d(chRe, chIm, pn, true);
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        let v = chRe[(r + pad) * pn + (c + pad)];
        if (v < -60.0) v = -60.0;
        else if (v > 315.0) v = 315.0;
        out[(r * n + c) * 3 + ch] = v;
      }
    }
  }
  return out;
}

function fitKmeansCentroids(
  unmixedRgb: Float64Array,
  n: number,
  refRows: Int32Array,
  refCols: Int32Array,
  refIdx: Uint8Array,
  iterations = 4,
  priorWeight = 2.0,
  pilotWeight = 4.0,
): Float64Array {
  const centroids = new Float64Array(24);
  for (let k = 0; k < 8; k++) {
    const ko = k * 3;
    centroids[ko] = CANONICAL_RGB[k][0];
    centroids[ko + 1] = CANONICAL_RGB[k][1];
    centroids[ko + 2] = CANONICAL_RGB[k][2];
  }

  const pilotSums = new Float64Array(24);
  const pilotCnts = new Float64Array(8);
  for (let i = 0; i < refRows.length; i++) {
    const k = refIdx[i];
    const cell = (refRows[i] * n + refCols[i]) * 3;
    pilotSums[k * 3] += unmixedRgb[cell] * pilotWeight;
    pilotSums[k * 3 + 1] += unmixedRgb[cell + 1] * pilotWeight;
    pilotSums[k * 3 + 2] += unmixedRgb[cell + 2] * pilotWeight;
    pilotCnts[k] += pilotWeight;
  }

  const nn = n * n;
  const sums = new Float64Array(24);
  const counts = new Float64Array(8);

  for (let it = 0; it < iterations; it++) {
    sums.fill(0);
    counts.fill(0);
    for (let i = 0; i < nn; i++) {
      const b = i * 3;
      const x0 = unmixedRgb[b];
      const x1 = unmixedRgb[b + 1];
      const x2 = unmixedRgb[b + 2];
      let bestK = 0;
      let bestDist = Infinity;
      for (let k = 0; k < 8; k++) {
        const ko = k * 3;
        const d0 = x0 - centroids[ko];
        const d1 = x1 - centroids[ko + 1];
        const d2 = x2 - centroids[ko + 2];
        const dist = d0 * d0 + d1 * d1 + d2 * d2;
        if (dist < bestDist) {
          bestDist = dist;
          bestK = k;
        }
      }
      const ko = bestK * 3;
      sums[ko] += x0;
      sums[ko + 1] += x1;
      sums[ko + 2] += x2;
      counts[bestK] += 1.0;
    }

    for (let k = 0; k < 8; k++) {
      const ko = k * 3;
      const den = priorWeight + pilotCnts[k] + counts[k];
      centroids[ko] = (priorWeight * CANONICAL_RGB[k][0] + pilotSums[ko] + sums[ko]) / den;
      centroids[ko + 1] =
        (priorWeight * CANONICAL_RGB[k][1] + pilotSums[ko + 1] + sums[ko + 1]) / den;
      centroids[ko + 2] =
        (priorWeight * CANONICAL_RGB[k][2] + pilotSums[ko + 2] + sums[ko + 2]) / den;
    }
  }
  return centroids;
}

function medianSorted(arr: Float64Array, len: number): number {
  const s = Float64Array.from(arr.subarray(0, len)).sort();
  const mid = len >> 1;
  return (len & 1) === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

export function calibrateRgbToLlr(
  rgbGrid: Float64Array,
  n: number,
  options: CalibrateOptions = {},
): CalibratedGridLLR {
  if (rgbGrid.length !== n * n * 3) {
    throw new DecodeError(`Expected ${n * n * 3} RGB values, got ${rgbGrid.length}`);
  }
  let version: number;
  try {
    version = versionFromSize(n);
  } catch (err) {
    throw new DecodeError((err as Error).message);
  }

  const spatial = options.spatialInterpolation ?? true;
  const deblurPsf = options.deblurPsf ?? false;
  const corners = measure4CornerWhiteBlack(rgbGrid, n, version);
  let normRgb = normalizeRgbGrid(rgbGrid, n, corners, spatial);
  if (deblurPsf) {
    normRgb = estimatePsfAndDeblur(normRgb, n, version);
  }

  const pilots = colorPilotSamples(version);
  let refRows = pilots.rows;
  let refCols = pilots.cols;
  let refIdx = pilots.colorIdx;
  if (options.extraRefCoords && options.extraRefCoords.rows.length > 0) {
    const ext = options.extraRefCoords;
    const m0 = refRows.length;
    const m1 = ext.rows.length;
    const nr = new Int32Array(m0 + m1);
    const nc = new Int32Array(m0 + m1);
    const ni = new Uint8Array(m0 + m1);
    nr.set(refRows, 0);
    nr.set(ext.rows, m0);
    nc.set(refCols, 0);
    nc.set(ext.cols, m0);
    ni.set(refIdx, 0);
    ni.set(ext.colorIdx, m0);
    refRows = nr;
    refCols = nc;
    refIdx = ni;
  }

  const unmixedRgb = fitCrosstalkUnmixing(normRgb, n, refRows, refCols, refIdx);
  const centroids = fitKmeansCentroids(unmixedRgb, n, refRows, refCols, refIdx);

  const nn = n * n;
  const resCh = [new Float64Array(nn), new Float64Array(nn), new Float64Array(nn)];
  for (let i = 0; i < nn; i++) {
    const b = i * 3;
    const x0 = unmixedRgb[b];
    const x1 = unmixedRgb[b + 1];
    const x2 = unmixedRgb[b + 2];
    let bestK = 0;
    let bestD = Infinity;
    for (let k = 0; k < 8; k++) {
      const ko = k * 3;
      const d0 = x0 - centroids[ko];
      const d1 = x1 - centroids[ko + 1];
      const d2 = x2 - centroids[ko + 2];
      const d = d0 * d0 + d1 * d1 + d2 * d2;
      if (d < bestD) {
        bestD = d;
        bestK = k;
      }
    }
    const ko = bestK * 3;
    resCh[0][i] = Math.abs(x0 - centroids[ko]);
    resCh[1][i] = Math.abs(x1 - centroids[ko + 1]);
    resCh[2][i] = Math.abs(x2 - centroids[ko + 2]);
  }

  const nRef = refRows.length;
  const refResCh = [new Float64Array(nRef), new Float64Array(nRef), new Float64Array(nRef)];
  for (let i = 0; i < nRef; i++) {
    const cell = (refRows[i] * n + refCols[i]) * 3;
    const ko = refIdx[i] * 3;
    refResCh[0][i] = Math.abs(unmixedRgb[cell] - centroids[ko]);
    refResCh[1][i] = Math.abs(unmixedRgb[cell + 1] - centroids[ko + 1]);
    refResCh[2][i] = Math.abs(unmixedRgb[cell + 2] - centroids[ko + 2]);
  }

  const varRgb: [number, number, number] = [0, 0, 0];
  for (let ch = 0; ch < 3; ch++) {
    const madData = medianSorted(resCh[ch], nn);
    const madPilot = medianSorted(refResCh[ch], nRef);
    const sigma = Math.max(18.0, Math.min(115.0, 1.4826 * Math.max(madData, madPilot)));
    varRgb[ch] = sigma * sigma;
  }

  const invV0 = 1.0 / varRgb[0];
  const invV1 = 1.0 / varRgb[1];
  const invV2 = 1.0 / varRgb[2];

  const logp8 = new Float64Array(nn * 8);
  const llrCmy = new Float64Array(nn * 3);
  const cmyHard = new Uint8Array(nn * 3);
  const probs = [0, 0, 0, 0, 0, 0, 0, 0];

  for (let i = 0; i < nn; i++) {
    const b = i * 3;
    const lBase = i * 8;
    const x0 = unmixedRgb[b];
    const x1 = unmixedRgb[b + 1];
    const x2 = unmixedRgb[b + 2];

    let maxLp = -Infinity;
    let bestK = 0;
    for (let k = 0; k < 8; k++) {
      const ko = k * 3;
      const d0 = x0 - centroids[ko];
      const d1 = x1 - centroids[ko + 1];
      const d2 = x2 - centroids[ko + 2];
      const lp = -0.5 * (d0 * d0 * invV0 + d1 * d1 * invV1 + d2 * d2 * invV2);
      logp8[lBase + k] = lp;
      if (lp > maxLp) {
        maxLp = lp;
        bestK = k;
      }
    }

    for (let k = 0; k < 8; k++) probs[k] = Math.exp(logp8[lBase + k] - maxLp);
    for (let ch = 0; ch < 3; ch++) {
      let p0 = 1e-30;
      let p1 = 1e-30;
      for (let k = 0; k < 8; k++) {
        if (CANONICAL_CMY[k][ch] === 0) p0 += probs[k];
        else p1 += probs[k];
      }
      let l = Math.log(p0 / p1);
      if (l > 25.0) l = 25.0;
      else if (l < -25.0) l = -25.0;
      llrCmy[b + ch] = l;
    }

    const col = CANONICAL_CMY[bestK];
    cmyHard[b] = col[0];
    cmyHard[b + 1] = col[1];
    cmyHard[b + 2] = col[2];
  }

  return { logp8, llrCmy, cmyHard, centroids, varRgb };
}

export function extractFinderPalettes(
  rgbGrid: Float64Array,
  n: number,
): readonly [Float64Array, Float64Array, Float64Array] {
  const version = versionFromSize(n);
  const corners = measure4CornerWhiteBlack(rgbGrid, n, version);
  const normRgb = normalizeRgbGrid(rgbGrid, n, corners, true);
  const pilots = colorPilotSamples(version);
  const unmixed = fitCrosstalkUnmixing(normRgb, n, pilots.rows, pilots.cols, pilots.colorIdx);
  const centroids = fitKmeansCentroids(unmixed, n, pilots.rows, pilots.cols, pilots.colorIdx);

  const pTL = new Float64Array(24);
  const pTR = new Float64Array(24);
  const pBL = new Float64Array(24);
  const targets = [
    [pTL, corners.wTl, corners.kTl],
    [pTR, corners.wTr, corners.kTr],
    [pBL, corners.wBl, corners.kBl],
  ] as const;

  for (const [pal, wC, kC] of targets) {
    for (let k = 0; k < 8; k++) {
      const ko = k * 3;
      for (let ch = 0; ch < 3; ch++) {
        pal[ko + ch] = kC[ch] + (centroids[ko + ch] / 255.0) * (wC[ch] - kC[ch]);
      }
    }
  }
  return [pTL, pTR, pBL];
}

export function classifyRgbGrid(
  rgbGrid: Float64Array,
  n: number,
  mode: CalibrationMode = "kmeans-lab",
): Uint8Array {
  const spatial = mode !== "kmeans-lab-global";
  return calibrateRgbToLlr(rgbGrid, n, { spatialInterpolation: spatial }).cmyHard;
}
