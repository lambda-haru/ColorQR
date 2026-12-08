import {
  MIN_AUDIO_VERSION,
  alignmentCenters,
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

const R_PILOT_IDX = [0, 11, 14, 12, 13] as const;
const R_CANONICAL = [0.0, 1 / 3, 0.5, 2 / 3, 1.0] as const;

const G_PILOT_IDX = [0, 1, 2, 3, 7, 6, 5, 4] as const;
const G_CANONICAL = Array.from({ length: 8 }, (_, i) => i / 7);

const B_PILOT_IDX = [0, 8, 14, 9, 10] as const;
const B_CANONICAL = [0.0, 1 / 3, 0.5, 2 / 3, 1.0] as const;

export type Vec3 = readonly [number, number, number];

export interface AudioCalibrationModel {
  readonly size: number;
  readonly version: number;
  readonly wTl: Vec3;
  readonly kTl: Vec3;
  readonly wTr: Vec3;
  readonly kTr: Vec3;
  readonly wBl: Vec3;
  readonly kBl: Vec3;
  readonly wBr: Vec3;
  readonly kBr: Vec3;
  readonly useBrAlignment: boolean;
  readonly invM: Float64Array;
  readonly kOff: Vec3;
  readonly rEmp: Float64Array;
  readonly gEmp: Float64Array;
  readonly bEmp: Float64Array;
  readonly psfAlpha: number;
  readonly isDegraded: boolean;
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

function measureCornerWhiteBlack(rgbGrid: Float64Array, n: number): {
  readonly tl: readonly [Vec3, Vec3];
  readonly tr: readonly [Vec3, Vec3];
  readonly bl: readonly [Vec3, Vec3];
} {
  const tl = finderWhiteBlack(rgbGrid, n, 0, 0);
  const tr = finderWhiteBlack(rgbGrid, n, 0, n - 7);
  const bl = finderWhiteBlack(rgbGrid, n, n - 7, 0);

  let minV = Infinity;
  let maxV = -Infinity;
  let maxDiff = 0;
  for (const [w, k] of [tl, tr, bl]) {
    for (let ch = 0; ch < 3; ch++) {
      if (w[ch] < minV) minV = w[ch];
      if (w[ch] > maxV) maxV = w[ch];
      if (k[ch] < minV) minV = k[ch];
      if (k[ch] > maxV) maxV = k[ch];
      const d = Math.abs(w[ch] - k[ch]);
      if (d > maxDiff) maxDiff = d;
    }
  }
  if (maxV - minV <= 1e-6 || maxDiff <= 1e-6) {
    throw new DecodeError("Finder white/black patches have zero dynamic range");
  }
  return { tl, tr, bl };
}

export function binarizeGridWithCorners(rgbGrid: Float64Array, n: number): Uint8Array {
  const { tl, tr, bl } = measureCornerWhiteBlack(rgbGrid, n);
  const [wTl, kTl] = tl;
  const [wTr, kTr] = tr;
  const [wBl, kBl] = bl;

  const span = n - 7;
  const out = new Uint8Array(n * n * 3);
  for (let r = 0; r < n; r++) {
    const v = (r - 3.0) / span;
    for (let c = 0; c < n; c++) {
      const u = (c - 3.0) / span;
      const base = (r * n + c) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const w = wTl[ch] + u * (wTr[ch] - wTl[ch]) + v * (wBl[ch] - wTl[ch]);
        const k = kTl[ch] + u * (kTr[ch] - kTl[ch]) + v * (kBl[ch] - kTl[ch]);
        out[base + ch] = rgbGrid[base + ch] < 0.5 * (w + k) ? 1 : 0;
      }
    }
  }
  return out;
}

function normalizeSamplePoint(
  rRaw: number,
  gRaw: number,
  bRaw: number,
  rowFloat: number,
  colFloat: number,
  model: {
    readonly size: number;
    readonly wTl: Vec3;
    readonly kTl: Vec3;
    readonly wTr: Vec3;
    readonly kTr: Vec3;
    readonly wBl: Vec3;
    readonly kBl: Vec3;
    readonly wBr: Vec3;
    readonly kBr: Vec3;
    readonly useBrAlignment: boolean;
  },
): [number, number, number] {
  const span = model.size - 7;
  const u = (colFloat - 3.0) / span;
  const v = (rowFloat - 3.0) / span;
  const raw = [rRaw, gRaw, bRaw];
  const out: [number, number, number] = [0, 0, 0];

  if (model.useBrAlignment) {
    const uc = Math.max(0.0, Math.min(1.2, u));
    const vc = Math.max(0.0, Math.min(1.2, v));
    const omU = 1.0 - uc;
    const omV = 1.0 - vc;
    const f00 = omU * omV;
    const f10 = uc * omV;
    const f01 = omU * vc;
    const f11 = uc * vc;
    for (let ch = 0; ch < 3; ch++) {
      const w =
        f00 * model.wTl[ch] + f10 * model.wTr[ch] + f01 * model.wBl[ch] + f11 * model.wBr[ch];
      const k =
        f00 * model.kTl[ch] + f10 * model.kTr[ch] + f01 * model.kBl[ch] + f11 * model.kBr[ch];
      const d = w - k;
      out[ch] = (raw[ch] - k) / (Math.abs(d) > 1e-3 ? d : 1.0);
    }
  } else {
    for (let ch = 0; ch < 3; ch++) {
      const w = model.wTl[ch] + u * (model.wTr[ch] - model.wTl[ch]) + v * (model.wBl[ch] - model.wTl[ch]);
      const k = model.kTl[ch] + u * (model.kTr[ch] - model.kTl[ch]) + v * (model.kBl[ch] - model.kTl[ch]);
      const d = w - k;
      out[ch] = (raw[ch] - k) / (Math.abs(d) > 1e-3 ? d : 1.0);
    }
  }
  return out;
}

function estimatePsfAlpha(norm: Float64Array, n: number): number {
  const diffs: number[] = [];
  for (let k = 8; k < n - 8; k++) {
    const exp = (k & 1) === 0 ? 0.0 : 1.0;
    const br = (6 * n + k) * 3;
    const vr = (norm[br] + norm[br + 1] + norm[br + 2]) / 3.0;
    diffs.push(exp > 0.5 ? exp - vr : vr - exp);
    const bc = (k * n + 6) * 3;
    const vc = (norm[bc] + norm[bc + 1] + norm[bc + 2]) / 3.0;
    diffs.push(exp > 0.5 ? exp - vc : vc - exp);
  }
  if (diffs.length === 0) return 0.0;
  diffs.sort((a, b) => a - b);
  const medAtt = Math.max(0.0, Math.min(0.38, diffs[(diffs.length / 2) | 0]));
  return medAtt / 2.0;
}

function solveCrosstalkUnmix(pilots: Float64Array): {
  readonly invM: Float64Array;
  readonly kOff: Vec3;
  readonly offdiag: number;
} {
  const identity: Float64Array = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const zeroOff: Vec3 = [0, 0, 0];

  const k0 = pilots[0];
  const k1 = pilots[1];
  const k2 = pilots[2];

  // columns: vR (idx 13), vG (idx 4), vB (idx 10)
  const a00 = pilots[13 * 3] - k0;
  const a10 = pilots[13 * 3 + 1] - k1;
  const a20 = pilots[13 * 3 + 2] - k2;

  const a01 = pilots[4 * 3] - k0;
  const a11 = pilots[4 * 3 + 1] - k1;
  const a21 = pilots[4 * 3 + 2] - k2;

  const a02 = pilots[10 * 3] - k0;
  const a12 = pilots[10 * 3 + 1] - k1;
  const a22 = pilots[10 * 3 + 2] - k2;

  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;
  const det = a00 * c00 + a01 * c01 + a02 * c02;

  if (!Number.isFinite(det) || Math.abs(det) < 0.05) {
    return { invM: identity, kOff: zeroOff, offdiag: 0 };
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
    if (!Number.isFinite(av)) return { invM: identity, kOff: zeroOff, offdiag: 0 };
    if (av > maxEntry) maxEntry = av;
  }
  if (maxEntry > 8.0) {
    return { invM: identity, kOff: zeroOff, offdiag: 0 };
  }

  const offdiag = Math.max(
    Math.abs(a00 - 1), Math.abs(a10), Math.abs(a20),
    Math.abs(a01), Math.abs(a11 - 1), Math.abs(a21),
    Math.abs(a02), Math.abs(a12), Math.abs(a22 - 1),
  );
  return { invM, kOff: [k0, k1, k2], offdiag };
}

function enforceMonotoneCentroids(vals: number[], canonical: readonly number[]): Float64Array {
  const k = canonical.length;
  const out = vals.slice();
  if (out[k - 1] - out[0] < 0.2) {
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

function interpPiecewise(
  x: number,
  xp: Float64Array,
  fp: readonly number[],
): number {
  const k = xp.length;
  if (x <= xp[0]) return fp[0];
  if (x >= xp[k - 1]) return fp[k - 1];
  for (let i = 1; i < k; i++) {
    if (x <= xp[i]) {
      const denom = xp[i] - xp[i - 1];
      if (denom <= 1e-9) return fp[i];
      const t = (x - xp[i - 1]) / denom;
      return fp[i - 1] + t * (fp[i] - fp[i - 1]);
    }
  }
  return fp[k - 1];
}

export function fitAudioCalibrationModel(
  rgbGrid: Float64Array,
  n: number,
  useBrAlignment = true,
): AudioCalibrationModel {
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

  const { tl, tr, bl } = measureCornerWhiteBlack(rgbGrid, n);
  const [wTl, kTl] = tl;
  const [wTr, kTr] = tr;
  const [wBl, kBl] = bl;

  let wBr: Vec3 = [
    wTr[0] + wBl[0] - wTl[0],
    wTr[1] + wBl[1] - wTl[1],
    wTr[2] + wBl[2] - wTl[2],
  ];
  let kBr: Vec3 = [
    kTr[0] + kBl[0] - kTl[0],
    kTr[1] + kBl[1] - kTl[1],
    kTr[2] + kBl[2] - kTl[2],
  ];
  let brOk = false;

  if (useBrAlignment) {
    const centers = alignmentCenters(version);
    if (centers.length >= 1) {
      const [brR, brC] = centers[centers.length - 1];
      const [wCand, kCand] = alignmentWhiteBlack(rgbGrid, n, brR, brC);
      const avgSpan =
        (wTl[0] - kTl[0] + (wTl[1] - kTl[1]) + (wTl[2] - kTl[2]) +
         (wTr[0] - kTr[0] + (wTr[1] - kTr[1]) + (wTr[2] - kTr[2])) +
         (wBl[0] - kBl[0] + (wBl[1] - kBl[1]) + (wBl[2] - kBl[2]))) /
        9.0;
      const candSpan =
        (wCand[0] - kCand[0] + (wCand[1] - kCand[1]) + (wCand[2] - kCand[2])) / 3.0;
      if (candSpan > 0.35 * avgSpan) {
        wBr = wCand;
        kBr = kCand;
        brOk = true;
      }
    }
  }

  const baseModel = {
    size: n,
    wTl,
    kTl,
    wTr,
    kTr,
    wBl,
    kBl,
    wBr,
    kBr,
    useBrAlignment: brOk,
  };

  const norm = new Float64Array(n * n * 3);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const base = (r * n + c) * 3;
      const [nr, ng, nb] = normalizeSamplePoint(
        rgbGrid[base],
        rgbGrid[base + 1],
        rgbGrid[base + 2],
        r,
        c,
        baseModel,
      );
      norm[base] = nr;
      norm[base + 1] = ng;
      norm[base + 2] = nb;
    }
  }

  const psfAlpha = estimatePsfAlpha(norm, n);
  const [tlPts, trPts, blPts] = audioPilotCoords(version);
  const pilots = new Float64Array(16 * 3);
  for (const pts of [tlPts, trPts, blPts]) {
    for (let idx = 0; idx < 16; idx++) {
      const [r, c] = pts[idx];
      const src = (r * n + c) * 3;
      pilots[idx * 3] += norm[src] / 3.0;
      pilots[idx * 3 + 1] += norm[src + 1] / 3.0;
      pilots[idx * 3 + 2] += norm[src + 2] / 3.0;
    }
  }
  let pilotSqSum = 0;
  for (const pts of [tlPts, trPts, blPts]) {
    for (let idx = 0; idx < 16; idx++) {
      const [r, c] = pts[idx];
      const src = (r * n + c) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const d = norm[src + ch] - pilots[idx * 3 + ch];
        pilotSqSum += d * d;
      }
    }
  }
  const pilotNoiseRms = Math.sqrt(pilotSqSum / (48 * 3));

  const { invM, kOff, offdiag } = solveCrosstalkUnmix(pilots);
  const unmixedPilots = new Float64Array(16 * 3);
  for (let i = 0; i < 16; i++) {
    const b = i * 3;
    const dx = pilots[b] - kOff[0];
    const dy = pilots[b + 1] - kOff[1];
    const dz = pilots[b + 2] - kOff[2];
    unmixedPilots[b] = invM[0] * dx + invM[1] * dy + invM[2] * dz;
    unmixedPilots[b + 1] = invM[3] * dx + invM[4] * dy + invM[5] * dz;
    unmixedPilots[b + 2] = invM[6] * dx + invM[7] * dy + invM[8] * dz;
  }

  const rEmp = enforceMonotoneCentroids(
    R_PILOT_IDX.map((idx) => unmixedPilots[idx * 3]),
    R_CANONICAL,
  );
  const gEmp = enforceMonotoneCentroids(
    G_PILOT_IDX.map((idx) => unmixedPilots[idx * 3 + 1]),
    G_CANONICAL,
  );
  const bEmp = enforceMonotoneCentroids(
    B_PILOT_IDX.map((idx) => unmixedPilots[idx * 3 + 2]),
    B_CANONICAL,
  );

  let cornerSpread = 0;
  const tlMean = ((wTl[0] - kTl[0]) + (wTl[1] - kTl[1]) + (wTl[2] - kTl[2])) / 3.0;
  for (let ch = 0; ch < 3; ch++) {
    const minW = Math.min(wTl[ch], wTr[ch], wBl[ch], wBr[ch]);
    const maxW = Math.max(wTl[ch], wTr[ch], wBl[ch], wBr[ch]);
    cornerSpread = Math.max(cornerSpread, (maxW - minW) / Math.max(1e-3, tlMean));
  }

  let gammaDev = 0;
  for (let i = 0; i < rEmp.length; i++) {
    gammaDev = Math.max(gammaDev, Math.abs(rEmp[i] - R_CANONICAL[i]));
  }
  for (let i = 0; i < gEmp.length; i++) {
    gammaDev = Math.max(gammaDev, Math.abs(gEmp[i] - G_CANONICAL[i]));
  }
  for (let i = 0; i < bEmp.length; i++) {
    gammaDev = Math.max(gammaDev, Math.abs(bEmp[i] - B_CANONICAL[i]));
  }

  const isDegraded =
    psfAlpha > 0.015 ||
    cornerSpread > 0.03 ||
    offdiag > 0.03 ||
    gammaDev > 0.03 ||
    pilotNoiseRms > 0.008;

  return {
    ...baseModel,
    version,
    invM,
    kOff,
    rEmp,
    gEmp,
    bEmp,
    psfAlpha,
    isDegraded,
  };
}

export function calibrateSingleSample(
  rRaw: number,
  gRaw: number,
  bRaw: number,
  rowFloat: number,
  colFloat: number,
  model: AudioCalibrationModel,
): [number, number, number] {
  const [nr, ng, nb] = normalizeSamplePoint(rRaw, gRaw, bRaw, rowFloat, colFloat, model);
  const dx = nr - model.kOff[0];
  const dy = ng - model.kOff[1];
  const dz = nb - model.kOff[2];
  const ur = model.invM[0] * dx + model.invM[1] * dy + model.invM[2] * dz;
  const ug = model.invM[3] * dx + model.invM[4] * dy + model.invM[5] * dz;
  const ub = model.invM[6] * dx + model.invM[7] * dy + model.invM[8] * dz;
  return [
    interpPiecewise(ur, model.rEmp, R_CANONICAL),
    interpPiecewise(ug, model.gEmp, G_CANONICAL),
    interpPiecewise(ub, model.bEmp, B_CANONICAL),
  ];
}

export function calibrateHeaderToCmyBits(
  rgbGrid: Float64Array,
  headerRows: Int32Array,
  headerCols: Int32Array,
  model: AudioCalibrationModel,
): Uint8Array {
  const out = new Uint8Array(headerRows.length * 3);
  const n = model.size;
  for (let i = 0; i < headerRows.length; i++) {
    const r = headerRows[i];
    const c = headerCols[i];
    const src = (r * n + c) * 3;
    const [lr, lg, lb] = calibrateSingleSample(
      rgbGrid[src],
      rgbGrid[src + 1],
      rgbGrid[src + 2],
      r,
      c,
      model,
    );
    const dst = i * 3;
    out[dst] = lr < 0.5 ? 1 : 0;
    out[dst + 1] = lg < 0.5 ? 1 : 0;
    out[dst + 2] = lb < 0.5 ? 1 : 0;
  }
  return out;
}
