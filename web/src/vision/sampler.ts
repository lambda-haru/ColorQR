import { MIN_AUDIO_VERSION, audioPilotCoords, versionFromSize } from "../core/spec.ts";
import type { SubRowSampler } from "../core/types.ts";
import {
  type AlignmentMesh,
  type HomographyMatrix,
  applyHomography,
} from "./homography.ts";

const OFFSETS_LARGE: readonly (readonly [number, number])[] = [
  [0.5, 0.5],
  [0.34, 0.34],
  [0.66, 0.34],
  [0.34, 0.66],
  [0.66, 0.66],
];

const OFFSETS_MEDIUM: readonly (readonly [number, number])[] = [
  [0.5, 0.5],
  [0.4, 0.4],
  [0.6, 0.4],
  [0.4, 0.6],
  [0.6, 0.6],
];

const OFFSETS_SMALL: readonly (readonly [number, number])[] = [[0.5, 0.5]];

function offsetsForModuleSize(avgMod: number): readonly (readonly [number, number])[] {
  if (avgMod >= 9.0) return OFFSETS_LARGE;
  if (avgMod >= 5.0) return OFFSETS_MEDIUM;
  return OFFSETS_SMALL;
}

function bilinearRgb(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  fx: number,
  fy: number,
): [number, number, number] {
  const cx = Math.max(0, Math.min(width - 1, fx));
  const cy = Math.max(0, Math.min(height - 1, fy));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const wx = cx - x0;
  const wy = cy - y0;

  const w00 = (1 - wx) * (1 - wy);
  const w10 = wx * (1 - wy);
  const w01 = (1 - wx) * wy;
  const w11 = wx * wy;

  const i00 = (y0 * width + x0) * 4;
  const i10 = (y0 * width + x1) * 4;
  const i01 = (y1 * width + x0) * 4;
  const i11 = (y1 * width + x1) * 4;

  const r = w00 * rgba[i00] + w10 * rgba[i10] + w01 * rgba[i01] + w11 * rgba[i11];
  const g =
    w00 * rgba[i00 + 1] + w10 * rgba[i10 + 1] + w01 * rgba[i01 + 1] + w11 * rgba[i11 + 1];
  const b =
    w00 * rgba[i00 + 2] + w10 * rgba[i10 + 2] + w01 * rgba[i01 + 2] + w11 * rgba[i11 + 2];

  return [r, g, b];
}

export function sampleRgbGridFromHomography(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  h: HomographyMatrix,
  n: number,
  avgMod = 10.0,
): Float64Array {
  const out = new Float64Array(n * n * 3);
  const offsets = offsetsForModuleSize(avgMod);
  const invSamples = 1.0 / offsets.length;

  for (let row = 0; row < n; row++) {
    for (let col = 0; col < n; col++) {
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      for (let s = 0; s < offsets.length; s++) {
        const [ox, oy] = offsets[s];
        const pt = applyHomography(h, col + ox, row + oy);
        const [r, g, b] = bilinearRgb(rgba, width, height, pt.x - 0.5, pt.y - 0.5);
        sumR += r;
        sumG += g;
        sumB += b;
      }
      const dst = (row * n + col) * 3;
      out[dst] = sumR * invSamples;
      out[dst + 1] = sumG * invSamples;
      out[dst + 2] = sumB * invSamples;
    }
  }

  return out;
}

export function sampleRgbGridFromMesh(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  mesh: AlignmentMesh,
  n: number,
  avgMod = 10.0,
): Float64Array {
  const out = new Float64Array(n * n * 3);
  const offsets = offsetsForModuleSize(avgMod);
  const invSamples = 1.0 / offsets.length;
  const maxCell = mesh.k - 2;

  const cellIdxForCoord = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let ci = 0;
    for (let c = 1; c <= maxCell; c++) {
      if (i >= mesh.coords[c]) ci = c;
    }
    cellIdxForCoord[i] = ci;
  }

  const stride = mesh.k - 1;
  for (let row = 0; row < n; row++) {
    const ri = cellIdxForCoord[row];
    const rowBase = ri * stride;
    for (let col = 0; col < n; col++) {
      const h = mesh.cellH[rowBase + cellIdxForCoord[col]];
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      for (let s = 0; s < offsets.length; s++) {
        const [ox, oy] = offsets[s];
        const pt = applyHomography(h, col + ox, row + oy);
        const [r, g, b] = bilinearRgb(rgba, width, height, pt.x - 0.5, pt.y - 0.5);
        sumR += r;
        sumG += g;
        sumB += b;
      }
      const dst = (row * n + col) * 3;
      out[dst] = sumR * invSamples;
      out[dst + 1] = sumG * invSamples;
      out[dst + 2] = sumB * invSamples;
    }
  }

  return out;
}

function find11311UnitClean(lumaRow: Float64Array, len: number): number | null {
  let start = -1;
  const maxLead = Math.max(2, (len / 25) | 0);
  for (let x = 0; x < len; x++) {
    if (lumaRow[x] < 128.0) {
      start = x;
      break;
    }
  }
  if (start < 0 || start > maxLead || len - start < 7) return null;

  const runs: number[] = [];
  let curDark = true;
  let runLen = 0;
  for (let x = start; x < len; x++) {
    const isDark = lumaRow[x] < 128.0;
    if (isDark === curDark) {
      runLen++;
    } else {
      runs.push(runLen);
      curDark = isDark;
      runLen = 1;
      if (runs.length >= 6) break;
    }
  }
  if (runs.length < 6) runs.push(runLen);
  if (runs.length < 6) return null;

  const [w0, w1, w2, w3, w4] = runs;
  const total = w0 + w1 + w2 + w3 + w4;
  const unit = total / 7.0;
  if (unit < 0.9) return null;
  const tol = unit < 3.0 ? 0.55 : 0.45 * unit;
  const tol3 = unit < 3.0 ? 0.8 : 1.35 * unit;

  if (
    Math.abs(w0 - unit) <= tol &&
    Math.abs(w1 - unit) <= tol &&
    Math.abs(w2 - 3.0 * unit) <= tol3 &&
    Math.abs(w3 - unit) <= tol &&
    Math.abs(w4 - unit) <= tol
  ) {
    return unit;
  }
  return null;
}

export interface CleanBoxBounds {
  readonly r0: number;
  readonly r1: number;
  readonly c0: number;
  readonly c1: number;
}

export function cleanImageToRgbGridAndBox(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): { readonly rgbGrid: Float64Array; readonly size: number; readonly box: CleanBoxBounds } | null {
  let r0 = height;
  let r1 = -1;
  let c0 = width;
  let c1 = -1;

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const p = (rowOff + x) * 4;
      const minRgb = Math.min(rgba[p], rgba[p + 1], rgba[p + 2]);
      if (minRgb < 128) {
        if (y < r0) r0 = y;
        if (y > r1) r1 = y;
        if (x < c0) c0 = x;
        if (x > c1) c1 = x;
      }
    }
  }

  if (r1 < r0 || c1 < c0) return null;
  const boxH = r1 - r0 + 1;
  const boxW = c1 - c0 + 1;
  if (boxH < 21 || boxW < 21) return null;

  const scanRows = Math.min((boxH / 2) | 0, Math.max(10, (boxH / 3) | 0));
  const scanCols = Math.min(boxW, Math.max(21, Math.floor(boxW * 0.45)));
  const lumaBuf = new Float64Array(scanCols);
  const units: number[] = [];
  let started = false;

  for (let y = 0; y < scanRows; y++) {
    const srcRow = (r0 + y) * width;
    for (let x = 0; x < scanCols; x++) {
      const p = (srcRow + c0 + x) * 4;
      lumaBuf[x] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
    }
    const u = find11311UnitClean(lumaBuf, scanCols);
    if (u !== null) {
      units.push(u);
      started = true;
    } else if (started) {
      break;
    }
  }

  if (units.length === 0) return null;
  units.sort((a, b) => a - b);
  const estUnit = units[units.length >> 1];
  const rawN = boxW / estUnit;
  const k = Math.max(0, Math.min(39, Math.round((rawN - 21.0) / 4.0)));
  const n = 21 + 4 * k;

  if (Math.abs(rawN - n) > 2.0 || Math.abs(boxH - boxW) > Math.max(3.0, 0.05 * boxW)) {
    return null;
  }

  const cellH = boxH / n;
  const cellW = boxW / n;
  const rgbGrid = new Float64Array(n * n * 3);

  for (let r = 0; r < n; r++) {
    const y0 = r * cellH;
    const iy0 = Math.max(0, Math.min(boxH - 1, Math.floor(y0 + 0.25 * cellH)));
    const iy1 = Math.max(iy0 + 1, Math.min(boxH, Math.ceil(y0 + 0.75 * cellH)));
    for (let c = 0; c < n; c++) {
      const x0 = c * cellW;
      const ix0 = Math.max(0, Math.min(boxW - 1, Math.floor(x0 + 0.25 * cellW)));
      const ix1 = Math.max(ix0 + 1, Math.min(boxW, Math.ceil(x0 + 0.75 * cellW)));
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      const area = (iy1 - iy0) * (ix1 - ix0);
      for (let yy = iy0; yy < iy1; yy++) {
        const srcRow = (r0 + yy) * width;
        for (let xx = ix0; xx < ix1; xx++) {
          const p = (srcRow + c0 + xx) * 4;
          sumR += rgba[p];
          sumG += rgba[p + 1];
          sumB += rgba[p + 2];
        }
      }
      const dst = (r * n + c) * 3;
      rgbGrid[dst] = sumR / area;
      rgbGrid[dst + 1] = sumG / area;
      rgbGrid[dst + 2] = sumB / area;
    }
  }

  return { rgbGrid, size: n, box: { r0, r1, c0, c1 } };
}

/**
 * Clean PNG / zero-margin / tiny-module fast path matching Python image_io.py.
 */
export function cleanImageToRgbGrid(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): { readonly rgbGrid: Float64Array; readonly size: number } | null {
  const res = cleanImageToRgbGridAndBox(rgba, width, height);
  return res ? { rgbGrid: res.rgbGrid, size: res.size } : null;
}

const HORIZ_STRIP_OFFSETS: readonly number[] = [0.3, 0.4, 0.5, 0.6, 0.7];

export function createHomographySubRowSampler(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  h: HomographyMatrix,
): SubRowSampler {
  return (stripRows, stripCols, isDown, subPx) => {
    const m = stripRows.length;
    const total = m * subPx;
    const samplesRgb = new Float64Array(total * 3);
    const sampleRowCoords = new Float64Array(total);
    const sampleColCoords = new Float64Array(total);
    const invH = 1.0 / HORIZ_STRIP_OFFSETS.length;

    for (let i = 0; i < m; i++) {
      const r = stripRows[i];
      const c = stripCols[i];
      const down = isDown[i] !== 0;
      for (let step = 0; step < subPx; step++) {
        const yFrac = down
          ? (step + 0.5) / subPx
          : (subPx - 1 - step + 0.5) / subPx;
        const rc = r + yFrac;
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        for (let k = 0; k < HORIZ_STRIP_OFFSETS.length; k++) {
          const pt = applyHomography(h, c + HORIZ_STRIP_OFFSETS[k], rc);
          const [sr, sg, sb] = bilinearRgb(rgba, width, height, pt.x - 0.5, pt.y - 0.5);
          sumR += sr;
          sumG += sg;
          sumB += sb;
        }
        const idx = i * subPx + step;
        sampleRowCoords[idx] = rc;
        sampleColCoords[idx] = c;
        samplesRgb[idx * 3] = sumR * invH;
        samplesRgb[idx * 3 + 1] = sumG * invH;
        samplesRgb[idx * 3 + 2] = sumB * invH;
      }
    }
    return { samplesRgb, sampleRowCoords, sampleColCoords };
  };
}

export function createMeshSubRowSampler(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  mesh: AlignmentMesh,
  n: number,
): SubRowSampler {
  const maxCell = mesh.k - 2;
  const cellIdxForCoord = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let ci = 0;
    for (let c = 1; c <= maxCell; c++) {
      if (i >= mesh.coords[c]) ci = c;
    }
    cellIdxForCoord[i] = ci;
  }
  const stride = mesh.k - 1;

  return (stripRows, stripCols, isDown, subPx) => {
    const m = stripRows.length;
    const total = m * subPx;
    const samplesRgb = new Float64Array(total * 3);
    const sampleRowCoords = new Float64Array(total);
    const sampleColCoords = new Float64Array(total);
    const invH = 1.0 / HORIZ_STRIP_OFFSETS.length;

    for (let i = 0; i < m; i++) {
      const r = stripRows[i];
      const c = stripCols[i];
      const down = isDown[i] !== 0;
      const h = mesh.cellH[cellIdxForCoord[r] * stride + cellIdxForCoord[c]];
      for (let step = 0; step < subPx; step++) {
        const yFrac = down
          ? (step + 0.5) / subPx
          : (subPx - 1 - step + 0.5) / subPx;
        const rc = r + yFrac;
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        for (let k = 0; k < HORIZ_STRIP_OFFSETS.length; k++) {
          const pt = applyHomography(h, c + HORIZ_STRIP_OFFSETS[k], rc);
          const [sr, sg, sb] = bilinearRgb(rgba, width, height, pt.x - 0.5, pt.y - 0.5);
          sumR += sr;
          sumG += sg;
          sumB += sb;
        }
        const idx = i * subPx + step;
        sampleRowCoords[idx] = rc;
        sampleColCoords[idx] = c;
        samplesRgb[idx * 3] = sumR * invH;
        samplesRgb[idx * 3 + 1] = sumG * invH;
        samplesRgb[idx * 3 + 2] = sumB * invH;
      }
    }
    return { samplesRgb, sampleRowCoords, sampleColCoords };
  };
}

export function createCleanBoxSubRowSampler(
  rgba: Uint8ClampedArray,
  width: number,
  box: CleanBoxBounds,
  n: number,
): SubRowSampler {
  const boxH = box.r1 - box.r0 + 1;
  const boxW = box.c1 - box.c0 + 1;
  const cellH = boxH / n;
  const cellW = boxW / n;

  return (stripRows, stripCols, isDown, subPx) => {
    const colMeans = new Float64Array(n * boxH * 3);
    for (let c = 0; c < n; c++) {
      const x0 = c * cellW;
      const ix0 = Math.max(0, Math.min(boxW - 1, Math.floor(x0 + 0.25 * cellW)));
      const ix1 = Math.max(ix0 + 1, Math.min(boxW, Math.ceil(x0 + 0.75 * cellW)));
      const spanX = ix1 - ix0;
      const colOff = c * boxH * 3;
      for (let yy = 0; yy < boxH; yy++) {
        const srcRow = (box.r0 + yy) * width;
        let sr = 0;
        let sg = 0;
        let sb = 0;
        for (let xx = ix0; xx < ix1; xx++) {
          const p = (srcRow + box.c0 + xx) * 4;
          sr += rgba[p];
          sg += rgba[p + 1];
          sb += rgba[p + 2];
        }
        const dst = colOff + yy * 3;
        colMeans[dst] = sr / spanX;
        colMeans[dst + 1] = sg / spanX;
        colMeans[dst + 2] = sb / spanX;
      }
    }

    const m = stripRows.length;
    const total = m * subPx;
    const samplesRgb = new Float64Array(total * 3);
    const sampleRowCoords = new Float64Array(total);
    const sampleColCoords = new Float64Array(total);

    for (let i = 0; i < m; i++) {
      const r = stripRows[i];
      const c = stripCols[i];
      const down = isDown[i] !== 0;
      const colOff = c * boxH * 3;
      for (let step = 0; step < subPx; step++) {
        const yFrac = down
          ? (step + 0.5) / subPx
          : (subPx - 1 - step + 0.5) / subPx;
        const rc = r + yFrac;
        const yPx = Math.max(0, Math.min(boxH - 1, rc * cellH - 0.5));
        const y0 = Math.floor(yPx);
        const y1 = Math.min(boxH - 1, y0 + 1);
        const wy = yPx - y0;
        const p0 = colOff + y0 * 3;
        const p1 = colOff + y1 * 3;

        const idx = i * subPx + step;
        sampleRowCoords[idx] = rc;
        sampleColCoords[idx] = c;
        samplesRgb[idx * 3] = (1 - wy) * colMeans[p0] + wy * colMeans[p1];
        samplesRgb[idx * 3 + 1] = (1 - wy) * colMeans[p0 + 1] + wy * colMeans[p1 + 1];
        samplesRgb[idx * 3 + 2] = (1 - wy) * colMeans[p0 + 2] + wy * colMeans[p1 + 2];
      }
    }
    return { samplesRgb, sampleRowCoords, sampleColCoords };
  };
}

function measureVerticalFocusWithMapper(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  n: number,
  mapPoint: (col: number, row: number) => { readonly x: number; readonly y: number },
): number {
  const topPt = mapPoint(6.5, 8.0);
  const botPt = mapPoint(6.5, n - 8.0);
  const spanPxTotal = Math.hypot(botPt.x - topPt.x, botPt.y - topPt.y);
  const modPx = spanPxTotal / Math.max(1, n - 16);
  if (modPx < 2.5) return 1.0;

  const sampleLumaAt = (col: number, row: number): number => {
    const pt = mapPoint(col, row);
    const [r, g, b] = bilinearRgb(rgba, width, height, pt.x - 0.5, pt.y - 0.5);
    return 0.299 * r + 0.587 * g + 0.114 * b;
  };

  const dsMod = Math.max(0.03, Math.min(0.08, 0.7 / modPx));
  const halfMod = Math.min(0.28, 3.0 / modPx);
  const stepsHalf = Math.max(1, Math.round(halfMod / dsMod));
  const totalSamples = stepsHalf * 2 + 1;
  const spanIdx = Math.max(1, Math.min(totalSamples - 1, Math.round(2.0 / (dsMod * modPx))));
  const prof = new Float64Array(totalSamples);

  const stride = Math.max(1, Math.floor((n - 18) / 20));
  const scores: number[] = [];

  for (let r = 8; r < n - 9; r += stride) {
    const lPrev = sampleLumaAt(6.5, r + 0.5);
    const lNext = sampleLumaAt(6.5, r + 1.5);
    const fullC = Math.abs(lNext - lPrev);
    if (fullC < 0.05) continue;

    const yEdge = r + 1.0;
    for (let k = -stepsHalf; k <= stepsHalf; k++) {
      prof[k + stepsHalf] = sampleLumaAt(6.5, yEdge + k * dsMod);
    }
    let maxJump = 0;
    for (let i = 0; i + spanIdx < totalSamples; i++) {
      const jump = Math.abs(prof[i + spanIdx] - prof[i]);
      if (jump > maxJump) maxJump = jump;
    }
    scores.push(Math.min(1.0, maxJump / fullC));
  }

  if (scores.length === 0) return 1.0;
  scores.sort((a, b) => a - b);
  return scores[scores.length >> 1];
}

export function measureFocusSharpnessFromHomography(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  h: HomographyMatrix,
  n: number,
): number {
  return measureVerticalFocusWithMapper(rgba, width, height, n, (col, row) =>
    applyHomography(h, col, row),
  );
}

export function measureFocusSharpnessFromMesh(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  mesh: AlignmentMesh,
  n: number,
): number {
  const { cellIdxForCoord, stride } = buildMeshCellIndex(mesh, n);
  return measureVerticalFocusWithMapper(rgba, width, height, n, (col, row) => {
    const ri = Math.max(0, Math.min(n - 1, Math.floor(row)));
    const ci = Math.max(0, Math.min(n - 1, Math.floor(col)));
    const h = mesh.cellH[cellIdxForCoord[ri] * stride + cellIdxForCoord[ci]];
    return applyHomography(h, col, row);
  });
}

function buildMeshCellIndex(
  mesh: AlignmentMesh,
  n: number,
): { readonly cellIdxForCoord: Int32Array; readonly stride: number } {
  const maxCell = mesh.k - 2;
  const cellIdxForCoord = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let ci = 0;
    for (let c = 1; c <= maxCell; c++) {
      if (i >= mesh.coords[c]) ci = c;
    }
    cellIdxForCoord[i] = ci;
  }
  return { cellIdxForCoord, stride: mesh.k - 1 };
}

function measureStripNoiseWithMapper(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  n: number,
  mapPoint: (col: number, row: number) => { readonly x: number; readonly y: number },
): number {
  let version = 0;
  try {
    version = versionFromSize(n);
  } catch {
    return 0;
  }
  if (version < MIN_AUDIO_VERSION) return 0;

  const topPt = mapPoint(3.5, 0.0);
  const botPt = mapPoint(3.5, n);
  const modPx = Math.hypot(botPt.x - topPt.x, botPt.y - topPt.y) / n;
  if (modPx < 4.0) return 0;

  const wPt = mapPoint(3.5, 1.5);
  const kPt = mapPoint(3.5, 3.5);
  const wRgb = bilinearRgb(rgba, width, height, wPt.x - 0.5, wPt.y - 0.5);
  const kRgb = bilinearRgb(rgba, width, height, kPt.x - 0.5, kPt.y - 0.5);
  const span = Math.max(
    32.0,
    ((wRgb[0] - kRgb[0]) + (wRgb[1] - kRgb[1]) + (wRgb[2] - kRgb[2])) / 3.0,
  );

  const [tlPts] = audioPilotCoords(version);
  const stepsY = Math.max(3, Math.floor(0.56 * modPx));
  let diffSqSum = 0;
  let diffCount = 0;

  for (let pIdx = 1; pIdx < 8; pIdx++) {
    const [r, c] = tlPts[pIdx];
    const rowMeans = new Float64Array(stepsY * 3);
    for (let s = 0; s < stepsY; s++) {
      const rf = r + 0.22 + (0.56 * (s + 0.5)) / stepsY;
      let sr = 0;
      let sg = 0;
      let sb = 0;
      for (let hx = 0; hx < HORIZ_STRIP_OFFSETS.length; hx++) {
        const pt = mapPoint(c + HORIZ_STRIP_OFFSETS[hx], rf);
        const [pr, pg, pb] = bilinearRgb(rgba, width, height, pt.x - 0.5, pt.y - 0.5);
        sr += pr;
        sg += pg;
        sb += pb;
      }
      const invH = 1.0 / (HORIZ_STRIP_OFFSETS.length * span);
      rowMeans[s * 3] = sr * invH;
      rowMeans[s * 3 + 1] = sg * invH;
      rowMeans[s * 3 + 2] = sb * invH;
    }
    for (let s = 1; s < stepsY; s++) {
      for (let ch = 0; ch < 3; ch++) {
        const d = rowMeans[s * 3 + ch] - rowMeans[(s - 1) * 3 + ch];
        diffSqSum += d * d;
        diffCount++;
      }
    }
  }
  return diffCount > 0 ? Math.sqrt(diffSqSum / diffCount) / Math.SQRT2 : 0;
}

export function measureStripNoiseFromHomography(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  h: HomographyMatrix,
  n: number,
): number {
  return measureStripNoiseWithMapper(rgba, width, height, n, (col, row) =>
    applyHomography(h, col, row),
  );
}

export function measureStripNoiseFromMesh(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  mesh: AlignmentMesh,
  n: number,
): number {
  const { cellIdxForCoord, stride } = buildMeshCellIndex(mesh, n);
  return measureStripNoiseWithMapper(rgba, width, height, n, (col, row) => {
    const ri = Math.max(0, Math.min(n - 1, Math.floor(row)));
    const ci = Math.max(0, Math.min(n - 1, Math.floor(col)));
    const h = mesh.cellH[cellIdxForCoord[ri] * stride + cellIdxForCoord[ci]];
    return applyHomography(h, col, row);
  });
}

export function measureStripNoiseFromCleanBox(
  rgba: Uint8ClampedArray,
  width: number,
  box: CleanBoxBounds,
  n: number,
): number {
  const boxH = box.r1 - box.r0 + 1;
  const boxW = box.c1 - box.c0 + 1;
  const cellH = boxH / n;
  const cellW = boxW / n;
  return measureStripNoiseWithMapper(rgba, width, box.r1 + 1, n, (col, row) => ({
    x: box.c0 + col * cellW,
    y: box.r0 + row * cellH,
  }));
}
