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

const CANONICAL_RGB_FLAT = new Float64Array(24);
const CANONICAL_LAB_FLAT = new Float64Array(24);
for (let k = 0; k < 8; k++) {
  const [r, g, b] = CANONICAL_RGB[k];
  const ko = k * 3;
  CANONICAL_RGB_FLAT[ko] = r;
  CANONICAL_RGB_FLAT[ko + 1] = g;
  CANONICAL_RGB_FLAT[ko + 2] = b;
  const [L, a, bLab] = rgbToLab(r, g, b);
  CANONICAL_LAB_FLAT[ko] = L;
  CANONICAL_LAB_FLAT[ko + 1] = a;
  CANONICAL_LAB_FLAT[ko + 2] = bLab;
}

interface CornerWhiteBlack {
  readonly whiteCorners: readonly [
    readonly [number, number, number],
    readonly [number, number, number],
    readonly [number, number, number],
  ];
  readonly blackCorners: readonly [
    readonly [number, number, number],
    readonly [number, number, number],
    readonly [number, number, number],
  ];
}

function extractFinderWhiteBlack(
  rgbGrid: Float64Array,
  n: number,
): CornerWhiteBlack {
  const origins: readonly [number, number][] = [
    [0, 0],
    [0, n - 7],
    [n - 7, 0],
  ];
  const whites: [number, number, number][] = [];
  const blacks: [number, number, number][] = [];
  const wLen = INNER_WHITE_OFFSETS.length;

  for (const [top, left] of origins) {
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
    blacks.push([br / 9.0, bg / 9.0, bb / 9.0]);

    let wr = 0;
    let wg = 0;
    let wb = 0;
    for (let i = 0; i < wLen; i++) {
      const [dr, dc] = INNER_WHITE_OFFSETS[i];
      const src = ((top + dr) * n + (left + dc)) * 3;
      wr += rgbGrid[src];
      wg += rgbGrid[src + 1];
      wb += rgbGrid[src + 2];
    }
    whites.push([wr / wLen, wg / wLen, wb / wLen]);
  }

  let minVal = Infinity;
  let maxVal = -Infinity;
  let maxDiff = 0;
  for (let i = 0; i < 3; i++) {
    for (let ch = 0; ch < 3; ch++) {
      const wv = whites[i][ch];
      const kv = blacks[i][ch];
      if (wv < minVal) minVal = wv;
      if (kv < minVal) minVal = kv;
      if (wv > maxVal) maxVal = wv;
      if (kv > maxVal) maxVal = kv;
      const diff = Math.abs(wv - kv);
      if (diff > maxDiff) maxDiff = diff;
    }
  }
  if (maxVal - minVal <= 1e-6 || maxDiff <= 1e-6) {
    throw new DecodeError("Finder white/black patches have zero dynamic range");
  }

  return {
    whiteCorners: [whites[0], whites[1], whites[2]],
    blackCorners: [blacks[0], blacks[1], blacks[2]],
  };
}

function normalizeRgbGrid(
  rgbGrid: Float64Array,
  n: number,
  corners: CornerWhiteBlack,
  spatialInterpolation: boolean,
): Float64Array {
  const { whiteCorners, blackCorners } = corners;
  const norm = new Float64Array(n * n * 3);
  const span = n - 7.0;

  const wMean: [number, number, number] = [
    (whiteCorners[0][0] + whiteCorners[1][0] + whiteCorners[2][0]) / 3.0,
    (whiteCorners[0][1] + whiteCorners[1][1] + whiteCorners[2][1]) / 3.0,
    (whiteCorners[0][2] + whiteCorners[1][2] + whiteCorners[2][2]) / 3.0,
  ];
  const kMean: [number, number, number] = [
    (blackCorners[0][0] + blackCorners[1][0] + blackCorners[2][0]) / 3.0,
    (blackCorners[0][1] + blackCorners[1][1] + blackCorners[2][1]) / 3.0,
    (blackCorners[0][2] + blackCorners[1][2] + blackCorners[2][2]) / 3.0,
  ];

  for (let r = 0; r < n; r++) {
    const v = (r - 3.0) / span;
    for (let c = 0; c < n; c++) {
      const u = (c - 3.0) / span;
      const base = (r * n + c) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const wVal = spatialInterpolation
          ? whiteCorners[0][ch] +
            u * (whiteCorners[1][ch] - whiteCorners[0][ch]) +
            v * (whiteCorners[2][ch] - whiteCorners[0][ch])
          : wMean[ch];
        const bVal = spatialInterpolation
          ? blackCorners[0][ch] +
            u * (blackCorners[1][ch] - blackCorners[0][ch]) +
            v * (blackCorners[2][ch] - blackCorners[0][ch])
          : kMean[ch];
        const d = wVal - bVal;
        const denom = Math.abs(d) > 1e-3 ? d : 1.0;
        norm[base + ch] = ((rgbGrid[base + ch] - bVal) / denom) * 255.0;
      }
    }
  }
  return norm;
}

function rgbGridToLabGrid(rgbGrid: Float64Array, nn: number): Float64Array {
  const labGrid = new Float64Array(nn * 3);
  for (let i = 0; i < nn; i++) {
    const base = i * 3;
    const [L, a, b] = rgbToLab(rgbGrid[base], rgbGrid[base + 1], rgbGrid[base + 2]);
    labGrid[base] = L;
    labGrid[base + 1] = a;
    labGrid[base + 2] = b;
  }
  return labGrid;
}

function fitKmeansCentroids(
  featureGrid: Float64Array,
  nn: number,
  prior: Float64Array,
  iterations = 4,
  priorWeight = 1.0,
  lWeight = 1.0,
): Float64Array {
  const centroids = new Float64Array(prior);
  const sums = new Float64Array(24);
  const counts = new Int32Array(8);

  for (let iter = 0; iter < iterations; iter++) {
    sums.fill(0);
    counts.fill(0);

    for (let i = 0; i < nn; i++) {
      const base = i * 3;
      const f0 = featureGrid[base];
      const f1 = featureGrid[base + 1];
      const f2 = featureGrid[base + 2];

      let bestK = 0;
      let bestDist = Infinity;
      for (let k = 0; k < 8; k++) {
        const ko = k * 3;
        const d0 = f0 - centroids[ko];
        const d1 = f1 - centroids[ko + 1];
        const d2 = f2 - centroids[ko + 2];
        const dist = lWeight * d0 * d0 + d1 * d1 + d2 * d2;
        if (dist < bestDist) {
          bestDist = dist;
          bestK = k;
        }
      }

      const ko = bestK * 3;
      sums[ko] += f0;
      sums[ko + 1] += f1;
      sums[ko + 2] += f2;
      counts[bestK]++;
    }

    for (let k = 0; k < 8; k++) {
      const ko = k * 3;
      const denom = priorWeight + counts[k];
      centroids[ko] = (priorWeight * prior[ko] + sums[ko]) / denom;
      centroids[ko + 1] = (priorWeight * prior[ko + 1] + sums[ko + 1]) / denom;
      centroids[ko + 2] = (priorWeight * prior[ko + 2] + sums[ko + 2]) / denom;
    }
  }

  return centroids;
}

function classifyFeatures(
  featureGrid: Float64Array,
  nn: number,
  centroids: Float64Array,
  lWeight = 1.0,
): Uint8Array {
  const cmyOut = new Uint8Array(nn * 3);
  for (let i = 0; i < nn; i++) {
    const base = i * 3;
    const f0 = featureGrid[base];
    const f1 = featureGrid[base + 1];
    const f2 = featureGrid[base + 2];

    let bestK = 0;
    let bestDist = Infinity;
    for (let k = 0; k < 8; k++) {
      const ko = k * 3;
      const d0 = f0 - centroids[ko];
      const d1 = f1 - centroids[ko + 1];
      const d2 = f2 - centroids[ko + 2];
      const dist = lWeight * d0 * d0 + d1 * d1 + d2 * d2;
      if (dist < bestDist) {
        bestDist = dist;
        bestK = k;
      }
    }

    const [cc, mm, yy] = CANONICAL_CMY[bestK];
    cmyOut[base] = cc;
    cmyOut[base + 1] = mm;
    cmyOut[base + 2] = yy;
  }
  return cmyOut;
}

function classifyWbChannel(
  rgbGrid: Float64Array,
  n: number,
  corners: CornerWhiteBlack,
): Uint8Array {
  const { whiteCorners, blackCorners } = corners;
  const cmyOut = new Uint8Array(n * n * 3);
  const span = n - 7.0;

  for (let r = 0; r < n; r++) {
    const v = (r - 3.0) / span;
    for (let c = 0; c < n; c++) {
      const u = (c - 3.0) / span;
      const base = (r * n + c) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const wVal =
          whiteCorners[0][ch] +
          u * (whiteCorners[1][ch] - whiteCorners[0][ch]) +
          v * (whiteCorners[2][ch] - whiteCorners[0][ch]);
        const bVal =
          blackCorners[0][ch] +
          u * (blackCorners[1][ch] - blackCorners[0][ch]) +
          v * (blackCorners[2][ch] - blackCorners[0][ch]);
        const mid = 0.5 * (wVal + bVal);
        cmyOut[base + ch] = rgbGrid[base + ch] < mid ? 1 : 0;
      }
    }
  }
  return cmyOut;
}

export function extractFinderPalettes(
  rgbGrid: Float64Array,
  n: number,
): readonly [Float64Array, Float64Array, Float64Array] {
  const corners = extractFinderWhiteBlack(rgbGrid, n);
  const normRgb = normalizeRgbGrid(rgbGrid, n, corners, true);
  const centroids = fitKmeansCentroids(normRgb, n * n, CANONICAL_RGB_FLAT, 4, 1.0, 1.0);

  const pTL = new Float64Array(24);
  const pTR = new Float64Array(24);
  const pBL = new Float64Array(24);
  const cornerTargets = [
    [pTL, corners.whiteCorners[0], corners.blackCorners[0]],
    [pTR, corners.whiteCorners[1], corners.blackCorners[1]],
    [pBL, corners.whiteCorners[2], corners.blackCorners[2]],
  ] as const;

  for (const [pal, wC, kC] of cornerTargets) {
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
  if (rgbGrid.length !== n * n * 3) {
    throw new DecodeError(`Expected ${n * n * 3} RGB values, got ${rgbGrid.length}`);
  }
  try {
    versionFromSize(n);
  } catch (err) {
    throw new DecodeError((err as Error).message);
  }

  const corners = extractFinderWhiteBlack(rgbGrid, n);

  if (mode === "wb-channel") {
    return classifyWbChannel(rgbGrid, n, corners);
  }

  const nn = n * n;
  const spatial = mode !== "kmeans-lab-global";
  const normRgb = normalizeRgbGrid(rgbGrid, n, corners, spatial);

  if (mode === "kmeans-rgb") {
    const centroids = fitKmeansCentroids(normRgb, nn, CANONICAL_RGB_FLAT, 4, 1.0, 1.0);
    return classifyFeatures(normRgb, nn, centroids, 1.0);
  }

  const labGrid = rgbGridToLabGrid(normRgb, nn);

  if (mode === "norm-lab") {
    return classifyFeatures(labGrid, nn, CANONICAL_LAB_FLAT, 1.0);
  }

  const lWeight = mode === "kmeans-lab-chroma" ? 0.5 : 1.0;
  const centroids = fitKmeansCentroids(labGrid, nn, CANONICAL_LAB_FLAT, 4, 1.0, lWeight);
  return classifyFeatures(labGrid, nn, centroids, lWeight);
}
