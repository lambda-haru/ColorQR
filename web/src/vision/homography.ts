import { decodeVersionInfo } from "../core/formatInfo.ts";
import { ALIGNMENT_COORDS, gridSize } from "../core/spec.ts";
import type { FinderCenter } from "./finder.ts";

export interface Point2D {
  readonly x: number;
  readonly y: number;
}

/** 3x3 row-major homography matrix mapping grid (x=col, y=row) -> image (px, py). */
export type HomographyMatrix = Float64Array;

export function solveHomography(
  srcPts: readonly [Point2D, Point2D, Point2D, Point2D],
  dstPts: readonly [Point2D, Point2D, Point2D, Point2D],
): HomographyMatrix | null {
  const a = new Float64Array(8 * 9);

  for (let i = 0; i < 4; i++) {
    const sx = srcPts[i].x;
    const sy = srcPts[i].y;
    const dx = dstPts[i].x;
    const dy = dstPts[i].y;

    const r1 = i * 2 * 9;
    a[r1 + 0] = sx;
    a[r1 + 1] = sy;
    a[r1 + 2] = 1;
    a[r1 + 6] = -dx * sx;
    a[r1 + 7] = -dx * sy;
    a[r1 + 8] = dx;

    const r2 = (i * 2 + 1) * 9;
    a[r2 + 3] = sx;
    a[r2 + 4] = sy;
    a[r2 + 5] = 1;
    a[r2 + 6] = -dy * sx;
    a[r2 + 7] = -dy * sy;
    a[r2 + 8] = dy;
  }

  for (let col = 0; col < 8; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(a[col * 9 + col]);
    for (let row = col + 1; row < 8; row++) {
      const v = Math.abs(a[row * 9 + col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = row;
      }
    }
    if (maxVal < 1e-10) return null;

    if (pivotRow !== col) {
      for (let k = col; k < 9; k++) {
        const tmp = a[col * 9 + k];
        a[col * 9 + k] = a[pivotRow * 9 + k];
        a[pivotRow * 9 + k] = tmp;
      }
    }

    const diag = a[col * 9 + col];
    for (let k = col; k < 9; k++) {
      a[col * 9 + k] /= diag;
    }

    for (let row = 0; row < 8; row++) {
      if (row === col) continue;
      const factor = a[row * 9 + col];
      if (factor === 0) continue;
      for (let k = col; k < 9; k++) {
        a[row * 9 + k] -= factor * a[col * 9 + k];
      }
    }
  }

  const h = new Float64Array(9);
  for (let i = 0; i < 8; i++) h[i] = a[i * 9 + 8];
  h[8] = 1.0;
  return h;
}

export function applyHomography(h: HomographyMatrix, gx: number, gy: number): Point2D {
  const w = h[6] * gx + h[7] * gy + h[8];
  return {
    x: (h[0] * gx + h[1] * gy + h[2]) / w,
    y: (h[3] * gx + h[4] * gy + h[5]) / w,
  };
}

export function buildAffineHomography(
  tl: Point2D,
  tr: Point2D,
  bl: Point2D,
  n: number,
): HomographyMatrix | null {
  const brEst: Point2D = {
    x: tr.x + bl.x - tl.x,
    y: tr.y + bl.y - tl.y,
  };
  return solveHomography(
    [
      { x: 3.5, y: 3.5 },
      { x: n - 3.5, y: 3.5 },
      { x: 3.5, y: n - 3.5 },
      { x: n - 3.5, y: n - 3.5 },
    ],
    [tl, tr, bl, brEst],
  );
}

export function buildProjectiveInitialHomography(
  tl: FinderCenter,
  tr: FinderCenter,
  bl: FinderCenter,
  n: number,
): HomographyMatrix | null {
  const w0 = 1.0 / Math.max(1.0, tl.moduleSize);
  const w1 = 1.0 / Math.max(1.0, tr.moduleSize);
  const w2 = 1.0 / Math.max(1.0, bl.moduleSize);
  const w3 = w1 + w2 - w0;
  if (w3 <= 1e-4) return buildAffineHomography(tl, tr, bl, n);
  const brEst: Point2D = {
    x: (w1 * tr.x + w2 * bl.x - w0 * tl.x) / w3,
    y: (w1 * tr.y + w2 * bl.y - w0 * tl.y) / w3,
  };
  return solveHomography(
    [
      { x: 3.5, y: 3.5 },
      { x: n - 3.5, y: 3.5 },
      { x: 3.5, y: n - 3.5 },
      { x: n - 3.5, y: n - 3.5 },
    ],
    [tl, tr, bl, brEst],
  );
}

export function estimateGridSize(
  tl: FinderCenter,
  tr: FinderCenter,
  bl: FinderCenter,
): number {
  const avgMod = (tl.moduleSize + tr.moduleSize + bl.moduleSize) / 3.0;
  const dTop = Math.hypot(tr.x - tl.x, tr.y - tl.y);
  const dLeft = Math.hypot(bl.x - tl.x, bl.y - tl.y);
  const rawN = ((dTop + dLeft) * 0.5) / avgMod + 7.0;
  const k = Math.max(0, Math.min(39, Math.round((rawN - 21.0) / 4.0)));
  return 21 + 4 * k;
}

function sampleLumaBilinear(
  luma: Uint8Array,
  width: number,
  height: number,
  fx: number,
  fy: number,
): number {
  const cx = Math.max(0, Math.min(width - 1, fx));
  const cy = Math.max(0, Math.min(height - 1, fy));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const wx = cx - x0;
  const wy = cy - y0;
  return (
    (1 - wx) * (1 - wy) * luma[y0 * width + x0] +
    wx * (1 - wy) * luma[y0 * width + x1] +
    (1 - wx) * wy * luma[y1 * width + x0] +
    wx * wy * luma[y1 * width + x1]
  );
}

const SCORE_OFFSETS: readonly (readonly [number, number])[] = [
  [0.5, 0.5],
  [0.18, 0.18],
  [0.82, 0.18],
  [0.18, 0.82],
  [0.82, 0.82],
];

/**
 * Score how well homography `h` aligns monochrome timing patterns, white separators,
 * dark module, and outer finder B/W structures using 5-point edge-sensitive sampling.
 */
export function scoreGridAlignment(
  luma: Uint8Array,
  width: number,
  height: number,
  h: HomographyMatrix,
  n: number,
): number {
  const version = ((n - 21) >> 2) + 1;
  let darkSum = 0;
  let darkCount = 0;
  let lightSum = 0;
  let lightCount = 0;

  const sampleMod = (r: number, c: number, isDark: boolean) => {
    for (let s = 0; s < SCORE_OFFSETS.length; s++) {
      const [ox, oy] = SCORE_OFFSETS[s];
      const pt = applyHomography(h, c + ox, r + oy);
      if (pt.x < 1 || pt.x >= width - 1 || pt.y < 1 || pt.y >= height - 1) continue;
      const v = sampleLumaBilinear(luma, width, height, pt.x - 0.5, pt.y - 0.5);
      if (isDark) {
        darkSum += v;
        darkCount++;
      } else {
        lightSum += v;
        lightCount++;
      }
    }
  };

  // Timing patterns along row 6 and col 6 (subsample evenly on very large versions)
  const step = n > 65 ? 2 : 1;
  for (let i = 8; i < n - 8; i += step) {
    const isDark = (i & 1) === 0;
    sampleMod(6, i, isDark);
    sampleMod(i, 6, isDark);
  }

  // Dark module
  sampleMod(4 * version + 9, 8, true);

  // 1-module white separators around TR and BL finders
  for (let i = 0; i < 8; i++) {
    sampleMod(7, n - 8 + i, false);
    sampleMod(i, n - 8, false);
    sampleMod(n - 8, i, false);
    sampleMod(n - 8 + i, 7, false);
  }

  // Pure-B/W modules of TR and BL finders
  for (const [top, left] of [
    [0, n - 7],
    [n - 7, 0],
  ] as const) {
    for (const [dr, dc, dark] of [
      [0, 0, true],
      [0, 6, true],
      [6, 0, true],
      [6, 6, true],
      [1, 1, false],
      [1, 5, false],
      [5, 1, false],
      [5, 5, false],
      [3, 3, true],
      [2, 0, true],
      [2, 1, false],
      [2, 5, false],
      [2, 6, true],
      [0, 2, true],
      [1, 2, false],
      [5, 2, false],
      [6, 2, true],
    ] as const) {
      sampleMod(top + dr, left + dc, dark);
    }
  }

  if (darkCount === 0 || lightCount === 0) return -Infinity;
  return lightSum / lightCount - darkSum / darkCount;
}

export interface AlignmentMesh {
  readonly coords: readonly number[];
  readonly k: number;
  readonly cellH: readonly HomographyMatrix[];
}

function refineAlignmentAnchor(
  luma: Uint8Array,
  width: number,
  height: number,
  initH: HomographyMatrix,
  gx: number,
  gy: number,
  avgMod: number,
  searchRadius: number,
  minContrast: number,
): { readonly point: Point2D; readonly contrast: number } | null {
  const est = applyHomography(initH, gx, gy);
  const pRight = applyHomography(initH, gx + 1.0, gy);
  const pDown = applyHomography(initH, gx, gy + 1.0);
  const ux = pRight.x - est.x;
  const uy = pRight.y - est.y;
  const vx = pDown.x - est.x;
  const vy = pDown.y - est.y;

  const xMin = Math.max(3, Math.floor(est.x - searchRadius));
  const xMax = Math.min(width - 4, Math.ceil(est.x + searchRadius));
  const yMin = Math.max(3, Math.floor(est.y - searchRadius));
  const yMax = Math.min(height - 4, Math.ceil(est.y + searchRadius));
  if (xMin > xMax || yMin > yMax) return null;

  const evalTemplate = (px: number, py: number): number => {
    let darkSum = 0;
    let lightSum = 0;
    let centerLuma = 255;
    for (let dr = -2; dr <= 2; dr++) {
      for (let dc = -2; dc <= 2; dc++) {
        const sx = px + dc * ux + dr * vx - 0.5;
        const sy = py + dc * uy + dr * vy - 0.5;
        if (sx < 0 || sx >= width - 1 || sy < 0 || sy >= height - 1) {
          return -Infinity;
        }
        const v = sampleLumaBilinear(luma, width, height, sx, sy);
        const dist = Math.max(Math.abs(dr), Math.abs(dc));
        if (dist === 1) {
          lightSum += v;
        } else {
          darkSum += v;
          if (dr === 0 && dc === 0) centerLuma = v;
        }
      }
    }
    const lightMean = lightSum / 8.0;
    const darkMean = (darkSum + 2.0 * centerLuma) / 19.0;
    if (centerLuma >= lightMean - 10.0) return -Infinity;
    return lightMean - darkMean;
  };

  const coarseStep = Math.max(1, Math.floor(avgMod * 0.4));
  let bestScore = -Infinity;
  let bestX = est.x;
  let bestY = est.y;

  for (let py = yMin; py <= yMax; py += coarseStep) {
    for (let px = xMin; px <= xMax; px += coarseStep) {
      const c = evalTemplate(px + 0.5, py + 0.5);
      if (c === -Infinity) continue;
      const distPen = (Math.hypot(px - est.x, py - est.y) / (avgMod + 1e-6)) * 1.5;
      const score = c - distPen;
      if (score > bestScore) {
        bestScore = score;
        bestX = px + 0.5;
        bestY = py + 0.5;
      }
    }
  }

  if (bestScore < minContrast - 5) return null;

  const fineRad = Math.max(2, coarseStep + 1);
  let fineBest = -Infinity;
  let fineX = bestX;
  let fineY = bestY;
  for (let dy = -fineRad; dy <= fineRad; dy += 0.5) {
    for (let dx = -fineRad; dx <= fineRad; dx += 0.5) {
      const c = evalTemplate(bestX + dx, bestY + dy);
      if (c > fineBest) {
        fineBest = c;
        fineX = bestX + dx;
        fineY = bestY + dy;
      }
    }
  }

  if (fineBest < minContrast) return null;
  return { point: { x: fineX, y: fineY }, contrast: fineBest };
}

/**
 * Search near the predicted bottom-right alignment pattern center (N - 6.5, N - 6.5)
 * using 5x5 monochrome luma template contrast, returning refined center and score.
 */
export function findBottomRightAlignment(
  luma: Uint8Array,
  width: number,
  height: number,
  initH: HomographyMatrix,
  n: number,
  avgMod: number,
): { readonly point: Point2D; readonly contrast: number } | null {
  if (n === 21) return null;
  const searchRadius = Math.max(
    8,
    Math.min(Math.round(Math.min(width, height) * 0.25), Math.round(n * 0.14 * avgMod)),
  );
  return refineAlignmentAnchor(
    luma,
    width,
    height,
    initH,
    n - 6.5,
    n - 6.5,
    avgMod,
    searchRadius,
    25,
  );
}

/**
 * Attempt to read monochrome 18-bit BCH(18,6) Version Info directly adjacent
 * to BL and TR finders (valid for V7..V40) to pinpoint exact grid size.
 */
export function readVersionFromFinders(
  luma: Uint8Array,
  width: number,
  height: number,
  tl: Point2D,
  tr: Point2D,
  bl: Point2D,
  nEst: number,
): number | null {
  if (nEst < 37) return null;
  const span = Math.max(14, nEst - 7);
  const ux = (tr.x - tl.x) / span;
  const uy = (tr.y - tl.y) / span;
  const vx = (bl.x - tl.x) / span;
  const vy = (bl.y - tl.y) / span;

  const sampleSafe = (px: number, py: number): number | null => {
    if (px < 1 || px >= width - 1 || py < 1 || py >= height - 1) return null;
    return sampleLumaBilinear(luma, width, height, px - 0.5, py - 0.5);
  };

  const localThresh = (center: Point2D): number | null => {
    const dark = sampleSafe(center.x, center.y);
    const l1 = sampleSafe(center.x + 2 * ux, center.y + 2 * uy);
    const l2 = sampleSafe(center.x - 2 * ux, center.y - 2 * uy);
    const l3 = sampleSafe(center.x + 2 * vx, center.y + 2 * vy);
    const l4 = sampleSafe(center.x - 2 * vx, center.y - 2 * vy);
    if (dark === null || l1 === null || l2 === null || l3 === null || l4 === null) {
      return null;
    }
    return 0.5 * (dark + 0.25 * (l1 + l2 + l3 + l4));
  };

  const threshBl = localThresh(bl);
  const threshTr = localThresh(tr);
  if (threshBl === null || threshTr === null) return null;

  let v1 = 0;
  let v2 = 0;
  for (let i = 0; i < 18; i++) {
    const dr1 = -7.0 + (i % 3);
    const dc1 = ((i / 3) | 0) - 3.0;
    const p1x = bl.x + dc1 * ux + dr1 * vx;
    const p1y = bl.y + dc1 * uy + dr1 * vy;
    const s1 = sampleSafe(p1x, p1y);
    if (s1 === null) return null;
    if (s1 < threshBl) v1 |= 1 << i;

    const dr2 = ((i / 3) | 0) - 3.0;
    const dc2 = -7.0 + (i % 3);
    const p2x = tr.x + dc2 * ux + dr2 * vx;
    const p2y = tr.y + dc2 * uy + dr2 * vy;
    const s2 = sampleSafe(p2x, p2y);
    if (s2 === null) return null;
    if (s2 < threshTr) v2 |= 1 << i;
  }

  try {
    const dec = decodeVersionInfo([v1, v2]);
    if (dec.totalBitErrors <= 6) {
      return dec.version;
    }
  } catch {
    return null;
  }
  return null;
}

/**
 * Build a piecewise local-homography mesh across all alignment pattern anchors
 * for V7..V40, compensating for optical lens barrel/pincushion distortion.
 */
export function buildAlignmentMesh(
  luma: Uint8Array,
  width: number,
  height: number,
  hGlobalDet: HomographyMatrix,
  tlDet: Point2D,
  trDet: Point2D,
  blDet: Point2D,
  version: number,
  avgModDet: number,
  brAlignDet?: Point2D | null,
  coordScale = 1.0,
): AlignmentMesh | null {
  const coords = ALIGNMENT_COORDS[version];
  if (!coords || coords.length < 3) return null;
  const k = coords.length;
  const n = gridSize(version);
  const searchRadius = Math.max(4, Math.round(avgModDet * 3.0));

  const scalePt = (p: Point2D): Point2D =>
    coordScale === 1.0 ? p : { x: p.x * coordScale, y: p.y * coordScale };

  const gridPts: Point2D[] = new Array(k * k);
  const imgPts: Point2D[] = new Array(k * k);

  for (let ri = 0; ri < k; ri++) {
    for (let ci = 0; ci < k; ci++) {
      const idx = ri * k + ci;
      if (ri === 0 && ci === 0) {
        gridPts[idx] = { x: 3.5, y: 3.5 };
        imgPts[idx] = scalePt(tlDet);
      } else if (ri === 0 && ci === k - 1) {
        gridPts[idx] = { x: n - 3.5, y: 3.5 };
        imgPts[idx] = scalePt(trDet);
      } else if (ri === k - 1 && ci === 0) {
        gridPts[idx] = { x: 3.5, y: n - 3.5 };
        imgPts[idx] = scalePt(blDet);
      } else {
        const gx = coords[ci] + 0.5;
        const gy = coords[ri] + 0.5;
        gridPts[idx] = { x: gx, y: gy };
        if (ri === k - 1 && ci === k - 1 && brAlignDet) {
          imgPts[idx] = scalePt(brAlignDet);
        } else {
          const found = refineAlignmentAnchor(
            luma,
            width,
            height,
            hGlobalDet,
            gx,
            gy,
            avgModDet,
            searchRadius,
            20,
          );
          imgPts[idx] = scalePt(found ? found.point : applyHomography(hGlobalDet, gx, gy));
        }
      }
    }
  }

  const hFallback =
    solveHomography(
      [
        { x: 3.5, y: 3.5 },
        { x: n - 3.5, y: 3.5 },
        { x: 3.5, y: n - 3.5 },
        { x: n - 3.5, y: n - 3.5 },
      ],
      [
        scalePt(tlDet),
        scalePt(trDet),
        scalePt(blDet),
        scalePt(applyHomography(hGlobalDet, n - 3.5, n - 3.5)),
      ],
    ) ?? hGlobalDet;

  const cellH: HomographyMatrix[] = new Array((k - 1) * (k - 1));
  for (let ri = 0; ri < k - 1; ri++) {
    for (let ci = 0; ci < k - 1; ci++) {
      const i00 = ri * k + ci;
      const i01 = ri * k + ci + 1;
      const i10 = (ri + 1) * k + ci;
      const i11 = (ri + 1) * k + ci + 1;
      cellH[ri * (k - 1) + ci] =
        solveHomography(
          [gridPts[i00], gridPts[i01], gridPts[i10], gridPts[i11]],
          [imgPts[i00], imgPts[i01], imgPts[i10], imgPts[i11]],
        ) ?? hFallback;
    }
  }

  return { coords, k, cellH };
}

/**
 * Coarse-to-fine refinement of the 4th corner BR = (N - 3.5, N - 3.5)
 * using monochrome function-pattern contrast when no alignment pattern is available.
 */
export function refineBrCornerByFunctionPatterns(
  luma: Uint8Array,
  width: number,
  height: number,
  tl: Point2D,
  tr: Point2D,
  bl: Point2D,
  initBr: Point2D,
  n: number,
  avgMod: number,
): HomographyMatrix | null {
  const srcPts: [Point2D, Point2D, Point2D, Point2D] = [
    { x: 3.5, y: 3.5 },
    { x: n - 3.5, y: 3.5 },
    { x: 3.5, y: n - 3.5 },
    { x: n - 3.5, y: n - 3.5 },
  ];

  let curBr = initBr;
  let bestH = solveHomography(srcPts, [tl, tr, bl, curBr]);
  if (!bestH) return null;
  let bestScore = scoreGridAlignment(luma, width, height, bestH, n);

  for (const step of [avgMod * 1.1, avgMod * 0.45, avgMod * 0.18, avgMod * 0.08]) {
    let improved = true;
    let iters = 0;
    while (improved && iters < 24) {
      improved = false;
      iters++;
      const center = curBr;
      for (const [ox, oy] of [
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1],
        [-1, -1],
        [1, -1],
        [-1, 1],
        [1, 1],
      ] as const) {
        const candBr = { x: center.x + ox * step, y: center.y + oy * step };
        const candH = solveHomography(srcPts, [tl, tr, bl, candBr]);
        if (!candH) continue;
        const sc = scoreGridAlignment(luma, width, height, candH, n);
        if (sc > bestScore + 0.05) {
          bestScore = sc;
          bestH = candH;
          curBr = candBr;
          improved = true;
        }
      }
    }
  }

  return bestH;
}
