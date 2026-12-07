export interface FinderCenter {
  x: number;
  y: number;
  moduleSize: number;
  count: number;
  contrast?: number;
}

export interface FinderTriple {
  readonly tl: FinderCenter;
  readonly tr: FinderCenter;
  readonly bl: FinderCenter;
  readonly score: number;
}

function checkRatio11311(stateCount: readonly number[]): number | null {
  const total =
    stateCount[0] + stateCount[1] + stateCount[2] + stateCount[3] + stateCount[4];
  if (total < 7) return null;
  const unit = total / 7.0;
  const maxVar = unit < 2.5 ? 0.9 : unit * 0.55;
  const maxVar3 = unit < 2.5 ? 1.65 : 3.0 * maxVar;
  if (
    Math.abs(stateCount[0] - unit) <= maxVar &&
    Math.abs(stateCount[1] - unit) <= maxVar &&
    Math.abs(stateCount[2] - 3.0 * unit) <= maxVar3 &&
    Math.abs(stateCount[3] - unit) <= maxVar &&
    Math.abs(stateCount[4] - unit) <= maxVar
  ) {
    return total;
  }
  return null;
}

function centerFromEnd(stateCount: readonly number[], end: number): number {
  return end - stateCount[4] - stateCount[3] - stateCount[2] * 0.5;
}

function crossCheck1D(
  binary: Uint8Array,
  width: number,
  height: number,
  startX: number,
  startY: number,
  dx: number,
  dy: number,
  maxCount: number,
  origTotal: number,
): { readonly center: number; readonly total: number } | null {
  const counts = [0, 0, 0, 0, 0];
  let i = 0;

  // Walk backward from start
  let x = startX;
  let y = startY;
  while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 1 && counts[2] <= maxCount) {
    counts[2]++;
    x -= dx;
    y -= dy;
  }
  if (counts[2] === 0 || counts[2] > maxCount) return null;

  while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 0 && counts[1] <= maxCount) {
    counts[1]++;
    x -= dx;
    y -= dy;
  }
  if (counts[1] === 0 || counts[1] > maxCount) return null;

  while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 1 && counts[0] <= maxCount) {
    counts[0]++;
    x -= dx;
    y -= dy;
  }
  if (counts[0] === 0 || counts[0] > maxCount) return null;

  // Walk forward from start + step
  x = startX + dx;
  y = startY + dy;
  while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 1 && counts[2] <= maxCount) {
    counts[2]++;
    x += dx;
    y += dy;
  }
  if (counts[2] > maxCount) return null;

  while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 0 && counts[3] <= maxCount) {
    counts[3]++;
    x += dx;
    y += dy;
  }
  if (counts[3] === 0 || counts[3] > maxCount) return null;

  while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 1 && counts[4] <= maxCount) {
    counts[4]++;
    x += dx;
    y += dy;
  }
  if (counts[4] === 0 || counts[4] > maxCount) return null;

  const total = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
  if (5 * Math.abs(total - origTotal) >= 2 * origTotal) return null;
  if (checkRatio11311(counts) === null) return null;

  // Compute step index of end relative to start
  i = dx !== 0 ? x - startX : y - startY;
  // Adjust for sign when dx/dy = -1 (not used here since forward step is +1)
  const centerOffset = centerFromEnd(counts, i);
  return { center: (dx !== 0 ? startX : startY) + centerOffset, total };
}

function crossCheckDiagonal(
  binary: Uint8Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  maxCount: number,
  origTotal: number,
): boolean {
  for (const [dx, dy] of [
    [1, 1],
    [1, -1],
  ] as const) {
    const counts = [0, 0, 0, 0, 0];
    let x = cx;
    let y = cy;
    while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 1 && counts[2] <= maxCount) {
      counts[2]++;
      x -= dx;
      y -= dy;
    }
    if (counts[2] === 0) continue;
    while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 0 && counts[1] <= maxCount) {
      counts[1]++;
      x -= dx;
      y -= dy;
    }
    if (counts[1] === 0) continue;
    while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 1 && counts[0] <= maxCount) {
      counts[0]++;
      x -= dx;
      y -= dy;
    }
    if (counts[0] === 0) continue;

    x = cx + dx;
    y = cy + dy;
    while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 1 && counts[2] <= maxCount) {
      counts[2]++;
      x += dx;
      y += dy;
    }
    while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 0 && counts[3] <= maxCount) {
      counts[3]++;
      x += dx;
      y += dy;
    }
    if (counts[3] === 0) continue;
    while (x >= 0 && x < width && y >= 0 && y < height && binary[y * width + x] === 1 && counts[4] <= maxCount) {
      counts[4]++;
      x += dx;
      y += dy;
    }
    if (counts[4] === 0) continue;

    const total = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
    if (Math.abs(total - origTotal) < 0.7 * origTotal && checkRatio11311(counts) !== null) {
      return true;
    }
  }
  return false;
}

function sampleLumaBilinearClamped(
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

/**
 * Measure 7x7 monochrome finder contrast in grayscale around candidate (cx, cy).
 */
export function evaluateFinderGrayscaleContrast(
  luma: Uint8Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  modSize: number,
): number {
  let coreSum = 0;
  let ringSum = 0;
  let outerSum = 0;

  for (let dr = -3; dr <= 3; dr++) {
    for (let dc = -3; dc <= 3; dc++) {
      const sx = cx + dc * modSize - 0.5;
      const sy = cy + dr * modSize - 0.5;
      if (sx < -0.5 || sx > width - 0.5 || sy < -0.5 || sy > height - 0.5) {
        return -Infinity;
      }
      const v = sampleLumaBilinearClamped(luma, width, height, sx, sy);
      const dist = Math.max(Math.abs(dr), Math.abs(dc));
      if (dist <= 1) coreSum += v;
      else if (dist === 2) ringSum += v;
      else outerSum += v;
    }
  }

  const coreDark = coreSum / 9.0;
  const ringLight = ringSum / 16.0;
  const outerDark = outerSum / 24.0;
  if (ringLight - coreDark < 8.0 || ringLight - outerDark < 6.0) {
    return -Infinity;
  }
  return (
    Math.min(ringLight - coreDark, ringLight - outerDark) +
    0.5 * (ringLight - 0.5 * (coreDark + outerDark))
  );
}

export function detectFinderCenters(
  binary: Uint8Array,
  width: number,
  height: number,
  rowStep?: number,
  luma?: Uint8Array,
): FinderCenter[] {
  const clusters: FinderCenter[] = [];
  const step = rowStep ?? Math.max(1, Math.floor(height / 360));

  const tryRegister = (stateCount: number[], y: number, endX: number) => {
    const totalH = checkRatio11311(stateCount);
    if (totalH === null) return;
    const cx0 = centerFromEnd(stateCount, endX);
    const ix0 = Math.round(cx0);
    if (ix0 < 0 || ix0 >= width) return;

    const vCheck = crossCheck1D(
      binary,
      width,
      height,
      ix0,
      y,
      0,
      1,
      stateCount[2] * 2 + 2,
      totalH,
    );
    if (!vCheck) return;
    const iy = Math.round(vCheck.center);
    if (iy < 0 || iy >= height) return;

    const hCheck = crossCheck1D(
      binary,
      width,
      height,
      ix0,
      iy,
      1,
      0,
      stateCount[2] * 2 + 2,
      vCheck.total,
    );
    if (!hCheck) return;
    const ix = Math.round(hCheck.center);
    if (ix < 0 || ix >= width) return;

    const estMod = (hCheck.total + vCheck.total) / 14.0;
    const cx = hCheck.center;
    const cy = vCheck.center;
    let contrast: number | undefined;

    const diagOk = crossCheckDiagonal(
      binary,
      width,
      height,
      ix,
      iy,
      Math.ceil(hCheck.total * 0.6),
      hCheck.total,
    );
    if (luma) {
      const cVal = evaluateFinderGrayscaleContrast(luma, width, height, cx, cy, estMod);
      if (Number.isFinite(cVal)) {
        contrast = cVal;
      }
      if (!diagOk && (estMod >= 2.3 || (contrast ?? -Infinity) < 14.0)) {
        return;
      }
      if (estMod < 2.3 && (contrast ?? -Infinity) < 10.0) {
        return;
      }
    } else if (!diagOk) {
      return;
    }

    for (const c of clusters) {
      const dist = Math.hypot(cx - c.x, cy - c.y);
      const maxMod = Math.max(estMod, c.moduleSize);
      if (
        dist <= Math.max(3.0, maxMod * 2.0) &&
        Math.abs(estMod - c.moduleSize) <= Math.max(1.5, maxMod * 0.5)
      ) {
        const w = c.count + 1;
        c.x = (c.x * c.count + cx) / w;
        c.y = (c.y * c.count + cy) / w;
        c.moduleSize = (c.moduleSize * c.count + estMod) / w;
        c.count = w;
        if (contrast !== undefined) {
          c.contrast = Math.max(c.contrast ?? -Infinity, contrast);
        }
        return;
      }
    }

    clusters.push({
      x: cx,
      y: cy,
      moduleSize: estMod,
      count: 1,
      contrast,
    });
  };

  for (let y = 0; y < height; y += step) {
    const stateCount = [0, 0, 0, 0, 0];
    let currentState = 0;
    const rowOff = y * width;

    for (let x = 0; x < width; x++) {
      if (binary[rowOff + x] === 1) {
        if ((currentState & 1) === 1) {
          currentState++;
        }
        stateCount[currentState]++;
      } else {
        if ((currentState & 1) === 0) {
          if (currentState === 4) {
            if (checkRatio11311(stateCount) !== null) {
              tryRegister(stateCount, y, x);
              currentState = 3;
              stateCount[0] = stateCount[2];
              stateCount[1] = stateCount[3];
              stateCount[2] = stateCount[4];
              stateCount[3] = 1;
              stateCount[4] = 0;
            } else {
              stateCount[0] = stateCount[2];
              stateCount[1] = stateCount[3];
              stateCount[2] = stateCount[4];
              stateCount[3] = 1;
              stateCount[4] = 0;
              currentState = 3;
            }
          } else {
            currentState++;
            stateCount[currentState]++;
          }
        } else {
          stateCount[currentState]++;
        }
      }
    }

    if (currentState === 4 && checkRatio11311(stateCount) !== null) {
      tryRegister(stateCount, y, width);
    }
  }

  clusters.sort((a, b) => b.count - a.count);
  return clusters;
}

export function selectFinderTriples(
  clusters: readonly FinderCenter[],
  maxCandidates = 6,
): FinderTriple[] {
  if (clusters.length < 3) return [];
  const pool: FinderCenter[] = clusters.slice(0, 10);
  if (clusters.length > 10 && pool.length < 18) {
    const rest = clusters
      .slice(10)
      .sort(
        (a, b) =>
          (b.contrast ?? 0) - (a.contrast ?? 0) || a.moduleSize - b.moduleSize,
      );
    for (const c of rest) {
      if (pool.length >= 18) break;
      pool.push(c);
    }
  }
  const triples: FinderTriple[] = [];

  for (let i = 0; i < pool.length; i++) {
    for (let j = i + 1; j < pool.length; j++) {
      for (let k = j + 1; k < pool.length; k++) {
        const pts = [pool[i], pool[j], pool[k]];
        const minMs = Math.min(pts[0].moduleSize, pts[1].moduleSize, pts[2].moduleSize);
        const maxMs = Math.max(pts[0].moduleSize, pts[1].moduleSize, pts[2].moduleSize);
        if (maxMs / minMs > 1.85) continue;

        const d01 = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        const d12 = Math.hypot(pts[1].x - pts[2].x, pts[1].y - pts[2].y);
        const d20 = Math.hypot(pts[2].x - pts[0].x, pts[2].y - pts[0].y);

        let tl: FinderCenter;
        let pA: FinderCenter;
        let pB: FinderCenter;
        let dHyp: number;
        let d1: number;
        let d2: number;

        if (d12 >= d01 && d12 >= d20) {
          tl = pts[0];
          pA = pts[1];
          pB = pts[2];
          dHyp = d12;
          d1 = d01;
          d2 = d20;
        } else if (d20 >= d01 && d20 >= d12) {
          tl = pts[1];
          pA = pts[0];
          pB = pts[2];
          dHyp = d20;
          d1 = d01;
          d2 = d12;
        } else {
          tl = pts[2];
          pA = pts[0];
          pB = pts[1];
          dHyp = d01;
          d1 = d20;
          d2 = d12;
        }

        const avgMod = (pts[0].moduleSize + pts[1].moduleSize + pts[2].moduleSize) / 3.0;
        if (Math.min(d1, d2) / avgMod < 11.5) continue;
        const legRatio = Math.max(d1, d2) / Math.min(d1, d2);
        if (legRatio > 1.55) continue;

        // Cosine of angle at TL
        const ux = pA.x - tl.x;
        const uy = pA.y - tl.y;
        const vx = pB.x - tl.x;
        const vy = pB.y - tl.y;
        const cosTheta = (ux * vx + uy * vy) / (d1 * d2 + 1e-9);
        if (Math.abs(cosTheta) > 0.5) continue;

        // Right-handed orientation in screen coords (x right, y down):
        // (TR - TL) x (BL - TL) > 0
        const cross = ux * vy - uy * vx;
        const tr = cross > 0 ? pA : pB;
        const bl = cross > 0 ? pB : pA;

        // Higher score = log cluster support + grayscale contrast + right-angle geometry
        const support =
          Math.log2(1 + tl.count) +
          Math.log2(1 + tr.count) +
          Math.log2(1 + bl.count);
        const contrastBonus =
          tl.contrast !== undefined &&
          tr.contrast !== undefined &&
          bl.contrast !== undefined
            ? Math.min(60.0, (tl.contrast + tr.contrast + bl.contrast) / 3.0) * 0.12
            : 0.0;
        const hypErr = Math.abs(dHyp - Math.hypot(d1, d2)) / (dHyp + 1e-9);
        const geomPenalty =
          (legRatio - 1.0) * 6.0 + Math.abs(cosTheta) * 8.0 + hypErr * 8.0;
        const score = support + contrastBonus - geomPenalty;
        triples.push({ tl, tr, bl, score });
      }
    }
  }

  triples.sort((a, b) => b.score - a.score);
  return triples.slice(0, maxCandidates);
}
