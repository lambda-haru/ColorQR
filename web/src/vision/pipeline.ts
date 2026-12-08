import { decodeRgbGrid } from "../core/codec.ts";
import { gridSize } from "../core/spec.ts";
import type { DecodeResult } from "../core/types.ts";
import {
  type FinderCenter,
  detectFinderCenters,
  selectFinderTriples,
} from "./finder.ts";
import {
  type AlignmentMesh,
  type HomographyMatrix,
  type Point2D,
  applyHomography,
  buildAlignmentMesh,
  buildAffineHomography,
  buildProjectiveInitialHomography,
  estimateGridSize,
  findBottomRightAlignment,
  readVersionFromFinders,
  refineBrCornerByFunctionPatterns,
  refineFinderTripleOnRgba,
  scoreGridAlignment,
  solveHomography,
} from "./homography.ts";
import {
  type GrayFrame,
  adaptiveBinarize,
  downscaleRgbaForDetection,
  extractRoiGrayFrame,
} from "./preprocess.ts";
import {
  cleanImageToRgbGridAndBox,
  createCleanBoxSubRowSampler,
  createHomographySubRowSampler,
  createMeshSubRowSampler,
  measureFocusSharpnessFromHomography,
  measureFocusSharpnessFromMesh,
  measureStripNoiseFromCleanBox,
  measureStripNoiseFromHomography,
  measureStripNoiseFromMesh,
  sampleRgbGridFromHomography,
  sampleRgbGridFromMesh,
} from "./sampler.ts";

export interface ScanOptions {
  readonly liveCamera?: boolean;
}

export interface ScanOutput {
  readonly result: DecodeResult;
  readonly quad: readonly [Point2D, Point2D, Point2D, Point2D] | null;
  readonly finders: readonly FinderCenter[];
}

export interface DetectionHint {
  readonly centerX: number;
  readonly centerY: number;
  readonly codeSpanPx: number;
  readonly moduleSize: number;
  readonly quad: readonly [Point2D, Point2D, Point2D, Point2D];
}

export interface FrameScanDetail {
  readonly output: ScanOutput | null;
  readonly hint: DetectionHint | null;
}

function buildHintFromTriple(
  tlFull: FinderCenter,
  trFull: FinderCenter,
  blFull: FinderCenter,
): DetectionHint | null {
  if (
    (tlFull.contrast ?? 0) < 18.0 ||
    (trFull.contrast ?? 0) < 18.0 ||
    (blFull.contrast ?? 0) < 18.0
  ) {
    return null;
  }
  const avgFullMod = (tlFull.moduleSize + trFull.moduleSize + blFull.moduleSize) / 3.0;
  const dTop = Math.hypot(trFull.x - tlFull.x, trFull.y - tlFull.y);
  const dLeft = Math.hypot(blFull.x - tlFull.x, blFull.y - tlFull.y);
  if (dTop < 1.0 || dLeft < 1.0) return null;

  const halfOuter = 3.5 * avgFullMod;
  const uOutX = ((trFull.x - tlFull.x) / dTop) * halfOuter;
  const uOutY = ((trFull.y - tlFull.y) / dTop) * halfOuter;
  const vOutX = ((blFull.x - tlFull.x) / dLeft) * halfOuter;
  const vOutY = ((blFull.y - tlFull.y) / dLeft) * halfOuter;
  const brX = trFull.x + blFull.x - tlFull.x;
  const brY = trFull.y + blFull.y - tlFull.y;

  return {
    centerX: 0.5 * (trFull.x + blFull.x),
    centerY: 0.5 * (trFull.y + blFull.y),
    codeSpanPx: Math.max(dTop, dLeft) + 7.0 * avgFullMod,
    moduleSize: avgFullMod,
    quad: [
      { x: tlFull.x - uOutX - vOutX, y: tlFull.y - uOutY - vOutY },
      { x: trFull.x + uOutX - vOutX, y: trFull.y + uOutY - vOutY },
      { x: brX + uOutX + vOutX, y: brY + uOutY + vOutY },
      { x: blFull.x - uOutX + vOutX, y: blFull.y - uOutY + vOutY },
    ],
  };
}

function buildVersionCandidates(nEst: number, versionHint: number | null): number[] {
  const out: number[] = [];
  const pushUnique = (n: number) => {
    if (n >= 21 && n <= 177 && !out.includes(n)) out.push(n);
  };
  if (versionHint !== null) {
    pushUnique(gridSize(versionHint));
  }
  pushUnique(nEst);
  const maxDelta = Math.max(4, Math.min(16, Math.round((nEst * 0.14) / 4) * 4));
  for (let d = 4; d <= maxDelta; d += 4) {
    pushUnique(nEst - d);
    pushUnique(nEst + d);
  }
  return out;
}

async function runDetectionOnGrayFrame(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  gray: GrayFrame,
  channel: "green" | "luma",
  windowRadius?: number,
  rowStep?: number,
  biasFactor = 0.93,
  minDelta = 4,
  options?: ScanOptions,
): Promise<{
  readonly output: ScanOutput | null;
  readonly hint: DetectionHint | null;
  readonly finderCount: number;
  readonly fullFinders: FinderCenter[];
}> {
  const binary = adaptiveBinarize(
    gray.luma,
    gray.width,
    gray.height,
    windowRadius,
    biasFactor,
    minDelta,
  );
  const detFinders = detectFinderCenters(
    binary,
    gray.width,
    gray.height,
    rowStep,
    gray.luma,
  );
  const invScale = 1.0 / gray.scale;

  const toFullFinder = (f: FinderCenter): FinderCenter => ({
    x: gray.offsetX + f.x * invScale,
    y: gray.offsetY + f.y * invScale,
    moduleSize: f.moduleSize * invScale,
    count: f.count,
    contrast: f.contrast,
  });

  const toDetFinder = (f: FinderCenter): FinderCenter => ({
    x: (f.x - gray.offsetX) * gray.scale,
    y: (f.y - gray.offsetY) * gray.scale,
    moduleSize: f.moduleSize * gray.scale,
    count: f.count,
    contrast: f.contrast,
  });

  const fullFinders: FinderCenter[] = detFinders.map(toFullFinder);
  const triples = selectFinderTriples(detFinders, 6);
  let bestHint: DetectionHint | null = null;

  for (const triple of triples) {
    const refined = refineFinderTripleOnRgba(
      rgba,
      width,
      height,
      toFullFinder(triple.tl),
      toFullFinder(triple.tr),
      toFullFinder(triple.bl),
      channel,
    );
    const tlFull = refined.tl;
    const trFull = refined.tr;
    const blFull = refined.bl;
    if (bestHint === null) {
      bestHint = buildHintFromTriple(tlFull, trFull, blFull);
    }
    const tlDet = toDetFinder(tlFull);
    const trDet = toDetFinder(trFull);
    const blDet = toDetFinder(blFull);

    const nEst = estimateGridSize(tlFull, trFull, blFull);
    const versionHint = readVersionFromFinders(
      gray.luma,
      gray.width,
      gray.height,
      tlDet,
      trDet,
      blDet,
      nEst,
    );
    const nRawCandidates = buildVersionCandidates(nEst, versionHint);
    const avgDetMod = (tlDet.moduleSize + trDet.moduleSize + blDet.moduleSize) / 3.0;
    const avgFullMod = avgDetMod * invScale;

    interface ScoredCandidate {
      readonly n: number;
      readonly geomScore: number;
      readonly hList: HomographyMatrix[];
      readonly mesh: AlignmentMesh | null;
      readonly quadH: HomographyMatrix;
    }
    const scoredCandidates: ScoredCandidate[] = [];

    for (const n of nRawCandidates) {
      const affDet = buildAffineHomography(tlDet, trDet, blDet, n);
      const projDet = buildProjectiveInitialHomography(tlDet, trDet, blDet, n);
      const affFull = buildAffineHomography(tlFull, trFull, blFull, n);
      const projFull = buildProjectiveInitialHomography(tlFull, trFull, blFull, n);
      if (!affDet || !affFull) continue;

      const hList: HomographyMatrix[] = [];
      let bestGeom = -Infinity;
      let mesh: AlignmentMesh | null = null;
      let quadH: HomographyMatrix = projFull ?? affFull;

      let alignFound: { readonly point: Point2D; readonly contrast: number } | null = null;
      for (const seedDet of [projDet, affDet]) {
        if (!seedDet) continue;
        const found = findBottomRightAlignment(
          gray.luma,
          gray.width,
          gray.height,
          seedDet,
          n,
          avgDetMod,
        );
        if (found && (!alignFound || found.contrast > alignFound.contrast)) {
          alignFound = found;
        }
      }

      if (alignFound) {
        const alignFull: Point2D = {
          x: gray.offsetX + alignFound.point.x * invScale,
          y: gray.offsetY + alignFound.point.y * invScale,
        };
        const hPersp = solveHomography(
          [
            { x: 3.5, y: 3.5 },
            { x: n - 3.5, y: 3.5 },
            { x: 3.5, y: n - 3.5 },
            { x: n - 6.5, y: n - 6.5 },
          ],
          [tlFull, trFull, blFull, alignFull],
        );
        const hPerspDet = solveHomography(
          [
            { x: 3.5, y: 3.5 },
            { x: n - 3.5, y: 3.5 },
            { x: 3.5, y: n - 3.5 },
            { x: n - 6.5, y: n - 6.5 },
          ],
          [tlDet, trDet, blDet, alignFound.point],
        );
        if (hPersp) {
          hList.push(hPersp);
          quadH = hPersp;
          if (hPerspDet) {
            bestGeom =
              scoreGridAlignment(gray.luma, gray.width, gray.height, hPerspDet, n, avgDetMod) +
              alignFound.contrast * 0.5;
            if (n >= 45) {
              const ver = ((n - 21) >> 2) + 1;
              mesh = buildAlignmentMesh(
                gray.luma,
                gray.width,
                gray.height,
                hPerspDet,
                tlDet,
                trDet,
                blDet,
                ver,
                avgDetMod,
                alignFound.point,
                invScale,
                gray.offsetX,
                gray.offsetY,
              );
            }
          }
        }
      }

      if (n === 21 || !alignFound) {
        for (const seed of [
          projDet
            ? applyHomography(projDet, n - 3.5, n - 3.5)
            : {
                x: trDet.x + blDet.x - tlDet.x,
                y: trDet.y + blDet.y - tlDet.y,
              },
          {
            x: trDet.x + blDet.x - tlDet.x,
            y: trDet.y + blDet.y - tlDet.y,
          },
        ]) {
          const refDet = refineBrCornerByFunctionPatterns(
            gray.luma,
            gray.width,
            gray.height,
            tlDet,
            trDet,
            blDet,
            seed,
            n,
            avgDetMod,
          );
          if (refDet) {
            const brDet = applyHomography(refDet, n - 3.5, n - 3.5);
            const hRefFull = solveHomography(
              [
                { x: 3.5, y: 3.5 },
                { x: n - 3.5, y: 3.5 },
                { x: 3.5, y: n - 3.5 },
                { x: n - 3.5, y: n - 3.5 },
              ],
              [
                tlFull,
                trFull,
                blFull,
                {
                  x: gray.offsetX + brDet.x * invScale,
                  y: gray.offsetY + brDet.y * invScale,
                },
              ],
            );
            if (hRefFull) {
              hList.push(hRefFull);
              quadH = hRefFull;
              bestGeom = Math.max(
                bestGeom,
                scoreGridAlignment(gray.luma, gray.width, gray.height, refDet, n, avgDetMod),
              );
            }
          }
        }
      }

      if (projFull) hList.push(projFull);
      hList.push(affFull);
      if (bestGeom === -Infinity) {
        bestGeom = scoreGridAlignment(gray.luma, gray.width, gray.height, affDet, n, avgDetMod);
      }

      const hintBonus =
        versionHint !== null && n === gridSize(versionHint) ? 500.0 : 0.0;
      const distTie = Math.abs(n - nEst) * 0.5;
      scoredCandidates.push({
        n,
        geomScore: bestGeom + hintBonus - distTie,
        hList,
        mesh,
        quadH,
      });
    }

    scoredCandidates.sort((a, b) => b.geomScore - a.geomScore);

    for (const cand of scoredCandidates) {
      if (cand.mesh) {
        const rgbGrid = sampleRgbGridFromMesh(
          rgba,
          width,
          height,
          cand.mesh,
          cand.n,
          avgFullMod,
        );
        try {
          const subSampler = createMeshSubRowSampler(rgba, width, height, cand.mesh, cand.n);
          const decoded = await decodeRgbGrid(rgbGrid, cand.n, subSampler, {
            forceLowpass: Boolean(options?.liveCamera),
            estimateStripNoise: () =>
              measureStripNoiseFromMesh(rgba, width, height, cand.mesh!, cand.n),
          });
          const result: DecodeResult = decoded.audio
            ? {
                ...decoded,
                audio: {
                  ...decoded.audio,
                  focusScore: measureFocusSharpnessFromMesh(
                    rgba,
                    width,
                    height,
                    cand.mesh,
                    cand.n,
                  ),
                },
              }
            : decoded;
          const quad: readonly [Point2D, Point2D, Point2D, Point2D] = [
            applyHomography(cand.quadH, 0, 0),
            applyHomography(cand.quadH, cand.n, 0),
            applyHomography(cand.quadH, cand.n, cand.n),
            applyHomography(cand.quadH, 0, cand.n),
          ];
          return {
            output: { result, quad, finders: [tlFull, trFull, blFull] },
            hint: null,
            finderCount: detFinders.length,
            fullFinders,
          };
        } catch {
          // Fall through to single-homography candidates
        }
      }

      for (const h of cand.hList) {
        const rgbGrid = sampleRgbGridFromHomography(
          rgba,
          width,
          height,
          h,
          cand.n,
          avgFullMod,
        );
        try {
          const subSampler = createHomographySubRowSampler(rgba, width, height, h);
          const decoded = await decodeRgbGrid(rgbGrid, cand.n, subSampler, {
            forceLowpass: Boolean(options?.liveCamera),
            estimateStripNoise: () =>
              measureStripNoiseFromHomography(rgba, width, height, h, cand.n),
          });
          const result: DecodeResult = decoded.audio
            ? {
                ...decoded,
                audio: {
                  ...decoded.audio,
                  focusScore: measureFocusSharpnessFromHomography(rgba, width, height, h, cand.n),
                },
              }
            : decoded;
          const quad: readonly [Point2D, Point2D, Point2D, Point2D] = [
            applyHomography(h, 0, 0),
            applyHomography(h, cand.n, 0),
            applyHomography(h, cand.n, cand.n),
            applyHomography(h, 0, cand.n),
          ];
          return {
            output: { result, quad, finders: [tlFull, trFull, blFull] },
            hint: null,
            finderCount: detFinders.length,
            fullFinders,
          };
        } catch {
          // Try next candidate
        }
      }
    }
  }

  return { output: null, hint: bestHint, finderCount: detFinders.length, fullFinders };
}

export async function scanRgbaFrameWithHint(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  options?: ScanOptions,
): Promise<FrameScanDetail> {
  if (width < 21 || height < 21 || rgba.length < width * height * 4) {
    return { output: null, hint: null };
  }

  let bestHint: DetectionHint | null = null;
  const recordHint = (h: DetectionHint | null) => {
    if (bestHint === null && h !== null) bestHint = h;
  };

  // Pass 1: Fast full-frame detection at up to 1280px (box-averaged green channel)
  const pass1Gray = downscaleRgbaForDetection(rgba, width, height, 1280, "green");
  const pass1 = await runDetectionOnGrayFrame(
    rgba,
    width,
    height,
    pass1Gray,
    "green",
    undefined,
    undefined,
    0.93,
    4,
    options,
  );
  if (pass1.output) return { output: pass1.output, hint: null };
  recordHint(pass1.hint);

  // Pass 2: Center-ROI native resolution with tight binarization window & rowStep=1
  if (width >= 100 && height >= 100) {
    const roiW = Math.max(42, Math.round(width * 0.68));
    const roiH = Math.max(42, Math.round(height * 0.68));
    const roiX = Math.floor((width - roiW) * 0.5);
    const roiY = Math.floor((height - roiH) * 0.5);
    const roiGray = extractRoiGrayFrame(
      rgba,
      width,
      height,
      roiX,
      roiY,
      roiW,
      roiH,
      1.0,
      "green",
    );
    const pass2Roi = await runDetectionOnGrayFrame(
      rgba,
      width,
      height,
      roiGray,
      "green",
      10,
      1,
      0.955,
      2,
      options,
    );
    if (pass2Roi.output) return { output: pass2Roi.output, hint: null };
    recordHint(pass2Roi.hint);
  }

  // Pass 3: High-resolution full frame (for dense V20-V40) and broad/luma fallbacks
  const longest = Math.max(width, height);
  if (longest > 1280) {
    const hiResGray = downscaleRgbaForDetection(rgba, width, height, 1920, "green");
    const hiRowStep = Math.max(1, Math.floor(Math.min(1920, height) / 720));
    const pass3Hi = await runDetectionOnGrayFrame(
      rgba,
      width,
      height,
      hiResGray,
      "green",
      20,
      hiRowStep,
      0.93,
      4,
      options,
    );
    if (pass3Hi.output) return { output: pass3Hi.output, hint: null };
    recordHint(pass3Hi.hint);
  }

  if (pass1.finderCount < 3) {
    if (longest <= 1280) {
      const broadRad = Math.max(16, Math.floor(Math.min(width, height) / 6));
      const pass3Broad = await runDetectionOnGrayFrame(
        rgba,
        width,
        height,
        pass1Gray,
        "green",
        broadRad,
        undefined,
        0.93,
        4,
        options,
      );
      if (pass3Broad.output) return { output: pass3Broad.output, hint: null };
      recordHint(pass3Broad.hint);
    }
    const lumaGray = downscaleRgbaForDetection(rgba, width, height, 1280, "luma");
    const pass3Luma = await runDetectionOnGrayFrame(
      rgba,
      width,
      height,
      lumaGray,
      "luma",
      undefined,
      undefined,
      0.93,
      4,
      options,
    );
    if (pass3Luma.output) return { output: pass3Luma.output, hint: null };
    recordHint(pass3Luma.hint);
  }

  // Pass 4: Center-ROI 2x bilinear upscaled pass for distant tiny codes (1.2-2.2px modules)
  const minDim = Math.min(width, height);
  const cropSide = Math.min(width, height, 560, Math.max(120, Math.round(minDim * 0.52)));
  if (cropSide >= 42 && minDim >= 64) {
    const upX = Math.floor((width - cropSide) * 0.5);
    const upY = Math.floor((height - cropSide) * 0.5);
    const upGray = extractRoiGrayFrame(
      rgba,
      width,
      height,
      upX,
      upY,
      cropSide,
      cropSide,
      2.0,
      "green",
    );
    const pass4Up = await runDetectionOnGrayFrame(
      rgba,
      width,
      height,
      upGray,
      "green",
      14,
      2,
      0.96,
      2,
      options,
    );
    if (pass4Up.output) return { output: pass4Up.output, hint: null };
    recordHint(pass4Up.hint);
  }

  // Pass 5: Clean digital PNG fast-path fallback (handles module_size=1..2 or zero quiet zone)
  const clean = cleanImageToRgbGridAndBox(rgba, width, height);
  if (clean) {
    try {
      const subSampler = createCleanBoxSubRowSampler(rgba, width, clean.box, clean.size);
      const result = await decodeRgbGrid(clean.rgbGrid, clean.size, subSampler, {
        forceLowpass: Boolean(options?.liveCamera),
        estimateStripNoise: () =>
          measureStripNoiseFromCleanBox(rgba, width, clean.box, clean.size),
      });
      return {
        output: {
          result,
          quad: null,
          finders: pass1.fullFinders,
        },
        hint: null,
      };
    } catch {
      // Not decodable
    }
  }

  return { output: null, hint: bestHint };
}

export async function scanRgbaFrame(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  options?: ScanOptions,
): Promise<ScanOutput | null> {
  return (await scanRgbaFrameWithHint(rgba, width, height, options)).output;
}
