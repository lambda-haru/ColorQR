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
  scoreGridAlignment,
  solveHomography,
} from "./homography.ts";
import { adaptiveBinarize, downscaleRgbaForDetection } from "./preprocess.ts";
import {
  cleanImageToRgbGrid,
  sampleRgbGridFromHomography,
  sampleRgbGridFromMesh,
} from "./sampler.ts";

export interface ScanOutput {
  readonly result: DecodeResult;
  readonly quad: readonly [Point2D, Point2D, Point2D, Point2D] | null;
  readonly finders: readonly FinderCenter[];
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

async function runDetectionPass(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  maxDim: number,
  windowRadius?: number,
  rowStep?: number,
  channel: "green" | "luma" = "green",
): Promise<{ readonly output: ScanOutput | null; readonly finderCount: number; readonly fullFinders: FinderCenter[] }> {
  const gray = downscaleRgbaForDetection(rgba, width, height, maxDim, channel);
  const binary = adaptiveBinarize(gray.luma, gray.width, gray.height, windowRadius);
  const detFinders = detectFinderCenters(binary, gray.width, gray.height, rowStep);
  const invScale = 1.0 / gray.scale;

  const fullFinders: FinderCenter[] = detFinders.map((f) => ({
    x: f.x * invScale,
    y: f.y * invScale,
    moduleSize: f.moduleSize * invScale,
    count: f.count,
  }));

  const triples = selectFinderTriples(detFinders, 4);

  for (const triple of triples) {
    const tlFull: FinderCenter = {
      x: triple.tl.x * invScale,
      y: triple.tl.y * invScale,
      moduleSize: triple.tl.moduleSize * invScale,
      count: triple.tl.count,
    };
    const trFull: FinderCenter = {
      x: triple.tr.x * invScale,
      y: triple.tr.y * invScale,
      moduleSize: triple.tr.moduleSize * invScale,
      count: triple.tr.count,
    };
    const blFull: FinderCenter = {
      x: triple.bl.x * invScale,
      y: triple.bl.y * invScale,
      moduleSize: triple.bl.moduleSize * invScale,
      count: triple.bl.count,
    };

    const nEst = estimateGridSize(tlFull, trFull, blFull);
    const versionHint = readVersionFromFinders(
      gray.luma,
      gray.width,
      gray.height,
      triple.tl,
      triple.tr,
      triple.bl,
      nEst,
    );
    const nRawCandidates = buildVersionCandidates(nEst, versionHint);
    const avgDetMod =
      (triple.tl.moduleSize + triple.tr.moduleSize + triple.bl.moduleSize) / 3.0;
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
      const affDet = buildAffineHomography(triple.tl, triple.tr, triple.bl, n);
      const projDet = buildProjectiveInitialHomography(triple.tl, triple.tr, triple.bl, n);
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
          x: alignFound.point.x * invScale,
          y: alignFound.point.y * invScale,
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
          [triple.tl, triple.tr, triple.bl, alignFound.point],
        );
        if (hPersp) {
          hList.push(hPersp);
          quadH = hPersp;
          if (hPerspDet) {
            bestGeom =
              scoreGridAlignment(gray.luma, gray.width, gray.height, hPerspDet, n) +
              alignFound.contrast * 0.5;
            if (n >= 45) {
              const ver = ((n - 21) >> 2) + 1;
              mesh = buildAlignmentMesh(
                gray.luma,
                gray.width,
                gray.height,
                hPerspDet,
                triple.tl,
                triple.tr,
                triple.bl,
                ver,
                avgDetMod,
                alignFound.point,
                invScale,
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
                x: triple.tr.x + triple.bl.x - triple.tl.x,
                y: triple.tr.y + triple.bl.y - triple.tl.y,
              },
          {
            x: triple.tr.x + triple.bl.x - triple.tl.x,
            y: triple.tr.y + triple.bl.y - triple.tl.y,
          },
        ]) {
          const refDet = refineBrCornerByFunctionPatterns(
            gray.luma,
            gray.width,
            gray.height,
            triple.tl,
            triple.tr,
            triple.bl,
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
                { x: brDet.x * invScale, y: brDet.y * invScale },
              ],
            );
            if (hRefFull) {
              hList.push(hRefFull);
              quadH = hRefFull;
              bestGeom = Math.max(
                bestGeom,
                scoreGridAlignment(gray.luma, gray.width, gray.height, refDet, n),
              );
            }
          }
        }
      }

      if (projFull) hList.push(projFull);
      hList.push(affFull);
      if (bestGeom === -Infinity) {
        bestGeom = scoreGridAlignment(gray.luma, gray.width, gray.height, affDet, n);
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
          const result = await decodeRgbGrid(rgbGrid, cand.n);
          const quad: readonly [Point2D, Point2D, Point2D, Point2D] = [
            applyHomography(cand.quadH, 0, 0),
            applyHomography(cand.quadH, cand.n, 0),
            applyHomography(cand.quadH, cand.n, cand.n),
            applyHomography(cand.quadH, 0, cand.n),
          ];
          return {
            output: { result, quad, finders: [tlFull, trFull, blFull] },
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
          const result = await decodeRgbGrid(rgbGrid, cand.n);
          const quad: readonly [Point2D, Point2D, Point2D, Point2D] = [
            applyHomography(h, 0, 0),
            applyHomography(h, cand.n, 0),
            applyHomography(h, cand.n, cand.n),
            applyHomography(h, 0, cand.n),
          ];
          return {
            output: { result, quad, finders: [tlFull, trFull, blFull] },
            finderCount: detFinders.length,
            fullFinders,
          };
        } catch {
          // Try next candidate
        }
      }
    }
  }

  return { output: null, finderCount: detFinders.length, fullFinders };
}

export async function scanRgbaFrame(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Promise<ScanOutput | null> {
  if (width < 21 || height < 21 || rgba.length < width * height * 4) {
    return null;
  }

  // Pass 1: Fast local-window detection at up to 1280px (box-averaged)
  const pass1 = await runDetectionPass(rgba, width, height, 1280);
  if (pass1.output) return pass1.output;

  // Pass 2: Higher resolution for dense V20-V40 codes, or broad window / luma fallback
  if (Math.max(width, height) > 1280) {
    const pass2 = await runDetectionPass(
      rgba,
      width,
      height,
      1920,
      24,
      Math.max(1, Math.floor(Math.min(1920, height) / 480)),
      "green",
    );
    if (pass2.output) return pass2.output;
  } else if (pass1.finderCount < 3) {
    const broadRad = Math.max(16, Math.floor(Math.min(width, height) / 6));
    const pass2 = await runDetectionPass(rgba, width, height, 1280, broadRad, undefined, "green");
    if (pass2.output) return pass2.output;
    const pass2Luma = await runDetectionPass(rgba, width, height, 1280, undefined, undefined, "luma");
    if (pass2Luma.output) return pass2Luma.output;
  }

  // Pass 3: Clean digital PNG fast-path fallback (handles module_size=1..2 or zero quiet zone)
  const clean = cleanImageToRgbGrid(rgba, width, height);
  if (clean) {
    try {
      const result = await decodeRgbGrid(clean.rgbGrid, clean.size);
      return {
        result,
        quad: null,
        finders: pass1.fullFinders,
      };
    } catch {
      // Not decodable
    }
  }

  return null;
}
