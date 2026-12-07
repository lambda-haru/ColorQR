import { type CalibrationMode, classifyRgbGrid } from "./calibration.ts";
import {
  decodeDataCodewords,
  selectVersionAndEncodeData,
  tryDecodeUtf8,
} from "./dataEncoding.ts";
import { decodeFormatInfoChannels, decodeVersionInfo } from "./formatInfo.ts";
import {
  buildBaseGrid,
  dataModuleIndices,
  maskPatterns,
  packCodewordsToCmyBits,
  readFormatInfoSamples,
  readVersionInfoSamples,
  selectBestMasksAndApply,
  unpackCmyBitsToCodewords,
} from "./layout.ts";
import { rsDeinterleaveAndDecode, rsEncodeAndInterleave } from "./rs.ts";
import { getRSSpec, versionFromSize } from "./spec.ts";
import {
  type ColorQRMatrix,
  type CompressMode,
  DecodeError,
  type DecodeResult,
  ECLevel,
  FormatError,
  ReedSolomonError,
  parseECLevel,
} from "./types.ts";

export interface EncodeOptions {
  readonly ecLevel?: ECLevel | string;
  readonly version?: number | null;
  readonly compress?: CompressMode;
  readonly masks?: readonly [number, number, number] | null;
  readonly extension?: string | null;
}

export async function encodeMatrix(
  data: string | Uint8Array,
  options: EncodeOptions = {},
): Promise<ColorQRMatrix> {
  const ecLevel = parseECLevel(options.ecLevel ?? ECLevel.M);
  const version = options.version ?? null;
  const compress = options.compress ?? "auto";
  const masks = options.masks ?? null;
  const extension = options.extension ?? null;

  if (masks !== null && (masks.length !== 3 || masks.some((m) => m < 0 || m > 7))) {
    throw new Error(`masks must be a 3-tuple of ints in 0..7, got ${String(masks)}`);
  }

  const encoded = await selectVersionAndEncodeData(data, ecLevel, version, compress, extension);
  const spec = getRSSpec(encoded.version, ecLevel);
  const codewords = rsEncodeAndInterleave(encoded.codewords, spec);

  const { cmy: baseCmy, funcMask, size } = buildBaseGrid(encoded.version);
  const indices = dataModuleIndices(encoded.version);
  const cmyBits = packCodewordsToCmyBits(codewords, indices.length);
  for (let i = 0; i < indices.length; i++) {
    const dst = indices[i] * 3;
    const src = i * 3;
    baseCmy[dst] = cmyBits[src];
    baseCmy[dst + 1] = cmyBits[src + 1];
    baseCmy[dst + 2] = cmyBits[src + 2];
  }

  const masked = selectBestMasksAndApply(baseCmy, funcMask, size, ecLevel, masks);
  return {
    version: encoded.version,
    ecLevel,
    masks: masked.masks,
    size,
    cmy: masked.cmy,
  };
}

export async function decodeMatrix(cmyGrid: Uint8Array, size: number): Promise<DecodeResult> {
  if (cmyGrid.length !== size * size * 3) {
    throw new DecodeError(`Expected ${size * size * 3} CMY values, got ${cmyGrid.length}`);
  }
  let version: number;
  try {
    version = versionFromSize(size);
  } catch (err) {
    throw new DecodeError((err as Error).message);
  }

  if (version >= 7) {
    const vSamples = readVersionInfoSamples(cmyGrid, size);
    decodeVersionInfo(vSamples, version);
  }

  const fmtSamples = readFormatInfoSamples(cmyGrid, size);
  const { ecLevel, masks, totalBitErrors } = decodeFormatInfoChannels(fmtSamples);

  const spec = getRSSpec(version, ecLevel);
  const indices = dataModuleIndices(version);
  const patterns = maskPatterns(version);

  const unmaskedBits = new Uint8Array(indices.length * 3);
  for (let i = 0; i < indices.length; i++) {
    const gridCell = indices[i];
    const srcBase = gridCell * 3;
    const dstBase = i * 3;
    unmaskedBits[dstBase] = cmyGrid[srcBase] ^ patterns[masks[0]][gridCell];
    unmaskedBits[dstBase + 1] = cmyGrid[srcBase + 1] ^ patterns[masks[1]][gridCell];
    unmaskedBits[dstBase + 2] = cmyGrid[srcBase + 2] ^ patterns[masks[2]][gridCell];
  }

  const codewords = unpackCmyBitsToCodewords(unmaskedBits, spec.totalCodewords);
  const { data: dataCw, correctedErrors } = rsDeinterleaveAndDecode(codewords, spec);
  const { data, modes, compressed, extension } = await decodeDataCodewords(dataCw, version);

  return {
    data,
    text: tryDecodeUtf8(data),
    version,
    ecLevel,
    masks,
    modes,
    compressed,
    correctedErrors,
    formatBitErrors: totalBitErrors,
    extension,
  };
}

const CALIBRATION_STRATEGY_ORDER: readonly CalibrationMode[] = [
  "kmeans-lab",
  "wb-channel",
  "kmeans-rgb",
  "kmeans-lab-chroma",
  "norm-lab",
  "kmeans-lab-global",
];

export async function decodeRgbGrid(
  rgbGrid: Float64Array,
  size: number,
): Promise<DecodeResult> {
  let lastError: unknown = null;
  for (const strategy of CALIBRATION_STRATEGY_ORDER) {
    try {
      const cmyGrid = classifyRgbGrid(rgbGrid, size, strategy);
      return await decodeMatrix(cmyGrid, size);
    } catch (err) {
      if (
        err instanceof FormatError ||
        err instanceof ReedSolomonError ||
        err instanceof DecodeError
      ) {
        lastError = err;
        continue;
      }
      throw err;
    }
  }
  throw lastError ?? new DecodeError("Failed to decode RGB grid");
}

export function matrixToRgba(
  matrix: ColorQRMatrix,
  moduleSize = 10,
  quietZone = 4,
): { readonly rgba: Uint8ClampedArray; readonly width: number; readonly height: number } {
  const n = matrix.size;
  const totalMod = n + 2 * quietZone;
  const pxSize = totalMod * moduleSize;
  const rgba = new Uint8ClampedArray(pxSize * pxSize * 4);
  rgba.fill(255);

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const src = (r * n + c) * 3;
      const R = (1 - matrix.cmy[src]) * 255;
      const G = (1 - matrix.cmy[src + 1]) * 255;
      const B = (1 - matrix.cmy[src + 2]) * 255;
      const py0 = (r + quietZone) * moduleSize;
      const px0 = (c + quietZone) * moduleSize;
      for (let dy = 0; dy < moduleSize; dy++) {
        const rowBase = ((py0 + dy) * pxSize + px0) * 4;
        for (let dx = 0; dx < moduleSize; dx++) {
          const dst = rowBase + dx * 4;
          rgba[dst] = R;
          rgba[dst + 1] = G;
          rgba[dst + 2] = B;
          rgba[dst + 3] = 255;
        }
      }
    }
  }

  return { rgba, width: pxSize, height: pxSize };
}
