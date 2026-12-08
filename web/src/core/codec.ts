import {
  decodeAudioPayloadWithPlc,
  encodeAudioPayload,
  encodePcm16Wav,
  selectAudioVersionAndPack,
} from "./audioCodec.ts";
import { type CalibrationMode, classifyRgbGrid } from "./calibration.ts";
import {
  decodeDataCodewords,
  selectVersionAndEncodeData,
  tryDecodeUtf8,
} from "./dataEncoding.ts";
import {
  binarizeGridWithCorners,
  calibrateRgbGridToAudioLevels,
} from "./floatCalibration.ts";
import {
  AUDIO_FORMAT_MASK,
  decodeFormatInfoAuto,
  decodeFormatInfoChannels,
  decodeVersionInfo,
} from "./formatInfo.ts";
import {
  audioDataModuleIndices,
  buildAudioBaseGrid,
  buildBaseGrid,
  dataModuleIndices,
  maskPatterns,
  packCodewordsToAudioLevels,
  packCodewordsToCmyBits,
  readFormatInfoSamples,
  readVersionInfoSamples,
  selectBestAudioMasksAndApply,
  selectBestMasksAndApply,
  unpackAudioLevelsToCodewords,
  unpackCmyBitsToCodewords,
} from "./layout.ts";
import {
  rsDeinterleaveAndDecode,
  rsDeinterleaveAndDecodeTolerant,
  rsEncodeAndInterleave,
} from "./rs.ts";
import {
  AUDIO_CHANNEL_LEVELS,
  MIN_AUDIO_VERSION,
  getAudioRSSpec,
  getRSSpec,
  versionFromSize,
} from "./spec.ts";
import {
  type AudioDecodeInfo,
  AudioProfile,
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

export interface AudioEncodeOptions {
  readonly ecLevel?: ECLevel | string;
  readonly version?: number | null;
  readonly profile?: AudioProfile | string;
  readonly targetSampleRate?: number;
  readonly bitsPerSample?: number;
  readonly masks?: readonly [number, number, number] | null;
}

export function encodeAudioMatrix(
  pcm16: Int16Array,
  srcSampleRate: number,
  options: AudioEncodeOptions = {},
): ColorQRMatrix {
  const ecLevel = parseECLevel(options.ecLevel ?? ECLevel.M);
  const version = options.version ?? null;
  const profile = options.profile ?? AudioProfile.BALANCED;
  const masks = options.masks ?? null;

  if (masks !== null && (masks.length !== 3 || masks.some((m) => m < 0 || m > 7))) {
    throw new Error(`masks must be a 3-tuple of ints in 0..7, got ${String(masks)}`);
  }

  const encoded = encodeAudioPayload(
    pcm16,
    srcSampleRate,
    profile,
    options.targetSampleRate,
    options.bitsPerSample,
  );
  const packed = selectAudioVersionAndPack(encoded.payload, ecLevel, version);
  const spec = getAudioRSSpec(packed.version, ecLevel);
  const codewords = rsEncodeAndInterleave(packed.dataCodewords, spec);

  const { rgbFloat: baseRgbFloat, funcMask, size } = buildAudioBaseGrid(packed.version);
  const indices = audioDataModuleIndices(packed.version);
  const levels = packCodewordsToAudioLevels(codewords, indices.length);
  const baseLevels = new Uint8Array(size * size * 3);
  for (let i = 0; i < indices.length; i++) {
    const dst = indices[i] * 3;
    const src = i * 3;
    baseLevels[dst] = levels[src];
    baseLevels[dst + 1] = levels[src + 1];
    baseLevels[dst + 2] = levels[src + 2];
  }

  const masked = selectBestAudioMasksAndApply(
    baseRgbFloat,
    baseLevels,
    funcMask,
    size,
    ecLevel,
    masks,
  );
  const cmy = new Uint8Array(masked.rgbFloat.length);
  for (let i = 0; i < masked.rgbFloat.length; i++) {
    cmy[i] = masked.rgbFloat[i] < 0.5 ? 1 : 0;
  }

  return {
    version: packed.version,
    ecLevel,
    masks: masked.masks,
    size,
    cmy,
    isAudio: true,
    rgbFloat: masked.rgbFloat,
  };
}

function decodeAudioLevelsGrid(
  levelsGrid: Uint8Array,
  version: number,
  ecLevel: ECLevel,
  masks: readonly [number, number, number],
  formatBitErrors: number,
): DecodeResult {
  const spec = getAudioRSSpec(version, ecLevel);
  const indices = audioDataModuleIndices(version);
  const patterns = maskPatterns(version);

  const unmasked = new Uint8Array(indices.length * 3);
  const maxR = AUDIO_CHANNEL_LEVELS[0] - 1;
  const maxG = AUDIO_CHANNEL_LEVELS[1] - 1;
  const maxB = AUDIO_CHANNEL_LEVELS[2] - 1;

  for (let i = 0; i < indices.length; i++) {
    const gridCell = indices[i];
    const src = gridCell * 3;
    const dst = i * 3;
    const r = levelsGrid[src];
    const g = levelsGrid[src + 1];
    const b = levelsGrid[src + 2];
    unmasked[dst] = patterns[masks[0]][gridCell] === 1 ? maxR - r : r;
    unmasked[dst + 1] = patterns[masks[1]][gridCell] === 1 ? maxG - g : g;
    unmasked[dst + 2] = patterns[masks[2]][gridCell] === 1 ? maxB - b : b;
  }

  const codewords = unpackAudioLevelsToCodewords(unmasked, spec.totalCodewords);
  const {
    data: dataCw,
    validMask,
    correctedErrors,
    failedBlocks,
  } = rsDeinterleaveAndDecodeTolerant(codewords, spec);

  const decoded = decodeAudioPayloadWithPlc(dataCw, validMask);
  const wavBytes = encodePcm16Wav(decoded.pcm16, decoded.sampleRate);
  const audioInfo: AudioDecodeInfo = {
    sampleRate: decoded.sampleRate,
    bitsPerSample: decoded.bitsPerSample,
    profile: decoded.profile,
    pcm16: decoded.pcm16,
    durationSec: decoded.pcm16.length / decoded.sampleRate,
    totalFrames: decoded.totalFrames,
    plcFrames: decoded.plcFrames,
    failedRsBlocks: failedBlocks,
    totalRsBlocks: spec.totalBlocks,
    audioDataBytes: decoded.audioDataBytes,
  };

  return {
    data: wavBytes,
    text: null,
    version,
    ecLevel,
    masks,
    modes: [],
    compressed: false,
    correctedErrors,
    formatBitErrors,
    extension: "wav",
    audio: audioInfo,
  };
}

export function decodeAudioMatrixFromFloat(
  rgbFloat: Float32Array | Float64Array,
  size: number,
): DecodeResult {
  if (rgbFloat.length !== size * size * 3) {
    throw new DecodeError(`Expected ${size * size * 3} RGB float values, got ${rgbFloat.length}`);
  }
  let version: number;
  try {
    version = versionFromSize(size);
  } catch (err) {
    throw new DecodeError((err as Error).message);
  }
  if (version < MIN_AUDIO_VERSION) {
    throw new DecodeError(
      `Audio ColorQR requires version >= ${MIN_AUDIO_VERSION}, got V${version}`,
    );
  }

  const binCmy = new Uint8Array(rgbFloat.length);
  for (let i = 0; i < rgbFloat.length; i++) {
    binCmy[i] = rgbFloat[i] < 0.5 ? 1 : 0;
  }

  if (version >= 7) {
    const vSamples = readVersionInfoSamples(binCmy, size);
    decodeVersionInfo(vSamples, version);
  }
  const fmtSamples = readFormatInfoSamples(binCmy, size);
  const { ecLevel, masks, totalBitErrors } = decodeFormatInfoChannels(
    fmtSamples,
    AUDIO_FORMAT_MASK,
  );

  const nn = size * size;
  const levelsGrid = new Uint8Array(rgbFloat.length);
  for (let i = 0; i < nn; i++) {
    const base = i * 3;
    const r = Math.max(0, Math.min(1, rgbFloat[base]));
    const g = Math.max(0, Math.min(1, rgbFloat[base + 1]));
    const b = Math.max(0, Math.min(1, rgbFloat[base + 2]));
    levelsGrid[base] = Math.round(r * 3);
    levelsGrid[base + 1] = Math.round(g * 7);
    levelsGrid[base + 2] = Math.round(b);
  }

  return decodeAudioLevelsGrid(levelsGrid, version, ecLevel, masks, totalBitErrors);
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

const AUDIO_CALIBRATION_STRATEGIES: readonly (readonly [boolean, boolean, boolean])[] = [
  [true, true, true],
  [false, true, true],
  [true, false, true],
  [false, false, true],
];

function isBetterAudioResult(a: DecodeResult, b: DecodeResult): boolean {
  const aa = a.audio!;
  const ab = b.audio!;
  if (aa.failedRsBlocks !== ab.failedRsBlocks) {
    return aa.failedRsBlocks < ab.failedRsBlocks;
  }
  if (aa.plcFrames !== ab.plcFrames) {
    return aa.plcFrames < ab.plcFrames;
  }
  return a.correctedErrors < b.correctedErrors;
}

export function decodeAudioRgbGrid(rgbGrid: Float64Array, size: number): DecodeResult {
  if (rgbGrid.length !== size * size * 3) {
    throw new DecodeError(`Expected ${size * size * 3} RGB values, got ${rgbGrid.length}`);
  }
  let version: number;
  try {
    version = versionFromSize(size);
  } catch (err) {
    throw new DecodeError((err as Error).message);
  }
  if (version < MIN_AUDIO_VERSION) {
    throw new DecodeError(
      `Audio ColorQR requires version >= ${MIN_AUDIO_VERSION}, got V${version}`,
    );
  }

  const binCmy = binarizeGridWithCorners(rgbGrid, size);
  if (version >= 7) {
    const vSamples = readVersionInfoSamples(binCmy, size);
    decodeVersionInfo(vSamples, version);
  }
  const fmtSamples = readFormatInfoSamples(binCmy, size);
  const { ecLevel, masks, totalBitErrors } = decodeFormatInfoChannels(
    fmtSamples,
    AUDIO_FORMAT_MASK,
  );

  let bestRes: DecodeResult | null = null;
  let lastError: unknown = null;

  for (const [deblur, useBrAlignment, usePilotLut] of AUDIO_CALIBRATION_STRATEGIES) {
    try {
      const levelsGrid = calibrateRgbGridToAudioLevels(rgbGrid, size, {
        deblur,
        useBrAlignment,
        usePilotLut,
      });
      const res = decodeAudioLevelsGrid(levelsGrid, version, ecLevel, masks, totalBitErrors);
      if (res.audio && res.audio.failedRsBlocks === 0 && res.audio.plcFrames === 0 && res.correctedErrors === 0) {
        return res;
      }
      if (bestRes === null || isBetterAudioResult(res, bestRes)) {
        bestRes = res;
      }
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

  if (bestRes !== null) {
    return bestRes;
  }
  throw lastError ?? new DecodeError("Failed to decode Audio RGB grid");
}

export async function decodeRgbGrid(
  rgbGrid: Float64Array,
  size: number,
): Promise<DecodeResult> {
  let detectedAudio = false;
  try {
    const binCmy = binarizeGridWithCorners(rgbGrid, size);
    const fmt = decodeFormatInfoAuto(readFormatInfoSamples(binCmy, size));
    detectedAudio = fmt.isAudio;
  } catch {
    detectedAudio = false;
  }

  if (detectedAudio) {
    return decodeAudioRgbGrid(rgbGrid, size);
  }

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

  try {
    return decodeAudioRgbGrid(rgbGrid, size);
  } catch {
    throw lastError ?? new DecodeError("Failed to decode RGB grid");
  }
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
  const floatGrid = matrix.rgbFloat;

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const src = (r * n + c) * 3;
      let R: number;
      let G: number;
      let B: number;
      if (floatGrid) {
        R = Math.round(Math.max(0, Math.min(1, floatGrid[src])) * 255);
        G = Math.round(Math.max(0, Math.min(1, floatGrid[src + 1])) * 255);
        B = Math.round(Math.max(0, Math.min(1, floatGrid[src + 2])) * 255);
      } else {
        R = (1 - matrix.cmy[src]) * 255;
        G = (1 - matrix.cmy[src + 1]) * 255;
        B = (1 - matrix.cmy[src + 2]) * 255;
      }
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
