import {
  decodeAudioHeaderRs,
  encodePcm16Wav,
  prepareContinuousAudioSamples,
  reconstructPcm16FromCalibratedStrips,
} from "./audioCodec.ts";
import {
  type CalibratedGridLLR,
  calibrateRgbToLlr,
} from "./calibration.ts";
import {
  decodeDataCodewords,
  selectVersionAndEncodeData,
  tryDecodeUtf8,
} from "./dataEncoding.ts";
import {
  binarizeGridWithCorners,
  calibrateHeaderToCmyBits,
  calibrateSingleSample,
  fitAudioCalibrationModel,
} from "./floatCalibration.ts";
import {
  AUDIO_FORMAT_MASK,
  decodeFormatInfoChannels,
  decodeUnifiedFormatBinary,
  decodeUnifiedFormatLlr,
  decodeVersionInfo,
  encodeUnifiedFormat45,
  formatInfoCoords,
  tryDecodeAudioFormatSamples,
} from "./formatInfo.ts";
import {
  applyAudioFormatInfo,
  audioSerpentineCoords,
  buildAudioBaseGrid,
  buildBaseGrid,
  dataModuleIndices,
  maskPatterns128,
  packCodewordsToCmyBits,
  readFormatInfoSamples,
  readUnifiedFormatBinary,
  readUnifiedFormatLlr,
  readVersionInfoSamples,
  sRandomInterleave3d,
  selectBestMaskAndApply,
  unpackCmyBitsToCodewords,
} from "./layout.ts";
import {
  getLdpcSpec,
  ldpcDecodeBicmId,
  ldpcDecodeBinary,
  ldpcEncodeCodewords,
} from "./ldpc.ts";
import {
  AUDIO_DEFAULT_SUB_PX,
  AUDIO_STRIP_SCALE,
  CANONICAL_CMY,
  MIN_AUDIO_VERSION,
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
  LDPCDecodeError,
  ReedSolomonError,
  type SubRowSampler,
  parseECLevel,
} from "./types.ts";

const CMY_BITS_TO_CANON_IDX = new Uint8Array([0, 3, 2, 6, 1, 5, 4, 7]);
const PERM_MASK_XOR = (() => {
  const tbl = new Uint8Array(8 * 8);
  for (let mc = 0; mc < 8; mc++) {
    const m0 = (mc >> 2) & 1;
    const m1 = (mc >> 1) & 1;
    const m2 = mc & 1;
    for (let ku = 0; ku < 8; ku++) {
      const col = CANONICAL_CMY[ku];
      const v = ((col[0] ^ m0) << 2) | ((col[1] ^ m1) << 1) | (col[2] ^ m2);
      tbl[mc * 8 + ku] = CMY_BITS_TO_CANON_IDX[v];
    }
  }
  return tbl;
})();

export interface EncodeOptions {
  readonly ecLevel?: ECLevel | string;
  readonly version?: number | null;
  readonly compress?: CompressMode;
  readonly maskId?: number | null;
  readonly extension?: string | null;
}

export async function encodeMatrix(
  data: string | Uint8Array,
  options: EncodeOptions = {},
): Promise<ColorQRMatrix> {
  const ecLevel = parseECLevel(options.ecLevel ?? ECLevel.M);
  const version = options.version ?? null;
  const compress = options.compress ?? "auto";
  const maskId = options.maskId ?? null;
  const extension = options.extension ?? null;

  if (maskId !== null && (maskId < 0 || maskId > 127 || !Number.isInteger(maskId))) {
    throw new Error(`maskId must be an integer in 0..127, got ${String(maskId)}`);
  }

  const encoded = await selectVersionAndEncodeData(data, ecLevel, version, compress, extension);
  const codewords = ldpcEncodeCodewords(encoded.codewords, encoded.version, ecLevel);
  const nTx = codewords.length * 8;
  const numTxPx = (nTx / 3) | 0;

  const { cmy: baseCmy, funcMask, size } = buildBaseGrid(encoded.version, true);
  const indices = dataModuleIndices(encoded.version);
  const { txToSlot } = sRandomInterleave3d(encoded.version, numTxPx);

  const txFlat = new Uint8Array(numTxPx * 3);
  let bitPos = 0;
  for (let i = 0; i < codewords.length; i++) {
    const b = codewords[i];
    for (let k = 7; k >= 0; k--) {
      txFlat[txToSlot[bitPos++]] = (b >> k) & 1;
    }
  }

  for (let px = 0; px < numTxPx; px++) {
    const dst = indices[px] * 3;
    const src = px * 3;
    baseCmy[dst] = txFlat[src];
    baseCmy[dst + 1] = txFlat[src + 1];
    baseCmy[dst + 2] = txFlat[src + 2];
  }
  for (let j = 0; j < indices.length - numTxPx; j++) {
    const dst = indices[numTxPx + j] * 3;
    const col = CANONICAL_CMY[j & 7];
    baseCmy[dst] = col[0];
    baseCmy[dst + 1] = col[1];
    baseCmy[dst + 2] = col[2];
  }

  const masked = selectBestMaskAndApply(baseCmy, funcMask, size, ecLevel, maskId);
  return {
    version: encoded.version,
    ecLevel,
    maskId: masked.maskId,
    size,
    cmy: masked.cmy,
  };
}

export interface AudioEncodeOptions {
  readonly ecLevel?: ECLevel | string;
  readonly version?: number | null;
  readonly profile?: AudioProfile | string;
  readonly targetSampleRate?: number;
  readonly subPx?: number;
}

export function encodeAudioMatrix(
  pcm16: Int16Array,
  srcSampleRate: number,
  options: AudioEncodeOptions = {},
): ColorQRMatrix {
  const ecLevel = parseECLevel(options.ecLevel ?? ECLevel.M);
  const version = options.version ?? null;
  const profile = options.profile ?? AudioProfile.BALANCED;
  const subPx = options.subPx ?? AUDIO_DEFAULT_SUB_PX;

  const prep = prepareContinuousAudioSamples(
    pcm16,
    srcSampleRate,
    profile,
    options.targetSampleRate,
    subPx,
    version,
  );

  const { rgbFloat: baseRgbFloat, size: n } = buildAudioBaseGrid(prep.version);
  applyAudioFormatInfo(baseRgbFloat, n, ecLevel, 0);
  const layout = audioSerpentineCoords(prep.version);

  const hdrCmy = packCodewordsToCmyBits(prep.headerRs30, layout.headerRows.length);
  for (let i = 0; i < layout.headerRows.length; i++) {
    const r = layout.headerRows[i];
    const c = layout.headerCols[i];
    const base = (r * n + c) * 3;
    baseRgbFloat[base] = 1 - hdrCmy[i * 3];
    baseRgbFloat[base + 1] = 1 - hdrCmy[i * 3 + 1];
    baseRgbFloat[base + 2] = 1 - hdrCmy[i * 3 + 2];
  }

  // Full vertical pixel strip buffer of shape (n * subPx, n, 3)
  const audioPixels = new Float32Array(n * subPx * n * 3);
  for (let r = 0; r < n; r++) {
    for (let dy = 0; dy < subPx; dy++) {
      const dstRow = r * subPx + dy;
      for (let c = 0; c < n; c++) {
        const src = (r * n + c) * 3;
        const dst = (dstRow * n + c) * 3;
        audioPixels[dst] = baseRgbFloat[src];
        audioPixels[dst + 1] = baseRgbFloat[src + 1];
        audioPixels[dst + 2] = baseRgbFloat[src + 2];
      }
    }
  }

  const nStripMods = layout.stripRows.length;
  const rowTriplets = new Float64Array(nStripMods * subPx * 3);
  rowTriplets.fill(0.5);
  for (let i = 0; i < prep.totalSamples; i++) {
    rowTriplets[i] = Math.max(0.0, Math.min(1.0, 0.5 + AUDIO_STRIP_SCALE * prep.waveNorm[i]));
  }

  for (let i = 0; i < nStripMods; i++) {
    const r = layout.stripRows[i];
    const c = layout.stripCols[i];
    const down = layout.isDown[i] !== 0;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    for (let step = 0; step < subPx; step++) {
      const srcBase = (i * subPx + step) * 3;
      const targetRow = down ? r * subPx + step : (r + 1) * subPx - 1 - step;
      const dst = (targetRow * n + c) * 3;
      const vr = rowTriplets[srcBase];
      const vg = rowTriplets[srcBase + 1];
      const vb = rowTriplets[srcBase + 2];
      audioPixels[dst] = vr;
      audioPixels[dst + 1] = vg;
      audioPixels[dst + 2] = vb;
      sumR += vr;
      sumG += vg;
      sumB += vb;
    }
    const coarse = (r * n + c) * 3;
    baseRgbFloat[coarse] = sumR / subPx;
    baseRgbFloat[coarse + 1] = sumG / subPx;
    baseRgbFloat[coarse + 2] = sumB / subPx;
  }

  const rgbFloat = Float32Array.from(baseRgbFloat);
  const cmy = new Uint8Array(rgbFloat.length);
  for (let i = 0; i < rgbFloat.length; i++) {
    cmy[i] = rgbFloat[i] < 0.5 ? 1 : 0;
  }

  return {
    version: prep.version,
    ecLevel,
    maskId: 0,
    size: n,
    cmy,
    isAudio: true,
    rgbFloat,
    audioPixels,
    audioSubPx: subPx,
  };
}

export function decodeAudioFromMatrix(matrix: ColorQRMatrix): DecodeResult {
  if (!matrix.isAudio || !matrix.audioPixels) {
    throw new DecodeError("Matrix is not a continuous Audio ColorQRMatrix");
  }
  const n = matrix.size;
  const subPx = Math.max(1, matrix.audioSubPx ?? AUDIO_DEFAULT_SUB_PX);
  const expectedLen = n * subPx * n * 3;
  if (matrix.audioPixels.length !== expectedLen) {
    throw new DecodeError(`Expected ${expectedLen} audioPixels, got ${matrix.audioPixels.length}`);
  }

  if (matrix.version >= 7) {
    decodeVersionInfo(readVersionInfoSamples(matrix.cmy, n), matrix.version);
  }
  const { ecLevel, totalBitErrors } = decodeFormatInfoChannels(
    readFormatInfoSamples(matrix.cmy, n),
    AUDIO_FORMAT_MASK,
  );

  const layout = audioSerpentineCoords(matrix.version);
  const hdrCmy = new Uint8Array(layout.headerRows.length * 3);
  for (let i = 0; i < layout.headerRows.length; i++) {
    const src = (layout.headerRows[i] * n + layout.headerCols[i]) * 3;
    hdrCmy[i * 3] = matrix.cmy[src];
    hdrCmy[i * 3 + 1] = matrix.cmy[src + 1];
    hdrCmy[i * 3 + 2] = matrix.cmy[src + 2];
  }
  const hdrCw = unpackCmyBitsToCodewords(hdrCmy, 30);
  const hdr = decodeAudioHeaderRs(hdrCw);
  if (hdr.subPx !== subPx) {
    throw new DecodeError(`Matrix subPx=${subPx} != header subPx=${hdr.subPx}`);
  }

  const nMods = layout.stripRows.length;
  const calibrated = new Float64Array(nMods * subPx * 3);
  for (let i = 0; i < nMods; i++) {
    const r = layout.stripRows[i];
    const c = layout.stripCols[i];
    const down = layout.isDown[i] !== 0;
    for (let step = 0; step < subPx; step++) {
      const targetRow = down ? r * subPx + step : (r + 1) * subPx - 1 - step;
      const src = (targetRow * n + c) * 3;
      const dst = (i * subPx + step) * 3;
      calibrated[dst] = matrix.audioPixels[src];
      calibrated[dst + 1] = matrix.audioPixels[src + 1];
      calibrated[dst + 2] = matrix.audioPixels[src + 2];
    }
  }

  const pcm16 = reconstructPcm16FromCalibratedStrips(
    calibrated,
    layout.touchesEnter,
    layout.touchesExit,
    subPx,
    hdr.sampleRate,
    hdr.totalSamples,
    hdr.peakPcm16,
    0.0,
    false,
  );
  const wavBytes = encodePcm16Wav(pcm16, hdr.sampleRate);
  const audioInfo: AudioDecodeInfo = {
    sampleRate: hdr.sampleRate,
    profile: hdr.profile,
    pcm16,
    durationSec: pcm16.length / hdr.sampleRate,
    subPx,
    totalSamples: hdr.totalSamples,
    peakPcm16: hdr.peakPcm16,
    headerCorrectedErrors: hdr.correctedErrors,
  };
  return {
    data: wavBytes,
    text: null,
    version: matrix.version,
    ecLevel,
    maskId: 0,
    modes: [],
    compressed: false,
    correctedErrors: hdr.correctedErrors,
    formatBitErrors: totalBitErrors,
    extension: "wav",
    audio: audioInfo,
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

  const { copy1, copy2 } = readUnifiedFormatBinary(cmyGrid, size);
  const { ecLevel, maskId, totalBitErrors } = decodeUnifiedFormatBinary(copy1, copy2);

  const spec = getLdpcSpec(version, ecLevel);
  const numTxPx = (spec.totalBits / 3) | 0;
  const indices = dataModuleIndices(version);
  const pats128 = maskPatterns128(version);
  const { txToSlot, txChannels } = sRandomInterleave3d(version, numTxPx);

  const mOff = maskId * size * size;
  const unmaskedFlat = new Uint8Array(numTxPx * 3);
  for (let px = 0; px < numTxPx; px++) {
    const cell = indices[px];
    const mc = pats128[mOff + cell];
    const src = cell * 3;
    const dst = px * 3;
    unmaskedFlat[dst] = cmyGrid[src] ^ ((mc >> 2) & 1);
    unmaskedFlat[dst + 1] = cmyGrid[src + 1] ^ ((mc >> 1) & 1);
    unmaskedFlat[dst + 2] = cmyGrid[src + 2] ^ (mc & 1);
  }

  const rxTxBits = new Uint8Array(spec.totalBits);
  for (let i = 0; i < spec.totalBits; i++) {
    rxTxBits[i] = unmaskedFlat[txToSlot[i]];
  }

  const { data: dataCw, correctedErrors } = ldpcDecodeBinary(
    rxTxBits,
    txChannels,
    version,
    ecLevel,
  );
  const { data, modes, compressed, extension } = await decodeDataCodewords(dataCw, version);

  return {
    data,
    text: tryDecodeUtf8(data),
    version,
    ecLevel,
    maskId,
    modes,
    compressed,
    correctedErrors,
    formatBitErrors: totalBitErrors,
    extension,
  };
}

export interface DecodeRgbOptions {
  readonly forceLowpass?: boolean;
  readonly focusScore?: number;
  readonly estimateStripNoise?: () => number;
}

export function decodeAudioRgbGrid(
  rgbGrid: Float64Array,
  size: number,
  subRowSampler?: SubRowSampler,
  options?: DecodeRgbOptions,
): DecodeResult {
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
  const { ecLevel, totalBitErrors } = decodeFormatInfoChannels(
    fmtSamples,
    AUDIO_FORMAT_MASK,
  );

  const layout = audioSerpentineCoords(version);
  let bestModel = null as ReturnType<typeof fitAudioCalibrationModel> | null;
  let hdr: ReturnType<typeof decodeAudioHeaderRs> | null = null;
  let lastError: unknown = null;

  const rawHdrCmy = new Uint8Array(layout.headerRows.length * 3);
  for (let i = 0; i < layout.headerRows.length; i++) {
    const src = (layout.headerRows[i] * size + layout.headerCols[i]) * 3;
    rawHdrCmy[i * 3] = binCmy[src];
    rawHdrCmy[i * 3 + 1] = binCmy[src + 1];
    rawHdrCmy[i * 3 + 2] = binCmy[src + 2];
  }

  for (const useBr of [true, false]) {
    try {
      const model = fitAudioCalibrationModel(rgbGrid, size, useBr);
      const calHdrCmy = calibrateHeaderToCmyBits(
        rgbGrid,
        layout.headerRows,
        layout.headerCols,
        model,
      );
      for (const candCmy of [calHdrCmy, rawHdrCmy]) {
        try {
          const cw = unpackCmyBitsToCodewords(candCmy, 30);
          hdr = decodeAudioHeaderRs(cw);
          bestModel = model;
          break;
        } catch (err) {
          lastError = err;
        }
      }
      if (hdr !== null) break;
    } catch (err) {
      lastError = err;
    }
  }

  if (hdr === null || bestModel === null) {
    throw (lastError ?? new DecodeError("Failed to decode continuous audio header"));
  }

  let samplesRgb: Float64Array;
  let sampleRowCoords: Float64Array;
  let sampleColCoords: Float64Array;

  if (subRowSampler) {
    const sampled = subRowSampler(
      layout.stripRows,
      layout.stripCols,
      layout.isDown,
      hdr.subPx,
    );
    samplesRgb = sampled.samplesRgb;
    sampleRowCoords = sampled.sampleRowCoords;
    sampleColCoords = sampled.sampleColCoords;
  } else if (hdr.subPx === 1) {
    const m = layout.stripRows.length;
    samplesRgb = new Float64Array(m * 3);
    sampleRowCoords = new Float64Array(m);
    sampleColCoords = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      const r = layout.stripRows[i];
      const c = layout.stripCols[i];
      const src = (r * size + c) * 3;
      samplesRgb[i * 3] = rgbGrid[src];
      samplesRgb[i * 3 + 1] = rgbGrid[src + 1];
      samplesRgb[i * 3 + 2] = rgbGrid[src + 2];
      sampleRowCoords[i] = r;
      sampleColCoords[i] = c;
    }
  } else {
    throw new DecodeError("Continuous 1px audio symbol (subPx > 1) requires subRowSampler");
  }

  const totalRows = (samplesRgb.length / 3) | 0;
  const calibrated = new Float64Array(totalRows * 3);
  for (let i = 0; i < totalRows; i++) {
    const [lr, lg, lb] = calibrateSingleSample(
      samplesRgb[i * 3],
      samplesRgb[i * 3 + 1],
      samplesRgb[i * 3 + 2],
      sampleRowCoords[i],
      sampleColCoords[i],
      bestModel,
    );
    calibrated[i * 3] = lr;
    calibrated[i * 3 + 1] = lg;
    calibrated[i * 3 + 2] = lb;
  }

  const stripNoise = options?.estimateStripNoise ? options.estimateStripNoise() : 0.0;
  const applyLowpass =
    Boolean(options?.forceLowpass) || bestModel.isDegraded || stripNoise > 0.0022;
  const pcm16 = reconstructPcm16FromCalibratedStrips(
    calibrated,
    layout.touchesEnter,
    layout.touchesExit,
    hdr.subPx,
    hdr.sampleRate,
    hdr.totalSamples,
    hdr.peakPcm16,
    bestModel.psfAlpha,
    bestModel.isDegraded,
    applyLowpass,
  );
  const wavBytes = encodePcm16Wav(pcm16, hdr.sampleRate);
  const audioInfo: AudioDecodeInfo = {
    sampleRate: hdr.sampleRate,
    profile: hdr.profile,
    pcm16,
    durationSec: pcm16.length / hdr.sampleRate,
    subPx: hdr.subPx,
    totalSamples: hdr.totalSamples,
    peakPcm16: hdr.peakPcm16,
    headerCorrectedErrors: hdr.correctedErrors,
    psfAlpha: bestModel.psfAlpha,
    focusScore: options?.focusScore ?? 1.0,
    noiseFiltered: applyLowpass,
  };
  return {
    data: wavBytes,
    text: null,
    version,
    ecLevel,
    maskId: 0,
    modes: [],
    compressed: false,
    correctedErrors: hdr.correctedErrors,
    formatBitErrors: totalBitErrors,
    extension: "wav",
    audio: audioInfo,
  };
}

function buildFormatRefCoords(
  n: number,
  ecLevel: ECLevel,
  maskId: number,
): { readonly rows: Int32Array; readonly cols: Int32Array; readonly colorIdx: Uint8Array } {
  const c45 = encodeUnifiedFormat45(ecLevel, maskId);
  const [copy1, copy2] = formatInfoCoords(n);
  const rows = new Int32Array(30);
  const cols = new Int32Array(30);
  const colorIdx = new Uint8Array(30);
  let p = 0;
  for (let idx = 0; idx < 15; idx++) {
    const cBit = Number((c45 >> BigInt(44 - idx * 3)) & 1n);
    const mBit = Number((c45 >> BigInt(44 - (idx * 3 + 1))) & 1n);
    const yBit = Number((c45 >> BigInt(44 - (idx * 3 + 2))) & 1n);
    const col = CMY_BITS_TO_CANON_IDX[(cBit << 2) | (mBit << 1) | yBit];
    for (const [rf, cf] of [copy1[idx], copy2[idx]] as const) {
      rows[p] = rf;
      cols[p] = cf;
      colorIdx[p] = col;
      p++;
    }
  }
  return { rows, cols, colorIdx };
}

async function decodeCalibratedLlrPass(
  cal: CalibratedGridLLR,
  version: number,
  n: number,
  deep: boolean,
): Promise<DecodeResult> {
  const { ecLevel, maskId, totalBitErrors } = decodeUnifiedFormatLlr(
    readUnifiedFormatLlr(cal.llrCmy, n),
  );
  const spec = getLdpcSpec(version, ecLevel);
  const numTxPx = (spec.totalBits / 3) | 0;
  const indices = dataModuleIndices(version);
  const pats128 = maskPatterns128(version);
  const { txToSlot } = sRandomInterleave3d(version, numTxPx);

  const mOff = maskId * n * n;
  const logp8Unmasked = new Float64Array(numTxPx * 8);
  const hardUnmaskedFlat = new Uint8Array(numTxPx * 3);

  for (let px = 0; px < numTxPx; px++) {
    const cell = indices[px];
    const mc = pats128[mOff + cell];
    const visLBase = cell * 8;
    const dstLBase = px * 8;
    const pBase = mc * 8;
    for (let ku = 0; ku < 8; ku++) {
      logp8Unmasked[dstLBase + ku] = cal.logp8[visLBase + PERM_MASK_XOR[pBase + ku]];
    }
    const cBase = cell * 3;
    const hBase = px * 3;
    hardUnmaskedFlat[hBase] = cal.cmyHard[cBase] ^ ((mc >> 2) & 1);
    hardUnmaskedFlat[hBase + 1] = cal.cmyHard[cBase + 1] ^ ((mc >> 1) & 1);
    hardUnmaskedFlat[hBase + 2] = cal.cmyHard[cBase + 2] ^ (mc & 1);
  }

  const hardInitTx = new Uint8Array(spec.totalBits);
  for (let i = 0; i < spec.totalBits; i++) {
    hardInitTx[i] = hardUnmaskedFlat[txToSlot[i]];
  }

  const { data: dataCw, correctedErrors } = ldpcDecodeBicmId(
    logp8Unmasked,
    numTxPx,
    txToSlot,
    version,
    ecLevel,
    hardInitTx,
    deep,
  );
  const { data, modes, compressed, extension } = await decodeDataCodewords(dataCw, version);
  return {
    data,
    text: tryDecodeUtf8(data),
    version,
    ecLevel,
    maskId,
    modes,
    compressed,
    correctedErrors,
    formatBitErrors: totalBitErrors,
    extension,
  };
}

async function decodeRgbGridStandard(
  rgbGrid: Float64Array,
  size: number,
): Promise<DecodeResult> {
  let version: number;
  try {
    version = versionFromSize(size);
  } catch (err) {
    throw new DecodeError((err as Error).message);
  }

  type KnownFmt = { readonly ecLevel: ECLevel; readonly maskId: number };
  let knownFmt: KnownFmt | null = null;
  let lastError: unknown = null;

  try {
    const cal1 = calibrateRgbToLlr(rgbGrid, size, {
      spatialInterpolation: true,
      deblurPsf: false,
    });
    const f = decodeUnifiedFormatLlr(readUnifiedFormatLlr(cal1.llrCmy, size));
    knownFmt = { ecLevel: f.ecLevel, maskId: f.maskId };
    return await decodeCalibratedLlrPass(cal1, version, size, false);
  } catch (err) {
    lastError = err;
  }

  let fmtOk = knownFmt !== null;
  for (const spFlag of [true, false]) {
    if (!spFlag && !fmtOk) break;
    try {
      const kf = knownFmt as KnownFmt | null;
      let extraRef = kf !== null ? buildFormatRefCoords(size, kf.ecLevel, kf.maskId) : null;
      let cal2 = calibrateRgbToLlr(rgbGrid, size, {
        spatialInterpolation: spFlag,
        deblurPsf: true,
        extraRefCoords: extraRef,
      });
      if (knownFmt === null) {
        const f2 = decodeUnifiedFormatLlr(readUnifiedFormatLlr(cal2.llrCmy, size));
        fmtOk = true;
        extraRef = buildFormatRefCoords(size, f2.ecLevel, f2.maskId);
        cal2 = calibrateRgbToLlr(rgbGrid, size, {
          spatialInterpolation: spFlag,
          deblurPsf: true,
          extraRefCoords: extraRef,
        });
      }
      return await decodeCalibratedLlrPass(cal2, version, size, true);
    } catch (err) {
      lastError = err;
    }
  }

  throw lastError ?? new DecodeError("Failed to decode standard ColorQR");
}

export async function decodeRgbGrid(
  rgbGrid: Float64Array,
  size: number,
  subRowSampler?: SubRowSampler,
  options?: DecodeRgbOptions,
): Promise<DecodeResult> {
  let version = 0;
  try {
    version = versionFromSize(size);
  } catch (err) {
    throw new DecodeError((err as Error).message);
  }

  let detectedAudio = false;
  if (version >= MIN_AUDIO_VERSION) {
    try {
      const binCmy = binarizeGridWithCorners(rgbGrid, size);
      detectedAudio =
        tryDecodeAudioFormatSamples(readFormatInfoSamples(binCmy, size)) !== null;
    } catch {
      detectedAudio = false;
    }
  }

  if (detectedAudio) {
    return decodeAudioRgbGrid(rgbGrid, size, subRowSampler, options);
  }

  let lastError: unknown = null;
  try {
    return await decodeRgbGridStandard(rgbGrid, size);
  } catch (err) {
    if (
      err instanceof FormatError ||
      err instanceof LDPCDecodeError ||
      err instanceof ReedSolomonError ||
      err instanceof DecodeError
    ) {
      lastError = err;
    } else {
      throw err;
    }
  }

  if (version >= MIN_AUDIO_VERSION) {
    try {
      return decodeAudioRgbGrid(rgbGrid, size, subRowSampler, options);
    } catch {
      // Fall through to standard error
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

  if (matrix.audioPixels) {
    const subPx = Math.max(1, matrix.audioSubPx ?? AUDIO_DEFAULT_SUB_PX);
    const audioPx = matrix.audioPixels;
    const totalSrcRows = n * subPx;
    const corePx = n * moduleSize;
    const qzPx = quietZone * moduleSize;
    for (let dy = 0; dy < corePx; dy++) {
      const srcRow =
        moduleSize === subPx
          ? dy
          : Math.min(totalSrcRows - 1, Math.floor(((dy + 0.5) * subPx) / moduleSize));
      const dstY = qzPx + dy;
      const rowBase = dstY * pxSize;
      for (let c = 0; c < n; c++) {
        const src = (srcRow * n + c) * 3;
        const R = Math.round(Math.max(0, Math.min(1, audioPx[src])) * 255);
        const G = Math.round(Math.max(0, Math.min(1, audioPx[src + 1])) * 255);
        const B = Math.round(Math.max(0, Math.min(1, audioPx[src + 2])) * 255);
        const px0 = qzPx + c * moduleSize;
        for (let dx = 0; dx < moduleSize; dx++) {
          const dst = (rowBase + px0 + dx) * 4;
          rgba[dst] = R;
          rgba[dst + 1] = G;
          rgba[dst + 2] = B;
          rgba[dst + 3] = 255;
        }
      }
    }
    return { rgba, width: pxSize, height: pxSize };
  }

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
