import { rsDeinterleaveAndDecode, rsEncodeAndInterleave } from "./rs.ts";
import {
  AUDIO_DEFAULT_SUB_PX,
  AUDIO_SAMPLES_PER_ROW,
  AUDIO_STRIP_SCALE,
  MAX_VERSION,
  MIN_AUDIO_VERSION,
  audioMaxSamples,
  getAudioHeaderRSSpec,
} from "./spec.ts";
import { AudioProfile, CapacityError, DecodeError, parseAudioProfile } from "./types.ts";

export const AUDIO_MAGIC = [0x43, 0x41] as const; // "CA"
export const AUDIO_HEADER_BYTES = 12;

const PROFILE_RATES: Record<AudioProfile, number> = {
  long: 4000,
  balanced: 6000,
  clear: 8000,
};

const PROFILE_TO_ID: Record<AudioProfile, number> = {
  long: 0,
  balanced: 1,
  clear: 2,
};

const ID_TO_PROFILE: Record<number, AudioProfile> = {
  0: AudioProfile.LONG,
  1: AudioProfile.BALANCED,
  2: AudioProfile.CLEAR,
};

export function profileDefaultRate(profile: AudioProfile | string): number {
  return PROFILE_RATES[parseAudioProfile(profile)];
}

function crc16Ccitt(data: Uint8Array, len = data.length): number {
  let crc = 0xffff;
  for (let i = 0; i < len; i++) {
    crc ^= data[i] << 8;
    for (let b = 0; b < 8; b++) {
      crc = (crc & 0x8000) !== 0 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
  }
  return crc;
}

export function encodePcm16Wav(pcm16: Int16Array, sampleRate: number): Uint8Array {
  const dataLen = pcm16.length * 2;
  const buf = new Uint8Array(44 + dataLen);
  const dv = new DataView(buf.buffer);

  buf[0] = 0x52;
  buf[1] = 0x49;
  buf[2] = 0x46;
  buf[3] = 0x46;
  dv.setUint32(4, 36 + dataLen, true);
  buf[8] = 0x57;
  buf[9] = 0x41;
  buf[10] = 0x56;
  buf[11] = 0x45;
  buf[12] = 0x66;
  buf[13] = 0x6d;
  buf[14] = 0x74;
  buf[15] = 0x20;
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  buf[36] = 0x64;
  buf[37] = 0x61;
  buf[38] = 0x74;
  buf[39] = 0x61;
  dv.setUint32(40, dataLen, true);

  for (let i = 0; i < pcm16.length; i++) {
    dv.setInt16(44 + i * 2, pcm16[i], true);
  }
  return buf;
}

export function floatToPcm16(samples: Float32Array): Int16Array {
  const out = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    out[i] = Math.max(-32768, Math.min(32767, Math.floor(samples[i] * 32768 + 0.5)));
  }
  return out;
}

export function resamplePcm16(
  pcm16: Int16Array,
  srcRate: number,
  dstRate: number,
): Int16Array {
  if (pcm16.length === 0 || srcRate === dstRate) {
    return new Int16Array(pcm16);
  }
  const dstLen = Math.max(1, Math.floor((pcm16.length * dstRate) / srcRate + 0.5));
  const out = new Int16Array(dstLen);

  if (dstRate < srcRate) {
    const ratio = srcRate / dstRate;
    for (let i = 0; i < dstLen; i++) {
      const s0 = Math.max(0, Math.floor(i * ratio));
      const s1 = Math.min(pcm16.length, Math.max(s0 + 1, Math.ceil((i + 1) * ratio)));
      let sum = 0;
      for (let j = s0; j < s1; j++) sum += pcm16[j];
      out[i] = Math.max(-32768, Math.min(32767, Math.floor(sum / (s1 - s0) + 0.5)));
    }
  } else {
    const step = srcRate / dstRate;
    const maxIdx = pcm16.length - 1;
    for (let i = 0; i < dstLen; i++) {
      const pos = Math.min(maxIdx, i * step);
      const i0 = Math.floor(pos);
      const i1 = Math.min(maxIdx, i0 + 1);
      const frac = pos - i0;
      const v = pcm16[i0] * (1 - frac) + pcm16[i1] * frac;
      out[i] = Math.max(-32768, Math.min(32767, Math.floor(v + 0.5)));
    }
  }
  return out;
}

export function packAudioHeaderRs(
  profile: AudioProfile,
  subPx: number,
  sampleRate: number,
  totalSamples: number,
  peakPcm16: number,
): Uint8Array {
  if (subPx < 1 || subPx > 63 || !Number.isInteger(subPx)) {
    throw new Error(`subPx must be in 1..63, got ${subPx}`);
  }
  if (sampleRate < 1000 || sampleRate > 65535) {
    throw new Error(`sampleRate out of uint16 range: ${sampleRate}`);
  }
  if (totalSamples < 1 || totalSamples >= 1 << 24) {
    throw new CapacityError("totalSamples must be in 1..16777215");
  }
  const peakClamped = Math.max(1, Math.min(32768, Math.round(peakPcm16)));

  let profId = PROFILE_TO_ID[profile] ?? 3;
  if (sampleRate !== PROFILE_RATES[profile]) {
    profId = 3;
  }
  const profSubPx = ((profId & 0x03) << 6) | (subPx & 0x3f);

  const hdr = new Uint8Array(AUDIO_HEADER_BYTES);
  hdr[0] = AUDIO_MAGIC[0];
  hdr[1] = AUDIO_MAGIC[1];
  hdr[2] = profSubPx;
  hdr[3] = (sampleRate >> 8) & 0xff;
  hdr[4] = sampleRate & 0xff;
  hdr[5] = (totalSamples >> 16) & 0xff;
  hdr[6] = (totalSamples >> 8) & 0xff;
  hdr[7] = totalSamples & 0xff;
  hdr[8] = (peakClamped >> 8) & 0xff;
  hdr[9] = peakClamped & 0xff;
  const crc = crc16Ccitt(hdr, 10);
  hdr[10] = (crc >> 8) & 0xff;
  hdr[11] = crc & 0xff;

  return rsEncodeAndInterleave(hdr, getAudioHeaderRSSpec());
}

export function decodeAudioHeaderRs(codewords30: Uint8Array): {
  readonly profile: AudioProfile;
  readonly subPx: number;
  readonly sampleRate: number;
  readonly totalSamples: number;
  readonly peakPcm16: number;
  readonly correctedErrors: number;
} {
  if (codewords30.length !== 30) {
    throw new DecodeError(`Expected 30 header RS bytes, got ${codewords30.length}`);
  }
  const { data: hdr, correctedErrors } = rsDeinterleaveAndDecode(
    codewords30,
    getAudioHeaderRSSpec(),
  );
  if (hdr[0] !== AUDIO_MAGIC[0] || hdr[1] !== AUDIO_MAGIC[1]) {
    throw new DecodeError("Invalid analog audio header magic");
  }
  const expectedCrc = (hdr[10] << 8) | hdr[11];
  if (crc16Ccitt(hdr, 10) !== expectedCrc) {
    throw new DecodeError("Analog audio header CRC mismatch");
  }
  const profSubPx = hdr[2];
  const profId = (profSubPx >> 6) & 0x03;
  const subPx = profSubPx & 0x3f;
  const sampleRate = (hdr[3] << 8) | hdr[4];
  const totalSamples = (hdr[5] << 16) | (hdr[6] << 8) | hdr[7];
  const peakPcm16 = (hdr[8] << 8) | hdr[9];

  if (subPx < 1 || sampleRate < 1000 || totalSamples === 0 || peakPcm16 === 0) {
    throw new DecodeError("Corrupted analog audio header fields");
  }
  return {
    profile: ID_TO_PROFILE[profId] ?? AudioProfile.BALANCED,
    subPx,
    sampleRate,
    totalSamples,
    peakPcm16,
    correctedErrors,
  };
}

export function prepareContinuousAudioSamples(
  pcm16: Int16Array,
  srcSampleRate: number,
  profileInput: AudioProfile | string = AudioProfile.BALANCED,
  targetSampleRate?: number,
  subPx = AUDIO_DEFAULT_SUB_PX,
  version: number | null = null,
): {
  readonly version: number;
  readonly headerRs30: Uint8Array;
  readonly waveNorm: Float64Array;
  readonly profile: AudioProfile;
  readonly sampleRate: number;
  readonly totalSamples: number;
  readonly peakPcm16: number;
} {
  const profile = parseAudioProfile(profileInput);
  const dstRate = targetSampleRate ?? PROFILE_RATES[profile];
  if (dstRate < 2000 || dstRate > 48000) {
    throw new Error(`targetSampleRate must be in 2000..48000, got ${dstRate}`);
  }
  if (subPx < 1 || subPx > 63 || !Number.isInteger(subPx)) {
    throw new Error(`subPx must be in 1..63, got ${subPx}`);
  }

  const res = resamplePcm16(pcm16, srcSampleRate, dstRate);
  if (res.length === 0) {
    throw new Error("Cannot encode empty audio");
  }
  const totalSamples = res.length;

  let selVersion = -1;
  if (version !== null) {
    if (version < MIN_AUDIO_VERSION || version > MAX_VERSION || !Number.isInteger(version)) {
      throw new Error(
        `Audio ColorQR version must be in ${MIN_AUDIO_VERSION}..${MAX_VERSION}, got ${version}`,
      );
    }
    const maxSamp = audioMaxSamples(version, subPx);
    if (totalSamples > maxSamp) {
      throw new CapacityError(
        `Audio (${totalSamples} samples) exceeds V${version} capacity (${maxSamp} samples)`,
      );
    }
    selVersion = version;
  } else {
    for (let v = MIN_AUDIO_VERSION; v <= MAX_VERSION; v++) {
      if (totalSamples <= audioMaxSamples(v, subPx)) {
        selVersion = v;
        break;
      }
    }
    if (selVersion < 0) {
      throw new CapacityError(
        `Audio (${totalSamples} samples) exceeds V40 maximum (${audioMaxSamples(40, subPx)})`,
      );
    }
  }

  let peak = 1;
  for (let i = 0; i < totalSamples; i++) {
    const a = Math.abs(res[i]);
    if (a > peak) peak = a;
  }
  const waveNorm = new Float64Array(totalSamples);
  const invPeak = 1.0 / peak;
  for (let i = 0; i < totalSamples; i++) {
    waveNorm[i] = Math.max(-1.0, Math.min(1.0, res[i] * invPeak));
  }

  const headerRs30 = packAudioHeaderRs(profile, subPx, dstRate, totalSamples, peak);
  return {
    version: selVersion,
    headerRs30,
    waveNorm,
    profile,
    sampleRate: dstRate,
    totalSamples,
    peakPcm16: peak,
  };
}

function highpassZeroPhase(
  x: Float64Array,
  sampleRate: number,
  cutoffHz = 55.0,
): Float64Array {
  if (x.length < 4 || sampleRate <= cutoffHz * 2.5) {
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += x[i];
    const mean = sum / Math.max(1, x.length);
    const out = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = x[i] - mean;
    return out;
  }

  const dt = 1.0 / sampleRate;
  const rc = 1.0 / (2.0 * Math.PI * cutoffHz);
  const alpha = rc / (rc + dt);

  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += x[i];
  const mean = sum / x.length;

  const fwd = new Float64Array(x.length);
  fwd[0] = 0;
  for (let i = 1; i < x.length; i++) {
    const prev = x[i - 1] - mean;
    const cur = x[i] - mean;
    fwd[i] = alpha * (fwd[i - 1] + cur - prev);
  }

  const bwd = new Float64Array(x.length);
  bwd[x.length - 1] = 0;
  for (let i = x.length - 2; i >= 0; i--) {
    bwd[i] = alpha * (bwd[i + 1] + fwd[i] - fwd[i + 1]);
  }
  return bwd;
}

function runDf2tBiquad(
  x: Float64Array,
  b0: number,
  b1: number,
  b2: number,
  a1: number,
  a2: number,
  reverse: boolean,
): Float64Array {
  const n = x.length;
  const out = new Float64Array(n);
  const s0 = reverse ? x[n - 1] : x[0];
  let z1 = (1.0 - b0) * s0;
  let z2 = (b2 - a2) * s0;
  if (!reverse) {
    for (let i = 0; i < n; i++) {
      const xi = x[i];
      const yi = b0 * xi + z1;
      z1 = b1 * xi - a1 * yi + z2;
      z2 = b2 * xi - a2 * yi;
      out[i] = yi;
    }
  } else {
    for (let i = n - 1; i >= 0; i--) {
      const xi = x[i];
      const yi = b0 * xi + z1;
      z1 = b1 * xi - a1 * yi + z2;
      z2 = b2 * xi - a2 * yi;
      out[i] = yi;
    }
  }
  return out;
}

export function lowpassZeroPhase(
  x: Float64Array,
  sampleRate: number,
  cutoffHz: number,
): Float64Array {
  if (x.length < 6 || sampleRate <= 0 || cutoffHz >= 0.48 * sampleRate) {
    return new Float64Array(x);
  }
  const wn = Math.min(0.45, Math.max(0.04, cutoffHz / sampleRate));
  const omega = Math.tan(Math.PI * wn);
  const omega2 = omega * omega;
  const k2 = Math.SQRT2 * omega;
  const invD = 1.0 / (1.0 + k2 + omega2);
  const b0 = omega2 * invD;
  const b1 = 2.0 * b0;
  const b2 = b0;
  const a1 = 2.0 * (omega2 - 1.0) * invD;
  const a2 = (1.0 - k2 + omega2) * invD;

  const n = x.length;
  const pad = Math.min(n - 1, 24);
  const padded = new Float64Array(n + 2 * pad);
  for (let k = 0; k < pad; k++) {
    padded[k] = 2.0 * x[0] - x[pad - k];
    padded[pad + n + k] = 2.0 * x[n - 1] - x[n - 2 - k];
  }
  padded.set(x, pad);

  const fwd = runDf2tBiquad(padded, b0, b1, b2, a1, a2, false);
  const bwd = runDf2tBiquad(fwd, b0, b1, b2, a1, a2, true);
  return bwd.subarray(pad, pad + n);
}

export function reconstructPcm16FromCalibratedStrips(
  calibratedRows: Float64Array,
  touchesEnter: Uint8Array,
  touchesExit: Uint8Array,
  subPx: number,
  sampleRate: number,
  totalSamples: number,
  peakPcm16: number,
  psfAlpha = 0.0,
  applyHighpass = false,
  applyLowpass = applyHighpass,
  lowpassCutoffHz?: number,
): Int16Array {
  const nRows = (calibratedRows.length / 3) | 0;
  const nMods = (nRows / subPx) | 0;
  if (nMods * subPx * AUDIO_SAMPLES_PER_ROW < totalSamples) {
    throw new DecodeError("Not enough strip rows to cover header totalSamples");
  }

  const rows = new Float64Array(calibratedRows);

  if (psfAlpha > 0.02 && subPx >= 4) {
    for (let i = 0; i < nMods; i++) {
      const base = i * subPx;
      if (touchesEnter[i] !== 0) {
        for (let ch = 0; ch < 3; ch++) {
          rows[base * 3 + ch] =
            0.65 * rows[(base + 1) * 3 + ch] + 0.35 * rows[base * 3 + ch];
        }
      }
      if (touchesExit[i] !== 0) {
        const last = base + subPx - 1;
        for (let ch = 0; ch < 3; ch++) {
          rows[last * 3 + ch] =
            0.65 * rows[(last - 1) * 3 + ch] + 0.35 * rows[last * 3 + ch];
        }
      }
    }
  }

  if (psfAlpha > 0.03 && nRows >= 3) {
    const w = Math.min(0.45, psfAlpha * 0.7);
    const deblurred = new Float64Array(rows);
    for (let r = 1; r < nRows - 1; r++) {
      const dst = r * 3;
      const prev = (r - 1) * 3;
      const next = (r + 1) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const cur = rows[dst + ch];
        deblurred[dst + ch] = cur + w * (cur - 0.5 * (rows[prev + ch] + rows[next + ch]));
      }
    }
    rows.set(deblurred);
  }

  let waveNorm = new Float64Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    waveNorm[i] = (rows[i] - 0.5) / AUDIO_STRIP_SCALE;
  }
  if (applyHighpass) {
    waveNorm = new Float64Array(highpassZeroPhase(waveNorm, sampleRate, 55.0));
  }
  if (applyLowpass) {
    const lpHz = lowpassCutoffHz ?? Math.min(2800.0, 0.31 * sampleRate);
    waveNorm = new Float64Array(lowpassZeroPhase(waveNorm, sampleRate, lpHz));
  }

  const out = new Int16Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    const s = Math.floor(waveNorm[i] * peakPcm16 + 0.5);
    out[i] = Math.max(-32768, Math.min(32767, s));
  }
  return out;
}
