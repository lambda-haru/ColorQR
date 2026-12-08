import { MAX_VERSION, MIN_AUDIO_VERSION, type RSSpec, getAudioRSSpec } from "./spec.ts";
import { AudioProfile, CapacityError, DecodeError, type ECLevel, parseAudioProfile } from "./types.ts";

export const AUDIO_MAGIC = [0x43, 0x51, 0x41, 0x31] as const; // "CQA1"
export const AUDIO_HEADER_BYTES = 14;
export const AUDIO_FRAME_SAMPLES = 240;

const PROFILE_PARAMS: Record<AudioProfile, readonly [number, number]> = {
  long: [6000, 2],
  balanced: [6000, 3],
  clear: [8000, 4],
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

const IMA_STEP_TABLE: readonly number[] = [
  7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
  19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
  50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
  130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
  337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
  876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
  2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
  5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
  15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

const INDEX_ADJUST: Record<number, readonly number[]> = {
  2: [-1, 3],
  3: [-1, -1, 2, 5],
  4: [-1, -1, -1, -1, 2, 4, 6, 8],
};

export function profileDefaults(profile: AudioProfile | string): readonly [number, number] {
  return PROFILE_PARAMS[parseAudioProfile(profile)];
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

  // "RIFF"
  buf[0] = 0x52;
  buf[1] = 0x49;
  buf[2] = 0x46;
  buf[3] = 0x46;
  dv.setUint32(4, 36 + dataLen, true);
  // "WAVE"
  buf[8] = 0x57;
  buf[9] = 0x41;
  buf[10] = 0x56;
  buf[11] = 0x45;
  // "fmt "
  buf[12] = 0x66;
  buf[13] = 0x6d;
  buf[14] = 0x74;
  buf[15] = 0x20;
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true); // PCM
  dv.setUint16(22, 1, true); // mono
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  // "data"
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
    const s = Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32768)));
    out[i] = s;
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
  const dstLen = Math.max(1, Math.round((pcm16.length * dstRate) / srcRate));
  const out = new Int16Array(dstLen);

  if (dstRate < srcRate) {
    const ratio = srcRate / dstRate;
    for (let i = 0; i < dstLen; i++) {
      const s0 = Math.max(0, Math.floor(i * ratio));
      const s1 = Math.min(pcm16.length, Math.max(s0 + 1, Math.ceil((i + 1) * ratio)));
      let sum = 0;
      for (let j = s0; j < s1; j++) sum += pcm16[j];
      out[i] = Math.max(-32768, Math.min(32767, Math.round(sum / (s1 - s0))));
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
      out[i] = Math.max(-32768, Math.min(32767, Math.round(v)));
    }
  }
  return out;
}

function frameByteSize(nSamples: number, bits: number): number {
  const codes = Math.max(0, nSamples - 1);
  return 3 + Math.floor((codes * bits + 7) / 8);
}

function encodeAdpcmFrame(
  samples: Int16Array,
  start: number,
  nSamples: number,
  bits: number,
  initStepIdx: number,
): { readonly frameBytes: Uint8Array; readonly endPred: number; readonly endStepIdx: number } {
  const initPred = samples[start];
  let stepIdx = Math.max(0, Math.min(88, initStepIdx));
  let pred = initPred;

  const signBit = 1 << (bits - 1);
  const maxMag = signBit - 1;
  const adjTable = INDEX_ADJUST[bits];
  const fLen = frameByteSize(nSamples, bits);
  const out = new Uint8Array(fLen);

  // 3B frame header: int16 BE initPred + uint8 stepIdx
  out[0] = (initPred >> 8) & 0xff;
  out[1] = initPred & 0xff;
  out[2] = stepIdx;

  let bitPos = 0;
  for (let i = 1; i < nSamples; i++) {
    const step = IMA_STEP_TABLE[stepIdx];
    const diff = samples[start + i] - pred;
    const sign = diff < 0 ? signBit : 0;
    const absDiff = diff < 0 ? -diff : diff;

    let mag = bits >= 2 ? Math.floor((absDiff << (bits - 2)) / step) : 0;
    if (mag > maxMag) mag = maxMag;
    const code = sign | mag;

    for (let sh = bits - 1; sh >= 0; sh--) {
      if ((code >> sh) & 1) {
        out[3 + (bitPos >> 3)] |= 1 << (7 - (bitPos & 7));
      }
      bitPos++;
    }

    const delta = ((2 * mag + 1) * step) >> (bits - 1);
    pred = sign !== 0 ? pred - delta : pred + delta;
    if (pred > 32767) pred = 32767;
    else if (pred < -32768) pred = -32768;

    stepIdx += adjTable[mag];
    if (stepIdx < 0) stepIdx = 0;
    else if (stepIdx > 88) stepIdx = 88;
  }

  return { frameBytes: out, endPred: pred, endStepIdx: stepIdx };
}

function decodeAdpcmFrame(
  data: Uint8Array,
  offset: number,
  nSamples: number,
  bits: number,
): Int16Array {
  const rawPred = (data[offset] << 8) | data[offset + 1];
  let pred = rawPred >= 0x8000 ? rawPred - 0x10000 : rawPred;
  let stepIdx = data[offset + 2];
  if (stepIdx > 88) stepIdx = 88;

  const out = new Int16Array(nSamples);
  out[0] = pred;

  const signBit = 1 << (bits - 1);
  const magMask = signBit - 1;
  const adjTable = INDEX_ADJUST[bits];
  let bitPos = 0;

  for (let i = 1; i < nSamples; i++) {
    let code = 0;
    for (let k = 0; k < bits; k++) {
      const bit = (data[offset + 3 + (bitPos >> 3)] >> (7 - (bitPos & 7))) & 1;
      code = (code << 1) | bit;
      bitPos++;
    }

    const step = IMA_STEP_TABLE[stepIdx];
    const sign = (code & signBit) !== 0;
    const mag = code & magMask;
    const delta = ((2 * mag + 1) * step) >> (bits - 1);
    pred = sign ? pred - delta : pred + delta;
    if (pred > 32767) pred = 32767;
    else if (pred < -32768) pred = -32768;
    out[i] = pred;

    stepIdx += adjTable[mag];
    if (stepIdx < 0) stepIdx = 0;
    else if (stepIdx > 88) stepIdx = 88;
  }

  return out;
}

export function encodeAudioPayload(
  pcm16: Int16Array,
  srcSampleRate: number,
  profileInput: AudioProfile | string = AudioProfile.BALANCED,
  targetSampleRate?: number,
  bitsPerSample?: number,
): {
  readonly payload: Uint8Array;
  readonly sampleRate: number;
  readonly bitsPerSample: number;
  readonly profile: AudioProfile;
} {
  const profile = parseAudioProfile(profileInput);
  const [defRate, defBits] = PROFILE_PARAMS[profile];
  const dstRate = targetSampleRate ?? defRate;
  const bits = bitsPerSample ?? defBits;

  if (bits !== 2 && bits !== 3 && bits !== 4) {
    throw new Error(`bitsPerSample must be 2, 3, or 4, got ${bits}`);
  }
  if (dstRate < 2000 || dstRate > 48000) {
    throw new Error(`targetSampleRate must be in 2000..48000, got ${dstRate}`);
  }

  const res = resamplePcm16(pcm16, srcSampleRate, dstRate);
  if (res.length === 0) {
    throw new Error("Cannot encode empty audio");
  }
  if (res.length >= 1 << 24) {
    throw new CapacityError("Audio length exceeds 24-bit sample limit");
  }

  const profId = dstRate === defRate && bits === defBits ? PROFILE_TO_ID[profile] : 3;
  const totalSamples = res.length;
  const header = new Uint8Array(AUDIO_HEADER_BYTES);
  header[0] = AUDIO_MAGIC[0];
  header[1] = AUDIO_MAGIC[1];
  header[2] = AUDIO_MAGIC[2];
  header[3] = AUDIO_MAGIC[3];
  header[4] = (profId << 4) | bits;
  header[5] = (dstRate >> 8) & 0xff;
  header[6] = dstRate & 0xff;
  header[7] = (AUDIO_FRAME_SAMPLES >> 8) & 0xff;
  header[8] = AUDIO_FRAME_SAMPLES & 0xff;
  header[9] = (totalSamples >> 16) & 0xff;
  header[10] = (totalSamples >> 8) & 0xff;
  header[11] = totalSamples & 0xff;
  const crc = crc16Ccitt(header, 12);
  header[12] = (crc >> 8) & 0xff;
  header[13] = crc & 0xff;

  const frames: Uint8Array[] = [header];
  let totalBytes = header.length;
  let stepIdx = 0;

  for (let start = 0; start < totalSamples; start += AUDIO_FRAME_SAMPLES) {
    const nSamp = Math.min(AUDIO_FRAME_SAMPLES, totalSamples - start);
    const enc = encodeAdpcmFrame(res, start, nSamp, bits, stepIdx);
    frames.push(enc.frameBytes);
    totalBytes += enc.frameBytes.length;
    stepIdx = enc.endStepIdx;
  }

  const payload = new Uint8Array(totalBytes);
  let pos = 0;
  for (const ch of frames) {
    payload.set(ch, pos);
    pos += ch.length;
  }

  return { payload, sampleRate: dstRate, bitsPerSample: bits, profile };
}

export function maxAudioPayloadBytes(version: number, ecLevel: ECLevel): number {
  const spec = getAudioRSSpec(version, ecLevel);
  if (spec.totalBlocks >= 2 && spec.totalDataCodewords > AUDIO_HEADER_BYTES * 2) {
    return spec.totalDataCodewords - AUDIO_HEADER_BYTES;
  }
  return spec.totalDataCodewords;
}

export function packAudioPayloadForRS(payload: Uint8Array, spec: RSSpec): Uint8Array {
  const cap = spec.totalDataCodewords;
  if (payload.length > cap) {
    throw new CapacityError(`Audio payload (${payload.length} B) exceeds capacity (${cap} B)`);
  }
  const out = new Uint8Array(cap);
  out.set(payload, 0);
  for (let i = payload.length; i < cap; i++) {
    out[i] = ((i - payload.length) & 1) === 0 ? 0xec : 0x11;
  }
  if (spec.totalBlocks >= 2 && payload.length <= cap - AUDIO_HEADER_BYTES) {
    out.set(payload.subarray(0, AUDIO_HEADER_BYTES), cap - AUDIO_HEADER_BYTES);
  }
  return out;
}

export function selectAudioVersionAndPack(
  payload: Uint8Array,
  ecLevel: ECLevel,
  version: number | null = null,
): { readonly version: number; readonly dataCodewords: Uint8Array } {
  if (version !== null) {
    if (version < MIN_AUDIO_VERSION || version > MAX_VERSION) {
      throw new Error(
        `Audio ColorQR version must be in ${MIN_AUDIO_VERSION}..${MAX_VERSION}, got ${version}`,
      );
    }
    const maxBytes = maxAudioPayloadBytes(version, ecLevel);
    if (payload.length > maxBytes) {
      throw new CapacityError(
        `Audio requires ${payload.length} B, exceeds V${version}-${ecLevel} capacity (${maxBytes} B)`,
      );
    }
    return {
      version,
      dataCodewords: packAudioPayloadForRS(payload, getAudioRSSpec(version, ecLevel)),
    };
  }

  for (let v = MIN_AUDIO_VERSION; v <= MAX_VERSION; v++) {
    if (payload.length <= maxAudioPayloadBytes(v, ecLevel)) {
      return {
        version: v,
        dataCodewords: packAudioPayloadForRS(payload, getAudioRSSpec(v, ecLevel)),
      };
    }
  }

  throw new CapacityError(
    `Audio payload (${payload.length} B) exceeds maximum V40-${ecLevel} audio capacity (${maxAudioPayloadBytes(40, ecLevel)} B)`,
  );
}

function parseAudioHeader(
  data: Uint8Array,
  offset: number,
): {
  readonly bits: number;
  readonly sampleRate: number;
  readonly profile: AudioProfile;
  readonly frameSamples: number;
  readonly totalSamples: number;
} {
  if (offset + AUDIO_HEADER_BYTES > data.length) {
    throw new DecodeError("Truncated audio header");
  }
  for (let i = 0; i < 4; i++) {
    if (data[offset + i] !== AUDIO_MAGIC[i]) {
      throw new DecodeError("Invalid audio header magic");
    }
  }
  const hdrSlice = data.subarray(offset, offset + 12);
  const expectedCrc = (data[offset + 12] << 8) | data[offset + 13];
  if (crc16Ccitt(hdrSlice, 12) !== expectedCrc) {
    throw new DecodeError("Audio header CRC mismatch");
  }
  const bitsAndProf = data[offset + 4];
  const bits = bitsAndProf & 0x0f;
  const profId = (bitsAndProf >> 4) & 0x0f;
  const sampleRate = (data[offset + 5] << 8) | data[offset + 6];
  const frameSamples = (data[offset + 7] << 8) | data[offset + 8];
  const totalSamples =
    (data[offset + 9] << 16) | (data[offset + 10] << 8) | data[offset + 11];
  if ((bits !== 2 && bits !== 3 && bits !== 4) || sampleRate < 1000 || frameSamples === 0) {
    throw new DecodeError("Unsupported audio header parameters");
  }
  if (totalSamples === 0) {
    throw new DecodeError("Empty totalSamples in audio header");
  }
  return {
    bits,
    sampleRate,
    profile: ID_TO_PROFILE[profId] ?? AudioProfile.BALANCED,
    frameSamples,
    totalSamples,
  };
}

export function decodeAudioPayloadWithPlc(
  dataCw: Uint8Array,
  validMask: Uint8Array,
): {
  readonly pcm16: Int16Array;
  readonly sampleRate: number;
  readonly bitsPerSample: number;
  readonly profile: AudioProfile;
  readonly totalFrames: number;
  readonly plcFrames: number;
  readonly audioDataBytes: number;
} {
  const n = dataCw.length;
  if (n < AUDIO_HEADER_BYTES) {
    throw new DecodeError("Decoded data too short for audio header");
  }

  const allValid = (start: number, len: number): boolean => {
    for (let k = 0; k < len; k++) {
      if (validMask[start + k] === 0) return false;
    }
    return true;
  };

  let parsed: ReturnType<typeof parseAudioHeader> | null = null;
  if (allValid(0, AUDIO_HEADER_BYTES)) {
    try {
      parsed = parseAudioHeader(dataCw, 0);
    } catch {
      parsed = null;
    }
  }
  if (parsed === null && n >= AUDIO_HEADER_BYTES * 2 && allValid(n - AUDIO_HEADER_BYTES, AUDIO_HEADER_BYTES)) {
    try {
      parsed = parseAudioHeader(dataCw, n - AUDIO_HEADER_BYTES);
    } catch {
      parsed = null;
    }
  }
  if (parsed === null) {
    for (const off of [0, n - AUDIO_HEADER_BYTES]) {
      if (off < 0) continue;
      try {
        parsed = parseAudioHeader(dataCw, off);
        break;
      } catch {
        // try next
      }
    }
  }
  if (parsed === null) {
    throw new DecodeError("Unable to recover CQA1 audio header");
  }

  const { bits, sampleRate, profile, frameSamples, totalSamples } = parsed;
  const totalFrames = Math.ceil(totalSamples / frameSamples);
  const decodedFrames: (Int16Array | null)[] = new Array(totalFrames).fill(null);
  const frameStarts = new Int32Array(totalFrames);
  const frameLens = new Int32Array(totalFrames);

  let pos = AUDIO_HEADER_BYTES;
  for (let fIdx = 0; fIdx < totalFrames; fIdx++) {
    const startSamp = fIdx * frameSamples;
    const nSamp = Math.min(frameSamples, totalSamples - startSamp);
    frameStarts[fIdx] = startSamp;
    frameLens[fIdx] = nSamp;

    const fLen = frameByteSize(nSamp, bits);
    if (pos + fLen > n) {
      throw new DecodeError("Audio frames exceed decoded data length");
    }
    if (allValid(pos, fLen)) {
      decodedFrames[fIdx] = decodeAdpcmFrame(dataCw, pos, nSamp, bits);
    }
    pos += fLen;
  }

  let plcFrames = 0;
  for (let i = 0; i < totalFrames; i++) {
    if (decodedFrames[i] === null) plcFrames++;
  }

  const pcmOut = new Int16Array(totalSamples);
  let i = 0;
  while (i < totalFrames) {
    const fr = decodedFrames[i];
    if (fr !== null) {
      pcmOut.set(fr, frameStarts[i]);
      i++;
      continue;
    }

    let j = i + 1;
    while (j < totalFrames && decodedFrames[j] === null) j++;

    const prevFrame = i > 0 ? decodedFrames[i - 1] : null;
    const nextFrame = j < totalFrames ? decodedFrames[j] : null;
    const leftVal = prevFrame !== null ? prevFrame[prevFrame.length - 1] : 0;
    const rightVal = nextFrame !== null ? nextFrame[0] : 0;

    const gapStart = frameStarts[i];
    const gapEnd = frameStarts[j - 1] + frameLens[j - 1];
    const gapLen = gapEnd - gapStart;

    for (let k = 0; k < gapLen; k++) {
      const t = (k + 1) / (gapLen + 1);
      const fade = 0.5 * (1.0 - Math.cos(Math.PI * t));
      let val: number;
      if (prevFrame !== null && nextFrame !== null && j - i <= 2) {
        val = leftVal * (1.0 - fade) + rightVal * fade;
      } else {
        const decayL = prevFrame !== null ? Math.exp((-3.0 * k) / Math.max(1, frameSamples)) : 0;
        const decayR =
          nextFrame !== null ? Math.exp((-3.0 * (gapLen - 1 - k)) / Math.max(1, frameSamples)) : 0;
        val = leftVal * decayL + rightVal * decayR;
      }
      pcmOut[gapStart + k] = Math.max(-32768, Math.min(32767, Math.round(val)));
    }
    i = j;
  }

  return {
    pcm16: pcmOut,
    sampleRate,
    bitsPerSample: bits,
    profile,
    totalFrames,
    plcFrames,
    audioDataBytes: pos,
  };
}
