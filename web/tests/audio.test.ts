import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import path from "node:path";
import test from "node:test";

import {
  decodeAudioPayloadWithPlc,
  encodeAudioPayload,
  encodePcm16Wav,
  selectAudioVersionAndPack,
} from "../src/core/audioCodec.ts";
import {
  decodeAudioMatrixFromFloat,
  encodeAudioMatrix,
  matrixToRgba,
} from "../src/core/codec.ts";
import { rsDeinterleaveAndDecodeTolerant, rsEncodeAndInterleave } from "../src/core/rs.ts";
import { getAudioRSSpec } from "../src/core/spec.ts";
import { AudioProfile, ECLevel } from "../src/core/types.ts";
import { scanRgbaFrame } from "../src/vision/pipeline.ts";

const repoRoot = path.resolve(import.meta.dirname, "../..");
const pyEnv = {
  ...process.env,
  PYTHONPATH: path.join(repoRoot, "src"),
};

function runPythonJson(script: string, args: string[] = [], stdinInput?: string | Buffer): unknown {
  const out = execFileSync("python3", ["-c", script, ...args], {
    cwd: repoRoot,
    env: pyEnv,
    encoding: "utf8",
    input: stdinInput,
    maxBuffer: 64 * 1024 * 1024,
  });
  return JSON.parse(out);
}

function synthTestPcm(durationSec: number, sampleRate = 8000): Int16Array {
  const n = Math.round(durationSec * sampleRate);
  const out = new Int16Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const env = 0.65 + 0.35 * Math.sin(2 * Math.PI * 2.5 * t);
    const val =
      env *
      (0.5 * Math.sin(2 * Math.PI * 300 * t) +
        0.25 * Math.sin(2 * Math.PI * 600 * t + 0.35) +
        0.15 * Math.sin(2 * Math.PI * 900 * t + 0.9));
    out[i] = Math.round(Math.max(-0.95, Math.min(0.95, val)) * 28000);
  }
  return out;
}

function generateDegradedFloatAudioCameraFrame(
  rgbFloat: Float32Array,
  size: number,
  options: {
    readonly moduleSize: number;
    readonly quietZone: number;
    readonly rotDeg?: number;
    readonly tiltX?: number;
    readonly tiltY?: number;
    readonly gamma?: number;
    readonly blurSigma?: number;
    readonly jpegQuality?: number;
  },
): { readonly rgba: Uint8ClampedArray; readonly width: number; readonly height: number } {
  const floatB64 = Buffer.from(
    rgbFloat.buffer,
    rgbFloat.byteOffset,
    rgbFloat.byteLength,
  ).toString("base64");
  const script = `
import json, sys, base64, io
import numpy as np
import cv2
from PIL import Image

n = int(sys.argv[1])
opts = json.loads(sys.argv[2])
rgb_f = np.frombuffer(base64.b64decode(sys.argv[3]), dtype=np.float32).reshape((n, n, 3)).astype(np.float64)
rgb_u8 = np.rint(np.clip(rgb_f, 0.0, 1.0) * 255.0).astype(np.uint8)

ms = opts["moduleSize"]
qz = opts["quietZone"]
pad = np.full((n + 2 * qz, n + 2 * qz, 3), 255, dtype=np.uint8)
pad[qz:qz+n, qz:qz+n] = rgb_u8
img = np.repeat(np.repeat(pad, ms, axis=0), ms, axis=1)

h, w = img.shape[:2]
pad_x = max(70, w // 4)
pad_y = max(70, h // 4)
canvas = np.full((h + 2 * pad_y, w + 2 * pad_x, 3), 232, dtype=np.uint8)
canvas[pad_y:pad_y+h, pad_x:pad_x+w] = img
ch, cw = canvas.shape[:2]

rot = opts.get("rotDeg", 0.0)
tx = opts.get("tiltX", 0.0)
ty = opts.get("tiltY", 0.0)
if rot != 0.0 or tx != 0.0 or ty != 0.0:
    src = np.float32([
        [pad_x, pad_y],
        [pad_x + w, pad_y],
        [pad_x + w, pad_y + h],
        [pad_x, pad_y + h],
    ])
    cx, cy = cw * 0.5, ch * 0.5
    ang = np.deg2rad(rot)
    ca, sa = np.cos(ang), np.sin(ang)
    dst = []
    for x, y in src:
        dx, dy = x - cx, y - cy
        rx = dx * ca - dy * sa
        ry = dx * sa + dy * ca
        rx += tx * (dy / h) * w * 0.4
        ry += ty * (dx / w) * h * 0.4
        dst.append([cx + rx, cy + ry])
    M = cv2.getPerspectiveTransform(src, np.float32(dst))
    canvas = cv2.warpPerspective(canvas, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(232, 232, 232))

# Optical blur
sigma = opts.get("blurSigma", 0.5)
if sigma > 0:
    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=sigma, sigmaY=sigma)

f = canvas.astype(np.float64) / 255.0

# Screen gamma + 3x3 crosstalk + uneven illumination gradient
gamma = opts.get("gamma", 1.85)
f = np.power(np.clip(f, 0.0, 1.0), gamma)
crosstalk = np.array([
    [0.92, 0.06, 0.02],
    [0.04, 0.90, 0.06],
    [0.02, 0.05, 0.91],
], dtype=np.float64)
f = f @ crosstalk.T + np.array([0.02, 0.02, 0.025])
yy = np.linspace(0.0, 1.0, ch)[:, None]
xx = np.linspace(0.0, 1.0, cw)[None, :]
f *= (0.78 + 0.25 * (1.0 - 0.5 * xx - 0.3 * yy))[:, :, None]
u8 = np.rint(np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)

jq = opts.get("jpegQuality", 90)
if jq:
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="JPEG", quality=jq)
    buf.seek(0)
    u8 = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)

rgba = np.empty((ch, cw, 4), dtype=np.uint8)
rgba[:, :, :3] = u8
rgba[:, :, 3] = 255
print(json.dumps({
    "w": int(cw),
    "h": int(ch),
    "rgba_b64": base64.b64encode(rgba.tobytes()).decode("ascii"),
}))
`;
  const res = runPythonJson(script, [
    String(size),
    JSON.stringify(options),
    floatB64,
  ]) as { w: number; h: number; rgba_b64: string };
  const buf = Buffer.from(res.rgba_b64, "base64");
  return {
    rgba: new Uint8ClampedArray(buf.buffer, buf.byteOffset, buf.byteLength),
    width: res.w,
    height: res.h,
  };
}

test("Python and TypeScript produce bit-for-bit identical ADPCM payloads, masks, and float matrices", () => {
  const pcm = synthTestPcm(0.9, 8000);
  const pcmB64 = Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength).toString("base64");

  for (const profile of [AudioProfile.LONG, AudioProfile.BALANCED, AudioProfile.CLEAR]) {
    const pyRes = runPythonJson(
      `
import json, sys, base64
import numpy as np
from colorqr import encode_audio_matrix
from colorqr.audio_codec import encode_audio_payload

pcm = np.frombuffer(base64.b64decode(sys.argv[1]), dtype="<i2")
prof = sys.argv[2]
payload, sr, bits, _ = encode_audio_payload(pcm, 8000, profile=prof)
m = encode_audio_matrix(pcm, 8000, ec_level="M", profile=prof)
print(json.dumps({
  "payload_b64": base64.b64encode(payload).decode("ascii"),
  "version": m.version,
  "size": m.size,
  "masks": list(m.masks),
  "rgb_u8_b64": base64.b64encode(m.to_rgb_array().tobytes()).decode("ascii"),
}))
`,
      [pcmB64, profile],
    ) as {
      payload_b64: string;
      version: number;
      size: number;
      masks: number[];
      rgb_u8_b64: string;
    };

    const tsPayload = encodeAudioPayload(pcm, 8000, profile);
    assert.equal(Buffer.from(tsPayload.payload).toString("base64"), pyRes.payload_b64);

    const tsMat = encodeAudioMatrix(pcm, 8000, { ecLevel: ECLevel.M, profile });
    assert.equal(tsMat.version, pyRes.version);
    assert.equal(tsMat.size, pyRes.size);
    assert.deepEqual(Array.from(tsMat.masks), pyRes.masks);
    assert.ok(tsMat.rgbFloat);

    // Compare rendered RGB uint8 pixel arrays at 1x module scale
    const tsRendered = matrixToRgba(tsMat, 1, 0);
    const tsRgbOnly = new Uint8Array(tsMat.size * tsMat.size * 3);
    for (let i = 0; i < tsMat.size * tsMat.size; i++) {
      tsRgbOnly[i * 3] = tsRendered.rgba[i * 4];
      tsRgbOnly[i * 3 + 1] = tsRendered.rgba[i * 4 + 1];
      tsRgbOnly[i * 3 + 2] = tsRendered.rgba[i * 4 + 2];
    }
    assert.equal(Buffer.from(tsRgbOnly).toString("base64"), pyRes.rgb_u8_b64);
  }
});

test("Python <-> TypeScript bidirectional float audio decode roundtrip", async () => {
  const pcm = synthTestPcm(1.2, 8000);
  const tsMat = encodeAudioMatrix(pcm, 8000, {
    ecLevel: ECLevel.M,
    profile: AudioProfile.BALANCED,
  });

  // 1. TS lossless matrix decode + full vision PNG scan
  const tsDirect = decodeAudioMatrixFromFloat(tsMat.rgbFloat!, tsMat.size);
  assert.ok(tsDirect.audio);
  assert.equal(tsDirect.extension, "wav");
  assert.equal(tsDirect.text, null);
  assert.equal(tsDirect.audio.failedRsBlocks, 0);
  assert.equal(tsDirect.audio.plcFrames, 0);

  const cleanImg = matrixToRgba(tsMat, 8, 4);
  const scanRes = await scanRgbaFrame(cleanImg.rgba, cleanImg.width, cleanImg.height);
  assert.ok(scanRes && scanRes.result.audio);
  assert.deepEqual(scanRes.result.audio.pcm16, tsDirect.audio.pcm16);

  // 2. Python decodes PNG produced by TypeScript
  const cleanBytes = Buffer.from(cleanImg.rgba.buffer, cleanImg.rgba.byteOffset, cleanImg.rgba.byteLength);
  const pyDecoded = runPythonJson(
    `
import json, sys, base64
import numpy as np
from PIL import Image
from colorqr import decode_image

w, h = int(sys.argv[1]), int(sys.argv[2])
raw = sys.stdin.buffer.read()
rgba = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
img = Image.fromarray(rgba[:, :, :3], mode="RGB")
res = decode_image(img)
assert res.is_audio and res.audio is not None
print(json.dumps({
  "version": res.version,
  "sample_rate": res.audio.sample_rate,
  "bits": res.audio.bits_per_sample,
  "pcm_b64": base64.b64encode(res.audio.pcm16.astype("<i2").tobytes()).decode("ascii"),
}))
`,
    [String(cleanImg.width), String(cleanImg.height)],
    cleanBytes,
  ) as { version: number; sample_rate: number; bits: number; pcm_b64: string };

  assert.equal(pyDecoded.version, tsMat.version);
  assert.equal(pyDecoded.sample_rate, 6000);
  assert.equal(pyDecoded.bits, 3);
  assert.equal(
    pyDecoded.pcm_b64,
    Buffer.from(tsDirect.audio.pcm16.buffer, tsDirect.audio.pcm16.byteOffset, tsDirect.audio.pcm16.byteLength).toString("base64"),
  );
});

test("TypeScript PLC recovers smoothly when an RS block is corrupted", () => {
  const pcm = synthTestPcm(1.6, 8000);
  const enc = encodeAudioPayload(pcm, 8000, AudioProfile.BALANCED);
  const packed = selectAudioVersionAndPack(enc.payload, ECLevel.M);
  const spec = getAudioRSSpec(packed.version, ECLevel.M);
  assert.ok(spec.totalBlocks >= 3);

  const cw = new Uint8Array(rsEncodeAndInterleave(packed.dataCodewords, spec));
  const blk1Len = spec.g1Data;
  for (let row = 0; row < blk1Len; row++) {
    cw[row * spec.totalBlocks + 1] ^= 0x99;
  }
  const ecStart = spec.totalDataCodewords;
  for (let row = 0; row < spec.ecPerBlock; row++) {
    cw[ecStart + row * spec.totalBlocks + 1] ^= 0x66;
  }

  const rsRes = rsDeinterleaveAndDecodeTolerant(cw, spec);
  assert.equal(rsRes.failedBlocks, 1);

  const plcRes = decodeAudioPayloadWithPlc(rsRes.data, rsRes.validMask);
  assert.ok(plcRes.plcFrames > 0 && plcRes.plcFrames < plcRes.totalFrames);
  assert.equal(plcRes.sampleRate, 6000);

  const wavBytes = encodePcm16Wav(plcRes.pcm16, plcRes.sampleRate);
  assert.equal(wavBytes[0], 0x52); // 'R'
  assert.equal(wavBytes[8], 0x57); // 'W'
});

test("scanRgbaFrame detects and decodes perspective-tilted, gamma-curved, blurred Audio ColorQR", async () => {
  const pcm = synthTestPcm(1.2, 8000);
  const mat = encodeAudioMatrix(pcm, 8000, {
    ecLevel: ECLevel.M,
    profile: AudioProfile.BALANCED,
  });
  const clean = decodeAudioMatrixFromFloat(mat.rgbFloat!, mat.size);
  assert.ok(clean.audio);

  const degraded = generateDegradedFloatAudioCameraFrame(mat.rgbFloat!, mat.size, {
    moduleSize: 10,
    quietZone: 4,
    rotDeg: -6.0,
    tiltX: 0.08,
    tiltY: -0.05,
    gamma: 1.9,
    blurSigma: 0.55,
    jpegQuality: 90,
  });

  const scanRes = await scanRgbaFrame(degraded.rgba, degraded.width, degraded.height);
  assert.ok(scanRes !== null, "Expected degraded Audio ColorQR frame to decode");
  assert.ok(scanRes.result.audio !== null && scanRes.result.audio !== undefined);
  assert.equal(scanRes.result.version, mat.version);
  assert.equal(scanRes.result.audio.profile, AudioProfile.BALANCED);
  assert.equal(scanRes.result.audio.sampleRate, 6000);
  assert.equal(scanRes.result.audio.failedRsBlocks, 0);
  assert.deepEqual(scanRes.result.audio.pcm16, clean.audio.pcm16);
});
