import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import path from "node:path";
import test from "node:test";

import { encodePcm16Wav, packAudioHeaderRs, resamplePcm16 } from "../src/core/audioCodec.ts";
import { decodeAudioFromMatrix, encodeAudioMatrix, matrixToRgba } from "../src/core/codec.ts";
import { audioSerpentineCoords } from "../src/core/layout.ts";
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
    const env = 0.65 + 0.35 * Math.sin(2 * Math.PI * 2.2 * t);
    const val =
      env *
      (0.5 * Math.sin(2 * Math.PI * 300 * t) +
        0.25 * Math.sin(2 * Math.PI * 600 * t + 0.35) +
        0.15 * Math.sin(2 * Math.PI * 900 * t + 0.9));
    out[i] = Math.round(Math.max(-0.95, Math.min(0.95, val)) * 28000);
  }
  return out;
}

function pearsonCorr(a: Int16Array, b: Int16Array): number {
  const n = Math.min(a.length, b.length);
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i++) {
    meanA += a[i];
    meanB += b[i];
  }
  meanA /= n;
  meanB /= n;
  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  return num / Math.sqrt(denA * denB + 1e-9);
}

function generateDegradedCameraFromRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  options: {
    readonly rotDeg?: number;
    readonly tiltX?: number;
    readonly tiltY?: number;
    readonly gamma?: number;
    readonly blurSigma?: number;
    readonly jpegQuality?: number;
  },
): { readonly rgba: Uint8ClampedArray; readonly width: number; readonly height: number } {
  const rgbaBuf = Buffer.from(rgba.buffer, rgba.byteOffset, rgba.byteLength);
  const script = `
import json, sys, base64, io
import numpy as np
import cv2
from PIL import Image

w, h = int(sys.argv[1]), int(sys.argv[2])
opts = json.loads(sys.argv[3])
raw = sys.stdin.buffer.read()
img_u8 = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]

pad_x = max(70, w // 4)
pad_y = max(70, h // 4)
canvas = np.full((h + 2 * pad_y, w + 2 * pad_x, 3), 232, dtype=np.uint8)
canvas[pad_y:pad_y+h, pad_x:pad_x+w] = img_u8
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

sigma = opts.get("blurSigma", 0.45)
if sigma > 0:
    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=sigma, sigmaY=sigma)

f = canvas.astype(np.float64) / 255.0
gamma = opts.get("gamma", 1.9)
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

out_rgba = np.empty((ch, cw, 4), dtype=np.uint8)
out_rgba[:, :, :3] = u8
out_rgba[:, :, 3] = 255
print(json.dumps({
    "w": int(cw),
    "h": int(ch),
    "rgba_b64": base64.b64encode(out_rgba.tobytes()).decode("ascii"),
}))
`;
  const res = runPythonJson(
    script,
    [String(width), String(height), JSON.stringify(options)],
    rgbaBuf,
  ) as { w: number; h: number; rgba_b64: string };
  const buf = Buffer.from(res.rgba_b64, "base64");
  return {
    rgba: new Uint8ClampedArray(buf.buffer, buf.byteOffset, buf.byteLength),
    width: res.w,
    height: res.h,
  };
}

test("Python and TypeScript produce bit-for-bit identical headers, serpentine coords, and 1px audioPixels", () => {
  const pcm = synthTestPcm(2.4, 8000);
  const pcmB64 = Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength).toString("base64");

  for (const profile of [AudioProfile.LONG, AudioProfile.BALANCED, AudioProfile.CLEAR]) {
    const pyRes = runPythonJson(
      `
import json, sys, base64
import numpy as np
from colorqr import encode_audio_matrix
from colorqr.audio_codec import pack_audio_header_rs

pcm = np.frombuffer(base64.b64decode(sys.argv[1]), dtype="<i2")
prof = sys.argv[2]
m = encode_audio_matrix(pcm, 8000, ec_level="M", profile=prof, sub_px=10)
px_u8 = np.rint(np.clip(m.audio_pixels, 0.0, 1.0) * 255.0).astype(np.uint8)
print(json.dumps({
  "version": m.version,
  "size": m.size,
  "mask_id": m.mask_id,
  "px_b64": base64.b64encode(px_u8.tobytes()).decode("ascii"),
}))
`,
      [pcmB64, profile],
    ) as { version: number; size: number; mask_id: number; px_b64: string };

    const tsMat = encodeAudioMatrix(pcm, 8000, { ecLevel: ECLevel.M, profile, subPx: 10 });
    assert.equal(tsMat.version, pyRes.version);
    assert.equal(tsMat.size, pyRes.size);
    assert.equal(tsMat.maskId, 0);
    assert.equal(pyRes.mask_id, 0);
    assert.ok(tsMat.audioPixels);

    // Also test RS header bit-exactness directly
    const tsHdr = packAudioHeaderRs(profile, 10, 6000, 14400, 27000);
    const pyHdr = runPythonJson(
      `
import json, sys, base64
from colorqr.audio_codec import pack_audio_header_rs
from colorqr.types import AudioProfile
cw = pack_audio_header_rs(AudioProfile(sys.argv[1]), 10, 6000, 14400, 27000)
print(json.dumps(base64.b64encode(cw).decode("ascii")))
`,
      [profile],
    ) as string;
    assert.equal(Buffer.from(tsHdr).toString("base64"), pyHdr);

    const tsU8 = new Uint8Array(tsMat.audioPixels.length);
    for (let i = 0; i < tsMat.audioPixels.length; i++) {
      tsU8[i] = Math.round(Math.max(0, Math.min(1, tsMat.audioPixels[i])) * 255);
    }
    assert.equal(Buffer.from(tsU8).toString("base64"), pyRes.px_b64);

    // Verify rendered PNG actually contains continuous 1px vertical changes within one QR module row
    const layout = audioSerpentineCoords(tsMat.version);
    const rendered = matrixToRgba(tsMat, 10, 4);
    const qzPx = 40;
    const modR = layout.stripRows[0];
    const modC = layout.stripCols[0];
    const xSample = qzPx + modC * 10 + 5;
    let distinctRows = 0;
    const firstP = ((qzPx + modR * 10) * rendered.width + xSample) * 4;
    for (let dy = 1; dy < 10; dy++) {
      const p = ((qzPx + modR * 10 + dy) * rendered.width + xSample) * 4;
      if (
        rendered.rgba[p] !== rendered.rgba[firstP] ||
        rendered.rgba[p + 1] !== rendered.rgba[firstP + 1] ||
        rendered.rgba[p + 2] !== rendered.rgba[firstP + 2]
      ) {
        distinctRows++;
      }
    }
    assert.ok(distinctRows >= 5, `Expected smooth 1px vertical gradient inside module, got ${distinctRows}`);
  }
});

test("Python <-> TypeScript bidirectional 1px continuous strip audio decode", async () => {
  const pcm = synthTestPcm(2.8, 8000);
  const tsMat = encodeAudioMatrix(pcm, 8000, {
    ecLevel: ECLevel.M,
    profile: AudioProfile.BALANCED,
    subPx: 10,
  });

  // 1. Direct lossless matrix decode + full vision PNG scan
  const tsDirect = decodeAudioFromMatrix(tsMat);
  assert.ok(tsDirect.audio);
  assert.equal(tsDirect.extension, "wav");
  assert.equal(tsDirect.text, null);
  assert.equal(tsDirect.audio.sampleRate, 6000);
  assert.equal(tsDirect.audio.subPx, 10);

  const cleanImg = matrixToRgba(tsMat, 10, 4);
  const scanRes = await scanRgbaFrame(cleanImg.rgba, cleanImg.width, cleanImg.height);
  assert.ok(scanRes && scanRes.result.audio);
  const corrTs = pearsonCorr(tsDirect.audio.pcm16, scanRes.result.audio.pcm16);
  assert.ok(corrTs > 0.9999, `Clean PNG scan correlation ${corrTs}`);

  // 2. Python decodes PNG produced by TypeScript
  const cleanBytes = Buffer.from(
    cleanImg.rgba.buffer,
    cleanImg.rgba.byteOffset,
    cleanImg.rgba.byteLength,
  );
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
  "sub_px": res.audio.sub_px,
  "pcm_b64": base64.b64encode(res.audio.pcm16.astype("<i2").tobytes()).decode("ascii"),
}))
`,
    [String(cleanImg.width), String(cleanImg.height)],
    cleanBytes,
  ) as { version: number; sample_rate: number; sub_px: number; pcm_b64: string };

  assert.equal(pyDecoded.version, tsMat.version);
  assert.equal(pyDecoded.sample_rate, 6000);
  assert.equal(pyDecoded.sub_px, 10);
  const pyBuf = Buffer.from(pyDecoded.pcm_b64, "base64");
  const pyPcm = new Int16Array(pyBuf.buffer, pyBuf.byteOffset, pyBuf.byteLength / 2);
  const corrPy = pearsonCorr(tsDirect.audio.pcm16, pyPcm);
  assert.ok(corrPy > 0.9999, `Python cross-decode correlation ${corrPy}`);

  const wavBytes = encodePcm16Wav(tsDirect.audio.pcm16, tsDirect.audio.sampleRate);
  assert.equal(wavBytes[0], 0x52);
});

test("scanRgbaFrame detects and decodes perspective-tilted, gamma-curved, blurred 1px Continuous Audio ColorQR", async () => {
  const pcm = synthTestPcm(2.8, 8000);
  const mat = encodeAudioMatrix(pcm, 8000, {
    ecLevel: ECLevel.M,
    profile: AudioProfile.BALANCED,
    subPx: 10,
  });
  const ref = resamplePcm16(pcm, 8000, 6000);
  const rendered = matrixToRgba(mat, 10, 4);

  const degraded = generateDegradedCameraFromRgba(
    rendered.rgba,
    rendered.width,
    rendered.height,
    {
      rotDeg: -4.5,
      tiltX: 0.06,
      tiltY: -0.04,
      gamma: 1.9,
      blurSigma: 0.45,
      jpegQuality: 90,
    },
  );

  const scanRes = await scanRgbaFrame(degraded.rgba, degraded.width, degraded.height);
  assert.ok(scanRes !== null && scanRes.result.audio, "Expected camera-degraded 1px audio symbol to decode");
  assert.equal(scanRes.result.version, mat.version);
  assert.equal(scanRes.result.extension, "wav");
  assert.equal(scanRes.result.audio.sampleRate, 6000);
  assert.equal(scanRes.result.audio.subPx, 10);
  assert.equal(scanRes.result.audio.totalSamples, ref.length);

  const corr = pearsonCorr(ref, scanRes.result.audio.pcm16);
  assert.ok(corr > 0.85, `Expected high waveform correlation after camera degradation, got ${corr}`);
});
