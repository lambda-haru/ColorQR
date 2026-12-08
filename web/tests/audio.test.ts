import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import path from "node:path";
import test from "node:test";

import {
  encodePcm16Wav,
  lowpassZeroPhase,
  packAudioHeaderRs,
  reconstructPcm16FromCalibratedStrips,
  resamplePcm16,
} from "../src/core/audioCodec.ts";
import { decodeAudioFromMatrix, encodeAudioMatrix, matrixToRgba } from "../src/core/codec.ts";
import { audioSerpentineCoords } from "../src/core/layout.ts";
import { AudioProfile, ECLevel } from "../src/core/types.ts";
import { AudioFocusStabilizer } from "../src/vision/focusStabilizer.ts";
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

test("lowpassZeroPhase and liveCamera scan suppress high-frequency noise on Continuous Audio", async () => {
  // 1. Direct filter check: 450 Hz signal + 2450 Hz hiss @ 6000 Hz
  const sr = 6000;
  const sigLow = new Float64Array(sr);
  const combined = new Float64Array(sr);
  for (let i = 0; i < sr; i++) {
    const t = i / sr;
    const s = 0.6 * Math.sin(2 * Math.PI * 450 * t);
    const hi = 0.5 * Math.sin(2 * Math.PI * 2450 * t);
    sigLow[i] = s;
    combined[i] = s + hi;
  }
  const cut = lowpassZeroPhase(combined, sr, 0.31 * sr);
  let errSq = 0;
  for (let i = 0; i < sr; i++) {
    const d = cut[i] - sigLow[i];
    errSq += d * d;
  }
  const rmsErr = Math.sqrt(errSq / sr);
  assert.ok(rmsErr < 0.03, `Expected HF hiss attenuation, got rmsErr=${rmsErr}`);

  // 2. Live camera mode forces low-pass noise cutoff even on crisp low-gamma capture with pixel noise
  const pcm = synthTestPcm(2.8, 8000);
  const mat = encodeAudioMatrix(pcm, 8000, {
    ecLevel: ECLevel.M,
    profile: AudioProfile.BALANCED,
    subPx: 10,
  });
  const ref = resamplePcm16(pcm, 8000, 6000);
  const clean = matrixToRgba(mat, 10, 4);

  // Inject zero-mean sensor HF noise (deterministic pseudo-random)
  const noisyRgba = new Uint8ClampedArray(clean.rgba);
  let seed = 1337;
  const rand = (): number => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296 - 0.5;
  };
  for (let i = 0; i < noisyRgba.length; i += 4) {
    const n1 = rand() + rand(); // triangular [-1, 1], sigma ~ 0.41
    const d = Math.round(n1 * 12);
    noisyRgba[i] = Math.max(0, Math.min(255, noisyRgba[i] + d));
    noisyRgba[i + 1] = Math.max(0, Math.min(255, noisyRgba[i + 1] + d));
    noisyRgba[i + 2] = Math.max(0, Math.min(255, noisyRgba[i + 2] + d));
  }

  const resClean = await scanRgbaFrame(clean.rgba, clean.width, clean.height);
  assert.ok(resClean?.result.audio);
  assert.equal(resClean.result.audio.noiseFiltered, false);

  const resAuto = await scanRgbaFrame(noisyRgba, clean.width, clean.height, { liveCamera: false });
  const resCam = await scanRgbaFrame(noisyRgba, clean.width, clean.height, { liveCamera: true });
  assert.ok(resAuto?.result.audio && resCam?.result.audio);
  assert.equal(resAuto.result.audio.noiseFiltered, true);
  assert.equal(resCam.result.audio.noiseFiltered, true);

  // Measure residual HF noise error (filtered - clean vs unfiltered - clean)
  const hfNoiseEnergy = (est: Int16Array, cleanRef: Int16Array): number => {
    let s = 0;
    const len = Math.min(est.length, cleanRef.length);
    for (let i = 1; i < len - 1; i++) {
      const e0 = est[i - 1] - cleanRef[i - 1];
      const e1 = est[i] - cleanRef[i];
      const e2 = est[i + 1] - cleanRef[i + 1];
      const d2 = e2 - 2 * e1 + e0;
      s += d2 * d2;
    }
    return s / Math.max(1, len - 2);
  };
  const layout = audioSerpentineCoords(mat.version);
  const subPx = 10;
  const nMods = layout.stripRows.length;
  const cleanCal = new Float64Array(nMods * subPx * 3);
  const noisyCal = new Float64Array(nMods * subPx * 3);
  const audioPx = mat.audioPixels!;
  for (let i = 0; i < nMods; i++) {
    const r = layout.stripRows[i];
    const c = layout.stripCols[i];
    const down = layout.isDown[i] !== 0;
    for (let step = 0; step < subPx; step++) {
      const targetRow = down ? r * subPx + step : (r + 1) * subPx - 1 - step;
      const src = (targetRow * mat.size + c) * 3;
      const dst = (i * subPx + step) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const v = audioPx[src + ch];
        cleanCal[dst + ch] = v;
        noisyCal[dst + ch] = Math.max(0, Math.min(1, v + rand() * 0.04));
      }
    }
  }
  const peak16 = resClean.result.audio.peakPcm16;
  const pcmUnfiltered = reconstructPcm16FromCalibratedStrips(
    noisyCal,
    layout.touchesEnter,
    layout.touchesExit,
    10,
    6000,
    ref.length,
    peak16,
    0.0,
    false,
    false,
  );
  const pcmFiltered = reconstructPcm16FromCalibratedStrips(
    noisyCal,
    layout.touchesEnter,
    layout.touchesExit,
    10,
    6000,
    ref.length,
    peak16,
    0.0,
    false,
    true,
  );
  const cleanFiltered = reconstructPcm16FromCalibratedStrips(
    cleanCal,
    layout.touchesEnter,
    layout.touchesExit,
    10,
    6000,
    ref.length,
    peak16,
    0.0,
    false,
    true,
  );
  const rawHfErr = hfNoiseEnergy(pcmUnfiltered, resClean.result.audio.pcm16);
  const cutHfErr = hfNoiseEnergy(pcmFiltered, cleanFiltered);
  assert.ok(
    cutHfErr < rawHfErr * 0.2,
    `Expected >80% HF noise energy reduction, raw=${rawHfErr} cut=${cutHfErr}`,
  );
  const tonePower = (arr: Int16Array, hz: number): number => {
    const w = (2 * Math.PI * hz) / 6000;
    let cr = 0;
    let ci = 0;
    for (let i = 0; i < arr.length; i++) {
      cr += arr[i] * Math.cos(w * i);
      ci += arr[i] * Math.sin(w * i);
    }
    return (cr * cr + ci * ci) / arr.length;
  };
  assert.ok(tonePower(pcmFiltered, 2400) < tonePower(pcmUnfiltered, 2400) * 0.05);
  const corrCam = pearsonCorr(ref, resCam.result.audio.pcm16);
  assert.ok(corrCam > 0.90, `Expected high live-camera audio correlation, got ${corrCam}`);
});

test("vertical edge focusScore distinguishes blurry vs focused frames and AudioFocusStabilizer waits for crisp lock", async () => {
  const pcm = synthTestPcm(2.8, 8000);
  const mat = encodeAudioMatrix(pcm, 8000, {
    ecLevel: ECLevel.M,
    profile: AudioProfile.BALANCED,
    subPx: 10,
  });
  const rendered = matrixToRgba(mat, 10, 4);

  const blurry = generateDegradedCameraFromRgba(
    rendered.rgba,
    rendered.width,
    rendered.height,
    {
      rotDeg: 2.0,
      tiltX: 0.02,
      tiltY: -0.02,
      gamma: 1.4,
      blurSigma: 2.35,
      jpegQuality: 92,
    },
  );
  const crisp = generateDegradedCameraFromRgba(
    rendered.rgba,
    rendered.width,
    rendered.height,
    {
      rotDeg: 2.0,
      tiltX: 0.02,
      tiltY: -0.02,
      gamma: 1.4,
      blurSigma: 0.45,
      jpegQuality: 92,
    },
  );

  const outBlurry = await scanRgbaFrame(blurry.rgba, blurry.width, blurry.height, {
    liveCamera: true,
  });
  const outCrisp = await scanRgbaFrame(crisp.rgba, crisp.width, crisp.height, {
    liveCamera: true,
  });
  assert.ok(outBlurry?.result.audio && outCrisp?.result.audio);
  const scoreBlur = outBlurry.result.audio.focusScore ?? 0;
  const scoreCrisp = outCrisp.result.audio.focusScore ?? 0;
  assert.ok(scoreCrisp > 0.82, `Expected crisp focusScore > 0.82, got ${scoreCrisp}`);
  assert.ok(scoreBlur < 0.65, `Expected blurry focusScore < 0.65, got ${scoreBlur}`);

  // Verify AudioFocusStabilizer holds during out-of-focus sweep and commits the crisp frame
  const stabilizer = new AudioFocusStabilizer();
  const d1 = stabilizer.update(outBlurry, false, 0);
  assert.equal(d1.action, "wait");
  const dMiss = stabilizer.update(null, true, 120);
  assert.equal(dMiss.action, "wait");
  const d2 = stabilizer.update(outCrisp, false, 240);
  if (d2.action === "wait") {
    const d3 = stabilizer.update(outCrisp, false, 460);
    assert.equal(d3.action, "commit");
    assert.equal(d3.output, outCrisp);
  } else {
    assert.equal(d2.action, "commit");
    assert.equal(d2.output, outCrisp);
  }

  // Verify reset on target disappearance without stale commit
  const sLost = new AudioFocusStabilizer({ lostResetMs: 500 });
  assert.equal(sLost.update(outBlurry, false, 0).action, "wait");
  assert.equal(sLost.update(null, false, 600).action, "reset");

  // Verify plateau fallback commits best captured frame on fixed-focus webcams
  const sPlateau = new AudioFocusStabilizer({
    acceptableThreshold: 0.25,
    steadyPlateauMs: 400,
    maxWaitMs: 5000,
    crispThreshold: 0.98,
    instantCommitThreshold: 0.99,
  });
  assert.equal(sPlateau.update(outBlurry, false, 0).action, "wait");
  const dPlat = sPlateau.update(outBlurry, false, 450);
  assert.equal(dPlat.action, "commit");
  assert.equal(dPlat.output, outBlurry);

  // Verify maxWaitMs fallback commits after hard wait cap even if below acceptableThreshold
  const sMaxWait = new AudioFocusStabilizer({
    acceptableThreshold: 0.9,
    crispThreshold: 0.98,
    instantCommitThreshold: 0.99,
    maxWaitMs: 600,
  });
  assert.equal(sMaxWait.update(outBlurry, false, 0).action, "wait");
  assert.equal(sMaxWait.update(outBlurry, false, 300).action, "wait");
  const dMax = sMaxWait.update(outBlurry, false, 650);
  assert.equal(dMax.action, "commit");
  assert.equal(dMax.output, outBlurry);
});
