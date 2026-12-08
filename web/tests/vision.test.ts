import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import path from "node:path";
import test from "node:test";

import { encodeMatrix, matrixToRgba } from "../src/core/codec.ts";
import { ECLevel } from "../src/core/types.ts";
import { AutoZoomController } from "../src/vision/autoZoom.ts";
import {
  type DetectionHint,
  scanRgbaFrame,
  scanRgbaFrameWithHint,
} from "../src/vision/pipeline.ts";

const repoRoot = path.resolve(import.meta.dirname, "../..");
const pyEnv = {
  ...process.env,
  PYTHONPATH: path.join(repoRoot, "src"),
};

function generateDegradedCameraFrame(
  cmy: Uint8Array,
  size: number,
  options: {
    readonly moduleSize: number;
    readonly quietZone: number;
    readonly tiltX?: number;
    readonly tiltY?: number;
    readonly rotDeg?: number;
    readonly blurSigma?: number;
    readonly jpegQuality?: number;
    readonly lightingGradient?: boolean;
    readonly printCrosstalk?: boolean;
  },
): { readonly rgba: Uint8ClampedArray; readonly width: number; readonly height: number } {
  const cmyB64 = Buffer.from(cmy).toString("base64");
  const script = `
import json, sys, base64, io
import numpy as np
import cv2
from PIL import Image

n = int(sys.argv[1])
opts = json.loads(sys.argv[2])
cmy = np.frombuffer(base64.b64decode(sys.argv[3]), dtype=np.uint8).reshape((n, n, 3))
rgb = ((1 - cmy) * 255).astype(np.uint8)

ms = opts["moduleSize"]
qz = opts["quietZone"]
pad = np.full((n + 2*qz, n + 2*qz, 3), 255, dtype=np.uint8)
pad[qz:qz+n, qz:qz+n] = rgb
img = np.repeat(np.repeat(pad, ms, axis=0), ms, axis=1)

# Place on a larger canvas simulating camera view
h, w = img.shape[:2]
pad_x = max(80, w // 3)
pad_y = max(80, h // 3)
canvas = np.full((h + 2*pad_y, w + 2*pad_x, 3), 235, dtype=np.uint8)
canvas[pad_y:pad_y+h, pad_x:pad_x+w] = img
ch, cw = canvas.shape[:2]

# Optional perspective warp + rotation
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
    for idx, (px, py) in enumerate(src):
        dx, dy = px - cx, py - cy
        rx = cx + dx * ca - dy * sa
        ry = cy + dx * sa + dy * ca
        # Perspective keystone shift
        if idx in (0, 1):
            rx += (tx * w) if idx == 0 else (-tx * w)
        if idx in (1, 2):
            ry += (ty * h) if idx == 1 else (-ty * h)
        dst.append([rx, ry])
    M = cv2.getPerspectiveTransform(src, np.float32(dst))
    canvas = cv2.warpPerspective(canvas, M, (cw, ch), borderValue=(220, 220, 215))

fimg = canvas.astype(np.float64)
if opts.get("printCrosstalk", False):
    mix = np.array([[0.82, 0.10, 0.04], [0.07, 0.80, 0.11], [0.04, 0.12, 0.74]], dtype=np.float64)
    fimg = fimg @ mix.T + np.array([15.0, 10.0, 4.0])

if opts.get("lightingGradient", False):
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, ch), np.linspace(0.0, 1.0, cw), indexing="ij")
    gain = np.stack([1.0 - 0.35*xx - 0.15*yy, 0.90 - 0.20*xx - 0.25*yy, 0.72 + 0.22*xx - 0.15*yy], axis=2)
    fimg = fimg * gain

canvas = np.clip(fimg, 0, 255).astype(np.uint8)

sigma = opts.get("blurSigma", 0.0)
if sigma > 0:
    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=sigma)

jq = opts.get("jpegQuality", 0)
if jq > 0:
    buf = io.BytesIO()
    Image.fromarray(canvas, mode="RGB").save(buf, format="JPEG", quality=jq)
    buf.seek(0)
    canvas = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)

rgba = cv2.cvtColor(canvas, cv2.COLOR_RGB2RGBA)
print(json.dumps({
  "width": cw,
  "height": ch,
  "rgba_b64": base64.b64encode(rgba.tobytes()).decode("ascii"),
}))
`;

  const raw = execFileSync("python3", ["-c", script, String(size), JSON.stringify(options), cmyB64], {
    cwd: repoRoot,
    env: pyEnv,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  const parsed = JSON.parse(raw) as { width: number; height: number; rgba_b64: string };
  return {
    rgba: new Uint8ClampedArray(Buffer.from(parsed.rgba_b64, "base64")),
    width: parsed.width,
    height: parsed.height,
  };
}

test("scanRgbaFrame decodes clean PNGs across moduleSize=1, 2, 10 and quietZone=0, 4", async () => {
  const payload = "Clean image fast-path + finder pipeline 日本語!";
  const mat = await encodeMatrix(payload, { ecLevel: ECLevel.M, compress: "off" });

  for (const [ms, qz] of [
    [1, 4],
    [2, 0],
    [10, 4],
    [10, 0],
  ] as const) {
    const rendered = matrixToRgba(mat, ms, qz);
    const out = await scanRgbaFrame(rendered.rgba, rendered.width, rendered.height);
    assert.ok(out !== null, `Failed for moduleSize=${ms}, quietZone=${qz}`);
    assert.equal(out.result.text, payload);
  }
});

test("scanRgbaFrame decodes rotated & perspective-tilted V1 and V4 frames", async () => {
  for (const [version, text, rotDeg, tiltX, tiltY] of [
    [1, "V1 Tilt 123", 18, 0.08, 0.06],
    [4, "Perspective + Rotation V4 ColorQR 日本語テスト 2026!", -24, 0.10, 0.08],
  ] as const) {
    const mat = await encodeMatrix(text, { ecLevel: ECLevel.Q, version, compress: "off" });
    const frame = generateDegradedCameraFrame(mat.cmy, mat.size, {
      moduleSize: 10,
      quietZone: 4,
      rotDeg,
      tiltX,
      tiltY,
    });
    const out = await scanRgbaFrame(frame.rgba, frame.width, frame.height);
    assert.ok(out !== null, `Failed perspective decode for V${version}`);
    assert.equal(out.result.text, text);
    assert.ok(out.quad !== null);
  }
});

test("scanRgbaFrame handles print crosstalk, uneven lighting gradient, blur, and JPEG compression", async () => {
  const payload = "Printed paper simulation: lighting gradient + crosstalk + blur + JPEG!";
  const mat = await encodeMatrix(payload, { ecLevel: ECLevel.M, version: 6, compress: "off" });
  const frame = generateDegradedCameraFrame(mat.cmy, mat.size, {
    moduleSize: 8,
    quietZone: 4,
    rotDeg: 11,
    tiltX: 0.06,
    tiltY: 0.05,
    printCrosstalk: true,
    lightingGradient: true,
    blurSigma: 1.0,
    jpegQuality: 70,
  });

  const out = await scanRgbaFrame(frame.rgba, frame.width, frame.height);
  assert.ok(out !== null, "Failed printed-paper degraded frame decode");
  assert.equal(out.result.text, payload);
});

test("scanRgbaFrame decodes dense V27 camera-simulated frame", async () => {
  const payload = "Dense V27 ColorQR camera stress test 日本語文字列 0123456789 ".repeat(25);
  const mat = await encodeMatrix(payload, { ecLevel: ECLevel.M, version: 27, compress: "off" });
  const frame = generateDegradedCameraFrame(mat.cmy, mat.size, {
    moduleSize: 5,
    quietZone: 4,
    rotDeg: -7,
    tiltX: 0.04,
    tiltY: 0.04,
    lightingGradient: true,
    blurSigma: 0.8,
    jpegQuality: 75,
  });

  const out = await scanRgbaFrame(frame.rgba, frame.width, frame.height);
  assert.ok(out !== null, "Failed dense V27 camera frame decode");
  assert.equal(out.result.text, payload);
});

function generatePhoneCameraFrame(
  cmy: Uint8Array,
  size: number,
  options: {
    readonly width: number;
    readonly height: number;
    readonly fill: number;
    readonly rotDeg: number;
    readonly tiltX: number;
    readonly tiltY: number;
    readonly blurSigma: number;
    readonly barrelK1?: number;
    readonly bg?: number;
    readonly clutterStripes?: boolean;
    readonly jpegQuality?: number;
  },
): { readonly rgba: Uint8ClampedArray; readonly width: number; readonly height: number } {
  const cmyB64 = Buffer.from(cmy).toString("base64");
  const script = `
import json, sys, base64, io, numpy as np, cv2
from PIL import Image
n = int(sys.argv[1]); opts = json.loads(sys.argv[2])
cmy = np.frombuffer(base64.b64decode(sys.argv[3]), dtype=np.uint8).reshape((n, n, 3))
rgb = ((1 - cmy) * 255).astype(np.uint8)
qz = 4
pad = np.full((n + 2*qz, n + 2*qz, 3), 255, dtype=np.uint8)
pad[qz:qz+n, qz:qz+n] = rgb
W, H = opts["width"], opts["height"]
code_px = int(W * opts["fill"])
src_hi = cv2.resize(pad, (code_px, code_px), interpolation=cv2.INTER_NEAREST)
bg = opts.get("bg", 30)
canvas = np.full((H, W, 3), bg, dtype=np.uint8)
if opts.get("clutterStripes", False):
    for row in range(0, H, 8):
        if (row // 8) % 2 == 0:
            canvas[row:row+3, :] = (50, 50, 50)
    for col in range(0, W, 14):
        if (col // 14) % 2 == 0:
            canvas[:, col:col+4] = np.minimum(canvas[:, col:col+4], 85)
ox = (W - code_px) // 2
oy = (H - code_px) // 2
canvas[oy:oy+code_px, ox:ox+code_px] = src_hi

src = np.float32([[ox, oy], [ox+code_px, oy], [ox+code_px, oy+code_px], [ox, oy+code_px]])
cx, cy = W * 0.5, H * 0.5
ang = np.deg2rad(opts["rotDeg"])
ca, sa = np.cos(ang), np.sin(ang)
tx, ty = opts["tiltX"], opts["tiltY"]
dst = []
for idx, (px, py) in enumerate(src):
    dx, dy = px - cx, py - cy
    rx = cx + dx * ca - dy * sa
    ry = cy + dx * sa + dy * ca
    if idx in (0, 1):
        rx += (tx * code_px) if idx == 0 else (-tx * code_px)
    if idx in (1, 2):
        ry += (ty * code_px) if idx == 1 else (-ty * code_px)
    dst.append([rx, ry])
canvas = cv2.warpPerspective(canvas, cv2.getPerspectiveTransform(src, np.float32(dst)), (W, H), borderValue=(bg, bg, bg))

k1 = opts.get("barrelK1", 0.0)
if k1 != 0.0:
    yy, xx = np.indices((H, W), dtype=np.float32)
    xn = (xx - W * 0.5) / (W * 0.5)
    yn = (yy - H * 0.5) / (H * 0.5)
    r2 = xn * xn + yn * yn
    sc = 1.0 + k1 * r2
    map_x = (xn * sc * (W * 0.5) + W * 0.5).astype(np.float32)
    map_y = (yn * sc * (H * 0.5) + H * 0.5).astype(np.float32)
    canvas = cv2.remap(canvas, map_x, map_y, cv2.INTER_LINEAR, borderValue=(bg, bg, bg))

if opts["blurSigma"] > 0:
    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=opts["blurSigma"])
jq = opts.get("jpegQuality")
if jq is not None:
    buf = io.BytesIO()
    Image.fromarray(canvas).save(buf, format="JPEG", quality=int(jq))
    buf.seek(0)
    canvas = np.array(Image.open(buf).convert("RGB"))
rgba = cv2.cvtColor(canvas, cv2.COLOR_RGB2RGBA)
print(json.dumps({
  "width": W,
  "height": H,
  "rgba_b64": base64.b64encode(rgba.tobytes()).decode("ascii"),
}))
`;
  const raw = execFileSync("python3", ["-c", script, String(size), JSON.stringify(options), cmyB64], {
    cwd: repoRoot,
    env: pyEnv,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  const parsed = JSON.parse(raw) as { width: number; height: number; rgba_b64: string };
  return {
    rgba: new Uint8ClampedArray(Buffer.from(parsed.rgba_b64, "base64")),
    width: parsed.width,
    height: parsed.height,
  };
}

test("scanRgbaFrame decodes realistic portrait phone frames for V10, V20, and V27 with dark bezel and barrel distortion", async () => {
  const payload = "ColorQR large code phone scan test 日本語 0123456789 ".repeat(10);
  const cases = [
    {
      label: "V10 720p dark-bg",
      version: 10,
      opts: { width: 720, height: 1280, fill: 0.72, rotDeg: 5, tiltX: 0.04, tiltY: 0.04, blurSigma: 0.6, bg: 30 },
    },
    {
      label: "V20 720p dark-bg",
      version: 20,
      opts: { width: 720, height: 1280, fill: 0.72, rotDeg: 5, tiltX: 0.04, tiltY: 0.04, blurSigma: 0.6, bg: 30 },
    },
    {
      label: "V20 720p barrel",
      version: 20,
      opts: { width: 720, height: 1280, fill: 0.75, rotDeg: 4, tiltX: 0.03, tiltY: 0.03, blurSigma: 0.5, barrelK1: -0.06, bg: 30 },
    },
    {
      label: "V27 1080p dark-bg",
      version: 27,
      opts: { width: 1080, height: 1920, fill: 0.75, rotDeg: 4, tiltX: 0.04, tiltY: 0.04, blurSigma: 0.7, bg: 30 },
    },
    {
      label: "V27 1080p barrel",
      version: 27,
      opts: { width: 1080, height: 1920, fill: 0.75, rotDeg: 4, tiltX: 0.03, tiltY: 0.03, blurSigma: 0.6, barrelK1: -0.05, bg: 30 },
    },
  ] as const;

  for (const tc of cases) {
    const mat = await encodeMatrix(payload, {
      ecLevel: ECLevel.M,
      version: tc.version,
      compress: "off",
    });
    const frame = generatePhoneCameraFrame(mat.cmy, mat.size, tc.opts);
    const out = await scanRgbaFrame(frame.rgba, frame.width, frame.height);
    assert.ok(out !== null, `Failed phone scan for ${tc.label}`);
    assert.equal(out.result.text, payload);
  }
});

test("scanRgbaFrame decodes distant small codes and cluttered backgrounds", async () => {
  const shortPayload = "https://colorqr.example.com/far-small-test/日本語12345";
  const medPayload = "ColorQR distant V10 & V20 recognition test 日本語 0123456789 ".repeat(4);

  const cases = [
    {
      label: "V4 far 1080p fill=0.12",
      payload: shortPayload,
      version: 4,
      opts: { width: 1080, height: 1920, fill: 0.12, rotDeg: 6, tiltX: 0.04, tiltY: 0.03, blurSigma: 0.45, bg: 40 },
    },
    {
      label: "V10 far 1080p fill=0.18",
      payload: medPayload,
      version: 10,
      opts: { width: 1080, height: 1920, fill: 0.18, rotDeg: -5, tiltX: 0.03, tiltY: 0.03, blurSigma: 0.45, bg: 40 },
    },
    {
      label: "V4 tiny 720p cluttered bg fill=0.16",
      payload: shortPayload,
      version: 4,
      opts: { width: 720, height: 1280, fill: 0.16, rotDeg: 4, tiltX: 0.02, tiltY: 0.02, blurSigma: 0.4, bg: 220, clutterStripes: true },
    },
    {
      label: "V20 far 1080p fill=0.34",
      payload: medPayload,
      version: 20,
      opts: { width: 1080, height: 1920, fill: 0.34, rotDeg: 4, tiltX: 0.03, tiltY: 0.03, blurSigma: 0.5, bg: 35 },
    },
    {
      label: "V4 very tiny 1080p fill=0.085 (2x upscaled ROI)",
      payload: shortPayload,
      version: 4,
      opts: { width: 1080, height: 1920, fill: 0.085, rotDeg: 3, tiltX: 0.02, tiltY: 0.02, blurSigma: 0.3, bg: 40 },
    },
  ] as const;

  for (const tc of cases) {
    const mat = await encodeMatrix(tc.payload, {
      ecLevel: ECLevel.M,
      version: tc.version,
      compress: "off",
    });
    const frame = generatePhoneCameraFrame(mat.cmy, mat.size, tc.opts);
    const out = await scanRgbaFrame(frame.rgba, frame.width, frame.height);
    assert.ok(out !== null, `Failed distant scan for ${tc.label}`);
    assert.equal(out.result.text, tc.payload);
  }
});

test("AutoZoomController confirms consecutive hints, respects edge/cooldown/cap, and auto-resets", () => {
  const ctrl = new AutoZoomController({
    minZoom: 1.0,
    maxZoom: 4.0,
    cooldownMs: 1000,
    resetAfterMs: 2800,
  });

  const makeHint = (cx: number, cy: number, span: number): DetectionHint => ({
    centerX: cx,
    centerY: cy,
    codeSpanPx: span,
    moduleSize: 2.0,
    quad: [
      { x: cx - span * 0.5, y: cy - span * 0.5 },
      { x: cx + span * 0.5, y: cy - span * 0.5 },
      { x: cx + span * 0.5, y: cy + span * 0.5 },
      { x: cx - span * 0.5, y: cy + span * 0.5 },
    ],
  });

  // 1st centered distant hint alone does not zoom
  assert.equal(ctrl.onFrame(makeHint(540, 960, 140), 1080, 1920, 1000), null);
  // 2nd consistent centered hint triggers zoom <= 1.8x
  const z1 = ctrl.onFrame(makeHint(544, 958, 142), 1080, 1920, 1100);
  assert.ok(z1 !== null && z1 > 1.0 && z1 <= 1.81);

  // Cooldown suppresses immediate subsequent triggers
  assert.equal(ctrl.onFrame(makeHint(540, 960, 220), 1080, 1920, 1500), null);
  assert.equal(ctrl.onFrame(makeHint(540, 960, 220), 1080, 1920, 1600), null);

  // Off-center edge hint must be ignored
  assert.equal(ctrl.onFrame(makeHint(950, 960, 140), 1080, 1920, 2500), null);
  assert.equal(ctrl.onFrame(makeHint(950, 960, 140), 1080, 1920, 2600), null);

  // Multiple centered steps saturate cleanly at maxZoom = 4.0
  let cur = z1;
  let t = 3000;
  for (let step = 0; step < 5; step++) {
    ctrl.onFrame(makeHint(540, 960, 120), 1080, 1920, t);
    const next = ctrl.onFrame(makeHint(540, 960, 120), 1080, 1920, t + 100);
    if (next !== null) cur = next;
    t += 1200;
  }
  assert.equal(cur, 4.0);
  assert.equal(ctrl.getZoom(), 4.0);

  // Disabled state never returns zoom changes
  ctrl.setEnabled(false, 4.0, t);
  assert.equal(ctrl.onFrame(makeHint(540, 960, 120), 1080, 1920, t + 1500), null);
  assert.equal(ctrl.onFrame(makeHint(540, 960, 120), 1080, 1920, t + 1600), null);
  ctrl.setEnabled(true, 4.0, t + 2000);

  // Missing target for >= resetAfterMs resets zoom cleanly back to 1.0
  assert.equal(ctrl.onFrame(null, 1080, 1920, t + 3000), null);
  assert.equal(ctrl.onFrame(null, 1080, 1920, t + 5000), 1.0);
  assert.equal(ctrl.getZoom(), 1.0);
});

test("scanRgbaFrameWithHint returns accurate zoom hint for overly blurred distant code", async () => {
  const payload = "ColorQR distant blur hint test 日本語 0123456789 ".repeat(4);
  const mat = await encodeMatrix(payload, {
    ecLevel: ECLevel.M,
    version: 10,
    compress: "off",
  });
  const frame = generatePhoneCameraFrame(mat.cmy, mat.size, {
    width: 1080,
    height: 1920,
    fill: 0.14,
    rotDeg: 4,
    tiltX: 0.02,
    tiltY: 0.02,
    blurSigma: 0.95,
    jpegQuality: 55,
    bg: 40,
  });

  const detail = await scanRgbaFrameWithHint(frame.rgba, frame.width, frame.height);
  assert.equal(detail.output, null);
  assert.ok(detail.hint !== null, "Expected DetectionHint even when blur blocks decode");
  assert.ok(Math.abs(detail.hint.centerX - 540) < 40);
  assert.ok(Math.abs(detail.hint.centerY - 960) < 40);
  assert.ok(detail.hint.codeSpanPx > 95 && detail.hint.codeSpanPx < 190);

  const blank = new Uint8ClampedArray(160 * 160 * 4).fill(128);
  const blankDetail = await scanRgbaFrameWithHint(blank, 160, 160);
  assert.equal(blankDetail.output, null);
  assert.equal(blankDetail.hint, null);
});
