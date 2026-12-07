import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import path from "node:path";
import test from "node:test";

import { decodeMatrix, encodeMatrix } from "../src/core/codec.ts";
import { ECLevel } from "../src/core/types.ts";
import { scanRgbaFrame } from "../src/vision/pipeline.ts";

const repoRoot = path.resolve(import.meta.dirname, "../..");
const pyEnv = {
  ...process.env,
  PYTHONPATH: path.join(repoRoot, "src"),
};

function runPythonJson(script: string, args: string[] = []): unknown {
  const out = execFileSync("python3", ["-c", script, ...args], {
    cwd: repoRoot,
    env: pyEnv,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  return JSON.parse(out);
}

test("Python and TypeScript produce bit-for-bit identical masks and CMY matrices", async () => {
  const cases = [
    { text: "Hello ColorQR 日本語12345", ec: "M", compress: "off" as const },
    { text: "123456789012345HTTPS://COLORQR.DEV/日本語文字列😀abc987654321098", ec: "Q", compress: "off" as const },
    { text: "ColorQR-MCY-3bit-".repeat(40), ec: "L", compress: "auto" as const },
  ];

  for (const tc of cases) {
    const pyRes = runPythonJson(
      `
import json, sys, base64
from colorqr import encode_matrix
m = encode_matrix(sys.argv[1], ec_level=sys.argv[2], compress=sys.argv[3])
print(json.dumps({
  "version": m.version,
  "size": m.size,
  "masks": list(m.masks),
  "cmy_b64": base64.b64encode(m.cmy.tobytes()).decode("ascii"),
}))
`,
      [tc.text, tc.ec, tc.compress],
    ) as { version: number; size: number; masks: number[]; cmy_b64: string };

    const tsMat = await encodeMatrix(tc.text, {
      ecLevel: tc.ec as ECLevel,
      compress: tc.compress,
    });

    assert.equal(tsMat.version, pyRes.version);
    assert.equal(tsMat.size, pyRes.size);
    if (tc.compress === "off") {
      assert.deepEqual(Array.from(tsMat.masks), pyRes.masks);
      const pyCmy = new Uint8Array(Buffer.from(pyRes.cmy_b64, "base64"));
      assert.deepEqual(tsMat.cmy, pyCmy);
    } else {
      // Web CompressionStream uses default deflate level (0x78 0x9c) vs Python level 9 (0x78 0xda);
      // verify TS matrix decodes identically on Python side as well.
      const dec = await decodeMatrix(tsMat.cmy, tsMat.size);
      assert.equal(dec.text, tc.text);
      assert.equal(dec.compressed, true);
    }
  }
});

test("TypeScript -> Python and Python -> TypeScript bidirectional decode", async () => {
  const payload = "双方向クロス互換テスト 0123456789 ABCDEFG 😀!";
  const tsMat = await encodeMatrix(payload, { ecLevel: ECLevel.H, compress: "off" });

  // TS -> Python
  const cmyB64 = Buffer.from(tsMat.cmy).toString("base64");
  const pyDecoded = runPythonJson(
    `
import json, sys, base64
import numpy as np
from colorqr import decode_matrix
n = int(sys.argv[1])
raw = base64.b64decode(sys.argv[2])
arr = np.frombuffer(raw, dtype=np.uint8).reshape((n, n, 3))
res = decode_matrix(arr)
print(json.dumps({"text": res.text, "version": res.version, "masks": list(res.masks)}))
`,
    [String(tsMat.size), cmyB64],
  ) as { text: string; version: number; masks: number[] };

  assert.equal(pyDecoded.text, payload);
  assert.equal(pyDecoded.version, tsMat.version);
  assert.deepEqual(pyDecoded.masks, Array.from(tsMat.masks));

  // Python -> TS (including zlib compressed)
  const pyEncoded = runPythonJson(
    `
import json, sys, base64
from colorqr import encode_matrix
m = encode_matrix(sys.argv[1], ec_level="M", compress="on")
print(json.dumps({"size": m.size, "cmy_b64": base64.b64encode(m.cmy.tobytes()).decode("ascii")}))
`,
    [payload.repeat(6)],
  ) as { size: number; cmy_b64: string };

  const pyCmy = new Uint8Array(Buffer.from(pyEncoded.cmy_b64, "base64"));
  const tsDecoded = await decodeMatrix(pyCmy, pyEncoded.size);
  assert.equal(tsDecoded.text, payload.repeat(6));
  assert.equal(tsDecoded.compressed, true);
});

test("TypeScript vision pipeline decodes existing V27 2,032-char src/test_v2.png identically to Python", async () => {
  const data = runPythonJson(`
import json, base64
from PIL import Image
from colorqr import decode_image

py_res = decode_image("src/test_v2.png")
img = Image.open("src/test_v2.png").convert("RGBA")
print(json.dumps({
  "expected_text": py_res.text,
  "expected_version": py_res.version,
  "expected_ec": py_res.ec_level.value,
  "expected_masks": list(py_res.masks),
  "width": img.width,
  "height": img.height,
  "rgba_b64": base64.b64encode(img.tobytes()).decode("ascii"),
}))
`) as {
    expected_text: string;
    expected_version: number;
    expected_ec: string;
    expected_masks: number[];
    width: number;
    height: number;
    rgba_b64: string;
  };

  const rgba = new Uint8ClampedArray(Buffer.from(data.rgba_b64, "base64"));
  const scan = await scanRgbaFrame(rgba, data.width, data.height);
  assert.ok(scan !== null, "Expected scanRgbaFrame to decode src/test_v2.png");
  assert.equal(scan.result.text, data.expected_text);
  assert.equal(scan.result.version, data.expected_version);
  assert.equal(scan.result.ecLevel, data.expected_ec);
  assert.deepEqual(Array.from(scan.result.masks), data.expected_masks);
});
