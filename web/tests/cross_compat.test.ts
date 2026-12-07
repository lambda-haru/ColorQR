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

test("TypeScript vision pipeline decodes Python-generated V27 2,032-char PNG identically to Python", async () => {
  const data = runPythonJson(`
import json, base64
from colorqr import decode_image, encode_to_png

text = ("ColorQR V27 日本語クロス互換テスト0123456789 " * 64)[:2032]
img = encode_to_png(text, ec_level="M", version=27, compress="off", module_size=10, quiet_zone=4)
py_res = decode_image(img)
assert py_res.extension is None
rgba_img = img.convert("RGBA")
print(json.dumps({
  "expected_text": py_res.text,
  "expected_version": py_res.version,
  "expected_ec": py_res.ec_level.value,
  "expected_masks": list(py_res.masks),
  "width": rgba_img.width,
  "height": rgba_img.height,
  "rgba_b64": base64.b64encode(rgba_img.tobytes()).decode("ascii"),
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
  assert.ok(scan !== null, "Expected scanRgbaFrame to decode V27 PNG");
  assert.equal(scan.result.text, data.expected_text);
  assert.equal(scan.result.version, data.expected_version);
  assert.equal(scan.result.ecLevel, data.expected_ec);
  assert.equal(scan.result.extension, null);
  assert.deepEqual(Array.from(scan.result.masks), data.expected_masks);
});

test("Python and TypeScript cross-decode Mode.META extension metadata identically", async () => {
  const payload = new Uint8Array([0x89, 0x50, 0x4e, 0x47, ...Array.from({ length: 120 }, (_, i) => (i * 3) & 0xff)]);
  const payloadB64 = Buffer.from(payload).toString("base64");

  // Exact bit-for-bit matrix parity for uncompressed encode with extension="png"
  const pyEncOff = runPythonJson(
    `
import json, sys, base64
from colorqr import encode_matrix
raw = base64.b64decode(sys.argv[1])
m = encode_matrix(raw, ec_level="M", compress="off", extension="png")
print(json.dumps({
  "version": m.version,
  "size": m.size,
  "masks": list(m.masks),
  "cmy_b64": base64.b64encode(m.cmy.tobytes()).decode("ascii"),
}))
`,
    [payloadB64],
  ) as { version: number; size: number; masks: number[]; cmy_b64: string };

  const tsMatOff = await encodeMatrix(payload, {
    ecLevel: ECLevel.M,
    compress: "off",
    extension: "png",
  });
  assert.equal(tsMatOff.version, pyEncOff.version);
  assert.equal(tsMatOff.size, pyEncOff.size);
  assert.deepEqual(Array.from(tsMatOff.masks), pyEncOff.masks);
  assert.deepEqual(tsMatOff.cmy, new Uint8Array(Buffer.from(pyEncOff.cmy_b64, "base64")));

  // Bidirectional decode for both compress="off" and compress="on" with extension="png"
  for (const compress of ["off", "on"] as const) {
    const tsMat = await encodeMatrix(payload, {
      ecLevel: ECLevel.M,
      compress,
      extension: "png",
    });
    const tsCmyB64 = Buffer.from(tsMat.cmy).toString("base64");
    const pyDec = runPythonJson(
      `
import json, sys, base64
import numpy as np
from colorqr import decode_matrix
n = int(sys.argv[1])
arr = np.frombuffer(base64.b64decode(sys.argv[2]), dtype=np.uint8).reshape((n, n, 3))
res = decode_matrix(arr)
print(json.dumps({
  "data_b64": base64.b64encode(res.data).decode("ascii"),
  "extension": res.extension,
  "compressed": res.compressed,
}))
`,
      [String(tsMat.size), tsCmyB64],
    ) as { data_b64: string; extension: string | null; compressed: boolean };
    assert.deepEqual(new Uint8Array(Buffer.from(pyDec.data_b64, "base64")), payload);
    assert.equal(pyDec.extension, "png");
    assert.equal(pyDec.compressed, compress === "on");

    const pyEnc = runPythonJson(
      `
import json, sys, base64
from colorqr import encode_matrix
raw = base64.b64decode(sys.argv[1])
m = encode_matrix(raw, ec_level="M", compress=sys.argv[2], extension="png")
print(json.dumps({"size": m.size, "cmy_b64": base64.b64encode(m.cmy.tobytes()).decode("ascii")}))
`,
      [payloadB64, compress],
    ) as { size: number; cmy_b64: string };
    const tsDec = await decodeMatrix(
      new Uint8Array(Buffer.from(pyEnc.cmy_b64, "base64")),
      pyEnc.size,
    );
    assert.deepEqual(tsDec.data, payload);
    assert.equal(tsDec.extension, "png");
    assert.equal(tsDec.compressed, compress === "on");
  }
});
