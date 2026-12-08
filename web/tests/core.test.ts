import assert from "node:assert/strict";
import test from "node:test";

import { decodeMatrix, decodeRgbGrid, encodeMatrix } from "../src/core/codec.ts";
import {
  decodeDataCodewords,
  decodeMetaTlv,
  encodeMetaTlv,
  extractExtensionFromFilename,
  normalizeExtension,
  selectVersionAndEncodeData,
} from "../src/core/dataEncoding.ts";
import {
  decodeFormatInfoChannels,
  decodeUnifiedFormatBinary,
  decodeUnifiedFormatLlr,
  decodeVersionInfo,
  encodeFormatBits,
  encodeUnifiedFormat45,
  encodeVersionBits,
} from "../src/core/formatInfo.ts";
import {
  buildBaseGrid,
  colorPilotSamples,
  dataModuleIndices,
  maskPatterns128,
} from "../src/core/layout.ts";
import { getLdpcSpec } from "../src/core/ldpc.ts";
import {
  rsDecodeBlock,
  rsDeinterleaveAndDecode,
  rsEncodeAndInterleave,
  rsEncodeBlock,
} from "../src/core/rs.ts";
import { dataModuleCount, getRSSpec, gridSize } from "../src/core/spec.ts";
import {
  CapacityError,
  DecodeError,
  ECLevel,
  LDPCDecodeError,
  MetaTag,
  Mode,
  ReedSolomonError,
} from "../src/core/types.ts";

test("all 160 RS spec entries match 3x standard QR geometry", () => {
  for (let v = 1; v <= 40; v++) {
    const dm = dataModuleCount(v);
    const stdTotalCw = Math.floor(dm / 8);
    for (const ec of [ECLevel.L, ECLevel.M, ECLevel.Q, ECLevel.H]) {
      const spec = getRSSpec(v, ec);
      assert.equal(spec.totalCodewords, 3 * stdTotalCw);
      if (spec.g2Blocks > 0) {
        assert.equal(spec.g2Data, spec.g1Data + 1);
      }
      assert.ok(spec.g1Data + spec.ecPerBlock <= 255);
    }
  }
});

test("Reed-Solomon block encode/decode up to error capacity and unified 3x interleave", () => {
  const spec = getRSSpec(6, ECLevel.H);
  const data = new Uint8Array(spec.totalDataCodewords);
  for (let i = 0; i < data.length; i++) data[i] = (i * 37 + 13) & 0xff;

  const cw = rsEncodeAndInterleave(data, spec);
  assert.equal(cw.length, spec.totalCodewords);

  const maxT = spec.ecPerBlock >> 1;
  const corrupted = new Uint8Array(cw);
  let injected = 0;
  for (let round = 0; round < maxT; round++) {
    for (let blk = 0; blk < spec.totalBlocks; blk++) {
      corrupted[round * spec.totalBlocks + blk] ^= 0xa5;
      injected++;
    }
  }

  const res = rsDeinterleaveAndDecode(corrupted, spec);
  assert.deepEqual(res.data, data);
  assert.equal(res.correctedErrors, injected);

  // Exceeding capacity must throw ReedSolomonError
  const blk = Uint8Array.from({ length: 19 }, (_, i) => i);
  const ec = rsEncodeBlock(blk, 7);
  const full = new Uint8Array(26);
  full.set(blk, 0);
  full.set(ec, 19);
  for (let i = 0; i < 5; i++) full[i] ^= 0xff;
  assert.throws(() => rsDecodeBlock(full, 7), ReedSolomonError);
});

test("BCH format info (per-channel) and version info roundtrip", () => {
  assert.equal(encodeFormatBits(ECLevel.M, 0), 0x5412);
  assert.equal(encodeVersionBits(7), 0x07c94);

  const codes = [
    encodeFormatBits(ECLevel.Q, 2),
    encodeFormatBits(ECLevel.Q, 5),
    encodeFormatBits(ECLevel.Q, 7),
  ];
  const decoded = decodeFormatInfoChannels([
    [codes[0] ^ 0b11, codes[0]],
    [codes[1], codes[1] ^ 0b10100],
    [codes[2] ^ 0b111, codes[2] ^ 0b100],
  ]);
  assert.equal(decoded.ecLevel, ECLevel.Q);
  assert.deepEqual(decoded.masks, [2, 5, 7]);
  assert.equal(decoded.totalBitErrors, 8);

  const v35 = encodeVersionBits(35);
  const dv = decodeVersionInfo([v35 ^ 0b11, v35, v35 ^ 0b100, v35, v35, v35], 35);
  assert.equal(dv.version, 35);

  // Unified 90-bit Soft ML Format Info roundtrip & corruption tolerance
  const c45 = encodeUnifiedFormat45(ECLevel.Q, 93);
  const decU = decodeUnifiedFormatBinary(c45 ^ 0x00f0fn, c45 ^ 0xf000f0n);
  assert.equal(decU.ecLevel, ECLevel.Q);
  assert.equal(decU.maskId, 93);
  assert.equal(decU.totalBitErrors, 16);

  const llr90 = new Float64Array(90);
  for (let i = 0; i < 45; i++) {
    const bit = Number((c45 >> BigInt(44 - i)) & 1n);
    const v = bit ? -3.0 : 3.0;
    llr90[i] = v;
    llr90[45 + i] = v;
  }
  for (let i = 0; i < 20; i++) llr90[i * 4] = -llr90[i * 4] * 0.15;
  const softDec = decodeUnifiedFormatLlr(llr90);
  assert.equal(softDec.ecLevel, ECLevel.Q);
  assert.equal(softDec.maskId, 93);
});

test("multi-mode DP segmentation, zlib auto/on/off, and capacity overflow", async () => {
  const mixed = "123456789012345HTTPS://COLORQR.DEV/日本語文字列😀abc987654321098";
  const enc = await selectVersionAndEncodeData(mixed, ECLevel.M, null, "off");
  assert.ok(enc.modes.includes(Mode.NUMERIC));
  assert.ok(enc.modes.includes(Mode.ALPHANUMERIC));
  assert.ok(enc.modes.includes(Mode.KANJI));
  assert.ok(enc.modes.includes(Mode.BYTE));

  const dec = await decodeDataCodewords(enc.codewords, enc.version);
  assert.equal(new TextDecoder().decode(dec.data), mixed);

  const rep = "ColorQR-MCY-3bit-".repeat(80);
  const encComp = await selectVersionAndEncodeData(rep, ECLevel.M, null, "auto");
  assert.equal(encComp.compressed, true);
  assert.deepEqual(encComp.modes, [Mode.ZLIB]);
  const decComp = await decodeDataCodewords(encComp.codewords, encComp.version);
  assert.equal(new TextDecoder().decode(decComp.data), rep);

  const huge = new Uint8Array(9500);
  for (let i = 0; i < huge.length; i++) huge[i] = (i * 199 + 73) & 0xff;
  await assert.rejects(
    () => selectVersionAndEncodeData(huge, ECLevel.L, null, "off"),
    CapacityError,
  );
});

test("128 unified masks, 8-color hybrid pilots, and all-zero balance safety", async () => {
  const version = 3;
  const n = gridSize(version);
  const pats128 = maskPatterns128(version);
  assert.equal(pats128.length, 128 * n * n);

  const pilots = colorPilotSamples(version);
  const seen = new Set<number>();
  for (let i = 0; i < pilots.colorIdx.length; i++) seen.add(pilots.colorIdx[i]);
  assert.equal(seen.size, 8);

  const zeros = new Uint8Array(50);
  const mat = await encodeMatrix(zeros, { ecLevel: ECLevel.M, compress: "off" });
  assert.ok(mat.maskId >= 0 && mat.maskId <= 127);
  const { funcMask } = buildBaseGrid(mat.version, true);
  const hist = new Int32Array(8);
  let total = 0;
  for (let i = 0; i < mat.size * mat.size; i++) {
    if (funcMask[i] === 0) {
      const c = (mat.cmy[i * 3] << 2) | (mat.cmy[i * 3 + 1] << 1) | mat.cmy[i * 3 + 2];
      hist[c]++;
      total++;
    }
  }
  for (let k = 0; k < 8; k++) {
    const ratio = hist[k] / total;
    assert.ok(ratio >= 0.08 && ratio <= 0.17, `Color ${k} ratio out of balance: ${ratio}`);
  }
});

test("encode/decode QC-LDPC across V1, V7, V27, V40, 100% Yellow wipeout, and soft RGB stress", async () => {
  for (const version of [1, 7, 27, 40]) {
    const spec = getLdpcSpec(version, ECLevel.M);
    const len = Math.max(1, Math.floor(spec.dataBytes * 0.6));
    const payload = new Uint8Array(len);
    for (let i = 0; i < len; i++) payload[i] = (i * 53 + version) & 0xff;

    const matrix = await encodeMatrix(payload, {
      ecLevel: ECLevel.M,
      version,
      compress: "off",
    });
    assert.equal(matrix.version, version);
    const res = await decodeMatrix(matrix.cmy, matrix.size);
    assert.deepEqual(res.data, payload);
    assert.equal(res.maskId, matrix.maskId);
    assert.equal(res.correctedErrors, 0);
  }

  // 100% Yellow-only corruption on V6-H in binary Stage-1 decode
  const text = "Unified QC-LDPC absorbs 100% Yellow channel degradation!";
  const mat = await encodeMatrix(text, { ecLevel: ECLevel.H, version: 6, compress: "off" });
  const corrupted = new Uint8Array(mat.cmy);
  const idx = dataModuleIndices(6);
  for (let i = 0; i < idx.length; i++) {
    corrupted[idx[i] * 3 + 2] ^= 1;
  }
  const spec6H = getLdpcSpec(6, ECLevel.H);
  const numTxPx6H = (spec6H.totalBits / 3) | 0;
  const res = await decodeMatrix(corrupted, mat.size);
  assert.equal(res.text, text);
  assert.equal(res.correctedErrors, numTxPx6H);

  // Soft RGB BICM-ID test under Yellow crush + 3x3 crosstalk + BR nonlinear vignette
  const mat6 = await encodeMatrix("TS optical BICM-ID stress test!", {
    ecLevel: ECLevel.M,
    version: 6,
    compress: "off",
  });
  const n6 = mat6.size;
  const deg = new Float64Array(n6 * n6 * 3);
  for (let r = 0; r < n6; r++) {
    const rn = r / (n6 - 1);
    for (let c = 0; c < n6; c++) {
      const cn = c / (n6 - 1);
      const cell = (r * n6 + c) * 3;
      const ir = (1 - mat6.cmy[cell]) * 255.0;
      const ig = (1 - mat6.cmy[cell + 1]) * 255.0;
      const ib = (1 - mat6.cmy[cell + 2]) * 255.0;
      const vig = 1.0 - 0.65 * rn * cn;
      deg[cell] = Math.max(0, Math.min(255, vig * (0.82 * ir + 0.14 * ig + 0.04 * ib) + 12));
      deg[cell + 1] = Math.max(0, Math.min(255, vig * (0.06 * ir + 0.80 * ig + 0.14 * ib) + 8));
      deg[cell + 2] = Math.max(0, Math.min(255, vig * (0.10 * ir + 0.22 * ig + 0.36 * ib) + 15));
    }
  }
  const opticalRes = await decodeRgbGrid(deg, n6);
  assert.equal(opticalRes.text, "TS optical BICM-ID stress test!");

  // Beyond capacity fails cleanly with LDPCDecodeError
  const mat1 = await encodeMatrix("overflow", { ecLevel: ECLevel.L, version: 1 });
  const bad1 = new Uint8Array(mat1.cmy);
  const idx1 = dataModuleIndices(1);
  for (let i = 0; i < 100; i++) {
    bad1[idx1[i] * 3] ^= 1;
    bad1[idx1[i] * 3 + 1] ^= 1;
    bad1[idx1[i] * 3 + 2] ^= 1;
  }
  await assert.rejects(() => decodeMatrix(bad1, mat1.size), LDPCDecodeError);
});

test("Mode.META extension roundtrip, normalization, backward compat, and forward TLV skip", async () => {
  const payload = new Uint8Array([0x89, 0x50, 0x4e, 0x47, ...Array.from({ length: 160 }, (_, i) => i & 0xff)]);

  for (const compress of ["off", "on"] as const) {
    const mat = await encodeMatrix(payload, {
      ecLevel: ECLevel.M,
      compress,
      extension: "png",
    });
    const res = await decodeMatrix(mat.cmy, mat.size);
    assert.deepEqual(res.data, payload);
    assert.equal(res.extension, "png");
    assert.ok(res.modes.includes(Mode.META));
  }

  // Empty or null extension emits no Mode.META and matches bit-for-bit
  const matNone = await encodeMatrix(payload, { ecLevel: ECLevel.M, compress: "off" });
  const matEmpty = await encodeMatrix(payload, {
    ecLevel: ECLevel.M,
    compress: "off",
    extension: " . ",
  });
  assert.deepEqual(matNone.cmy, matEmpty.cmy);
  const resNone = await decodeMatrix(matNone.cmy, matNone.size);
  assert.equal(resNone.extension, null);
  assert.ok(!resNone.modes.includes(Mode.META));

  assert.equal(extractExtensionFromFilename("photo.PNG"), "png");
  assert.equal(extractExtensionFromFilename("dir.v1/file"), null);
  assert.equal(extractExtensionFromFilename(".env"), null);
  assert.equal(normalizeExtension(" .TAR.GZ "), "tar.gz");

  for (const bad of ["../etc", "a/b", "a\\b", "a\x00b", "a".repeat(65)]) {
    assert.throws(() => normalizeExtension(bad));
  }

  // Forward extensibility: skip unknown tags 0x02 & 0x7f while reading 0x01 ("pdf")
  const body = new Uint8Array([
    0x02, 4, 0x74, 0x65, 0x73, 0x74,
    MetaTag.EXTENSION, 3, 0x70, 0x64, 0x66,
    0x7f, 2, 0xde, 0xad,
  ]);
  assert.equal(decodeMetaTlv(body), "pdf");
  assert.deepEqual(
    encodeMetaTlv("pdf"),
    new Uint8Array([MetaTag.EXTENSION, 3, 0x70, 0x64, 0x66]),
  );

  // Full Mode.META + Mode.BYTE codeword stream with unknown TLV tags
  const stream = new Uint8Array(60);
  const bits: number[] = [];
  const pushBits = (val: number, width: number): void => {
    for (let i = width - 1; i >= 0; i--) bits.push((val >> i) & 1);
  };
  pushBits(Mode.META, 4);
  pushBits(body.length, 8);
  for (const b of body) pushBits(b, 8);
  const bytePayload = new TextEncoder().encode("%PDF-test");
  pushBits(Mode.BYTE, 4);
  pushBits(bytePayload.length, 10);
  for (const b of bytePayload) pushBits(b, 8);
  pushBits(0, 4);
  for (let i = 0; i < bits.length; i++) {
    stream[i >> 3] |= bits[i] << (7 - (i & 7));
  }
  const decFuture = await decodeDataCodewords(stream, 1);
  assert.deepEqual(decFuture.data, bytePayload);
  assert.deepEqual(decFuture.modes, [Mode.META, Mode.BYTE]);
  assert.equal(decFuture.extension, "pdf");

  assert.throws(() => decodeMetaTlv(new Uint8Array([0x01])), DecodeError);
  assert.throws(() => decodeMetaTlv(new Uint8Array([0x01, 5, 0x70, 0x64])), DecodeError);
});
