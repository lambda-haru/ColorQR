import assert from "node:assert/strict";
import test from "node:test";

import { decodeMatrix, encodeMatrix } from "../src/core/codec.ts";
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
  decodeVersionInfo,
  encodeFormatBits,
  encodeVersionBits,
} from "../src/core/formatInfo.ts";
import {
  buildBaseGrid,
  dataModuleIndices,
  evaluateColorOpticalPenalty,
  maskPatterns,
  packCodewordsToCmyBits,
  placeFormatInfoPlane,
  selectBestMasksAndApply,
} from "../src/core/layout.ts";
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

test("custom low-frequency 8 masks & fast 512-combo search matches exact brute force", async () => {
  const version = 3;
  const n = gridSize(version);
  const pats = maskPatterns(version);
  assert.equal(pats.length, 8);

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const i = r * n + c;
      assert.equal(pats[0][i], 0);
      assert.equal(pats[1][i], 1);
      assert.equal(pats[2][i], ((Math.floor(r / 2) + Math.floor(c / 2)) % 2 === 0 ? 1 : 0));
      assert.equal(pats[3][i], ((Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0 ? 1 : 0));
      assert.equal(pats[4][i], ((Math.floor(r / 3) + Math.floor(c / 2)) % 2 === 0 ? 1 : 0));
      assert.equal(pats[5][i], ((Math.floor(r / 4) + Math.floor(c / 4)) % 2 === 0 ? 1 : 0));
      assert.equal(pats[6][i], (Math.floor(r / 2) % 2 === 0 ? 1 : 0));
      assert.equal(pats[7][i], (Math.floor(c / 2) % 2 === 0 ? 1 : 0));
    }
  }

  const enc = await selectVersionAndEncodeData(
    "ColorQR V3 Mask Equivalence 日本語 123456",
    ECLevel.M,
    version,
    "off",
  );
  const spec = getRSSpec(version, ECLevel.M);
  const cw = rsEncodeAndInterleave(enc.codewords, spec);
  const { cmy: baseCmy, funcMask } = buildBaseGrid(version);
  const indices = dataModuleIndices(version);
  const bits = packCodewordsToCmyBits(cw, indices.length);
  for (let i = 0; i < indices.length; i++) {
    baseCmy[indices[i] * 3] = bits[i * 3];
    baseCmy[indices[i] * 3 + 1] = bits[i * 3 + 1];
    baseCmy[indices[i] * 3 + 2] = bits[i * 3 + 2];
  }

  const fast = selectBestMasksAndApply(baseCmy, funcMask, n, ECLevel.M);
  const fastScore = evaluateColorOpticalPenalty(fast.cmy, funcMask, n);

  const chPlanes: Uint8Array[][] = [[], [], []];
  for (let ch = 0; ch < 3; ch++) {
    for (let m = 0; m < 8; m++) {
      const p = new Uint8Array(n * n);
      for (let i = 0; i < n * n; i++) {
        p[i] = baseCmy[i * 3 + ch] ^ (funcMask[i] === 0 ? pats[m][i] : 0);
      }
      placeFormatInfoPlane(p, n, ECLevel.M, m);
      chPlanes[ch].push(p);
    }
  }

  let bestScore = Number.MAX_SAFE_INTEGER;
  let bestMasks = [0, 0, 0];
  const cand = new Uint8Array(n * n * 3);
  for (let mc = 0; mc < 8; mc++) {
    for (let mm = 0; mm < 8; mm++) {
      for (let my = 0; my < 8; my++) {
        for (let i = 0; i < n * n; i++) {
          cand[i * 3] = chPlanes[0][mc][i];
          cand[i * 3 + 1] = chPlanes[1][mm][i];
          cand[i * 3 + 2] = chPlanes[2][my][i];
        }
        const sc = evaluateColorOpticalPenalty(cand, funcMask, n);
        if (sc < bestScore) {
          bestScore = sc;
          bestMasks = [mc, mm, my];
        }
      }
    }
  }

  assert.equal(fastScore, bestScore);
  assert.deepEqual(fast.masks, bestMasks);
});

test("encode/decode matrix across V1, V7, V27, V40 and heavy Yellow-only noise", async () => {
  for (const version of [1, 7, 27, 40]) {
    const spec = getRSSpec(version, ECLevel.M);
    const len = Math.max(1, Math.floor(spec.totalDataCodewords * 0.6));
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
    assert.deepEqual(res.masks, matrix.masks);
    assert.equal(res.correctedErrors, 0);
  }

  // Heavy Yellow-only corruption on V6-H
  const text = "Unified 3-channel Reed-Solomon tolerates heavy Yellow degradation!";
  const mat = await encodeMatrix(text, { ecLevel: ECLevel.H, version: 6, compress: "off" });
  const corrupted = new Uint8Array(mat.cmy);
  const idx = dataModuleIndices(6);
  for (let i = 0; i < 80; i++) {
    corrupted[idx[i * 5] * 3 + 2] ^= 1;
  }
  const res = await decodeMatrix(corrupted, mat.size);
  assert.equal(res.text, text);
  assert.ok(res.correctedErrors > 0);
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
