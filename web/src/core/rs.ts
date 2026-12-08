import type { RSSpec } from "./spec.ts";
import { ReedSolomonError } from "./types.ts";

const PRIM = 0x11d;
const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);

(function initGFTables() {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) {
      x ^= PRIM;
    }
  }
  for (let i = 255; i < 512; i++) {
    GF_EXP[i] = GF_EXP[i - 255];
  }
})();

export function gfMul(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

export function gfDiv(a: number, b: number): number {
  if (b === 0) throw new Error("Division by zero in GF(2^8)");
  if (a === 0) return 0;
  return GF_EXP[(GF_LOG[a] + 255 - GF_LOG[b]) % 255];
}

export function gfInv(a: number): number {
  if (a === 0) throw new Error("Inverse of zero in GF(2^8)");
  return GF_EXP[255 - GF_LOG[a]];
}

function polyMul(p: number[], q: number[]): number[] {
  const res = new Array<number>(p.length + q.length - 1).fill(0);
  for (let i = 0; i < p.length; i++) {
    const pi = p[i];
    if (pi === 0) continue;
    const logPi = GF_LOG[pi];
    for (let j = 0; j < q.length; j++) {
      const qj = q[j];
      if (qj !== 0) {
        res[i + j] ^= GF_EXP[logPi + GF_LOG[qj]];
      }
    }
  }
  return res;
}

function polyEvalDesc(poly: Uint8Array, x: number): number {
  let acc = 0;
  for (let i = 0; i < poly.length; i++) {
    acc = gfMul(acc, x) ^ poly[i];
  }
  return acc;
}

function polyEvalAsc(poly: number[], x: number): number {
  let acc = 0;
  for (let i = poly.length - 1; i >= 0; i--) {
    acc = gfMul(acc, x) ^ poly[i];
  }
  return acc;
}

const genPolyCache = new Map<number, Uint8Array>();

export function rsGeneratorPoly(nEc: number): Uint8Array {
  const cached = genPolyCache.get(nEc);
  if (cached) return cached;
  let g = [1];
  for (let i = 0; i < nEc; i++) {
    g = polyMul(g, [1, GF_EXP[i]]);
  }
  const arr = Uint8Array.from(g);
  genPolyCache.set(nEc, arr);
  return arr;
}

export function rsEncodeBlock(data: Uint8Array, nEc: number): Uint8Array {
  if (data.length + nEc > 255) {
    throw new Error(`RS block size ${data.length + nEc} exceeds 255`);
  }
  if (nEc === 0) return new Uint8Array(0);
  const gen = rsGeneratorPoly(nEc);
  const rem = new Uint8Array(data.length + nEc);
  rem.set(data, 0);
  for (let i = 0; i < data.length; i++) {
    const coef = rem[i];
    if (coef !== 0) {
      const logCoef = GF_LOG[coef];
      for (let j = 1; j <= nEc; j++) {
        const gj = gen[j];
        if (gj !== 0) {
          rem[i + j] ^= GF_EXP[logCoef + GF_LOG[gj]];
        }
      }
    }
  }
  return rem.slice(data.length);
}

function calcSyndromes(cw: Uint8Array, nEc: number): number[] {
  const syn = new Array<number>(nEc);
  for (let j = 0; j < nEc; j++) {
    syn[j] = polyEvalDesc(cw, GF_EXP[j]);
  }
  return syn;
}

function berlekampMassey(syndromes: number[]): number[] {
  let errLoc = [1];
  let oldLoc = [1];
  const nEc = syndromes.length;
  for (let i = 0; i < nEc; i++) {
    let delta = syndromes[i];
    for (let j = 1; j < errLoc.length; j++) {
      delta ^= gfMul(errLoc[j], syndromes[i - j]);
    }
    oldLoc.unshift(0);
    if (delta !== 0) {
      if (oldLoc.length > errLoc.length) {
        const newLoc = oldLoc.map((c) => gfMul(c, delta));
        const invDelta = gfInv(delta);
        oldLoc = errLoc.map((c) => gfMul(c, invDelta));
        errLoc = newLoc;
      }
      for (let j = 0; j < oldLoc.length; j++) {
        if (oldLoc[j] !== 0) {
          errLoc[j] ^= gfMul(delta, oldLoc[j]);
        }
      }
    }
  }
  while (errLoc.length > 1 && errLoc[errLoc.length - 1] === 0) {
    errLoc.pop();
  }
  return errLoc;
}

function findErrorPowers(errLoc: number[], cwLen: number): number[] {
  const numErrs = errLoc.length - 1;
  if (numErrs === 0) return [];
  const powers: number[] = [];
  for (let p = 0; p < cwLen; p++) {
    const xInv = p !== 0 ? GF_EXP[255 - p] : 1;
    if (polyEvalAsc(errLoc, xInv) === 0) {
      powers.push(p);
    }
  }
  if (powers.length !== numErrs) {
    throw new ReedSolomonError(
      `Chien search found ${powers.length} roots, expected ${numErrs}`,
    );
  }
  return powers;
}

function forneyCorrect(
  cw: Uint8Array,
  syndromes: number[],
  errLoc: number[],
  errPowers: number[],
): void {
  const nEc = syndromes.length;
  const omega = new Array<number>(nEc).fill(0);
  for (let i = 0; i < nEc; i++) {
    const si = syndromes[i];
    if (si === 0) continue;
    for (let j = 0; j < errLoc.length; j++) {
      const lj = errLoc[j];
      if (i + j < nEc && lj !== 0) {
        omega[i + j] ^= gfMul(si, lj);
      }
    }
  }

  const deriv: number[] = [];
  for (let j = 1; j < errLoc.length; j += 2) {
    deriv.push(errLoc[j]);
  }

  const cwLen = cw.length;
  for (const p of errPowers) {
    const xPos = GF_EXP[p];
    const xInv = p !== 0 ? GF_EXP[255 - p] : 1;
    const xInvSq = gfMul(xInv, xInv);
    const denom = polyEvalAsc(deriv, xInvSq);
    if (denom === 0) {
      throw new ReedSolomonError("Forney denominator is zero");
    }
    const num = gfMul(xPos, polyEvalAsc(omega, xInv));
    const magnitude = gfDiv(num, denom);
    cw[cwLen - 1 - p] ^= magnitude;
  }
}

export function rsDecodeBlock(
  codeword: Uint8Array,
  nEc: number,
): { readonly data: Uint8Array; readonly corrected: number } {
  const n = codeword.length;
  if (n > 255) throw new Error(`RS codeword length ${n} exceeds 255`);
  if (n < nEc) throw new Error(`Codeword length ${n} < nEc ${nEc}`);

  const cw = new Uint8Array(codeword);
  const syndromes = calcSyndromes(cw, nEc);
  let hasError = false;
  for (let i = 0; i < syndromes.length; i++) {
    if (syndromes[i] !== 0) {
      hasError = true;
      break;
    }
  }
  if (!hasError) {
    return { data: cw.slice(0, n - nEc), corrected: 0 };
  }

  const errLoc = berlekampMassey(syndromes);
  const numErrs = errLoc.length - 1;
  if (numErrs === 0 || numErrs * 2 > nEc) {
    throw new ReedSolomonError(
      `Too many errors to correct (located ${numErrs}, capacity ${nEc >> 1})`,
    );
  }

  const errPowers = findErrorPowers(errLoc, n);
  forneyCorrect(cw, syndromes, errLoc, errPowers);

  const verifySyndromes = calcSyndromes(cw, nEc);
  for (let i = 0; i < verifySyndromes.length; i++) {
    if (verifySyndromes[i] !== 0) {
      throw new ReedSolomonError("Post-correction syndrome verification failed");
    }
  }

  return { data: cw.slice(0, n - nEc), corrected: numErrs };
}

export function rsEncodeAndInterleave(data: Uint8Array, spec: RSSpec): Uint8Array {
  if (data.length !== spec.totalDataCodewords) {
    throw new Error(`Expected ${spec.totalDataCodewords} data codewords, got ${data.length}`);
  }

  const dataBlocks: Uint8Array[] = [];
  const ecBlocks: Uint8Array[] = [];
  let offset = 0;
  for (let b = 0; b < spec.g1Blocks; b++) {
    const blk = data.subarray(offset, offset + spec.g1Data);
    offset += spec.g1Data;
    dataBlocks.push(blk);
    ecBlocks.push(rsEncodeBlock(blk, spec.ecPerBlock));
  }
  for (let b = 0; b < spec.g2Blocks; b++) {
    const blk = data.subarray(offset, offset + spec.g2Data);
    offset += spec.g2Data;
    dataBlocks.push(blk);
    ecBlocks.push(rsEncodeBlock(blk, spec.ecPerBlock));
  }

  const maxDataLen = Math.max(spec.g1Data, spec.g2Data);
  const out = new Uint8Array(spec.totalCodewords);
  let pos = 0;
  for (let i = 0; i < maxDataLen; i++) {
    for (let b = 0; b < dataBlocks.length; b++) {
      if (i < dataBlocks[b].length) {
        out[pos++] = dataBlocks[b][i];
      }
    }
  }
  for (let i = 0; i < spec.ecPerBlock; i++) {
    for (let b = 0; b < ecBlocks.length; b++) {
      out[pos++] = ecBlocks[b][i];
    }
  }
  return out;
}

function deinterleaveBlocks(
  codewords: Uint8Array,
  spec: RSSpec,
): {
  readonly blockLengths: number[];
  readonly fullBlocks: Uint8Array[];
} {
  if (codewords.length !== spec.totalCodewords) {
    throw new Error(`Expected ${spec.totalCodewords} total codewords, got ${codewords.length}`);
  }

  const blockLengths = new Array<number>(spec.totalBlocks);
  for (let i = 0; i < spec.g1Blocks; i++) blockLengths[i] = spec.g1Data;
  for (let i = 0; i < spec.g2Blocks; i++) blockLengths[spec.g1Blocks + i] = spec.g2Data;

  const fullBlocks = blockLengths.map((len) => new Uint8Array(len + spec.ecPerBlock));
  const maxDataLen = Math.max(spec.g1Data, spec.g2Data);

  let pos = 0;
  for (let i = 0; i < maxDataLen; i++) {
    for (let b = 0; b < spec.totalBlocks; b++) {
      if (i < blockLengths[b]) {
        fullBlocks[b][i] = codewords[pos++];
      }
    }
  }
  for (let i = 0; i < spec.ecPerBlock; i++) {
    for (let b = 0; b < spec.totalBlocks; b++) {
      fullBlocks[b][blockLengths[b] + i] = codewords[pos++];
    }
  }

  return { blockLengths, fullBlocks };
}

export function rsDeinterleaveAndDecode(
  codewords: Uint8Array,
  spec: RSSpec,
): { readonly data: Uint8Array; readonly correctedErrors: number } {
  const { fullBlocks } = deinterleaveBlocks(codewords, spec);

  const decoded = new Uint8Array(spec.totalDataCodewords);
  let outPos = 0;
  let totalCorrected = 0;
  for (let b = 0; b < spec.totalBlocks; b++) {
    const { data: blkData, corrected } = rsDecodeBlock(fullBlocks[b], spec.ecPerBlock);
    decoded.set(blkData, outPos);
    outPos += blkData.length;
    totalCorrected += corrected;
  }

  return { data: decoded, correctedErrors: totalCorrected };
}

export function rsDeinterleaveAndDecodeTolerant(
  codewords: Uint8Array,
  spec: RSSpec,
): {
  readonly data: Uint8Array;
  readonly validMask: Uint8Array;
  readonly correctedErrors: number;
  readonly failedBlocks: number;
} {
  const { blockLengths, fullBlocks } = deinterleaveBlocks(codewords, spec);
  const decoded = new Uint8Array(spec.totalDataCodewords);
  const validMask = new Uint8Array(spec.totalDataCodewords);

  let outPos = 0;
  let totalCorrected = 0;
  let failedBlocks = 0;

  for (let b = 0; b < spec.totalBlocks; b++) {
    const bLen = blockLengths[b];
    try {
      const { data: blkData, corrected } = rsDecodeBlock(fullBlocks[b], spec.ecPerBlock);
      decoded.set(blkData, outPos);
      validMask.fill(1, outPos, outPos + bLen);
      totalCorrected += corrected;
    } catch (err) {
      if (!(err instanceof ReedSolomonError)) throw err;
      decoded.set(fullBlocks[b].subarray(0, bLen), outPos);
      failedBlocks++;
    }
    outPos += bLen;
  }

  if (failedBlocks === spec.totalBlocks) {
    throw new ReedSolomonError("All Reed-Solomon blocks uncorrectable");
  }

  return {
    data: decoded,
    validMask,
    correctedErrors: totalCorrected,
    failedBlocks,
  };
}
