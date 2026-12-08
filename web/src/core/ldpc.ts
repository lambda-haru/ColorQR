import { CANONICAL_CMY, getRSSpec } from "./spec.ts";
import { ECLevel, LDPCDecodeError, parseECLevel } from "./types.ts";

export class SplitMix32 {
  private state: number;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  nextU32(): number {
    this.state = (this.state + 0x9e3779b9) >>> 0;
    let z = this.state;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    return (z ^ (z >>> 16)) >>> 0;
  }

  randbelow(n: number): number {
    return Math.floor((this.nextU32() * n) / 4294967296);
  }
}

export function crc16Ccitt(data: Uint8Array): Uint8Array {
  let crc = 0xffff;
  for (let i = 0; i < data.length; i++) {
    crc ^= data[i] << 8;
    for (let b = 0; b < 8; b++) {
      crc = crc & 0x8000 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
  }
  return new Uint8Array([(crc >>> 8) & 0xff, crc & 0xff]);
}

const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

export function crc32Bytes(data: Uint8Array): Uint8Array {
  let crc = 0xffffffff;
  for (let i = 0; i < data.length; i++) {
    crc = CRC32_TABLE[(crc ^ data[i]) & 0xff] ^ (crc >>> 8);
  }
  const final = (crc ^ 0xffffffff) >>> 0;
  return new Uint8Array([
    (final >>> 24) & 0xff,
    (final >>> 16) & 0xff,
    (final >>> 8) & 0xff,
    final & 0xff,
  ]);
}

export function computeCrcBytes(data: Uint8Array, crcBytes: number): Uint8Array {
  if (crcBytes === 2) return crc16Ccitt(data);
  if (crcBytes === 4) return crc32Bytes(data);
  throw new Error(`Unsupported CRC byte length: ${crcBytes}`);
}

export interface LDPCSpec {
  readonly version: number;
  readonly ecLevel: ECLevel;
  readonly dataBytes: number;
  readonly ecBytes: number;
  readonly crcBytes: number;
  readonly kBits: number;
  readonly mBits: number;
  readonly totalBytes: number;
  readonly totalBits: number;
}

const LDPC_SPEC_CACHE = new Map<string, LDPCSpec>();

export function getLdpcSpec(version: number, ecLevelInput: ECLevel | string): LDPCSpec {
  const ecLevel = parseECLevel(ecLevelInput);
  const key = `${version}-${ecLevel}`;
  const cached = LDPC_SPEC_CACHE.get(key);
  if (cached) return cached;

  const rsSpec = getRSSpec(version, ecLevel);
  const crcBytes = version === 1 ? 2 : 4;
  const dataBytes = rsSpec.totalDataCodewords;
  const ecBytes = rsSpec.totalEcCodewords;
  const kBits = (dataBytes + crcBytes) * 8;
  const mBits = (ecBytes - crcBytes) * 8;
  const spec: LDPCSpec = {
    version,
    ecLevel,
    dataBytes,
    ecBytes,
    crcBytes,
    kBits,
    mBits,
    totalBytes: dataBytes + ecBytes,
    totalBits: kBits + mBits,
  };
  LDPC_SPEC_CACHE.set(key, spec);
  return spec;
}

export interface QCLDPCCode {
  readonly spec: LDPCSpec;
  readonly mb: number;
  readonly kb: number;
  readonly z: number;
  readonly shorten: number;
  readonly punct: number;
  readonly mid: number;
  readonly sWrap: number;
  readonly base: readonly Int32Array[];
  readonly nQc: number;
  readonly mQc: number;
  readonly nEdges: number;
  readonly chkStart: Int32Array;
  readonly eVar: Int32Array;
  readonly varStart: Int32Array;
  readonly vEdgeIdx: Int32Array;
  readonly txToQc: Int32Array;
}

const QC_CODE_CACHE = new Map<string, QCLDPCCode>();

function pairKey(r1: number, r2: number): number {
  return (r1 << 8) | r2;
}

export function getQcLdpcCode(version: number, ecLevelInput: ECLevel | string): QCLDPCCode {
  const spec = getLdpcSpec(version, ecLevelInput);
  const key = `${spec.version}-${spec.ecLevel}`;
  const cached = QC_CODE_CACHE.get(key);
  if (cached) return cached;

  const { kBits, mBits } = spec;

  let bestScore = Infinity;
  let mb = 8;
  let z = 16;
  let punct = 0;

  for (let candMb = 8; candMb <= 24; candMb++) {
    const candZ = Math.floor((mBits + candMb - 1) / candMb);
    if (candZ < 14 && candMb > 8) continue;
    const candPunct = candMb * candZ - mBits;
    const candKb = Math.floor((kBits + candZ - 1) / candZ);
    const penKb = candKb < 8 ? 500 : 0;
    const score = candPunct * 100 + penKb + Math.abs(candMb - 14);
    if (score < bestScore) {
      bestScore = score;
      mb = candMb;
      z = candZ;
      punct = candPunct;
    }
  }

  const kb = Math.floor((kBits + z - 1) / z);
  const shorten = kb * z - kBits;
  const rate = kBits / (kBits + mBits);
  const mid = mb >> 1;
  const sWrap = 1 % z;

  const seed = (0x51434c44 ^ (kb << 16) ^ (mb << 8) ^ z) >>> 0;
  const rng = new SplitMix32(seed);
  const maxDv = Math.min(mb - 1, rate < 0.5 ? 8 : rate < 0.65 ? 6 : 5);
  const colWeights = new Int32Array(kb);
  for (let c = 0; c < kb; c++) {
    const u = (c + 0.5) / kb;
    let w: number;
    if (rate >= 0.7) {
      w = u < 0.65 ? 3 : u < 0.9 ? 4 : Math.min(5, maxDv);
    } else if (rate >= 0.5) {
      w = u < 0.5 ? 3 : u < 0.8 ? 4 : Math.min(6, maxDv);
    } else {
      w = u < 0.4 ? 3 : u < 0.7 ? 4 : u < 0.88 ? 5 : maxDv;
    }
    colWeights[c] = Math.min(w, mb);
  }

  const base: Int32Array[] = Array.from({ length: mb }, () => {
    const arr = new Int32Array(kb);
    arr.fill(-1);
    return arr;
  });
  const rowDeg = new Int32Array(mb);
  rowDeg.fill(2);
  rowDeg[mid] += 1;

  const pairDiffs = new Map<number, Set<number>>();
  const addPairDiff = (r1: number, r2: number, d: number) => {
    const pk = pairKey(r1, r2);
    let set = pairDiffs.get(pk);
    if (!set) {
      set = new Set<number>();
      pairDiffs.set(pk, set);
    }
    set.add(d);
  };
  addPairDiff(0, mid, ((-sWrap % z) + z) % z);
  addPairDiff(0, mb - 1, 0);
  addPairDiff(mid, mb - 1, sWrap % z);
  for (let j = 1; j < mb; j++) {
    addPairDiff(j - 1, j, 0);
  }

  const colsOrder = Array.from({ length: kb }, (_, i) => i).sort(
    (a, b) => colWeights[b] - colWeights[a],
  );

  for (const c of colsOrder) {
    const w = colWeights[c];
    const avail = Array.from({ length: mb }, (_, i) => i);
    for (let i = avail.length - 1; i > 0; i--) {
      const j = rng.randbelow(i + 1);
      const tmp = avail[i];
      avail[i] = avail[j];
      avail[j] = tmp;
    }
    avail.sort((a, b) => rowDeg[a] - rowDeg[b]);
    const chosen = avail.slice(0, w).sort((a, b) => a - b);
    for (const r of chosen) {
      rowDeg[r] += 1;
    }

    for (const r of chosen) {
      let bestS = 0;
      let bestConf = 1e9;
      const trials = z <= 24 ? z : 24;
      for (let tIdx = 0; tIdx < trials; tIdx++) {
        const s = z <= 24 ? tIdx : rng.randbelow(z);
        let conf = 0;
        for (const pr of chosen) {
          if (pr < r && base[pr][c] >= 0) {
            const diff = (((s - base[pr][c]) % z) + z) % z;
            const dSet = pairDiffs.get(pairKey(pr, r));
            if (dSet && dSet.has(diff)) conf += 10;
          }
        }
        if (conf < bestConf) {
          bestConf = conf;
          bestS = s;
          if (conf === 0) break;
        }
      }
      base[r][c] = bestS;
      for (const pr of chosen) {
        if (pr < r && base[pr][c] >= 0) {
          const diff = (((bestS - base[pr][c]) % z) + z) % z;
          addPairDiff(pr, r, diff);
        }
      }
    }
  }

  const nQc = (kb + mb) * z;
  const mQc = mb * z;
  const p0 = kb * z;

  const chkCounts = new Int32Array(mQc);
  for (let r = 0; r < mb; r++) {
    let blkCnt = 2; // H_p axial
    for (let c = 0; c < kb; c++) {
      if (base[r][c] >= 0) blkCnt++;
    }
    if (r === mid) blkCnt++;
    const r0 = r * z;
    for (let i = 0; i < z; i++) {
      chkCounts[r0 + i] = blkCnt;
    }
  }

  const chkStart = new Int32Array(mQc + 1);
  let nEdges = 0;
  for (let r = 0; r < mQc; r++) {
    chkStart[r] = nEdges;
    nEdges += chkCounts[r];
  }
  chkStart[mQc] = nEdges;

  const eVar = new Int32Array(nEdges);
  const varCounts = new Int32Array(nQc);
  for (let r = 0; r < mb; r++) {
    const r0 = r * z;
    for (let i = 0; i < z; i++) {
      let pos = chkStart[r0 + i];
      for (let c = 0; c < kb; c++) {
        const s = base[r][c];
        if (s >= 0) {
          const v = c * z + ((i + s) % z);
          eVar[pos++] = v;
          varCounts[v]++;
        }
      }
      if (r === 0) {
        const v1 = p0 + ((i + sWrap) % z);
        const v2 = p0 + z + i;
        eVar[pos++] = v1;
        eVar[pos++] = v2;
        varCounts[v1]++;
        varCounts[v2]++;
      } else if (r === mb - 1) {
        const v1 = p0 + ((i + sWrap) % z);
        const v2 = p0 + (mb - 1) * z + i;
        eVar[pos++] = v1;
        eVar[pos++] = v2;
        varCounts[v1]++;
        varCounts[v2]++;
      } else {
        const v1 = p0 + r * z + i;
        const v2 = p0 + (r + 1) * z + i;
        eVar[pos++] = v1;
        eVar[pos++] = v2;
        varCounts[v1]++;
        varCounts[v2]++;
        if (r === mid) {
          const v3 = p0 + i;
          eVar[pos++] = v3;
          varCounts[v3]++;
        }
      }
    }
  }

  const varStart = new Int32Array(nQc + 1);
  let vTot = 0;
  for (let v = 0; v < nQc; v++) {
    varStart[v] = vTot;
    vTot += varCounts[v];
  }
  varStart[nQc] = vTot;

  const vCur = new Int32Array(varStart);
  const vEdgeIdx = new Int32Array(nEdges);
  for (let e = 0; e < nEdges; e++) {
    const v = eVar[e];
    vEdgeIdx[vCur[v]++] = e;
  }

  const txToQc = new Int32Array(spec.totalBits);
  for (let i = 0; i < kBits; i++) txToQc[i] = i;
  for (let i = 0; i < mBits; i++) txToQc[kBits + i] = p0 + i;

  const code: QCLDPCCode = {
    spec,
    mb,
    kb,
    z,
    shorten,
    punct,
    mid,
    sWrap,
    base,
    nQc,
    mQc,
    nEdges,
    chkStart,
    eVar,
    varStart,
    vEdgeIdx,
    txToQc,
  };
  QC_CODE_CACHE.set(key, code);
  return code;
}

export function ldpcEncodeCodewords(
  data: Uint8Array,
  version: number,
  ecLevelInput: ECLevel | string,
): Uint8Array {
  const code = getQcLdpcCode(version, ecLevelInput);
  const { spec, mb, kb, z, mid, sWrap, base } = code;
  if (data.length !== spec.dataBytes) {
    throw new Error(`Expected ${spec.dataBytes} data bytes, got ${data.length}`);
  }

  const crc = computeCrcBytes(data, spec.crcBytes);
  const uFull = new Uint8Array(kb * z);
  let bitPos = 0;
  for (let i = 0; i < data.length; i++) {
    const b = data[i];
    for (let k = 7; k >= 0; k--) {
      uFull[bitPos++] = (b >> k) & 1;
    }
  }
  for (let i = 0; i < crc.length; i++) {
    const b = crc[i];
    for (let k = 7; k >= 0; k--) {
      uFull[bitPos++] = (b >> k) & 1;
    }
  }

  const t = new Uint8Array(mb * z);
  for (let r = 0; r < mb; r++) {
    const r0 = r * z;
    const rowShifts = base[r];
    for (let c = 0; c < kb; c++) {
      const s = rowShifts[c];
      if (s >= 0) {
        const c0 = c * z;
        for (let i = 0; i < z; i++) {
          t[r0 + i] ^= uFull[c0 + ((i + s) % z)];
        }
      }
    }
  }

  const p = new Uint8Array(mb * z);
  for (let i = 0; i < z; i++) {
    let sum = 0;
    for (let r = 0; r < mb; r++) sum ^= t[r * z + i];
    p[i] = sum;
  }
  for (let i = 0; i < z; i++) {
    p[z + i] = t[i] ^ p[(i + sWrap) % z];
  }
  for (let r = 2; r <= mid; r++) {
    const r0 = r * z;
    const prev = (r - 1) * z;
    for (let i = 0; i < z; i++) p[r0 + i] = t[prev + i] ^ p[prev + i];
  }
  {
    const cur = (mid + 1) * z;
    const prev = mid * z;
    for (let i = 0; i < z; i++) p[cur + i] = t[prev + i] ^ p[prev + i] ^ p[i];
  }
  for (let r = mid + 2; r < mb; r++) {
    const r0 = r * z;
    const prev = (r - 1) * z;
    for (let i = 0; i < z; i++) p[r0 + i] = t[prev + i] ^ p[prev + i];
  }

  const out = new Uint8Array(spec.totalBytes);
  out.set(data, 0);
  out.set(crc, spec.dataBytes);
  const mBytes = spec.mBits >>> 3;
  const pOffset = spec.dataBytes + spec.crcBytes;
  for (let byteIdx = 0; byteIdx < mBytes; byteIdx++) {
    let val = 0;
    const pBase = byteIdx * 8;
    for (let k = 0; k < 8; k++) {
      val = (val << 1) | p[pBase + k];
    }
    out[pOffset + byteIdx] = val;
  }
  return out;
}

function verifySyndromeAndCrc(
  app: Float64Array,
  code: QCLDPCCode,
  hbOut: Uint8Array,
): Uint8Array | null {
  for (let v = 0; v < code.nQc; v++) {
    hbOut[v] = app[v] < 0.0 ? 1 : 0;
  }
  for (let r = 0; r < code.mQc; r++) {
    let parity = 0;
    const s0 = code.chkStart[r];
    const s1 = code.chkStart[r + 1];
    for (let e = s0; e < s1; e++) {
      parity ^= hbOut[code.eVar[e]];
    }
    if (parity !== 0) return null;
  }

  const { dataBytes, crcBytes } = code.spec;
  const totalInfoBytes = dataBytes + crcBytes;
  const uBytes = new Uint8Array(totalInfoBytes);
  for (let bi = 0; bi < totalInfoBytes; bi++) {
    const b0 = bi * 8;
    uBytes[bi] =
      (hbOut[b0] << 7) |
      (hbOut[b0 + 1] << 6) |
      (hbOut[b0 + 2] << 5) |
      (hbOut[b0 + 3] << 4) |
      (hbOut[b0 + 4] << 3) |
      (hbOut[b0 + 5] << 2) |
      (hbOut[b0 + 6] << 1) |
      hbOut[b0 + 7];
  }
  const payload = uBytes.subarray(0, dataBytes);
  const rxCrc = uBytes.subarray(dataBytes, totalInfoBytes);
  const expCrc = computeCrcBytes(payload, crcBytes);
  for (let i = 0; i < crcBytes; i++) {
    if (rxCrc[i] !== expCrc[i]) return null;
  }
  return new Uint8Array(payload);
}

function runMinSumBp(
  LCh: Float64Array,
  msgC2V: Float64Array,
  app: Float64Array,
  code: QCLDPCCode,
  nIters: number,
  alpha = 0.72,
): Uint8Array | null {
  const { nQc, mQc, nEdges, chkStart, eVar, varStart, vEdgeIdx } = code;
  const kBits = code.spec.kBits;
  const kbZ = code.kb * code.z;
  const hb = new Uint8Array(nQc);
  const v2c = new Float64Array(nEdges);

  const recomputeApp = () => {
    for (let v = 0; v < nQc; v++) {
      let sum = LCh[v];
      const vs0 = varStart[v];
      const vs1 = varStart[v + 1];
      for (let j = vs0; j < vs1; j++) {
        sum += msgC2V[vEdgeIdx[j]];
      }
      app[v] = sum;
    }
    for (let v = kBits; v < kbZ; v++) app[v] = 60.0;
  };

  recomputeApp();

  for (let it = 0; it < nIters; it++) {
    const ok = verifySyndromeAndCrc(app, code, hb);
    if (ok !== null) return ok;

    for (let e = 0; e < nEdges; e++) {
      v2c[e] = app[eVar[e]] - msgC2V[e];
    }

    for (let r = 0; r < mQc; r++) {
      const s0 = chkStart[r];
      const s1 = chkStart[r + 1];
      let totSign = 1.0;
      let min1 = 1e9;
      let min2 = 1e9;
      let minIdx = s0;

      for (let e = s0; e < s1; e++) {
        const val = v2c[e];
        if (val < 0.0) totSign = -totSign;
        const absV = val < 0.0 ? -val : val;
        if (absV < min1) {
          min2 = min1;
          min1 = absV;
          minIdx = e;
        } else if (absV < min2) {
          min2 = absV;
        }
      }

      for (let e = s0; e < s1; e++) {
        const val = v2c[e];
        const edgeSign = val < 0.0 ? -1.0 : 1.0;
        const mag = alpha * (e === minIdx ? min2 : min1);
        let res = totSign * edgeSign * mag;
        if (res > 20.0) res = 20.0;
        else if (res < -20.0) res = -20.0;
        msgC2V[e] = res;
      }
    }

    recomputeApp();
  }

  return verifySyndromeAndCrc(app, code, hb);
}

function countUnsat(app: Float64Array, code: QCLDPCCode): number {
  const hb = new Uint8Array(code.nQc);
  for (let v = 0; v < code.nQc; v++) hb[v] = app[v] < 0.0 ? 1 : 0;
  let unsat = 0;
  for (let r = 0; r < code.mQc; r++) {
    let parity = 0;
    const s0 = code.chkStart[r];
    const s1 = code.chkStart[r + 1];
    for (let e = s0; e < s1; e++) parity ^= hb[code.eVar[e]];
    if (parity !== 0) unsat++;
  }
  return unsat;
}

function chaseRescue(
  LCh: Float64Array,
  app: Float64Array,
  code: QCLDPCCode,
  maxWeak: number,
  includeTriples: boolean,
): { readonly payload: Uint8Array; readonly txHb: Uint8Array } | null {
  if (countUnsat(app, code) > Math.max(24, Math.floor(0.15 * code.mQc))) {
    return null;
  }
  const nTx = code.txToQc.length;
  const kPick = Math.min(maxWeak, nTx);
  const bestIndices = new Int32Array(kPick);
  const bestAbs = new Float64Array(kPick);
  bestAbs.fill(Infinity);

  for (let i = 0; i < nTx; i++) {
    const absV = Math.abs(app[code.txToQc[i]]);
    if (absV < bestAbs[kPick - 1]) {
      let pos = kPick - 1;
      while (pos > 0 && absV < bestAbs[pos - 1]) {
        bestAbs[pos] = bestAbs[pos - 1];
        bestIndices[pos] = bestIndices[pos - 1];
        pos--;
      }
      bestAbs[pos] = absV;
      bestIndices[pos] = i;
    }
  }

  const patterns: number[][] = [];
  for (let i = 0; i < kPick; i++) patterns.push([i]);
  for (let i = 0; i < kPick; i++) {
    for (let j = i + 1; j < kPick; j++) patterns.push([i, j]);
  }
  if (includeTriples) {
    const tPick = Math.min(5, kPick);
    for (let i = 0; i < tPick; i++) {
      for (let j = i + 1; j < tPick; j++) {
        for (let k = j + 1; k < tPick; k++) patterns.push([i, j, k]);
      }
    }
  }

  const LTry = new Float64Array(code.nQc);
  const zeroMsg = new Float64Array(code.nEdges);
  const appTry = new Float64Array(code.nQc);

  for (const pat of patterns) {
    LTry.set(LCh);
    zeroMsg.fill(0);
    for (const wIdx of pat) {
      const qI = code.txToQc[bestIndices[wIdx]];
      LTry[qI] = app[qI] >= 0.0 ? -45.0 : 45.0;
    }
    const payload = runMinSumBp(LTry, zeroMsg, appTry, code, 12);
    if (payload !== null) {
      const txHb = new Uint8Array(nTx);
      for (let i = 0; i < nTx; i++) txHb[i] = appTry[code.txToQc[i]] < 0.0 ? 1 : 0;
      return { payload, txHb };
    }
  }
  return null;
}

const SIGN_K = CANONICAL_CMY.map(
  ([c, m, y]) => [0.5 - c, 0.5 - m, 0.5 - y] as const,
);

function demap8ColorLlr(
  logp8Tx: Float64Array,
  numPx: number,
  extBitLlr3: Float64Array,
  outChLlr: Float64Array,
  damping = 0.7,
): void {
  for (let px = 0; px < numPx; px++) {
    const pBase = px * 8;
    const b3 = px * 3;
    const e0 = damping * extBitLlr3[b3];
    const e1 = damping * extBitLlr3[b3 + 1];
    const e2 = damping * extBitLlr3[b3 + 2];

    let maxLp = -Infinity;
    const lp = [0, 0, 0, 0, 0, 0, 0, 0];
    for (let k = 0; k < 8; k++) {
      const sk = SIGN_K[k];
      const v = logp8Tx[pBase + k] + e0 * sk[0] + e1 * sk[1] + e2 * sk[2];
      lp[k] = v;
      if (v > maxLp) maxLp = v;
    }

    const probs = [0, 0, 0, 0, 0, 0, 0, 0];
    for (let k = 0; k < 8; k++) probs[k] = Math.exp(lp[k] - maxLp);

    for (let ch = 0; ch < 3; ch++) {
      let p0 = 1e-30;
      let p1 = 1e-30;
      for (let k = 0; k < 8; k++) {
        if (CANONICAL_CMY[k][ch] === 0) p0 += probs[k];
        else p1 += probs[k];
      }
      let l = Math.log(p0 / p1) - (ch === 0 ? e0 : ch === 1 ? e1 : e2);
      if (l > 25.0) l = 25.0;
      else if (l < -25.0) l = -25.0;
      outChLlr[b3 + ch] = l;
    }
  }
}

export function ldpcDecodeBicmId(
  logp8Tx: Float64Array,
  numPx: number,
  perm: Int32Array,
  version: number,
  ecLevelInput: ECLevel | string,
  hardInitTx: Uint8Array | null = null,
  deep = false,
): { readonly data: Uint8Array; readonly correctedErrors: number } {
  const code = getQcLdpcCode(version, ecLevelInput);
  const { spec, kb, z, nQc, nEdges, txToQc } = code;
  const nTx = spec.totalBits;
  const kBits = spec.kBits;
  const mBits = spec.mBits;
  const kbZ = kb * z;

  const extTx = new Float64Array(nTx);
  const extGrid = new Float64Array(numPx * 3);
  const chGrid = new Float64Array(numPx * 3);
  const msgC2V = new Float64Array(nEdges);
  const app = new Float64Array(nQc);
  const LCh = new Float64Array(nQc);
  for (let v = kBits; v < kbZ; v++) LCh[v] = 60.0;

  const outerRounds = deep ? 6 : 4;
  const innerIters = deep ? 18 : 14;
  let firstHard = hardInitTx;

  const countDiff = (appCur: Float64Array | null, txHb: Uint8Array | null): number => {
    if (!firstHard) return 0;
    let errs = 0;
    for (let i = 0; i < nTx; i++) {
      const bit = txHb ? txHb[i] : appCur![txToQc[i]] < 0.0 ? 1 : 0;
      if (bit !== firstHard[i]) errs++;
    }
    return errs;
  };

  for (let o = 0; o < outerRounds; o++) {
    extGrid.fill(0);
    for (let i = 0; i < nTx; i++) extGrid[perm[i]] = extTx[i];
    demap8ColorLlr(logp8Tx, numPx, extGrid, chGrid);

    if (firstHard === null && o === 0) {
      const fh = new Uint8Array(nTx);
      for (let i = 0; i < nTx; i++) fh[i] = chGrid[perm[i]] < 0.0 ? 1 : 0;
      firstHard = fh;
    }

    for (let i = 0; i < kBits; i++) LCh[i] = chGrid[perm[i]];
    for (let i = 0; i < mBits; i++) LCh[kbZ + i] = chGrid[perm[kBits + i]];

    const payload = runMinSumBp(LCh, msgC2V, app, code, innerIters);
    if (payload !== null) {
      return { data: payload, correctedErrors: countDiff(app, null) };
    }

    for (let i = 0; i < kBits; i++) {
      let ex = app[i] - LCh[i];
      if (ex > 15.0) ex = 15.0;
      else if (ex < -15.0) ex = -15.0;
      extTx[i] = ex;
    }
    for (let i = 0; i < mBits; i++) {
      let ex = app[kbZ + i] - LCh[kbZ + i];
      if (ex > 15.0) ex = 15.0;
      else if (ex < -15.0) ex = -15.0;
      extTx[kBits + i] = ex;
    }
  }

  const rescued = chaseRescue(LCh, app, code, deep ? 7 : 5, deep);
  if (rescued !== null) {
    return { data: rescued.payload, correctedErrors: countDiff(null, rescued.txHb) };
  }

  if (deep && kBits / nTx <= 0.62) {
    extGrid.fill(0);
    const chInit = new Float64Array(numPx * 3);
    demap8ColorLlr(logp8Tx, numPx, extGrid, chInit);
    const LE = new Float64Array(nQc);
    const appE = new Float64Array(nQc);
    const zeroMsg = new Float64Array(nEdges);

    for (const dropCh of [2, 0, 1]) {
      LE.fill(0);
      for (let v = kBits; v < kbZ; v++) LE[v] = 60.0;
      for (let i = 0; i < nTx; i++) {
        const slot = perm[i];
        const ch = slot % 3;
        const val = ch === dropCh ? 0.0 : chInit[slot];
        LE[txToQc[i]] = val;
      }
      zeroMsg.fill(0);
      const payloadE = runMinSumBp(LE, zeroMsg, appE, code, 28);
      if (payloadE !== null) {
        return { data: payloadE, correctedErrors: countDiff(appE, null) };
      }
      const rescuedE = chaseRescue(LE, appE, code, 5, false);
      if (rescuedE !== null) {
        return { data: rescuedE.payload, correctedErrors: countDiff(null, rescuedE.txHb) };
      }
    }
  }

  throw new LDPCDecodeError("QC-LDPC BICM-ID decoding failed (syndrome/CRC mismatch)");
}

export function ldpcDecodeBinary(
  rxTxBits: Uint8Array,
  txChannels: Uint8Array,
  version: number,
  ecLevelInput: ECLevel | string,
): { readonly data: Uint8Array; readonly correctedErrors: number } {
  const code = getQcLdpcCode(version, ecLevelInput);
  const { spec, kb, z, nQc, nEdges, txToQc } = code;
  const nTx = spec.totalBits;
  const kBits = spec.kBits;
  const kbZ = kb * z;
  if (rxTxBits.length !== nTx) {
    throw new Error(`Expected ${nTx} bits, got ${rxTxBits.length}`);
  }

  const LCh = new Float64Array(nQc);
  for (let v = kBits; v < kbZ; v++) LCh[v] = 60.0;
  for (let i = 0; i < nTx; i++) {
    LCh[txToQc[i]] = rxTxBits[i] === 0 ? 2.2 : -2.2;
  }

  const msgC2V = new Float64Array(nEdges);
  const app = new Float64Array(nQc);
  const countBinaryDiff = (appCur: Float64Array | null, txHb: Uint8Array | null): number => {
    let errs = 0;
    for (let i = 0; i < nTx; i++) {
      const bit = txHb ? txHb[i] : appCur![txToQc[i]] < 0.0 ? 1 : 0;
      if (bit !== rxTxBits[i]) errs++;
    }
    return errs;
  };

  const payload = runMinSumBp(LCh, msgC2V, app, code, 42);
  if (payload !== null) {
    return { data: payload, correctedErrors: countBinaryDiff(app, null) };
  }

  const rescued = chaseRescue(LCh, app, code, 5, true);
  if (rescued !== null) {
    return { data: rescued.payload, correctedErrors: countBinaryDiff(null, rescued.txHb) };
  }

  const LE = new Float64Array(nQc);
  const appE = new Float64Array(nQc);
  for (const dropCh of [2, 0, 1]) {
    LE.fill(0);
    for (let v = kBits; v < kbZ; v++) LE[v] = 60.0;
    for (let i = 0; i < nTx; i++) {
      LE[txToQc[i]] = txChannels[i] === dropCh ? 0.0 : rxTxBits[i] === 0 ? 3.0 : -3.0;
    }
    msgC2V.fill(0);
    const payloadE = runMinSumBp(LE, msgC2V, appE, code, 42);
    if (payloadE !== null) {
      return { data: payloadE, correctedErrors: countBinaryDiff(appE, null) };
    }
    const rescuedE = chaseRescue(LE, appE, code, 5, false);
    if (rescuedE !== null) {
      return { data: rescuedE.payload, correctedErrors: countBinaryDiff(null, rescuedE.txHb) };
    }
  }

  throw new LDPCDecodeError("QC-LDPC binary decoding failed (syndrome/CRC mismatch)");
}
