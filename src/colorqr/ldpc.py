"""Systematic QC-LDPC with adaptive CRC, BICM-ID soft demapping, and Chase rescue."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import zlib
import numpy as np
from numpy.typing import NDArray

from colorqr.spec import CANONICAL_CMY, get_rs_spec
from colorqr.types import ECLevel, LDPCDecodeError

_CMY_FLOAT = CANONICAL_CMY.astype(np.float64)
_SIGN_K = 0.5 - _CMY_FLOAT  # +0.5 when bit==0, -0.5 when bit==1
_CH_MASK0 = [CANONICAL_CMY[:, ch] == 0 for ch in range(3)]


class SplitMix32:
    """Deterministic 32-bit PRNG matching TypeScript SplitMix32 bit-for-bit."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def next_u32(self) -> int:
        self.state = (self.state + 0x9E3779B9) & 0xFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        return (z ^ (z >> 16)) & 0xFFFFFFFF

    def randbelow(self, n: int) -> int:
        return (self.next_u32() * n) >> 32


def crc16_ccitt(data: bytes) -> bytes:
    """Compute big-endian 2-byte CRC-16/CCITT-FALSE."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc.to_bytes(2, "big")


def compute_crc_bytes(data: bytes, crc_bytes: int) -> bytes:
    """Compute adaptive CRC trailer (2 bytes for V1, 4 bytes CRC-32 for V2..40)."""
    if crc_bytes == 2:
        return crc16_ccitt(data)
    if crc_bytes == 4:
        return (zlib.crc32(data) & 0xFFFFFFFF).to_bytes(4, "big")
    raise ValueError(f"Unsupported CRC byte length: {crc_bytes}")


@dataclass(frozen=True)
class LDPCSpec:
    """QC-LDPC block and adaptive CRC configuration for (version, ec_level)."""

    version: int
    ec_level: ECLevel
    data_bytes: int
    ec_bytes: int
    crc_bytes: int
    k_bits: int
    m_bits: int

    @property
    def total_bytes(self) -> int:
        return self.data_bytes + self.ec_bytes

    @property
    def total_bits(self) -> int:
        return self.k_bits + self.m_bits


@lru_cache(maxsize=160)
def get_ldpc_spec(version: int, ec_level: ECLevel | str) -> LDPCSpec:
    """Return constant-capacity LDPCSpec matching _STD_RS_TABLE totals."""
    ec = ECLevel.parse(ec_level)
    rs_spec = get_rs_spec(version, ec)
    crc_bytes = 2 if version == 1 else 4
    data_bytes = rs_spec.total_data_codewords
    ec_bytes = rs_spec.total_ec_codewords
    return LDPCSpec(
        version=version,
        ec_level=ec,
        data_bytes=data_bytes,
        ec_bytes=ec_bytes,
        crc_bytes=crc_bytes,
        k_bits=(data_bytes + crc_bytes) * 8,
        m_bits=(ec_bytes - crc_bytes) * 8,
    )


@dataclass(frozen=True)
class QCLDPCCode:
    """Prebuilt deterministic irregular QC-LDPC graph and vectorized BP indices."""

    spec: LDPCSpec
    mb: int
    kb: int
    z: int
    shorten: int
    punct: int
    mid: int
    s_wrap: int
    base: tuple[tuple[int, ...], ...]
    n_qc: int
    m_qc: int
    max_dc: int
    e_chk: NDArray[np.int32]
    e_var: NDArray[np.int32]
    chk_slot_valid: NDArray[np.bool_]
    chk_var_mat: NDArray[np.int32]
    e_to_slot: NDArray[np.int32]
    tx_to_qc: NDArray[np.int32]


@lru_cache(maxsize=160)
def get_qc_ldpc_code(version: int, ec_level: ECLevel | str) -> QCLDPCCode:
    """Construct and cache deterministic QC-LDPC parity-check graph for (version, ec_level)."""
    spec = get_ldpc_spec(version, ec_level)
    k_bits = spec.k_bits
    m_bits = spec.m_bits

    best: tuple[int, int, int, int] | None = None
    for cand_mb in range(8, 25):
        cand_z = (m_bits + cand_mb - 1) // cand_mb
        if cand_z < 14 and cand_mb > 8:
            continue
        cand_punct = cand_mb * cand_z - m_bits
        cand_kb = (k_bits + cand_z - 1) // cand_z
        pen_kb = 500 if cand_kb < 8 else 0
        score = cand_punct * 100 + pen_kb + abs(cand_mb - 14)
        if best is None or score < best[0]:
            best = (score, cand_mb, cand_z, cand_punct)

    assert best is not None
    _, mb, z, punct = best
    kb = (k_bits + z - 1) // z
    shorten = kb * z - k_bits
    rate = k_bits / float(k_bits + m_bits)
    mid = mb // 2
    s_wrap = 1 % z

    rng = SplitMix32((0x51434C44 ^ (kb << 16) ^ (mb << 8) ^ z) & 0xFFFFFFFF)
    max_dv = min(mb - 1, 8 if rate < 0.5 else (6 if rate < 0.65 else 5))
    col_weights: list[int] = []
    for c in range(kb):
        u = (c + 0.5) / float(kb)
        if rate >= 0.7:
            w = 3 if u < 0.65 else (4 if u < 0.9 else min(5, max_dv))
        elif rate >= 0.5:
            w = 3 if u < 0.50 else (4 if u < 0.80 else min(6, max_dv))
        else:
            w = 3 if u < 0.40 else (4 if u < 0.70 else (5 if u < 0.88 else max_dv))
        col_weights.append(min(w, mb))

    base = [[-1] * kb for _ in range(mb)]
    row_deg = [2] * mb
    row_deg[mid] += 1

    pair_diffs: dict[tuple[int, int], set[int]] = {
        (0, mid): {(-s_wrap) % z},
        (0, mb - 1): {0},
        (mid, mb - 1): {s_wrap % z},
    }
    for j in range(1, mb):
        pair_diffs.setdefault((j - 1, j), set()).add(0)

    cols_order = sorted(range(kb), key=lambda c: -col_weights[c])
    for c in cols_order:
        w = col_weights[c]
        avail = list(range(mb))
        for i in range(len(avail) - 1, 0, -1):
            j = rng.randbelow(i + 1)
            avail[i], avail[j] = avail[j], avail[i]
        avail.sort(key=lambda r: row_deg[r])
        chosen = sorted(avail[:w])
        for r in chosen:
            row_deg[r] += 1

        for r in chosen:
            best_s = 0
            best_conf = 10**9
            trials = z if z <= 24 else 24
            for t_i in range(trials):
                s = t_i if z <= 24 else rng.randbelow(z)
                conf = 0
                for pr in chosen:
                    if pr < r and base[pr][c] >= 0:
                        diff = (s - base[pr][c]) % z
                        if diff in pair_diffs.get((pr, r), ()):
                            conf += 10
                if conf < best_conf:
                    best_conf = conf
                    best_s = s
                    if conf == 0:
                        break
            base[r][c] = best_s
            for pr in chosen:
                if pr < r and base[pr][c] >= 0:
                    diff = (best_s - base[pr][c]) % z
                    pair_diffs.setdefault((pr, r), set()).add(diff)

    n_qc = (kb + mb) * z
    m_qc = mb * z
    i_arr = np.arange(z, dtype=np.int32)
    e_chk_parts: list[NDArray[np.int32]] = []
    e_var_parts: list[NDArray[np.int32]] = []

    p0 = kb * z
    for r in range(mb):
        r_vec = r * z + i_arr
        for c in range(kb):
            s = base[r][c]
            if s >= 0:
                c0 = c * z
                e_chk_parts.append(r_vec)
                e_var_parts.append(c0 + ((i_arr + s) % z))
        # Dual-diagonal H_p
        if r == 0:
            e_chk_parts.append(r_vec)
            e_var_parts.append(p0 + ((i_arr + s_wrap) % z))
            e_chk_parts.append(r_vec)
            e_var_parts.append(p0 + z + i_arr)
        elif r == mb - 1:
            e_chk_parts.append(r_vec)
            e_var_parts.append(p0 + ((i_arr + s_wrap) % z))
            e_chk_parts.append(r_vec)
            e_var_parts.append(p0 + (mb - 1) * z + i_arr)
        else:
            e_chk_parts.append(r_vec)
            e_var_parts.append(p0 + r * z + i_arr)
            e_chk_parts.append(r_vec)
            e_var_parts.append(p0 + (r + 1) * z + i_arr)
            if r == mid:
                e_chk_parts.append(r_vec)
                e_var_parts.append(p0 + i_arr)

    e_chk = np.concatenate(e_chk_parts)
    e_var = np.concatenate(e_var_parts)
    order_c = np.argsort(e_chk, kind="stable")
    e_chk = e_chk[order_c]
    e_var = e_var[order_c]

    chk_counts = np.bincount(e_chk, minlength=m_qc)
    max_dc = int(chk_counts.max())
    chk_slot_valid = np.zeros((m_qc, max_dc), dtype=np.bool_)
    chk_var_mat = np.zeros((m_qc, max_dc), dtype=np.int32)
    e_to_slot = np.empty(e_chk.size, dtype=np.int32)

    cur = np.zeros(m_qc, dtype=np.int32)
    e_chk_list = e_chk.tolist()
    e_var_list = e_var.tolist()
    for idx in range(e_chk.size):
        r_idx = e_chk_list[idx]
        slot = cur[r_idx]
        chk_slot_valid[r_idx, slot] = True
        chk_var_mat[r_idx, slot] = e_var_list[idx]
        e_to_slot[idx] = r_idx * max_dc + slot
        cur[r_idx] = slot + 1

    tx_to_qc = np.concatenate(
        [
            np.arange(k_bits, dtype=np.int32),
            np.arange(p0, p0 + m_bits, dtype=np.int32),
        ]
    )

    return QCLDPCCode(
        spec=spec,
        mb=mb,
        kb=kb,
        z=z,
        shorten=shorten,
        punct=punct,
        mid=mid,
        s_wrap=s_wrap,
        base=tuple(tuple(row) for row in base),
        n_qc=n_qc,
        m_qc=m_qc,
        max_dc=max_dc,
        e_chk=e_chk,
        e_var=e_var,
        chk_slot_valid=chk_slot_valid,
        chk_var_mat=chk_var_mat,
        e_to_slot=e_to_slot,
        tx_to_qc=tx_to_qc,
    )


def ldpc_encode_codewords(
    data: bytes, version: int, ec_level: ECLevel | str
) -> bytes:
    """Append adaptive CRC and compute exact O(N) systematic QC-LDPC codewords."""
    code = get_qc_ldpc_code(version, ec_level)
    spec = code.spec
    if len(data) != spec.data_bytes:
        raise ValueError(f"Expected {spec.data_bytes} data bytes, got {len(data)}")

    crc = compute_crc_bytes(data, spec.crc_bytes)
    info_with_crc = data + crc
    u_bits = np.unpackbits(np.frombuffer(info_with_crc, dtype=np.uint8), bitorder="big")

    u_full = np.zeros(code.kb * code.z, dtype=np.uint8)
    u_full[: spec.k_bits] = u_bits

    t = np.zeros((code.mb, code.z), dtype=np.uint8)
    for r in range(code.mb):
        acc = np.zeros(code.z, dtype=np.uint8)
        row_shifts = code.base[r]
        for c in range(code.kb):
            s = row_shifts[c]
            if s >= 0:
                block = u_full[c * code.z : (c + 1) * code.z]
                acc ^= np.roll(block, -s) if s else block
        t[r] = acc

    p = np.zeros((code.mb, code.z), dtype=np.uint8)
    p[0] = np.bitwise_xor.reduce(t, axis=0)
    p[1] = t[0] ^ (np.roll(p[0], -code.s_wrap) if code.s_wrap else p[0])
    for r in range(2, code.mid + 1):
        p[r] = t[r - 1] ^ p[r - 1]
    p[code.mid + 1] = t[code.mid] ^ p[code.mid] ^ p[0]
    for r in range(code.mid + 2, code.mb):
        p[r] = t[r - 1] ^ p[r - 1]

    tx_bits = np.concatenate([u_bits, p.reshape(-1)[: spec.m_bits]])
    return np.packbits(tx_bits, bitorder="big").tobytes()


def _verify_syndrome_and_crc(
    app: NDArray[np.float64],
    code: QCLDPCCode,
) -> tuple[bytes | None, NDArray[np.uint8] | None]:
    hb = (app < 0.0).astype(np.uint8)
    parities = np.sum(hb[code.chk_var_mat] & code.chk_slot_valid, axis=1) & 1
    if np.any(parities != 0):
        return None, None
    u_bytes = np.packbits(hb[: code.spec.k_bits], bitorder="big").tobytes()
    d_len = code.spec.data_bytes
    payload = u_bytes[:d_len]
    rx_crc = u_bytes[d_len:]
    if rx_crc != compute_crc_bytes(payload, code.spec.crc_bytes):
        return None, None
    return payload, hb[code.tx_to_qc]


def _run_min_sum_bp(
    L_ch: NDArray[np.float64],
    msg_c2v_init: NDArray[np.float64],
    code: QCLDPCCode,
    n_iters: int,
    alpha: float = 0.72,
) -> tuple[bytes | None, NDArray[np.uint8] | None, NDArray[np.float64], NDArray[np.float64]]:
    k_bits = code.spec.k_bits
    kb_z = code.kb * code.z
    m_qc = code.m_qc
    max_dc = code.max_dc
    e_var = code.e_var
    e_to_slot = code.e_to_slot
    chk_slot_valid = code.chk_slot_valid
    n_qc = code.n_qc

    msg_c2v = msg_c2v_init.copy()
    app = L_ch + np.bincount(e_var, weights=msg_c2v, minlength=n_qc)
    app[k_bits:kb_z] = 60.0

    rows_idx = np.arange(m_qc)
    col_range = np.arange(max_dc)[None, :]

    for _ in range(n_iters):
        payload, tx_hb = _verify_syndrome_and_crc(app, code)
        if payload is not None:
            return payload, tx_hb, app, msg_c2v

        v2c = app[e_var] - msg_c2v
        mat = np.full((m_qc, max_dc), 1e9, dtype=np.float64)
        mat.ravel()[e_to_slot] = v2c

        signs = np.where(mat < 0.0, -1.0, 1.0)
        signs[~chk_slot_valid] = 1.0
        tot_sign = np.prod(signs, axis=1, keepdims=True)

        abs_m = np.abs(mat)
        idx1 = np.argmin(abs_m, axis=1)
        min1 = abs_m[rows_idx, idx1]
        abs_m[rows_idx, idx1] = 1e9
        min2 = np.min(abs_m, axis=1)
        res_mag = np.where(col_range == idx1[:, None], min2[:, None], min1[:, None])

        new_mat = alpha * tot_sign * signs * res_mag
        msg_c2v = np.clip(new_mat.ravel()[e_to_slot], -20.0, 20.0)
        app = L_ch + np.bincount(e_var, weights=msg_c2v, minlength=n_qc)
        app[k_bits:kb_z] = 60.0

    payload, tx_hb = _verify_syndrome_and_crc(app, code)
    return payload, tx_hb, app, msg_c2v


def _count_unsat(app: NDArray[np.float64], code: QCLDPCCode) -> int:
    hb = (app < 0.0).astype(np.uint8)
    parities = np.sum(hb[code.chk_var_mat] & code.chk_slot_valid, axis=1) & 1
    return int(np.count_nonzero(parities))


def _chase_rescue(
    L_ch: NDArray[np.float64],
    app: NDArray[np.float64],
    code: QCLDPCCode,
    *,
    max_weak: int,
    include_triples: bool,
) -> tuple[bytes | None, NDArray[np.uint8] | None]:
    if _count_unsat(app, code) > max(24, int(0.15 * code.m_qc)):
        return None, None
    app_tx = app[code.tx_to_qc]
    k_pick = min(max_weak, app_tx.size)
    weak_order = np.argsort(np.abs(app_tx))[:k_pick]
    zero_msg = np.zeros(code.e_chk.size, dtype=np.float64)

    patterns: list[tuple[int, ...]] = [(i,) for i in range(k_pick)]
    patterns.extend((i, j) for i in range(k_pick) for j in range(i + 1, k_pick))
    if include_triples:
        t_pick = min(5, k_pick)
        patterns.extend(
            (i, j, k)
            for i in range(t_pick)
            for j in range(i + 1, t_pick)
            for k in range(j + 1, t_pick)
        )

    for pat in patterns:
        L_try = L_ch.copy()
        for w_idx in pat:
            q_i = int(code.tx_to_qc[weak_order[w_idx]])
            L_try[q_i] = -45.0 if app[q_i] >= 0.0 else 45.0
        payload, tx_hb, _, _ = _run_min_sum_bp(L_try, zero_msg, code, n_iters=12)
        if payload is not None:
            return payload, tx_hb
    return None, None


def _demap_8color_llr(
    logp8_tx: NDArray[np.float64],
    ext_bit_llr_3: NDArray[np.float64],
    damping: float = 0.7,
) -> NDArray[np.float64]:
    """Compute extrinsic-subtracted channel bit LLRs from 8-color pixel log-likelihoods."""
    lp = logp8_tx + (damping * ext_bit_llr_3) @ _SIGN_K.T
    lp -= np.max(lp, axis=1, keepdims=True)
    probs = np.exp(lp)

    num_px = logp8_tx.shape[0]
    out = np.empty((num_px, 3), dtype=np.float64)
    for ch in range(3):
        is0 = _CH_MASK0[ch]
        p0 = np.sum(probs[:, is0], axis=1) + 1e-30
        p1 = np.sum(probs[:, ~is0], axis=1) + 1e-30
        out[:, ch] = np.log(p0 / p1) - damping * ext_bit_llr_3[:, ch]
    return np.clip(out, -25.0, 25.0)


def ldpc_decode_bicm_id(
    logp8_tx: NDArray[np.float64],
    perm: NDArray[np.intp],
    version: int,
    ec_level: ECLevel | str,
    hard_init_tx: NDArray[np.uint8] | None = None,
    *,
    deep: bool = False,
) -> tuple[bytes, int]:
    """Decode transmitted bits via BICM-ID soft 8-color demapping + QC-LDPC + Chase rescue."""
    code = get_qc_ldpc_code(version, ec_level)
    spec = code.spec
    num_px = logp8_tx.shape[0]
    n_tx = spec.total_bits
    if perm.size != n_tx or num_px * 3 < n_tx:
        raise ValueError(f"Mismatch between logp8_tx ({num_px} px) and perm ({perm.size})")

    ext_tx = np.zeros(n_tx, dtype=np.float64)
    msg_c2v = np.zeros(code.e_chk.size, dtype=np.float64)
    L_ch = np.zeros(code.n_qc, dtype=np.float64)
    L_ch[spec.k_bits : code.kb * code.z] = 60.0

    outer_rounds = 6 if deep else 4
    inner_iters = 18 if deep else 14
    kb_z = code.kb * code.z
    k_bits = spec.k_bits
    m_bits = spec.m_bits

    app = L_ch.copy()
    first_hard = hard_init_tx

    for o in range(outer_rounds):
        ext_grid = np.zeros(num_px * 3, dtype=np.float64)
        ext_grid[perm] = ext_tx
        ch_tx = _demap_8color_llr(logp8_tx, ext_grid.reshape(num_px, 3)).reshape(-1)[perm]
        if first_hard is None and o == 0:
            first_hard = (ch_tx < 0.0).astype(np.uint8)

        L_ch[:k_bits] = ch_tx[:k_bits]
        L_ch[kb_z : kb_z + m_bits] = ch_tx[k_bits:]

        payload, tx_hb, app, msg_c2v = _run_min_sum_bp(L_ch, msg_c2v, code, n_iters=inner_iters)
        if payload is not None and tx_hb is not None:
            errs = int(np.count_nonzero(tx_hb != first_hard)) if first_hard is not None else 0
            return payload, errs

        ext_qc = app - L_ch
        ext_tx = np.clip(
            np.concatenate([ext_qc[:k_bits], ext_qc[kb_z : kb_z + m_bits]]),
            -15.0,
            15.0,
        )

    payload, tx_hb = _chase_rescue(
        L_ch, app, code, max_weak=7 if deep else 5, include_triples=deep
    )
    if payload is not None and tx_hb is not None:
        errs = int(np.count_nonzero(tx_hb != first_hard)) if first_hard is not None else 0
        return payload, errs

    if deep and (k_bits / float(n_tx)) <= 0.62:
        # Extreme single-channel optical wipeout sweep (Y, C, M treated as erased in turn)
        ch_init = _demap_8color_llr(logp8_tx, np.zeros((num_px, 3), dtype=np.float64))
        zero_msg = np.zeros(code.e_chk.size, dtype=np.float64)
        for drop_ch in (2, 0, 1):
            ch_e = ch_init.copy()
            ch_e[:, drop_ch] = 0.0
            e_tx = ch_e.reshape(-1)[perm]
            L_e = np.zeros(code.n_qc, dtype=np.float64)
            L_e[:k_bits] = e_tx[:k_bits]
            L_e[kb_z : kb_z + m_bits] = e_tx[k_bits:]
            L_e[k_bits:kb_z] = 60.0
            payload_e, tx_hb_e, app_e, _ = _run_min_sum_bp(L_e, zero_msg, code, n_iters=28)
            if payload_e is not None and tx_hb_e is not None:
                errs = int(np.count_nonzero(tx_hb_e != first_hard)) if first_hard is not None else 0
                return payload_e, errs
            payload_c, tx_hb_c = _chase_rescue(L_e, app_e, code, max_weak=5, include_triples=False)
            if payload_c is not None and tx_hb_c is not None:
                errs = int(np.count_nonzero(tx_hb_c != first_hard)) if first_hard is not None else 0
                return payload_c, errs

    raise LDPCDecodeError("QC-LDPC BICM-ID decoding failed (syndrome/CRC mismatch)")


def ldpc_decode_binary(
    rx_tx_bits: NDArray[np.uint8],
    tx_channels: NDArray[np.uint8],
    version: int,
    ec_level: ECLevel | str,
) -> tuple[bytes, int]:
    """Stage 1 decoder for hard {0, 1} CMY bits with single-channel erasure fallback."""
    code = get_qc_ldpc_code(version, ec_level)
    spec = code.spec
    if rx_tx_bits.size != spec.total_bits:
        raise ValueError(f"Expected {spec.total_bits} bits, got {rx_tx_bits.size}")

    kb_z = code.kb * code.z
    k_bits = spec.k_bits
    m_bits = spec.m_bits

    llr_base = np.where(rx_tx_bits == 0, 2.2, -2.2)
    L_ch = np.zeros(code.n_qc, dtype=np.float64)
    L_ch[:k_bits] = llr_base[:k_bits]
    L_ch[kb_z : kb_z + m_bits] = llr_base[k_bits:]
    L_ch[k_bits:kb_z] = 60.0

    zero_msg = np.zeros(code.e_chk.size, dtype=np.float64)
    payload, tx_hb, app, _ = _run_min_sum_bp(L_ch, zero_msg, code, n_iters=42)
    if payload is not None and tx_hb is not None:
        return payload, int(np.count_nonzero(tx_hb != rx_tx_bits))

    payload, tx_hb = _chase_rescue(L_ch, app, code, max_weak=5, include_triples=True)
    if payload is not None and tx_hb is not None:
        return payload, int(np.count_nonzero(tx_hb != rx_tx_bits))

    # Single-channel wipeout fallback (erase Y, C, M in turn)
    for drop_ch in (2, 0, 1):
        w_llr = np.where(tx_channels == drop_ch, 0.0, np.where(rx_tx_bits == 0, 3.0, -3.0))
        L_e = np.zeros(code.n_qc, dtype=np.float64)
        L_e[:k_bits] = w_llr[:k_bits]
        L_e[kb_z : kb_z + m_bits] = w_llr[k_bits:]
        L_e[k_bits:kb_z] = 60.0
        payload_e, tx_hb_e, app_e, _ = _run_min_sum_bp(L_e, zero_msg, code, n_iters=42)
        if payload_e is not None and tx_hb_e is not None:
            return payload_e, int(np.count_nonzero(tx_hb_e != rx_tx_bits))
        payload_c, tx_hb_c = _chase_rescue(L_e, app_e, code, max_weak=5, include_triples=False)
        if payload_c is not None and tx_hb_c is not None:
            return payload_c, int(np.count_nonzero(tx_hb_c != rx_tx_bits))

    raise LDPCDecodeError("QC-LDPC binary decoding failed (syndrome/CRC mismatch)")
