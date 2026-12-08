"""Pure-Python GF(2^8) Reed-Solomon codec and ColorQR 3-channel block interleaver."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from colorqr.spec import RSSpec
from colorqr.types import ReedSolomonError

# Primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 = 0x11D
_PRIM = 0x11D

_GF_EXP: list[int] = [0] * 512
_GF_LOG: list[int] = [0] * 256


def _init_gf_tables() -> None:
    x = 1
    for i in range(255):
        _GF_EXP[i] = x
        _GF_LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _PRIM
    for i in range(255, 512):
        _GF_EXP[i] = _GF_EXP[i - 255]


_init_gf_tables()


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("Division by zero in GF(2^8)")
    if a == 0:
        return 0
    return _GF_EXP[(_GF_LOG[a] + 255 - _GF_LOG[b]) % 255]


def gf_pow(a: int, power: int) -> int:
    if a == 0:
        return 0 if power > 0 else 1
    return _GF_EXP[(_GF_LOG[a] * power) % 255]


def gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("Inverse of zero in GF(2^8)")
    return _GF_EXP[255 - _GF_LOG[a]]


def _poly_mul(p: list[int], q: list[int]) -> list[int]:
    """Multiply two polynomials (highest-degree-first)."""
    res = [0] * (len(p) + len(q) - 1)
    for i, pi in enumerate(p):
        if pi == 0:
            continue
        log_pi = _GF_LOG[pi]
        for j, qj in enumerate(q):
            if qj != 0:
                res[i + j] ^= _GF_EXP[log_pi + _GF_LOG[qj]]
    return res


def _poly_eval_desc(poly: list[int], x: int) -> int:
    """Evaluate highest-degree-first polynomial at x via Horner's rule."""
    acc = 0
    for coef in poly:
        acc = gf_mul(acc, x) ^ coef
    return acc


def _poly_eval_asc(poly: list[int], x: int) -> int:
    """Evaluate lowest-degree-first polynomial poly[0] + poly[1]*x + ... at x."""
    acc = 0
    for coef in reversed(poly):
        acc = gf_mul(acc, x) ^ coef
    return acc


@lru_cache(maxsize=64)
def rs_generator_poly(n_ec: int) -> tuple[int, ...]:
    """Return g(x) = prod_{i=0}^{n_ec-1} (x - alpha^i), highest-degree-first."""
    g = [1]
    for i in range(n_ec):
        g = _poly_mul(g, [1, _GF_EXP[i]])
    return tuple(g)


def rs_encode_block(data: bytes | bytearray, n_ec: int) -> bytes:
    """Compute n_ec Reed-Solomon parity bytes for a single data block."""
    if len(data) + n_ec > 255:
        raise ValueError(f"RS block size {len(data) + n_ec} exceeds 255")
    if n_ec == 0:
        return b""
    gen = rs_generator_poly(n_ec)
    rem = bytearray(data) + bytearray(n_ec)
    for i in range(len(data)):
        coef = rem[i]
        if coef != 0:
            log_coef = _GF_LOG[coef]
            for j in range(1, n_ec + 1):
                g_j = gen[j]
                if g_j != 0:
                    rem[i + j] ^= _GF_EXP[log_coef + _GF_LOG[g_j]]
    return bytes(rem[len(data) :])


def _calc_syndromes(cw: list[int], n_ec: int) -> list[int]:
    """Compute S_j = C(alpha^j) for j = 0 .. n_ec - 1."""
    return [_poly_eval_desc(cw, _GF_EXP[j]) for j in range(n_ec)]


def _berlekamp_massey(syndromes: list[int]) -> list[int]:
    """Find error locator polynomial Lambda(x) (ascending powers, Lambda[0] = 1)."""
    err_loc = [1]
    old_loc = [1]
    n_ec = len(syndromes)
    for i in range(n_ec):
        delta = syndromes[i]
        for j in range(1, len(err_loc)):
            delta ^= gf_mul(err_loc[j], syndromes[i - j])
        old_loc = [0] + old_loc
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = [gf_mul(c, delta) for c in old_loc]
                inv_delta = gf_inv(delta)
                old_loc = [gf_mul(c, inv_delta) for c in err_loc]
                err_loc = new_loc
            for j in range(len(old_loc)):
                if old_loc[j] != 0:
                    err_loc[j] ^= gf_mul(delta, old_loc[j])
    # Trim trailing zeros if any
    while len(err_loc) > 1 and err_loc[-1] == 0:
        err_loc.pop()
    return err_loc


def _find_error_powers(err_loc: list[int], cw_len: int) -> list[int]:
    """Chien search for powers p in 0..cw_len-1 where Lambda(alpha^-p) == 0."""
    num_errs = len(err_loc) - 1
    if num_errs == 0:
        return []
    powers: list[int] = []
    for p in range(cw_len):
        x_inv = _GF_EXP[255 - p] if p != 0 else 1
        if _poly_eval_asc(err_loc, x_inv) == 0:
            powers.append(p)
    if len(powers) != num_errs:
        raise ReedSolomonError(
            f"Chien search found {len(powers)} roots, expected {num_errs}"
        )
    return powers


def _forney_correct(
    cw: list[int], syndromes: list[int], err_loc: list[int], err_powers: list[int]
) -> None:
    """Compute and apply error magnitudes using Forney's formula (FCR b=0)."""
    n_ec = len(syndromes)
    # Omega(x) = (S(x) * Lambda(x)) mod x^n_ec (ascending powers)
    omega = [0] * n_ec
    for i in range(n_ec):
        s_i = syndromes[i]
        if s_i == 0:
            continue
        for j, l_j in enumerate(err_loc):
            if i + j < n_ec and l_j != 0:
                omega[i + j] ^= gf_mul(s_i, l_j)

    # Formal derivative Lambda'(x) in GF(2^m): odd powers become even-1
    deriv = [err_loc[j] for j in range(1, len(err_loc), 2)]
    # Evaluate Lambda'(x) as sum_{k=0} deriv[k] * x^(2k) = poly(x^2)

    cw_len = len(cw)
    for p in err_powers:
        x_pos = _GF_EXP[p]
        x_inv = _GF_EXP[255 - p] if p != 0 else 1
        x_inv_sq = gf_mul(x_inv, x_inv)
        denom = _poly_eval_asc(deriv, x_inv_sq)
        if denom == 0:
            raise ReedSolomonError("Forney denominator is zero")
        num = gf_mul(x_pos, _poly_eval_asc(omega, x_inv))
        magnitude = gf_div(num, denom)
        cw[cw_len - 1 - p] ^= magnitude


def rs_decode_block(codeword: bytes | bytearray, n_ec: int) -> tuple[bytes, int]:
    """Decode and error-correct a single RS codeword (data + ec).

    Returns:
        Tuple of (corrected_data_bytes, num_corrected_bytes).

    Raises:
        ReedSolomonError: If the block contains uncorrectable errors.
    """
    n = len(codeword)
    if n > 255:
        raise ValueError(f"RS codeword length {n} exceeds 255")
    if n < n_ec:
        raise ValueError(f"Codeword length {n} < n_ec {n_ec}")

    cw = list(codeword)
    syndromes = _calc_syndromes(cw, n_ec)
    if max(syndromes) == 0:
        return bytes(cw[: n - n_ec]), 0

    err_loc = _berlekamp_massey(syndromes)
    num_errs = len(err_loc) - 1
    if num_errs == 0 or num_errs * 2 > n_ec:
        raise ReedSolomonError(
            f"Too many errors to correct (located {num_errs}, capacity {n_ec // 2})"
        )

    err_powers = _find_error_powers(err_loc, n)
    _forney_correct(cw, syndromes, err_loc, err_powers)

    # Mandatory verification: all syndromes must vanish after correction
    verify_syndromes = _calc_syndromes(cw, n_ec)
    if max(verify_syndromes) != 0:
        raise ReedSolomonError("Post-correction syndrome verification failed")

    return bytes(cw[: n - n_ec]), num_errs


def rs_encode_and_interleave(data: bytes, spec: RSSpec) -> bytes:
    """Split data into 3x unified RS blocks, compute parity, and interleave."""
    if len(data) != spec.total_data_codewords:
        raise ValueError(
            f"Expected {spec.total_data_codewords} data codewords, got {len(data)}"
        )

    data_blocks: list[bytes] = []
    ec_blocks: list[bytes] = []
    offset = 0
    for _ in range(spec.g1_blocks):
        blk = data[offset : offset + spec.g1_data]
        offset += spec.g1_data
        data_blocks.append(blk)
        ec_blocks.append(rs_encode_block(blk, spec.ec_per_block))
    for _ in range(spec.g2_blocks):
        blk = data[offset : offset + spec.g2_data]
        offset += spec.g2_data
        data_blocks.append(blk)
        ec_blocks.append(rs_encode_block(blk, spec.ec_per_block))

    max_data_len = max(spec.g1_data, spec.g2_data)
    out = bytearray()
    for i in range(max_data_len):
        for blk in data_blocks:
            if i < len(blk):
                out.append(blk[i])
    for i in range(spec.ec_per_block):
        for ec_blk in ec_blocks:
            out.append(ec_blk[i])

    return bytes(out)


def _deinterleave_blocks(
    codewords: bytes, spec: RSSpec
) -> tuple[list[int], list[bytearray], list[bytearray]]:
    if len(codewords) != spec.total_codewords:
        raise ValueError(
            f"Expected {spec.total_codewords} total codewords, got {len(codewords)}"
        )

    block_lengths = [spec.g1_data] * spec.g1_blocks + [spec.g2_data] * spec.g2_blocks
    data_blocks: list[bytearray] = [bytearray() for _ in range(spec.total_blocks)]
    ec_blocks: list[bytearray] = [bytearray() for _ in range(spec.total_blocks)]

    max_data_len = max(spec.g1_data, spec.g2_data)
    pos = 0
    for i in range(max_data_len):
        for b_idx, b_len in enumerate(block_lengths):
            if i < b_len:
                data_blocks[b_idx].append(codewords[pos])
                pos += 1
    for _ in range(spec.ec_per_block):
        for b_idx in range(spec.total_blocks):
            ec_blocks[b_idx].append(codewords[pos])
            pos += 1
    return block_lengths, data_blocks, ec_blocks


def rs_deinterleave_and_decode(codewords: bytes, spec: RSSpec) -> tuple[bytes, int]:
    """Deinterleave 3x unified RS codewords, correct errors, and return (data, error_count)."""
    _, data_blocks, ec_blocks = _deinterleave_blocks(codewords, spec)

    decoded = bytearray()
    total_corrected = 0
    for d_blk, e_blk in zip(data_blocks, ec_blocks):
        corrected_blk, n_err = rs_decode_block(bytes(d_blk) + bytes(e_blk), spec.ec_per_block)
        decoded.extend(corrected_blk)
        total_corrected += n_err

    return bytes(decoded), total_corrected


def rs_deinterleave_and_decode_tolerant(
    codewords: bytes, spec: RSSpec
) -> tuple[bytes, NDArray[np.bool_], int, int]:
    """Deinterleave RS blocks and tolerate partial uncorrectable blocks via valid_mask."""
    block_lengths, data_blocks, ec_blocks = _deinterleave_blocks(codewords, spec)
    decoded = bytearray(spec.total_data_codewords)
    valid_mask = np.zeros(spec.total_data_codewords, dtype=np.bool_)

    out_pos = 0
    total_corrected = 0
    failed_blocks = 0
    for b_len, d_blk, e_blk in zip(block_lengths, data_blocks, ec_blocks):
        try:
            corrected_blk, n_err = rs_decode_block(
                bytes(d_blk) + bytes(e_blk), spec.ec_per_block
            )
            decoded[out_pos : out_pos + b_len] = corrected_blk
            valid_mask[out_pos : out_pos + b_len] = True
            total_corrected += n_err
        except ReedSolomonError:
            decoded[out_pos : out_pos + b_len] = d_blk
            failed_blocks += 1
        out_pos += b_len

    if failed_blocks == spec.total_blocks:
        raise ReedSolomonError("All Reed-Solomon blocks uncorrectable")

    return bytes(decoded), valid_mask, total_corrected, failed_blocks
