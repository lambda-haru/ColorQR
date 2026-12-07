"""Tests for GF(2^8) Reed-Solomon codec and 3-channel unified block interleaving."""

import random
import pytest

from colorqr.rs import (
    rs_decode_block,
    rs_deinterleave_and_decode,
    rs_encode_and_interleave,
    rs_encode_block,
)
from colorqr.spec import get_rs_spec
from colorqr.types import ECLevel, ReedSolomonError


@pytest.mark.parametrize("n_data,n_ec", [(9, 17), (19, 7), (43, 24), (122, 30), (223, 32)])
def test_rs_block_roundtrip_up_to_max_errors(n_data: int, n_ec: int) -> None:
    rng = random.Random(1000 + n_data + n_ec)
    max_t = n_ec // 2
    data = bytes(rng.randrange(256) for _ in range(n_data))
    ec = rs_encode_block(data, n_ec)
    assert len(ec) == n_ec

    for n_err in (0, 1, max_t // 2, max_t):
        cw = bytearray(data + ec)
        for pos in rng.sample(range(len(cw)), n_err):
            cw[pos] ^= rng.randint(1, 255)
        decoded, corrected = rs_decode_block(bytes(cw), n_ec)
        assert decoded == data
        assert corrected == n_err


def test_rs_block_beyond_capacity_raises() -> None:
    rng = random.Random(77)
    n_data, n_ec = 19, 7  # max_t = 3
    data = bytes(rng.randrange(256) for _ in range(n_data))
    cw = bytearray(data + rs_encode_block(data, n_ec))
    # Inject 5 errors (> t=3)
    for pos in rng.sample(range(len(cw)), 5):
        cw[pos] ^= rng.randint(1, 255)
    with pytest.raises(ReedSolomonError):
        rs_decode_block(bytes(cw), n_ec)


@pytest.mark.parametrize(
    "version,ec_level",
    [
        (1, ECLevel.L),
        (5, ECLevel.Q),
        (7, ECLevel.H),
        (15, ECLevel.M),
        (40, ECLevel.L),
        (40, ECLevel.H),
    ],
)
def test_rs_3x_interleave_roundtrip_with_errors(version: int, ec_level: ECLevel) -> None:
    spec = get_rs_spec(version, ec_level)
    rng = random.Random(version * 10 + len(ec_level.value))
    data = bytes(rng.randrange(256) for _ in range(spec.total_data_codewords))
    codewords = bytearray(rs_encode_and_interleave(data, spec))
    assert len(codewords) == spec.total_codewords

    # Corrupt up to max_t bytes in EVERY block cleanly via round-robin stride
    max_t = spec.ec_per_block // 2
    stride = spec.total_blocks
    corrupted_count = 0
    for err_round in range(max_t):
        for blk in range(stride):
            idx = err_round * stride + blk
            codewords[idx] ^= rng.randint(1, 255)
            corrupted_count += 1

    decoded, corrected = rs_deinterleave_and_decode(bytes(codewords), spec)
    assert decoded == data
    assert corrected == corrupted_count
