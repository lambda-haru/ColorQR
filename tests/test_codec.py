"""End-to-end codec tests across versions, EC levels, per-channel masks, and yellow noise."""

import random
import numpy as np
import pytest

from colorqr import (
    ECLevel,
    ReedSolomonError,
    capacity_info,
    decode_matrix,
    encode_matrix,
)
from colorqr.layout import data_module_coords
from colorqr.spec import get_rs_spec


@pytest.mark.parametrize("version", [1, 2, 6, 7, 10, 27, 40])
@pytest.mark.parametrize("ec_level", [ECLevel.L, ECLevel.H])
def test_encode_decode_matrix_across_versions(version: int, ec_level: ECLevel) -> None:
    spec = get_rs_spec(version, ec_level)
    # Use deterministic random payload at ~70% of capacity (incompressible binary)
    rng = random.Random(version * 100 + ord(ec_level.value))
    payload_len = max(1, int(spec.total_data_codewords * 0.7))
    payload = bytes(rng.randrange(256) for _ in range(payload_len))

    matrix = encode_matrix(payload, ec_level=ec_level, version=version, compress="off")
    assert matrix.version == version
    assert matrix.ec_level == ec_level
    assert matrix.cmy.shape == (matrix.size, matrix.size, 3)

    res = decode_matrix(matrix.cmy)
    assert res.data == payload
    assert res.version == version
    assert res.ec_level == ec_level
    assert res.masks == matrix.masks
    assert res.corrected_errors == 0


def test_independent_per_channel_masks() -> None:
    # Forced distinct masks per channel verify independent BCH(15,5) format info
    payload = "Per-channel mask verification 日本語 123456"
    forced = (1, 4, 6)
    matrix = encode_matrix(payload, ec_level=ECLevel.Q, masks=forced)
    assert matrix.masks == forced

    res = decode_matrix(matrix.cmy)
    assert res.text == payload
    assert res.masks == forced


def test_unified_3x_rs_absorbs_heavy_yellow_only_noise() -> None:
    """Prove that heavy noise isolated to the Yellow channel is corrected by unified RS."""
    rng = random.Random(999)
    # V6-H has ec_per_block=28 (max_t = 14 bytes/block), 3*4 = 12 blocks total.
    # Corrupting consecutive bits exclusively in Yellow channel spreads across all 12 blocks!
    payload = "Unified 3-channel Reed-Solomon tolerates heavy Yellow channel degradation!"
    matrix = encode_matrix(payload, ec_level=ECLevel.H, version=6, compress="off")
    corrupted = matrix.cmy.copy()

    rows, cols = data_module_coords(6)
    # Flip 100 bits ONLY in Yellow (channel index 2), touching C (0) and M (1) ZERO times
    flip_indices = rng.sample(range(rows.size), 100)
    for idx in flip_indices:
        corrupted[rows[idx], cols[idx], 2] ^= 1

    res = decode_matrix(corrupted)
    assert res.text == payload
    assert res.corrected_errors > 0


def test_matrix_beyond_rs_capacity_fails() -> None:
    matrix = encode_matrix("test failure", ec_level=ECLevel.L, version=1)
    corrupted = matrix.cmy.copy()
    rows, cols = data_module_coords(1)
    # Flip 80 data modules across all channels (far exceeding V1-L t=3 bytes)
    for idx in range(80):
        corrupted[rows[idx], cols[idx], :] ^= 1
    with pytest.raises(ReedSolomonError):
        decode_matrix(corrupted)


def test_capacity_info_exact_3x_ratio() -> None:
    c1 = capacity_info(1, "L")
    assert c1["standard_qr_data_bytes"] == 19
    assert c1["colorqr_data_bytes"] == 57
    c40 = capacity_info(40, "L")
    assert c40["standard_qr_data_bytes"] == 2956
    assert c40["colorqr_data_bytes"] == 8868
