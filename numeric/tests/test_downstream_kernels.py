"""Unit tests for GoliathAlign numeric/python/downstream_kernels.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_PY_DIR = Path(__file__).resolve().parents[1] / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import downstream_kernels as dk


def test_pairwise_distance_matrix_symmetric_and_zero_on_identical():
    pos = [np.array([100, 200, 300]), np.array([100, 300, 400])]
    mc = [np.array([10.0, 5.0, 2.0]), np.array([10.0, 2.0, 7.0])]
    uc = [np.array([5.0, 5.0, 8.0]), np.array([5.0, 8.0, 3.0])]
    for metric in ("jeffreys", "kl", "bhattacharyya", "hellinger", "wasserstein", "jensen_shannon", "weighted_js"):
        mat, counts = dk.pairwise_distance_matrix(pos, mc, uc, metric)
        assert mat.shape == (2, 2)
        assert counts == [2]
        assert np.isclose(mat[0, 1], 0.0, atol=1e-6)
        assert np.isclose(mat[0, 1], mat[1, 0], atol=1e-12)


def test_adjacent_pearson_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(7)
    mat = rng.normal(size=(25, 5))
    mat[0, 1] = np.nan
    mat[3, 2] = np.nan
    r2, p, n = dk.adjacent_pearson_r2_p(mat)
    assert r2.shape == (4,)
    for i in range(4):
        a, b = mat[:, i], mat[:, i + 1]
        m = np.isfinite(a) & np.isfinite(b)
        ref_r, ref_p = scipy_stats.pearsonr(a[m], b[m])
        assert n[i] == int(m.sum())
        assert np.isclose(r2[i], ref_r ** 2, atol=1e-10)
        assert np.isclose(p[i], ref_p, atol=1e-10)


def test_site_matrix_scatter():
    up = np.array([10, 20, 30], dtype=np.int64)
    mat = dk.site_matrix_scatter(
        up, 3,
        np.array([0, 1, 2], dtype=np.int32),
        np.array([10, 30, 999], dtype=np.int64),
        np.array([0.2, 0.8, 1.0], dtype=np.float64),
    )
    assert np.isclose(mat[0, 0], 0.2)
    assert np.isclose(mat[1, 2], 0.8)
    assert np.isnan(mat[2]).all()


def test_weighted_moments_bh_stouffer():
    mu, sd, skew, kurt = dk.weighted_moments(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1.0, 1.0, 1.0, 1.0]),
    )
    assert np.isclose(mu, 2.5)
    assert np.isclose(sd, np.sqrt(1.25))
    assert np.isclose(skew, 0.0)
    assert np.isclose(kurt, -1.36)

    q = dk.bh_qvalues(np.array([0.01, 0.04, 0.03, 0.20]))
    assert np.allclose(q, [0.04, 0.05333333333333334, 0.05333333333333334, 0.20])

    z = dk.signed_stouffer(np.array([2.0, 2.0]), np.array([1.0, 1.0]))
    assert np.isclose(z, 2.0 * np.sqrt(2.0))
