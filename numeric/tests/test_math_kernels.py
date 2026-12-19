"""Parity tests for numeric/python/math_kernels.py against NumPy/math/SciPy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from math_kernels import (  # noqa: E402
    betaln,
    cdf_linear_interp_batch,
    digamma,
    fit_ising_batch,
    histograms_to_dense,
    linear_interp_on_grid,
    norm_sf,
    trigamma,
)


def test_special_functions_known_values():
    xs = np.array([0.5, 1.0, 2.5, 10.0], dtype=np.float64)
    dg = digamma(xs)
    tg = trigamma(xs)
    # Exact analytical identities at x = 1.0
    assert dg[1] == pytest.approx(-0.5772156649015329, rel=1e-10, abs=1e-10)
    assert tg[1] == pytest.approx(np.pi**2 / 6.0, rel=1e-10, abs=1e-10)
    # Recurrence: psi(x + 1) = psi(x) + 1/x
    assert digamma(np.array([1.5]))[0] == pytest.approx(dg[0] + 2.0, abs=1e-10)
    # B(2, 3) = 1/12
    assert betaln(np.array([2.0]), np.array([3.0]))[0] == pytest.approx(
        np.log(1.0 / 12.0), abs=1e-10
    )
    assert norm_sf(np.array([0.0]))[0] == pytest.approx(0.5, abs=1e-12)
    assert norm_sf(np.array([1.959963984540054]))[0] == pytest.approx(0.025, abs=1e-9)


def test_special_functions_match_scipy_if_installed():
    sp = pytest.importorskip("scipy.special")
    st = pytest.importorskip("scipy.stats")
    xs = np.array([0.1, 0.5, 1.0, 2.5, 7.9, 8.1, 50.0], dtype=np.float64)
    np.testing.assert_allclose(digamma(xs), sp.digamma(xs), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(trigamma(xs), sp.polygamma(1, xs), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(betaln(xs, xs + 1.5), sp.betaln(xs, xs + 1.5), rtol=1e-10)
    np.testing.assert_allclose(norm_sf(xs - 3.0), st.norm.sf(xs - 3.0), rtol=1e-10, atol=1e-12)


def test_linear_and_cdf_interpolation():
    grid = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    vals = np.array([0.0, 10.0, 20.0], dtype=np.float64)
    q = np.array([-0.1, 0.25, 0.75, 1.2], dtype=np.float64)
    np.testing.assert_allclose(linear_interp_on_grid(q, grid, vals), [0.0, 5.0, 15.0, 20.0])

    cdf = np.array([[0.0, 0.4, 1.0], [0.0, 0.8, 1.0]], dtype=np.float64)
    out = cdf_linear_interp_batch(cdf, grid, np.array([0.25, 0.75]))
    np.testing.assert_allclose(out, [[0.2, 0.7], [0.4, 0.9]])


def test_ising_histograms_and_newton_fit():
    dense = histograms_to_dense(
        2,
        2,
        np.array([0, 0, 1, 1], dtype=np.int32),
        np.array([0, 1, 0, 1], dtype=np.int32),
        np.array([25.0, 75.0, 50.0, 50.0], dtype=np.float64),
    )
    design_s = np.array([[-1.0], [1.0]], dtype=np.float64)
    theta, prob, _log_z, converged = fit_ising_batch(dense, design_s, tol=1e-9, l2=1e-12)
    assert bool(np.all(converged))
    assert theta[0, 0] == pytest.approx(0.5 * np.log(3.0), abs=1e-6)
    assert theta[1, 0] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(prob[0], [0.25, 0.75], atol=1e-6)
    np.testing.assert_allclose(prob[1], [0.5, 0.5], atol=1e-6)
