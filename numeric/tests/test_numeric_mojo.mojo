# numeric/tests/test_numeric_mojo.mojo
# Unit tests for pure-Mojo centroid + statistical/special/interpolation/Ising kernels.
# Run: `pixi run mojo run -I gpu-common/src -I numeric/src numeric/tests/test_numeric_mojo.mojo`

from std.collections import List
from std.math import abs
from std.sys import exit
from std.testing import assert_equal, assert_false, assert_true

from centroid_kernels import (
    bin_histogram_add_native,
    digitize_bins_native,
    merge_centroid_positions_native,
    scatter_add_f32_native,
    scatter_add_u32_native,
)
from downstream_kernels import (
    METRIC_HELLINGER,
    METRIC_JEFFREYS,
    METRIC_JENSEN_SHANNON,
    METRIC_WASSERSTEIN,
    adjacent_pearson_r2_p_native,
    bh_qvalues_native,
    pairwise_distance_matrix_native,
    signed_stouffer_native,
    site_matrix_scatter_native,
    weighted_moments_batch_native,
)
from math_kernels import (
    betaln_scalar,
    cdf_linear_interp_batch,
    digamma_scalar,
    fit_ising_tile_newton,
    histograms_to_dense_flat,
    jeffreys_beta_batch,
    linear_interp_on_grid,
    norm_sf_scalar,
    trigamma_scalar,
)


def _assert_close(actual: Float64, expected: Float64, tol: Float64) raises:
    assert_true(abs(actual - expected) <= tol)


def test_centroid_kernels_native() raises:
    var acc = List[UInt32](length=4, fill=UInt32(0))
    var idx = List[Int32]()
    idx.append(1); idx.append(1); idx.append(2)
    var val = List[UInt32]()
    val.append(3); val.append(4); val.append(5)
    scatter_add_u32_native(acc, idx, val)
    assert_equal(Int(acc[1]), 7)
    assert_equal(Int(acc[2]), 5)

    var facc = List[Float32](length=3, fill=Float32(0.0))
    var fidx = List[Int32]()
    fidx.append(0); fidx.append(2); fidx.append(0)
    var fval = List[Float32]()
    fval.append(0.5); fval.append(1.5); fval.append(0.25)
    scatter_add_f32_native(facc, fidx, fval)
    _assert_close(Float64(facc[0]), 0.75, 1e-6)
    _assert_close(Float64(facc[2]), 1.5, 1e-6)

    var hist = List[UInt32](length=8, fill=UInt32(0))
    var pidx = List[Int32]()
    pidx.append(0); pidx.append(0); pidx.append(1)
    var bidx = List[Int32]()
    bidx.append(1); bidx.append(1); bidx.append(3)
    bin_histogram_add_native(hist, 4, pidx, bidx)
    assert_equal(Int(hist[1]), 2)
    assert_equal(Int(hist[7]), 1)

    var vals = List[Float32]()
    vals.append(0.0); vals.append(0.3); vals.append(0.99)
    var edges = List[Float64]()
    edges.append(0.0); edges.append(0.25); edges.append(0.5); edges.append(0.75); edges.append(1.0)
    var bins = digitize_bins_native(vals, edges)
    assert_equal(Int(bins[0]), 0)
    assert_equal(Int(bins[1]), 1)
    assert_equal(Int(bins[2]), 3)

    var existing = List[UInt32]()
    existing.append(10); existing.append(20); existing.append(40)
    var sample = List[UInt32]()
    sample.append(10); sample.append(30); sample.append(40)
    var is_new = merge_centroid_positions_native(existing, 3, sample)
    assert_false(is_new[0])
    assert_true(is_new[1])
    assert_false(is_new[2])


def test_special_functions_and_jeffreys() raises:
    # psi(1) = -gamma (Euler-Mascheroni), psi_1(1) = pi^2 / 6
    _assert_close(digamma_scalar(1.0), -0.5772156649015329, 1e-10)
    _assert_close(trigamma_scalar(1.0), 1.6449340668482264, 1e-10)
    # B(2, 3) = 1! * 2! / 4! = 1/12
    _assert_close(betaln_scalar(2.0, 3.0), -2.4849066497880004, 1e-10)
    _assert_close(norm_sf_scalar(0.0), 0.5, 1e-12)
    _assert_close(norm_sf_scalar(1.959963984540054), 0.025, 1e-9)

    var a1 = List[Float64](); a1.append(2.0)
    var b1 = List[Float64](); b1.append(5.0)
    var j_self = jeffreys_beta_batch(a1, b1, a1, b1)
    _assert_close(j_self[0], 0.0, 1e-12)


def test_interpolation_and_ising() raises:
    var grid = List[Float64](); grid.append(0.0); grid.append(0.5); grid.append(1.0)
    var vals = List[Float64](); vals.append(0.0); vals.append(10.0); vals.append(20.0)
    var q = List[Float64](); q.append(0.25); q.append(0.75)
    var interp = linear_interp_on_grid(q, grid, vals)
    _assert_close(interp[0], 5.0, 1e-10)
    _assert_close(interp[1], 15.0, 1e-10)

    var cdf = List[Float64](); cdf.append(0.0); cdf.append(0.4); cdf.append(1.0)
    var cinterp = cdf_linear_interp_batch(cdf, 1, 3, grid, q)
    _assert_close(cinterp[0], 0.2, 1e-10)
    _assert_close(cinterp[1], 0.7, 1e-10)

    # Tiny k=1 Ising model: states -1, +1 with counts [25, 75] -> theta = 0.5 * ln(3)
    var slots = List[Int32](); slots.append(0); slots.append(0)
    var pids = List[Int32](); pids.append(0); pids.append(1)
    var cnts = List[Float64](); cnts.append(25.0); cnts.append(75.0)
    var dense = histograms_to_dense_flat(1, 2, slots, pids, cnts)
    var s = List[Float64](); s.append(-1.0); s.append(1.0)
    var theta = fit_ising_tile_newton(dense, 0, s, 2, 1, 50, 1e-9, 1e-12)
    _assert_close(theta[0], 0.5493061443340549, 1e-5)


def test_downstream_kernels() raises:
    # Pairwise distance matrix: 2 samples sharing pos 100 and 300
    var offsets = List[Int64]()
    offsets.append(0); offsets.append(3); offsets.append(6)
    var pos = List[Int64]()
    pos.append(100); pos.append(200); pos.append(300)
    pos.append(100); pos.append(300); pos.append(400)
    var mc = List[Float64]()
    mc.append(10.0); mc.append(5.0); mc.append(2.0)
    mc.append(10.0); mc.append(2.0); mc.append(7.0)
    var uc = List[Float64]()
    uc.append(5.0); uc.append(5.0); uc.append(8.0)
    uc.append(5.0); uc.append(8.0); uc.append(3.0)

    # Identical values at common sites -> distance == 0
    var d_j = pairwise_distance_matrix_native(offsets, pos, mc, uc, METRIC_JEFFREYS)
    var d_h = pairwise_distance_matrix_native(offsets, pos, mc, uc, METRIC_HELLINGER)
    var d_w = pairwise_distance_matrix_native(offsets, pos, mc, uc, METRIC_WASSERSTEIN)
    var d_js = pairwise_distance_matrix_native(offsets, pos, mc, uc, METRIC_JENSEN_SHANNON)
    _assert_close(d_j[1], 0.0, 1e-12)
    _assert_close(d_h[1], 0.0, 1e-7)
    _assert_close(d_w[1], 0.0, 1e-12)
    _assert_close(d_js[1], 0.0, 1e-7)

    # Change sample 2's value at pos 300 -> strictly positive symmetric distance
    mc[4] = 9.0
    uc[4] = 1.0
    var d_js2 = pairwise_distance_matrix_native(offsets, pos, mc, uc, METRIC_JENSEN_SHANNON)
    assert_true(d_js2[1] > 0.1)
    _assert_close(d_js2[1], d_js2[2], 1e-12)

    # Site matrix scatter + adjacent Pearson r^2 and two-sided p
    var up = List[Int64](); up.append(10); up.append(20)
    var nan_val: Float64 = 0.0 / 0.0
    var mat = List[Float64](length=8, fill=nan_val)
    var ridx = List[Int32]()
    var pvals = List[Int64]()
    var mvals = List[Float64]()
    for r in range(4):
        ridx.append(Int32(r)); pvals.append(10); mvals.append(Float64(r))
        ridx.append(Int32(r)); pvals.append(20); mvals.append(Float64(r) * 2.0 + 1.0)
    site_matrix_scatter_native(up, 4, ridx, pvals, mvals, mat)
    var out_r2 = List[Float64](length=1, fill=0.0)
    var out_p = List[Float64](length=1, fill=1.0)
    var out_n = List[Int32](length=1, fill=Int32(0))
    adjacent_pearson_r2_p_native(mat, 4, 2, out_r2, out_p, out_n)
    assert_equal(Int(out_n[0]), 4)
    _assert_close(out_r2[0], 1.0, 1e-12)
    _assert_close(out_p[0], 0.0, 1e-12)

    # Weighted moments (symmetric [1, 2, 3, 4] with equal weights -> mean=2.5, skew=0)
    var wvals = List[Float64](); wvals.append(1.0); wvals.append(2.0); wvals.append(3.0); wvals.append(4.0)
    var ww = List[Float64](); ww.append(1.0); ww.append(1.0); ww.append(1.0); ww.append(1.0)
    var woff = List[Int64](); woff.append(0); woff.append(4)
    var wm = List[Float64](length=1, fill=0.0)
    var ws = List[Float64](length=1, fill=0.0)
    var wsk = List[Float64](length=1, fill=0.0)
    var wku = List[Float64](length=1, fill=0.0)
    weighted_moments_batch_native(wvals, ww, woff, wm, ws, wsk, wku)
    _assert_close(wm[0], 2.5, 1e-12)
    _assert_close(ws[0], 1.118033988749895, 1e-10)
    _assert_close(wsk[0], 0.0, 1e-12)
    _assert_close(wku[0], -1.36, 1e-10)

    # BH FDR q-values and signed Stouffer
    var pv = List[Float64](); pv.append(0.01); pv.append(0.04); pv.append(0.03); pv.append(0.20)
    var qv = bh_qvalues_native(pv)
    _assert_close(qv[0], 0.04, 1e-12)
    _assert_close(qv[2], 0.05333333333333334, 1e-10)
    _assert_close(qv[1], 0.05333333333333334, 1e-10)
    _assert_close(qv[3], 0.20, 1e-12)

    var zs = List[Float64](); zs.append(2.0); zs.append(2.0)
    var zw = List[Float64](); zw.append(1.0); zw.append(1.0)
    _assert_close(signed_stouffer_native(zs, zw), 2.82842712474619, 1e-10)


def main() raises:
    test_centroid_kernels_native()
    test_special_functions_and_jeffreys()
    test_interpolation_and_ising()
    test_downstream_kernels()
    print("test_numeric_mojo: OK")
    exit(0)
