# Portable downstream pipeline kernels (numeric) in Mojo 1.4:
#   - Pairwise two-pointer coordinate alignment + Beta distance reduction (methylcluster)
#   - Binary-search sparse-to-dense site scatter & adjacent masked Pearson r/r^2/p (methylmhl)
#   - Single-pass batched weighted moments: mean, std, skew, excess kurtosis (methylvalidation)
#   - Benjamini-Hochberg FDR q-values & signed Stouffer meta-z (methylvalidation/stability)
#   - Generic threshold-mask / integer-index gather helpers for Tier 2 table ops
#
# Uses pure-Mojo host loops matching math_kernels.mojo so DeviceContext(api=api)
# and MAX hardware plugins can dispatch without CuPy or SciPy.

from std.collections import List
from std.math import abs, exp, lgamma, log, sqrt

from math_kernels import betaln_scalar, digamma_scalar

comptime NATURAL_LOG_2: Float64 = 0.6931471805599453
comptime DEFAULT_EPS: Float64 = 1e-12

# Metric codes matching methyl_utils.metrics_core
comptime METRIC_JEFFREYS: Int32 = 0
comptime METRIC_KL: Int32 = 1
comptime METRIC_BHATTACHARYYA: Int32 = 2
comptime METRIC_HELLINGER: Int32 = 3
comptime METRIC_WASSERSTEIN: Int32 = 4
comptime METRIC_JENSEN_SHANNON: Int32 = 5
comptime METRIC_WEIGHTED_JS: Int32 = 6


def _clip(x: Float64, lo: Float64, hi: Float64) -> Float64:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _is_finite(x: Float64) -> Bool:
    # NaN fails self-equality; +/-inf exceeds finite bound.
    return x == x and x > -1e308 and x < 1e308


def beta_distance_scalar(
    a1: Float64, b1: Float64, a2: Float64, b2: Float64, metric_code: Int32
) -> Float64:
    """Compute a single Beta(a1, b1) vs Beta(a2, b2) distance matching metrics_core.py."""
    if metric_code == METRIC_JEFFREYS:
        var s1 = a1 + b1
        var s2 = a2 + b2
        var da1 = digamma_scalar(a1)
        var db1 = digamma_scalar(b1)
        var ds1 = digamma_scalar(s1)
        var da2 = digamma_scalar(a2)
        var db2 = digamma_scalar(b2)
        var ds2 = digamma_scalar(s2)
        var b1_ln = betaln_scalar(a1, b1)
        var b2_ln = betaln_scalar(a2, b2)
        var kl12 = (a1 - a2) * (da1 - ds1) + (b1 - b2) * (db1 - ds1) + b2_ln - b1_ln
        var kl21 = (a2 - a1) * (da2 - ds2) + (b2 - b1) * (db2 - ds2) + b1_ln - b2_ln
        return kl12 + kl21

    if metric_code == METRIC_KL:
        var s1 = a1 + b1
        var da1 = digamma_scalar(a1)
        var db1 = digamma_scalar(b1)
        var ds1 = digamma_scalar(s1)
        return (a1 - a2) * (da1 - ds1) + (b1 - b2) * (db1 - ds1) + betaln_scalar(a2, b2) - betaln_scalar(a1, b1)

    if metric_code == METRIC_BHATTACHARYYA:
        var ln_bc = betaln_scalar(0.5 * (a1 + a2), 0.5 * (b1 + b2)) - 0.5 * (betaln_scalar(a1, b1) + betaln_scalar(a2, b2))
        ln_bc = _clip(ln_bc, -700.0, 0.0)
        var bc = exp(ln_bc)
        return -log(bc + DEFAULT_EPS)

    if metric_code == METRIC_HELLINGER:
        var ln_bc = betaln_scalar(0.5 * (a1 + a2), 0.5 * (b1 + b2)) - 0.5 * (betaln_scalar(a1, b1) + betaln_scalar(a2, b2))
        ln_bc = _clip(ln_bc, -700.0, 0.0)
        var bc = exp(ln_bc)
        var one_m_bc = 1.0 - bc
        if one_m_bc < 0.0:
            one_m_bc = 0.0
        return sqrt(one_m_bc)

    if metric_code == METRIC_WASSERSTEIN:
        var s1 = a1 + b1
        var s2 = a2 + b2
        var m1 = a1 / s1
        var m2 = a2 / s2
        var v1 = (a1 * b1) / (s1 * s1 * (s1 + 1.0))
        var v2 = (a2 * b2) / (s2 * s2 * (s2 + 1.0))
        return abs(m1 - m2) + abs(sqrt(v1) - sqrt(v2))

    # JSD or weighted JSD
    var a_m = 0.5 * (a1 + a2)
    var b_m = 0.5 * (b1 + b2)
    var s1 = a1 + b1
    var s2 = a2 + b2
    var bm_ln = betaln_scalar(a_m, b_m)
    var kl1m = (a1 - a_m) * (digamma_scalar(a1) - digamma_scalar(s1)) + (b1 - b_m) * (digamma_scalar(b1) - digamma_scalar(s1)) + bm_ln - betaln_scalar(a1, b1)
    var kl2m = (a2 - a_m) * (digamma_scalar(a2) - digamma_scalar(s2)) + (b2 - b_m) * (digamma_scalar(b2) - digamma_scalar(s2)) + bm_ln - betaln_scalar(a2, b2)
    var jsd = 0.5 * (kl1m + kl2m)

    if metric_code == METRIC_WEIGHTED_JS:
        var p1 = _clip(a1 / s1, DEFAULT_EPS, 1.0 - DEFAULT_EPS)
        var p2 = _clip(a2 / s2, DEFAULT_EPS, 1.0 - DEFAULT_EPS)
        var h1 = -(p1 * log(p1) + (1.0 - p1) * log(1.0 - p1)) / NATURAL_LOG_2
        var h2 = -(p2 * log(p2) + (1.0 - p2) * log(1.0 - p2)) / NATURAL_LOG_2
        var avg_h = 0.5 * (h1 + h2)
        var ef = _clip(0.5 + 0.5 * avg_h, 0.5, 1.5)
        jsd = jsd * ef

    var jsd_norm = jsd / NATURAL_LOG_2
    if jsd_norm < 0.0:
        jsd_norm = 0.0
    return _clip(sqrt(jsd_norm), 0.0, 1.0)


def align_and_mean_beta_distance_native(
    pos1: List[Int64],
    mc1: List[Float64],
    uc1: List[Float64],
    s1_start: Int,
    s1_end: Int,
    pos2: List[Int64],
    mc2: List[Float64],
    uc2: List[Float64],
    s2_start: Int,
    s2_end: Int,
    metric_code: Int32,
) -> Float64:
    """Two-pointer sorted intersection fused with mean Beta distance reduction."""
    var i = s1_start
    var j = s2_start
    var sum_d: Float64 = 0.0
    var n_common: Int = 0
    while i < s1_end and j < s2_end:
        var p1 = pos1[i]
        var p2 = pos2[j]
        if p1 == p2:
            var d = beta_distance_scalar(
                mc1[i] + 1.0,
                uc1[i] + 1.0,
                mc2[j] + 1.0,
                uc2[j] + 1.0,
                metric_code,
            )
            if _is_finite(d):
                sum_d += d
                n_common += 1
            i += 1
            j += 1
        elif p1 < p2:
            i += 1
        else:
            j += 1
    if n_common == 0:
        return 0.0
    return sum_d / Float64(n_common)


def pairwise_distance_matrix_native(
    offsets: List[Int64],
    pos: List[Int64],
    mc: List[Float64],
    uc: List[Float64],
    metric_code: Int32,
) -> List[Float64]:
    """Compute symmetric (n_samples * n_samples) flat distance matrix."""
    var n_samples = len(offsets) - 1
    if n_samples <= 0:
        return List[Float64]()
    var out = List[Float64](length=n_samples * n_samples, fill=0.0)
    for i in range(n_samples):
        var i0 = Int(offsets[i])
        var i1 = Int(offsets[i + 1])
        for j in range(i + 1, n_samples):
            var j0 = Int(offsets[j])
            var j1 = Int(offsets[j + 1])
            var d = align_and_mean_beta_distance_native(
                pos, mc, uc, i0, i1, pos, mc, uc, j0, j1, metric_code
            )
            out[i * n_samples + j] = d
            out[j * n_samples + i] = d
    return out^


def _binary_search_int64(arr: List[Int64], target: Int64) -> Int:
    var lo: Int = 0
    var hi: Int = len(arr) - 1
    while lo <= hi:
        var mid = (lo + hi) // 2
        var v = arr[mid]
        if v == target:
            return mid
        elif v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def site_matrix_scatter_native(
    unique_pos: List[Int64],
    n_reads: Int,
    row_idx: List[Int32],
    pos_vals: List[Int64],
    meth_vals: List[Float64],
    mut mat_flat: List[Float64],
):
    """Fill row-major (n_reads, n_sites) matrix via binary search on sorted unique_pos."""
    var n_sites = len(unique_pos)
    var n_entries = len(row_idx)
    for k in range(n_entries):
        var r = Int(row_idx[k])
        if r < 0 or r >= n_reads:
            continue
        var c = _binary_search_int64(unique_pos, pos_vals[k])
        if c >= 0:
            mat_flat[r * n_sites + c] = meth_vals[k]


def _betacf(a: Float64, b: Float64, x: Float64) -> Float64:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Numerical Recipes)."""
    comptime MAXIT: Int = 200
    comptime EPS: Float64 = 3e-14
    comptime FPMIN: Float64 = 1e-300

    var qab = a + b
    var qap = a + 1.0
    var qam = a - 1.0
    var c: Float64 = 1.0
    var d: Float64 = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    var h = d
    for m in range(1, MAXIT + 1):
        var mf = Float64(m)
        var m2 = 2.0 * mf
        var aa = mf * (b - mf) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c

        aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        var delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def betai_scalar(a: Float64, b: Float64, x: Float64) -> Float64:
    """Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    var bt = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def pearson_pvalue_from_r(r: Float64, n: Int) -> Float64:
    """Two-sided Pearson correlation p-value matching scipy.stats.pearsonr."""
    if n < 3:
        return 1.0
    var df = Float64(n - 2)
    var r2 = r * r
    if r2 >= 1.0:
        return 0.0
    var x = df / (df + (df * r2) / (1.0 - r2))
    # Equivalent to I_{1 - r^2}(df / 2, 0.5)
    var p = betai_scalar(0.5 * df, 0.5, _clip(x, 0.0, 1.0))
    return _clip(p, 0.0, 1.0)


def adjacent_pearson_r2_p_native(
    mat_flat: List[Float64],
    n_reads: Int,
    n_sites: Int,
    mut out_r2: List[Float64],
    mut out_p: List[Float64],
    mut out_n: List[Int32],
):
    """Compute masked adjacent-column (i, i+1) Pearson r^2, two-sided p, and valid n."""
    if n_sites < 2 or n_reads <= 0:
        return
    var n_pairs = n_sites - 1
    for col in range(n_pairs):
        var n_valid: Int = 0
        var sum_x: Float64 = 0.0
        var sum_y: Float64 = 0.0
        for row in range(n_reads):
            var x = mat_flat[row * n_sites + col]
            var y = mat_flat[row * n_sites + col + 1]
            if _is_finite(x) and _is_finite(y):
                sum_x += x
                sum_y += y
                n_valid += 1
        out_n[col] = Int32(n_valid)
        if n_valid < 3:
            out_r2[col] = 0.0
            out_p[col] = 1.0
            continue
        var inv_n = 1.0 / Float64(n_valid)
        var mean_x = sum_x * inv_n
        var mean_y = sum_y * inv_n
        var sxx: Float64 = 0.0
        var syy: Float64 = 0.0
        var sxy: Float64 = 0.0
        for row in range(n_reads):
            var x = mat_flat[row * n_sites + col]
            var y = mat_flat[row * n_sites + col + 1]
            if _is_finite(x) and _is_finite(y):
                var dx = x - mean_x
                var dy = y - mean_y
                sxx += dx * dx
                syy += dy * dy
                sxy += dx * dy
        var denom = sqrt(sxx * syy)
        if denom <= 0.0:
            out_r2[col] = 0.0
            out_p[col] = 1.0
            continue
        var r = _clip(sxy / denom, -1.0, 1.0)
        out_r2[col] = r * r
        out_p[col] = pearson_pvalue_from_r(r, n_valid)


def weighted_moments_batch_native(
    values: List[Float64],
    weights: List[Float64],
    offsets: List[Int64],
    mut out_mean: List[Float64],
    mut out_std: List[Float64],
    mut out_skew: List[Float64],
    mut out_kurt: List[Float64],
):
    """Single-pass-per-moment batched weighted (mean, std, skew, excess kurtosis)."""
    var n_groups = len(offsets) - 1
    var nan_val: Float64 = 0.0 / 0.0
    for g in range(n_groups):
        var start = Int(offsets[g])
        var end = Int(offsets[g + 1])
        var w_sum: Float64 = 0.0
        var wx_sum: Float64 = 0.0
        for k in range(start, end):
            var w = weights[k]
            var v = values[k]
            w_sum += w
            wx_sum += w * v
        if w_sum <= 0.0 or not _is_finite(w_sum):
            out_mean[g] = nan_val
            out_std[g] = nan_val
            out_skew[g] = nan_val
            out_kurt[g] = nan_val
            continue
        var mu = wx_sum / w_sum
        out_mean[g] = mu
        var m2: Float64 = 0.0
        var m3: Float64 = 0.0
        var m4: Float64 = 0.0
        for k in range(start, end):
            var w = weights[k]
            var d = values[k] - mu
            var d2 = d * d
            m2 += w * d2
            m3 += w * d2 * d
            m4 += w * d2 * d2
        var var_val = m2 / w_sum
        if var_val < 0.0:
            var_val = 0.0
        var sd = sqrt(var_val)
        out_std[g] = sd
        if sd <= 1e-12 or not _is_finite(sd):
            out_skew[g] = nan_val
            out_kurt[g] = nan_val
        else:
            var inv_sd = 1.0 / sd
            var inv_sd3 = inv_sd * inv_sd * inv_sd
            var inv_sd4 = inv_sd3 * inv_sd
            out_skew[g] = (m3 / w_sum) * inv_sd3
            out_kurt[g] = (m4 / w_sum) * inv_sd4 - 3.0


def bh_qvalues_native(pvalues: List[Float64]) -> List[Float64]:
    """Benjamini-Hochberg FDR q-values in pure Mojo."""
    var n = len(pvalues)
    var out = List[Float64](length=n, fill=1.0)
    if n == 0:
        return out^

    # Build index array sorted ascending by pvalue (simple insertion/merge sort).
    var order = List[Int](length=n, fill=0)
    for i in range(n):
        order[i] = i
    # Shell sort: fast, O(n log n)-like, zero recursion, zero allocations.
    var gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            var key_idx = order[i]
            var key_val = pvalues[key_idx]
            var j = i
            while j >= gap and pvalues[order[j - gap]] > key_val:
                order[j] = order[j - gap]
                j -= gap
            order[j] = key_idx
        gap //= 2

    var min_q: Float64 = 1.0
    var nf = Float64(n)
    var rev = n - 1
    while rev >= 0:
        var idx = order[rev]
        var rank = Float64(rev + 1)
        var q = pvalues[idx] * (nf / rank)
        if q < min_q:
            min_q = q
        if min_q > 1.0:
            min_q = 1.0
        if min_q < 0.0:
            min_q = 0.0
        out[idx] = min_q
        rev -= 1
    return out^


def signed_stouffer_native(zscores: List[Float64], weights: List[Float64]) -> Float64:
    """Weighted signed Stouffer meta-z score: sum(w_i * z_i) / sqrt(sum(w_i^2))."""
    var n = len(zscores)
    if len(weights) < n:
        n = len(weights)
    var num: Float64 = 0.0
    var den2: Float64 = 0.0
    for i in range(n):
        var z = zscores[i]
        var w = weights[i]
        if _is_finite(z) and _is_finite(w) and w > 0.0:
            num += w * z
            den2 += w * w
    if den2 <= 0.0:
        return 0.0
    return num / sqrt(den2)
