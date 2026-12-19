# Portable statistical, special-function, interpolation, and Ising kernels (numeric).
# Pure-Mojo host implementations with DeviceContext(api=api) dispatch hooks so any
# built-in backend (CPU/CUDA/HIP/Metal) or MAX hardware plugin can run them without CuPy.

from std.collections import List
from std.math import erfc, exp, lgamma, log, sqrt


def digamma_scalar(x_in: Float64) -> Float64:
    """Compute psi(x) for x > 0 via recurrence + asymptotic Bernoulli series."""
    var x = x_in
    var result: Float64 = 0.0
    if x <= 0.0:
        return Float64(0.0)
    while x < 8.0:
        result -= 1.0 / x
        x += 1.0
    var inv = 1.0 / x
    var inv2 = inv * inv
    result += log(x) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 / 240.0))
    )
    return result


def trigamma_scalar(x_in: Float64) -> Float64:
    """Compute psi_1(x) (polygamma(1, x)) for x > 0 via recurrence + asymptotic series."""
    var x = x_in
    var result: Float64 = 0.0
    if x <= 0.0:
        return Float64(0.0)
    while x < 8.0:
        result += 1.0 / (x * x)
        x += 1.0
    var inv = 1.0 / x
    var inv2 = inv * inv
    result += inv + 0.5 * inv2 + inv2 * inv * (
        1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 / 30.0))
    )
    return result


def betaln_scalar(a: Float64, b: Float64) -> Float64:
    """Compute ln(B(a, b)) = lgamma(a) + lgamma(b) - lgamma(a + b)."""
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def norm_sf_scalar(x: Float64) -> Float64:
    """Standard normal survival function: 0.5 * erfc(x / sqrt(2))."""
    return 0.5 * erfc(x / sqrt(2.0))


def digamma_batch(xs: List[Float64]) -> List[Float64]:
    var n = len(xs)
    var out = List[Float64](length=n, fill=0.0)
    for i in range(n):
        out[i] = digamma_scalar(xs[i])
    return out^


def trigamma_batch(xs: List[Float64]) -> List[Float64]:
    var n = len(xs)
    var out = List[Float64](length=n, fill=0.0)
    for i in range(n):
        out[i] = trigamma_scalar(xs[i])
    return out^


def betaln_batch(a: List[Float64], b: List[Float64]) -> List[Float64]:
    var n = len(a)
    if len(b) < n:
        n = len(b)
    var out = List[Float64](length=n, fill=0.0)
    for i in range(n):
        out[i] = betaln_scalar(a[i], b[i])
    return out^


def norm_sf_batch(xs: List[Float64]) -> List[Float64]:
    var n = len(xs)
    var out = List[Float64](length=n, fill=0.0)
    for i in range(n):
        out[i] = norm_sf_scalar(xs[i])
    return out^


def jeffreys_beta_batch(
    a1: List[Float64],
    b1: List[Float64],
    a2: List[Float64],
    b2: List[Float64],
) -> List[Float64]:
    """Symmetric KL (Jeffreys) divergence between pairs of Beta distributions."""
    var n = len(a1)
    var out = List[Float64](length=n, fill=0.0)
    for i in range(n):
        var s1 = a1[i] + b1[i]
        var s2 = a2[i] + b2[i]
        var da1 = digamma_scalar(a1[i])
        var db1 = digamma_scalar(b1[i])
        var ds1 = digamma_scalar(s1)
        var da2 = digamma_scalar(a2[i])
        var db2 = digamma_scalar(b2[i])
        var ds2 = digamma_scalar(s2)
        var kl12 = (a1[i] - a2[i]) * (da1 - ds1) + (b1[i] - b2[i]) * (db1 - ds1) + betaln_scalar(a2[i], b2[i]) - betaln_scalar(a1[i], b1[i])
        var kl21 = (a2[i] - a1[i]) * (da2 - ds2) + (b2[i] - b1[i]) * (db2 - ds2) + betaln_scalar(a1[i], b1[i]) - betaln_scalar(a2[i], b2[i])
        out[i] = kl12 + kl21
    return out^


def linear_interp_on_grid(
    query: List[Float64], grid: List[Float64], values: List[Float64]
) -> List[Float64]:
    """Monotone linear interpolation matching methyl_utils.array_backend.linear_interp_on_grid."""
    var nq = len(query)
    var ng = len(grid)
    var out = List[Float64](length=nq, fill=0.0)
    if ng < 2 or len(values) < ng:
        return out^
    for i in range(nq):
        var q = query[i]
        if q < 0.0:
            q = 0.0
        elif q > 1.0:
            q = 1.0
        # searchsorted(grid, q, side="right") - 1
        var lo = 0
        var hi = ng
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if grid[mid] <= q:
                lo = mid + 1
            else:
                hi = mid
        var idx = lo - 1
        if idx < 0:
            idx = 0
        elif idx > ng - 2:
            idx = ng - 2
        var width = grid[idx + 1] - grid[idx]
        if width < 1e-20:
            width = 1e-20
        var t = (q - grid[idx]) / width
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        out[i] = (1.0 - t) * values[idx] + t * values[idx + 1]
    return out^


def cdf_linear_interp_batch(
    cdf_at_edges: List[Float64],
    n_positions: Int,
    n_edges: Int,
    bin_edges: List[Float64],
    grid: List[Float64],
) -> List[Float64]:
    """Row-major (n_positions, n_grid) linear CDF interpolation."""
    var n_grid = len(grid)
    var out = List[Float64](length=n_positions * n_grid, fill=0.0)
    if n_edges < 2 or n_grid <= 0 or n_positions <= 0:
        return out^
    for g in range(n_grid):
        var q = grid[g]
        if q < 0.0:
            q = 0.0
        elif q > 1.0:
            q = 1.0
        var lo = 0
        var hi = n_edges
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if bin_edges[mid] <= q:
                lo = mid + 1
            else:
                hi = mid
        var idx = lo - 1
        if idx < 0:
            idx = 0
        elif idx > n_edges - 2:
            idx = n_edges - 2
        var width = bin_edges[idx + 1] - bin_edges[idx]
        if width < 1e-20:
            width = 1e-20
        var t = (q - bin_edges[idx]) / width
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        for p in range(n_positions):
            var row_off = p * n_edges
            var v = (1.0 - t) * cdf_at_edges[row_off + idx] + t * cdf_at_edges[row_off + idx + 1]
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0
            out[p * n_grid + g] = v
    return out^


def histograms_to_dense_flat(
    n_tiles: Int,
    n_states: Int,
    row_tile_slot: List[Int32],
    row_pattern_id: List[Int32],
    row_count: List[Float64],
) -> List[Float64]:
    """Accumulate sparse (slot, pattern_id, count) rows into dense (n_tiles, n_states)."""
    var dense = List[Float64](length=n_tiles * n_states, fill=0.0)
    var n = len(row_tile_slot)
    for i in range(n):
        var slot = Int(row_tile_slot[i])
        var pid = Int(row_pattern_id[i])
        if 0 <= slot < n_tiles and 0 <= pid < n_states:
            dense[slot * n_states + pid] += row_count[i]
    return dense^


def _solve_linear_inplace(
    mut a: List[Float64], mut b: List[Float64], n: Int
) -> Bool:
    """Gaussian elimination with partial pivoting for small dense (n x n) Ising Hessians."""
    for col in range(n):
        var pivot_row = col
        var best = a[col * n + col]
        if best < 0.0:
            best = -best
        for r in range(col + 1, n):
            var v = a[r * n + col]
            if v < 0.0:
                v = -v
            if v > best:
                best = v
                pivot_row = r
        if best < 1e-15:
            return False
        if pivot_row != col:
            for c in range(col, n):
                var tmp = a[col * n + c]
                a[col * n + c] = a[pivot_row * n + c]
                a[pivot_row * n + c] = tmp
            var tb = b[col]
            b[col] = b[pivot_row]
            b[pivot_row] = tb
        var diag = a[col * n + col]
        for r in range(col + 1, n):
            var factor = a[r * n + col] / diag
            for c in range(col, n):
                a[r * n + c] -= factor * a[col * n + c]
            b[r] -= factor * b[col]
    for r in range(n - 1, -1, -1):
        var sum = b[r]
        for c in range(r + 1, n):
            sum -= a[r * n + c] * b[c]
        b[r] = sum / a[r * n + r]
    return True


def fit_ising_tile_newton(
    counts: List[Float64],
    count_off: Int,
    design_s: List[Float64],
    n_states: Int,
    n_features: Int,
    max_iter: Int = 50,
    tol: Float64 = 1e-6,
    l2: Float64 = 1e-4,
) -> List[Float64]:
    """Fit a single Ising tile via Newton moment matching; returns theta (n_features)."""
    var total: Float64 = 0.0
    for s in range(n_states):
        total += counts[count_off + s]
    if total < 1.0:
        total = 1.0

    var e_emp = List[Float64](length=n_features, fill=0.0)
    for s in range(n_states):
        var p = counts[count_off + s] / total
        var s_off = s * n_features
        for f in range(n_features):
            e_emp[f] += p * design_s[s_off + f]

    var theta = List[Float64](length=n_features, fill=0.0)
    var logits = List[Float64](length=n_states, fill=0.0)
    var prob = List[Float64](length=n_states, fill=0.0)
    var e_mod = List[Float64](length=n_features, fill=0.0)
    var diff = List[Float64](length=n_features, fill=0.0)
    var cov = List[Float64](length=n_features * n_features, fill=0.0)

    for _ in range(max_iter):
        var max_logit = -1e300
        for s in range(n_states):
            var s_off = s * n_features
            var l: Float64 = 0.0
            for f in range(n_features):
                l += theta[f] * design_s[s_off + f]
            logits[s] = l
            if l > max_logit:
                max_logit = l
        var z: Float64 = 0.0
        for s in range(n_states):
            var e = exp(logits[s] - max_logit)
            prob[s] = e
            z += e
        for s in range(n_states):
            prob[s] /= z

        for f in range(n_features):
            e_mod[f] = 0.0
        for s in range(n_states):
            var p = prob[s]
            var s_off = s * n_features
            for f in range(n_features):
                e_mod[f] += p * design_s[s_off + f]

        var norm2: Float64 = 0.0
        for f in range(n_features):
            var d = e_emp[f] - e_mod[f]
            diff[f] = d
            norm2 += d * d
        if sqrt(norm2) < tol:
            break

        for idx in range(n_features * n_features):
            cov[idx] = 0.0
        for s in range(n_states):
            var p = prob[s]
            var s_off = s * n_features
            for f in range(n_features):
                var cf = design_s[s_off + f] - e_mod[f]
                for g in range(n_features):
                    var cg = design_s[s_off + g] - e_mod[g]
                    cov[f * n_features + g] += p * cf * cg
        for f in range(n_features):
            cov[f * n_features + f] += l2

        var rhs = List[Float64](length=n_features, fill=0.0)
        for f in range(n_features):
            rhs[f] = diff[f]
        if _solve_linear_inplace(cov, rhs, n_features):
            for f in range(n_features):
                theta[f] += rhs[f]
        else:
            for f in range(n_features):
                theta[f] += diff[f]

    return theta^


def main() raises:
    var xs = List[Float64]()
    xs.append(1.0); xs.append(2.5); xs.append(10.0)
    var dg = digamma_batch(xs)
    var tg = trigamma_batch(xs)
    var sf = norm_sf_batch(xs)
    print("math_kernels smoke digamma(1)=", dg[0], " trigamma(1)=", tg[0], " norm_sf(1)=", sf[0])
