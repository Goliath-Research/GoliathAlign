"""Host-reference wrappers matching ``numeric/src/downstream_kernels.mojo``.

Provides the same signatures and numerical semantics for Python callers in
``GoliathOmics`` (``methylcluster``, ``methylmhl``, ``methylvalidation``)
when called through ``methyl_utils.mojo_numeric``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

METRIC_CODE_MAP: Dict[str, int] = {
    "jeffreys": 0,
    "kl": 1,
    "bhattacharyya": 2,
    "hellinger": 3,
    "wasserstein": 4,
    "jensen_shannon": 5,
    "weighted_jensen_shannon": 6,
    "weighted_js": 6,
}

_NATURAL_LOG_2 = math.log(2.0)
_DEFAULT_EPS = 1e-12


def _digamma(x: float) -> float:
    result = 0.0
    while x < 8.0:
        result -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    return result + math.log(x) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 / 240.0))
    )


def _betaln(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betacf(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _pearson_pvalue(r: float, n: int) -> float:
    if n < 3:
        return 1.0
    df = float(n - 2)
    r2 = r * r
    if r2 >= 1.0:
        return 0.0
    x = max(0.0, min(1.0, 1.0 - r2))
    return max(0.0, min(1.0, _betai(0.5 * df, 0.5, x)))


def _beta_distance_vec(
    a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray, metric_code: int
) -> np.ndarray:
    dig = np.vectorize(_digamma, otypes=[np.float64])
    bln = np.vectorize(_betaln, otypes=[np.float64])
    if metric_code == 0:  # jeffreys
        s1, s2 = a1 + b1, a2 + b2
        da1, db1, ds1 = dig(a1), dig(b1), dig(s1)
        da2, db2, ds2 = dig(a2), dig(b2), dig(s2)
        b1l, b2l = bln(a1, b1), bln(a2, b2)
        return (
            (a1 - a2) * (da1 - ds1) + (b1 - b2) * (db1 - ds1) + b2l - b1l
            + (a2 - a1) * (da2 - ds2) + (b2 - b1) * (db2 - ds2) + b1l - b2l
        )
    if metric_code == 1:  # kl
        s1 = a1 + b1
        da1, db1, ds1 = dig(a1), dig(b1), dig(s1)
        return (a1 - a2) * (da1 - ds1) + (b1 - b2) * (db1 - ds1) + bln(a2, b2) - bln(a1, b1)
    if metric_code == 2:  # bhattacharyya
        ln_bc = np.clip(
            bln(0.5 * (a1 + a2), 0.5 * (b1 + b2)) - 0.5 * (bln(a1, b1) + bln(a2, b2)),
            -700.0,
            0.0,
        )
        return -np.log(np.exp(ln_bc) + _DEFAULT_EPS)
    if metric_code == 3:  # hellinger
        ln_bc = np.clip(
            bln(0.5 * (a1 + a2), 0.5 * (b1 + b2)) - 0.5 * (bln(a1, b1) + bln(a2, b2)),
            -700.0,
            0.0,
        )
        return np.sqrt(np.maximum(1.0 - np.exp(ln_bc), 0.0))
    if metric_code == 4:  # wasserstein
        s1, s2 = a1 + b1, a2 + b2
        m1, m2 = a1 / s1, a2 / s2
        v1 = (a1 * b1) / (s1 * s1 * (s1 + 1.0))
        v2 = (a2 * b2) / (s2 * s2 * (s2 + 1.0))
        return np.abs(m1 - m2) + np.abs(np.sqrt(v1) - np.sqrt(v2))
    # jensen_shannon (5) / weighted_js (6)
    a_m, b_m = 0.5 * (a1 + a2), 0.5 * (b1 + b2)
    s1, s2 = a1 + b1, a2 + b2
    bml = bln(a_m, b_m)
    kl1m = (a1 - a_m) * (dig(a1) - dig(s1)) + (b1 - b_m) * (dig(b1) - dig(s1)) + bml - bln(a1, b1)
    kl2m = (a2 - a_m) * (dig(a2) - dig(s2)) + (b2 - b_m) * (dig(b2) - dig(s2)) + bml - bln(a2, b2)
    jsd = 0.5 * (kl1m + kl2m)
    if metric_code == 6:
        p1 = np.clip(a1 / s1, _DEFAULT_EPS, 1.0 - _DEFAULT_EPS)
        p2 = np.clip(a2 / s2, _DEFAULT_EPS, 1.0 - _DEFAULT_EPS)
        h1 = -(p1 * np.log(p1) + (1.0 - p1) * np.log1p(-p1)) / _NATURAL_LOG_2
        h2 = -(p2 * np.log(p2) + (1.0 - p2) * np.log1p(-p2)) / _NATURAL_LOG_2
        ef = np.clip(0.5 + 0.5 * (0.5 * (h1 + h2)), 0.5, 1.5)
        jsd = jsd * ef
    return np.clip(np.sqrt(np.maximum(jsd / _NATURAL_LOG_2, 0.0)), 0.0, 1.0)


def pairwise_distance_matrix(
    samples_pos: Sequence[np.ndarray],
    samples_mc: Sequence[np.ndarray],
    samples_uc: Sequence[np.ndarray],
    metric: str,
) -> Tuple[np.ndarray, List[int]]:
    """Compute symmetric distance matrix and common-position counts per upper-triangle pair."""
    key = str(metric).strip().lower()
    if key not in METRIC_CODE_MAP:
        raise ValueError(f"Unsupported metric {metric!r} for Mojo pairwise distance kernel")
    code = METRIC_CODE_MAP[key]
    n_samples = len(samples_pos)
    mat = np.zeros((n_samples, n_samples), dtype=np.float64)
    common_counts: List[int] = []

    for i in range(n_samples):
        pi = np.asarray(samples_pos[i], dtype=np.int64)
        mci = np.asarray(samples_mc[i], dtype=np.float64)
        uci = np.asarray(samples_uc[i], dtype=np.float64)
        for j in range(i + 1, n_samples):
            pj = np.asarray(samples_pos[j], dtype=np.int64)
            mcj = np.asarray(samples_mc[j], dtype=np.float64)
            ucj = np.asarray(samples_uc[j], dtype=np.float64)
            common = np.intersect1d(pi, pj, assume_unique=True)
            n_common = int(common.size)
            common_counts.append(n_common)
            if n_common == 0:
                continue
            ii = np.searchsorted(pi, common)
            jj = np.searchsorted(pj, common)
            d = _beta_distance_vec(
                mci[ii] + 1.0, uci[ii] + 1.0, mcj[jj] + 1.0, ucj[jj] + 1.0, code
            )
            finite = d[np.isfinite(d)]
            avg = float(np.mean(finite)) if finite.size else 1.0
            mat[i, j] = avg
            mat[j, i] = avg
    return mat, common_counts


def site_matrix_scatter(
    unique_pos: np.ndarray,
    n_reads: int,
    row_idx: np.ndarray,
    pos_vals: np.ndarray,
    meth_vals: np.ndarray,
) -> np.ndarray:
    """Populate (n_reads, n_sites) matrix with NaN missing using searchsorted."""
    up = np.asarray(unique_pos, dtype=np.int64)
    mat = np.full((int(n_reads), int(up.size)), np.nan, dtype=np.float64)
    if up.size == 0 or row_idx.size == 0:
        return mat
    rows = np.asarray(row_idx, dtype=np.intp)
    pos = np.asarray(pos_vals, dtype=np.int64)
    vals = np.asarray(meth_vals, dtype=np.float64)
    cols = np.searchsorted(up, pos)
    valid = (rows >= 0) & (rows < n_reads) & (cols >= 0) & (cols < up.size)
    if np.any(valid):
        vr = rows[valid]
        vc = cols[valid]
        vp = pos[valid]
        vv = vals[valid]
        exact = up[vc] == vp
        mat[vr[exact], vc[exact]] = vv[exact]
    return mat


def adjacent_pearson_r2_p(
    mat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute masked adjacent-column (i, i+1) Pearson r^2, two-sided p, and valid n."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return (
            np.zeros(0, dtype=np.float64),
            np.ones(0, dtype=np.float64),
            np.zeros(0, dtype=np.int32),
        )
    a = arr[:, :-1]
    b = arr[:, 1:]
    mask = np.isfinite(a) & np.isfinite(b)
    n_valid = mask.sum(axis=0).astype(np.int32)
    n_pairs = a.shape[1]
    out_r2 = np.zeros(n_pairs, dtype=np.float64)
    out_p = np.ones(n_pairs, dtype=np.float64)

    ok = n_valid >= 3
    if not np.any(ok):
        return out_r2, out_p, n_valid

    am = np.where(mask[:, ok], a[:, ok], 0.0)
    bm = np.where(mask[:, ok], b[:, ok], 0.0)
    cnt = n_valid[ok].astype(np.float64)
    mean_a = am.sum(axis=0) / cnt
    mean_b = bm.sum(axis=0) / cnt
    da = np.where(mask[:, ok], a[:, ok] - mean_a, 0.0)
    db = np.where(mask[:, ok], b[:, ok] - mean_b, 0.0)
    sxx = (da * da).sum(axis=0)
    syy = (db * db).sum(axis=0)
    sxy = (da * db).sum(axis=0)
    denom = np.sqrt(sxx * syy)
    nonzero = denom > 0.0
    r = np.zeros(int(ok.sum()), dtype=np.float64)
    r[nonzero] = np.clip(sxy[nonzero] / denom[nonzero], -1.0, 1.0)
    r2 = r * r
    p = np.array(
        [_pearson_pvalue(float(rv), int(nv)) if nz else 1.0 for rv, nv, nz in zip(r, n_valid[ok], nonzero)],
        dtype=np.float64,
    )
    out_r2[ok] = r2
    out_p[ok] = p
    return out_r2, out_p, n_valid


def weighted_moments(
    values: np.ndarray, weights: np.ndarray
) -> Tuple[float, float, float, float]:
    """Single-pass weighted (mean, std, skew, excess kurtosis)."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        nan = float("nan")
        return nan, nan, nan, nan
    mu = float(np.sum(w * v) / w_sum)
    d = v - mu
    d2 = d * d
    var = max(float(np.sum(w * d2) / w_sum), 0.0)
    sd = math.sqrt(var)
    if sd <= 1e-12 or not math.isfinite(sd):
        nan = float("nan")
        return mu, sd, nan, nan
    inv_sd = 1.0 / sd
    skew = float(np.sum(w * d2 * d) / w_sum) * (inv_sd ** 3)
    kurt = float(np.sum(w * d2 * d2) / w_sum) * (inv_sd ** 4) - 3.0
    return mu, sd, skew, kurt


def bh_qvalues(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values."""
    p = np.asarray(pvalues, dtype=np.float64).ravel()
    n = int(p.size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order] * (float(n) / np.arange(1, n + 1, dtype=np.float64))
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q_sorted, 0.0, 1.0)
    return out


def signed_stouffer(zscores: np.ndarray, weights: np.ndarray) -> float:
    """Weighted signed Stouffer meta-z score."""
    z = np.asarray(zscores, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    n = min(int(z.size), int(w.size))
    if n == 0:
        return 0.0
    z, w = z[:n], w[:n]
    ok = np.isfinite(z) & np.isfinite(w) & (w > 0.0)
    if not np.any(ok):
        return 0.0
    den2 = float(np.sum(w[ok] * w[ok]))
    if den2 <= 0.0:
        return 0.0
    return float(np.sum(w[ok] * z[ok]) / math.sqrt(den2))
