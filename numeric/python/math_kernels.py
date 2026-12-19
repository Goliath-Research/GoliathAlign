"""Host-reference wrappers matching ``numeric/src/math_kernels.mojo``."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def _digamma_scalar(x: float) -> float:
    if x <= 0.0:
        return 0.0
    result = 0.0
    while x < 8.0:
        result -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    return result + math.log(x) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 / 240.0))
    )


def _trigamma_scalar(x: float) -> float:
    if x <= 0.0:
        return 0.0
    result = 0.0
    while x < 8.0:
        result += 1.0 / (x * x)
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    return result + inv + 0.5 * inv2 + inv2 * inv * (
        1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 / 30.0))
    )


def digamma(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.vectorize(_digamma_scalar, otypes=[np.float64])(arr)


def trigamma(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.vectorize(_trigamma_scalar, otypes=[np.float64])(arr)


def betaln(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa, bb = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    )
    lg = np.vectorize(math.lgamma, otypes=[np.float64])
    return lg(aa) + lg(bb) - lg(aa + bb)


def norm_sf(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    s2 = math.sqrt(2.0)
    return np.vectorize(lambda v: 0.5 * math.erfc(v / s2), otypes=[np.float64])(arr)


def linear_interp_on_grid(
    query: np.ndarray, grid: np.ndarray, values: np.ndarray
) -> np.ndarray:
    q = np.clip(np.asarray(query, dtype=np.float64).ravel(), 0.0, 1.0)
    g = np.asarray(grid, dtype=np.float64).ravel()
    v = np.asarray(values, dtype=np.float64).ravel()
    if g.size < 2:
        return np.zeros_like(q)
    idx = np.clip(np.searchsorted(g, q, side="right") - 1, 0, g.size - 2)
    widths = np.maximum(g[idx + 1] - g[idx], 1e-20)
    t = np.clip((q - g[idx]) / widths, 0.0, 1.0)
    return (1.0 - t) * v[idx] + t * v[idx + 1]


def cdf_linear_interp_batch(
    cdf_at_edges: np.ndarray,
    bin_edges: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    cdf = np.asarray(cdf_at_edges, dtype=np.float64)
    edges = np.asarray(bin_edges, dtype=np.float64)
    g = np.clip(np.asarray(grid, dtype=np.float64).ravel(), 0.0, 1.0)
    if cdf.ndim == 1:
        cdf = cdf.reshape(1, -1)
    n_edges = int(edges.shape[0])
    if n_edges < 2 or g.size == 0:
        return np.zeros((cdf.shape[0], max(int(g.size), 0)), dtype=np.float64)
    idx = np.clip(np.searchsorted(edges, g, side="right") - 1, 0, n_edges - 2)
    widths = np.maximum(edges[idx + 1] - edges[idx], 1e-20)
    t = np.clip((g - edges[idx]) / widths, 0.0, 1.0)
    out = (1.0 - t) * cdf[:, idx] + t * cdf[:, idx + 1]
    return np.clip(out, 0.0, 1.0)


def histograms_to_dense(
    n_tiles: int,
    n_states: int,
    row_tile_slot: np.ndarray,
    row_pattern_id: np.ndarray,
    row_count: np.ndarray,
) -> np.ndarray:
    dense = np.zeros((n_tiles, n_states), dtype=np.float64)
    slots = np.asarray(row_tile_slot, dtype=np.intp)
    pids = np.asarray(row_pattern_id, dtype=np.intp)
    cnts = np.asarray(row_count, dtype=np.float64)
    ok = (slots >= 0) & (slots < n_tiles) & (pids >= 0) & (pids < n_states)
    np.add.at(dense, (slots[ok], pids[ok]), cnts[ok])
    return dense


def fit_ising_batch(
    hist_dense: np.ndarray,
    design_s: np.ndarray,
    *,
    max_iter: int = 50,
    tol: float = 1e-6,
    l2: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched Newton moment-matching Ising fit matching ``math_kernels.mojo``."""
    h = np.asarray(hist_dense, dtype=np.float64)
    s = np.asarray(design_s, dtype=np.float64)
    n_tiles = int(h.shape[0])
    n_features = int(s.shape[1])
    totals = np.maximum(h.sum(axis=1, keepdims=True), 1.0)
    e_emp = (h / totals) @ s
    theta = np.zeros((n_tiles, n_features), dtype=np.float64)
    eye = np.eye(n_features, dtype=np.float64)
    converged = np.zeros(n_tiles, dtype=bool)
    for _ in range(int(max_iter)):
        logits = theta @ s.T
        shifted = logits - logits.max(axis=1, keepdims=True)
        expv = np.exp(shifted)
        prob = expv / expv.sum(axis=1, keepdims=True)
        e_mod = prob @ s
        diff = e_emp - e_mod
        if n_tiles and float(np.max(np.linalg.norm(diff, axis=1))) < float(tol):
            converged[:] = True
            break
        centered = s[None, :, :] - e_mod[:, None, :]
        cov = np.einsum("ts,tsf,tsg->tfg", prob, centered, centered) + float(l2) * eye[None, :, :]
        try:
            step = np.linalg.solve(cov, diff[:, :, None])[..., 0]
        except np.linalg.LinAlgError:
            step = diff
        theta = theta + step
    logits = theta @ s.T
    m = logits.max(axis=1, keepdims=True)
    expv = np.exp(logits - m)
    z = expv.sum(axis=1, keepdims=True)
    prob = expv / z
    log_z = np.log(z[:, 0]) + m[:, 0]
    if not np.all(converged):
        diff = e_emp - (prob @ s)
        converged = np.linalg.norm(diff, axis=1) < float(tol)
    return theta, prob, log_z, converged
