"""Angular and radial contributions to edge assortativity."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix


def simple_graph(edge_index, n):
    edges = np.asarray(edge_index)
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("edge_index must be a two-row integer array")
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError("Out-of-range edge")
    s, t = edges
    keep = s != t
    a = csr_matrix((np.ones(int(keep.sum()), np.float64), (s[keep], t[keep])), shape=(n, n))
    a.data.fill(1.0)
    return a


def diagnostic(x, edge_index, transform="log", block=64, adjacency=None):
    x = np.asarray(x)
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype.kind not in "fiu" or block < 1:
        raise ValueError("Expected a finite matrix and positive block width")
    n, d = x.shape
    if transform not in ("log", "linear", "sqrt"):
        raise ValueError("Expected log, linear, or sqrt")
    a = simple_graph(edge_index, n) if adjacency is None else adjacency
    m = a.nnz
    active = np.max(x, axis=0) != np.min(x, axis=0)
    ss = np.zeros(n)
    fill = 0
    for j in range(0, d, block):
        b = x[:, j : j + block].astype(float)
        if not np.isfinite(b).all():
            raise ValueError("Non-finite attributes")
        b[:, ~active[j : j + block]] = 0
        ss += np.einsum("ij,ij->i", b, b)
        fill += np.count_nonzero(b)
    original = np.sqrt(ss)
    median = float(np.median(original[original > 0])) if original.any() else 0.0
    info = dict(
        transform=transform, n=int(n), edges=int(m), active=int(active.sum()), median=median
    )
    if m < 2 or not median:
        return dict(
            **info,
            dot_cov=0.0,
            radius_cov=0.0,
            radial_gain=0.0,
            angular_gain=0.0,
            difference=0.0,
            normalizer=0.0,
            score=0.0,
            bound=1.0,
            view="M",
        )
    rel = original / median
    radius = {"log": np.log1p, "linear": lambda z: z, "sqrt": np.sqrt}[transform](rel)
    weight = np.divide(radius, original, out=np.zeros(n), where=original > 0)
    source = np.diff(a.indptr).astype(float) / m
    target = np.bincount(a.indices, minlength=n).astype(float) / m
    # Compute the two endpoint means and the trace of cross-covariance.
    # CSR is especially helpful for high-dimensional sparse attributes.
    dot = src_sq = tgt_sq = 0.0
    if fill < 0.1 * x.size and d >= 64:
        sparse = csr_matrix(x, dtype=np.float64)
        sparse.data *= active[sparse.indices]
        sparse.eliminate_zeros()
        sparse = sparse.multiply(weight[:, None]).tocsr()
        left = sparse.T @ source
        right = sparse.T @ target
        dot = float(sparse.multiply(a @ sparse).sum() / m - left @ right)
        src_sq = float(left @ left)
        tgt_sq = float(right @ right)
    else:
        for j in range(0, d, block):
            b = x[:, j : j + block].astype(float, order="C")
            b[:, ~active[j : j + block]] = 0
            b *= weight[:, None]
            left = source @ b
            right = target @ b
            dot += float(np.einsum("ij,ij->", b, a @ b) / m - left @ right)
            src_sq += float(left @ left)
            tgt_sq += float(right @ right)
    mu = float(source @ radius)
    nu = float(target @ radius)
    var_s = float(source @ (radius * radius))
    var_t = float(target @ (radius * radius))
    rc = float((radius - mu) @ (a @ (radius - nu)) / m)
    # Extended feature is [vector, sqrt(2)*radius]; last inner product is subtracted.
    b1 = max(0.0, 3 * var_s - src_sq - 2 * mu * mu)
    b2 = max(0.0, 3 * var_t - tgt_sq - 2 * nu * nu)
    den = np.sqrt(b1 * b2)
    gap = dot - 2 * rc
    # Numerically unresolved gaps, including a constant endpoint, fall back to M.
    tol = 128 * np.finfo(float).eps * max(var_s, var_t)
    if den <= tol or abs(gap) <= tol:
        val = 0.0
    else:
        val = float(gap / den)
    if not np.isfinite(val) or abs(val) > 1 + 1.0e-6:
        raise ArithmeticError("Ill-conditioned polar contrast")
    bound = 1.0 / (1.0 + (m - 1) * val**2)
    return dict(
        **info,
        dot_cov=dot,
        radius_cov=rc,
        radial_gain=2 * rc,
        angular_gain=2 * (dot - rc),
        difference=2 * gap,
        normalizer=2 * den,
        score=val,
        bound=bound,
        view="A" if val > 0 else "M",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph", type=Path)
    a = p.parse_args()
    with np.load(a.graph, allow_pickle=False) as h:
        print(json.dumps(diagnostic(h["x"], h["edge_index"]), indent=2))
