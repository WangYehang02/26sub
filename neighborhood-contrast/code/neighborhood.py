"""Relative angular information in incoming neighborhoods. No labels or trained models."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from polar_gap import simple_graph


def _radius(x, block):
    active = np.max(x, axis=0) != np.min(x, axis=0)
    lengths = np.zeros(len(x), float)
    count = 0
    for j in range(0, x.shape[1], block):
        v = x[:, j : j + block].astype(float, order="C")
        if not np.isfinite(v).all():
            raise ValueError("Non-finite attribute")
        v[:, ~active[j : j + block]] = 0.0
        lengths += np.einsum("ij,ij->i", v, v)
        count += np.count_nonzero(v)
    if not np.isfinite(lengths).all():
        raise ValueError("Rescale the feature matrix to avoid overflow")
    return np.sqrt(lengths), active, count


def _pairs(z, transition, ids):
    c = transition @ z
    if isinstance(z, csr_matrix):
        z = z[ids]
        a = np.asarray(z.sum(0)).ravel() / len(ids)
        b = np.asarray(c.sum(0)).ravel() / len(ids)
        return np.array(
            [
                z.multiply(c).sum() / len(ids) - a @ b,
                z.multiply(z).sum() / len(ids) - a @ a,
                c.multiply(c).sum() / len(ids) - b @ b,
            ]
        )
    center = z[ids]
    center -= center.mean(0)
    c -= c.mean(0)
    pair = lambda a, b: np.einsum("ij,ij->", a, b) / len(ids)
    return np.array([pair(center, c), pair(center, center), pair(c, c)])


def diagnostic(x, edge_index, block=64, transform="log"):
    """Select A iff angular savings beat the magnitude of radial savings.

    Each recipient with incoming neighbors has equal mass. The reference process
    assigns whole contexts to recipients uniformly at random. Degeneracy and
    numerical ties select M. The auxiliary bounds never change this decision.
    """
    x = np.asarray(x)
    if (
        x.ndim != 2
        or min(x.shape) < 1
        or x.dtype.kind not in "fiu"
        or not isinstance(block, int)
        or block < 1
    ):
        raise ValueError("Expected a finite matrix and positive integer block width")
    if transform not in ("log", "linear", "sqrt"):
        raise ValueError("Unknown radius transform")
    n, d = x.shape
    r, active, count = _radius(x, block)
    med = float(np.median(r[r > 0])) if np.any(r) else 0.0
    a = simple_graph(edge_index, n).T.tocsr()
    deg = np.diff(a.indptr)
    ids = np.flatnonzero(deg)
    k = len(ids)
    meta = dict(
        transform=transform,
        n=n,
        edges=int(a.nnz),
        recipients=k,
        active=int(active.sum()),
        median=med,
    )
    if k < 2 or med == 0.0:
        return dict(
            **meta,
            radius_max=0.0,
            cov_z=0.0,
            cov_r=0.0,
            angular_gain=0.0,
            radial_gain=0.0,
            difference=0.0,
            normalizer=0.0,
            score=0.0,
            view="M",
            upper_tail_bound=1.0,
            replacements=0,
            tolerance=0.0,
        )
    ratio = r / med
    radius = {"linear": lambda u: u, "log": np.log1p, "sqrt": np.sqrt}[transform](ratio)
    weight = np.divide(radius, r, out=np.zeros(n), where=r > 0)
    if k != n:
        a = a[ids]
    # Row-normalization on the coalesced, loop-free arc set.
    a.data[:] = np.repeat(1.0 / deg[ids], deg[ids])
    rstats = _pairs(radius[:, None], a, ids)
    zstats = np.zeros(3)
    if count < 0.1 * x.size and d >= 64 and x.size < 600000000:
        q = csr_matrix(x, dtype=float)
        q.data *= active[q.indices]
        q.eliminate_zeros()
        zstats += _pairs(q.multiply(weight[:, None]).tocsr(), a, ids)
    else:
        for j in range(0, d, block):
            q = x[:, j : j + block].astype(float, order="C")
            q[:, ~active[j : j + block]] = 0.0
            q *= weight[:, None]
            zstats += _pairs(q, a, ids)
    cz, cr = float(zstats[0]), float(rstats[0])
    vs, vt = np.maximum(zstats[1:], 0.0) + 2 * np.maximum(rstats[1:], 0.0)
    den = float(np.sqrt(vs * vt))
    gap = cz - 2 * max(cr, 0.0)
    mx = float(radius.max())
    tol = 256 * np.finfo(float).eps * max(mx * mx, den)
    if not np.isfinite([gap, den, tol]).all():
        raise ArithmeticError("Non-finite moment")
    resolved = den > tol and abs(gap) > tol
    val = float(gap / den) if resolved else 0.0
    if abs(val) > 1.000001:
        raise ArithmeticError("Ill-conditioned comparison")
    # One-sided bound for the positive tail only. No hypothesis test is needed.
    bound = 1.0 / (1.0 + (k - 1) * val * val) if val > 0 else 1.0
    # Fixed in-degrees. Each replacement changes either covariance contrast by
    # at most 6 max(R)^2 / (k min(d)). Strict inequality protects the sign.
    maxstep = 6 * mx * mx / (k * int(deg[ids].min()))
    cert = max(0, int(np.ceil((abs(gap) - tol) / maxstep)) - 1) if resolved else 0
    return dict(
        **meta,
        radius_max=mx,
        cov_z=cz,
        cov_r=cr,
        angular_gain=2 * (cz - cr),
        radial_gain=2 * cr,
        difference=2 * gap,
        normalizer=2 * den,
        score=val,
        view="A" if val > 0 else "M",
        upper_tail_bound=bound,
        replacements=cert,
        tolerance=tol,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph", type=Path)
    a = p.parse_args()
    with np.load(a.graph, allow_pickle=False) as h:
        if set(h.files) != {"x", "edge_index"}:
            raise ValueError("Input-only archive required")
        print(json.dumps(diagnostic(h["x"], h["edge_index"]), indent=2))
