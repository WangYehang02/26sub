"""Sensitivity to permitted sender transformations under the same two endpoint laws."""

import numpy as np
from neighborhood import _radius
from polar_gap import simple_graph
from context_space import project

DIRECTIONS = ("shared", "reflection", "orthogonal")
RADIUS = ("affine", "lipschitz")
METHODS = tuple(a + "_" + b for a in DIRECTIONS for b in RADIUS)
CANONICAL = METHODS[0]


def radial_costs(r, mass):
    """Return signed twice covariance and its 1-Lipschitz envelope."""
    r = np.asarray(r, dtype=float)
    m = np.asarray(mass, dtype=float)
    if (
        r.ndim != 1
        or m.shape != r.shape
        or not len(r)
        or not (np.isfinite(r).all() and np.isfinite(m).all())
    ):
        raise ValueError("Expected equal-length finite vectors")
    if abs(m.sum()) > 2e-12 * max(1, np.abs(m).sum()):
        raise ValueError("Sender weights must sum to zero")
    order = np.argsort(r, kind="stable")
    span = np.diff(r[order])
    # Gaps inside ties vanish, and a prefix and complementary tail have opposite mass.
    prefix = np.cumsum(m[order])[:-1]
    signed = 2.0 * (m @ r)
    upper = 2.0 * (span @ np.abs(prefix))
    if upper + 1e-10 * max(1, abs(signed)) < abs(signed):
        raise ArithmeticError("Nonlinear envelope below its affine subfamily")
    return float(signed), float(max(upper, abs(signed)))


def angular_costs(cross, signed):
    """Cross-covariance is in the sender/receiver convention. Trace is invariant to transpose."""
    trace = float(np.trace(cross))
    nuclear = float(np.linalg.svd(cross, compute_uv=False).sum())
    return (2 * trace - signed, 2 * abs(trace) - signed, 2 * max(abs(trace), nuclear) - signed)


def measure(x, edges):
    """Return all six choices. Reuse one projection and one sparse transition."""
    n = len(x)
    adj = simple_graph(edges, n).T.tocsr()
    deg = np.diff(adj.indptr)
    ids = np.flatnonzero(deg)
    k = len(ids)
    r = _radius(x, 64)[0]
    if k < 2 or not np.any(r):
        return dict(
            radial=0.0,
            envelope=0.0,
            angular=0.0,
            reflected=0.0,
            rotated=0.0,
            tol=0.0,
            **{m: "M" for m in METHODS},
        )
    radius = np.log1p(r / np.median(r[r > 0]))
    u = project(x)
    length = np.sqrt(np.einsum("ij,ij->i", u, u, dtype=float))
    lost = (length == 0) & (radius > 0)
    if lost.any():
        u = np.column_stack([u, lost.astype(np.float32)])
        length[lost] = 1.0
    z = u.astype(float)
    del u
    z *= np.divide(radius, length, out=np.zeros(n), where=length > 0)[:, None]
    tr = adj if k == n else adj[ids]
    tr.data[:] = np.repeat(1.0 / deg[ids], deg[ids])
    delta_r = radius[ids] - np.mean(radius[ids])
    mass = tr.T @ (delta_r / k)
    signed, upper = radial_costs(radius, mass)
    # Use centered batches to avoid retaining several full floating-point copies.
    mean_in = np.zeros(z.shape[1], float)
    mean_out = np.zeros_like(mean_in)
    for start in range(0, k, 65536):
        s = slice(start, start + 65536)
        mean_in += z[ids[s]].sum(0)
        mean_out += (tr[s] @ z).sum(0)
    mean_in /= k
    mean_out /= k
    cross = np.zeros((z.shape[1], z.shape[1]), float)
    norm1 = norm2 = 0.0
    for start in range(0, k, 65536):
        s = slice(start, start + 65536)
        a = z[ids[s]] - mean_in
        b = (tr[s] @ z) - mean_out
        cross += a.T @ b
        norm1 += np.einsum("ij,ij->", a, a)
        norm2 += np.einsum("ij,ij->", b, b)
    ag = angular_costs(cross / k, signed)
    rad = (abs(signed), upper)
    norm1 += 2 * delta_r.dot(delta_r)
    norm2 += 2 * k * np.var(tr @ radius)
    scale = np.sqrt(norm1 * norm2) / k
    tol = 256 * np.finfo(float).eps * max(scale, radius.max() ** 2)
    options = {
        d + "_" + h: ("A" if scale > tol and aa - rr > 2 * tol else "M")
        for d, aa in zip(DIRECTIONS, ag)
        for h, rr in zip(RADIUS, rad)
    }
    return dict(
        radial=signed,
        envelope=upper,
        angular=ag[0],
        reflected=ag[1],
        rotated=ag[2],
        tol=2 * tol,
        **options,
    )
