"""Decompose the geometry by recipient degree. For mechanism checks only."""

import numpy as np
from scipy.sparse import csr_matrix
from polar_gap import simple_graph
from context_space import project
from neighborhood import _radius

OPTIONS = ("joint", "exact_within", "exact_between", "log_within", "log_between")


def group_statistics(own, contexts, groups):
    """Columns are the vector z, followed by the scalar R. No centering across strata."""
    n = len(groups)
    if (
        own.shape != contexts.shape
        or own.ndim != 2
        or len(own) != n
        or n == 0
        or own.shape[1] < 2
        or not np.all(np.isfinite(own))
        or not np.all(np.isfinite(contexts))
    ):
        raise ValueError("Mismatched node or context arrays")
    _, ids, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    count = len(sizes)
    matrix = csr_matrix((np.ones(n), (ids, np.arange(n))), shape=(count, n))
    left = (matrix @ own) / sizes[:, None]
    right = (matrix @ contexts) / sizes[:, None]
    products = lambda x, y: np.einsum("ij,ij->j", x, y, optimize=False)
    a, b = own.mean(0), contexts.mean(0)
    between = products((left - a) * sizes[:, None], right - b) / n
    global_cross = np.zeros_like(a)
    within = np.zeros_like(a)
    for start in range(0, n, 65536):
        sl = slice(start, start + 65536)
        global_cross += products(own[sl] - a, contexts[sl] - b)
        within += products(own[sl] - left[ids[sl]], contexts[sl] - right[ids[sl]])
    global_cross /= n
    within /= n
    np.testing.assert_allclose(within + between, global_cross, atol=1e-10, rtol=1e-10)
    split = lambda c: (float(c[:-1].sum()), float(c[-1]))
    coverage = float(1 - np.sum(sizes == 1) / n)
    return count, coverage, split(global_cross), split(between), split(within)


def from_pairs(current, context, deg, tol):
    result = {}
    for name, groups in (("exact", deg), ("log", np.floor(np.log2(deg)).astype(int))):
        count, coverage, full, bt, wi = group_statistics(current, context, groups)
        result[name + "_groups"] = count
        result[name + "_coverage"] = coverage
        for suffix, (z, r) in [
            ("joint", full),
            (name + "_between", bt),
            (name + "_within", wi),
        ]:
            result[suffix + "_a"] = 2 * (z - r)
            result[suffix + "_r"] = 2 * r
            result[suffix] = "A" if z - 2 * max(r, 0) > tol else "M"
    result["tol"] = 2 * tol
    return result


def measures(x, edges):
    n = len(x)
    radius = _radius(x, 64)[0]
    tr = simple_graph(edges, n).T.tocsr()
    d = np.diff(tr.indptr)
    ids = np.flatnonzero(d)
    if not len(ids):
        empty = {k: "M" for k in OPTIONS}
        empty.update({k + "_" + j: 0.0 for j in ("a", "r") for k in OPTIONS})
        return dict(
            **empty, exact_groups=0, log_groups=0, exact_coverage=0.0, log_coverage=0.0, tol=0.0
        )
    if not radius.any() or len(ids) == 1:
        a = np.zeros((len(ids), 2), float)
        return from_pairs(a, a, d[ids], 0.0)
    r = np.log1p(radius / np.median(radius[radius > 0]))
    u = project(x)
    length = np.sqrt(np.einsum("ij,ij->i", u, u, dtype=float))
    lost = (length == 0) & (r > 0)
    if lost.any():
        u = np.column_stack([u, lost.astype(np.float32)])
        length[lost] = 1.0
    z = np.empty((n, u.shape[1] + 1))
    z[:, :-1] = u
    del u
    z[:, :-1] *= np.divide(r, length, out=np.zeros(n), where=length > 0)[:, None]
    z[:, -1] = r
    if len(ids) != n:
        tr = tr[ids]
    tr.data[:] = np.repeat(1.0 / d[ids], d[ids])
    context = tr @ z
    del tr
    if len(ids) != n:
        z = z[ids]

    def scale(a):
        var = np.var(a, axis=0)
        return var.sum() + var[-1]

    scale0 = np.sqrt(scale(z) * scale(context))
    tol = 256 * np.finfo(float).eps * max(scale0, r.max() ** 2)
    return from_pairs(z, context, d[ids], tol)
