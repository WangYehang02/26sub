"""Compare angular and radial distance gains in the angular context coordinates."""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from neighborhood import _radius, _pairs
from polar_gap import simple_graph


def project(x, width=64, seed=1729):
    n, d = x.shape

    def unit(a):
        size = np.sqrt(np.einsum("ij,ij->i", a, a, dtype=np.float64))
        return a / np.where(size > 0, size, 1.0).astype(np.float32)[:, None]

    a = unit(np.asarray(x, dtype=np.float32))
    k = min(width, d - 1, n - 1)
    if k > 0 and np.any(a):
        a = unit(
            TruncatedSVD(n_components=k, n_iter=7, random_state=seed).fit_transform(
                csr_matrix(a)
            )
        )
    return a


def diagnostic(x, edge_index, projection=None):
    n, d = x.shape
    r, mask, count = _radius(x, 64)
    median = float(np.median(r[r > 0])) if r.any() else 0.0
    z = project(x) if projection is None else projection
    adj = simple_graph(edge_index, n).T.tocsr()
    deg = np.diff(adj.indptr)
    ids = np.flatnonzero(deg)
    if len(ids) < 2 or not median:
        return dict(
            cov_z=0.0,
            cov_r=0.0,
            angular_gain=0.0,
            radial_gain=0.0,
            score=0.0,
            view="M",
            zero=0,
            difference=0.0,
            normalizer=0.0,
            median=median,
            recipients=len(ids),
            edges=int(adj.nnz),
            radius_max=0.0,
            upper_tail_bound=1.0,
            replacements=0,
            tolerance=0.0,
        )
    a = adj[ids] if len(ids) != n else adj
    a.data[:] = np.repeat(1.0 / deg[ids], deg[ids])
    radius = np.log1p(r / median)
    length = np.sqrt(np.einsum("ij,ij->i", z, z, dtype=float))
    lost = (length == 0) & (radius > 0)
    # Retain the radius at a zero projection via one shared extra direction.
    if lost.any():
        z = np.column_stack([z, lost.astype(np.float32)])
        length[lost] = 1.0
    z = z.astype(float)
    z *= np.divide(radius, length, out=np.zeros_like(r), where=length > 0)[:, None]
    zs = _pairs(z, a, ids)
    rs = _pairs(radius[:, None], a, ids)
    gap = zs[0] - 2 * max(rs[0], 0)
    scale = np.sqrt(np.prod(np.maximum(0, zs[1:] + 2 * rs[1:])))
    tol = np.finfo(float).eps * 256 * max(scale, radius.max() ** 2)
    score = gap / scale if abs(gap) > tol and scale > tol else 0.0
    largest = float(radius.max())
    step = 6 * largest**2 / (len(ids) * int(deg[ids].min()))
    # This certificate holds for the exact sign with the coordinates fixed.
    certified = max(0, int(np.ceil((abs(gap) - tol) / step)) - 1) if score else 0
    tail = 1 / (1 + (len(ids) - 1) * score**2) if score > 0 else 1.0
    return dict(
        cov_z=float(zs[0]),
        cov_r=float(rs[0]),
        angular_gain=float(2 * (zs[0] - rs[0])),
        radial_gain=float(2 * rs[0]),
        score=float(score),
        view="A" if score > 0 else "M",
        zero=int(lost.sum()),
        difference=float(2 * gap),
        normalizer=float(2 * scale),
        median=median,
        recipients=len(ids),
        edges=int(a.nnz),
        radius_max=largest,
        upper_tail_bound=float(tail),
        replacements=certified,
        tolerance=float(tol),
    )
