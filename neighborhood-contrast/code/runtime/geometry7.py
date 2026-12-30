"""Numerical reference for the two fixed feature maps in the appendix."""

from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

if __name__ == "geometry7":
    sys.path.append(str(Path(__file__).resolve().parents[1]))
from context_space import project
from polar_gap import simple_graph
from weighted_control import coordinates


def midrank(x):
    a = np.ravel(x).astype(np.float64, copy=False)
    if not np.all(np.isfinite(a)):
        raise ValueError("Percentiles require finite data")
    if a.size <= 1:
        return np.ones_like(a) / 2
    r = rankdata(a, method="average")
    return (r - 1) / (a.size - 1)


def standardize(x):
    m = x.mean(axis=0)
    denominator = x.std(axis=0).clip(min=0.000001)
    return ((x - m) / denominator).clip(-6.0, 6.0).astype("f4")


def _slices(n, step):
    for j in range(0, n, step):
        yield slice(j, j + step)


def _squares(a):
    return np.einsum("nd,nd->n", a, a, dtype=float)


def _lengths(x, transform):
    """Squared lengths for the three different definitions of scale."""
    width = 96 if transform == "rarity" else 128
    result = np.zeros(len(x))
    for columns in _slices(x.shape[1], width):
        a = x[:, columns].astype(float)
        if transform != "original":
            a -= np.median(a, axis=0)
        if transform == "rarity":
            rms = np.mean(np.square(a), axis=0) ** 0.5
            rms[rms == 0] = 1
            a = np.arcsinh(a / rms)
        result += _squares(a)
    return result


def _incoming(e, n):
    s, t = e.astype("int64", copy=False)
    use = s != t
    s, t = s[use], t[use]
    mat = csr_matrix((np.ones(t.shape, dtype="f4"), (t, s)), shape=(n, n))
    return mat, np.bincount(t, minlength=n), s, t


def _arc_dot(unit, s, t, width):
    out = np.empty(len(t), np.float32)
    for ix in _slices(len(t), width):
        left, right = unit[s[ix]], unit[t[ix]]
        out[ix] = np.einsum("bd,bd->b", left, right)
    return out.clip(-1, 1)


def neighbor_advantage(z, context, degree, observed):
    occupied = np.flatnonzero(degree)
    level = np.log2(degree[occupied]).astype(np.int64)
    valid = np.zeros(len(z), bool)
    adv = np.array(observed, dtype=float, copy=True)
    for b in np.unique(level):
        items = occupied[level == b]
        if items.size > 1:
            group = context[items]
            peers = (np.sum(group, axis=0, dtype=float) - group) / (items.size - 1)
            adv[items] -= np.einsum("id,id->i", z[items], peers)
            valid[items] = True
    return adv, valid


def mismatch_percentile(advantage, comparable):
    pct = np.full(len(advantage), 0.5)
    pct[comparable] = midrank(-advantage[comparable])
    return midrank(pct)


def graph_reference(x, edge_index):
    """Original, degree-conditioned decision, used only by the comparator."""
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Require nonempty finite node attributes")
    varying = x.min(axis=0) != x.max(axis=0)
    radii = np.zeros(len(x), dtype=float)
    total = 0.0
    for section in _slices(x.shape[1], 96):
        slab = x[:, section].astype(float)[:, varying[section]]
        radii += _squares(slab)
        total += slab.var(axis=0).sum()
    radii = np.sqrt(radii)
    share = float(np.clip(radii.var() / total, 0, 1)) if total > 0 else 1.0
    u = coordinates(x, radii, varying, "legacy").astype("f4")
    mat = simple_graph(edge_index, len(x)).T.tocsr().astype("f4")
    deg = np.diff(mat.indptr)
    ctx = (mat @ u) / deg.clip(min=1)[:, None].astype("f4")
    actual = np.einsum("bd,bd->b", u, ctx, dtype=float)
    gap, valid = neighbor_advantage(u, ctx, deg, actual)
    h = np.sign(gap[valid]).mean() if valid.any() else 0.0
    return {
        "n_comparable": int(valid.sum()),
        "comparable_fraction": float(valid.mean()),
        "radial_share": share,
        "varying_features": int(varying.sum()),
        "graph_predictability": float(np.maximum(0, h)),
    }


def _local_gap(u, graph):
    mat, deg, s, t = graph
    total = np.zeros(len(u), float)
    np.add.at(total, t, _arc_dot(u, s, t, 8192))
    count = deg.clip(min=1)
    return neighbor_advantage(u, (mat @ u) / count[:, None], deg, total / count)


def _node_mismatch(x, edge_index, degree, projection=None):
    u = project(x) if projection is None else projection
    graph = _incoming(edge_index, len(x))
    if not np.array_equal(graph[1], degree):
        raise ValueError("Inconsistent arc counts")
    return mismatch_percentile(*_local_gap(u, graph))


def _arc_gap(x, graph):
    _, deg, s, t = graph
    if not len(t):
        return np.full(len(x), 0.5)
    den = np.sqrt(_squares(x))
    den[den == 0] = 1.0
    raw_unit = x / den.astype("f4")[:, None]
    sims = _arc_dot(raw_unit, s, t, max(1, 2_000_000 // x.shape[1]))
    score = np.bincount(t, 0.5 - midrank(sims), minlength=len(x))
    return midrank(score / np.sqrt(deg.clip(min=1)))


def angular_scale(norm2, degree):
    def share(x):
        total = x.sum()
        return x / total if total > 0 else np.zeros(len(x))

    return midrank(share(norm2) + share(degree))


def magnitude_scale(x, edges):
    src, dst = edges.astype("int64", copy=False)
    lengths = np.sqrt(_lengths(x, "centered"))
    local = np.bincount(dst, lengths[src], minlength=len(x))
    deg = np.bincount(dst, minlength=len(x))
    smoothed = local / deg.clip(min=1)
    return midrank(0.5 * (lengths + smoothed))


def branch_of(predictable, gamma):
    return "angular" if predictable and gamma < 0.5 else "magnitude"


def _angular(x, e, u):
    graph = _incoming(e, len(x))
    mat, deg, _, _ = graph
    if u is None:
        u = project(x)
    if u.ndim != 2 or len(u) != len(x) or u.dtype != np.float32 or not np.all(np.isfinite(u)):
        raise ValueError("Invalid normalized context directions")
    P = mismatch_percentile(*_local_gap(u, graph))
    D = _arc_gap(x, graph)
    sq = _lengths(x, "original")
    lengths = sq**0.5
    floor = max(0.01 * np.median(lengths), 1e-10)
    count = deg.clip(min=1)
    signals = [np.log1p(deg), np.log(lengths.clip(min=floor)), P, D]
    signals.extend((mat @ v) / count for v in (P, D))
    return dict(
        scale=angular_scale(sq, deg),
        P=P,
        D=D,
        pool=0.5 * (P + D),
        features=standardize(np.stack(signals, axis=-1)),
    )


def _magnitude(x, e):
    unusual = midrank(_lengths(x, "rarity"))
    centered = x - np.median(x, axis=0)
    scale = x.std(axis=0, dtype=float).clip(min=1e-7)
    a = np.arcsinh(centered / scale)
    if a.shape[1] > 64:
        matrix = np.random.default_rng(41).standard_normal(size=(a.shape[1], 32))
        a = np.matmul(a, matrix) / np.sqrt(a.shape[1])
    return dict(scale=magnitude_scale(x, e), A=unusual, pool=unusual, features=standardize(a))


def fields(x, edges, branch=None, projection=None):
    if (
        x.ndim != 2
        or x.shape[0] < 4
        or x.shape[1] < 2
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or edges.ndim != 2
        or edges.shape[0] != 2
        or edges.dtype.kind not in "iu"
        or (edges.size and (edges.min() < 0 or edges.max() >= len(x)))
    ):
        raise ValueError("Invalid attributes or arcs")
    diag = {}
    if branch is None:
        diag = graph_reference(x, edges)
        cutoff = 2 / np.sqrt(max(1, diag["n_comparable"]))
        branch = branch_of(diag["graph_predictability"] > cutoff, diag["radial_share"])
    if branch == "angular":
        data = _angular(x, edges, projection)
    elif branch == "magnitude":
        data = _magnitude(x, edges)
    else:
        raise ValueError("Unknown representation")
    return dict(branch=branch, diagnostics=diag, **data)
