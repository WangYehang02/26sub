"""Fixed row gains and selector controls."""

import numpy as np
from geometry7 import graph_reference
from context_space import project, diagnostic
from neighborhood import diagnostic as before, _radius, _pairs
from polar_gap import simple_graph

RULES = (
    "H0",
    "clip99",
    "clip999",
    "logH",
    "logProjectedH",
    "LinearShared",
    "RawNode",
    "Shared",
    "A",
    "M",
)


def gain(n, trial, digest, level):
    rng = np.random.default_rng([20270102, trial, int(digest[:8], 16)])
    q = rng.standard_normal(n)
    if level == "batch":
        count = int(np.ceil(0.02 * n))
        a = np.ones(n)
        a[np.argsort(q)[-count:]] = 10.0
        return a
    return np.exp(q * {"log05": 0.5, "log10": 1.0}[level])


def ratio(radius, lengths, x, mask=None):
    w = np.divide(radius, lengths, out=np.zeros_like(radius), where=lengths > 0)
    n = len(radius)
    mu2 = 0.0
    for j in range(0, x.shape[1], 64):
        b = x[:, j : j + 64].astype(float, order="C")
        if mask is not None:
            b[:, ~mask[j : j + 64]] = 0.0
        v = w @ b / n
        mu2 += v @ v
    total = np.mean(radius**2) - mu2
    return float(radius.var() / total) if total > 1e-14 * np.mean(radius**2) else 1.0


def study(x, e):
    h = graph_reference(x, e)
    r, active, _ = _radius(x, 64)
    med = np.median(r[r > 0])
    u = project(x)
    l = np.linalg.norm(u.astype(float), axis=1)
    bad = (l == 0) & (r > 0)
    if bad.any():
        u = np.column_stack((u, bad.astype(np.float32)))
        l[bad] = 1.0
    radius = np.log1p(r / med)
    h_ok = h["graph_predictability"] > 2 / np.sqrt(max(1, h["n_comparable"]))
    q99, q999 = np.quantile(r[r > 0], [0.99, 0.999])
    gamma = dict(
        H0=h["radial_share"],
        clip99=ratio(np.minimum(r, q99), r, x, active),
        clip999=ratio(np.minimum(r, q999), r, x, active),
        logH=ratio(radius, r, x, active),
        logProjectedH=ratio(radius, l, u),
    )
    top = sorted({max(1, int(np.ceil(len(r) * f))) for f in (0.001, 0.01)})
    rdesc = np.sort(r)[::-1] ** 2
    row = dict(
        h=h["graph_predictability"],
        above_h=int(h_ok),
        max_to_med=r.max() / med,
        top1=rdesc[0] / rdesc.sum(),
        top_001=rdesc[: top[0]].sum() / rdesc.sum(),
        top_01=rdesc[: top[-1]].sum() / rdesc.sum(),
    )
    for k, a in gamma.items():
        row[k] = "A" if h_ok and a < 0.5 else "M"
        row["gamma_" + k] = a
    z = diagnostic(x, e, u)
    row.update(Shared=z["view"], score=z["score"], RawNode=before(x, e)["view"], A="A", M="M")
    a = simple_graph(e, len(x)).T.tocsr()
    deg = np.diff(a.indptr)
    ids = np.flatnonzero(deg)
    if len(ids) != len(x):
        a = a[ids]
    a.data[:] = np.repeat(1.0 / deg[ids], deg[ids])
    rel = r / med
    u = u.astype(float)
    u *= np.divide(rel, l, out=np.zeros_like(rel), where=l > 0)[:, None]
    cz = _pairs(u, a, ids)[0]
    cr = _pairs(rel[:, None], a, ids)[0]
    row["LinearShared"] = (
        "A" if cz - 2 * max(cr, 0) > 256 * np.finfo(float).eps * rel.max() ** 2 else "M"
    )
    return row
