"""A degree-matched win rate with a global radial cost, for comparison only."""

import numpy as np
from sklearn.random_projection import SparseRandomProjection
from polar_gap import simple_graph
from neighborhood import _radius
from context_space import project


def unit(x, length):
    return np.divide(
        x, length[:, None], out=np.zeros_like(x, dtype=float), where=length[:, None] > 0
    )


def budgets(x, radius, active):
    """Return two budgets in raw directions, under linear and log radii."""
    n = len(x)
    if np.any(radius):
        t = np.log1p(radius / np.median(radius[radius > 0]))
    else:
        t = np.zeros_like(radius)
    radii = np.stack((radius, t))
    multiplier = np.divide(radii, radius, out=np.zeros_like(radii), where=radius > 0)
    a = radii * radii.mean(axis=1)[:, None]
    total = np.zeros(2)
    for j in range(0, x.shape[1], 64):
        block = x[:, j : j + 64].astype(float, order="C", copy=True)
        block[:, ~active[j : j + 64]] = 0.0
        for k, factor in enumerate(multiplier):
            y = block * factor[:, None]
            total[k] += y.var(axis=0).sum()
            a[k] -= y @ y.mean(axis=0)
    valid = total > 128 * np.finfo(float).eps * np.mean(radii * radii, axis=1)
    gamma = np.divide(radii.var(axis=1), total, out=np.ones(2), where=valid)
    weights = np.divide(a, (n * total)[:, None], out=np.zeros_like(a), where=valid[:, None])
    weights = np.maximum(weights, 0.0)
    np.testing.assert_allclose(weights.sum(axis=1) + gamma, 1.0, rtol=1e-7, atol=1e-7)
    return weights, gamma


def coordinates(x, r, active, space):
    if space == "raw":
        return unit(x[:, active], r)
    if space == "projected":
        u = project(x).astype(float)
        return unit(u, np.linalg.norm(u, axis=1))
    if space != "legacy":
        raise ValueError(space)
    n, width = x.shape
    z = np.zeros((n, min(width, 96)), dtype=np.float32)
    if width > 96:
        mat = SparseRandomProjection(n_components=96, random_state=431)
        p = mat.fit(np.zeros((1, width), dtype=np.float32)).components_.tocsr()
    for j in range(0, width, 96):
        b = x[:, j : j + 96].astype(float, copy=True)
        b -= np.median(b, axis=0)
        scale = np.sqrt((b * b).mean(axis=0))
        b /= np.where(scale > 0, scale, 1.0)
        np.arcsinh(b, out=b)
        b[:, ~active[j : j + 96]] = 0.0
        if width <= 96:
            z[:, j : j + 96] = b
        else:
            z += (p[:, j : j + 96] @ b.astype(np.float32).T).T
    size = np.linalg.norm(z, axis=1, keepdims=True)
    z /= np.where(size > 0, size, 1.0)
    return z.astype(float)


def contrasts(u, a, w, draws=128, seed=20270107):
    """Sign comparisons with observed and reassigned neighborhoods."""
    rng = np.random.default_rng(seed)
    d = np.diff(a.indptr)
    grp = np.floor(np.log2(np.maximum(1, d))).astype(np.int64)
    out = np.zeros((draws, w.shape[0]))
    null = np.zeros_like(out)
    ids = np.flatnonzero(d)
    peer = 0
    ctx = a @ u
    ctx /= np.maximum(1, d)[:, None]

    for g in np.unique(grp[ids]):
        idx = ids[grp[ids] == g]
        n = len(idx)
        if n < 2:
            continue
        peer += n
        # Restrict the width of temporary gather buffers on very large graphs.
        step = max(2048, min(262144, 4000000 // max(1, u.shape[1])))
        v = np.ascontiguousarray(u[idx])
        c = np.ascontiguousarray(ctx[idx])
        ww = np.ascontiguousarray(w[:, idx])
        baseline = np.einsum("ij,ij->i", v, c)
        for b in range(draws):
            assignment = rng.permutation(n)
            for l in range(0, n, step):
                s = slice(l, min(l + step, n))
                actual = np.arange(s.start, s.stop)
                permuted = assignment[s]
                # Paired random draws. For each assignment use a different peer.
                x = rng.integers(0, n - 1, size=len(actual))
                y = rng.integers(0, n - 1, size=len(actual))
                other_x = x + (x >= actual)
                other_y = y + (y >= permuted)
                observed = baseline[s]
                obs_ref = np.einsum("ij,ij->i", v[s], c[other_x])
                shuffled = np.einsum("ij,ij->i", v[s], c[permuted])
                null_ref = np.einsum("ij,ij->i", v[s], c[other_y])
                out[b] += ww[:, s] @ np.sign(observed - obs_ref)
                null[b] += ww[:, s] @ np.sign(shuffled - null_ref)
    return out, null, peer


def summarize(obs, null, gamma):
    offset = max(0.0, np.quantile(null, 0.95))
    raw = obs.mean() - gamma
    score = raw - offset
    parts = [
        a.mean() - gamma - max(0.0, np.quantile(b, 0.95))
        for a, b in zip(np.array_split(obs, 2), np.array_split(null, 2))
    ]
    assert score <= 1.0 - 2.0 * gamma + 1.0e-7
    return dict(
        benefit=obs.mean(),
        gamma=gamma,
        ceiling=1.0 - 2.0 * gamma,
        q=offset,
        score=score,
        view="A" if score > 0 else "M",
        no_q="A" if raw > 0 else "M",
        first=parts[0],
        second=parts[1],
        mc_se=obs.std(ddof=1) / np.sqrt(len(obs)),
    )


def diagnose(x, edge_index, spaces=("raw",), draws=128, seed=20270107):
    if draws < 4:
        raise ValueError("At least four draws are needed")
    r, active, _ = _radius(x, 64)
    a = simple_graph(edge_index, len(x)).T.tocsr()
    w, gamma = budgets(x, r, active)
    for space in spaces:
        u = coordinates(x, r, active, space)
        obs, null, peer = contrasts(u, a, w, draws, seed)
        del u
        for k, scale in enumerate(("linear", "log")):
            yield dict(
                space=space,
                scale=scale,
                peers=peer,
                draws=draws,
                **summarize(obs[:, k], null[:, k], gamma[k]),
            )
