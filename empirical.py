"""Exact empirical conditional field in six dimensions. Fixed t=1/2 only."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, logsumexp


def sqnorm(a):
    return np.einsum("ij,ij->i", a, a, optimize=False)


def mmse(Q, F, mask, query_ids=None, limit=1500000):
    """Q=2W. Exclude self by index before exponentiation. Analytically add it back.
    Bounded rows x reference blocks sum in the log-shifted scale. No neighbor truncation.
    """
    X = np.ascontiguousarray(F, dtype=np.float64)
    Q = np.ascontiguousarray(Q, dtype=np.float64)
    ix = np.flatnonzero(mask)
    pool = X[ix]
    m = len(ix)
    n = len(Q)
    d = Q.shape[1]
    assert m >= 2 and np.isfinite(Q).all() and np.isfinite(pool).all()
    lookup = np.full(len(X), -1, dtype=np.int64)
    lookup[ix] = np.arange(m)
    if query_ids is None:
        positions = np.full(n, -1, dtype=np.int64)
    else:
        assert np.array_equal(Q, X[query_ids])
        positions = lookup[query_ids]
    h = positions >= 0
    # ≤1.5M float64 elements per distance block and ≤256 rows.
    width = min(8192, m)
    step = max(1, min(256, limit // width))
    sums = np.empty((n, d), float)
    logs = np.empty(n)
    logs2 = np.empty(n)
    nn = np.empty(n)
    for i in range(0, n, step):
        ids = slice(i, min(i + step, n))
        q = Q[ids]
        p = positions[ids]
        size = len(q)
        maxw = np.full(size, -np.inf)
        norm = np.zeros(size)
        norm2 = np.zeros(size)
        weighted = np.zeros((size, d))
        for j in range(0, m, width):
            Y = pool[j : j + width]
            b = cdist(q, Y, "sqeuclidean")
            sub = np.flatnonzero((p >= j) & (p < j + len(Y)))
            b[sub, p[sub] - j] = np.inf
            b *= -0.5
            newmax = np.maximum(maxw, b.max(1))
            safe = np.where(np.isfinite(newmax), newmax, 0.0)
            rescale = np.exp(maxw - safe)
            b -= safe[:, None]
            np.exp(b, out=b)
            norm *= rescale
            norm += b.sum(1)
            norm2 *= rescale**2
            norm2 += np.einsum("ij,ij->i", b, b, optimize=False)
            weighted *= rescale[:, None]
            weighted += b @ Y
            maxw = newmax
        assert (norm > 0).all() and np.isfinite(maxw).all()
        sums[ids] = weighted / norm[:, None]
        logs[ids] = maxw + np.log(norm)
        logs2[ids] = 2 * maxw + np.log(norm2)
        nn[ids] = np.sqrt(-2 * maxw)
    dlo = 2 * (Q - sums)
    # Stable even when 1-pi rounds to zero. For nonmembers both fields agree exactly.
    pself = np.zeros(n)
    other = np.ones(n)
    pself[h] = expit(-logs[h])
    other[h] = expit(logs[h])
    dk = dlo * other[:, None]
    logall = logs.copy()
    logall[h] = np.logaddexp(0.0, logs[h])
    logall2 = logs2.copy()
    logall2[h] = np.logaddexp(0.0, logs2[h])
    neff = np.exp(2 * logall - logall2)
    LOO = logs - np.log(m - h.astype(int))
    if query_ids is not None:
        # Identical queries must receive identical scores. Remove round-off from different diagonal locations.
        _, seed, inv = np.unique(Q, axis=0, return_index=True, return_inverse=True)
        _, seedm, invm = np.unique(
            np.column_stack((Q, h)), axis=0, return_index=True, return_inverse=True
        )

        def canonical(a, order):
            z = a[order]
            assert np.allclose(a, z, atol=1.0e-9, rtol=1.0e-11)
            return z

        dk = canonical(dk, seed[inv])
        neff = canonical(neff, seed[inv])
        logall = canonical(logall, seed[inv])
        dlo = canonical(dlo, seedm[invm])
        LOO = canonical(LOO, seedm[invm])
        pself = canonical(pself, seedm[invm])
        nn = canonical(nn, seedm[invm])
        dlo[~h] = dk[~h]
    assert np.array_equal(dk[~h], dlo[~h])
    assert np.all((neff >= 1.0 - 1.0e-8) & (neff <= m + 1.0e-7)) and np.all(np.isfinite(LOO))
    eK = sqnorm(dk) / d
    em = sqnorm(dlo) / d
    assert np.allclose(eK, other**2 * em, atol=1.0e-9, rtol=1.0e-9)
    return dict(
        k=dk,
        loo=dlo,
        eK=eK,
        eKloo=em,
        D=-LOO,
        nn=nn,
        pi=pself,
        neff=neff,
        logmean=logall - np.log(m),
    )


def check_direct(X, ref, z, samples):
    Y = X[ref]
    ix = np.flatnonzero(ref)
    err = 0.0
    for i in samples:
        q = X[i]
        for leave, key in ((False, "k"), (True, "loo")):
            y = Y[ix != i] if leave else Y
            # Conditional W|Y=y is N(y/2,I/4). Recompute via its Gaussian log density.
            log = -2.0 * sqnorm(0.5 * q - 0.5 * y)
            ln = logsumexp(log)
            mass = np.exp(log - ln)
            direct = q - (mass[:, None] * (2 * y - q)).sum(0)
            err = max(err, np.max(np.abs(z[key][i] - direct)))
            if leave:
                err = max(err, abs((np.log(len(y)) - ln) - z["D"][i]))
                err = max(err, abs(np.sqrt(np.min(sqnorm(q - y))) - z["nn"][i]))
            else:
                err = max(
                    err,
                    abs(mass[ix == i].sum() - z["pi"][i]),
                    abs(1 / np.dot(mass, mass) - z["neff"][i]) / max(1, z["neff"][i]),
                )
    assert err < 1e-9, err
    return err


def synthetic():
    rng = np.random.default_rng(555012)
    a = rng.normal(size=(95, 6))
    a[19] = a[4]
    a[28] = a[4]
    a[91] = 100.0
    a[0] = 0.0
    a[3] = 0
    b = rng.random(len(a)) < 0.8
    b[[4, 19, 91]] = True
    b[28] = False
    test = []
    for x, r in [
        (a, b),
        (np.zeros((6, 6)), np.array([1, 1, 0, 1, 1, 0], bool)),
        (np.array([[1.0], [-1.0], [0.0]]), np.array([1, 1, 0], bool)),
    ]:
        z = mmse(x, x, r, np.arange(len(r)), limit=100)
        test.append(check_direct(x, r, z, range(len(r))))
        assert np.isfinite(z["D"]).all() and np.allclose(
            z["eK"], (1 - z["pi"]) ** 2 * z["eKloo"], atol=1e-9
        )
    # Verify streaming boundary, duplicates and nonmembers on a pool wider than one block.
    a = rng.normal(size=(9000, 6))
    b = np.ones(9000, bool)
    ids = np.array([0, 7, 8191, 8192, 8999])
    z = mmse(a[ids], a, b, ids)
    for i, idx in enumerate(ids):
        log = -0.5 * sqnorm(a - a[idx])
        weights = np.exp(log - logsumexp(log))
        test.append(np.max(abs(2 * (a[idx] - weights @ a) - z["k"][i])))
    assert max(test) < 1.0e-9
    print(
        "PASS Gaussian conditional expectation, stable leave-one-out and streaming", max(test)
    )


if __name__ == "__main__":
    synthetic()
