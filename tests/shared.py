"""Check a two-positive witness sharing an untied rank component."""

import numpy as np
from scipy.stats import pearsonr, spearmanr, kendalltau
from increment import channel, combine, audit, metrics

p = np.array([5, 1, 4, 2, 3, 0, 6, 7], int)
d = np.array([4, 2, 0, 6, 3, 5, 1, 7], int)
r = np.array([0, 6, 5, 1, 3, 4, 2, 7], int)
e = np.arange(8)
y = np.isin(e, [4, 7])
a = p + r
b = p + d
for f in [p, r, d, e]:
    assert np.array_equal(np.sort(f), e)
for f in [a, b, a * 49 + e**3, b * 49 + e**3]:
    assert len(np.unique(f)) == 8
assert np.array_equal(a[y], b[y])
for m in [np.ones(8, bool), y, ~y]:
    assert np.array_equal(np.sort(a[m]), np.sort(b[m]))
    for z in [e, e**3]:
        x = np.array(
            [
                [func(q[m], z[m])[0] for func in (pearsonr, spearmanr, kendalltau)]
                for q in (a, b)
            ]
        )
        np.testing.assert_allclose(x[0], x[1], rtol=0, atol=1.0e-13)
        assert a[m].dot(z[m]) == b[m].dot(z[m])
        print(
            "all/positive/negative sample size",
            m.sum(),
            "axis",
            z[-1],
            "r/rho/tau",
            x[0],
            "inner product",
            a[m].dot(z[m]),
        )
gap = lambda q: np.sort((q[y, None] - q[None, ~y]).flatten())
assert np.array_equal(gap(a), gap(b))
for q in [a, b]:
    print("base", q, "key", 49 * q + e**3)
    m = metrics(q, y)
    v = metrics(49 * q + e**3, y)
    print("AP and AUROC", m, v)
    np.testing.assert_allclose(m, [70.0, 75.0])
    assert np.array_equal(np.argsort(49 * q + e**3), np.argsort(combine(q / 14, channel(e))))
auditout = audit(y, [a / 14, b / 14], e, permutations=0)
np.testing.assert_allclose(
    auditout["augmented"], [[75, 100.0 * 10 / 12], [200.0 / 3, 100.0 * 8 / 12]]
)
print("PASS")
