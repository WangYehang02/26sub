"""Matched singleton and nested one-to-five case protocols."""

import numpy as np
from policies import directions


def extended(rd, cases, one_weight=1):
    # Compare integral midrank sums to avoid a floating-point threshold tie.
    c = np.asarray(cases)
    k = len(c)
    margin = 2 * int(rd.f["r"][c].sum()) - k * rd.scale
    sign = int(np.sign(margin))
    if rd.ang:
        energy = sign > 0 and 100 * int(rd.f["proxy"][c].sum()) > 80 * k * rd.scale
        rare = False
    else:
        rare = 2 * int(rd.f["A"][c].sum()) - k * rd.scale > abs(margin)
        energy = False
    b = rd.base(sign, rare)
    key = (sign, rare, bool(energy))
    if energy:
        return key, lambda: (2 * b + rd.E) / 3
    u = directions(rd.z[:, c])
    if k == 1:
        weights = (np.linalg.norm(u[:, 0], axis=1) > 0.5).astype(float) * one_weight
    else:
        cos = [(u[:, i] * u[:, j]).sum(-1) for i in range(k) for j in range(i)]
        weights = np.mean(cos, axis=0).clip(0, 1)
    if not weights.any():
        return key, lambda: b
    direction = u.mean(1)

    def project():
        score = np.empty((len(rd.z), rd.n))
        for j, v in enumerate(rd.z):
            x = np.einsum("bd,nd->bn", direction[j][None, :], v, optimize=False)
            x /= max(1e-10, x.std())
            score[j] = b + weights[j] * x[0]
        return score

    return key + ("align",), project


def draw_five(pos, pairs, digest):
    rng = np.random.default_rng([20270103, int(digest[:8], 16)])
    out = []
    for a, b in pairs[:500]:
        if rng.integers(2):
            a, b = b, a
        pool = pos[(pos != a) & (pos != b)]
        c, d, e = rng.choice(pool, 3, replace=False)
        out.append([a, b, c, d, e])
    return np.asarray(out)
