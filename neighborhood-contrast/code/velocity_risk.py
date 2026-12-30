"""Analytic conditional velocity regression on incoming graph pairs."""

import numpy as np

from context_space import project, diagnostic
from neighborhood import _radius
from polar_gap import simple_graph

METHODS = ("bounded", "free", "shared")
CANONICAL = "shared"
FIELDS = ("score", "step", "lower_fraction", "advantage_fraction")


def field(x, t, m):
    """Affine conditional mean for a Gaussian start and N(m, I) endpoint."""
    x, t, m = np.asarray(x), np.asarray(t), np.asarray(m)
    d = t * t + (1 - t) ** 2
    return m + ((2 * t - 1) / d) * (x - t * m)


def gains(inner, variance, limit, resolution):
    """Best reduction, with the common positive time factor removed."""
    if variance == 0 or (variance <= resolution and abs(inner) <= resolution):
        return 0.0
    a = min(abs(inner) / variance, limit)
    return a * (2 * abs(inner) - a * variance)


def risk(cz, cr, vz, vr, ez, er, tol):
    """L2 moments over recipients. ez and er concern conditional means."""
    if min(vz, vr, ez, er, tol) < 0:
        raise ValueError("Invalid quadratic moments")
    a = cz - cr
    gap = a - abs(cr)
    mass, energy = vz + vr, ez + er
    normalizer = np.sqrt((vz + 2 * vr) * (ez + 2 * er))
    active = normalizer > tol
    sign = float(gap / normalizer) if active and abs(gap) > tol else 0.0
    alpha = gap / mass if sign > 0 else 0.0
    # Optimize over every signed radial update in [-alpha, alpha].
    beta = float(np.clip(cr / vr, -alpha, alpha)) if vr else 0.0
    reward_a = alpha * (2 * a - alpha * mass)
    reward_r = beta * (2 * cr - beta * vr)
    advantage = reward_a - reward_r
    certificate = alpha * gap
    floor = certificate / energy if energy else 0.0
    actual = advantage / energy if energy else 0.0
    if not (
        max(sign, 0.0) ** 2 <= floor + 1e-10
        and floor <= actual + 1e-10
        and actual <= 1.0 + 1e-10
    ):
        raise ArithmeticError("Violation of the matched-step inequality")
    r = dict(
        cov_z=cz,
        cov_r=cr,
        vz=vz,
        vr=vr,
        ez=ez,
        er=er,
        score=sign,
        tol=tol,
        step=alpha,
        competitor=beta,
        lower_fraction=floor,
        advantage_fraction=actual,
        shared="A" if sign > 0 else "M",
    )
    for name, limit in (("bounded", 1.0), ("free", np.inf)):
        # A tiny variance can magnify roundoff under separate optimization.
        # Use the same absolute precision for both channel variances.
        u = gains(max(0.0, a), mass, limit, tol)
        v = gains(cr, vr, limit, tol)
        r[name + "_a"] = u
        r[name + "_r"] = v
        # A positive common-step margin is necessary for separate
        # dominance in exact arithmetic. Check the comparisons independently.
        selected = active and u > v + 4 * tol
        if selected and gap < -tol:
            raise ArithmeticError("Separate optimum violates nested decisions")
        r[name] = "A" if selected else "M"
    return r


def centered_moments(a, b):
    """Compute the pairing and both centered moments in place."""
    a -= a[0].copy()
    b -= b[0].copy()
    a -= np.mean(a, axis=0)
    b -= np.mean(b, axis=0)

    def dot(x, y):
        return float(np.einsum("ij,ij->", x, y) / len(x))

    return dot(a, b), dot(a, a), dot(b, b)


def measure(x, edges, projection=None):
    u = project(x) if projection is None else projection
    ref = diagnostic(x, edges, u)
    n = len(x)
    tol = ref["tolerance"]
    if not ref["median"] or ref["recipients"] < 2:
        r = risk(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, tol)
    else:
        rads = np.log1p(_radius(x, 64)[0] / ref["median"])
        norm = np.sqrt(np.einsum("ij,ij->i", u, u, dtype=float))
        mask = (norm == 0) & (rads > 0)
        z = u.astype(float)
        z *= np.divide(rads, norm, out=np.zeros(n), where=norm > 0)[:, None]
        if mask.any():
            z = np.column_stack((z, mask * rads))
        adj = simple_graph(edges, n).T.tocsr()
        degree = np.diff(adj.indptr)
        ids = np.flatnonzero(degree)
        w = adj[ids] if len(ids) < n else adj
        w.data[:] = np.repeat(1.0 / degree[ids], degree[ids])
        cz, vz, ez = centered_moments(z[ids], w @ z)
        del z
        col = rads[:, None]
        cr, vr, er = centered_moments(col[ids], w @ col)
        r = risk(cz, cr, vz, vr, ez, er, tol)
    if ref["view"] != r["shared"] or abs(ref["score"] - r["score"]) > 1e-8:
        raise ArithmeticError("Conditional loss and selector disagree")
    return dict(angular=2 * (r["cov_z"] - r["cov_r"]), radial=2 * r["cov_r"], **r)
