"""Factor the frozen sign into baseline costs and their fractional savings."""

import numpy as np

from context_space import diagnostic, project
from neighborhood import _radius
from polar_gap import simple_graph

METHODS = ("raw_half", "projected_half", "endpoint_half", "rate_only", "shared")
CANONICAL = "shared"


def ratio(x, y):
    return float(x / y) if y > 0 else 0.0


def endpoints(n, edges, radius=None):
    mat = simple_graph(edges, n)
    d = np.bincount(mat.indices, minlength=n)
    p = (d > 0).astype(float)
    count = p.sum()
    if count == 0:
        return (p, p.copy()) if radius is None else (p, p.copy(), 0.0)
    p /= count
    weight = p / d.clip(min=1)
    q = mat @ weight
    if radius is None:
        return p, q
    # Translate before centering, so exactly constant radii yield exactly zero.
    # This matters only for fractions dividing by a vanishing baseline cost.
    delta = radius - radius[np.argmax(p)]
    incoming = mat @ (weight * (delta - p @ delta))
    gain = 2 * float((delta - q @ delta) @ incoming)
    return p, q, gain


def reference(u, R, p, q):
    """Independent endpoint costs without subtracting nearly equal second moments."""
    first, second = float(p @ R), float(q @ R)
    shift = R - R[np.argmax(p)]
    m, n = p @ shift, q @ shift
    radial = p @ np.square(shift - m) + q @ np.square(shift - n) + (m - n) ** 2
    if first == 0 or second == 0:
        return 0.0, float(radial)
    # Radius-weighted directional means. Both weighting measures sum to one.
    wp, wq = p * R / first, q * R / second
    origin = u[np.argmax(wp)]
    mu = np.zeros(u.shape[1], dtype=float)
    nu = np.zeros_like(mu)
    for start in range(0, len(u), 65536):
        sl = slice(start, start + 65536)
        centered = u[sl] - origin
        mu += wp[sl] @ centered
        nu += wq[sl] @ centered
    angular = np.square(mu - nu).sum()
    for start in range(0, len(u), 65536):
        sl = slice(start, start + 65536)
        centered = u[sl] - origin
        angular += wp[sl] @ np.square(centered - mu).sum(1)
        angular += wq[sl] @ np.square(centered - nu).sum(1)
    return float(first * second * angular), float(radial)


def fractions(ua, ur, ga, gr, tol):
    if not np.isfinite([ua, ur, ga, gr, tol]).all() or min(ua, ur, tol) < 0:
        raise ValueError("Invalid costs")
    if ga > ua + tol or abs(gr) > ur + tol:
        raise ArithmeticError("Saving exceeds the available cost")
    a = ratio(min(max(ga, 0.0), ua), ua)
    b = ratio(min(abs(gr), ur), ur)
    pi = ratio(ur, ua + ur)
    cutoff = ratio(a, a + b)
    recovered = (a + b) * (ua + ur) * (cutoff - pi)
    if abs(recovered - (max(ga, 0.0) - abs(gr))) > max(1e-13, 4 * tol):
        raise ArithmeticError("Fractional and absolute comparisons disagree")
    return dict(
        null_a=ua,
        null_r=ur,
        angular_fraction=a,
        radial_fraction=b,
        endpoint_share=pi,
        implied_cutoff=cutoff,
        recovered=recovered,
    )


def measure(x, edges, projection=None):
    proj = project(x) if projection is None else projection
    gold = diagnostic(x, edges, proj)
    ga, gr = gold["angular_gain"], gold["radial_gain"]
    tol = 2 * gold["tolerance"]
    active = gold["normalizer"] > tol
    raw, mask, _ = _radius(x, 64)
    r = np.log1p(raw / gold["median"]) if gold["median"] else np.zeros(len(x))
    v = 0.0
    for start in range(0, x.shape[1], 64):
        sl = slice(start, start + 64)
        if mask[sl].any():
            v += x[:, sl][:, mask[sl]].astype(float).var(axis=0).sum()
    gamma = float(np.clip(raw.var() / v, 0.0, 1.0)) if v else 1.0
    p, q, centered_gain = endpoints(len(x), edges, r)
    length = np.sqrt(np.einsum("ij,ij->i", proj, proj, dtype=float))
    missing = (r > 0) & (length == 0)
    u = proj.astype(float) / np.where(length > 0, length, 1.0)[:, None]
    if missing.any():
        u = np.column_stack((u, missing))
    ua, ur = reference(u, r, p, q)
    uniform = np.full(len(x), 1.0 / len(x))
    vu, vr = reference(u, r, uniform, uniform)
    gamma_z = ratio(vr, vu + vr) if vu + vr else 1.0
    scale = max(float(r.max()) ** 2, gold["normalizer"])
    error = max(tol, 1e-13 * scale)
    if abs(gr - centered_gain) > error:
        raise ArithmeticError("Radial gains disagree")
    fact = fractions(ua, ur, ga, centered_gain, error)
    ok = active and ga > tol
    adaptive = active and fact["recovered"] > tol
    if adaptive != (gold["view"] == "A"):
        raise ArithmeticError("Rounding error in the reconstruction of the decision")
    votes = dict(
        raw_half=ok and gamma < 0.5,
        projected_half=ok and gamma_z < 0.5,
        endpoint_half=ok and fact["endpoint_share"] < 0.5,
        rate_only=ok and fact["angular_fraction"] > fact["radial_fraction"],
        shared=adaptive,
    )
    return dict(
        angular=ga,
        radial=gr,
        tol=tol,
        raw_share=gamma,
        projected_share=gamma_z,
        active=int(active),
        **fact,
        **{k: "A" if v else "M" for k, v in votes.items()},
    )
