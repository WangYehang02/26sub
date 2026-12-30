"""Finite moments for uniform row gains, without labels, training or pair sampling."""

import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom
from polar_gap import simple_graph


def second_moment(n, m, constant, linear, row, squares):
    """Moments for c + sum b_i B_i + sum_{i<j} q_ij B_i B_j.

    Each B is uniform on the slice sum B_i=m. row_i=sum_{j!=i}q_ij.
    squares=sum_{i<j}q_ij^2. Every pair coefficient counts once.
    """
    if not (0 <= m <= n):
        raise ValueError("Bad subset size")
    probs = [1.0]
    for k in range(4):
        probs.append(probs[-1] * (m - k) / (n - k) if k < m else 0.0)
    _, p1, p2, p3, p4 = probs
    b = float(linear.sum())
    b2 = float(linear @ linear)
    t = 0.5 * float(row.sum())
    touch = float(row @ linear)
    adjacent = float(row @ row) - 2 * squares
    e = p1 * b + p2 * t
    v = (
        p1 * b2
        + p2 * (b * b - b2 + 2 * touch + squares)
        + p3 * (2 * (b * t - touch) + adjacent)
        + p4 * (t * t - squares - adjacent)
        - e * e
    )
    if v < -1.0e-9 * max(1.0, abs(e * e), abs(b2), abs(squares)):
        raise ArithmeticError("Inconsistent moment")
    return float(constant + e), float(max(v, 0.0))


def cantelli(mean, var):
    """Lower bound on a strictly positive value under a one-sided second moment."""
    return float(mean**2 / (mean**2 + var)) if mean > 0 else 0.0


def raw_coefficients(r, factor):
    """Q = (sum A^2 r^2 - 2 (sum A r)^2/n) / sum r^2, for A=1+(factor-1)*B."""
    n = len(r)
    if np.linalg.norm(r) == 0:
        raise ValueError("Need a positive norm")
    u = r / np.linalg.norm(r)
    g = factor - 1.0
    s = u.sum()
    c = 1 - 2 * s * s / n
    b = (factor**2 - 1 - 2 * g * g / n) * u * u - 4 * g * s * u / n
    row = (-4 * g * g / n) * u * (s - u)
    squares = (4 * g * g / n) ** 2 * (1 - (u**4).sum()) / 2
    return c, b, row, max(0.0, squares)


def independent_moments(r, raw_moments):
    """Moments of the same normalized Q for iid gains given raw moments 1--4."""
    n = len(r)
    mu, a, b, c = raw_moments
    var = a - mu * mu
    third = b - 3 * a * mu + 2 * mu**3
    fourth = c - 4 * mu * b + 6 * mu**2 * a - 3 * mu**4
    u = r / np.linalg.norm(r)
    s = u.sum()
    lin = 2 * mu * u * (u - 2 * s / n)
    diag = (1 - 2 / n) * u * u
    squares = (4.0 / n) ** 2 * (1.0 - (u**4).sum()) / 2.0
    mean = mu**2 * (1 - 2 * s * s / n) + var * (1 - 2 / n)
    variance = (
        var * (lin @ lin)
        + (fourth - var**2) * (diag @ diag)
        + 2 * third * (lin @ diag)
        + var**2 * squares
    )
    return float(mean), float(max(0.0, variance))


def median_band(r, m, factor, tail=0.0):
    """Bracket the post-gain median. Only positive radii contribute to this median."""
    if not (factor >= 1 and 0 <= m <= len(r) and 0 <= tail < 0.5):
        raise ValueError("Invalid gain law or probability")
    n = len(r)
    small = np.sort(r[r > 0])
    count = len(small)
    if not count:
        raise ValueError("Need nonzero rows")
    large = factor * small
    choices = np.unique(np.concatenate((small, large)))
    mid = sorted({(count + 1) // 2, (count + 2) // 2})
    lo, hi = [], []

    def quantile(k, alpha):
        left = -1
        right = len(choices) - 1
        while right > left + 1:
            i = (left + right) // 2
            u = choices[i]
            possible = np.searchsorted(small, u, side="right")
            sure = np.searchsorted(large, u, side="right")
            z = hypergeom.cdf(possible - k, n, possible - sure, m)
            if not np.isfinite(z):
                raise ArithmeticError("Bad hypergeometric probability")
            if z >= alpha:
                right = i
            else:
                left = i
        return choices[right]

    for k in mid:
        if tail == 0.0:
            lo.append(small[k - 1])
            hi.append(min(large[k - 1], small[m + k - 1]) if m + k <= count else large[k - 1])
        else:
            lo.append(quantile(k, tail))
            hi.append(quantile(k, 1 - tail))
    return float(np.mean(lo)), float(np.mean(hi)), 2.0 * tail * len(mid)


def projection_space(projection, r):
    u = np.asarray(projection, dtype=float)
    norm = np.linalg.norm(u, axis=1)
    lost = (norm == 0) & (r > 0)
    if lost.any():
        u = np.column_stack((u, lost.astype(float)))
        norm[lost] = 1.0
    return np.divide(u, norm[:, None], out=np.zeros_like(u), where=norm[:, None] > 0.0)


class Context:
    def __init__(self, u, edges):
        self.u = u
        n = len(u)
        a = simple_graph(edges, n).T.tocsr()
        deg = np.diff(a.indptr)
        k = (deg > 0).sum()
        if k < 2:
            raise ValueError("Not enough recipients")
        self.p = (deg > 0).astype(float) / k
        a.data[:] = np.repeat(1.0 / (k * deg[deg > 0]), deg[deg > 0])
        self.q = np.asarray(a.sum(axis=0)).ravel()
        self.pairs = a
        z = a.copy()
        row = np.repeat(np.arange(n, dtype=np.int32), deg)
        for start in range(0, len(row), 65536):
            sl = slice(start, start + 65536)
            z.data[sl] *= np.einsum("ij,ij->i", u[row[sl]], u[z.indices[sl]])
        self.cos = z

    def exact(self, t):
        """Return D0,D2 for each column of t. No sampling of contexts."""
        t = np.asarray(t, dtype=float).reshape(len(self.u), -1)
        lhs = self.p[:, None] * t
        rhs = self.q[:, None] * t
        cz = np.sum(t * (self.cos @ t), axis=0) - np.sum(
            (self.u.T @ lhs) * (self.u.T @ rhs), axis=0
        )
        cr = np.sum(t * (self.pairs @ t), axis=0) - lhs.sum(0) * rhs.sum(0)
        return np.stack((cz, cz - 2 * cr))


class Polynomial:
    """Sparse-plus-low-rank polynomial on binary vectors, including its diagonal."""

    def __init__(self, n):
        self.constant = 0.0
        self.linear = np.zeros(n)
        self.s = csr_matrix((n, n), dtype=float)
        self.left = []
        self.right = []

    def sparse(self, k, t, d):
        """Add (t+dB)' K (t+dB), with K loop free."""
        kt = k @ t
        self.constant += t @ kt
        self.linear += d * (kt + k.T @ t)
        m = k.copy()
        m.data *= np.repeat(d, np.diff(m.indptr)) * d[m.indices]
        self.s = self.s + m

    def lowrank(self, l, r, t, d):
        """Add (t+dB)' L R' (t+dB)."""
        a = l.T @ t
        b = r.T @ t
        self.constant += a @ b
        self.linear += d * (l @ b + r @ a)
        self.left.append(l * d[:, None])
        self.right.append(r * d[:, None])

    def finish(self):
        self.l = np.column_stack(self.left)
        self.r = np.column_stack(self.right)
        self.left = self.right = None
        return self

    def evaluate(self, b):
        b = np.asarray(b, dtype=float).reshape(len(self.linear), -1)
        return (
            self.constant
            + self.linear @ b
            + np.sum(b * (self.s @ b), axis=0)
            + np.sum((self.l.T @ b) * (self.r.T @ b), axis=0)
        )

    def components(self):
        l, r = self.l, self.r
        diag = np.sum(l * r, axis=1)
        s = self.s + self.s.T
        row = np.asarray(s.sum(axis=1)).ravel() + l @ r.sum(0) + r @ l.sum(0) - 2 * diag
        a = r.T @ l
        squares = (
            0.5 * np.sum(s.data * s.data)
            + 2 * np.sum(l * (s @ r))
            + np.sum((l.T @ l) * (r.T @ r))
            + np.sum(a * a.T)
            - 2 * (diag @ diag)
        )
        if squares < -1.0e-10:
            raise ArithmeticError("Bad squared norm")
        return self.constant, self.linear + diag, row, max(squares, 0.0)

    def moments(self, m):
        return second_moment(len(self.linear), m, *self.components())


def envelope(ctx, r, factor, lower, upper, lam, sign):
    """Lower bound sign * D_lam for every post-gain median in [lower,upper]."""
    if lam not in (0, 2) or sign not in (-1, 1) or not (0 < lower <= upper):
        raise ValueError("Invalid endpoint or median interval")
    p, q, u = ctx.p, ctx.q, ctx.u
    a = Polynomial(len(r))
    k = (ctx.cos - lam * ctx.pairs) * sign

    def pair(med):
        y = np.log1p(r / med)
        return y, np.log1p((r * factor) / med) - y

    hi = pair(lower)
    lo = pair(upper)
    for take_pos, vals in [(True, lo), (False, hi)]:
        w = k.copy()
        if take_pos:
            w.data = np.maximum(0.0, w.data)
        else:
            w.data = np.minimum(0.0, w.data)
        w.eliminate_zeros()
        a.sparse(w, *vals)

    # For the independent term the coefficient is sign*(lam - cosine).
    def simple(alpha, beta, vals):
        l = np.column_stack((p * alpha, p[:, None] * (beta * u)))
        h = np.column_stack((q, q[:, None] * u))
        a.lowrank(l, h, *vals)

    if lam == 2:
        simple(2 * sign, -sign, lo if sign == 1 else hi)
    else:
        simple(0.5, -0.5 * sign, lo)
        simple(-0.5, -0.5 * sign, hi)
    return a.finish()


def certificate(ctx, r, d, m, factor, view, tail=0.0):
    lo, hi, eps = median_band(r, m, factor, tail)
    # A given nonzero column is constant after a nontrivial gain for at most one subset.
    if 0 < m < len(r):
        prob = min(1.0, max(1e-30, d / math.comb(len(r), m)))
    else:
        prob = 1.0
    rec = dict(low=lo, high=hi, median_risk=eps, mask_risk=prob)
    for lam in (0, 2):
        poly = envelope(ctx, r, factor, lo, hi, lam, 1 if view == "A" else -1)
        mean, var = poly.moments(m)
        rec["mean" + str(lam)] = mean
        rec["variance" + str(lam)] = var
        rec["bound" + str(lam)] = cantelli(mean, var)
    b0, b2 = rec["bound0"], rec["bound2"]
    prob_ok = b0 + b2 - 1 if view == "A" else max(b0, b2)
    rec["keep_lower"] = max(0.0, prob_ok - eps - prob)
    return rec
