"""Independent enumeration for probability certificates and gain moments."""

import unittest
import sys
import itertools
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from sensitivity import (
    Context,
    certificate,
    envelope,
    median_band,
    independent_moments,
    raw_coefficients,
    second_moment,
    projection_space,
)
from weighted_control import diagnose, budgets
from neighborhood import _radius


def slices(n, m):
    return np.array(
        [np.isin(np.arange(n), s) for s in itertools.combinations(range(n), m)],
        dtype=float,
    ).T


class TestMoments(unittest.TestCase):
    def test_slice(self):
        rng = np.random.default_rng(241)
        for n in range(2, 10):
            for m in range(1, n):
                b = slices(n, m)
                c = rng.normal()
                v = rng.normal(size=n)
                k = np.triu(rng.normal(size=(n, n)), 1)
                obs = c + v @ b + np.sum(b * (k @ b), axis=0)
                actual = second_moment(n, m, c, v, (k + k.T).sum(1), (k * k).sum())
                np.testing.assert_allclose(
                    actual, [obs.mean(), obs.var()], rtol=1e-12, atol=1e-11
                )
                r = rng.random(n)
                coef = raw_coefficients(r, 10.0)
                a = r[:, None] * (1 + 9 * b)
                truth = ((a * a).sum(0) - 2 * a.sum(0) ** 2 / n) / (r @ r)
                np.testing.assert_allclose(
                    second_moment(n, m, *coef),
                    [truth.mean(), truth.var()],
                    rtol=1e-12,
                    atol=1e-10,
                )

    def test_independent(self):
        rng = np.random.default_rng(90)
        values = np.array([0.1, 1.1, 3.8])
        for n in range(2, 8):
            r = rng.random(n)
            raw = [np.mean(values**t) for t in range(1, 5)]
            g = np.array(list(itertools.product(values, repeat=n))) * r
            actual = ((g * g).sum(1) - 2 * g.sum(1) ** 2 / n) / (r @ r)
            np.testing.assert_allclose(
                independent_moments(r, raw),
                [actual.mean(), actual.var()],
                rtol=1e-12,
                atol=1e-12,
            )

    def test_median_bands(self):
        rng = np.random.default_rng(219)
        for n in [4, 5, 8, 11]:
            for count in [n, n - 1, 2]:
                r = np.zeros(n)
                r[:count] = rng.integers(1, 7, size=count)
                for m in [1, n // 2, n - 1]:
                    b = slices(n, m)
                    med = np.median(r[:count, None] * (1 + b[:count]), axis=0)
                    for tail in (0.0, 0.001, 0.1):
                        lo, hi, eps = median_band(r, m, 2.0, tail)
                        self.assertLessEqual(np.mean((med < lo) | (med > hi)), eps + 1e-12)

    def test_envelopes(self):
        rng = np.random.default_rng(31)
        for n in (6, 7, 9, 10):
            x = rng.normal(size=(n, 4))
            x[-1] = 0.0
            r = np.linalg.norm(x, axis=1)
            u = projection_space(x, r)
            e = rng.integers(0, n, size=(2, 5 * n))
            ctx = Context(u, e)
            p = ctx.pairs.toarray()
            h = p - np.outer(p.sum(1), p.sum(0))
            for m in [1, 2, n - 1]:
                mask = slices(n, m)
                rr = r[:, None] * (1 + 9 * mask)
                med = np.median(rr[r > 0], axis=0)
                t = np.log1p(rr / med[None, :])
                ds = ctx.exact(t)
                lo, hi, _ = median_band(r, m, 10)
                for j, lam in enumerate((0, 2)):
                    true = np.sum(t * ((h * (u @ u.T - lam)) @ t), axis=0)
                    np.testing.assert_allclose(ds[j], true, rtol=0, atol=1e-13)
                    for sign in (1, -1):
                        poly = envelope(ctx, r, 10.0, lo, hi, lam, sign)
                        lower = poly.evaluate(mask)
                        self.assertLessEqual(np.max(lower - sign * true), 2e-13)
                        obs = poly.moments(m)
                        np.testing.assert_allclose(
                            obs, [lower.mean(), lower.var()], rtol=1e-10, atol=1e-11
                        )
                        fixed = envelope(ctx, r, 10.0, lo, lo, lam, sign)
                        dt = ctx.exact(np.log1p(rr / lo))[j]
                        np.testing.assert_allclose(
                            fixed.evaluate(mask), sign * dt, atol=1e-13, rtol=0
                        )
                rate = np.mean(ds.min(0) > 0)
                for view in "AM":
                    prob = certificate(ctx, r, 4, m, 10, view, 0.001)["keep_lower"]
                    self.assertLessEqual(prob, (rate if view == "A" else 1 - rate) + 1e-12)

    def test_angular_budget(self):
        rng = np.random.default_rng(47)
        for n in (10, 49):
            x = rng.normal(size=(n, 4))
            x[:, 1] = 3.0
            e = rng.integers(0, n, size=(2, 4 * n))
            r, keep, _ = _radius(x, 64)
            w, gamma = budgets(x, r, keep)
            y = x[:, keep]
            direct = (np.outer(r, r) - y @ y.T).mean(1) / (n * y.var(axis=0).sum())
            np.testing.assert_allclose(w[0], direct, rtol=1e-12)
            np.testing.assert_allclose(w.sum(axis=1) + gamma, 1.0, rtol=1e-12)
            for a in diagnose(x, e, ("raw", "legacy", "projected"), draws=8):
                self.assertLessEqual(a["score"], a["ceiling"] + 1e-12)
            for a in diagnose(np.ones((n, 4)), e, draws=8):
                self.assertEqual(a["view"], "M")


if __name__ == "__main__":
    unittest.main()
