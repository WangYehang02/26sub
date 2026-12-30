"""Direct population regression versus the analytic matched-velocity decision."""

import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from velocity_risk import field, measure, risk
from context_space import project
from neighborhood import _radius


def explicit(x, edges, u):
    """Enumerate weighted arcs, independently centering on the recipient population."""
    r = _radius(x, 64)[0]
    R = np.log1p(r / np.median(r[r > 0]))
    length = np.linalg.norm(u.astype(float), axis=1)
    z = (
        np.column_stack([u / np.where(length > 0, length, 1.0)[:, None], length == 0])
        * R[:, None]
    )
    y = np.column_stack([z, R])
    nbr = [sorted({a for a, b in edges.T if b == i and a != i}) for i in range(len(r))]
    ids = np.flatnonzero([bool(h) for h in nbr])
    mu = y[ids].mean(0)
    center = y[ids] - mu
    sender = np.array([np.mean(y[nbr[i]], axis=0) for i in ids])
    global_mean = sender.mean(0)
    i, j, w = [], [], []
    for k, idx in enumerate(ids):
        for v in nbr[idx]:
            i.append(k)
            j.append(v)
            w.append(1 / len(ids) / len(nbr[idx]))
    return center, sender, global_mean, np.asarray(i), y[j], np.asarray(w)


class RiskTest(unittest.TestCase):
    def test_affine_population_field(self):
        rng = np.random.default_rng(10)
        for t in [0.0, 0.25, 0.5, 0.7, 1.0]:
            x, m = rng.normal(size=(2, 11))
            a = np.array([1 - t, t])
            # Conditioning two independent normal variables on their linear sum.
            location = np.outer(a, x - t * m) / np.dot(a, a)
            np.testing.assert_allclose(field(x, t, m), m + location[1] - location[0])
        h = lambda t: (1 - t) / (t * t + (1 - t) ** 2)
        integral, error = quad(lambda t: h(t) ** 2, 0.0, 1.0, epsabs=1e-13)
        self.assertAlmostEqual(integral, np.pi / 4, places=12)

    def test_direct_velocity_losses(self):
        rng = np.random.default_rng(8170)
        for k in range(22):
            x = rng.normal(size=(9, 4)).astype("f4")
            x[0, :] = 0
            x[1] = x[2]
            e = rng.integers(0, 9, size=(2, 29))
            e[1] %= 7
            u = project(x)
            if k % 2 == 0:
                u[2] = 0.0
            d = measure(x, e, u)
            center, sender, mu, idx, y, w = explicit(x, e, u)
            noise = rng.normal(size=y.shape)
            ha = center.copy()
            ha[:, -1] *= -1
            hr = np.zeros_like(ha)
            hr[:, -1] = center[:, -1]
            norm = lambda r: float(np.mean((r * r).sum(1)))
            np.testing.assert_allclose(norm(sender - mu), d["ez"] + d["er"], atol=1e-13)
            for t in (0.0, 0.25, 0.5, 0.87, 1.0):

                def loss(m):
                    # Antithetic integration is exact for differences because the shared
                    # quadratic noise term cancels. Use every actual directed arc.
                    result = []
                    for eps in [noise, -noise]:
                        pred = field(t * y + (1 - t) * eps, t, m[idx])
                        result.append(w @ np.sum((pred - y + eps) ** 2, axis=1))
                    return np.mean(result)

                h2 = ((1 - t) / (t * t + (1 - t) ** 2)) ** 2
                baseline = loss(np.broadcast_to(mu, sender.shape))
                np.testing.assert_allclose(
                    baseline - loss(sender), h2 * norm(sender - mu), atol=3e-13
                )
                for step in [0.36, d["step"], 1.2]:
                    angular = loss(mu + step * ha)
                    beta = np.clip(d["cov_r"] / d["vr"], -step, step) if d["vr"] else 0.0
                    for b in (beta, -step, 0.0, 0.3 * step, step):
                        radial = loss(mu + b * hr)
                        diff = (
                            step * d["angular"]
                            - step**2 * norm(ha)
                            - b * d["radial"]
                            + b * b * norm(hr)
                        )
                        self.assertAlmostEqual(radial - angular, h2 * diff, places=11)
                        if step == d["step"]:
                            self.assertGreaterEqual(
                                radial - angular + 2e-13,
                                d["lower_fraction"] * (baseline - loss(sender)),
                            )
                            if b == beta:
                                self.assertAlmostEqual(
                                    radial - angular,
                                    d["advantage_fraction"] * (baseline - loss(sender)),
                                    places=11,
                                )

    def test_identical_energy_opposite_sign(self):
        # One class forms a cycle on 4 vertices. Its opposite class has the same size.
        # Use two within-class contacts and one across, or one within and two across.
        x = np.array([[1.0, 0.0]] * 4 + [[-1.0, 0.0]] * 4, dtype="f4")
        u = project(x)
        equal = []
        for contacts, expected in [(2, 1.0), (1, -1.0)]:
            pairs = []
            for j in range(4):
                for start in (0, 4):
                    if contacts == 2:
                        pairs.append((start + j, start + (j + 1) % 4))
                    elif j % 2 == 0:
                        pairs.append((start + j, start + j + 1))
                pairs.append((j, 4 + j))
                if contacts == 1:
                    pairs.append((j, 4 + (j + 1) % 4))
            e = np.array(pairs).T
            e = np.column_stack((e, e[::-1]))
            self.assertEqual(np.bincount(e[1]).tolist(), [3] * 8)
            self.assertAlmostEqual(measure(x, e, u)["score"], expected, places=11)
            _, sender, mu, *_ = explicit(x, e, u)
            equal.append(((sender - mu) ** 2).sum(axis=1))
        np.testing.assert_allclose(equal, np.log(2) ** 2 / 9, atol=1e-13)

    def test_steps_and_zeros(self):
        # C_z=0.62, C_R=0.30. Independent radial adjustment can outperform
        # the best angular update even though the local angular slope is larger.
        d = risk(0.62, 0.30, 1.0, 0.36, 1.0, 0.36, 1e-14)
        self.assertEqual((d["shared"], d["bounded"], d["free"]), ("A", "M", "M"))
        for cz, cr in [(0.0, -0.2), (0.4, 0.2), (-0.3, 0)]:
            d = risk(cz, cr, 1.0, 1.0, 1.0, 1.0, 1e-14)
            self.assertEqual(d["shared"], "M")
            self.assertEqual(d["step"], 0.0)
        for x, e in [
            (np.eye(4, dtype="f4"), np.empty((2, 0), int)),
            (np.ones((4, 2), dtype="f4"), np.array([[0, 1], [1, 0]])),
        ]:
            d = measure(x, e)
            self.assertEqual(d["shared"], "M")
            self.assertEqual(d["advantage_fraction"], 0.0)
