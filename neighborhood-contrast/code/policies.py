"""Score constructions. No label vector is used by this module."""

import numpy as np
from evalcore import decision


def directions(v):
    a = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.divide(a, norm, out=np.zeros_like(a), where=norm > 1.0e-7)


class Readout:
    def __init__(self, f, ids):
        self.ang = str(f["branch"]) == "angular"
        self.n = len(f["r"])
        self.scale = 2 * (self.n - 1)
        self.f = f
        self.ids = ids
        self.sign, self.radial, self.rare = decision(f, ids)
        self.z = f["z"].astype(np.float64, copy=False)
        self.u = directions(self.z[:, ids, :])
        self.cos = (self.u[:, :, 0] * self.u[:, :, 1]).sum(-1)
        self.c = self.cos.clip(0, 1)
        self.q = self.u.mean(2)
        self.er = f["e"] / self.scale
        self.E = self.er**3
        self.r = f["r"] / self.scale
        self.bases = {}

    def base(self, sgn, rarity=False):
        key = (sgn, rarity)
        if key not in self.bases:
            base = 0.5 + sgn * (self.r - 0.5)
            if self.ang:
                base = (base + self.f["P"] / self.scale) / 2
            elif rarity:
                base = self.f["A"] / self.scale
            self.bases[key] = base
        return self.bases[key]

    def static(self, i):
        return self.base(self.sign[i], self.rare[i])

    def energy(self, i):
        return (2 * self.static(i) + self.E) / 3

    def align(self, i):
        base = self.static(i)
        if not self.c[:, i].any():
            return base[None, :]
        scores = np.empty((len(self.z), self.n))
        for fit, z in enumerate(self.z):
            v = np.einsum("bd,nd->bn", self.q[fit, i][None, :], z, optimize=False)
            v /= max(1.0e-10, v.std())
            scores[fit] = base + self.c[fit, i] * v[0]
        return scores

    def original(self, i):
        return self.energy(i) if self.radial[i] else self.align(i)

    def indicators(self):
        """Diagnostic ranks and signed cosines of the two observed cases."""
        ids = self.ids
        ranks = self.er[:, ids].mean(0)
        rank = self.r[ids]
        aux = self.f["proxy" if self.ang else "A"][ids] / self.scale
        return dict(
            sign=self.sign,
            radial=self.radial,
            rare=self.rare,
            r=rank,
            aux=aux,
            e=ranks,
            cos=self.cos.T,
            avgcos=self.cos.mean(0),
            gate=self.c.mean(0),
            votes=(self.cos > 0).mean(0),
            strength=np.abs(rank.mean(1) - 0.5) * 2,
        )
