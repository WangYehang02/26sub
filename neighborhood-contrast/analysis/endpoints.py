"""Cache repeated rankings for the protocol comparison."""

import ctypes as ct
import numpy as np
from evalcore import ROOT, TIE_SEED, units


class Cached:
    """Sort once when a family of queries yields an identical full ranking."""

    def __init__(self, metric):
        self.e = metric
        self.store = {}
        self.from_pri = ct.CDLL(str(ROOT / "exact.so")).from_priority
        P, I = ct.c_void_p, ct.c_int
        self.from_pri.argtypes = [I, P, P, P, I, I, I, I, P, P, P]
        self.from_pri.restype = I
        self.tie = np.random.default_rng(TIE_SEED).permutation(metric.n)

    def apply(self, key, create, ab, check=False):
        if key not in self.store:
            vals = np.atleast_2d(create())
            pri = np.ascontiguousarray(units(vals).sum(0), dtype=np.uint32)
            order = np.ascontiguousarray(np.lexsort((self.tie, pri)), np.int32)
            self.store[key] = (pri, order)
        pri, order = self.store[key]
        a, b = map(int, ab)
        y = self.e.y
        p = self.e.ptot - int(y[a] == 1) - int(y[b] == 1)
        q = self.e.ntot - int(y[a] == 0) - int(y[b] == 0)
        out = np.zeros((2, 2))
        ret = self.from_pri(
            len(y),
            pri.ctypes.data,
            order.ctypes.data,
            y.ctypes.data,
            a,
            b,
            p,
            q,
            out[0].ctypes.data,
            out[1].ctypes.data,
            None,
        )
        if ret:
            raise ValueError("Bad metric result")
        if check:
            np.testing.assert_allclose(out, self.e(create(), ab)[5:], atol=1.0e-9, rtol=0)
        return out
