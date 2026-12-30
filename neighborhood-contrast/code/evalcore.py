"""Reference set-up and exact midrank ensemble evaluator. Train and infer without labels."""

import csv
import ctypes as ct
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runtime"))
from detector7 import BASE, EXTRA, TIE_SEED, units, sha, decision, score, strict_order
from evaluate7 import metrics

__all__ = [
    "BASE",
    "EXTRA",
    "LARGE",
    "GRAPHS",
    "ROOT",
    "TIE_SEED",
    "decision",
    "score",
    "strict_order",
    "units",
    "sha",
    "metrics",
    "read",
    "table",
    "sample",
    "packet",
    "Metric",
]
LARGE = ("elliptic", "dgraphfin", "tsocial")
GRAPHS = BASE + EXTRA + LARGE


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def table(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def sample(pos, count=1000, seed=20261226):
    pos = np.asarray(pos, dtype=np.int64)
    if len(pos) < 2 or not (np.diff(pos) > 0).all():
        raise ValueError("Need at least two sorted unique positive IDs")
    n = len(pos)
    total = n * (n - 1) // 2
    starts = np.arange(n, dtype=np.int64)
    starts = starts * (2 * n - 1 - starts) // 2
    indices = np.random.default_rng(seed).choice(
        total, size=min(count, total), replace=False, shuffle=True
    )
    left = np.searchsorted(starts, indices, side="right") - 1
    right = left + 1 + indices - starts[left]
    return np.column_stack((pos[left], pos[right]))


def packet(path):
    d = json.loads((path / "meta.json").read_bytes())
    if d["labels_read"] or sha(path / "packet.npz") != d["packet_sha256"]:
        raise ValueError("Invalid training receipt")
    with np.load(path / "packet.npz", allow_pickle=False) as z:
        f = dict(z)
    if (
        str(f["graph"]) != d["graph"]
        or str(f["branch"]) != d["branch"]
        or list(f["seeds"]) != d["seeds"]
    ):
        raise ValueError("Packet identity mismatch")
    return f


class Metric:
    """Rows 0..4 per fit, 5 tied Borda, 6 strict Borda. Columns AP then AUROC (%)."""

    def __init__(self, y, engine="numpy"):
        self.y = np.ascontiguousarray(y, dtype=np.int8)
        n = len(y)
        if (
            self.y.ndim != 1
            or not np.isin(self.y, [-1, 0, 1]).all()
            or not (4 <= n < 100000000)
        ):
            raise ValueError("Invalid labels")
        self.n = n
        self.engine = engine
        self.ntot = int((self.y == 0).sum())
        self.ptot = int((self.y == 1).sum())
        self.buf = None
        self.order = np.ascontiguousarray(
            np.argsort(np.random.default_rng(TIE_SEED).permutation(n)), np.int32
        )
        self.priority = np.empty(n, dtype=np.uint32)
        p, i = ct.c_void_p, ct.c_int
        if engine == "cpu":
            self.lib = lib = ct.CDLL(str(ROOT / "exact.so"))
            lib.assess.argtypes = [i, i, p, p, p, i, i, i, i, p, p, p]
            lib.assess.restype = i
        elif engine == "gpu":
            self.lib = lib = ct.CDLL(str(ROOT / "exactGPU.so"))
            lib.create.argtypes = [i, p, p, p]
            lib.create.restype = p
            lib.destroy.argtypes = [p]
            lib.destroy.restype = None
            lib.run_gpu.argtypes = [p, i, p, i, i, i, i, p, p, p]
            lib.run_gpu.restype = i
            self.order = self.order[::-1].copy()
            size = ct.c_size_t(0)
            self.buf = lib.create(n, self.order.ctypes.data, self.y.ctypes.data, ct.byref(size))
            if not self.buf:
                raise RuntimeError("GPU allocation failed")
        elif engine != "numpy":
            raise ValueError("Expected cpu, gpu or numpy")

    def close(self):
        if self.buf:
            self.lib.destroy(self.buf)
            self.buf = None

    def __del__(self):
        self.close()

    def _ref(self, v, ab):
        r = np.full((7, 2), np.nan)
        for i, row in enumerate(v):
            r[i] = metrics(row, self.y, ab)[::-1]
        r[5] = metrics(units(v).sum(0), self.y, ab)[::-1]
        order = strict_order(v)
        rk = np.empty_like(order)
        rk[order] = np.arange(self.n, 0, -1)
        r[6] = metrics(rk, self.y, ab)[::-1]
        return r

    def __call__(self, values, ab, check=False):
        v = np.ascontiguousarray(values, np.float64).reshape(-1, self.n)
        a, b = map(int, ab)
        if not (0 <= a < self.n and 0 <= b < self.n and a != b and len(v) in [1, 5]):
            raise ValueError("Invalid pair or scores")
        y = self.y
        np1 = self.ptot - int(y[a] == 1) - int(y[b] == 1)
        nn = self.ntot - int(y[a] == 0) - int(y[b] == 0)
        if min(np1, nn) < 1:
            raise ValueError("No test positives or no test negatives")
        if self.engine == "numpy":
            return self._ref(v, ab)
        res = np.full((7, 2), np.nan)
        counts = np.full(2, -1, np.int32)
        if self.engine == "gpu":
            err = self.lib.run_gpu(
                self.buf,
                len(v),
                v.ctypes.data,
                a,
                b,
                np1,
                nn,
                res.ctypes.data,
                counts.ctypes.data,
                self.priority.ctypes.data if check else None,
            )
        else:
            err = self.lib.assess(
                self.n,
                len(v),
                v.ctypes.data,
                self.order.ctypes.data,
                y.ctypes.data,
                a,
                b,
                np1,
                nn,
                res.ctypes.data,
                self.priority.ctypes.data,
                counts.ctypes.data,
            )
        if err:
            raise RuntimeError(("Ranking failed", self.engine, err))
        if check:
            np.testing.assert_array_equal(units(v).sum(0), self.priority)
            np.testing.assert_allclose(
                res, self._ref(v, ab), atol=1.0e-9, rtol=0, equal_nan=True
            )
        return res
