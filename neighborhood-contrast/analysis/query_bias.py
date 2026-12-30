"""Fixed-query ranges when the observed positive pairs can be reweighted."""

from pathlib import Path
import argparse
from multiprocessing import Pool
import json
from tempfile import TemporaryDirectory
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from evalcore import sha, read, table, packet, sample, Metric, LARGE
from policies import Readout
from budget import extended

RATIOS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0)


class Curve:
    """Partial sums under the ordered empirical distribution, with optional masses."""

    def __init__(self, delta, mass=None):
        v = np.asarray(delta, dtype=float)
        p = np.ones_like(v) if mass is None else np.asarray(mass, dtype=float)
        if (
            v.ndim != 1
            or not len(v)
            or v.shape != p.shape
            or not np.isfinite(v).all()
            or not np.isfinite(p).all()
            or (p < 0).any()
            or not p.sum() > 0
        ):
            raise ValueError("Invalid observations or masses")
        idx = np.argsort(v)
        v, p = v[idx], p[idx] / p.sum()
        self.prob = np.r_[0.0, np.cumsum(p)]
        self.prob[-1] = 1.0
        self.prefix = np.r_[0.0, np.cumsum(p * v)]
        self.mean = float(self.prefix[-1])

    def minimum(self, gamma):
        if gamma < 1 or not np.isfinite(gamma):
            raise ValueError("Require finite ratio at least one")
        t = gamma - 1.0
        return float(np.min((self.mean + t * self.prefix) / (1 + t * self.prob)))

    def maximum(self, gamma):
        if gamma < 1 or not np.isfinite(gamma):
            raise ValueError("Require finite ratio at least one")
        t = gamma - 1.0
        return float(
            np.max((self.mean + t * (self.mean - self.prefix)) / (1 + t * (1 - self.prob)))
        )


def panels(curves, weights):
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    if len(w) != len(curves) or not np.isfinite(w).all() or not (w > 0).all():
        raise ValueError("Panel weights")
    bound = lambda gamma: float(w @ [r.minimum(gamma) for r in curves])
    if bound(1.0) <= 0:
        limit = 1.0
    elif bound(32.0) > 0:
        limit = None
    else:
        a, b = 1.0, 32.0
        for _ in range(42):
            m = (a + b) * 0.5
            if bound(m) > 0:
                a = m
            else:
                b = m
        limit = (a + b) / 2
    return [
        dict(
            ratio=g,
            lower=bound(g),
            upper=float(w @ [r.maximum(g) for r in curves]),
            cross=limit,
        )
        for g in RATIOS
    ]


def directions(path):
    data = read(path)
    out = []
    for kind in ("historical", "audited"):
        bygraph = {}
        pairs = 0
        for r in data:
            if r["protocol"] != kind:
                continue
            p = int(r["population"])
            if not p:
                raise ValueError("No reference")
            delta = int(int(r["pair"]) == p) - int(int(r["first"]) == p)
            m = int(r["count"])
            pairs += m
            bygraph.setdefault(r["graph"], np.zeros(3))[1 + delta] += m
        assert len(bygraph) == 24
        cur = [Curve([-100.0, 0.0, 100.0], x) for x in bygraph.values()]
        for q in panels(cur, np.ones(len(cur))):
            out.append(
                dict(
                    population=kind,
                    method="ordered",
                    metric="accuracy",
                    graphs=len(cur),
                    pairs=pairs,
                    **q,
                )
            )
    return out


def compare(model, y, ids):
    f = Readout(model, ids)
    metric = Metric(y, "cpu")
    try:
        rows = []
        for i, ab in enumerate(ids):

            def value(scores):
                return np.array(metric(scores, ab)[5], copy=True)

            result = value(f.original(i))
            energy = value(f.er)
            projected = value(f.align(i))
            first, second = [value(extended(f, [obs], 1)[1]()) for obs in ab]
            rows.append([result, first, second, energy, np.maximum(energy, projected)])
    finally:
        metric.close()
    both, a, b, en, best = np.transpose(np.asarray(rows), (1, 0, 2))
    diffs = dict(
        ordered=np.stack([both - a, both - b], 1).reshape(-1, 2),
        random=both - (a + b) / 2,
        energy=both - en,
        ceiling=both - best,
    )
    weight = np.exp2(f.r[ids].sum(1))
    assert weight.min() >= 1 and weight.max() <= 4
    info = {}
    for kind, d in diffs.items():
        w = np.repeat(weight, 2) if kind == "ordered" else weight
        for j, key in enumerate(("AP", "AUROC")):
            x = d[:, j]
            info[(kind, key)] = (
                Curve(x),
                float(w @ x / w.sum()),
                float((1 / w) @ x / (1 / w).sum()),
            )
    return info


def run_one(task):
    root, g, v, y, cache = task
    if y is None:
        with np.load(root / "bench" / (g + ".npz"), allow_pickle=False) as z:
            ids = z["ids"]
            y = z["y"]
    else:
        ids = sample(np.flatnonzero(y == 1), 200, 20270110)
    if not ((y[ids] == 1).all() or (y[ids] == -1).all()):
        raise ValueError("Invalid support set")
    if cache:
        model = packet(root / "pairs" / g / v)
    else:
        from views import train_one, SEEDS

        with TemporaryDirectory() as td:
            dest = Path(td)
            train_one((root / "inputs" / (g + ".npz"), dest, v, SEEDS))
            model = packet(dest / g / v)
    if (str(model["branch"]) == "angular") != (v == "A"):
        raise ValueError("Incorrect view")
    data = compare(model, y, ids)
    return len(ids), data


def jobs_for(panel, root, cache):
    if panel == "assignment":
        from assignment_eval import require_fit, outcomes

        manifest = json.loads((root / "aggregate" / "manifest.json").read_bytes())
        for n, v in manifest["digests"].items():
            if sha(root / "aggregate" / n) != v:
                raise ValueError("Check main evaluation")
        members, idx = require_fit(root)
        profiles, _ = outcomes(root, members, idx)
        return [
            (root, idx[j]["unit"]["graph"], idx[j]["unit"]["Shared"], y, True)
            for j, y in profiles.items()
        ], None
    ref = ROOT / "tables" / panel
    parents = {r["graph"]: r["parent"] for r in read(ref / "graphs.csv")}
    views = {
        r["graph"]: r["view"] for r in read(ref / "subspace.csv") if r["graph"] not in LARGE
    }
    jobs = [(root, g, v, None, cache) for g, v in views.items()]
    jobs.sort(key=lambda j: -(root / "inputs" / (j[1] + ".npz")).stat().st_size)
    return jobs, [parents[t[1]] for t in jobs]


def run(panel, root, cache, jobs):
    if panel == "votes":
        return directions(ROOT / "tables/development/transitions.csv")
    tasks, parents = jobs_for(panel, root, cache)
    assert len(tasks) == {"development": 24, "external": 30, "assignment": 311}[panel]
    samples = np.ones(len(tasks))
    if panel == "external":
        samples = np.array([1.0 / parents.count(p) for p in parents])
    with Pool(jobs, maxtasksperchild=24) as pool:
        values = []
        for k, x in enumerate(pool.imap(run_one, tasks, chunksize=1)):
            values.append(x)
            if panel != "assignment" or (k + 1) % 100 == 0:
                print("Verified", k + 1, "of", len(tasks), flush=True)
    weights = samples / samples.sum()
    total = sum(n for n, d in values)
    out = []
    for name in values[0][1]:
        curves, hi, lo = zip(*(x[name] for n, x in values))
        high, low = float(weights @ hi), float(weights @ lo)
        for q in panels(curves, weights):
            if q["ratio"] == 4:
                assert q["lower"] - 1e-8 <= min(high, low) and q["upper"] + 1e-8 >= max(
                    high, low
                )
            out.append(
                dict(
                    population=panel,
                    method=name[0],
                    metric=name[1],
                    graphs=len(tasks),
                    pairs=total,
                    high=high,
                    low=low,
                    **q,
                )
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("development", "external", "assignment", "votes"))
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument(
        "--cached", action="store_true", help="Use earlier verified fits kept in pairs/"
    )
    a = p.parse_args()
    if a.out.exists() or a.jobs < 1 or not __debug__ or (a.panel != "votes" and a.work is None):
        raise ValueError("Use a new output and provide a work directory")
    rows = run(a.panel, a.work, a.cached, a.jobs)
    table(a.out, rows)
    print("Complete", len(rows))
