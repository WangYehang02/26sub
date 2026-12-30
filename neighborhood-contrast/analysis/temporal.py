"""First incoming negative feedback. Past features, middle supports and future outcomes."""

from pathlib import Path
import sys, argparse
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from evalcore import sha, table, sample
from scipy.sparse import csr_matrix

FILES = {
    "alpha": (
        "soc-sign-bitcoinalpha.csv.gz",
        "3a178611b9c2f39c9a0dc75936f28557317f1733319b49da4838232b3757cd76",
    ),
    "otc": (
        "soc-sign-bitcoinotc.csv.gz",
        "6424ac981dad3a019f697fc1b9fcd85c19d8d9f039797758e9ffb6fea100c373",
    ),
    "hyperlink": (
        "soc-redditHyperlinks-title.tsv",
        "b6ea49dcbc83f948b177b341cace8c37fb8f12fc1b0e18bbfd1ba4630b699893",
    ),
}


def events(g, path):
    if g == "hyperlink":
        f = pd.read_csv(path, sep="\t", usecols=[0, 1, 3, 4], na_filter=False, quoting=3)
        assert len(f) == 571927
        s, t, time, weight = [v.to_numpy() for _, v in f.items()]
        time = pd.to_datetime(time, utc=True).astype("int64").to_numpy() / 1.0e9
        assert set(np.unique(weight)) == {-1, 1}
    else:
        f = pd.read_csv(path, header=None)
        assert len(f) == {"alpha": 24186, "otc": 35592}[g]
        s, t, weight, time = [v.to_numpy() for _, v in f.items()]
        weight = weight.astype(float) / 10
    assert np.isfinite(weight).all() and np.isfinite(time).all() and np.max(np.abs(weight)) <= 1
    return s, t, time, weight


def graph(s, t, timestamp, weight):
    n_event = len(timestamp)
    thresholds = np.sort(timestamp)[[int(0.6 * n_event) - 1, int(0.8 * n_event) - 1]]
    early = timestamp <= thresholds[0]
    mid = (timestamp > thresholds[0]) & (timestamp <= thresholds[1])
    late = timestamp > thresholds[1]
    assert early.any() and mid.any() and late.any()
    names = pd.Index(pd.unique(np.concatenate([s[early], t[early]])))
    n = len(names)
    s = names.get_indexer(s)
    t = names.get_indexer(t)
    assert min(s[early].min(), t[early].min()) >= 0
    u, v = s[early], t[early]
    past = timestamp[early]
    w = weight[early]
    span = max(1.0, past.max() - past.min())
    xx = []
    for direction in (0, 1):
        a, b = (u, v) if direction == 0 else (v, u)
        count = np.bincount(a, minlength=n)
        distinct = np.diff(csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).indptr)
        first = np.full(n, past.max())
        last = np.full(n, past.min())
        np.minimum.at(first, a, past)
        np.maximum.at(last, a, past)
        lag_first = np.where(count, (past.max() - first) / span, 0.0)
        lag_last = np.where(count, (past.max() - last) / span, 0.0)
        neg = np.bincount(a, (w < 0).astype(float), minlength=n) / np.maximum(count, 1)
        mean = np.bincount(a, w, minlength=n) / np.maximum(count, 1)
        xx.extend([np.log1p(count), np.log1p(distinct), lag_first, lag_last, neg, mean])
    x = np.ascontiguousarray(np.column_stack(xx), np.float32)
    keep = u != v
    arcs = np.ascontiguousarray(
        np.unique(np.column_stack([u[keep], v[keep]]), axis=0).T, dtype=np.int64
    )
    design = dict(
        n=n,
        raw_events=len(timestamp),
        early=int(early.sum()),
        middle=int(mid.sum()),
        late=int(late.sum()),
        cutoff1=float(thresholds[0]),
        cutoff2=float(thresholds[1]),
        edges=arcs.shape[1],
    )
    return x, arcs, design, (early, mid, late, t, weight)


def outcomes(n, early, mid, late, t, weight):
    def seen(period):
        ii = t[period & (t >= 0)]
        return np.bincount(ii, minlength=n) > 0

    neg = weight < 0
    first = seen(early & neg)
    second = seen(mid & neg)
    eligible = (~first) & (~second) & seen(late)
    pos = np.flatnonzero((~first) & second)
    y = np.where(eligible, seen(late & neg), -1).astype(np.int8)
    assert (y[pos] == -1).all()
    return pos, y


def make(g, resources, root):
    inp = root / "inputs" / (g + ".npz")
    filename, digest = FILES[g]
    path = resources / filename
    assert sha(path) == digest
    s, t, time, w = events(g, path)
    x, arcs, rec, target = graph(s, t, time, w)
    # Future feature perturbation must leave every graph value unchanged.
    zero = np.where(target[0], w, 0.0)
    xcheck, echeck, design, _ = graph(s, t, time, zero)
    assert np.array_equal(x, xcheck) and np.array_equal(arcs, echeck) and rec == design
    pos, y = outcomes(len(x), *target)
    with inp.open("xb") as f:
        np.savez(f, x=x, edge_index=arcs)
    ok = len(pos) >= 2 and (y == 1).any() and (y == 0).any()
    ids = sample(pos, 1000, 20261231) if ok else np.empty((0, 2), np.int64)
    with (root / "bench" / inp.name).open("xb") as f:
        np.savez_compressed(f, y=y, pos=pos, ids=ids)
    info = dict(
        graph=g,
        parent="Hyperlinks" if g == "hyperlink" else "Trust",
        **rec,
        pairs=len(ids),
        support_positives=len(pos),
        test_pos=(y == 1).sum(),
        test_neg=(y == 0).sum(),
        input_sha256=sha(inp),
        source_sha256=digest,
        valid=int(ok),
        future_sign_check=1,
    )
    print(g, rec["n"], len(pos), info["test_pos"], info["test_neg"], flush=True)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("temporal"))
    a = p.parse_args()
    for d in ("inputs", "bench", "tables", "logs"):
        (a.out / d).mkdir(exist_ok=True, parents=True)
    table(a.out / "tables/graphs.csv", [make(g, a.raw, a.out) for g in FILES])
