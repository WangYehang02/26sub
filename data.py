"""Fetch hash-pinned public graphs and reconstruct the intervention design.

No raw data are distributed. Run this script from the supplement root.
Only known, manifest-matching files are decoded. No score code is imported.
"""

import argparse
import collections
import csv
import hashlib
import io
import json
import pickle
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

MANIFESTS = Path(__file__).resolve().parent / "manifests"


def rows(filename):
    with open(filename, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def jsonin(path):
    return json.loads(Path(path).read_bytes())


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def sites(g):
    if g in ("dev", "held", "all"):
        return [
            name
            for name, r in GRAPHS.items()
            if g == "all" or (int(r["gid"]) < 9) == (g == "dev")
        ]
    names = g.split(",")
    if not all(t in GRAPHS for t in names):
        raise ValueError("Unknown graph. See manifests/graphs.csv.")
    return list(dict.fromkeys(names))


GRAPHS = {r["graph"]: r for r in rows(MANIFESTS / "graphs.csv")}
DESIGN = {(r["graph"], int(r["seed"])): r for r in rows(MANIFESTS / "assignments.csv")}
FILES = {r["file"]: r for r in rows(MANIFESTS / "files.csv")}


def seeds(g):
    return sorted(s for h, s in DESIGN if h == g)


def required(g):
    if g in ("cora", "citeseer", "pubmed"):
        return [s for s in FILES if s.startswith("ind." + g + ".")]
    return {
        "blog": ["blogcatalog.zip"],
        "flickr_s": ["flickr.zip"],
        "flickr_l": ["class_map.json", "feats.npy", "adj_full.npz"],
        "computers": ["amazon_electronics_computers.npz"],
        "photo": ["amazon_electronics_photo.npz"],
        "cs": ["ms_academic_cs.npz"],
        "lastfm_asia": ["lastfm_asia.zip"],
        "wikics": ["wikics.json"],
    }[g]


def ensure(p, name, download):
    r = FILES[name]
    dest = p / name

    def verify(f):
        if f.stat().st_size != int(r["length"]) or sha(f) != r["sha256"]:
            raise ValueError("Size or SHA-256 mismatch for " + str(f))

    if dest.exists():
        verify(dest)
    elif download:
        p.mkdir(exist_ok=True, parents=True)
        target = p / (name + ".part")
        req = urllib.request.Request(
            r["url"], headers={"User-Agent": "graph-ranking-reproduction/1"}
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as reply, open(
                target, "wb"
            ) as output:
                while True:
                    chunk = reply.read(1048576)
                    if not chunk:
                        break
                    output.write(chunk)
                    if output.tell() > int(r["length"]):
                        raise ValueError("Unexpected download length for " + name)
            verify(target)
            target.replace(dest)
        finally:
            if target.exists():
                target.unlink()
    else:
        raise FileNotFoundError("Place the pinned file at " + str(dest) + " or add --download.")


class Limited(pickle.Unpickler):
    types = {
        "numpy.core.multiarray _reconstruct": np.core.multiarray._reconstruct,
        "numpy ndarray": np.ndarray,
        "__builtin__ list": list,
        "numpy dtype": np.dtype,
        "collections defaultdict": collections.defaultdict,
        "scipy.sparse.csr csr_matrix": sp.csr_matrix,
    }

    def find_class(self, mod, item):
        return self.types[mod + " " + item]


def planetoid(g, P):
    path = lambda k: P / ("ind." + g + "." + k)

    def rd(k):
        with path(k).open("rb") as h:
            return Limited(h, encoding="latin1").load()

    x, tx, allx, y, ty, ally, graph = [
        rd(k) for k in ("x", "tx", "allx", "y", "ty", "ally", "graph")
    ]
    assert not (x != allx[: x.shape[0]]).nnz and np.array_equal(y, ally[: len(y)])
    idx = np.loadtxt(path("test.index"), dtype=np.int64)
    si = np.sort(idx)
    assert si[0] == allx.shape[0] and np.unique(idx).size == len(idx)
    if g == "citeseer":
        # Copy labelled test rows into a range that includes the isolated, unlabelled IDs.
        block = sp.lil_matrix((si[-1] - si[0] + 1, x.shape[1]), dtype=tx.dtype)
        block[si - si[0]] = tx
        tx = block
        labels = np.zeros((block.shape[0], ty.shape[1]), dtype=ty.dtype)
        labels[si - si[0]] = ty
        ty = labels
    X = sp.vstack([allx, tx]).toarray()
    Y = np.vstack([ally, ty])
    X[idx] = X[si]
    Y[idx] = Y[si]
    assert np.isin(Y.sum(1), [0, 1]).all()
    Y = np.where(Y.sum(1) == 1, Y.argmax(1), -1)
    s, d = zip(*[(i, j) for i, l in graph.items() for j in l])
    return X, np.asarray((s, d)), Y


def loadpublic(g, P):
    if g in ("cora", "citeseer", "pubmed"):
        return planetoid(g, P)
    if g in ("cs", "computers", "photo"):
        f = "ms_academic_cs" if g == "cs" else "amazon_electronics_" + g
        with np.load(P / (f + ".npz"), allow_pickle=False) as a:

            def matrix(k):
                return sp.csr_matrix(
                    tuple(a[k + "_" + x] for x in ("data", "indices", "indptr")),
                    shape=a[k + "_shape"],
                )

            x = matrix("attr")
            assert x.data.min() >= 0
            x = x.toarray()
            x[x > 0] = 1
            return x, np.asarray(matrix("adj").nonzero()), a["labels"]
    if g in ("blog", "flickr_s"):
        name = "blogcatalog" if g == "blog" else "flickr"
        with zipfile.ZipFile(P / (name + ".zip")) as z:

            def mem(k):
                return io.BytesIO(z.read(name + ".attr/" + k))

            x = sp.load_npz(mem("attrs.npz")).toarray()
            e = np.loadtxt(mem("edgelist.txt"), dtype=np.int64).T
            l = np.loadtxt(mem("labels.txt"), dtype=np.int64)
            assert np.array_equal(l[:, 0], np.arange(len(x))) and l.shape[1] == 2
            return x, e, l[:, 1] - 1
    if g == "flickr_l":
        l = jsonin(P / "class_map.json")
        return (
            np.load(P / "feats.npy", allow_pickle=False),
            np.asarray(sp.load_npz(P / "adj_full.npz").nonzero()),
            np.array([l[str(i)] for i in range(len(l))]),
        )
    return reserved(g, P)


def reserved(g, P):
    if g == "lastfm_asia":
        with zipfile.ZipFile(P / "lastfm_asia.zip") as z:

            def raw(k):
                return z.read("lasftm_asia/lastfm_asia_" + k)

            labels = np.loadtxt(
                io.BytesIO(raw("target.csv")), skiprows=1, delimiter=",", dtype=np.int64
            )
            assert np.array_equal(labels[:, 0], np.arange(len(labels)))
            y = labels[:, 1]
            a = json.loads(raw("features.json"))
            assert len(a) == len(y)
            maxid = max(j for k in a.values() for j in k)
            assert all(0 <= j for k in a.values() for j in k)
            X = np.zeros((len(y), maxid + 1), np.float32)
            for i in range(len(y)):
                X[i, a[str(i)]] = 1.0
            e = np.loadtxt(
                io.BytesIO(raw("edges.csv")), skiprows=1, delimiter=",", dtype=np.int64
            )
            return X, e.T, y
    if g == "wikics":
        a = jsonin(P / "wikics.json")
        x = np.array(a["features"], dtype=np.float32)
        y = np.array(a["labels"], dtype=np.int64)
        assert len(x) == len(a["links"])
        e = np.array(
            [(i, j) for i, vals in enumerate(a["links"]) for j in vals], dtype=np.int64
        ).T
        return x, e, y
    raise ValueError(g)


def draw(tags, degree, y, graphidx, seed):
    rng = np.random.default_rng([seed, graphidx])
    valid = np.flatnonzero(y >= 0)
    D = defaultdict(lambda: defaultdict(list))
    for i in rng.permutation(valid):
        D[degree[i]][y[i]].append(i)
    quads = []
    skipped = 0
    for deg, groups in D.items():
        qq = {}
        for c, ids in groups.items():
            pairs = [(i, j) for i, j in zip(ids[::2], ids[1::2]) if tags[i] != tags[j]]
            if pairs:
                qq[c] = pairs
        # Greedy by remaining counts. Ordering within class and tied class order are randomized.
        while len(qq) > 1:
            a, b = sorted(qq, key=lambda k: len(qq[k]), reverse=True)[:2]
            q = (*qq[a].pop(), *qq[b].pop())
            if not qq[a]:
                del qq[a]
            if not qq[b]:
                del qq[b]
            if len(set(tags[list(q)])) < 4:
                skipped += 1
                continue
            quads.append(q)
    n = len(quads)
    q = np.array(quads, dtype=np.int32).reshape((-1, 4))
    q = rng.permutation(q)[: len(tags) // 80]
    flip = rng.integers(0, 2, len(q), dtype=np.int8)
    return q, flip, n, skipped


def perm(n, q, flip):
    pm = np.arange(n, dtype=np.int32)
    pc = pm.copy()
    pc[q] = q[:, [1, 0, 3, 2]]
    pm[q] = np.where(flip[:, None] > 0, q[:, [3, 2, 1, 0]], q[:, [2, 3, 0, 1]])
    return pc, pm


def validate_perms(degree, y, tags, q, flip):
    n = len(y)
    ix = np.arange(n)
    T = np.zeros(n, bool)
    T[q] = 1
    assert T.sum() == q.size
    assert (degree[q] == degree[q[:, :1]]).all() and (y[q] >= 0).all()
    assert (np.diff(np.sort(tags[q]), axis=1) > 0).all()
    for a, p in enumerate(perm(n, q, flip)):
        assert (
            np.array_equal(p[p], ix)
            and np.array_equal(p != ix, T)
            and np.array_equal(tags[p] != tags, T)
        )
        assert np.array_equal(T[p], T) and np.array_equal(degree[p], degree)
        assert np.array_equal(y[p] != y, T if a else np.zeros(n, bool))


def swap(ed, degree, seed, gid):
    n = len(degree)
    rng = np.random.default_rng([400041, gid, int(seed)])
    a, b = ed[:, ed[0] < ed[1]]
    assert len(a) * 2 == ed.shape[1]
    ids = (a * n + b).astype(np.int64)
    ix = rng.permutation(len(a))
    assert len(ids) == len(np.unique(ids))
    valid = set(ids.tolist())
    seen = np.zeros(n, dtype=bool)
    q = []
    pos = 0
    rejected = 0

    def undirected(i, j):
        return min(i, j) * n + max(i, j)

    while len(q) < n // 80:
        chosen = []
        while pos < len(ix) and len(chosen) < 2:
            k = ix[pos]
            pos += 1
            if not seen[a[k]] and not seen[b[k]]:
                chosen.append(k)
        if len(chosen) < 2:
            break
        i, j = chosen
        u, v, r, t = int(a[i]), int(b[i]), int(a[j]), int(b[j])
        if len({u, v, r, t}) != 4:
            rejected += 1
            continue
        if rng.integers(2):
            r, t = t, r
        if undirected(u, t) in valid or undirected(r, v) in valid:
            rejected += 1
            continue
        seen[[u, v, r, t]] = 1
        q.append([u, v, r, t])
    q = np.asarray(q, dtype=np.int32).reshape(-1, 4)
    assert len(q) == n // 80
    e = apply_switch(ed, q, n)
    assert e.shape == ed.shape and np.array_equal(np.bincount(e[1], minlength=n), degree)
    assert np.array_equal(np.bincount(e[0], minlength=n), degree)
    assert not (e[0] == e[1]).any() and len(np.unique(e[0] * n + e[1])) == ed.shape[1]
    assert np.array_equal(np.sort(e[1] * n + e[0]), e[0] * n + e[1])
    codes = np.setdiff1d(e[0] * n + e[1], ed[0] * n + ed[1], assume_unique=True)
    assert len(codes) == len(q) * 4 and np.array_equal(np.sort(codes // n), np.sort(q.ravel()))
    return q, e, pos, rejected


def apply_switch(e, q, n):
    u, v, r, t = q.T.astype(np.int64)
    drop = np.concatenate([u * n + v, v * n + u, r * n + t, t * n + r])
    add = np.concatenate([u * n + t, t * n + u, r * n + v, v * n + r])
    kept = np.setdiff1d(e[0] * n + e[1], drop, assume_unique=True)
    allc = np.sort(np.concatenate([kept, add]))
    return np.stack((allc // n, allc % n))


def prepare(g, raw, out, download):
    for file in required(g):
        ensure(raw, file, download)
    x, e, y = loadpublic(g, raw)
    n = len(x)
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    assert (
        np.isfinite(x).all()
        and x.ndim == 2
        and e.shape[0] == 2
        and 0 <= e.min()
        and e.max() < n
    )
    assert y.shape == (n,) and np.unique(y[y >= 0]).size >= 2
    graph = sp.csr_matrix((np.ones(e.shape[1], np.float32), tuple(e)), shape=(n, n))
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data[:] = 1
    nb = (graph != graph.T).nnz
    graph = graph.maximum(graph.T)
    graph.sort_indices()
    edge = np.ascontiguousarray(graph.nonzero(), dtype=np.int64)
    degree = np.bincount(edge[1], minlength=n)
    assert np.array_equal(degree, np.bincount(edge[0], minlength=n))
    # Equality only. No comparison by norm, distance or graph statistics.
    tags = np.unique(
        np.fromiter((hashlib.sha256(row).digest() for row in x), dtype="V32", count=n),
        return_inverse=True,
    )[1]

    manifest = GRAPHS[g]
    gid = int(manifest["gid"])
    assert all(
        digest(v) == manifest[k]
        for k, v in [("edge_hash", edge), ("x_hash", x), ("label_hash", y)]
    )
    folder = out / g
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "x.npy", x)
    np.save(folder / "edges.npy", edge)
    for seed in seeds(g):
        expected = DESIGN[g, seed]
        q, flip, capacity, skipped = draw(tags, degree, y, gid, seed)
        validate_perms(degree, y, tags, q, flip)
        switches, changed, examined, rejected = swap(edge, degree, seed, gid)
        for key, v in [
            ("quartets", q),
            ("flips", flip),
            ("switches", switches),
            ("edges", changed),
        ]:
            if digest(v) != expected[key]:
                raise ValueError("Design mismatch at " + str((g, seed, key)))
        assert q.size == switches.size == int(expected["targets"])
        np.savez_compressed(
            folder / (str(seed) + ".npz"), quartets=q, flips=flip, switches=switches
        )
    print(g, "verified", n, "nodes", len(seeds(g)), "assignments", flush=True)


def instance(cache, g, seed, arm):
    """Return the detector input and a separate Boolean evaluation target vector."""
    p = Path(cache) / g
    x = np.load(p / "x.npy", allow_pickle=False, mmap_mode="r")
    edges = np.load(p / "edges.npy", allow_pickle=False, mmap_mode="r")
    if digest(x) != GRAPHS[g]["x_hash"] or digest(edges) != GRAPHS[g]["edge_hash"]:
        raise ValueError("Corrupt graph cache")
    record = DESIGN[g, seed]
    if arm not in ("C", "M", "E"):
        raise ValueError(arm)
    with np.load(p / (str(seed) + ".npz"), allow_pickle=False) as f:
        for k in ["quartets", "flips", "switches"]:
            if digest(f[k]) != record[k]:
                raise ValueError("Corrupt intervention cache")
        q = f["switches"] if arm == "E" else f["quartets"]
        if arm == "E":
            edges = apply_switch(edges, q, len(x))
            assert digest(edges) == record["edges"]
        else:
            x = x[perm(len(x), q, f["flips"])[int(arm == "M")]]
    labels = np.zeros(len(x), bool)
    labels[q] = True
    assert labels.sum() == int(record["targets"])
    return x, edges, labels


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument(
        "--graphs", default="cora", help="Comma-separated keys, dev, held, or all"
    )
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for g in sites(args.graphs):
        prepare(g, args.raw, args.cache, args.download)
