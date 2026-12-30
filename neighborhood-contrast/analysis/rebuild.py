"""Build development inputs and separate evaluation pools from the 27 public releases."""

import argparse
from collections import namedtuple
import hashlib
import io
import json
from multiprocessing import Pool
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
from scipy.io import loadmat
from scipy.sparse import csr_matrix, issparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from flowselect import check_inputs
from evalcore import BASE, EXTRA, LARGE, read, table, sha, sample
from evaluate7 import STREAMS

DOCS = ROOT / "tables" / "development"
RAW = json.loads((DOCS / "raw_files.json").read_bytes())
REF = {r["graph"]: r for r in read(DOCS / "graphs.csv")}
Graph = namedtuple("Graph", "x edge y support target", defaults=(None, None))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(a):
    h = hashlib.sha256()
    for i in range(0, len(a), 16384):
        v = np.ascontiguousarray(a[i : i + 16384])
        h.update(memoryview(v).cast("B"))
    return h.hexdigest()


def checked(raw, graph):
    paths = {}
    for name, expected in RAW[graph]["sources"].items():
        require(Path(name).name == name, "Invalid release filename")
        p = raw / name
        require(p.is_file() and sha(p) == expected, "Missing or changed file " + name)
        paths[name] = p
    return paths


def zipped_mat(path, keys):
    with ZipFile(path) as z:
        [part] = [k for k in z.namelist() if k.endswith(".mat")]
        return loadmat(io.BytesIO(z.read(part)), variable_names=keys)


def pyg_graph(path, g):
    import torch
    from torch_geometric.data import Data
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage

    known = [Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]
    prior = list(torch.serialization.get_safe_globals())
    try:
        torch.serialization.add_safe_globals(known)
        with ZipFile(path) as z:
            release = io.BytesIO(z.read(g + ".pt"))
        obj = torch.load(release, weights_only=True, map_location="cpu")
    finally:
        torch.serialization.clear_safe_globals()
        torch.serialization.add_safe_globals(prior)
    labels = obj.y.numpy().reshape(-1)
    if g.startswith("inj_"):
        labels = labels > 0
    return Graph(obj.x.numpy(), obj.edge_index.numpy(), labels)


def payments(paths):
    import pandas as pd

    def extract(name, **how):
        with ZipFile(paths["elliptic_" + name + ".zip"]) as z:
            [item] = [k for k in z.namelist() if k.endswith(".csv")]
            with z.open(item) as f:
                return pd.read_csv(f, **how)

    columns = {i: "float32" for i in range(1, 167)}
    columns[0] = "int64"
    nodes = extract("features", header=None, dtype=columns)
    ids = pd.Index(nodes.pop(0))
    edges = extract("edgelist")
    truth = extract("classes")
    require(ids.is_unique and np.array_equal(truth["txId"], ids), "Transaction order changed")
    e = np.array([ids.get_indexer(edges[k]) for k in edges.columns])
    y = truth["class"].astype(str).map({"1": 1, "2": 0, "unknown": -1}).to_numpy()
    t = nodes[1].to_numpy()
    return Graph(nodes.to_numpy(), e, y, t <= 34, t >= 35)


def load_graph(g, raw):
    paths = checked(raw, g)
    if g == "elliptic":
        return payments(paths)
    [path] = paths.values()
    if path.name.endswith(".pt.zip"):
        return pyg_graph(path, g)
    if path.suffix == ".mat":
        data = loadmat(path, variable_names=["Attributes", "Network", "Label"])
        return Graph(
            data["Attributes"], np.array(data["Network"].nonzero()), data["Label"].reshape(-1)
        )
    if g in ("amazon_all", "yelpchi_all"):
        data = zipped_mat(path, ["features", "homo", "label"])
        y = data["label"].astype(np.int64).ravel()
        if g == "amazon_all":
            y[:3305] = -1
        return Graph(data["features"], np.array(data["homo"].nonzero()), y)
    if path.suffix == ".dgl":
        import dgl

        graph = dgl.load_graphs(str(path))[0][0]
        y = graph.ndata["label"].numpy()
        if g == "tfinance":
            y = np.argmax(y, axis=1)
        e = np.array([v.numpy() for v in graph.edges(order="eid")])
        return Graph(graph.ndata["feature"].numpy(), e, y.ravel())
    if g == "dgraphfin":
        with np.load(path, allow_pickle=False) as file:
            y = file["y"].ravel()
            train = np.zeros(len(y), bool)
            test = np.zeros(len(y), bool)
            train[file["train_mask"]] = True
            test[file["test_mask"]] = True
            require(not np.any((train | test)[file["valid_mask"]]), "Development set overlaps")
            return Graph(
                file["x"],
                file["edge_index"].T,
                np.where(np.isin(y, [0, 1]), y, -1),
                train,
                test,
            )
    if g in ("questions", "tolokers"):
        with np.load(path, allow_pickle=False) as f:
            x = f["node_features"]
            u, v = f["edges"].T
            links = csr_matrix((np.ones(len(u)), (u, v)), shape=(len(x), len(x)))
            arcs = np.array(links.maximum(links.T).nonzero())
            return Graph(
                x, arcs, f["node_labels"].ravel(), f["train_masks"][0], f["test_masks"][0]
            )
    raise ValueError("Unrecognized format for " + g)


def eligibility(g, data, raw, y):
    target = y.copy()
    if g == "reddit":
        require(not (target[10000:] > 0).any(), "Unexpected target on context nodes")
        target[10000:] = -1
    if g in ("amazon", "yelpchi"):
        parent = g + "_all"
        [p] = checked(raw, parent).values()
        key = "net_upu" if g == "amazon" else "net_rur"
        public = zipped_mat(p, [key, "features", "label"])
        a = public[key].tocsr()
        a.eliminate_zeros()
        ids = np.flatnonzero(np.diff(a.indptr))
        require(len(ids) == len(y), "Incorrect parent relation")
        require(np.array_equal(public["label"].ravel()[ids], y), "Parent outcomes differ")
        xx = public["features"].tocsr()[ids].toarray().astype("f4")
        require(np.array_equal(xx, data.x), "Parent attributes differ")
        edge = csr_matrix(
            (np.ones(data.edge.shape[1]), tuple(data.edge)), shape=(len(y), len(y))
        )
        require((a[ids][:, ids] != edge).nnz == 0, "Parent edges differ")
        if g == "amazon":
            target[ids < 3305] = -1
    if data.support is None:
        s = t = target >= 0
    else:
        s, t = np.asarray(data.support, bool), np.asarray(data.target, bool)
        require(not np.any(s & t), "Published split overlaps")
    return target, s, t


def original(g, raw, data, y):
    if g == "weibo":
        f = raw / "weibo-masked.pt.zip"
        require(
            f.is_file() and sha(f) == RAW[g]["masked"]["sha256"],
            "Check the historical Weibo file",
        )
        masked = pyg_graph(f, g)
        require(
            np.array_equal(masked.x, data.x) and np.array_equal(masked.edge, data.edge),
            "Weibo releases differ beyond the labels",
        )
        y = masked.y.astype("i1")
    require(digest(y) == RAW[g]["original_y"], "Historical outcome mismatch on " + g)
    return y


class ArrayMember(ZipInfo):
    """Stored ZIP convention. Python 3.8 omits ZIP64 sentinels for small members."""

    def FileHeader(self, zip64=None):
        header = super().FileHeader(zip64)
        if zip64:
            # Both 64-bit lengths are present in the ZIP64 extra field.
            # Use the standard 32-bit placeholders also on older Python.
            return header[:18] + b"\xff" * 8 + header[26:]
        return header


def write_attributes(path, x, edges, compressed):
    """Preserve array order and container metadata used by digest-seeded schedules."""
    if not compressed:
        with path.open("xb") as f:
            np.savez(f, x=x, edge_index=edges)
        return
    with ZipFile(path, mode="x", compression=ZIP_DEFLATED, compresslevel=1) as z:
        for key, array in (("x", x), ("edge_index", edges)):
            entry = ArrayMember(key + ".npy")
            entry.create_system = 0
            entry.create_version = entry.extract_version = 45
            entry.compress_type = ZIP_DEFLATED
            entry._compresslevel = 1
            with z.open(entry, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, array, allow_pickle=False)


def convert(task):
    g, raw, root, history = task
    print("Preparing", g, flush=True)
    graph = load_graph(g, raw)
    rec = REF[g]
    x = graph.x.toarray() if issparse(graph.x) else graph.x
    x = np.asarray(x, dtype="<f4", order=RAW[g]["x_order"])
    edges = np.ascontiguousarray(graph.edge, dtype="<i8")
    check_inputs(x, edges)
    require(
        x.shape == (int(rec["nodes"]), int(rec["attr_dim"]))
        and edges.shape[1] == int(rec["edges"]),
        "Size mismatch for " + g,
    )
    for k, a in [("x", x), ("edge_index", edges)]:
        require(digest(a) == RAW[g][k], g + " logical digest differs for " + k)
    require(
        graph.y.shape == (len(x),) and np.isin(graph.y, [-1, 0, 1]).all(), "Unexpected outcomes"
    )
    data = Graph(x, edges, graph.y.astype("i1"), graph.support, graph.target)
    eligible, support, target = eligibility(g, data, raw, data.y)
    y = np.where(target, eligible, -1).astype("i1")
    pos = np.flatnonzero((eligible == 1) & support).astype("<i8")
    ids = sample(pos, 1000, 20261226)
    for k, a in [
        ("pairs", ids),
        ("eval", y),
        ("eligible", eligible),
        ("support", support),
        ("target", target),
    ]:
        require(digest(a) == rec[k + "_sha"], g + " pooled evaluation digest differs for " + k)
    bench = dict(y=y, pos=pos, ids=ids, support=support, target=target, eligible=eligible)
    if history and g not in LARGE:
        bench["raw"] = original(g, raw, data, data.y)
        ordered = np.flatnonzero(bench["raw"] == 1)
        bench["historical"] = np.stack(
            [
                np.random.default_rng([seed, STREAMS.index(g), i]).permutation(ordered)[:2]
                for seed, n in [(20261214, 200), (20261219, 1000)]
                for i in range(n)
            ]
        )
    src = root / "inputs" / (g + ".npz")
    write_attributes(src, x, edges, RAW[g]["compress"])
    with (root / "bench" / src.name).open("xb") as f:
        np.savez_compressed(f, **bench)
    exact = sha(src) == rec["input_sha256"]
    print(g, "all arrays and outcomes agree, exact input container", exact, flush=True)
    return dict(
        graph=g,
        input_arrays=2,
        evaluation_arrays=5,
        exact_npz=int(exact),
        historical=int("raw" in bench),
        pairs=len(ids),
    )


def main(args):
    names = list(dict.fromkeys(args.graphs))
    for sub in ("inputs", "bench"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
        for name in names:
            if (args.out / sub / (name + ".npz")).exists():
                raise FileExistsError("Use a new directory")
    schedule = [(g, args.raw, args.out, args.historical) for g in names]
    with Pool(args.jobs, maxtasksperchild=1) as p:
        report = p.map(convert, schedule, chunksize=1)
    table(args.out / "rebuilt.csv", report)
    print("Complete", len(report), "exact files", sum(r["exact_npz"] for r in report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graphs", choices=list(REF), nargs="+", default=list(BASE + EXTRA))
    p.add_argument(
        "--historical", action="store_true", help="Include the archived two voting streams"
    )
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=1)
    main(p.parse_args())
