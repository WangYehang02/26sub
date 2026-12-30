"""Build the additional and follow-up panels from official source files."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from evalcore import read, table, sha, sample
from flowselect import check_inputs

DOCS = ROOT / "tables"
SOURCE = json.loads((DOCS / "external/pinned.json").read_bytes())
LAYOUT = json.loads((DOCS / "external/arrays.json").read_bytes())
PANELS = {
    p: {r["graph"]: r for r in read(DOCS / p / "graphs.csv")} for p in ("external", "followup")
}
DIAM = {g.lower(): g for g in ("BitcoinM", "BitcoinL", "EthereumS", "EthereumP")}
TITLE = re.compile(
    r"\b(?:(?:retract|withdraw|withdrawn|errat|corrigend|correct|remov)\w*|(?:expression|notice)\s+of\s+concern)\b",
    re.I,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(a):
    """Hash the exact payload in its recorded layout."""
    return hashlib.sha256(a.ravel(order="K")).hexdigest()


def verify_array(g, name, a):
    item = LAYOUT[g]
    order = item[name + "_order"]
    require(a.dtype.str == item[name + "_dtype"], g + " dtype " + name)
    require(
        a.flags.c_contiguous if order == "C" else a.flags.f_contiguous, g + " order " + name
    )
    require(fingerprint(a) == item[name], g + " unexpected values in " + name)


def simple(u, v, n):
    """Binary symmetrization in canonical CSR order."""
    a = csr_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    a.setdiag(0)
    a.eliminate_zeros()
    b = a.maximum(a.T).tocsr()
    b.sort_indices()
    return np.stack(b.nonzero())


def network(ids, k=8):
    lat, lon = np.deg2rad(np.asarray(ids).T)
    v = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    tree = cKDTree(v)
    limit = tree.query(v, k=k + 1)[0][:, -1] + 1.0e-12
    near = tree.query_ball_point(v, r=limit)
    n = len(v)
    dest = np.empty((n, k), dtype=np.int64)
    for i, neighbors in enumerate(near):
        nodes = np.asarray(neighbors)
        nodes = nodes[nodes != i]
        distance = np.sum((v[nodes] - v[i]) ** 2, axis=1)
        dest[i] = nodes[np.lexsort((nodes, distance))[:k]]
    return simple(np.repeat(np.arange(n), k), dest.ravel(), n)


def stations(raw, graphs):
    loc = {}
    with raw("ghcn-aws-stations.txt").open(encoding="latin1") as f:
        for line in f:
            a, b = float(line[12:20]), float(line[21:30])
            if abs(a) <= 90 and abs(b) <= 180:
                loc[line[:11]] = (a, b)
    wanted = {int(g[4:]) for g in graphs}
    blocks = []
    names = ["station", "stamp", "field", "value", "flag"]
    for t in pd.read_csv(
        raw("ghcn-new-2023.csv.gz"),
        compression="gzip",
        header=None,
        usecols=[0, 1, 2, 3, 5],
        names=names,
        dtype=dict(station=str, stamp=np.int32, field=str, value=np.int32, flag=str),
        chunksize=10**6,
        keep_default_na=False,
    ):
        keep = (
            t.field.isin(["TMIN", "TMAX"])
            & (t.stamp % 100 <= 28)
            & (t.value != -9999)
            & (t.stamp // 100).isin(wanted)
        )
        blocks.append(t[keep].copy())
    t = pd.concat(blocks, ignore_index=True)
    del blocks
    for month, h in t.groupby(t.stamp // 100):
        require(
            not h.duplicated(["station", "field", "stamp"]).any(),
            "Repeated weather observations",
        )
        counts = h.groupby("station").size()
        keys = sorted(set(counts[counts == 56].index).intersection(loc))
        ordered = h[h.station.isin(keys)].sort_values(["station", "field", "stamp"])
        x = ordered.value.to_numpy(float).reshape(len(keys), 56) / 10
        e = network([loc[k] for k in keys])
        y = (ordered.flag.to_numpy().reshape(len(keys), 56) != "").any(axis=1)
        yield "temp" + str(month), x, e, y


def companies(raw, year):
    t = pd.read_csv(
        raw(f"fi-ListedCompanyFeatures772_{year}.csv"), dtype={"nodeID": str}, low_memory=False
    )
    keys = pd.Index(t.pop("nodeID"))
    require(
        keys.is_unique and (t.pop("Year").astype(int) == int(year)).all(),
        "Company keys or year",
    )
    y = t.pop("Label").to_numpy()
    group = pd.get_dummies(t.pop("IndustryCodeC").fillna("__missing__").astype(str)).to_numpy(
        float
    )
    v = t.apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
    x = np.column_stack((v.fillna(v.median()).fillna(0).to_numpy(float), group))
    t = pd.read_csv(raw(f"fi-edges{year}.csv"), header=None, dtype=str, keep_default_na=False)
    u, v = keys.get_indexer(t[0]), keys.get_indexer(t[1])
    keep = (u >= 0) & (v >= 0)
    return x, simple(u[keep], v[keep], len(y)), y


def air(raw):
    units = pd.read_csv(raw("wu-device_ground_truth.csv"), dtype={"device_ID": str}).set_index(
        "device_ID"
    )
    a = np.load(raw("wu-normalized_laplacian_144.npy"), allow_pickle=False)
    blocks = []
    for t in pd.read_csv(
        raw("wu-temporal_spatio_pm_2_5_144.gz"), compression="gzip", chunksize=72000
    ):
        t.index = pd.DatetimeIndex(t.pop("time"))
        blocks.append(t.resample("D").mean())
        if sum(map(len, blocks)) >= 120:
            break
    d = pd.concat(blocks).iloc[:120]
    require(
        d.index[-1] < pd.to_datetime(units.time).min(),
        "Sensor observations overlap target period",
    )
    x = d.T
    return (
        x.fillna(x.median()).to_numpy(float),
        simple(*np.nonzero(a), 144),
        units.loc[d.columns].bias.to_numpy(),
    )


def transactions(raw):
    df = pd.read_csv(raw("transx-tx.csv"), dtype=str, keep_default_na=False)
    target = df.pop("Is Laundering").astype(int).to_numpy()
    ix = pd.Index(sorted(set(df["From Account"]) | set(df["To Account"])))
    src, dst = ix.get_indexer(df["From Account"]), ix.get_indexer(df["To Account"])
    n = len(ix)
    levels = sorted(set(df["Payment Currency"]) | set(df["Receiving Currency"]))
    features = []
    for end, c, a in (
        (src, "Payment Currency", "Amount Paid"),
        (dst, "Receiving Currency", "Amount Received"),
    ):
        group = pd.Categorical(df[c], categories=levels).codes
        values = pd.to_numeric(df[a]).to_numpy(float)
        key = end * len(levels) + group
        for weight in [None, values]:
            m = np.bincount(key, weights=weight, minlength=n * len(levels)).reshape(n, -1)
            features.append(np.log1p(m))
    a = csr_matrix((np.ones(len(src), np.float32), (src, dst)), shape=(n, n))
    a = a.maximum(a.T)
    a.setdiag(0)
    a.eliminate_zeros()
    y = np.zeros(n, np.int8)
    y[src[target > 0]] = 1
    y[dst[target > 0]] = 1
    return np.column_stack(features), np.stack(a.nonzero()), y


def jodie(raw, g):
    path = raw("wikipedia.csv" if g.startswith("jwiki") else "mooc.csv")
    t = pd.read_csv(path, header=None, skiprows=1, dtype=float).to_numpy()
    keep = np.ones(len(t), bool)
    if g.endswith("_early"):
        keep = t[:, 2] < np.sort(t[:, 2])[int(0.7 * len(t))]
    a, i = np.unique(t[keep, 0].astype(int), return_inverse=True)
    b, j = np.unique(t[keep, 1].astype(int), return_inverse=True)
    e = np.stack([i, j + len(a)])
    n = len(a) + len(b)
    m = csr_matrix(
        (np.ones(e.size), (e.ravel(), np.tile(np.arange(len(i)), 2))), shape=(n, len(i))
    )
    x = (m @ t[keep, 4:]) / np.asarray(m.sum(axis=1))
    y = np.full(n, -1, np.int8)
    y[: len(a)] = np.isin(a, t[t[:, 3] == 1, 0])
    if g.endswith("_early"):
        y[np.flatnonzero(np.isin(a, t[keep & (t[:, 3] == 1), 0]))] = -1
    return x, e, y


def twitch(raw):
    with ZipFile(raw("twitch_gamers.zip")) as z:
        f = pd.read_csv(z.open("large_twitch_features.csv")).sort_values("numeric_id")
        edge = pd.read_csv(z.open("large_twitch_edges.csv")).to_numpy(np.int64).T
    require(np.array_equal(f.numeric_id, np.arange(len(f))), "Twitch ordering")
    x = pd.get_dummies(
        f[["views", "mature", "affiliate", "language"]], columns=["language"], dtype=float
    )
    return x.to_numpy(), edge, f.dead_account.to_numpy()


def citation(raw):
    from sklearn.feature_extraction.text import HashingVectorizer

    def items(kind):
        with gzip.open(raw("ci_" + kind + ".jsonl.gz"), "rt", encoding="utf8") as h:
            for line in h:
                yield json.loads(line)

    papers = list(items("papers"))
    keys = {r["paper_id"]: i for i, r in enumerate(papers)}
    e = np.array(
        [(keys[r["citing_id"]], keys[r["cited_id"]]) for r in items("cites")], dtype=np.int64
    ).T
    titles = [TITLE.sub(" ", (r["title"] or "").casefold()) for r in papers]
    x = HashingVectorizer(
        n_features=512, alternate_sign=False, norm="l2", lowercase=False
    ).transform(titles)
    y = [r["openalex_is_retracted"] for r in papers]
    return x.astype(np.float32).toarray(), e, y


def fdcomp(raw):
    import dgl

    with tempfile.TemporaryDirectory() as d, ZipFile(raw("feast-FDCompCN.zip")) as z:
        src = Path(d) / "comp.dgl"
        src.write_bytes(z.read("comp.dgl"))
        (g,), _ = dgl.load_graphs(str(src))
    return (
        g.ndata["feature"].numpy(),
        np.stack([v.numpy() for v in g.edges(etype="homo")]),
        g.ndata["label"].numpy(),
    )


def cresci(raw):
    import torch

    def tensor(name):
        return torch.load(raw(name + ".pt"), map_location="cpu", weights_only=True).numpy()

    x = np.column_stack(
        [tensor(s + "_tensor") for s in ("num_properties", "cat_properties", "des", "tweets")]
    )
    return x, tensor("edge_index"), tensor("label")


def sonar(raw):
    # Numeric records in this exact ZIP release. Reading these contiguous arrays
    # avoids deserializing PyG objects. Digests pin the file and the three arrays.
    key = "SONAR_small_anomalies/"
    with ZipFile(raw("SONAR_small_anomalies.pt")) as z:
        require(z.read(key + "byteorder") == b"little", "Unexpected byte order")

        def record(j, dtype, shape):
            return np.frombuffer(z.read(key + "data/" + str(j)), dtype=dtype).reshape(shape)

        return (
            record(6, "<f4", (36860, 16)),
            record(0, "<i8", (2, 49865)),
            record(7, "<f4", (36860,)),
        )


def graphland(raw, g):
    import yaml
    from sklearn.preprocessing import OneHotEncoder

    with ZipFile(raw(g + ".zip")) as z:
        desc = yaml.safe_load(z.read(g + "/info.yaml"))
        df = pd.read_csv(z.open(g + "/features.csv"), index_col=0)
        require(np.array_equal(df.index, np.arange(len(df))), "Feature index")
        cats = desc["categorical_features_names"]
        frac = desc["fraction_features_names"]
        cols = [c for c in desc["numerical_features_names"] if c not in frac] + frac
        require(
            set(df.columns) == set(cats + cols) and desc["target_name"] not in df.columns,
            "Feature partition",
        )
        x = df[cols].to_numpy(dtype=np.float32, copy=True)
        for v in x.T:
            bad = np.isnan(v)
            if bad.any():
                v[bad] = np.median(v[~bad]) if not bad.all() else 0.0
        if cats:
            hot = OneHotEncoder(drop="if_binary", sparse_output=False, dtype=np.float32)
            x = np.column_stack([x, hot.fit_transform(df[cats])])
        del df
        edge = pd.read_csv(z.open(g + "/edgelist.csv"), usecols=["source", "target"])
        e = edge[["source", "target"]].values.T
        labels = pd.read_csv(z.open(g + "/targets.csv"), index_col=0)
        require(
            np.array_equal(labels.index, np.arange(len(x)))
            and list(labels.columns) == [desc["target_name"]],
            "Target alignment",
        )
        y = labels.iloc[:, 0].fillna(-1).to_numpy()
    return x, e, y


def diam(raw, g):
    stem = DIAM[g.split("_")[0]]
    with np.load(raw(stem + "_graph_dict.npz"), allow_pickle=False) as z:
        y = z["y"]
        e = np.ascontiguousarray(z["edge_index"], dtype=np.int64)
        if g.endswith("_x"):
            return z["X"], e, y
        values = z["edge_attr"]
    x = np.empty((len(y), 4), np.float32)
    for j, k in enumerate({2: (0, 0), 5: (2, 3), 8: (0, 1)}[values.shape[1]]):
        col = values[:, k]
        floor = col.min()
        if floor != 0:
            col = col - floor
        totals = np.bincount(e[j], weights=col, minlength=len(y))
        mu = totals.mean()
        x[:, j] = np.log1p(np.bincount(e[j], minlength=len(y)))
        x[:, j + 2] = np.log1p(totals / (mu if mu > 0 else 1.0))
    return x, e, y


def conversion(raw, g):
    if g in ("tolokers-2", "city-reviews", "web-fraud"):
        return graphland(raw, g)
    if g.startswith("annual"):
        return companies(raw, g[6:])
    if g.startswith(("jmooc", "jwiki")):
        return jodie(raw, g)
    if g.split("_")[0] in DIAM:
        return diam(raw, g)
    return dict(
        inspect=air,
        sonar=sonar,
        cresci=cresci,
        citation=citation,
        twitch=twitch,
        fdcomp=fdcomp,
        tx=transactions,
    )[g](raw)


class ExtendedMember(ZipInfo):
    """Keep the ZIP64 placeholders from the conversion host on Python 3.8."""

    def FileHeader(self, zip64=None):
        header = super().FileHeader(zip64)
        if zip64:
            return header[:18] + b"\xff" * 8 + header[26:]
        return header


def save(out, panel, g, x, e, y, strict):
    ref = PANELS[panel][g]
    item = LAYOUT[g]
    x = np.asarray(x, dtype=np.float32, order=item["x_order"])
    e = np.asarray(e, dtype=np.int64, order=item["edge_index_order"])
    check_inputs(x, e)
    verify_array(g, "x", x)
    verify_array(g, "edge_index", e)
    require(np.isin(y, [-1, 0, 1]).all(), g + " labels")
    y = np.asarray(y, dtype=np.int8)
    require(
        y.shape == (len(x),)
        and len(y) == int(ref["nodes"])
        and fingerprint(y) == item["eval_sha"],
        g + " outcome array",
    )
    require(
        (y == 1).sum() == int(ref["test_pos"]) + 2 and (y == 0).sum() == int(ref["test_neg"]),
        g + " eligibility",
    )
    key = out / "inputs" / (g + ".npz")
    label = out / "labels" / (g + ".npy")
    if g in ("cresci", "sonar"):
        with ZipFile(key, "w") as z:
            for name, a in (("x", x), ("edge_index", e)):
                member = ExtendedMember(name + ".npy")
                member.compress_type = ZIP_DEFLATED
                member.create_version = member.extract_version = 45
                with z.open(member, "w", force_zip64=True) as h:
                    np.lib.format.write_array(h, a, allow_pickle=False)
    else:
        pack = {ZIP_DEFLATED: np.savez_compressed, ZIP_STORED: np.savez}[item["compression"]]
        pack(key, x=x, edge_index=e)
    np.save(label, y, allow_pickle=False)
    same = int(sha(key) == ref["input_sha256"])
    require(sha(label) == ref["label_sha256"], g + " serialized labels")
    require(not strict or same, g + " NPZ byte stream differs with identical numeric payloads")
    pool = np.flatnonzero(y == 1)
    pairs = sample(pool, 1000, 20261228) if panel == "external" else sample(pool, 200, 20261229)
    require(
        len(pairs) == int(ref["pairs"]) and fingerprint(pairs) == ref["pairs_sha"],
        g + " case schedule",
    )
    np.savez_compressed(out / "bench" / (g + ".npz"), y=y, ids=pairs, pos=pool)
    print(g, len(x), "nodes", len(pairs), "queries", "identical NPZ", same, flush=True)
    return dict(
        graph=g,
        panel=panel,
        input_arrays=2,
        evaluation_arrays=2,
        exact_npz=same,
        exact_npy=1,
        pairs=len(pairs),
    )


def main(a):
    require(__debug__, "Keep Python checks enabled")
    names = list(dict.fromkeys(a.graphs or PANELS[a.panel]))
    require(names and set(names) <= set(PANELS[a.panel]), "Unknown input in panel")
    a.out.mkdir(parents=True, exist_ok=False)
    for h in ["inputs", "labels", "bench"]:
        (a.out / h).mkdir()
    checked = set()

    def raw(k):
        path = a.raw / k
        if k not in checked:
            require(sha(path) == SOURCE[k], "Unexpected source file " + k)
            checked.add(k)
        return path

    records = []
    weather = [g for g in names if g.startswith("temp")]
    for g in names:
        if g not in weather:
            records.append(save(a.out, a.panel, g, *conversion(raw, g), a.strict))
    if weather:
        for key, x, e, y in stations(raw, weather):
            records.append(save(a.out, a.panel, key, x, e, y, a.strict))
    require(set(r["graph"] for r in records) == set(names), "Coverage")
    table(a.out / "rebuilt.csv", records)
    print("Verified", len(records), "graphs from", len(checked), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=tuple(PANELS))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--graphs", nargs="+")
    parser.add_argument(
        "--strict", action="store_true", help="also require the original compressed NPZ bytes"
    )
    main(parser.parse_args())
