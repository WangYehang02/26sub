"""Build and seal the paper assignment graphs. Never opens the answer archive."""

import argparse
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
from evalcore import read, sha, table, packet
from flowselect import select, SEEDS
from neighborhood import _radius
from weighted_control import diagnose
from views import train_one

ORIGIN = (
    "https://open-data-set.oss-cn-beijing.aliyuncs.com/oag-benchmark/kddcup-2024/IND-WhoIsWho/"
)
MAIN_SHA = "bef5579d5aa1cdb8545d239aedeaca0388ad71ac89b0b4ccc5f4ac8a6f1cdb9a"
OUTCOME_SHA = "41554524c08af6491707533f3334c63d4fe352fe8bc7f168e0360f2330513acf"
CONDITIONS = ("unit", "count", "amp0", "amp1", "amp2", "amp3", "amp4")
RULES = ("H0", "Shared", "Marginal", "LogBudget", "logH", "clip99", "RawNode", "A", "M")


def membership(archive):
    profiles = json.loads(archive.read("IND-WhoIsWho/ind_valid_author.json"))
    if (
        len(profiles) != 370
        or sum(len(v["papers"]) for v in profiles.values()) != 62229
        or len(set(p for v in profiles.values() for p in v["papers"])) != 62049
    ):
        raise ValueError("Different profile membership")
    return profiles


def canonical(text, sort):
    words = re.findall(r"[^\W_]+", (text or "").casefold())
    return " ".join(sorted(words) if sort else words)


def make_profile(profile, papers):
    ids = sorted(profile["papers"])
    if len(ids) != len(set(ids)) or len(ids) < 4:
        raise ValueError("Invalid profile size or repeated paper")
    texts = []
    rows, cols = [], []
    keys = {}
    owner = canonical(profile["name"], True)
    for i, pid in enumerate(ids):
        q = papers[pid]
        texts.append((q.get("title") or "") + " " + (q.get("abstract") or ""))
        tags = {("author", canonical(a.get("name"), True)) for a in (q.get("authors") or [])}
        tags.discard(("author", owner))
        tags.add(("venue", canonical(q.get("venue"), False)))
        for key in sorted(tags):
            if key[1]:
                rows.append(i)
                cols.append(keys.setdefault(key, len(keys)))
    a = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ids), len(keys)))
    s, t = (a @ a.T).nonzero()
    e = np.ascontiguousarray(np.vstack([s[s != t], t[s != t]]), dtype=np.int64)
    e = np.ascontiguousarray(e[:, np.lexsort((e[1], e[0]))])
    try:
        x = (
            TfidfVectorizer(norm=None, max_features=2048, dtype=np.float64)
            .fit_transform(texts)
            .toarray()
        )
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        x = np.zeros((len(ids), 2))
    if x.shape[1] < 2:
        x = np.pad(x, ((0, 0), (0, 2 - x.shape[1])))
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return (
        np.ascontiguousarray(x / np.where(norm > 0, norm, 1), np.float32),
        np.ascontiguousarray(x, np.float32),
        e,
    )


def alteration(x, index, rep):
    y = x.copy()
    z = np.random.default_rng([20270109, index, rep]).standard_normal(len(x))
    size = int(np.ceil(0.02 * len(x)))
    chosen = np.argpartition(z, -size)[-size:]
    y[chosen] *= 10
    return y


def stamp():
    return datetime.now(timezone.utc).isoformat()


def prepare(root):
    src = root / "raw" / "IND-WhoIsWho.zip"
    if sha(src) != MAIN_SHA:
        raise ValueError("Check original unlabeled release")
    with zipfile.ZipFile(src) as z:
        profiles = membership(z)
        meta = json.loads(z.read("IND-WhoIsWho/pid_to_info_all.json"))
    index = []
    (root / "inputs").mkdir(exist_ok=True, parents=True)
    for j, key in enumerate(sorted(profiles)):
        v = profiles[key]
        if len(v["papers"]) < 4:
            continue
        unit, count, e = make_profile(v, meta)
        if not (np.isfinite(unit).all() and np.isfinite(count).all()):
            raise ValueError("Unsupported text matrix")
        for c in CONDITIONS:
            x = (
                unit
                if c == "unit"
                else count if c == "count" else alteration(unit, j, int(c[-1]))
            )
            name = "p%04d_%s" % (j, c)
            target = root / "inputs" / (name + ".npz")
            if target.exists():
                with np.load(target, allow_pickle=False) as z:
                    if (
                        set(z.files) != {"x", "edge_index"}
                        or not np.array_equal(z["x"], x)
                        or not np.array_equal(z["edge_index"], e)
                    ):
                        raise ValueError("Existing input mismatch")
            else:
                with target.open("xb") as file:
                    np.savez_compressed(file, x=x, edge_index=e)
            index.append(
                dict(
                    graph=name,
                    profile=j,
                    condition=c,
                    n=len(x),
                    d=x.shape[1],
                    arcs=e.shape[1],
                    input_sha256=sha(target),
                )
            )
    table(root / "index.csv", index)
    print(
        "Prepared",
        len(index) // len(CONDITIONS),
        "profiles,",
        len(index),
        "matrices",
        flush=True,
    )


def radial(x, r, active, values):
    u = np.divide(values, r, out=np.zeros_like(r), where=r > 0)
    y = x[:, active].astype(float) * u[:, None]
    total = (values**2).mean() - np.sum(y.mean(axis=0) ** 2)
    return float(values.var() / total) if total > 1e-14 * np.mean(values**2) else 1.0


def diagnostics(x, e):
    a = select(x, e)
    b = select(x, e, "legacy")
    before = select(x, e, "balanced")
    h_ok = b["graph_predictability"] > 2 / np.sqrt(max(b["n_comparable"], 1))
    r, active, _ = _radius(x, 64)
    gamma_log = gamma_cap = 1.0
    if np.any(r):
        gamma_log = radial(x, r, active, np.log1p(r / np.median(r[r > 0])))
        gamma_cap = radial(x, r, active, np.minimum(r, np.quantile(r[r > 0], 0.99)))
    w, logw = list(diagnose(x, e))
    return dict(
        H0=b["view"],
        Shared=a["view"],
        Marginal=w["view"],
        LogBudget=logw["view"],
        logH="A" if h_ok and gamma_log < 0.5 else "M",
        clip99="A" if h_ok and gamma_cap < 0.5 else "M",
        RawNode=before["view"],
        A="A",
        M="M",
        gamma=b["radial_share"],
        h=b["graph_predictability"],
        score=a["score"],
        angular=a["angular_gain"],
        radial=a["radial_gain"],
        weighted=w["score"],
    )


def fit_both(task):
    root, row = task
    g = row["graph"]
    inp = root / "inputs" / (g + ".npz")
    if sha(inp) != row["input_sha256"]:
        raise ValueError("Input digest mismatch")
    with np.load(inp, allow_pickle=False) as z:
        if set(z.files) != {"x", "edge_index"} or len(z.files) != 2:
            raise ValueError("Graph input may not include labels")
        diag = diagnostics(z["x"], z["edge_index"])
    checks = {}
    for v in ("A", "M"):
        dest = root / "pairs" / g / v
        if not (dest / "meta.json").exists():
            train_one((inp, root / "pairs", v, SEEDS))
        rec = json.loads((dest / "meta.json").read_bytes())
        f = packet(dest)
        if (
            rec["input_sha256"] != row["input_sha256"]
            or rec["labels_read"] is not False
            or rec["view"] != v
            or tuple(f["seeds"]) != SEEDS
            or len(f["r"]) != int(row["n"])
        ):
            raise ValueError("Unverified fit")
        checks[v + "_sha"] = rec["packet_sha256"]
    return dict(**row, **diag, **checks)


def fit_all(root, jobs):
    rows = read(root / "index.csv")
    if len(rows) != len({r["graph"] for r in rows}) or len(rows) % len(CONDITIONS):
        raise ValueError("Invalid schedule")
    tasks = sorted([(root, r) for r in rows], key=lambda t: -int(t[1]["n"]) * int(t[1]["d"]))
    start = monotonic()
    output = []
    # No torch state or graph arrays cross task boundaries. Every fit resets the RNG.
    with Pool(jobs, maxtasksperchild=80) as pool:
        for result in pool.imap_unordered(fit_both, tasks, chunksize=1):
            output.append(result)
            if len(output) % 25 == 0:
                print(
                    "Progress",
                    len(output),
                    len(tasks),
                    round(monotonic() - start, 1),
                    flush=True,
                )
    table(root / "sealed.csv", sorted(output, key=lambda r: r["graph"]))
    log = dict(
        created=stamp(),
        inputs=sha(root / "index.csv"),
        sealed=sha(root / "sealed.csv"),
        source=MAIN_SHA,
        rows=len(output),
        models=len(output) * 2 * len(SEEDS),
        labels_read=False,
    )
    with (root / "fitted.json").open("x", encoding="utf8") as f:
        json.dump(log, f, sort_keys=True, indent=2)
    print("Completed", log, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit", "all"))
    p.add_argument("--root", type=Path, default=Path("assignment"))
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    if a.jobs <= 0 or (a.root / "fitted.json").exists():
        raise ValueError("Use positive CPU count and an unsealed folder")
    if a.stage in ("prepare", "all"):
        prepare(a.root)
    if a.stage in ("fit", "all"):
        fit_all(a.root, a.jobs)
