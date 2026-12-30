"""Score sealed inputs from the separate validation release and publish only aggregates."""

import argparse
from collections import defaultdict
import json
from multiprocessing import Pool
from pathlib import Path
import zipfile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from assignment_inputs import CONDITIONS, RULES, MAIN_SHA, OUTCOME_SHA, membership, stamp
from evalcore import read, sha, table, packet, sample, Metric
from episodes import nested, paired, reference, average
from policies import Readout

METHODS = RULES + ("Degree", "Centroid", "BestView")
METRICS = ("AP", "AUROC")


def require_fit(root):
    """Verify all expected graph and fit hashes before touching the outcomes."""
    rec = json.loads((root / "fitted.json").read_bytes())
    if (
        rec["labels_read"] is not False
        or rec["source"] != MAIN_SHA
        or rec["sealed"] != sha(root / "sealed.csv")
        or rec["inputs"] != sha(root / "index.csv")
    ):
        raise ValueError("Invalid fit certificate")
    src = root / "raw" / "IND-WhoIsWho.zip"
    if sha(src) != MAIN_SHA:
        raise ValueError("Check unlabeled data release")
    with zipfile.ZipFile(src) as z:
        members = membership(z)
    index = defaultdict(dict)
    for row in read(root / "sealed.csv"):
        g = row["graph"]
        if sha(root / "inputs" / (g + ".npz")) != row["input_sha256"]:
            raise ValueError("Input changed")
        for v in ("A", "M"):
            if sha(root / "pairs" / g / v / "packet.npz") != row[v + "_sha"]:
                raise ValueError("Fitted packet changed")
        j, c = int(row["profile"]), row["condition"]
        if c in index[j]:
            raise ValueError("Duplicate profile-condition pair")
        index[j][c] = row
    expected = {i for i, k in enumerate(sorted(members)) if len(members[k]["papers"]) >= 4}
    if (
        rec["rows"] != len(expected) * len(CONDITIONS)
        or set(index) != expected
        or any(set(ix) != set(CONDITIONS) for ix in index.values())
    ):
        raise ValueError("Incomplete panel")
    print("Verified all selected and forced inputs", stamp(), flush=True)
    return members, index


def outcomes(root, members, index):
    path = root / "raw" / "IND-WhoIsWho-valid.zip"
    if sha(path) != OUTCOME_SHA:
        raise ValueError("Incorrect validation answers")
    with zipfile.ZipFile(path) as z:
        truth = json.loads(z.read("IND-WhoIsWho-valid/ind_valid_author_ground_truth.json"))
    if set(truth) != set(members):
        raise ValueError("Profile sets differ")
    profiles, ids = {}, {}
    invalid = 0
    for j, key in enumerate(sorted(members)):
        p = sorted(members[key]["papers"])
        t = truth[key]
        if sorted(t["normal_data"] + t["outliers"]) != p:
            raise ValueError("Expected a disjoint partition of every profile")
        if j not in index:
            continue
        wrong = set(t["outliers"])
        y = np.array([int(k in wrong) for k in p], np.int8)
        if len(wrong) >= 3 and np.any(y == 0):
            profiles[j] = y
            ids[j] = p
        else:
            invalid += 1
    if not profiles:
        raise ValueError("No evaluable profiles")
    print(
        "Eligible",
        len(profiles),
        "too small",
        len(members) - len(index),
        "without two cases and both target classes",
        invalid,
        flush=True,
    )
    return profiles, ids


def clusters(keys, papers):
    order = {}
    a, b = [], []
    for i, j in enumerate(keys):
        for p in papers[j]:
            a.append(i)
            b.append(order.setdefault(p, len(order)))
    mask = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(keys), len(order)))
    return connected_components(mask @ mask.T, directed=False)[1]


def score_profile(task):
    root, j, rows, y, engine = task
    pos = np.flatnonzero(y)
    ids = sample(pos, 200, 20270110)
    unit = rows["unit"]
    with np.load(root / "inputs" / (unit["graph"] + ".npz"), allow_pickle=False) as z:
        x = z["x"].astype(float)
        deg = np.bincount(z["edge_index"][1], minlength=len(y))
    controls = {}
    metric = Metric(y, engine)
    try:
        for k, s in [("Degree", -deg), ("Centroid", -(x @ x.mean(0)))]:
            controls[k] = average([metric(s, ab)[5] for ab in ids])
    finally:
        metric.close()
    result = dict(
        index=j,
        n=len(y),
        pairs=len(ids),
        positives=len(pos),
        prevalence=100 * (len(pos) - 2) / (len(y) - 2),
        scores={},
        views={},
    )
    for c in CONDITIONS:
        r = rows[c]
        values = {}
        for v in ("A", "M"):
            f = packet(root / "pairs" / r["graph"] / v)
            rd = Readout(f, ids)
            active = c == "unit" and r["Shared"] == v
            q = paired(f, rd, y, ids, engine, active)
            values[v] = q["Shared"]
            if active:
                result["readouts"] = q
                result["nested"] = nested(f, rd, y, pos, ids, r["input_sha256"], False, engine)
                result["votes"] = reference(f, y, ids)[-1]
                result["energy_fraction"] = float(rd.radial.mean())
        v = {rule: r[rule] for rule in RULES}
        s = {rule: values[choice] for rule, choice in v.items()}
        s.update(controls)
        s["BestView"] = {k: max(values["A"][k], values["M"][k]) for k in METRICS}
        result["scores"][c] = s
        result["views"][c] = v
    return result


def contrast(d, groups):
    """Profile mean. Draw entire connected components with replacement."""
    d = np.asarray(d, float)
    _, grp = np.unique(groups, return_inverse=True)
    total = np.bincount(grp, weights=d)
    size = np.bincount(grp)
    n = len(size)
    rng = np.random.default_rng(20270111)
    runs = []
    for _ in range(40):
        idx = rng.integers(n, size=(500, n))
        runs.extend(total[idx].sum(axis=1) / size[idx].sum(axis=1))
    lo, hi = np.quantile(runs, [0.025, 0.975])
    return dict(
        delta=float(d.mean()),
        low=float(lo),
        high=float(hi),
        wins=int((d > 1e-8).sum()),
        losses=int((d < -1e-8).sum()),
        ties=int((abs(d) <= 1e-8).sum()),
        profiles=len(d),
        components=n,
        max_component=int(size.max()),
    )


def summarize(data, papers, sizes, dest):
    data = sorted(data, key=lambda q: q["index"])
    n = len(data)
    keys = [r["index"] for r in data]
    grp = clusters(keys, papers)
    unit = {method: np.array([r["views"]["unit"][method] for r in data]) for method in RULES}
    stats = dict(
        **sizes,
        eligible=n,
        components=len(set(grp)),
        largest=int(np.bincount(grp).max()),
        papers=sum(r["n"] for r in data),
        unique=len(set(x for v in papers.values() for x in v)),
        positives=sum(r["positives"] for r in data),
        pairs=sum(r["pairs"] for r in data),
        mean_prevalence=np.mean([r["prevalence"] for r in data]),
        median_prevalence=np.median([r["prevalence"] for r in data]),
        avg_energy_fraction=np.mean([r["energy_fraction"] for r in data]),
    )
    stats.update({k: sum(r["votes"][k] for r in data) for k in data[0]["votes"]})
    table(dest / "overview.csv", [stats])
    summary, effects, changes = [], [], []
    for label, conds in (
        ("unit", ["unit"]),
        ("count", ["count"]),
        ("amplified", CONDITIONS[2:]),
    ):
        scores = {
            name: np.array(
                [[[r["scores"][c][name][k] for k in METRICS] for c in conds] for r in data]
            )
            for name in METHODS
        }
        averages = {k: v.mean(axis=1) for k, v in scores.items()}
        choices = {
            k: np.array([[r["views"][c][k] for c in conds] for r in data]) for k in RULES
        }
        for name, x in averages.items():
            entry = dict(
                condition=label,
                method=name,
                AP=x[:, 0].mean(),
                AUROC=x[:, 1].mean(),
                profiles=n,
                decisions=n * len(conds),
            )
            if name in choices:
                v = choices[name]
                entry.update(
                    angular=int((v == "A").sum()),
                    flips=int((v != unit[name][:, None]).sum()),
                    vs_old=int((v != choices["H0"]).sum()),
                    vs_selected=int((v != choices["Shared"]).sum()),
                )
            summary.append(entry)
            if name == "Shared":
                continue
            for i, k in enumerate(METRICS):
                effects.append(
                    dict(
                        condition=label,
                        contrast="Shared-" + name,
                        metric=k,
                        **contrast(averages["Shared"][:, i] - x[:, i], grp),
                    )
                )
        for old, new in (("M", "A"), ("A", "M"), ("A", "A"), ("M", "M")):
            mask = (choices["H0"] == old) & (choices["Shared"] == new)
            delta = (scores["Shared"] - scores["H0"])[mask]
            changes.append(
                dict(
                    condition=label,
                    H0=old,
                    Shared=new,
                    count=len(delta),
                    wins=int((delta[:, 0] > 1e-8).sum()),
                    losses=int((delta[:, 0] < -1e-8).sum()),
                    avg_AP_change=delta[:, 0].mean() if len(delta) else "",
                    avg_AUROC_change=delta[:, 1].mean() if len(delta) else "",
                )
            )
    table(dest / "assignments.csv", summary)
    table(dest / "changes.csv", changes)
    readouts = []
    for key in data[0]["readouts"]:
        scores = np.array([[r["readouts"][key][k] for k in METRICS] for r in data])
        readouts.append(dict(method=key, AP=scores[:, 0].mean(), AUROC=scores[:, 1].mean()))
        if key != "Shared":
            for i, k in enumerate(METRICS):
                reference_scores = np.array([r["readouts"]["Shared"][k] for r in data])
                effects.append(
                    dict(
                        condition="readout",
                        contrast="Shared-" + key,
                        metric=k,
                        **contrast(reference_scores - scores[:, i], grp),
                    )
                )
    table(dest / "readouts.csv", readouts)
    risk = [r for r in data if "budgets" in r["nested"]]
    nested_out = []
    if risk:
        cluster = clusters([r["index"] for r in risk], papers)
        for idx in range(5):
            scores = [r["nested"]["budgets"][idx] for r in risk]
            item = dict(
                k=idx + 1, profiles=len(risk), pairs=sum(r["nested"]["episodes"] for r in risk)
            )
            for k in METRICS:
                a = np.array([s[k] for s in scores])
                item[k] = a.mean()
                if idx:
                    d = a - np.array([r["nested"]["budgets"][idx - 1][k] for r in risk])
                    effects.append(
                        dict(
                            condition="nested",
                            contrast="k%d-k%d" % (idx + 1, idx),
                            metric=k,
                            **contrast(d, cluster),
                        )
                    )
            for k in ("FN", "FP", "TN", "TP", "tie_pos", "tie_neg", "unavailable"):
                item[k] = sum(s[k] for s in scores)
            nested_out.append(item)
        table(dest / "budgets.csv", nested_out)
    table(dest / "contrasts.csv", effects)
    print(
        "Unit comparison",
        next(
            r
            for r in effects
            if r["condition"] == "unit" and r["metric"] == "AP" and r["contrast"] == "Shared-H0"
        ),
        flush=True,
    )


def main(a):
    members, index = require_fit(a.root)
    audit = dict(checked=stamp(), fit_receipt=sha(a.root / "fitted.json"), answers=OUTCOME_SHA)
    profiles, papers = outcomes(a.root, members, index)
    tasks = [(a.root, j, index[j], y, a.engine) for j, y in profiles.items()]
    tasks.sort(key=lambda t: -len(t[3]))
    sizes = dict(
        profiles=len(members),
        constructed=len(index),
        variants=len(CONDITIONS),
        fits=len(index) * len(CONDITIONS) * 2 * 5,
    )
    data = []
    if a.jobs < 1:
        raise ValueError("Use a positive number of workers")
    with Pool(a.jobs, maxtasksperchild=50) as w:
        for row in w.imap_unordered(score_profile, tasks, chunksize=1):
            data.append(row)
            if len(data) % 25 == 0:
                print("Scored", len(data), flush=True)
    if len(data) != len(tasks):
        raise ValueError("Incomplete analysis")
    dest = a.root / "aggregate"
    summarize(data, papers, sizes, dest)
    audit.update(complete=stamp(), digests={p.name: sha(p) for p in sorted(dest.glob("*.csv"))})
    (dest / "manifest.json").write_text(json.dumps(audit, sort_keys=True, indent=2) + "\n")
    print("Complete", len(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("assignment"))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--engine", choices=["numpy", "cpu"], default="numpy")
    main(p.parse_args())
