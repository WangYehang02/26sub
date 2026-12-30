"""Evaluate a sealed fit on matched episodes. The fit command never takes this file."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from flowselect import load_selected
from evalcore import Metric, sample, score
from policies import Readout

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
from budget import extended, draw_five
from directions import confusion, prefs


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def checked_ids(a, n, shape):
    a = np.asarray(a)
    if (
        a.dtype.kind not in "iu"
        or a.shape != shape
        or not a.size
        or a.min() < 0
        or a.max() >= n
    ):
        raise ValueError("Invalid node IDs, shape or range")
    return a.astype(np.int64, copy=False)


def targets(path, n, count=1000, seed=20261226, stored=False):
    """One eligible pool, or a completely disjoint positive support pool."""
    if count < 1 or seed < 0:
        raise ValueError("Require count >= 1 and seed >= 0")
    pos = saved = None
    data = np.load(path, allow_pickle=False)
    if isinstance(data, np.ndarray):
        y = data
    else:
        with data as z:
            if z.files.count("y") != 1 or len(z.files) != len(set(z.files)):
                raise ValueError("Need one y array and distinct field names")
            y = z["y"]
            pos = z["pos"] if "pos" in z.files else None
            saved = z["ids"] if stored and "ids" in z.files else None
    if y.shape != (n,) or y.dtype.kind not in "biuf" or not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("Require one label per row drawn from -1, 0 and 1")
    y = y.astype(np.int8)
    positive = np.flatnonzero(y == 1)
    if pos is None:
        pos = positive
    pos = checked_ids(pos, n, (pos.size,))
    if len(pos) < 2 or (np.diff(pos) <= 0).any():
        raise ValueError("Need at least two sorted, distinct positive supports")
    split = (y[pos] == -1).all()
    if not split and not np.array_equal(pos, positive):
        raise ValueError("Support must be all positives or entirely outside the test pool")
    available = len(positive) - (0 if split else 2)
    if available <= 0 or not (y == 0).any():
        raise ValueError("No positives or negatives left after removing both supports")
    if stored:
        if saved is None:
            raise ValueError("Missing stored pair schedule")
        ids = checked_ids(saved, n, (saved.size // 2, 2))
        if (
            not np.isin(ids, pos).all()
            or (ids[:, 0] >= ids[:, 1]).any()
            or len(np.unique(ids, axis=0)) != len(ids)
        ):
            raise ValueError("Need unique, ordered pairs of known positives")
        ids = ids[:count]
    else:
        ids = sample(pos, count, seed)
    return y, pos, ids, bool(split)


def average(values):
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
        raise ValueError("Invalid metric sequence")
    mean = array.mean(0)
    return dict(AP=float(mean[0]), AUROC=float(mean[1]))


def reference(f, y, cases):
    # Compute every direction reference only from remaining eligible outcomes.
    r = f["r"]
    winning = np.where(y == 1, prefs(r, y), 0)
    truth = np.sign(winning.sum() - winning[cases].sum(1))
    pred = np.sign((r[cases] - (len(r) - 1)).cumsum(1))
    return [confusion(column, truth) for column in pred.T]


def paired(f, rd, y, ids, engine, controls):
    """Group exact ties after full-graph rank sums. Check the public scorer."""
    evaluator = Metric(y, engine)
    results = {"Shared": []}
    if controls:
        results.update(
            {
                key: []
                for key in (
                    "Prior",
                    "Energy",
                    "Match",
                    "Base",
                    "OrientedEnergy",
                    "k1",
                    "k1_no_alignment",
                )
            }
        )
    try:
        for i, ab in enumerate(ids):

            def assess(v):
                return evaluator(v, ab)[5]

            values = rd.original(i)
            if i in (0, len(ids) - 1):
                original = score(f, ab[None, :])[0][0]
                np.testing.assert_allclose(
                    np.broadcast_to(values, original.shape), original, atol=1e-12, rtol=0
                )
                np.testing.assert_allclose(
                    assess(values), evaluator(original, ab, check=True)[5], atol=1e-9, rtol=0
                )
            results["Shared"].append(assess(values))
            if controls:
                results["Energy"].append(assess(rd.er))
                results["Prior"].append(assess((2 * rd.base(1, False) + rd.E) / 3))
                results["Base"].append(assess(rd.static(i)))
                results["Match"].append(assess(rd.align(i)))
                results["OrientedEnergy"].append(assess(rd.energy(i)))
                for weight, name in [(1, "k1"), (0, "k1_no_alignment")]:
                    one = [assess(extended(rd, [c], weight)[1]()) for c in ab]
                    results[name].append(np.mean(one, axis=0))
    finally:
        evaluator.close()
    if controls:
        for name, key in [("EM", "Energy"), ("PM", "Prior")]:
            a, b = np.asarray(results[key]), np.asarray(results["Match"])
            results["pair_best_" + name] = np.maximum(a, b)
            results["fixed_best_" + name] = np.maximum(a.mean(0), b.mean(0))[None, :]
    return {k: average(v) for k, v in results.items()}


def nested(f, rd, y, pos, ids, source_sha, split, engine):
    """Hold out five cases even when one, two, three or four are observed."""
    if len(pos) < 5 or (not split and len(pos) <= 5):
        return {"unavailable": "Need five supports and at least one remaining positive"}
    episodes = draw_five(pos, ids, source_sha)
    refs = reference(f, y, episodes)
    results = [[] for _ in range(5)]
    # A fresh evaluator per exclusion set also supports immutable device copies.
    for cases in episodes:
        test = y.copy()
        test[cases[2:]] = -1
        evaluator = Metric(test, engine)
        try:
            for k, row in enumerate(results, 1):
                _, fn = extended(rd, cases[:k])
                row.append(evaluator(fn(), cases[:2])[5])
        finally:
            evaluator.close()
    return dict(
        episodes=len(episodes),
        test_positives=int((y == 1).sum()) - (0 if split else 5),
        schedule_sha256=digest(episodes.astype("<i8")),
        budgets=[dict(k=k + 1, **average(v), **refs[k]) for k, v in enumerate(results)],
    )


def evaluate(
    folder,
    labels,
    *,
    count=1000,
    seed=20261226,
    stored=False,
    engine="numpy",
    controls=False,
    budgets=False,
):
    f, rec = load_selected(folder)
    y, pos, ids, split = targets(labels, rec["n"], count, seed, stored)
    rd = Readout(f, ids)
    result = dict(
        graph=rec["graph"],
        rule=rec["rule"],
        view=rec["selection"]["view"],
        input_sha256=rec["input_sha256"],
        packet_sha256=rec["packet_sha256"],
        target_sha256=digest(y),
        schedule_sha256=digest(ids.astype("<i8")),
        engine=engine,
        pair_seed=None if stored else seed,
        split="disjoint" if split else "exchangeable",
        episodes=len(ids),
        support_positives=len(pos),
        test_positives=int((y == 1).sum()) - (0 if split else 2),
        test_negatives=int((y == 0).sum()),
        energy_fraction=float(rd.radial.mean()),
        scale_vote=reference(f, y, ids)[1],
        paired=paired(f, rd, y, ids, engine, controls),
    )
    if rec["rule"] != "shared":
        result["paired"]["Selected"] = result["paired"].pop("Shared")
    if budgets:
        result["nested"] = nested(f, rd, y, pos, ids, rec["input_sha256"], split, engine)
    return result


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="folder created by flowselect.py fit")
    p.add_argument(
        "labels", type=Path, help="separate y.npy or NPZ with y and optional pos, ids"
    )
    p.add_argument("--count", type=int, default=1000, help="maximum number of case pairs")
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--stored", action="store_true", help="use supplied unordered pairs in ids")
    p.add_argument("--controls", action="store_true", help="add matched baselines and ceilings")
    p.add_argument("--budgets", action="store_true", help="also run nested one-to-five checks")
    p.add_argument("--engine", choices=["numpy", "cpu", "gpu"], default="numpy")
    p.add_argument(
        "--output", type=Path, help="write an aggregate JSON file without overwriting"
    )
    args = vars(p.parse_args())
    out = args.pop("output")
    if out is not None and out.exists():
        raise FileExistsError(out)
    result = json.dumps(evaluate(**args), sort_keys=True, indent=2, allow_nan=False)
    if out is not None:
        with out.open("x", encoding="utf8") as h:
            h.write(result + "\n")
    print(result)


if __name__ == "__main__":
    cli()
