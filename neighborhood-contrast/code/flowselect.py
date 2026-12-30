"""One graph, one representation, five flow fits. No labels in the fit or rank API."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from neighborhood import diagnostic as balanced
from polar_gap import diagnostic as edge

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS / "runtime"))
from detector7 import POOL_PERCENT, SEEDS, TIE_SEED, graph_id, pack, score, sha, units, validate

SCHEMA = "neighborhood_flow_v1"
VIEWS = {"A": "angular", "M": "magnitude"}


def check_inputs(x, edges):
    if x.ndim != 2 or x.shape[0] < 4 or x.shape[1] < 2 or x.dtype != np.float32:
        raise ValueError("Expected float32 x with at least four rows and two columns")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite node attribute")
    if (
        edges.ndim != 2
        or edges.shape[0] != 2
        or edges.dtype.kind not in "iu"
        or (edges.size and (edges.min() < 0 or edges.max() >= len(x)))
    ):
        raise ValueError("Expected a 2-by-m integer edge_index with in-range, zero-based IDs")


def select(x, edge_index, rule="shared"):
    check_inputs(x, edge_index)
    if rule == "balanced":
        return balanced(x, edge_index)
    if rule == "edge":
        return edge(x, edge_index)
    if rule == "shared":
        from context_space import diagnostic

        return diagnostic(x, edge_index)
    if rule == "legacy":
        from geometry7 import graph_reference

        d = graph_reference(x, edge_index)
        ok = d["graph_predictability"] > 2 / np.sqrt(max(1, d["n_comparable"]))
        return dict(
            d,
            view="A" if ok and d["radial_share"] < 0.5 else "M",
            legacy_margin=min(
                d["graph_predictability"] - 2 / np.sqrt(max(1, d["n_comparable"])),
                0.5 - d["radial_share"],
            ),
        )
    raise ValueError("Unknown selection rule")


def read_inputs(source):
    with np.load(source, allow_pickle=False) as z:
        if len(z.files) != 2 or set(z.files) != {"x", "edge_index"}:
            raise ValueError("Expected an input-only archive with x and edge_index")
        x = z["x"]
        edges = z["edge_index"]
    check_inputs(x, edges)
    return x, edges


def select_and_fit(source, folder, rule="shared", save_weights=False):
    import torch
    from geometry7 import fields
    from train7 import fit, residuals

    torch.set_num_threads(1)
    source, folder = Path(source), Path(folder)
    name = graph_id(source.stem)
    initial = sha(source)
    x, edges = read_inputs(source)
    if rule == "shared":
        from context_space import project, diagnostic

        projection = project(x)
        route = diagnostic(x, edges, projection)
    else:
        projection = None
        route = select(x, edges, rule)
    if route["view"] == "M":
        projection = None
    prep = fields(x, edges, branch=VIEWS[route["view"]], projection=projection)
    if not np.isfinite(prep["features"]).all():
        raise ValueError("Preprocessed features overflowed. Rescale the input.")
    del x, edges, projection
    if sha(source) != initial:
        raise ValueError("Input changed during preparation")
    folder.mkdir(exist_ok=False, parents=True)
    x = torch.from_numpy(prep["features"])
    mask = torch.from_numpy(prep["pool"] <= np.quantile(prep["pool"], POOL_PERCENT / 100))
    vs = []
    es = []
    files = {}
    for seed in SEEDS:
        model = fit(x, mask, seed)
        v, e = residuals(model, x)
        vs.append(v)
        es.append(e)
        if save_weights:
            weight = folder / (str(seed) + ".pt")
            torch.save(model.state_dict(), weight)
            files[weight.name] = sha(weight)
    f = pack(name, prep, np.stack(vs), np.stack(es))
    packet = folder / "packet.npz"
    with packet.open("xb") as h:
        np.savez_compressed(h, **f)
    rec = dict(
        schema=SCHEMA,
        graph=name,
        rule=rule,
        selection=route,
        seeds=list(SEEDS),
        n=len(x),
        width=x.shape[1],
        reference=int(mask.sum()),
        labels_read=False,
        input_sha256=initial,
        packet_sha256=sha(packet),
        weights=files,
    )
    (folder / "selection.json").write_text(
        json.dumps(rec, sort_keys=True, indent=2) + "\n", encoding="utf8"
    )
    return rec


def load_selected(folder):
    folder = Path(folder)
    rec = json.loads((folder / "selection.json").read_bytes())
    p = folder / "packet.npz"
    if (
        rec.get("schema") != SCHEMA
        or rec.get("labels_read") is not False
        or sha(p) != rec["packet_sha256"]
    ):
        raise ValueError("Selection metadata or packet mismatch")
    with np.load(p, allow_pickle=False) as z:
        f = dict(z)
    validate(f, rec["graph"])
    if (
        VIEWS[rec["selection"]["view"]] != str(f["branch"])
        or len(f["r"]) != rec["n"]
        or list(f["seeds"]) != rec["seeds"]
        or f["z"].shape[2] != rec["width"]
    ):
        raise ValueError("The selected geometry does not match the packet")
    return f, rec


def predict(folder, cases, output=None):
    f, d = load_selected(folder)
    return predict_packet(f, d, cases, output)


def predict_packet(f, d, cases, output=None):
    """Score an already validated packet and remove the two cases after rank aggregation."""
    ids = np.asarray(cases)
    if (
        ids.shape != (2,)
        or ids.dtype.kind not in "iu"
        or any(isinstance(i, (bool, np.bool_)) for i in cases)
    ):
        raise ValueError("Expected exactly two integer case IDs")
    vals, metadata = score(f, ids[None, :])
    # Compute Borda before removing the cases. Tie keys only order equal scores for display.
    votes = units(vals[0]).sum(0)
    tie = np.random.default_rng(TIE_SEED).permutation(len(votes))
    order = np.lexsort((tie, votes))[::-1]
    order = order[(order != ids[0]) & (order != ids[1])]
    votes = votes[order]
    info = dict(
        graph=d["graph"],
        branch=str(f["branch"]),
        vote=int(metadata["sign"][0]),
        route="energy" if metadata["radial"][0] else "alignment",
        use_rarity=bool(metadata["rarity"][0]),
        alignment_weights=metadata["gate"][0].tolist(),
        remaining=len(order),
    )
    info.update(
        schema=SCHEMA,
        rule=d["rule"],
        view=d["selection"]["view"],
        contrast=d["selection"].get("score"),
        tie_groups=int(np.unique(votes).size),
    )
    if output is not None:
        with Path(output).open("xb") as h:
            np.savez_compressed(
                h, node=order, votes=votes, score=votes / (2 * len(SEEDS) * (len(f["r"]) - 1))
            )
    return info, order, votes


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for action in ("select", "fit"):
        s = sub.add_parser(action)
        s.add_argument("input", type=Path)
        s.add_argument(
            "--rule", choices=["balanced", "edge", "shared", "legacy"], default="shared"
        )
        if action == "fit":
            s.add_argument("folder", type=Path)
            s.add_argument("--weights", action="store_true")
    s = sub.add_parser("rank")
    s.add_argument("folder", type=Path)
    s.add_argument("--cases", nargs=2, required=True, type=int, metavar=("A", "B"))
    s.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.command == "select":
        x, e = read_inputs(a.input)
        ans = select(x, e, a.rule)
    elif a.command == "fit":
        ans = select_and_fit(a.input, a.folder, a.rule, a.weights)
    else:
        ans = predict(a.folder, a.cases, a.output)[0]
    print(json.dumps(ans, indent=2, sort_keys=True))


if __name__ == "__main__":
    cli()
