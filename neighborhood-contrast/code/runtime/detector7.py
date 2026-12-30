"""Two-positive detector. Inference needs only NumPy and SciPy."""

import hashlib
from pathlib import Path
import re

import numpy as np
from scipy.stats import rankdata

METHOD = "paired_review_v1"
SEEDS = (1601, 1602, 1603, 1604, 1605)
BRANCHES = ("angular", "magnitude")
TIE_SEED = 20261216
POOL_PERCENT = 80
BASE = (
    "books",
    "enron",
    "reddit",
    "facebook",
    "amazon",
    "amazon_all",
    "inj_amazon",
    "tfinance",
    "weibo",
    "cora",
    "acm",
    "citeseer",
    "pubmed",
    "arc_cs",
)
EXTRA = (
    "disney",
    "blogcatalog",
    "flickr",
    "yelpchi",
    "inj_cora",
    "inj_flickr",
    "arc_photo",
    "tolokers",
    "questions",
    "yelpchi_all",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def graph_id(graph):
    require(
        isinstance(graph, str) and re.fullmatch("[A-Za-z0-9_-]+", graph),
        "Expected an alphanumeric graph ID, optionally with underscores or hyphens",
    )
    return graph


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def units(values):
    """Twice the zero-based full-graph midrank, including exact ties."""
    x = np.asarray(values)
    require(
        x.ndim in (1, 2)
        and x.shape[-1] >= 4
        and x.dtype.kind in "fiu"
        and np.isfinite(x).all(),
        "Invalid scores",
    )
    return (2 * rankdata(x, method="average", axis=-1) - 2).astype(np.int64)


def pack(graph, d, vectors, energies):
    branch = str(d["branch"])
    f = dict(
        graph=np.asarray(graph_id(graph)),
        branch=np.asarray(branch),
        method=np.asarray(METHOD),
        seeds=np.asarray(SEEDS),
        r=units(d["scale"]),
        z=np.asarray(vectors),
        e=units(energies),
    )
    if branch == "angular":
        f.update(P=units(d["P"]), D=units(d["D"]), proxy=units(d["pool"]))
    else:
        f["A"] = units(d["A"])
    validate(f, graph)
    return f


def validate(f, graph):
    branch = str(f["branch"])
    require(
        str(f["graph"]) == graph_id(graph)
        and str(f["method"]) == METHOD
        and np.array_equal(f["seeds"], SEEDS)
        and branch in BRANCHES,
        "Packet identity mismatch",
    )
    fields = {"r", "e"}
    if branch == "angular":
        fields.update(["P", "D", "proxy"])
    else:
        fields.add("A")
    require(
        set(f) == fields | {"graph", "method", "seeds", "branch", "z"}, "Wrong packet fields"
    )
    n = f["r"].size
    m = len(SEEDS)
    for name in fields:
        a = f[name]
        require(
            a.shape == ((m, n) if name == "e" else (n,))
            and a.dtype == np.int64
            and np.array_equal(a, units(a)),
            "Invalid midranks for " + name,
        )
    if branch == "angular":
        p = (f["P"] / (2 * (n - 1)) + f["D"] / (2 * (n - 1))) / 2
        require(np.array_equal(f["proxy"], units(p)), "Inconsistent geometric proxy")
    z = f["z"]
    require(
        z.ndim == 3
        and z.shape[:2] == (m, n)
        and 1 <= z.shape[2] <= 64
        and (branch != "angular" or z.shape[2] == 6)
        and z.dtype.kind == "f"
        and np.isfinite(z).all(),
        "Invalid residual vectors",
    )


def decision(f, ids):
    ids = np.asarray(ids)
    n = len(f["r"])
    require(
        ids.ndim == 2
        and ids.shape[1] == 2
        and len(ids) > 0
        and ids.dtype.kind in "iu"
        and ((ids >= 0) & (ids < n)).all()
        and (ids[:, 0] != ids[:, 1]).all(),
        "Expected two distinct in-range integer IDs per row",
    )
    scale = 2 * (n - 1)
    margin = f["r"][ids].sum(1) - scale
    sign = np.sign(margin)
    radial = np.zeros(len(ids), bool)
    rarity = np.zeros(len(ids), bool)
    if str(f["branch"]) == "angular":
        total = f["proxy"][ids].sum(1)
        radial = (sign > 0) & (100 * total > 2 * POOL_PERCENT * scale)
    else:
        # The magnitude branch keeps the oriented scale on exact ties.
        rarity = (f["A"][ids].sum(1) - scale) > abs(margin)
    return sign, radial, rarity


def score(f, ids, part="full"):
    """[case pairs, fits, nodes]. Use small batches; all graph nodes stay visible."""
    require(part in ("full", "off", "no_energy", "no_alignment", "no_gate"), "Unknown ablation")
    ids = np.asarray(ids)
    sign, radial, rarity = decision(f, ids)
    scale = 2 * (len(f["r"]) - 1)
    static = 0.5 + sign[:, None] * (f["r"] / scale - 0.5)
    if str(f["branch"]) == "angular":
        # D feeds the flow and its proxy, outside this static score.
        static = (static + f["P"] / scale) / 2
    elif rarity.any():
        static[rarity] = f["A"] / scale
    out = np.repeat(static[:, None, :], len(SEEDS), axis=1)
    gate = np.zeros((len(ids), len(SEEDS)))
    if radial.any() and part not in ("off", "no_energy"):
        # Keep the exact order of the arithmetic for tied scores.
        out[radial] = (2 * out[radial] + (f["e"] / scale) ** 3) / 3
    match = ~radial
    if match.any() and part not in ("off", "no_alignment"):
        a, b = ids[match].T
        for j, row in enumerate(f["z"]):
            z = row.astype(np.float64, copy=False)
            norm = np.linalg.norm(z, axis=1, keepdims=True)
            u = np.divide(z, norm, out=np.zeros_like(z), where=norm > 1.0e-7)
            c = np.clip((u[a] * u[b]).sum(1), 0, 1)
            if part == "no_gate":
                c.fill(1.0)
            gate[match, j] = c
            q = (u[a] + u[b]) / 2
            v = np.einsum("bd,nd->bn", q, z, optimize=False)
            v /= np.maximum(1.0e-10, v.std(1, keepdims=True))
            out[match, j] += c[:, None] * v
    return out, dict(sign=sign, radial=radial, rarity=rarity, gate=gate)


def strict_order(selected):
    """Return descending Borda order using a reproducible, label-free tie key."""
    priority = units(selected).sum(0)
    key = np.random.default_rng(TIE_SEED).permutation(len(priority))
    return np.lexsort((key, priority))[::-1]


def rank(f, cases, part="full"):
    require(
        len(cases) == 2
        and all(
            isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))
            for i in cases
        ),
        "Expected two integer IDs",
    )
    values, meta = score(f, np.asarray([cases]), part)
    order = strict_order(values[0])
    keep = np.ones(len(order), dtype=bool)
    keep[list(cases)] = False
    info = dict(
        method=METHOD,
        graph=str(f["graph"]),
        branch=str(f["branch"]),
        part=part,
        vote=int(meta["sign"][0]),
        route="energy" if meta["radial"][0] else "alignment",
        use_rarity=bool(meta["rarity"][0]),
        alignment_weights=meta["gate"][0].tolist(),
        remaining=int(keep.sum()),
    )
    return (
        order[keep[order]],
        info,
        dict(node=np.flatnonzero(keep), selected=values[0][:, keep], fit=f["seeds"]),
    )
