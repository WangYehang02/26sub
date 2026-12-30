"""Create a read-only inventory of prediction files before computing metrics.

Does not load intervention labels. This checks integrity and coverage, not
whether someone previously inspected the scores in another run or directory.
"""

from pathlib import Path
import argparse, json
import numpy as np
from data import GRAPHS, sha, sites, seeds
from produce import fingerprint
from controls import complete


def check(p, key):
    file = p / "scores.npz"
    meta = json.loads((p / "receipt.json").read_text())
    if key != meta["key"] or sha(file) != meta["sha256"]:
        raise ValueError("Prediction mismatch at " + str(p))
    return file, meta["sha256"]


def inventory(root, graphs, external):
    files = {}
    for g in sites(graphs):
        p = root / g
        key = dict(
            graph=g, code=fingerprint(), untreated=sha(Path(__file__).with_name("untreated.py"))
        )
        file, digest = check(p / "untreated", key)
        files[str(file.relative_to(root))] = digest
        for s in seeds(g):
            for arm in "CME":
                folder = p / str(s) / arm
                key = dict(graph=g, seed=s, arm=arm, code=fingerprint())
                file, digest = check(folder, key)
                files[str(file.relative_to(root))] = digest
                for m in external:
                    if m not in ["LOF-X", "IF-X", "LOF-F", "IF-F", "GADNR", "TAM", "VGOD"]:
                        raise ValueError(m)
                    if not complete(folder, m):
                        raise FileNotFoundError(f"{folder} {m}")
                    f = folder / (m + ".npy")
                    x = np.load(f, allow_pickle=False)
                    expected = (1 if m.startswith("LOF-") else 5, int(GRAPHS[g]["n"]))
                    if x.shape != expected or not np.isfinite(x).all():
                        raise ValueError("Control matrix is invalid at " + str(f))
                    files[str(f.relative_to(root))] = sha(f)
    return "".join(files[k] + "  " + k + "\n" for k in sorted(files))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graphs", default="held")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--external", default="")
    p.add_argument("--inventory", type=Path, required=True)
    args = p.parse_args()
    text = inventory(args.out, args.graphs, list(filter(None, args.external.split(","))))
    if args.inventory.exists():
        if args.inventory.read_text() != text:
            raise ValueError("Inventory changed")
        print("Rechecked", len(text.splitlines()), "predictions")
    else:
        with args.inventory.open("x") as f:
            f.write(text)
        print("Recorded", len(text.splitlines()), "predictions")


if __name__ == "__main__":
    main()
