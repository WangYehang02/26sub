"""Rerun only unresolved simplex problems, by the identical rule and with a larger visit budget."""

import argparse, csv, multiprocessing as mp
from pathlib import Path
from simplex import one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=Path("simplex.csv"))
    parser.add_argument("--csv", type=Path, default=Path("simplex_extended.csv"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--budget", type=int, default=65535)
    args = parser.parse_args()
    with args.initial.open(encoding="utf8", newline="") as h:
        rows = [r for r in csv.DictReader(h) if r["decision"] == "unresolved"]
    tasks = [
        (
            r["graph"],
            int(r["seed"]),
            r["arm"],
            args.cache,
            args.out,
            args.budget,
            int(r["depth_limit"]),
        )
        for r in rows
    ]
    if not tasks:
        raise ValueError("No unresolved cases")
    if len(set(tasks)) != len(tasks) or any(args.budget <= int(r["budget"]) for r in rows):
        raise ValueError("Repeated tasks or insufficient budget")
    with mp.Pool(args.jobs) as pool, args.csv.open("x", encoding="utf8", newline="") as fh:
        results = []
        for i, rec in enumerate(pool.imap_unordered(one, tasks)):
            if not i:
                writer = csv.DictWriter(fh, fieldnames=list(rec))
                writer.writeheader()
            writer.writerow(rec)
            fh.flush()
            results.append(rec)
            print(
                i + 1,
                len(tasks),
                *(rec[k] for k in ["graph", "seed", "arm", "decision", "visits"]),
                flush=True,
            )
    # Comparison and aggregation use graph/seed/arm keys, independent of scheduling.
    print("Extended run finished", len(results))


if __name__ == "__main__":
    main()
