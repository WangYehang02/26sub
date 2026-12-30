"""Check or stage pinned graph files, without decoding them or launching a fit."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from data import ensure, required, sites


def stage(root, name, retries=0, download=False):
    if (root / name).exists() or (root / name).is_symlink() or not download:
        ensure(root, name, False)
        return "verified"
    root.mkdir(exist_ok=True, parents=True)
    # Work in a separate directory so unsuccessful requests never alter existing inputs.
    for attempt in range(retries + 1):
        try:
            with TemporaryDirectory(dir=root) as temp:
                tmp = Path(temp)
                ensure(tmp, name, True)
                # Same filesystem, atomic creation, no replacement if someone else installed it.
                try:
                    os.link(tmp / name, root / name)
                except FileExistsError:
                    pass
            ensure(root, name, False)
            return "downloaded and verified"
        except OSError:
            if attempt == retries or (root / name).exists():
                raise
            time.sleep(min(2**attempt, 10))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--graphs", default="all")
    p.add_argument(
        "--download",
        action="store_true",
        help="Request missing files from the pinned public URLs.",
    )
    p.add_argument(
        "--retries", type=int, default=1, help="Additional attempts for transport errors only."
    )
    args = p.parse_args()
    if not 0 <= args.retries <= 4:
        p.error("Select between zero and four retries.")
    selected = sites(args.graphs)
    names = sorted({name for graph in selected for name in required(graph)})
    errors = set()
    for name in names:
        try:
            result = stage(args.raw, name, args.retries, args.download)
            print(name, result, flush=True)
        except Exception as ex:
            errors.add(name)
            print(name, type(ex).__name__, str(ex)[:240], flush=True)
    print(len(names) - len(errors), "of", len(names), "files verified")
    for graph in selected:
        missing = sorted(set(required(graph)) & errors)
        print(graph, "missing or invalid " + ", ".join(missing) if missing else "ready")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
