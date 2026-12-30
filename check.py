"""Run offline correctness tests as separate programs, optionally including table reconstruction."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def inventory():
    f = ROOT / "FILES.sha256"
    if not f.exists():
        print("No release inventory. Checking a working copy.", flush=True)
        return
    rows = f.read_text(encoding="utf-8").splitlines()
    names = set()
    for line in rows:
        h, name = line.split("  ", 1)
        if len(h) != 64 or name in names:
            raise ValueError("Bad or repeated entry")
        names.add(name)
        src = (ROOT / name).resolve()
        src.relative_to(ROOT)
        if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != h:
            raise ValueError("Package mismatch at " + name)
    print("SHA-256 verified", len(names), "distributed files", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization flags")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables", action="store_true", help="Also reconstruct the aggregate tables."
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--quick", action="store_true", help="Skip exhaustive tests.")
    scope.add_argument(
        "--extended",
        action="store_true",
        help="Also run the full product, mixed-box and geometric comparisons.",
    )
    args = parser.parse_args()
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTHONUNBUFFERED="1",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )

    def check(*cmd):
        print("Checking", " ".join(cmd), flush=True)
        subprocess.run([sys.executable, "-B", *cmd], env=env, cwd=ROOT, check=True)

    inventory()
    with TemporaryDirectory() as d:
        out = Path(d)
        check("tests/shared.py")
        check("tests/incomparable.py")
        check("audit_scores.py", "--example", "--output", str(out / "audit.json"))
        check("witness.py", "--example", "--budget", "100", "--save", str(out / "scores.npz"))
        check("witness.py", "--example", "--verify", str(out / "scores.npz"))
        if not args.quick:
            for file in sorted((ROOT / "tests").glob("test_*.py")):
                more = (
                    ["--full"]
                    if args.extended
                    and file.name
                    in ("test_exact_bins.py", "test_split.py", "test_face_signs.py")
                    else []
                )
                check("tests/" + file.name, *more)
        if args.tables:
            check("replay_tables.py", "--output", str(out / "tables"))
            check("paper_values.py", "--tables", str(out / "tables"))
            check(
                "manuscript_tables.py",
                "--tables",
                str(out / "tables"),
                "--output",
                str(out / "tex"),
            )
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
