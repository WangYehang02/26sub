"""Cross-check the historical attainment summaries, without access to private node scores.

One row gives the changes actually attained by the lower and upper feasible
constructions. The two values need not be optimal. They can independently
disprove a strict sign. This checks the scalar decision using the distributed
records. The private task snapshots are needed to reconstruct those scores.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from historical_mixtures import history


def main():
    root = Path(__file__).resolve().parents[1] / "tables"
    tab = pd.read_csv(root / "static_bounds.csv")
    x = (
        tab[
            (tab.model == "N")
            & (tab.level == "graph")
            & (tab.metric == "AP")
            & tab.panel.isin(["injected", "noninjected"])
        ]
        .copy()
        .rename(columns={"unit": "graph"})
    )
    y = pd.read_csv(root / "historical_witnesses.csv")
    k = ["graph", "scale", "base"]
    q = x.merge(y, on=k, how="inner", validate="one_to_one", suffixes=("_bound", ""))
    assert len(q) == len(x) == len(y) == 96
    for c, r in [("delta", "observed"), ("lo_bound", "lo"), ("hi_bound", "hi")]:
        np.testing.assert_allclose(q[c], q[r], atol=1e-9, rtol=0)
    for v in [q.lower_attained, q.upper_attained]:
        assert ((q.lo - 1e-10 <= v) & (v <= q.hi + 1e-10)).all()
    for scale in ["score", "rank"]:
        z = y[y.scale == scale].pivot(index="graph", columns="base")
        assert len(z) == 24
        overlap = (z.observed.A > 0) & (z.observed.B < 0)
        assert set(z.index[overlap]) == {"arc_photo", "inj_cora", "disney", "reddit"}
        opposite = (z.observed.A < 0) & (z.observed.B > 0)
        assert set(z.index[opposite]) == {
            "enron",
            "blogcatalog",
            "flickr",
            "inj_flickr",
            "tolokers",
        }
        assert not ((z.lo.A > 1e-8) & (z.hi.B < -1e-8)).any()
        assert ((z.lower_attained.A < -1e-8) | (z.upper_attained.B > 1e-8)).all()
        if scale == "score":
            assert round(z.upper_attained.B.arc_photo, 3) == 0.178
            assert round(z.lower_attained.A.disney, 3) == -0.229
    aggregate, slots = history(root)
    assert (aggregate.passing_singletons == 5).sum() == 1
    assert sum(aggregate.passing_subsets) == 107
    assert (aggregate.failing_subset.str.len() <= 1).all()
    assert len(slots) == 8 and slots.cell.max() == 6
    print("PASS 744 historical subsets and the Photo rank cover")
    print("PASS 96 historical intervals and 192 scalar changes from feasible scores")


if __name__ == "__main__":
    main()
