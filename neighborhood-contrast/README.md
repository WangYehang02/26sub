# Choosing a Geometry for Graph Anomaly Detection with Two Positives

Neighborhood Contrast (NC, `shared` in the CLI) selects a representation before fitting.
It compares the directional saving on incoming edges with the absolute radial saving.
A positive contrast selects the angular view (A). Ties and degenerate cases select magnitude (M).
Five CPU fits use seeds 1601–1605. Two known anomalies orient the ranking after fitting.

## Quick start

Run from this directory in a fresh environment. The reference platform is Linux x86-64 with Python 3.8.20.
`python summary.py` needs only the standard library and prints the archived comparisons.

```sh
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W="$(mktemp -d)"
python code/example.py "$W/demo"
python code/explain.py "$W/demo/angular.npz" --audit
python code/flowselect.py fit "$W/demo/angular.npz" "$W/fit"
python code/flowselect.py rank "$W/fit" --cases 3 7 --output "$W/ranked.npz"
python code/episodes.py "$W/fit" "$W/demo/angular_labels.npy" --controls
python -B -m unittest discover -s tests
```

The example selects A and M on two synthetic graphs. The ranking above contains 158 candidates after removing nodes 3 and 7. Use fresh output paths for each run.

## Inputs and evaluation

- Supply an NPZ with exactly two arrays. `x` is finite float32 of shape `[n, d]` with `n >= 4` and `d >= 2`. Integer `edge_index` has shape `[2, m]`, with zero-based senders in the first row and recipients in the second.
- `flowselect.py select GRAPH.npz` reports the choice without fitting. `--rule legacy` runs the original two-test selector (H0). The NC implementation is in [context_space.py](code/context_space.py).
- `rank` takes two distinct positive node IDs. The output arrays are `node`, `votes` and `score`, ordered by decreasing score. Equal scores stay tied for AP and AUROC.
- `episodes.py` reads a separate label vector with 1 for positives, 0 for negatives and −1 for excluded nodes. For a common pool, `--budgets` requires six or more positives and at least one negative. It reveals one to five cases while excluding the same five from evaluation. The demo has only three positives.

## Reproduction

See [data sources and commands](DATA.md) for the graph panels, direction votes and additional evaluations.
The `reference.csv` files store each selector's choice and the two fitted views' AP and AUROC in percent.
`summary.py` averages trials within graphs. It gives equal weight to 24 graphs in development and to 11 source groups across 30 external graphs.
The batch test multiplies the attributes of a randomly selected 2% of nodes by ten in each of five trials. Switches count graph trials whose view differs from the clean choice.

| Panel | Input | NC AP (%) | H0 AP (%) | NC switches | H0 switches |
|---|---|---:|---:|---:|---:|
| Development | Clean | 40.59 | 40.59 | — | — |
| Development | Batch | 37.00 | 18.74 | 2/120 | 85/120 |
| External | Clean | 21.98 | 21.99 | — | — |
| External | Batch | 21.34 | 20.55 | 1/150 | 60/150 |

The geometry implementation retains its [MIT notice](code/runtime/LICENSE.geometry).
