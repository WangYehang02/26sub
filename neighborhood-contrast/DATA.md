# Reproducing the graph experiments

Use the environment in [README.md](README.md). Set `DEV`, `EXTRA`, `TIME_FILES` and `IND` to directories containing the relevant authorized data releases. Preserve the recorded filenames and checksums. Only load trusted files. Some original graph formats also require a compatible DGL installation. The reference converters used DGL 2.1.0 without GraphBolt.

```sh
python -m pip install -r requirements-data.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W="$(mktemp -d)"
g++ -O3 -std=c++17 -shared -fPIC code/exact.cpp -o code/exact.so
```

The C++ evaluator accelerates grouped AP and AUROC. For small runs, `--engine numpy` skips the compilation requirement. Keep Python assertions enabled.

## Development

[raw_files.json](tables/development/raw_files.json) lists the inputs, source URLs, digests and array layouts. The default conversion covers 24 graphs. For a small run add `--graphs books cora` to both commands.

```sh
python analysis/rebuild.py --raw "$DEV" --out "$W/dev"
python analysis/replicate.py scores --data "$W/dev" --out "$W/scores" --levels clean batch --jobs 1
```

Use `choices` in place of `scores` for decisions alone. Both commands check their results against [reference.csv](tables/development/reference.csv). Add `--marginal` for the 128-draw controls. For the three large graphs use `--graphs elliptic dgraphfin tsocial` in both steps and `--levels clean` in the second.

The direction experiment uses a separate historical Weibo file named `weibo-masked.pt.zip`. It evaluates the sign of a scale vote for one to five known positives. Counts describe direction decisions. Ties and unavailable references have separate columns.

```sh
python analysis/rebuild.py --raw "$DEV" --out "$W/hist" --historical
python analysis/replicate.py votes --data "$W/hist" --out "$W/votes" --jobs 1
```

## External and follow-up

[pinned.json](tables/external/pinned.json) records source digests. [arrays.json](tables/external/arrays.json) specifies the numeric arrays. Add `--strict` to require byte-identical NPZ containers.

```sh
python analysis/releases.py external --raw "$EXTRA" --out "$W/external"
python analysis/replicate.py scores --panel external --data "$W/external" --out "$W/ext-scores" --levels clean batch --jobs 1
python analysis/releases.py followup --raw "$EXTRA" --out "$W/followup"
python analysis/replicate.py scores --panel followup --data "$W/followup" --out "$W/follow-scores" --jobs 1
```

| Inputs | Source files and naming |
|---|---|
| FDCompCN, citation | The FDCompCN archive from [FEAST-GNN](https://github.com/FEASTGNN/FEAST-GNN), renamed `feast-FDCompCN.zip`. The papers and cites JSONL gzip files from the [citation release](https://huggingface.co/datasets/ashesborn6/retracted-papers-citation-integrity-graph) have the `ci_` prefix shown in the manifest. |
| Wikipedia, MOOC, Twitch | [JODIE](https://snap.stanford.edu/jodie/) CSVs and [Twitch](https://snap.stanford.edu/data/twitch_gamers.zip). The early variants reuse the event CSVs. |
| Cresci, SONAR | Six numeric tensors from [OTPCL](https://github.com/XREXUAN/OTPCL-KDD2026/tree/0a29618c0fcf201108bea010e7be28ccbed30508/cresci15) and the small outlier graph from [SONAR v0.1.0](https://github.com/hpiridi/sonar/releases/tag/v0.1.0). |
| FiGraph | The two annual CSV files for each year from 2014 to 2022 from [FiGraph](https://github.com/XNetLab/FiGraph/tree/8bcdd67d8c6e1080354ac9068279407a6353d6c6/data). Add `fi-` to the basenames. |
| Sensors, weather | Add `wu-` to the three names from the [sensor release](https://github.com/ncu-dart/Anomaly-Detecting-Framework-Base-on-Deep-Spatial-Temporal-Graph-Model/tree/9e4107dc0f13eec97dbb147a625d1b9784ec0bc9/data). The GHCN-Daily station file and the year 2023 gzip are recorded as `ghcn-aws-stations.txt` and `ghcn-new-2023.csv.gz`. Follow the [NOAA file specification](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt). |
| Payments | Only the transaction CSV from [TransXion](https://github.com/chaos-max/TransXion/tree/d178307da56f28066ce043963e78cecc2026c625/data) is needed. Rename it `transx-tx.csv`. |
| City Reviews, Web-Fraud, Tolokers-2 | Use the three unmodified [GraphLand](https://github.com/yandex-research/graphland) archives with their release names. |
| Four large multigraphs and two feature variants | Obtain the four [DIAM](https://github.com/TommyDzh/DIAM) graph dictionary NPZ files. The two variants use the published X arrays. |

## Temporal and assignment evaluations

Use the original releases of [Bitcoin Alpha](https://snap.stanford.edu/data/soc-sign-bitcoinalpha.html), [Bitcoin OTC](https://snap.stanford.edu/data/soc-sign-bitcoinotc.html) and [Reddit title hyperlinks](https://snap.stanford.edu/data/soc-RedditHyperlinks.html), with filenames and hashes in `analysis/temporal.py`. For [WhoIsWho-IND](https://github.com/THUDM/WhoIsWho/blob/main/mind/README.md) use the two official archives `IND-WhoIsWho.zip` and `IND-WhoIsWho-valid.zip`.

```sh
python run_public.py temporal --raw "$TIME_FILES" --work "$W/temporal" --jobs 1
python run_public.py assignment --raw "$IND" --work "$W/assignment" --jobs 1
```
