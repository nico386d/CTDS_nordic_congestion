# Nordic electricity congestion

This project applies two course methods to Nordic electricity congestion:
**frequent itemsets (Apriori)** and **hour clustering (k-means)**. The example
covers 30 October 2024 through 30 September 2026 across 12 bidding zones.

Apriori finds physical elements that bind together in a market interval. K-means
groups hours by the fraction of each hour that those elements bind. Both use the
same duration-weighted binding data, so quarter-hour intervals do not outweigh
hourly intervals.

## Example results

| Method | Current result |
| --- | --- |
| Apriori, support >= 0.005, sizes 1-5 | 4,348 frequent sets and 4,540 rules |
| K-means, k = 2-8 tested | k = 8 selected; silhouette 0.047 |

Physical binding requires an absolute shadow price above **1e-6 EUR/MWh**. This
excludes numerical values around 1e-9 that distorted an earlier run. The
[threshold sensitivity table](mothods/frequent_itemsets/threshold_sensitivity.csv)
shows how binding counts change with the cutoff. The k-means separation is weak,
and selecting the edge of the tested range does not establish eight physical
congestion regimes. Treat the results as exploratory.

Figures: [itemsets](mothods/frequent_itemsets/higher_order_sets.png),
[cluster scores](mothods/clustering/cluster_scores.png),
[timeline](mothods/clustering/cluster_timeline.png), and
[PCA projection](mothods/clustering/cluster_projection.png).

## Setup

Tested with Python 3.12. From the repository root:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate `.venv` and select it as the kernel in VS Code, or start JupyterLab with
`python -m jupyterlab`. Start Jupyter in this repository or one of its subfolders
and run notebook cells from top to bottom.

The four processed CSVs are included through Git LFS. If a clone contains LFS
pointer files, run `git lfs pull` before opening the notebooks. Raw downloads
remain excluded. To rebuild the processed data, follow [data/README.md](data/README.md)
and run [preprocessing.ipynb](preprocessing.ipynb).

| Processed file | Used for |
| --- | --- |
| `binding_matrix.csv` | Physical binding indicators, including zero-binding intervals |
| `intervals.csv` | Market timestamps and interval durations |
| `prices.csv` | Descriptive cluster context |
| `environment.csv` | Descriptive cluster context |

## Run the methods

Run [mothods/run_methods.ipynb](mothods/run_methods.ipynb) for both methods, or
open either notebook directly:

1. [Frequent itemsets](mothods/frequent_itemsets/frequent_itemsets.ipynb)
2. [Hour clustering](mothods/clustering/clustering.ipynb)

Each notebook saves its CSVs and PNGs beside it. Read the
[itemset notes](mothods/frequent_itemsets/README.md) and
[clustering notes](mothods/clustering/README.md) for output definitions and limits.

Run [tests.ipynb](tests.ipynb) for small checks that do not require raw downloads.
