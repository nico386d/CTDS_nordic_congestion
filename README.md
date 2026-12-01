# Nordic electricity congestion

Code for a team project in DTU 02807 *Computational Tools for Data Science*. It looks at the Nordic day-ahead
electricity market from 30 October 2024 to 30 September 2026 and asks:

> What creates zonal price spreads between the 12 Nordic bidding zones, and can it be seen coming?

Since 30 October 2024 the Nordic market clears with flow-based market coupling. The day-ahead auction maximises welfare
subject to limits on many grid elements (CNECs). When an element is binding it has a shadow price, and that price
shows up in the zone prices through the PTDFs. This repository reconstructs the zone prices from the published shadow
prices and PTDFs, finds out which elements bind together, and sets up the data for predicting expensive congestion
before the auction.

![Project overview](docs/pipeline.png)

## What is in here

**Phase 1, explain (done)**

| Step | Method | Folder |
| --- | --- | --- |
| Preprocessing | Clean JAO and ENTSO-E files into six tables | `main.py` |
| Price attribution | Rebuild each zone price from PTDF x shadow price and see which elements contribute | `mothods/price_decomposition` |
| Frequent itemsets | Apriori on "which elements bind in the same interval", with chance tests | `mothods/frequent_itemsets` |
| Communities | Louvain on the graph of frequent pairs, weighted by lift | `mothods/graph_clustering` |
| Hour clustering | k-means on the share of each hour that each element binds | `mothods/clustering` |

**Phase 2, anticipate (in progress)**

| Step | What | Folder |
| --- | --- | --- |
| Answer key | Marks expensive congestion events per Louvain group | `mothods/answer_key` |
| RAM extraction | Pulls remaining available margin (known before the auction) from the raw JAO files | `extract_ram.py` |
| Model | Random forest with logistic regression and month-only baselines, fit on year 1 and tested on year 2 | not written yet |

The folder name `mothods` is spelled that way on purpose. Each method folder has its own README with the output
columns, assumptions and limits.

## Main results

| Method | Result |
| --- | --- |
| Price decomposition | Median beta1 0.999997, median reconstruction RMSE 0.177 EUR/MWh |
| Apriori, support >= 0.005, sizes 1-5 | 4,359 frequent sets (575 of size five) and 4,572 rules |
| Louvain, pair lift >= 2 | 8 multi-element communities and 37 isolates, modularity 0.638 |
| K-means, k = 2-8 tested | k = 7 chosen, silhouette 0.049, so the separation is weak |

A physical element counts as binding when its absolute shadow price is above 1e-6 EUR/MW. Counting every tiny nonzero
value inflated some baskets to 40-60 elements and gave an artificial two-group split, so with the cutoff the largest
basket is 15 elements (`mothods/frequent_itemsets/threshold_sensitivity.csv` shows seven cutoffs). Price
reconstruction does not use the cutoff and keeps every nonzero value.

The k-means choice of 7 has the lowest Davies-Bouldin index in the tested range, not a proven number of regimes.
Louvain communities do not mean all members bind at once, and the graph is not the physical grid. Read all of this as
exploratory structure inferred from the market.

<table>
  <tr>
    <td><img src="mothods/graph_clustering/communities.png" alt="Louvain communities"></td>
    <td><img src="mothods/price_decomposition/price_validation.png" alt="Price reconstruction check"></td>
  </tr>
  <tr>
    <td><img src="mothods/clustering/cluster_timeline.png" alt="K-means clusters over time"></td>
    <td><img src="mothods/frequent_itemsets/higher_order_sets.png" alt="Strongest frequent sets"></td>
  </tr>
</table>

Expensive congestion events from the answer key, per month and group (shaded: the two winters):

![Expensive congestion events per month](mothods/answer_key/events_by_month.png)

More figures: [price attribution](mothods/price_decomposition/price_attribution.png),
[Apriori counts](mothods/frequent_itemsets/apriori_counts.png),
[community sizes](mothods/graph_clustering/community_sizes.png),
[k-means scores](mothods/clustering/cluster_scores.png),
[k-means profiles](mothods/clustering/cluster_profiles.png),
[PCA projection](mothods/clustering/cluster_projection.png).

## How to run it

Python 3.12 is needed. From the repository root, in PowerShell:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate` instead.

### Get the data

The six processed tables in `data/processed/` are stored with [Git LFS](https://git-lfs.com/). If the files are small
text pointers after cloning, fetch the real content:

```powershell
git lfs install
```

```powershell
git lfs pull
```

The raw JAO and ENTSO-E downloads are not in the repository and the code does not download them. You only need them to
repeat the preprocessing or to run `extract_ram.py`; the layout is described in [data/README.md](data/README.md).

### Preprocessing (needs the raw data)

```powershell
python main.py
```

This writes `jao.csv`, `intervals.csv`, `daily_coverage.csv`, `binding_matrix.csv`, `prices.csv` and `environment.csv`
to `data/processed/`. Timestamps are UTC. Intervals are hourly until autumn 2025 and quarter-hourly after, so every
method weights by `duration_hours` and each hour counts equally. Missing values stay missing.

### Phase 1 methods (processed CSVs are enough)

Run all four core methods in order:

```powershell
python mothods/run_methods.py
```

Or one at a time. The Louvain step reads the Apriori output, so run itemsets first:

```powershell
python mothods/price_decomposition/price_decomposition.py
python mothods/frequent_itemsets/frequent_itemsets.py
python mothods/graph_clustering/graph_clustering.py
python mothods/clustering/clustering.py
```

Extra scripts for the frequent itemsets (chance tests and sensitivity checks):

```powershell
python mothods/frequent_itemsets/threshold_sensitivity.py
python mothods/frequent_itemsets/pair_null.py
python mothods/frequent_itemsets/zone_state_rules.py
python mothods/frequent_itemsets/alone_share.py
python mothods/frequent_itemsets/support_sensitivity.py
```

Each script saves its CSVs and PNGs next to itself. Re-running replaces them. To redraw the k-means figures without
refitting:

```powershell
python mothods/clustering/figures.py
```

### Phase 2 (anticipate)

```powershell
python mothods/answer_key/answer_key.py
```

```powershell
python extract_ram.py
```

The answer key needs the Louvain output from `mothods/graph_clustering/nodes.csv`. `extract_ram.py` needs the raw JAO
files and writes `ram.csv`, `fmax.csv` and `jao_extra.csv` to `data/processed/`. See
[data/README.md](data/README.md) for what it needs.

To redraw the overview figure at the top of this page:

```powershell
python docs/make_pipeline.py
```

### Tests

The tests use small synthetic data and do not need the raw files:

```powershell
python -m unittest discover -v
```

## Rules for the prediction step

Anything used to predict an event must be known before the noon auction on the day before. Allowed: day-ahead load,
wind and solar forecasts for the 12 Nordic zones, reservoir levels, RAM per element, and hour and weekday. Never
allowed: shadow prices, expected flows from the auction result, any day-ahead price, or actual load, wind and solar.
The ENTSO-E wind and solar forecast deadline is 18:00 Brussels time, after the auction, so it is a proxy. Scalers and
thresholds are fitted on year 1 only.

## Layout

```text
main.py                     preprocessing, raw data -> data/processed
extract_ram.py              RAM, Fmax and extra PTDFs from the raw JAO files
data/                       data README and processed CSVs (Git LFS)
docs/                       overview figure and the script that draws it
mothods/common.py           shared loading of the binding matrix
mothods/run_methods.py      runs the four Phase 1 methods
mothods/<method>/           script, output CSVs and PNGs, README
test_*.py                   unit tests
```
