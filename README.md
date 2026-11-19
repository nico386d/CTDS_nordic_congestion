# Nordic electricity congestion

Preprocessing, price attribution, frequent itemsets and clustering for the DTU Computational Tools for Data
Science project. The analysis covers **30 October 2024–30 September 2026** across
the 12 Nordic bidding zones.

The project asks which transmission constraints contribute to zonal price
differences and which recurring binding patterns describe congestion regimes.
The code prepares JAO/ENTSO-E data, attributes prices to published constraints,
mines frequent co-binding sets with Apriori, groups their lift graph with Louvain,
and clusters hours with k-means. The optional battery LP and event study are not
implemented; the Nord Pool system-price input for a congestion-free battery
comparison is not present.

## Example results

The current run uses a physical-binding threshold of **absolute shadow price >
1e-6 EUR/MWh**, excluding numerical values around 1e-9. Price reconstruction
continues to use every nonzero value, including allocation constraints.

| Method | Current result |
| --- | --- |
| Price decomposition | Median beta1 0.999997; median reconstruction RMSE 0.177 EUR/MWh |
| Apriori, support >= 0.005, sizes 1-5 | 4,359 frequent sets, including 575 groups of five; 4,572 rules |
| Louvain, pair lift >= 2 | 8 multi-element communities plus 37 isolates; modularity 0.638 |
| K-means, k = 2-8 tested | 7 selected within that range; silhouette 0.049, indicating weak separation |

These results were rerun after the element-name encoding fix in commit 96b6068,
which merged two spellings of one Svenska kraftnät constraint (283 binding
elements, previously 284).

**Correction to the earlier run:** counting every tiny nonzero shadow price as a
binding event inflated some baskets to 40-60 elements and produced an artificial
two-group split. The numerical-noise cutoff reduces the maximum observed binding
count to 15. See `mothods/frequent_itemsets/threshold_sensitivity.csv` for seven
thresholds. Raw values and the price calculation have not been thresholded.

The k-means choice of 7 has the lowest Davies-Bouldin index in the tested range; it
is not an established optimal number of physical regimes. Louvain communities also do
not imply that all members bind at once: most full communities have zero hours
of simultaneous binding of every member. Isolates are not separate proven
bottlenecks. Treat these as exploratory market-inferred structure.

![Louvain co-binding communities](mothods/graph_clustering/communities.png)

Figures: [itemsets](mothods/frequent_itemsets/higher_order_sets.png),
[price validation](mothods/price_decomposition/price_validation.png),
[k-means scores](mothods/clustering/cluster_scores.png),
[timeline](mothods/clustering/cluster_timeline.png),
[PCA projection](mothods/clustering/cluster_projection.png).

## Setup

Tested with **Python 3.12**. From the repository root:

```bash
python -m venv .venv
```

Activate the environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Then install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data and preprocessing

The six **processed CSVs are included through Git LFS**, together with the
clustering result CSVs and figures. Raw downloads remain excluded. Install
[Git LFS](https://git-lfs.com/) before cloning; if the clone contains LFS pointer
files instead of the CSV contents, run from the repository root:

```bash
git lfs install
git lfs pull
```

With the processed CSVs downloaded, clustering and figure generation can run
without raw data. To repeat preprocessing, see [data/README.md](data/README.md)
for the raw input layout, schemas and sources. The code reads existing local
downloads; it does not fetch JAO or ENTSO-E data.

After placing the inputs in `data/`, run:

```bash
python main.py
```

Six CSV files are written directly to `data/processed/`:

| File | Purpose |
| --- | --- |
| `jao.csv` | Nonzero constraints, resolved names, physical flags and 12 zonal PTDFs (24 columns) |
| `intervals.csv` | Every market interval, counts, unknown shadow prices and duration |
| `daily_coverage.csv` | Daily timestamp counts, first/last timestamp and median binding count |
| `binding_matrix.csv` | Boolean market intervals × physical elements, including zero-binding intervals |
| `prices.csv` | Native-resolution day-ahead prices for all 12 zones |
| `environment.csv` | Hourly load, wind, solar and reservoir storage |

Raw files are unchanged. Re-running replaces the generated CSV files.
The example window has 43,110 market intervals and 16,824 hours.

JAO uses daily files, excluding the duplicate `_hourly` download cache. Historical
names are resolved with Nordic RCC's mapping after checking inverse uniqueness.
All nonzero shadow prices, including negatives and allocation constraints, are
retained for price reconstruction. Physical binding groups use TSO and resolved
element names, exclude monitoring entries and numerical shadow-price noise. The
1e-6 threshold affects binding analysis only, not price reconstruction. UTC alignment was checked against
ENTSO-E prices; the example run has median reconstruction RMSE of 0.177 EUR/MWh,
with larger residuals remaining.

Missing environmental measurements remain missing. Hourly means require complete
observations; weekly storage is held forward for at most seven days. Unreported
wind/solar types are not assumed zero. Load, wind and solar are MW; stored energy
is MWh; prices are EUR/MWh. The September 2025 transition day has 30 timestamps;
ordinary days have 24 or 96.

## Run the project methods

After preprocessing, run all four core analyses and their figures:

```bash
python mothods/run_methods.py
```

Or run a method separately:

| Method | Command |
| --- | --- |
| Price decomposition | `python mothods/price_decomposition/price_decomposition.py` |
| Frequent itemsets | `python mothods/frequent_itemsets/frequent_itemsets.py` |
| Cutoff sensitivity table | `python mothods/frequent_itemsets/threshold_sensitivity.py` |
| Graph clustering (after itemsets) | `python mothods/graph_clustering/graph_clustering.py` |
| Community activity and SE3–SE2 price findings | `python mothods/community_prices/community_prices.py` |
| Hour clustering | `python mothods/clustering/clustering.py` |

Each method saves CSVs and PNGs beside its script. Support and attribution use
interval durations, so the hourly/quarter-hourly transition does not overweight
the later period. Apriori finds simultaneous sets before the graph method uses
its frequent pair lift. This graph is not physical grid topology. Method-specific
READMEs explain the output columns, assumptions and limits.

The report subsection **When the communities matter for prices** has a
[standalone reproduction workflow](mothods/community_prices/README.md). It uses
the saved phase1 Louvain assignments and processed inputs to produce the
Community 2 autumn comparison, Community 4 winter comparison, member details
and one figure; no k-means rerun is needed.

## Clustering and figures

The folder name `mothods` is intentional in these commands; it matches the project.

```bash
python mothods/clustering/clustering.py
```

K-means groups hourly binding fractions using Euclidean distance, 10
initializations and seed 42. Duration weighting gives each hour equal influence
across the hourly/quarter-hourly transition. Features share the same 0–1 scale;
rare elements are not amplified by standardization. Prices and environmental
data do not determine the cluster assignments.

Results are saved beside the script as `clusters.csv`, `scores.csv`, `summary.csv`,
`context.csv` and four PNG figures. Context reports mean prices/environmental
measurements and their observed-hour counts by cluster; it is descriptive, not causal. Re-running replaces this example snapshot. Read the
[method details](mothods/clustering/README.md) for score definitions and limitations.

To redraw the figures without refitting:

```bash
python mothods/clustering/figures.py
```

This still requires the local processed binding matrix and intervals.

## Tests

The small regression tests run without the raw datasets:

```bash
python -m unittest discover -v
```
