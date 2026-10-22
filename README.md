# Nordic electricity congestion

Preprocessing and k-means clustering for the DTU Computational Tools for Data
Science project. The analysis covers **30 October 2024–30 September 2026** across
the 12 Nordic bidding zones.

The project asks which transmission constraints contribute to zonal price
differences and which recurring binding patterns describe congestion regimes.
The current code prepares JAO/ENTSO-E data and clusters hours by their binding
patterns. Price attribution is checked during preprocessing; itemset mining,
graph clustering and battery/event studies are not implemented here.

## Example results

The included run selected **2 clusters** from 2–8 candidates using the lowest
Davies–Bouldin score:

| Cluster | Share of hours | Average binding elements |
| --- | ---: | ---: |
| 1 | 83.5% | 7.6 |
| 2 | 16.5% | 48.3 |

![Cluster occurrence and monthly shares](mothods/clustering/cluster_timeline.png)

These are exploratory groups, not established physical regimes. The shift near
the October 2025 market-resolution change needs investigation before making
claims about seasonal recurrence or causes. The PCA projection is only a display
of clusters fitted in the full feature space.

More figures: [scores](mothods/clustering/cluster_scores.png),
[PCA projection](mothods/clustering/cluster_projection.png),
[element profiles](mothods/clustering/cluster_profiles.png).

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
element names and exclude monitoring entries. UTC alignment was checked against
ENTSO-E prices; the example run has median reconstruction RMSE of 0.177 EUR/MWh,
with larger residuals remaining.

Missing environmental measurements remain missing. Hourly means require complete
observations; weekly storage is held forward for at most seven days. Unreported
wind/solar types are not assumed zero. Load, wind and solar are MW; stored energy
is MWh; prices are EUR/MWh. The September 2025 transition day has 30 timestamps;
ordinary days have 24 or 96.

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

Results are saved beside the script as `clusters.csv`, `scores.csv`, `summary.csv`
and four PNG figures. Re-running replaces this example snapshot. Read the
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
