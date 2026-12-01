# Congestion clustering

Run from the `nordic_congestion` project folder:

```powershell
.\.venv\Scripts\python.exe mothods\clustering\clustering.py
```

This uses **k-means**, one of the Week 6 methods, on physical-element binding
patterns. It groups **hours**, not grid elements. Inputs are
`data/processed/binding_matrix.csv` and `intervals.csv`; neither is changed.

Each input feature is the fraction of an hour during which an element binds.
Interval duration weights combine hourly and quarter-hourly observations without
giving the later period four times the influence. Zero-binding hours remain.
Constant columns are removed. All remaining features have the same 0–1 scale;
they are not standardized, avoiding amplification of rare binding elements.

K-means uses Euclidean distances, 10 initializations and random seed 42. It fits
2–8 clusters and selects the **lowest Davies–Bouldin index**. A silhouette score
on a reproducible sample of up to 2,000 hours provides a second diagnostic:
lower Davies–Bouldin and higher silhouette generally indicate better separation.
Cluster numbers run from the smallest to largest average number of binding
elements. IDs are labels, not rankings of prices or severity.

Four result CSV files are written, beside the script:

| File | Contents |
| --- | --- |
| `clusters.csv` | Each UTC hour's cluster and average number of binding elements |
| `scores.csv` | Davies–Bouldin, silhouette and inertia for each tested k |
| `summary.csv` | Cluster hours, percentage of time, average binding count and five most common elements |
| `context.csv` | Mean prices/environmental values, available hours and total hours per cluster |

The percentages beside top elements are their average fraction of time binding
within the cluster. Average binding counts can be fractional after hourly
aggregation. Prices and environmental measurements are not used to choose
clusters; they can later help interpret them without excluding hours with missing
environmental data.

This is an exploratory baseline. Internal scores alone do not establish physical
regimes, causality, seasonal recurrence or stability. In particular, check the
two winters and alternative initializations before making research claims.

Four PNG figures are saved beside the results: `cluster_scores.png`,
`cluster_projection.png`, `cluster_timeline.png`, and `cluster_profiles.png`.
They are generated automatically after clustering. To recreate only the figures
without refitting the model, run:

```powershell
.\.venv\Scripts\python.exe mothods\clustering\figures.py
```

The PCA scatter is a two-dimensional projection, not the space used to fit
k-means. The profile heatmap shows the 12 elements with the largest difference
in average binding fraction between clusters. Monthly percentages use observed
hours; the first project month is partial.

The binding matrix leaves out absolute shadow prices <= 1e-6 EUR/MW, which are
numerical noise. The run chooses k=7 within 2-8, with silhouette 0.049; separation is
weak and the choice is not proof of an optimal regime count. The context table
does not impute missing values and its means have feature-specific coverage.

Cluster 7 is the SwePol–Baltic Cable–Snitt 2 pattern (SwePol SE4→PL, Baltic Cable
SE4→DE, Snitt 2 SE2→SE3). It covers 72.7% of winter 1 hours (Dec 2024–Feb 2025) and
0.2% of winter 2 hours (Dec 2025–Feb 2026). Within the cluster the three bind 84%, 77%
and 48% of the time; all three bind in the same hour in 25% of winter 1 hours.
