# Nordic electricity congestion

Code for a team project in DTU 02807 *Computational Tools for Data Science*. It looks at the Nordic day-ahead
electricity market from 30 October 2024 to 30 September 2026 and asks:

> What creates zonal price spreads between the 12 Nordic bidding zones, and can it be seen coming?

Since 30 October 2024 the Nordic market clears with flow-based market coupling. The day-ahead auction maximises welfare
subject to limits on many grid elements (CNECs). When an element is binding it has a shadow price, and that price
shows up in the zone prices through the PTDFs. The project rebuilds the zone prices from the published shadow prices
and PTDFs, finds which elements bind together, and then tests whether expensive congestion can be predicted from
information published before the auction.

![Project overview](docs/pipeline.png)

## Status

**Phase 1, explain: done.**

| Step | Method | Folder |
| --- | --- | --- |
| Preprocessing | Clean the JAO and ENTSO-E files into the processed tables | `main.py` |
| Price attribution | Rebuild each zone price from PTDF x shadow price and see which elements contribute | `mothods/price_decomposition` |
| Frequent itemsets | Apriori on "which elements bind in the same interval", with chance tests | `mothods/frequent_itemsets` |
| Communities | Louvain on the graph of frequent pairs, weighted by lift | `mothods/graph_clustering` |
| Hour clustering | k-means on the share of each hour that each element binds | `mothods/clustering` |
| Community prices | How much two Louvain groups add to the SE3-SE2 price difference, and how that changes | `mothods/community_prices` |

**Phase 2, anticipate: steps 4, 5 and 7 done. Step 7 was frozen on 24 November 2026.**

| Step | What | Folder |
| --- | --- | --- |
| 4. Answer key | Marks expensive congestion events per Louvain group | `mothods/answer_key` |
| 5. Inputs | Forecasts, lagged reservoirs, RAM per element and calendar, all known before the auction | `extract_ram.py`, `mothods/inputs` |
| 7. Model | Random forest, with logistic regression and a month-only model as baselines; fit on year 1, tested on year 2 | `mothods/predict` |

Logistic regression and the random forest are out-of-class methods. Each method folder has a README with its inputs,
outputs and limits.

## Main results

| Method | Result |
| --- | --- |
| Price reconstruction | PTDF x shadow price explains 96.6% of the price differences between zones (DK1 about 77%, every other zone above 99%); median RMSE 0.18 EUR/MWh |
| Apriori, support >= 0.005, sizes 1-5 | 4,359 frequent sets (575 of size five) and 4,572 rules |
| Louvain, pair lift >= 2 | 8 groups of 15, 12, 11, 10, 9, 6, 4 and 3 elements plus 37 single elements, modularity 0.638 |
| K-means, k = 2-8 tested | k = 7 chosen by the Davies-Bouldin index, silhouette 0.049, so the separation is weak |
| Community prices | Community 2 gave EUR 26.51 of the EUR 38.88/MWh SE3-SE2 gap in Sep-Oct 2025; Community 4 fell from EUR 25.33 to 3.22/MWh between the two winters |
| Prediction, week-shuffle chance test | 2 of 11 groups predictable (21, 42), 3 seasonal only (4, 5, 23), 6 not predictable; none of the multi-element groups is predictable |

A physical element counts as binding when its absolute shadow price is above 1e-6 EUR/MW. Without that cutoff, tiny
numerical values put up to 66 elements in one interval; with it the largest is 15
(`mothods/frequent_itemsets/threshold_sensitivity.csv`). Price reconstruction does not use the cutoff and keeps every
nonzero value. Louvain communities are inferred from the market, not the physical grid, and members of a community need
not bind at the same time.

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

More figures: [answer key events per month](mothods/answer_key/events_by_month.png),
[community prices](mothods/community_prices/results/community_activity_and_prices.png),
[prediction ROC-AUC](mothods/predict/roc_auc.png),
[price attribution](mothods/price_decomposition/price_attribution.png),
[Apriori counts](mothods/frequent_itemsets/apriori_counts.png),
[community sizes](mothods/graph_clustering/community_sizes.png),
[k-means scores](mothods/clustering/cluster_scores.png),
[k-means profiles](mothods/clustering/cluster_profiles.png),
[PCA projection](mothods/clustering/cluster_projection.png).

## How to run it

Python 3.12 and [Git LFS](https://git-lfs.com/) are needed. From the repository root, in PowerShell:

```powershell
git lfs install
git lfs pull
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate` instead. `git lfs pull` fetches the processed CSVs; without
it they are small text pointers.

### The walkthrough notebook

```powershell
jupyter lab nordic_congestion_walkthrough.ipynb
```

The notebook goes through every method on the processed data and ends by comparing each number with the report. With
`RECOMPUTE = False` (the default, set in its first code cell) it loads the saved results of the slow steps and runs in
about a minute. With `RECOMPUTE = True` it redoes those steps in a temporary folder and compares them with the saved
files, which takes about 1.5 minutes more. It never writes into `mothods/`, and it never runs `predict.py`.

### Re-running a method

Each script writes its CSVs and PNGs next to itself and replaces the old ones. The commands, inputs and run times are in
the method READMEs. The Phase 1 core runs in order with:

```powershell
python mothods/run_methods.py
```

Raw JAO and ENTSO-E files are only needed to redo the preprocessing (`python main.py`) or the RAM extraction
(`python extract_ram.py`). [data/README.md](data/README.md) describes the raw layout, and
[data/processed/README.md](data/processed/README.md) lists every processed file and which script writes it.

To redraw the overview figure: `python docs/make_pipeline.py`.

### Tests

The tests live in `tests/`. They use small synthetic data and do not need the raw files. Run them from the repository root:

```powershell
python -m unittest discover -v
```

## Rules for the prediction step

Anything used to predict an event must be known before the noon auction on the day before. Allowed: day-ahead load,
wind and solar forecasts for the 12 Nordic zones (not Germany or Poland), reservoir levels lagged to when they were
published, RAM per element, and hour and weekday. Never allowed: shadow prices, expected flows from the auction result
(Flow_FB), any day-ahead price, or actual load, wind and solar. The ENTSO-E wind and solar forecast deadline is 18:00
Brussels time, after the auction, so those forecasts are a proxy. Scalers and thresholds are fitted on year 1 only.

## Layout

```text
nordic_congestion_walkthrough.ipynb   walkthrough of every method, checked against the report
main.py                               preprocessing, raw data -> data/processed
extract_ram.py                        RAM, Fmax and extra PTDFs from the raw JAO files
update_entsoe_jao.py                  downloads day-ahead forecasts and exports JAO RAM records (needs an ENTSO-E key in .env)
data/                                 raw data layout (README) and processed CSVs (Git LFS)
docs/                                 overview figure and the script that draws it
mothods/common.py                     shared loading of the binding matrix and a weighted median
mothods/run_methods.py                runs the four core Phase 1 methods
mothods/<method>/                     script, output CSVs and PNGs, README
methods/                              an earlier, separate Louvain notebook (week 7); not used by the rest of the project
tests/                                unit tests (python -m unittest discover -v, run from the root)
```

The folder name `mothods` is spelled that way on purpose.
