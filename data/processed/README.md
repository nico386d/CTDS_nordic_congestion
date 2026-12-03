# Processed data

This is the full list of processed files. Every CSV here is stored with Git LFS (`git lfs pull` if a file is a small text
pointer). Timestamps are UTC. The window is 30 October 2024 to 30 September 2026. Market intervals are hourly, then
quarter-hourly from 2025-09-30 22:00 UTC, so weight by `duration_hours` from `intervals.csv`. Missing values stay
missing.

## Files in the repository

| File | Written by | What it is | Columns |
| --- | --- | --- | --- |
| `jao.csv` | `main.py` | Every JAO CNEC row with a nonzero shadow price (909,154 rows). Blank shadow prices are not zeros; they are left out. | `timestamp`, `shadowPrice`, `element_id` (`TSO\|resolved name`), `cneName`, `tso`, `substationFrom`, `substationTo`, `mrId`, `cnecName`, `cnecType`, `contName`, `is_physical`, `ptdf_<zone>` for the 12 zones |
| `intervals.csv` | `main.py` | One row per market interval (43,110). `missing_shadow_prices` counts blank shadow-price cells in the raw rows; it is not a count of missing intervals. | `timestamp`, `rows`, `missing_shadow_prices`, `binding_elements`, `duration_hours` |
| `binding_matrix.csv` | `main.py` | Intervals x 283 physical elements. True when any physical CNEC row of the element has absolute shadow price above 1e-6 EUR/MW. Several contingencies on one element count once. Columns are grid elements, not bidding zones. | `timestamp`, one column per `element_id` |
| `prices.csv` | `main.py` | Day-ahead prices, EUR/MWh, at native resolution. | `timestamp`, `DK1` ... `SE4` |
| `environment.csv` | `main.py` | Hourly actual load, wind and solar (MW), averaged over complete hours only, and weekly reservoir storage carried forward for at most 7 days. Hourly even after the switch to 15 minutes. Not a prediction input. | `timestamp`, `load_<zone>`, `wind_<zone>`, `solar_<zone>`, `reservoir_NO`, `reservoir_SE` |
| `inputs.csv` | `mothods/inputs/inputs.py` | Hourly inputs known before the auction, for step 7 (16,824 rows, 123 inputs). See [mothods/inputs/README.md](../../mothods/inputs/README.md). | `timestamp`, `load_fc_<zone>`, `wind_fc_<zone>`, `solar_fc_<zone>`, `residual_fc_<zone>`, `reservoir_NO_lag7d`, `reservoir_SE_lag7d`, `hour_local`, `weekday_local`, `month_local`, `ram_ratio_<element>`, `ram_min_ratio_group_<group>` |
| `louvain_element_communities.csv` | `not used/week7_louvain_communities.ipynb` | A separate Louvain run (Jaccard-weighted, all 284 binding elements, 13 groups). Element names predate the encoding fix in `main.py`. Not used by any script, by the walkthrough notebook or by Phase 2. The project's groups are in `mothods/graph_clustering/nodes.csv`. | `element_key`, `community`, `binding_hours`, `co_binding_degree`, `operator` |
| `louvain_interval_features.csv` | `not used/week7_louvain_communities.ipynb` | Per interval, how many members of each of those 13 groups bind. Not used elsewhere. | `timestamp`, `community_<n>_binding_count` for n = 1 to 13 |
| `active_constraints.csv` | origin unknown (see below) | One row per binding JAO constraint, branches (263,414) and allocation constraints (50,878). `delta_<zone>` is that row's price contribution, `-PTDF x shadow price`, in EUR/MWh. Read only by the week7 notebook. | `timestamp`, `element_key`, `constraint_name`, `constraint_type`, `shadow_price`, `delta_<zone>` |
| `binding_matrix_zone_pairs.csv` | origin unknown | Intervals x 55 directed JAO zone pairs (such as `DK1 -> DK1_CO`). True if a binding branch row with that pair exists. A zone pair is broader than an element. Not read by any code. | `timestamp`, one column per zone pair |
| `price_reconstruction_check.csv` | origin unknown | Per-interval reconstruction residuals. Its reference price is not the one in `mothods/price_decomposition` (use that one). Residuals outside DK1 stay below 0.01 EUR/MWh in 99.99% of intervals; two NO4 intervals exceed 0.10; DK1 reaches 424.62. Not read by any code. | `timestamp`, `reference_price`, `binding_elements`, `max_abs_residual_ex_dk1`, `residual_<zone>` |
| `environment_coverage.csv` | origin unknown | Availability and longest missing run for each of the 38 `environment.csv` variables. Not read by any code. | `variable`, `available_hours`, `missing_hours`, `coverage_fraction`, `longest_missing_run_hours`, `first_available_utc`, `last_available_utc` |

`<zone>` is one of the 12 Nordic bidding zones: DK1, DK2, FI, NO1-NO5, SE1-SE4.

**Origin of the four files marked "origin unknown".** They were added in commit a4b8df1 (11 November 2026), together
with the week7 notebook and the two `louvain_*` files. That commit's README named `build_processed_attribution.py` and
`methods/week 7/compare_element_zone_graphs.ipynb` as their producers, but neither file has ever been in this repository,
so they cannot be rebuilt from it. The descriptions above come from the files' own columns and values.

## Files that scripts write but that are not in the repository

| File | Written by | What it is |
| --- | --- | --- |
| `daily_coverage.csv` | `main.py` | One row per UTC day: number of intervals, first and last timestamp, median binding elements. Not committed. |
| `ram.csv`, `fmax.csv`, `jao_extra.csv` | `extract_ram.py` | RAM, an Fmax-like limit and extra PTDF columns from the raw JAO files. Not committed. See [data/README.md](../README.md#how-to-run-extract_rampy). `inputs.py` reads `ram.csv`. |
