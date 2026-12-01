# Frequent itemsets

Apriori on the binding data, with chance tests and sensitivity checks. A basket is one market interval, an item is one
physical grid element that binds in it (`data/processed/binding_matrix.csv`). An hourly interval counts as four
quarter-hours, so every hour weighs the same.

## Scripts

Run from the repository root, for example `python mothods/frequent_itemsets/frequent_itemsets.py`. Each script writes
next to itself and replaces its old outputs. Run `frequent_itemsets.py` before `graph_clustering`, and
`report_tables.py` last.

| Script | What it does | Reads (data/processed) | Writes |
| --- | --- | --- | --- |
| `frequent_itemsets.py` | Apriori, support >= 0.005, sets of size 1-5; rules with confidence >= 0.5 | binding matrix, intervals | `itemsets.csv`, `rules.csv`, `apriori_counts.csv`, `apriori_counts.png`, `higher_order_sets.png` |
| `pair_null.py` | Chance test for frequent pairs: each element's series is shifted inside every calendar month, 200 times | binding matrix, intervals | `pair_null.csv`, `pair_null_summary.csv` |
| `zone_state_rules.py` | Rules "element binds -> zone is in its top or bottom 20% relative to the 12-zone average", with a 200-shift chance test and a sign check against PTDFs | binding matrix, intervals, `jao.csv`, `prices.csv` | `zone_state_rules.csv`, `zone_state_summary.csv`, `zone_state_null_counts.csv`, `wrong_sign_large.csv` |
| `alone_share.py` | How often each frequent element binds with no other physical element binding | binding matrix, intervals | `alone_share.csv` |
| `support_sensitivity.py` | Sets, pairs and zone-state rules at supports 0.002, 0.005, 0.01 and 0.02 | binding matrix, intervals, `prices.csv` | `support_sensitivity.csv` |
| `threshold_sensitivity.py` | Binding elements per interval at seven shadow-price cutoffs from 0 to 10 EUR/MW | `jao.csv`, intervals | `threshold_sensitivity.csv` |
| `report_tables.py` | Builds the report's tables and numbers from the CSVs above; mines nothing again | the CSVs above, binding matrix, intervals, `prices.csv` | `report_tables/report_numbers.csv`, `report_tables/table1_alone_pairs.csv`, `table3_sizes.csv`, `table6_zones.csv`, `table7_rules.csv`, `table8_pairs.csv` |
| `null_tests.py` | Helpers for the chance tests (15-minute grid, month blocks, circular shifts, time-weighted quantile); not run on its own | - | - |

`report_numbers.csv` lists every number the report takes from this folder and the file it comes from.

## Results

| | |
| --- | --- |
| Frequent sets | 4,359: 107 single elements, 750 pairs, 1,499 of size three, 1,428 of size four, 575 of size five; 4,572 rules |
| Pairs beating 200 shifted copies | 90 of 750 frequent pairs; 33 of the 138 pairs with lift >= 2 (about 0.7 expected by chance) |
| Zone-state rules | 1,080 candidates, 105 pass the support, confidence and lift cutoffs, 89 beat every shifted copy |
| Largest basket | 15 elements with the 1e-6 cutoff, 66 without it |

## Limits

A shifted copy keeps each element's binding share, run lengths and monthly level, but breaks the alignment between
elements. Beating it means the co-binding is unlikely to be chance timing; it does not show a physical link. Zone states
are relative to each zone's own price distribution. Graph communities built from these pairs are in
`mothods/graph_clustering`.
