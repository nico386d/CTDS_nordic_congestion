# Frequent itemsets (Week 5)

From the project root: `python mothods/frequent_itemsets/frequent_itemsets.py`.

This is Apriori, using the lecture's join/prune rule: every subset of a frequent
set must also be frequent. It searches sizes 1–5 at minimum support **0.005**.
Intervals are baskets and physical elements are items. Each complete hour has
equal weight: hourly rows count as four quarter-hour units, quarter-hourly rows
as one. Empty baskets remain in the denominator. Co-occurrence is simultaneous
within a market interval; it does not merge unrelated quarter-hours into a basket.

Bitsets accelerate counting, while candidate generation and subset pruning are
Apriori. `apriori_counts.csv` records the candidates actually counted at each
level and how many were frequent. The course's eight-basket example and a
brute-force comparison are in `test_methods.py`.

Outputs beside the script:

- `itemsets.csv`: names encoded as a JSON list inside the CSV cell, size,
  co-binding hours, support, joint lift and cross-TSO flag.
- `rules.csv`: rules with one consequent and confidence at least 0.5, including
  support, confidence and the Week 5 association-rule lift.
- `apriori_counts.csv`, `apriori_counts.png`: algorithm counts.
- `higher_order_sets.png`: strongest sets within the largest mined size (at least 3); set IDs refer to itemsets.csv.
- `threshold_sensitivity.csv`: binding counts at different shadow-price cutoffs,
  written by `threshold_sensitivity.py`.

Definitions, with time-weighted support:

```text
support(S) = hours all elements of S bind / all observed hours
confidence(A -> b) = support(A union {b}) / support(A)
rule lift(A -> b) = confidence(A -> b) / support({b})
joint lift(S) = support(S) / product(support({i}) for i in S)
```

Pair joint lift equals ordinary pair association-rule lift. For 3+ items, joint
lift against independent singleton events differs from the lift of a particular
association rule. Compare it within the same set size and inspect support;
neither kind of lift establishes causality or physical grid connections.

The material-binding matrix excludes absolute shadow prices <= 1e-6 EUR/MWh.
Published values around 1e-9 had inflated the earlier zero-threshold clustering.
Price reconstruction still uses every published nonzero value. The sensitivity
CSV exposes this distinction. The cutoff, support and maximum size are visible
constants in the source; this run makes no completeness claim for size 6+ sets.

Current frequent counts by size: 107 singletons, 750 pairs, 1,499 triples,
1,428 groups of four and 575 groups of five. These include 574 cross-TSO groups
of five. Cross-TSO co-occurrence alone does not establish a physical connection.

## Chance tests, zone-state rules and alone-share

These scripts only add files. They do not change `itemsets.csv`, `rules.csv` or the Louvain and answer-key inputs
built from them. Run from the project root:

```text
python mothods/frequent_itemsets/pair_null.py          # do frequent pairs beat chance?       (about 75 s)
python mothods/frequent_itemsets/zone_state_rules.py   # constraint -> zone state rules       (about 45 s)
python mothods/frequent_itemsets/alone_share.py        # how often an element binds alone
python mothods/frequent_itemsets/support_sensitivity.py  # results at four support cutoffs
python -m unittest test_itemset_null -v
```

Support of a rule is the slide definition applied to a union: support({c, s}) is the share of baskets that contain both items.
Baskets are weighted by time. An hourly interval is four identical quarter-hour baskets, so a plain average over those 67,296
baskets equals the hours-based support above. `null_tests.py` holds the shared grid, quantile and shifting helpers.

- `pair_null.py` (Bonferroni's principle for pairs): every constraint's binding series gets its own random circular shift inside
  each calendar month (at least 5 days) and the pair counts are redone, 200 times. A pair beats the null if its count is
  higher than in every copy (p <= 1/201). `pair_null_summary.csv` gives, for all frequent pairs, lift >= 2 and lift >= 5, how
  many beat the null and how many chance alone would let through (pairs / 201). Seed 42.
- `zone_state_rules.py`: a zone is `high` in its own top 20% of time and `low` in its bottom 20% of its price minus the 12-zone
  average, so every state is true for 20% of time and lift is five times confidence. A rule needs support(c) >= 0.01,
  support({c, s}) >= 0.005, confidence >= 0.5 and lift >= 2. The 1,080 candidates are counted directly with one matrix product
  (Apriori adds nothing for single-constraint rules). The zone-state series is shifted against the constraints by at least 30 days,
  200 times; a rule is distinguished (`beats_null`) if its lift is higher than in every copy. The direction check compares the
  sign of the PTDF price effect with high/low. Outputs: `zone_state_rules.csv`, `zone_state_summary.csv` (every number used in
  the report), `zone_state_null_counts.csv`, `wrong_sign_large.csv` (distinguished rules whose effect is at least 3 EUR/MWh with the
  wrong sign). Many distinguished rules share a constraint, so count constraints (`distinct_constraints_beating_null`), not rules.
- `alone_share.py`: for each frequent element, the share of its binding hours with no other physical element binding.
- `support_sensitivity.py`: sets, pairs, rules and the shifted-null count at minimum supports 0.002, 0.005, 0.01 and 0.02 (rules
  need antecedent support of twice that).

These tests show association beyond chance, not cause.
