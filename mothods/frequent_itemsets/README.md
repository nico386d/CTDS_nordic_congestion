# Frequent itemsets (Week 5)

Run [frequent_itemsets.ipynb](frequent_itemsets.ipynb) from top to bottom.

This is Apriori, using the lecture's join/prune rule: every subset of a frequent
set must also be frequent. It searches sizes 1–5 at minimum support **0.005**.
Intervals are baskets and physical elements are items. Each complete hour has
equal weight: hourly rows count as four quarter-hour units, quarter-hourly rows
as one. Empty baskets remain in the denominator. Co-occurrence is simultaneous
within a market interval; it does not merge unrelated quarter-hours into a basket.

Bitsets accelerate counting, while candidate generation and subset pruning are
Apriori. `apriori_counts.csv` records the candidates actually counted at each
level and how many were frequent. The course's eight-basket example and a
brute-force comparison are in `tests.ipynb` at the repository root.

Outputs beside the notebook:

- `itemsets.csv`: names encoded as a JSON list inside the CSV cell, size,
  co-binding hours, support, joint lift and cross-TSO flag.
- `rules.csv`: rules with one consequent and confidence at least 0.5, including
  support, confidence and the Week 5 association-rule lift.
- `apriori_counts.csv`, `apriori_counts.png`: algorithm counts.
- `higher_order_sets.png`: strongest sets within the largest mined size (at least 3); set IDs refer to itemsets.csv.
- `threshold_sensitivity.csv`: binding counts at different shadow-price cutoffs.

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
The sensitivity CSV shows binding counts across different cutoffs. The cutoff,
support and maximum size are visible constants in the notebook; this run makes
no completeness claim for size 6+ sets.

Current frequent counts by size: 108 singletons, 759 pairs, 1,499 triples,
1,413 groups of four and 569 groups of five. These include 568 cross-TSO groups
of five. Cross-TSO co-occurrence alone does not establish a physical connection.
