# When the communities matter for prices

This is the minimal workflow for the report subsection with that title. It
follows the existing Louvain communities over time and adds their members'
contributions to the **SE3 minus SE2** electricity price difference. It does not
fit another clustering model or depend on the earlier exploratory notebooks.

## Run

From the repository root, with the project's dependencies installed:

```bash
git lfs pull
python mothods/community_prices/community_prices.py
```

This uses the five existing processed CSVs (`jao`, `binding_matrix`, `intervals`,
`prices`, `environment`) and `mothods/graph_clustering/nodes.csv`. The input
hashes are pinned to
[phase1-rerun 244fa4d](https://github.com/nico386d/CTDS_nordic_congestion/tree/244fa4de17956afcd6ecd2024c93798e083224b9),
so Community 2 and Community 4 mean exactly the groups used in the report.
If inputs change, review the community membership and findings before updating
`inputs/provenance.json`; do not just remove the checks.

Optional paths: `--data-dir PATH` and `--output-dir PATH`. The script writes only
to the output directory (default: `results/`) and leaves the inputs unchanged.
It uses pandas, NumPy and Matplotlib from the existing requirements; Python 3.12
is the project's documented environment.

## What the script calculates

1. **Activity:** the fraction of a community's members recorded as binding in
   each market interval. A member binds if any of its physical constraint rows
   has `abs(shadowPrice) > 1e-6`. An activity of 0.2 in a ten-member group means
   two active members on average, not that the whole group binds together.
2. **Price contribution:** for every JAO row, calculate
   `-shadowPrice * (ptdf_SE3 - ptdf_SE2)`, then sum its rows by member and
   community. Positive values contribute to SE3 being more expensive than SE2;
   negative values offset that difference. All rule types and all retained
   shadow prices enter the total, including tiny and negative values.
3. **Time summaries:** weight each interval by its duration (one hour or
   15 minutes), then average over every hour in the stated period, including
   hours with no recorded contribution. Dates are UTC and end dates are
   exclusive. The graph omits the partial month of October 2024.
4. **Checks:** reconstruct the observed SE3–SE2 price difference to within
   EUR 0.01/MWh at every native interval; rebuild the selected members' binding
   signals; and check the two winters' Snitt 2 signals against source records
   that retain zero shadow prices. Wind and load means provide context only.

The price calculation is an accounting of the observed auction. It does not
estimate savings from expanding a line. Louvain membership describes shared
recorded activity, not proof of a common physical bottleneck or cause.

## Results used in the report

| Period | Finding |
| --- | --- |
| Sep–Oct 2025 | Community 2 contributed **EUR 26.51/MWh** to the **EUR 38.88/MWh** average SE3–SE2 gap. CL7, CL1 and CL3 accounted for almost all of its contribution. |
| Dec 2024–Feb 2025 vs Dec 2025–Feb 2026 | Community 4's contribution fell from **EUR 25.33 to 3.22/MWh**. Snitt 2's recorded binding share fell from **60.8% to 14.9%**. |

Community 2 contains 12 members and Community 4 contains 10. Full source IDs,
plain-language names and identification caveats are in `results/members.csv`.
The communities can be active at the same time. The September–October episode
was selected after exploring the data; it is not a test of recurring seasonality.

![Community activity and contributions to the Swedish price difference](results/community_activity_and_prices.png)

### Output files

- `periods.csv`: group activity and price contribution for the three report periods.
- `period_members.csv`: the individual members behind those group averages.
- `members.csv`: who is in each selected group and what its labels mean.
- `monthly.csv`: exact monthly values plotted in the figure.
- `community_activity_and_prices.png` / `.svg`: the report figure.
- `winter_checks.csv`: Snitt 2 coverage/binding checks and northern wind/load means.
- `validation.json`: input and calculation checks.
- `hourly.csv`: dated hourly activity and contributions; generated locally, not committed.

## Sources and interpretation limits

The main data and Louvain assignments are already in this branch. The compact
`inputs/snitt2_winter_source.csv.gz` preserves 10,800 original observations from
the team's JAO `branch_ram.csv` extract, including zero shadow prices. It avoids
requiring the earlier multi-gigabyte archive or private local pickle files.
`inputs/provenance.json` records the selection, identifiers and checksums. This
is an archived extract, not a fresh download or an independent dataset. It can
be opened with `pandas.read_csv` directly.

The processed JAO table alone cannot distinguish every unreported shadow price
from zero activity. For Snitt 2, the separate source check confirms numeric
observations throughout both winters. Group-level activity still follows the
recorded rules: a changed auction rule can change that signal.

Northern wind generation averaged 4.01 GW in the first winter and 2.70 GW in the
second. [Svenska kraftnät's winter review, page 19](https://www.svk.se/49aa58/siteassets/om-oss/rapporter/2026/kraftbalansen-pa-den-svenska-elmarknaden-rapport-var-2026.pdf)
and [Fingrid's Aurora Line announcement](https://www.fingrid.fi/en/news/news/2025/aurora-line-power-transmission-connection-to-be-commissioned-on-november-13/)
provide context on Finnish transfers. The review uses a different winter window.
These observations suggest possible explanations; this script does not establish
why Snitt 2's contribution fell or why CL7/CL1/CL3 mattered more in autumn.
The price-reconstruction check here applies only to SE3–SE2, not all Nordic pairs.
