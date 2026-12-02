# Nordic congestion project (DTU 02807)

## Project
Team project for DTU 02807 Computational Tools for Data Science. Deadline 4 Dec 2026. Report limit 11,000 characters.
Question: What creates Nordic zonal price spreads, and can it be seen coming?
- Phase 1, Explain (done): price reconstruction from JAO shadow prices and PTDFs, per-element price attribution, then Apriori, Louvain and k-means on binding patterns.
- Phase 2, Anticipate (in progress):
  - Step 4: answer key of expensive congestion events per Louvain group.
  - Step 5: collect information known before the day-ahead auction.
  - Step 6: compare event and non-event hours.
  - Step 7: a random forest as the main model, with logistic regression and a month-only model as baselines. Fit on year 1 (2024-10-30 to 2025-09-30) and tested on year 2 (2025-10-01 to 2026-09-30). Done and frozen on 24 Nov 2026 (mothods/predict, v2; the headline verdict uses the week-shuffle chance test). Make no further changes to its labels, inputs or models.
  - Stretch goals: step 8, congestion cost in euros; step 9, change-point detection (PELT, ruptures) on group activity.
- Course methods: Apriori, Louvain and k-means are in-class. The random forest (main model) and logistic regression (baseline) are out-of-class and must be labelled as such; change-point detection is stretch goal 9 and not implemented. Price reconstruction is a foundation, not a counted method.

## Domain terms
- Flow-based market coupling: Nordic first delivery 30 Oct 2024. The day-ahead auction runs at noon CET on D-1 and maximises welfare subject to grid constraints.
- CNEC: a grid element (line, transformer or corridor) monitored under a contingency. JAO has one row per CNEC per market interval.
- Shadow price (EUR/MW): the value to the whole market of 1 MW more capacity on a binding CNEC. It is zero when the CNEC isn't binding, and it is per CNEC, not per zone.
- PTDF: the share of a zone's net position that flows over a CNEC. Zone price = reference price − sum(PTDF × shadow price).
- RAM: remaining available margin per CNEC, published in the flow-based domain before the auction. It can be used as a predictor.
- element_id = "TSO|resolved element name" (built in main.py). Groups are the Louvain communities in mothods/graph_clustering/nodes.csv.
- The SwePol–Baltic Cable–Snitt 2 pattern, a k-means cluster (SwePol SE4→PL, Baltic Cable SE4→DE and Snitt 2 SE2→SE3), covered about 73% of Dec 2024–Feb 2025 hours but about 0.2% of Dec 2025–Feb 2026 hours. Within this pattern the three bind 84%, 77% and 48% of the time; all three bind in the same hour in 25% of winter 1 hours. Expect the two winters to differ.

## Repo conventions
- The folder name `mothods` is intentional.
- Each method lives in mothods/<name>/<name>.py and saves its CSVs and PNGs beside the script, with a short README.md.
- Data files (data/processed/*.csv, via Git LFS):
  - jao.csv holds only rows with a nonzero shadow price.
  - binding_matrix.csv is a boolean table of intervals × physical elements.
  - intervals.csv has duration_hours for every interval.
  - prices.csv is at native resolution.
  - environment.csv holds hourly ACTUAL load, wind and solar, plus reservoirs.
- Timestamps are UTC. Intervals are hourly before the autumn 2025 switch to 15 minutes and quarter-hourly after. Always weight by duration_hours so each hour counts equally.
- Physical binding means is_physical and |shadowPrice| > 1e-6 (BINDING_THRESHOLD in main.py). Price reconstruction uses all nonzero values.
- Missing data stays missing. Never interpolate or fill with zero.
- Raw downloads (data/jao, data/entsoe) are gitignored and not on this machine. Never commit data or credentials, and never print API tokens.
- Python 3.12, dependencies in requirements.txt, virtual environment in .venv. Tests live in tests/ (command: python -m unittest discover -v, run from the repo root). Add a small synthetic test for any new logic.

## Anticipate phase rules (no leakage)
- Prediction inputs must be known before the noon D-1 auction. Allowed:
  - ENTSO-E day-ahead load forecasts and day-ahead wind/solar forecasts for the 12 Nordic zones only. DE_LU and PL forecasts are out of scope.
  - reservoir levels, lagged to when they were published
  - RAM per CNEC from the flow-based domain
  - calendar features (hour, weekday)
- Export-driven groups have no neighbour-side inputs; report this as a limitation.
- Never use as inputs: shadow prices, Flow_FB (expected flow from the auction result), any day-ahead prices (Nordic, DE or PL), or actual load, wind or solar.
- ENTSO-E's deadline for the day-ahead wind/solar forecast is 18:00 Brussels time on D-1, after the auction. Treat it as a proxy and say so in outputs.
- Fit thresholds and scalers for step 7 on the training window (year 1) only.
- Statistical tests: compare within the same month, use a circular-week shift (permutation) test, and apply a Benjamini–Hochberg correction across groups.

## Working style
- Work on the current branch. Commit with clear messages. Don't push unless asked.
- Don't modify existing methods or their outputs.
- Environment: Windows, PowerShell.
- Explain in plain language, flag assumptions, and end each task with a short summary of what changed and what the checks showed.
