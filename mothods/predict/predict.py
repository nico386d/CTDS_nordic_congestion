"""Step 7: can information known before the auction predict expensive congestion events?
Run from the project: python mothods/predict/predict.py

Trains on year 1 and tests on year 2, one set of models per step 7 group. Logistic regression and random forest
(scikit-learn) are out-of-class methods. Writes results.csv, capacity_cuts.csv, importance.csv, two figures and
README.md beside this script."""
from pathlib import Path
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from main import OUTPUT

ANSWER_KEY = HERE.parent / "answer_key"
YEARS = {"y1": ("2024-10-30", "2025-10-01"), "y2": ("2025-10-01", "2026-10-01")}  # UTC, end exclusive
CUT_RATIO = .1  # A group's lowest RAM ratio below this marks a capacity-cut hour.
MAX_RAM_MISSING = .2  # RAM element columns missing more than this in year 1 are dropped.
BOOTSTRAPS = 200
SEED = 42
FOREST = dict(n_estimators=500, min_samples_leaf=20, class_weight="balanced", random_state=SEED, n_jobs=-1)
FAMILY_REPEATS, COLUMN_REPEATS = 5, 3
SHUFFLES = 20  # Forests refitted on shuffled year 1 labels, giving each group's chance level on year 2.
MISSING = "__missing"
FAMILIES = {"load": r"load_fc_\w+", "wind": r"wind_fc_\w+", "solar": r"solar_fc_\w+", "residual load": r"residual_fc_\w+",
            "reservoirs": r"reservoir_\w+_lag7d", "calendar": r"(hour|weekday|month)_local", "RAM": r"ram_(ratio_.+|min_ratio_group_\w+)"}
FORBIDDEN = re.compile(r"(?i)shadow|flowfb|flow_fb|price|actual|event|outage|sp_max|sp_sum|ptdf")
MODELS = [("month", "calendar month"), ("logistic", "A"), ("logistic", "B"), ("random forest", "A"), ("random forest", "B")]


def in_window(index, window):
    start, end = (pd.Timestamp(day, tz="UTC") for day in window)
    return (index >= start) & (index < end)


def family_of(column):
    base = column.removesuffix(MISSING)
    return next((name for name, pattern in FAMILIES.items() if re.fullmatch(pattern, base)), None)


def check_features(columns):
    """Leakage guard: every feature must belong to a family known before the auction, and none may name a forbidden
    source (shadow prices, flowFb, prices, actuals, the labels themselves or PTDFs)."""
    bad = [column for column in columns if family_of(column) is None or FORBIDDEN.search(column.removesuffix(MISSING))]
    if bad:
        raise ValueError(f"Features not known before the auction: {bad}")
    return list(columns)


def feature_sets(columns, group, members):
    """A: forecasts, reservoirs and calendar. B: A plus the group's own RAM columns."""
    base = [column for column in columns if family_of(column) not in (None, "RAM")]
    ram = [column for column in [f"ram_min_ratio_group_{group}"] + [f"ram_ratio_{element}" for element in members] if column in columns]
    return {"A": check_features(base), "B": check_features(base + ram)}


def cut_hours(ram_min_ratio, outage, cut_ratio=CUT_RATIO):
    """Capacity-cut hours: the group's lowest RAM ratio is below the cutoff, or the answer key flags an outage.
    A missing RAM value is not treated as a cut."""
    return ram_min_ratio.lt(cut_ratio) | outage.eq(1)


def prepare(train, test, columns, max_ram_missing=MAX_RAM_MISSING):
    """Year 1 decides everything: drop RAM element columns missing more than max_ram_missing in year 1, fill gaps with
    year 1 medians, and add a 0/1 'was missing' column for every column with a year 1 gap."""
    keep = [column for column in columns
            if not (column.startswith("ram_ratio_") and train[column].isna().mean() > max_ram_missing) and train[column].notna().any()]
    medians = train[keep].median()
    flagged = [column for column in keep if train[column].isna().any()]

    def apply(frame):
        filled = frame[keep].fillna(medians)
        indicators = pd.DataFrame({column + MISSING: frame[column].isna().astype(float) for column in flagged}, index=frame.index)
        return pd.concat([filled, indicators], axis=1)

    return apply(train), apply(test), {"dropped": [column for column in columns if column not in keep], "flagged": flagged}


def month_baseline(train_month, train_y, test_month):
    """Year 1 event rate for each calendar month; the year 1 overall rate for a month year 1 lacks."""
    rates = train_y.groupby(train_month).mean()
    return test_month.map(rates).fillna(train_y.mean()).to_numpy(float)


def fit_logistic(train_x, train_y):
    scaler = StandardScaler().fit(train_x)
    model = LogisticRegression(max_iter=5000).fit(scaler.transform(train_x), train_y)
    return lambda x: model.predict_proba(scaler.transform(x))[:, 1]


def fit_forest(train_x, train_y):
    model = RandomForestClassifier(**FOREST).fit(train_x, train_y)
    return lambda x: model.predict_proba(x)[:, 1]


def scores(y, p):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return roc_auc_score(y, p), average_precision_score(y, p)


def day_blocks(index):
    days = np.asarray(index.tz_convert("UTC").normalize().asi8)
    _, codes = np.unique(days, return_inverse=True)
    return [np.flatnonzero(codes == code) for code in range(codes.max() + 1)]


def day_bootstrap(y, p, blocks, n=BOOTSTRAPS, seed=SEED):
    """95% intervals for ROC-AUC, PR-AUC and PR-AUC divided by the event rate, resampling whole days."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        rows = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        sample = y[rows]
        if sample.min() == sample.max():
            continue
        roc, pr = roc_auc_score(sample, p[rows]), average_precision_score(sample, p[rows])
        values.append((roc, pr, pr / sample.mean()))
    if not values:
        return [np.nan] * 6
    low, high = np.percentile(np.array(values), [2.5, 97.5], axis=0)
    return [low[0], high[0], low[1], high[1], low[2], high[2]]


def permutation_drop(predict, x, y, column_sets, repeats, seed=SEED):
    """Mean and spread of the fall in ROC-AUC when each set of columns is shuffled together across test hours."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, predict(x))
    rows = []
    for name, columns in column_sets.items():
        drops = []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[columns] = x[columns].to_numpy()[rng.permutation(len(x))]
            drops.append(base - roc_auc_score(y, predict(shuffled)))
        rows.append({"name": name, "roc_auc_drop": float(np.mean(drops)), "spread": float(np.std(drops))})
    return pd.DataFrame(rows)


def load_inputs(processed=OUTPUT, answer_key=ANSWER_KEY):
    inputs = pd.read_csv(Path(processed) / "inputs.csv", index_col="timestamp", parse_dates=["timestamp"])
    market = pd.read_csv(answer_key / "events_y1_market.csv", index_col="timestamp", parse_dates=["timestamp"])
    events = pd.read_csv(answer_key / "events_y1.csv", index_col="timestamp", parse_dates=["timestamp"])
    hourly = pd.read_csv(answer_key / "group_hourly.csv", usecols=["timestamp", "group", "outage"], parse_dates=["timestamp"], dtype={"group": str})
    outage = hourly.loc[hourly.outage.eq(1)].assign(flag=1).pivot_table(index="timestamp", columns="group", values="flag", aggfunc="max")
    outage = outage.reindex(index=inputs.index, columns=market.columns).fillna(0)  # A group-hour without a binding row is not an outage.
    groups = pd.read_csv(answer_key / "thresholds_y1.csv", dtype={"group": str})
    elements = pd.read_csv(answer_key / "element_thresholds_y1.csv", dtype={"group": str})
    chosen = groups.loc[groups.step7_group, "group"].tolist()
    members = {group: sorted(elements.loc[elements.qualifies & elements.group.eq(group), "element_id"]) for group in chosen}
    for frame in (market, events):
        if not frame.index.equals(inputs.index):
            raise ValueError("Labels and inputs must cover the same hours")
    return inputs, market, events, outage, members


def capacity_cut_table(inputs, market, events, outage, members):
    rows = []
    for group in members:
        ram_low = inputs[f"ram_min_ratio_group_{group}"].lt(CUT_RATIO)
        flagged = outage[group].eq(1)
        cut = ram_low | flagged
        for year, window in YEARS.items():
            hours = in_window(inputs.index, window)
            all_events = events[group].eq(1) & hours
            rows.append({"group": group, "year": year, "hours": int(hours.sum()), "cut_hours": int((cut & hours).sum()),
                         "ram_low_hours": int((ram_low & hours).sum()), "outage_flag_hours": int((flagged & hours).sum()),
                         "events_in_cut": int((all_events & cut).sum()),
                         "share_of_cut_hours_with_event": (all_events & cut).sum() / max((cut & hours).sum(), 1),
                         "events_in_year": int(all_events.sum()),
                         "share_of_year_events_in_cut": (all_events & cut).sum() / max(all_events.sum(), 1),
                         "events_in_ram_low_without_flag": int((all_events & ram_low & ~flagged).sum())})
    return pd.DataFrame(rows)


def run_group(group, inputs, market, outage, members):
    cut = cut_hours(inputs[f"ram_min_ratio_group_{group}"], outage[group])
    train_rows = in_window(inputs.index, YEARS["y1"]) & ~cut
    test_rows = in_window(inputs.index, YEARS["y2"]) & ~cut
    train_y, test_y = market.loc[train_rows, group].astype(int), market.loc[test_rows, group].astype(int)
    blocks = day_blocks(inputs.index[test_rows])
    sets = feature_sets(inputs.columns.tolist(), group, members[group])
    info = {"group": group, "train_hours": int(train_rows.sum()), "test_hours": int(test_rows.sum()),
            "y1_events": int(train_y.sum()), "y1_rate": train_y.mean(), "y2_events": int(test_y.sum()), "y2_rate": test_y.mean()}
    results, extras = [], {}
    for model, features in MODELS:
        if model == "month":
            p = month_baseline(inputs.loc[train_rows, "month_local"], train_y, inputs.loc[test_rows, "month_local"])
            n_features, dropped = 1, []
        else:
            train_x, test_x, notes = prepare(inputs.loc[train_rows], inputs.loc[test_rows], sets[features])
            check_features(train_x.columns)
            predict = (fit_logistic if model == "logistic" else fit_forest)(train_x, train_y)
            p = predict(test_x)
            n_features, dropped = train_x.shape[1], notes["dropped"]
            if model == "random forest" and features == "B":
                extras = {"predict": predict, "test_x": test_x, "train_x": train_x}
        roc, pr = scores(test_y.to_numpy(), p)
        intervals = day_bootstrap(test_y.to_numpy(), p, blocks) if not np.isnan(roc) else [np.nan] * 6
        results.append({**info, "model": model, "features": features, "n_features": n_features, "dropped_ram_columns": len(dropped),
                        "roc_auc": roc, "roc_low": intervals[0], "roc_high": intervals[1], "pr_auc": pr, "pr_low": intervals[2],
                        "pr_high": intervals[3], "pr_lift": pr / test_y.mean() if test_y.mean() else np.nan,
                        "lift_low": intervals[4], "lift_high": intervals[5]})
    # Sanity check: forests refitted on shuffled year 1 labels should score about 0.5 on year 2. Their spread shows how far
    # chance alone can move one group's ROC-AUC when its events come in a few multi-day episodes.
    null = []
    for seed in range(SHUFFLES):
        shuffled = pd.Series(np.random.default_rng(seed).permutation(train_y.to_numpy()), index=train_y.index)
        null.append(scores(test_y.to_numpy(), fit_forest(extras["train_x"], shuffled)(extras["test_x"]))[0])
    null = np.array(null)
    sanity = {"mean": np.nanmean(null), "p5": np.nanpercentile(null, 5), "p95": np.nanpercentile(null, 95)} if np.isfinite(null).any() else \
        {"mean": np.nan, "p5": np.nan, "p95": np.nan}
    results[-1].update({"null_mean": sanity["mean"], "null_p5": sanity["p5"], "null_p95": sanity["p95"]})
    importance = pd.DataFrame()
    if not np.isnan(results[-1]["roc_auc"]):
        x, y = extras["test_x"], test_y.to_numpy()
        families = {}
        for column in x.columns:
            families.setdefault(family_of(column), []).append(column)
        family = permutation_drop(extras["predict"], x, y, families, FAMILY_REPEATS).assign(level="family")
        single = permutation_drop(extras["predict"], x, y, {column: [column] for column in x.columns}, COLUMN_REPEATS).assign(level="column")
        single["family"] = single.name.map(family_of)
        family["family"] = family.name
        single["rank"] = single.roc_auc_drop.rank(ascending=False, method="first").astype(int)
        family["rank"] = family.roc_auc_drop.rank(ascending=False, method="first").astype(int)
        importance = pd.concat([family, single]).assign(group=group)
    return results, sanity, importance


PALETTE = {("month", "calendar month"): "#898781", ("logistic", "A"): "#eda100", ("logistic", "B"): "#eb6834",
           ("random forest", "A"): "#1baf7a", ("random forest", "B"): "#2a78d6"}


def plot_roc(results, path):
    groups = list(dict.fromkeys(results.group))
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(groups) + 1.8))
    offsets = np.linspace(-.28, .28, len(MODELS))
    for offset, (model, features) in zip(offsets, MODELS):
        part = results.loc[results.model.eq(model) & results.features.eq(features)].set_index("group").reindex(groups)
        y = np.arange(len(groups)) + offset
        color = PALETTE[(model, features)]
        ax.hlines(y, part.roc_low, part.roc_high, color=color, linewidth=1.2, alpha=.8)
        label = "month only" if model == "month" else f"{model}, features {features}"
        ax.plot(part.roc_auc, y, "o", color=color, markersize=6, label=label, markeredgecolor="white", markeredgewidth=.6)
    ax.axvline(.5, color="#c3c2b7", linewidth=1, zorder=0)
    ax.set_yticks(np.arange(len(groups)), [f"Group {group}" for group in groups])
    ax.invert_yaxis()
    ax.set_xlim(min(.3, np.floor(results[["roc_auc", "roc_low"]].min().min() * 20) / 20), 1)
    ax.set_xlabel("Year 2 ROC-AUC (95% interval from resampling whole days)", color="#52514e")
    ax.grid(axis="x", color="#e1e0d9", linewidth=.7)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, colors="#52514e")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=False, fontsize=8.5)
    ax.set_title("Predicting market congestion events in year 2, by group and model", loc="left", fontsize=12, pad=34)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_importance(importance, path):
    table = importance.loc[importance.level.eq("family")].pivot(index="group", columns="name", values="roc_auc_drop")
    table = table.reindex(index=sorted(table.index, key=int), columns=[name for name in FAMILIES if name in table.columns])
    cmap = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(table) + 1.6))
    shown = table.clip(lower=0)
    image = ax.imshow(shown.to_numpy(float), cmap=cmap, aspect="auto", vmin=0, vmax=max(float(shown.max().max()), .01))
    for (i, j), value in np.ndenumerate(table.to_numpy(float)):
        if np.isfinite(value):
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8, color="white" if shown.iat[i, j] > .6 * shown.max().max() else "#0b0b0b")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), [f"Group {group}" for group in table.index])
    ax.tick_params(length=0, colors="#52514e")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=.03, pad=.02, label="Fall in year 2 ROC-AUC")
    ax.set_title("What the random forest (features B) relies on: permutation importance by family", loc="left", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def verdict(row):
    """Forest B verdict: its ROC-AUC must beat the 95th percentile of the shuffled-label forests, and then the lower end
    of its interval decides between predictable (at least 0.7) and weakly predictable (above 0.5)."""
    if np.isnan(row.roc_auc):
        return "can't be judged (no year 2 events outside capacity-cut hours)"
    if row.roc_auc <= row.null_p95:
        return "not predictable" + (" (below chance: year 1 patterns reverse in year 2)" if row.roc_high < .5 else "")
    if row.roc_low >= .7:
        return "predictable"
    if row.roc_low > .5:
        return "weakly predictable"
    return "not predictable"


README = """# Predicting expensive congestion events (step 7)

Run from the project folder: `.\\.venv\\Scripts\\python.exe mothods\\predict\\predict.py`. This file is generated by the
script. **Logistic regression and the random forest are out-of-class methods.**

## Question and setup

Can information known before the day-ahead auction predict a group's market congestion events? The target is
`event_y1_market` from the answer key (an event that isn't an outage) for the {n_groups} step 7 groups. Inputs come from
`data/processed/inputs.csv`. Models train on year 1 (2024-10-30 to 2025-09-30) and are tested on year 2 (2025-10-01 to
2026-09-30). Nothing from year 2 is used for fitting, scaling, filling gaps or choosing settings.

- **Capacity-cut hours** are left out of training and test sets and reported separately: hours when the group's lowest
  RAM ratio is below {cut} or the answer key flags an outage.
- **Models per group:** the year 1 event rate for the calendar month; logistic regression, standardised on year 1; a random
  forest with 500 trees, at least 20 hours per leaf, balanced class weights and seed 42. No setting was tuned on year 2.
- **Features:** A is forecasts, reservoirs and calendar. B adds the group's RAM columns (its lowest ratio and its
  elements' ratios).
- **Gaps:** filled with year 1 medians, with a 0/1 "was missing" column for every column that has a year 1 gap. RAM element
  columns missing more than {max_missing:.0%} in year 1 are dropped.
- **Intervals:** 95%, from {boots} resamples of whole days of year 2, because neighbouring hours aren't independent.
- **Importance:** random forest with features B; the fall in year 2 ROC-AUC when a family of columns is shuffled together
  ({family_repeats} repeats), or one column alone ({column_repeats} repeats).

## Assumptions to check

- An hour with no binding row for the group counts as a non-event.
- A missing RAM value doesn't mark a capacity cut.
- A gap that only appears in year 2 is filled with the year 1 median and gets no "was missing" column, because the
  columns were chosen in year 1.
- Logistic regression uses scikit-learn's default regularisation, and treats the calendar as plain numbers.
- The wind/solar forecasts are a proxy: the files record no publication time, and the deadline is after the auction.
- RAM timing is not confirmed. A one-off check of 30 days spread over the period found every raw JAO row last modified
  about 1 to 2 hours after the noon auction on the day before delivery. That field records when the results were
  published, so it can't show whether the same RAM was published before noon. Feature set B assumes it was.
- Verdicts use the random forest with features B. It must first beat the 95th percentile of {shuffles} forests refitted on
  shuffled year 1 labels, because events come in a few multi-day episodes and chance alone can move one group's ROC-AUC
  well away from 0.5. Then it is "predictable" if the lower end of its interval is at least 0.7, "weakly predictable" if
  it is above 0.5, and otherwise "not predictable".

## Results by group

| Group | Year 1 events (rate) | Year 2 events (rate) | Month | Logistic A | Logistic B | Forest A | Forest B | Shuffled forest B (mean; 95th pct) | Forest B PR-AUC / rate | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
{table}

ROC-AUC on year 2 with 95% intervals. Event counts are outside capacity-cut hours. Full numbers, including PR-AUC, are in
`results.csv`.

{cut_note}

## What drives each group

{drivers}

## Capacity-cut hours

| Group | Year | Cut hours | From low RAM | Outage flags | Share of cut hours with an event | Share of the year's events in cut hours |
| --- | --- | --- | --- | --- | --- | --- |
{cuts}

## Checks

{checks}
"""


def write_readme(results, cuts, importance, sanity, notes, path):
    def cell(row):
        return "–" if np.isnan(row.roc_auc) else f"{row.roc_auc:.2f} ({row.roc_low:.2f}–{row.roc_high:.2f})"

    lines, drivers = [], []
    for group, part in results.groupby("group", sort=False):
        by = {(row.model, row.features): row for row in part.itertuples()}
        forest = by[("random forest", "B")]
        lines.append(f"| {group} | {forest.y1_events:,} ({forest.y1_rate:.1%}) | {forest.y2_events:,} ({forest.y2_rate:.1%}) | "
                     + " | ".join(cell(by[key]) for key in MODELS)
                     + f" | {forest.null_mean:.2f}; {forest.null_p95:.2f} | {'–' if np.isnan(forest.pr_lift) else f'{forest.pr_lift:.1f}'} | {verdict(forest)} |")
        family = importance.loc[importance.group.eq(group) & importance.level.eq("family")].sort_values("roc_auc_drop", ascending=False)
        single = importance.loc[importance.group.eq(group) & importance.level.eq("column")].sort_values("roc_auc_drop", ascending=False).head(10)
        gain = forest.roc_auc - by[("random forest", "A")].roc_auc
        if family.empty:
            drivers.append(f"- **Group {group}:** no importance, because year 2 has no market events outside capacity-cut hours.")
            continue
        top = ", ".join(f"{row.name} ({row.roc_auc_drop:+.3f})" for row in family.head(3).itertuples())
        columns = ", ".join(f"`{row.name}`" for row in single.itertuples())
        drivers.append(f"- **Group {group}** ({verdict(forest)}; RAM adds {gain:+.2f} ROC-AUC over features A): main families {top}. "
                       f"Top 10 columns: {columns}.")
    cut_lines = "\n".join(f"| {row.group} | {row.year} | {row.cut_hours:,} of {row.hours:,} | {row.ram_low_hours:,} | {row.outage_flag_hours:,} | "
                          f"{row.share_of_cut_hours_with_event:.1%} | {row.share_of_year_events_in_cut:.1%} |" for row in cuts.itertuples())
    heavy = cuts.loc[cuts.share_of_year_events_in_cut.gt(.5)]
    cut_note = ("**Capacity-cut hours hold most events for some groups, so the models above only see the remaining hours:** "
                + "; ".join(f"group {group} {', '.join(f'{row.year} {row.share_of_year_events_in_cut:.0%}' for row in part.itertuples())}"
                            for group, part in heavy.groupby("group", sort=False)) + ". See the capacity-cut table below.") if len(heavy) else ""
    means = [value["mean"] for value in sanity.values()]
    sanity_line = (f"- Shuffled year 1 labels, random forest B, {SHUFFLES} shuffles per group: year 2 ROC-AUC averages {np.nanmean(means):.2f} "
                   f"across groups, with group means from {np.nanmin(means):.2f} to {np.nanmax(means):.2f} and single shuffles from "
                   f"{min(value['p5'] for value in sanity.values()):.2f} (5th percentile) to {max(value['p95'] for value in sanity.values()):.2f} (95th).")
    text = README.format(n_groups=results.group.nunique(), cut=CUT_RATIO, max_missing=MAX_RAM_MISSING, boots=BOOTSTRAPS, shuffles=SHUFFLES,
                         family_repeats=FAMILY_REPEATS, column_repeats=COLUMN_REPEATS, table="\n".join(lines), cut_note=cut_note,
                         drivers="\n".join(drivers), cuts=cut_lines, checks="\n".join(notes + [sanity_line]))
    Path(path).write_text(text, encoding="utf-8")


def main():
    inputs, market, events, outage, members = load_inputs()
    check_features([column for column in inputs.columns])
    cuts = capacity_cut_table(inputs, market, events, outage, members)
    cuts.to_csv(HERE / "capacity_cuts.csv", index=False)
    all_results, importances, sanity = [], [], {}
    for group in members:
        print(f"group {group}...", flush=True)
        results, sanity[group], importance = run_group(group, inputs, market, outage, members)
        all_results += results
        importances.append(importance)
    results = pd.DataFrame(all_results)
    importance = pd.concat(importances, ignore_index=True)
    results.to_csv(HERE / "results.csv", index=False)
    importance[["group", "level", "name", "family", "roc_auc_drop", "spread", "rank"]].to_csv(HERE / "importance.csv", index=False)
    plot_roc(results, HERE / "roc_auc.png")
    plot_importance(importance, HERE / "importance_heatmap.png")
    notes = [f"- Every model column passed the leakage guard: it belongs to a family known before the auction and names no "
             f"shadow price, flowFb, price, actual or label column ({inputs.shape[1]} input columns checked).",
             f"- Rows per hour: inputs and labels cover the same {len(inputs):,} hours."]
    write_readme(results, cuts, importance, sanity, notes, HERE / "README.md")
    print(results[["group", "model", "features", "y2_events", "roc_auc", "roc_low", "roc_high", "pr_lift"]].round(3).to_string(index=False))
    print("shuffled-label ROC-AUC (mean, 5th, 95th):", {group: tuple(round(v, 3) for v in value.values()) for group, value in sanity.items()})


if __name__ == "__main__":
    main()
