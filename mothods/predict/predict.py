"""Step 7, version 2: can information known before the auction predict expensive congestion events?
Frozen on 24 November 2026: no further changes to labels, inputs or models.
Run from the project: python mothods/predict/predict.py, then python mothods/predict/predict.py --week-test
  --week-test        add the week-shuffle chance test (the headline verdict) to the saved results
  --readme-only      rebuild README.md and the figures from the saved CSVs
  --shuffles N       chance-test shuffles per group (default 200); with --output-dir, for a quick trial run

Trains on year 1 and tests on year 2, one set of models per step 7 group. Logistic regression and random forest
(scikit-learn) are out-of-class methods. The first run's outputs are kept in v1/. Writes results.csv, exploratory.csv,
capacity_cuts.csv, importance.csv, chance_test.csv, three figures and README.md beside this script."""
from pathlib import Path
import argparse
import re
import sys
import time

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
V1 = HERE / "v1"
YEARS = {"y1": ("2024-10-30", "2025-10-01"), "y2": ("2025-10-01", "2026-10-01")}  # UTC, end exclusive
CUT_RATIO = .1  # A zero-PTDF element's RAM ratio below this marks a capacity-cut hour for its group.
MAX_RAM_MISSING = .2  # RAM element columns missing more than this in year 1 are dropped.
BOOTSTRAPS = 200
SEED = 42
FOREST = dict(n_estimators=500, min_samples_leaf=20, class_weight="balanced", random_state=SEED, n_jobs=-1)
SHUFFLES = 200  # Forests refitted on shuffled year 1 labels per group: the chance test.
NULL_TREES = 200  # Trees in each shuffled forest, to save time.
ALPHA = .05  # Benjamini-Hochberg false discovery rate for the chance test.
WEEK = 168  # Hours per block in the stricter week-shuffle chance test.
FAMILY_REPEATS, COLUMN_REPEATS = 5, 3
MISSING = "__missing"
LEFT_OUT = {"month_local"}  # Known before the auction, but with one training year a model can't tell season from episode.
CATEGORIES = {"hour_local": range(24), "weekday_local": range(7)}  # Logistic regression treats these as categories.
FAMILIES = {"load": r"load_fc_\w+", "wind": r"wind_fc_\w+", "solar": r"solar_fc_\w+", "residual load": r"residual_fc_\w+",
            "reservoirs": r"reservoir_\w+_lag7d", "calendar": r"(hour|weekday|month)_local", "RAM": r"ram_(ratio_.+|min_ratio_group_\w+)"}
FORBIDDEN = re.compile(r"(?i)shadow|flowfb|flow_fb|price|actual|event|outage|sp_max|sp_sum|ptdf")
MODELS = [("month", "calendar month"), ("logistic", "A"), ("logistic", "B"), ("random forest", "A"), ("random forest", "B")]
EXPLORE_MODELS = [("month", "calendar month"), ("random forest", "B")]


def in_window(index, window):
    start, end = (pd.Timestamp(day, tz="UTC") for day in window)
    return np.asarray((index >= start) & (index < end))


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


def group_ram_columns(group, members):
    return [f"ram_min_ratio_group_{group}"] + [f"ram_ratio_{element}" for element in members]


def feature_sets(columns, ram_columns):
    """A: forecasts, reservoirs, hour and weekday (month is left out). B: A plus the given RAM columns."""
    base = [column for column in columns if family_of(column) not in (None, "RAM") and column not in LEFT_OUT]
    ram = [column for column in ram_columns if column in columns]
    return {"A": check_features(base), "B": check_features(base + ram)}


def zero_ptdf_columns(columns, elements):
    return [f"ram_ratio_{element}" for element in elements if f"ram_ratio_{element}" in columns]


def cut_hours(outage, zero_ptdf_ratios, cut_ratio=CUT_RATIO):
    """Capacity-cut hours: the answer key flags an outage, or one of the group's zero-PTDF elements has a RAM ratio below
    the cutoff. A missing ratio is not a cut. Low RAM on AC elements is not a cut; it stays in the data as an input."""
    low = zero_ptdf_ratios.lt(cut_ratio).any(axis=1).reindex(outage.index, fill_value=False)
    return outage.eq(1) | low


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


def calendar_dummies(x):
    """One 0/1 column per hour (0-23) and per weekday (0-6). A value outside those categories gets all zeros."""
    return pd.DataFrame({f"{column}={value}": x[column].eq(value).astype(float)
                         for column, values in CATEGORIES.items() if column in x.columns for value in values}, index=x.index)


def fit_logistic(train_x, train_y):
    """Numeric columns are standardised on year 1; hour and weekday enter as unscaled 0/1 category columns."""
    numeric = [column for column in train_x.columns if column not in CATEGORIES]
    scaler = StandardScaler().fit(train_x[numeric])

    def design(x):
        return np.hstack([scaler.transform(x[numeric]), calendar_dummies(x).to_numpy()])

    model = LogisticRegression(max_iter=5000).fit(design(train_x), train_y)
    return lambda x: model.predict_proba(design(x))[:, 1]


def fit_forest(train_x, train_y, trees=None):
    model = RandomForestClassifier(**{**FOREST, "n_estimators": trees or FOREST["n_estimators"]}).fit(train_x, train_y)
    return lambda x: model.predict_proba(x)[:, 1]


def scores(y, p):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return roc_auc_score(y, p), average_precision_score(y, p)


def week_blocks(index):
    """Whole weeks, Monday 00:00 to Monday 00:00 UTC."""
    weeks = np.asarray((index.tz_convert("UTC") - pd.Timestamp("1970-01-05", tz="UTC")) // pd.Timedelta(days=7))  # 5 Jan 1970 was a Monday.
    _, codes = np.unique(weeks, return_inverse=True)
    return [np.flatnonzero(codes == code) for code in range(codes.max() + 1)]


def block_bootstrap(y, p, blocks, n=BOOTSTRAPS, seed=SEED):
    """95% intervals for ROC-AUC, PR-AUC and PR-AUC divided by the event rate, resampling whole blocks."""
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


def chance_test(train_x, train_y, test_x, test_y, real_auc, shuffles=SHUFFLES, trees=NULL_TREES, permute=None):
    """Refit the forest on shuffled year 1 labels and score each on year 2. p is the share of shuffles scoring at least as
    high as the real model; p_below is the share scoring at most as low. permute(seed) gives one shuffle of the training
    labels; the default shuffles single hours."""
    permute = permute or (lambda seed: np.random.default_rng(seed).permutation(train_y))
    null = []
    for seed in range(shuffles):
        labels = permute(seed)
        null.append(scores(test_y, fit_forest(train_x, labels, trees)(test_x))[0] if len(np.unique(labels)) > 1 else np.nan)
    null = np.array(null)
    finite = null[np.isfinite(null)]
    if not len(finite) or not np.isfinite(real_auc):
        return null, np.nan, np.nan
    return null, float(np.mean(finite >= real_auc)), float(np.mean(finite <= real_auc))


def week_shuffle(labels, rng, week=WEEK):
    """Swap whole 7-day blocks of a year's hourly labels, counted from its first hour. The order inside each block is kept;
    a trailing part-week stays in place."""
    labels = np.asarray(labels)
    blocks = len(labels) // week
    moved = labels[:blocks * week].reshape(blocks, week)[rng.permutation(blocks)].ravel()
    return np.concatenate([moved, labels[blocks * week:]])


def week_chance_test(inputs, y, cut, columns, real_auc, shuffles=SHUFFLES):
    """The stricter chance test: year 1 labels move in whole weeks (capacity-cut hours included), then the shuffled forests
    train on the usual training hours. Hour of day, weekday and the episodes inside a week stay together."""
    cut = np.asarray(cut, bool)
    year1 = in_window(inputs.index, YEARS["y1"])
    train_rows, test_rows = year1 & ~cut, in_window(inputs.index, YEARS["y2"]) & ~cut
    train_x, test_x, _ = prepare(inputs.loc[train_rows], inputs.loc[test_rows], columns)
    year_labels, keep = y[year1].to_numpy(int), ~cut[year1]
    return chance_test(train_x, None, test_x, y[test_rows].to_numpy(int), real_auc, shuffles,
                       permute=lambda seed: week_shuffle(year_labels, np.random.default_rng(seed))[keep])


def benjamini_hochberg(p):
    """Benjamini-Hochberg adjusted p-values (q-values); missing p-values stay missing."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        order = np.argsort(p[ok])
        ranked = p[ok][order] * ok.sum() / np.arange(1, ok.sum() + 1)
        adjusted = np.empty(ok.sum())
        adjusted[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1)
        q[ok] = adjusted
    return q


def verdict(q_value, forest_low, month_auc, alpha=ALPHA):
    """Predictable: passes the corrected chance test and the forest's interval lies above the month-only score.
    Seasonal only: passes the chance test but doesn't beat month-only. Not predictable: fails the chance test."""
    if not np.isfinite(q_value):
        return "can't be judged"
    if q_value > alpha:
        return "not predictable"
    return "predictable" if forest_low > month_auc else "seasonal only"


def is_reversed(roc_high):
    """Flagged separately: the whole interval lies below 0.5, so year 1 patterns point the wrong way in year 2."""
    return bool(np.isfinite(roc_high) and roc_high < .5)


def verdict_v1(row):
    """The first run's rule, kept only to label v1 in the comparison table."""
    if np.isnan(row.roc_auc) or row.roc_auc <= row.null_p95:
        return "not predictable"
    return "predictable" if row.roc_low >= .7 else "weakly predictable" if row.roc_low > .5 else "not predictable"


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


def most_frequent_element(hourly, group, hours):
    """The element that fires in the most of the group's market-event hours among the given hours, and that share.
    Ties go to the first name in sort order."""
    rows = hourly.loc[hourly.group.eq(group) & hourly.event_y1_market.eq(1) & hourly.timestamp.isin(hours)]
    counts = rows.firing_elements.dropna().str.split(";").explode().value_counts()
    element, count = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    return element, count / len(rows)


def element_labels(hourly, group, element, index):
    """1 in the group's market-event hours in which the element fires; 0 in every other hour."""
    rows = hourly.loc[hourly.group.eq(group) & hourly.event_y1_market.eq(1)]
    fires = rows.firing_elements.fillna("").str.split(";").map(lambda names: element in names).to_numpy(bool)
    return pd.Series(index.isin(rows.timestamp[fires]).astype(int), index=index)


def load_inputs(processed=OUTPUT, answer_key=ANSWER_KEY):
    inputs = pd.read_csv(Path(processed) / "inputs.csv", index_col="timestamp", parse_dates=["timestamp"])
    market = pd.read_csv(answer_key / "events_y1_market.csv", index_col="timestamp", parse_dates=["timestamp"])
    events = pd.read_csv(answer_key / "events_y1.csv", index_col="timestamp", parse_dates=["timestamp"])
    hourly = pd.read_csv(answer_key / "group_hourly.csv", usecols=["timestamp", "group", "outage", "event_y1_market", "firing_elements"],
                         parse_dates=["timestamp"], dtype={"group": str, "firing_elements": str})
    outage = hourly.loc[hourly.outage.eq(1)].assign(flag=1).pivot_table(index="timestamp", columns="group", values="flag", aggfunc="max")
    outage = outage.reindex(index=inputs.index, columns=market.columns).fillna(0)  # A group-hour without a binding row is not an outage.
    groups = pd.read_csv(answer_key / "thresholds_y1.csv", dtype={"group": str})
    elements = pd.read_csv(answer_key / "element_thresholds_y1.csv", dtype={"group": str})
    chosen = groups.loc[groups.step7_group, "group"].tolist()
    members = {group: sorted(elements.loc[elements.qualifies & elements.group.eq(group), "element_id"]) for group in chosen}
    zero_ptdf = {group: sorted(elements.loc[elements.group.eq(group) & elements.type.eq("zero-PTDF"), "element_id"]) for group in chosen}
    for frame in (market, events):
        if not frame.index.equals(inputs.index):
            raise ValueError("Labels and inputs must cover the same hours")
    return {"inputs": inputs, "market": market, "events": events, "outage": outage, "members": members, "zero_ptdf": zero_ptdf,
            "hourly": hourly.loc[hourly.event_y1_market.eq(1)]}


def group_cut(data, group):
    inputs = data["inputs"]
    return cut_hours(data["outage"][group], inputs[zero_ptdf_columns(inputs.columns, data["zero_ptdf"][group])])


def capacity_cut_table(data):
    inputs, rows = data["inputs"], []
    for group in data["members"]:
        columns = zero_ptdf_columns(inputs.columns, data["zero_ptdf"][group])
        ram_low = inputs[columns].lt(CUT_RATIO).any(axis=1)
        flagged = data["outage"][group].eq(1)
        cut = group_cut(data, group)
        for year, window in YEARS.items():
            hours = in_window(inputs.index, window)
            all_events = data["events"][group].eq(1) & hours
            rows.append({"group": group, "year": year, "hours": int(hours.sum()), "cut_hours": int((cut & hours).sum()),
                         "outage_flag_hours": int((flagged & hours).sum()), "zero_ptdf_low_ram_hours": int((ram_low & hours).sum()),
                         "zero_ptdf_elements": len(data["zero_ptdf"][group]), "zero_ptdf_elements_with_ram": len(columns),
                         "events_in_cut": int((all_events & cut).sum()),
                         "share_of_cut_hours_with_event": (all_events & cut).sum() / max((cut & hours).sum(), 1),
                         "events_in_year": int(all_events.sum()),
                         "share_of_year_events_in_cut": (all_events & cut).sum() / max(all_events.sum(), 1),
                         "events_in_ram_low_without_flag": int((all_events & ram_low & ~flagged).sum())})
    return pd.DataFrame(rows)


def run_target(inputs, y, cut, sets, models=MODELS, shuffles=SHUFFLES, importance=True):
    """Fit every model on year 1 hours outside the cut and score it on year 2 hours outside the cut. Forest B, always the
    last model, also gets the chance test and, if asked, permutation importance."""
    if models[-1] != ("random forest", "B"):
        raise ValueError("Forest B must be the last model")
    cut = np.asarray(cut, bool)
    train_rows, test_rows = in_window(inputs.index, YEARS["y1"]) & ~cut, in_window(inputs.index, YEARS["y2"]) & ~cut
    train_y, test_y = y[train_rows].astype(int), y[test_rows].astype(int)
    blocks = week_blocks(inputs.index[test_rows])
    info = {"train_hours": int(train_rows.sum()), "test_hours": int(test_rows.sum()), "y1_events": int(train_y.sum()),
            "y1_rate": train_y.mean(), "y2_events": int(test_y.sum()), "y2_rate": test_y.mean()}
    results, kept = [], None
    for model, features in models:
        if model == "month":
            p = month_baseline(inputs.loc[train_rows, "month_local"], train_y, inputs.loc[test_rows, "month_local"])
            n_features, dropped = 1, []
        else:
            train_x, test_x, notes = prepare(inputs.loc[train_rows], inputs.loc[test_rows], sets[features])
            check_features(train_x.columns)
            if LEFT_OUT & {column.removesuffix(MISSING) for column in train_x.columns}:
                raise ValueError("Month must not be a model input")
            predict = (fit_logistic if model == "logistic" else fit_forest)(train_x, train_y)
            p = predict(test_x)
            n_features, dropped = train_x.shape[1], notes["dropped"]
            kept = (predict, train_x, test_x)
        roc, pr = scores(test_y.to_numpy(), p)
        intervals = block_bootstrap(test_y.to_numpy(), p, blocks) if not np.isnan(roc) else [np.nan] * 6
        results.append({**info, "model": model, "features": features, "n_features": n_features, "dropped_ram_columns": len(dropped),
                        "roc_auc": roc, "roc_low": intervals[0], "roc_high": intervals[1], "pr_auc": pr, "pr_low": intervals[2],
                        "pr_high": intervals[3], "pr_lift": pr / test_y.mean() if test_y.mean() else np.nan,
                        "lift_low": intervals[4], "lift_high": intervals[5]})
    predict, train_x, test_x = kept
    forest = results[-1]
    null, p_value, p_below = chance_test(train_x, train_y.to_numpy(), test_x, test_y.to_numpy(), forest["roc_auc"], shuffles)
    finite = null[np.isfinite(null)]
    forest.update({"shuffles": len(null), "null_mean": finite.mean() if len(finite) else np.nan,
                   "null_p95": np.percentile(finite, 95) if len(finite) else np.nan, "p_value": p_value, "p_below": p_below})
    table = pd.DataFrame()
    if importance and not np.isnan(forest["roc_auc"]):
        y_test, families = test_y.to_numpy(), {}
        for column in test_x.columns:
            families.setdefault(family_of(column), []).append(column)
        family = permutation_drop(predict, test_x, y_test, families, FAMILY_REPEATS).assign(level="family")
        single = permutation_drop(predict, test_x, y_test, {column: [column] for column in test_x.columns}, COLUMN_REPEATS).assign(level="column")
        single["family"] = single.name.map(family_of)
        family["family"] = family.name
        for part in (family, single):
            part["rank"] = part.roc_auc_drop.rank(ascending=False, method="first").astype(int)
        table = pd.concat([family, single])
    return results, null, table


def judge(results):
    """Add Benjamini-Hochberg q-values across groups, verdicts and the reversed flag to the forest B rows."""
    results = results.copy()
    forest = (results.model.eq("random forest") & results.features.eq("B")).to_numpy()
    q = np.full(len(results), np.nan)
    q[forest] = benjamini_hochberg(results.loc[forest, "p_value"].to_numpy())
    month = results.loc[results.model.eq("month")].set_index("group").roc_auc
    verdicts, flags = np.full(len(results), None, dtype=object), np.full(len(results), None, dtype=object)
    for i in np.flatnonzero(forest):
        row = results.iloc[i]
        verdicts[i], flags[i] = verdict(q[i], row.roc_low, month[row.group]), is_reversed(row.roc_high)
    results = results.assign(q_value=q, verdict=verdicts, reversed=flags)
    if "p_week" in results.columns:  # The stricter week-shuffle test, judged by the same rules.
        q_week, verdicts_week = np.full(len(results), np.nan), np.full(len(results), None, dtype=object)
        q_week[forest] = benjamini_hochberg(results.loc[forest, "p_week"].to_numpy())
        for i in np.flatnonzero(forest):
            verdicts_week[i] = verdict(q_week[i], results.iloc[i].roc_low, month[results.iloc[i].group])
        results = results.assign(q_week=q_week, verdict_week=verdicts_week)
    return results


def run_week_test(data, shuffles, output):
    """Add the week-shuffle chance test to the saved results, for every group and exploratory element."""
    inputs, columns = data["inputs"], data["inputs"].columns.tolist()
    read = lambda name: pd.read_csv(output / name, dtype={"group": str, "element": str})
    results, explore, nulls = read("results.csv"), read("exploratory.csv"), read("chance_test.csv")
    nulls = nulls.assign(method=nulls["method"] if "method" in nulls.columns else "hours")
    nulls, added = nulls.loc[nulls.method.ne("weeks")], []
    week_columns = ["week_shuffles", "week_null_mean", "week_null_p95", "p_week"]
    for frame, target in ((results, "group"), (explore, "element")):
        for column in week_columns:
            frame[column] = np.nan
        for i in np.flatnonzero((frame.model.eq("random forest") & frame.features.eq("B")).to_numpy()):
            row = frame.iloc[i]
            if row.group not in data["members"] or not np.isfinite(row.roc_auc):
                continue
            start = time.perf_counter()
            if target == "group":
                element, y, ram = "", data["market"][row.group], group_ram_columns(row.group, data["members"][row.group])
            else:
                element = row.element
                y, ram = element_labels(data["hourly"], row.group, element, inputs.index), [f"ram_ratio_{element}"]
            null, p, _ = week_chance_test(inputs, y, group_cut(data, row.group), feature_sets(columns, ram)["B"], row.roc_auc, shuffles)
            finite = null[np.isfinite(null)]
            values = [len(null), finite.mean(), np.percentile(finite, 95), p] if len(finite) else [len(null), np.nan, np.nan, np.nan]
            for column, value in zip(week_columns, values):
                frame.loc[frame.index[i], column] = value
            added.append(pd.DataFrame({"target": target, "group": row.group, "element": element, "shuffle": range(len(null)),
                                       "roc_auc": null, "method": "weeks"}))
            print(f"week shuffles, {target} {row.group}: forest B {row.roc_auc:.3f}, p {p:.3f} ({time.perf_counter() - start:.0f} s)", flush=True)
    judge(results).to_csv(output / "results.csv", index=False)
    judge(explore).to_csv(output / "exploratory.csv", index=False)
    pd.concat([nulls] + added, ignore_index=True).to_csv(output / "chance_test.csv", index=False)


def run_all(data, shuffles, output):
    inputs = data["inputs"]
    columns = inputs.columns.tolist()
    check_features(columns)
    capacity_cut_table(data).to_csv(output / "capacity_cuts.csv", index=False)
    results, explore, nulls, importances = [], [], [], []
    for group, members in data["members"].items():
        start = time.perf_counter()
        rows, null, importance = run_target(inputs, data["market"][group], group_cut(data, group),
                                            feature_sets(columns, group_ram_columns(group, members)), shuffles=shuffles)
        results += [{"group": group, **row} for row in rows]
        nulls.append(pd.DataFrame({"target": "group", "group": group, "element": "", "shuffle": range(len(null)), "roc_auc": null,
                                   "method": "hours"}))
        importances.append(importance.assign(group=group))
        print(f"group {group}: forest B {rows[-1]['roc_auc']:.3f}, p {rows[-1]['p_value']:.3f} ({time.perf_counter() - start:.0f} s)", flush=True)
    # Save the group results before the exploratory part, so a failure there loses nothing.
    judge(pd.DataFrame(results)).to_csv(output / "results.csv", index=False)
    pd.concat(nulls, ignore_index=True).to_csv(output / "chance_test.csv", index=False)
    importance = pd.concat(importances, ignore_index=True)
    importance[["group", "level", "name", "family", "roc_auc_drop", "spread", "rank"]].to_csv(output / "importance.csv", index=False)
    # Exploratory: each multi-element group's most frequent firing element alone, chosen on year 1 training hours.
    for group, members in data["members"].items():
        if len(members) < 2:
            continue
        start = time.perf_counter()
        cut = group_cut(data, group)
        element, share = most_frequent_element(data["hourly"], group, inputs.index[in_window(inputs.index, YEARS["y1"]) & ~cut.to_numpy()])
        rows, null, _ = run_target(inputs, element_labels(data["hourly"], group, element, inputs.index), cut,
                                   feature_sets(columns, [f"ram_ratio_{element}"]), EXPLORE_MODELS, shuffles, importance=False)
        explore += [{"group": group, "element": element, "element_share_y1": share, **row} for row in rows]
        nulls.append(pd.DataFrame({"target": "element", "group": group, "element": element, "shuffle": range(len(null)), "roc_auc": null,
                                   "method": "hours"}))
        print(f"exploratory group {group} ({element}): forest B {rows[-1]['roc_auc']:.3f} ({time.perf_counter() - start:.0f} s)", flush=True)
    judge(pd.DataFrame(explore)).to_csv(output / "exploratory.csv", index=False)
    pd.concat(nulls, ignore_index=True).to_csv(output / "chance_test.csv", index=False)


PALETTE = {("month", "calendar month"): "#898781", ("logistic", "A"): "#eda100", ("logistic", "B"): "#eb6834",
           ("random forest", "A"): "#1baf7a", ("random forest", "B"): "#2a78d6"}
INK, MUTED, GRID = "#52514e", "#c3c2b7", "#e1e0d9"


def style(ax, groups, xmin, xlabel):
    ax.axvline(.5, color=MUTED, linewidth=1, zorder=0)
    ax.set_yticks(np.arange(len(groups)), [f"Group {group}" for group in groups])
    ax.invert_yaxis()
    ax.set_xlim(xmin, 1)
    ax.set_xlabel(xlabel, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=.7)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, colors=INK)


def plot_roc(results, path):
    groups = list(dict.fromkeys(results.group))
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(groups) + 1.8))
    for offset, (model, features) in zip(np.linspace(-.28, .28, len(MODELS)), MODELS):
        part = results.loc[results.model.eq(model) & results.features.eq(features)].set_index("group").reindex(groups)
        y, color = np.arange(len(groups)) + offset, PALETTE[(model, features)]
        ax.hlines(y, part.roc_low, part.roc_high, color=color, linewidth=1.2, alpha=.8)
        label = "month only" if model == "month" else f"{model}, features {features}"
        ax.plot(part.roc_auc, y, "o", color=color, markersize=6, label=label, markeredgecolor="white", markeredgewidth=.6)
    style(ax, groups, min(.3, np.floor(results[["roc_auc", "roc_low"]].min().min() * 20) / 20),
          "Year 2 ROC-AUC (95% interval from resampling whole weeks)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=False, fontsize=8.5)
    ax.set_title("Predicting market congestion events in year 2, by group and model (v2)", loc="left", fontsize=12, pad=34)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_versions(v1, v2, path):
    """Forest B in v1 and v2 side by side, with v2's month-only score and v2's verdict."""
    groups = list(dict.fromkeys(v2.group))
    forest = lambda frame: frame.loc[frame.model.eq("random forest") & frame.features.eq("B")].set_index("group").reindex(groups)
    fig, ax = plt.subplots(figsize=(9.5, 0.6 * len(groups) + 1.8))
    rows = np.arange(len(groups))
    for offset, frame, color, label in [(-.14, v1, "#eb6834", "v1 forest B (day intervals, v1 cut rule, month as input)"),
                                        (.14, v2, "#2a78d6", "v2 forest B (week intervals, v2 cut rule, no month)")]:
        part = forest(frame)
        ax.hlines(rows + offset, part.roc_low, part.roc_high, color=color, linewidth=1.4, alpha=.85)
        ax.plot(part.roc_auc, rows + offset, "o", color=color, markersize=7, label=label, markeredgecolor="white", markeredgewidth=.7)
    month = v2.loc[v2.model.eq("month")].set_index("group").reindex(groups)
    ax.plot(month.roc_auc, rows + .14, "D", markerfacecolor="none", markeredgecolor="#898781", markersize=7, markeredgewidth=1.3,
            label="v2 month only")
    verdicts = forest(v2)
    for row, (group, item) in enumerate(verdicts.iterrows()):
        text = item.verdict_week + ("; reversed" if flagged(item.reversed) else "")
        ax.text(1.01, row, text, transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK)
    low = pd.concat([forest(v1), forest(v2), month])[["roc_auc", "roc_low"]].min().min()
    style(ax, groups, min(.2, np.floor(low * 20) / 20), "Year 2 ROC-AUC (95% interval)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, frameon=False, fontsize=8.5)
    ax.set_title("Random forest B, first run (v1) and revision (v2), with the v2 verdict (week shuffles)", loc="left", fontsize=12, pad=34)
    fig.tight_layout()
    fig.subplots_adjust(right=.8)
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
    ax.tick_params(length=0, colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=.03, pad=.02, label="Fall in year 2 ROC-AUC")
    ax.set_title("What the random forest (features B) relies on: permutation importance by family (v2)", loc="left", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


FROZEN = "24 November 2026"
NEIGHBOUR_LINKS = ("groups 3 (SwePol to Poland), 4 (Baltic Cable to Germany, NordBalt to Lithuania and Denmark West's export "
                   "ties to the Netherlands), 6 (Denmark's export ties to Germany) and 21 (EstLink to Estonia)")

README = """# Predicting expensive congestion events (step 7, version 2)

> **Step 7 is frozen ({frozen}).** No further changes to its labels (the step 4 answer key), inputs (the step 5
> `inputs.csv`) or models. The numbers below are final.

Run from the project folder: `.\\.venv\\Scripts\\python.exe mothods\\predict\\predict.py` (about two hours), then the same
with `--week-test` for the week-shuffle chance test (about one hour). `--readme-only` rebuilds this file and the figures
from the saved CSVs. This file is generated by the script. **Logistic regression and the random forest are out-of-class
methods.** The first run's outputs are in `v1/`.

## Headline

{headline}

## What changed from v1, and why

1. **Capacity-cut rule.** v1 cut an hour when the group's lowest RAM ratio was below {cut} or the answer key flagged an
   outage. In a large group some AC element is almost always that low, so the rule removed up to {v1_max_cut:.0%} of a
   group's hours and wasn't measuring outages. v2 cuts an hour only when the answer key flags an outage or one of the
   group's zero-PTDF elements has a RAM ratio below {cut}. Low RAM on AC elements stays in the data as an ordinary input
   (feature set B). The most a group now loses is {v2_max_cut:.0%} of its hours in a year.
2. **Month is no longer a model input.** With one training year, a model can't tell seasonality from a one-off episode.
   Hour and weekday stay. The month-only baseline is unchanged.
3. **Logistic regression treats hour and weekday as categories**, one 0/1 column per hour and per weekday, instead of
   plain numbers that force a straight-line effect from hour 0 to hour 23.
4. **Chance test.** v1 compared forest B with the 95th percentile of 20 shuffles. v2 refits the forest on {shuffles}
   shuffles of the year 1 labels per group ({null_trees} trees each, to save time), in two ways: whole weeks of labels
   swap places (the headline), or single hours are shuffled (the second column). The p-value is the share of shuffles
   whose year 2 ROC-AUC is at least as high as the real forest B's, and each kind's {n_groups} p-values are corrected
   with Benjamini–Hochberg.
5. **Intervals resample whole weeks** of year 2 instead of days, because events come in multi-day episodes.
6. **Verdicts** follow the fixed rules below. All four models, each with both feature sets, are reported for every group,
   and no model is picked per group.
7. **Exploratory diagnostic.** In v1, every group judged predictable was a single element. Forest B is now also fitted on
   each multi-element group's most frequent firing element alone, to test whether grouping is what hurts.
8. **RAM timing spot check** against the final flow-based domain that JAO publishes before the auction.
9. **The headline verdict uses week shuffles, a choice made after the first v2 results.** The rules were first written
   with single-hour shuffles. Events come in multi-day episodes, so shuffling single hours scatters them, and forests
   trained on scattered labels set the chance level too low: on year 2 they average {hour_mean:.2f}, while forests trained
   on week-shuffled labels average {week_mean:.2f}. The hour-shuffle verdict stays beside the headline, so the effect of
   the change is visible.

## Verdict rules

Verdicts use the random forest with features B, compared with the month-only baseline for the same group and hours.

- **Chance test (headline):** year 1 is cut into its {blocks} seven-day blocks, counted from its first hour (Wednesday
  30 October 2024, 00:00 UTC), and whole blocks of labels swap places, {shuffles} times per group. Episodes inside a week
  stay together, and so do the hour of day and the weekday (in UTC, so a block moved across a daylight-saving change
  shifts local time by an hour). A shuffled forest can therefore still learn the calendar pattern and the clumping, and
  the real forest has to beat that. Labels move with their week, capacity-cut hours included, and the forests then train
  on the group's usual training hours.
- **Chance test (second column):** single hours of the year 1 training labels are shuffled instead.
- **Predictable:** passes the chance test after the Benjamini–Hochberg correction (q ≤ {alpha}), and the lower end of
  the forest's 95% interval lies above the month-only ROC-AUC.
- **Seasonal only:** passes the chance test but doesn't beat month-only that way.
- **Not predictable:** fails the chance test.
- **Reversed** (flagged separately): the forest's whole 95% interval lies below 0.5, so year 1 patterns point the wrong
  way in year 2.

## Setup

The target is `event_y1_market` from the answer key (an event that isn't an outage) for the {n_groups} step 7 groups.
Inputs come from `data/processed/inputs.csv`. Models train on year 1 (2024-10-30 to 2025-09-30) and are tested on year 2
(2025-10-01 to 2026-09-30). Nothing from year 2 is used for fitting, scaling, filling gaps or choosing settings.

- **Capacity-cut hours** are left out of training and test sets and reported separately (change 1 above).
- **Models per group:** the year 1 event rate for the calendar month; logistic regression (change 3); a random forest
  with 500 trees, at least 20 hours per leaf, balanced class weights and seed 42. No setting was tuned on year 2.
- **Features:** A is the load, wind, solar and residual-load forecasts, the lagged reservoirs, hour and weekday. B adds
  the group's RAM columns (its lowest ratio and its elements' ratios).
- **Gaps:** filled with year 1 medians, with a 0/1 "was missing" column for every column that has a year 1 gap. RAM element
  columns missing more than {max_missing:.0%} in year 1 are dropped.
- **Intervals:** 95%, from {boots} resamples of whole weeks of year 2 (Monday to Monday, UTC).
- **Importance:** random forest with features B; the fall in year 2 ROC-AUC when a family of columns is shuffled together
  ({family_repeats} repeats), or one column alone ({column_repeats} repeats).

## Verdicts by group

| Group | Year 1 events (rate) | Year 2 events (rate) | Forest B | Month only | Week shuffles: mean (95th pct) | Week shuffles: p / q | **Verdict** (week shuffles) | Hour shuffles: p / q | Verdict, hour shuffles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
{verdict_table}

Forest B and month-only are year 2 ROC-AUC with 95% intervals from resampling whole weeks. Event counts are outside
capacity-cut hours. p is the share of {shuffles} shuffled-label forests scoring at least as high as forest B (0.000 means
none did); q is the Benjamini–Hochberg value across the {n_groups} groups. In `results.csv`, `verdict_week` is the
headline verdict and `verdict` the hour-shuffle one; every shuffled forest's score is in `chance_test.csv`.

{verdict_summary}

## All models

| Group | Month only | Logistic A | Logistic B | Logistic: RAM adds (B − A) | Forest A | Forest B | Forest: RAM adds (B − A) |
| --- | --- | --- | --- | --- | --- | --- | --- |
{models_table}

Year 2 ROC-AUC with 95% intervals from resampling whole weeks. Features A: load, wind, solar and residual-load forecasts,
lagged reservoirs, hour and weekday. B: A plus the group's RAM columns. "RAM adds" is the difference between the two point
estimates. Full numbers, including PR-AUC, are in `results.csv`. Figure: `roc_auc.png`.

{models_summary}

## v1 and v2 side by side

| Group | Hours used, y1 / y2: v1 → v2 | Year 2 events: v1 → v2 | v1 forest B (day interval) | v2 forest B (week interval) | v2 month | v1 verdict | v2 verdict (week shuffles) | v2 verdict, hour shuffles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
{versions}

The v1 verdicts use v1's own rule (beat the 95th percentile of 20 shuffles, then a lower bound of at least 0.7 for
"predictable"), so a change in verdict mixes the new data, the new model inputs and the new rule. Figure: `v1_vs_v2.png`.

## What drives each group

{drivers}

## Capacity-cut hours

| Group | Year | Cut hours, v2 (v1) | From outage flags | From zero-PTDF RAM below {cut} | Zero-PTDF elements with RAM | Share of cut hours with an event | Share of the year's events in cut hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
{cuts}

{cut_note}

## Exploratory: one element instead of the whole group

*Exploratory, not part of the verdicts.* For each multi-element group, the target becomes the group's market-event hours in
which its most frequent firing element fires. The element is chosen on year 1 training hours. Features are A plus that
element's RAM ratio; hours, cut hours, both chance tests and the verdict rules are the same as for the group, with the
Benjamini–Hochberg correction across these {n_explore} tests.

| Group | Element | Fires in this share of the group's year 1 events | Year 2 events | Month | Element forest B | Week shuffles: p / q | Exploratory verdict (week shuffles) | Hour shuffles: p / q | Verdict, hour shuffles | Group forest B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
{explore}

{explore_note}

## RAM timing

{ram_timing}

## Limitations

- **One training year.** Every model learns from a single year, so it can't tell a seasonal pattern from a one-off
  episode, and it has seen one winter. The two winters differed: the SwePol–Baltic Cable–Snitt 2 pattern covered about
  73% of winter 1 hours and about 0.2% of winter 2 hours.
- **Few independent episodes.** Events come in multi-day episodes, so the evidence is closer to the number of episodes
  than the number of hours. Intervals are wide, and chance alone reaches high scores: forests trained on week-shuffled
  labels reach 95th percentiles of {week_p95_min:.2f} to {week_p95_max:.2f} on year 2.
- **Nordic-only inputs.** The forecasts cover the 12 Nordic zones only, so links driven by continental or Baltic
  conditions lack their main drivers, the neighbours' load, wind and solar. These are {neighbour_links}.
- **RAM timing confirmed on three days only.** The raw RAM matched JAO's pre-auction final domain on 14 January 2025,
  25 September 2025 and 20 February 2026 (see RAM timing); the other days are assumed to behave the same.
- **Wind and solar forecasts may be published after the auction.** ENTSO-E's deadline for the day-ahead wind and solar
  forecast is 18:00 Brussels time on D-1, after the noon auction, and the files record no publication time. These inputs
  are a proxy for what was known before the auction.

## Assumptions to check

- An hour with no binding row for the group counts as a non-event.
- A missing RAM value doesn't mark a capacity cut.
- Group 5's only zero-PTDF element (`ENERGINET|AREA WEST_SN TIES EXP MW`) never binds in year 1 and has no RAM column, so
  group 5's cut hours come from outage flags alone. Without zero-PTDF elements: {no_zero_ptdf}.
- A gap that only appears in year 2 is filled with the year 1 median and gets no "was missing" column, because the
  columns were chosen in year 1.
- Logistic regression uses scikit-learn's default regularisation (C = 1). The hour and weekday columns have no reference
  category; the penalty keeps the fit well defined.
- The shuffled forests have {null_trees} trees and the real one 500. With so many trees the score barely depends on the
  count.
- The p-value is the plain share asked for, with no +1, so with {shuffles} shuffles p = 0 means p < {p_floor}.

## Checks

{checks}
"""


def groups_text(groups):
    groups = list(groups)
    return "none" if not groups else f"group {groups[0]}" if len(groups) == 1 else f"groups {', '.join(groups)}"


def cell(row):
    return "–" if np.isnan(row.roc_auc) else f"{row.roc_auc:.2f} ({row.roc_low:.2f}–{row.roc_high:.2f})"


def flagged(value):
    """The reversed flag as written to and read back from CSV (True, False or blank)."""
    return str(value) == "True"


def verdict_text(row):
    """The hour-shuffle verdict (the second column)."""
    return f"{row.verdict}; **reversed**" if flagged(row.reversed) else row.verdict


def headline_text(row):
    """The headline verdict, from the week-shuffle chance test."""
    return f"{row.verdict_week}; **reversed**" if flagged(row.reversed) else row.verdict_week


def pq(p, q):
    return "–" if not np.isfinite(p) else f"{p:.3f} / {q:.3f}"


def ram_timing_text(path):
    if not Path(path).exists():
        return ("The spot check against JAO's final flow-based domain has not been run (`ram_spot_check.py`). RAM timing is "
                "not confirmed, and feature set B assumes the RAM in the raw files was published before the auction.")
    check = pd.read_csv(path)
    lines = ["v1's check of the raw files' `lastModifiedOn` couldn't settle this: that field records when the Shadow Price & "
             "Flow_FB page was published, about 1 to 2 hours after the auction. v2 instead compares the raw RAM with the final "
             "flow-based domain that JAO publishes before the auction (`ram_spot_check.py`, results in `ram_spot_check.csv`), "
             "joining on market time unit and CNEC `mrId`.", "", check.note.iloc[0], "",
             "| Delivery day | Final domain last modified (UTC) | Auction, 12:00 market time D-1 (UTC) | Raw rows | Found in final domain | RAM equal (within 0.5 MW) |",
             "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {row.delivery_day} | {row.final_last_modified_utc} | {row.auction_utc} | {row.raw_rows:,} | {row.share_raw_matched:.1%} | "
              f"{row.share_ram_equal:.1%} |" for row in check.itertuples()]
    return "\n".join(lines + ["", check.conclusion.iloc[0]])


def headline(forests, multi):
    """The headline paragraph: verdicts with week shuffles, and the groups that only pass with hour shuffles."""
    named = lambda label: groups_text(forests.loc[forests.verdict_week.eq(label), "group"])
    counts = forests.verdict_week.value_counts()
    text = (f"With the week-shuffle chance test, {counts.get('predictable', 0)} of {len(forests)} groups are **predictable** "
            f"({named('predictable')}), {counts.get('seasonal only', 0)} are **seasonal only** ({named('seasonal only')}) and "
            f"{counts.get('not predictable', 0)} are **not predictable** ({named('not predictable')}). Reversed: "
            f"{groups_text(forests.loc[forests.reversed.map(flagged), 'group'])}.")
    multi_predictable = [group for group in forests.loc[forests.verdict_week.eq("predictable"), "group"] if group in multi]
    text += (f" Of the {len(multi)} multi-element groups, {groups_text(multi_predictable)} "
             f"{'is' if len(multi_predictable) == 1 else 'are'} predictable." if multi_predictable else
             f" None of the {len(multi)} multi-element groups is predictable.")
    suggestive = forests.loc[forests.verdict.ne("not predictable") & forests.verdict_week.eq("not predictable")]
    if len(suggestive):
        text += ("\n\n**Suggestive but not established:** " + "; ".join(
            f"group {row.group} is {row.verdict} with hour shuffles, but forests trained on week-shuffled labels reach its "
            f"score in {row.p_week:.1%} of shuffles (p {row.p_week:.3f}, q {row.q_week:.3f})" for row in suggestive.itertuples()) + ".")
    return text


def models_summary(results):
    by = results.set_index(["group", "model", "features"])
    groups = list(dict.fromkeys(results.group))
    roc = lambda group, model, features: by.loc[(group, model, features), "roc_auc"]
    logit_wins = {features: [group for group in groups if roc(group, "logistic", features) > roc(group, "random forest", features)]
                  for features in "AB"}
    lines = [f"- **Logistic regression against the forest** (same features): logistic regression scores higher in "
             f"{len(logit_wins['A'])} of {len(groups)} groups with features A ({groups_text(logit_wins['A'])}) and "
             f"{len(logit_wins['B'])} with features B ({groups_text(logit_wins['B'])})."]
    overlap, total = 0, 0
    for model in ("random forest", "logistic"):
        gain = {group: roc(group, model, "B") - roc(group, model, "A") for group in groups}
        up = [group for group in groups if gain[group] >= .02]
        down = [group for group in groups if gain[group] <= -.02]
        lines.append(f"- **What RAM adds, {model}:** at least +0.02 in {groups_text(up)}; at least −0.02 (RAM lowers the "
                     f"score) in {groups_text(down)}; within ±0.02 elsewhere.")
        for group in groups:
            a, b = by.loc[(group, model, "A")], by.loc[(group, model, "B")]
            total += 1
            overlap += bool(a.roc_low <= b.roc_high and b.roc_low <= a.roc_high)
    lines.append(f"- These are point estimates: the A and B intervals overlap in {overlap} of {total} model-group pairs.")
    return "\n".join(lines)


def write_readme(results, explore, cuts, importance, nulls, v1, v1_cuts, notes, path, ram_check=HERE / "ram_spot_check.csv"):
    if "p_week" not in results.columns or not results.p_week.notna().any():
        raise ValueError("The headline verdict needs the week-shuffle chance test: run predict.py --week-test first")
    nulls = nulls.assign(method=nulls["method"] if "method" in nulls.columns else "hours")
    forests = results.loc[results.model.eq("random forest") & results.features.eq("B")]
    month = results.loc[results.model.eq("month")].set_index("group")
    v1_by = {(row.group, row.model, row.features): row for row in v1.itertuples()}
    verdict_lines, model_lines, versions, drivers = [], [], [], []
    for group, part in results.groupby("group", sort=False):
        by = {(row.model, row.features): row for row in part.itertuples()}
        forest = by[("random forest", "B")]
        verdict_lines.append(f"| {group} | {forest.y1_events:,} ({forest.y1_rate:.1%}) | {forest.y2_events:,} ({forest.y2_rate:.1%}) | "
                             f"{cell(forest)} | {cell(by[('month', 'calendar month')])} | {forest.week_null_mean:.2f} ({forest.week_null_p95:.2f}) | "
                             f"{pq(forest.p_week, forest.q_week)} | **{headline_text(forest)}** | {pq(forest.p_value, forest.q_value)} | "
                             f"{verdict_text(forest)} |")
        gain = lambda model: f"{by[(model, 'B')].roc_auc - by[(model, 'A')].roc_auc:+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00")
        model_lines.append(f"| {group} | {cell(by[('month', 'calendar month')])} | {cell(by[('logistic', 'A')])} | {cell(by[('logistic', 'B')])} | "
                           f"{gain('logistic')} | {cell(by[('random forest', 'A')])} | {cell(forest)} | {gain('random forest')} |")
        old = v1_by.get((group, "random forest", "B"))
        if old is not None:
            versions.append(f"| {group} | {old.train_hours:,} / {old.test_hours:,} → {forest.train_hours:,} / {forest.test_hours:,} | "
                            f"{old.y2_events:,} → {forest.y2_events:,} | {cell(old)} | {cell(forest)} | {month.roc_auc[group]:.2f} | "
                            f"{verdict_v1(old)} | {headline_text(forest)} | {verdict_text(forest)} |")
        family = importance.loc[importance.group.eq(group) & importance.level.eq("family")].sort_values("roc_auc_drop", ascending=False)
        single = importance.loc[importance.group.eq(group) & importance.level.eq("column")].sort_values("roc_auc_drop", ascending=False).head(10)
        if family.empty:
            drivers.append(f"- **Group {group}:** no importance, because year 2 has no market events outside capacity-cut hours.")
            continue
        top = ", ".join(f"{row.name} ({row.roc_auc_drop:+.3f})" for row in family.head(3).itertuples())
        columns = ", ".join(f"`{row.name}`" for row in single.itertuples())
        drivers.append(f"- **Group {group}** ({headline_text(forest)}; RAM adds {gain('random forest')} ROC-AUC over features A): "
                       f"main families {top}. Top 10 columns: {columns}.")
    changes = [f"group {row.group} ({row.verdict} with hour shuffles → {row.verdict_week} with week shuffles)"
               for row in forests.itertuples() if row.verdict_week != row.verdict]
    verdict_summary = (f"Week shuffles change the verdict for {len(changes)} of {len(forests)} groups: {'; '.join(changes)}." if changes
                       else "Week shuffles change no verdict.")
    backwards = month.loc[month.roc_auc.lt(.5)].index
    if len(backwards):
        verdict_summary += (f" The month-only score is below 0.5 for {groups_text(backwards)}: year 1's monthly pattern runs the other "
                            f"way in year 2, so beating month-only is a low bar there and the chance test does most of the work.")
    old_cuts = {(str(row.group), row.year): row.cut_hours for row in v1_cuts.itertuples()}
    cut_lines = "\n".join(f"| {row.group} | {row.year} | {row.cut_hours:,} of {row.hours:,} ({old_cuts.get((row.group, row.year), np.nan):,}) | "
                          f"{row.outage_flag_hours:,} | {row.zero_ptdf_low_ram_hours:,} | {row.zero_ptdf_elements_with_ram} of {row.zero_ptdf_elements} | "
                          f"{row.share_of_cut_hours_with_event:.1%} | {row.share_of_year_events_in_cut:.1%} |" for row in cuts.itertuples())
    heavy = cuts.loc[cuts.share_of_year_events_in_cut.gt(.5)]
    cut_note = ("**Capacity-cut hours still hold most events for some groups:** "
                + "; ".join(f"group {group} {', '.join(f'{row.year} {row.share_of_year_events_in_cut:.0%}' for row in part.itertuples())}"
                            for group, part in heavy.groupby("group", sort=False)) + ".") if len(heavy) else \
        "No group has more than half of a year's events in capacity-cut hours."
    explore_lines = []
    group_forests = forests.set_index("group")
    for group, part in explore.groupby("group", sort=False):
        by = {(row.model, row.features): row for row in part.itertuples()}
        forest = by[("random forest", "B")]
        explore_lines.append(f"| {group} | `{forest.element}` | {forest.element_share_y1:.0%} | {forest.y2_events:,} | {cell(by[('month', 'calendar month')])} | "
                             f"{cell(forest)} | {pq(forest.p_week, forest.q_week)} | **{headline_text(forest)}** | "
                             f"{pq(forest.p_value, forest.q_value)} | {verdict_text(forest)} | {cell(group_forests.loc[group])} |")
    elements = explore.loc[explore.model.eq("random forest")].set_index("group")
    better = [group for group in elements.index if elements.roc_low[group] > group_forests.roc_high[group]]
    explore_note = ("No element's interval lies wholly above its group's, so on these numbers grouping isn't clearly what hurts." if not better else
                    "The element's interval lies wholly above the group's for " + "; ".join(
                        f"group {group}, where the element is {elements.verdict_week[group]} with week shuffles (q {elements.q_week[group]:.3f})"
                        for group in better) + ".") + " The element and group targets differ in event count, so compare them with care."
    hourly_nulls = nulls.loc[nulls.target.eq("group") & nulls.method.eq("hours")]
    weekly_nulls = nulls.loc[nulls.target.eq("group") & nulls.method.eq("weeks")]
    p95 = lambda frame: frame.groupby("group").roc_auc.agg(lambda values: np.nanpercentile(values, 95))
    shuffles = int(forests.shuffles.max())
    checks = notes + [
        f"- Hour-shuffled year 1 labels, {shuffles} per group: year 2 ROC-AUC averages {hourly_nulls.roc_auc.mean():.2f} across groups, "
        f"with group 95th percentiles from {p95(hourly_nulls).min():.2f} to {p95(hourly_nulls).max():.2f}.",
        f"- Week-shuffled year 1 labels, {int(forests.week_shuffles.max())} per group: year 2 ROC-AUC averages "
        f"{weekly_nulls.roc_auc.mean():.2f} across groups, with group 95th percentiles from {p95(weekly_nulls).min():.2f} to "
        f"{p95(weekly_nulls).max():.2f}."]
    year_hours = (pd.Timestamp(YEARS["y1"][1]) - pd.Timestamp(YEARS["y1"][0])) // pd.Timedelta(hours=1)
    no_zero = groups_text(sorted({row.group for row in cuts.itertuples() if row.zero_ptdf_elements == 0}, key=int))
    text = README.format(frozen=FROZEN, headline=headline(forests, set(explore.group)), cut=CUT_RATIO,
                         v1_max_cut=(v1_cuts.cut_hours / v1_cuts.hours).max(), v2_max_cut=(cuts.cut_hours / cuts.hours).max(),
                         shuffles=shuffles, null_trees=NULL_TREES, n_groups=len(forests), hour_mean=hourly_nulls.roc_auc.mean(),
                         week_mean=weekly_nulls.roc_auc.mean(), blocks=year_hours // WEEK, alpha=ALPHA, max_missing=MAX_RAM_MISSING,
                         boots=BOOTSTRAPS, family_repeats=FAMILY_REPEATS, column_repeats=COLUMN_REPEATS,
                         verdict_table="\n".join(verdict_lines), verdict_summary=verdict_summary, models_table="\n".join(model_lines),
                         models_summary=models_summary(results), versions="\n".join(versions), drivers="\n".join(drivers),
                         cuts=cut_lines, cut_note=cut_note, n_explore=explore.group.nunique(), explore="\n".join(explore_lines),
                         explore_note=explore_note, ram_timing=ram_timing_text(ram_check), week_p95_min=p95(weekly_nulls).min(),
                         week_p95_max=p95(weekly_nulls).max(), neighbour_links=NEIGHBOUR_LINKS, no_zero_ptdf=no_zero,
                         p_floor=f"{1 / shuffles:.3f}", checks="\n".join(checks))
    Path(path).write_text(text, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme-only", action="store_true", help="rebuild README.md and figures from the saved CSVs")
    parser.add_argument("--shuffles", type=int, default=SHUFFLES)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--groups", help="comma-separated subset of groups, for a quick trial run with --output-dir")
    parser.add_argument("--week-test", action="store_true", help="add the week-shuffle chance test to the saved results")
    args = parser.parse_args(argv)
    if args.week_test and args.readme_only:
        parser.error("choose --week-test or --readme-only")
    output = args.output_dir
    if args.groups and output.resolve() == HERE:
        parser.error("--groups is for trial runs; give a separate --output-dir")
    output.mkdir(parents=True, exist_ok=True)
    data = load_inputs()
    if args.groups:
        data["members"] = {group: data["members"][group] for group in args.groups.split(",")}
    if args.week_test:
        run_week_test(data, args.shuffles, output)
    elif not args.readme_only:
        run_all(data, args.shuffles, output)
    read = lambda name, base=output: pd.read_csv(base / name, dtype={"group": str, "element": str})
    results, explore, cuts, importance, nulls = (read(name) for name in
                                                 ["results.csv", "exploratory.csv", "capacity_cuts.csv", "importance.csv", "chance_test.csv"])
    v1, v1_cuts = read("results.csv", V1), read("capacity_cuts.csv", V1)
    plot_roc(results, output / "roc_auc.png")
    plot_importance(importance, output / "importance_heatmap.png")
    if "p_week" not in results.columns:
        print("Saved the model results. Now run with --week-test to add the headline chance test and write the README.")
        return
    plot_versions(v1, results, output / "v1_vs_v2.png")
    model_columns = set()
    for group, members in data["members"].items():
        for columns in feature_sets(data["inputs"].columns.tolist(), group_ram_columns(group, members)).values():
            model_columns |= set(columns)
    notes = [f"- Every model column passed the leakage guard: it belongs to a family known before the auction and names no "
             f"shadow price, flowFb, price, actual or label column ({data['inputs'].shape[1]} input columns checked).",
             f"- Month is in no model's inputs: {'month_local' not in model_columns} (it is used only by the month-only baseline).",
             f"- Rows per hour: inputs and labels cover the same {len(data['inputs']):,} hours."]
    write_readme(results, explore, cuts, importance, nulls, v1, v1_cuts, notes, output / "README.md")
    print(results[["group", "model", "features", "y2_events", "roc_auc", "roc_low", "roc_high", "p_week", "q_week", "verdict_week",
                   "p_value", "q_value", "verdict"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
