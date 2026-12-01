"""Step 4: hourly answer key of expensive congestion events per Louvain group.
Run from the project: python mothods/answer_key/answer_key.py"""
from math import ceil
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from main import BINDING_THRESHOLD, ZONES
from mothods.common import DATA

OTHER = "other"
MULTI, SINGLE = "multi-element community", "single-element community"
OTHER_LABEL = "other (rare elements, not a single bottleneck)"
QUANTILE = .95
MIN_PERIOD_EVENTS = 30
MIN_Y1_BINDING_HOURS = 100  # An element needs this many year 1 binding hours to fire step 7 events.
MIN_ELEMENT_THRESHOLD = 10.  # EUR/MW. An element's own threshold must reach this for it to fire step 7 events.
OUTAGE_PRICE = 1500.  # EUR/MW. Hourly shadow price at which a firing zero-PTDF element counts as an outage.
HVDC_MIN_SHARE, AC_MAX_SHARE = .8, .2  # Share of a group's event hours fired by zero-PTDF elements.
SWEPOL = "SVK|Svk_SwePol(SE4>PL)"
OTHER_FLAG_SHARE = .10  # Our own cutoff for calling the "other" share large.
WINTERS = {"winter1": ("2024-12-01", "2025-03-01"), "winter2": ("2025-12-01", "2026-03-01")}  # UTC, end exclusive
YEARS = {"y1": ("2024-10-30", "2025-10-01"), "y2": ("2025-10-01", "2026-10-01")}  # UTC, end exclusive


def binding_rows(jao, threshold=BINDING_THRESHOLD):
    """Physical rows with a positive shadow price, and the number of negative physical rows left out."""
    physical = jao.loc[jao.is_physical]
    negative = int(physical.shadowPrice.lt(-threshold).sum())
    return physical.loc[physical.shadowPrice.gt(threshold)].copy(), negative


def hourly_rollup(binding, duration):
    """Duration-weighted mean shadow price per element and hour; intervals without a row count as 0.

    An element can have several binding CNECs in one interval (different contingencies); they are added together."""
    if duration.index.has_duplicates or not duration.index.is_monotonic_increasing:
        raise ValueError("Interval timestamps must be unique and sorted")
    if not duration.resample("h").sum().eq(1).all():
        raise ValueError("Missing or overlapping JAO intervals")
    if not binding.timestamp.isin(duration.index).all():
        raise ValueError("Binding rows outside the interval timeline")
    rows = pd.DataFrame({"timestamp": binding.timestamp.dt.floor("h"), "element_id": binding.element_id,
                         "shadow_price": binding.shadowPrice * duration.reindex(binding.timestamp).to_numpy()})
    return rows.groupby(["timestamp", "element_id"], as_index=False).shadow_price.sum()


def group_hours(hourly, membership):
    """One row per group and hour in which the group binds. Elements outside membership go to "other"."""
    rows = hourly.assign(group=hourly.element_id.map(membership).fillna(OTHER))
    # Sorted so "first" is the element with the highest price; ties resolve alphabetically.
    rows = rows.sort_values(["timestamp", "group", "shadow_price", "element_id"], ascending=[True, True, False, True])
    return rows.groupby(["timestamp", "group"], as_index=False).agg(
        sp_max=("shadow_price", "max"), sp_sum=("shadow_price", "sum"),
        n_binding_elements=("element_id", "size"), top_element=("element_id", "first"))


def add_events(group_hourly, quantile=QUANTILE):
    """Full-period descriptive key: per group, threshold = quantile of sp_max over binding hours. Event = sp_max >= threshold."""
    binding = group_hourly.loc[group_hourly.sp_max.gt(0)]
    thresholds = binding.groupby("group").sp_max.quantile(quantile).rename("threshold")
    return binding.assign(event=binding.sp_max.ge(binding.group.map(thresholds))), thresholds


def event_table(marked, hours, groups, unlabelled=()):
    """Every hour of the timeline by every group, 1 where the group had an event. Unlabelled groups stay blank."""
    hits = marked.loc[marked.event]
    table = pd.crosstab(hits.timestamp, hits.group).reindex(index=hours, columns=groups, fill_value=0).astype(int)
    if table.gt(1).any().any():
        raise ValueError("A group has more than one row in an hour")
    for group in unlabelled:
        table[group] = pd.NA
    table.index.name, table.columns.name = "timestamp", None
    return table


def in_window(timestamps, window):
    start, end = (pd.Timestamp(day, tz="UTC") for day in window)
    return (timestamps >= start) & (timestamps < end)


def group_order(groups):
    """Communities numerically, then "other" last."""
    return sorted(set(groups) - {OTHER}, key=int) + [OTHER]


def summary_table(marked, thresholds, nodes, other_elements):
    rows = []
    for group in group_order(nodes.group):
        names = sorted(other_elements) if group == OTHER else sorted(nodes.element_id[nodes.group.eq(group)])
        data = marked.loc[marked.group.eq(group)]
        hits = data.loc[data.event]
        row = {"group": group, "group_type": OTHER_LABEL if group == OTHER else MULTI if len(names) > 1 else SINGLE,
               "n_elements": len(names), "members": ";".join(names),
               "tsos": ";".join(sorted({name.split("|", 1)[0] for name in names})),
               "binding_hours": len(data), "threshold": thresholds.get(group, np.nan), "event_hours": len(hits)}
        for name, window in WINTERS.items():
            row[f"event_hours_{name}"] = int(in_window(hits.timestamp, window).sum())
        row["top_event_element"] = hits.top_element.mode().iloc[0] if len(hits) else pd.NA
        rows.append(row)
    return pd.DataFrame(rows)


def zero_ptdf_elements(binding):
    """Elements whose PTDF is exactly zero on every zone in every binding row."""
    columns = [column for column in binding if column.startswith("ptdf_")]
    largest = binding[columns].abs().max(axis=1).groupby(binding.element_id).max()
    return set(largest.index[largest.eq(0)])


def element_thresholds(hourly, membership, zero_ptdf, quantile=QUANTILE):
    """One row per binding element: its year 1 binding hours and threshold, and whether it may fire step 7 events.

    For zero-PTDF elements, year 1 hours at or above OUTAGE_PRICE are removed first, so the threshold and both cutoffs
    describe normal operation. Otherwise their thresholds sit above OUTAGE_PRICE and every event they fire is an outage."""
    year1 = hourly.loc[in_window(hourly.timestamp, YEARS["y1"])]
    removed = year1.element_id.isin(zero_ptdf) & year1.shadow_price.ge(OUTAGE_PRICE)
    normal = year1.loc[~removed].groupby("element_id").shadow_price
    table = pd.DataFrame({"binding_hours_y1": normal.size(), "outage_hours_removed_y1": year1.loc[removed].groupby("element_id").size(),
                          "threshold": normal.quantile(quantile)}) \
        .reindex(sorted(hourly.element_id.unique())).rename_axis("element_id").reset_index()
    for column in ["binding_hours_y1", "outage_hours_removed_y1"]:
        table[column] = table[column].fillna(0).astype(int)  # Counts: no rows means 0 hours.
    table.insert(1, "group", table.element_id.map(membership).fillna(OTHER))
    table.insert(2, "type", table.element_id.isin(zero_ptdf).map({True: "zero-PTDF", False: "AC"}))
    enough_hours, high_enough = table.binding_hours_y1.ge(MIN_Y1_BINDING_HOURS), table.threshold.ge(MIN_ELEMENT_THRESHOLD)
    table["qualifies"] = enough_hours & high_enough
    table["reason_excluded"] = np.select([~enough_hours, ~high_enough],
                                         [f"under {MIN_Y1_BINDING_HOURS} year 1 binding hours", f"threshold under {MIN_ELEMENT_THRESHOLD:g} EUR/MW"], default="")
    return table


def mark_element_events(group_rows, hourly, elements):
    """Add step 7 labels to the group-hour table. A group has an event when any qualifying member is at or above its own
    threshold. Outage: a firing element has zero PTDFs and an hourly shadow price of at least OUTAGE_PRICE. The main step 7
    target, event_y1_market, is an event that is not an outage. Groups with no qualifying member stay blank."""
    qualifying = elements.loc[elements.qualifies].set_index("element_id")
    fired = hourly.loc[hourly.element_id.isin(qualifying.index)]
    fired = fired.loc[fired.shadow_price.ge(fired.element_id.map(qualifying["threshold"]))]
    fired = fired.assign(group=fired.element_id.map(qualifying["group"]),
                         outage=fired.element_id.map(qualifying["type"]).eq("zero-PTDF") & fired.shadow_price.ge(OUTAGE_PRICE))
    fired = fired.sort_values(["timestamp", "group", "shadow_price", "element_id"], ascending=[True, True, False, True])
    firing = fired.groupby(["timestamp", "group"], as_index=False).agg(
        n_firing_elements=("element_id", "size"), firing_elements=("element_id", ";".join), outage=("outage", "any"))
    marked = group_rows.merge(firing, how="left", on=["timestamp", "group"])
    labelled = marked.group.isin(qualifying["group"])
    marked["event_y1"] = marked.n_firing_elements.notna().astype("boolean").where(labelled)
    marked["outage"] = marked.outage.eq(True).astype("boolean").where(labelled)
    marked["n_firing_elements"] = marked.n_firing_elements.fillna(0).astype("Int64").where(labelled)
    marked["event_y1_market"] = marked.event_y1 & ~marked.outage
    return marked


def zero_ptdf_share(firing_elements, zero_ptdf):
    """Share of event hours in which at least one firing element has zero PTDFs."""
    fired = firing_elements.str.split(";")
    return fired.map(lambda names: any(name in zero_ptdf for name in names)).mean() if len(fired) else np.nan


def link_label(share):
    if pd.isna(share):
        return np.nan
    return "HVDC" if share >= HVDC_MIN_SHARE else "AC" if share <= AC_MAX_SHARE else "Mixed"


def year_one_table(marked, elements, summary):
    """One row per group for the step 7 labels: per year, event hours (all and market), share of binding hours and outage hours."""
    rows = []
    zero_ptdf = set(elements.loc[elements["type"].eq("zero-PTDF"), "element_id"])
    for _, info in summary.iterrows():
        group = info["group"]
        data = marked.loc[marked.group.eq(group)]
        qualifying = elements.loc[elements["group"].eq(group) & elements.qualifies]
        labelled = len(qualifying) > 0
        fired = data.loc[data.event_y1.fillna(False), "firing_elements"]
        fired_market = data.loc[data.event_y1_market.fillna(False), "firing_elements"]
        firing = fired.str.split(";").explode()
        market_share = np.nan if group == OTHER else zero_ptdf_share(fired_market, zero_ptdf)
        row = {"group": group, "group_type": info["group_type"], "link_type": link_label(market_share),  # Describes the step 7 target.
               "zero_ptdf_market_event_share": market_share,
               "zero_ptdf_event_share": np.nan if group == OTHER else zero_ptdf_share(fired, zero_ptdf),
               "top_event_element": firing.mode().iloc[0] if len(firing) else np.nan,
               "n_elements": info["n_elements"], "n_qualifying_elements": len(qualifying),
               "threshold_min": qualifying.threshold.min(), "threshold_max": qualifying.threshold.max()}
        for year, window in YEARS.items():
            part = data.loc[in_window(data.timestamp, window)]
            events, market, outages = int(part.event_y1.sum()), int(part.event_y1_market.sum()), int(part.outage.sum())
            row[f"binding_hours_{year}"] = len(part)
            row[f"event_hours_{year}"] = events if labelled else np.nan
            row[f"event_share_{year}"] = events / len(part) if labelled and len(part) else np.nan
            row[f"market_event_hours_{year}"] = market if labelled else np.nan
            row[f"market_event_share_{year}"] = market / len(part) if labelled and len(part) else np.nan
            row[f"outage_hours_{year}"] = outages if labelled else np.nan
            row[f"outage_share_{year}"] = outages / events if events else np.nan
        rows.append(row)
    table = pd.DataFrame(rows).astype({f"{kind}_hours_{year}": "Int64" for kind in ["event", "market_event", "outage"] for year in YEARS})
    enough = table.market_event_hours_y1.ge(MIN_PERIOD_EVENTS).fillna(False) & table.market_event_hours_y2.ge(MIN_PERIOD_EVENTS).fillna(False)
    table.insert(2, "step7_group", (enough & table.group.ne(OTHER)).astype(bool))
    return table


def partial_hour_share(binding, membership, window):
    """Share of a window's binding group-hours in which the group bound for fewer than four quarter-hours."""
    rows = binding.loc[in_window(binding.timestamp, window)]
    keys = [rows.timestamp.dt.floor("h").rename("hour"), rows.element_id.map(membership).fillna(OTHER).rename("group")]
    return rows.timestamp.groupby(keys).nunique().lt(4).mean()


def year_one_lines(table, elements, hourly, hours):
    """Printable results for the step 7 labels, reading the saved file back."""
    saved = pd.read_csv(HERE / "events_y1.csv", index_col="timestamp", parse_dates=["timestamp"])
    qualifying = elements.loc[elements.qualifies].set_index("element_id")
    enough_hours = elements.binding_hours_y1.ge(MIN_Y1_BINDING_HOURS)
    year1 = hourly.loc[in_window(hourly.timestamp, YEARS["y1"]) & hourly.element_id.isin(qualifying.index)]
    year1 = year1.loc[~(year1.element_id.map(qualifying["type"]).eq("zero-PTDF") & year1.shadow_price.ge(OUTAGE_PRICE))]
    fires = year1.shadow_price.ge(year1.element_id.map(qualifying["threshold"])).groupby(year1.element_id).sum()
    zero = elements.loc[elements["type"].eq("zero-PTDF") & elements["group"].ne(OTHER)]
    within = fires.sub(.05 * qualifying.binding_hours_y1.reindex(fires.index)).abs().le(1)
    lines = [f"h. Step 7 labels: events_y1.csv has {len(saved):,} rows, duplicates {int(saved.index.has_duplicates)}, "
             f"matches timeline {saved.index.as_unit(hours.unit).equals(hours)}",
             f"   elements: {len(elements)} bind at all; {int(enough_hours.sum())} have at least {MIN_Y1_BINDING_HOURS} year 1 binding hours; "
             f"{int(elements.qualifies.sum())} also have a threshold of at least {MIN_ELEMENT_THRESHOLD:g} EUR/MW and qualify",
             f"   grouped elements only (excluding other): {int((enough_hours & elements['group'].ne(OTHER)).sum())} have the hours; "
             f"{int((elements.qualifies & elements['group'].ne(OTHER)).sum())} qualify",
             f"   grouped zero-PTDF elements: {len(zero)}; {int(zero.qualifies.sum())} qualify after removing {int(zero.outage_hours_removed_y1.sum()):,} year 1 hours "
             f"at or above {OUTAGE_PRICE:,.0f} EUR/MW",
             f"   qualifying elements whose year 1 firing hours (outside removed hours) are within 1 hour of 5% of their binding hours: {int(within.sum())} of {len(within)}",
             "   groups with no qualifying element, so a blank column: " + (", ".join(table.loc[table.n_qualifying_elements.eq(0), "group"]) or "none"),
             f"   step 7 groups: at least {MIN_PERIOD_EVENTS} market event hours in each year, excluding other",
             "   (type, zero-PTDF share of market events; qualifying of all elements; per year: market event hours, share of binding hours; all event hours; outage share of event hours):"]
    for row in table.loc[table.step7_group].itertuples():
        lines.append(f"   group {row.group} ({row.link_type}, {row.zero_ptdf_market_event_share:.0%}; {row.n_qualifying_elements} of {row.n_elements}): "
                     f"year 1 {row.market_event_hours_y1}, {row.market_event_share_y1:.1%}; all {row.event_hours_y1}; outage {row.outage_share_y1:.1%}; "
                     f"year 2 {row.market_event_hours_y2}, {row.market_event_share_y2:.1%}; all {row.event_hours_y2}; outage {row.outage_share_y2:.1%}")
    outages = table.loc[table.outage_hours_y1.fillna(0).add(table.outage_hours_y2.fillna(0)).gt(0)]
    lines.append(f"   groups with outage hours (zero-PTDF firing element at or above {OUTAGE_PRICE:,.0f} EUR/MW), share of event hours:")
    for row in outages.itertuples():
        lines.append(f"   group {row.group}: year 1 {row.outage_hours_y1} of {row.event_hours_y1}, year 2 {row.outage_hours_y2} of {row.event_hours_y2}; "
                     f"both years {(row.outage_hours_y1 + row.outage_hours_y2) / (row.event_hours_y1 + row.event_hours_y2):.1%}")
    return lines


def other_top_share(hourly, other_elements, share=.01):
    """How much of the most expensive share of binding element-hours belongs to "other"."""
    cutoff = hourly.shadow_price.quantile(1 - share)
    top = hourly.loc[hourly.shadow_price.ge(cutoff)]
    in_other = top.element_id.isin(other_elements)
    return {"n": len(top), "cutoff": cutoff, "count_share": in_other.mean(),
            "value_share": top.shadow_price[in_other].sum() / top.shadow_price.sum()}


def blank_price_check(blanks, rmse, duration, share=.10):
    """Do intervals with more blank JAO shadow prices reconstruct zonal prices worse?"""
    data = pd.DataFrame({"blanks": blanks, "rmse": rmse, "duration": duration})
    if data.isna().any().any():
        raise ValueError("Blank counts, RMSE and durations must cover the same intervals")
    low, high = data.blanks.quantile([share, 1 - share])
    top, bottom = data.loc[data.blanks.ge(high)], data.loc[data.blanks.le(low)]
    cov = np.cov(data.blanks, data.rmse, aweights=data.duration)
    return {"pearson": data.blanks.corr(data.rmse), "spearman": data.blanks.rank().corr(data.rmse.rank()),
            "pearson_weighted": cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]),
            "low": low, "high": high, "n_top": len(top), "n_bottom": len(bottom),
            "top_rmse": top.rmse.mean(), "bottom_rmse": bottom.rmse.mean(),
            "top_rmse_weighted": np.average(top.rmse, weights=top.duration),
            "bottom_rmse_weighted": np.average(bottom.rmse, weights=bottom.duration),
            "top_quarter_share": top.duration.eq(.25).mean(), "bottom_quarter_share": bottom.duration.eq(.25).mean(),
            # Blank counts step up with the 15-minute switch, so the extremes can mostly compare the two periods.
            "within": [{"duration": hours, "n": len(part), "pearson": part.blanks.corr(part.rmse),
                        "spearman": part.blanks.rank().corr(part.rmse.rank()), "mean_rmse": part.rmse.mean()}
                       for hours, part in data.groupby("duration")]}


def group_ptdf_stats(binding, duration, marked, membership):
    """Per group, over its event hours: (a) PTDF range across zones on the top element, using its
    highest-priced binding CNEC that hour; (b) max minus min across zones of the group's own -PTDF x shadow price."""
    columns = [column for column in binding if column.startswith("ptdf_")]
    if binding[columns].isna().any().any():
        raise ValueError("Missing PTDFs on binding rows")
    rows = binding.assign(hour=binding.timestamp.dt.floor("h"), group=binding.element_id.map(membership).fillna(OTHER))
    rows["ptdf_range"] = rows[columns].max(axis=1) - rows[columns].min(axis=1)
    top_cnec = rows.sort_values("shadowPrice", ascending=False).drop_duplicates(["hour", "element_id"])
    # Weighted by duration within the hour, so it compares directly with hourly mean prices.
    terms = rows[columns].mul(-rows.shadowPrice * duration.reindex(rows.timestamp).to_numpy(), axis=0)
    by_hour = terms.groupby([rows.hour, rows.group]).sum()
    own = (by_hour.max(axis=1) - by_hour.min(axis=1)).rename("own_contribution").reset_index()
    events = marked.loc[marked.event, ["timestamp", "group", "top_element"]] \
        .merge(top_cnec[["hour", "element_id", "ptdf_range"]], left_on=["timestamp", "top_element"], right_on=["hour", "element_id"], how="left") \
        .drop(columns="hour").merge(own, left_on=["timestamp", "group"], right_on=["hour", "group"], how="left")
    if events[["ptdf_range", "own_contribution"]].isna().any().any():
        raise ValueError("Event hours without matching binding rows")
    return events.groupby("group").agg(ptdf_range_median=("ptdf_range", "median"),
                                       own_contribution_median=("own_contribution", "median"),
                                       own_contribution_mean=("own_contribution", "mean"))


def spread_table(marked, spread, groups, ptdf_stats):
    """Nordic price spread in event hours against the group's other binding hours, plus PTDF diagnostics."""
    rows = []
    for group in groups:
        data = marked.loc[marked.group.eq(group)]
        values, is_event = spread.reindex(data.timestamp).to_numpy(), data.event.to_numpy()
        event, rest = pd.Series(values[is_event]), pd.Series(values[~is_event])
        rows.append({"group": group, "event_hours": len(event), "other_binding_hours": len(rest),
                     "mean_event": event.mean(), "mean_other": rest.mean(),
                     "median_event": event.median(), "median_other": rest.median()})
    table = pd.DataFrame(rows).join(ptdf_stats, on="group")
    table["wider"] = table.mean_event.gt(table.mean_other) & table.median_event.gt(table.median_other)
    return table


def plot_monthly(events, summary):
    multi = summary.loc[summary.group_type.eq(MULTI)]
    monthly = events[multi.group.tolist()].resample("MS").sum()
    x = np.arange(len(monthly))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#c3c2b7", "text.color": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    rows = ceil(len(multi) / 2)
    fig, axes = plt.subplots(rows, 2, figsize=(11, 2.1 * rows + 1), sharex=True, sharey=True, squeeze=False)
    for ax, (_, row) in zip(axes.flat, multi.iterrows()):
        for window in WINTERS.values():
            inside = np.flatnonzero(in_window(monthly.index, window))
            ax.axvspan(inside[0] - .5, inside[-1] + .5, color="#efeee9", linewidth=0, zorder=0)
        ax.grid(axis="y", color="#e1e0d9", linewidth=.7, zorder=1)
        ax.bar(x, monthly[row["group"]], width=.7, color="#2a78d6", zorder=2)
        ax.tick_params(length=0)
        top = str(row["top_event_element"]).split("|", 1)[-1]
        top = top if len(top) <= 36 else top[:35] + "…"
        ax.set_title(f"Group {row['group']} ({row['n_elements']} elements), mostly {top}", loc="left", fontsize=9.5)
    for ax in axes.flat[len(multi):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Event hours", color="#52514e")
    for ax in axes[-1]:
        ax.set_xticks(x[::3], monthly.index[::3].strftime("%b %y"))
        ax.tick_params(labelbottom=True)
    fig.suptitle("Expensive congestion events per month, by multi-element community", x=.01, ha="left", fontsize=13)
    fig.text(.01, .01, "Event: sp_max at or above the group's 95th percentile of binding hours, full period. "
                       "Shaded: winter 1 and winter 2. October 2024 covers only two days.", color="#52514e", fontsize=8.5)
    fig.tight_layout(rect=(0, .035, 1, .97))
    fig.savefig(HERE / "events_by_month.png", dpi=180, facecolor="white")
    plt.close(fig)


def format_group(group, summary):
    row = summary.loc[summary.group.eq(group)].iloc[0]
    return f"{group}: {row['event_hours_winter1']} / {row['event_hours_winter2']} ({row['group_type']})"


def run_checks(events, hours, nodes, marked, binding, duration, hourly, other_elements, spread, ptdf_stats, blank):
    """Checks a-f. Read the saved files back where that makes the check stronger. Returns printable lines."""
    lines = []
    def say(text=""):
        print(text, flush=True)
        lines.append(text)

    saved = pd.read_csv(HERE / "events.csv", index_col="timestamp", parse_dates=["timestamp"])
    steps = saved.index.to_series().diff().dropna()
    say(f"a. events.csv: {len(saved):,} rows, duplicates {int(saved.index.has_duplicates)}, gaps {int(steps.ne(pd.Timedelta(hours=1)).sum())}, "
        f"matches timeline {saved.index.as_unit(hours.unit).equals(hours)}, values only 0/1 {bool(saved.isin([0, 1]).all().all())}")

    summary = pd.read_csv(HERE / "thresholds.csv", dtype={"group": str})
    communities = summary.loc[summary.group.ne(OTHER)]
    members = [name for text in communities.members for name in text.split(";")]
    say(f"b. Group members: {len(members)} listed, {len(set(members))} unique, equals nodes.csv {set(members) == set(nodes.element_id)}, "
        f"nodes.csv size {nodes.element_id.nunique()}; members with no binding rows in jao.csv: {len(set(members) - set(binding.element_id))}; "
        f"communities with no binding hours: {int(communities.binding_hours.eq(0).sum())}")

    expected = .05 * summary.binding_hours
    off = summary.loc[summary.event_hours.sub(expected).abs().gt(1)]
    say(f"c. Event hours vs 5% of binding hours: {len(summary) - len(off)} of {len(summary)} groups within 1 hour of 5%; outside (ties): "
        + (", ".join(f"{r.group} ({r.event_hours}/{r.binding_hours})" for r in off.itertuples()) or "none"))

    weighted = binding.shadowPrice * duration.reindex(binding.timestamp).to_numpy()
    is_other = binding.element_id.isin(other_elements).to_numpy()
    share = weighted[is_other].sum() / weighted.sum()
    flag = f"FLAG: above our {OTHER_FLAG_SHARE:.0%} cutoff, rare but expensive elements are being missed" if share > OTHER_FLAG_SHARE else "not flagged"
    say(f"d. Coverage of duration-weighted shadow price: grouped {1 - share:.1%}, other {share:.1%} ({len(other_elements)} elements); {flag}")
    top = weighted[is_other].groupby(binding.element_id[is_other]).sum().sort_values(ascending=False).head(5)
    for name, value in top.items():
        say(f"   other, largest: {name}: {value / weighted.sum():.2%}")
    expensive = other_top_share(hourly, other_elements)
    say(f"   top 1% most expensive binding element-hours ({expensive['n']:,} at or above {expensive['cutoff']:.1f} EUR/MW): "
        f"other is {expensive['count_share']:.1%} of them and {expensive['value_share']:.1%} of their shadow price")

    multi = communities.loc[communities.group_type.eq(MULTI), "group"].tolist()
    table = spread_table(marked, spread, summary.group.tolist(), ptdf_stats)
    say("e. Nordic spread (max-min across 12 zones, EUR/MWh), event vs other binding hours, with PTDF diagnostics over event hours:")
    say("   ptdf range = median max-min PTDF across zones on the top element; own = max-min across zones of the group's -PTDF x shadow price")
    for row in table.itertuples():
        say(f"   group {row.group}: mean {row.mean_event:.1f} vs {row.mean_other:.1f}; median {row.median_event:.1f} vs {row.median_other:.1f}; "
            f"ptdf range {row.ptdf_range_median:.3f}; own median {row.own_contribution_median:.1f}, own mean {row.own_contribution_mean:.1f} "
            f"({row.event_hours} event hours, {row.other_binding_hours} other)")
    say("   multi-element communities not wider on both mean and median: "
        + (", ".join(table.loc[table.group.isin(multi) & ~table.wider, "group"]) or "none"))

    candidates = summary.loc[summary.event_hours_winter1.ge(MIN_PERIOD_EVENTS) & summary.event_hours_winter2.ge(MIN_PERIOD_EVENTS), "group"]
    say(f"f. Groups with at least {MIN_PERIOD_EVENTS} event hours in both winters (winter 1 / winter 2), full-period thresholds:")
    for group in candidates:
        say("   " + format_group(group, summary))
    if candidates.empty:
        say("   none")

    say("g. Blank JAO shadow prices vs price reconstruction RMSE (intervals.csv, price_decomposition/validation.csv):")
    say(f"   correlation per interval: Pearson {blank['pearson']:.3f}, Spearman {blank['spearman']:.3f}, duration-weighted Pearson {blank['pearson_weighted']:.3f}")
    say(f"   mean RMSE, top 10% of intervals by blank count (>= {blank['high']:.0f} blanks, n={blank['n_top']:,}): {blank['top_rmse']:.3f} EUR/MWh "
        f"(duration-weighted {blank['top_rmse_weighted']:.3f})")
    say(f"   mean RMSE, bottom 10% of intervals by blank count (<= {blank['low']:.0f} blanks, n={blank['n_bottom']:,}): {blank['bottom_rmse']:.3f} EUR/MWh "
        f"(duration-weighted {blank['bottom_rmse_weighted']:.3f})")
    say(f"   caution: the top 10% are {blank['top_quarter_share']:.0%} quarter-hourly and the bottom 10% are {blank['bottom_quarter_share']:.0%} quarter-hourly, "
        "so that contrast partly compares the two periods. Within each period:")
    for part in blank["within"]:
        say(f"   {'hourly' if part['duration'] == 1 else 'quarter-hourly'} intervals (n={part['n']:,}): Pearson {part['pearson']:.3f}, "
            f"Spearman {part['spearman']:.3f}, mean RMSE {part['mean_rmse']:.3f} EUR/MWh")
    return lines, summary


README = """# Answer key of expensive congestion events (step 4)

Run from the project folder:

```powershell
.\\.venv\\Scripts\\python.exe mothods\\answer_key\\answer_key.py
```

For every hour and congestion group, this marks whether the group had an expensive binding event. Later steps test
whether information known before the auction predicts these events. This file is generated by the script, so the
results below always match the last run. Timestamps are UTC.

## Method

1. Binding rows are physical rows with shadowPrice > 1e-6. Negative physical rows are counted and left out.
2. Groups are the Louvain communities in `mothods/graph_clustering/nodes.csv`. Binding elements not listed there go to
   `other`: elements too rare for the Apriori support cutoff. **`other` is not a single bottleneck.**
3. Each element's hourly price is its duration-weighted mean over the hour, with non-binding intervals counted as 0.
   Binding CNECs of the same element in the same interval are added together.
4. Group-hour values: `sp_max` (highest hourly element price), `sp_sum`, `n_binding_elements`, `top_element`.
5. Threshold: the 95th percentile of `sp_max` over the group's binding hours. Event means `sp_max >= threshold`.

**These full-period thresholds make a descriptive key.** Step 7 uses the year 1 labels described below instead.

## Assumptions to check

- Blank JAO shadow prices are treated as non-binding, as in the rest of the project: `jao.csv` only holds nonzero rows.
  Check g below tests whether intervals with more blanks reconstruct prices worse.
- Winter windows run from 1 December to 28 February inclusive, in UTC.
- The `other` coverage flag uses a {flag_share:.0%} cutoff, chosen for this check. Spreads count as wider only if both
  mean and median are higher.
- The PTDF range in check e uses the top element's highest-priced binding CNEC in each event hour. The group's own
  contribution sums every binding row of the group, averaged over the hour by duration.

## Step 7 labels (per-element thresholds from year 1)

Each element's threshold is the 95th percentile of its own hourly shadow price over its year 1 binding hours (2024-10-30
to 2025-09-30), applied unchanged to year 2 (2025-10-01 to 2026-09-30). A group has an event in an hour when any
qualifying member is at or above its own threshold, so one high-priced member no longer decides every event in its group.
`event_y1` and `events_y1.csv` hold all of these events. **The main step 7 target is `event_y1_market`**
(`events_y1_market.csv`): events that are not outages. The full-period `event` column and `events.csv` stay as the
descriptive version.

**Assumptions.** An element can fire events only if it has at least {min_hours} year 1 binding hours and its threshold is
at least {min_threshold:g} EUR/MW. For zero-PTDF elements, year 1 hours at or above {outage_price:,.0f} EUR/MW are removed
before the threshold and both cutoffs are applied, so the threshold reflects normal operation. Without this, most of their
thresholds were around 1,650 EUR/MW and every event they fired was an outage, so market events on those links could not be
found. `element_thresholds_y1.csv` lists every element's threshold, the hours removed and why an element was excluded. A
group with no qualifying member has no labels, so its columns are blank rather than 0.

**Outage flag.** The `outage` column in `group_hourly.csv` marks event hours where a firing element has zero PTDFs on all
12 zones and an hourly shadow price of at least {outage_price:,.0f} EUR/MW. Outage events stay in that column for step 6.
`thresholds_y1.csv` reports these hours and their share of event hours per group and year.

Step 7 uses the groups with at least {min_events} market event hours in both years, excluding `other`: {step7}. In
`thresholds_y1.csv`, `zero_ptdf_market_event_share` is the share of a group's market event hours, over both years, in which
at least one firing element has zero PTDFs on all 12 zones in every binding row. `link_type` is `HVDC` when that share is at
least {hvdc_share:.0%}, `AC` when it is at most {ac_share:.0%}, and `Mixed` otherwise, so it describes the step 7 target. It is
blank for `other`, which is not a single link, and for groups with no market events. `zero_ptdf_event_share` is the same
share over all events, including outages.

- **The thresholds are fixed EUR/MW levels, so event rates can shift in year 2.** For example, the SwePol group (group
  {swepol_group}) is at {swepol_share:.0%} of its binding hours in year 2. We read this as a real change in conditions rather
  than an effect of the 15-minute switch: that group's median `sp_max` is {swepol_year1:,.0f} EUR/MW in year 1 and
  {swepol_peak:,.0f} EUR/MW in February to April 2026, months after the switch. The ~1,700 EUR/MW level appears to mark
  hours when a zero-PTDF link had no usable capacity; RAM data will test this. For SwePol it coincides with planned
  maintenance (22 Sep–3 Oct 2025 in the data; the MNI notice gave 22 Sep–1 Oct, so the outage may have run over) and
  with a cable fault reported by PSE on the night of 13 Feb 2026. The jump starts with the 13 Feb delivery day, which was
  auctioned before the reported fault, so that timing isn't fully explained. Shadow prices during the fault (about 1,700
  EUR/MW) are far above any plausible SE4-PL price gap, so treat them as a capacity-cut signal, not a euro value. Step 7
  will be judged mainly on ranking (ROC-AUC), which does not depend on the base rate, and we will report base rates for
  each year.
- **The two winters differ.** The SwePol–Baltic Cable–Snitt 2 pattern, a k-means cluster, covers about 73% of winter 1
  hours and about 0.2% of winter 2 hours. Within this pattern the three bind 84%, 77% and 48% of the time; all three bind
  in the same hour in 25% of winter 1 hours.
- **The year split coincides with the 15-minute switch** at {switch} UTC, so the last two hours of year 1 are already
  quarter-hourly. Hourly averaging makes the years comparable on the same hourly scale, but this remains a confound.
  Only after the switch can a group bind for part of an hour, which lowers its hourly value: {partial:.0%} of year 2
  binding group-hours bound for fewer than four quarters.

## Limitation of the Phase 1 attribution

HVDC links (SwePol, NordBalt, Baltic Cable, Konti-Skan, Fenno-Skan, SydVästlänken, EstLink) have zero PTDFs on all 12 real
zones in `jao.csv`. Their limits most likely act through virtual-zone PTDF columns, which `main.py` drops by keeping only
the 12 real-zone columns. The raw JAO files are not on this machine, so those columns could not be inspected.

As a result, the Phase 1 attribution table (`mothods/price_decomposition/attribution.csv`) gives these links zero direct
contribution even when they bind. **A zero there does not mean the link is unimportant.** This limits how the attribution
can be read, not the price reconstruction itself: the 12 zonal prices still reconstruct with a median RMSE of
{median_rmse:.2f} EUR/MWh without those columns.

## Outputs

| File | Contents |
| --- | --- |
| `events.csv` | Every hour by every group, 1 for an event and 0 otherwise |
| `group_hourly.csv` | Long format, binding hours only: timestamp, group, sp_max, sp_sum, n_binding_elements, top_element, event, and the step 7 columns event_y1, n_firing_elements, firing_elements, outage, event_y1_market |
| `thresholds.csv` | One row per group: type, members, TSOs, binding hours, threshold, event hours overall and per winter, most frequent event element |
| `events_by_month.png` | Event hours per month for the multi-element communities |
| `events_y1_market.csv` | **Main step 7 target:** like `events.csv`, using the per-element year 1 rule and leaving out outage hours; blank for groups with no qualifying element |
| `events_y1.csv` | All per-element year 1 events, including outage hours; blank for groups with no qualifying element |
| `element_thresholds_y1.csv` | One row per binding element: group, type, year 1 binding hours and outage hours removed (zero-PTDF elements only), threshold, whether it qualifies and why not |
| `thresholds_y1.csv` | One row per group: step 7 flag, link type and zero-PTDF event shares, qualifying elements, threshold range and, per year, binding hours, event and market event hours with their shares of binding hours, outage hours and outage share of event hours |

## Results of the last run

```text
{results}
```
"""


def main():
    jao = pd.read_csv(DATA / "jao.csv", usecols=["timestamp", "shadowPrice", "element_id", "is_physical"] + [f"ptdf_{zone}" for zone in ZONES],
                      parse_dates=["timestamp"])
    if jao.is_physical.dtype != bool:
        raise ValueError("Expected True/False in is_physical")
    intervals = pd.read_csv(DATA / "intervals.csv", index_col="timestamp", parse_dates=["timestamp"])
    duration = intervals.duration_hours
    nodes = pd.read_csv(HERE.parent / "graph_clustering/nodes.csv")
    nodes["group"] = nodes.community.astype(str)
    if nodes.element_id.duplicated().any():
        raise ValueError("An element appears in two communities")

    binding, negative = binding_rows(jao)
    notes = [f"Physical binding rows kept: {len(binding):,}. Physical rows below -1e-6, left out: {negative:,}."]
    repeats = binding.groupby(["timestamp", "element_id"]).size().gt(1)
    notes.append(f"Element-intervals with more than one binding CNEC (summed): {int(repeats.sum()):,} of {len(repeats):,} ({repeats.mean():.1%}).")
    notes.append(f"Blank JAO shadow prices treated as non-binding: {intervals.missing_shadow_prices.sum():,} of {intervals.rows.sum():,} CNEC rows.")
    for note in notes:
        print(note, flush=True)

    hourly = hourly_rollup(binding, duration)
    hours = duration.resample("h").sum().index
    other_elements = set(hourly.element_id) - set(nodes.element_id)
    membership = nodes.set_index("element_id").group
    group_rows = group_hours(hourly, membership)
    marked, thresholds = add_events(group_rows)
    elements = element_thresholds(hourly, membership, zero_ptdf_elements(binding))
    step7_columns = ["event_y1", "n_firing_elements", "firing_elements", "outage", "event_y1_market"]
    marked = marked.merge(mark_element_events(group_rows, hourly, elements)[["timestamp", "group"] + step7_columns], how="left", on=["timestamp", "group"])
    groups = group_order(nodes.group)
    rank = {group: i for i, group in enumerate(groups)}
    marked = marked.assign(_rank=marked.group.map(rank)).sort_values(["timestamp", "_rank"]).drop(columns="_rank")

    events = event_table(marked, hours, groups)
    events.to_csv(HERE / "events.csv")
    marked.assign(event=marked.event.astype(int), event_y1=marked.event_y1.astype("Int64"), outage=marked.outage.astype("Int64"),
                  event_y1_market=marked.event_y1_market.astype("Int64"))[
        ["timestamp", "group", "sp_max", "sp_sum", "n_binding_elements", "top_element", "event"] + step7_columns].to_csv(HERE / "group_hourly.csv", index=False)
    summary_table(marked, thresholds, nodes, other_elements).to_csv(HERE / "thresholds.csv", index=False)
    elements.to_csv(HERE / "element_thresholds_y1.csv", index=False)

    prices = pd.read_csv(DATA / "prices.csv", index_col="timestamp", parse_dates=["timestamp"])
    if prices.shape[1] != 12 or prices.isna().any().any():
        raise ValueError("Expected complete prices for 12 zones")
    hourly_prices = prices.resample("h").mean()
    spread = hourly_prices.max(axis=1) - hourly_prices.min(axis=1)

    rmse = pd.read_csv(HERE.parent / "price_decomposition/validation.csv", index_col="timestamp", parse_dates=["timestamp"]).rmse
    blank = blank_price_check(intervals.missing_shadow_prices, rmse, duration)
    ptdf_stats = group_ptdf_stats(binding, duration, marked, membership)
    lines, summary = run_checks(events, hours, nodes, marked, binding, duration, hourly, other_elements, spread, ptdf_stats, blank)
    plot_monthly(events, summary)

    unlabelled = sorted(set(groups) - set(elements.loc[elements.qualifies, "group"]))
    event_table(marked.assign(event=marked.event_y1.fillna(False).astype(bool)), hours, groups, unlabelled).to_csv(HERE / "events_y1.csv")
    event_table(marked.assign(event=marked.event_y1_market.fillna(False).astype(bool)), hours, groups, unlabelled).to_csv(HERE / "events_y1_market.csv")
    table_y1 = year_one_table(marked, elements, summary)
    table_y1.to_csv(HERE / "thresholds_y1.csv", index=False)
    lines_y1 = year_one_lines(table_y1, elements, hourly, hours)
    for line in lines_y1:
        print(line, flush=True)

    swepol_group = membership[SWEPOL]
    swepol = marked.loc[marked.group.eq(swepol_group)]
    (HERE / "README.md").write_text(README.format(
        flag_share=OTHER_FLAG_SHARE, min_events=MIN_PERIOD_EVENTS, step7=", ".join(table_y1.loc[table_y1.step7_group, "group"]),
        min_hours=MIN_Y1_BINDING_HOURS, min_threshold=MIN_ELEMENT_THRESHOLD, outage_price=OUTAGE_PRICE, swepol_group=swepol_group,
        hvdc_share=HVDC_MIN_SHARE, ac_share=AC_MAX_SHARE,
        swepol_share=table_y1.set_index("group").event_share_y2[swepol_group],
        swepol_year1=swepol.loc[in_window(swepol.timestamp, YEARS["y1"]), "sp_max"].median(),
        swepol_peak=swepol.loc[in_window(swepol.timestamp, ("2026-02-01", "2026-05-01")), "sp_max"].median(),
        switch=duration.index[duration.eq(.25)][0].strftime("%Y-%m-%d %H:%M"),
        partial=partial_hour_share(binding, membership, YEARS["y2"]), median_rmse=rmse.median(),
        results="\n".join(notes + lines + lines_y1)), encoding="utf-8")
    print(f"Saved results in {HERE}", flush=True)


if __name__ == "__main__":
    main()
