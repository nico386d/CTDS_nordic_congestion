"""Report figures on when the step 7 model warns and what it reacts to (step 7 itself is frozen; this only reads it).
Run from the project: python report/step7_warning_figures.py

Refits forest B (and logistic regression B and the month-only baseline) for EstLink (group 21) and Snitt 3 (group 42)
exactly as mothods/predict/predict.py does, and stops unless the year 2 ROC-AUC matches the saved results. Then writes
report/figures/step7_warnings_timeline.{png,pdf} and step7_risk_by_driver.{png,pdf}, and prints the shares of events in
the riskiest hours and the timeline checks."""
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mothods.predict import predict as m

OUT = HERE / "figures"
CM = 1 / 2.54
MARKET = "Europe/Stockholm"
TOP = .10  # "Flagged": among the riskiest 10% of year 2 hours by the model's score.
BOTTLENECKS = {"21": {"name": "Finland → Estonia export (EstLink)", "driver": "wind_fc_FI"},
               "42": {"name": "Snitt 3, inside SE3", "driver": "ram_ratio_SVK|Svk_Snitt_3(ÖST>VÄST)"}}
MODEL, EVENT, INK, MUTED, LIGHT, GRID = "#184f95", "#eb6834", "#0b0b0b", "#52514e", "#c3c2b7", "#e1e0d9"


def capture(y, score, share):
    """Share of events in the riskiest `share` of hours. Hours tied at the cut-off count in proportion (the expected
    value if ties were broken at random), which matters for the month-only baseline."""
    frame = pd.DataFrame({"y": np.asarray(y), "score": np.asarray(score)})
    blocks = frame.groupby("score").y.agg(["sum", "size"]).sort_index(ascending=False)
    slots, caught = share * len(frame), 0.
    for events, hours in zip(blocks["sum"], blocks["size"]):
        take = min(hours, slots)
        caught += events * take / hours
        slots -= take
        if slots <= 0:
            break
    return caught / frame.y.sum()


def refit(data, group):
    """Forest B, logistic B and month-only, fitted on year 1 and scored on year 2, exactly as run_target does."""
    inputs = data["inputs"]
    cut = m.group_cut(data, group).to_numpy()
    train_rows, test_rows = m.in_window(inputs.index, m.YEARS["y1"]) & ~cut, m.in_window(inputs.index, m.YEARS["y2"]) & ~cut
    y = data["market"][group]
    train_y, test_y = y[train_rows].astype(int), y[test_rows].astype(int)
    sets = m.feature_sets(inputs.columns.tolist(), m.group_ram_columns(group, data["members"][group]))
    train_x, test_x, _ = m.prepare(inputs.loc[train_rows], inputs.loc[test_rows], sets["B"])
    scores = pd.DataFrame({"forest": m.fit_forest(train_x, train_y)(test_x), "logistic": m.fit_logistic(train_x, train_y)(test_x),
                           "month": m.month_baseline(inputs.loc[train_rows, "month_local"], train_y, inputs.loc[test_rows, "month_local"])},
                          index=inputs.index[test_rows])
    return scores.assign(event=test_y.to_numpy(), driver=inputs.loc[test_rows, BOTTLENECKS[group]["driver"]].to_numpy())


def check_against_saved(group, scores):
    saved = pd.read_csv(HERE.parent / "mothods/predict/results.csv", dtype={"group": str})
    for model, label in (("forest", "random forest"), ("logistic", "logistic")):
        expected = saved.loc[saved.group.eq(group) & saved.model.eq(label) & saved.features.eq("B"), "roc_auc"].iloc[0]
        got = roc_auc_score(scores.event, scores[model])
        print(f"group {group} {label} B: refitted year 2 ROC-AUC {got:.6f}, saved {expected:.6f}")
        if abs(got - expected) > 1e-9:
            raise SystemExit(f"Refit of group {group} {label} B does not match the saved results; nothing drawn.")


def flagged(score, share=TOP):
    """The riskiest `share` of hours: exactly round(share * n) hours, highest scores first."""
    order = np.argsort(-np.asarray(score), kind="stable")
    flags = np.zeros(len(order), bool)
    flags[order[:round(share * len(order))]] = True
    return flags


def daily(scores):
    local = scores.index.tz_convert(MARKET).normalize().tz_localize(None)
    frame = pd.DataFrame({"flagged": flagged(scores.forest), "event": scores.event.to_numpy()}, index=local)
    days = frame.groupby(level=0).sum()
    return days.reindex(pd.date_range(days.index.min(), days.index.max(), freq="D"), fill_value=0)


def episodes(days, gap=1):
    """Runs of event days, allowing `gap` quiet days inside a run."""
    runs, start, last = [], None, None
    for day in days.index[days.event > 0]:
        if start is not None and (day - last).days > gap + 1:
            runs.append((start, last))
            start = None
        start, last = (day if start is None else start), day
    if start is not None:
        runs.append((start, last))
    table = pd.DataFrame([{"start": a, "end": b, "days": (b - a).days + 1, "event_hours": int(days.loc[a:b, "event"].sum()),
                           "flagged_hours": int(days.loc[a:b, "flagged"].sum())} for a, b in runs])
    return table.sort_values("event_hours", ascending=False, ignore_index=True)


def report(group, scores):
    name = BOTTLENECKS[group]["name"]
    print(f"\n=== {name} (group {group}): {int(scores.event.sum())} event hours in {len(scores):,} year 2 hours ===")
    print("share of events in the riskiest hours:", {model: {f"{share:.0%}": round(capture(scores.event, scores[model], share), 3)
                                                             for share in (.05, .10, .20)} for model in ("forest", "logistic", "month")})
    days = daily(scores)
    runs = episodes(days)
    total = scores.event.sum()
    runs["share_of_events"] = runs.event_hours / total
    print(f"{len(runs)} episodes (event days, at most one quiet day inside); the largest five:")
    print(runs.head(5).to_string(index=False))
    local = scores.index.tz_convert(MARKET).normalize().tz_localize(None)
    for k in (1, 2):
        drop = np.zeros(len(scores), bool)
        for row in runs.head(k).itertuples():
            drop |= (local >= row.start) & (local <= row.end)
        rest = scores.loc[~drop]
        print(f"without the largest {k} episode(s): forest ROC-AUC {roc_auc_score(rest.event, rest.forest):.3f} "
              f"(all hours {roc_auc_score(scores.event, scores.forest):.3f}); riskiest 10% hold {capture(rest.event, rest.forest, TOP):.1%} "
              f"of the remaining {int(rest.event.sum())} events")
    flags = pd.Series(flagged(scores.forest), index=scores.index)
    for row in runs.head(5).itertuples():
        inside = (local >= row.start) & (local <= row.end)
        hours = scores.index[inside & (scores.event.to_numpy() == 1)]
        first_event = hours.min()
        first_flag = flags[inside & flags.to_numpy()].index.min()
        caught = flags[hours].mean()
        first_day = hours[hours.tz_convert(MARKET).normalize() == first_event.tz_convert(MARKET).normalize()]
        print(f"  episode {row.start:%d %b}–{row.end:%d %b %Y}: {caught:.0%} of its event hours flagged; first event "
              f"{first_event.tz_convert(MARKET):%d %b %H:%M}, first flag {'none' if pd.isna(first_flag) else f'{first_flag.tz_convert(MARKET):%d %b %H:%M}'}; "
              f"{flags[first_day].mean():.0%} of first-day event hours flagged")
    quiet = days.flagged.gt(0) & days.event.eq(0)
    runs_quiet, length, best = [], 0, (0, None)
    for day, flag in quiet.items():
        length = length + 1 if flag else 0
        if length > best[0]:
            best = (length, day)
    print(f"flagged hours on days without any event: {days.flagged[days.event.eq(0)].sum()} of {days.flagged.sum()} "
          f"({days.flagged[days.event.eq(0)].sum() / days.flagged.sum():.0%}); longest run of flagged days without events: "
          f"{best[0]} days, ending {best[1]:%d %b %Y}" if best[1] is not None else "no flagged days without events")
    monthly = days.resample("MS").sum()
    print("by month (flagged hours / event hours):", " ".join(f"{month:%b}:{row.flagged}/{row.event}" for month, row in monthly.iterrows()))
    bins = pd.qcut(scores.driver, 10)
    table = scores.groupby(bins, observed=True).agg(driver_mid=("driver", "median"), score=("forest", "mean"), event_share=("event", "mean"),
                                                    hours=("event", "size"))
    print("by driver decile:\n" + table.round(4).to_string())
    return days, table


def style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(LIGHT)
    ax.spines["bottom"].set_color(LIGHT)
    ax.tick_params(length=0, colors=MUTED)


def timeline(daily_by_group, captured, path):
    fig, axes = plt.subplots(2, 1, figsize=(16 * CM, 11 * CM), sharex=True)
    for ax, (group, days) in zip(axes, daily_by_group.items()):
        x = mdates.date2num(days.index)
        ax.bar(x, days.flagged, width=1, color=MODEL, linewidth=0, align="edge")
        ax.bar(x, -days.event, width=1, color=EVENT, linewidth=0, align="edge")
        ax.axhline(0, color=INK, linewidth=.6)
        ax.set_ylim(-26, 26)
        ax.set_yticks([-24, -12, 0, 12, 24], ["24", "12", "0", "12", "24"])
        ax.set_ylabel("hours per day", color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=.5)
        ax.set_axisbelow(True)
        style(ax)
        ax.set_title(BOTTLENECKS[group]["name"], loc="left", fontsize=9, fontweight="bold", color=INK, pad=4)
        ax.text(.005, .93, "↑ flagged by the model", transform=ax.transAxes, color=MODEL, fontsize=7.5, va="top")
        ax.text(.005, .07, "↓ event happened", transform=ax.transAxes, color="#b8471c", fontsize=7.5, va="bottom")
        ax.text(.995, .93, f"the riskiest 10% of hours contain {captured[group]:.0%} of events", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5, color=INK)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda value, _: (lambda day: f"{day:%b}" + (f"\n{day:%Y}" if day.month in (1, 10) else ""))(mdates.num2date(value))))
    axes[-1].set_xlim(mdates.date2num(pd.Timestamp("2025-10-01")), mdates.date2num(pd.Timestamp("2026-10-01")))
    fig.tight_layout(h_pad=1.2)
    save(fig, path)


TITLES = {"21": "More Finnish wind, more risk", "42": "Less room on Snitt 3, more events,\nbut the model's risk barely moves"}
XLABELS = {"21": "Finnish wind forecast (MW)", "42": "RAM on Snitt 3, share of its normal level"}


def by_driver(tables, path):
    fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 7.8 * CM))
    for ax, (group, table) in zip(axes, tables.items()):
        x = table.driver_mid.to_numpy() * (100 if group == "42" else 1)
        ax.plot(x, table.score, color=MODEL, linewidth=2, zorder=3)
        ax.set_ylim(0, max(table.score.max() * 1.15, .01))
        ax.set_ylabel("model's average risk score", color=MODEL)
        ax.tick_params(axis="y", colors=MODEL)
        right = ax.twinx()
        right.plot(x, table.event_share * 100, "o", color=EVENT, markeredgecolor=INK, markeredgewidth=.6, markersize=5, zorder=4)
        right.set_ylim(0, max(table.event_share.max() * 100 * 1.15, 1))
        right.set_ylabel("hours with an event (%)", color="#b8471c")
        right.tick_params(axis="y", colors="#b8471c", length=0)
        for side in ["top", "left"]:
            right.spines[side].set_visible(False)
        right.spines["right"].set_color(LIGHT)
        right.spines["bottom"].set_visible(False)
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=.5)
        ax.set_xlabel(XLABELS[group], color=MUTED)
        if group == "42":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ax.set_title(f"{TITLES[group]}\n{BOTTLENECKS[group]['name']}", loc="left", fontsize=8.5, color=INK, pad=5)
    fig.text(.01, .01, "Year 2 hours in ten equal-sized groups of the driver. Line: the model's average risk score (left axis).\n"
             "Dots: share of hours with an event (right axis). Both axes start at zero.", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, .07, 1, 1), w_pad=2.5)
    save(fig, path)


def save(fig, path):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"wrote {path.with_suffix('.png')} and .pdf")


def main():
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    data = m.load_inputs()
    scores = {group: refit(data, group) for group in BOTTLENECKS}
    for group, frame in scores.items():
        check_against_saved(group, frame)
    results = {group: report(group, frame) for group, frame in scores.items()}
    captured = {group: capture(frame.event, frame.forest, TOP) for group, frame in scores.items()}
    timeline({group: days for group, (days, _) in results.items()}, captured, OUT / "step7_warnings_timeline")
    by_driver({group: table for group, (_, table) in results.items()}, OUT / "step7_risk_by_driver")


if __name__ == "__main__":
    main()
