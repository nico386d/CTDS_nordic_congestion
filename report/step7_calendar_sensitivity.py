"""Sensitivity check: forest B with four versions of the calendar inputs (step 7 is frozen; its reported results and
verdicts don't change). Supersedes step7_month_sensitivity.py. Run from the project:
    python -X utf8 report/step7_calendar_sensitivity.py              refit, then write the table and the figure
    python -X utf8 report/step7_calendar_sensitivity.py --draw-only  reuse report/calendar_sensitivity.csv

For all 11 groups, fits forest B exactly as mothods/predict/predict.py does, in four cases that differ only in their
calendar inputs (forest B takes hour of day and day of week as plain numbers):
    A  base case, the reported model: hour of day and day of week
    B  base case plus month, one numeric column like hour
    C  base case without hour of day (day of week kept)
    D  base case without hour of day or day of week (no calendar inputs)
Stops unless case A reproduces the saved year 2 ROC-AUC, its week-resampled interval and the number of inputs. Writes
report/calendar_sensitivity.csv and .md and report/figures/step7_beat_luck_calendar.{png,pdf}: the "real data vs.
shuffled data" figure with three added marks per row (the original file is not touched)."""
from pathlib import Path
import sys
import time

from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from mothods.predict import predict as m
import step7_luck_figures as lf

HOUR, WEEKDAY, MONTH = "hour_local", "weekday_local", "month_local"
CASES = {"A": "base case", "B": "with month added", "C": "without hour of day", "D": "without hour of day or day of week"}
CHANGE = .02
CSV, MD = HERE / "calendar_sensitivity.csv", HERE / "calendar_sensitivity.md"
MARKS = {"B": ("o", 5.0), "C": ("^", 5.6), "D": ("s", 4.6)}  # Hollow marks: matplotlib marker and size in points.
EDGE = 1.0
# Every case scores within about 0.03 of the base case, and the solid dot (which stays as it was) fills two thirds of a row,
# so all hollow marks overlap the dot. They sit in fixed lanes, the same on every row: adding an input above the dot,
# removing inputs below it. Horizontal positions never move; where C and D coincide, their outlines lie on top of each other.
LANES = {"B": -.36, "C": .36, "D": .36}


def case_features(columns, ram_columns):
    base = m.feature_sets(columns, ram_columns)["B"]
    if HOUR not in base or WEEKDAY not in base or MONTH in base:
        raise SystemExit("Feature set B must hold hour and weekday and not month.")
    month = m.check_features([c for c in columns if m.family_of(c) not in (None, "RAM")] + [c for c in ram_columns if c in columns])
    if set(month) - {MONTH} != set(base) or MONTH not in month:
        raise SystemExit("Case B must be feature set B plus month and nothing else.")
    return {"A": base, "B": month, "C": [c for c in base if c != HOUR], "D": [c for c in base if c not in (HOUR, WEEKDAY)]}


def refit(saved):
    data = m.load_inputs()
    inputs, columns, rows = data["inputs"], data["inputs"].columns.tolist(), []
    for group, members in data["members"].items():
        start = time.perf_counter()
        cut = m.group_cut(data, group).to_numpy()
        train_rows, test_rows = m.in_window(inputs.index, m.YEARS["y1"]) & ~cut, m.in_window(inputs.index, m.YEARS["y2"]) & ~cut
        y = data["market"][group]
        train_y, test_y = y[train_rows].astype(int), y[test_rows].astype(int).to_numpy()
        blocks = m.week_blocks(inputs.index[test_rows])
        for case, features in case_features(columns, m.group_ram_columns(group, members)).items():
            train_x, test_x, _ = m.prepare(inputs.loc[train_rows], inputs.loc[test_rows], features)
            p = m.fit_forest(train_x, train_y)(test_x)
            low, high = m.block_bootstrap(test_y, p, blocks)[:2]
            rows.append({"group": group, "case": case, "roc_auc": m.scores(test_y, p)[0], "roc_low": low, "roc_high": high,
                         "n_features": train_x.shape[1]})
        mine = rows[-4]
        reported = saved.loc[saved.group.eq(group) & saved.model.eq("random forest") & saved.features.eq("B")].iloc[0]
        gap = max(abs(mine["roc_auc"] - reported.roc_auc), abs(mine["roc_low"] - reported.roc_low), abs(mine["roc_high"] - reported.roc_high))
        if gap > 1e-9 or mine["n_features"] != reported.n_features:
            raise SystemExit(f"Group {group}: case A does not reproduce the saved forest B; stopping.")
        print(f"group {group}: " + ", ".join(f"{r['case']} {r['roc_auc']:.3f}" for r in rows[-4:]) +
              f" (A matches saved) {time.perf_counter() - start:.0f} s", flush=True)
    table = pd.DataFrame(rows)
    earlier = HERE / "month_sensitivity.csv"
    if earlier.exists():  # The superseded month-only check fitted the same case B; it must agree.
        before = pd.read_csv(earlier, dtype={"group": str}).set_index("group").with_auc
        now = table.loc[table.case.eq("B")].set_index("group").roc_auc
        print(f"case B against the earlier month check: largest difference {np.abs(now - before.reindex(now.index)).max():.2e}")
    return table


def wide(table, saved):
    scores = table.pivot(index="group", columns="case", values=["roc_auc", "roc_low", "roc_high"])
    frame = pd.DataFrame({f"{v}_{c}": scores[(v, c)] for v in ("roc_auc", "roc_low", "roc_high") for c in CASES})
    forest = saved.loc[saved.model.eq("random forest") & saved.features.eq("B")].set_index("group")
    frame["month_auc"] = saved.loc[saved.model.eq("month")].set_index("group").roc_auc
    frame["week_p95"] = forest.week_null_p95
    for case in "BCD":
        frame[f"diff_{case}"] = frame[f"roc_auc_{case}"] - frame["roc_auc_A"]
    return frame


def write_markdown(frame, order):
    frame = frame.loc[list(order.index)]
    label = lf.LABELS.get
    cell = lambda row, c: f"{row[f'roc_auc_{c}']:.2f} ({row[f'roc_low_{c}']:.2f}–{row[f'roc_high_{c}']:.2f})"
    lines = ["# Forest B with four versions of the calendar inputs (sensitivity check)", "",
             "*Step 7 is frozen; its reported results and verdicts don't change.* Forest B fitted for every group exactly as "
             "`mothods/predict/predict.py` does (500 trees, at least 20 hours per leaf, balanced class weights, seed 42; year 1 to "
             "fit, year 2 to test, capacity-cut hours removed), in four cases that differ only in their calendar inputs. Forest B "
             "takes hour of day and day of week as plain numbers, so month is added the same way (1–12, Swedish local time). "
             "Case A reproduced the saved year 2 score, interval and number of inputs for all 11 groups. Intervals: 95%, from "
             "200 resamples of whole weeks of year 2.", "",
             "- **A, base case (reported):** hour of day and day of week",
             "- **B:** base case with month added",
             "- **C:** base case without hour of day (day of week kept)",
             "- **D:** base case without hour of day or day of week (no calendar inputs)", "",
             "| Bottleneck | A: base (reported) | B: with month | C: without hour | D: no calendar | B − A | C − A | D − A | Month only |",
             "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for group, row in frame.iterrows():
        lines.append(f"| {label(group)} | " + " | ".join(cell(row, c) for c in CASES) + " | "
                     + " | ".join("0.000" if round(row[f'diff_{c}'], 3) == 0 else f"{row[f'diff_{c}']:+.3f}" for c in "BCD")
                     + f" | {row.month_auc:.2f} |")
    groups = lambda n: f"{n} group{'' if n == 1 else 's'}"
    named = lambda part, c: "; ".join(f"{label(g)} ({part.loc[g, f'diff_{c}']:+.3f})" for g in part.index)
    lines += ["", "## Summary", ""]
    for c in "BCD":
        d = frame[f"diff_{c}"]
        up, down = frame[d > CHANGE], frame[d < -CHANGE]
        lines.append(f"- **{c}, {CASES[c]}:** rose by more than {CHANGE} in {groups(len(up))}, fell by more than {CHANGE} in "
                     f"{groups(len(down))}, stayed within ±{CHANGE} in {groups(len(frame) - len(up) - len(down))}."
                     + (f" Rose: {named(up, c)}." if len(up) else "") + (f" Fell: {named(down, c)}." if len(down) else "")
                     + f" Largest change among the rest: {d[(d.abs() <= CHANGE)].abs().max():.3f}.")
    low = frame.month_auc < .5
    drops = frame[frame.diff_B < -CHANGE]
    falls = frame[frame.diff_B < 0]
    lines.append(f"- **Drops from adding month, against the month-only score:** "
                 + (f"{int((drops.month_auc < .5).sum())} of the {len(drops)} drops are in groups whose month-only score is below 0.5."
                    if len(drops) else f"no group fell by more than {CHANGE}, so there are no drops to concentrate.")
                 + f" Smaller falls: {int((falls.month_auc < .5).sum())} of the {int(low.sum())} groups below 0.5 and "
                 f"{int((falls.month_auc >= .5).sum())} of the {int((~low).sum())} at 0.5 or above. Mean change: "
                 f"{frame.diff_B[low].mean():+.3f} below 0.5, {frame.diff_B[~low].mean():+.3f} at 0.5 or above.")
    crossings = []
    for group, row in frame.iterrows():
        base = row.roc_auc_A > row.week_p95
        for c in "BCD":
            if (row[f"roc_auc_{c}"] > row.week_p95) != base:
                crossings.append(f"{label(group)}, case {c}: {row[f'roc_auc_{c}']:.3f} is {'above' if not base else 'below'} the "
                                 f"95th percentile ({row.week_p95:.3f}); the base case ({row.roc_auc_A:.3f}) is {'above' if base else 'below'}")
    lines.append("- **Crossing the week-shuffle 95th percentile** (indicative only: the shuffled forests were trained with the base "
                 "inputs, so they are not the right chance level for cases B, C and D; and the verdicts use p-values corrected across "
                 "the 11 groups, not this single-group threshold): "
                 + (f"{len(crossings)} crossing{'s' if len(crossings) != 1 else ''}." if crossings else "none."))
    lines += [f"  - {text}." for text in crossings]
    lines += ["", "Month enters as a number, so the forest can split it into ranges but treats December and January as far apart, as "
              "it treats 23:00 and 00:00 for hour of day. Year 1 covers only two days of October (30–31 Oct 2024)."]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def overlaps(frame, order, position):
    """Report where hollow marks in their lanes touch a mark of a neighbouring row (the reader could misread the row)."""
    width_pt = position[2] * lf.WIDTH * 72
    span = (len(order) - 1) + .9 + 1.7  # The y-limits lf.axes_style sets.
    pitch_pt = (lf.PAIR_HEIGHT - lf.PAIR_TOP - lf.PAIR_BOTTOM) * lf.CM * 72 / span
    point = lambda auc, y: np.array([(auc - .2) / .8 * width_pt, y * pitch_pt])
    marks = [(i, case, point(frame.loc[g, f"roc_auc_{case}"], i + LANES[case]), MARKS[case][1] / 2 + EDGE / 2)
             for i, g in enumerate(order.index) for case in MARKS]
    print(f"row height {pitch_pt:.1f} pt; solid dot 7.8 pt across; hollow marks {', '.join(f'{c} {s} pt' for c, (_, s) in MARKS.items())}")
    for i, a, p, r in marks:
        for j, b, q, s in marks:
            if j == i + 1 and np.linalg.norm(p - q) < r + s:
                print(f"  touches the next row: {lf.LABELS[order.index[i]]} {a} and {lf.LABELS[order.index[j]]} {b}")


def figure(frame):
    lf.style()
    table = lf.load()
    lf.check_readme(table)
    order, position, _ = lf.version_a(table)  # Redraws the original, unchanged, and gives the row order and plot position.
    overlaps(frame, order, position)

    def marks(ax, y, group, row):
        for case, (marker, size) in MARKS.items():
            ax.plot(frame.loc[group, f"roc_auc_{case}"], y + LANES[case], marker, markersize=size, markerfacecolor="none",
                    markeredgecolor=lf.STRONG, markeredgewidth=EDGE, zorder=7)

    handles = [Line2D([], [], marker=marker, linestyle="", markersize=size + 1, markerfacecolor="none", markeredgecolor=lf.STRONG,
                      markeredgewidth=EDGE) for marker, size in MARKS.values()]
    lf.version_a(table, name="step7_beat_luck_calendar", extra=(marks, None, None), legend2=(handles, [CASES[c] for c in MARKS]))


def main():
    saved = pd.read_csv(HERE.parent / "mothods/predict/results.csv", dtype={"group": str})
    if "--draw-only" in sys.argv:
        table = pd.read_csv(CSV, dtype={"group": str})
    else:
        table = refit(saved)
        table.to_csv(CSV, index=False)
    frame = wide(table, saved)
    lf.style()
    write_markdown(frame, lf.a_order(lf.load()))
    figure(frame)


if __name__ == "__main__":
    main()
