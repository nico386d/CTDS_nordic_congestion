"""Where the events moved, for the six groups that did not beat all their week-shuffled forests (step 7 is frozen; this
only reads it). Run from the project: python -X utf8 report/monthly_events.py

Counts market-event hours (mothods/answer_key/events_y1_market.csv) per local calendar month in year 1 and year 2, on the
hours step 7 used (capacity-cut hours removed), checks the totals against mothods/predict/results.csv and the README's
"Verdicts by group" table, and writes report/monthly_events.md."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from mothods.predict import predict as m
from step7_luck_figures import LABELS

GROUPS = ["16", "6", "37", "2", "1", "3"]  # The six that some week-shuffled forest matched, in the figure's row order.
MONTHS = [10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9]
NAMES = {10: "Oct", 11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep"}
THIN = .05  # A month is "thin" for a group when it held fewer than 5% of that group's year 1 events.
SUMMARIES = {  # Written by hand from the table below (numbers are its sums).
    "16": "from winter to late summer. Year 1 peaked in December–January (117 of 241 events, 49%); year 2 in July–September "
          "(347 of 429, 81%), during the long capacity reduction from 13 July 2026, in months that held 27 year 1 events.",
    "6": "from summer to November and March. Year 1 had 57 of 142 events (40%) in June–September; year 2 had only 10 of 120 "
         "there, and 80 (67%) in November and March.",
    "37": "from January and August (26 of 34 year 1 events) to May, June, September and October (74 of 90 year 2 events, 82%), "
          "four months with no year 1 events at all. With only 34 year 1 events, a thin month here means at most one event.",
    "2": "from September and winter to October and spring. Year 1 peaked in September (73 of 194, 38%); year 2 in October (98, "
         "a month year 1 covers for only two days) and April–June (177 of 359, 49%, against 25 in year 1).",
    "1": "from winter to a single August. Year 1 spread over November–April (346 of 535, 65%) plus July (87); year 2 put 280 of "
         "336 (83%) in August and only 7 in November–April. August held 5.4% of year 1 events, just over the 5% cut, so the "
         "12% thin-month share understates the move.",
    "3": "from a winter pattern to winter plus spring and late summer. Year 1 was mostly November–February (220 of 331, 66%); "
         "year 2 kept November and January (159) but added May (92) and June–September (203 of 473, 43%, against 35 in year 1)."}


def counts(data):
    inputs = data["inputs"]
    month = inputs["month_local"]
    table, hours = {}, {}
    for group in GROUPS:
        cut = m.group_cut(data, group).to_numpy()
        y = data["market"][group]
        for year, window in m.YEARS.items():
            rows = m.in_window(inputs.index, window) & ~cut
            table[(group, year)] = y[rows].groupby(month[rows]).sum().reindex(MONTHS, fill_value=0).astype(int)
            hours[(group, year)] = month[rows].value_counts().reindex(MONTHS, fill_value=0).astype(int)
    return table, hours


def check(table):
    saved = pd.read_csv(HERE.parent / "mothods/predict/results.csv", dtype={"group": str})
    forest = saved.loc[saved.model.eq("random forest") & saved.features.eq("B")].set_index("group")
    section = (HERE.parent / "mothods/predict/README.md").read_text(encoding="utf-8").split("## Verdicts by group", 1)[1].split("\n## ", 1)[0]
    readme = {}
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0].isdigit():
            readme[cells[0]] = {"y1": int(cells[1].split(" (")[0].replace(",", "")), "y2": int(cells[2].split(" (")[0].replace(",", ""))}
    problems = []
    for group in GROUPS:
        for year, column in (("y1", "y1_events"), ("y2", "y2_events")):
            total = int(table[(group, year)].sum())
            if total != int(forest.loc[group, column]) or total != readme[group][year]:
                problems.append(f"group {group} {year}: counted {total}, results.csv {forest.loc[group, column]}, README {readme[group][year]}")
    if problems:
        raise SystemExit("Event totals don't match the saved results; nothing written.\n" + "\n".join(problems))
    print(f"check: year 1 and year 2 event totals match results.csv and the README for all {len(GROUPS)} groups")


def thin_months(table, group):
    y1 = table[(group, "y1")]
    thin = [month for month in MONTHS if y1[month] < THIN * y1.sum()]
    y2 = table[(group, "y2")]
    return thin, int(y2[thin].sum()), y2[thin].sum() / y2.sum()


def write_markdown(table, hours):
    lines = ["# Where the events moved: the six groups some week-shuffled forest matched", "",
             "Read-only, for the report (step 7 is frozen). Market-event hours from `mothods/answer_key/events_y1_market.csv`, on the "
             "hours step 7 used (capacity-cut hours removed), per calendar month in Swedish local time. Year 1 is 30 Oct 2024 to "
             "30 Sep 2025, year 2 is 1 Oct 2025 to 30 Sep 2026. Totals match `mothods/predict/results.csv` and the README.", "",
             "## Event hours per month, year 1 / year 2", "",
             "| Month | " + " | ".join(LABELS[group] for group in GROUPS) + " |",
             "| --- | " + " | ".join("---:" for _ in GROUPS) + " |"]
    thin = {group: thin_months(table, group)[0] for group in GROUPS}
    for month in MONTHS:
        cells = []
        for group in GROUPS:
            y1, y2 = table[(group, "y1")][month], table[(group, "y2")][month]
            cells.append(f"{y1} / " + (f"**{y2}**" if month in thin[group] and y2 else f"{y2}"))
        lines.append(f"| {NAMES[month]}{'*' if month == 10 else ''} | " + " | ".join(cells) + " |")
    lines.append("| **Total** | " + " | ".join(f"**{table[(g, 'y1')].sum():,} / {table[(g, 'y2')].sum():,}**" for g in GROUPS) + " |")
    lines.append("| Hours used | " + " | ".join(f"{hours[(g, 'y1')].sum():,} / {hours[(g, 'y2')].sum():,}" for g in GROUPS) + " |")
    october = sorted({hours[(group, "y1")][10] for group in GROUPS})
    lines += ["", f"\\* Year 1 has only two days of October (30–31 Oct 2024, at most {october[-1]} hours), so October is a thin month "
              "in year 1 for every group. **Bold**: year 2 events in a month that held fewer than 5% of the group's year 1 events. "
              "Hours used: the hours step 7 scored, after removing capacity-cut hours (a full year 1 has 8,064 hours, year 2 8,760).", "",
              "## Year 2 events in months that held fewer than 5% of the group's year 1 events", "",
              "| Group | Thin months in year 1 | Year 2 events in them | Share of year 2 events |", "| --- | --- | ---: | ---: |"]
    for group in GROUPS:
        months, number, share = thin_months(table, group)
        lines.append(f"| {LABELS[group]} | {', '.join(NAMES[month] for month in months)} | {number:,} of {table[(group, 'y2')].sum():,} | {share:.0%} |")
    lines += ["", "## Where the events moved", ""]
    lines += [f"- **{LABELS[group]}:** {SUMMARIES[group]}" for group in GROUPS if group in SUMMARIES]
    (HERE / "monthly_events.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    data = m.load_inputs()
    table, hours = counts(data)
    check(table)
    print("year 1 hours per month (min over the six groups):", {NAMES[mo]: min(hours[(g, 'y1')][mo] for g in GROUPS) for mo in MONTHS})
    write_markdown(table, hours)


if __name__ == "__main__":
    main()
