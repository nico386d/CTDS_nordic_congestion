"""Sensitivity check for step 7 (frozen; the reported results stay at 20 hours per leaf). Changes nothing in mothods/predict.
Run from the project: python report/step7_leaf_sensitivity.py

Refits forest B for all 11 groups with a minimum leaf size of 5, 10, 20 and 50 hours, everything else as in predict.py,
and scores year 2 with the same week-resampled 95% interval. Stops unless the 20-hour refit reproduces the saved score
and interval. Writes report/leaf_sensitivity.csv and report/leaf_sensitivity.md."""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mothods.predict import predict as m

LEAVES = [5, 10, 20, 50]
REPORTED = 20
NAMES = {"1": "Konti-Skan SE3→DK1 (13 elements)", "2": "North Swedish AC lines (12)", "3": "SwePol SE4→PL (8)",
         "4": "DK1→NL, SE4→DE/LT (9)", "5": "NO1–SE3 corridor (7)", "6": "DK1/DK2→DE (5)", "16": "SE4→DK2 import ties",
         "21": "Finland → Estonia export (EstLink)", "23": "SE1→FI border", "37": "Line UL24 inside SE1", "42": "Snitt 3, inside SE3"}


def main():
    data = m.load_inputs()
    inputs, columns = data["inputs"], data["inputs"].columns.tolist()
    saved = pd.read_csv(HERE.parent / "mothods/predict/results.csv", dtype={"group": str})
    rows = []
    for group, members in data["members"].items():
        start = time.perf_counter()
        cut = m.group_cut(data, group).to_numpy()
        train_rows, test_rows = m.in_window(inputs.index, m.YEARS["y1"]) & ~cut, m.in_window(inputs.index, m.YEARS["y2"]) & ~cut
        y = data["market"][group]
        train_y, test_y = y[train_rows].astype(int), y[test_rows].astype(int).to_numpy()
        train_x, test_x, _ = m.prepare(inputs.loc[train_rows], inputs.loc[test_rows],
                                       m.feature_sets(columns, m.group_ram_columns(group, members))["B"])
        blocks = m.week_blocks(inputs.index[test_rows])
        month = saved.loc[saved.group.eq(group) & saved.model.eq("month"), "roc_auc"].iloc[0]
        for leaf in LEAVES:
            model = RandomForestClassifier(**{**m.FOREST, "min_samples_leaf": leaf}).fit(train_x, train_y)
            p = model.predict_proba(test_x)[:, 1]
            roc = m.scores(test_y, p)[0]
            low, high = m.block_bootstrap(test_y, p, blocks)[:2]
            rows.append({"group": group, "leaf": leaf, "roc_auc": roc, "roc_low": low, "roc_high": high, "month_auc": month})
        reported = saved.loc[saved.group.eq(group) & saved.model.eq("random forest") & saved.features.eq("B")].iloc[0]
        mine = rows[LEAVES.index(REPORTED) - len(LEAVES)]
        if max(abs(mine["roc_auc"] - reported.roc_auc), abs(mine["roc_low"] - reported.roc_low), abs(mine["roc_high"] - reported.roc_high)) > 1e-9:
            raise SystemExit(f"Group {group}: the {REPORTED}-hour refit does not reproduce the saved forest B; stopping.")
        print(f"group {group}: " + ", ".join(f"leaf {r['leaf']} {r['roc_auc']:.3f}" for r in rows[-len(LEAVES):])
              + f" (leaf {REPORTED} matches saved) {time.perf_counter() - start:.0f} s", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "leaf_sensitivity.csv", index=False)
    write_markdown(table, saved)


def write_markdown(table, saved):
    verdicts = saved.loc[saved.model.eq("random forest") & saved.features.eq("B")].set_index("group").verdict_week
    wide = table.set_index(["group", "leaf"])
    lines = ["# Forest B: sensitivity to the minimum leaf size (step 7)", "",
             "*Sensitivity check only. Step 7 is frozen and its reported results use 20 hours per leaf.* Forest B refitted for",
             "each group with a minimum leaf size of 5, 10, 20 and 50 hours, everything else as in `mothods/predict/predict.py`",
             "(500 trees, balanced class weights, seed 42, year 1 to fit, year 2 to test). Year 2 ROC-AUC with 95% intervals from",
             "200 resamples of whole weeks. The 20-hour column reproduces the saved results exactly.", "",
             "| Group | Leaf 5 | Leaf 10 | Leaf 20 (reported) | Leaf 50 | Largest move from leaf 20 | Leaf 20 interval width | Month only | Headline verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    notes = []
    for group in dict.fromkeys(table.group):
        cells = [f"{wide.loc[(group, leaf), 'roc_auc']:.2f} ({wide.loc[(group, leaf), 'roc_low']:.2f}–{wide.loc[(group, leaf), 'roc_high']:.2f})"
                 for leaf in LEAVES]
        base = wide.loc[(group, REPORTED)]
        moves = {leaf: wide.loc[(group, leaf), "roc_auc"] - base.roc_auc for leaf in LEAVES if leaf != REPORTED}
        leaf, move = max(moves.items(), key=lambda item: abs(item[1]))
        width = base.roc_high - base.roc_low
        lines.append(f"| {group} · {NAMES[group]} | " + " | ".join(cells) + f" | {move:+.3f} (leaf {leaf}) | {width:.3f} | "
                     f"{base.month_auc:.2f} | {verdicts[group]} |")
        if abs(move) > width:
            notes.append(group)
    lines += ["", ("**Moves larger than the interval width:** " + ", ".join(notes) + ".") if notes else
              "**No group's score moves by more than the width of its leaf-20 interval.**", ""]
    for group in ("21", "42"):
        part = table.loc[table.group.eq(group)]
        clear = part.roc_low > part.month_auc
        lines.append(f"- {NAMES[group]}: lower end of the forest's interval against month-only ({part.month_auc.iloc[0]:.2f}): "
                     + ", ".join(f"leaf {row.leaf} {row.roc_low:.2f}" for row in part.itertuples())
                     + (" — clearly above at every leaf size." if clear.all() else
                        f" — not clearly above at leaf {', '.join(str(leaf) for leaf in part.leaf[~clear])}."))
    lines += ["", "Only the month-only half of the verdict is rechecked here. The week-shuffle chance test was not rerun for the",
              "other leaf sizes (200 shuffles per group and leaf size)."]
    (HERE / "leaf_sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
