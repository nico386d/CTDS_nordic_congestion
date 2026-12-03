"""Report figure for step 7 (reads the frozen outputs in mothods/predict; changes nothing there).
Run from the project: python report/step7_figure.py
Per group: random forest B with its 95% interval (resampling whole weeks), the month-only score and the 95th percentile of
the week-shuffle chance test, sorted by forest score, with the predictable groups highlighted. Writes
report/figures/step7_forest_b.png and .pdf, 16 cm wide."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "mothods" / "predict" / "results.csv"
OUT = HERE / "figures" / "step7_forest_b"
CM = 1 / 2.54
LABELS = {  # Lead element and what it connects; (n) = qualifying elements in a multi-element group.
    "1": "Konti-Skan SE3→DK1 (13)", "2": "North Swedish AC lines (12)", "3": "SwePol SE4→PL (8)",
    "4": "DK1→NL, SE4→DE/LT (9)", "5": "NO1–SE3 corridor (7)", "6": "DK1/DK2→DE (5)", "16": "SE4→DK2 import ties",
    "21": "FI→EE export (EstLink)", "23": "SE1→FI border", "37": "Line UL24 inside SE1", "42": "Snitt 3 inside SE3"}
BLUE, ORANGE, GREY, LIGHT, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#898781", "#c3c2b7", "#0b0b0b", "#52514e", "#e1e0d9"


def main():
    results = pd.read_csv(RESULTS, dtype={"group": str})
    forest = results.loc[results.model.eq("random forest") & results.features.eq("B")].set_index("group")
    month = results.loc[results.model.eq("month")].set_index("group").roc_auc
    forest = forest.assign(month=month).sort_values("roc_auc", ascending=False)
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(16 * CM, 10.5 * CM))
    rows = np.arange(len(forest))
    for row, (group, item) in zip(rows, forest.iterrows()):
        top = item.verdict_week == "predictable"
        color = BLUE if top else GREY
        ax.hlines(row, item.roc_low, item.roc_high, color=color if top else LIGHT, linewidth=2.2 if top else 1.6, zorder=2)
        ax.plot(item.roc_auc, row, "o", color=color, markersize=6.5 if top else 5.5, markeredgecolor="white", markeredgewidth=.7, zorder=4)
        ax.plot(item.month, row, "D", markerfacecolor="white", markeredgecolor=MUTED, markersize=4.6, markeredgewidth=1, zorder=3)
        ax.plot(item.week_null_p95, row, "|", color=ORANGE, markersize=10, markeredgewidth=1.8, zorder=3)
        ax.text(1.015, row, item.verdict_week, transform=ax.get_yaxis_transform(), va="center", fontsize=7,
                color=INK if top else MUTED, fontweight="bold" if top else "normal")
    ax.set_yticks(rows, [f"Group {group} · {LABELS[group]}" for group in forest.index])
    for tick, group in zip(ax.get_yticklabels(), forest.index):
        if forest.verdict_week[group] == "predictable":
            tick.set_fontweight("bold")
            tick.set_color(INK)
    ax.invert_yaxis()
    ax.axvline(.5, color=LIGHT, linewidth=.9, zorder=1)
    ax.set_xlim(.2, 1)
    ax.set_xticks(np.arange(.2, 1.01, .1))
    ax.set_xlabel("Year 2 ROC-AUC", color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=.6, zorder=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT)
    ax.tick_params(length=0, colors=MUTED)
    handles = [Line2D([], [], color=BLUE, marker="o", markersize=6, linewidth=2, markeredgecolor="white", label="Forest B, predictable (95% interval)"),
               Line2D([], [], color=LIGHT, marker="o", markerfacecolor=GREY, markersize=5.5, linewidth=1.6, markeredgecolor="white",
                      label="Forest B, other groups"),
               Line2D([], [], color=MUTED, marker="D", markerfacecolor="white", markersize=4.6, linewidth=0, label="Month only"),
               Line2D([], [], color=ORANGE, marker="|", markersize=9, markeredgewidth=1.8, linewidth=0,
                      label="Chance level (95th pct, week shuffles)")]
    fig.tight_layout()
    fig.subplots_adjust(right=.86, top=.87)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.01, .995), ncols=2, frameon=False, fontsize=7,
               handletextpad=.4, columnspacing=1.5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT.with_suffix('.png')} and .pdf; order: {', '.join(forest.index)}")


if __name__ == "__main__":
    main()
