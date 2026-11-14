"""Figure for the Q1 section: which constraints go with which zone states, and is it more than chance?

WHAT THE TWO PANELS SHOW
    (a) Rows = the 12 constraints whose rules cover most time; columns = the 24 zone states (12 'high', 12 'low').
        A coloured cell is a rule "constraint -> zone state" that passes the thresholds AND has a lift above its lift
        in all 200 time-shifted copies. The number is the lift. Empty = no such rule.
        The percentage after a name is the share of time that constraint binds.
    (b) How many rules pass the thresholds: the 200 shifted copies (bars) against the real data (line).

HOW TO RUN (repo root, project virtual environment), AFTER python scratch/q1_frequent_itemsets.py:
        python scratch/make_fig_rules.py
    It writes scratch/figures/fig_rules.pdf (for LaTeX) and fig_rules.png (to look at).
    Optional: python scratch/make_fig_rules.py some_other_folder   writes there instead.

Change the SETTINGS below to change the figure.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

# ------------------------------------------------------------------ SETTINGS
TOP_N = 12                                        # rows in panel (a)
ZONES = ["NO1", "NO2", "NO3", "NO4", "NO5", "SE1", "SE2", "SE3", "SE4", "FI", "DK1", "DK2"]   # column order inside each block
LIFT_MIN, LIFT_MAX = 2.5, 5.0                     # colour range (confidence 0.5 = lift 2.5; the strongest rule is 4.8)
LABELS = [                                        # (text found in the raw constraint name, label shown); no match = automatic label
    ("Halden-Loviseholm", "Statnett Halden-Loviseholm"),
    ("T3 P_T1", "Statnett Sauda T3"),
    ("Line 175", "SVK Line 175"),
    ("FLESAKER-SYLLING_T2", "Statnett Flesaker-Sylling"),
    ("Flesaker-Hof", "Statnett Rjukan-Sylling group"),
    ("T6 P_T1", "Statnett Hasle T6"),
    ("Line 5361", "SVK Line 5361"),
    ("E_AND-BDR", "Energinet E_AND-BDR"),
    ("KLABU-ORKDAL", "Statnett Klabu-Orkdal"),
    ("E_STSV-VID", "Energinet E_STSV-VID"),
    ("Line 145", "SVK Line 145"),
    ("Line 2987", "SVK Line 2987"),
]
# ------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)
if not (RES / "q1_rules.csv").exists() or not (RES / "q1_null_counts.csv").exists():
    sys.exit("Run  python scratch/q1_frequent_itemsets.py  first: it writes the tables this figure reads.")

# 1. LOAD the two tables written by q1_frequent_itemsets.py
rules = pd.read_csv(RES / "q1_rules.csv")
null = pd.read_csv(RES / "q1_null_counts.csv")
observed = int(rules.kept.sum())

# 2. PANEL (a) DATA: rules that pass the thresholds and beat every shifted copy
beat = rules[rules.beats_null]
rows = (beat.groupby("constraint").agg(cover=("support_rule", "sum"), share=("support_constraint", "first"))
        .sort_values("cover", ascending=False).head(TOP_N))           # the constraints whose rules cover the most time
states = [f"{z}_high" for z in ZONES] + [f"{z}_low" for z in ZONES]
L = (beat[beat.constraint.isin(rows.index)].pivot(index="constraint", columns="state", values="lift")
     .reindex(index=rows.index, columns=states))

def label(name):
    for key, text in LABELS:
        if key in name: return text
    tso, _, rest = name.partition("|")
    return (tso.title() + " " + rest.split(" - Terminal")[0])[:30]
print("rows in panel (a):")
for n, r in rows.iterrows(): print(f"  {r.share:6.1%} binding | {label(n):32s} | {n}")

# 3. DRAW
INK, INK2, BLUE, GREY, EMPTY = "#0b0b0b", "#52514e", "#2a78d6", "#b9b8b3", "#f3f2ef"
plt.rcParams.update({"font.size": 7.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "font.family": "DejaVu Sans"})
cmap = LinearSegmentedColormap.from_list("lift", ["#dbe8f8", BLUE, "#0f3a73"])
cmap.set_bad(EMPTY)
fig = plt.figure(figsize=(6.9, 0.22 * len(rows) + 1.25), layout="constrained")
gs = fig.add_gridspec(1, 2, width_ratios=[2.7, 1])

ax = fig.add_subplot(gs[0])
ax.imshow(np.ma.masked_invalid(L.to_numpy(float)), cmap=cmap, norm=Normalize(LIFT_MIN, LIFT_MAX), aspect="auto")
ax.set_xticks(range(len(states)), [s.split("_")[0] for s in states], rotation=90, fontsize=6.5)
ax.xaxis.tick_top()
ax.set_yticks(range(len(rows)), [f"{label(n)} ({rows.share[n]:.1%})" for n in rows.index], fontsize=6.8)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
for i in range(L.shape[0]):
    for j in range(L.shape[1]):
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="white", lw=1.0))
        v = L.iat[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.6, color="white" if v > 3.6 else INK)
ax.axvline(11.5, color="white", lw=3)                                   # gap between the 'high' and the 'low' block
ax.set_xlim(-.5, len(states) - .5)
ax.text(5.5, -3.6, "zone price high", ha="center", va="bottom", color=INK2, fontsize=7)
ax.text(17.5, -3.6, "zone price low", ha="center", va="bottom", color=INK2, fontsize=7)
ax.text(-0.02, 1.0, "(a)", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, fontweight="bold")

bx = fig.add_subplot(gs[1])
top = int(max(observed, null.rules_kept.max()))
bx.hist(null.rules_kept, bins=np.arange(0, top + 6, 4), color=GREY, edgecolor="white", lw=.6)
bx.axvline(observed, color=BLUE, lw=1.6)
bx.set_xlim(0, observed * 1.12)
bx.text(observed - 2, bx.get_ylim()[1] * 0.93, f"real data\n{observed}", ha="right", va="top", color=BLUE, fontsize=7)
bx.text(null.rules_kept.mean() + 18, bx.get_ylim()[1] * 0.55,
        f"200 shifted\ncopies\nmean {null.rules_kept.mean():.0f}, max {int(null.rules_kept.max())}", ha="left", va="top", color=INK2, fontsize=7)
bx.set_xlabel("rules that pass the thresholds"); bx.set_ylabel("shifted copies")
for side in ("top", "right"): bx.spines[side].set_visible(False)
for side in ("left", "bottom"): bx.spines[side].set_color(GREY)
bx.tick_params(length=2, color=GREY)
bx.text(-0.28, 1.0, "(b)", transform=bx.transAxes, ha="right", va="bottom", fontsize=8, fontweight="bold")

# 4. SAVE. PDF is what LaTeX includes (sharp at any size); PNG is just for looking at.
fig.savefig(OUT / "fig_rules.pdf"); fig.savefig(OUT / "fig_rules.png", dpi=200)
print("saved", OUT / "fig_rules.pdf")
