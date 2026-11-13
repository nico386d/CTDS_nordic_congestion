"""Figure for report section 2.3: which constraints matter for which zones.

WHAT EACH CELL SHOWS
    The average price effect (EUR/MWh) of ONE constraint on ONE zone, averaged over ALL time:
        effect = - PTDF[constraint, zone] x shadow price          (the formula from section 2.2)
    Red  = the constraint pushes this zone's price UP   relative to zones it does not touch.
    Blue = the constraint pushes this zone's price DOWN relative to zones it does not touch.
    Grey = (almost) no effect.
    The number on the right of each row is how much of the time the constraint is binding.

HOW TO RUN (from the repo root, with the project's virtual environment):
        python scratch/make_heatmap.py
    It writes scratch/figures/fig_heatmap.pdf (for LaTeX) and fig_heatmap.png (to look at).

THE SIX STEPS ARE NUMBERED IN THE CODE. Change the SETTINGS below to change the figure.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

# ------------------------------------------------------------------ SETTINGS
TOP_N = 10          # how many constraints (rows) to show
CUTOFF = 1e-6       # a constraint is binding if |shadow price| > CUTOFF (section 2.2)
ZONES = ["NO1", "NO2", "NO3", "NO4", "NO5", "SE1", "SE2", "SE3", "SE4", "FI", "DK1", "DK2"]   # column order
NAMES = {           # short labels: {"raw constraint name": "label shown in the figure"}; a missing name gets an automatic label
    "ENERGINET|AREA EAST_SVK TIES IMP MW": "Energinet East-SVK ties, import",
    "SVK|Svk_Snitt_3(ÖST>VÄST)": "SVK Snitt 3 (east to west)",
    "SVK|CL7 S1-2 - Terminal: Line 175": "SVK Line 175",
    "SVK|CL26 S4 - Terminal: Line 3162": "SVK Line 3162",
    "SVK|Svk_Snitt_2(SE2>SE3)": "SVK Snitt 2 (SE2 to SE3)",
    "STATNETT|S 420 Halden-Loviseholm + S 420 Hasle-Borgvik": "Statnett Halden-Loviseholm group",
    "FINGRID|FI_PTC_SE1-FI": "Fingrid PTC SE1-FI",
    "ENERGINET|T41 - Terminal: T41": "Energinet T41",
    "STATNETT|300KLABU-ORKDAL - Terminal: 300KLABU-ORKDAL_T1": "Statnett Klabu-Orkdal",
    "STATNETT|300BLAFALLI-MAURANGER - Terminal: 300BLAFALLI-MAURANGER_T2": "Statnett Blafalli-Mauranger",
}
SHOW_NUMBER_IF_ABOVE = 1.0   # print the value inside a cell only when |value| is at least this many EUR/MWh
# ------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# 1. LOAD. jao.csv = one row per (time step, constraint) with a shadow price and 12 PTDFs.
#    intervals.csv tells how long each time step lasts (1 h or 0.25 h) so that we count TIME, not rows (step 1 of 2.2).
cols = ["timestamp", "shadowPrice", "element_id", "is_physical"] + [f"ptdf_{z}" for z in ZONES]
J = pd.read_csv(ROOT / "data/processed/jao.csv", usecols=cols, parse_dates=["timestamp"])
iv = pd.read_csv(ROOT / "data/processed/intervals.csv", index_col="timestamp", parse_dates=["timestamp"])
share_of_time = iv.duration_hours / iv.duration_hours.sum()          # each time step's share of the whole window

# 2. KEEP ONLY BINDING PHYSICAL CONSTRAINTS (the same rule as the binding matrix).
B = J[J.is_physical & J.shadowPrice.abs().gt(CUTOFF)].copy()
B["w"] = B.timestamp.map(share_of_time)                               # the time share this row stands for

# 3. PRICE EFFECT PER ROW AND ZONE: - PTDF x shadow price, times its share of time.
#    Summing these over all rows of one constraint gives its average effect over the whole window
#    (time steps where it does not bind count as 0, because they have no row).
effect = -(B[[f"ptdf_{z}" for z in ZONES]].to_numpy() * B.shadowPrice.to_numpy()[:, None]) * B.w.to_numpy()[:, None]
M = pd.DataFrame(effect, columns=ZONES).groupby(B.element_id.to_numpy()).sum()      # constraints x zones

# 4. PICK THE TOP_N MOST IMPORTANT CONSTRAINTS: the largest total absolute effect over the 12 zones.
top = M.abs().sum(axis=1).sort_values(ascending=False).head(TOP_N).index
M = M.loc[top]
binding_share = (B.drop_duplicates(["timestamp", "element_id"]).groupby("element_id").w.sum()).loc[top]   # share of TIME binding

def label(name):
    if name in NAMES: return NAMES[name]
    tso, _, rest = name.partition("|")
    rest = rest.split(" - Terminal")[0] if " - Terminal" in rest else rest
    return (tso.title() + " " + rest)[:34] + ("..." if len(tso) + len(rest) + 1 > 34 else "")
print("\nThe numbers behind the colours (average price effect, EUR/MWh):")
print(M.rename(index=label).round(1).to_string())
print("Rows in the figure (copy a raw name into NAMES to give it a short label):")
for n, s in binding_share.items(): print(f"  {s:6.1%} binding | {n}")

# 5. DRAW. imshow paints the table M as coloured squares; a diverging colour map with grey in the middle.
INK, INK2, BLUE, RED, MID = "#0b0b0b", "#52514e", "#2a78d6", "#e34948", "#f0efec"
plt.rcParams.update({"font.size": 7.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "font.family": "DejaVu Sans"})
cmap = LinearSegmentedColormap.from_list("blue_grey_red", [BLUE, MID, RED])
vmax = float(np.ceil(M.abs().to_numpy().max() / 5) * 5)               # symmetric colour range, rounded up to a multiple of 5
fig, ax = plt.subplots(figsize=(6.4, 0.25 * len(M) + 1.0), layout="constrained")
im = ax.imshow(M.to_numpy(), cmap=cmap, norm=Normalize(-vmax, vmax), aspect="auto")
ax.set_xticks(range(len(ZONES)), ZONES); ax.xaxis.tick_top()
ax.set_yticks(range(len(M)), [label(n) for n in M.index])
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="white", lw=1.2))      # thin white gaps between cells
        v = M.iat[i, j]
        if abs(v) >= SHOW_NUMBER_IF_ABOVE:
            ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 0.55 * vmax else INK)
ax.set_xlim(-.5, len(ZONES) - .5)
ax.text(len(ZONES) - .35, -1.05, "binding", ha="left", va="center", color=INK2, fontsize=7)
for i, n in enumerate(M.index): ax.text(len(ZONES) - .35, i, f"{binding_share[n]:.1%} of time", ha="left", va="center", color=INK2, fontsize=7)
cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=.45, pad=.03, aspect=35)
cb.set_label("average price effect on the zone (EUR/MWh): red = pricier, blue = cheaper", fontsize=7)
cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=7)

# 6. SAVE. PDF is what LaTeX includes (sharp at any size); PNG is just for looking at.
fig.savefig(OUT / "fig_heatmap.pdf"); fig.savefig(OUT / "fig_heatmap.png", dpi=200)
print("saved", OUT / "fig_heatmap.pdf")
