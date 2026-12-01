"""Draws docs/pipeline.png, the overview figure used in the README. Run: python docs/make_pipeline.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "pipeline.png"
BLUE, ORANGE, GREY = "#245a81", "#bd6325", "#e9e7e2"
H = 1.1

# (x, y, width, text, colour)
boxes = [
    (0.1, 3.0, 3.3, "Raw data\nJAO shadow prices, PTDFs\nENTSO-E prices, load, wind", GREY),
    (4.0, 3.0, 2.4, "main.py\nprocessed CSVs\n(data/processed)", BLUE),
    (7.0, 4.6, 3.4, "Price decomposition\nprice from PTDF x shadow price", BLUE),
    (7.0, 3.0, 3.4, "Apriori frequent itemsets\nconstraints that bind together", BLUE),
    (7.0, 1.4, 3.4, "K-means\nhourly binding regimes", BLUE),
    (11.0, 3.0, 2.6, "Louvain\ngroups of constraints", BLUE),
    (14.2, 3.0, 3.2, "Answer key\nexpensive events per group", ORANGE),
    (14.2, 1.2, 3.2, "Next: day-ahead inputs\nRAM, forecasts, calendar\nrandom forest", ORANGE),
]

fig, ax = plt.subplots(figsize=(16, 6))
ax.set_xlim(0, 17.6)
ax.set_ylim(0.6, 6.4)
ax.axis("off")
for x, y, w, text, colour in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, H, boxstyle="round,pad=0.04", fc=colour, ec="none"))
    ax.text(x + w / 2, y + H / 2, text, ha="center", va="center", fontsize=10,
            color="black" if colour == GREY else "white")


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#444", lw=1.5))


mid = 3.0 + H / 2
arrow(3.5, mid, 3.95, mid)
for y in (4.6, 3.0, 1.4):
    arrow(6.5, mid, 6.95, y + H / 2)
arrow(10.5, mid, 10.95, mid)
arrow(13.7, mid, 14.15, mid)
arrow(15.8, 3.0, 15.8, 2.35)
ax.text(9.0, 6.1, "Phase 1: explain", ha="center", fontsize=13, color=BLUE, weight="bold")
ax.text(15.8, 6.1, "Phase 2: anticipate", ha="center", fontsize=13, color=ORANGE, weight="bold")
ax.text(15.8, 5.0, "answer key done,\nmodel in progress", ha="center", va="center", fontsize=9.5, color="#555")
fig.savefig(OUT, dpi=130, bbox_inches="tight", facecolor="white")
