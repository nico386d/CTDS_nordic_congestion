"""Two versions of the step 7 report figure (step 7 is frozen; this only reads its outputs).
Run from the project: python -X utf8 report/step7_luck_figures.py

Every number comes from mothods/predict/results.csv (random forest B and the month-only baseline) and
mothods/predict/chance_test.csv (the 200 week-shuffled forests per bottleneck). Before drawing, the plotted values are
checked against the "Verdicts by group" table in mothods/predict/README.md, and the script stops on any mismatch.

Version A, report/figures/step7_beat_luck.{png,pdf}: the shuffled forests against the real model, nothing else.
Version B, report/figures/step7_verdict.{png,pdf}: the same plus the 95% range, the calendar alone and the verdicts.
Partner of version A, report/figures/forest_vs_month_only.{png,jpg,pdf}: the forest against the month-only score, drawn on
version A's exact layout (same rows, labels, axis and plot position) so the two line up when stacked."""
from pathlib import Path
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREDICT = HERE.parent / "mothods" / "predict"
OUT = HERE / "figures"
CM = 1 / 2.54
WIDTH = 16 * CM
LABELS = {"21": "Finland → Estonia export (EstLink)", "42": "Snitt 3, inside SE3", "23": "SE1 → Finland border",
          "4": "DK1 → NL, SE4 → DE/LT cables (10 elements)", "5": "NO1–SE3 corridor (9 elements)",
          "16": "Øresund import ties, SE4 → DK2", "6": "Denmark → Germany export ties (6 elements)",
          "2": "North Swedish AC lines (12 elements)", "37": "Line UL24, inside SE1",
          "3": "SwePol group, SE4 → Poland (11 elements)", "1": "Konti-Skan group, SE3 → DK1 (15 elements)"}
# (n elements): the full Louvain community size (mothods/graph_clustering/nodes.csv); one-member groups carry no count.
VERDICTS = {"predictable": "beats luck and the calendar", "seasonal only": "beats luck, but the calendar does as well",
            "not predictable": "luck does as well"}
INK, MUTED, SHUFFLED, DARK = "#0b0b0b", "#52514e", "#8f8e88", "#3b3a37"
STRONG = "#2a78d6"
COLOURS = {"predictable": STRONG, "seasonal only": "#eb6834", "not predictable": "#7a7973"}
HEADING_INK = {"predictable": "#1c5aa6", "seasonal only": "#b8471c", "not predictable": MUTED}
XLABEL = "Area under ROC: how well expensive-event hours were identified in test year data (1.0 = perfect)"
ALPHA = .05
SAME = .02  # The calendar alone counts as coinciding with the model when the two scores are closer than this.
MARGIN, RIGHT_EDGE = .012, .985  # Figure fractions: left edge of title and labels, right edge of the value column.


def load():
    results = pd.read_csv(PREDICT / "results.csv", dtype={"group": str})
    forest = results.loc[results.model.eq("random forest") & results.features.eq("B")].set_index("group")
    month = results.loc[results.model.eq("month")].set_index("group").roc_auc
    chance = pd.read_csv(PREDICT / "chance_test.csv", dtype={"group": str})
    weeks = chance.loc[chance.target.eq("group") & chance.method.eq("weeks")]
    nulls = {group: part.sort_values("shuffle").roc_auc.to_numpy() for group, part in weeks.groupby("group")}
    rows = []
    for group, item in forest.iterrows():
        null = nulls[group]
        if len(null) != 200 or not np.isfinite(null).all():
            raise SystemExit(f"Group {group}: expected 200 finite week-shuffle scores, found {np.isfinite(null).sum()}.")
        matched = int((null >= item.roc_auc).sum())  # predict.py: p is the share of shuffles scoring at least as high.
        if abs(matched / len(null) - item.p_week) > 1e-12:
            raise SystemExit(f"Group {group}: chance_test.csv gives p {matched / len(null)}, results.csv {item.p_week}.")
        rows.append({"group": group, "label": LABELS[group], "score": item.roc_auc, "low": item.roc_low, "high": item.roc_high,
                     "month": month[group], "q": item.q_week, "verdict": item.verdict_week, "events": int(item.y2_events),
                     "matched": matched, "beaten": 1 - matched / len(null), "null": null})
    table = pd.DataFrame(rows).set_index("group")
    if set(table.index) != set(LABELS):
        raise SystemExit(f"Expected the 11 step 7 groups, found {sorted(table.index)}.")
    return table


def check_readme(table, path=PREDICT / "README.md"):
    """Compare every plotted value with the README's "Verdicts by group" table (as printed there, to its decimals)."""
    section = path.read_text(encoding="utf-8").split("## Verdicts by group", 1)[1].split("\n## ", 1)[0]
    cells = {}
    for line in section.splitlines():
        parts = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if parts and parts[0].isdigit():
            cells[parts[0]] = parts
    problems = []
    for group, row in table.iterrows():
        readme = cells.get(group)
        if readme is None:
            problems.append(f"group {group}: no README row")
            continue
        expected = {"year 2 events": (readme[2].split(" (")[0].replace(",", ""), str(row.events)),
                    "forest B and 95% range": (readme[3], f"{row.score:.2f} ({row.low:.2f}–{row.high:.2f})"),
                    "month only": (readme[4].split(" (")[0], f"{row.month:.2f}"),
                    "week shuffles mean (95th pct)": (readme[5], f"{row.null.mean():.2f} ({np.percentile(row.null, 95):.2f})"),
                    "week p / q": (readme[6], f"{row.matched / len(row.null):.3f} / {row.q:.3f}"),
                    "verdict": (readme[7].strip("*"), row.verdict)}
        problems += [f"group {group} {name}: README {got!r}, plotted {want!r}" for name, (got, want) in expected.items() if got != want]
    if problems:
        raise SystemExit("Plotted values don't match the README; nothing drawn.\n" + "\n".join(problems))
    print(f"README check: {len(table)} groups × {len(expected)} columns match the Verdicts by group table.")


def strip(ax, y, null, group):
    jitter = np.random.default_rng(int(group)).uniform(-.27, .27, len(null))
    ax.scatter(null, y + jitter, s=2.4, color=SHUFFLED, alpha=.4, linewidths=0, zorder=2)


def real_dot(ax, x, y, colour):
    ax.plot(x, y, "o", color=colour, markersize=7, markeredgecolor="white", markeredgewidth=.8, zorder=6)


def coin_flip(ax, top, bottom, label=True):
    ax.plot([.5, .5], [top, bottom], linestyle=(0, (1, 2)), color=MUTED, linewidth=.9, zorder=1)
    if label:
        ax.text(.5, top - .04, "coin flip", ha="center", va="bottom", fontsize=6.5, color=MUTED)


def off_scale(table):
    """Shuffled scores below the axis start are not drawn; say how many (and print which bottlenecks)."""
    counts = {group: int((row.null < .2).sum()) for group, row in table.iterrows()}
    total = sum(counts.values())
    print("shuffled scores below 0.2 (not drawn):", {group: count for group, count in counts.items() if count})
    return f"{total} of the {sum(len(null) for null in table.null):,} shuffled scores lie below 0.2 and are not shown." if total else ""


def footnote(fig, text):
    fig.text(MARGIN, .012, textwrap.fill(text, 134), fontsize=6.2, color=MUTED, va="bottom", linespacing=1.25)


def axes_style(ax, rows_top, rows_bottom, header_room):
    ax.set_xlim(.2, 1)
    ax.set_xticks(np.arange(.2, 1.01, .1), [f"{value:.1f}" for value in np.arange(.2, 1.01, .1)])
    ax.set_ylim(rows_bottom + .9, rows_top - header_room)
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(axis="x", length=0, colors=MUTED, pad=1)
    ax.set_xlabel(XLABEL, color=MUTED, fontsize=7, labelpad=4)


def place_axes(fig, ax, texts, column_texts, top_cm, bottom_cm, height_cm):
    """Put the plot between the label column and the value column, measured from the drawn text."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    labels_right = max(to_fig.transform(text.get_window_extent(renderer))[1, 0] for text in texts)
    column_left = min(to_fig.transform(text.get_window_extent(renderer))[0, 0] for text in column_texts)
    left, right = labels_right + .02, column_left - .025
    ax.set_position([left, bottom_cm / height_cm, right - left, 1 - (top_cm + bottom_cm) / height_cm])


def header(fig, title, handles, labels, height_cm):
    fig.text(MARGIN, 1 - .25 / height_cm, title, ha="left", va="top", fontsize=10, fontweight="bold", color=INK)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(MARGIN - .006, 1 - .85 / height_cm), ncols=len(handles),
               frameon=False, fontsize=7, handletextpad=.5, columnspacing=1.6, borderaxespad=0, borderpad=0,
               scatterpoints=4, scatteryoffsets=[.35, .65, .45, .55], handler_map={tuple: HandlerTuple(ndivide=None, pad=.4)})


def shuffled_handle():
    return plt.scatter([], [], s=2.4 * 1.6, color=SHUFFLED, alpha=.7, linewidths=0)


def save(fig, name, suffixes=(".png", ".pdf")):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in suffixes:
        fig.savefig((OUT / name).with_suffix(suffix), dpi=300, facecolor="white", **({"pil_kwargs": {"quality": 95}} if suffix == ".jpg" else {}))
    plt.close(fig)
    print(f"wrote {OUT / name} as {', '.join(suffixes)}")


PAIR_HEIGHT, PAIR_TOP, PAIR_BOTTOM = 8.05, 1.45, 1.15  # cm; shared by the two paired figures.


LINE2_CM = 2.54 / 6  # A second legend line, for variants whose legend can't fit on one: exactly 50 px at 300 dpi.


def paired_figure(order, title, handles, labels, values, heading, draw_row, position=None, legend2=None):
    """The layout the pair shares: title, one-line legend, row labels, value column with a two-line heading, x-axis.
    The first figure measures the plot's position from its text; the second reuses that position so rows and axes line up.
    legend2 (handles, labels), for variants only: a second legend line; the figure grows by LINE2_CM at the top and
    everything below the legend keeps its size and its distance from the bottom edge."""
    extra = LINE2_CM if legend2 else 0.
    height = PAIR_HEIGHT + extra
    fig = plt.figure(figsize=(WIDTH, height * CM))
    ax = fig.add_axes([0, 0, 1, 1])
    rows = np.arange(len(order))
    label_y = blended_transform_factory(fig.transFigure, ax.transData)
    texts, column = [], []
    for y, (group, row) in zip(rows, order.iterrows()):
        draw_row(ax, y, group, row)
        texts.append(ax.text(MARGIN, y, row.label, transform=label_y, ha="left", va="center", fontsize=7.5, color=INK))
        column.append(ax.text(RIGHT_EDGE, y, values[group], transform=label_y, ha="right", va="center", fontsize=7.5, color=INK))
    column.append(ax.text(RIGHT_EDGE, -.75, heading, transform=label_y, ha="right", va="bottom", fontsize=6.5, color=MUTED,
                          linespacing=1.1))
    axes_style(ax, 0, rows[-1], header_room=1.7)
    header(fig, title, handles, labels, height)
    if legend2:
        fig.legend(*legend2, loc="upper left", bbox_to_anchor=(MARGIN - .006, 1 - (.85 + LINE2_CM) / height), ncols=len(legend2[0]),
                   frameon=False, fontsize=7, handletextpad=.5, columnspacing=1.6, borderaxespad=0, borderpad=0)
    if position is None:
        place_axes(fig, ax, texts, column, top_cm=PAIR_TOP + extra, bottom_cm=PAIR_BOTTOM, height_cm=height)
    else:
        ax.set_position(position)
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    renderer = fig.canvas.get_renderer()
    gaps = {"labels to plot": ax.get_position().x0 - max(to_fig.transform(t.get_window_extent(renderer))[1, 0] for t in texts),
            "plot to value column": min(to_fig.transform(t.get_window_extent(renderer))[0, 0] for t in column) - ax.get_position().x1}
    print(f"{title!r}: " + ", ".join(f"{name} {gap * WIDTH * 25.4:.1f} mm" for name, gap in gaps.items()))
    if min(gaps.values()) <= 0:
        raise SystemExit(f"{title!r}: text overlaps the plot; nothing saved.")
    geometry = to_fig.transform(ax.transData.transform([(x, y) for y in rows for x in (.2, 1.)]))
    return fig, ax, geometry


def a_order(table):
    """Version A's row order: share of shuffled forests beaten, then the forest's score."""
    return table.assign(neg_beaten=-table.beaten, neg_score=-table.score).sort_values(["neg_beaten", "neg_score"])


def version_a(table, name="step7_beat_luck", extra=None, legend2=None):
    """For variants only, drawn on top of the unchanged figure: `extra` = (draw(ax, y, group, row), legend handle or None,
    legend label or None); `legend2` = (handles, labels) for a second legend line."""
    order = a_order(table)

    def draw(ax, y, group, row):
        strip(ax, y, row.null, group)
        real_dot(ax, row.score, y, STRONG)
        if extra:
            extra[0](ax, y, group, row)

    handles = [shuffled_handle(), Line2D([], [], marker="o", color=STRONG, linestyle="", markersize=6, markeredgecolor="white")]
    labels = ["200 forests trained on shuffled data", "The forest trained on real data"]
    if extra and extra[1] is not None:
        handles, labels = handles + [extra[1]], labels + [extra[2]]
    fig, ax, geometry = paired_figure(
        order, "Random forest: real data vs. shuffled data", handles, labels,
        {group: f"{row.matched} / 200" for group, row in order.iterrows()}, "shuffled forests that\nmatched or beat it", draw,
        legend2=legend2)
    position = ax.get_position().bounds
    save(fig, name)
    return order, position, geometry


def style():
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


FAMILIES = {"wind": "Wind forecast", "solar": "Solar forecast", "load": "Demand forecast", "residual load": "Residual load",
            "reservoirs": "Reservoir levels", "calendar": "Hour and weekday", "RAM": "RAM"}  # predict.py family -> shown name.
SHOW_FROM = .02  # Cell values are printed from this importance up.


def load_importance():
    """Family-level permutation importance for forest B on year 2 (mothods/predict/importance.csv), checked against the
    README's "What drives each group" section: each group's top three families, their order and their values to 3 decimals."""
    data = pd.read_csv(PREDICT / "importance.csv", dtype={"group": str})
    family = data.loc[data.level.eq("family")]
    grid = family.pivot(index="group", columns="family", values="roc_auc_drop")[list(FAMILIES)]
    if grid.isna().any().any() or set(grid.index) != set(LABELS):
        raise SystemExit("importance.csv must hold all 7 families for all 11 groups.")
    section = (PREDICT / "README.md").read_text(encoding="utf-8").split("## What drives each group", 1)[1].split("\n## ", 1)[0]
    problems = []
    for group in grid.index:
        match = re.search(rf"\*\*Group {group}\*\* .*?main families (.+?)\. Top 10", section)
        if not match:
            problems.append(f"group {group}: no README line")
            continue
        readme = [(name, value) for name, value in re.findall(r"([a-zA-Z ]+?) \(([+-]\d\.\d{3})\)", match.group(1))]
        ranked = family.loc[family.group.eq(group)].sort_values("rank").head(3)
        mine = [(row.family, f"{row.roc_auc_drop:+.3f}") for row in ranked.itertuples()]
        if [(name.strip(), value) for name, value in readme] != mine:
            problems.append(f"group {group}: README {readme}, importance.csv {mine}")
        if list(ranked.family) != list(grid.loc[group].sort_values(ascending=False).index[:3]):
            problems.append(f"group {group}: the rank column disagrees with the values")
    if problems:
        raise SystemExit("importance.csv doesn't match the README; nothing drawn.\n" + "\n".join(problems))
    print(f"importance check: top three families and values match the README for all {len(grid)} groups")
    return grid


EXPLANATION = "Drop in area under ROC when test year data was shuffled"  # Under the grid, like version A's axis label.


def input_importance(table, position, name="forest_input_importance"):
    """The partner of version A: same rows, labels and plot area, with a grid of family importances instead of the axis."""
    grid = load_importance()
    order = a_order(table)
    top_five = list(order.index[:5])
    if not (order.loc[top_five, "matched"].eq(0).all() and order.matched.iloc[5:].gt(0).all()):
        raise SystemExit("The first five rows must be exactly the groups that beat all their shuffled forests.")
    ys = list(range(len(order)))  # One block; the six rows that didn't beat their shuffled forests keep grey labels.
    pitch = (PAIR_HEIGHT - PAIR_TOP - PAIR_BOTTOM) / ((len(order) - 1) + .9 + 1.7)  # cm per row, as in version A.
    top_cm, bottom_cm = 2.5, .7  # Title and column headers above; the explanation line below the grid.
    rows_cm = (ys[-1] + 1) * pitch
    height = top_cm + rows_cm + bottom_cm
    fig = plt.figure(figsize=(WIDTH, height * CM), dpi=300)  # Measure text at the resolution it is saved at.
    ax = fig.add_axes([position[0], bottom_cm / height, position[2], rows_cm / height])
    ax.set_xlim(0, len(FAMILIES))
    ax.set_ylim(ys[-1] + .5, -.5)
    ax.axis("off")
    cmap = LinearSegmentedColormap.from_list("white_to_blue", ["#ffffff", STRONG])
    vmax = float(grid.to_numpy().max())
    norm = Normalize(0, vmax)
    label_y = blended_transform_factory(fig.transFigure, ax.transData)
    texts = []
    for y, group in zip(ys, order.index):
        caution = group not in top_five
        for x, key in enumerate(FAMILIES):
            value = grid.loc[group, key]
            ax.add_patch(Rectangle((x, y - .5), 1, 1, facecolor=cmap(norm(max(value, 0))), edgecolor="#e1e0d9", linewidth=.5))
            if value >= SHOW_FROM:
                ax.text(x + .5, y, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if value > .55 * vmax else INK)
        texts.append(ax.text(MARGIN, y, LABELS[group], transform=label_y, ha="left", va="center", fontsize=7.5,
                             color=MUTED if caution else INK))
    headers = [ax.text(x + .5, -.62, name, rotation=40, rotation_mode="anchor", ha="left", va="bottom", fontsize=6.5, color=INK)
               for x, name in enumerate(FAMILIES.values())]
    title = fig.text(MARGIN, 1 - .25 / height, "Random forest: which inputs mattered", ha="left", va="top", fontsize=10,
                     fontweight="bold", color=INK)
    below = ax.text(len(FAMILIES) / 2, ys[-1] + .5 + .3, EXPLANATION, ha="center", va="top", fontsize=7, color=MUTED)
    fig.canvas.draw()
    renderer, to_fig = fig.canvas.get_renderer(), fig.transFigure.inverted()
    box = lambda text: to_fig.transform(text.get_window_extent(renderer))
    # The grid starts after the longest label with version A's 0.02 gap (version A's axis can start sooner because nothing
    # is drawn near 0.2, but a grid cell is filled from its edge) and runs to the right margin, where version A has its
    # value column.
    left = max(position[0], max(box(t)[1, 0] for t in texts) + .02)
    ax.set_position([left, bottom_cm / height, RIGHT_EDGE - left, rows_cm / height])
    fig.canvas.draw()
    across = {"labels to grid": left - max(box(t)[1, 0] for t in texts),
              "column headers to the right margin": RIGHT_EDGE - max(box(h)[1, 0] for h in headers),
              "line below the grid to the margins": min(box(below)[0, 0] - MARGIN, RIGHT_EDGE - box(below)[1, 0])}
    down = {"title to column headers": box(title)[0, 1] - max(box(h)[1, 1] for h in headers),
            "grid to the line below it": bottom_cm / height - box(below)[1, 1], "line below to the bottom edge": box(below)[0, 1]}
    gaps = {**{k: v * WIDTH * 25.4 for k, v in across.items()}, **{k: v * height * CM * 25.4 for k, v in down.items()}}
    print(f"{name}: " + ", ".join(f"{k} {v:.1f} mm" for k, v in gaps.items())
          + f"; height {height:.2f} cm; largest value {vmax:.3f} ({grid.stack().idxmax()})")
    if min(gaps.values()) <= 0:
        raise SystemExit(f"{name}: text overlaps; nothing saved.")
    tops = {LABELS[g]: (FAMILIES[grid.loc[g].idxmax()] if grid.loc[g].max() > 0 else f"none (largest {grid.loc[g].max():+.3f})")
            for g in order.index}
    print("most important input:", "; ".join(f"{k}: {v}" for k, v in tops.items()))
    save(fig, name, (".png", ".jpg", ".pdf"))


MONTH_GREY = "#7a7973"


def forest_vs_month_only(table, order, position, reference):
    """The partner of version A: same rows, labels, axis and layout, with the month-only score instead of the shuffled forests."""
    clears = {group: "yes" if row.low > row.month else "no" for group, row in order.iterrows()}
    for group, row in order.iterrows():  # Among groups that beat luck, "yes" must be exactly the predictable ones.
        if row.q <= ALPHA and (clears[group] == "yes") != (row.verdict == "predictable"):
            raise SystemExit(f"Group {group}: the yes/no column disagrees with the saved verdict {row.verdict!r}.")

    def draw(ax, y, group, row):
        ring = abs(row.month - row.score) < SAME
        if not ring:
            ax.plot([row.month, row.score], [y, y], color=MONTH_GREY, linewidth=.9, zorder=3, solid_capstyle="butt")
            ax.plot(row.month, y, "D", markersize=5.5, markerfacecolor="white", markeredgecolor=MONTH_GREY, markeredgewidth=1.1,
                    zorder=5)
        ax.hlines(y, row.low, row.high, color=STRONG, linewidth=1.3, zorder=4)
        if ring:
            ax.plot(row.score, y, "o", markersize=11.5, markerfacecolor="none", markeredgecolor=MONTH_GREY, markeredgewidth=1.1,
                    zorder=7)
        real_dot(ax, row.score, y, STRONG)

    fig, ax, geometry = paired_figure(
        order, "Random forest vs. a month-only guess",
        [Line2D([], [], marker="D", linestyle="", markersize=5.5, markerfacecolor="white", markeredgecolor=MONTH_GREY, markeredgewidth=1.1),
         Line2D([], [], marker="o", color=STRONG, markersize=6, markeredgecolor="white", linewidth=1.3)],
        ["A guess from the month alone", "The forest trained on real data (with 95% range)"],
        clears, "forest's range clears\nthe month-only score", draw, position=position)
    shift = np.abs(geometry - reference).max() * np.array([WIDTH, PAIR_HEIGHT * CM]).max() * 300
    print(f"rows and x-axis against the first figure: largest difference {shift:.3f} px at 300 dpi")
    if shift > .5:
        raise SystemExit("The rows don't line up with the first figure; nothing saved.")
    save(fig, "forest_vs_month_only", (".png", ".jpg", ".pdf"))
    print("forest's range clears the month-only score:", ", ".join(f"{group} {value}" for group, value in clears.items()))
    print("ring instead of diamond:", [group for group, row in order.iterrows() if abs(row.month - row.score) < SAME])


def version_b(table):
    sections, y, layout = [], 0., []
    for verdict in VERDICTS:
        part = table.loc[table.verdict.eq(verdict)].sort_values("score", ascending=False)
        layout.append((verdict, y, [(group, y + 1 + i) for i, group in enumerate(part.index)]))
        y += len(part) + 1 + .55
    last = layout[-1][2][-1][1]
    height = 12.2
    fig = plt.figure(figsize=(WIDTH, height * CM))
    ax = fig.add_axes([0, 0, 1, 1])
    label_y = blended_transform_factory(fig.transFigure, ax.transData)
    texts, column = [], []
    for verdict, heading_y, members in layout:
        name = ax.text(MARGIN, heading_y + .1, verdict.capitalize() + ":", transform=label_y, ha="left", va="center", fontsize=7.5,
                       fontweight="bold", color=HEADING_INK[verdict])
        ax.annotate(" " + VERDICTS[verdict], xy=(1, .5), xycoords=name, ha="left", va="center", fontsize=7.5, color=MUTED)
        for group, row_y in members:
            row = table.loc[group]
            colour = COLOURS[verdict]
            strip(ax, row_y, row.null, group)
            ax.hlines(row_y, row.low, row.high, color=colour, linewidth=1.8, zorder=4)
            if abs(row.month - row.score) < SAME:
                ax.plot(row.score, row_y, "o", markersize=11.5, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1, zorder=7)
            else:
                ax.plot(row.month, row_y, "D", markersize=5, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1, zorder=5)
            real_dot(ax, row.score, row_y, colour)
            bold = verdict == "predictable"
            texts.append(ax.text(MARGIN + .012, row_y, row.label, transform=label_y, ha="left", va="center", fontsize=7.5, color=INK,
                                 fontweight="bold" if bold else "normal"))
            column.append(ax.text(RIGHT_EDGE, row_y, f"{row.events:,}", transform=label_y, ha="right", va="center", fontsize=7.5,
                                  color=INK, fontweight="bold" if bold else "normal"))
        coin_flip(ax, members[0][1] - .5, members[-1][1] + .5, label=verdict == "predictable")
    column.append(ax.text(RIGHT_EDGE, -.75, "events in\nyear 2", transform=label_y, ha="right", va="bottom", fontsize=6.5, color=MUTED,
                          linespacing=1.1))
    axes_style(ax, 0, last, header_room=1.7)
    model = Line2D([], [], color=DARK, marker="o", markersize=5.5, markeredgecolor="white", linewidth=1.8)  # Colour key: the headings.
    header(fig, "Two of eleven bottlenecks can be seen coming",
           [shuffled_handle(), Line2D([], [], marker="D", linestyle="", markersize=5, markerfacecolor="white", markeredgecolor=INK), model],
           ["200 forests trained on shuffled data", "The calendar alone", "The model, with its 95% range"], height)
    footnote(fig, f"Beats luck: q ≤ {ALPHA} in the week-shuffle test (Benjamini–Hochberg across the 11 bottlenecks). Beats the "
             "calendar: the model's whole 95% range (from resampling whole weeks) lies above the calendar-only score. A ring marks "
             f"where the calendar alone scores the same as the model. {off_scale(table)}")
    place_axes(fig, ax, texts, column, top_cm=1.45, bottom_cm=2.3, height_cm=height)
    # This plot sits further right than version A's, so the centred axis label would run off the page: end it at the
    # value column's right edge instead, at the same height.
    fig.canvas.draw()
    label = ax.xaxis.label
    y = ax.transAxes.inverted().transform(label.get_window_extent(fig.canvas.get_renderer()))[:, 1].mean()
    label.set_horizontalalignment("right")
    label.set_verticalalignment("center")
    ax.xaxis.set_label_coords(RIGHT_EDGE, y, transform=blended_transform_factory(fig.transFigure, ax.transAxes))
    save(fig, "step7_verdict")
    return layout


def main():
    style()
    table = load()
    check_readme(table)
    order, position, geometry = version_a(table)
    print("version A order:", ", ".join(f"{group} ({row.matched}/200, {row.score:.3f})" for group, row in order.iterrows()))
    forest_vs_month_only(table, order, position, geometry)
    input_importance(table, position)
    layout = version_b(table)
    print("version B order:", " | ".join(f"{verdict}: " + ", ".join(group for group, _ in members) for verdict, _, members in layout))
    print("ring instead of diamond:", [group for group, row in table.iterrows() if abs(row.month - row.score) < SAME])


if __name__ == "__main__":
    main()
