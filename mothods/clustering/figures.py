"""Plot the saved clustering results. Run: python mothods/clustering/figures.py"""
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from clustering import HERE, DATA, hourly_patterns


def save(fig, name):
    fig.savefig(HERE / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {name}", flush=True)


def make_figures():
    scores = pd.read_csv(HERE / "scores.csv")
    clusters = pd.read_csv(HERE / "clusters.csv", index_col="timestamp", parse_dates=["timestamp"])
    matrix = pd.read_csv(DATA / "binding_matrix.csv", index_col="timestamp", parse_dates=["timestamp"])
    intervals = pd.read_csv(DATA / "intervals.csv", index_col="timestamp", parse_dates=["timestamp"])
    patterns = hourly_patterns(matrix, intervals.duration_hours)
    patterns = patterns.loc[:, patterns.nunique().gt(1)]
    if not clusters.index.equals(patterns.index):
        raise ValueError("Saved clusters and current binding data have different timestamps")
    ids = sorted(clusters.cluster.unique())
    colors = {cluster: plt.get_cmap("tab10")(i) for i, cluster in enumerate(ids)}
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    # Model selection, using the existing scores rather than fitting again.
    selected = int(scores.loc[scores.davies_bouldin.idxmin(), "k"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, column, title in zip(axes, ["davies_bouldin", "silhouette"],
                                  ["Davies–Bouldin · lower is better", "Silhouette · higher is better"]):
        ax.plot(scores.k, scores[column], "o-", color="#245a81", linewidth=2)
        ax.axvline(selected, color="#bd6325", linestyle="--", label=f"Selected k = {selected}")
        ax.set(title=title, xlabel="Number of clusters", ylabel="Score", xticks=scores.k)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle("Choosing the number of congestion clusters", fontsize=15)
    save(fig, "cluster_scores.png")

    # Two-dimensional projection for visualization; clustering used all features.
    pca = PCA(n_components=2, svd_solver="randomized", random_state=42)
    with threadpool_limits(limits=4):
        points = pca.fit_transform(patterns)
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for cluster in ids:
        mask = clusters.cluster.eq(cluster).to_numpy()
        ax.scatter(points[mask, 0], points[mask, 1], s=7, alpha=.3, color=colors[cluster],
                   linewidths=0, label=f"Cluster {cluster} ({mask.mean():.1%} of hours)")
    ax.set(title="Hourly binding patterns · PCA projection",
           xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} of variance)",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} of variance)")
    ax.legend(frameon=False, markerscale=3)
    fig.suptitle("K-means fitted on all binding features; PCA is for display only", fontsize=10)
    save(fig, "cluster_projection.png")

    # Occurrence across the complete project window, with monthly proportions.
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), layout="constrained")
    for cluster in ids:
        group = clusters.loc[clusters.cluster.eq(cluster)]
        axes[0].scatter(group.index, group.binding_elements, s=4, alpha=.55,
                        color=colors[cluster], linewidths=0, label=f"Cluster {cluster}")
    axes[0].set(title="When do the congestion clusters occur?", ylabel="Average binding elements per hour")
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[0].legend(frameon=False, ncols=len(ids))
    month = clusters.index.tz_localize(None).to_period("M")
    monthly = pd.crosstab(month, clusters.cluster.to_numpy(), normalize="index").reindex(columns=ids, fill_value=0)
    bottom = np.zeros(len(monthly))
    for cluster in ids:
        values = monthly[cluster].to_numpy() * 100
        axes[1].bar(np.arange(len(monthly)), values, bottom=bottom, width=.85, color=colors[cluster])
        bottom += values
    axes[1].set(ylim=(0, 100), ylabel="Share of observed hours (%)", xlabel="UTC month",
                xticks=np.arange(len(monthly)), xticklabels=[p.strftime("%b\n%Y") for p in monthly.index])
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(axis="y", alpha=.2)
    save(fig, "cluster_timeline.png")

    # Elements with the largest difference in binding frequency between clusters.
    profiles = patterns.groupby(clusters.cluster).mean()
    difference = profiles.max() - profiles.min()
    elements = difference.nlargest(12).index
    values = profiles[elements].T.to_numpy()
    fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
    im = ax.imshow(values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set(xticks=np.arange(len(ids)), xticklabels=[f"Cluster {i}" for i in ids],
           yticks=np.arange(len(elements)), yticklabels=[fill(name, 62) for name in elements],
           title="Elements that most distinguish the clusters")
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", labelrotation=35, labelsize=9)
    for row in range(len(elements)):
        for col in range(len(ids)):
            value = values[row, col]
            ax.text(col, row, f"{value:.0%}", ha="center", va="center", color="white" if value>.6 else "black")
    fig.colorbar(im, ax=ax, label="Fraction of time the element binds within the cluster", shrink=.75)
    save(fig, "cluster_profiles.png")


if __name__ == "__main__":
    make_figures()
