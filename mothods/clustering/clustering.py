"""Cluster hourly congestion patterns. Run from the project: python mothods/clustering/clustering.py"""
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/processed"


def hourly_patterns(matrix, duration):
    """One equally weighted row per hour; entries are fractions of that hour binding."""
    if not matrix.index.equals(duration.index) or matrix.index.has_duplicates:
        raise ValueError("Binding and duration timestamps must match and be unique")
    if not duration.resample("h").sum().eq(1).all():
        raise ValueError("Missing or overlapping JAO intervals")
    return matrix.astype(float).mul(duration, axis=0).resample("h").sum()


def save_context(assignments):
    environment = pd.read_csv(DATA / "environment.csv", index_col="timestamp", parse_dates=["timestamp"])
    prices = pd.read_csv(DATA / "prices.csv", index_col="timestamp", parse_dates=["timestamp"])
    context = environment.join(prices.resample("h").mean().add_prefix("price_"))
    rows = []
    for cluster, group in assignments.groupby("cluster"):
        for feature in context:
            values = context.loc[group.index, feature]
            rows.append({"cluster": cluster, "feature": feature, "mean": values.mean(),
                         "observed_hours": int(values.notna().sum()), "total_cluster_hours": len(group)})
    pd.DataFrame(rows).to_csv(HERE / "context.csv", index=False)


def main():
    matrix = pd.read_csv(DATA / "binding_matrix.csv", index_col="timestamp", parse_dates=["timestamp"])
    intervals = pd.read_csv(DATA / "intervals.csv", index_col="timestamp", parse_dates=["timestamp"])
    if not matrix.dtypes.eq(bool).all():
        raise ValueError("Expected True/False binding columns")
    patterns = hourly_patterns(matrix, intervals.duration_hours)
    # All features share the same 0–1 scale. No standardization that would amplify rare elements.
    counts = patterns.sum(axis=1)
    patterns = patterns.loc[:, patterns.nunique().gt(1)]
    if patterns.isna().any().any():
        raise ValueError("Missing clustering features")
    scores, best = [], None
    with threadpool_limits(limits=4):
        for k in range(2, 9):
            model = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels = model.fit_predict(patterns)
            db = davies_bouldin_score(patterns, labels)
            silhouette = silhouette_score(patterns, labels, sample_size=min(2000, len(patterns)), random_state=42)
            scores.append({"k": k, "davies_bouldin": db, "silhouette": silhouette, "inertia": model.inertia_})
            print(f"k={k}: Davies-Bouldin={db:.3f}, silhouette={silhouette:.3f}", flush=True)
            if best is None or db < best[0]:
                best = (db, labels)

    # Number clusters from lowest to highest average binding count for readability.
    labels = pd.Series(best[1], index=patterns.index)
    order = counts.groupby(labels).mean().sort_values().index
    labels = labels.map({old: new for new, old in enumerate(order, 1)})
    assignments = pd.DataFrame({"cluster": labels, "binding_elements": counts})
    assignments.to_csv(HERE / "clusters.csv")
    save_context(assignments)
    pd.DataFrame(scores).to_csv(HERE / "scores.csv", index=False)
    summary = []
    for cluster, group in assignments.groupby("cluster"):
        top = patterns.loc[group.index].mean().sort_values(ascending=False).head(5)
        summary.append({"cluster": cluster, "hours": len(group),
                        "share_percent": 100 * len(group) / len(patterns),
                        "mean_binding_elements": group.binding_elements.mean(),
                        "top_elements": "; ".join(f"{name} ({value:.0%})" for name, value in top.items())})
    pd.DataFrame(summary).to_csv(HERE / "summary.csv", index=False)
    print(f"Selected {len(summary)} clusters for {len(patterns):,} hours; results in {HERE}", flush=True)
    from figures import make_figures
    make_figures()


if __name__ == "__main__":
    main()
