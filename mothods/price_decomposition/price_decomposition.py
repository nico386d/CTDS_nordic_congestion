"""Published-constraint price attribution and validation against all 12 zonal prices."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mothods.common import DATA


def decompose(jao, prices, duration):
    zones = list(prices.columns)
    ptdf = jao[[f"ptdf_{z}" for z in zones]]
    if ptdf.isna().any().any() or prices.isna().any().any():
        raise ValueError("Missing active PTDFs or observed prices")
    contributions = ptdf.mul(-jao.shadowPrice, axis=0)
    contributions.columns = zones
    terms = contributions.groupby(jao.timestamp).sum().reindex(prices.index, fill_value=0)
    if not prices.index.equals(duration.index):
        raise ValueError("Prices and interval durations must align")
    difference = prices-terms
    base = difference.mean(axis=1)
    residual = difference.sub(base, axis=0)
    centered_price = prices.sub(prices.mean(axis=1), axis=0)
    centered_term = terms.sub(terms.mean(axis=1), axis=0)
    variance = centered_term.pow(2).sum(axis=1)
    beta1 = centered_price.mul(centered_term).sum(axis=1).div(variance.where(variance>1e-10))
    stats = pd.DataFrame({"reference_price": base, "beta1": beta1,
                          "rmse": residual.pow(2).mean(axis=1).pow(.5)})
    per_element = contributions.groupby([jao.element_id, jao.timestamp]).sum()
    weights = duration.reindex(per_element.index.get_level_values("timestamp")).to_numpy()
    mean = per_element.mul(weights, axis=0).groupby(level=0).sum()/duration.sum()
    mean_abs = per_element.abs().mul(weights, axis=0).groupby(level=0).sum()/duration.sum()
    attribution = mean.rename_axis(columns="zone").stack().rename("mean_contribution").to_frame()
    attribution["mean_absolute_contribution"] = mean_abs.rename_axis(columns="zone").stack()
    metadata = jao.groupby("element_id")[["cneName", "tso", "is_physical"]].first()
    attribution = attribution.reset_index().merge(metadata, on="element_id", how="left")
    return stats, residual, terms, attribution


def display_name(value):
    # Repair common source-text encoding artifacts for plot labels only.
    text = str(value).split("|", 1)[-1]
    for _ in range(2):
        for encoding in ["latin1", "cp1252"]:
            try:
                repaired = text.encode(encoding).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
            if len(repaired) < len(text):
                text = repaired
    return "".join(c for c in text if c.isprintable())[:64]


def main():
    jao = pd.read_csv(DATA/"jao.csv", parse_dates=["timestamp"])
    prices = pd.read_csv(DATA/"prices.csv", index_col="timestamp", parse_dates=["timestamp"])
    duration = pd.read_csv(DATA/"intervals.csv", index_col="timestamp", parse_dates=["timestamp"]).duration_hours
    # Every nonzero value is used, including allocation constraints and numerical residuals.
    stats, residual, terms, attribution = decompose(jao, prices, duration)
    stats.to_csv(HERE/"validation.csv")
    attribution.to_csv(HERE/"attribution.csv", index=False)
    zone_summary = pd.DataFrame({"mean_residual": residual.mul(duration, axis=0).sum()/duration.sum(),
                                 "mae": residual.abs().mul(duration, axis=0).sum()/duration.sum(),
                                 "rmse": residual.pow(2).mul(duration, axis=0).sum().div(duration.sum()).pow(.5)})
    zone_summary.rename_axis("zone").to_csv(HERE/"zone_errors.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    axes[0].hist(stats.rmse, bins=np.linspace(0, max(1,stats.rmse.quantile(.99)), 50), color="#245a81")
    axes[0].set(xlabel="Price reconstruction RMSE (EUR/MWh)", ylabel="Market intervals",
                title=f"Median RMSE {stats.rmse.median():.3f} · upper 1% outside plot range")
    day = "2025-01-15"
    observed = prices.loc[day,"SE3"]
    rebuilt = (terms.SE3+stats.reference_price).loc[day]
    axes[1].plot(observed.index, observed, label="Observed SE3", linewidth=2)
    axes[1].plot(rebuilt.index, rebuilt, "--", label="Reconstructed SE3")
    axes[1].set(title=f"SE3 · {day} UTC", ylabel="EUR/MWh", xlabel="UTC timestamp")
    axes[1].tick_params(axis="x", labelrotation=30)
    axes[1].legend(frameon=False)
    fig.savefig(HERE/"price_validation.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(14,6),layout="constrained")
    for ax, zone in zip(axes,["DK1","SE3"]):
        top = attribution[attribution.zone.eq(zone)].nlargest(8,"mean_absolute_contribution").sort_values("mean_contribution")
        labels = [display_name(n) for n in top.element_id]
        ax.barh(labels, top.mean_contribution, color=["#bd6325" if v>0 else "#245a81" for v in top.mean_contribution])
        ax.axvline(0,color="black",linewidth=.7)
        ax.set(title=zone, xlabel="Time-weighted mean contribution (EUR/MWh)")
        ax.tick_params(axis="y",labelsize=7)
    fig.suptitle("Largest average absolute contributors · contributions relative to the PTDF reference")
    fig.savefig(HERE/"price_attribution.png",dpi=180)
    plt.close(fig)
    print(f"Price validation: median beta1 {stats.beta1.median():.6f}, median RMSE {stats.rmse.median():.3f} EUR/MWh",flush=True)


if __name__ == "__main__":
    main()
