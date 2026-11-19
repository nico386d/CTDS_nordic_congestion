"""Reproduce the report's Community 2 and 4 findings from phase1-rerun inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GROUPS = (2, 4)
SNITT = "SVK|Svk_Snitt_2(SE2>SE3)"
PERIODS = {
    "winter_2024_25": ("2024-12-01", "2025-03-01"),
    "autumn_2025": ("2025-09-01", "2025-11-01"),
    "winter_2025_26": ("2025-12-01", "2026-03-01"),
}


def read_times(path, **kwargs):
    return pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"], **kwargs)


def window(index, start, end):
    return (index >= start) & (index < end)


def load_inputs(data):
    # Pin inputs because community numbers refer to this particular partition.
    manifest = json.loads((HERE / "inputs/provenance.json").read_text())
    paths = {name: data / name for name in manifest["processed_sha256"]}
    paths.update({name: HERE / name for name in manifest["supporting_sha256"]})
    expected = manifest["processed_sha256"] | manifest["supporting_sha256"]
    for name, path in paths.items():
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected[name]:
            raise ValueError(f"{path}: expected the saved phase1-rerun input. See README.md.")
    nodes_path = HERE.parent / "graph_clustering/nodes.csv"
    # Git may check text files out with CRLF on Windows.
    actual = hashlib.sha256(nodes_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if actual != manifest["nodes_sha256_lf"]:
        raise ValueError("Louvain assignments changed; review the selected communities before rerunning.")
    nodes = pd.read_csv(nodes_path)
    members = nodes[nodes.community.isin(GROUPS)].copy()
    labels = pd.read_csv(HERE / "inputs/member_names.csv")
    pd.testing.assert_frame_equal(
        members.set_index("element_id")[["community"]].sort_index(),
        labels.set_index("element_id")[["community"]].sort_index())
    members = members.merge(labels, on=["element_id", "community"], validate="one_to_one")
    duration = read_times(data / "intervals.csv").duration_hours
    binding = read_times(data / "binding_matrix.csv")
    prices = read_times(data / "prices.csv", usecols=["timestamp", "SE2", "SE3"])
    assert duration.index.is_unique and duration.index.is_monotonic_increasing
    assert duration.isin([1., .25]).all() and duration.resample("h").sum().eq(1).all()
    assert binding.index.equals(duration.index) and prices.index.equals(duration.index)
    assert binding.dtypes.eq(bool).all() and np.isfinite(prices).all().all()
    jao = pd.read_csv(data / "jao.csv", parse_dates=["timestamp"], usecols=[
        "timestamp", "element_id", "is_physical", "shadowPrice", "ptdf_SE2", "ptdf_SE3"])
    assert jao.timestamp.isin(duration.index).all()
    assert np.isfinite(jao[["shadowPrice", "ptdf_SE2", "ptdf_SE3"]]).all().all()
    return manifest, members, duration, binding, prices, jao


def analyze(data, out):
    manifest, members, duration, binding, prices, jao = load_inputs(data)
    names = members.element_id.tolist()
    # A member binds if any of its physical constraint rows passes the cutoff.
    active = jao[jao.is_physical & jao.shadowPrice.abs().gt(1e-6)]
    rebuilt = pd.crosstab(active.timestamp, active.element_id).gt(0)
    rebuilt = rebuilt.reindex(index=duration.index, columns=names, fill_value=False)
    pd.testing.assert_frame_equal(rebuilt, binding[names], check_names=False)

    # Sum EVERY row, including small/negative prices and other auction rule types.
    # Subtracting zone terms cancels the common reference price.
    jao["contribution"] = -jao.shadowPrice * (jao.ptdf_SE3 - jao.ptdf_SE2)
    total = jao.groupby("timestamp").contribution.sum().reindex(duration.index, fill_value=0)
    observed = prices.SE3 - prices.SE2
    error = observed - total
    assert error.abs().max() < .01, "SE3-SE2 reconstruction no longer matches to 0.01 EUR/MWh"
    selected = jao[jao.element_id.isin(names)]
    terms = selected.groupby(["timestamp", "element_id"]).contribution.sum().unstack(fill_value=0)
    terms = terms.reindex(index=duration.index, columns=names, fill_value=0)
    native = pd.DataFrame(index=duration.index)
    for group in GROUPS:
        ids = members.loc[members.community.eq(group), "element_id"]
        native[f"community_{group}_activity"] = binding[ids].mean(axis=1)
        native[f"community_{group}_contribution"] = terms[ids].sum(axis=1)
    native["other_rules_contribution"] = total - native.community_2_contribution - native.community_4_contribution
    native["observed_se3_minus_se2"] = observed
    hourly = native.mul(duration, axis=0).resample("h").sum()
    # Each observed hour has complete 1-hour coverage, checked above.
    monthly = hourly.loc["2024-11-01":].resample("MS").mean()
    hourly.to_csv(out / "hourly.csv", lineterminator="\n")
    monthly.to_csv(out / "monthly.csv", lineterminator="\n")
    members.to_csv(out / "members.csv", index=False, lineterminator="\n")

    period_rows, member_rows = [], []
    for period, (start, end) in PERIODS.items():
        mask = window(duration.index, start, end)
        weights = duration[mask]
        expected_hours = (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 3600
        assert weights.sum() == expected_hours
        for group in GROUPS:
            ids = members.loc[members.community.eq(group), "element_id"]
            activity = np.average(native.loc[mask, f"community_{group}_activity"], weights=weights)
            period_rows.append(dict(
                period=period, start_utc=start, end_exclusive_utc=end,
                observed_hours=weights.sum(), group=group, members=len(ids),
                activity_fraction=activity, equivalent_active_members=activity * len(ids),
                mean_contribution_eur_mwh=np.average(native.loc[mask, f"community_{group}_contribution"], weights=weights),
                observed_se3_minus_se2_eur_mwh=np.average(observed[mask], weights=weights)))
            for name in ids:
                member_rows.append(dict(period=period, group=group, element_id=name,
                    recorded_binding_share=np.average(binding.loc[mask, name], weights=weights),
                    mean_contribution_eur_mwh=np.average(terms.loc[mask, name], weights=weights)))
    periods = pd.DataFrame(period_rows)
    periods.to_csv(out / "periods.csv", index=False, lineterminator="\n")
    pd.DataFrame(member_rows).to_csv(out / "period_members.csv", index=False, lineterminator="\n")

    # The processed JAO file omits zeros/unknowns. Check Snitt 2 against the
    # separate all-row extract, which preserves those observations.
    source = read_times(HERE / "inputs/snitt2_winter_source.csv.gz")
    assert source.index.is_unique
    environment = read_times(data / "environment.csv")
    checks = []
    for period in ("winter_2024_25", "winter_2025_26"):
        start, end = PERIODS[period]
        weights = duration[window(duration.index, start, end)]
        raw = source.loc[window(source.index, start, end)]
        assert raw.index.equals(weights.index) and raw.shadowPrice.notna().all()
        active = raw.shadowPrice.abs().gt(1e-6)
        np.testing.assert_array_equal(active, binding.loc[weights.index, SNITT])
        env = environment.loc[window(environment.index, start, end),
                              ["wind_SE1", "wind_SE2", "load_SE1", "load_SE2"]]
        assert env.index.equals(hourly.loc[window(hourly.index, start, end)].index)
        assert np.isfinite(env).all().all()
        checks.append(dict(period=period, observed_hours=weights.sum(),
            source_rows=len(raw), numeric_shadow_price_hours=weights.sum(),
            snitt2_binding_share=np.average(active, weights=weights),
            source_matches_binding_matrix=True,
            north_wind_gw=env[["wind_SE1", "wind_SE2"]].sum(axis=1).mean() / 1000,
            north_load_gw=env[["load_SE1", "load_SE2"]].sum(axis=1).mean() / 1000))
    pd.DataFrame(checks).to_csv(out / "winter_checks.csv", index=False, lineterminator="\n")
    audit = dict(source_commit=manifest["source_commit"], inputs_match=True,
                 native_intervals=len(duration), observed_hours=float(duration.sum()),
                 selected_binding_matrix_matches=True,
                 native_se3_minus_se2_max_error_eur_mwh=float(error.abs().max()))
    (out / "validation.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    make_figure(monthly, out)
    print(periods[["period", "group", "mean_contribution_eur_mwh", "observed_se3_minus_se2_eur_mwh"]].round(2).to_string(index=False))
    print(f"Saved report tables and figure to {out}")


def make_figure(monthly, out):
    blue, orange, grey, ink = "#2474A6", "#C76C32", "#D8DFE5", "#193043"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                        "axes.spines.top": False, "axes.spines.right": False,
                        "svg.fonttype": "none", "svg.hashsalt": "community-prices", "text.color": ink})
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.subplots_adjust(left=.09, right=.98, top=.84, bottom=.19, hspace=.38)
    fig.suptitle("Different communities mattered for the Swedish price gap at different times",
                 fontsize=16, weight="bold", y=.98)
    fig.text(.09, .92, "Community 4: contains Snitt 2 (10 limits)", color=blue)
    fig.text(.53, .92, "Community 2: contains CL7, CL1, CL3 (12 limits)", color=orange)
    x = np.arange(len(monthly))
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E8EDF1")
        for start, end in PERIODS.values():
            positions = np.flatnonzero(window(monthly.index, start, end))
            ax.axvspan(positions[0] - .45, positions[-1] + .45, color="#F1F4F6", zorder=0)
    for group, color in [(4, blue), (2, orange)]:
        axes[0].plot(x, monthly[f"community_{group}_activity"], color=color, marker="o", markersize=4)
    axes[0].set_title("A  How many members were recorded as binding?", loc="left", fontsize=12)
    axes[0].set_ylabel("Average share of members")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylim(bottom=0)
    positive, negative = np.zeros(len(x)), np.zeros(len(x))
    for column, color in [("community_4_contribution", blue), ("community_2_contribution", orange),
                          ("other_rules_contribution", grey)]:
        values = monthly[column].to_numpy()
        axes[1].bar(x, values, bottom=np.where(values >= 0, positive, negative), color=color, width=.7)
        positive += np.maximum(values, 0)
        negative += np.minimum(values, 0)
    axes[1].plot(x, monthly.observed_se3_minus_se2, color=ink, marker="o", markersize=3,
                 linewidth=1, label="Observed SE3 minus SE2 price")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].set_title("B  What did these members contribute to the price difference?", loc="left", fontsize=12)
    axes[1].set_ylabel("Monthly average (EUR/MWh)")
    axes[1].set_xticks(x, [d.strftime("%b\n%Y") if d.month == 1 or i == 0 else d.strftime("%b")
                          for i, d in enumerate(monthly.index)], fontsize=9)
    axes[1].set_xlim(-.6, len(x) - .4)
    fig.text(.09, .10, "Shaded periods: Dec 2024–Feb 2025; Sep–Oct 2025; Dec 2025–Feb 2026. Grey bars: all other rules.", fontsize=9)
    fig.text(.09, .066, "Activity averages members and time; it does not mean every member binds together. All hours enter the price averages.", fontsize=9)
    fig.text(.09, .032, "Source: phase1-rerun 244fa4d. UTC, duration-weighted. Partial October 2024 omitted. Descriptive results, not causal estimates.", fontsize=9)
    for extension in ("png", "svg"):
        fig.savefig(out / f"community_activity_and_prices.{extension}", dpi=180, facecolor="white",
                    metadata={"Date": None} if extension == "svg" else None)
    plt.close(fig)
    svg = out / "community_activity_and_prices.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
                   encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    analyze(args.data_dir, args.output_dir)
