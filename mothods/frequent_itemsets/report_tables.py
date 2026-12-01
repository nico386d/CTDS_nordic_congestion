"""Builds the tables and numbers in report section 4 and appendix C from the CSV files the other scripts in this folder
write, so that every figure in the report can be traced to code. Nothing is mined or tested again here. The script only
reads, counts, filters and formats; the one exception is the zone cutoffs of table 6, which use the same function and
quantile as zone_state_rules.py.

Run from the project root, after frequent_itemsets.py, pair_null.py, zone_state_rules.py, alone_share.py and
support_sensitivity.py: python mothods/frequent_itemsets/report_tables.py
Writes to mothods/frequent_itemsets/report_tables/:
  report_numbers.csv   each number used in the text, where it is used and which file it comes from
  table1_alone_pairs.csv, table3_sizes.csv, table6_zones.csv, table7_rules.csv, table8_pairs.csv
Tables 2, 4 and 5 are taken straight from zone_state_summary.csv, support_sensitivity.csv and pair_null_summary.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mothods.common import DATA, load_binding
from mothods.frequent_itemsets.null_tests import time_weighted_quantile
from mothods.frequent_itemsets.zone_state_rules import STATE_QUANTILE, MIN_SUPPORT_ANTECEDENT

OUT = HERE/"report_tables"


def short_name(element_id):
    """Short name for the tables: 'STATNETT|S 420 A + S 420 B' becomes 'Statnett S 420 A (+1 more)'.
    For names with 'Terminal:' only the part after it is used, and repeated spaces are removed."""
    tso, _, rest = element_id.partition("|")
    parts = [p.strip() for p in rest.split(" + ")]
    first = parts[0].split("Terminal:")[-1]
    first = " ".join(first.split())
    if first.startswith("Svk_"):
        first = first[4:]
    label = first + (f" (+{len(parts)-1} more)" if len(parts) > 1 else "")
    return f"{'SVK' if tso == 'SVK' else tso.title()} {label}"


def zone_cutoffs():
    _, duration = load_binding()
    prices = pd.read_csv(DATA/"prices.csv", index_col="timestamp", parse_dates=["timestamp"])
    relative = prices.sub(prices.mean(axis=1), axis=0)
    weights = duration.to_numpy(float)
    return duration, pd.DataFrame({
        "low_if_at_most": {z: time_weighted_quantile(relative[z].to_numpy(), weights, STATE_QUANTILE) for z in relative},
        "high_if_at_least": {z: time_weighted_quantile(relative[z].to_numpy(), weights, 1-STATE_QUANTILE) for z in relative}})


def main():
    OUT.mkdir(exist_ok=True)
    itemsets, pairs = pd.read_csv(HERE/"itemsets.csv"), pd.read_csv(HERE/"pair_null.csv")
    alone, counts = pd.read_csv(HERE/"alone_share.csv"), pd.read_csv(HERE/"apriori_counts.csv")
    rules = pd.read_csv(HERE/"zone_state_rules.csv")
    zsum = pd.read_csv(HERE/"zone_state_summary.csv").set_index("figure").value
    psum = pd.read_csv(HERE/"pair_null_summary.csv").set_index("pairs")
    nulls = pd.read_csv(HERE/"zone_state_null_counts.csv").rules_kept
    duration, cutoffs = zone_cutoffs()
    numbers = []
    add = lambda key, value, where, source: numbers.append({"number": key, "value": value, "used_in": where, "source": source})

    # data and settings
    hours = float(duration.sum())
    add("market intervals", len(duration), "Sec. 2/3, C.1", "data/processed/intervals.csv")
    add("observed hours", hours, "C.1", "data/processed/intervals.csv (sum of duration_hours)")
    add("quarter-hour baskets", hours*4, "C.1", "observed hours x 4")
    add("constraints (items)", int(counts.candidates_counted[counts['size'] == 1].iloc[0]), "Sec. 4, C.1", "apriori_counts.csv")
    add("zone states", 2*len(cutoffs), "Sec. 4, C.1", "2 x number of zones in prices.csv")
    add("minimum support in hours", 0.005*hours, "C.1", "0.005 x observed hours")
    # Table 3
    sizes = itemsets.groupby("size").agg(frequent=("itemset_id", "count"), cross_tso=("cross_tso", "sum"))
    t3 = counts.set_index("size").join(sizes).drop(columns="frequent_sets").reset_index()
    t3.to_csv(OUT/"table3_sizes.csv", index=False)
    # Table 1
    commonest = alone.sort_values("support", ascending=False).iloc[0].element_id
    pair_sets = itemsets[itemsets["size"] == 2]
    with_commonest = pair_sets[pair_sets["items"].str.contains(commonest, regex=False)]
    t1 = pd.DataFrame([
        {"row": "max share of own binding time with no other constraint (107 frequent)", "value": alone.alone_share.max()},
        {"row": "commonest constraint", "value": short_name(commonest)},
        {"row": "its binding share of time", "value": alone.support.max()},
        {"row": "its frequent pairs", "value": len(with_commonest)},
        {"row": "median lift of its pairs", "value": with_commonest.joint_lift.median()},
        {"row": "pairs with lift >= 2 beating all copies", "value": int(psum.loc["lift >= 2", "beat_null"])},
        {"row": "pairs with lift >= 2", "value": int(psum.loc["lift >= 2", "count"])},
        {"row": "chance bound (pairs / 201)", "value": psum.loc["lift >= 2", "expected_by_chance"]}])
    t1.to_csv(OUT/"table1_alone_pairs.csv", index=False)
    for _, row in t1.iterrows():
        add(row["row"], row["value"], "Table 1 / Sec. 4.1.1", "alone_share.csv, itemsets.csv, pair_null_summary.csv")
    for key in ["candidates", "kept", "beats_null", "null_mean_kept", "null_sd_kept", "null_max_kept", "expected_by_chance_at_p",
                "distinct_constraints_beating_null", "sign_agrees_beating_null", "beating_null_with_large_effect",
                "sign_agrees_with_large_effect", "null_mean_kept_min_shift_7_days", "null_mean_kept_min_shift_90_days"]:
        add(key, zsum[key], "Table 2, 5, 7, Sec. 4.1.2", "zone_state_summary.csv")
    add("null copies, fewest rules kept", int(nulls.min()), "Table 5", "zone_state_null_counts.csv")
    for label in psum.index:
        add(f"{label}: beat copies / chance bound", f"{int(psum.loc[label, 'beat_null'])} of {int(psum.loc[label, 'count'])} / "
            f"{psum.loc[label, 'expected_by_chance']:.2f}", "Table 5", "pair_null_summary.csv")
    add("constraints with support >= 1%", int((alone.support >= MIN_SUPPORT_ANTECEDENT).sum()), "C.1", "alone_share.csv")
    add("constraints in the 1,080 candidates", rules.constraint.nunique(), "C.1", "zone_state_rules.csv")
    # Table 6
    used = rules[rules.beats_null].copy()
    used["zone"] = used.state.str.split("_").str[0]
    used["level"] = used.state.str.split("_").str[1]
    t6 = cutoffs.join(used.groupby("zone").agg(
        used_high=("level", lambda s: int((s == "high").sum())), used_low=("level", lambda s: int((s == "low").sum())),
        direction_ok=("sign_agrees", "sum"), used=("level", "count"))).reset_index(names="zone")
    t6.loc[len(t6)] = ["All", np.nan, np.nan, t6.used_high.sum(), t6.used_low.sum(), t6.direction_ok.sum(), t6.used.sum()]
    t6.round(1).to_csv(OUT/"table6_zones.csv", index=False)
    # Table 7
    def zone_list(group, level):
        part = group[group.level == level].sort_values("lift", ascending=False)
        return ", ".join(f"{r.zone} {r.lift:.1f}{'' if r.sign_agrees else '*'}" for r in part.itertuples()) or "-"
    t7 = pd.DataFrame([{"constraint": short_name(name), "support_pct": round(100*g.support_constraint.iloc[0], 1),
                        "high": zone_list(g, "high"), "low": zone_list(g, "low"), "wrong_sign_rules": int((~g.sign_agrees).sum())}
                       for name, g in used.groupby("constraint")]).sort_values("support_pct", ascending=False)
    t7.to_csv(OUT/"table7_rules.csv", index=False)
    add("rules marked * (price effect has the opposite sign)", int((~used.sign_agrees).sum()), "Table 7 caption", "zone_state_rules.csv")
    line = rules[rules.constraint.str.contains("Line 175") & rules.state.eq("SE3_high")].iloc[0]
    for key, value in [("support_pct", 100*line.support_rule), ("confidence", line.confidence), ("lift", line.lift),
                       ("effect_eur_mwh", line.effect_eur_mwh)]:
        add(f"SVK Line 175 -> SE3 high, {key}", value, "Sec. 4.1.2", "zone_state_rules.csv")
    # Table 8
    both = pairs[pairs.beats_null & (pairs.lift >= 2)].sort_values("lift", ascending=False)
    t8 = pd.DataFrame({"pair": both.constraint_a.map(short_name)+" + "+both.constraint_b.map(short_name),
                       "support_pct": (100*both.support).round(2), "lift": both.lift.round(1),
                       "chance_pct": (100*both.null_mean_support).round(2)})
    t8.to_csv(OUT/"table8_pairs.csv", index=False)
    pd.DataFrame(numbers).to_csv(OUT/"report_numbers.csv", index=False)
    print(f"wrote {len(numbers)} numbers and 5 tables to {OUT}")


if __name__ == "__main__":
    main()
