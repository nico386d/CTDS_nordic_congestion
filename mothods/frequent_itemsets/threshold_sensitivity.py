"""How many constraints bind at different shadow-price cutoffs.
Run from the project root: python mothods/frequent_itemsets/threshold_sensitivity.py"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mothods.common import DATA

CUTOFFS = [0., 1e-6, .01, .1, 1., 5., 10.]


def weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return values[order][np.searchsorted(cumulative, cumulative[-1] / 2)]


def sensitivity_table(jao, duration, cutoffs=CUTOFFS):
    """One row per cutoff. A physical element binds in an interval if |shadowPrice| > cutoff. Intervals with no binding element count as 0."""
    physical = jao.loc[jao.is_physical]
    rows = []
    for cutoff in cutoffs:
        binding = physical.loc[physical.shadowPrice.abs().gt(cutoff)]
        counts = binding.groupby("timestamp").element_id.nunique().reindex(duration.index, fill_value=0)
        rows.append({"absolute_shadow_threshold": cutoff, "elements": binding.element_id.nunique(),
                     "mean_binding_elements": np.average(counts, weights=duration),
                     "median_binding_elements_duration_weighted": float(weighted_median(counts.to_numpy(float), duration.to_numpy())),
                     "max_binding_elements": int(counts.max()), "zero_binding_intervals": int(counts.eq(0).sum())})
    return pd.DataFrame(rows)


def main():
    jao = pd.read_csv(DATA / "jao.csv", usecols=["timestamp", "shadowPrice", "element_id", "is_physical"], parse_dates=["timestamp"])
    duration = pd.read_csv(DATA / "intervals.csv", index_col="timestamp", parse_dates=["timestamp"]).duration_hours
    table = sensitivity_table(jao, duration)
    table.to_csv(HERE / "threshold_sensitivity.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
