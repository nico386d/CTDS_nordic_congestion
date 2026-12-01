"""How often does a frequent constraint bind with no other physical constraint binding at the same time?
Every interval is weighted by its duration in hours, like in the rest of the project.
Run from the project root: python mothods/frequent_itemsets/alone_share.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mothods.common import load_binding
from mothods.frequent_itemsets.frequent_itemsets import MIN_SUPPORT, apriori
from mothods.frequent_itemsets.threshold_sensitivity import weighted_median


def alone_table(matrix, duration, columns):
    """One row per column: hours it binds, hours it binds alone, and how many other constraints bind with it."""
    bound = matrix.to_numpy(dtype=bool)
    weights = duration.to_numpy(float)
    total = bound.sum(axis=1)  # constraints binding in each interval
    rows = []
    for name in columns:
        binding = bound[:, matrix.columns.get_loc(name)]
        others = (total-1)[binding].astype(float)
        hours = weights[binding]
        alone = hours[others == 0].sum()
        rows.append({"element_id": name, "tso": name.split("|", 1)[0], "binding_hours": hours.sum(),
                     "support": hours.sum()/weights.sum(), "alone_hours": alone, "alone_share": alone/hours.sum(),
                     "mean_other_binding": np.average(others, weights=hours),
                     "median_other_binding": float(weighted_median(others, hours))})
    return pd.DataFrame(rows)


def main():
    matrix, duration = load_binding()
    counts, _, _ = apriori(matrix, duration, MIN_SUPPORT, max_size=1)  # size 1 only: the frequent constraints
    table = alone_table(matrix, duration, [matrix.columns[key[0]] for key in counts])
    table.sort_values("support", ascending=False).to_csv(HERE/"alone_share.csv", index=False)
    print(f"{len(table)} frequent constraints; median alone-share {table.alone_share.median():.2f}, "
          f"{int(table.alone_share.lt(.1).sum())} bind alone less than 10% of their time, "
          f"{int(table.alone_share.ge(.5).sum())} at least half", flush=True)


if __name__ == "__main__":
    main()
