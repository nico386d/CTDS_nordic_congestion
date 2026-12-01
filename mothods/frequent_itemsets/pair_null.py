"""Chance test for pairs of constraints that bind together (Bonferroni's principle): how many frequent pairs would
independent constraints give?

Each constraint's binding series is shifted in time by its own random offset inside every calendar month, and the pair
counts are made again. A shift keeps how often a constraint binds, how long its runs are and its seasonal level, but breaks
the alignment between constraints. A pair "beats the null" if its joint count is higher than in all shifted copies
(p <= 1/(reps+1)).
Run from the project root: python mothods/frequent_itemsets/pair_null.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mothods.common import load_binding
from mothods.frequent_itemsets.frequent_itemsets import MIN_SUPPORT, apriori
from mothods.frequent_itemsets.null_tests import empirical_p, grid_index, month_blocks, shift_within_month

REPS = 200
MIN_SHIFT_DAYS = 5
SEED = 42


def pair_null_table(matrix, duration, reps=REPS, min_support=MIN_SUPPORT, min_days=MIN_SHIFT_DAYS, seed=SEED):
    """One row per frequent pair: support, lift, mean support in the shifted copies and the empirical p-value."""
    counts, total, _ = apriori(matrix, duration, min_support, max_size=2)
    grid = grid_index(duration)
    X = matrix.to_numpy()[grid].astype(np.float32)
    n = len(grid)
    pairs = [key for key in counts if len(key) == 2]
    left, right = (np.array([key[i] for key in pairs], dtype=int) for i in (0, 1))
    real = (X.T @ X)[left, right]  # joint counts of every pair, in quarter-hours
    if n != total or not np.array_equal(real, [counts[key] for key in pairs]):
        raise ValueError("Pair counts differ from Apriori")
    blocks = month_blocks(matrix.index, grid)
    rng = np.random.default_rng(seed)
    exceed, null_sum = np.zeros(len(pairs), int), np.zeros(len(pairs))
    for _ in range(reps):
        shifted = shift_within_month(X, blocks, min_days, rng, per_column=True)
        null = (shifted.T @ shifted)[left, right]
        exceed += null >= real
        null_sum += null
    single = X.mean(axis=0).astype(float)
    names = list(matrix.columns)
    support = real/n
    table = pd.DataFrame({
        "constraint_a": [names[i] for i in left], "constraint_b": [names[i] for i in right],
        "cross_tso": [names[i].split("|", 1)[0] != names[j].split("|", 1)[0] for i, j in zip(left, right)],
        "support": support, "lift": support/(single[left]*single[right]),
        "null_mean_support": null_sum/reps/n, "p_empirical": empirical_p(exceed, reps), "beats_null": exceed == 0})
    return table.sort_values("lift", ascending=False, ignore_index=True)


def summary(table, reps=REPS):
    """For all pairs, pairs with lift >= 2 and lift >= 5: how many beat the null, and how many chance would let through."""
    rows = []
    for label, chosen in [("frequent pairs", table), ("lift >= 2", table[table.lift.ge(2)]), ("lift >= 5", table[table.lift.ge(5)])]:
        rows.append({"pairs": label, "count": len(chosen), "beat_null": int(chosen.beats_null.sum()),
                     "share_beat_null": chosen.beats_null.mean() if len(chosen) else np.nan,
                     "expected_by_chance": len(chosen)/(reps+1)})
    return pd.DataFrame(rows)


def main():
    matrix, duration = load_binding()
    table = pair_null_table(matrix, duration)
    result = summary(table)
    table.to_csv(HERE/"pair_null.csv", index=False)
    result.to_csv(HERE/"pair_null_summary.csv", index=False)
    print(result.to_string(index=False), flush=True)
    print(f"Pair null: {REPS} copies, shifts of at least {MIN_SHIFT_DAYS} days within each month, seed {SEED}", flush=True)


if __name__ == "__main__":
    main()
