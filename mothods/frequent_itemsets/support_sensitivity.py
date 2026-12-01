"""How the results change with the minimum support: frequent sets, pairs and constraint -> zone-state rules at four cutoffs.

For a cutoff s, sets and pairs need support >= s. A rule needs support >= s together with the zone state and support >= 2s for the
constraint alone (the same 1:2 ratio as in the main run, 0.005 and 0.01). The shifted copies from zone_state_rules.py are made once
and mined at every cutoff.
Run from the project root: python mothods/frequent_itemsets/support_sensitivity.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mothods.common import DATA, load_binding
from mothods.frequent_itemsets.frequent_itemsets import MAX_SIZE, apriori
from mothods.frequent_itemsets.null_tests import grid_index, shift_whole_period
from mothods.frequent_itemsets.zone_state_rules import (MIN_SHIFT_DAYS, N_SHIFTS, SEED, joint_support, mine_rules, zone_states)

CUTOFFS = [.002, .005, .01, .02]


def sensitivity_table(matrix, duration, prices, cutoffs=CUTOFFS, reps=N_SHIFTS, min_days=MIN_SHIFT_DAYS, seed=SEED):
    """One row per minimum support."""
    grid = grid_index(duration)
    constraints = matrix.to_numpy()[grid].astype(np.float32)
    flags = zone_states(prices, duration).to_numpy()[grid].astype(np.float32)
    single, state = constraints.mean(0, dtype=np.float64), flags.mean(0, dtype=np.float64)
    joint = joint_support(constraints, flags)
    real = {s: mine_rules(single, state, joint, min_antecedent=2*s, min_rule=s) for s in cutoffs}
    lift = real[cutoffs[0]][3]
    rng = np.random.default_rng(seed)
    exceed = np.zeros(lift.shape, int)
    kept = {s: [] for s in cutoffs}
    for _ in range(reps):
        null_joint = joint_support(constraints, shift_whole_period(flags, min_days, rng))
        for s in cutoffs:
            _, keep, _, null_lift = mine_rules(single, state, null_joint, min_antecedent=2*s, min_rule=s)
            kept[s].append(int(keep.sum()))
        exceed += null_lift >= lift
    rows = []
    for s in cutoffs:
        counts, total, _ = apriori(matrix, duration, s, MAX_SIZE)
        singles = {key[0]: value/total for key, value in counts.items() if len(key) == 1}
        pair_lifts = [value/total/(singles[key[0]]*singles[key[1]]) for key, value in counts.items() if len(key) == 2]
        candidates, keep, _, _ = real[s]
        rows.append({"min_support": s, "rule_antecedent_support": 2*s, "frequent_sets": len(counts),
                     "sets_of_two_or_more": sum(len(key) > 1 for key in counts), "pairs": len(pair_lifts),
                     "pairs_lift_at_least_2": int(np.sum(np.array(pair_lifts) >= 2)), "rule_candidates": int(candidates.sum()),
                     "rules_kept": int(keep.sum()), "rules_beating_null": int((keep & (exceed == 0)).sum()),
                     "null_mean_kept": np.mean(kept[s]), "null_max_kept": int(np.max(kept[s]))})
    return pd.DataFrame(rows)


def main():
    matrix, duration = load_binding()
    prices = pd.read_csv(DATA/"prices.csv", index_col="timestamp", parse_dates=["timestamp"])
    table = sensitivity_table(matrix, duration, prices)
    table.to_csv(HERE/"support_sensitivity.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
