"""Rules "constraint -> zone state": when a constraint binds, is a zone expensive (high) or cheap (low)?

A zone is high in an interval if its price minus the 12-zone average is in its own top 20% of time, and low if it is in its own
bottom 20%. A rule has one constraint on the left and one zone state on the right, so every (constraint, state) pair is counted
at once with a matrix product (Apriori would add nothing for pairs).
Bonferroni's principle: how many rules would chance alone pass? The zone-state series is shifted in time against the
constraints (a random circular offset of at least MIN_SHIFT_DAYS), the rules are mined again, and this is repeated N_SHIFTS
times. A rule beats the null if its lift is higher than in every shifted copy.
Direction check: while a constraint binds, its price effect on a zone is -(PTDF - mean PTDF over the zones) * shadow price.
It should be positive for a high rule and negative for a low rule.
Run from the project root: python mothods/frequent_itemsets/zone_state_rules.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from main import BINDING_THRESHOLD
from mothods.common import DATA, load_binding
from mothods.frequent_itemsets.null_tests import empirical_p, grid_index, shift_whole_period, time_weighted_quantile

STATE_QUANTILE = .2
MIN_SUPPORT_ANTECEDENT = .01  # the constraint binds at least 1% of the time ...
MIN_SUPPORT_RULE = .005       # ... and together with the zone state at least 0.5% of the time (about 84 hours)
MIN_CONFIDENCE = .5
MIN_LIFT = 2.
N_SHIFTS = 200
MIN_SHIFT_DAYS = 30
SENSITIVITY_DAYS = (7, 90)
N_SHUFFLES = 20
LARGE_EFFECT = 3.  # EUR/MWh
SEED = 42


def state_cutoffs(prices, duration, quantile=STATE_QUANTILE):
    """Each zone's price minus the 12-zone average, and its time-weighted low and high cutoffs (bottom and top quantile)."""
    relative = prices.sub(prices.mean(axis=1), axis=0)
    weights = duration.to_numpy(float)
    high = pd.Series({z: time_weighted_quantile(relative[z].to_numpy(), weights, 1-quantile) for z in relative})
    low = pd.Series({z: time_weighted_quantile(relative[z].to_numpy(), weights, quantile) for z in relative})
    return relative, low, high


def zone_states(prices, duration, quantile=STATE_QUANTILE):
    """True/False table with a '<zone>_high' and a '<zone>_low' column, one row per interval."""
    relative, low, high = state_cutoffs(prices, duration, quantile)
    return pd.concat([relative.ge(high, axis=1).add_suffix("_high"), relative.le(low, axis=1).add_suffix("_low")], axis=1)


def mine_rules(single, state, joint, min_antecedent=MIN_SUPPORT_ANTECEDENT, min_rule=MIN_SUPPORT_RULE,
               min_confidence=MIN_CONFIDENCE, min_lift=MIN_LIFT):
    """joint[c, s] is the support of "constraint c binds and zone state s".
    Returns the candidates, the kept rules, and the confidence and lift of every (c, s) pair."""
    with np.errstate(divide="ignore", invalid="ignore"):
        confidence = joint/single[:, None]
        lift = confidence/state[None, :]
    candidates = (single >= min_antecedent)[:, None] & (joint >= min_rule)
    return candidates, candidates & (confidence >= min_confidence) & (lift >= min_lift), confidence, lift


def joint_support(constraints, states):
    """Support of every (constraint, zone state) pair. The 0/1 products are exact in float32, and the division is done in
    float64, so equal counts always give equal supports and lifts."""
    return (constraints.T @ states).astype(np.float64)/len(constraints)


def shifted_null(constraints, states, rng, reps=N_SHIFTS, min_days=MIN_SHIFT_DAYS, **rule_arguments):
    """Mine the rules again after shifting the zone states in time. Returns the number of rules kept in each copy and the
    lift of every pair in every copy."""
    single, state = constraints.mean(0, dtype=np.float64), states.mean(0, dtype=np.float64)
    kept, lifts = [], []
    for _ in range(reps):
        joint = joint_support(constraints, shift_whole_period(states, min_days, rng))
        _, keep, _, lift = mine_rules(single, state, joint, **rule_arguments)
        kept.append(int(keep.sum()))
        lifts.append(lift)
    return np.array(kept), np.array(lifts)


def direction_effect(jao, duration, zones):
    """Mean price effect (EUR/MWh) of each element on each zone while it binds, weighted by interval duration."""
    binding = jao[jao.is_physical.astype(bool) & jao.shadowPrice.abs().gt(BINDING_THRESHOLD)]
    weight = binding.timestamp.map(duration).to_numpy(float)
    ptdf = binding[[f"ptdf_{z}" for z in zones]].to_numpy(float)
    effect = -(ptdf-ptdf.mean(axis=1, keepdims=True))*binding.shadowPrice.to_numpy(float)[:, None]
    total = pd.DataFrame(effect*weight[:, None], columns=list(zones)).groupby(binding.element_id.to_numpy()).sum()
    return total.div(pd.Series(weight).groupby(binding.element_id.to_numpy()).sum(), axis=0)


def effect_table(names, labels, prices, duration):
    """Price effect for every (constraint, zone state). It stays empty (NaN) if jao.csv is not on this machine."""
    effect = pd.DataFrame(np.nan, index=names, columns=labels)
    if (DATA/"jao.csv").exists():
        zones = list(prices.columns)
        columns = ["timestamp", "shadowPrice", "element_id", "is_physical"] + [f"ptdf_{zone}" for zone in zones]
        mean_effect = direction_effect(pd.read_csv(DATA/"jao.csv", usecols=columns, parse_dates=["timestamp"]), duration, zones)
        mean_effect = mean_effect.reindex(names)
        effect[[f"{zone}_high" for zone in zones]] = mean_effect.to_numpy()
        effect[[f"{zone}_low" for zone in zones]] = mean_effect.to_numpy()
    return effect


def main():
    matrix, duration = load_binding()
    prices = pd.read_csv(DATA/"prices.csv", index_col="timestamp", parse_dates=["timestamp"])
    if not matrix.index.equals(prices.index):
        raise ValueError("Binding matrix and prices must share one timeline")
    names = list(matrix.columns)
    states = zone_states(prices, duration)
    labels = list(states.columns)
    # work on a 15-minute grid, so that a plain average is time-weighted
    grid = grid_index(duration)
    n = len(grid)
    constraints = matrix.to_numpy()[grid].astype(np.float32)
    zone_flags = states.to_numpy()[grid].astype(np.float32)
    single, state = constraints.mean(0, dtype=np.float64), zone_flags.mean(0, dtype=np.float64)
    print(f"time steps {len(matrix):,}; grid rows (15 min) {n:,}; hours {n/4:,.0f}; constraints {len(names)}; "
          f"zone-state support {state.min():.4f} to {state.max():.4f}", flush=True)

    # the real rules
    joint = joint_support(constraints, zone_flags)
    candidates, keep, confidence, lift = mine_rules(single, state, joint)
    # the same rules in shifted copies, plus two checks of the test itself
    rng = np.random.default_rng(SEED)
    null_kept, null_lift = shifted_null(constraints, zone_flags, rng)
    shuffled = [int(mine_rules(single, state, joint_support(constraints, zone_flags[rng.permutation(n)]))[1].sum())
                for _ in range(N_SHUFFLES)]  # shuffling single rows should destroy every rule
    sensitivity = {d: shifted_null(constraints, zone_flags, np.random.default_rng(SEED+d), min_days=d)[0] for d in SENSITIVITY_DAYS}
    exceed = (null_lift >= lift[None]).sum(0)  # in how many copies the lift was at least as high
    beats = keep & (exceed == 0)
    null_mean, null_sd = null_lift.mean(0), null_lift.std(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (lift-null_mean)/null_sd

    effect = effect_table(names, labels, prices, duration)
    sign = np.array([1. if label.endswith("high") else -1. for label in labels])
    agree = (effect.to_numpy()*sign[None, :]) > 0

    ci, si = np.where(candidates)
    rules = pd.DataFrame({
        "constraint": [names[i] for i in ci], "tso": [names[i].split("|")[0] for i in ci], "state": [labels[j] for j in si],
        "support_constraint": single[ci], "support_rule": joint[ci, si], "confidence": confidence[ci, si], "lift": lift[ci, si],
        "null_mean_lift": null_mean[ci, si], "null_sd_lift": null_sd[ci, si], "z": z[ci, si],
        "p_empirical": empirical_p(exceed[ci, si], N_SHIFTS), "kept": keep[ci, si], "beats_null": beats[ci, si],
        "effect_eur_mwh": effect.to_numpy()[ci, si], "sign_agrees": agree[ci, si]})
    rules = rules.sort_values(["beats_null", "lift"], ascending=False, ignore_index=True)
    rules.to_csv(HERE/"zone_state_rules.csv", index=False)
    pd.DataFrame({"rules_kept": null_kept}).to_csv(HERE/"zone_state_null_counts.csv", index=False)

    used = rules[rules.beats_null]
    large = used[used.effect_eur_mwh.abs().ge(LARGE_EFFECT)]
    large[~large.sign_agrees].to_csv(HERE/"wrong_sign_large.csv", index=False)
    figures = {
        "candidates": int(candidates.sum()), "kept": int(keep.sum()), "beats_null": int(beats.sum()),
        "null_mean_kept": null_kept.mean(), "null_sd_kept": null_kept.std(), "null_max_kept": int(null_kept.max()),
        **{f"null_mean_kept_min_shift_{d}_days": kept.mean() for d, kept in sensitivity.items()},
        "row_shuffle_max_kept": max(shuffled), "expected_by_chance_at_p": candidates.sum()/(N_SHIFTS+1),
        "distinct_constraints_beating_null": used.constraint.nunique(), "states_beating_null": used.state.nunique(),
        "high_beating_null": int(used.state.str.endswith("high").sum()), "low_beating_null": int(used.state.str.endswith("low").sum()),
        "sign_agrees_kept": int(rules[rules.kept].sign_agrees.sum()), "sign_agrees_beating_null": int(used.sign_agrees.sum()),
        "beating_null_with_large_effect": len(large), "sign_agrees_with_large_effect": int(large.sign_agrees.sum())}
    pd.Series(figures, name="value").rename_axis("figure").to_csv(HERE/"zone_state_summary.csv")
    for key, value in figures.items():
        print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}", flush=True)


if __name__ == "__main__":
    main()
