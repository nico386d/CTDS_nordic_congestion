"""Q1 for the report: which constraints bind together, and do they link to zones being high or low priced?

WHAT IT DOES (the six steps are numbered in the code)
    1. Load the binding matrix (constraint baskets), the prices (zone states) and the length of each time step.
    2. A-Priori on the constraint baskets: which constraints bind together (week 5). Checked against brute force.
    3. Rules "constraint -> zone state" with support, confidence and lift. A rule is kept if it passes all thresholds.
    4. Time-shifted null: shift the zone-state series against the constraint series, re-mine, repeat 200 times.
    5. Direction check: does the sign of the PTDF price effect agree with "high" / "low"? (needs data/processed/jao.csv)
    6. Save the tables to scratch/results/ and print every number the report text uses.

HOW TO RUN (repo root, project virtual environment):
        python scratch/q1_frequent_itemsets.py
    It reads data/processed/*.csv and uses the A-Priori in mothods/frequent_itemsets/frequent_itemsets.py.
    It writes ONLY to scratch/results/. The figure script (scratch/make_fig_rules.py) reads those tables.

TIME, NOT ROWS: the data are hourly until 30 Sep 2025 and 15-minute after. Every table below is expanded to a
    15-minute grid (an hourly row becomes 4 identical rows), so a plain average over the grid IS the time-weighted
    support, and a shift by k grid rows is an exact shift in time.
"""
from pathlib import Path
import sys, math, itertools
import numpy as np, pandas as pd

# ------------------------------------------------------------------ SETTINGS
MIN_SUPPORT_SET = 0.005       # A-Priori: a set is frequent if it binds together in >= 0.5% of time (about 84 hours)
MAX_SIZE = 5                  # largest set A-Priori looks for
MIN_SUPPORT_ANTECEDENT = 0.01 # rule c -> s needs the constraint c to bind in >= 1% of time ...
MIN_SUPPORT_RULE = 0.005      # ... and c and s together in >= 0.5% of time (about 84 hours)
MIN_CONFIDENCE = 0.5
MIN_LIFT = 2.0
STATE_QUANTILE = 0.20         # zone high = own top 20% of time, low = own bottom 20% (same as report section 2.2)
N_SHIFTS = 200                # shifted copies for the null
MIN_SHIFT_DAYS = 30           # a shift is at least this many days, so the alignment is really broken
SEED = 42
# ------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RES = Path(__file__).resolve().parent / "results"
RES.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
from mothods.frequent_itemsets.frequent_itemsets import apriori      # the project's A-Priori (week 5)

# 1. LOAD ---------------------------------------------------------------------------------------------------
M = pd.read_csv(ROOT / "data/processed/binding_matrix.csv", index_col="timestamp", parse_dates=["timestamp"])
iv = pd.read_csv(ROOT / "data/processed/intervals.csv", index_col="timestamp", parse_dates=["timestamp"])
P = pd.read_csv(ROOT / "data/processed/prices.csv", index_col="timestamp", parse_dates=["timestamp"])
assert M.index.equals(P.index) and M.index.equals(iv.index)
w = iv.duration_hours.to_numpy(float)
units = np.rint(w * 4).astype(int)                      # 4 grid rows for an hourly step, 1 for a quarter-hour step
assert set(units) <= {1, 4}
grid = np.repeat(np.arange(len(M)), units)              # grid row -> time step
N = len(grid)
names = list(M.columns)
tso = lambda i: names[i].split("|")[0]
print(f"time steps {len(M):,}; grid rows (15 min) {N:,}; hours {N/4:,.0f}; constraints {len(names)}")

# zone states: R = zone price minus the 12-zone average; high / low = own top / bottom 20% of TIME
R = P.sub(P.mean(axis=1), axis=0)
def wquantile(x, weights, q):
    o = np.argsort(x); return x[o][np.searchsorted(np.cumsum(weights[o]) / weights.sum(), q)]
hi = pd.Series({z: wquantile(R[z].to_numpy(), w, 1 - STATE_QUANTILE) for z in R})
lo = pd.Series({z: wquantile(R[z].to_numpy(), w, STATE_QUANTILE) for z in R})
S = pd.concat([R.ge(hi, axis=1).add_suffix("_high"), R.le(lo, axis=1).add_suffix("_low")], axis=1)
states = list(S.columns)
Mq = M.to_numpy()[grid].astype(np.float32)             # (N, constraints)  0/1
Sq = S.to_numpy()[grid].astype(np.float32)             # (N, 24)           0/1
sc, ss = Mq.mean(0), Sq.mean(0)                        # time-weighted support of every constraint / zone state
print(f"zone-state support: min {ss.min():.4f}, max {ss.max():.4f}  (20% by construction)")

# 2. A-PRIORI: WHICH CONSTRAINTS BIND TOGETHER ---------------------------------------------------------------
counts, total, audit = apriori(M, iv.duration_hours, MIN_SUPPORT_SET, MAX_SIZE)   # counts: {tuple of column ids: grid rows}
assert total == N
audit["cross_tso"] = [sum(len({tso(i) for i in k}) > 1 for k in counts if len(k) == s) for s in audit["size"]]
audit.to_csv(RES / "q1_apriori_counts.csv", index=False)
print("\nA-Priori (support >= %.3f, %d grid rows = %.0f hours):" % (MIN_SUPPORT_SET, math.ceil(MIN_SUPPORT_SET * total), MIN_SUPPORT_SET * total / 4))
print(audit.to_string(index=False))
print(f"  frequent sets in total: {len(counts):,}; sets of size >= 2: {sum(len(k) > 1 for k in counts):,}")

# check against brute force: all pair counts from one matrix product
C = Mq.T @ Mq
minimum = math.ceil(MIN_SUPPORT_SET * total)
brute = {(i, j): int(C[i, j]) for i in range(len(names)) for j in range(i + 1, len(names)) if C[i, j] >= minimum}
mine_pairs = {k: v for k, v in counts.items() if len(k) == 2}
print(f"  brute-force check of all pairs: {'identical' if brute == mine_pairs else 'DIFFERENT'} ({len(brute)} frequent pairs)")
assert brute == mine_pairs

pair = pd.DataFrame([(names[a], names[b], tso(a) != tso(b), v / total, (v / total) / (sc[a] * sc[b])) for (a, b), v in mine_pairs.items()],
                    columns=["constraint_a", "constraint_b", "cross_tso", "support", "lift"])
pair.sort_values("lift", ascending=False).to_csv(RES / "q1_pairs.csv", index=False)
print(f"  frequent pairs with lift >= 2: {(pair.lift >= 2).sum()}, >= 5: {(pair.lift >= 5).sum()}; share cross-TSO {pair.cross_tso.mean():.0%}")
print(f"  most frequent constraint: {names[int(np.argmax(sc))]} binds {sc.max():.1%} of time; pairs of it have lift about 1:")
big = int(np.argmax(sc)); pb = pair[(pair.constraint_a == names[big]) | (pair.constraint_b == names[big])]
print(f"    its {len(pb)} frequent pairs: median lift {pb.lift.median():.2f}, max {pb.lift.max():.2f}")
print("  strongest pairs among those with support >= 1%:")
print(pair[pair.support >= 0.01].sort_values("lift", ascending=False).head(8).to_string(index=False))

# 3. RULES  constraint -> zone state ------------------------------------------------------------------------
def mine(J):
    """J[c, s] = support of 'c binds and zone state s' (share of time). Returns candidate mask, kept mask, lift."""
    with np.errstate(divide="ignore", invalid="ignore"):
        conf = J / sc[:, None]
        lift = conf / ss[None, :]
    cand = (sc >= MIN_SUPPORT_ANTECEDENT)[:, None] & (J >= MIN_SUPPORT_RULE)
    return cand, cand & (conf >= MIN_CONFIDENCE) & (lift >= MIN_LIFT), conf, lift
J0 = Mq.T @ Sq / N
cand, keep, conf0, lift0 = mine(J0)
print(f"\nRULES constraint -> zone state: candidates {cand.sum():,} of {len(names) * len(states):,} pairs; kept {keep.sum()}")
print(f"  lift = confidence / 0.20, so lift >= 2 is implied by confidence >= 0.5 (lift >= 2.5): "
      f"{'yes' if (lift0[keep] >= 2.5 - 1e-6).all() else 'NO'}")

# 4. TIME-SHIFTED NULL --------------------------------------------------------------------------------------
def shifted_null(min_days, n_shifts, rng):
    kept_counts, lifts, offsets = [], [], []
    for _ in range(n_shifts):
        k = int(rng.integers(min_days * 96, N - min_days * 96 + 1))        # 96 grid rows per day
        Jk = Mq.T @ np.roll(Sq, k, axis=0) / N                              # zone states shifted by k rows in time
        _, keep_k, _, lift_k = mine(Jk)
        kept_counts.append(int(keep_k.sum())); lifts.append(lift_k.astype(np.float32)); offsets.append(k / 96)
    return np.array(kept_counts), np.array(lifts), np.array(offsets)
rng = np.random.default_rng(SEED)
null_kept, null_lift, offsets = shifted_null(MIN_SHIFT_DAYS, N_SHIFTS, rng)
pd.DataFrame({"shift_days": offsets, "rules_kept": null_kept}).to_csv(RES / "q1_null_counts.csv", index=False)
print(f"\nNULL ({N_SHIFTS} shifts of at least {MIN_SHIFT_DAYS} days): rules kept mean {null_kept.mean():.1f}, sd {null_kept.std():.1f}, "
      f"max {null_kept.max()}, observed {keep.sum()}")
print(f"  share of the {keep.sum()} kept rules expected by chance: {null_kept.mean() / keep.sum():.0%}; observed is {(keep.sum() - null_kept.mean()) / null_kept.std():.1f} null SD above the null mean")
shuffle = [int(mine(Mq.T @ Sq[rng.permutation(N)] / N)[1].sum()) for _ in range(20)]
print(f"  contrast: shuffling rows at random (independent baskets, 20 runs): rules kept max {max(shuffle)}  -> chance rules come from autocorrelation")
for d in (7, 90):
    k_d, _, _ = shifted_null(d, N_SHIFTS, np.random.default_rng(SEED + d))
    print(f"  sensitivity: minimum shift {d:>2} days -> null mean {k_d.mean():.1f}, max {k_d.max()}")

null_mean, null_sd = null_lift.mean(0), null_lift.std(0)
exceed = (null_lift >= lift0[None]).sum(0)                                # shifted copies that reach the observed lift
p_emp = (1 + exceed) / (1 + N_SHIFTS)
beats = keep & (exceed == 0)                                              # observed lift above all shifted lifts
with np.errstate(divide="ignore", invalid="ignore"):
    z = (lift0 - null_mean) / null_sd
print(f"  rules kept that beat ALL {N_SHIFTS} shifted lifts (p <= 1/{N_SHIFTS + 1}): {beats.sum()} of {keep.sum()}")
print(f"  Bonferroni-style expectation: {cand.sum()} candidates x 1/{N_SHIFTS + 1} = {cand.sum() / (N_SHIFTS + 1):.1f} chance rules at that p")
print(f"  rules kept with z >= 5: {(z[keep] >= 5).sum()}, z >= 10: {(z[keep] >= 10).sum()} (z = (lift - null mean lift) / null sd of that rule)")

# 5. DIRECTION CHECK ----------------------------------------------------------------------------------------
# Price effect of constraint c on zone z while c binds: - (PTDF[c,z] - mean over zones of PTDF[c,.]) * shadow price,
# averaged over the time c binds. 'high' rules should have a positive effect, 'low' rules a negative one.
effect = pd.DataFrame(np.nan, index=names, columns=states)
jao_path = ROOT / "data/processed/jao.csv"
if jao_path.exists():
    zones = [s.rsplit("_", 1)[0] for s in states[:12]]
    cols = ["timestamp", "shadowPrice", "element_id", "is_physical"] + [f"ptdf_{z}" for z in zones]
    Jr = pd.read_csv(jao_path, usecols=cols, parse_dates=["timestamp"])
    Jr = Jr[Jr.is_physical.astype(bool) & Jr.shadowPrice.abs().gt(1e-6)]
    wt = Jr.timestamp.map(iv.duration_hours).to_numpy(float)
    ptdf = Jr[[f"ptdf_{z}" for z in zones]].to_numpy(float)
    eff = -(ptdf - ptdf.mean(axis=1, keepdims=True)) * Jr.shadowPrice.to_numpy(float)[:, None]
    num = pd.DataFrame(eff * wt[:, None], columns=zones).groupby(Jr.element_id.to_numpy()).sum()
    den = pd.Series(wt).groupby(Jr.element_id.to_numpy()).sum()
    mean_eff = num.div(den, axis=0)                                                        # EUR/MWh while the constraint binds
    mean_eff = mean_eff.reindex(names)
    effect[[z + "_high" for z in zones]] = mean_eff.to_numpy()
    effect[[z + "_low" for z in zones]] = mean_eff.to_numpy()
    sign = np.array([1.0 if s.endswith("high") else -1.0 for s in states])
    agree = (effect.to_numpy() * sign[None, :]) > 0
    n_k, n_b = int(keep.sum()), int(beats.sum())
    print(f"\nDIRECTION CHECK (sign of the PTDF price effect agrees with high/low): kept rules {agree[keep].sum()} of {n_k} "
          f"({agree[keep].mean():.0%}); rules that beat the null {agree[beats].sum()} of {n_b} ({agree[beats].mean():.0%})")
else:
    agree = np.zeros_like(keep)
    print("\nDIRECTION CHECK skipped: data/processed/jao.csv not found")

# 6. SAVE AND PRINT -----------------------------------------------------------------------------------------
ci, si = np.where(cand)
rules = pd.DataFrame({
    "constraint": [names[i] for i in ci], "tso": [tso(i) for i in ci], "state": [states[j] for j in si],
    "support_constraint": sc[ci], "support_rule": J0[ci, si], "confidence": conf0[ci, si], "lift": lift0[ci, si],
    "null_mean_lift": null_mean[ci, si], "null_sd_lift": null_sd[ci, si], "z": z[ci, si], "p_empirical": p_emp[ci, si],
    "kept": keep[ci, si], "beats_null": beats[ci, si], "effect_eur_mwh": effect.to_numpy()[ci, si], "sign_agrees": agree[ci, si]})
rules.sort_values(["beats_null", "lift"], ascending=False).to_csv(RES / "q1_rules.csv", index=False)

top = rules[rules.beats_null].sort_values("lift", ascending=False)
print(f"\nRules that beat the null: {len(top)}; distinct constraints {top.constraint.nunique()}; zone states {top.state.nunique()} of 24; "
      f"zones {top.state.str.rsplit('_', n=1).str[0].nunique()} of 12; TSOs {sorted(top.tso.unique())}")
print("by zone state:", top.state.value_counts().to_dict())
print("high vs low:", top.state.str.endswith("high").value_counts().rename({True: "high", False: "low"}).to_dict())
print("\nTop 12 by lift among rules that beat the null:")
print(top.head(12)[["constraint", "state", "support_rule", "confidence", "lift", "null_mean_lift", "effect_eur_mwh", "sign_agrees"]].to_string(index=False))
print("\nTop 8 by support among rules that beat the null:")
print(top.sort_values("support_rule", ascending=False).head(8)[["constraint", "state", "support_rule", "confidence", "lift", "effect_eur_mwh"]].to_string(index=False))
print("\nConstraints with most rules that beat the null:")
print(top.groupby("constraint").agg(rules=("state", "size"), max_lift=("lift", "max"), support=("support_constraint", "first")).sort_values(["rules", "max_lift"], ascending=False).head(12).to_string())
print("\nsaved tables in", RES)
