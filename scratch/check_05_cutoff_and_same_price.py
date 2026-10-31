"""Section 2.3, claims (1) and (3).
(1) How much does the number of binding constraints depend on the cutoff?
(3) Why 'prices differ' / 'same price' are poor items, compared with zone states.
Read-only. Run from the repo root:  python scratch/check_05_cutoff_and_same_price.py
"""
from pathlib import Path
import itertools, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
J = pd.read_csv(ROOT/"data/processed/jao.csv", usecols=["timestamp","shadowPrice","element_id","is_physical"], parse_dates=["timestamp"])
iv = pd.read_csv(ROOT/"data/processed/intervals.csv", index_col="timestamp", parse_dates=["timestamp"])
P = pd.read_csv(ROOT/"data/processed/prices.csv", index_col="timestamp", parse_dates=["timestamp"])
w = iv.duration_hours.to_numpy(float)
phys = J[J.is_physical].assign(a=lambda d: d.shadowPrice.abs())

print("(1) physical constraints binding per time step vs cutoff (time-weighted mean | max | items ever binding)")
rows = []
for c in [0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]:
    d = phys[phys.a > c]
    s = d.groupby("timestamp").element_id.nunique().reindex(iv.index, fill_value=0)
    rows.append((f"{c:g}", round(np.average(s, weights=w), 2), int(s.max()), d.element_id.nunique()))
print(pd.DataFrame(rows, columns=["cutoff", "mean binding", "max", "items ever"]).to_string(index=False))

print("\n(3) 'same price' = two zones within 1 EUR/MWh; share of TIME, 66 zone pairs")
pairs = {f"{a}-{b}": np.average((P[a]-P[b]).abs() <= 1, weights=w) for a, b in itertools.combinations(P.columns, 2)}
s = pd.Series(pairs).sort_values()
print(f"  median pair {s.median():.1%}; min {s.min():.1%} ({s.index[0]}); max {s.max():.1%} ({s.index[-1]})")
print(f"  pairs same-price in at least 20% of time: {(s>=.2).sum()} of 66; at least 50%: {(s>=.5).sum()}")
print("  top 5:", {k: round(v, 3) for k, v in s.tail(5).items()})
spread = P.max(axis=1) - P.min(axis=1)
print(f"  all 12 zones within 1 EUR/MWh: {np.average(spread<=1, weights=w):.1%} of time; 'prices differ' (spread>1) true {np.average(spread>1, weights=w):.1%}")
print(f"  for comparison, a zone-state item is true exactly 20% of time (by construction)")
