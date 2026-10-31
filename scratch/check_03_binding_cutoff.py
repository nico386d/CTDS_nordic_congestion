"""Step 3 for report section 2.2: what counts as 'binding', and why the cutoff is 1e-6 EUR/MWh.
Read-only. Run from the repo root:  python scratch/check_03_binding_cutoff.py
"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
J = pd.read_csv(ROOT/"data/processed/jao.csv", usecols=["timestamp","shadowPrice","element_id","is_physical"], parse_dates=["timestamp"])
iv = pd.read_csv(ROOT/"data/processed/intervals.csv", index_col="timestamp", parse_dates=["timestamp"])
N, w = len(iv), iv.duration_hours.to_numpy()
a = J.shadowPrice.abs()

print("A) size of the nonzero shadow prices (all rows, absolute value)")
bins = [0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-3, 1e-1, 1, 10, 100, np.inf]
cnt = pd.cut(a, bins, right=True).value_counts().sort_index()
print(pd.DataFrame({"rows": cnt, "share": (cnt/len(a)).round(3)}).to_string())
pos = J.shadowPrice[J.shadowPrice > 0]
print(f"\npositive shadow prices: {len(pos):,}; at most 1e-6: {(pos<=1e-6).mean():.1%}; median positive value: {pos.median():.1e}")
print(f"negative shadow prices: {(J.shadowPrice<0).sum():,}  (abs values at most 1e-6: {(a[J.shadowPrice<0]<=1e-6).mean():.1%})")

def per_step(mask, unique_items):
    d = J[mask]
    s = (d.groupby("timestamp").element_id.nunique() if unique_items else d.groupby("timestamp").size()).reindex(iv.index, fill_value=0)
    return s.mean(), np.average(s, weights=w), s.max()
print("\nB) how many constraints are 'on' per time step (mean per step | duration-weighted mean | max)")
for label, m in [("raw JAO rows, cutoff 0   ", a > 0), ("raw JAO rows, cutoff 1e-6", a > 1e-6)]:
    print(label, [round(x, 1) for x in per_step(m, False)])
phys = J.is_physical
for label, m in [("physical items, cutoff 0   ", phys & (a > 0)), ("physical items, cutoff 1e-6", phys & (a > 1e-6))]:
    print(label, [round(x, 1) for x in per_step(m, True)])

print("\nC) items that ever bind")
print("physical items with any nonzero price :", J[phys].element_id.nunique())
print("physical items ever above 1e-6        :", J[phys & (a > 1e-6)].element_id.nunique())
share_zero_step = (J[phys & (a > 1e-6)].groupby("timestamp").size().reindex(iv.index, fill_value=0) == 0)
print(f"steps with NO binding physical item at 1e-6: {share_zero_step.mean():.1%} of steps, {np.average(share_zero_step, weights=w):.1%} of time")
