"""Step 4 for report section 2.2: baskets and items.
Basket = one time step. Items = (a) physical constraints that bind (284 possible) or
(b) zone states: 'zone high' / 'zone low' (12 zones x 2 = 24 possible).
Zone state uses relative price R = zone price - 12-zone average; high = zone's own top 20% of TIME, low = own bottom 20% (time-weighted cutoffs).
Same definition as the variant-B rules script (time-weighted cutoffs). Read-only. Run from the repo root.
"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
Q = 0.20
M = pd.read_csv(ROOT/"data/processed/binding_matrix.csv", index_col="timestamp", parse_dates=["timestamp"])
iv = pd.read_csv(ROOT/"data/processed/intervals.csv", index_col="timestamp", parse_dates=["timestamp"])
P = pd.read_csv(ROOT/"data/processed/prices.csv", index_col="timestamp", parse_dates=["timestamp"])
assert M.index.equals(P.index) and M.index.equals(iv.index)
w = iv.duration_hours.to_numpy(float); W = w.sum()

R = P.sub(P.mean(axis=1), axis=0)
def wquantile(x, w, q):
    o = np.argsort(x); return x[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), q)]
hi = pd.Series({z: wquantile(R[z].to_numpy(), w, 1-Q) for z in R}); lo = pd.Series({z: wquantile(R[z].to_numpy(), w, Q) for z in R})
S = pd.concat([R.ge(hi, axis=1).add_suffix("_high"), R.le(lo, axis=1).add_suffix("_low")], axis=1)   # variant B: 20% of TIME
wsup = lambda D: (D.to_numpy(float) * w[:, None]).sum(0) / W        # time-weighted support

print(f"baskets (time steps): {len(M):,}")
print(f"\nCONSTRAINT items: {M.shape[1]} columns; items per basket: mean {np.average(M.sum(axis=1), weights=w):.1f} (time-weighted), max {M.sum(axis=1).max()}")
sc = pd.Series(wsup(M), index=M.columns)
print(f"  support of a constraint item: median {sc.median():.4f}, max {sc.max():.3f}; items with support >= 0.01: {(sc>=0.01).sum()}")

ss = pd.Series(wsup(S), index=S.columns)
print(f"\nZONE-STATE items: {S.shape[1]} columns; items per basket: mean {np.average(S.sum(axis=1), weights=w):.2f}")
print(f"  support of a zone-state item (time-weighted): min {ss.min():.3f}, max {ss.max():.3f}, mean {ss.mean():.3f}")
print(f"  same, unweighted rows:                        min {S.mean().min():.3f}, max {S.mean().max():.3f}")
print(f"  baskets where a zone is both high and low: {int((S.filter(like='_high').to_numpy() & S.filter(like='_low').to_numpy()).sum())}")

spread = P.max(axis=1) - P.min(axis=1)
print(f"\nWHY zone states, not 'prices differ': 12 zones agree within 1 EUR/MWh in {np.average(spread<=1, weights=w):.1%} of time ({(spread<=1).mean():.1%} of steps)")
print(f"  (a 'prices differ by >1' item would be true in {np.average(spread>1, weights=w):.1%} of time -> almost always true, so useless)")

t = pd.Timestamp("2026-08-06 11:15", tz="UTC")                       # the example moment from step 2
print(f"\nEXAMPLE BASKET at {t}:")
print("  constraint items:", [c for c in M.columns[M.loc[t]]])
print("  zone-state items:", [c for c in S.columns[S.loc[t]]])
