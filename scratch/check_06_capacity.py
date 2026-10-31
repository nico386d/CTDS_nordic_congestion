"""Section 2.3, claim (4): is a binding constraint 'full' according to the raw JAO capacity columns?
For every binding row (|shadow price| > 1e-6, physical = cnecType BRANCH, window 30 Oct 2024 - 30 Sep 2026) we compare
  (a) the draft's test:      RAM - |flowFb|            (zero if full)
  (b) distance to a bound:   min(maxFlow - flowFb, flowFb - minFlow)   (zero if the flow sits on its limit)
Reads the raw daily parquet files (read-only). Run from the repo root:  python scratch/check_06_capacity.py <raw jao shadow_price folder>
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path(sys.argv[1]); CACHE = Path(sys.argv[2]) if len(sys.argv) > 2 else None
COLS = ["dateTimeUtc", "cnecType", "shadowPrice", "ram", "flowFb", "minFlow", "maxFlow"]
START, END = "20241030", "20261001"

def load(path):
    d = pd.read_parquet(path, columns=COLS)
    return d[(d.cnecType == "BRANCH") & (d.shadowPrice.abs() > 1e-6)].drop(columns="cnecType")

if CACHE is not None and CACHE.exists():
    B = pd.read_parquet(CACHE)
else:
    files = sorted(p for p in RAW.glob("*.parquet") if START <= p.name[:8] < END)
    with ProcessPoolExecutor(4) as ex: B = pd.concat(ex.map(load, files, chunksize=8), ignore_index=True)
    B["t"] = pd.to_datetime(B.dateTimeUtc, utc=True); B = B[(B.t >= "2024-10-30") & (B.t < "2026-10-01")].drop(columns="dateTimeUtc")
    if CACHE is not None: B.to_parquet(CACHE)

B["month"] = B.t.dt.strftime("%Y-%m")
B["gap_ram"] = B.ram - B.flowFb.abs()
B["gap_bound"] = np.minimum(B.maxFlow - B.flowFb, B.flowFb - B.minFlow)
print(f"binding branch rows: {len(B):,}  (files {len(set(B.month))} months)")
for name, g in [("(a) draft test  RAM - |flow|            ", B.gap_ram), ("(b) distance to nearest flow bound", B.gap_bound)]:
    ok = g.abs().le(1)
    by_m = ok.groupby(B.month).mean()
    print(f"{name}: within 1 MW {ok.mean():.1%} | within 5 MW {g.abs().le(5).mean():.1%} | by month {by_m.min():.0%} to {by_m.max():.0%} | "
          f"median gap {g.median():.2f} | 99th pct |gap| {g.abs().quantile(.99):.0f} | max |gap| {g.abs().max():.0f} MW")
print(f"flow beyond a bound by more than 1 MW (gap_bound < -1): {(B.gap_bound < -1).mean():.2%}")
print(f"maxFlow == 0 (rows with no capacity info, e.g. allocation-like): {(B.maxFlow == 0).mean():.1%}")

# robustness: drop rows whose limits are both zero (flow 0 on a 0 limit would count as 'full' trivially)
R = B[(B.maxFlow != 0) | (B.minFlow != 0)]
ok = R.gap_bound.abs().le(1); by_m = ok.groupby(R.month).mean()
print(f"\nexcluding zero-limit rows ({len(R):,} rows left): (b) within 1 MW {ok.mean():.1%} | within 5 MW {R.gap_bound.abs().le(5).mean():.1%} | by month {by_m.min():.0%} to {by_m.max():.0%}")
print(f"  of the rest, flow beyond a bound by more than 1 MW: {(R.gap_bound < -1).mean():.2%}; max overshoot {(-R.gap_bound).max():.0f} MW")
print(f"  which bound: flow at upper bound {R.maxFlow.sub(R.flowFb).abs().le(1).mean():.1%}, at lower bound {R.flowFb.sub(R.minFlow).abs().le(1).mean():.1%}")
