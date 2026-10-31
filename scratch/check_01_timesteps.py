"""Step 1 for report section 2.2: how many time steps, and at what resolution?
Read-only: reads data/processed/intervals.csv, writes nothing except its own printout.
Run from the repo root:  python scratch/check_01_timesteps.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
iv = pd.read_csv(ROOT / "data/processed/intervals.csv", index_col="timestamp", parse_dates=["timestamp"])

step = iv.index.to_series().diff().dt.total_seconds().div(60)      # minutes between consecutive timestamps
print(f"time steps (rows)        : {len(iv):,}")
print(f"first / last timestamp   : {iv.index.min()}  /  {iv.index.max()}")
print(f"duplicates               : {iv.index.duplicated().sum()}")
print(f"duration_hours values    : {sorted(iv.duration_hours.unique())}")

quarter = iv.duration_hours.eq(0.25)
hourly, q = iv[~quarter], iv[quarter]
print(f"\nhourly steps (1 h)       : {len(hourly):,}   {hourly.index.min()} -> {hourly.index.max()}")
print(f"15-minute steps          : {len(q):,}   {q.index.min()} -> {q.index.max()}")
print(f"sum of durations (hours) : {iv.duration_hours.sum():,.2f}   (= calendar hours in window: "
      f"{(iv.index.max() - iv.index.min()).total_seconds()/3600 + iv.duration_hours.iloc[-1]:,.2f})")
print(f"gaps larger than the step: {int(((step > 60)).sum())}")
# the switch from hourly to quarter-hourly
switch = q.index.min()
print(f"\nlast 3 hourly steps      : {[str(t) for t in hourly.index[-3:]]}")
print(f"first 5 quarter steps    : {[str(t) for t in q.index[:5]]}")
print(f"steps per day, min/median/max: {iv.groupby(iv.index.date).size().agg(['min','median','max']).tolist()}")
# the transition day mentioned in the repo README (30 timestamps)
per_day = iv.groupby(iv.index.date).size()
print(f"days with an unusual number of steps (not 24 or 96): {per_day[~per_day.isin([24, 96])].to_dict()}")

print(f"\nshare of rows that are 15-minute : {len(q)/len(iv):.1%}")
print(f"share of TIME that is 15-minute  : {q.duration_hours.sum()/iv.duration_hours.sum():.1%}")
