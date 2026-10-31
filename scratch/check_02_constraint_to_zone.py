"""Step 2 for report section 2.2: a shadow price belongs to a constraint; a zone only enters through its PTDF.
Model (same as main.py):  price_z = common level - sum over constraints c of  PTDF[c,z] * shadowprice[c]
Read-only. Run from the repo root:  python scratch/check_02_constraint_to_zone.py
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
Z = ["DK1","DK2","FI","NO1","NO2","NO3","NO4","NO5","SE1","SE2","SE3","SE4"]
cols = ["timestamp","shadowPrice","element_id","is_physical"] + [f"ptdf_{z}" for z in Z]
J = pd.read_csv(ROOT/"data/processed/jao.csv", usecols=cols, parse_dates=["timestamp"])
P = pd.read_csv(ROOT/"data/processed/prices.csv", index_col="timestamp", parse_dates=["timestamp"])
print(f"nonzero JAO rows: {len(J):,}  | columns of a row: shadowPrice (1 number) + 12 PTDFs (one per zone)")

# contribution of every row to every zone's price: -PTDF * shadow price
contrib = -(J[[f"ptdf_{z}" for z in Z]].to_numpy() * J.shadowPrice.to_numpy()[:, None])
C = pd.DataFrame(contrib, columns=Z).groupby(J.timestamp.to_numpy()).sum().reindex(P.index, fill_value=0)
dem = lambda d: d.sub(d.mean(axis=1), axis=0)          # only differences between zones matter
actual, model = dem(P), dem(C)
r2 = 1 - ((actual-model)**2).to_numpy().sum() / (actual**2).to_numpy().sum()
print(f"\nShare of price differences between zones explained by (shadow price x PTDF): {r2:.1%}")
print("Per zone R2:", {z: round(1 - ((actual[z]-model[z])**2).sum()/(actual[z]**2).sum(), 3) for z in Z})

# one real example: a moment where exactly ONE row has a big shadow price
big = J[J.shadowPrice.abs() > 1e-3]
n_big = big.groupby("timestamp").size()
single = big[big.timestamp.isin(n_big[n_big == 1].index)]
t = single.loc[single.shadowPrice.abs().idxmax(), "timestamp"] if len(single) else None
# prefer a case with a large price spread between zones
spread = (P.max(axis=1) - P.min(axis=1)).reindex(single.timestamp)
t = spread.idxmax()
row = single[single.timestamp == t].iloc[0]
print(f"\nEXAMPLE at {t}  (UTC)")
print(f"constraint : {row.element_id}")
print(f"shadow price of this ONE constraint: {row.shadowPrice:.2f} EUR/MWh")
ex = pd.DataFrame({"PTDF": [row[f"ptdf_{z}"] for z in Z],
                   "-PTDF x shadow": [-row[f"ptdf_{z}"]*row.shadowPrice for z in Z],
                   "actual price": P.loc[t, Z].to_numpy(),
                   "actual - 12-zone avg": actual.loc[t, Z].to_numpy(),
                   "model - 12-zone avg": model.loc[t, Z].to_numpy()}, index=Z)
print(ex.round(2).to_string())
