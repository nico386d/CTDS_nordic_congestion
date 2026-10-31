"""What kinds of 'constraints' are in the JAO data? Read-only. Run from repo root."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
J = pd.read_csv(ROOT/"data/processed/jao.csv", usecols=["timestamp","shadowPrice","element_id","tso","cneName","cnecName","cnecType","contName","is_physical"])
pd.set_option("display.width", 220, "display.max_colwidth", 90)
print("rows by cnecType and is_physical:")
print(J.groupby(["cnecType","is_physical"]).agg(rows=("shadowPrice","size"), distinct_ids=("element_id","nunique")).to_string())
print("\nphysical rows by TSO (distinct elements with |shadow|>1e-6):")
p = J[J.is_physical & J.shadowPrice.abs().gt(1e-6)]
print(p.groupby("tso").element_id.nunique().to_string(), "| total", p.element_id.nunique())
print("\nexamples of physical element names:")
print(p.drop_duplicates("element_id").groupby("tso").head(4)[["tso","cneName","cnecName","contName"]].head(16).to_string(index=False))
print("\nnon-physical examples:")
print(J[~J.is_physical].drop_duplicates("cnecName").head(6)[["tso","cnecType","cnecName"]].to_string(index=False))
