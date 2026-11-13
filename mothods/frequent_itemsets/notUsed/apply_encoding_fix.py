"""One-off repair of the processed files, equal to re-running main.py after the fix_encoding() change.
(A full re-run is impossible here: the raw folder has no declassification.zip.)
  jao.csv            : name columns and element_id get fix_encoding() applied
  binding_matrix.csv : the two spellings of the same constraint become ONE column (True if either was True)
Originals are copied to scratch/_backup_before_encoding_fix/ first. Text is streamed with the csv module so numbers keep their exact text.
Run from the repo root:  python scratch/apply_encoding_fix.py
"""
import csv, shutil, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from main import fix_encoding

PROC = ROOT / "data/processed"; BACKUP = ROOT / "scratch/_backup_before_encoding_fix"; BACKUP.mkdir(exist_ok=True)
for name in ["jao.csv", "binding_matrix.csv"]:
    if not (BACKUP / name).exists(): shutil.copy2(PROC / name, BACKUP / name)      # never overwrite an existing backup
print("backup ok:", sorted(p.name for p in BACKUP.iterdir()))

def eol(path):
    with open(path, "rb") as f: return "\r\n" if b"\r\n" in f.read(5000) else "\n"

# ---- jao.csv
src, dst = BACKUP / "jao.csv", PROC / "jao.csv.tmp"
changed = 0; names = ["cneName", "cnecName", "contName", "element_id"]
with open(src, newline="", encoding="utf-8") as fi, open(dst, "w", newline="", encoding="utf-8") as fo:
    r = csv.reader(fi); w = csv.writer(fo, lineterminator=eol(src)); h = next(r); w.writerow(h)
    idx = [h.index(n) for n in names]
    for row in r:
        old = [row[i] for i in idx]
        for i in idx: row[i] = fix_encoding(row[i])
        changed += old != [row[i] for i in idx]
        w.writerow(row)
shutil.copyfile(dst, PROC / "jao.csv"); dst.unlink()          # overwrite in place (renaming over a file is blocked on this folder)
print(f"jao.csv: rows changed {changed:,}")

# ---- binding_matrix.csv
src, dst = BACKUP / "binding_matrix.csv", PROC / "binding_matrix.csv.tmp"
with open(src, newline="", encoding="utf-8") as fi:
    h = next(csv.reader(fi))
new_h = [h[0]] + sorted({fix_encoding(c) for c in h[1:]})              # crosstab order = sorted names
groups = {c: [i for i, o in enumerate(h) if i > 0 and fix_encoding(o) == c] for c in new_h[1:]}
print("columns before / after:", len(h) - 1, len(new_h) - 1, "| merged:", {k: [h[i] for i in v] for k, v in groups.items() if len(v) > 1})
with open(src, newline="", encoding="utf-8") as fi, open(dst, "w", newline="", encoding="utf-8") as fo:
    r = csv.reader(fi); next(r); w = csv.writer(fo, lineterminator=eol(src)); w.writerow(new_h)
    for row in r:
        w.writerow([row[0]] + ["True" if any(row[i] == "True" for i in groups[c]) else "False" for c in new_h[1:]])
shutil.copyfile(dst, PROC / "binding_matrix.csv"); dst.unlink()

# ---- checks
M = pd.read_csv(PROC / "binding_matrix.csv", index_col="timestamp", parse_dates=["timestamp"])
iv = pd.read_csv(PROC / "intervals.csv", index_col="timestamp", parse_dates=["timestamp"])
assert M.index.equals(iv.index) and M.dtypes.eq(bool).all()
assert M.sum(axis=1).eq(iv.binding_elements).all(), "row sums changed -> intervals.csv would be stale"
print(f"binding_matrix.csv: {M.shape}; row sums equal intervals.binding_elements for all {len(M):,} steps")
