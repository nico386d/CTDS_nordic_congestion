"""Extract RAM, Fmax and virtual-zone PTDFs from the raw daily JAO files. Run from the project: python extract_ram.py --help

Needs the raw daily files and declassification.zip described in data/README.md, plus binding_matrix.csv, intervals.csv
and jao.csv in data/processed. Writes ram.csv, fmax.csv (if the raw files have such a column) and jao_extra.csv to the
output folder (default data/processed), and a report. flowFb in jao_extra.csv is for step 8 only and must never be a
model input."""
import argparse
from collections import Counter
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from main import BINDING_THRESHOLD, DATA, END, OUTPUT, ROOT, START, ZONES, fix_encoding, physical_rows
from mothods.frequent_itemsets.threshold_sensitivity import weighted_median

RAW_DIR = DATA / "jao/shadow_price"
KEYS = DATA / "jao/declassification.zip"
REPORT = ROOT / "scratch/extract_ram_report.md"
ZONE_PTDFS = {f"ptdf_{zone}" for zone in ZONES}
REQUIRED = ["id", "dateTimeUtc", "mrId", "cnecName", "cnecType", "tso", "cneName", "cneEic", "shadowPrice"]
TEXT_COLUMNS = {"id", "dateTimeUtc", "mrId", "cnecName", "cnecType", "tso", "cneName", "cneEic"}
MEASURES = ["ram", "flowFb"]
WINDOWS = {"22 Sep-3 Oct 2025": ("2025-09-22", "2025-10-04"), "13 Feb-29 Apr 2026": ("2026-02-13", "2026-04-30")}  # UTC, end exclusive
RATIO_LIMIT, RATIO_STEP = 10., .001  # The flowFb/RAM medians come from a histogram, so memory stays low.


def daily_files(raw_dir, days=None):
    """The same daily files main.py reads: .parquet, or .csv if the folder has no parquet files. days limits a trial run."""
    in_window = lambda path: START.strftime("%Y%m%d") <= path.name[:8] < END.strftime("%Y%m%d")
    files = []
    for pattern in ("*.parquet", "*.csv"):
        files = sorted(path for path in Path(raw_dir).glob(pattern) if in_window(path))
        if files:
            break
    if not files:
        raise FileNotFoundError(f"No daily JAO parquet or CSV files in {raw_dir}; see data/README.md")
    if days:
        found = {path.name[:8] for path in files}
        unknown = sorted(set(days) - found)
        if unknown:
            raise FileNotFoundError(f"No daily file for {unknown} in {raw_dir}")
        files = [path for path in files if path.name[:8] in set(days)]
    return files


def load_lookup(path):
    """Pseudonym -> original name, with main.py's check that the inversion is unambiguous."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Element names cannot match binding_matrix.csv without it; see data/README.md")
    with ZipFile(path) as archive:
        with archive.open("All_keys_05_2026.csv") as file:
            mapping = pd.read_csv(file, usecols=["PseudoKeyValue", "OriginalValue"]).dropna().drop_duplicates()
    if mapping.PseudoKeyValue.duplicated().any():
        raise ValueError("Mapping needs a delivery-day-specific join")
    return mapping.set_index("PseudoKeyValue").OriginalValue.to_dict()


def file_columns(path):
    return pq.read_schema(path).names if path.suffix == ".parquet" else pd.read_csv(path, nrows=0).columns.tolist()


def scan_columns(files):
    """Read only the file footers or headers: the columns of each file, and in how many files each column appears."""
    names = {path: file_columns(path) for path in files}
    counts = Counter(name for columns in names.values() for name in columns)
    for path, columns in names.items():
        missing = [column for column in REQUIRED if column not in columns]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}; it has {columns}")
    absent = [column for column in MEASURES if column not in counts]
    if absent:
        raise ValueError(f"No raw file has {absent}. Raw columns are: {sorted(counts)}")
    return names, counts


def find_fmax_column(names):
    """An Fmax-like column: a name containing fmax if there is one, otherwise the flow limit maxFlow."""
    fmax = sorted(name for name in names if "fmax" in name.lower() and not name.startswith("ptdf_"))
    return fmax[0] if fmax else next((name for name in sorted(names) if name.lower() == "maxflow"), None)


def read_day(path, available, columns):
    """One daily file, with main.py's filters. Columns a file doesn't have stay missing."""
    wanted = [column for column in columns if column in available]
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=wanted)
    else:
        frame = pd.read_csv(path, usecols=wanted, dtype={column: "string" for column in wanted if column in TEXT_COLUMNS})
    frame = frame.reindex(columns=columns).drop_duplicates()
    frame = frame.rename(columns={"dateTimeUtc": "timestamp"})
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True, errors="raise")
    frame = frame.loc[frame.timestamp.ge(START) & frame.timestamp.lt(END)].copy()
    if frame.duplicated(["timestamp", "id"]).any():
        raise ValueError(f"{path}: conflicting duplicate JAO IDs")
    for column in frame.columns.difference(list(TEXT_COLUMNS | {"timestamp"})):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def resolve_names(series, lookup, cache):
    """main.py's name resolution and encoding fix, remembered because the same names repeat in every file."""
    values = series.astype("string")
    for value in values.dropna().unique():
        if value not in cache:
            cache[value] = fix_encoding(unquote(lookup.get(value, value)))
    return values.map(cache)


def add_element_columns(frame, lookup, cache):
    """Same element_id and is_physical as main.py. test_extract_ram.py fails if this drifts from main.prepare_jao."""
    for column in ["cnecName", "cneName"]:
        frame[column] = resolve_names(frame[column], lookup, cache)
    frame["is_physical"] = physical_rows(frame).fillna(False).astype(bool)
    element = frame.cneName.replace("", pd.NA).fillna(frame.cneEic.replace("", pd.NA)).fillna(frame.cnecName)
    frame["element_id"] = frame.tso.fillna("UNSPECIFIED") + "|" + element
    return frame


def empty_histogram():
    return np.zeros(int(round(2 * RATIO_LIMIT / RATIO_STEP)))


def add_to_histogram(histogram, ratios, weights):
    position = np.floor((np.clip(ratios, -RATIO_LIMIT, RATIO_LIMIT - RATIO_STEP / 2) + RATIO_LIMIT) / RATIO_STEP).astype(int)
    np.add.at(histogram, position, weights)


def histogram_median(histogram, absolute=False):
    """Weighted median, accurate to one bin. Values beyond the limit count at the edge."""
    middle = histogram.size // 2
    counts, first = (histogram[middle:] + histogram[:middle][::-1], 0.) if absolute else (histogram, -RATIO_LIMIT)
    if counts.sum() == 0:
        return np.nan
    return first + (np.searchsorted(counts.cumsum(), counts.sum() / 2) + .5) * RATIO_STEP


def window_medians(table, duration, names, windows=WINDOWS):
    """Duration-weighted median per element inside each window and over the rest of the period."""
    masks, outside = {}, np.ones(len(table), dtype=bool)
    for label, (start, end) in windows.items():
        masks[label] = (table.index >= pd.Timestamp(start, tz="UTC")) & (table.index < pd.Timestamp(end, tz="UTC"))
        outside &= ~masks[label]
    masks["rest of the period"] = outside
    rows = []
    for name in names:
        for label, mask in masks.items():
            values, weights = table[name].to_numpy(float)[mask], duration.to_numpy(float)[mask]
            known = np.isfinite(values)
            rows.append({"element_id": name, "window": label, "intervals_with_ram": int(known.sum()),
                         "median_ram": float(weighted_median(values[known], weights[known])) if known.any() else np.nan})
    return pd.DataFrame(rows, columns=["element_id", "window", "intervals_with_ram", "median_ram"])


def write_report(path, sections):
    text = "\n".join(line for section in sections for line in section) + "\n"
    print(text, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def extract(raw_dir=RAW_DIR, keys=KEYS, processed=OUTPUT, output=OUTPUT, report_path=REPORT, days=None):
    raw_dir, processed, output, report_path = Path(raw_dir), Path(processed), Path(output), Path(report_path)
    files = daily_files(raw_dir, days)
    lookup = load_lookup(keys)
    available, counts = scan_columns(files)
    matrix = pd.read_csv(processed / "binding_matrix.csv", index_col="timestamp", parse_dates=["timestamp"])
    elements = matrix.columns.tolist()
    duration = pd.read_csv(processed / "intervals.csv", index_col="timestamp", parse_dates=["timestamp"]).duration_hours
    intervals, weights = duration.index, duration.to_numpy(float)
    index_of = {name: i for i, name in enumerate(elements)}
    output.mkdir(parents=True, exist_ok=True)

    extra_ptdfs = sorted(name for name in counts if name.startswith("ptdf_") and name not in ZONE_PTDFS)
    fmax_column = find_fmax_column(counts)
    columns = REQUIRED + MEASURES + extra_ptdfs + ([fmax_column] if fmax_column else [])
    extra_columns = ["timestamp", "id", "mrId"] + extra_ptdfs + ["flowFb"]

    ram = np.full((len(intervals), len(elements)), np.nan)
    fmax = np.full_like(ram, np.nan) if fmax_column else None
    seen = np.zeros(len(intervals), dtype=bool)
    histograms = {"binding": empty_histogram(), "non-binding": empty_histogram()}
    used, skipped = Counter(), Counter()
    cache, extra_rows = {}, 0
    partial = output / "jao_extra.csv.partial"

    for number, path in enumerate(files, 1):
        frame = add_element_columns(read_day(path, available[path], columns), lookup, cache)
        positions = intervals.get_indexer(pd.DatetimeIndex(frame.timestamp).as_unit(intervals.unit))
        if (positions < 0).any():
            raise ValueError(f"{path}: timestamps that are not in intervals.csv")
        unique = np.unique(positions)
        if seen[unique].any():
            raise ValueError("Daily JAO files overlap; resolve duplicate intervals first")
        seen[unique] = True

        # Output B: the rows main.py keeps in jao.csv, in the same order.
        nonzero = frame.loc[frame.shadowPrice.notna() & frame.shadowPrice.ne(0), extra_columns]
        nonzero.to_csv(partial, mode="a" if number > 1 else "w", header=number == 1, index=False)
        extra_rows += len(nonzero)

        # Output A: every physical row of a binding_matrix element, binding or not.
        keep = frame.is_physical.to_numpy() & frame.element_id.isin(index_of).to_numpy()
        row, column = positions[keep], frame.element_id[keep].map(index_of).to_numpy(int)
        ram_values, flows = frame.ram[keep].to_numpy(float), frame.flowFb[keep].to_numpy(float)
        np.fmin.at(ram, (row, column), ram_values)  # fmin ignores missing values, so an all-missing cell stays missing.
        if fmax_column:
            np.fmin.at(fmax, (row, column), frame[fmax_column][keep].to_numpy(float))

        binding = frame.shadowPrice[keep].abs().gt(BINDING_THRESHOLD).to_numpy()
        usable = np.isfinite(ram_values) & np.isfinite(flows) & (ram_values != 0)
        for label, mask in [("binding", binding), ("non-binding", ~binding)]:
            chosen = mask & usable
            add_to_histogram(histograms[label], flows[chosen] / ram_values[chosen], weights[row[chosen]])
            used[label] += int(chosen.sum())
            skipped[label] += int((mask & ~usable).sum())
        if number % 50 == 0 or number == len(files):
            print(f"JAO: {number}/{len(files)} daily files", flush=True)

    ram_table = pd.DataFrame(ram, index=intervals, columns=elements)
    ram_table.to_csv(output / "ram.csv")
    if fmax_column:
        pd.DataFrame(fmax, index=intervals, columns=elements).to_csv(output / "fmax.csv")
    partial.replace(output / "jao_extra.csv")

    # Name check: every element-interval that binds in binding_matrix.csv should have a RAM value.
    bound = matrix.to_numpy(bool)[seen]
    has_ram = np.isfinite(ram[seen])
    binding_coverage = (bound & has_ram).sum() / bound.sum() if bound.sum() else np.nan
    unmatched = [name for name, binds, has in zip(elements, bound.any(axis=0), (bound & has_ram).any(axis=0)) if binds and not has]
    missing = [name for name in elements if ram_table[name].isna().all()]
    resolved = sum(1 for name in cache if name in lookup)  # Distinct raw names the keys translated.
    jao_path = processed / "jao.csv"
    jao_rows = None
    if jao_path.exists():
        stamps = pd.DatetimeIndex(pd.read_csv(jao_path, usecols=["timestamp"], parse_dates=["timestamp"]).timestamp)
        jao_rows = int(seen[intervals.get_indexer(stamps.as_unit(intervals.unit))].sum())
    swepol = window_medians(ram_table, duration, [name for name in elements if "swepol" in name.lower()])
    ratios = {label: {"median": histogram_median(histogram), "median_absolute": histogram_median(histogram, absolute=True)}
              for label, histogram in histograms.items()}
    outputs = [name for name in ["ram.csv", "fmax.csv", "jao_extra.csv"] if (output / name).exists()]

    scope = f"days {', '.join(sorted(days))} only (trial run)" if days else "all daily files in the study window"
    text = write_report(report_path, [
        ["# extract_ram report", "",
         f"Files read: {len(files)} {files[0].suffix} files from `{raw_dir}`, {scope}. Keys: `{Path(keys).name}` ({len(lookup):,} entries).",
         f"Intervals covered: {int(seen.sum()):,} of {len(intervals):,}. Elements: {len(elements)}.", ""],
        ["## Raw columns", ""] + [f"- `{name}`: in {count} of {len(files)} files" for name, count in sorted(counts.items())] + [""],
        ["## Coverage", "",
         f"- Fmax-like column: {'`' + fmax_column + '`' if fmax_column else 'none found, so no fmax.csv'}",
         f"- Virtual-zone PTDF columns (`ptdf_` outside the 12 zones): {len(extra_ptdfs)}" + (f": {', '.join(extra_ptdfs)}" if extra_ptdfs else ""),
         f"- Distinct raw names translated through the keys: {resolved:,}",
         f"- Intervals with no row in any raw file read: {int((~seen).sum()):,}",
         f"- Binding element-intervals in the covered intervals that have a RAM value: {binding_coverage:.1%}",
         f"- Elements that bind in the covered intervals but never get a RAM value there: {len(unmatched)}" + (f": {'; '.join(unmatched)}" if unmatched else ""),
         f"- binding_matrix elements with no RAM value at all: {len(missing)}",
         f"- jao_extra.csv rows: {extra_rows:,}; jao.csv rows in the covered intervals: {'not found' if jao_rows is None else format(jao_rows, ',')}; "
         f"equal: {'unknown' if jao_rows is None else extra_rows == jao_rows}", ""],
        ["## flowFb / RAM", "", "Physical rows of binding_matrix elements, weighted by interval duration, accurate to 0.001. "
         f"Rows with missing values or RAM = 0 are skipped. Ratios beyond +/-{RATIO_LIMIT:g} count at the edge. flowFb is for step 8 only, never a model input.", "",
         "| Rows | Median | Median of absolute value | Rows used | Rows skipped |", "| --- | --- | --- | --- | --- |"]
        + [f"| {label} | {ratios[label]['median']:.3f} | {ratios[label]['median_absolute']:.3f} | {used[label]:,} | {skipped[label]:,} |" for label in histograms] + [""],
        ["## SwePol RAM (MW, duration-weighted median of each interval's minimum)", "", "| Element | Window | Median RAM | Intervals with RAM |", "| --- | --- | --- | --- |"]
        + [f"| {row.element_id.replace('|', chr(92) + '|')} | {row.window} | {'no data' if pd.isna(row.median_ram) else format(row.median_ram, '.1f')} | {row.intervals_with_ram:,} |"
           for row in swepol.itertuples()] + [""],
        ["## Output sizes", ""] + [f"- `{name}`: {(output / name).stat().st_size / 1e6:.1f} MB" for name in outputs],
    ])
    return {"ratios": ratios, "missing": missing, "unmatched": unmatched, "binding_coverage": binding_coverage, "extra_rows": extra_rows, "resolved_names": resolved,
            "jao_rows": jao_rows, "report": text, "fmax_column": fmax_column, "format": files[0].suffix, "intervals_covered": int(seen.sum())}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extract RAM, Fmax and virtual-zone PTDFs from the raw daily JAO files.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="folder with the daily JAO files (.parquet, or .csv if it has no parquet files)")
    parser.add_argument("--keys", type=Path, default=KEYS, help="declassification.zip containing All_keys_05_2026.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="where ram.csv, fmax.csv and jao_extra.csv go (default data/processed)")
    parser.add_argument("--report", type=Path, default=REPORT, help="where the markdown report goes")
    parser.add_argument("--days", nargs="+", metavar="YYYYMMDD", help="read only these daily files, for a trial run")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    extract(args.raw_dir, args.keys, OUTPUT, args.output_dir, args.report, args.days)
