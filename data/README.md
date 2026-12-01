# Local data inputs

Raw downloads are excluded by `.gitignore`. The six `processed/*.csv` files are
included via Git LFS, so clustering and figures can run after `git lfs pull`.
To rerun preprocessing, keep this raw input layout beneath the repository's
`data/` folder before running `python main.py`:

```text
data/
  jao/
    declassification.zip
    shadow_price/
      20241030T0000_20241031T0000.parquet
      ...
  entsoe/
    prices/       DK1.parquet ... SE4.parquet
    load/         DK1.parquet ... SE4.parquet
    wind_solar/   DK1.parquet ... SE4.parquet
    reservoirs/   NO.parquet, SE.parquet
```

Zone files are required for `DK1`, `DK2`, `FI`, `NO1`–`NO5` and `SE1`–`SE4`.
Unrelated generation categories and optional outage data are not read.

## JAO

Use daily Shadow Price & Flow_FB parquet downloads from the
[JAO Nordic Publication Tool](https://publicationtool.jao.eu/nordic/).
The script selects files by their `YYYYMMDD` filename prefix and ignores nested
hourly download caches. Data must cover 2024-10-30 through 2026-09-30 inclusive.

Each file must provide the API columns:

```text
id, dateTimeUtc, mrId, cnecName, cnecType, tso, cneName, cneEic,
substationFrom, substationTo, contName, shadowPrice,
ptdf_DK1, ptdf_DK2, ptdf_FI,
ptdf_NO1, ptdf_NO2, ptdf_NO3, ptdf_NO4, ptdf_NO5,
ptdf_SE1, ptdf_SE2, ptdf_SE3, ptdf_SE4
```

Rows must be unique by timestamp and ID. Overlapping daily files are rejected.
Null shadow prices are counted as unknown, not converted to observed zeros.

Download the official [Nordic RCC declassification archive](https://nordic-rcc.net/wp-content/uploads/2026/05/Declassification-Keys.zip)
as `jao/declassification.zip`. It must contain `All_keys_05_2026.csv` with
`PseudoKeyValue` and `OriginalValue`. The script reverses pseudonyms to originals
only when each pseudonym has one original across all delivery days.

## ENTSO-E

Use data from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/).
Native timestamps must be a pandas `DatetimeIndex`, preferably explicitly UTC.
Price and actual-load files contain one numeric measurement column. Wind/solar
files contain numeric production columns with `wind` or `solar` in their names;
consumption columns are excluded. Files with no reported wind/solar columns are
permitted and produce missing values. Reservoir files contain one numeric stored
energy series for Norway and Sweden; include the final weekly observation before
2024-10-30 so the first analysis days can be aligned.

This repository does not contain the downloader or credentials. A fresh clone can
view the included clustering results and run tests without raw inputs.
Clustering and figures use the processed CSVs downloaded through Git LFS;
reprocessing requires the raw input files listed above.

## Anticipate-phase inputs (`update_entsoe_jao.py`)

`update_entsoe_jao.py` downloads the day-ahead forecasts and exports the JAO RAM records. Its outputs go to these paths:

- `data/entsoe/load_forecast/{zone}.csv`: day-ahead total load forecast in MW.
- `data/entsoe/wind_solar_forecast/{zone}.csv`: day-ahead solar, offshore wind and onshore wind forecasts in MW.
- `data/jao/branch_ram.csv`: all JAO BRANCH records with RAM (MW) and shadow price, including non-binding rows.

Each forecast folder holds one CSV for each of the 12 Nordic zones. The data cover 30 October 2024 to 30 September
2026, and timestamps are UTC. Only the final zone CSVs are needed for analysis, not the `_chunks` download cache.

**Gaps:** the forecasts mix hourly and 15-minute data. Swedish load is missing 24 hours, Swedish wind/solar 144 hours
and Danish wind/solar 66 to 72 hours. Some wind/solar cells are blank, especially NO2 offshore wind. JAO RAM values
are present, but many shadow-price and substation-name cells are blank. A blank shadow price is not a measured zero.

These folders are ignored by Git, so copy the CSVs separately. `branch_ram.csv` is about 6.4 GiB.

## How to run `extract_ram.py`

`extract_ram.py` adds capacity data for the Anticipate phase. It needs the raw JAO files, so run it on a machine that has
them. You need:

- the daily raw JAO files, the same ones `main.py` reads: `.parquet`, or `.csv` if the folder has no parquet files
- `declassification.zip`. Element names cannot match without it, and the script stops at once if it is missing. In
  the raw downloads, SVK and Statnett names are pseudonyms for most of the period
- `processed/binding_matrix.csv`, `processed/intervals.csv` and `processed/jao.csv` (run `git lfs pull` if they are
  pointer files)

From the repository root, with the virtual environment set up as in the root README:

```powershell
.\.venv\Scripts\python.exe extract_ram.py
```

By default it reads `data/jao/shadow_price` and `data/jao/declassification.zip`. The raw files can stay outside the
repository:

| Option | Meaning |
| --- | --- |
| `--raw-dir PATH` | Folder with the daily raw JAO files |
| `--keys PATH` | The declassification archive |
| `--output-dir PATH` | Where the three CSVs go (default `data/processed`) |
| `--report PATH` | Where the report goes (default `scratch/extract_ram_report.md`) |
| `--days YYYYMMDD ...` | Read only these daily files, for a trial run. Send its output somewhere other than `data/processed` |

A trial run on three days, writing outside the repository:

```powershell
.\.venv\Scripts\python.exe extract_ram.py --raw-dir "D:\raw\jao\shadow_price" --keys "D:\raw\jao\declassification.zip" `
    --output-dir "D:\ram_trial" --report "D:\ram_trial\report.md" --days 20250114 20250925 20260220
```

It reads one daily file at a time and loads only the columns it needs. It writes:

| File | Contents |
| --- | --- |
| `processed/ram.csv` | One row per interval (same index as `intervals.csv`), one column per `binding_matrix.csv` element. Each value is the lowest RAM across that element's physical CNEC rows, binding or not. Blank means no RAM was published |
| `processed/fmax.csv` | The same layout for an Fmax-like column, if the raw files have one: a column with `fmax` in its name, otherwise `maxFlow` |
| `processed/jao_extra.csv` | One row for every row kept in `jao.csv`, in the same order: `timestamp`, `id`, `mrId`, every `ptdf_` column outside the 12 zones, and `flowFb`. `jao.csv` has no `id`, so join on `timestamp` and `mrId` or by row position |
| `scratch/extract_ram_report.md` | Raw column names, coverage checks (including the share of binding element-intervals that found a RAM value, which shows whether names resolved), the flowFb/RAM medians, SwePol RAM in the two outage windows against the rest of the period, and output sizes |

**`flowFb` is for step 8 only and must never be a model input.** It is the expected flow from the auction result, so
using it to predict that auction would be leakage. RAM is published before the auction and can be used as a predictor.

Re-running replaces these files. The CSVs fall under the existing Git LFS rule for `processed/*.csv`. `test_extract_ram.py`
checks the whole path on small synthetic files, including that element names match what `main.py` produces.

## Outputs

`main.py` creates `processed/` and its six CSV tables. These are shared using
Git LFS; local reruns replace their contents and may appear as Git changes.
The root README explains their purpose and missing-value policies. Use the same
source inputs and pinned dependencies when reproducing the example results.
