# Local data inputs

Raw downloads are excluded by `.gitignore`. The four `processed/*.csv` files are
included via Git LFS, so clustering and figures can run after `git lfs pull`.
To rerun preprocessing, keep this raw input layout beneath the repository's
`data/` folder before running `preprocessing.ipynb`:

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
The preprocessing notebook selects files by their `YYYYMMDD` filename prefix and ignores nested
hourly download caches. Data must cover 2024-10-30 through 2026-09-30 inclusive.

Each file must provide these columns (other API columns are ignored):

```text
id, dateTimeUtc, cnecName, cnecType, tso, cneName, cneEic, shadowPrice
```

Rows must be unique by timestamp and ID. Overlapping daily files are rejected.
Null shadow prices are counted as unknown, not converted to observed zeros.

Download the official [Nordic RCC declassification archive](https://nordic-rcc.net/wp-content/uploads/2026/05/Declassification-Keys.zip)
as `jao/declassification.zip`. It must contain `All_keys_05_2026.csv` with
`PseudoKeyValue` and `OriginalValue`. The notebook reverses pseudonyms to originals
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

## Outputs

`preprocessing.ipynb` creates `processed/` and its four CSV tables. These are
shared using Git LFS; local reruns replace their contents and may appear as Git
changes. The root README explains their purpose and missing-value policies.
Use the same source inputs and dependencies when reproducing the example results.
