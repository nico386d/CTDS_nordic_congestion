"""Step 5: hourly table of inputs known before the day-ahead auction.
Run from the project: python mothods/inputs/inputs.py --forecast-dir PATH

Writes data/processed/inputs.csv and README.md beside this script. Forecasts come from the ENTSO-E day-ahead files
(load_forecast/ and wind_solar_forecast/, one CSV per zone), RAM from data/processed/ram.csv, reservoirs from
environment.csv and the step 7 groups from the answer key."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from main import DATA, OUTPUT, ZONES, hourly

ANSWER_KEY = HERE.parent / "answer_key"
FORECASTS = DATA / "entsoe"
YEAR1 = ("2024-10-30", "2025-10-01")  # UTC, end exclusive
RESERVOIR_LAG = pd.Timedelta(days=7)
LOCAL_TIME = "Europe/Stockholm"  # Calendar features use Nordic local time (CET/CEST).
# NO2 wind is onshore only for the whole period, so the series means the same thing in both years: its offshore
# forecast isn't published before 9 Sep 2025 and never exceeds 5.6 MW.
ONSHORE_ONLY = {"NO2"}


def in_window(index, window):
    start, end = (pd.Timestamp(day, tz="UTC") for day in window)
    return (index >= start) & (index < end)


def read_forecast(path):
    frame = pd.read_csv(path, index_col="timestamp")
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame = frame.sort_index().apply(pd.to_numeric, errors="raise")
    if frame.index.has_duplicates:
        raise ValueError(f"{path}: duplicate timestamps")
    return frame


def zone_forecasts(load, wind_solar, hours, onshore_only=False):
    """Hourly load, wind (onshore plus offshore, or onshore only if asked), solar and residual load. An hour needs complete
    observations, and wind needs every wind column it uses, so a missing part leaves the hour missing rather than smaller."""
    load_columns = [column for column in load if "load" in column.lower()]
    if len(load_columns) != 1:
        raise ValueError(f"Expected one load column, found {list(load.columns)}")
    parts = {}
    for kind in ["wind", "solar"]:
        columns = [column for column in wind_solar if kind in column.lower()]
        if kind == "wind" and onshore_only:
            columns = [column for column in columns if "onshore" in column.lower()]
        parts[kind] = wind_solar[columns].sum(axis=1, min_count=len(columns)) if columns else pd.Series(np.nan, index=wind_solar.index)
    native = pd.DataFrame(parts)
    result = pd.DataFrame({"load": hourly(load[load_columns], hours).iloc[:, 0]})
    result = result.join(hourly(native, hours))
    result["residual"] = result["load"] - result["wind"] - result["solar"]
    return result


def forecast_features(forecast_dir, hours, zones=ZONES):
    forecast_dir = Path(forecast_dir)
    columns = {}
    for zone in zones:
        frame = zone_forecasts(read_forecast(forecast_dir / "load_forecast" / f"{zone}.csv"),
                               read_forecast(forecast_dir / "wind_solar_forecast" / f"{zone}.csv"), hours, onshore_only=zone in ONSHORE_ONLY)
        for kind in frame:
            columns[f"{kind}_fc_{zone}"] = frame[kind]
    return pd.DataFrame(columns, index=hours)


def reservoir_features(environment, hours, lag=RESERVOIR_LAG):
    """Reservoir columns shifted so each hour only sees values at least a week old."""
    columns = [column for column in environment if column.startswith("reservoir_")]
    lagged = environment[columns].shift(freq=lag).reindex(hours)
    return lagged.rename(columns=lambda column: f"{column}_lag7d")


def calendar_features(hours, zone=LOCAL_TIME):
    local = hours.tz_convert(zone)
    return pd.DataFrame({"hour_local": local.hour, "weekday_local": local.dayofweek, "month_local": local.month}, index=hours)


def ram_features(ram, groups, hours, year1=YEAR1):
    """Hourly RAM of each element divided by its year 1 median hourly RAM, and per group the lowest of those ratios.
    An element whose year 1 median is missing or not positive has no ratio."""
    elements = [element for members in groups.values() for element in members]
    hourly_ram = hourly(ram[elements], hours)
    medians = hourly_ram.loc[in_window(hourly_ram.index, year1)].median()
    ratios = hourly_ram / medians.where(medians > 0)
    features = ratios.rename(columns=lambda element: f"ram_ratio_{element}")
    for group, members in groups.items():
        features[f"ram_min_ratio_group_{group}"] = ratios[members].min(axis=1)  # Over the members with a value; missing if none.
    return features, medians.rename("year1_median_ram")


def step7_elements(answer_key=ANSWER_KEY):
    groups = pd.read_csv(answer_key / "thresholds_y1.csv", dtype={"group": str})
    elements = pd.read_csv(answer_key / "element_thresholds_y1.csv", dtype={"group": str})
    chosen = groups.loc[groups.step7_group, "group"].tolist()
    qualifying = elements.loc[elements.qualifies & elements.group.isin(chosen)]
    return {group: sorted(qualifying.loc[qualifying.group.eq(group), "element_id"]) for group in chosen}


def forecast_errors(features, environment, zones=ZONES):
    """Forecast minus actual per zone, for the README only. Actuals never enter inputs.csv."""
    rows = []
    for zone in zones:
        for kind in ["load", "wind", "solar"]:
            forecast, actual = features.get(f"{kind}_fc_{zone}"), environment.get(f"{kind}_{zone}")
            if forecast is None or actual is None:
                continue
            both = pd.concat({"forecast": forecast, "actual": actual}, axis=1).dropna()
            error = both.forecast - both.actual
            varies = len(both) > 1 and both.forecast.std() > 0 and both.actual.std() > 0
            rows.append({"zone": zone, "kind": kind, "hours": len(both), "mean_abs_error": error.abs().mean(), "bias": error.mean(),
                         "correlation": both.forecast.corr(both.actual) if varies else np.nan})
    return pd.DataFrame(rows)


README = """# Inputs known before the auction (step 5)

Run from the project folder, pointing at the folder that holds `load_forecast/` and `wind_solar_forecast/`:

```powershell
.\\.venv\\Scripts\\python.exe mothods\\inputs\\inputs.py --forecast-dir "PATH\\TO\\forecasts"
```

It writes `data/processed/inputs.csv`: one row per hour of the timeline, UTC. This file is generated by the script.

## Columns

| Columns | Source and rule |
| --- | --- |
| `load_fc_<zone>`, `wind_fc_<zone>`, `solar_fc_<zone>` | ENTSO-E day-ahead forecasts for the 12 Nordic zones, MW. Wind is onshore plus offshore and counts only when every wind column is present. NO2 wind is onshore only for the whole period, so the series means the same thing in both years. Its offshore forecast isn't published before 9 Sep 2025 and never exceeds 5.6 MW |
| `residual_fc_<zone>` | Load minus wind minus solar forecast; missing if any part is missing |
| `reservoir_NO_lag7d`, `reservoir_SE_lag7d` | Reservoir storage from `environment.csv`, shifted by 7 days so each hour only sees values at least a week old |
| `hour_local`, `weekday_local`, `month_local` | Calendar in Nordic local time (CET/CEST); weekday 0 is Monday |
| `ram_ratio_<element>` | Hourly RAM of each qualifying element in the {n_groups} step 7 groups, divided by its year 1 median hourly RAM ({n_elements} elements) |
| `ram_min_ratio_group_<group>` | Per step 7 group, the lowest of its elements' ratios in that hour, over the elements with a value |

Hourly values are means over the hour and need complete observations, the same rule `main.py` uses: a missing quarter-hour
leaves the whole hour missing. Missing data stays missing; nothing is filled. RAM medians use year 1 (2024-10-30 to
2025-09-30) only.

## Timing and leakage

- **The forecast files don't record when each forecast was published.** ENTSO-E's deadline for the day-ahead wind and
  solar forecast is 18:00 Brussels time on D-1, after the noon auction, so these columns are a proxy for what was known.
  The load forecast's deadline is before the auction, but its publication time isn't recorded either.
- Reservoir data is weekly and published with a delay. The 7-day shift assumes publication within a week of the
  timestamp; if publication is later, a longer lag is needed.
- RAM is published in the flow-based domain before the auction.
- The forecast error check below compares forecasts with actuals from `environment.csv`. Actuals are used only for that
  check, never in `inputs.csv`.

## Checks

```text
{checks}
```

### Missing share per zone

| Zone | Load | Wind | Solar | Residual |
| --- | --- | --- | --- | --- |
{zone_missing}

### Missing share, other columns

{other_missing}

### RAM ratio columns, missing share

| Group | Elements | Group minimum missing | Element columns missing (lowest to highest) |
| --- | --- | --- | --- |
{ram_missing}

Elements whose year 1 median RAM is missing or not positive, so they have no ratio: {no_median}

### Forecast error against actuals (descriptive only)

Forecast minus actual, MW, over hours where both exist. Correlation is blank when either series never varies.

| Zone | Kind | Hours | Mean absolute error | Bias | Correlation |
| --- | --- | --- | --- | --- | --- |
{errors}

No overlapping actuals in `environment.csv`, so no error: {no_actuals}
"""


def build(forecast_dir, output=OUTPUT / "inputs.csv", processed=OUTPUT, answer_key=ANSWER_KEY, readme=HERE / "README.md"):
    processed = Path(processed)
    duration = pd.read_csv(processed / "intervals.csv", index_col="timestamp", parse_dates=["timestamp"]).duration_hours
    hours = duration.resample("h").sum().index
    environment = pd.read_csv(processed / "environment.csv", index_col="timestamp", parse_dates=["timestamp"])
    groups = step7_elements(answer_key)
    elements = [element for members in groups.values() for element in members]
    ram = pd.read_csv(processed / "ram.csv", index_col="timestamp", parse_dates=["timestamp"], usecols=["timestamp"] + elements)

    forecasts = forecast_features(forecast_dir, hours)
    ram_columns, medians = ram_features(ram, groups, hours)
    inputs = pd.concat([forecasts, reservoir_features(environment, hours), calendar_features(hours), ram_columns], axis=1)
    inputs.index.name = "timestamp"
    inputs.to_csv(output)

    saved = pd.read_csv(output, index_col="timestamp", parse_dates=["timestamp"])
    steps = saved.index.to_series().diff().dropna()
    missing = saved.isna().mean()
    checks = [f"rows: {len(saved):,}; duplicates: {int(saved.index.has_duplicates)}; gaps: {int(steps.ne(pd.Timedelta(hours=1)).sum())}; "
              f"matches the timeline: {saved.index.as_unit(hours.unit).equals(hours)}; columns: {saved.shape[1]}",
              f"first hour {saved.index.min()}, last hour {saved.index.max()}",
              f"step 7 groups: {', '.join(groups)}; qualifying elements: {len(elements)}"]
    zone_missing = "\n".join(f"| {zone} | " + " | ".join(f"{missing[f'{kind}_fc_{zone}']:.1%}" for kind in ["load", "wind", "solar", "residual"]) + " |"
                             for zone in ZONES)
    other = [column for column in saved if column.startswith(("reservoir_", "hour_", "weekday_", "month_"))]
    other_missing = "\n".join(f"- `{column}`: {missing[column]:.1%}" for column in other)
    ram_missing = "\n".join(
        f"| {group} | {len(members)} | {missing[f'ram_min_ratio_group_{group}']:.1%} | "
        + ", ".join(f"{missing[f'ram_ratio_{element}']:.1%}" for element in sorted(members, key=lambda e: missing[f'ram_ratio_{e}'])) + " |"
        for group, members in groups.items())
    no_median = ", ".join(f"`{element}`" for element in medians.index[~(medians > 0)]) or "none"
    errors = forecast_errors(forecasts, environment)
    with_actuals = errors.loc[errors.hours.gt(0)]
    error_rows = "\n".join(f"| {row.zone} | {row.kind} | {row.hours:,} | {row.mean_abs_error:,.0f} | {row.bias:+,.0f} | "
                           f"{'' if pd.isna(row.correlation) else format(row.correlation, '.3f')} |" for row in with_actuals.itertuples())
    no_actuals = ", ".join(f"{row.zone} {row.kind}" for row in errors.loc[errors.hours.eq(0)].itertuples()) or "none"
    text = README.format(n_groups=len(groups), n_elements=len(elements), checks="\n".join(checks), zone_missing=zone_missing,
                         other_missing=other_missing, ram_missing=ram_missing, no_median=no_median, errors=error_rows, no_actuals=no_actuals)
    Path(readme).write_text(text, encoding="utf-8")
    print("\n".join(checks), flush=True)
    return {"inputs": saved, "missing": missing, "errors": errors, "medians": medians, "groups": groups}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build the hourly table of inputs known before the day-ahead auction.")
    parser.add_argument("--forecast-dir", type=Path, default=FORECASTS, help="folder with load_forecast/ and wind_solar_forecast/")
    parser.add_argument("--output", type=Path, default=OUTPUT / "inputs.csv")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    build(args.forecast_dir, args.output)
