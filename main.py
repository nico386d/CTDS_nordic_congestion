"""Prepare the project's JAO and ENTSO-E data. Run: python main.py"""
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = DATA / "processed"
START = pd.Timestamp("2024-10-30", tz="UTC")
END = pd.Timestamp("2026-10-01", tz="UTC")  # exclusive
BINDING_THRESHOLD = 1e-6  # Ignore numerical shadow-price noise in physical binding only.
ZONES = ["DK1", "DK2", "FI", "NO1", "NO2", "NO3", "NO4", "NO5", "SE1", "SE2", "SE3", "SE4"]
JAO_COLUMNS = [
    "timestamp", "shadowPrice", "element_id", "cneName", "tso",
    "substationFrom", "substationTo", "mrId", "cnecName", "cnecType",
    "contName", "is_physical",
] + [f"ptdf_{zone}" for zone in ZONES]


def read_entsoe(path):
    """Keep native timestamps and missing values; reject conflicting duplicates."""
    df = pd.read_parquet(path).sort_index()
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"{path}: expected a datetime index")
    df.index = pd.to_datetime(df.index, utc=True)
    repeated = df.loc[df.index.duplicated(keep=False)]
    if not repeated.empty and repeated.groupby(level=0).nunique(dropna=False).gt(1).any().any():
        raise ValueError(f"{path}: conflicting duplicate observations")
    df = df.loc[~df.index.duplicated()].apply(pd.to_numeric, errors="raise")
    df.index.name = "timestamp"
    return df.loc[(df.index >= START - pd.Timedelta(days=7)) & (df.index < END)]


def hourly(df, hours):
    """Average complete hours only; never interpolate missing observations."""
    cadence = df.index.to_series().diff().dt.total_seconds().rolling(9, center=True, min_periods=1).median()
    expected = cadence.le(1800).map({True: 4, False: 1}).resample("h").max()
    complete = df.resample("h").count().ge(expected, axis=0)
    return df.resample("h").mean().where(complete).reindex(hours)


def prepare_entsoe(data, output):
    prices, environment = {}, {}
    hours = pd.date_range(START, END, freq="h", inclusive="left", name="timestamp")
    for zone in ZONES:
        price = read_entsoe(data / "entsoe/prices" / f"{zone}.parquet")
        prices[zone] = price.iloc[:, 0].loc[START:END]
        load = read_entsoe(data / "entsoe/load" / f"{zone}.parquet")
        environment[f"load_{zone}"] = hourly(load, hours).iloc[:, 0]
        generation = hourly(read_entsoe(data / "entsoe/wind_solar" / f"{zone}.parquet"), hours)
        for kind in ["wind", "solar"]:
            columns = [c for c in generation if kind in str(c).lower() and "consumption" not in str(c).lower()]
            # Unreported generation types are unknown, rather than assumed zero.
            environment[f"{kind}_{zone}"] = (
                generation[columns].sum(axis=1, min_count=len(columns)) if columns else pd.Series(index=hours, dtype=float)
            )
    for area in ["NO", "SE"]:
        storage = read_entsoe(data / "entsoe/reservoirs" / f"{area}.parquet").iloc[:, 0]
        environment[f"reservoir_{area}"] = storage.reindex(hours, method="ffill", tolerance=pd.Timedelta(days=7))
    prices = pd.DataFrame(prices).rename_axis("timestamp")
    prices.to_csv(output / "prices.csv")
    pd.DataFrame(environment, index=hours).to_csv(output / "environment.csv")
    return prices


def fix_encoding(value):
    """Undo UTF-8 text that was decoded with the wrong codec (an 'O' with two dots stored as two junk characters).
    Text that is already correct is returned unchanged."""
    if not isinstance(value, str):
        return value
    for codec in ("cp1252", "latin-1"):
        try:
            repaired = value.encode(codec).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if repaired != value:
            return repaired
    return value


def physical_rows(df):
    monitoring = df.cnecName.fillna("").str.match(r"(?i)^(Border_|Netposition_)")
    monitoring |= df.cneName.fillna("").str.match(r"(?i)^(Border_|Netposition_)")
    return df.cnecType.eq("BRANCH") & ~monitoring


def build_binding_matrix(jao, timeline, threshold=BINDING_THRESHOLD):
    physical = jao.loc[jao.is_physical & jao.shadowPrice.abs().gt(threshold)]
    if physical.empty:
        return pd.DataFrame(index=timeline, dtype=bool)
    return pd.crosstab(physical.timestamp, physical.element_id).gt(0).reindex(timeline, fill_value=False)


def daily_coverage(intervals):
    """Summarize every observed interval, including zero-binding intervals."""
    daily = intervals.reset_index()
    dates = daily.timestamp.dt.strftime("%Y-%m-%d").rename("source_date")
    return daily.groupby(dates).agg(
        timestamps=("timestamp", "size"),
        first_timestamp=("timestamp", "min"),
        last_timestamp=("timestamp", "max"),
        median_binding_elements=("binding_elements", "median"),
    )


def prepare_jao(data, output):
    # Daily files only: the nested _hourly folder contains duplicate downloads.
    files = sorted(p for p in (data / "jao/shadow_price").glob("*.parquet")
                   if START.strftime("%Y%m%d") <= p.name[:8] < END.strftime("%Y%m%d"))
    if not files:
        raise FileNotFoundError("No daily JAO parquet files")
    frames, intervals = [], []
    for i, path in enumerate(files, 1):
        df = pd.read_parquet(path)
        keep = ["id", "dateTimeUtc", "mrId", "cnecName", "cnecType", "tso", "cneName", "cneEic",
                "substationFrom", "substationTo", "contName", "shadowPrice"]
        df = df[keep + [f"ptdf_{zone}" for zone in ZONES]].drop_duplicates()
        # UTC was checked against ENTSO-E by reconstructing prices across seasons.
        df = df.rename(columns={"dateTimeUtc": "timestamp"})
        df["timestamp"] = pd.to_datetime(df.timestamp, utc=True, errors="raise")
        df = df.loc[df.timestamp.ge(START) & df.timestamp.lt(END)]
        if df.duplicated(["timestamp", "id"]).any():
            raise ValueError(f"{path}: conflicting duplicate JAO IDs")
        df["shadowPrice"] = pd.to_numeric(df.shadowPrice, errors="raise")
        stats = df.groupby("timestamp").size().rename("rows").to_frame()
        stats["missing_shadow_prices"] = df.shadowPrice.isna().groupby(df.timestamp).sum()
        intervals.append(stats)
        # Allocation constraints and negative shadow prices are needed for price reconstruction.
        frames.append(df.loc[df.shadowPrice.notna() & df.shadowPrice.ne(0)])
        if i % 50 == 0 or i == len(files):
            print(f"JAO: {i}/{len(files)} daily files", flush=True)

    timeline = pd.concat(intervals).sort_index()
    if timeline.index.duplicated().any():
        raise ValueError("Daily JAO files overlap; resolve duplicate intervals first")
    jao = pd.concat(frames, ignore_index=True)
    # Official Nordic RCC archive: pseudonym -> original. Check that inversion is unambiguous.
    with ZipFile(data / "jao/declassification.zip") as archive:
        with archive.open("All_keys_05_2026.csv") as file:
            mapping = pd.read_csv(file, usecols=["PseudoKeyValue", "OriginalValue"]).dropna().drop_duplicates()
    if mapping.PseudoKeyValue.duplicated().any():
        raise ValueError("Mapping needs a delivery-day-specific join")
    lookup = mapping.set_index("PseudoKeyValue").OriginalValue
    for column in ["cnecName", "cneName", "contName"]:
        values = jao[column].astype("string")
        jao[column] = values.map(lookup).fillna(values).map(lambda v: fix_encoding(unquote(v)) if isinstance(v, str) else v)
    jao["is_physical"] = physical_rows(jao)
    element = jao.cneName.replace("", pd.NA).fillna(jao.cneEic.replace("", pd.NA)).fillna(jao.cnecName)
    jao["element_id"] = jao.tso.fillna("UNSPECIFIED") + "|" + element
    jao[JAO_COLUMNS].to_csv(output / "jao.csv", index=False)
    matrix = build_binding_matrix(jao, timeline.index)
    matrix.to_csv(output / "binding_matrix.csv")
    timeline["binding_elements"] = matrix.sum(axis=1)
    duration = timeline.index.to_series().shift(-1).sub(timeline.index.to_series()).dt.total_seconds() / 3600
    duration.iloc[-1] = timeline.index.to_series().diff().dt.total_seconds().tail(9).median() / 3600
    if not duration.isin([0.25, 1.0]).all():
        raise ValueError("Unexpected JAO gaps or resolution")
    timeline["duration_hours"] = duration
    timeline.to_csv(output / "intervals.csv")
    daily_coverage(timeline).to_csv(output / "daily_coverage.csv", date_format="%Y-%m-%dT%H:%M:%SZ")
    return jao, timeline


def preprocess(data=DATA, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    prices = prepare_entsoe(data, output)
    jao, intervals = prepare_jao(data, output)
    if not prices.index.equals(intervals.index) or prices.isna().any().any():
        raise ValueError("JAO and 12-zone price timelines do not match")
    terms = pd.DataFrame({z: -(jao[f"ptdf_{z}"] * jao.shadowPrice).groupby(jao.timestamp).sum()
                          for z in ZONES}).reindex(prices.index, fill_value=0)
    difference = prices - terms
    residual = difference.sub(difference.mean(axis=1), axis=0)
    rmse = residual.pow(2).mean(axis=1).pow(0.5)
    print(f"Saved six tables to {output}")
    print(f"{len(intervals):,} intervals; {len(jao):,} nonzero JAO rows")
    print(f"Median binding elements: {intervals.binding_elements.median():g}")
    print(f"Price reconstruction RMSE: median {rmse.median():.3f}, 95th percentile {rmse.quantile(.95):.3f} EUR/MWh")


if __name__ == "__main__":
    preprocess()
