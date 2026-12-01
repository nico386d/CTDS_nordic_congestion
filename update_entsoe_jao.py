r"""Download Nordic day-ahead forecasts and retain JAO BRANCH RAM records.

Run from the project environment:
    .\.venv\Scripts\python.exe update_entsoe_jao.py

The script skips completed outputs so it can be rerun after interruption.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
START = pd.Timestamp("2024-10-30", tz="UTC")
END = pd.Timestamp("2026-10-01", tz="UTC")
CHUNK_DAYS = 30
ZONES = {
    "DK1": "DK_1", "DK2": "DK_2", "FI": "FI",
    "NO1": "NO_1", "NO2": "NO_2", "NO3": "NO_3", "NO4": "NO_4", "NO5": "NO_5",
    "SE1": "SE_1", "SE2": "SE_2", "SE3": "SE_3", "SE4": "SE_4",
}
RAM_COLUMNS = [
    "timestamp", "id", "mrId", "cnecName", "tso", "substationFrom",
    "substationTo", "biddingZoneFrom", "biddingZoneTo", "ram", "shadowPrice",
]


def windows(start: pd.Timestamp, end: pd.Timestamp):
    current = start
    while current < end:
        following = min(current + pd.Timedelta(days=CHUNK_DAYS), end)
        yield current, following
        current = following


def flatten(result: pd.Series | pd.DataFrame) -> pd.DataFrame:
    frame = result.to_frame(name=result.name or "value") if isinstance(result, pd.Series) else result.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [
            " | ".join(str(part) for part in column if str(part) not in ("", "None", "nan"))
            for column in frame.columns
        ]
    else:
        frame.columns = [str(column) for column in frame.columns]
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame


def progress(done: int, total: int, label: str, started: float) -> None:
    elapsed = time.monotonic() - started
    remaining = int(elapsed * (total - done) / done) if done else 0
    bar_width = 24
    filled = round(bar_width * done / total)
    bar = "#" * filled + "-" * (bar_width - filled)
    eta = f"{remaining // 3600:02}:{remaining // 60 % 60:02}:{remaining % 60:02}"
    print(f"[{bar}] {done}/{total} ({done / total:.1%}) ETA {eta} | {label}", flush=True)


def request_forecast(query, code: str, start: pd.Timestamp, end: pd.Timestamp, label: str):
    retry_statuses = (429, 500, 502, 503, 504, 599)
    for attempt in range(3):
        try:
            return query(code, start=start, end=end, process_type="A01")
        except NoMatchingDataError:
            return None
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 401:
                raise RuntimeError("ENTSO-E authentication failed; update ENTSOE_API_KEY in .env") from None
            if status in retry_statuses and attempt < 2:
                print(f"{label} {start:%Y-%m-%d}: HTTP {status}; retry {attempt + 1}/2", flush=True)
                time.sleep(2 ** (attempt + 1))
                continue
            if status in (500, 502, 503, 504, 599) and end - start > pd.Timedelta(days=1):
                middle = start + pd.Timedelta(days=max(1, (end - start).days // 2))
                print(f"{label} {start:%Y-%m-%d}/{end:%Y-%m-%d}: splitting after HTTP {status}", flush=True)
                halves = [
                    request_forecast(query, code, lower, upper, label)
                    for lower, upper in ((start, middle), (middle, end))
                ]
                frames = [flatten(result) for result in halves if result is not None and len(result)]
                return pd.concat(frames) if frames else None
            raise RuntimeError(
                f"{label} failed for {start:%Y-%m-%d} to {end:%Y-%m-%d}: "
                f"HTTP {status or type(exc).__name__}"
            ) from None


def download_forecasts(force: bool) -> None:
    key = dotenv_values(ROOT / ".env").get("ENTSOE_API_KEY")
    if not key:
        raise RuntimeError("Set ENTSOE_API_KEY in the project .env")
    client = EntsoePandasClient(api_key=key)
    datasets = (
        ("load_forecast", client.query_load_forecast),
        ("wind_solar_forecast", client.query_wind_and_solar_forecast),
    )
    chunks = list(windows(START, END))
    total = len(datasets) * len(ZONES) * len(chunks)
    completed = 0
    started = time.monotonic()
    report = []
    status_path = DATA / "entsoe" / "forecast_download_status.csv"
    for dataset, query in datasets:
        folder = DATA / "entsoe" / dataset
        folder.mkdir(parents=True, exist_ok=True)
        for zone, code in ZONES.items():
            target = folder / f"{zone}.csv"
            if target.is_file() and target.stat().st_size > 0 and not force:
                completed += len(chunks)
                progress(completed, total, f"{dataset} {zone} cached", started)
                report.append({"dataset": dataset, "zone": zone, "status": "cached", "rows": "", "unavailable_windows": ""})
                continue
            chunk_folder = folder / "_chunks" / zone
            chunk_folder.mkdir(parents=True, exist_ok=True)
            pieces = []
            unavailable = []
            for lower, upper in chunks:
                chunk_path = chunk_folder / f"{lower:%Y%m%dT%H%M}_{upper:%Y%m%dT%H%M}.csv"
                if chunk_path.exists() and not force:
                    piece = pd.read_csv(chunk_path, index_col="timestamp")
                    if not piece.empty:
                        piece.index = pd.to_datetime(piece.index, utc=True)
                    status = "cached"
                else:
                    result = request_forecast(query, code, lower, upper, f"{dataset} {zone}")
                    if result is None or len(result) == 0:
                        piece = pd.DataFrame()
                    else:
                        piece = flatten(result)
                        piece = piece.loc[(piece.index >= lower) & (piece.index < upper)]
                    temporary_chunk = chunk_path.with_suffix(".csv.tmp")
                    if piece.empty:
                        temporary_chunk.write_text("timestamp\n", encoding="utf-8")
                    else:
                        piece.to_csv(temporary_chunk, index_label="timestamp")
                    temporary_chunk.replace(chunk_path)
                    status = "downloaded" if not piece.empty else "no data"
                    time.sleep(0.25)
                if piece.empty:
                    unavailable.append(f"{lower:%Y-%m-%d}/{upper:%Y-%m-%d}")
                else:
                    pieces.append(piece)
                completed += 1
                progress(completed, total, f"{dataset} {zone} {lower:%Y-%m-%d} {status}", started)
            if not pieces:
                report.append({"dataset": dataset, "zone": zone, "status": "no data", "rows": 0, "unavailable_windows": ";".join(unavailable)})
            else:
                frame = pd.concat(pieces).sort_index()
                frame = frame.loc[~frame.index.duplicated(keep="last")]
                frame.index.name = "timestamp"
                temporary = target.with_suffix(".csv.tmp")
                frame.to_csv(temporary, index_label="timestamp")
                temporary.replace(target)
                print(f"Saved {target}: {len(frame):,} rows; {len(unavailable)} unavailable windows", flush=True)
                report.append({"dataset": dataset, "zone": zone, "status": "downloaded", "rows": len(frame), "unavailable_windows": ";".join(unavailable)})
            pd.DataFrame(report).to_csv(status_path, index=False)


def export_jao_ram(force: bool) -> None:
    target = DATA / "jao" / "branch_ram.csv"
    temporary = target.with_suffix(".csv.tmp")
    if target.is_file() and target.stat().st_size > 0 and not force:
        print(f"JAO RAM: cached at {target}", flush=True)
        return
    if temporary.exists() and not force:
        print("JAO RAM export is already running or has an unfinished temporary file; use --force-jao to rebuild it.", flush=True)
        return
    temporary.unlink(missing_ok=True)

    intervals = pd.read_csv(DATA / "processed" / "intervals.csv", usecols=["timestamp"])
    valid_times = pd.DatetimeIndex(pd.to_datetime(intervals["timestamp"], utc=True))
    if not valid_times.is_unique:
        raise ValueError("Processed interval timestamps must be unique")
    first_day = (valid_times.min() - pd.Timedelta(days=1)).strftime("%Y%m%d")
    last_day = (valid_times.max() + pd.Timedelta(days=1)).strftime("%Y%m%d")
    source = DATA / "jao" / "shadow_price"
    files = sorted(path for path in source.glob("*.csv") if first_day <= path.name[:8] <= last_day)
    if not files:
        raise FileNotFoundError("No daily JAO shadow-price CSVs found")

    input_columns = ["dateTimeUtc", "cnecType", *RAM_COLUMNS[1:]]
    written = False
    rows = 0
    started = time.monotonic()
    for file_number, path in enumerate(files, 1):
        for chunk in pd.read_csv(path, usecols=input_columns, chunksize=150_000):
            branches = chunk.loc[chunk["cnecType"].eq("BRANCH")].copy()
            if branches.empty:
                continue
            branches["timestamp"] = pd.to_datetime(branches["dateTimeUtc"], utc=True, errors="coerce")
            branches = branches.loc[branches["timestamp"].isin(valid_times)]
            if branches.empty:
                continue
            branches[RAM_COLUMNS].to_csv(temporary, mode="a", header=not written, index=False)
            written = True
            rows += len(branches)
        if file_number % 10 == 0 or file_number == len(files):
            progress(file_number, len(files), f"JAO RAM {rows:,} BRANCH rows", started)
    if not written:
        raise RuntimeError("No JAO BRANCH rows matched the processed intervals")
    temporary.replace(target)
    print(f"JAO RAM: saved {rows:,} rows to {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts-only", action="store_true", help="Skip the JAO RAM export")
    parser.add_argument("--jao-only", action="store_true", help="Skip ENTSO-E forecast downloads")
    parser.add_argument("--force-forecasts", action="store_true", help="Re-download existing forecast CSVs")
    parser.add_argument("--force-jao", action="store_true", help="Rebuild the JAO RAM CSV")
    args = parser.parse_args()
    if args.forecasts_only and args.jao_only:
        parser.error("Choose only one of --forecasts-only and --jao-only")
    if not args.jao_only:
        download_forecasts(force=args.force_forecasts)
    if not args.forecasts_only:
        export_jao_ram(force=args.force_jao)


if __name__ == "__main__":
    main()
