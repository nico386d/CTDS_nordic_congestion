"""RAM timing spot check for step 7: is the RAM in our raw JAO files the RAM that JAO published before the auction?
Run from the project: python -I mothods/predict/ram_spot_check.py --raw-dir <JAO shadow_price parquet folder> [--cache-dir <folder>]

For three delivery days, fetches the final flow-based domain from JAO's Nordic publication tool (the "Flowbased Domain"
page, API endpoint finalComputation) and compares RAM per CNEC and market time unit with the raw Shadow Price & Flow_FB
files, joining on dateTimeUtc and mrId. Writes ram_spot_check.csv beside this script. Downloaded pages are kept only in
--cache-dir, never in the repository."""
from pathlib import Path
import argparse
import json
import time
import urllib.parse
import urllib.request

import pandas as pd

HERE = Path(__file__).resolve().parent
API = "https://publicationtool.jao.eu/nordic/api/data/finalComputation"
DAYS = ["2025-01-14", "2025-09-25", "2026-02-20"]  # Delivery days in market time (Europe/Stockholm)
PAGE = 10_000  # Rows per request; JAO returned server errors for 50,000-row pages far into a day.
TOLERANCE = .5  # MW; RAM is published in whole MW.
MARKET = "Europe/Stockholm"
HANDBOOK = ("JAO's Nordic publication handbook (version 1.8.1, 2 July 2026) states no clock time for the Flowbased Domain "
            "page. It says the final flow-based domain is published in the morning process for the day-ahead market, and "
            "that the Shadow Price & Flow_FB page holds a replica of that domain's parameters plus the shadow price and "
            "Flow_FB. The times below are the lastModifiedOn stamps JAO's API returns for the final domain, in UTC.")


def delivery_window(day):
    start = pd.Timestamp(day, tz=MARKET)
    return start.tz_convert("UTC"), (start + pd.Timedelta(days=1)).tz_convert("UTC")


def fetch_page(day, skip, cache):
    path = cache / f"final_{day.replace('-', '')}_{skip}_{PAGE}.json" if cache else None
    if path and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    start, end = delivery_window(day)
    query = urllib.parse.urlencode({"FromUtc": start.strftime("%Y-%m-%dT%H:%M:%S.000Z"), "ToUtc": end.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                                    "Skip": skip, "Take": PAGE})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "course-project-check"}), timeout=300) as response:
                text = response.read().decode("utf-8")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(10)
    if path:
        path.write_text(text, encoding="utf-8")
    return json.loads(text)


def fetch_final(day, cache=None):
    rows, skip, total = [], 0, None
    while total is None or skip < total:
        payload = fetch_page(day, skip, cache)
        total = payload["totalRowsWithFilter"]
        rows += payload["data"]
        skip += PAGE
    final = pd.DataFrame(rows)[["dateTimeUtc", "mrId", "ram", "lastModifiedOn"]]
    if len(final) != total:
        raise ValueError(f"{day}: expected {total} rows from JAO, got {len(final)}")
    return final


def read_raw(raw_dir, day):
    start, end = delivery_window(day)
    names = {f"{date:%Y%m%d}" for date in pd.date_range(start.normalize(), end.normalize(), freq="D")}  # Files hold UTC days.
    frames = [pd.read_parquet(path, columns=["dateTimeUtc", "mrId", "ram"]) for path in sorted(Path(raw_dir).glob("*.parquet")) if path.name[:8] in names]
    raw = pd.concat(frames, ignore_index=True)
    stamps = pd.to_datetime(raw.dateTimeUtc, utc=True)
    return raw.loc[(stamps >= start) & (stamps < end)].assign(dateTimeUtc=stamps)


def compare_ram(raw, final, tolerance=TOLERANCE):
    """Share of raw rows found in the final domain (same market time unit and mrId), and the share of those with equal RAM."""
    final = final.assign(dateTimeUtc=pd.to_datetime(final.dateTimeUtc, utc=True))
    raw = raw.assign(dateTimeUtc=pd.to_datetime(raw.dateTimeUtc, utc=True))
    merged = raw.merge(final[["dateTimeUtc", "mrId", "ram"]], on=["dateTimeUtc", "mrId"], how="left", suffixes=("_raw", "_final"),
                       validate="one_to_one")
    matched = merged.loc[merged.ram_final.notna() & merged.ram_raw.notna()]
    diff = (matched.ram_raw - matched.ram_final).abs()
    in_raw = final.merge(raw[["dateTimeUtc", "mrId"]], on=["dateTimeUtc", "mrId"], how="inner")
    return {"raw_rows": len(raw), "final_rows": len(final), "share_raw_matched": merged.ram_final.notna().mean(),
            "share_final_matched": len(in_raw) / max(len(final), 1), "share_ram_equal": diff.le(tolerance).mean() if len(matched) else float("nan"),
            "max_abs_ram_diff": diff.max() if len(matched) else float("nan")}


def auction_time(day):
    """12:00 market time on the day before delivery, in UTC."""
    return (pd.Timestamp(day, tz=MARKET) - pd.Timedelta(days=1) + pd.Timedelta(hours=12)).tz_convert("UTC")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "ram_spot_check.csv")
    args = parser.parse_args(argv)
    if args.cache_dir:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for day in DAYS:
        final = fetch_final(day, args.cache_dir)
        modified = pd.to_datetime(final.lastModifiedOn, utc=True, format="mixed")
        deadline = auction_time(day)
        rows.append({"delivery_day": day, **compare_ram(read_raw(args.raw_dir, day), final),
                     "final_first_modified_utc": f"{modified.min():%Y-%m-%d %H:%M}", "final_last_modified_utc": f"{modified.max():%Y-%m-%d %H:%M}",
                     "auction_utc": f"{deadline:%Y-%m-%d %H:%M}", "final_before_auction": bool(modified.max() < deadline)})
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    ok = table.share_raw_matched.min() >= .999 and table.share_ram_equal.min() >= .999 and table.final_before_auction.all()
    conclusion = ("On all three days, every raw row was found in the final domain, RAM was equal, and the final domain was last "
                  "modified before the noon auction. So on these days the RAM used in feature set B was public before the auction. "
                  "Three days are a spot check, not proof for every day of both years.") if ok else (
                  "The raw RAM does not fully match the pre-auction final domain on these days (see the table), so feature set B "
                  "may use RAM that was not public before the auction. The caveat stays.")
    table.assign(note=HANDBOOK, conclusion=conclusion).to_csv(args.output, index=False)
    print(conclusion)


if __name__ == "__main__":
    main()
