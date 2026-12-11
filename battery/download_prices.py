"""Download 15-minute Nordpool day-ahead spot prices for Swedish price areas.

Source: elprisetjustnu.se public API (SEK/kWh, excl. VAT). Nordpool switched to
15-minute market time units on 2025-10-01, so data from that date on is native 15-min.

Usage: python download_prices.py [start YYYY-MM-DD] [end YYYY-MM-DD]
Writes data/prices_<AREA>.csv with columns time_start (UTC), sek_per_kwh.
"""
import json
import sys
import time
import ssl
import urllib.request

import certifi
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SSL_CTX = ssl.create_default_context(cafile=certifi.where())

AREAS = ["SE1", "SE2", "SE3", "SE4"]
URL = "https://www.elprisetjustnu.se/api/v1/prices/{y}/{m:02d}-{d:02d}_{area}.json"
DATA = Path(__file__).parent / "data"


def fetch_day(day: date, area: str) -> list[dict]:
    url = URL.format(y=day.year, m=day.month, d=day.day, area=area)
    req = urllib.request.Request(url, headers={"User-Agent": "price-analysis-script"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30, context=SSL_CTX) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                print(f"  failed {area} {day}: {e}")
                return []
            time.sleep(1 + attempt * 2)
    return []


def main():
    start = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2025, 12, 1)
    end = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date(2026, 11, 30)
    DATA.mkdir(exist_ok=True)
    for area in AREAS:
        out = DATA / f"prices_{area}.csv"
        rows = []
        d = start
        while d <= end:
            for p in fetch_day(d, area):
                rows.append((p["time_start"], p["SEK_per_kWh"]))
            d += timedelta(days=1)
        df = pd.DataFrame(rows, columns=["time_start", "sek_per_kwh"])
        df["time_start"] = pd.to_datetime(df["time_start"], utc=True)
        df = df.drop_duplicates("time_start").sort_values("time_start")
        df.to_csv(out, index=False)
        print(f"{area}: {len(df)} rows {df.time_start.min()} -> {df.time_start.max()}")


if __name__ == "__main__":
    main()
