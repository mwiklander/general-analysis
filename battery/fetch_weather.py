"""Fetch hourly outdoor temperature (Open-Meteo archive) to shape the household load.

Usage: python fetch_weather.py [lat] [lon]   (defaults: Stockholm)
"""
import json
import sys
import ssl
import urllib.request

import certifi
from pathlib import Path

import pandas as pd

SSL_CTX = ssl.create_default_context(cafile=certifi.where())

lat = float(sys.argv[1]) if len(sys.argv) > 1 else 59.33
lon = float(sys.argv[2]) if len(sys.argv) > 2 else 18.07
url = (
    "https://archive-api.open-meteo.com/v1/archive?"
    f"latitude={lat}&longitude={lon}&start_date=2025-11-29&end_date=2026-12-01"
    "&hourly=temperature_2m&timezone=UTC"
)
req = urllib.request.Request(url, headers={"User-Agent": "price-analysis-script"})
with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as r:
    j = json.loads(r.read())
df = pd.DataFrame({"time": pd.to_datetime(j["hourly"]["time"], utc=True),
                   "temp_c": j["hourly"]["temperature_2m"]})
out = Path(__file__).parent / "data" / "temperature.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(len(df), df.temp_c.isna().sum(), "missing", df.time.min(), df.time.max())
