# Home battery savings analysis

Simulates a home battery (5–50 kWh) on a year of 15‑minute Nordpool spot prices
(Dec 2025 – Nov 2026, SE1–SE4) for a household using 25,000 kWh/year (~100 kWh/day in winter).

Reports:
- Savings by size: https://claude.ai/artifact/LpeNdHCUMrw4A7kduH2SSr
- How the saving happens (SE3, Swedish): https://claude.ai/artifact/YRejLPzCaBQkaQ2Qex3ukR

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install pandas numpy scipy highspy certifi
cd battery
../.venv/bin/python download_prices.py      # prices -> data/prices_SE*.csv
../.venv/bin/python fetch_weather.py        # temperatures -> data/temperature.csv
../.venv/bin/python run_analysis.py         # simulation sweep -> out/
../.venv/bin/python build_report_data.py    # economics + report data -> out/report/
../.venv/bin/python build_flow_report.py    # charge/use/price breakdown -> out/flow/
```

## Model

- `model.py`: tariff (spot + fees + energy tax + VAT; export at spot + nätnytta), battery
  (90 % usable, ~90 % round trip, 0.5 C capped at 12 kW), load built from actual hourly
  temperatures, and a rolling LP controller. The controller re‑plans daily at 13:00 using an
  imperfect load forecast.
- Scenarios: use at home only, use at home + export, perfect load forecast, wear cost sensitivity.
- Economics: 15‑year life, 3 % discount, 1.5 %/yr saving fade, installed price 3,500/5,000/7,000 SEK/kWh.
