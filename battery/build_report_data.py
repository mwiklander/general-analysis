"""Turn simulation output into the report's data files (JSON {rows, meta}).

Economics: installed price per kWh scenarios, 15-year life, 3 % discount rate,
savings fading 1.5 %/year with battery capacity.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "out"
REPORT = OUT / "report"
REPORT.mkdir(exist_ok=True)

LIFE_YEARS, DISCOUNT, FADE = 15, 0.03, 0.015
PRICES = {"p3500": 3500, "p5000": 5000, "p7000": 7000}  # installed SEK per kWh incl. VAT
PVF = sum((1 - FADE) ** (t - 1) / (1 + DISCOUNT) ** t for t in range(1, LIFE_YEARS + 1))


def code_meta(*names):
    return [{"label": n, "value": (HERE / n).read_text(), "type": "code", "lang": "python"} for n in names]


def write(name, rows, meta):
    (REPORT / name).write_text(json.dumps({"rows": rows, "meta": meta}, indent=1))


res = pd.read_csv(OUT / "results.csv")
res = res.sort_values(["area", "scenario", "capacity_kwh"])
rows = []
for (area, scen), g in res.groupby(["area", "scenario"]):
    prev_s, prev_c = 0.0, 0.0
    for _, r in g.iterrows():
        cap = int(r.capacity_kwh)
        row = {
            "area": area, "scenario": scen, "capacity_kwh": cap,
            "power_kw": round(float(r.power_kw), 1),
            "baseline_cost": int(round(r.baseline_cost)),
            "saving": int(round(r.saving)),
            "saving_pct": round(100 * r.saving / r.baseline_cost, 1),
            "marginal_saving_per_kwh": int(round((r.saving - prev_s) / (cap - prev_c))),
            "full_cycles": int(round(r.full_cycles)),
            "years_to_10000_cycles": round(10000 / r.full_cycles, 1),
            "exported_kwh": int(round(r.exported_kwh)),
            "breakeven_price_per_kwh": int(round(r.saving * PVF / cap, -1)),
        }
        for k, p in PRICES.items():
            cost = p * cap
            row[f"invest_{k}"] = cost
            row[f"payback_{k}"] = round(cost / r.saving, 1)
            row[f"npv_{k}"] = int(round(r.saving * PVF - cost))
        rows.append(row)
        prev_s, prev_c = r.saving, cap
write("sizes.json", rows, [
    {"label": "Economics", "value": f"Installed price per kWh: {list(PRICES.values())} SEK; life {LIFE_YEARS} y; "
                                    f"discount {DISCOUNT:.0%}; saving fade {FADE:.1%}/y; PV factor {PVF:.2f}"},
    {"label": "Input", "value": "out/results.csv from run_analysis.py (prices: elprisetjustnu.se, 2025-12-01..2026-11-30)"},
    *code_meta("build_report_data.py", "run_analysis.py", "model.py"),
])

# hourly profile of the 20 kWh SE3 battery
d = pd.read_csv(OUT / "dispatch_SE3_20kWh.csv", index_col=0)
d.index = pd.to_datetime(d.index, utc=True).tz_convert("Europe/Stockholm")
ndays = d.index.normalize().nunique()
h = d.index.hour
prof = pd.DataFrame({
    "charge_kwh": d.charge.groupby(h).sum() / ndays,
    "discharge_kwh": d.discharge.groupby(h).sum() / ndays,
    "load_kwh": d.load.groupby(h).sum() / ndays,
    "spot": d.spot.groupby(h).mean(),
})
write("hourly.json", [{"hour": int(i), **{k: round(float(v), 3) for k, v in r.items()}} for i, r in prof.iterrows()], [
    {"label": "What", "value": "SE3, 20 kWh / 10 kW battery, self-use + export: average kWh per day in each local hour, and average spot price (SEK/kWh excl. VAT)"},
    *code_meta("build_report_data.py"),
])

# monthly savings, SE3 self-use
m = pd.read_csv(OUT / "monthly.csv")
m = m[(m.area == "SE3") & (m.scenario == "self_use") & (m.capacity_kwh.isin([10, 20, 30]))]
names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
mrows = []
order = [12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
for mo in order:
    r = {"month": names[mo - 1] + (" 2025" if mo == 12 else " 2026"), "month_num": mo}
    for cap in [10, 20, 30]:
        r[f"saving_{cap}"] = int(round(m[(m.month == mo) & (m.capacity_kwh == cap)].saving.sum()))
    mrows.append(r)
write("monthly.json", mrows, [
    {"label": "What", "value": "SE3, self-use only: saving per month (SEK incl. VAT) for 10, 20 and 30 kWh"},
    *code_meta("build_report_data.py"),
])

# price-area summary
stats = json.loads((OUT / "stats.json").read_text())
arows = []
for a in ["SE1", "SE2", "SE3", "SE4"]:
    arows.append({"area": a, "mean_spot": round(stats[a]["mean_spot"], 3),
                  "mean_daily_spread": round(stats[a]["mean_daily_spread"], 3)})
write("areas.json", arows, [
    {"label": "What", "value": "Mean 15-min spot price and mean daily max-min spread, SEK/kWh excl. VAT, 2025-12-01..2026-11-30"},
    *code_meta("run_analysis.py"),
])
print("PVF", round(PVF, 2))
print(pd.DataFrame(rows).query("area=='SE3' and scenario=='self_use_export'")
      [["capacity_kwh", "saving", "marginal_saving_per_kwh", "breakeven_price_per_kwh", "payback_p3500", "npv_p3500", "npv_p5000", "npv_p7000", "years_to_10000_cycles"]].to_string())
