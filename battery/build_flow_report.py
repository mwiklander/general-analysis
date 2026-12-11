"""Break down *how* the battery saves money: what it charges, when, at what price,
and what the stored energy would have cost if bought when it was used.

Runs the SE3 "use at home + sell surplus" simulation for 10/20/30 kWh and writes
JSON {rows, meta} files to out/flow/.

Per 15-min step (no solar):  saving = buy*L - (buy*import - sell*export)
  = buy*d_home + sell*d_export - buy*charge  (+ a tiny residual where the battery
  charges and discharges in the same step).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import Battery, Scenario, build_load, load_prices, simulate

HERE = Path(__file__).parent
OUT = HERE / "out" / "flow"
OUT.mkdir(parents=True, exist_ok=True)
AREA, SIZES, DAY_SIZE = "SE3", [10, 20, 30], 20
WINDOWS = [("Natt 22–06", lambda h: (h >= 22) | (h < 6)),
           ("Morgon 06–10", lambda h: (h >= 6) & (h < 10)),
           ("Mitt på dagen 10–16", lambda h: (h >= 10) & (h < 16)),
           ("Kväll 16–22", lambda h: (h >= 16) & (h < 22))]
MONTHS = ["jan", "feb", "mar", "apr", "maj", "jun", "jul", "aug", "sep", "okt", "nov", "dec"]


def wavg(v, w):
    return float((v * w).sum() / w.sum()) if w.sum() > 0 else None


def r(x, n=0):
    return None if x is None else (int(round(x)) if n == 0 else round(float(x), n))


prices = load_prices(AREA)
load = build_load(prices.index)
summary, windows, monthly = [], [], []
day_series = daily = None

for size in SIZES:
    res = simulate(prices, load, Battery(capacity_kwh=size), Scenario(allow_export=True), keep_series=True)
    s = res["series"]
    d_home = np.minimum(s.discharge, s.load)
    d_exp = s.discharge - d_home
    s = s.assign(d_home=d_home, d_exp=d_exp,
                 cost_charge=s.buy * s.charge, value_home=s.buy * d_home, value_exp=s.sell * d_exp,
                 base_cost=s.buy * s.load, bat_cost=s.buy * s["import"] - s.sell * s.export)
    s["saving"] = s.base_cost - s.bat_cost
    h = s.index.hour
    soc_change = float(s.soc.iloc[-1] - (0.05 * size))
    loss_kwh = float(s.charge.sum() * 0.95 - s.discharge.sum() / 0.95 - soc_change) + \
        float(s.charge.sum() * 0.05 + s.discharge.sum() * (1 / 0.95 - 1))
    avg_charge_buy = wavg(s.buy, s.charge)
    summary.append({
        "size_kwh": size,
        "consumption_kwh": r(s.load.sum()),
        "baseline_cost": r(s.base_cost.sum()),
        "avg_spot": r(s.spot.mean(), 3),
        "avg_spot_consumption_weighted": r(wavg(s.spot, s.load), 3),
        "avg_price_without_battery": r(s.base_cost.sum() / s.load.sum(), 3),
        "avg_price_with_battery": r(s.bat_cost.sum() / s.load.sum(), 3),
        "cost_with_battery": r(s.bat_cost.sum()),
        "charged_kwh": r(s.charge.sum()),
        "charge_cost": r(s.cost_charge.sum()),
        "avg_charge_spot": r(wavg(s.spot, s.charge), 3),
        "avg_charge_price": r(avg_charge_buy, 3),
        "discharged_kwh": r(s.discharge.sum()),
        "used_at_home_kwh": r(s.d_home.sum()),
        "value_at_home": r(s.value_home.sum()),
        "avg_use_spot": r(wavg(s.spot, s.d_home), 3),
        "avg_use_price": r(wavg(s.buy, s.d_home), 3),
        "exported_kwh": r(s.d_exp.sum()),
        "export_value": r(s.value_exp.sum()),
        "loss_kwh": r(loss_kwh),
        "loss_cost": r(loss_kwh * avg_charge_buy),
        "spread_gain": r(s.value_home.sum() + s.value_exp.sum() - s.cost_charge.sum() + loss_kwh * avg_charge_buy),
        "saving": r(s.saving.sum()),
        "residual": r(s.saving.sum() - (s.value_home.sum() + s.value_exp.sum() - s.cost_charge.sum())),
        "saving_per_kwh_delivered": r(s.saving.sum() / s.discharge.sum(), 3),
        "full_cycles": r(res["full_cycles"]),
        "share_charged_night_pct": r(100 * s.charge[(h >= 22) | (h < 6)].sum() / s.charge.sum(), 1),
    })
    for name, f in WINDOWS:
        m = f(h)
        w = s[m]
        windows.append({
            "size_kwh": size, "window": name,
            "charged_kwh": r(w.charge.sum()), "discharged_kwh": r(w.discharge.sum()),
            "used_at_home_kwh": r(w.d_home.sum()),
            "avg_spot_window": r(w.spot.mean(), 3),
            "avg_charge_spot": r(wavg(w.spot, w.charge), 3), "avg_charge_price": r(wavg(w.buy, w.charge), 3),
            "charge_cost": r(w.cost_charge.sum()),
            "avg_use_price": r(wavg(w.buy, w.d_home), 3), "value_at_home": r(w.value_home.sum()),
            "consumption_kwh": r(w.load.sum()),
        })
    order = [12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    for mo in order:
        w = s[s.index.month == mo]
        hh = w.index.hour
        night = (hh >= 22) | (hh < 6)
        monthly.append({
            "size_kwh": size, "month": f"{MONTHS[mo-1]} {2025 if mo == 12 else 2026}", "month_num": mo,
            "charged_night_kwh": r(w.charge[night].sum()), "charged_day_kwh": r(w.charge[~night].sum()),
            "discharged_kwh": r(w.discharge.sum()),
            "avg_spot": r(w.spot.mean(), 3),
            "avg_charge_spot": r(wavg(w.spot, w.charge), 3), "avg_use_spot": r(wavg(w.spot, w.d_home), 3),
            "charge_cost": r(w.cost_charge.sum()), "value_at_home": r(w.value_home.sum() + w.value_exp.sum()),
            "saving": r(w.saving.sum()),
        })
    if size == DAY_SIZE:
        day_series = s
        dd = s.groupby(s.index.date)
        daily = pd.DataFrame({
            "saving": dd.saving.sum(), "charged_kwh": dd.charge.sum(), "discharged_kwh": dd.discharge.sum(),
            "spot_min": dd.spot.min(), "spot_max": dd.spot.max(), "spot_avg": dd.spot.mean(),
        })

code = [{"label": n, "value": (HERE / n).read_text(), "type": "code", "lang": "python"}
        for n in ["build_flow_report.py", "model.py"]]
meta_common = [{"label": "Underlag", "value": f"{AREA}, 15-minuterspriser 2025-12-01–2026-11-30 (elprisetjustnu.se), "
                "25 000 kWh/år, styrning: egen användning + försäljning av överskott"}]


def write(name, rows, meta):
    (OUT / name).write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False))


write("summary.json", summary, meta_common + code)
write("windows.json", windows, meta_common + code[:1])
write("monthly.json", monthly, meta_common + code[:1])
write("daily.json", [{"date": str(k), **{c: r(v, 3 if c.startswith("spot") else 1) for c, v in row.items()}}
                     for k, row in daily.iterrows()], meta_common + code[:1])
ds = day_series
day_rows = pd.DataFrame({
    "time": ds.index.strftime("%Y-%m-%dT%H:%M"), "date": ds.index.strftime("%Y-%m-%d"),
    "spot": ds.spot.round(3), "buy": ds.buy.round(3), "load_kw": (ds.load * 4).round(2),
    "charge_kw": (ds.charge * 4).round(2), "discharge_kw": (ds.discharge * 4).round(2), "soc_kwh": ds.soc.round(2),
})
day_rows.to_csv(OUT / "day15_20kwh.csv", index=False)
print(pd.DataFrame(summary).T.to_string())
print(pd.DataFrame(windows).query("size_kwh==20").to_string())
