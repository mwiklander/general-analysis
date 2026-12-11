"""Sweep battery sizes x price areas x scenarios and write results to out/."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from model import Battery, Scenario, build_load, load_prices, simulate

OUT = Path(__file__).parent / "out"
SIZES = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
AREAS = ["SE1", "SE2", "SE3", "SE4"]
MAIN_AREA = "SE3"

SCENARIOS = {
    "self_use": dict(scn=Scenario(allow_export=False), wear=0.10),
    "self_use_export": dict(scn=Scenario(allow_export=True), wear=0.10),
    "perfect_foresight": dict(scn=Scenario(allow_export=True, perfect_load_forecast=True), wear=0.10),
    "export_wear0": dict(scn=Scenario(allow_export=True), wear=0.0),
    "export_wear25": dict(scn=Scenario(allow_export=True), wear=0.25),
}


def job(args):
    area, scen_name, size, keep = args
    prices = load_prices(area)
    load = build_load(prices.index)
    cfg = SCENARIOS[scen_name]
    bat = Battery(capacity_kwh=size, wear_cost=cfg["wear"])
    r = simulate(prices, load, bat, cfg["scn"], keep_series=keep)
    r.update(area=area, scenario=scen_name)
    return r


def main():
    OUT.mkdir(exist_ok=True)
    jobs = []
    for area in AREAS:
        for s in ["self_use", "self_use_export"]:
            jobs += [(area, s, size, area == MAIN_AREA and size == 20 and s == "self_use_export")
                     for size in SIZES]
    for s in ["perfect_foresight", "export_wear0", "export_wear25"]:
        jobs += [(MAIN_AREA, s, size, False) for size in SIZES]

    with ProcessPoolExecutor() as ex:
        results = list(ex.map(job, jobs))

    rows, monthly = [], []
    for r in results:
        if "series" in r:
            r.pop("series").to_csv(OUT / "dispatch_SE3_20kWh.csv")
        m = r.pop("monthly_saving")
        monthly += [dict(area=r["area"], scenario=r["scenario"], capacity_kwh=r["capacity_kwh"],
                         month=k, saving=v) for k, v in m.items()]
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(monthly).to_csv(OUT / "monthly.csv", index=False)

    # context: price + load stats
    prices = load_prices(MAIN_AREA)
    load = build_load(prices.index)
    local = prices.index.tz_convert("Europe/Stockholm")
    daily = prices["sek_per_kwh"].groupby(local.date).agg(["min", "max", "mean"])
    daily["spread"] = daily["max"] - daily["min"]
    stats = {
        "period": [str(local.min()), str(local.max())],
        "n_steps": len(prices),
        "load_total_kwh": float(load.sum()),
        "base_kwh_per_day": float(load.attrs["base_kwh_per_day"]),
        "load_by_month_kwh_per_day": load.groupby(local.month).sum()
            .div(pd.Series(local.date, index=local).groupby(local.month).nunique()).round(1).to_dict(),
    }
    for area in AREAS:
        p = load_prices(area)
        loc = p.index.tz_convert("Europe/Stockholm")
        d = p["sek_per_kwh"].groupby(loc.date).agg(["min", "max", "mean"])
        stats[area] = {
            "mean_spot": float(p["sek_per_kwh"].mean()),
            "mean_daily_spread": float((d["max"] - d["min"]).mean()),
            "monthly_spread": (d["max"] - d["min"]).groupby(pd.to_datetime(d.index).month).mean().round(3).to_dict(),
        }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    pd.set_option("display.width", 200)
    print(res[["area", "scenario", "capacity_kwh", "power_kw", "baseline_cost", "saving",
               "full_cycles", "exported_kwh"]].round(1).to_string())
    print(json.dumps(stats, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
