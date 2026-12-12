"""Economics of the SAJ HS5 EK70 offer (Tibber Store, Dec 2026) in 9 kWh module steps, SE3.

Prices are retailer list prices found online (Optosolar/Solproffset, Dec 2026), not a Tibber quote:
  9 kWh battery module 37,580 kr, 20 kW hybrid inverter 36,480 kr (incl. VAT).
Installation is an assumption. Green tech deduction (50 %) normally requires the battery
to store your own solar power; capped at 50,000 kr per person and year.
Tibber campaign: 500 kr/month for 24 months from April 2027, needs an active quarter-hour contract.
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from model import Battery, Scenario, build_load, load_prices, simulate

MODULE_KWH, MODULE_PRICE, INVERTER_PRICE, INSTALL = 9, 37_580, 36_480, 20_000
CAMPAIGN = 500 * 24
DEDUCTION, DEDUCTION_CAP = 0.50, 100_000          # two owners x 50,000 kr
LIFE, DISCOUNT, FADE = 15, 0.03, 0.015
PVF = sum((1 - FADE) ** (t - 1) / (1 + DISCOUNT) ** t for t in range(1, LIFE + 1))
CAMPAIGN_PV = sum(500 / (1 + DISCOUNT) ** ((m + 4) / 12) for m in range(24))


def run(n):
    p = load_prices("SE3")
    r = simulate(p, build_load(p.index), Battery(capacity_kwh=n * MODULE_KWH), Scenario(allow_export=True))
    return n, r["saving"], r["full_cycles"]


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, range(1, 7)))
    rows = []
    for n, saving, cycles in res:
        price = INVERTER_PRICE + n * MODULE_PRICE + INSTALL
        net_ded = price - min(price * DEDUCTION, DEDUCTION_CAP)
        rows.append({
            "kWh": n * MODULE_KWH, "saving_kr_yr": round(saving), "cycles_yr": round(cycles),
            "price_list": price, "price_with_deduction": round(net_ded),
            "payback_list_campaign": round((price - CAMPAIGN) / saving, 1),
            "payback_deduction_campaign": round((net_ded - CAMPAIGN) / saving, 1),
            "npv_list_campaign": round(saving * PVF + CAMPAIGN_PV - price),
            "npv_deduction_campaign": round(saving * PVF + CAMPAIGN_PV - net_ded),
        })
    df = pd.DataFrame(rows)
    print(f"PVF={PVF:.2f}  campaign PV={CAMPAIGN_PV:.0f}")
    print(df.to_string(index=False))
    df.to_csv("out/saj_offer.csv", index=False)
