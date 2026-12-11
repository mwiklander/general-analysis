"""Home battery savings simulation on 15-minute Swedish spot prices.

The battery is dispatched by a rolling linear program that mimics a real controller:
every day at 13:00 (when Nordpool publishes tomorrow's prices) it plans until midnight
tomorrow using a *forecast* of household load, commits the plan until 13:00 the next
day, then re-plans. During execution, discharge follows the actual load, so forecast
errors cost money just as they would in reality.

All prices in SEK. Spot prices from the data are excl. VAT.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

DATA = Path(__file__).parent / "data"
TZ = "Europe/Stockholm"
DT = 0.25  # hours per step


# --------------------------------------------------------------------------- tariffs
@dataclass
class Tariff:
    transfer_fee: float = 0.30      # grid operator variable fee, SEK/kWh excl VAT
    retail_markup: float = 0.06     # retailer markup + certificates, SEK/kWh excl VAT
    energy_tax_2025: float = 0.439  # SEK/kWh excl VAT
    energy_tax_2026: float = 0.360  # SEK/kWh excl VAT (lowered from 2026-01-01)
    vat: float = 0.25
    export_bonus: float = 0.05      # "nätnytta" paid by grid operator on export, SEK/kWh
    export_fee: float = 0.0         # retailer fee on export, SEK/kWh

    def buy(self, spot: np.ndarray, local_year: np.ndarray) -> np.ndarray:
        tax = np.where(local_year >= 2026, self.energy_tax_2026, self.energy_tax_2025)
        return (spot + self.retail_markup + self.transfer_fee + tax) * (1 + self.vat)

    def sell(self, spot: np.ndarray) -> np.ndarray:
        # Private sellers get spot + nätnytta; the 60 öre tax reduction ended 2026-01-01.
        return spot + self.export_bonus - self.export_fee


# --------------------------------------------------------------------------- battery
@dataclass
class Battery:
    capacity_kwh: float
    c_rate: float = 0.5
    min_power_kw: float = 5.0
    max_power_kw: float = 12.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95      # round trip ~90 %
    soc_min_frac: float = 0.05
    soc_max_frac: float = 0.95
    wear_cost: float = 0.10          # SEK per kWh discharged, hurdle against tiny-spread cycling

    @property
    def power_kw(self) -> float:
        return float(np.clip(self.c_rate * self.capacity_kwh, self.min_power_kw, self.max_power_kw))


@dataclass
class Scenario:
    allow_export: bool = True
    perfect_load_forecast: bool = False
    load_forecast_error: float = 0.15   # std of multiplicative hourly forecast error
    fuse_kw: float = 17.0               # 25 A, 3-phase main fuse
    tariff: Tariff = field(default_factory=Tariff)


# --------------------------------------------------------------------------- inputs
def load_prices(area: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / f"prices_{area}.csv", parse_dates=["time_start"])
    df = df.set_index("time_start").sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="15min", tz="UTC")
    df = df.reindex(full)
    df["sek_per_kwh"] = df["sek_per_kwh"].interpolate(limit_direction="both")
    return df


def build_load(index: pd.DatetimeIndex, annual_kwh: float = 25_000,
               winter_kwh_per_day: float = 100, t_balance: float = 17.0) -> pd.Series:
    """Household load (kWh per 15 min) = base household use + temperature driven heating.

    Calibrated so that the year sums to `annual_kwh` and Dec-Feb averages
    `winter_kwh_per_day`, using actual hourly temperatures for the same period.
    """
    temp = pd.read_csv(DATA / "temperature.csv", parse_dates=["time"]).set_index("time")["temp_c"]
    temp = temp.reindex(temp.index.union(index)).interpolate(method="time").reindex(index)
    local = index.tz_convert(TZ)

    # relative base load shape by local hour (cooking, hot water, appliances)
    shape = np.array([0.55, 0.5, 0.5, 0.5, 0.5, 0.6, 0.9, 1.3, 1.3, 1.0, 0.9, 0.9,
                      1.0, 0.9, 0.9, 1.0, 1.2, 1.5, 1.7, 1.6, 1.4, 1.2, 0.9, 0.7])
    shape = shape / shape.mean()
    base_shape = shape[local.hour] * DT / 24          # integrates to 1 kWh per day per unit
    hdh = np.maximum(0.0, t_balance - temp.values) * DT  # heating degree-hours per step

    days = pd.Series(local.date, index=index)
    n_days = days.nunique()
    winter = np.isin(local.month, [12, 1, 2])
    n_winter_days = pd.Series(local.date[winter]).nunique()
    # Unknowns: B (kWh/day base) and k (kWh per degree-hour)
    a = np.array([[n_days, hdh.sum()],
                  [1.0, hdh[winter].sum() / n_winter_days]])
    b = np.array([annual_kwh, winter_kwh_per_day])
    base_per_day, k = np.linalg.solve(a, b)
    load = base_per_day * base_shape + k * hdh
    s = pd.Series(load, index=index, name="load_kwh")
    s.attrs.update(base_kwh_per_day=base_per_day, kwh_per_degree_hour=k)
    return s


def load_forecast(load: np.ndarray, error: float, seed: int = 7) -> np.ndarray:
    """Imperfect day-ahead load forecast: hourly AR(1) multiplicative error."""
    rng = np.random.default_rng(seed)
    n_h = int(np.ceil(len(load) / 4))
    e = np.zeros(n_h)
    for i in range(1, n_h):
        e[i] = 0.8 * e[i - 1] + rng.normal(0, error * np.sqrt(1 - 0.8 ** 2))
    return load * (1 + np.repeat(e, 4)[: len(load)])


# --------------------------------------------------------------------------- LP
@lru_cache(maxsize=64)
def _a_eq(n: int, eta_c: float, eta_d: float):
    # variables: [c, d, imp, exp, soc] each length n (kWh per step / soc at end of step)
    I = sp.identity(n, format="csr")
    shift = sp.eye(n, k=-1, format="csr")
    soc_rows = sp.hstack([-eta_c * I, (1 / eta_d) * I, 0 * I, 0 * I, I - shift])
    bal_rows = sp.hstack([-I, I, I, -I, 0 * I])
    return sp.vstack([soc_rows, bal_rows]).tocsc()


def plan(load_f, buy, sell, soc0, bat: Battery, scn: Scenario):
    n = len(load_f)
    cap = bat.capacity_kwh
    p = bat.power_kw * DT
    a_eq = _a_eq(n, bat.eta_charge, bat.eta_discharge)
    b_eq = np.concatenate([np.r_[soc0, np.zeros(n - 1)], load_f])
    cost = np.concatenate([np.full(n, 1e-4), np.full(n, bat.wear_cost), buy, -sell, np.zeros(n)])
    exp_ub = scn.fuse_kw * DT if scn.allow_export else 0.0
    lb = np.concatenate([np.zeros(4 * n), np.full(n, bat.soc_min_frac * cap)])
    ub = np.concatenate([np.full(n, p), np.full(n, p), np.full(n, scn.fuse_kw * DT),
                         np.full(n, exp_ub), np.full(n, bat.soc_max_frac * cap)])
    res = linprog(cost, A_eq=a_eq, b_eq=b_eq, bounds=np.c_[lb, ub], method="highs")
    if res.status != 0:
        # e.g. forecast load above fuse limit: fall back to idle battery
        return np.zeros(n), np.zeros(n)
    x = res.x
    return x[:n], x[n:2 * n]


# --------------------------------------------------------------------------- simulation
def decision_points(local: pd.DatetimeIndex):
    """Yield (start, commit_end, horizon_end) step indices."""
    n = len(local)
    hours = local.hour + local.minute / 60
    dates = np.array(local.date)
    thirteen = np.where((hours == 13.0))[0]
    midnights = np.where(hours == 0.0)[0]
    starts = np.r_[0, thirteen[thirteen > 0]]
    for i, s in enumerate(starts):
        commit_end = starts[i + 1] if i + 1 < len(starts) else n
        # prices known until end of the day if before 13:00, else end of tomorrow
        later_midnights = midnights[midnights > s]
        if hours[s] >= 13:
            idx = 1
        else:
            idx = 0
        horizon_end = later_midnights[idx] if len(later_midnights) > idx else n
        horizon_end = max(horizon_end, commit_end)
        yield s, commit_end, horizon_end
    _ = dates


def simulate(prices: pd.DataFrame, load: pd.Series, bat: Battery, scn: Scenario,
             keep_series: bool = False) -> dict:
    idx = prices.index
    local = idx.tz_convert(TZ)
    spot = prices["sek_per_kwh"].values
    buy = scn.tariff.buy(spot, np.asarray(local.year))
    sell = scn.tariff.sell(spot)
    L = load.values
    Lf = L if scn.perfect_load_forecast else load_forecast(L, scn.load_forecast_error)

    n = len(L)
    cap, p = bat.capacity_kwh, bat.power_kw * DT
    smin, smax = bat.soc_min_frac * cap, bat.soc_max_frac * cap
    c_act, d_act = np.zeros(n), np.zeros(n)
    soc_series = np.zeros(n)
    soc = smin

    if cap > 0:
        for s, ce, he in decision_points(local):
            c_plan, d_plan = plan(Lf[s:he], buy[s:he], sell[s:he], soc, bat, scn)
            for j, t in enumerate(range(s, ce)):
                c = min(c_plan[j], (smax - soc) / bat.eta_charge)
                d = d_plan[j]
                if d > 1e-9:
                    d = d + (L[t] - Lf[t])      # discharge tracks actual load
                d = max(0.0, d)
                if not scn.allow_export:
                    d = min(d, L[t] + c)
                d = min(d, p, (soc - smin) * bat.eta_discharge)
                d = max(0.0, d)
                c = max(0.0, c)
                soc = soc + c * bat.eta_charge - d / bat.eta_discharge
                c_act[t], d_act[t] = c, d
                soc_series[t] = soc

    grid = L + c_act - d_act
    imp, exp = np.maximum(grid, 0), np.maximum(-grid, 0)
    cost_base = buy * L
    cost_bat = buy * imp - sell * exp
    month = local.month
    out = {
        "capacity_kwh": cap,
        "power_kw": bat.power_kw if cap > 0 else 0.0,
        "baseline_cost": cost_base.sum(),
        "battery_cost": cost_bat.sum(),
        "saving": cost_base.sum() - cost_bat.sum(),
        "charged_kwh": c_act.sum(),
        "discharged_kwh": d_act.sum(),
        "exported_kwh": exp.sum(),
        "export_revenue": (sell * exp).sum(),
        "full_cycles": d_act.sum() / bat.eta_discharge / max(cap * (bat.soc_max_frac - bat.soc_min_frac), 1e-9),
        "monthly_saving": pd.Series(cost_base - cost_bat, index=local).groupby(month).sum().to_dict(),
    }
    if keep_series:
        out["series"] = pd.DataFrame({"spot": spot, "buy": buy, "sell": sell, "load": L,
                                      "charge": c_act, "discharge": d_act, "soc": soc_series,
                                      "import": imp, "export": exp}, index=local)
    return out
