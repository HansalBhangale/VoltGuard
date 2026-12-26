import numpy as np
import pandas as pd

from config import PlantSimulationConfig, TariffConfig


def get_tou_prices(timestamps: pd.DatetimeIndex, tariff: TariffConfig) -> np.ndarray:
    """Compute $/kWh ToU price array for any sequence of timestamps."""
    hours = np.asarray(timestamps.hour)
    is_weekend = np.asarray(timestamps.dayofweek >= 5)

    prices = np.full(len(timestamps), tariff.off_peak_rate, dtype=np.float64)
    prices[np.isin(hours, tariff.mid_peak_hours)] = tariff.mid_peak_rate
    prices[np.isin(hours, tariff.on_peak_hours)] = tariff.on_peak_rate

    if tariff.weekend_is_off_peak:
        prices[is_weekend] = tariff.off_peak_rate
    return prices


class BESSEnv:
    """Stateful BESS physical plant simulator with monthly peak-demand ratchet."""

    def __init__(self, config: PlantSimulationConfig):
        self.config = config
        self.bess = config.bess
        self.tariff = config.tariff
        self.dt = config.tariff.dt_hours
        self.e_min = self.bess.soc_min * self.bess.capacity_kwh
        self.e_max = self.bess.soc_max * self.bess.capacity_kwh
        self.reset()

    def reset(self) -> float:
        self.soc_kwh = self.bess.soc_init * self.bess.capacity_kwh
        self.peak_so_far_kw = 0.0
        self.total_co2_kg = 0.0
        self.total_carbon_cost = 0.0
        return self.soc_kwh

    def reset_monthly_peak(self) -> None:
        self.peak_so_far_kw = 0.0

    def step(
        self,
        actual_load_kw: float,
        cmd_charge_kw: float,
        cmd_discharge_kw: float,
        hour: int = 0,
    ) -> dict:
        max_ch = min(
            self.bess.max_power_kw,
            max(0.0, (self.e_max - self.soc_kwh) / (self.bess.eta_charge * self.dt)),
        )
        max_dis = min(
            self.bess.max_power_kw,
            max(0.0, (self.soc_kwh - self.e_min) * self.bess.eta_discharge / self.dt),
        )

        p_ch = float(np.clip(cmd_charge_kw, 0.0, max_ch))
        p_dis = float(np.clip(cmd_discharge_kw, 0.0, min(max_dis, actual_load_kw + p_ch)))
        p_grid = max(0.0, actual_load_kw + p_ch - p_dis)

        co2_g_per_kwh = self.tariff.hourly_co2_g_per_kwh[hour]
        co2_kg = p_grid * self.dt * (co2_g_per_kwh / 1000.0)
        carbon_cost_usd = (co2_kg / 1000.0) * self.tariff.carbon_price_per_tonne
        self.total_co2_kg += co2_kg
        self.total_carbon_cost += carbon_cost_usd

        self.soc_kwh = float(
            np.clip(
                self.soc_kwh
                + self.bess.eta_charge * p_ch * self.dt
                - (p_dis / self.bess.eta_discharge) * self.dt,
                self.e_min,
                self.e_max,
            )
        )
        self.peak_so_far_kw = max(self.peak_so_far_kw, p_grid)

        return {
            "p_charge_kw": p_ch,
            "p_discharge_kw": p_dis,
            "p_grid_kw": p_grid,
            "soc_kwh": self.soc_kwh,
            "soc_pct": (self.soc_kwh / self.bess.capacity_kwh) * 100.0,
            "peak_ratchet_kw": self.peak_so_far_kw,
            "co2_kg": co2_kg,
            "carbon_cost_usd": carbon_cost_usd,
        }

    def get_summary(self) -> dict:
        return {
            "carbon_cost_usd": round(self.total_carbon_cost, 2),
            "total_co2_tonnes": round(self.total_co2_kg / 1000.0, 3),
        }


def compute_billing_kpis(
    name: str,
    months: np.ndarray,
    grid_arr: np.ndarray,
    dis_arr: np.ndarray,
    tou_prices: np.ndarray,
    config: PlantSimulationConfig,
    carbon_cost_usd: float = 0.0,
    total_co2_tonnes: float = 0.0,
) -> dict:
    dt = config.tariff.dt_hours
    bess = config.bess

    energy_cost = float(np.sum(grid_arr * tou_prices * dt))
    deg_cost = float(np.sum(dis_arr * dt) * bess.degradation_cost_per_kwh)
    monthly_peaks = {int(m): float(np.max(grid_arr[months == m])) for m in np.unique(months)}
    demand_cost = sum(monthly_peaks.values()) * config.tariff.demand_charge_per_kw
    total_cost = energy_cost + demand_cost + deg_cost + carbon_cost_usd
    efc = float(np.sum(dis_arr * dt) / bess.capacity_kwh)

    return {
        "controller": name,
        "energy_cost_usd": round(energy_cost, 2),
        "demand_cost_usd": round(demand_cost, 2),
        "degradation_cost_usd": round(deg_cost, 2),
        "carbon_cost_usd": round(carbon_cost_usd, 2),
        "total_co2_tonnes": round(total_co2_tonnes, 3),
        "total_cost_usd": round(total_cost, 2),
        "avg_monthly_peak_kw": round(float(np.mean(list(monthly_peaks.values()))), 1),
        "equivalent_full_cycles": round(efc, 1),
    }