import math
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
    """Stateful 4-Quadrant BESS physical plant simulator with kW/kVA ratchets & PF ledger."""

    def __init__(self, config: PlantSimulationConfig):
        self.config = config
        self.bess = config.bess
        self.tariff = config.tariff
        self.dt = config.tariff.dt_hours
        self.e_min = self.bess.soc_min * self.bess.capacity_kwh
        self.e_max = self.bess.soc_max * self.bess.capacity_kwh
        self.s_max = getattr(self.bess, "s_max_kva", self.bess.max_power_kw)
        self.pf_threshold = getattr(self.tariff, "pf_threshold", 0.90)
        self.tan_phi_max = math.tan(math.acos(self.pf_threshold))
        self.pf_penalty_rate = getattr(self.tariff, "pf_penalty_per_kvarh", 0.04)
        self.q_loss_rate = getattr(self.bess, "q_loss_cost_per_kvarh", 0.002)
        self.reset()

    def reset(self) -> float:
        self.soc_kwh = self.bess.soc_init * self.bess.capacity_kwh
        self.peak_so_far_kw = 0.0
        self.peak_s_so_far_kva = 0.0
        self.total_co2_kg = 0.0
        self.total_carbon_cost = 0.0
        self.total_pf_penalty = 0.0
        self.total_q_loss_cost = 0.0
        return self.soc_kwh

    def reset_monthly_peak(self) -> None:
        self.peak_so_far_kw = 0.0
        self.peak_s_so_far_kva = 0.0

    def step(
        self,
        actual_load_kw: float,
        cmd_charge_kw: float,
        cmd_discharge_kw: float,
        hour: int = 0,
        actual_q_kvar: float = 0.0,
        cmd_q_kvar: float = 0.0,
    ) -> dict:
        max_ch = min(
            self.bess.max_power_kw,
            self.s_max,
            max(0.0, (self.e_max - self.soc_kwh) / (self.bess.eta_charge * self.dt)),
        )
        max_dis = min(
            self.bess.max_power_kw,
            self.s_max,
            max(0.0, (self.soc_kwh - self.e_min) * self.bess.eta_discharge / self.dt),
        )

        p_ch = float(np.clip(cmd_charge_kw, 0.0, max_ch))
        p_dis = float(np.clip(cmd_discharge_kw, 0.0, min(max_dis, actual_load_kw + p_ch)))
        p_net = p_ch - p_dis

        # Enforce 4-quadrant inverter apparent power circle: p_net^2 + q_inv^2 <= s_max^2
        q_headroom = math.sqrt(max(0.0, self.s_max * self.s_max - p_net * p_net))
        q_inv = float(np.clip(cmd_q_kvar, -q_headroom, q_headroom))

        p_grid = max(0.0, actual_load_kw + p_net)
        q_grid = float(actual_q_kvar - q_inv)
        s_grid = math.hypot(p_grid, q_grid)
        pf_grid = (p_grid / s_grid) if s_grid > 1e-3 else 1.0

        # Excess reactive power above PF threshold: |Q_grid| - tan(arccos(0.90)) * P_grid
        excess_q_kvar = max(0.0, abs(q_grid) - self.tan_phi_max * p_grid)
        pf_penalty_usd = excess_q_kvar * self.dt * self.pf_penalty_rate
        q_loss_usd = abs(q_inv) * self.dt * self.q_loss_rate

        co2_g_per_kwh = self.tariff.hourly_co2_g_per_kwh[hour]
        co2_kg = p_grid * self.dt * (co2_g_per_kwh / 1000.0)
        carbon_cost_usd = (co2_kg / 1000.0) * self.tariff.carbon_price_per_tonne

        self.total_co2_kg += co2_kg
        self.total_carbon_cost += carbon_cost_usd
        self.total_pf_penalty += pf_penalty_usd
        self.total_q_loss_cost += q_loss_usd

        # Reactive power Q does NOT drain battery SoC (handled by inverter DC-link capacitor)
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
        self.peak_s_so_far_kva = max(self.peak_s_so_far_kva, s_grid)

        return {
            "p_charge_kw": p_ch,
            "p_discharge_kw": p_dis,
            "q_inv_kvar": q_inv,
            "p_grid_kw": p_grid,
            "q_grid_kvar": q_grid,
            "s_grid_kva": s_grid,
            "pf_grid": pf_grid,
            "pf_penalty_usd": pf_penalty_usd,
            "soc_kwh": self.soc_kwh,
            "soc_pct": (self.soc_kwh / self.bess.capacity_kwh) * 100.0,
            "peak_ratchet_kw": self.peak_so_far_kw,
            "peak_ratchet_kva": self.peak_s_so_far_kva,
            "co2_kg": co2_kg,
            "carbon_cost_usd": carbon_cost_usd,
        }

    def get_summary(self) -> dict:
        return {
            "carbon_cost_usd": round(self.total_carbon_cost, 2),
            "total_co2_tonnes": round(self.total_co2_kg / 1000.0, 3),
        }

    def get_4q_summary(self) -> dict:
        return {
            "carbon_cost_usd": round(self.total_carbon_cost, 2),
            "total_co2_tonnes": round(self.total_co2_kg / 1000.0, 3),
            "pf_penalty_usd": round(self.total_pf_penalty, 2),
            "q_loss_cost_usd": round(self.total_q_loss_cost, 2),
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
    """Original v1 active-power (kW) billing KPIs."""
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


def compute_4q_billing_kpis(
    name: str,
    months: np.ndarray,
    p_grid_arr: np.ndarray,
    s_grid_arr: np.ndarray,
    pf_grid_arr: np.ndarray,
    actual_p_arr: np.ndarray,
    dis_arr: np.ndarray,
    tou_prices: np.ndarray,
    config: PlantSimulationConfig,
    pf_penalty_usd: float = 0.0,
    q_loss_cost_usd: float = 0.0,
    carbon_cost_usd: float = 0.0,
    total_co2_tonnes: float = 0.0,
) -> dict:
    """4-Quadrant Apparent Power (kVA) + Power Factor billing KPIs."""
    dt = config.tariff.dt_hours
    bess = config.bess
    dem_rate = getattr(config.tariff, "demand_charge_per_kva", config.tariff.demand_charge_per_kw)
    pf_thresh = getattr(config.tariff, "pf_threshold", 0.90)

    energy_cost = float(np.sum(p_grid_arr * tou_prices * dt))
    deg_cost = float(np.sum(dis_arr * dt) * bess.degradation_cost_per_kwh)
    monthly_s_peaks = {int(m): float(np.max(s_grid_arr[months == m])) for m in np.unique(months)}
    monthly_p_peaks = {int(m): float(np.max(p_grid_arr[months == m])) for m in np.unique(months)}
    demand_cost_kva = sum(monthly_s_peaks.values()) * dem_rate
    total_cost = energy_cost + demand_cost_kva + pf_penalty_usd + deg_cost + q_loss_cost_usd + carbon_cost_usd
    efc = float(np.sum(dis_arr * dt) / bess.capacity_kwh)

    active_mask = actual_p_arr > 20.0
    pf_violation_pct = float(np.mean(pf_grid_arr[active_mask] < pf_thresh) * 100.0) if np.any(active_mask) else 0.0

    return {
        "controller": name,
        "energy_cost_usd": round(energy_cost, 2),
        "demand_cost_kva_usd": round(demand_cost_kva, 2),
        "pf_penalty_usd": round(pf_penalty_usd, 2),
        "degradation_cost_usd": round(deg_cost, 2),
        "q_loss_cost_usd": round(q_loss_cost_usd, 2),
        "carbon_cost_usd": round(carbon_cost_usd, 2),
        "total_co2_tonnes": round(total_co2_tonnes, 3),
        "total_cost_usd": round(total_cost, 2),
        "avg_monthly_peak_kw": round(float(np.mean(list(monthly_p_peaks.values()))), 1),
        "avg_monthly_peak_kva": round(float(np.mean(list(monthly_s_peaks.values()))), 1),
        "pf_violation_pct": round(pf_violation_pct, 2),
        "equivalent_full_cycles": round(efc, 1),
    }