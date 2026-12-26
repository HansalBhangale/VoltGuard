import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from config import PlantSimulationConfig


def solve_bess_horizon(
    load_energy_kw: np.ndarray,
    load_peak_kw: np.ndarray,
    tou_prices: np.ndarray,
    soc_init_kwh: float,
    peak_so_far_kw: float,
    config: PlantSimulationConfig,
    co2_g_per_kwh_horizon: np.ndarray | None = None,
    terminal_soc_value: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve the BESS dispatch problem over a horizon H using HiGHS.

    Parameters
    ----------
    load_energy_kw : np.ndarray
        Expected plant load (e.g., P50) used for ToU energy cost.
    load_peak_kw : np.ndarray
        Risk-adjusted plant load (P50 for deterministic MPC, P90 for Quantile-MPC)
        used for the monthly peak-demand guard.
    tou_prices : np.ndarray
        Time-of-Use electricity prices ($/kWh) over the horizon.
    co2_g_per_kwh_horizon : np.ndarray | None
        Marginal grid carbon intensity (gCO2/kWh) over the horizon.
    soc_init_kwh : float
        Current battery state of charge in kWh.
    peak_so_far_kw : float
        Highest 15-min net grid import recorded so far in the current billing month.
    config : PlantSimulationConfig
        User-configurable BESS and tariff parameters.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (p_charge_kw, p_discharge_kw) arrays of length H.
    """
    H = len(load_energy_kw)
    if H == 0:
        return np.zeros(0), np.zeros(0)

    bess = config.bess
    dt = config.tariff.dt_hours

    e_min = bess.soc_min * bess.capacity_kwh
    e_max = bess.soc_max * bess.capacity_kwh
    soc_init_kwh = float(np.clip(soc_init_kwh, e_min, e_max))

    # Decision variables: [p_ch (H), p_dis (H), p_grid (H), soc (H), p_peak (1)]
    n_vars = 4 * H + 1
    idx_ch = 0
    idx_dis = H
    idx_grid = 2 * H
    idx_soc = 3 * H
    idx_peak = 4 * H

    # Carbon cost is linear in grid import, so fold it into each step's energy rate.
    if co2_g_per_kwh_horizon is None:
        co2_g_per_kwh_horizon = np.zeros(H, dtype=np.float64)
    else:
        co2_g_per_kwh_horizon = np.asarray(co2_g_per_kwh_horizon, dtype=np.float64)
        if co2_g_per_kwh_horizon.shape != (H,):
            raise ValueError("co2_g_per_kwh_horizon must have one value per horizon step")
    effective_price = tou_prices + (co2_g_per_kwh_horizon / 1_000_000.0) * config.tariff.carbon_price_per_tonne

    # Objective: Energy + Degradation + Monthly Peak Demand - Terminal SoC Value
    c = np.zeros(n_vars, dtype=np.float64)
    c[idx_dis : idx_dis + H] = bess.degradation_cost_per_kwh * dt
    c[idx_grid : idx_grid + H] = effective_price * dt
    c[idx_peak] = config.tariff.demand_charge_per_kw
    c[idx_soc + H - 1] = -terminal_soc_value  # Keep reserve energy at end of 24h horizon

    # Variable bounds
    bounds = (
        [(0.0, bess.max_power_kw)] * H          # p_ch
        + [(0.0, bess.max_power_kw)] * H        # p_dis
        + [(0.0, None)] * H                     # p_grid >= 0 (no export)
        + [(e_min, e_max)] * H                  # soc operating window
        + [(peak_so_far_kw, None)]              # monthly peak ratchet lower bound
    )

    # Equality constraints: SoC dynamics (H rows)
    # soc[t] - soc[t-1] - eta_c*dt*p_ch[t] + (dt/eta_d)*p_dis[t] = 0
    A_eq = lil_matrix((H, n_vars), dtype=np.float64)
    b_eq = np.zeros(H, dtype=np.float64)
    for t in range(H):
        A_eq[t, idx_soc + t] = 1.0
        A_eq[t, idx_ch + t] = -bess.eta_charge * dt
        A_eq[t, idx_dis + t] = dt / bess.eta_discharge
        if t == 0:
            b_eq[t] = soc_init_kwh
        else:
            A_eq[t, idx_soc + t - 1] = -1.0

    # Inequality constraints (2*H rows):
    # 1) Energy balance: p_ch[t] - p_dis[t] - p_grid[t] <= -load_energy_kw[t]
    # 2) Peak guard:     p_ch[t] - p_dis[t] - p_peak    <= -load_peak_kw[t]
    A_ub = lil_matrix((2 * H, n_vars), dtype=np.float64)
    b_ub = np.zeros(2 * H, dtype=np.float64)
    for t in range(H):
        A_ub[t, idx_ch + t] = 1.0
        A_ub[t, idx_dis + t] = -1.0
        A_ub[t, idx_grid + t] = -1.0
        b_ub[t] = -load_energy_kw[t]

        A_ub[H + t, idx_ch + t] = 1.0
        A_ub[H + t, idx_dis + t] = -1.0
        A_ub[H + t, idx_peak] = -1.0
        b_ub[H + t] = -load_peak_kw[t]

    res = linprog(
        c,
        A_ub=A_ub.tocsc(),
        b_ub=b_ub,
        A_eq=A_eq.tocsc(),
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if not res.success:
        return np.zeros(H), np.zeros(H), peak_so_far_kw

    return res.x[idx_ch : idx_ch + H], res.x[idx_dis : idx_dis + H], float(res.x[idx_peak])