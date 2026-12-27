import math
from typing import Optional
import cvxpy as cp
import numpy as np

from config import PlantSimulationConfig


class FourQuadrantSOCPSolver:
    """DPP-compiled Second-Order Cone Program (CLARABEL) for 4-Quadrant (P+Q) BESS dispatch."""

    def __init__(self, config: PlantSimulationConfig):
        self.config = config
        self._compiled: dict[int, dict] = {}

    def _build_problem(self, H: int) -> dict:
        bess = self.config.bess
        tariff = self.config.tariff
        dt = tariff.dt_hours

        e_min = bess.soc_min * bess.capacity_kwh
        e_max = bess.soc_max * bess.capacity_kwh
        p_max = bess.max_power_kw
        s_max = getattr(bess, "s_max_kva", p_max)
        dem_kva = getattr(tariff, "demand_charge_per_kva", tariff.demand_charge_per_kw)
        pf_thresh = getattr(tariff, "pf_threshold", 0.90)
        tan_phi = math.tan(math.acos(pf_thresh))
        pf_pen = getattr(tariff, "pf_penalty_per_kvarh", 0.04)
        q_loss = getattr(bess, "q_loss_cost_per_kvarh", 0.002)

        # Decision variables
        p_ch = cp.Variable(H, nonneg=True)
        p_dis = cp.Variable(H, nonneg=True)
        q_inv = cp.Variable(H)
        p_grid = cp.Variable(H, nonneg=True)
        p_grid_peak = cp.Variable(H, nonneg=True)
        q_grid = cp.Variable(H)
        q_grid_peak = cp.Variable(H)
        e = cp.Variable(H)
        s_peak = cp.Variable(nonneg=True)
        xi_pf = cp.Variable(H, nonneg=True)
        q_abs = cp.Variable(H, nonneg=True)
        r_res = cp.Variable(H, nonneg=True)  # Soft SoC reserve shortfall (kWh)

        # DPP Parameters (updated per solve without recompiling)
        load_p50 = cp.Parameter(H)
        load_p_peak = cp.Parameter(H)
        load_q50 = cp.Parameter(H)
        load_q_peak = cp.Parameter(H)
        c_eff_dt = cp.Parameter(H, nonneg=True)
        e_init = cp.Parameter()
        s_floor = cp.Parameter(nonneg=True)
        v_term = cp.Parameter(nonneg=True)
        e_reserve = cp.Parameter(H)
        w_res_dt = cp.Parameter(nonneg=True)

        objective = cp.Minimize(
            c_eff_dt @ p_grid
            + (bess.degradation_cost_per_kwh * dt) * cp.sum(p_dis)
            + (pf_pen * dt) * cp.sum(xi_pf)
            + (q_loss * dt) * cp.sum(q_abs)
            + dem_kva * s_peak
            + w_res_dt * cp.sum(r_res)
            - v_term * e[H - 1]
        )

        # Named balance constraints for KKT dual extraction
        c_p_bal = p_grid >= load_p50 + p_ch - p_dis
        c_p_pk = p_grid_peak >= load_p_peak + p_ch - p_dis
        c_q_bal = q_grid == load_q50 - q_inv
        c_q_pk = q_grid_peak == load_q_peak - q_inv

        constraints = [
            c_p_bal,
            c_p_pk,
            c_q_bal,
            c_q_pk,
            # 4-Quadrant Inverter Capability Circle: ||[p_ch - p_dis, q_inv]||_2 <= s_max
            cp.SOC(np.full(H, s_max), cp.vstack([p_ch - p_dis, q_inv]), axis=0),
            p_ch + p_dis <= p_max,
            # Battery SoC dynamics & physical bounds (Q does not drain SoC)
            e[0] == e_init + bess.eta_charge * dt * p_ch[0] - (dt / bess.eta_discharge) * p_dis[0],
            e >= e_min,
            e <= e_max,
            # Soft AI/Conformal dynamic surge reserve (peak shaving can draw below e_reserve; ToU arbitrage will not)
            e + r_res >= e_reserve,
            # Monthly Apparent Power (kVA) Demand Ratchet SOC cone
            cp.SOC(cp.hstack([s_peak] * H), cp.vstack([p_grid_peak, q_grid_peak]), axis=0),
            s_peak >= s_floor,
            # Power Factor >= 0.90 linear cone guard
            q_grid <= tan_phi * p_grid + xi_pf,
            -q_grid <= tan_phi * p_grid + xi_pf,
            # Reactive loss L1 epigraph
            q_inv <= q_abs,
            -q_inv <= q_abs,
        ]
        if H > 1:
            constraints.append(
                e[1:] == e[:-1] + bess.eta_charge * dt * p_ch[1:] - (dt / bess.eta_discharge) * p_dis[1:]
            )

        prob = cp.Problem(objective, constraints)
        assert prob.is_dpp(), "FourQuadrantSOCPSolver problem must be DPP-compliant!"

        bundle = {
            "prob": prob,
            "vars": {"p_ch": p_ch, "p_dis": p_dis, "q_inv": q_inv, "s_peak": s_peak},
            "params": {
                "load_p50": load_p50,
                "load_p_peak": load_p_peak,
                "load_q50": load_q50,
                "load_q_peak": load_q_peak,
                "c_eff_dt": c_eff_dt,
                "e_init": e_init,
                "s_floor": s_floor,
                "v_term": v_term,
                "e_reserve": e_reserve,
                "w_res_dt": w_res_dt,
            },
            "cons": {
                "p_bal": c_p_bal,
                "p_pk": c_p_pk,
                "q_bal": c_q_bal,
                "q_pk": c_q_pk,
            },
        }
        self._compiled[H] = bundle
        return bundle

    def solve(
        self,
        load_p50: np.ndarray,
        load_q50: np.ndarray,
        tou_prices: np.ndarray,
        soc_init_kwh: float,
        s_peak_floor_kva: float,
        load_p_peak: Optional[np.ndarray] = None,
        load_q_peak: Optional[np.ndarray] = None,
        co2_g_per_kwh_horizon: Optional[np.ndarray] = None,
        terminal_soc_value: float = 0.14,
        e_reserve_horizon: Optional[np.ndarray] = None,
        w_res_per_kwh_h: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        H = len(load_p50)
        bundle = self._compiled.get(H) or self._build_problem(H)
        params = bundle["params"]

        dt = self.config.tariff.dt_hours
        e_min = self.config.bess.soc_min * self.config.bess.capacity_kwh
        c_eff = np.asarray(tou_prices, dtype=np.float64).copy()
        if co2_g_per_kwh_horizon is not None and self.config.tariff.carbon_price_per_tonne > 0.0:
            c_eff += (np.asarray(co2_g_per_kwh_horizon, dtype=np.float64) / 1e6) * self.config.tariff.carbon_price_per_tonne

        params["load_p50"].value = np.asarray(load_p50, dtype=np.float64)
        params["load_p_peak"].value = np.asarray(load_p50 if load_p_peak is None else load_p_peak, dtype=np.float64)
        params["load_q50"].value = np.asarray(load_q50, dtype=np.float64)
        params["load_q_peak"].value = np.asarray(load_q50 if load_q_peak is None else load_q_peak, dtype=np.float64)
        params["c_eff_dt"].value = np.maximum(0.0, c_eff * dt)
        params["e_init"].value = float(soc_init_kwh)
        params["s_floor"].value = float(max(0.0, s_peak_floor_kva))
        params["v_term"].value = float(max(0.0, terminal_soc_value))
        params["e_reserve"].value = (
            np.full(H, e_min, dtype=np.float64)
            if e_reserve_horizon is None
            else np.asarray(e_reserve_horizon, dtype=np.float64)
        )
        params["w_res_dt"].value = float(max(0.0, w_res_per_kwh_h * dt))

        prob = bundle["prob"]
        prob.solve(solver=cp.CLARABEL, warm_start=True)

        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return np.zeros(H), np.zeros(H), np.zeros(H), float(s_peak_floor_kva)

        v = bundle["vars"]
        p_ch = np.maximum(0.0, np.asarray(v["p_ch"].value, dtype=np.float64))
        p_dis = np.maximum(0.0, np.asarray(v["p_dis"].value, dtype=np.float64))
        q_inv = np.asarray(v["q_inv"].value, dtype=np.float64)
        s_target = float(v["s_peak"].value)
        return p_ch, p_dis, q_inv, s_target

    def solve_with_duals(
        self,
        load_p: np.ndarray,
        load_q: np.ndarray,
        tou_prices: np.ndarray,
        soc_init_kwh: float,
        s_peak_floor_kva: float,
        co2_g_per_kwh_horizon: Optional[np.ndarray] = None,
        terminal_soc_value: float = 0.14,
    ) -> dict[str, np.ndarray | float]:
        """Solve exact 4Q-SOCP and extract Envelope-Theorem KKT dual sensitivities (nu_p, nu_q)."""
        p_ch, p_dis, q_inv, s_target = self.solve(
            load_p,
            load_q,
            tou_prices,
            soc_init_kwh,
            s_peak_floor_kva,
            load_p_peak=load_p,
            load_q_peak=load_q,
            co2_g_per_kwh_horizon=co2_g_per_kwh_horizon,
            terminal_soc_value=terminal_soc_value,
        )
        H = len(load_p)
        cons = self._compiled[H]["cons"]

        def _abs_dual(con) -> np.ndarray:
            return np.zeros(H, dtype=np.float32) if con.dual_value is None else np.abs(np.asarray(con.dual_value, dtype=np.float32))

        nu_p = _abs_dual(cons["p_bal"]) + _abs_dual(cons["p_pk"])
        nu_q = _abs_dual(cons["q_bal"]) + _abs_dual(cons["q_pk"])
        return {
            "p_ch": p_ch,
            "p_dis": p_dis,
            "q_inv": q_inv,
            "s_target": s_target,
            "nu_p": nu_p,
            "nu_q": nu_q,
        }

def four_quadrant_realtime_guard(
    actual_p_kw: float,
    actual_q_kvar: float,
    planned_ch_kw: float,
    planned_dis_kw: float,
    soc_kwh: float,
    live_s_cap_kva: float,
    config: PlantSimulationConfig,
) -> tuple[float, float, float]:
    """
    Closed-loop 15-min 4-Quadrant Inverter Guard:
    1. Cancels live reactive power Q up to remaining circular headroom (free PF recovery).
    2. If live apparent power S_grid still exceeds live_s_cap_kva, finds the minimum extra
       active discharge (respecting SoC bounds and the S_max capability circle) to hold the cap.
    """
    bess = config.bess
    dt = config.tariff.dt_hours
    e_min = bess.soc_min * bess.capacity_kwh
    e_max = bess.soc_max * bess.capacity_kwh
    s_max = getattr(bess, "s_max_kva", bess.max_power_kw)

    max_ch = min(bess.max_power_kw, s_max, max(0.0, (e_max - soc_kwh) / (bess.eta_charge * dt)))
    max_dis = min(bess.max_power_kw, s_max, max(0.0, (soc_kwh - e_min) * bess.eta_discharge / dt))

    p_net_plan = float(np.clip(planned_ch_kw - planned_dis_kw, -max_dis, max_ch))

    def eval_pnet(p_n: float) -> tuple[float, float]:
        q_avail = math.sqrt(max(0.0, s_max * s_max - p_n * p_n))
        q_i = float(np.clip(actual_q_kvar, -q_avail, q_avail))
        p_g = max(0.0, actual_p_kw + p_n)
        q_g = actual_q_kvar - q_i
        return math.hypot(p_g, q_g), q_i

    s_plan, q_plan = eval_pnet(p_net_plan)
    if s_plan <= live_s_cap_kva + 1e-6 or max_dis <= 1e-6:
        return max(0.0, p_net_plan), max(0.0, -p_net_plan), q_plan

    # Search from planned p_net down to -max_dis for the smallest discharge meeting live_s_cap_kva
    candidates = np.linspace(p_net_plan, -max_dis, 65)
    best_p_net = p_net_plan
    best_q = q_plan
    best_s = s_plan

    for p_n in candidates:
        s_val, q_val = eval_pnet(float(p_n))
        if s_val <= live_s_cap_kva:
            return max(0.0, float(p_n)), max(0.0, -float(p_n)), q_val
        if s_val < best_s:
            best_s = s_val
            best_p_net = float(p_n)
            best_q = q_val

    return max(0.0, best_p_net), max(0.0, -best_p_net), best_q