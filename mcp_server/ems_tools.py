import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional
import numpy as np
import pandas as pd

from config import PlantSimulationConfig
from forecasting.conformal_2d import ConformalEllipse2D
from forecasting.train_dfl_policy import build_conformal_reserve_horizon
from optimizer.battery_env import BESSEnv, compute_4q_billing_kpis, get_tou_prices
from optimizer.socp_solver import FourQuadrantSOCPSolver, four_quadrant_realtime_guard
from diagnostics.pq_watchdog import WatchdogThresholds, evaluate_pq_watchdog
from diagnostics.cold_start_tsfm import forecast_cold_start_pq
from market.pv_spot_adr import simulate_pv_spot_adr_week
from onboarding.bill_compiler import compile_utility_bill
from onboarding.byod_pipeline import generate_sample_factory_csv, run_byod_plant_analysis
from onboarding.cfo_report import build_cfo_pdf_report, store_cfo_report
from agents.autonomy import create_proposal
PROCESSED_DIR = Path("data/processed")
STEPS_PER_WEEK = 672


def _set_fields(obj: Any, value: float, *names: str) -> None:
    """Set all matching Pydantic fields on obj without raising on undeclared aliases."""
    for field in names:
        if hasattr(obj, field):
            setattr(obj, field, value)


def _get_s_max_kva(bess: Any) -> float:
    """Read inverter apparent-power rating across possible config aliases."""
    for field in ("s_max_kva", "inverter_kva", "inverter_s_max_kva", "max_apparent_power_kva"):
        val = getattr(bess, field, None)
        if val is not None:
            return float(val)
    return float(bess.max_power_kw)


@lru_cache(maxsize=1)
def _load_artifacts() -> dict[str, Any]:
    """Load Nov-Dec forecasts, 7-way traces, conformal ellipses & DFL policy once in RAM."""
    summary_4q = json.loads((PROCESSED_DIR / "pq_benchmark_summary.json").read_text())
    traces_4q = pd.read_parquet(PROCESSED_DIR / "pq_benchmark_traces.parquet")
    traces_4q["timestamp"] = pd.to_datetime(traces_4q["timestamp"])
    traces_4q["month"] = traces_4q["timestamp"].dt.month

    npz = np.load(PROCESSED_DIR / "pq_forecasts.npz", allow_pickle=True)
    forecasts = {k: npz[k] for k in npz.files}
    forecasts["timestamps"] = pd.to_datetime(forecasts["timestamps"])

    policy_path = PROCESSED_DIR / "dfl_policy.json"
    dfl_policy = json.loads(policy_path.read_text())["policy"] if policy_path.exists() else None
    conf2d = ConformalEllipse2D.load(PROCESSED_DIR / "conformal_2d.npz")

    return {
        "summary_4q": summary_4q,
        "traces_4q": traces_4q,
        "forecasts": forecasts,
        "dfl_policy": dfl_policy,
        "conf2d": conf2d,
    }


def _apply_shift_schedule(
    p_arr: np.ndarray,
    q_arr: np.ndarray,
    hours: np.ndarray,
    start_hour: int,
    end_hour: int,
    delta_hours: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift active furnace load above idle floor from [start_hour, end_hour) by delta_hours."""
    p_out = p_arr.copy()
    q_out = q_arr.copy()
    step_shift = int(delta_hours * 4)
    if step_shift == 0:
        return p_out, q_out

    p_idle, q_idle = 15.0, 5.0
    in_win = (hours >= start_hour) & (hours < end_hour)
    p_excess = np.where(in_win, np.maximum(0.0, p_arr - p_idle), 0.0)
    q_excess = np.where(in_win, np.where(np.abs(q_arr) > q_idle, q_arr - np.sign(q_arr) * q_idle, 0.0), 0.0)

    # Remove excess from original window and add to shifted window (wrapped cleanly within the week)
    p_out = p_out - p_excess + np.roll(p_excess, step_shift)
    q_out = q_out - q_excess + np.roll(q_excess, step_shift)
    return np.maximum(0.0, p_out), q_out


def _run_1week_4q_sim(
    week_index: int,
    config: PlantSimulationConfig,
    load_spike_pct: float = 0.0,
    shift_start_hour: Optional[int] = None,
    shift_end_hour: Optional[int] = None,
    shift_delta_hours: int = 0,
    use_conformal_reserve: bool = True,
    capex_per_kwh: float = 320.0,
    include_chart_payload: bool = True,
) -> dict[str, Any]:
    """Execute exact closed-loop 1-week CLARABEL 4Q-SOCP vs. No-BESS baseline."""
    art = _load_artifacts()
    fc = art["forecasts"]
    dfl_policy = art["dfl_policy"]

    n_total = len(fc["actual_p"])
    max_week = max(0, (n_total - 1) // STEPS_PER_WEEK)
    wk = int(np.clip(week_index, 0, max_week))
    lo = wk * STEPS_PER_WEEK
    hi = min(lo + STEPS_PER_WEEK, n_total)
    n = hi - lo

    ts = fc["timestamps"][lo:hi]
    hours = ts.hour.to_numpy(dtype=np.int32)
    tou = get_tou_prices(ts, config.tariff)
    co2_g = np.asarray(config.tariff.hourly_co2_g_per_kwh, dtype=np.float64)[hours]

    scale = 1.0 + float(load_spike_pct) / 100.0
    actual_p = fc["actual_p"][lo:hi].astype(np.float64) * scale
    actual_q = fc["actual_q"][lo:hi].astype(np.float64) * scale

    p50_key = "dfl_p50" if "dfl_p50" in fc else "xgb_p50"
    q50_key = "dfl_q50" if "dfl_q50" in fc else "xgb_q50"
    p50_mat = fc[p50_key][lo:hi].astype(np.float64) * scale
    q50_mat = fc[q50_key][lo:hi].astype(np.float64) * scale
    s_ell_mat = fc["dfl_s_ell"][lo:hi].astype(np.float64) * scale if "dfl_s_ell" in fc else None
    prob_mat = fc["dfl_prob_surge"][lo:hi].astype(np.float64) if "dfl_prob_surge" in fc else None

    if shift_start_hour is not None and shift_end_hour is not None and shift_delta_hours != 0:
        actual_p, actual_q = _apply_shift_schedule(
            actual_p, actual_q, hours, int(shift_start_hour), int(shift_end_hour), int(shift_delta_hours)
        )
        # Shift forecast trajectories identically so the optimizer sees the planned schedule change
        step_shift = int(shift_delta_hours * 4)
        p50_mat = np.roll(p50_mat, step_shift, axis=0)
        q50_mat = np.roll(q50_mat, step_shift, axis=0)
        if s_ell_mat is not None:
            s_ell_mat = np.roll(s_ell_mat, step_shift, axis=0)
        if prob_mat is not None:
            prob_mat = np.roll(prob_mat, step_shift, axis=0)

    # 1. Baseline (No BESS) on the exact counterfactual load
    base_env = BESSEnv(config)
    b_p, b_s, b_pf, b_dis = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(n):
        out = base_env.step(actual_p[t], 0.0, 0.0, hour=int(hours[t]), actual_q_kvar=actual_q[t], cmd_q_kvar=0.0)
        b_p[t], b_s[t], b_pf[t], b_dis[t] = out["p_grid_kw"], out["s_grid_kva"], out["pf_grid"], 0.0
    base_kpi = compute_4q_billing_kpis(
        "no_bess", np.ones(n, dtype=np.int32), b_p, b_s, b_pf, actual_p, b_dis, tou, config, **base_env.get_4q_summary()
    )

    # 2. Live 4-Quadrant CLARABEL SOCP + Closed-Loop Guard
    solver = FourQuadrantSOCPSolver(config)
    env = BESSEnv(config)
    e_min = config.bess.soc_min * config.bess.capacity_kwh
    e_max = config.bess.soc_max * config.bess.capacity_kwh
    use_pol = use_conformal_reserve and (dfl_policy is not None) and (s_ell_mat is not None) and (prob_mat is not None)
    eff_s_dct = float(dfl_policy["s_dct_kva"]) * scale if use_pol else 435.0 * scale

    p_g, q_g, s_g, pf_g, p_net_arr, q_inv_arr, dis_a, soc_arr = (
        np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
        np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
    )
    reopt_every = 4
    cached_ch = np.zeros(reopt_every)
    cached_dis = np.zeros(reopt_every)
    target_s = eff_s_dct

    t0 = time.perf_counter()
    for t in range(n):
        step_in_block = t % reopt_every
        if step_in_block == 0:
            H = min(config.horizon_steps, n - t)
            live_floor = max(env.peak_s_so_far_kva, eff_s_dct)
            e_res, w_res = None, 0.0
            if use_pol:
                e_res = build_conformal_reserve_horizon(
                    s_ell_mat[t, :H],
                    prob_mat[t, :H],
                    live_floor,
                    e_min,
                    e_max,
                    ell_scale=float(dfl_policy["ell_scale"]),
                    energy_gain=float(dfl_policy["energy_gain"]),
                    surge_gain_kwh=float(dfl_policy["surge_gain_kwh"]),
                )
                w_res = float(dfl_policy["w_res_per_kwh_h"])

            c_p, d_p, _, target_s = solver.solve(
                p50_mat[t, :H],
                q50_mat[t, :H],
                tou[t : t + H],
                env.soc_kwh,
                live_floor,
                co2_g_per_kwh_horizon=co2_g[t : t + H],
                terminal_soc_value=config.tariff.mid_peak_rate,
                e_reserve_horizon=e_res,
                w_res_per_kwh_h=w_res,
            )
            cached_ch = c_p[:reopt_every]
            cached_dis = d_p[:reopt_every]

        live_cap = max(env.peak_s_so_far_kva, target_s)
        c, d, q = four_quadrant_realtime_guard(
            actual_p[t],
            actual_q[t],
            float(cached_ch[min(step_in_block, len(cached_ch) - 1)]),
            float(cached_dis[min(step_in_block, len(cached_dis) - 1)]),
            env.soc_kwh,
            live_cap,
            config,
        )
        out = env.step(actual_p[t], c, d, hour=int(hours[t]), actual_q_kvar=actual_q[t], cmd_q_kvar=q)
        p_g[t] = out["p_grid_kw"]
        q_g[t] = out["q_grid_kvar"]
        s_g[t] = out["s_grid_kva"]
        pf_g[t] = out["pf_grid"]
        p_net_arr[t] = out["p_charge_kw"] - out["p_discharge_kw"]
        q_inv_arr[t] = out["q_inv_kvar"]
        dis_a[t] = out["p_discharge_kw"]
        soc_arr[t] = out["soc_pct"]

    solve_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    opt_kpi = compute_4q_billing_kpis(
        "4q_socp_live", np.ones(n, dtype=np.int32), p_g, s_g, pf_g, actual_p, dis_a, tou, config, **env.get_4q_summary()
    )

    # Split annualization: 52x weekly energy/PF/deg/carbon savings + 12x monthly kVA demand savings
    weekly_non_dem_base = base_kpi["total_cost_usd"] - base_kpi["demand_cost_kva_usd"]
    weekly_non_dem_opt = opt_kpi["total_cost_usd"] - opt_kpi["demand_cost_kva_usd"]
    annual_savings = 52.0 * (weekly_non_dem_base - weekly_non_dem_opt) + 12.0 * (
        base_kpi["demand_cost_kva_usd"] - opt_kpi["demand_cost_kva_usd"]
    )
    capex_usd = config.bess.capacity_kwh * float(capex_per_kwh)
    payback_yrs = round(capex_usd / annual_savings, 2) if annual_savings > 1.0 else None
    s_max_val = _get_s_max_kva(config.bess)

    result: dict[str, Any] = {
        "week_index": wk,
        "window_start": str(ts[0]),
        "window_end": str(ts[-1]),
        "solve_time_ms": solve_ms,
        "hardware": {
            "capacity_kwh": config.bess.capacity_kwh,
            "s_max_kva": s_max_val,
            "capex_per_kwh_usd": capex_per_kwh,
            "total_capex_usd": round(capex_usd, 2),
        },
        "baseline_no_bess": base_kpi,
        "optimized_4q_socp": opt_kpi,
        "delta": {
            "week_bill_saved_usd": round(base_kpi["total_cost_usd"] - opt_kpi["total_cost_usd"], 2),
            "week_savings_pct": round(
                ((base_kpi["total_cost_usd"] - opt_kpi["total_cost_usd"]) / max(base_kpi["total_cost_usd"], 1e-6)) * 100.0,
                2,
            ),
            "peak_kva_shaved": round(base_kpi["avg_monthly_peak_kva"] - opt_kpi["avg_monthly_peak_kva"], 1),
            "pf_violations_eliminated_pct": round(base_kpi["pf_violation_pct"] - opt_kpi["pf_violation_pct"], 2),
            "annualized_savings_usd": round(annual_savings, 2),
            "simple_payback_years": payback_yrs,
        },
    }

    if include_chart_payload:
        # Downsample 2x (every 30 min = 336 pts) for crisp UI charts while keeping full P-Q envelope
        stride = 2
        result["chart_payload"] = {
            "type": "4q_counterfactual",
            "s_max_kva": s_max_val,
            "timestamps": [str(t)[5:16] for t in ts[::stride]],
            "baseline_s_kva": np.round(b_s[::stride], 1).tolist(),
            "optimized_s_kva": np.round(s_g[::stride], 1).tolist(),
            "baseline_pf": np.round(b_pf[::stride], 3).tolist(),
            "optimized_pf": np.round(pf_g[::stride], 3).tolist(),
            "soc_pct": np.round(soc_arr[::stride], 1).tolist(),
            "pq_circle_points": [
                [
                    float(np.trunc(p_net_arr[i] * 10.0) / 10.0),
                    float(np.trunc(q_inv_arr[i] * 10.0) / 10.0),
                ]
                for i in range(0, n, stride)
            ],
        }

    return result


# ==============================================================================
# PUBLIC MCP TOOLS (Shared by FastMCP/MCPServer, Energy Copilot, and FastAPI)
# ==============================================================================


def compare_4q_controllers(sort_by: str = "total_cost_usd") -> dict[str, Any]:
    """Compare all 7 Nov-Dec 4-Quadrant holdout controllers with Oracle capture ratios."""
    art = _load_artifacts()
    rows = [dict(r) for r in art["summary_4q"]]
    oracle = next((r for r in rows if r["controller"] == "oracle_socp"), None)
    oracle_sav = oracle["savings_usd"] if oracle else 1.0

    for r in rows:
        r["oracle_capture_pct"] = round((r["savings_usd"] / max(oracle_sav, 1e-6)) * 100.0, 1)

    valid_keys = {
        "total_cost_usd", "savings_usd", "avg_monthly_peak_kva",
        "pf_violation_pct", "equivalent_full_cycles", "energy_cost_usd",
    }
    key = sort_by if sort_by in valid_keys else "total_cost_usd"
    reverse = key == "savings_usd"
    rows_sorted = sorted(rows, key=lambda x: x.get(key, 0.0), reverse=reverse)

    return {
        "dataset": "UCI Steel #851 Nov-Dec Holdout (5,856 x 15-min intervals)",
        "hardware": "500 kWh / 250 kVA 4-Quadrant BESS",
        "sorted_by": key,
        "controllers": rows_sorted,
    }


def diagnose_peak_ratchet(controller: str = "dfl_conformal_socp", month: int = 11) -> dict[str, Any]:
    """Perform root-cause autopsy on a monthly kVA peak ratchet event vs. the 4Q Oracle."""
    art = _load_artifacts()
    df = art["traces_4q"]
    valid_ctrls = sorted(df["controller"].unique().tolist())
    if controller not in valid_ctrls:
        return {"error": f"Unknown controller '{controller}'. Valid options: {valid_ctrls}"}
    if month not in (11, 12):
        return {"error": "Holdout months available are 11 (November) and 12 (December)."}

    sub = df[(df["controller"] == controller) & (df["month"] == month)].reset_index(drop=True)
    ora = df[(df["controller"] == "oracle_socp") & (df["month"] == month)].reset_index(drop=True)

    pk_idx = int(sub["s_grid_kva"].idxmax())
    row = sub.loc[pk_idx]
    ora_pk_idx = int(ora["s_grid_kva"].idxmax())
    ora_pk_val = float(ora.loc[ora_pk_idx, "s_grid_kva"])
    gap_kva = float(row["s_grid_kva"]) - ora_pk_val

    # Classify exact physical failure mode
    p_net = float(row["p_charge_kw"] - row["p_discharge_kw"])
    s_inv = float(np.hypot(p_net, float(row["q_inv_kvar"])))
    if gap_kva <= 10.0:
        root_cause = "NEAR_ORACLE_OPTIMAL"
        explanation = "Peak is within 10 kVA of the theoretical perfect-foresight 4Q Oracle."
    elif float(row["soc_pct"]) <= 11.5:
        root_cause = "SOC_STARVATION_AFTER_ARBITRAGE"
        explanation = (
            f"Battery hit minimum SoC ({row['soc_pct']:.1f}%) after earlier on-peak ToU arbitrage "
            f"before the {row['actual_s_kva']:.1f} kVA surge, leaving only {row['p_discharge_kw']:.1f} kW "
            f"of active discharge headroom. Enable or increase the 2D conformal SoC reserve."
        )
    elif s_inv >= 245.0:
        root_cause = "INVERTER_CAPABILITY_CIRCLE_SATURATION"
        explanation = (
            f"Inverter saturated at {s_inv:.1f} kVA on the 250 kVA capability circle while splitting active "
            f"({row['p_discharge_kw']:.1f} kW) and reactive ({row['q_inv_kvar']:.1f} kVAr) compensation."
        )
    else:
        root_cause = "SUPERVISORY_TARGET_CAP_LIMIT"
        explanation = (
            f"Battery still had {row['soc_pct']:.1f}% SoC available, but discharged only {row['p_discharge_kw']:.1f} kW "
            f"because live supervisory demand target capped shave aggressiveness."
        )

    lo = max(0, pk_idx - 6)
    hi = min(len(sub) - 1, pk_idx + 2)
    cfg_t = PlantSimulationConfig().tariff
    on_pk = float(getattr(cfg_t, "on_peak_rate", 0.20))
    off_pk = float(getattr(cfg_t, "off_peak_rate", 0.08))

    def _tou_period(price: float) -> str:
        if price >= on_pk - 1e-4:
            return "ON_PEAK"
        if price <= off_pk + 1e-4:
            return "OFF_PEAK"
        return "MID_PEAK"

    lo = max(0, pk_idx - 6)
    hi = min(len(sub) - 1, pk_idx + 2)
    window = [
        {
            "timestamp": str(sub.loc[i, "timestamp"])[5:16],
            "tou_price": round(float(sub.loc[i, "tou_price"]), 2),
            "actual_s_kva": round(float(sub.loc[i, "actual_s_kva"]), 1),
            "grid_s_kva": round(float(sub.loc[i, "s_grid_kva"]), 1),
            "soc_pct": round(float(sub.loc[i, "soc_pct"]), 1),
            "p_discharge_kw": round(float(sub.loc[i, "p_discharge_kw"]), 1),
            "q_inv_kvar": round(float(sub.loc[i, "q_inv_kvar"]), 1),
            "pf_grid": round(float(sub.loc[i, "pf_grid"]), 3),
        }
        for i in range(lo, hi + 1)
    ]

    return {
        "controller": controller,
        "month": month,
        "peak_timestamp": str(row["timestamp"]),
        "peak_grid_kva": round(float(row["s_grid_kva"]), 1),
        "oracle_peak_kva": round(ora_pk_val, 1),
        "gap_to_oracle_kva": round(gap_kva, 1),
        "gap_monthly_cost_usd": round(max(0.0, gap_kva) * 18.0, 2),
        "actual_plant_s_kva": round(float(row["actual_s_kva"]), 1),
        "soc_at_peak_pct": round(float(row["soc_pct"]), 1),
        "inverter_utilization_kva": round(s_inv, 1),
        "root_cause": root_cause,
        "explanation": explanation,
        "context_window": window,
    }


def run_4q_counterfactual(
    week_index: int = 2,
    capacity_kwh: float = 500.0,
    s_max_kva: float = 250.0,
    load_spike_pct: float = 0.0,
    tariff_peak_mult: float = 1.0,
    demand_charge_per_kva: float = 18.0,
    pf_penalty_per_kvarh: float = 0.04,
    carbon_price_per_tonne: float = 0.0,
    shift_start_hour: Optional[int] = None,
    shift_end_hour: Optional[int] = None,
    shift_delta_hours: int = 0,
    use_conformal_reserve: bool = True,
    capex_per_kwh: float = 320.0,
) -> dict[str, Any]:
    """Run a live 1-week CLARABEL 4Q-SOCP stress test (hardware, tariff, surge, or shift move)."""
    cfg = PlantSimulationConfig()
    s_kva = float(np.clip(s_max_kva, 50.0, 1000.0))
    cfg.bess.capacity_kwh = float(np.clip(capacity_kwh, 100.0, 2500.0))
    cfg.bess.max_power_kw = float(min(s_kva, cfg.bess.capacity_kwh))
    _set_fields(cfg.bess, s_kva, "s_max_kva", "inverter_kva", "inverter_s_max_kva", "max_apparent_power_kva")

    if hasattr(cfg.tariff, "on_peak_rate"):
        cfg.tariff.on_peak_rate = round(
            cfg.tariff.on_peak_rate * float(np.clip(tariff_peak_mult, 0.5, 3.0)), 4
        )
    _set_fields(
        cfg.tariff,
        float(np.clip(demand_charge_per_kva, 5.0, 60.0)),
        "demand_charge_per_kva",
        "demand_charge_per_kw",
    )
    _set_fields(cfg.tariff, float(np.clip(pf_penalty_per_kvarh, 0.0, 0.50)), "pf_penalty_per_kvarh")
    _set_fields(cfg.tariff, float(np.clip(carbon_price_per_tonne, 0.0, 250.0)), "carbon_price_per_tonne")

    return _run_1week_4q_sim(
        week_index=week_index,
        config=cfg,
        load_spike_pct=load_spike_pct,
        shift_start_hour=shift_start_hour,
        shift_end_hour=shift_end_hour,
        shift_delta_hours=shift_delta_hours,
        use_conformal_reserve=use_conformal_reserve,
        capex_per_kwh=capex_per_kwh,
        include_chart_payload=True,
    )


def audit_power_quality_anomalies(week_index: int = 2, mahalanobis_ratio_thresh: float = 1.0) -> dict[str, Any]:
    """Audit PF < 0.90 episodes and 2D Mahalanobis Conformal Ellipse anomalies on a selected week."""
    art = _load_artifacts()
    fc = art["forecasts"]
    conf2d: ConformalEllipse2D = art["conf2d"]

    n_total = len(fc["actual_p"])
    max_week = max(0, (n_total - 1) // STEPS_PER_WEEK)
    wk = int(np.clip(week_index, 0, max_week))
    lo = wk * STEPS_PER_WEEK
    hi = min(lo + STEPS_PER_WEEK, n_total)

    ts = fc["timestamps"][lo:hi]
    p_act = fc["actual_p"][lo:hi].astype(np.float64)
    q_act = fc["actual_q"][lo:hi].astype(np.float64)
    s_act = np.hypot(p_act, q_act)
    pf_act = np.divide(p_act, s_act, out=np.ones_like(p_act), where=s_act > 1e-3)

    # 15-min ahead (h=0) residual scored against calibrated 2D Conformal Ellipse
    p_pred = fc["dfl_p50"][lo:hi, 0].astype(np.float64)
    q_pred = fc["dfl_q50"][lo:hi, 0].astype(np.float64)
    res = np.stack([p_act - p_pred, q_act - q_pred], axis=-1) - conf2d.mean[0]
    inv_cov0 = conf2d.inv_cov[0]
    m_dist = np.sqrt(np.maximum(0.0, np.einsum("ni,ij,nj->n", res, inv_cov0, res)))
    m_ratio = m_dist / float(conf2d.radii[0])

    active = p_act > 20.0
    pf_bad = active & (pf_act < 0.90)
    anom_idx = np.where((m_ratio > float(mahalanobis_ratio_thresh)) & active)[0]

    # Top 5 worst power-quality / conformal anomaly timestamps
    top_order = anom_idx[np.argsort(m_ratio[anom_idx])[::-1][:5]] if len(anom_idx) > 0 else []
    top_events = [
        {
            "timestamp": str(ts[i]),
            "actual_p_kw": round(float(p_act[i]), 1),
            "actual_q_kvar": round(float(q_act[i]), 1),
            "actual_s_kva": round(float(s_act[i]), 1),
            "power_factor": round(float(pf_act[i]), 3),
            "conformal_ellipse_ratio": round(float(m_ratio[i]), 2),
        }
        for i in top_order
    ]

    return {
        "week_index": wk,
        "window_start": str(ts[0]),
        "window_end": str(ts[-1]),
        "active_intervals": int(np.sum(active)),
        "pf_below_90_pct": round(float(np.mean(pf_bad[active]) * 100.0), 2) if np.any(active) else 0.0,
        "worst_active_pf": round(float(np.min(pf_act[active])), 3) if np.any(active) else 1.0,
        "peak_lagging_q_kvar": round(float(np.max(q_act)), 1),
        "conformal_anomaly_count": int(len(anom_idx)),
        "conformal_anomaly_pct": round(float(len(anom_idx) / max(int(np.sum(active)), 1) * 100.0), 2),
        "top_anomaly_events": top_events,
    }


def recommend_bess_sizing(
    capex_per_kwh: float = 320.0,
    demand_charge_per_kva: float = 18.0,
    pf_penalty_per_kvarh: float = 0.04,
    max_payback_years: float = 4.0,
) -> dict[str, Any]:
    """Run a live 4-config 4Q-SOCP hardware sizing sweep on the peak week to recommend optimal BESS size."""
    candidates = [
        (250.0, 200.0),
        (500.0, 250.0),
        (750.0, 250.0),
        (1000.0, 350.0),
    ]
    rows = []
    for cap_kwh, s_kva in candidates:
        cfg = PlantSimulationConfig()
        cfg.bess.capacity_kwh = cap_kwh
        cfg.bess.max_power_kw = min(s_kva, cap_kwh)
        _set_fields(cfg.bess, s_kva, "s_max_kva", "inverter_kva", "inverter_s_max_kva", "max_apparent_power_kva")
        _set_fields(cfg.tariff, float(demand_charge_per_kva), "demand_charge_per_kva", "demand_charge_per_kw")
        _set_fields(cfg.tariff, float(pf_penalty_per_kvarh), "pf_penalty_per_kvarh")

        # Evaluate on Week 2 (Nov 15-21, contains major evening & furnace surges)
        sim = _run_1week_4q_sim(
            week_index=2,
            config=cfg,
            capex_per_kwh=capex_per_kwh,
            include_chart_payload=False,
        )
        rows.append({
            "capacity_kwh": cap_kwh,
            "s_max_kva": s_kva,
            "capex_usd": sim["hardware"]["total_capex_usd"],
            "peak_kva": sim["optimized_4q_socp"]["avg_monthly_peak_kva"],
            "pf_violation_pct": sim["optimized_4q_socp"]["pf_violation_pct"],
            "annual_savings_usd": sim["delta"]["annualized_savings_usd"],
            "simple_payback_years": sim["delta"]["simple_payback_years"],
        })

    qualifying = [
        r for r in rows
        if r["simple_payback_years"] is not None and r["simple_payback_years"] <= max_payback_years
    ]
    best_roi = min(rows, key=lambda r: r["simple_payback_years"] or 999.0)
    best_savings = max(qualifying or rows, key=lambda r: r["annual_savings_usd"])

    return {
        "assumptions": {
            "capex_per_kwh_usd": capex_per_kwh,
            "demand_charge_per_kva_usd": demand_charge_per_kva,
            "pf_penalty_per_kvarh_usd": pf_penalty_per_kvarh,
            "max_payback_years": max_payback_years,
        },
        "fastest_payback_option": best_roi,
        "best_savings_within_payback_target": best_savings,
        "all_configurations": rows,
    }

def diagnose_pq_faults(week_index: int = 2, mahalanobis_ratio_thresh: float = 1.0) -> dict[str, Any]:
    """Run SCADA Power-Quality Fault Watchdog (capacitor trips, inductive drift, meter corruption)."""
    art = _load_artifacts()
    fc = art["forecasts"]
    conf2d: ConformalEllipse2D = art["conf2d"]

    n_total = len(fc["actual_p"])
    wk = int(np.clip(week_index, 0, max(0, (n_total - 1) // STEPS_PER_WEEK)))
    lo = wk * STEPS_PER_WEEK
    hi = min(lo + STEPS_PER_WEEK, n_total)

    res = evaluate_pq_watchdog(
        timestamps=fc["timestamps"][lo:hi].to_numpy(),
        p_actual=fc["actual_p"][lo:hi],
        q_actual=fc["actual_q"][lo:hi],
        p_pred=fc["dfl_p50"][lo:hi, 0],
        q_pred=fc["dfl_q50"][lo:hi, 0],
        conformal_mean=conf2d.mean[0],
        conformal_inv_cov=conf2d.inv_cov[0],
        conformal_radius=float(conf2d.radii[0]),
        thresholds=WatchdogThresholds(mahalanobis_ratio_thresh=float(mahalanobis_ratio_thresh)),
    )
    res["week_index"] = wk
    return res


def forecast_cold_start_site(
    history_days: int = 7,
    horizon_steps: int = 96,
    prefer_tsfm: bool = True,
) -> dict[str, Any]:
    """Simulate Day-1 onboarding with limited meter history using Chronos-2 zero-shot TSFM."""
    art = _load_artifacts()
    fc = art["forecasts"]
    n_steps = int(np.clip(history_days * 96, 96, len(fc["actual_p"])))

    return forecast_cold_start_pq(
        timestamps=fc["timestamps"][:n_steps],
        p_history_kw=fc["actual_p"][:n_steps],
        q_history_kvar=fc["actual_q"][:n_steps],
        horizon_steps=int(np.clip(horizon_steps, 4, 192)),
        prefer_tsfm=prefer_tsfm,
    )

def run_market_pv_adr_simulation(
    week_index: int = 2,
    pv_capacity_kw: float = 250.0,
    capacity_kwh: float = 500.0,
    s_max_kva: float = 250.0,
    spot_volatility: float = 1.5,
    export_feed_in_rate: float = 0.05,
    adr_bid_kw: float = 150.0,
    adr_payout_per_kwh: float = 0.85,
    adr_start_hour: int = 17,
    adr_end_hour: int = 20,
    allow_grid_export: bool = True,
    agent_mode: str = "safe_rl",
) -> dict[str, Any]:
    """Run a 1-week Solar PV + Volatile Spot + OpenADR simulation with Beta-PPO Safe-RL & CLARABEL shield."""
    art = _load_artifacts()
    fc = art["forecasts"]

    n_total = len(fc["actual_p"])
    wk = int(np.clip(week_index, 0, max(0, (n_total - 1) // STEPS_PER_WEEK)))
    lo = wk * STEPS_PER_WEEK
    hi = min(lo + STEPS_PER_WEEK, n_total)

    cfg = PlantSimulationConfig()
    s_kva = float(np.clip(s_max_kva, 50.0, 1000.0))
    cfg.bess.capacity_kwh = float(np.clip(capacity_kwh, 100.0, 2500.0))
    cfg.bess.max_power_kw = float(min(s_kva, cfg.bess.capacity_kwh))
    _set_fields(cfg.bess, s_kva, "s_max_kva", "inverter_kva", "inverter_s_max_kva", "max_apparent_power_kva")

    p50_key = "dfl_p50" if "dfl_p50" in fc else "xgb_p50"
    q50_key = "dfl_q50" if "dfl_q50" in fc else "xgb_q50"

    return simulate_pv_spot_adr_week(
        timestamps=fc["timestamps"][lo:hi],
        actual_p=fc["actual_p"][lo:hi].astype(np.float64),
        actual_q=fc["actual_q"][lo:hi].astype(np.float64),
        p50_mat=fc[p50_key][lo:hi].astype(np.float64),
        q50_mat=fc[q50_key][lo:hi].astype(np.float64),
        config=cfg,
        week_index=wk,
        pv_capacity_kw=float(np.clip(pv_capacity_kw, 0.0, 1500.0)),
        spot_volatility=float(np.clip(spot_volatility, 1.0, 3.0)),
        export_feed_in_rate=float(np.clip(export_feed_in_rate, 0.0, 0.30)),
        adr_bid_kw=float(np.clip(adr_bid_kw, 0.0, 500.0)),
        adr_payout_per_kwh=float(np.clip(adr_payout_per_kwh, 0.0, 5.0)),
        adr_start_hour=int(np.clip(adr_start_hour, 0, 22)),
        adr_end_hour=int(np.clip(adr_end_hour, 1, 24)),
        allow_grid_export=bool(allow_grid_export),
        agent_mode="manual" if agent_mode == "manual" else "safe_rl",
    )

def run_cold_start_forecast(
    history_days: int = 7,
    horizon_steps: int = 48,
    prefer_tsfm: bool = True,
) -> dict[str, Any]:
    """Run Day-1 zero-shot Chronos-2 cold-start forecast and 30-day XGBoost promotion check (compact for Copilot)."""
    res = forecast_cold_start_site(
        history_days=history_days,
        horizon_steps=horizon_steps,
        prefer_tsfm=prefer_tsfm,
    )
    # Strip raw per-interval forecast arrays so LLM context stays concise
    res.pop("forecast", None)
    return res


def compile_utility_tariff_from_text(
    bill_text: str,
    shift_notes: str = "",
    plant_name: str = "Industrial Plant",
) -> dict[str, Any]:
    """Compile pasted utility tariff clauses and operator shift notes into a validated CompiledPlantSpec."""
    # Uses deterministic regex compiler inside Copilot to avoid nested LLM recursion/timeouts
    spec = compile_utility_bill(
        bill_text=bill_text,
        shift_notes=shift_notes,
        plant_name=plant_name,
        provider="regex",
    )
    return spec.model_dump()


def run_byod_feasibility_and_report(
    bill_text: str = "",
    shift_notes: str = "",
    plant_name: str = "Industrial Plant",
    csv_text: str = "",
    sample_days: int = 14,
    capex_per_kwh: float = 320.0,
    max_payback_years: float = 4.0,
) -> dict[str, Any]:
    """
    End-to-end Pillar 1 Copilot tool: compile utility tariff + shift notes, ingest pasted or sample
    15-min factory CSV, run SCADA Watchdog + 4-size CLARABEL 4Q-SOCP sweep, generate downloadable
    CFO PDF report, and return chart_payload for 1-click dashboard syncing.
    """
    spec = compile_utility_bill(
        bill_text=bill_text,
        shift_notes=shift_notes,
        plant_name=plant_name,
        provider="regex",
    )
    if csv_text.strip():
        csv_bytes = csv_text.encode("utf-8")
    else:
        csv_bytes = generate_sample_factory_csv(days=int(np.clip(sample_days, 3, 45))).encode("utf-8")

    result = run_byod_plant_analysis(
        csv_bytes=csv_bytes,
        spec=spec,
        capex_per_kwh=float(np.clip(capex_per_kwh, 150.0, 900.0)),
        max_payback_years=float(np.clip(max_payback_years, 1.0, 15.0)),
    )
    pdf_bytes = build_cfo_pdf_report(result)
    report_id = store_cfo_report(spec.plant_name, pdf_bytes)
    result["report_id"] = report_id
    result["report_download_url"] = f"/api/onboarding/report/{report_id}"
    return result

def propose_dispatch_action(
    action_type: str,
    title: str,
    rationale: str,
    target_tab: str = "4q",
    week_index: int = 2,
    s_max_kva: float = 300.0,
    capacity_kwh: float = 600.0,
    adr_bid_kw: float = 0.0,
    shift_start_hour: int = 14,
    shift_end_hour: int = 18,
    shift_delta_hours: int = 0,
    estimated_impact_usd: float = 0.0,
) -> dict[str, Any]:
    """Submit a physics-verified operational dispatch proposal for Human-in-the-Loop operator approval."""
    params = {
        "week_index": int(week_index),
        "s_max_kva": float(s_max_kva),
        "capacity_kwh": float(capacity_kwh),
        "adr_bid_kw": float(adr_bid_kw),
        "shift_start_hour": int(shift_start_hour),
        "shift_end_hour": int(shift_end_hour),
        "shift_delta_hours": int(shift_delta_hours),
    }
    return create_proposal(
        action_type=action_type,  # type: ignore[arg-type]
        title=title,
        rationale=rationale,
        parameters=params,
        estimated_impact_usd=estimated_impact_usd if estimated_impact_usd != 0.0 else None,
        target_tab=target_tab if target_tab in {"4q", "market", "onboard"} else "4q",  # type: ignore[arg-type]
    )

# Tool registry & OpenAI/Ollama/Gemini-compatible JSON schemas for agents/copilot.py
TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "compare_4q_controllers": compare_4q_controllers,
    "diagnose_peak_ratchet": diagnose_peak_ratchet,
    "run_4q_counterfactual": run_4q_counterfactual,
    "audit_power_quality_anomalies": audit_power_quality_anomalies,
    "diagnose_pq_faults": diagnose_pq_faults,
    "recommend_bess_sizing": recommend_bess_sizing,
    "run_market_pv_adr_simulation": run_market_pv_adr_simulation,
    "run_cold_start_forecast": run_cold_start_forecast,
    "compile_utility_tariff_from_text": compile_utility_tariff_from_text,
    "run_byod_feasibility_and_report": run_byod_feasibility_and_report,
    "propose_dispatch_action": propose_dispatch_action,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "compare_4q_controllers",
            "description": "Compare all 7 Nov-Dec 4-Quadrant holdout controllers (No-BESS, Active-Only MPC, XGB SOCP, MultiTask SOCP, DFL SOCP, DFL-Conformal SOCP, Oracle SOCP) on total cost, savings, kVA peak, PF violations, and Oracle capture %.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sort_by": {
                        "type": "string",
                        "enum": [
                            "total_cost_usd",
                            "savings_usd",
                            "avg_monthly_peak_kva",
                            "pf_violation_pct",
                            "equivalent_full_cycles",
                        ],
                        "description": "Metric to sort controllers by.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnose_peak_ratchet",
            "description": "Run root-cause autopsy on a monthly kVA peak ratchet event for a controller (month 11 or 12) vs. Oracle, diagnosing SoC starvation, inverter saturation, or cap limits.",
            "parameters": {
                "type": "object",
                "properties": {
                    "controller": {
                        "type": "string",
                        "description": "Controller name, e.g. dfl_conformal_socp, xgb_indep_socp, active_only_mpc.",
                    },
                    "month": {
                        "type": "integer",
                        "enum": [11, 12],
                        "description": "Holdout month (11=Nov, 12=Dec).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_4q_counterfactual",
            "description": "Run a live 1-week CLARABEL 4-Quadrant SOCP simulation with custom battery sizing, furnace load spikes, tariff multipliers, carbon price, PF penalty, or rescheduling a furnace shift window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "week_index": {"type": "integer", "description": "Holdout week index 0-8 (default 2 = Nov 15-21 peak week)."},
                    "capacity_kwh": {"type": "number", "description": "BESS energy capacity in kWh (default 500)."},
                    "s_max_kva": {"type": "number", "description": "4-quadrant inverter apparent power radius in kVA (default 250)."},
                    "load_spike_pct": {"type": "number", "description": "Percentage surge applied to P and Q loads (e.g. 15 for +15%)."},
                    "tariff_peak_mult": {"type": "number", "description": "Multiplier on on-peak ToU tariff (e.g. 1.25 for +25%)."},
                    "demand_charge_per_kva": {"type": "number", "description": "Monthly kVA demand charge ($/kVA, default 18)."},
                    "pf_penalty_per_kvarh": {"type": "number", "description": "Excess reactive power surcharge below PF 0.90 ($/kVArh, default 0.04)."},
                    "carbon_price_per_tonne": {"type": "number", "description": "Scope 2 carbon price ($/tonne CO2, default 0)."},
                    "shift_start_hour": {"type": "integer", "description": "Start hour (0-23) of furnace shift window to reschedule."},
                    "shift_end_hour": {"type": "integer", "description": "End hour (1-24) of furnace shift window to reschedule."},
                    "shift_delta_hours": {"type": "integer", "description": "Hours to move the shift window (e.g. +8 moves afternoon to night)."},
                    "use_conformal_reserve": {"type": "boolean", "description": "Whether to enable 2D conformal dynamic SoC reserve (default true)."},
                    "capex_per_kwh": {"type": "number", "description": "Turnkey BESS CapEx in $/kWh (default 320)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_power_quality_anomalies",
            "description": "Audit reactive power lag, PF < 0.90 violation rates, and 2D Mahalanobis Conformal Ellipse anomalies for a holdout week.",
            "parameters": {
                "type": "object",
                "properties": {
                    "week_index": {"type": "integer", "description": "Holdout week index 0-8 (default 2)."},
                    "mahalanobis_ratio_thresh": {
                        "type": "number",
                        "description": "Conformal radius multiplier threshold (1.0 = 90% ellipse boundary).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnose_pq_faults",
            "description": "Diagnose power-quality faults, including capacitor-bank trips, inductive drift, and meter corruption, using the SCADA watchdog and 2D conformal anomaly detection.",
            "parameters": {
                "type": "object",
                "properties": {
                    "week_index": {"type": "integer", "description": "Holdout week index 0-8 (default 2)."},
                    "mahalanobis_ratio_thresh": {
                        "type": "number",
                        "description": "Conformal radius multiplier threshold (default 1.0).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_bess_sizing",
            "description": "Evaluate 4 BESS hardware sizes (250-1000 kWh) with live 4Q-SOCP under custom CapEx and tariff assumptions to recommend fastest payback and max savings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "capex_per_kwh": {"type": "number", "description": "Turnkey CapEx in $/kWh (default 320)."},
                    "demand_charge_per_kva": {"type": "number", "description": "Monthly kVA demand charge ($/kVA, default 18)."},
                    "pf_penalty_per_kvarh": {"type": "number", "description": "PF penalty rate ($/kVArh, default 0.04)."},
                    "max_payback_years": {"type": "number", "description": "Target maximum simple payback in years (default 4.0)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_market_pv_adr_simulation",
            "description": (
                "Simulate behind-the-meter Solar PV, volatile wholesale spot pricing, and OpenADR "
                "curtailment bidding with a trained Beta-PPO Safe-RL market agent shielded by "
                "CLARABEL 4Q-SOCP, plus a 3-way benchmark against Static MPC and Unshielded RL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "week_index": {
                        "type": "integer",
                        "description": "Holdout week 0-8 (default 2).",
                    },
                    "pv_capacity_kw": {
                        "type": "number",
                        "description": "Rooftop Solar PV nameplate in kW (default 250).",
                    },
                    "capacity_kwh": {
                        "type": "number",
                        "description": "BESS capacity in kWh (default 500).",
                    },
                    "s_max_kva": {
                        "type": "number",
                        "description": "Inverter rating in kVA (default 250).",
                    },
                    "spot_volatility": {
                        "type": "number",
                        "description": "Spot price volatility multiplier 1.0-3.0 (default 1.5).",
                    },
                    "export_feed_in_rate": {
                        "type": "number",
                        "description": "Surplus PV export feed-in rate in $/kWh (default 0.05).",
                    },
                    "adr_bid_kw": {
                        "type": "number",
                        "description": "Manual OpenADR curtailment bid in kW (used only when agent_mode='manual', default 150).",
                    },
                    "adr_payout_per_kwh": {
                        "type": "number",
                        "description": "ADR curtailment payout in $/kWh (default 0.85).",
                    },
                    "adr_start_hour": {
                        "type": "integer",
                        "description": "OpenADR event start hour 0-22 (default 17).",
                    },
                    "adr_end_hour": {
                        "type": "integer",
                        "description": "OpenADR event end hour 1-24 (default 20).",
                    },
                    "allow_grid_export": {
                        "type": "boolean",
                        "description": "Whether surplus PV can export to the grid (default true).",
                    },
                    "agent_mode": {
                        "type": "string",
                        "enum": ["safe_rl", "manual"],
                        "description": "Use autonomous Beta-PPO Safe-RL agent (default) or manual adr_bid_kw override.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cold_start_forecast",
            "description": (
                "Simulate Day-1 plant onboarding with limited meter history using zero-shot Chronos-2 "
                "multivariate (P, Q) forecasting and check whether the site meets the 30-day promotion "
                "gate for site-tuned two-regime XGBoost."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "history_days": {
                        "type": "integer",
                        "description": "Days of available 15-min meter history (1-60, default 7; >=30 triggers XGBoost promotion).",
                    },
                    "horizon_steps": {
                        "type": "integer",
                        "description": "15-minute forecast steps ahead (4-192, default 48 = 12 hours).",
                    },
                    "prefer_tsfm": {
                        "type": "boolean",
                        "description": "Use zero-shot Chronos-2 when true (default true), or fast seasonal fallback when false.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compile_utility_tariff_from_text",
            "description": (
                "Parse unstructured utility bill text (kVA/kW demand charges, ToU rates, PF penalty clauses) "
                "and operator furnace shift notes into a validated industrial tariff specification."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "bill_text": {
                        "type": "string",
                        "description": "Pasted utility tariff schedule or bill clauses.",
                    },
                    "shift_notes": {
                        "type": "string",
                        "description": "Optional operator shift rules (protected melt windows, shiftable loads).",
                    },
                    "plant_name": {
                        "type": "string",
                        "description": "Facility name (default 'Industrial Plant').",
                    },
                },
                "required": ["bill_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_byod_feasibility_and_report",
            "description": (
                "Run full BYOD plant onboarding from utility tariff text, shift notes, and optional CSV meter data "
                "(or a realistic sample factory CSV): executes SCADA Watchdog, a 4-size CLARABEL 4Q-SOCP sizing sweep, "
                "returns a downloadable CFO PDF report URL, and produces a chart_payload for the dashboard."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "bill_text": {
                        "type": "string",
                        "description": "Utility tariff text (defaults to sample HT-I industrial tariff if omitted).",
                    },
                    "shift_notes": {
                        "type": "string",
                        "description": "Optional furnace or shift constraints.",
                    },
                    "plant_name": {
                        "type": "string",
                        "description": "Facility name.",
                    },
                    "csv_text": {
                        "type": "string",
                        "description": "Optional raw 15-min CSV content; leave empty to use realistic sample factory telemetry.",
                    },
                    "sample_days": {
                        "type": "integer",
                        "description": "Days of sample factory telemetry if csv_text is omitted (3-45, default 14).",
                    },
                    "capex_per_kwh": {
                        "type": "number",
                        "description": "Installed BESS CapEx per kWh (default 320).",
                    },
                    "max_payback_years": {
                        "type": "number",
                        "description": "Target simple payback ceiling in years (default 4.0).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_dispatch_action",
            "description": (
                "Create a physics-verified Human-in-the-Loop (HITL) operator approval card before applying "
                "any operational dispatch change (reserve guard, OpenADR bid clamp, furnace shift, inverter spec "
                "upgrade, or Safe-RL market profile). Never silently apply operational changes without calling this."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action_type": {
                        "type": "string",
                        "enum": [
                            "SET_CONSERVATIVE_RESERVE_GUARD",
                            "CLAMP_ADR_BID",
                            "SHIFT_FURNACE_WINDOW",
                            "UPGRADE_INVERTER_SPEC",
                            "APPLY_SAFE_RL_MARKET_PROFILE",
                        ],
                        "description": "Type of guarded operational recommendation.",
                    },
                    "title": {"type": "string", "description": "Short action title for the operator card."},
                    "rationale": {
                        "type": "string",
                        "description": "Concise physics and financial justification grounded in prior tool calls.",
                    },
                    "target_tab": {
                        "type": "string",
                        "enum": ["4q", "market", "onboard"],
                        "description": "Control room tab associated with this proposal.",
                    },
                    "week_index": {"type": "integer", "minimum": 0, "maximum": 8},
                    "s_max_kva": {"type": "number", "minimum": 50.0, "maximum": 2000.0},
                    "capacity_kwh": {"type": "number", "minimum": 100.0, "maximum": 5000.0},
                    "adr_bid_kw": {"type": "number", "minimum": 0.0, "maximum": 1000.0},
                    "shift_start_hour": {"type": "integer", "minimum": 0, "maximum": 23},
                    "shift_end_hour": {"type": "integer", "minimum": 1, "maximum": 24},
                    "shift_delta_hours": {"type": "integer", "minimum": -12, "maximum": 12},
                    "estimated_impact_usd": {
                        "type": "number",
                        "description": "Estimated annualized or monthly dollar impact from prior CLARABEL tool output.",
                    },
                },
                "required": ["action_type", "title", "rationale"],
            },
        },
    },
    
]