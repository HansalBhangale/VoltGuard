import time
from pathlib import Path
import numpy as np
import pandas as pd

from config import PlantSimulationConfig
from optimizer.battery_env import BESSEnv, compute_4q_billing_kpis, get_tou_prices
from optimizer.socp_solver import FourQuadrantSOCPSolver, four_quadrant_realtime_guard


def test_q_injection_does_not_drain_soc():
    cfg = PlantSimulationConfig()
    env = BESSEnv(cfg)
    soc0 = env.soc_kwh

    out = env.step(
        actual_load_kw=400.0,
        cmd_charge_kw=0.0,
        cmd_discharge_kw=0.0,
        hour=14,
        actual_q_kvar=240.0,
        cmd_q_kvar=240.0,
    )
    assert abs(out["soc_kwh"] - soc0) < 1e-9, "Reactive power must not drain battery SoC"
    assert abs(out["q_grid_kvar"]) < 1e-6, "Inverter should cancel 240 kVAr lag completely"
    assert out["pf_grid"] > 0.999
    assert out["pf_penalty_usd"] == 0.0


def test_capability_circle_clipping():
    cfg = PlantSimulationConfig()
    env = BESSEnv(cfg)
    s_max = getattr(cfg.bess, "s_max_kva", cfg.bess.max_power_kw)

    # Request 200 kW discharge + 200 kVAr reactive -> norm=282.8 > 250 kVA
    out = env.step(
        actual_load_kw=500.0,
        cmd_charge_kw=0.0,
        cmd_discharge_kw=200.0,
        hour=15,
        actual_q_kvar=250.0,
        cmd_q_kvar=200.0,
    )
    p_net = out["p_charge_kw"] - out["p_discharge_kw"]
    s_inv = np.hypot(p_net, out["q_inv_kvar"])
    assert s_inv <= s_max + 1e-6, f"Inverter circle violated: {s_inv:.3f} > {s_max}"
    assert abs(out["q_inv_kvar"] - 150.0) < 1e-4  # sqrt(250^2 - 200^2) = 150 kVAr


def test_dpp_socp_solve_and_nov_dec_dominance():
    cfg = PlantSimulationConfig()
    raw_path = Path("data/raw/Steel_industry_data.csv")
    df = pd.read_csv(raw_path)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed")
    df = df.sort_values("date").reset_index(drop=True)
    holdout = df[df["date"].dt.month >= 11].reset_index(drop=True)

    lag_q_col = next(c for c in df.columns if "lagging" in c.lower() and "reactive" in c.lower())
    lead_q_col = next(c for c in df.columns if "leading" in c.lower() and "reactive" in c.lower())

    ts = pd.DatetimeIndex(holdout["date"])
    p_load = holdout["Usage_kWh"].to_numpy(dtype=np.float64) * 4.0
    q_load = (holdout[lag_q_col].to_numpy(dtype=np.float64) - holdout[lead_q_col].to_numpy(dtype=np.float64)) * 4.0
    hours = ts.hour.to_numpy(dtype=np.int32)
    months = ts.month.to_numpy(dtype=np.int32)
    tou = get_tou_prices(ts, cfg.tariff)
    co2 = np.asarray(cfg.tariff.hourly_co2_g_per_kwh, dtype=np.float64)[hours]

    def eval_trace(name: str, ch_cmd: np.ndarray, dis_cmd: np.ndarray, q_cmd: np.ndarray) -> dict:
        env = BESSEnv(cfg)
        n = len(p_load)
        p_g, s_g, pf_g, dis_a = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        s_max = getattr(cfg.bess, "s_max_kva", cfg.bess.max_power_kw)
        for t in range(n):
            if t > 0 and months[t] != months[t - 1]:
                env.reset_monthly_peak()
            out = env.step(
                p_load[t], ch_cmd[t], dis_cmd[t],
                hour=int(hours[t]), actual_q_kvar=q_load[t], cmd_q_kvar=q_cmd[t],
            )
            assert np.hypot(out["p_charge_kw"] - out["p_discharge_kw"], out["q_inv_kvar"]) <= s_max + 1e-4
            p_g[t], s_g[t], pf_g[t], dis_a[t] = out["p_grid_kw"], out["s_grid_kva"], out["pf_grid"], out["p_discharge_kw"]
        return compute_4q_billing_kpis(name, months, p_g, s_g, pf_g, p_load, dis_a, tou, cfg, **env.get_4q_summary())

    # 1. No-BESS baseline
    n = len(p_load)
    s_no = eval_trace("no_bess", np.zeros(n), np.zeros(n), np.zeros(n))

    # 2. Pure reactive guard (zero SoC usage, only Q compensation + peak guard)
    env_rt = BESSEnv(cfg)
    ch_rt, dis_rt, q_rt = np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(n):
        if t > 0 and months[t] != months[t - 1]:
            env_rt.reset_monthly_peak()
        c, d, q = four_quadrant_realtime_guard(
            p_load[t], q_load[t], 0.0, 0.0, env_rt.soc_kwh, max(env_rt.peak_s_so_far_kva, 420.0), cfg
        )
        ch_rt[t], dis_rt[t], q_rt[t] = c, d, q
        env_rt.step(p_load[t], c, d, hour=int(hours[t]), actual_q_kvar=q_load[t], cmd_q_kvar=q)
    s_rt = eval_trace("realtime_4q_guard", ch_rt, dis_rt, q_rt)

    # 3. 4-Quadrant Perfect-Foresight Oracle (monthly exact SOCP)
    solver = FourQuadrantSOCPSolver(cfg)
    t0 = time.perf_counter()
    o_ch, o_dis, o_q = np.zeros(n), np.zeros(n), np.zeros(n)
    oracle_env = BESSEnv(cfg)
    for m in np.unique(months):
        idx = np.where(months == m)[0]
        c_m, d_m, q_m, _ = solver.solve(
            p_load[idx], q_load[idx], tou[idx], oracle_env.soc_kwh, 0.0,
            co2_g_per_kwh_horizon=co2[idx], terminal_soc_value=0.0,
        )
        o_ch[idx], o_dis[idx], o_q[idx] = c_m, d_m, q_m
        for k in idx:
            oracle_env.step(p_load[k], o_ch[k], o_dis[k], hour=int(hours[k]), actual_q_kvar=q_load[k], cmd_q_kvar=o_q[k])
    elapsed = time.perf_counter() - t0
    s_oracle = eval_trace("oracle_socp", o_ch, o_dis, o_q)

    print(f"\n[Phase 1 SOCP Oracle solved 2 full months in {elapsed:.2f}s]")
    print(pd.DataFrame([s_no, s_rt, s_oracle]).to_string(index=False))

    assert s_oracle["total_cost_usd"] < s_rt["total_cost_usd"] < s_no["total_cost_usd"]
    assert s_oracle["pf_violation_pct"] < 1.0, "4Q SOCP should eliminate nearly all PF < 0.90 steps"