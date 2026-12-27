import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from config import PlantSimulationConfig
from forecasting.train_dfl_policy import build_conformal_reserve_horizon
from optimizer.battery_env import BESSEnv, compute_4q_billing_kpis, get_tou_prices
from optimizer.milp_solver import solve_bess_horizon
from optimizer.socp_solver import FourQuadrantSOCPSolver, four_quadrant_realtime_guard

PROCESSED_DIR = Path("data/processed")


def simulate_4q_controller(
    name: str,
    timestamps: pd.DatetimeIndex,
    actual_p: np.ndarray,
    actual_q: np.ndarray,
    p50_mat: np.ndarray,
    q50_mat: np.ndarray,
    p_peak_mat: np.ndarray,
    q_peak_mat: np.ndarray,
    config: PlantSimulationConfig,
    socp_solver: FourQuadrantSOCPSolver,
    reopt_every: int = 4,
    s_dct_kva: float = 435.0,
    p_dct_kw: float = 380.0,
    s_ell_mat: np.ndarray | None = None,
    prob_surge_mat: np.ndarray | None = None,
    dfl_policy: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Closed-loop 4-Quadrant (P+Q) BESS simulator evaluated under kVA + Power Factor billing."""
    n = len(actual_p)
    tou_prices = get_tou_prices(timestamps, config.tariff)
    hours = timestamps.hour.to_numpy(dtype=np.int32)
    months = timestamps.month.to_numpy(dtype=np.int32)
    co2_g = np.asarray(config.tariff.hourly_co2_g_per_kwh, dtype=np.float64)[hours]

    env = BESSEnv(config)
    e_min = config.bess.soc_min * config.bess.capacity_kwh
    e_max = config.bess.soc_max * config.bess.capacity_kwh
    eff_s_dct = float(dfl_policy["s_dct_kva"]) if dfl_policy is not None else s_dct_kva

    ch_arr = np.zeros(n)
    dis_arr = np.zeros(n)
    q_inv_arr = np.zeros(n)
    p_grid_arr = np.zeros(n)
    q_grid_arr = np.zeros(n)
    s_grid_arr = np.zeros(n)
    pf_arr = np.zeros(n)
    pf_pen_arr = np.zeros(n)
    soc_pct_arr = np.zeros(n)
    ratchet_kva_arr = np.zeros(n)
    co2_kg_arr = np.zeros(n)

    # Pre-solve monthly perfect-foresight 4-quadrant oracle
    o_ch, o_dis, o_q = np.zeros(n), np.zeros(n), np.zeros(n)
    if name == "oracle_socp":
        o_env = BESSEnv(config)
        for m in np.unique(months):
            idx = np.where(months == m)[0]
            c_m, d_m, q_m, _ = socp_solver.solve(
                actual_p[idx],
                actual_q[idx],
                tou_prices[idx],
                o_env.soc_kwh,
                0.0,
                co2_g_per_kwh_horizon=co2_g[idx],
                terminal_soc_value=0.0,
            )
            o_ch[idx], o_dis[idx], o_q[idx] = c_m, d_m, q_m
            for k in idx:
                o_env.step(
                    actual_p[k],
                    o_ch[k],
                    o_dis[k],
                    hour=int(hours[k]),
                    actual_q_kvar=actual_q[k],
                    cmd_q_kvar=o_q[k],
                )

    cached_ch = np.zeros(reopt_every)
    cached_dis = np.zeros(reopt_every)
    target_p_kw = p_dct_kw
    target_s_kva = eff_s_dct

    for t in range(n):
        if t > 0 and months[t] != months[t - 1]:
            env.reset_monthly_peak()
            target_p_kw = p_dct_kw
            target_s_kva = eff_s_dct

        if name == "no_bess":
            p_ch, p_dis, q_inv = 0.0, 0.0, 0.0
        elif name == "oracle_socp":
            p_ch, p_dis, q_inv = o_ch[t], o_dis[t], o_q[t]
        elif name == "active_only_mpc":
            # v1 HiGHS P-only supervisory MPC (ignores reactive power Q & PF)
            step_in_block = t % reopt_every
            if step_in_block == 0 or (t > 0 and months[t] != months[t - 1]):
                H = min(config.horizon_steps, n - t)
                H = int(np.sum(months[t : t + H] == months[t]))
                ch_plan, dis_plan, target_p_kw = solve_bess_horizon(
                    p50_mat[t, :H],
                    p50_mat[t, :H],
                    tou_prices[t : t + H],
                    env.soc_kwh,
                    max(env.peak_so_far_kw, p_dct_kw),
                    config,
                    co2_g_per_kwh_horizon=co2_g[t : t + H],
                    terminal_soc_value=config.tariff.mid_peak_rate,
                )
                cached_ch = ch_plan[:reopt_every]
                cached_dis = dis_plan[:reopt_every]

            p_ch = float(cached_ch[min(step_in_block, len(cached_ch) - 1)])
            p_dis = float(cached_dis[min(step_in_block, len(cached_dis) - 1)])
            live_p_cap = max(env.peak_so_far_kw, target_p_kw)
            proj_p = actual_p[t] + p_ch - p_dis
            if proj_p > live_p_cap:
                excess = proj_p - live_p_cap
                cut = min(p_ch, excess)
                p_ch -= cut
                p_dis += excess - cut
            q_inv = 0.0
        else:
            # 4-Quadrant Rolling-Horizon CLARABEL SOCP + Closed-Loop 4Q Real-Time Guard
            step_in_block = t % reopt_every
            if step_in_block == 0 or (t > 0 and months[t] != months[t - 1]):
                H = min(config.horizon_steps, n - t)
                H = int(np.sum(months[t : t + H] == months[t]))
                live_floor = max(env.peak_s_so_far_kva, eff_s_dct)

                e_res = None
                w_res = 0.0
                if dfl_policy is not None and s_ell_mat is not None and prob_surge_mat is not None:
                    e_res = build_conformal_reserve_horizon(
                        s_ell_mat[t, :H],
                        prob_surge_mat[t, :H],
                        live_floor,
                        e_min,
                        e_max,
                        ell_scale=float(dfl_policy["ell_scale"]),
                        energy_gain=float(dfl_policy["energy_gain"]),
                        surge_gain_kwh=float(dfl_policy["surge_gain_kwh"]),
                    )
                    w_res = float(dfl_policy["w_res_per_kwh_h"])

                ch_plan, dis_plan, _, target_s_kva = socp_solver.solve(
                    p50_mat[t, :H],
                    q50_mat[t, :H],
                    tou_prices[t : t + H],
                    env.soc_kwh,
                    live_floor,
                    load_p_peak=p_peak_mat[t, :H],
                    load_q_peak=q_peak_mat[t, :H],
                    co2_g_per_kwh_horizon=co2_g[t : t + H],
                    terminal_soc_value=config.tariff.mid_peak_rate,
                    e_reserve_horizon=e_res,
                    w_res_per_kwh_h=w_res,
                )
                cached_ch = ch_plan[:reopt_every]
                cached_dis = dis_plan[:reopt_every]

            p_ch_plan = float(cached_ch[min(step_in_block, len(cached_ch) - 1)])
            p_dis_plan = float(cached_dis[min(step_in_block, len(cached_dis) - 1)])
            live_s_cap = max(env.peak_s_so_far_kva, target_s_kva)
            p_ch, p_dis, q_inv = four_quadrant_realtime_guard(
                actual_p[t],
                actual_q[t],
                p_ch_plan,
                p_dis_plan,
                env.soc_kwh,
                live_s_cap,
                config,
            )

        out = env.step(
            actual_p[t],
            p_ch,
            p_dis,
            hour=int(hours[t]),
            actual_q_kvar=actual_q[t],
            cmd_q_kvar=q_inv,
        )
        ch_arr[t] = out["p_charge_kw"]
        dis_arr[t] = out["p_discharge_kw"]
        q_inv_arr[t] = out["q_inv_kvar"]
        p_grid_arr[t] = out["p_grid_kw"]
        q_grid_arr[t] = out["q_grid_kvar"]
        s_grid_arr[t] = out["s_grid_kva"]
        pf_arr[t] = out["pf_grid"]
        pf_pen_arr[t] = out["pf_penalty_usd"]
        soc_pct_arr[t] = out["soc_pct"]
        ratchet_kva_arr[t] = out["peak_ratchet_kva"]
        co2_kg_arr[t] = out["co2_kg"]

    trace_df = pd.DataFrame({
        "timestamp": timestamps,
        "controller": name,
        "actual_p_kw": actual_p,
        "actual_q_kvar": actual_q,
        "actual_s_kva": np.hypot(actual_p, actual_q),
        "tou_price": tou_prices,
        "p_charge_kw": ch_arr,
        "p_discharge_kw": dis_arr,
        "q_inv_kvar": q_inv_arr,
        "p_grid_kw": p_grid_arr,
        "q_grid_kvar": q_grid_arr,
        "s_grid_kva": s_grid_arr,
        "pf_grid": pf_arr,
        "pf_penalty_usd": pf_pen_arr,
        "soc_pct": soc_pct_arr,
        "peak_ratchet_kva": ratchet_kva_arr,
        "co2_kg": co2_kg_arr,
    })

    summary = compute_4q_billing_kpis(
        name,
        months,
        p_grid_arr,
        s_grid_arr,
        pf_arr,
        actual_p,
        dis_arr,
        tou_prices,
        config,
        **env.get_4q_summary(),
    )
    return trace_df, summary


def main() -> None:
    config = PlantSimulationConfig()
    data = np.load(PROCESSED_DIR / "pq_forecasts.npz", allow_pickle=True)
    timestamps = pd.to_datetime(data["timestamps"])
    actual_p = data["actual_p"].astype(np.float64)
    actual_q = data["actual_q"].astype(np.float64)

    xgb_p50 = data["xgb_p50"].astype(np.float64)
    xgb_q50 = data["xgb_q50"].astype(np.float64)
    nn_p50 = data["nn_p50"].astype(np.float64)
    nn_q50 = data["nn_q50"].astype(np.float64)

    policy_path = PROCESSED_DIR / "dfl_policy.json"
    dfl_policy = json.loads(policy_path.read_text())["policy"] if policy_path.exists() else None
    dfl_s_ell = data["dfl_s_ell"].astype(np.float64) if "dfl_s_ell" in data else None
    dfl_prob_surge = data["dfl_prob_surge"].astype(np.float64) if "dfl_prob_surge" in data else None

    specs = [
        {"name": "no_bess", "p50": xgb_p50, "q50": xgb_q50, "ppk": xgb_p50, "qpk": xgb_q50},
        {"name": "active_only_mpc", "p50": xgb_p50, "q50": xgb_q50, "ppk": xgb_p50, "qpk": xgb_q50},
        {"name": "xgb_indep_socp", "p50": xgb_p50, "q50": xgb_q50, "ppk": xgb_p50, "qpk": xgb_q50},
        {"name": "multitask_pq_socp", "p50": nn_p50, "q50": nn_q50, "ppk": nn_p50, "qpk": nn_q50},
    ]

    if "dfl_p50" in data:
        dfl_p50 = data["dfl_p50"].astype(np.float64)
        dfl_q50 = data["dfl_q50"].astype(np.float64)
        specs.append({
            "name": "dfl_pq_socp",
            "p50": dfl_p50,
            "q50": dfl_q50,
            "ppk": dfl_p50,
            "qpk": dfl_q50,
        })
        if dfl_policy is not None and dfl_s_ell is not None and dfl_prob_surge is not None:
            specs.append({
                "name": "dfl_conformal_socp",
                "p50": dfl_p50,
                "q50": dfl_q50,
                "ppk": dfl_p50,
                "qpk": dfl_q50,
                "s_ell_mat": dfl_s_ell,
                "prob_surge_mat": dfl_prob_surge,
                "dfl_policy": dfl_policy,
            })

    specs.append({"name": "oracle_socp", "p50": xgb_p50, "q50": xgb_q50, "ppk": xgb_p50, "qpk": xgb_q50})

    socp_solver = FourQuadrantSOCPSolver(config)
    traces, summaries = [], []
    t_all = time.perf_counter()

    for spec in specs:
        t0 = time.perf_counter()
        name = spec["name"]
        print(f"Simulating {name}...")
        df_tr, summ = simulate_4q_controller(
            name=name,
            timestamps=timestamps,
            actual_p=actual_p,
            actual_q=actual_q,
            p50_mat=spec["p50"],
            q50_mat=spec["q50"],
            p_peak_mat=spec["ppk"],
            q_peak_mat=spec["qpk"],
            config=config,
            socp_solver=socp_solver,
            s_ell_mat=spec.get("s_ell_mat"),
            prob_surge_mat=spec.get("prob_surge_mat"),
            dfl_policy=spec.get("dfl_policy"),
        )
        print(
            f"  done in {time.perf_counter() - t0:.1f}s -> "
            f"total=${summ['total_cost_usd']:,.2f}, peak={summ['avg_monthly_peak_kva']} kVA, "
            f"PF<0.90={summ['pf_violation_pct']}%"
        )
        traces.append(df_tr)
        summaries.append(summ)

    base_cost = summaries[0]["total_cost_usd"]
    base_co2 = summaries[0]["total_co2_tonnes"]
    for s in summaries:
        s["savings_usd"] = round(base_cost - s["total_cost_usd"], 2)
        s["savings_pct"] = round((s["savings_usd"] / base_cost) * 100.0, 2)
        s["co2_avoided_tonnes"] = round(base_co2 - s["total_co2_tonnes"], 3)

    cols = [
        "controller",
        "energy_cost_usd",
        "demand_cost_kva_usd",
        "pf_penalty_usd",
        "degradation_cost_usd",
        "total_cost_usd",
        "avg_monthly_peak_kva",
        "pf_violation_pct",
        "equivalent_full_cycles",
        "savings_usd",
        "savings_pct",
    ]
    print(
        f"\n=== {len(summaries)}-Way 4-Quadrant (P+Q) Holdout Benchmark "
        f"(Nov-Dec, solved in {time.perf_counter() - t_all:.1f}s) ==="
    )
    print(pd.DataFrame(summaries)[cols].to_string(index=False))

    pd.concat(traces, ignore_index=True).to_parquet(
        PROCESSED_DIR / "pq_benchmark_traces.parquet", index=False
    )
    with open(PROCESSED_DIR / "pq_benchmark_summary.json", "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSaved pq_benchmark_traces.parquet & pq_benchmark_summary.json to {PROCESSED_DIR}/")


if __name__ == "__main__":
    main()