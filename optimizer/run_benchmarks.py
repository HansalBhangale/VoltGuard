import json
from pathlib import Path
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

from config import PlantSimulationConfig
from optimizer.battery_env import BESSEnv, compute_billing_kpis, get_tou_prices
from optimizer.milp_solver import solve_bess_horizon
from optimizer.rule_based import RuleBasedController

PROCESSED_DIR = Path("data/processed")


def simulate_controller(
    name: str,
    timestamps: pd.DatetimeIndex,
    actual_kw: np.ndarray,
    p50_mat: np.ndarray,
    p90_mat: np.ndarray,
    config: PlantSimulationConfig,
    reopt_every: int = 4,  # Re-solve MPC every 1 hour (4 x 15-min steps)
    dct_kw: float = 380.0,  # Monthly Demand Charge Target floor
) -> tuple[pd.DataFrame, dict]:
    """Closed-loop BESS simulator with monthly peak-demand ratchet."""
    n = len(actual_kw)
    tou_prices = get_tou_prices(timestamps, config.tariff)
    hours = timestamps.hour.to_numpy(dtype=np.int32)
    is_weekend = (timestamps.dayofweek >= 5).astype(np.int32)
    co2_g_per_kwh = np.asarray(config.tariff.hourly_co2_g_per_kwh, dtype=np.float64)[hours]
    months = timestamps.month.to_numpy()

    env = BESSEnv(config)
    rb_ctrl = RuleBasedController(config)
    sac_model = (
        SAC.load(str(PROCESSED_DIR / "sac_bess.zip"), device="cpu")
        if name == "rl_sac"
        else None
    )

    soc_pct_arr = np.zeros(n)
    ch_arr = np.zeros(n)
    dis_arr = np.zeros(n)
    grid_arr = np.zeros(n)
    ratchet_arr = np.zeros(n)
    co2_kg_arr = np.zeros(n)
    carbon_cost_arr = np.zeros(n)

    # Oracle solves each billing month in one shot with perfect foresight
    oracle_ch = np.zeros(n)
    oracle_dis = np.zeros(n)
    if name == "oracle":
        oracle_env = BESSEnv(config)
        for m in np.unique(months):
            idx = np.where(months == m)[0]
            ch_m, dis_m, _ = solve_bess_horizon(
                actual_kw[idx],
                actual_kw[idx],
                tou_prices[idx],
                oracle_env.soc_kwh,
                0.0,
                config,
                co2_g_per_kwh_horizon=co2_g_per_kwh[idx],
                terminal_soc_value=0.0,
            )
            oracle_ch[idx] = ch_m
            oracle_dis[idx] = dis_m
            for k in idx:
                oracle_env.step(actual_kw[k], oracle_ch[k], oracle_dis[k], hour=int(hours[k]))

    cached_ch = np.zeros(reopt_every)
    cached_dis = np.zeros(reopt_every)
    target_peak_kw = dct_kw
    idx_1h = min(3, p50_mat.shape[1] - 1)
    idx_4h = min(15, p50_mat.shape[1] - 1)

    for t in range(n):
        if t > 0 and months[t] != months[t - 1]:
            env.reset_monthly_peak()
            target_peak_kw = dct_kw

        if name == "no_bess":
            p_ch, p_dis = 0.0, 0.0
        elif name == "rule_based":
            p_ch, p_dis = rb_ctrl.act(actual_kw[t], tou_prices[t], env.soc_kwh)
        elif name == "oracle":
            p_ch, p_dis = oracle_ch[t], oracle_dis[t]
        elif name == "rl_sac":
            bess = config.bess
            angle = 2.0 * np.pi * (hours[t] / 24.0)
            obs = np.array(
                [
                    env.soc_kwh / bess.capacity_kwh,
                    actual_kw[t] / 650.0,
                    env.peak_so_far_kw / 650.0,
                    tou_prices[t] / 0.30,
                    co2_g_per_kwh[t] / 600.0,
                    np.sin(angle),
                    np.cos(angle),
                    float(is_weekend[t]),
                    p50_mat[t, idx_1h] / 650.0,
                    p90_mat[t, idx_1h] / 650.0,
                    p50_mat[t, idx_4h] / 650.0,
                ],
                dtype=np.float32,
            )
            action, _ = sac_model.predict(obs, deterministic=True)
            raw_cmd = float(np.clip(action[0], -1.0, 1.0)) * bess.max_power_kw
            p_ch = max(0.0, raw_cmd)
            p_dis = max(0.0, -raw_cmd)
        else:
            # Rolling-Horizon MPC (P50 or Quantile-P90)
            step_in_block = t % reopt_every
            if step_in_block == 0 or (t > 0 and months[t] != months[t - 1]):
                H = min(config.horizon_steps, n - t)
                same_month = months[t : t + H] == months[t]
                H = int(np.sum(same_month))

                load_p50 = p50_mat[t, :H]
                load_peak = p90_mat[t, :H] if name == "quantile_mpc" else load_p50

                ch_plan, dis_plan, target_peak_kw = solve_bess_horizon(
                    load_p50,
                    load_peak,
                    tou_prices[t : t + H],
                    env.soc_kwh,
                    max(env.peak_so_far_kw, dct_kw),
                    config,
                    co2_g_per_kwh_horizon=co2_g_per_kwh[t : t + H],
                    terminal_soc_value=config.tariff.mid_peak_rate,
                )
                cached_ch = ch_plan[:reopt_every]
                cached_dis = dis_plan[:reopt_every]

            p_ch = cached_ch[min(step_in_block, len(cached_ch) - 1)]
            p_dis = cached_dis[min(step_in_block, len(cached_dis) - 1)]

            # Real-Time Peak Tracker: hold net grid import <= live_cap against actual load
            live_cap = max(env.peak_so_far_kw, target_peak_kw)
            projected_grid = actual_kw[t] + p_ch - p_dis
            if projected_grid > live_cap:
                excess_kw = projected_grid - live_cap
                cut_ch = min(p_ch, excess_kw)
                p_ch -= cut_ch
                p_dis += excess_kw - cut_ch

        out = env.step(actual_kw[t], p_ch, p_dis, hour=int(hours[t]))
        ch_arr[t] = out["p_charge_kw"]
        dis_arr[t] = out["p_discharge_kw"]
        grid_arr[t] = out["p_grid_kw"]
        soc_pct_arr[t] = out["soc_pct"]
        ratchet_arr[t] = out["peak_ratchet_kw"]
        co2_kg_arr[t] = out["co2_kg"]
        carbon_cost_arr[t] = out["carbon_cost_usd"]

    trace_df = pd.DataFrame({
        "timestamp": timestamps,
        "controller": name,
        "actual_kw": actual_kw,
        "p50_kw": p50_mat[:, 0],
        "p90_kw": p90_mat[:, 0],
        "tou_price": tou_prices,
        "p_charge_kw": ch_arr,
        "p_discharge_kw": dis_arr,
        "p_grid_kw": grid_arr,
        "soc_pct": soc_pct_arr,
        "peak_ratchet_kw": ratchet_arr,
        "co2_kg": co2_kg_arr,
        "carbon_cost_usd": carbon_cost_arr,
    })

    summary = compute_billing_kpis(
        name,
        months,
        grid_arr,
        dis_arr,
        tou_prices,
        config,
        **env.get_summary(),
    )
    return trace_df, summary


def main() -> None:
    config = PlantSimulationConfig()
    data = np.load(PROCESSED_DIR / "test_forecasts.npz", allow_pickle=True)
    timestamps = pd.to_datetime(data["timestamps"])
    actual_kw = data["actual_kw"].astype(np.float64)
    p50_mat = data["p50"].astype(np.float64)
    p90_mat = data["p90"].astype(np.float64)

    controllers = ["no_bess", "rule_based", "p50_mpc", "quantile_mpc"]
    if (PROCESSED_DIR / "sac_bess.zip").exists():
        controllers.append("rl_sac")
    controllers.append("oracle")

    traces, summaries = [], []
    for ctrl in controllers:
        print(f"Simulating {ctrl}...")
        df_trace, summary = simulate_controller(
            ctrl, timestamps, actual_kw, p50_mat, p90_mat, config
        )
        traces.append(df_trace)
        summaries.append(summary)

    base_cost = summaries[0]["total_cost_usd"]
    baseline_co2_tonnes = summaries[0]["total_co2_tonnes"]
    for s in summaries:
        s["savings_usd"] = round(base_cost - s["total_cost_usd"], 2)
        s["savings_pct"] = round((s["savings_usd"] / base_cost) * 100.0, 2)
        s["co2_avoided_tonnes"] = round(baseline_co2_tonnes - s["total_co2_tonnes"], 3)

    summary_df = pd.DataFrame(summaries)
    print("\n=== 2-Month (Nov-Dec) BESS Benchmark Results ===")
    print(summary_df.to_string(index=False))

    pd.concat(traces, ignore_index=True).to_parquet(
        PROCESSED_DIR / "benchmark_traces.parquet", index=False
    )
    with open(PROCESSED_DIR / "benchmark_summary.json", "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSaved traces & summary to {PROCESSED_DIR}/")


if __name__ == "__main__":
    main()