import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import PlantSimulationConfig
from forecasting.conformal_2d import ConformalEllipse2D
from forecasting.pq_dataset import PQForecastDataset, load_pq_frame
from forecasting.pq_net import JointPQNet
from optimizer.battery_env import BESSEnv, compute_4q_billing_kpis, get_tou_prices
from optimizer.socp_solver import FourQuadrantSOCPSolver, four_quadrant_realtime_guard

PROCESSED_DIR = Path("data/processed")


@torch.no_grad()
def predict_dfl_with_surge_prob(
    model: JointPQNet,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    p50s, q50s, probs = [], [], []
    for xh, xf, _, _, _, _ in loader:
        out = model(xh.to(device), xf.to(device))
        p_surge = torch.softmax(out["lt_logits"], dim=-1)[..., 2]  # P(Maximum_Load)
        p50s.append(out["p50"].cpu().numpy())
        q50s.append(out["q50"].cpu().numpy())
        probs.append(p_surge.cpu().numpy())
    return {
        "p50": np.concatenate(p50s, axis=0),
        "q50": np.concatenate(q50s, axis=0),
        "prob_surge": np.concatenate(probs, axis=0),
    }


def build_conformal_reserve_horizon(
    s_ell_h: np.ndarray,
    prob_surge_h: np.ndarray,
    live_cap_kva: float,
    e_min: float,
    e_max: float,
    ell_scale: float,
    energy_gain: float,
    surge_gain_kwh: float,
    lookahead_steps: int = 12,
) -> np.ndarray:
    """
    Computes a horizon-varying dynamic SoC reserve (kWh) from:
      - Upcoming 3-hour 2D Conformal Ellipse excess apparent-power energy above live_cap_kva
      - Neural network's predicted surge probability P(Maximum_Load) over the same 3-hour window
    """
    H = len(s_ell_h)
    excess_kva = np.maximum(0.0, ell_scale * s_ell_h - live_cap_kva)
    cap_res = 0.72 * e_max

    e_res = np.full(H, e_min, dtype=np.float64)
    for h in range(H):
        hi = min(H, h + lookahead_steps)
        surge_kwh = float(np.sum(excess_kva[h:hi]) * 0.25)
        max_prob = float(np.max(prob_surge_h[h:hi]))
        e_res[h] = min(cap_res, max(e_min, e_min + energy_gain * surge_kwh + surge_gain_kwh * max_prob))
    return e_res


def eval_closed_loop_policy(
    policy: dict[str, float],
    timestamps,
    actual_p: np.ndarray,
    actual_q: np.ndarray,
    p50_mat: np.ndarray,
    q50_mat: np.ndarray,
    s_ell_mat: np.ndarray,
    prob_surge_mat: np.ndarray,
    config: PlantSimulationConfig,
    solver: FourQuadrantSOCPSolver,
    reopt_every: int = 4,
) -> dict:
    n = len(actual_p)
    tou = get_tou_prices(timestamps, config.tariff)
    hours = timestamps.hour.to_numpy(dtype=np.int32)
    months = timestamps.month.to_numpy(dtype=np.int32)
    co2_g = np.asarray(config.tariff.hourly_co2_g_per_kwh, dtype=np.float64)[hours]

    e_min = config.bess.soc_min * config.bess.capacity_kwh
    e_max = config.bess.soc_max * config.bess.capacity_kwh

    s_dct = float(policy["s_dct_kva"])
    ell_scale = float(policy["ell_scale"])
    energy_gain = float(policy["energy_gain"])
    surge_gain = float(policy["surge_gain_kwh"])
    w_res = float(policy["w_res_per_kwh_h"])

    env = BESSEnv(config)
    p_g, s_g, pf_g, dis_a = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    cached_ch = np.zeros(reopt_every)
    cached_dis = np.zeros(reopt_every)
    target_s = s_dct

    for t in range(n):
        if t > 0 and months[t] != months[t - 1]:
            env.reset_monthly_peak()
            target_s = s_dct

        step_in_block = t % reopt_every
        if step_in_block == 0 or (t > 0 and months[t] != months[t - 1]):
            H = min(config.horizon_steps, n - t)
            H = int(np.sum(months[t : t + H] == months[t]))
            live_floor = max(env.peak_s_so_far_kva, s_dct)
            e_res = build_conformal_reserve_horizon(
                s_ell_mat[t, :H],
                prob_surge_mat[t, :H],
                live_floor,
                e_min,
                e_max,
                ell_scale=ell_scale,
                energy_gain=energy_gain,
                surge_gain_kwh=surge_gain,
            )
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
        p_g[t], s_g[t], pf_g[t], dis_a[t] = out["p_grid_kw"], out["s_grid_kva"], out["pf_grid"], out["p_discharge_kw"]

    return compute_4q_billing_kpis(
        "dfl_conformal_val", months, p_g, s_g, pf_g, actual_p, dis_a, tou, config, **env.get_4q_summary()
    )


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PlantSimulationConfig()
    bundle = load_pq_frame()
    solver = FourQuadrantSOCPSolver(config)
    conf2d = ConformalEllipse2D.load(PROCESSED_DIR / "conformal_2d.npz")

    # Load Phase 3 KKT-DFL JointPQNet
    ckpt = torch.load(PROCESSED_DIR / "pq_net_dfl.pt", map_location=device, weights_only=True)
    model = JointPQNet().to(device)
    model.load_state_dict(ckpt["state_dict"])

    # Compute (p50, q50, s_ell, prob_surge) on Sep-Oct (policy training) & Nov-Dec (blind holdout)
    val_idx = np.where((bundle["months"] >= 9) & (bundle["months"] <= 10))[0]
    test_idx = bundle["test_origins"]

    val_loader = DataLoader(PQForecastDataset(bundle, val_idx), batch_size=256, shuffle=False)
    test_loader = DataLoader(PQForecastDataset(bundle, test_idx), batch_size=256, shuffle=False)

    val_pred = predict_dfl_with_surge_prob(model, val_loader, device)
    test_pred = predict_dfl_with_surge_prob(model, test_loader, device)

    val_p_ell, val_q_ell = conf2d.project_apparent_power_upper(val_pred["p50"], val_pred["q50"], radius_scale=1.0)
    val_s_ell = np.hypot(val_p_ell, val_q_ell).astype(np.float64)

    test_p_ell, test_q_ell = conf2d.project_apparent_power_upper(test_pred["p50"], test_pred["q50"], radius_scale=1.0)
    test_s_ell = np.hypot(test_p_ell, test_q_ell).astype(np.float64)

    # Save holdout conformal & surge-prob signals into pq_forecasts.npz for run_pq_benchmarks.py
    npz_path = PROCESSED_DIR / "pq_forecasts.npz"
    existing = dict(np.load(npz_path, allow_pickle=True))
    existing["dfl_s_ell"] = test_s_ell.astype(np.float32)
    existing["dfl_prob_surge"] = test_pred["prob_surge"].astype(np.float32)
    np.savez_compressed(npz_path, **existing)

    val_ts = bundle["timestamps"][val_idx]
    val_p = bundle["p_kw"][val_idx].astype(np.float64)
    val_q = bundle["q_kvar"][val_idx].astype(np.float64)
    val_p50 = val_pred["p50"].astype(np.float64)
    val_q50 = val_pred["q50"].astype(np.float64)
    val_prob = val_pred["prob_surge"].astype(np.float64)

    print("--- Optimizing Conformal-Risk Reserve + Supervisory Peak Policy on Sep-Oct (Blind to Nov-Dec) ---")

    # Stage 1: Physics-informed seeds (baseline + adaptive s_dct + conformal reserve levels)
    seeds = [
        {"name": "baseline_no_res", "s_dct_kva": 435.0, "ell_scale": 1.00, "energy_gain": 0.00, "surge_gain_kwh": 0.0,   "w_res_per_kwh_h": 0.00},
        {"name": "tight_dct_only",  "s_dct_kva": 405.0, "ell_scale": 1.00, "energy_gain": 0.00, "surge_gain_kwh": 0.0,   "w_res_per_kwh_h": 0.00},
        {"name": "mild_conformal",  "s_dct_kva": 410.0, "ell_scale": 0.90, "energy_gain": 0.20, "surge_gain_kwh": 45.0,  "w_res_per_kwh_h": 0.12},
        {"name": "med_conformal",   "s_dct_kva": 405.0, "ell_scale": 0.95, "energy_gain": 0.35, "surge_gain_kwh": 75.0,  "w_res_per_kwh_h": 0.18},
        {"name": "strong_conformal","s_dct_kva": 395.0, "ell_scale": 1.00, "energy_gain": 0.50, "surge_gain_kwh": 100.0, "w_res_per_kwh_h": 0.25},
        {"name": "prob_focused",    "s_dct_kva": 415.0, "ell_scale": 0.85, "energy_gain": 0.25, "surge_gain_kwh": 110.0, "w_res_per_kwh_h": 0.20},
    ]

    best_policy = None
    best_bill = float("inf")
    best_peak = float("inf")

    for s in seeds:
        kpi = eval_closed_loop_policy(s, val_ts, val_p, val_q, val_p50, val_q50, val_s_ell, val_prob, config, solver)
        bill = kpi["total_cost_usd"]
        peak = kpi["avg_monthly_peak_kva"]
        mark = ""
        if bill < best_bill:
            best_bill, best_peak = bill, peak
            best_policy = {k: v for k, v in s.items() if k != "name"}
            mark = " *"
        print(
            f"  [Seed {s['name']:16s}] Sep-Oct Bill = ${bill:,.2f} | peak={peak:5.1f} kVA "
            f"| s_dct={s['s_dct_kva']:.0f}, e_gain={s['energy_gain']:.2f}, s_gain={s['surge_gain_kwh']:.0f}, w={s['w_res_per_kwh_h']:.2f}{mark}"
        )

    # Stage 2: Coordinate refinement on Sep-Oct around the best seed
    bounds = {
        "s_dct_kva": (375.0, 440.0, 10.0),
        "ell_scale": (0.75, 1.15, 0.08),
        "energy_gain": (0.05, 0.80, 0.12),
        "surge_gain_kwh": (0.0, 160.0, 30.0),
        "w_res_per_kwh_h": (0.05, 0.45, 0.06),
    }

    print("\n--- Stage 2: Direct Closed-Loop Coordinate Refinement (Sep-Oct) ---")
    for key, (lo, hi, step) in bounds.items():
        for sign in (-1.0, 1.0):
            cand = dict(best_policy)
            cand_val = float(np.clip(cand[key] + sign * step, lo, hi))
            if abs(cand_val - cand[key]) < 1e-6:
                continue
            cand[key] = round(cand_val, 4)
            kpi = eval_closed_loop_policy(cand, val_ts, val_p, val_q, val_p50, val_q50, val_s_ell, val_prob, config, solver)
            bill, peak = kpi["total_cost_usd"], kpi["avg_monthly_peak_kva"]
            mark = ""
            if bill < best_bill - 1.0:
                best_bill, best_peak = bill, peak
                best_policy = cand
                mark = " *"
            print(f"  [{key:15s}={cand[key]:6.2f}] Sep-Oct Bill = ${bill:,.2f} | peak={peak:5.1f} kVA{mark}")

    out_path = PROCESSED_DIR / "dfl_policy.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "policy": best_policy,
                "sep_oct_val_bill_usd": round(best_bill, 2),
                "sep_oct_val_peak_kva": round(best_peak, 1),
            },
            f,
            indent=2,
        )
    print(f"\nFinished in {time.perf_counter() - t_start:.1f}s -> Best Sep-Oct Bill: ${best_bill:,.2f} (peak={best_peak:.1f} kVA)")
    print(f"Saved learned DFL Conformal Reserve policy to {out_path}:\n{json.dumps(best_policy, indent=2)}")


if __name__ == "__main__":
    main()