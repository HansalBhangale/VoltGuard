import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import PlantSimulationConfig
from forecasting.pq_dataset import HORIZON, P_SCALE, Q_SCALE, S_SCALE, PQForecastDataset, load_pq_frame
from forecasting.pq_net import JointPQNet, joint_pq_loss
from forecasting.train_pq import predict_nn
from optimizer.battery_env import BESSEnv, compute_4q_billing_kpis, get_tou_prices
from optimizer.socp_solver import FourQuadrantSOCPSolver, four_quadrant_realtime_guard

PROCESSED_DIR = Path("data/processed")


class KKTDualDataset(Dataset):
    """Training windows paired with exact CLARABEL KKT dual sensitivities (nu_p, nu_q) & optimal s_cap."""

    def __init__(
        self,
        bundle: dict,
        origins: np.ndarray,
        nu_p: np.ndarray,
        nu_q: np.ndarray,
        s_cap: np.ndarray,
    ):
        self.base = PQForecastDataset(bundle, origins)
        self.nu_p = nu_p.astype(np.float32)
        self.nu_q = nu_q.astype(np.float32)
        self.s_cap = s_cap.astype(np.float32)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        xh, xf, yp, yq, ylt, m = self.base[idx]
        return (
            xh,
            xf,
            yp,
            yq,
            ylt,
            m,
            torch.from_numpy(self.nu_p[idx]),
            torch.from_numpy(self.nu_q[idx]),
            torch.tensor(self.s_cap[idx], dtype=torch.float32),
        )


def precompute_clarabel_duals(
    bundle: dict,
    origins: np.ndarray,
    config: PlantSimulationConfig,
    solver: FourQuadrantSOCPSolver,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact Envelope-Theorem shadow prices (dBill*/dP, dBill*/dQ) via DPP CLARABEL."""
    t0 = time.perf_counter()
    p_all = bundle["p_kw"].astype(np.float64)
    q_all = bundle["q_kvar"].astype(np.float64)
    ts = bundle["timestamps"]
    tou_all = get_tou_prices(ts, config.tariff)
    co2_all = np.asarray(config.tariff.hourly_co2_g_per_kwh, dtype=np.float64)[ts.hour.to_numpy()]

    n_o = len(origins)
    nu_p_arr = np.zeros((n_o, HORIZON), dtype=np.float32)
    nu_q_arr = np.zeros((n_o, HORIZON), dtype=np.float32)
    s_cap_arr = np.zeros(n_o, dtype=np.float32)

    rng = np.random.default_rng(42)
    e_cap = config.bess.capacity_kwh

    for i, t in enumerate(origins):
        e_init = float(rng.uniform(0.25, 0.75) * e_cap)
        # Keep s_floor slightly below rolling peak so the kVA ratchet cone binds on surges
        s_floor = 420.0
        res = solver.solve_with_duals(
            p_all[t : t + HORIZON],
            q_all[t : t + HORIZON],
            tou_all[t : t + HORIZON],
            soc_init_kwh=e_init,
            s_peak_floor_kva=s_floor,
            co2_g_per_kwh_horizon=co2_all[t : t + HORIZON],
            terminal_soc_value=config.tariff.mid_peak_rate,
        )
        nu_p_arr[i] = res["nu_p"]
        nu_q_arr[i] = res["nu_q"]
        s_cap_arr[i] = float(res["s_target"])

    print(
        f"Precomputed exact CLARABEL KKT duals for {n_o:,} windows in {time.perf_counter() - t0:.1f}s "
        f"(mean nu_p={nu_p_arr.mean():.3f}, max nu_p={nu_p_arr.max():.2f} $/kW)"
    )
    return nu_p_arr, nu_q_arr, s_cap_arr


def eval_closed_loop_clarabel_val(
    model: JointPQNet,
    bundle: dict,
    val_slice_origins: np.ndarray,
    config: PlantSimulationConfig,
    solver: FourQuadrantSOCPSolver,
    device: torch.device,
) -> tuple[float, float]:
    """Run exact closed-loop CLARABEL 4Q-SOCP on Sep-Oct validation slice to select checkpoint."""
    loader = DataLoader(PQForecastDataset(bundle, val_slice_origins), batch_size=256, shuffle=False)
    preds = predict_nn(model, loader, device)
    p50_mat = preds["p50"].astype(np.float64)
    q50_mat = preds["q50"].astype(np.float64)

    ts = bundle["timestamps"][val_slice_origins]
    actual_p = bundle["p_kw"][val_slice_origins].astype(np.float64)
    actual_q = bundle["q_kvar"][val_slice_origins].astype(np.float64)
    tou = get_tou_prices(ts, config.tariff)
    hours = ts.hour.to_numpy(dtype=np.int32)
    months = ts.month.to_numpy(dtype=np.int32)
    co2_g = np.asarray(config.tariff.hourly_co2_g_per_kwh, dtype=np.float64)[hours]

    n = len(actual_p)
    env = BESSEnv(config)
    p_g, s_g, pf_g, dis_a = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    cached_ch = np.zeros(4)
    cached_dis = np.zeros(4)
    target_s = 435.0

    for t in range(n):
        if t > 0 and months[t] != months[t - 1]:
            env.reset_monthly_peak()
            target_s = 435.0
        step_in_block = t % 4
        if step_in_block == 0 or (t > 0 and months[t] != months[t - 1]):
            H = min(config.horizon_steps, n - t)
            H = int(np.sum(months[t : t + H] == months[t]))
            c_p, d_p, _, target_s = solver.solve(
                p50_mat[t, :H],
                q50_mat[t, :H],
                tou[t : t + H],
                env.soc_kwh,
                max(env.peak_s_so_far_kva, 435.0),
                co2_g_per_kwh_horizon=co2_g[t : t + H],
                terminal_soc_value=config.tariff.mid_peak_rate,
            )
            cached_ch = c_p[:4]
            cached_dis = d_p[:4]

        live_cap = max(env.peak_s_so_far_kva, target_s)
        c, d, q = four_quadrant_realtime_guard(
            actual_p[t], actual_q[t], float(cached_ch[step_in_block]), float(cached_dis[step_in_block]),
            env.soc_kwh, live_cap, config,
        )
        out = env.step(actual_p[t], c, d, hour=int(hours[t]), actual_q_kvar=actual_q[t], cmd_q_kvar=q)
        p_g[t], s_g[t], pf_g[t], dis_a[t] = out["p_grid_kw"], out["s_grid_kva"], out["pf_grid"], out["p_discharge_kw"]

    kpi = compute_4q_billing_kpis("val", months, p_g, s_g, pf_g, actual_p, dis_a, tou, config, **env.get_4q_summary())
    return float(kpi["total_cost_usd"]), float(kpi["avg_monthly_peak_kva"])


def kkt_dfl_loss(
    out: dict[str, torch.Tensor],
    y_p: torch.Tensor,
    y_q: torch.Tensor,
    y_lt: torch.Tensor,
    mask: torch.Tensor,
    nu_p: torch.Tensor,
    nu_q: torch.Tensor,
    s_cap: torch.Tensor,
    e_cap_kwh: float = 500.0,
) -> torch.Tensor:
    """
    Exact Conic KKT Dual-Sensitivity DFL Loss:
      1. Envelope-Theorem dual-weighted asymmetric error: weights (P, Q) residuals by exact
         CLARABEL shadow prices (nu_p, nu_q), penalizing under-prediction 1.6x during binding peaks.
      2. Decision-sufficient peak-cap & surge-energy alignment: matches the exact 24h peak S
         and battery energy required above s_cap so CLARABEL pre-charges accurately.
      3. Anchor pinball loss preserves calibrated quantiles on non-peak hours.
    """
    err_p = out["p50"] - y_p
    err_q = out["q50"] - y_q

    # Under-predicting during a binding kVA peak fails to reserve SoC -> 1.6x asymmetric cost
    asym_p = torch.where(err_p < 0.0, 1.6, 1.0)
    asym_q = torch.where(err_q < 0.0, 1.5, 1.0)

    # Exact dual-weighted marginal dollar loss (normalized by $200 scale)
    dual_cost = (
        (asym_p * nu_p * err_p.abs() + asym_q * nu_q * err_q.abs()) * mask
    ).sum(dim=1).mean() / 200.0

    # Peak apparent power & surge energy above optimal cap (exact pre-charging sufficient statistics)
    s_true = torch.sqrt(y_p.pow(2) + y_q.pow(2) + 1e-4) * mask
    s_pred = torch.sqrt(out["p50"].pow(2) + out["q50"].pow(2) + 1e-4) * mask

    peak_err = (s_pred.max(dim=1).values - s_true.max(dim=1).values)
    peak_loss = torch.where(peak_err < 0.0, 1.5 * peak_err.abs(), peak_err.abs()).mean() / S_SCALE

    e_surge_true = torch.relu(s_true - s_cap[:, None]).sum(dim=1) * 0.25
    e_surge_pred = torch.relu(s_pred - s_cap[:, None]).sum(dim=1) * 0.25
    surge_loss = (e_surge_pred - e_surge_true).abs().mean() / e_cap_kwh

    anchor = joint_pq_loss(out, y_p, y_q, y_lt, mask)
    return dual_cost + 1.2 * peak_loss + 0.8 * surge_loss + 0.35 * anchor


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PlantSimulationConfig()
    bundle = load_pq_frame()
    solver = FourQuadrantSOCPSolver(config)

    # Hourly Jan-Aug origins (stride=4 matching MPC cadence -> ~5,300 windows)
    tr_origins = bundle["train_origins"][::4]
    # Full Sep-Oct contiguous validation block for exact closed-loop CLARABEL model selection
    val_block = np.where((bundle["months"] >= 9) & (bundle["months"] <= 10))[0]

    print(f"--- Phase 3: Exact CLARABEL KKT Dual-Sensitivity DFL on {device} ---")
    nu_p, nu_q, s_cap = precompute_clarabel_duals(bundle, tr_origins, config, solver)

    tr_loader = DataLoader(
        KKTDualDataset(bundle, tr_origins, nu_p, nu_q, s_cap),
        batch_size=128,
        shuffle=True,
        drop_last=True,
    )
    test_loader = DataLoader(PQForecastDataset(bundle, bundle["test_origins"]), batch_size=256, shuffle=False)

    ckpt = torch.load(PROCESSED_DIR / "pq_net_pretrained.pt", map_location=device, weights_only=True)
    model = JointPQNet().to(device)
    model.load_state_dict(ckpt["state_dict"])

    base_bill, base_peak = eval_closed_loop_clarabel_val(model, bundle, val_block, config, solver, device)
    print(f"  Epoch 00 (Pretrained JointPQNet) | Sep-Oct CLARABEL Bill = ${base_bill:,.2f} (peak={base_peak:.1f} kVA)")

    # Gently fine-tune full network with small LR so encoder adapts to KKT peak features without forgetting
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-2)
    epochs = 15
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_bill = base_bill
    best_peak = base_peak
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xh, xf, yp, yq, ylt, m, np_b, nq_b, sc_b in tr_loader:
            xh, xf = xh.to(device), xf.to(device)
            yp, yq, ylt, m = yp.to(device), yq.to(device), ylt.to(device), m.to(device)
            np_b, nq_b, sc_b = np_b.to(device), nq_b.to(device), sc_b.to(device)

            opt.zero_grad()
            out = model(xh, xf)
            loss = kkt_dfl_loss(out, yp, yq, ylt, m, np_b, nq_b, sc_b, config.bess.capacity_kwh)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())

        sched.step()
        tr_loss /= len(tr_loader)

        if ep in {1, 3, 5, 8, 11, 15}:
            val_bill, val_peak = eval_closed_loop_clarabel_val(model, bundle, val_block, config, solver, device)
            improved = val_bill < best_bill
            if improved:
                best_bill = val_bill
                best_peak = val_peak
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            mark = " *" if improved else ""
            print(
                f"  Epoch {ep:02d}/{epochs} | dfl_loss={tr_loss:.4f} | "
                f"Sep-Oct CLARABEL Bill = ${val_bill:,.2f} (peak={val_peak:.1f} kVA){mark}"
            )

    model.load_state_dict(best_state)
    print(
        f"KKT-DFL finished in {time.perf_counter() - t0:.1f}s "
        f"(Sep-Oct CLARABEL Bill: ${base_bill:,.2f} -> ${best_bill:,.2f}, peak {base_peak:.1f} -> {best_peak:.1f} kVA)"
    )

    torch.save({"state_dict": model.state_dict()}, PROCESSED_DIR / "pq_net_dfl.pt")
    dfl_test = predict_nn(model, test_loader, device)

    npz_path = PROCESSED_DIR / "pq_forecasts.npz"
    existing = dict(np.load(npz_path, allow_pickle=True))
    existing["dfl_p50"] = dfl_test["p50"]
    existing["dfl_q50"] = dfl_test["q50"]
    existing["dfl_p90"] = dfl_test["p90"]
    existing["dfl_q90"] = dfl_test["q90"]
    np.savez_compressed(npz_path, **existing)
    print(f"Saved pq_net_dfl.pt and updated {npz_path} with DFL forecasts.")


if __name__ == "__main__":
    main()