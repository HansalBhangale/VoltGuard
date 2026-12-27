import time
from pathlib import Path
import numpy as np
import pandas as pd


def audit_dataset() -> None:
    path = Path("data/raw/Steel_industry_data.csv")
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    print("=== Columns ===")
    for c in df.columns:
        print(f"  - {c}")

    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed")
    df = df.sort_values("date").reset_index(drop=True)

    # Identify reactive power & PF columns robustly
    lag_q_col = next(c for c in df.columns if "lagging" in c.lower() and "reactive" in c.lower())
    lead_q_col = next(c for c in df.columns if "leading" in c.lower() and "reactive" in c.lower())
    lag_pf_col = next(c for c in df.columns if "lagging" in c.lower() and "factor" in c.lower())
    lead_pf_col = next(c for c in df.columns if "leading" in c.lower() and "factor" in c.lower())

    # Convert 15-min energy (kWh / kVarh) to average power (kW / kVAr)
    df["P_kw"] = df["Usage_kWh"] * 4.0
    df["Q_lag_kvar"] = df[lag_q_col] * 4.0
    df["Q_lead_kvar"] = df[lead_q_col] * 4.0
    df["Q_net_kvar"] = df["Q_lag_kvar"] - df["Q_lead_kvar"]
    df["S_kva"] = np.sqrt(df["P_kw"] ** 2 + df["Q_net_kvar"] ** 2)
    df["PF_calc"] = np.where(df["S_kva"] > 1e-3, df["P_kw"] / df["S_kva"], 1.0)
    df["month"] = df["date"].dt.month

    for label, sub in [
        ("Full Year (Jan-Dec)", df),
        ("Train/Val (Jan-Oct)", df[df["month"] <= 10]),
        ("Holdout (Nov-Dec)", df[df["month"] >= 11]),
    ]:
        active = sub[sub["P_kw"] > 20.0]
        high_load = sub[sub["P_kw"] > 300.0]

        monthly_p_peaks = sub.groupby("month")["P_kw"].max()
        monthly_s_peaks = sub.groupby("month")["S_kva"].max()
        pf_below_90 = (active["PF_calc"] < 0.90).mean() * 100.0
        pf_below_85 = (active["PF_calc"] < 0.85).mean() * 100.0

        # Excess reactive power above the PF=0.90 threshold: |Q| - 0.4843 * P
        tan_phi_90 = np.tan(np.arccos(0.90))
        excess_q = np.maximum(0.0, np.abs(sub["Q_net_kvar"]) - tan_phi_90 * sub["P_kw"])

        print(f"\n=== {label} (n={len(sub):,}) ===")
        print(f"  P_kw      : mean={sub['P_kw'].mean():.1f}, p95={sub['P_kw'].quantile(0.95):.1f}, max={sub['P_kw'].max():.1f}")
        print(f"  Q_net_kvar: mean={sub['Q_net_kvar'].mean():.1f}, p95={sub['Q_net_kvar'].quantile(0.95):.1f}, min={sub['Q_net_kvar'].min():.1f}, max={sub['Q_net_kvar'].max():.1f}")
        print(f"  S_kva     : mean={sub['S_kva'].mean():.1f}, p95={sub['S_kva'].quantile(0.95):.1f}, max={sub['S_kva'].max():.1f}")
        print(f"  Avg Monthly Peak: P={monthly_p_peaks.mean():.1f} kW vs. S={monthly_s_peaks.mean():.1f} kVA (+{monthly_s_peaks.mean() - monthly_p_peaks.mean():.1f} kVA gap)")
        print(f"  Corr(P, Q_net): all={sub['P_kw'].corr(sub['Q_net_kvar']):.3f} | active(>20kW)={active['P_kw'].corr(active['Q_net_kvar']):.3f} | peaks(>300kW)={high_load['P_kw'].corr(high_load['Q_net_kvar']):.3f}")
        print(f"  Active PF < 0.90: {pf_below_90:.1f}% of active steps | Active PF < 0.85: {pf_below_85:.1f}%")
        print(f"  Total Excess kVArh above PF=0.90: {(excess_q * 0.25).sum():,.1f} kVArh")

    # Show exact Nov & Dec monthly peak breakdown
    print("\n=== Nov & Dec Monthly Peak Breakdown ===")
    for m in [11, 12]:
        sub = df[df["month"] == m]
        p_idx = sub["P_kw"].idxmax()
        s_idx = sub["S_kva"].idxmax()
        print(
            f"  Month {m}: Max P={sub.loc[p_idx, 'P_kw']:.1f} kW (Q={sub.loc[p_idx, 'Q_net_kvar']:.1f} kVAr, PF={sub.loc[p_idx, 'PF_calc']:.3f}) | "
            f"Max S={sub.loc[s_idx, 'S_kva']:.1f} kVA (P={sub.loc[s_idx, 'P_kw']:.1f} kW, Q={sub.loc[s_idx, 'Q_net_kvar']:.1f} kVAr, PF={sub.loc[s_idx, 'PF_calc']:.3f})"
        )

    if "Load_Type" in df.columns:
        print("\n=== Load_Type Distribution (Holdout Nov-Dec) ===")
        print(df[df["month"] >= 11]["Load_Type"].value_counts().to_string())


def audit_solvers() -> None:
    print("\n=== Solver & Differentiable Layer Check ===")
    try:
        import cvxpy as cp

        H = 96
        p = cp.Variable(H)
        q = cp.Variable(H)
        s_peak = cp.Variable(nonneg=True)
        load_p = cp.Parameter(H, value=np.full(H, 400.0))
        load_q = cp.Parameter(H, value=np.full(H, 220.0))

        # Vectorized SOC constraints: ||[p_t, q_t]||_2 <= 250 and ||[load_p+p, load_q-q]||_2 <= s_peak
        inv_vecs = cp.vstack([p, q])
        grid_vecs = cp.vstack([load_p + p, load_q - q])
        constraints = [
            cp.SOC(np.full(H, 250.0), inv_vecs, axis=0),
            cp.SOC(cp.hstack([s_peak] * H), grid_vecs, axis=0),
            load_p + p >= 0,
        ]
        prob = cp.Problem(cp.Minimize(18.0 * s_peak + 0.05 * cp.sum(cp.abs(p))), constraints)
        assert prob.is_dpp(), "SOCP problem is not DPP-compliant!"

        t0 = time.perf_counter()
        prob.solve(solver=cp.CLARABEL)
        t1 = time.perf_counter()
        # Second solve tests warm DPP parameter update speed
        load_p.value = np.full(H, 450.0)
        prob.solve(solver=cp.CLARABEL)
        t2 = time.perf_counter()

        print(f"  CVXPY {cp.__version__} + CLARABEL: OK (status={prob.status})")
        print(f"  96-step SOCP compile+solve: {(t1 - t0)*1000:.1f} ms | DPP re-solve: {(t2 - t1)*1000:.1f} ms")
    except Exception as e:
        print(f"  CVXPY / CLARABEL FAILED: {type(e).__name__}: {e}")
        return

    try:
        import torch
        from cvxpylayers.torch import CvxpyLayer

        H_dfl = 16
        p = cp.Variable(H_dfl)
        q = cp.Variable(H_dfl)
        s_peak = cp.Variable(nonneg=True)
        lp = cp.Parameter(H_dfl)
        lq = cp.Parameter(H_dfl)
        constraints = [
            cp.SOC(np.full(H_dfl, 250.0), cp.vstack([p, q]), axis=0),
            cp.SOC(cp.hstack([s_peak] * H_dfl), cp.vstack([lp + p, lq - q]), axis=0),
            lp + p >= 0,
        ]
        prob_dfl = cp.Problem(cp.Minimize(18.0 * s_peak + 0.01 * cp.sum_squares(p)), constraints)
        layer = CvxpyLayer(prob_dfl, parameters=[lp, lq], variables=[p, q, s_peak])

        lp_t = torch.full((4, H_dfl), 400.0, requires_grad=True)
        lq_t = torch.full((4, H_dfl), 220.0, requires_grad=True)

        t0 = time.perf_counter()
        p_out, q_out, s_out = layer(lp_t, lq_t)
        loss = s_out.sum()
        loss.backward()
        t1 = time.perf_counter()
        print(f"  cvxpylayers (batch=4, H=16 SOCP fwd+bwd): OK in {(t1 - t0)*1000:.1f} ms | grad_norm={lp_t.grad.norm().item():.4f}")
    except Exception as e:
        print(f"  cvxpylayers unavailable/failed ({type(e).__name__}: {e})")
        print("  -> Will use GPU-native Pure PyTorch Unrolled PDHG SOCP layer in Phase 3.")


if __name__ == "__main__":
    audit_dataset()
    audit_solvers()