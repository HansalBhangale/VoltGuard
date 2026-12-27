import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import xgboost as xgb

from forecasting.conformal_2d import ConformalEllipse2D
from forecasting.pq_dataset import (
    HIST_LEN,
    HORIZON,
    P_SCALE,
    Q_SCALE,
    PQForecastDataset,
    load_pq_frame,
)
from forecasting.pq_net import JointPQNet, joint_pq_loss

PROCESSED_DIR = Path("data/processed")


def wmape(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> float:
    num = np.sum(np.abs(y_true - y_pred) * mask)
    den = np.sum(np.abs(y_true) * mask)
    return float((num / max(den, 1e-6)) * 100.0)


def build_xgb_matrix(
    bundle: dict,
    origins: np.ndarray,
    horizons: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build pooled tabular features for 2-regime independent XGBoost baseline."""
    hist = bundle["hist_feats"]
    fut = bundle["fut_feats"]
    p_all = bundle["p_kw"]
    q_all = bundle["q_kvar"]
    n_total = len(p_all)

    # Summary of recent history strictly <= t-1 for each origin
    p_last = hist[origins - 1, 0]
    q_last = hist[origins - 1, 1]
    s_last = hist[origins - 1, 2]
    pf_last = hist[origins - 1, 3]
    p_1h = np.array([hist[t - 4 : t, 0].mean() for t in origins], dtype=np.float32)
    q_1h = np.array([hist[t - 4 : t, 1].mean() for t in origins], dtype=np.float32)
    p_4h = np.array([hist[t - 16 : t, 0].mean() for t in origins], dtype=np.float32)
    q_4h = np.array([hist[t - 16 : t, 1].mean() for t in origins], dtype=np.float32)
    orig_feats = np.stack([p_last, q_last, s_last, pf_last, p_1h, q_1h, p_4h, q_4h], axis=-1)

    n_o = len(origins)
    n_h = len(horizons)
    o_rep = np.repeat(orig_feats, n_h, axis=0)
    t_idx = np.repeat(origins, n_h) + np.tile(horizons, n_o)
    h_col = (np.tile(horizons, n_o).astype(np.float32) / float(HORIZON))[:, None]

    X = np.concatenate([o_rep, fut[t_idx], h_col], axis=-1)
    valid = t_idx < n_total
    t_safe = np.minimum(t_idx, n_total - 1)
    y_p = np.where(valid, p_all[t_safe], 0.0).astype(np.float32)
    y_q = np.where(valid, q_all[t_safe], 0.0).astype(np.float32)
    return X, y_p, y_q


def train_independent_xgb(bundle: dict) -> dict[str, np.ndarray]:
    """Train 2-regime independent XGBoost baselines for P and Q separately."""
    t0 = time.perf_counter()
    print("\n--- Training Independent 2-Regime XGBoost (P & Q) Baseline ---")
    train_orig = bundle["train_origins"]
    test_orig = bundle["test_origins"]

    short_h = np.arange(0, 4)
    long_h = np.arange(4, HORIZON)

    X_tr_s, yp_tr_s, yq_tr_s = build_xgb_matrix(bundle, train_orig, short_h)
    # Stride long-horizon training origins by 6 (~3,500 origins x 92 horizons = 320k rows) for fast training
    X_tr_l, yp_tr_l, yq_tr_l = build_xgb_matrix(bundle, train_orig[::6], long_h)

    params = dict(
        n_estimators=220,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )

    m_p_s = xgb.XGBRegressor(**params).fit(X_tr_s, yp_tr_s)
    m_q_s = xgb.XGBRegressor(**params).fit(X_tr_s, yq_tr_s)
    m_p_l = xgb.XGBRegressor(**params).fit(X_tr_l, yp_tr_l)
    m_q_l = xgb.XGBRegressor(**params).fit(X_tr_l, yq_tr_l)

    n_te = len(test_orig)
    xgb_p50 = np.zeros((n_te, HORIZON), dtype=np.float32)
    xgb_q50 = np.zeros((n_te, HORIZON), dtype=np.float32)

    X_te_s, _, _ = build_xgb_matrix(bundle, test_orig, short_h)
    xgb_p50[:, :4] = np.maximum(0.0, m_p_s.predict(X_te_s)).reshape(n_te, 4)
    xgb_q50[:, :4] = m_q_s.predict(X_te_s).reshape(n_te, 4)

    # Predict long horizons in chunks to keep RAM tiny
    chunk = 1000
    for start in range(0, n_te, chunk):
        end = min(start + chunk, n_te)
        X_c, _, _ = build_xgb_matrix(bundle, test_orig[start:end], long_h)
        xgb_p50[start:end, 4:] = np.maximum(0.0, m_p_l.predict(X_c)).reshape(end - start, len(long_h))
        xgb_q50[start:end, 4:] = m_q_l.predict(X_c).reshape(end - start, len(long_h))

    print(f"Independent XGBoost finished in {time.perf_counter() - t0:.1f}s")
    return {"xgb_p50": xgb_p50, "xgb_q50": xgb_q50}


@torch.no_grad()
def predict_nn(model: JointPQNet, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    p50s, p90s, q50s, q90s, yps, yqs, masks = [], [], [], [], [], [], []
    for xh, xf, yp, yq, _, m in loader:
        out = model(xh.to(device), xf.to(device))
        p50s.append(out["p50"].cpu().numpy())
        p90s.append(out["p90"].cpu().numpy())
        q50s.append(out["q50"].cpu().numpy())
        q90s.append(out["q90"].cpu().numpy())
        yps.append(yp.numpy())
        yqs.append(yq.numpy())
        masks.append(m.numpy())
    return {
        "p50": np.concatenate(p50s, axis=0),
        "p90": np.concatenate(p90s, axis=0),
        "q50": np.concatenate(q50s, axis=0),
        "q90": np.concatenate(q90s, axis=0),
        "y_p": np.concatenate(yps, axis=0),
        "y_q": np.concatenate(yqs, axis=0),
        "mask": np.concatenate(masks, axis=0),
    }


def train_joint_pq_net(bundle: dict, epochs: int = 25, batch_size: int = 256) -> tuple[JointPQNet, dict, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- Training Multi-Task JointPQNet on {device} ({epochs} epochs) ---")

    torch.manual_seed(42)
    np.random.seed(42)

    train_ds = PQForecastDataset(bundle, bundle["train_origins"])
    val_ds = PQForecastDataset(bundle, bundle["val_origins"])
    test_ds = PQForecastDataset(bundle, bundle["test_origins"])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = JointPQNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_state = None
    stale_epochs = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xh, xf, yp, yq, ylt, m in train_loader:
            xh, xf = xh.to(device), xf.to(device)
            yp, yq, ylt, m = yp.to(device), yq.to(device), ylt.to(device), m.to(device)

            # Mild feature noise reduces memorization across overlapping sliding windows
            xh_in = xh + 0.015 * torch.randn_like(xh)
            xf_in = xf + 0.015 * torch.randn_like(xf)
            xf_in[..., 5] = xf[..., 5]  # Keep binary is_day_off exact

            opt.zero_grad()
            out = model(xh_in, xf_in)
            loss = joint_pq_loss(out, yp, yq, ylt, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
        sched.step()
        tr_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xh, xf, yp, yq, ylt, m in val_loader:
                out = model(xh.to(device), xf.to(device))
                val_loss += float(joint_pq_loss(out, yp.to(device), yq.to(device), ylt.to(device), m.to(device)).item())
        val_loss /= len(val_loader)

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1

        if ep in {1, 3, 5, 10, 15, epochs} or stale_epochs == 0:
            print(f"  Epoch {ep:02d}/{epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | best={best_val:.4f}")
        if stale_epochs >= 6:
            print(f"  Early stopping at epoch {ep} (best val_loss={best_val:.4f})")
            break
    

    model.load_state_dict(best_state)
    print(f"JointPQNet finished in {time.perf_counter() - t0:.1f}s (best val_loss={best_val:.4f})")

    val_preds = predict_nn(model, val_loader, device)
    test_preds = predict_nn(model, test_loader, device)
    return model, val_preds, test_preds


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_pq_frame()
    print(
        f"Loaded splits -> Train: {len(bundle['train_origins']):,} | "
        f"Val/Cal (Sep-Oct): {len(bundle['val_origins']):,} | "
        f"Holdout Test (Nov-Dec): {len(bundle['test_origins']):,}"
    )

    xgb_out = train_independent_xgb(bundle)
    model, val_nn, test_nn = train_joint_pq_net(bundle, epochs=25, batch_size=256)

    # Fit 2D Mahalanobis Conformal Prediction Ellipses on Sep-Oct validation residuals
    conf2d = ConformalEllipse2D(alpha=0.10, cov_reg=25.0).fit(
        val_nn["y_p"], val_nn["y_q"], val_nn["p50"], val_nn["q50"]
    )
    cov_metrics = conf2d.evaluate_coverage(
        test_nn["y_p"], test_nn["y_q"], test_nn["p50"], test_nn["q50"], test_nn["mask"]
    )
    nn_p_ell, nn_q_ell = conf2d.project_apparent_power_upper(test_nn["p50"], test_nn["q50"], radius_scale=1.0)

    # Evaluate Nov-Dec Holdout Forecasting Accuracy (P, Q, and Apparent Power S)
    y_p, y_q, mask = test_nn["y_p"], test_nn["y_q"], test_nn["mask"]
    y_s = np.hypot(y_p, y_q)
    xgb_s = np.hypot(xgb_out["xgb_p50"], xgb_out["xgb_q50"])
    nn_s = np.hypot(test_nn["p50"], test_nn["q50"])

    rows = []
    for label, p_hat, q_hat, s_hat in [
        ("Independent XGBoost (P & Q)", xgb_out["xgb_p50"], xgb_out["xgb_q50"], xgb_s),
        ("Multi-Task JointPQNet (PyTorch)", test_nn["p50"], test_nn["q50"], nn_s),
    ]:
        rows.append({
            "model": label,
            "P_1h_wMAPE%": round(wmape(y_p[:, :4], p_hat[:, :4], mask[:, :4]), 2),
            "P_24h_wMAPE%": round(wmape(y_p, p_hat, mask), 2),
            "Q_1h_wMAPE%": round(wmape(y_q[:, :4], q_hat[:, :4], mask[:, :4]), 2),
            "Q_24h_wMAPE%": round(wmape(y_q, q_hat, mask), 2),
            "S_1h_wMAPE%": round(wmape(y_s[:, :4], s_hat[:, :4], mask[:, :4]), 2),
            "S_24h_wMAPE%": round(wmape(y_s, s_hat, mask), 2),
        })

    print("\n=== Phase 2 Holdout Forecast Comparison (Nov-Dec) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== 2D Mahalanobis Conformal Ellipse Coverage (Target: 90.0%) ===")
    print(cov_metrics)

    # Save checkpoints & test forecast bundle for Phase 3 (DFL) and 6-way SOCP benchmarking
    torch.save(
        {"state_dict": model.state_dict(), "P_SCALE": P_SCALE, "Q_SCALE": Q_SCALE},
        PROCESSED_DIR / "pq_net_pretrained.pt",
    )
    conf2d.save(PROCESSED_DIR / "conformal_2d.npz")

    te_idx = bundle["test_origins"]
    np.savez_compressed(
        PROCESSED_DIR / "pq_forecasts.npz",
        timestamps=bundle["timestamps"][te_idx].astype(str),
        actual_p=bundle["p_kw"][te_idx],
        actual_q=bundle["q_kvar"][te_idx],
        actual_s=bundle["s_kva"][te_idx],
        xgb_p50=xgb_out["xgb_p50"],
        xgb_q50=xgb_out["xgb_q50"],
        nn_p50=test_nn["p50"],
        nn_q50=test_nn["q50"],
        nn_p90=test_nn["p90"],
        nn_q90=test_nn["q90"],
        nn_p_ell=nn_p_ell,
        nn_q_ell=nn_q_ell,
        valid_mask=mask,
    )
    print(f"\nSaved pq_net_pretrained.pt, conformal_2d.npz & pq_forecasts.npz to {PROCESSED_DIR}/")


if __name__ == "__main__":
    main()