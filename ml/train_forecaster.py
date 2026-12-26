import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

try:
    import holidays
    KR_HOLIDAYS = holidays.KR(years=2018)
except ImportError:
    KR_HOLIDAYS = set()

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
HORIZON = 96
SHORT_HORIZON = 4
MAX_TARGET_LAG = 2016  # 21 days
QUANTILES = {"p10": 0.10, "p50": 0.50, "p90": 0.90}

# Pruned, regime-specific origin features
SHORT_ORIGIN_COLS = [
    "power_kw",
    "power_lag_1",
    "power_lag_2",
    "ramp_15m",
    "ramp_1h",
    "power_roll_mean_4",
    "power_roll_std_4",
    "power_roll_max_4",
    "power_roll_mean_24",
    "power_roll_mean_96",
    "is_day_off",
]

LONG_ORIGIN_COLS = [
    "power_kw",
    "power_roll_mean_24",
    "power_roll_mean_96",
    "power_roll_mean_672",
    "power_roll_max_672",
    "is_day_off",
]

TARGET_CAL_COLS = [
    "hour",
    "day_of_week",
    "is_day_off",
    "tod_sin",
    "tod_cos",
    "dow_cos",
]


def add_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    is_kr_holiday = df["timestamp"].dt.date.isin(KR_HOLIDAYS).astype(int)
    df["is_day_off"] = ((df["is_weekend"] == 1) | (is_kr_holiday == 1)).astype(int)

    # Short-term furnace ramp momentum
    df["ramp_15m"] = df["power_kw"] - df["power_lag_1"]
    df["ramp_1h"] = df["power_kw"] - df["power_lag_4"]

    # Centered +-30 min (5-step) smoothed load — ONLY indexed at >= 7 days in the past (zero leakage)
    df["power_smooth_5"] = df["power_kw"].rolling(5, center=True, min_periods=1).mean()
    return df


def build_horizon_matrix(
    df: pd.DataFrame, origin_indices: np.ndarray, horizons: list[int], origin_cols: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    origin_vals = df[origin_cols].to_numpy(dtype=np.float32)
    cal_vals = df[TARGET_CAL_COLS].to_numpy(dtype=np.float32)
    power_vals = df["power_kw"].to_numpy(dtype=np.float32)
    smooth_vals = df["power_smooth_5"].to_numpy(dtype=np.float32)

    n_origins = len(origin_indices)
    n_h = len(horizons)
    n_origin_f = len(origin_cols)
    n_cal_f = len(TARGET_CAL_COLS)

    # +8 target-aligned seasonal features + horizon
    X = np.empty((n_origins * n_h, n_origin_f + n_cal_f + 9), dtype=np.float32)
    y = np.empty(n_origins * n_h, dtype=np.float32)

    for i, h in enumerate(horizons):
        sl = slice(i * n_origins, (i + 1) * n_origins)
        target_idx = origin_indices + h

        lag_24h = power_vals[target_idx - 96]
        lag_7d = power_vals[target_idx - 672]
        lag_14d = power_vals[target_idx - 1344]
        lag_21d = power_vals[target_idx - 2016]

        weekly_stack = np.vstack([lag_7d, lag_14d, lag_21d])
        weekly_mean = np.mean(weekly_stack, axis=0)
        weekly_median = np.median(weekly_stack, axis=0)

        # Shift-jitter smoothed lags (+-30 min around 7d and 14d ago)
        smooth_7d = smooth_vals[target_idx - 672]
        smooth_14d = smooth_vals[target_idx - 1344]

        X[sl, :n_origin_f] = origin_vals[origin_indices]
        X[sl, n_origin_f : n_origin_f + n_cal_f] = cal_vals[target_idx]
        X[sl, -9] = lag_24h
        X[sl, -8] = lag_7d
        X[sl, -7] = lag_14d
        X[sl, -6] = lag_21d
        X[sl, -5] = weekly_mean
        X[sl, -4] = weekly_median
        X[sl, -3] = smooth_7d
        X[sl, -2] = smooth_14d
        X[sl, -1] = h

        y[sl] = power_vals[target_idx]

    return X, y


def train_regime(
    df: pd.DataFrame,
    regime_name: str,
    horizons: list[int],
    origin_cols: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    print(f"\n=== Regime: {regime_name} (h={horizons[0]}..{horizons[-1]}, {len(origin_cols)} origin feats) ===")
    X_train, y_train = build_horizon_matrix(df, train_idx, horizons, origin_cols)
    X_val, y_val = build_horizon_matrix(df, val_idx, horizons, origin_cols)
    X_test, y_test = build_horizon_matrix(df, test_idx, horizons, origin_cols)

    preds_val, preds_test = {}, {}
    n_h = len(horizons)

    for name, q in QUANTILES.items():
        print(f"  Training {regime_name} {name} (alpha={q}) on CUDA...")
        model = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            tree_method="hist",
            device="cuda",
            n_estimators=1500,
            learning_rate=0.025,
            max_depth=6 if regime_name == "short" else 7,
            min_child_weight=20 if regime_name == "short" else 30,
            reg_alpha=1.0,
            reg_lambda=5.0,
            colsample_bytree=0.8,
            subsample=0.8,
            early_stopping_rounds=60,
            random_state=42,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        model.save_model(str(MODELS_DIR / f"xgb_{regime_name}_{name}.json"))

        raw_val = np.clip(model.predict(X_val), 0.0, None)
        raw_test = np.clip(model.predict(X_test), 0.0, None)

        preds_val[name] = raw_val.reshape(n_h, len(val_idx)).T
        preds_test[name] = raw_test.reshape(n_h, len(test_idx)).T

    y_val_mat = y_val.reshape(n_h, len(val_idx)).T
    y_test_mat = y_test.reshape(n_h, len(test_idx)).T
    return preds_val, preds_test, y_val_mat, y_test_mat


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-8))


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED_DIR / "features_full.parquet")
    df = add_engineered_columns(df)
    months = df["month"].to_numpy()

    train_base = np.where((months[:-HORIZON] <= 8) & (months[HORIZON:] <= 8))[0]
    train_base = train_base[train_base >= MAX_TARGET_LAG]

    val_idx = np.where(
        (months[:-HORIZON] >= 9) & (months[:-HORIZON] <= 10) & (months[HORIZON:] <= 10)
    )[0][::4]
    test_idx = np.where(months[:-HORIZON] >= 11)[0]

    short_h = list(range(1, SHORT_HORIZON + 1))
    val_s, test_s, y_val_s, y_test_s = train_regime(
        df, "short", short_h, SHORT_ORIGIN_COLS, train_base, val_idx, test_idx
    )

    long_h = list(range(SHORT_HORIZON + 1, HORIZON + 1))
    val_l, test_l, y_val_l, y_test_l = train_regime(
        df, "long", long_h, LONG_ORIGIN_COLS, train_base[::2], val_idx, test_idx
    )

    preds_val = {k: np.hstack([val_s[k], val_l[k]]) for k in QUANTILES}
    preds_test = {k: np.hstack([test_s[k], test_l[k]]) for k in QUANTILES}
    y_val_mat = np.hstack([y_val_s, y_val_l])
    y_test_mat = np.hstack([y_test_s, y_test_l])

    # Horizon-Aware CQR Calibration
    val_scores = np.maximum(preds_val["p10"] - y_val_mat, y_val_mat - preds_val["p90"])
    q_cal = np.quantile(val_scores, 0.80, axis=0)

    p50 = preds_test["p50"]
    p10 = np.clip(preds_test["p10"] - q_cal[None, :], 0.0, p50)
    p90 = np.maximum(preds_test["p90"] + q_cal[None, :], p50)

    metrics = {
        "val_wmape_p50_1h": round(wmape(y_val_s, val_s["p50"]) * 100, 2),
        "val_wmape_p50_long": round(wmape(y_val_l, val_l["p50"]) * 100, 2),
        "test_wmape_p50_15m": round(wmape(y_test_mat[:, :1], p50[:, :1]) * 100, 2),
        "test_wmape_p50_1h": round(wmape(y_test_mat[:, :4], p50[:, :4]) * 100, 2),
        "test_wmape_p50_24h": round(wmape(y_test_mat[:, 92:], p50[:, 92:]) * 100, 2),
        "test_wmape_p50_overall": round(wmape(y_test_mat, p50) * 100, 2),
        "test_mae_p50_kw": round(float(np.mean(np.abs(y_test_mat - p50))), 2),
        "pinball_p10": round(pinball_loss(y_test_mat, p10, 0.10), 2),
        "pinball_p50": round(pinball_loss(y_test_mat, p50, 0.50), 2),
        "pinball_p90": round(pinball_loss(y_test_mat, p90, 0.90), 2),
        "coverage_80pct_cqr": round(float(np.mean((y_test_mat >= p10) & (y_test_mat <= p90))) * 100, 2),
    }

    print("\n--- Pruned 2-Regime Forecast Metrics ---")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    with open(PROCESSED_DIR / "forecast_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    np.savez_compressed(
        PROCESSED_DIR / "test_forecasts.npz",
        timestamps=df["timestamp"].iloc[test_idx].astype(str).to_numpy(),
        actual_kw=df["power_kw"].iloc[test_idx].to_numpy(dtype=np.float32),
        p10=p10.astype(np.float32),
        p50=p50.astype(np.float32),
        p90=p90.astype(np.float32),
    )
    print(f"\nSaved pruned forecast archive to {PROCESSED_DIR / 'test_forecasts.npz'}")


if __name__ == "__main__":
    main()