from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

from ml.train_forecaster import (
    HORIZON,
    MAX_TARGET_LAG,
    ORIGIN_COLS,
    SHORT_HORIZON,
    TARGET_CAL_COLS,
    add_holiday_feature,
    build_horizon_matrix,
    wmape,
)

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")

FEATURE_NAMES = (
    ORIGIN_COLS
    + [f"target_{c}" for c in TARGET_CAL_COLS]
    + ["target_lag_24h", "target_lag_7d", "target_lag_14d", "target_lag_21d", "target_weekly_mean", "horizon"]
)


def inspect_regime(df: pd.DataFrame, val_idx: np.ndarray, regime: str, horizons: list[int]) -> None:
    X_val, y_val = build_horizon_matrix(df, val_idx, horizons)
    model = xgb.XGBRegressor()
    model.load_model(str(MODELS_DIR / f"xgb_{regime}_p50.json"))
    preds = np.clip(model.predict(X_val), 0.0, None)

    print(f"\n================ {regime.upper()} REGIME (h={horizons[0]}..{horizons[-1]}) ================")
    print(f"Val wMAPE: {wmape(y_val, preds) * 100:.2f}% | Val MAE: {np.mean(np.abs(y_val - preds)):.2f} kW")

    # 1. Named Feature Importance (Bottom 8 = Prune Candidates, Top 8 = Signal)
    booster = model.get_booster()
    raw_scores = booster.get_score(importance_type="gain")
    named_scores = [(FEATURE_NAMES[int(k[1:])], v) for k, v in raw_scores.items()]
    named_scores.sort(key=lambda x: x[1], reverse=True)

    print("\nTop 8 Features by Gain:")
    for f, g in named_scores[:8]:
        print(f"  + {f:<24}: {g:,.1f}")

    print("\nBottom 8 Features by Gain (Prune Candidates):")
    for f, g in named_scores[-8:]:
        print(f"  - {f:<24}: {g:,.1f}")

    # 2. Error Breakdown by Target Hour & Regime (Idle vs Active)
    target_hours = X_val[:, len(ORIGIN_COLS)]  # target_hour
    eval_df = pd.DataFrame({"y": y_val, "pred": preds, "abs_err": np.abs(y_val - preds), "hour": target_hours})
    eval_df["regime"] = np.where(eval_df["y"] < 20.0, "Idle (<20kW)", "Active (>=20kW)")

    print("\nError by Plant Regime:")
    print(eval_df.groupby("regime").agg(count=("y", "size"), mean_y=("y", "mean"), mae=("abs_err", "mean")).round(1))

    print("\nWorst 5 Target Hours by MAE:")
    hour_err = eval_df.groupby("hour").agg(mean_y=("y", "mean"), mae=("abs_err", "mean")).sort_values("mae", ascending=False)
    print(hour_err.head(5).round(1))


def main() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "features_full.parquet")
    df = add_holiday_feature(df)
    months = df["month"].to_numpy()

    val_idx = np.where(
        (months[:-HORIZON] >= 9) & (months[:-HORIZON] <= 10) & (months[HORIZON:] <= 10)
    )[0][::4]

    inspect_regime(df, val_idx, "short", list(range(1, SHORT_HORIZON + 1)))
    inspect_regime(df, val_idx, "long", list(range(SHORT_HORIZON + 1, HORIZON + 1)))


if __name__ == "__main__":
    main()