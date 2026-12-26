from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")


def run_eda() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "features_full.parquet")

    # 1. Distribution Shift: Train vs Val vs Test
    print("=== 1. Load Distribution by Split (power_kw) ===")
    splits = {
        "Train (Jan-Aug)": df[df["month"] <= 8]["power_kw"],
        "Val   (Sep-Oct)": df[(df["month"] >= 9) & (df["month"] <= 10)]["power_kw"],
        "Test  (Nov-Dec)": df[df["month"] >= 11]["power_kw"],
    }
    summary = pd.DataFrame({
        name: {
            "mean_kw": round(s.mean(), 1),
            "std_kw": round(s.std(), 1),
            "p50_kw": round(s.median(), 1),
            "p90_kw": round(s.quantile(0.90), 1),
            "max_kw": round(s.max(), 1),
            "idle_% (<20kW)": round((s < 20).mean() * 100, 1),
        }
        for name, s in splits.items()
    }).T
    print(summary, "\n")

    # 2. Weekday Shutdown / Holiday Detector
    daily = df.groupby(df["timestamp"].dt.date).agg(
        mean_kw=("power_kw", "mean"),
        is_weekend=("is_weekend", "first"),
    )
    weekday_shutdowns = daily[(daily["is_weekend"] == 0) & (daily["mean_kw"] < 30)]
    print(f"=== 2. Weekday Idle/Holiday Anomalies ({len(weekday_shutdowns)} days) ===")
    print(weekday_shutdowns.head(10), "\n")

    # 3. Autocorrelation at Key Lags
    print("=== 3. Autocorrelation (Signal Strength by Lag) ===")
    for label, lag in [("15m", 1), ("1h", 4), ("6h", 24), ("24h", 96), ("7d", 672), ("14d", 1344)]:
        corr = df["power_kw"].autocorr(lag=lag)
        print(f"  Lag {label:>3} ({lag:>4} steps): r = {corr:.3f}")

    # 4. Feature Importance from Trained P50 Model (if available)
    model_path = MODELS_DIR / "xgb_p50.json"
    if model_path.exists():
        print("\n=== 4. Top 12 Features by Gain (P50 Model) ===")
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        scores = booster.get_score(importance_type="gain")
        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:12]
        for feat, gain in top:
            print(f"  {feat:<22}: {gain:,.1f}")


if __name__ == "__main__":
    run_eda()