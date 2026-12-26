from pathlib import Path
import numpy as np
import pandas as pd

RAW_DATA_PATH = Path("data/raw/Steel_industry_data.csv")
PROCESSED_DIR = Path("data/processed")

# Columns that represent contemporaneous measurements (LEAKAGE if used at time t)
LEAKAGE_COLS = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "Load_Type",
]


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # 1. Parse DD/MM/YYYY HH:MM timestamps and sort strictly chronologically
    df["timestamp"] = pd.to_datetime(df["date"], dayfirst=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # 2. Verify no duplicate timestamps
    dupes = df["timestamp"].duplicated().sum()
    if dupes > 0:
        print(f"Warning: Dropping {dupes} duplicate timestamps.")
        df = df.drop_duplicates(subset=["timestamp"]).reset_index(drop=True)

    # 3. Convert 15-min energy (kWh) to average power (kW)
    df["power_kw"] = df["Usage_kWh"] * 4.0

    # 4. Keep raw reactive power / PF only for optional post-hoc analytics, not as model features
    df = df.drop(columns=["date"])
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Calendar & Cyclical Features (Known in advance for any horizon) ---
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["minute"] = ts.dt.minute
    df["day_of_week"] = ts.dt.dayofweek  # 0=Mon, 6=Sun
    df["month"] = ts.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Continuous time-of-day in [0, 24)
    time_of_day = df["hour"] + df["minute"] / 60.0
    df["tod_sin"] = np.sin(2 * np.pi * time_of_day / 24.0)
    df["tod_cos"] = np.cos(2 * np.pi * time_of_day / 24.0)

    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)

    # --- Leakage-Safe Lag Features (Strictly past values of target) ---
    # 1 step = 15 min | 4 = 1h | 96 = 24h | 672 = 7 days
    lag_steps = [1, 2, 4, 8, 96, 192, 672]
    for lag in lag_steps:
        df[f"power_lag_{lag}"] = df["power_kw"].shift(lag)

    # --- Leakage-Safe Rolling Statistics ---
    # Shift by 1 FIRST so the current timestamp t is never included in its own rolling window
    shifted_power = df["power_kw"].shift(1)
    for window in [4, 24, 96, 672]:  # 1h, 6h, 24h, 7d
        roll = shifted_power.rolling(window=window, min_periods=1)
        df[f"power_roll_mean_{window}"] = roll.mean()
        df[f"power_roll_std_{window}"] = roll.std().fillna(0.0)
        df[f"power_roll_max_{window}"] = roll.max()

    # Drop contemporaneous leakage columns so they can't accidentally enter training
    cols_to_drop = [c for c in LEAKAGE_COLS + ["WeekStatus", "Day_of_week", "NSM"] if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Drop initial rows with NaN lags (first 7 days)
    df = df.dropna().reset_index(drop=True)
    return df


def split_and_save(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Strict chronological split by billing month
    train = df[df["month"] <= 8].reset_index(drop=True)
    val = df[(df["month"] >= 9) & (df["month"] <= 10)].reset_index(drop=True)
    test = df[df["month"] >= 11].reset_index(drop=True)

    df.to_parquet(out_dir / "features_full.parquet", index=False)
    train.to_parquet(out_dir / "train.parquet", index=False)
    val.to_parquet(out_dir / "val.parquet", index=False)
    test.to_parquet(out_dir / "test.parquet", index=False)

    print(f"Saved processed datasets to {out_dir}/")
    print(f"  Train (Jan-Aug): {len(train):,} rows | Peak: {train['power_kw'].max():.1f} kW")
    print(f"  Val   (Sep-Oct): {len(val):,} rows | Peak: {val['power_kw'].max():.1f} kW")
    print(f"  Test  (Nov-Dec): {len(test):,} rows | Peak: {test['power_kw'].max():.1f} kW")


if __name__ == "__main__":
    raw_df = load_and_clean(RAW_DATA_PATH)
    feat_df = build_features(raw_df)
    split_and_save(feat_df, PROCESSED_DIR)