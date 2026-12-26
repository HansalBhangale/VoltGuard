from pathlib import Path
import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from config import PlantSimulationConfig
from optimizer.rl_env import BESSGymEnv


def load_train_arrays(cfg: PlantSimulationConfig) -> dict:
    """Load Jan-Oct 15-min plant data and build observation arrays for RL training."""
    candidates = [
        Path("data/processed/steel_clean.parquet"),
        Path("data/processed/clean_data.parquet"),
        Path("data/raw/Steel_industry_data.csv"),
        Path("data/Steel_industry_data.csv"),
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError(
            "Could not find the Steel dataset in data/processed/ or data/raw/. "
            "Update `candidates` in optimizer/train_rl.py with your exact file path."
        )

    print(f"Loading training data from: {data_path}")
    df = pd.read_parquet(data_path) if data_path.suffix == ".parquet" else pd.read_csv(data_path)

    # Normalize timestamp & power column names
    ts_col = next(c for c in df.columns if c.lower() in {"date", "timestamp", "datetime"})
    pwr_col = next(c for c in df.columns if c.lower() in {"usage_kwh", "power_kw", "actual_kw"})

    df[ts_col] = pd.to_datetime(df[ts_col], dayfirst=True, format="mixed")
    df = df.sort_values(ts_col).reset_index(drop=True)

    # Strict Jan–Oct split (keep Nov–Dec untouched as holdout test set)
    train_df = df[df[ts_col].dt.month <= 10].copy()

    # UCI Usage_kWh is kWh per 15-min interval -> multiply by 4 for kW if raw CSV
    actual_kw = train_df[pwr_col].to_numpy(dtype=np.float32)
    if pwr_col.lower() == "usage_kwh":
        actual_kw = actual_kw * 4.0

    hours = train_df[ts_col].dt.hour.to_numpy(dtype=np.int32)
    is_weekend = (train_df[ts_col].dt.dayofweek >= 5).to_numpy(dtype=np.int32)
    month_ids = train_df[ts_col].dt.month.to_numpy(dtype=np.int32)

    # Vectorized ToU pricing & hourly CO2 intensity
    t = cfg.tariff
    tou_prices = np.full(len(train_df), t.off_peak_rate, dtype=np.float32)
    is_wkday = is_weekend == 0
    tou_prices[is_wkday & np.isin(hours, t.mid_peak_hours)] = t.mid_peak_rate
    tou_prices[is_wkday & np.isin(hours, t.on_peak_hours)] = t.on_peak_rate

    co2_lookup = np.array(t.hourly_co2_g_per_kwh, dtype=np.float32)
    co2_g_per_kwh = co2_lookup[hours]

    # Causal rolling forecast proxies for training (avoids leakage from test set)
    s = pd.Series(actual_kw)
    p50_1h = s.shift(1).rolling(4, min_periods=1).mean().bfill().to_numpy(dtype=np.float32)
    p90_1h = s.shift(1).rolling(16, min_periods=1).quantile(0.9).bfill().to_numpy(dtype=np.float32)
    p50_4h = s.shift(1).rolling(16, min_periods=1).mean().bfill().to_numpy(dtype=np.float32)

    print(f"Prepared {len(actual_kw):,} training intervals (Jan–Oct).")
    return {
        "actual_kw": actual_kw,
        "p50_1h": p50_1h,
        "p90_1h": p90_1h,
        "p50_4h": p50_4h,
        "tou_prices": tou_prices,
        "co2_g_per_kwh": co2_g_per_kwh,
        "hours": hours,
        "is_weekend": is_weekend,
        "month_ids": month_ids,
    }


def train_sac(train_arrays: dict, config: PlantSimulationConfig, total_timesteps: int = 150_000):
    env = DummyVecEnv([lambda: BESSGymEnv(**train_arrays, config=config, episode_len=672)])
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=100_000,
        batch_size=256,
        gamma=0.995,
        tau=0.005,
        verbose=1,
        device="auto",
    )
    print(f"Training SAC for {total_timesteps:,} timesteps on device: {model.device}")
    model.learn(total_timesteps=total_timesteps, progress_bar=False)
    out = Path("data/processed/sac_bess.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"Saved SAC policy to {out}")


if __name__ == "__main__":
    cfg = PlantSimulationConfig()
    arrays = load_train_arrays(cfg)
    train_sac(arrays, cfg, total_timesteps=150_000)