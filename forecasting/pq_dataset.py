from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

P_SCALE = 650.0
Q_SCALE = 400.0
S_SCALE = 750.0
HIST_LEN = 32   # 8 hours of 15-min history ending at t-1
HORIZON = 96    # 24 hours of 15-min forecast [t, ..., t+95]
MIN_ORIGIN = 2020  # 21 days (2016) + smoothing margin

# 2018 South Korean public holidays / plant shutdown days in UCI Steel #851
KR_HOLIDAYS_2018 = {
    "2018-01-01",
    "2018-02-15", "2018-02-16", "2018-02-17",
    "2018-03-01",
    "2018-05-01", "2018-05-05", "2018-05-07", "2018-05-22",
    "2018-06-06", "2018-06-13",
    "2018-08-15",
    "2018-09-23", "2018-09-24", "2018-09-25", "2018-09-26",
    "2018-10-03", "2018-10-09",
    "2018-12-25",
}

LOAD_TYPE_MAP = {"Light_Load": 0, "Medium_Load": 1, "Maximum_Load": 2}


def load_pq_frame(csv_path: str | Path = "data/raw/Steel_industry_data.csv") -> dict:
    """Load Steel_industry_data.csv and construct strictly causal P & Q feature tables."""
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed")
    df = df.sort_values("date").reset_index(drop=True)

    lag_q_col = next(c for c in df.columns if "lagging" in c.lower() and "reactive" in c.lower())
    lead_q_col = next(c for c in df.columns if "leading" in c.lower() and "reactive" in c.lower())

    p_kw = df["Usage_kWh"].to_numpy(dtype=np.float32) * 4.0
    q_kvar = (df[lag_q_col].to_numpy(dtype=np.float32) - df[lead_q_col].to_numpy(dtype=np.float32)) * 4.0
    s_kva = np.hypot(p_kw, q_kvar).astype(np.float32)
    pf = np.divide(p_kw, s_kva, out=np.ones_like(p_kw), where=s_kva > 1e-3).astype(np.float32)
    load_type = df["Load_Type"].map(LOAD_TYPE_MAP).fillna(0).to_numpy(dtype=np.int64)

    n = len(df)
    ts = pd.DatetimeIndex(df["date"])
    months = ts.month.to_numpy(dtype=np.int32)

    # Extend calendar index by HORIZON steps so Dec 31 test origins have full 96-step future covariates
    tail_ts = pd.date_range(ts[-1] + pd.Timedelta(minutes=15), periods=HORIZON, freq="15min")
    all_ts = ts.append(tail_ts)
    n_ext = len(all_ts)

    hour_frac = (all_ts.hour.to_numpy() + all_ts.minute.to_numpy() / 60.0) / 24.0
    dow_frac = all_ts.dayofweek.to_numpy() / 7.0
    sin_h = np.sin(2.0 * np.pi * hour_frac).astype(np.float32)
    cos_h = np.cos(2.0 * np.pi * hour_frac).astype(np.float32)
    sin_d = np.sin(2.0 * np.pi * dow_frac).astype(np.float32)
    cos_d = np.cos(2.0 * np.pi * dow_frac).astype(np.float32)
    is_wknd = (all_ts.dayofweek >= 5).astype(np.float32)
    date_strs = all_ts.strftime("%Y-%m-%d")
    is_holiday = np.isin(date_strs, list(KR_HOLIDAYS_2018)).astype(np.float32)
    is_day_off = np.maximum(is_wknd, is_holiday).astype(np.float32)

    # 1. History table (length n, 8 features) -> sliced [t - HIST_LEN : t] (strictly <= t-1)
    hist_feats = np.stack(
        [
            p_kw / P_SCALE,
            q_kvar / Q_SCALE,
            s_kva / S_SCALE,
            pf,
            sin_h[:n],
            cos_h[:n],
            is_wknd[:n],
            is_day_off[:n],
        ],
        axis=-1,
    ).astype(np.float32)

    # 2. Target-aligned future lag table (length n_ext, 14 features) -> sliced [t : t + HORIZON]
    # Because max h = 95, (idx - 96) <= t - 1 ALWAYS (zero lookahead leakage).
    p_s = pd.Series(p_kw)
    q_s = pd.Series(q_kvar)
    p_sm = p_s.rolling(5, center=True, min_periods=1).mean().to_numpy(dtype=np.float32)
    q_sm = q_s.rolling(5, center=True, min_periods=1).mean().to_numpy(dtype=np.float32)

    idx_ext = np.arange(n_ext)

    def safe_lag(arr: np.ndarray, lag: int) -> np.ndarray:
        src = np.clip(idx_ext - lag, 0, n - 1)
        out = arr[src]
        out[idx_ext < lag] = 0.0
        return out

    p_l24 = safe_lag(p_kw, 96)
    q_l24 = safe_lag(q_kvar, 96)
    p_l7d = safe_lag(p_sm, 672)
    q_l7d = safe_lag(q_sm, 672)
    p_l14d = safe_lag(p_sm, 1344)
    q_l14d = safe_lag(q_sm, 1344)
    p_l21d = safe_lag(p_sm, 2016)
    q_l21d = safe_lag(q_sm, 2016)

    p_med3w = np.median(np.stack([p_l7d, p_l14d, p_l21d], axis=0), axis=0).astype(np.float32)
    q_med3w = np.median(np.stack([q_l7d, q_l14d, q_l21d], axis=0), axis=0).astype(np.float32)

    fut_feats = np.stack(
        [
            sin_h,
            cos_h,
            sin_d,
            cos_d,
            is_wknd,
            is_day_off,
            p_l24 / P_SCALE,
            q_l24 / Q_SCALE,
            p_l7d / P_SCALE,
            q_l7d / Q_SCALE,
            p_l14d / P_SCALE,
            q_l14d / Q_SCALE,
            p_med3w / P_SCALE,
            q_med3w / Q_SCALE,
        ],
        axis=-1,
    ).astype(np.float32)

    # Strict chronological origin splits (train & val targets never cross into next split)
    all_t = np.arange(MIN_ORIGIN, n)
    train_origins = all_t[(months[all_t] <= 8) & (all_t + HORIZON <= n) & (months[np.minimum(all_t + HORIZON - 1, n - 1)] <= 8)]
    val_origins = all_t[(months[all_t] >= 9) & (months[all_t] <= 10) & (all_t + HORIZON <= n) & (months[np.minimum(all_t + HORIZON - 1, n - 1)] <= 10)]
    test_origins = np.where(months >= 11)[0]

    return {
        "timestamps": ts,
        "months": months,
        "p_kw": p_kw,
        "q_kvar": q_kvar,
        "s_kva": s_kva,
        "pf": pf,
        "load_type": load_type,
        "hist_feats": hist_feats,
        "fut_feats": fut_feats,
        "train_origins": train_origins,
        "val_origins": val_origins,
        "test_origins": test_origins,
    }


class PQForecastDataset(Dataset):
    """On-the-fly slicing dataset returning (x_hist, x_fut, y_p, y_q, y_lt, valid_mask)."""

    def __init__(self, bundle: dict, origins: np.ndarray):
        self.hist = bundle["hist_feats"]
        self.fut = bundle["fut_feats"]
        self.p = bundle["p_kw"]
        self.q = bundle["q_kvar"]
        self.lt = bundle["load_type"]
        self.n = len(self.p)
        self.origins = np.asarray(origins, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, idx: int):
        t = int(self.origins[idx])
        x_hist = self.hist[t - HIST_LEN : t]
        x_fut = self.fut[t : t + HORIZON]

        end = min(t + HORIZON, self.n)
        valid_len = end - t

        y_p = np.zeros(HORIZON, dtype=np.float32)
        y_q = np.zeros(HORIZON, dtype=np.float32)
        y_lt = np.zeros(HORIZON, dtype=np.int64)
        mask = np.zeros(HORIZON, dtype=np.float32)

        y_p[:valid_len] = self.p[t:end]
        y_q[:valid_len] = self.q[t:end]
        y_lt[:valid_len] = self.lt[t:end]
        mask[:valid_len] = 1.0

        return (
            torch.from_numpy(x_hist.copy()),
            torch.from_numpy(x_fut.copy()),
            torch.from_numpy(y_p),
            torch.from_numpy(y_q),
            torch.from_numpy(y_lt),
            torch.from_numpy(mask),
        )