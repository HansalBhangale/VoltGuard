from functools import lru_cache
from typing import Any, Literal
import numpy as np
import pandas as pd

STEPS_PER_DAY = 96
PROMOTION_THRESHOLD_DAYS = 30


@lru_cache(maxsize=2)
def _load_chronos_pipeline(model_id: str, device: str):
    """Lazy-load Chronos-2 / Chronos-3 pipeline once in RAM if chronos-forecasting is installed."""
    from chronos import BaseChronosPipeline  # type: ignore

    return BaseChronosPipeline.from_pretrained(model_id, device_map=device)


def _seasonal_naive_fallback(
    p_hist: np.ndarray,
    q_hist: np.ndarray,
    horizon_steps: int,
) -> dict[str, np.ndarray]:
    """Deterministic 24h seasonal-quantile fallback when Chronos weights are unavailable."""
    n = len(p_hist)
    period = STEPS_PER_DAY if n >= STEPS_PER_DAY else max(1, n)
    idx = np.arange(horizon_steps) % period
    base_p = p_hist[-period:][idx]
    base_q = q_hist[-period:][idx]

    # Empirical residual spread from the most recent window
    p_std = float(np.std(np.diff(p_hist[-min(n, 3 * STEPS_PER_DAY) :]))) if n > 2 else 15.0
    q_std = float(np.std(np.diff(q_hist[-min(n, 3 * STEPS_PER_DAY) :]))) if n > 2 else 10.0

    return {
        "p10": np.maximum(0.0, base_p - 1.28 * p_std),
        "p50": np.maximum(0.0, base_p),
        "p90": np.maximum(0.0, base_p + 1.28 * p_std),
        "q10": base_q - 1.28 * q_std,
        "q50": base_q,
        "q90": base_q + 1.28 * q_std,
    }


def forecast_cold_start_pq(
    timestamps: pd.DatetimeIndex,
    p_history_kw: np.ndarray,
    q_history_kvar: np.ndarray,
    horizon_steps: int = 96,
    model_id: str = "amazon/chronos-2",
    prefer_tsfm: bool = True,
    device: Literal["auto", "cuda", "cpu"] = "auto",
) -> dict[str, Any]:
    """
    Day-1 Cold-Start Forecaster:
    - < 30 days of history -> zero-shot Chronos-2/3 (or seasonal fallback if package not installed)
    - >= 30 days of history -> signals readiness to promote to site-tuned 2-Regime XGBoost + 2D Conformal
    """
    n = len(p_history_kw)
    history_days = round(n / STEPS_PER_DAY, 2)
    lifecycle_stage = (
        "READY_FOR_SITE_XGBOOST" if history_days >= PROMOTION_THRESHOLD_DAYS else "COLD_START_ZERO_SHOT"
    )

    p_arr = np.asarray(p_history_kw, dtype=np.float64)
    q_arr = np.asarray(q_history_kvar, dtype=np.float64)
    engine_used = "seasonal_quantile_fallback"
    fallback_reason = None

    if prefer_tsfm:
        try:
            import torch

            resolved_device = (
                ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
            )
            pipe = _load_chronos_pipeline(model_id, resolved_device)

            # Long-format DataFrame for Chronos-2/3 native multivariate quantile forecasting
            ctx_len = min(n, 2048)
            ts_slice = timestamps[-ctx_len:]
            ctx_df = pd.concat(
                [
                    pd.DataFrame({"item_id": "active_p_kw", "timestamp": ts_slice, "target": p_arr[-ctx_len:]}),
                    pd.DataFrame({"item_id": "reactive_q_kvar", "timestamp": ts_slice, "target": q_arr[-ctx_len:]}),
                ],
                ignore_index=True,
            )
            pred_df = pipe.predict_df(
                ctx_df,
                prediction_length=horizon_steps,
                quantile_levels=[0.1, 0.5, 0.9],
                id_column="item_id",
                timestamp_column="timestamp",
                target="target",
            )
            p_df = pred_df[pred_df["item_id"] == "active_p_kw"]
            q_df = pred_df[pred_df["item_id"] == "reactive_q_kvar"]

            preds = {
                "p10": np.maximum(0.0, p_df["0.1"].to_numpy(dtype=np.float64)),
                "p50": np.maximum(0.0, p_df["0.5"].to_numpy(dtype=np.float64)),
                "p90": np.maximum(0.0, p_df["0.9"].to_numpy(dtype=np.float64)),
                "q10": q_df["0.1"].to_numpy(dtype=np.float64),
                "q50": q_df["0.5"].to_numpy(dtype=np.float64),
                "q90": q_df["0.9"].to_numpy(dtype=np.float64),
            }
            engine_used = f"chronos_zero_shot ({model_id} on {resolved_device})"
        except Exception as exc:
            preds = _seasonal_naive_fallback(p_arr, q_arr, horizon_steps)
            fallback_reason = f"{type(exc).__name__}: {exc}"
    else:
        preds = _seasonal_naive_fallback(p_arr, q_arr, horizon_steps)

    s_p50 = np.hypot(preds["p50"], preds["q50"])
    s_p90 = np.hypot(preds["p90"], np.maximum(np.abs(preds["q10"]), np.abs(preds["q90"])))

    return {
        "lifecycle_stage": lifecycle_stage,
        "history_days": history_days,
        "promotion_threshold_days": PROMOTION_THRESHOLD_DAYS,
        "horizon_steps": int(horizon_steps),
        "engine_used": engine_used,
        "fallback_reason": fallback_reason,
        "summary": {
            "peak_p50_kw": round(float(np.max(preds["p50"])), 1),
            "peak_s50_kva": round(float(np.max(s_p50)), 1),
            "peak_s90_kva": round(float(np.max(s_p90)), 1),
            "mean_p50_kw": round(float(np.mean(preds["p50"])), 1),
        },
        "forecast": {k: np.round(v, 2).tolist() for k, v in preds.items()},
    }