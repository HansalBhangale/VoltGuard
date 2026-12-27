import numpy as np
import pandas as pd

from diagnostics.pq_watchdog import evaluate_pq_watchdog
from diagnostics.cold_start_tsfm import forecast_cold_start_pq
from mcp_server import ems_tools


def test_watchdog_on_uci_week2():
    res = ems_tools.diagnose_pq_faults(week_index=2)
    assert res["dispatch_safety_mode"] in {
        "NORMAL_4Q_SOCP",
        "CONSERVATIVE_RESERVE_GUARD",
        "SAFE_PASSIVE_FALLBACK",
    }
    assert res["total_intervals"] == 672
    assert sum(res["fault_counts"].values()) > 0


def test_watchdog_detects_cap_trip_and_meter_corruption():
    n = 12
    ts = pd.date_range("2026-12-01", periods=n, freq="15min").to_numpy()
    p = 200.0 + 3.0 * np.sin(np.arange(n))
    q = 50.0 + 2.0 * np.cos(np.arange(n))
    p_pred = p.copy()
    q_pred = q.copy()

    # Inject sudden capacitor-bank trip at step 5 (+95 kVAr jump, P steady -> PF drops below 0.85)
    q[5] = 145.0
    res_cap = evaluate_pq_watchdog(
        ts, p, q, p_pred, q_pred, np.zeros(2), np.eye(2), conformal_radius=20.0
    )
    assert res_cap["fault_counts"]["CAPACITOR_BANK_TRIP"] >= 1
    assert res_cap["dispatch_safety_mode"] == "CONSERVATIVE_RESERVE_GUARD"

    # Inject meter corruption (NaN) at step 8 -> must force SAFE_PASSIVE_FALLBACK
    p_bad = p.copy()
    p_bad[8] = np.nan
    res_bad = evaluate_pq_watchdog(
        ts, p_bad, q, p_pred, q_pred, np.zeros(2), np.eye(2), conformal_radius=20.0
    )
    assert res_bad["fault_counts"]["METER_TELEMETRY_CORRUPTION"] >= 1
    assert res_bad["dispatch_safety_mode"] == "SAFE_PASSIVE_FALLBACK"


def test_cold_start_promotion_switch():
    ts_short = pd.date_range("2026-12-01", periods=7 * 96, freq="15min")
    p_short = 180.0 + 40.0 * np.sin(np.linspace(0, 14 * np.pi, len(ts_short)))
    q_short = 60.0 + 15.0 * np.cos(np.linspace(0, 14 * np.pi, len(ts_short)))

    cold = forecast_cold_start_pq(ts_short, p_short, q_short, horizon_steps=48, prefer_tsfm=False)
    assert cold["lifecycle_stage"] == "COLD_START_ZERO_SHOT"
    assert len(cold["forecast"]["p50"]) == 48

    ts_long = pd.date_range("2026-11-01", periods=35 * 96, freq="15min")
    p_long = np.full(len(ts_long), 200.0)
    q_long = np.full(len(ts_long), 70.0)
    mature = forecast_cold_start_pq(ts_long, p_long, q_long, horizon_steps=48, prefer_tsfm=False)
    assert mature["lifecycle_stage"] == "READY_FOR_SITE_XGBOOST"