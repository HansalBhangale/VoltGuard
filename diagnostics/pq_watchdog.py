from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass(frozen=True)
class WatchdogThresholds:
    mahalanobis_ratio_thresh: float = 1.0
    pf_alert_limit: float = 0.90
    cap_trip_q_jump_kvar: float = 45.0
    cap_trip_p_stable_kw: float = 35.0
    flatline_steps: int = 4
    impossible_s_kva: float = 2000.0


def evaluate_pq_watchdog(
    timestamps: np.ndarray,
    p_actual: np.ndarray,
    q_actual: np.ndarray,
    p_pred: np.ndarray,
    q_pred: np.ndarray,
    conformal_mean: np.ndarray,
    conformal_inv_cov: np.ndarray,
    conformal_radius: float,
    thresholds: WatchdogThresholds = WatchdogThresholds(),
) -> dict[str, Any]:
    """
    Classify 2D Conformal Ellipse anomalies into SCADA fault modes and determine
    the safe inverter dispatch mode.
    """
    n = len(p_actual)
    p_act = np.asarray(p_actual, dtype=np.float64)
    q_act = np.asarray(q_actual, dtype=np.float64)
    p_hat = np.asarray(p_pred, dtype=np.float64)
    q_hat = np.asarray(q_pred, dtype=np.float64)

    # 1. Telemetry integrity checks (NaN/Inf, negative P, impossible S, or stuck sensor flatline)
    bad_nan = ~np.isfinite(p_act) | ~np.isfinite(q_act)
    p_safe = np.where(np.isfinite(p_act), p_act, 0.0)
    q_safe = np.where(np.isfinite(q_act), q_act, 0.0)
    s_act = np.hypot(p_safe, q_safe)
    pf_act = np.divide(p_safe, s_act, out=np.ones_like(p_safe), where=s_act > 1e-3)

    bad_range = (p_safe < -1.0) | (s_act > thresholds.impossible_s_kva)

    flatline = np.zeros(n, dtype=bool)
    k = thresholds.flatline_steps
    if n >= k:
        for i in range(k - 1, n):
            win_p = p_safe[i - k + 1 : i + 1]
            win_q = q_safe[i - k + 1 : i + 1]
            if np.mean(win_p) > 25.0 and np.ptp(win_p) < 1e-4 and np.ptp(win_q) < 1e-4:
                flatline[i] = True

    meter_corrupt = bad_nan | bad_range | flatline

    # 2. 2D Mahalanobis Conformal Ellipse distance
    res = np.stack([p_safe - p_hat, q_safe - q_hat], axis=-1) - conformal_mean
    m_dist = np.sqrt(np.maximum(0.0, np.einsum("ni,ij,nj->n", res, conformal_inv_cov, res)))
    m_ratio = m_dist / max(float(conformal_radius), 1e-6)

    # Step-to-step deltas for electrical signature classification
    dp = np.diff(p_safe, prepend=p_safe[0])
    dq = np.diff(q_safe, prepend=q_safe[0])
    active = (p_safe > 20.0) & (~meter_corrupt)

    counts = {
        "METER_TELEMETRY_CORRUPTION": 0,
        "CAPACITOR_BANK_TRIP": 0,
        "INDUCTIVE_DRIFT_OR_MOTOR_FAULT": 0,
        "UNFORECAST_FURNACE_SURGE": 0,
    }
    events: list[dict[str, Any]] = []

    for i in range(n):
        fault_type: str | None = None
        severity = "LOW"
        action = "Continue 4Q-SOCP dispatch."

        if meter_corrupt[i]:
            fault_type = "METER_TELEMETRY_CORRUPTION"
            severity = "CRITICAL"
            action = "Engage SAFE_PASSIVE_FALLBACK (P=0, Q=0) and inspect AMR/Modbus gateway."
        elif active[i] and m_ratio[i] > thresholds.mahalanobis_ratio_thresh:
            # Capacitor bank trip: sharp jump in lagging Q while P stays relatively steady
            if (
                dq[i] >= thresholds.cap_trip_q_jump_kvar
                and abs(dp[i]) <= thresholds.cap_trip_p_stable_kw
                and pf_act[i] < thresholds.pf_alert_limit
            ):
                fault_type = "CAPACITOR_BANK_TRIP"
                severity = "HIGH"
                action = "Prioritise reactive Q injection on 4Q inverter and inspect PFC capacitor stages."
            # Inductive drift: sustained excess Q/P ratio without a sharp furnace P surge
            elif (
                (q_safe[i] - q_hat[i]) > 25.0
                and abs(p_safe[i] - p_hat[i]) < 25.0
                and pf_act[i] < thresholds.pf_alert_limit
            ):
                fault_type = "INDUCTIVE_DRIFT_OR_MOTOR_FAULT"
                severity = "MEDIUM"
                action = "Log inductive drift alert; inspect heavy motor bearings/windings and hold conformal reserve."
            else:
                fault_type = "UNFORECAST_FURNACE_SURGE"
                severity = "MEDIUM"
                action = "Legitimate melt surge; maintain 2D conformal SoC reserve for kVA peak shaving."

        if fault_type is not None:
            counts[fault_type] += 1
            events.append({
                "timestamp": str(timestamps[i]),
                "fault_type": fault_type,
                "severity": severity,
                "actual_p_kw": round(float(p_safe[i]), 1),
                "actual_q_kvar": round(float(q_safe[i]), 1),
                "power_factor": round(float(pf_act[i]), 3),
                "conformal_ellipse_ratio": round(float(m_ratio[i]), 2),
                "recommended_action": action,
            })

    # 3. Determine overall SCADA dispatch safety mode
    if counts["METER_TELEMETRY_CORRUPTION"] > 0:
        safety_mode = "SAFE_PASSIVE_FALLBACK"
        safety_reason = (
            f"Detected {counts['METER_TELEMETRY_CORRUPTION']} corrupted/flatlined meter intervals. "
            "Inverter must hold passive standby (P=0, Q=0) until telemetry recovers."
        )
    elif counts["CAPACITOR_BANK_TRIP"] > 0 or counts["INDUCTIVE_DRIFT_OR_MOTOR_FAULT"] >= 3:
        safety_mode = "CONSERVATIVE_RESERVE_GUARD"
        safety_reason = (
            "Sustained reactive-power fault signature detected. Increase conformal SoC reserve and "
            "prioritise reactive Q support above 0.90 PF."
        )
    else:
        safety_mode = "NORMAL_4Q_SOCP"
        safety_reason = "Telemetry integrity verified; all anomalies match normal arc-furnace variability."

    # Sort events by severity then ellipse ratio
    sev_rank = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "LOW": 0}
    top_events = sorted(
        events,
        key=lambda e: (sev_rank.get(e["severity"], 0), e["conformal_ellipse_ratio"]),
        reverse=True,
    )[:8]

    return {
        "dispatch_safety_mode": safety_mode,
        "safety_reason": safety_reason,
        "total_intervals": int(n),
        "fault_counts": counts,
        "top_fault_events": top_events,
    }