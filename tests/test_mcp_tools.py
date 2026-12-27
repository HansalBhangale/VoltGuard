import numpy as np
from mcp_server import ems_tools


def test_compare_4q_controllers():
    res = ems_tools.compare_4q_controllers()
    ctrls = {c["controller"]: c for c in res["controllers"]}
    assert "dfl_conformal_socp" in ctrls
    assert ctrls["dfl_conformal_socp"]["total_cost_usd"] < ctrls["xgb_indep_socp"]["total_cost_usd"]
    assert ctrls["dfl_conformal_socp"]["oracle_capture_pct"] > 90.0


def test_diagnose_peak_ratchet():
    res = ems_tools.diagnose_peak_ratchet(controller="xgb_indep_socp", month=11)
    assert res["root_cause"] == "SOC_STARVATION_AFTER_ARBITRAGE"
    assert res["gap_to_oracle_kva"] > 30.0
    assert len(res["context_window"]) >= 5


def test_run_4q_counterfactual_and_shift_move():
    base = ems_tools.run_4q_counterfactual(week_index=2, capacity_kwh=500.0, s_max_kva=250.0)
    assert base["optimized_4q_socp"]["pf_violation_pct"] == 0.0
    assert base["delta"]["week_bill_saved_usd"] > 0.0
    assert "chart_payload" in base

    # Every operating point in the returned P-Q circle payload must satisfy P^2 + Q^2 <= S_max^2
    pts = np.asarray(base["chart_payload"]["pq_circle_points"], dtype=np.float64)
    assert np.all(np.hypot(pts[:, 0], pts[:, 1]) <= 250.0 + 1e-3)

    # Shift afternoon furnace window (14:00-18:00) overnight (+8h)
    shifted = ems_tools.run_4q_counterfactual(
        week_index=2,
        shift_start_hour=14,
        shift_end_hour=18,
        shift_delta_hours=8,
    )
    assert shifted["optimized_4q_socp"]["energy_cost_usd"] < base["optimized_4q_socp"]["energy_cost_usd"]


def test_audit_power_quality_anomalies():
    res = ems_tools.audit_power_quality_anomalies(week_index=2)
    assert res["active_intervals"] > 100
    assert res["pf_below_90_pct"] > 20.0
    assert res["conformal_anomaly_count"] > 0


def test_recommend_bess_sizing():
    res = ems_tools.recommend_bess_sizing(capex_per_kwh=320.0, max_payback_years=4.0)
    assert len(res["all_configurations"]) == 4
    assert res["fastest_payback_option"]["simple_payback_years"] < 4.0