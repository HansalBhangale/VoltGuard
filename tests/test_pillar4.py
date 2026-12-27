import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from market.safe_rl_agent import train_safe_rl_market_agent
from mcp_server import ems_tools

client = TestClient(app)


def test_safe_rl_agent_trains_and_improves_over_static(tmp_path):
    metrics = train_safe_rl_market_agent(save_path=tmp_path / "test_agent.pt", episodes=768, seed=42)
    assert metrics["final_mean_daily_gain_vs_static_usd"] > 0.0
    assert metrics["final_mean_daily_gain_vs_static_usd"] >= metrics["early_mean_daily_gain_vs_static_usd"]


def test_safe_rl_beats_static_mpc_and_unshielded_rl_with_zero_violations():
    res = ems_tools.run_market_pv_adr_simulation(
        week_index=2,
        pv_capacity_kw=250.0,
        capacity_kwh=500.0,
        s_max_kva=250.0,
        spot_volatility=1.8,
        adr_payout_per_kwh=0.95,
        agent_mode="safe_rl",
    )
    assert res["agent_mode"] == "safe_rl"
    assert res["physics_verification"]["circle_compliant"] is True
    assert res["physics_verification"]["optimized_pf_violation_pct"] == 0.0

    # Profit lift: Safe-RL + CLARABEL must beat BOTH Static MPC and Unshielded RL
    dec = res["agent_decision"]
    assert dec["profit_lift_vs_static_mpc_usd"] > 0.0
    assert dec["profit_lift_vs_unshielded_rl_usd"] > 0.0

    # Forecast accuracy: causal online EWMA corrector reduces spot forecast error
    acc = res["forecast_accuracy"]
    assert acc["corrected_spot_wmape_pct"] < acc["raw_spot_wmape_pct"]

    # Unshielded ablation must show real PF degradation when 4Q shield is stripped
    unshielded = res["ai_benchmark"][2]
    assert unshielded["pf_violation_pct"] > 0.0

    pts = np.asarray(res["chart_payload"]["pq_circle_points"], dtype=np.float64)
    assert np.all(np.hypot(pts[:, 0], pts[:, 1]) <= 250.0 + 1e-3)


def test_clarabel_safety_filter_clamps_unsafe_manual_bid():
    res = ems_tools.run_market_pv_adr_simulation(
        week_index=2,
        pv_capacity_kw=250.0,
        capacity_kwh=500.0,
        s_max_kva=250.0,
        adr_bid_kw=245.0,
        adr_start_hour=17,
        adr_end_hour=20,
        agent_mode="manual",
    )
    sf = res["safety_filter"]
    assert sf["status"] in {"CLAMPED_FOR_PQ_CAPABILITY", "CLAMPED_FOR_SOC_DURATION"}
    assert sf["approved_bid_kw"] < 245.0
    assert sf["clamped_kw"] > 0.0
    assert res["physics_verification"]["circle_compliant"] is True
    assert res["adr_performance"]["compliance_pct"] >= 90.0


def test_market_simulate_api_route_safe_rl_default():
    r = client.post(
        "/api/market/simulate",
        json={"week_index": 2, "pv_capacity_kw": 250, "spot_volatility": 1.7, "adr_payout_per_kwh": 0.90},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["agent_mode"] == "safe_rl"
    assert body["agent_decision"]["profit_lift_vs_static_mpc_usd"] > 0.0
    assert len(body["ai_benchmark"]) == 3