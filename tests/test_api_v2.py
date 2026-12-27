from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_pq_summary_and_traces():
    r = client.get("/api/pq/summary")
    assert r.status_code == 200
    body = r.json()
    assert len(body["controllers"]) >= 6
    assert "dfl_conformal_socp" in body["available_controllers"]

    tr = client.get("/api/pq/traces", params={"controller": "dfl_conformal_socp", "week_index": 2, "stride": 2})
    assert tr.status_code == 200
    tdata = tr.json()
    assert len(tdata["records"]) > 100
    assert len(tdata["pq_circle_points"]) == len(tdata["records"])
    assert "baseline_pf" in tdata["records"][0]


def test_pq_diagnose_and_anomalies():
    d = client.get("/api/pq/diagnose", params={"controller": "xgb_indep_socp", "month": 11})
    assert d.status_code == 200
    assert d.json()["root_cause"] == "SOC_STARVATION_AFTER_ARBITRAGE"

    a = client.get("/api/pq/anomalies", params={"week_index": 2})
    assert a.status_code == 200
    assert a.json()["pf_below_90_pct"] > 20.0


def test_pq_counterfactual_and_copilot_status():
    cf = client.post(
        "/api/pq/counterfactual",
        json={"week_index": 2, "capacity_kwh": 500, "s_max_kva": 250, "tariff_peak_mult": 1.2},
    )
    assert cf.status_code == 200
    data = cf.json()
    assert data["optimized_4q_socp"]["pf_violation_pct"] == 0.0
    assert data["chart_payload"]["type"] == "4q_counterfactual"

    st = client.get("/api/copilot/status")
    assert st.status_code == 200
    assert "run_4q_counterfactual" in st.json()["registered_tools"]


def test_pillar3_watchdog_and_cold_start_routes():
    wd = client.get("/api/pq/watchdog", params={"week_index": 2})
    assert wd.status_code == 200
    assert wd.json()["dispatch_safety_mode"] in {
        "NORMAL_4Q_SOCP",
        "CONSERVATIVE_RESERVE_GUARD",
        "SAFE_PASSIVE_FALLBACK",
    }

    cs = client.get(
        "/api/pq/cold-start-forecast",
        params={"history_days": 7, "horizon_steps": 48, "prefer_tsfm": False},
    )
    assert cs.status_code == 200
    assert cs.json()["lifecycle_stage"] == "COLD_START_ZERO_SHOT"
    assert len(cs.json()["forecast"]["p50"]) == 48