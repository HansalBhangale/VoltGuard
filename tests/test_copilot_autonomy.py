from fastapi.testclient import TestClient

from backend.main import app
from mcp_server import ems_tools
from onboarding.byod_pipeline import generate_sample_factory_csv

client = TestClient(app)


def test_eleven_tool_parity_with_hitl_proposal():
    schema_names = {s["function"]["name"] for s in ems_tools.TOOL_SCHEMAS}
    func_names = set(ems_tools.TOOL_FUNCTIONS.keys())
    assert schema_names == func_names
    assert "propose_dispatch_action" in func_names


def test_hitl_proposal_lifecycle_and_physics_guard():
    # Blocked when ADR bid exceeds S_max
    blocked = ems_tools.propose_dispatch_action(
        action_type="CLAMP_ADR_BID",
        title="Unsafe over-bid",
        rationale="Should fail envelope check",
        s_max_kva=200.0,
        adr_bid_kw=350.0,
    )
    assert blocked["physics_verified"] is False
    assert blocked["status"] == "BLOCKED_BY_PHYSICS"

    # Valid proposal -> Approve via API -> Visible in audit log
    prop = ems_tools.propose_dispatch_action(
        action_type="SET_CONSERVATIVE_RESERVE_GUARD",
        title="Enable 2D conformal reserve guard",
        rationale="Week 2 lagging PF dip detected",
        s_max_kva=300.0,
        estimated_impact_usd=1850.0,
    )
    assert prop["physics_verified"] is True
    assert prop["status"] == "PENDING"

    r_dec = client.post(
        f"/api/copilot/proposals/{prop['proposal_id']}/decision",
        json={"decision": "approved", "operator_note": "Verified on shift 2"},
    )
    assert r_dec.status_code == 200
    assert r_dec.json()["status"] == "APPROVED"

    r_log = client.get("/api/copilot/audit-log")
    assert r_log.status_code == 200
    assert any(e.get("proposal_id") == prop["proposal_id"] for e in r_log.json()["entries"])


def test_proactive_watchdog_alerts_endpoint():
    r = client.get("/api/copilot/alerts?week_index=2&month=11")
    assert r.status_code == 200
    body = r.json()
    assert "alerts" in body
    assert isinstance(body["alert_count"], int)


def test_in_drawer_file_upload_returns_briefing_chart_and_pdf():
    csv_bytes = generate_sample_factory_csv(days=14).encode("utf-8")
    r = client.post(
        "/api/copilot/upload",
        data={"plant_name": "Drawer Drop Foundry", "provider": "auto"},
        files={"meter_csv": ("plant_14d.csv", csv_bytes, "text/csv")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["chart_payload"]["type"] == "4q_counterfactual"
    assert len(body["followups"]) >= 2
    pdf_action = next((a for a in body["ui_actions"] if a["type"] == "download_cfo_pdf"), None)
    assert pdf_action is not None
    r_pdf = client.get(pdf_action["url"])
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF-")