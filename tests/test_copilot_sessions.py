from fastapi.testclient import TestClient

from agents.sessions import get_session_llm_history, save_exchange
from backend.main import app
from mcp_server import ems_tools
from onboarding.byod_pipeline import generate_sample_factory_csv

client = TestClient(app)


def test_session_lifecycle_context_and_proposal_sync():
    prop = ems_tools.propose_dispatch_action(
        action_type="SET_CONSERVATIVE_RESERVE_GUARD",
        title="Enable reserve guard for test",
        rationale="Unit test persistence check",
        s_max_kva=300.0,
    )

    saved = save_exchange(
        None,
        "Check week 2 SCADA faults and propose a guard",
        {
            "answer": "Flagged lagging PF drift; proposed reserve guard.",
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
            "tool_traces": [{"tool": "diagnose_pq_faults", "args": {"week_index": 2}, "result": {}}],
            "proposals": [prop],
            "ui_actions": [],
            "followups": [],
        },
    )
    sid = saved["session_id"]

    # Listed in /api/copilot/sessions
    r_list = client.get("/api/copilot/sessions")
    assert r_list.status_code == 200
    assert any(s["session_id"] == sid for s in r_list.json()["sessions"])

    # Approve proposal -> persisted session reflects APPROVED when reopened
    r_dec = client.post(
        f"/api/copilot/proposals/{prop['proposal_id']}/decision",
        json={"decision": "approved"},
    )
    assert r_dec.status_code == 200

    r_detail = client.get(f"/api/copilot/sessions/{sid}")
    assert r_detail.status_code == 200
    detail = r_detail.json()
    assert len(detail["messages"]) == 2
    assert detail["messages"][1]["proposals"][0]["status"] == "APPROVED"

    # Server-side LLM history matches saved turns for continuation
    hist = get_session_llm_history(sid)
    assert len(hist) == 2
    assert hist[0]["role"] == "user"
    assert hist[1]["role"] == "assistant"

    # Delete cleans up cleanly
    r_del = client.delete(f"/api/copilot/sessions/{sid}")
    assert r_del.status_code == 200
    assert client.get(f"/api/copilot/sessions/{sid}").status_code == 404


def test_upload_creates_and_continues_session():
    csv_bytes = generate_sample_factory_csv(days=14).encode("utf-8")
    r = client.post(
        "/api/copilot/upload",
        data={"plant_name": "Session Upload Foundry", "provider": "auto"},
        files={"meter_csv": ("plant.csv", csv_bytes, "text/csv")},
    )
    assert r.status_code == 200
    sid = r.json()["session_id"]
    assert sid

    r_detail = client.get(f"/api/copilot/sessions/{sid}")
    assert r_detail.status_code == 200
    assert r_detail.json()["message_count"] == 2

    client.delete(f"/api/copilot/sessions/{sid}")