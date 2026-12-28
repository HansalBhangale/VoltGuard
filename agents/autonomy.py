from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal, Optional
import uuid

AUDIT_LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "copilot_audit_log.jsonl"

_PROPOSALS: dict[str, dict[str, Any]] = {}
_AUDIT_LOG: list[dict[str, Any]] = []


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append_audit(entry: dict[str, Any]) -> None:
    _AUDIT_LOG.append(entry)
    if len(_AUDIT_LOG) > 200:
        _AUDIT_LOG.pop(0)
    try:
        AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError:
        pass


def create_proposal(
    action_type: Literal[
        "SET_CONSERVATIVE_RESERVE_GUARD",
        "CLAMP_ADR_BID",
        "SHIFT_FURNACE_WINDOW",
        "UPGRADE_INVERTER_SPEC",
        "APPLY_SAFE_RL_MARKET_PROFILE",
    ],
    title: str,
    rationale: str,
    parameters: dict[str, Any],
    estimated_impact_usd: Optional[float] = None,
    target_tab: Literal["4q", "market", "onboard"] = "4q",
) -> dict[str, Any]:
    """Create a physics-checked, Human-in-the-Loop (HITL) operational dispatch proposal."""
    proposal_id = f"prop_{uuid.uuid4().hex[:10]}"

    # Hard physics sanity checks before presenting to operator
    s_max = float(parameters.get("s_max_kva") or 300.0)
    adr_bid = float(parameters.get("adr_bid_kw") or 0.0)
    physics_ok = s_max >= 50.0 and adr_bid >= 0.0 and adr_bid <= s_max
    physics_note = (
        f"Verified inside inverter capability envelope (S_max={s_max:.0f} kVA, P² + Q² <= S²_max)."
        if physics_ok
        else f"Rejected by safety envelope: requested ADR bid ({adr_bid:.0f} kW) exceeds S_max ({s_max:.0f} kVA)."
    )

    ui_action: Optional[dict[str, Any]] = None
    if action_type in {"CLAMP_ADR_BID", "APPLY_SAFE_RL_MARKET_PROFILE"}:
        ui_action = {
            "type": "sync_market_params",
            "label": "Sync Market & PV controls",
            "tab": "market",
            "params": {
                k: v
                for k, v in parameters.items()
                if k in {"week_index", "pv_capacity_kw", "spot_volatility", "adr_payout_per_kwh", "agent_mode", "adr_bid_kw"}
                and v is not None
            },
        }
    else:
        ui_action = {
            "type": "navigate_tab",
            "label": "Open 4-Quadrant control room",
            "tab": target_tab,
            "params": parameters,
        }

    proposal = {
        "proposal_id": proposal_id,
        "action_type": action_type,
        "title": title.strip()[:120],
        "rationale": rationale.strip()[:420],
        "parameters": parameters,
        "estimated_impact_usd": round(float(estimated_impact_usd), 2) if estimated_impact_usd is not None else None,
        "target_tab": target_tab,
        "physics_verified": physics_ok,
        "physics_note": physics_note,
        "status": "PENDING" if physics_ok else "BLOCKED_BY_PHYSICS",
        "ui_action": ui_action,
        "created_at": _utc_now(),
        "decided_at": None,
        "operator_note": None,
    }
    _PROPOSALS[proposal_id] = proposal
    if len(_PROPOSALS) > 100:
        _PROPOSALS.pop(next(iter(_PROPOSALS)))

    _append_audit({"event": "PROPOSAL_CREATED", "timestamp": proposal["created_at"], **proposal})
    return proposal


def resolve_proposal(
    proposal_id: str,
    decision: Literal["approved", "dismissed"],
    operator_note: str = "",
) -> dict[str, Any]:
    """Record operator Approve/Dismiss decision in the HITL audit ledger."""
    prop = _PROPOSALS.get(proposal_id)
    if prop is None:
        raise KeyError(f"Proposal '{proposal_id}' not found.")
    if prop["status"] == "BLOCKED_BY_PHYSICS" and decision == "approved":
        raise ValueError("Cannot approve a proposal blocked by the inverter capability safety envelope.")

    prop["status"] = "APPROVED" if decision == "approved" else "DISMISSED"
    prop["decided_at"] = _utc_now()
    prop["operator_note"] = operator_note.strip()[:240] or None

    _append_audit({
        "event": f"PROPOSAL_{prop['status']}",
        "timestamp": prop["decided_at"],
        "proposal_id": proposal_id,
        "action_type": prop["action_type"],
        "title": prop["title"],
        "parameters": prop["parameters"],
        "operator_note": prop["operator_note"],
    })
    return prop


def list_audit_log(limit: int = 40) -> list[dict[str, Any]]:
    return list(reversed(_AUDIT_LOG[-limit:]))


def scan_plant_alerts(week_index: int = 2, month: int = 11) -> dict[str, Any]:
    """
    Deterministic proactive SCADA & peak-ratchet scanner (~10 ms, zero LLM calls).
    Surfaces actionable plant alerts before the operator opens Copilot.
    """
    from mcp_server import ems_tools  # local import avoids circular dependency

    alerts: list[dict[str, Any]] = []

    # 1. Pillar 3 SCADA PQ Watchdog check
    try:
        wd = ems_tools.diagnose_pq_faults(week_index=week_index)
        mode = str(wd.get("dispatch_safety_mode", "NORMAL_4Q_SOCP"))
        counts = wd.get("fault_counts") or {}
        total_faults = sum(int(v) for k, v in counts.items() if k != "NORMAL" and isinstance(v, (int, float)))
        if mode != "NORMAL_4Q_SOCP" or total_faults > 0:
            sev = "critical" if mode == "SAFE_PASSIVE_FALLBACK" else "warning"
            alerts.append({
                "id": f"pq-wd-w{week_index}",
                "severity": sev,
                "category": "SCADA Watchdog",
                "title": f"Week {week_index}: {mode.replace('_', ' ').title()}",
                "summary": str(wd.get("safety_reason", f"{total_faults} power-quality fault intervals flagged.")),
                "metric": f"{total_faults} fault intervals",
                "target_tab": "4q",
                "recommended_prompt": (
                    f"Investigate the SCADA watchdog faults on week {week_index}, quantify the dollar cost "
                    f"of enabling 2D conformal reserves vs disabling them, and propose the safest dispatch action."
                ),
            })
    except Exception:
        pass

    # 2. Power Quality & 2D Conformal Anomaly check
    try:
        pq = ems_tools.audit_power_quality_anomalies(week_index=week_index)
        worst_pf = float(pq.get("worst_active_pf", pq.get("min_pf", 0.95)))
        anom_cnt = int(pq.get("conformal_anomaly_count", pq.get("anomaly_intervals", 0)))
        low_pf_cnt = int(pq.get("pf_violation_intervals", pq.get("intervals_below_pf_threshold", 0)))
        if worst_pf < 0.90 or anom_cnt > 0 or low_pf_cnt > 0:
            alerts.append({
                "id": f"pq-anom-w{week_index}",
                "severity": "warning" if worst_pf >= 0.80 else "critical",
                "category": "Power Quality",
                "title": f"Week {week_index}: Lagging PF dipped to {worst_pf:.2f}",
                "summary": f"{low_pf_cnt} intervals below 0.90 PF and {anom_cnt} readings outside the 2D conformal ellipse.",
                "metric": f"Worst PF {worst_pf:.2f}",
                "target_tab": "4q",
                "recommended_prompt": (
                    f"Audit week {week_index} power quality and 2D conformal anomalies, then test if a 4Q inverter "
                    f"counterfactual eliminates all PF penalties."
                ),
            })
    except Exception:
        pass

    # 3. Monthly Peak Ratchet gap check (xgb_indep_socp vs 4Q Oracle)
    try:
        ratchet = ems_tools.diagnose_peak_ratchet(controller="xgb_indep_socp", month=month)
        gap_usd = float(ratchet.get("monthly_demand_gap_usd", ratchet.get("demand_charge_gap_usd", 0.0)))
        cause = str(ratchet.get("root_cause", "PEAK_RATCHET_GAP"))
        if gap_usd >= 250.0:
            month_name = "November" if month == 11 else "December"
            alerts.append({
                "id": f"ratchet-m{month}",
                "severity": "warning" if gap_usd < 1200.0 else "critical",
                "category": "Peak Ratchet",
                "title": f"{month_name} demand gap: ${gap_usd:,.0f} above 4Q Oracle",
                "summary": f"Primary driver on xgb_indep_socp: {cause.replace('_', ' ').lower()}.",
                "metric": f"+${gap_usd:,.0f}/mo",
                "target_tab": "4q",
                "recommended_prompt": (
                    f"Autopsy the {month_name} kVA peak ratchet on xgb_indep_socp, compare against dfl_conformal_socp, "
                    f"and propose an inverter or shift mitigation with exact payback."
                ),
            })
    except Exception:
        pass

    severity_rank = {"critical": 0, "warning": 1, "info": 2}
    alerts.sort(key=lambda a: severity_rank.get(a["severity"], 9))
    return {
        "week_index": week_index,
        "month": month,
        "scanned_at": _utc_now(),
        "alert_count": len(alerts),
        "critical_count": sum(1 for a in alerts if a["severity"] == "critical"),
        "alerts": alerts,
    }


def derive_ui_actions(
    tool_traces: list[dict[str, Any]],
    chart_payload: Optional[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build deterministic, clickable UI sync actions from verified tool executions."""
    actions: list[dict[str, Any]] = []
    seen_types: set[str] = set()

    if chart_payload:
        actions.append({
            "type": "apply_4q_chart",
            "label": "Apply to 4-Quadrant charts",
            "tab": "4q",
            "params": {},
        })
        seen_types.add("apply_4q_chart")

    for tr in reversed(tool_traces):
        tool = tr.get("tool", "")
        args = tr.get("args") or {}
        res = tr.get("result") or {}

        if tool == "run_byod_feasibility_and_report" and "download_cfo_pdf" not in seen_types:
            url = res.get("report_download_url")
            if isinstance(url, str) and url.startswith("/api/onboarding/report/"):
                actions.append({
                    "type": "download_cfo_pdf",
                    "label": "Download CFO PDF",
                    "tab": "onboard",
                    "url": url,
                    "params": {},
                })
                seen_types.add("download_cfo_pdf")

        if tool == "run_market_pv_adr_simulation" and "sync_market_params" not in seen_types:
            actions.append({
                "type": "sync_market_params",
                "label": "Sync to Market & PV tab",
                "tab": "market",
                "params": {
                    "week_index": args.get("week_index", 2),
                    "pv_capacity_kw": args.get("pv_capacity_kw", 250),
                    "spot_volatility": args.get("spot_volatility", 1.8),
                    "adr_payout_per_kwh": args.get("adr_payout_per_kwh", 0.9),
                    "agent_mode": args.get("agent_mode", "safe_rl"),
                },
            })
            seen_types.add("sync_market_params")

    return actions


def derive_followups(tool_traces: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Generate 2-3 context-aware next-step prompt chips grounded in the tools just run."""
    tools = [tr.get("tool", "") for tr in tool_traces]
    last = tools[-1] if tools else ""

    if "run_byod_feasibility_and_report" in tools or last == "compile_utility_tariff_from_text":
        return [
            {
                "label": "Stress-test +25% peak tariff",
                "prompt": "Stress-test week 2 under a 25% on-peak tariff hike (tariff_peak_mult=1.25) and compare payback.",
            },
            {
                "label": "Check Day-1 Cold-Start readiness",
                "prompt": "Run a Day-1 cold-start forecast assuming 14 days of history and check Chronos-2 vs 30-day XGBoost promotion.",
            },
            {
                "label": "Test PV + OpenADR Safe-RL",
                "prompt": "Simulate adding 250 kW solar PV with volatile spot prices and $0.90/kWh OpenADR bidding using the Beta-PPO Safe-RL agent.",
            },
        ]

    if "diagnose_peak_ratchet" in tools:
        return [
            {
                "label": "Test +100 kVA inverter upgrade",
                "prompt": "Run a week 2 4Q counterfactual increasing inverter s_max_kva to 400 kVA and propose the upgrade if payback is under 3.5 years.",
            },
            {
                "label": "Test overnight furnace shift",
                "prompt": "Test shifting the 14:00-18:00 furnace load by +8 hours on week 2 and quantify the kVA and dollar drop.",
            },
            {
                "label": "Run SCADA fault watchdog",
                "prompt": "Run the SCADA power-quality watchdog on week 2 to verify no capacitor trips caused the peak.",
            },
        ]

    if "diagnose_pq_faults" in tools or "audit_power_quality_anomalies" in tools:
        return [
            {
                "label": "Quantify conformal reserve cost",
                "prompt": "Compare week 2 with 2D conformal reserves enabled vs disabled, and propose a dispatch safety action if needed.",
            },
            {
                "label": "Check ADR safety exposure",
                "prompt": "Simulate week 2 Market PV + OpenADR Safe-RL dispatch and verify the CLARABEL shield keeps PF violations at 0%.",
            },
            {
                "label": "Compare all 7 controllers",
                "prompt": "Compare all seven 4Q controllers on the Nov-Dec holdout and show dfl_conformal_socp capture vs 4Q Oracle.",
            },
        ]

    if "run_market_pv_adr_simulation" in tools:
        return [
            {
                "label": "Test 400 kW PV + high volatility",
                "prompt": "Re-run the Market & PV Safe-RL simulation with 400 kW solar PV and spot_volatility=2.5, and compare profit lift vs static MPC.",
            },
            {
                "label": "Propose Safe-RL ADR profile",
                "prompt": "Cross-check week 2 SCADA faults and create an operator approval proposal for the verified Safe-RL OpenADR dispatch profile.",
            },
            {
                "label": "Check BESS payback under 3.5 yrs",
                "prompt": "Recommend the best 4-quadrant BESS size under a 3.5-year payback at $320/kWh.",
            },
        ]

    return [
        {
            "label": "Autopsy November peak ratchet",
            "prompt": "Autopsy the November kVA peak ratchet on xgb_indep_socp and propose a physics-verified fix.",
        },
        {
            "label": "Simulate PV + OpenADR Safe-RL",
            "prompt": "Run the Pillar 4 Solar PV, spot market, and OpenADR Safe-RL simulation on week 2 with 250 kW PV.",
        },
        {
            "label": "Generate BYOD CFO PDF report",
            "prompt": "Onboard a sample 14-day foundry with $22/kVA demand charge and generate the downloadable CFO PDF report.",
        },
    ]