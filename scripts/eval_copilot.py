"""
VoltGuard Copilot Evaluation & Context-Integrity Harness.

Modes:
  1) --mode context : (~3s, no LLM) Verifies all 10 tool schemas, payload token budgets,
                      JSON serialization, chart_payload contracts, and CFO PDF downloads.
  2) --mode live    : Runs all 10 tool scenarios + 1 multi-turn memory check against
                      /api/copilot/ask and verifies tool routing, context serving, and
                      numeric grounding in the LLM's final answer.

Examples:
  python scripts/eval_copilot.py --mode context
  python scripts/eval_copilot.py --mode live --provider gemini --workers 4
  python scripts/eval_copilot.py --mode live --provider ollama --workers 1
  python scripts/eval_copilot.py --mode live --only byod_report --provider auto
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from backend.main import app  # noqa: E402
from mcp_server import ems_tools  # noqa: E402
from onboarding.bill_compiler import SAMPLE_SHIFT_NOTES, SAMPLE_UTILITY_BILL_TEXT  # noqa: E402

# Max safe single-tool JSON size so small local models (8k-32k context) never truncate
MAX_TOOL_JSON_CHARS = 16_000


SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "compare_4q",
        "expected_tools": ["compare_4q_controllers"],
        "direct_args": {},
        "prompt": (
            "Compare all seven 4-quadrant controllers on the November to December holdout. "
            "Report the total bill, savings, and Oracle capture percentage of dfl_conformal_socp."
        ),
        "expect_chart": False,
        "expect_pdf": False,
    },
    {
        "id": "peak_autopsy",
        "expected_tools": ["diagnose_peak_ratchet"],
        "direct_args": {"controller": "xgb_indep_socp", "month": 11},
        "prompt": (
            "Why did our November kVA peak miss the 4Q Oracle on xgb_indep_socp? "
            "Give the root cause, grid peak kVA, Oracle peak kVA, and monthly dollar gap."
        ),
        "expect_chart": False,
        "expect_pdf": False,
    },
    {
        "id": "pq_anomalies",
        "expected_tools": ["audit_power_quality_anomalies"],
        "direct_args": {"week_index": 2},
        "prompt": (
            "Audit power quality and 2D conformal anomalies for holdout week 2. "
            "Report the worst active power factor, peak lagging kVAr, and conformal anomaly count."
        ),
        "expect_chart": False,
        "expect_pdf": False,
    },
    {
        "id": "counterfactual_4q",
        "expected_tools": ["run_4q_counterfactual"],
        "direct_args": {
            "week_index": 2,
            "tariff_peak_mult": 1.25,
            "shift_start_hour": 14,
            "shift_end_hour": 18,
            "shift_delta_hours": 8,
        },
        "prompt": (
            "Run a live 4-quadrant counterfactual for week 2 where on-peak tariffs jump 25% "
            "(tariff_peak_mult=1.25) and we shift the 14:00 to 18:00 furnace load by +8 hours. "
            "Report weekly savings, annualized savings, and simple payback."
        ),
        "expect_chart": True,
        "expect_pdf": False,
    },
    {
        "id": "bess_sizing",
        "expected_tools": ["recommend_bess_sizing"],
        "direct_args": {"capex_per_kwh": 320.0, "max_payback_years": 3.5},
        "prompt": (
            "Recommend the best 4-quadrant BESS size under a 3.5-year simple payback ceiling "
            "assuming installed CapEx of $320 per kWh."
        ),
        "expect_chart": False,
        "expect_pdf": False,
    },
    {
        "id": "scada_watchdog",
        "expected_tools": ["diagnose_pq_faults"],
        "direct_args": {"week_index": 2},
        "prompt": (
            "Run the SCADA power-quality fault watchdog on week 2. Tell me the dispatch safety mode "
            "and whether there were any capacitor bank trips, inductive drift, or meter corruption events."
        ),
        "expect_chart": False,
        "expect_pdf": False,
    },
    {
        "id": "market_pv_adr",
        "expected_tools": ["run_market_pv_adr_simulation"],
        "direct_args": {
            "week_index": 2,
            "pv_capacity_kw": 250.0,
            "spot_volatility": 1.8,
            "adr_payout_per_kwh": 0.90,
            "agent_mode": "safe_rl",
        },
        "prompt": (
            "Run the Pillar 4 Solar PV, volatile spot, and OpenADR Safe-RL market simulation for week 2 "
            "with 250 kW solar PV, spot volatility 1.8, and $0.90/kWh ADR payout. "
            "Report the weekly value stacked, CLARABEL safety filter decision, and profit lift vs static MPC."
        ),
        "expect_chart": False,
        "expect_pdf": False,
    },
    {
        "id": "cold_start",
        "expected_tools": ["run_cold_start_forecast"],
        "direct_args": {"history_days": 7, "horizon_steps": 48, "prefer_tsfm": False},
        "prompt": (
            "Run a Day-1 cold-start forecast assuming a new plant only has 7 days of meter history "
            "for a 48-step horizon. State the lifecycle stage and predicted S50 and S90 apparent peaks."
        ),
        "expect_chart": False,
        "expect_pdf": False,
    },
    {
        "id": "compile_tariff",
        "expected_tools": ["compile_utility_tariff_from_text"],
        "direct_args": {
            "bill_text": SAMPLE_UTILITY_BILL_TEXT,
            "shift_notes": SAMPLE_SHIFT_NOTES,
            "plant_name": "Apex Precision Foundry",
        },
        "prompt": (
            "Compile this utility tariff text and shift note into a structured tariff specification "
            "(do not run a full sizing sweep yet): "
            "'Demand charge $21.50 per kVA; On-peak 17:00 to 21:00 at $0.29 per kWh; "
            "Mid-peak 08:00 to 17:00 at $0.15 per kWh; Off-peak $0.08 per kWh; "
            "PF penalty $0.05 per kVArh below 0.90 lagging. "
            "Shift note: Primary melt 09:00 to 16:00 protected.'"
        ),
        "expect_chart": False,
        "expect_pdf": False,
    },
    {
        "id": "byod_report",
        "expected_tools": ["run_byod_feasibility_and_report"],
        "direct_args": {
            "bill_text": SAMPLE_UTILITY_BILL_TEXT,
            "shift_notes": SAMPLE_SHIFT_NOTES,
            "plant_name": "Eval Test Foundry",
            "sample_days": 14,
            "capex_per_kwh": 320.0,
            "max_payback_years": 3.5,
        },
        "prompt": (
            "Onboard a new plant called 'Eval Test Foundry' using 14 days of sample factory data "
            "with a $22/kVA demand charge, $0.30/kWh on-peak (17:00-21:00), and $0.05/kVArh PF penalty "
            "below 0.90. Recommend the best BESS size under a 3.5-year payback at $320/kWh and generate "
            "the downloadable CFO PDF report."
        ),
        "expect_chart": True,
        "expect_pdf": True,
    },
]


def _has_non_finite(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isnan(obj) or math.isinf(obj)
    if isinstance(obj, dict):
        return any(_has_non_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_non_finite(v) for v in obj)
    return False


def _extract_grounding_anchors(result: Any) -> list[str]:
    """Pull salient numeric & enum anchors from a tool result to verify the LLM read its context."""
    anchors: set[str] = set()

    def walk(node: Any, key: str = "") -> None:
        if key in {"chart_payload", "timestamps", "pq_circle_points", "context_window"}:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, k)
        elif isinstance(node, list):
            for item in node[:8]:
                walk(item, key)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            val = float(node)
            if abs(val) >= 1.5 and abs(val) < 1e7:
                # Match integer-rounded, 1-decimal, or comma-formatted representation
                anchors.add(f"{abs(val):.1f}")
                anchors.add(str(int(round(abs(val)))))
                anchors.add(f"{int(round(abs(val))):,}")
        elif isinstance(node, str):
            if any(
                tok in node
                for tok in (
                    "NORMAL_4Q_SOCP",
                    "CONSERVATIVE_RESERVE_GUARD",
                    "SAFE_PASSIVE_FALLBACK",
                    "COLD_START_ZERO_SHOT",
                    "READY_FOR_SITE_XGBOOST",
                    "APPROVED_FULL_BID",
                    "CLAMPED_FOR_",
                    "SOC_STARVATION",
                    "CAPABILITY_CIRCLE",
                    "NEAR_ORACLE",
                )
            ):
                anchors.add(node)
                anchors.add(node.replace("_", " ").lower())

    walk(result)
    return sorted(anchors)


def _check_grounding(answer: str, traces: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """Return (is_grounded, matched_anchors) by comparing LLM answer against served tool results."""
    ans_norm = answer.lower()
    ans_compact = re.sub(r"[,$%]", "", ans_norm)
    matched: list[str] = []
    for tr in traces:
        res = tr.get("result")
        if not isinstance(res, dict):
            continue
        for anchor in _extract_grounding_anchors(res):
            a_low = anchor.lower()
            a_clean = re.sub(r"[,$%]", "", a_low)
            if len(a_clean) >= 2 and (a_low in ans_norm or a_clean in ans_compact):
                matched.append(anchor)
                if len(matched) >= 6:
                    return True, matched
    return len(matched) > 0, matched


def run_context_audit(selected_ids: set[str] | None = None) -> int:
    """Fast (~3s), zero-LLM audit verifying every tool's served context contract & token budget."""
    print("\n=== TIER 1: FAST COPILOT CONTEXT & SCHEMA AUDIT (NO LLM CALLS) ===")
    client = TestClient(app)

    schema_names = {s["function"]["name"] for s in ems_tools.TOOL_SCHEMAS}
    func_names = set(ems_tools.TOOL_FUNCTIONS.keys())
    if schema_names != func_names:
        print(f"[FAIL] Schema/function mismatch! Only in schemas={schema_names - func_names}, funcs={func_names - schema_names}")
        return 1
    print(f"[OK] 1-to-1 parity verified across {len(func_names)} registered Copilot tools.")

    st = client.get("/api/copilot/status")
    assert st.status_code == 200, f"/api/copilot/status returned {st.status_code}"
    status_body = st.json()
    print(
        f"[OK] /api/copilot/status -> default={status_body.get('default_provider')} "
        f"({status_body.get('default_model')}), tools={len(status_body.get('registered_tools', []))}"
    )

    failures = 0
    rows = []
    for sc in SCENARIOS:
        if selected_ids and sc["id"] not in selected_ids:
            continue
        tool_name = sc["expected_tools"][0]
        fn = ems_tools.TOOL_FUNCTIONS[tool_name]
        t0 = time.perf_counter()
        try:
            res = fn(**sc["direct_args"])
            dt_ms = (time.perf_counter() - t0) * 1000.0

            # Measure the exact JSON context served to the LLM (excluding chart_payload which Copilot strips)
            llm_payload = {k: v for k, v in res.items() if k != "chart_payload"} if isinstance(res, dict) else res
            raw_json = json.dumps(llm_payload)
            char_len = len(raw_json)
            est_tokens = char_len // 4

            issues: list[str] = []
            if _has_non_finite(llm_payload):
                issues.append("NaN/Inf in JSON")
            if char_len > MAX_TOOL_JSON_CHARS:
                issues.append(f"Context bloat ({char_len} chars > {MAX_TOOL_JSON_CHARS})")
            if sc["expect_chart"] and not res.get("chart_payload"):
                issues.append("Missing chart_payload")
            if sc["expect_pdf"]:
                url = res.get("report_download_url", "")
                pdf_r = client.get(url) if url else None
                if not pdf_r or pdf_r.status_code != 200 or not pdf_r.content.startswith(b"%PDF-"):
                    issues.append("CFO PDF download failed")

            ok = len(issues) == 0
            if not ok:
                failures += 1
            rows.append((sc["id"], tool_name, f"{dt_ms:.0f} ms", f"~{est_tokens} tok", "PASS" if ok else f"FAIL: {'; '.join(issues)}"))
        except Exception as exc:
            failures += 1
            rows.append((sc["id"], tool_name, "—", "—", f"ERROR: {type(exc).__name__}: {exc}"))

    print(f"\n{'Scenario':<18} {'Tool':<34} {'Latency':>9} {'LLM Ctx':>10}  Status")
    print("-" * 92)
    for r in rows:
        print(f"{r[0]:<18} {r[1]:<34} {r[2]:>9} {r[3]:>10}  {r[4]}")

    print(f"\nContext audit complete: {len(rows) - failures}/{len(rows)} passed.")
    return 0 if failures == 0 else 1


def _post_ask(base_url: str | None, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    if base_url:
        with httpx.Client(timeout=180.0) as http:
            r = http.post(f"{base_url.rstrip('/')}/api/copilot/ask", json=payload)
            return r.status_code, r.json()
    client = TestClient(app)
    r = client.post("/api/copilot/ask", json=payload)
    return r.status_code, r.json()


def _check_pdf(base_url: str | None, url: str) -> bool:
    if not url:
        return False
    if base_url:
        with httpx.Client(timeout=30.0) as http:
            r = http.get(f"{base_url.rstrip('/')}{url}")
            return r.status_code == 200 and r.content.startswith(b"%PDF-")
    client = TestClient(app)
    r = client.get(url)
    return r.status_code == 200 and r.content.startswith(b"%PDF-")


def _eval_one_live(
    sc: dict[str, Any],
    provider: str,
    base_url: str | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    status_code, body = _post_ask(
        base_url,
        {"question": sc["prompt"], "history": [], "provider": provider},
    )
    elapsed_s = round(time.perf_counter() - t0, 2)

    if status_code != 200:
        return {
            "id": sc["id"],
            "passed": False,
            "elapsed_s": elapsed_s,
            "tools_called": [],
            "issues": [f"HTTP {status_code}: {body.get('detail', body)}"],
            "answer_preview": "",
        }

    traces: list[dict[str, Any]] = body.get("tool_traces") or []
    called_tools = [t.get("tool", "") for t in traces]
    answer: str = body.get("answer", "")
    issues: list[str] = []

    if not any(exp in called_tools for exp in sc["expected_tools"]):
        issues.append(f"Expected {sc['expected_tools']}, got {called_tools}")

    if any(isinstance(t.get("result"), dict) and "error" in t["result"] for t in traces):
        issues.append("Tool returned error in trace")

    grounded, matched = _check_grounding(answer, traces)
    if not grounded:
        issues.append("Answer not grounded in served tool numbers/enums")

    if sc["expect_chart"] and not body.get("chart_payload"):
        issues.append("Missing chart_payload")

    if sc["expect_pdf"]:
        pdf_url = None
        for tr in reversed(traces):
            u = (tr.get("result") or {}).get("report_download_url")
            if isinstance(u, str):
                pdf_url = u
                break
        if not pdf_url or not _check_pdf(base_url, pdf_url):
            issues.append("Missing or unreachable CFO PDF report")

    return {
        "id": sc["id"],
        "passed": len(issues) == 0,
        "elapsed_s": elapsed_s,
        "provider": body.get("provider"),
        "model": body.get("model"),
        "tools_called": called_tools,
        "matched_anchors": matched[:5],
        "issues": issues,
        "answer_preview": answer.replace("\n", " ")[:180],
    }


def _eval_multiturn_memory(provider: str, base_url: str | None) -> dict[str, Any]:
    """Verify that conversation history context is served across follow-up turns."""
    t0 = time.perf_counter()
    q1 = "Compare all 7 controllers on the Nov-Dec holdout and tell me the savings of dfl_conformal_socp."
    s1, b1 = _post_ask(base_url, {"question": q1, "history": [], "provider": provider})
    if s1 != 200:
        return {"id": "multiturn_context", "passed": False, "elapsed_s": 0.0, "tools_called": [], "issues": [f"Turn 1 HTTP {s1}"]}

    history = [
        {"role": "user", "content": q1},
        {"role": "assistant", "content": b1.get("answer", "")},
    ]
    q2 = (
        "Using the exact controller we just discussed, diagnose why it set its November monthly peak "
        "compared with the 4Q Oracle."
    )
    s2, b2 = _post_ask(base_url, {"question": q2, "history": history, "provider": provider})
    elapsed_s = round(time.perf_counter() - t0, 2)
    if s2 != 200:
        return {"id": "multiturn_context", "passed": False, "elapsed_s": elapsed_s, "tools_called": [], "issues": [f"Turn 2 HTTP {s2}"]}

    traces2 = b2.get("tool_traces") or []
    called2 = [t.get("tool", "") for t in traces2]
    issues: list[str] = []
    if "diagnose_peak_ratchet" not in called2:
        issues.append(f"Turn 2 expected diagnose_peak_ratchet, got {called2}")
    else:
        diag_args = next((t.get("args", {}) for t in traces2 if t.get("tool") == "diagnose_peak_ratchet"), {})
        if diag_args.get("controller") != "dfl_conformal_socp":
            issues.append(f"Turn 2 lost controller from history (got {diag_args})")

    grounded, matched = _check_grounding(b2.get("answer", ""), traces2)
    if not grounded:
        issues.append("Turn 2 answer not grounded in served autopsy result")

    return {
        "id": "multiturn_context",
        "passed": len(issues) == 0,
        "elapsed_s": elapsed_s,
        "provider": b2.get("provider"),
        "model": b2.get("model"),
        "tools_called": called2,
        "matched_anchors": matched[:5],
        "issues": issues,
        "answer_preview": b2.get("answer", "").replace("\n", " ")[:180],
    }


def run_live_eval(
    provider: str,
    workers: int,
    base_url: str | None,
    selected_ids: set[str] | None,
) -> int:
    print(f"\n=== TIER 2: LIVE LLM COPILOT EVAL (provider={provider}, workers={workers}) ===")
    targets = [s for s in SCENARIOS if not selected_ids or s["id"] in selected_ids]
    results: list[dict[str, Any]] = []

    if workers > 1 and len(targets) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_eval_one_live, sc, provider, base_url): sc["id"] for sc in targets}
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                tag = "PASS" if res["passed"] else "FAIL"
                print(f"  [{tag}] {res['id']:<18} ({res['elapsed_s']:>5.1f}s) tools={res['tools_called']}")
    else:
        for sc in targets:
            res = _eval_one_live(sc, provider, base_url)
            results.append(res)
            tag = "PASS" if res["passed"] else "FAIL"
            print(f"  [{tag}] {res['id']:<18} ({res['elapsed_s']:>5.1f}s) tools={res['tools_called']}")

    if not selected_ids or "multiturn_context" in selected_ids:
        mt = _eval_multiturn_memory(provider, base_url)
        results.append(mt)
        tag = "PASS" if mt["passed"] else "FAIL"
        print(f"  [{tag}] {mt['id']:<18} ({mt['elapsed_s']:>5.1f}s) tools={mt['tools_called']}")

    order = [s["id"] for s in SCENARIOS] + ["multiturn_context"]
    results.sort(key=lambda r: order.index(r["id"]) if r["id"] in order else 999)

    print(f"\n{'Scenario':<18} {'Time':>7} {'Tools Called':<34} {'Status'}")
    print("-" * 96)
    failures = 0
    for r in results:
        if not r["passed"]:
            failures += 1
        status = "PASS" if r["passed"] else f"FAIL: {'; '.join(r['issues'])}"
        print(f"{r['id']:<18} {r['elapsed_s']:>6.1f}s {','.join(r['tools_called'])[:33]:<34} {status}")

    out_path = ROOT / "scripts" / "copilot_eval_report.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nLive eval complete: {len(results) - failures}/{len(results)} passed. Full trace saved to {out_path}")
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="VoltGuard Copilot context & live LLM harness")
    parser.add_argument("--mode", choices=["context", "live", "both"], default="context")
    parser.add_argument("--provider", choices=["auto", "gemini", "ollama"], default="auto")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers for --mode live (use 4 for Gemini, 1 for Ollama)")
    parser.add_argument("--url", default=None, help="Optional live server URL, e.g. http://localhost:8000 (default: in-process TestClient)")
    parser.add_argument("--only", default=None, help="Comma-separated scenario IDs to run (e.g. byod_report,multiturn_context)")
    args = parser.parse_args()

    selected = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    rc = 0
    if args.mode in ("context", "both"):
        rc |= run_context_audit(selected)
    if args.mode in ("live", "both"):
        rc |= run_live_eval(args.provider, max(1, args.workers), args.url, selected)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())