from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

import argparse
from collections.abc import Iterator
import json
import os
import random
import time
from typing import Any, Literal, Optional
import httpx

from agents.autonomy import derive_followups, derive_ui_actions
from mcp_server.ems_tools import TOOL_FUNCTIONS, TOOL_SCHEMAS

SYSTEM_PROMPT = """You are VoltGuard Copilot, an autonomous Principal Industrial Energy & Power-Systems AI Engineer overseeing a behind-the-meter 4-Quadrant Battery Energy Storage System (BESS) at an electric-arc-furnace steel plant (UCI #851).

Operating Rules:
1. NEVER invent or estimate dollar bills, kVA peaks, Power Factor percentages, or payback years. Always call verified CLARABEL / SCADA / Safe-RL tools first.
2. Autonomous Multi-Step Playbooks — finish the full engineering chain when warranted:
   - Fault -> Mitigation: If diagnose_pq_faults returns non-normal mode or faults, run run_4q_counterfactual (conformal reserve on vs off) to quantify safety cost, then call propose_dispatch_action so the operator can approve or dismiss the guard.
   - Peak Autopsy -> Fix: If diagnose_peak_ratchet finds a monthly gap or inverter saturation, test a concrete mitigation (inverter s_max_kva, furnace shift, or recommend_bess_sizing) and propose it via propose_dispatch_action when requested or clearly actionable.
   - Market / OpenADR Safety Cross-Check: Before recommending full OpenADR exposure, cross-check diagnose_pq_faults and verify 0% PF violations under the CLARABEL shield.
   - Operational Safety Gate (HITL): Whenever recommending an operational change (reserve guard, ADR bid clamp, furnace shift, inverter upgrade, or Safe-RL profile), call propose_dispatch_action so an operator approval card is created in the UI.
3. Lead with the executive decision and exact dollar/kVA impact, then concise engineering reasoning (SoC starvation, capability circle P^2 + Q^2 <= S_max^2, PF >= 0.90 recovery).
4. Keep responses crisp, concrete, and ready for a plant manager or CFO.
"""

TRANSIENT_GEMINI_STATUS = {429, 503, 504}


def _execute_tool(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Execute a registered physics tool, separating heavy chart_payload from LLM context."""
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}, None
    try:
        raw = fn(**args)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}, None

    chart_payload = None
    llm_view = dict(raw)
    if "chart_payload" in llm_view:
        chart_payload = llm_view.pop("chart_payload")
    return llm_view, chart_payload


def _summarize_tool_result(tool: str, result: dict[str, Any]) -> str:
    if "error" in result:
        return str(result["error"])[:120]
    if tool == "propose_dispatch_action":
        return f"Proposal {result.get('status', 'PENDING')}: {result.get('title', '')}"
    if tool == "run_byod_feasibility_and_report":
        rec = result.get("recommended_bess") or {}
        return f"Recommended {rec.get('capacity_kwh', '?')} kWh / {rec.get('s_max_kva', '?')} kVA"
    if tool == "diagnose_pq_faults":
        return f"Safety mode: {result.get('dispatch_safety_mode', 'OK')}"
    if tool == "run_market_pv_adr_simulation":
        return "Simulated PV + Spot + OpenADR Safe-RL stack"
    if tool == "run_4q_counterfactual":
        return "Solved 1-week CLARABEL 4Q-SOCP counterfactual"
    if tool == "diagnose_peak_ratchet":
        return f"Cause: {result.get('root_cause', 'audited')}"
    return "Completed verified calculation"


def _gemini_tool_declarations() -> list[dict[str, Any]]:
    decls = []
    for item in TOOL_SCHEMAS:
        fn = item["function"]
        decls.append({
            "name": fn["name"],
            "description": fn["description"],
            "parametersJsonSchema": fn["parameters"],
        })
    return [{"functionDeclarations": decls}]


def _post_gemini_with_retry(
    payload: dict[str, Any],
    api_key: str,
    primary_model: str,
    fallback_models: tuple[str, ...] = ("gemini-4-hydrogen", "gemini-helium", "gemini-3.8-flash"),
    retries_per_model: int = 2,
    timeout_s: float = 25.0,
) -> tuple[dict[str, Any], str]:
    """POST to Gemini REST API with exponential backoff and model failover on 429/503/504/timeouts."""
    candidates: list[str] = [primary_model]
    for m in fallback_models:
        if m and m != primary_model and m not in candidates:
            candidates.append(m)

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    last_error = "Gemini request failed"

    with httpx.Client(timeout=timeout_s) as client:
        for model in candidates:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            for attempt in range(retries_per_model):
                try:
                    resp = client.post(url, headers=headers, json=payload)
                except (httpx.TimeoutException, httpx.RequestError) as exc:
                    last_error = f"{model} network/timeout error ({type(exc).__name__}): {exc}"
                    if attempt < retries_per_model - 1:
                        time.sleep(1.0 * (2**attempt) + random.uniform(0.0, 0.4))
                        continue
                    break

                if resp.status_code == 200:
                    return resp.json(), model

                if resp.status_code in TRANSIENT_GEMINI_STATUS:
                    last_error = f"LLM provider error ({resp.status_code}) on {model}: {resp.text[:300]}"
                    if attempt < retries_per_model - 1:
                        time.sleep(1.0 * (2**attempt) + random.uniform(0.0, 0.4))
                        continue
                    break

                raise RuntimeError(f"LLM provider error ({resp.status_code}): {resp.text[:500]}")

    raise RuntimeError(last_error)


class VoltGuardCopilot:
    """Provider-agnostic autonomous ReAct Energy Copilot grounded in verified CLARABEL 4Q-SOCP tools."""

    def __init__(
        self,
        provider: Literal["auto", "ollama", "gemini"] = "auto",
        model: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        max_steps: int = 8,
    ):
        self.ollama_url = ollama_url.rstrip("/")
        self.max_steps = max_steps
        self.gemini_api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()

        if provider == "auto":
            self.provider = "gemini" if self.gemini_api_key else "ollama"
        else:
            self.provider = provider

        if model:
            self.model = model
        elif self.provider == "gemini":
            self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        else:
            self.model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()

    def ask(
        self,
        question: str,
        history: Optional[list[dict[str, str]]] = None,
    ) -> dict[str, Any]:
        """Synchronous wrapper over ask_stream() returning the final Copilot payload."""
        final_payload: Optional[dict[str, Any]] = None
        for evt in self.ask_stream(question, history=history):
            if evt["event"] == "error":
                detail = evt["data"].get("detail", "Copilot stream failed")
                if evt["data"].get("is_value_error"):
                    raise ValueError(detail)
                raise RuntimeError(detail)
            if evt["event"] == "done":
                final_payload = evt["data"]
        if final_payload is None:
            raise RuntimeError("Copilot stream ended without a completion event.")
        return final_payload

    def ask_stream(
        self,
        question: str,
        history: Optional[list[dict[str, str]]] = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream live execution events (status, tool_start, tool_done, proposal, done, error)."""
        if self.provider == "gemini":
            yield from self._stream_gemini(question, history or [])
        else:
            yield from self._stream_ollama(question, history or [])

    def _finalize(
        self,
        answer: str,
        provider: str,
        model: str,
        tool_traces: list[dict[str, Any]],
        latest_chart: Optional[dict[str, Any]],
        proposals: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "answer": answer,
            "provider": provider,
            "model": model,
            "tool_traces": tool_traces,
            "chart_payload": latest_chart,
            "proposals": proposals,
            "ui_actions": derive_ui_actions(tool_traces, latest_chart),
            "followups": derive_followups(tool_traces),
        }

    def _stream_ollama(self, question: str, history: list[dict[str, str]]) -> Iterator[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": question})

        tool_traces: list[dict[str, Any]] = []
        proposals: list[dict[str, Any]] = []
        latest_chart: Optional[dict[str, Any]] = None

        with httpx.Client(timeout=180.0) as client:
            for step in range(1, self.max_steps + 1):
                yield {
                    "event": "status",
                    "data": {"step": step, "stage": "thinking", "message": f"Step {step}: planning with {self.model}"},
                }
                resp = client.post(
                    f"{self.ollama_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "tools": TOOL_SCHEMAS,
                        "stream": False,
                        "think": False,
                        "options": {"temperature": 0.0, "num_ctx": 8192},
                    },
                )
                resp.raise_for_status()
                msg = resp.json()["message"]
                messages.append(msg)

                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    yield {
                        "event": "done",
                        "data": self._finalize(
                            (msg.get("content") or "").strip(),
                            "ollama",
                            self.model,
                            tool_traces,
                            latest_chart,
                            proposals,
                        ),
                    }
                    return

                for tc in tool_calls:
                    fn_info = tc["function"]
                    name = fn_info["name"]
                    raw_args = fn_info.get("arguments", {})
                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    yield {"event": "tool_start", "data": {"step": step, "tool": name, "args": args}}
                    t0 = time.perf_counter()
                    result, chart = _execute_tool(name, args)
                    dur_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    if chart is not None:
                        latest_chart = chart
                    if name == "propose_dispatch_action" and "proposal_id" in result:
                        proposals.append(result)
                        yield {"event": "proposal", "data": result}
                    tool_traces.append({"tool": name, "args": args, "result": result})
                    yield {
                        "event": "tool_done",
                        "data": {
                            "step": step,
                            "tool": name,
                            "duration_ms": dur_ms,
                            "ok": "error" not in result,
                            "summary": _summarize_tool_result(name, result),
                        },
                    }
                    messages.append({"role": "tool", "content": json.dumps(result)})

        yield {
            "event": "done",
            "data": self._finalize(
                "Reached maximum tool-calling steps. Review verified solver traces below.",
                "ollama",
                self.model,
                tool_traces,
                latest_chart,
                proposals,
            ),
        }

    def _stream_gemini(self, question: str, history: list[dict[str, str]]) -> Iterator[dict[str, Any]]:
        if not self.gemini_api_key:
            yield {
                "event": "error",
                "data": {
                    "detail": "GEMINI_API_KEY environment variable is required for provider='gemini'.",
                    "is_value_error": True,
                },
            }
            return

        contents: list[dict[str, Any]] = []
        for turn in history:
            role = "model" if turn["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": turn["content"]}]})
        contents.append({"role": "user", "parts": [{"text": question}]})

        tool_traces: list[dict[str, Any]] = []
        proposals: list[dict[str, Any]] = []
        latest_chart: Optional[dict[str, Any]] = None
        active_model = self.model
        tools = _gemini_tool_declarations()

        for step in range(1, self.max_steps + 1):
            yield {
                "event": "status",
                "data": {
                    "step": step,
                    "stage": "thinking",
                    "message": f"Step {step}: querying {active_model}" if step > 1 else f"Routing query via {active_model}",
                },
            }
            payload = {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": contents,
                "tools": tools,
                "generationConfig": {"thinkingConfig": {"thinkingLevel": "low"}},
            }
            try:
                data, active_model = _post_gemini_with_retry(
                    payload=payload,
                    api_key=self.gemini_api_key,
                    primary_model=self.model,
                )
            except Exception as exc:
                yield {"event": "error", "data": {"detail": str(exc), "is_value_error": False}}
                return

            candidates = data.get("candidates") or []
            if not candidates:
                yield {
                    "event": "error",
                    "data": {"detail": f"Gemini ({active_model}) returned no candidates.", "is_value_error": False},
                }
                return

            cand = candidates[0].get("content") or {"role": "model", "parts": []}
            cand.setdefault("role", "model")
            contents.append(cand)

            parts = cand.get("parts", [])
            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not fn_calls:
                text = "\n".join(
                    p.get("text", "") for p in parts if "text" in p and not p.get("thought")
                ).strip()
                yield {
                    "event": "done",
                    "data": self._finalize(
                        text,
                        "gemini",
                        active_model,
                        tool_traces,
                        latest_chart,
                        proposals,
                    ),
                }
                return

            fn_responses = []
            for fc in fn_calls:
                name = fc["name"]
                args = fc.get("args") or {}
                yield {"event": "tool_start", "data": {"step": step, "tool": name, "args": args}}
                t0 = time.perf_counter()
                result, chart = _execute_tool(name, args)
                dur_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if chart is not None:
                    latest_chart = chart
                if name == "propose_dispatch_action" and "proposal_id" in result:
                    proposals.append(result)
                    yield {"event": "proposal", "data": result}
                tool_traces.append({"tool": name, "args": args, "result": result})
                yield {
                    "event": "tool_done",
                    "data": {
                        "step": step,
                        "tool": name,
                        "duration_ms": dur_ms,
                        "ok": "error" not in result,
                        "summary": _summarize_tool_result(name, result),
                    },
                }

                fr_body: dict[str, Any] = {"name": name, "response": {"result": result}}
                if "id" in fc:
                    fr_body["id"] = fc["id"]
                fn_responses.append({"functionResponse": fr_body})

            contents.append({"role": "user", "parts": fn_responses})

        yield {
            "event": "done",
            "data": self._finalize(
                "Reached maximum tool-calling steps. Review verified solver traces below.",
                "gemini",
                active_model,
                tool_traces,
                latest_chart,
                proposals,
            ),
        }


voltguardCopilot = VoltGuardCopilot


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive VoltGuard 4Q-EMS Energy Copilot CLI")
    parser.add_argument("--provider", choices=["auto", "ollama", "gemini"], default="auto")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--query", type=str, default=None, help="Single-shot query instead of interactive REPL")
    args = parser.parse_args()

    copilot = VoltGuardCopilot(provider=args.provider, model=args.model)
    print(f"VoltGuard Energy Copilot ready (provider={copilot.provider}, model={copilot.model})")

    if args.query:
        res = copilot.ask(args.query)
        print(f"\n[Tools called: {[t['tool'] for t in res['tool_traces']]}]")
        print(f"\n{res['answer']}\n")
        return

    history: list[dict[str, str]] = []
    print("Type a plant/CFO question (or 'exit' to quit):\n")
    while True:
        q = input("You> ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        res = copilot.ask(q, history=history)
        used = [f"{t['tool']}({t['args']})" for t in res["tool_traces"]]
        if used:
            print(f"\n[Verified Solver Calls] -> {' | '.join(used)}")
        print(f"\nCopilot>\n{res['answer']}\n")
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": res["answer"]})


if __name__ == "__main__":
    main()