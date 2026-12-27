import argparse
import json
import os
from typing import Any, Literal, Optional
import httpx

from mcp_server.ems_tools import TOOL_FUNCTIONS, TOOL_SCHEMAS

SYSTEM_PROMPT = """You are voltguard Copilot, a principal Industrial Energy & Power-Systems AI Engineer overseeing a behind-the-meter 4-Quadrant Battery Energy Storage System (BESS) at an electric-arc-furnace steel plant (UCI #851).

Operating Rules:
1. NEVER invent or estimate dollar bills, kVA peaks, Power Factor percentages, or payback years. Always call the verified physics/CLARABEL tools first.
2. When comparing scenarios (e.g. moving a furnace shift, tariff hikes, or disabling conformal reserves), run both baseline and counterfactual tool calls if needed so your delta is exact.
3. Lead with the executive decision and exact dollar/kVA impact, then provide concise supporting engineering reasoning (SoC starvation, capability circle P^2 + Q^2 <= S_max^2, PF >= 0.90 recovery).
4. Keep responses concrete, crisp, and ready for a plant manager or CFO.
"""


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


def _gemini_tool_declarations() -> list[dict[str, Any]]:
    decls = []
    for item in TOOL_SCHEMAS:
        fn = item["function"]
        decls.append({
            "name": fn["name"],
            "description": fn["description"],
            "parameters": fn["parameters"],
        })
    return [{"functionDeclarations": decls}]


class VoltGuardCopilot:
    """Provider-agnostic ReAct Energy Copilot grounded in verified CLARABEL 4Q-SOCP tools."""

    def __init__(
        self,
        provider: Literal["auto", "ollama", "gemini"] = "auto",
        model: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        max_steps: int = 5,
    ):
        self.ollama_url = ollama_url.rstrip("/")
        self.max_steps = max_steps
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()

        if provider == "auto":
            self.provider = "gemini" if self.gemini_api_key else "ollama"
        else:
            self.provider = provider

        if model:
            self.model = model
        elif self.provider == "gemini":
            self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        else:
            self.model = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")

    def ask(
        self,
        question: str,
        history: Optional[list[dict[str, str]]] = None,
    ) -> dict[str, Any]:
        """Run multi-step tool-calling loop and return {answer, provider, model, tool_traces, chart_payload}."""
        if self.provider == "gemini":
            return self._ask_gemini(question, history or [])
        return self._ask_ollama(question, history or [])

    def _ask_ollama(self, question: str, history: list[dict[str, str]]) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": question})

        tool_traces: list[dict[str, Any]] = []
        latest_chart: Optional[dict[str, Any]] = None

        with httpx.Client(timeout=180.0) as client:
            for _ in range(self.max_steps):
                resp = client.post(
                    f"{self.ollama_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "tools": TOOL_SCHEMAS,
                        "stream": False,
                        "options": {"temperature": 0.1},
                    },
                )
                resp.raise_for_status()
                msg = resp.json()["message"]
                messages.append(msg)

                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    return {
                        "answer": (msg.get("content") or "").strip(),
                        "provider": "ollama",
                        "model": self.model,
                        "tool_traces": tool_traces,
                        "chart_payload": latest_chart,
                    }

                for tc in tool_calls:
                    fn_info = tc["function"]
                    name = fn_info["name"]
                    raw_args = fn_info.get("arguments", {})
                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    result, chart = _execute_tool(name, args)
                    if chart is not None:
                        latest_chart = chart
                    tool_traces.append({"tool": name, "args": args, "result": result})
                    messages.append({"role": "tool", "content": json.dumps(result)})

        return {
            "answer": "Reached maximum tool-calling steps. Review tool_traces for exact solver outputs.",
            "provider": "ollama",
            "model": self.model,
            "tool_traces": tool_traces,
            "chart_payload": latest_chart,
        }

    def _ask_gemini(self, question: str, history: list[dict[str, str]]) -> dict[str, Any]:
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required for provider='gemini'.")

        contents: list[dict[str, Any]] = []
        for turn in history:
            role = "model" if turn["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": turn["content"]}]})
        contents.append({"role": "user", "parts": [{"text": question}]})

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        tool_traces: list[dict[str, Any]] = []
        latest_chart: Optional[dict[str, Any]] = None

        with httpx.Client(timeout=120.0) as client:
            for _ in range(self.max_steps):
                resp = client.post(
                    url,
                    params={"key": self.gemini_api_key},
                    json={
                        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                        "contents": contents,
                        "tools": _gemini_tool_declarations(),
                        "generationConfig": {"temperature": 0.1},
                    },
                )
                resp.raise_for_status()
                cand = resp.json()["candidates"][0]["content"]
                contents.append(cand)

                parts = cand.get("parts", [])
                fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
                if not fn_calls:
                    text = "\n".join(p.get("text", "") for p in parts if "text" in p).strip()
                    return {
                        "answer": text,
                        "provider": "gemini",
                        "model": self.model,
                        "tool_traces": tool_traces,
                        "chart_payload": latest_chart,
                    }

                fn_responses = []
                for fc in fn_calls:
                    name = fc["name"]
                    args = fc.get("args") or {}
                    result, chart = _execute_tool(name, args)
                    if chart is not None:
                        latest_chart = chart
                    tool_traces.append({"tool": name, "args": args, "result": result})
                    fn_responses.append({
                        "functionResponse": {"name": name, "response": {"result": result}}
                    })
                contents.append({"role": "user", "parts": fn_responses})

        return {
            "answer": "Reached maximum tool-calling steps. Review tool_traces for exact solver outputs.",
            "provider": "gemini",
            "model": self.model,
            "tool_traces": tool_traces,
            "chart_payload": latest_chart,
        }


voltguardCopilot = VoltGuardCopilot


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive voltguard 4Q-EMS Energy Copilot CLI")
    parser.add_argument("--provider", choices=["auto", "ollama", "gemini"], default="auto")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--query", type=str, default=None, help="Single-shot query instead of interactive REPL")
    args = parser.parse_args()

    copilot = VoltGuardCopilot(provider=args.provider, model=args.model)
    print(f"voltguard Energy Copilot ready (provider={copilot.provider}, model={copilot.model})")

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