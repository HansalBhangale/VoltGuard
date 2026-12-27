import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { RotateCw, Send, X } from "lucide-react";
import type {
  CopilotAskResponse,
  CopilotStatusResponse,
  CopilotToolTrace,
  CopilotTurn,
  Counterfactual4QChartPayload,
} from "../types";

interface ChatEntry {
  id: string;
  role: "user" | "assistant";
  content: string;
  provider?: string;
  model?: string;
  toolTraces?: CopilotToolTrace[];
  chartPayload?: Counterfactual4QChartPayload | null;
}

const STARTER_PROMPTS = [
  "Why did our November kVA peak miss the Oracle on xgb_indep_socp, and how do we fix it?",
  "What happens to our Week 2 bill and payback if on-peak tariffs jump 25% while we move the 14:00-18:00 furnace shift overnight by 8 hours?",
  "Recommend the best BESS size under a 3.5-year payback at $320 per kWh.",
];

interface CopilotDrawerProps {
  open: boolean;
  apiBase: string;
  onClose: () => void;
  onApplyChartPayload: (label: string, payload: Counterfactual4QChartPayload) => void;
}

export function CopilotDrawer({
  open,
  apiBase,
  onClose,
  onApplyChartPayload,
}: CopilotDrawerProps) {
  const [status, setStatus] = useState<CopilotStatusResponse | null>(null);
  const [provider, setProvider] = useState<"auto" | "ollama" | "gemini">("auto");
  const [messages, setMessages] = useState<ChatEntry[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastQuestion, setLastQuestion] = useState<string | null>(null);

  const inputRef = useRef<HTMLTextAreaElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    fetch(`${apiBase}/api/copilot/status`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data: CopilotStatusResponse | null) => {
        if (data) setStatus(data);
      })
      .catch(() => {
        setStatus(null);
      });
    const timer = setTimeout(() => inputRef.current?.focus(), 60);
    return () => clearTimeout(timer);
  }, [open, apiBase]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const askQuestion = async (rawQuestion: string) => {
    const q = rawQuestion.trim();
    if (!q || loading) return;

    const history: CopilotTurn[] = messages.map((m) => ({ role: m.role, content: m.content }));
    const userEntry: ChatEntry = { id: `u-${Date.now()}`, role: "user", content: q };
    setMessages((prev) => [...prev, userEntry]);
    setInput("");
    setError(null);
    setLastQuestion(q);
    setLoading(true);

    try {
      const res = await fetch(`${apiBase}/api/copilot/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          history,
          provider,
        }),
      });
      if (!res.ok) {
        let detail = `${res.status} ${res.statusText}`;
        try {
          const body = (await res.json()) as { detail?: string };
          if (body.detail) detail = body.detail;
        } catch {
          // keep status text
        }
        throw new Error(detail);
      }
      const data = (await res.json()) as CopilotAskResponse;
      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          content: data.answer,
          provider: data.provider,
          model: data.model,
          toolTraces: data.tool_traces,
          chartPayload: data.chart_payload,
        },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Copilot request failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      askQuestion(input);
    }
  };

  return (
    <>
      <div className={`fq-scrim ${open ? "is-open" : ""}`} onClick={onClose} aria-hidden={!open} />
      <aside
        className={`fq-drawer ${open ? "is-open" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-label="VoltGuard Copilot"
        aria-hidden={!open}
      >
        <div className="fq-drawer-head">
          <div className="fq-drawer-title">
            <h2>VoltGuard Copilot</h2>
            <span className="ems-note">Every figure comes from a verified CLARABEL tool call.</span>
          </div>
          <button type="button" className="ems-btn" onClick={onClose} aria-label="Close Copilot">
            <X size={15} /> Close
          </button>
        </div>

        <div className="fq-drawer-bar">
          <span className="ems-note">
            {status
              ? `Ready: ${status.default_provider} (${status.default_model})`
              : "Checking model connection"}
          </span>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span className="ems-note">Provider</span>
            <select
              value={provider}
              onChange={(e) => setProvider(e.target.value as "auto" | "ollama" | "gemini")}
            >
              <option value="auto">Auto</option>
              <option value="ollama">Local Ollama</option>
              <option value="gemini">Gemini API</option>
            </select>
          </label>
        </div>

        <div className="fq-drawer-body" aria-live="polite">
          {messages.length === 0 && (
            <div className="fq-prompts">
              <p className="ems-note">Try a plant stress test or peak diagnosis:</p>
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="fq-prompt-btn"
                  disabled={loading}
                  onClick={() => askQuestion(prompt)}
                >
                  {prompt}
                </button>
              ))}
            </div>
          )}

          {messages.map((msg) => (
            <div key={msg.id} className={`fq-msg ${msg.role === "user" ? "is-user" : "is-assistant"}`}>
              <FormattedReply text={msg.content} />

              {msg.toolTraces && msg.toolTraces.length > 0 && (
                <details className="fq-trace">
                  <summary>
                    Verified solver calls ({msg.toolTraces.length}):{" "}
                    {msg.toolTraces.map((t) => t.tool).join(", ")}
                  </summary>
                  <div className="fq-trace-list">
                    {msg.toolTraces.map((trace, idx) => (
                      <div key={`${trace.tool}-${idx}`} className="fq-trace-item">
                        <strong>{trace.tool}</strong>
                        <pre>{JSON.stringify(trace.args, null, 2)}</pre>
                      </div>
                    ))}
                  </div>
                </details>
              )}

              {msg.role === "assistant" && (
                <div className="fq-msg-meta">
                  <span>
                    {msg.provider} · {msg.model}
                  </span>
                  {msg.chartPayload && (
                    <button
                      type="button"
                      className="ems-btn"
                      onClick={() => {
                        onApplyChartPayload("Copilot counterfactual", msg.chartPayload!);
                        onClose();
                      }}
                    >
                      Apply to charts
                    </button>
                  )}
                </div>
              )}
            </div>
          ))}

          {loading && (
            <div className="fq-msg is-assistant">
              <div className="ems-progress is-on" style={{ margin: 0 }} />
              <span className="ems-note">Running verified physics tools and composing answer.</span>
            </div>
          )}

          {error && (
            <div className="ems-alert" role="alert" style={{ marginBottom: 0 }}>
              <span>{error}</span>
              {lastQuestion && (
                <button type="button" className="ems-btn" onClick={() => askQuestion(lastQuestion)}>
                  <RotateCw size={14} /> Retry
                </button>
              )}
            </div>
          )}

          <div ref={bottomRef} />
        </div>

        <form
          className="fq-drawer-foot"
          onSubmit={(e) => {
            e.preventDefault();
            askQuestion(input);
          }}
        >
          <textarea
            ref={inputRef}
            rows={2}
            value={input}
            placeholder="Ask about peak ratchets, tariff hikes, BESS sizing or shift moves..."
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={loading}
          />
          <button type="submit" className="ems-btn is-primary" disabled={loading || !input.trim()}>
            <Send size={14} /> Ask
          </button>
        </form>
      </aside>
    </>
  );
}

/** Lightweight plain renderer for headings, bullets, and bold spans (no extra dependencies). */
function FormattedReply({ text }: { text: string }) {
  const lines = text.split("\n");
  const blocks: { type: "h" | "p" | "ul"; content: string | string[] }[] = [];
  let listBuf: string[] = [];

  const flushList = () => {
    if (listBuf.length > 0) {
      blocks.push({ type: "ul", content: listBuf });
      listBuf = [];
    }
  };

  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line === "---") {
      flushList();
      continue;
    }
    if (line.startsWith("#")) {
      flushList();
      blocks.push({ type: "h", content: line.replace(/^#+\s*/, "") });
    } else if (line.startsWith("- ") || line.startsWith("* ")) {
      listBuf.push(line.slice(2));
    } else {
      flushList();
      blocks.push({ type: "p", content: line });
    }
  }
  flushList();

  return (
    <div className="fq-msg-text">
      {blocks.map((b, i) => {
        if (b.type === "h") return <h4 key={i}>{renderInlineBold(b.content as string)}</h4>;
        if (b.type === "ul") {
          return (
            <ul key={i}>
              {(b.content as string[]).map((item, j) => (
                <li key={j}>{renderInlineBold(item)}</li>
              ))}
            </ul>
          );
        }
        return <p key={i}>{renderInlineBold(b.content as string)}</p>;
      })}
    </div>
  );
}

function renderInlineBold(text: string) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, i) =>
    part.startsWith("**") && part.endsWith("**") ? (
      <strong key={i}>{part.slice(2, -2)}</strong>
    ) : (
      <span key={i}>{part}</span>
    )
  );
}