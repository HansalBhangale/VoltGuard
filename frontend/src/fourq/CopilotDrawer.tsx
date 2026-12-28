import { useCallback, useEffect, useRef, useState } from "react";
import type { DragEvent, KeyboardEvent } from "react";
import {
  AlertTriangle,
  Check,
  Download,
  ExternalLink,
  History,
  Paperclip,
  Plus,
  RotateCw,
  Send,
  ShieldCheck,
  Square,
  Trash2,
  X,
} from "lucide-react";
import type {
  CopilotAlert,
  CopilotAskResponse,
  CopilotFollowUp,
  CopilotProposal,
  CopilotSavedMessage,
  CopilotSessionDetail,
  CopilotSessionSummary,
  CopilotStatusResponse,
  CopilotToolTrace,
  CopilotTurn,
  CopilotUIAction,
  Counterfactual4QChartPayload,
  MarketSyncPreset,
} from "../types";

interface LiveStep {
  id: string;
  tool: string;
  status: "running" | "ok" | "err";
  durationMs?: number;
  summary?: string;
}

interface ChatEntry {
  id: string;
  role: "user" | "assistant";
  content: string;
  provider?: string;
  model?: string;
  toolTraces?: CopilotToolTrace[];
  chartPayload?: Counterfactual4QChartPayload | null;
  proposals?: CopilotProposal[];
  uiActions?: CopilotUIAction[];
  followups?: CopilotFollowUp[];
}

const STARTER_PROMPTS = [
  "Why did our November kVA peak miss the Oracle on xgb_indep_socp, and propose a physics-verified fix.",
  "Run week 2 SCADA watchdog, quantify conformal reserve cost, and propose a safety guard if needed.",
  "Simulate 250 kW solar PV + $0.90/kWh OpenADR Safe-RL dispatch on week 2 and compare vs static MPC.",
  "Onboard a foundry with $22/kVA demand charge and $0.30/kWh on-peak — recommend BESS under 3.5y payback and generate CFO PDF.",
];

interface CopilotDrawerProps {
  open: boolean;
  apiBase: string;
  alerts?: CopilotAlert[];
  onClose: () => void;
  onApplyChartPayload: (label: string, payload: Counterfactual4QChartPayload) => void;
  onNavigateTab?: (tab: "4q" | "market" | "onboard") => void;
  onSyncMarketParams?: (preset: MarketSyncPreset) => void;
}

function mapSavedMessage(m: CopilotSavedMessage): ChatEntry {
  return {
    id: m.id,
    role: m.role,
    content: m.content,
    provider: m.provider,
    model: m.model,
    toolTraces: m.tool_traces,
    chartPayload: m.chart_payload,
    proposals: m.proposals ?? [],
    uiActions: m.ui_actions ?? [],
    followups: m.followups ?? [],
  };
}

function formatSessionTime(iso: string): string {
  try {
    const dt = new Date(iso);
    return dt.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export function CopilotDrawer({
  open,
  apiBase,
  alerts = [],
  onClose,
  onApplyChartPayload,
  onNavigateTab,
  onSyncMarketParams,
}: CopilotDrawerProps) {
  const [status, setStatus] = useState<CopilotStatusResponse | null>(null);
  const [provider, setProvider] = useState<"auto" | "ollama" | "gemini">("auto");
  const [messages, setMessages] = useState<ChatEntry[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [streamStatus, setStreamStatus] = useState("");
  const [liveSteps, setLiveSteps] = useState<LiveStep[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [lastQuestion, setLastQuestion] = useState<string | null>(null);

  // Conversation persistence state
  const [sessions, setSessions] = useState<CopilotSessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [activeSessionTitle, setActiveSessionTitle] = useState<string>("New conversation");
  const [historyOpen, setHistoryOpen] = useState(false);
  const [loadingSession, setLoadingSession] = useState(false);

  // File drop / attachment state (Utility Bill PDF and/or 15-min Meter CSV)
  const [attachedPdf, setAttachedPdf] = useState<File | null>(null);
  const [attachedCsv, setAttachedCsv] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const inputRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refreshSessions = useCallback(async () => {
    try {
      const r = await fetch(`${apiBase}/api/copilot/sessions?limit=50`);
      if (!r.ok) return;
      const data = (await r.json()) as { sessions?: CopilotSessionSummary[] };
      if (data.sessions) setSessions(data.sessions);
    } catch {
      // keep existing list
    }
  }, [apiBase]);

  useEffect(() => {
    if (!open) return;
    fetch(`${apiBase}/api/copilot/status`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data: CopilotStatusResponse | null) => {
        if (data) setStatus(data);
      })
      .catch(() => setStatus(null));
    refreshSessions();
    const timer = setTimeout(() => inputRef.current?.focus(), 60);
    return () => clearTimeout(timer);
  }, [open, apiBase, refreshSessions]);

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
  }, [messages, loading, liveSteps]);

  const stopStream = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setLoading(false);
    setStreamStatus("");
    setLiveSteps([]);
  };

  const startNewConversation = async () => {
    stopStream();
    if (messages.length > 0) {
      try {
        const res = await fetch(`${apiBase}/api/copilot/sessions/snapshot`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: activeSessionId,
            title: activeSessionTitle,
            messages: messages.map((m) => ({
              id: m.id,
              role: m.role,
              content: m.content,
              provider: m.provider,
              model: m.model,
              tool_traces: m.toolTraces ?? [],
              chart_payload: m.chartPayload ?? null,
              proposals: m.proposals ?? [],
              ui_actions: m.uiActions ?? [],
              followups: m.followups ?? [],
            })),
          }),
        });
        if (!res.ok) {
          setError(`Could not save current chat (${res.status}). Check that backend is restarted.`);
          return;
        }
      } catch {
        setError("Could not reach backend to save current chat.");
        return;
      }
    }
    setActiveSessionId(null);
    setActiveSessionTitle("New conversation");
    setMessages([]);
    setError(null);
    setLastQuestion(null);
    setAttachedPdf(null);
    setAttachedCsv(null);
    setHistoryOpen(false);
    await refreshSessions();
    setTimeout(() => inputRef.current?.focus(), 40);
  };

  const openSavedSession = async (sessionId: string) => {
    stopStream();
    setLoadingSession(true);
    setError(null);
    try {
      const res = await fetch(`${apiBase}/api/copilot/sessions/${sessionId}`);
      if (!res.ok) throw new Error(`Could not load conversation (${res.status})`);
      const detail = (await res.json()) as CopilotSessionDetail;
      setActiveSessionId(detail.session_id);
      setActiveSessionTitle(detail.title);
      setMessages(detail.messages.map(mapSavedMessage));
      setHistoryOpen(false);
      setAttachedPdf(null);
      setAttachedCsv(null);
      setTimeout(() => inputRef.current?.focus(), 40);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load conversation.");
    } finally {
      setLoadingSession(false);
    }
  };

  const removeSavedSession = async (sessionId: string) => {
    try {
      const res = await fetch(`${apiBase}/api/copilot/sessions/${sessionId}`, { method: "DELETE" });
      if (!res.ok) return;
      setSessions((prev) => prev.filter((s) => s.session_id !== sessionId));
      if (activeSessionId === sessionId) {
        startNewConversation();
      }
    } catch {
      // ignore
    }
  };

  const executeUIAction = (action: CopilotUIAction, chartPayload?: Counterfactual4QChartPayload | null) => {
    if (action.type === "apply_4q_chart" && chartPayload) {
      onApplyChartPayload("Copilot counterfactual", chartPayload);
      onNavigateTab?.("4q");
      onClose();
      return;
    }
    if (action.type === "sync_market_params") {
      const p = action.params ?? {};
      onSyncMarketParams?.({
        nonce: Date.now(),
        week_index: typeof p.week_index === "number" ? p.week_index : undefined,
        pv_capacity_kw: typeof p.pv_capacity_kw === "number" ? p.pv_capacity_kw : undefined,
        spot_volatility: typeof p.spot_volatility === "number" ? p.spot_volatility : undefined,
        adr_payout_per_kwh: typeof p.adr_payout_per_kwh === "number" ? p.adr_payout_per_kwh : undefined,
        agent_mode: p.agent_mode === "manual" ? "manual" : "safe_rl",
      });
      onNavigateTab?.("market");
      onClose();
      return;
    }
    if (action.type === "navigate_tab" && action.tab) {
      onNavigateTab?.(action.tab);
      onClose();
    }
  };

  const decideProposal = async (
    msgId: string,
    proposal: CopilotProposal,
    decision: "approved" | "dismissed"
  ) => {
    try {
      const res = await fetch(`${apiBase}/api/copilot/proposals/${proposal.proposal_id}/decision`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision }),
      });
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      const updated = (await res.json()) as CopilotProposal;
      setMessages((prev) =>
        prev.map((m) =>
          m.id !== msgId
            ? m
            : {
                ...m,
                proposals: m.proposals?.map((p) =>
                  p.proposal_id === updated.proposal_id ? updated : p
                ),
              }
        )
      );
      if (decision === "approved" && updated.ui_action) {
        executeUIAction(updated.ui_action);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to record operator decision.");
    }
  };

  const uploadAttachments = async (rawQuestion: string) => {
    const names = [attachedPdf?.name, attachedCsv?.name].filter(Boolean).join(" + ");
    const label = rawQuestion.trim()
      ? `${rawQuestion.trim()} [Attached: ${names}]`
      : `Analyze uploaded plant files: ${names}`;

    setMessages((prev) => [...prev, { id: `u-${Date.now()}`, role: "user", content: label }]);
    setInput("");
    setError(null);
    setLoading(true);
    setHistoryOpen(false);
    setStreamStatus("Compiling uploaded utility PDF / CSV and running 4-size CLARABEL sweep...");
    setLiveSteps([{ id: "byod-up", tool: "run_byod_feasibility_and_report", status: "running" }]);

    try {
      const fd = new FormData();
      fd.append("question", rawQuestion.trim());
      fd.append("provider", provider);
      if (activeSessionId) fd.append("session_id", activeSessionId);
      if (attachedPdf) fd.append("bill_pdf", attachedPdf);
      if (attachedCsv) fd.append("meter_csv", attachedCsv);

      const res = await fetch(`${apiBase}/api/copilot/upload`, { method: "POST", body: fd });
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
      if (data.session_id) setActiveSessionId(data.session_id);
      if (data.session_title) setActiveSessionTitle(data.session_title);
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
          proposals: data.proposals ?? [],
          uiActions: data.ui_actions ?? [],
          followups: data.followups ?? [],
        },
      ]);
      setAttachedPdf(null);
      setAttachedCsv(null);
      refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload analysis failed.");
    } finally {
      setLoading(false);
      setStreamStatus("");
      setLiveSteps([]);
    }
  };

  const askQuestion = async (rawQuestion: string) => {
    if (loading) return;
    if (attachedPdf || attachedCsv) {
      await uploadAttachments(rawQuestion);
      return;
    }

    const q = rawQuestion.trim();
    if (!q) return;

    const history: CopilotTurn[] = messages.map((m) => ({ role: m.role, content: m.content }));
    setMessages((prev) => [...prev, { id: `u-${Date.now()}`, role: "user", content: q }]);
    setInput("");
    setError(null);
    setLastQuestion(q);
    setLoading(true);
    setHistoryOpen(false);
    setStreamStatus("Connecting to VoltGuard Copilot...");
    setLiveSteps([]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch(`${apiBase}/api/copilot/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          history,
          provider,
          session_id: activeSessionId,
        }),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        let detail = `${res.status} ${res.statusText}`;
        try {
          const body = (await res.json()) as { detail?: string };
          if (body.detail) detail = body.detail;
        } catch {
          // keep status text
        }
        throw new Error(detail);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let completed = false;

      const handleEvent = (eventName: string, rawData: string) => {
        if (!rawData) return;
        const payload = JSON.parse(rawData);
        if (eventName === "status") {
          setStreamStatus(payload.message ?? "Thinking...");
        } else if (eventName === "tool_start") {
          const id = `${payload.tool}-${payload.step}-${Date.now()}`;
          setLiveSteps((prev) => [...prev, { id, tool: payload.tool, status: "running" }]);
          setStreamStatus(`Running verified tool: ${payload.tool}`);
        } else if (eventName === "tool_done") {
          setLiveSteps((prev) => {
            const idx = [...prev].reverse().findIndex(
              (s) => s.tool === payload.tool && s.status === "running"
            );
            if (idx === -1) return prev;
            const realIdx = prev.length - 1 - idx;
            return prev.map((s, i) =>
              i === realIdx
                ? {
                    ...s,
                    status: payload.ok ? "ok" : "err",
                    durationMs: payload.duration_ms,
                    summary: payload.summary,
                  }
                : s
            );
          });
        } else if (eventName === "done") {
          completed = true;
          const data = payload as CopilotAskResponse;
          if (data.session_id) setActiveSessionId(data.session_id);
          if (data.session_title) setActiveSessionTitle(data.session_title);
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
              proposals: data.proposals ?? [],
              uiActions: data.ui_actions ?? [],
              followups: data.followups ?? [],
            },
          ]);
          refreshSessions();
        } else if (eventName === "error") {
          throw new Error(payload.detail || "Copilot stream error.");
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() ?? "";
        for (const frame of frames) {
          let eventName = "message";
          const dataLines: string[] = [];
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (dataLines.length > 0) handleEvent(eventName, dataLines.join("\n"));
        }
      }

      if (!completed) {
        throw new Error("Stream ended before completion. Retry your question.");
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setError(err instanceof Error ? err.message : "Copilot request failed.");
      }
    } finally {
      abortRef.current = null;
      setLoading(false);
      setStreamStatus("");
      setLiveSteps([]);
    }
  };

  const attachFiles = (files: FileList | null) => {
    if (!files) return;
    for (const f of Array.from(files)) {
      const lower = f.name.toLowerCase();
      if (lower.endsWith(".pdf")) setAttachedPdf(f);
      else if (lower.endsWith(".csv")) setAttachedCsv(f);
    }
  };

  const handleDrop = (e: DragEvent<HTMLElement>) => {
    e.preventDefault();
    setDragOver(false);
    attachFiles(e.dataTransfer.files);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      askQuestion(input);
    }
  };

  const latestAssistantId = [...messages].reverse().find((m) => m.role === "assistant")?.id;

  return (
    <>
      <div className={`fq-scrim ${open ? "is-open" : ""}`} onClick={onClose} aria-hidden={!open} />
      <aside
        className={`fq-drawer ${open ? "is-open" : ""} ${dragOver ? "is-dragover" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-label="VoltGuard Copilot"
        aria-hidden={!open}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
      >
        <div className="fq-drawer-head">
          <div className="fq-drawer-title">
            <h2>VoltGuard Copilot</h2>
            <span className="ems-note">
              Autonomous CLARABEL &amp; SCADA agent · Drop a utility PDF or CSV anywhere here.
            </span>
          </div>
          <div className="fq-head-actions">
            <button
              type="button"
              className="ems-btn"
              title="Start a fresh conversation"
              onClick={startNewConversation}
            >
              <Plus size={14} /> New
            </button>
            <button
              type="button"
              className="ems-btn"
              title="View saved conversations"
              aria-expanded={historyOpen}
              onClick={() => {
                setHistoryOpen((v) => !v);
                refreshSessions();
              }}
            >
              <History size={14} /> History{sessions.length > 0 ? ` (${sessions.length})` : ""}
            </button>
            <button type="button" className="ems-btn" onClick={onClose} aria-label="Close Copilot">
              <X size={15} />
            </button>
          </div>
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
              <option value="gemini">Gemini API</option>
              <option value="ollama">Local Ollama</option>
            </select>
          </label>
        </div>

        {/* Active Conversation Indicator */}
        <div className="fq-session-strip">
          <span>
            Thread: <strong>{activeSessionTitle}</strong>
          </span>
          <span>
            {activeSessionId
              ? `${messages.length} msg${messages.length === 1 ? "" : "s"} · context saved`
              : "Fresh context"}
          </span>
        </div>

        {/* Saved Conversation History Panel */}
        {historyOpen && (
          <div className="fq-history-panel">
            <div className="fq-history-head">
              <span>Saved conversations (click to resume with full context)</span>
              <button type="button" className="ems-btn" onClick={startNewConversation}>
                <Plus size={12} /> New chat
              </button>
            </div>
            {sessions.length === 0 ? (
              <span className="ems-note">No saved conversations yet. Send a prompt to start one.</span>
            ) : (
              sessions.map((s) => (
                <div
                  key={s.session_id}
                  className={`fq-history-item ${s.session_id === activeSessionId ? "is-active" : ""}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => openSavedSession(s.session_id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      openSavedSession(s.session_id);
                    }
                  }}
                >
                  <div className="fq-history-main">
                    <span className="fq-history-title">{s.title}</span>
                    <span className="fq-history-meta">
                      {s.message_count} msgs · {formatSessionTime(s.updated_at)}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="fq-history-del"
                    title="Delete conversation"
                    aria-label={`Delete ${s.title}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      removeSavedSession(s.session_id);
                    }}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              ))
            )}
          </div>
        )}

        <div className="fq-drawer-body" aria-live="polite">
          {loadingSession && <div className="ems-progress is-on" style={{ margin: 0 }} />}

          {/* Proactive Plant Watchdog Alerts */}
          {alerts.length > 0 && (
            <details className="fq-alerts-box" open={messages.length === 0}>
              <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 13 }}>
                <AlertTriangle size={13} style={{ verticalAlign: "-2px", marginRight: 6 }} />
                Active plant watchdog alerts ({alerts.length})
              </summary>
              {alerts.map((al) => (
                <div
                  key={al.id}
                  className={`fq-alert-item ${al.severity === "critical" ? "is-critical" : ""}`}
                >
                  <div className="fq-alert-top">
                    <span>{al.title}</span>
                    <span className="fq-tag">{al.metric}</span>
                  </div>
                  <span className="ems-note">{al.summary}</span>
                  <div>
                    <button
                      type="button"
                      className="ems-btn"
                      disabled={loading}
                      onClick={() => askQuestion(al.recommended_prompt)}
                    >
                      Investigate &amp; mitigate
                    </button>
                  </div>
                </div>
              ))}
            </details>
          )}

          {messages.length === 0 && !loadingSession && (
            <div className="fq-prompts">
              <p className="ems-note">
                Run autonomous playbooks, stress tests, or drop a utility bill PDF / 15-min CSV:
              </p>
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

          {messages.map((msg) => {
            const reportUrl = findReportUrl(msg.toolTraces);
            const actions = msg.uiActions ?? [];
            return (
              <div
                key={msg.id}
                className={`fq-msg ${msg.role === "user" ? "is-user" : "is-assistant"}`}
              >
                <FormattedReply text={msg.content} />

                {/* Inline HITL Operator Approval Cards */}
                {msg.proposals &&
                  msg.proposals.map((prop) => (
                    <div
                      key={prop.proposal_id}
                      className={`fq-proposal-card ${
                        prop.status === "APPROVED"
                          ? "is-approved"
                          : prop.status === "DISMISSED"
                          ? "is-dismissed"
                          : ""
                      }`}
                    >
                      <div className="fq-proposal-head">
                        <strong>
                          <ShieldCheck size={14} style={{ verticalAlign: "-2px", marginRight: 5 }} />
                          {prop.title}
                        </strong>
                        <span
                          className={`fq-tag ${
                            prop.status === "APPROVED"
                              ? "is-ok"
                              : prop.status === "BLOCKED_BY_PHYSICS"
                              ? "is-crit"
                              : ""
                          }`}
                        >
                          {prop.status.replace(/_/g, " ")}
                        </span>
                      </div>
                      <span>{prop.rationale}</span>
                      <span className="ems-note">
                        {prop.physics_note}
                        {prop.estimated_impact_usd !== null &&
                          ` · Est. impact: $${Math.round(prop.estimated_impact_usd).toLocaleString()}`}
                      </span>
                      {prop.status === "PENDING" && (
                        <div className="fq-proposal-actions">
                          <button
                            type="button"
                            className="ems-btn is-primary"
                            onClick={() => decideProposal(msg.id, prop, "approved")}
                          >
                            <Check size={13} /> Approve &amp; apply
                          </button>
                          <button
                            type="button"
                            className="ems-btn"
                            onClick={() => decideProposal(msg.id, prop, "dismissed")}
                          >
                            Dismiss
                          </button>
                        </div>
                      )}
                    </div>
                  ))}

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
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                      {reportUrl && (
                        <a
                          className="ems-btn"
                          href={`${apiBase}${reportUrl}`}
                          download
                          style={{ textDecoration: "none" }}
                        >
                          <Download size={13} /> Download CFO PDF
                        </a>
                      )}
                      {actions
                        .filter((a) => a.type !== "download_cfo_pdf")
                        .map((act, idx) => (
                          <button
                            key={`${act.type}-${idx}`}
                            type="button"
                            className="ems-btn"
                            onClick={() => executeUIAction(act, msg.chartPayload)}
                          >
                            <ExternalLink size={12} /> {act.label}
                          </button>
                        ))}
                    </div>
                  </div>
                )}

                {/* Dynamic Context-Aware Follow-Up Chips (shown on latest reply) */}
                {msg.id === latestAssistantId && msg.followups && msg.followups.length > 0 && (
                  <div className="fq-followups">
                    {msg.followups.map((fu) => (
                      <button
                        key={fu.label}
                        type="button"
                        className="fq-followup-chip"
                        disabled={loading}
                        onClick={() => askQuestion(fu.prompt)}
                      >
                        {fu.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            );
          })}

          {/* Live SSE Streaming Progress Box */}
          {loading && (
            <div className="fq-msg is-assistant fq-stream-box">
              <div className="ems-progress is-on" style={{ margin: 0 }} />
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span className="ems-note">{streamStatus || "Running verified physics tools..."}</span>
                <button type="button" className="ems-btn" onClick={stopStream}>
                  <Square size={11} /> Stop
                </button>
              </div>
              {liveSteps.length > 0 && (
                <div className="fq-step-list">
                  {liveSteps.map((st) => (
                    <span
                      key={st.id}
                      className={`fq-step-chip ${
                        st.status === "running"
                          ? "is-running"
                          : st.status === "ok"
                          ? "is-ok"
                          : "is-err"
                      }`}
                    >
                      {st.status === "running" ? "⟳" : st.status === "ok" ? "✓" : "!"} {st.tool}
                      {st.durationMs !== undefined ? ` · ${Math.round(st.durationMs)} ms` : ""}
                    </span>
                  ))}
                </div>
              )}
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

        {/* Attached PDF / CSV Chips */}
        {(attachedPdf || attachedCsv) && (
          <div className="fq-attach-bar">
            {attachedPdf && (
              <span className="fq-attach-chip">
                PDF: {attachedPdf.name}
                <button type="button" onClick={() => setAttachedPdf(null)} aria-label="Remove PDF">
                  <X size={12} />
                </button>
              </span>
            )}
            {attachedCsv && (
              <span className="fq-attach-chip">
                CSV: {attachedCsv.name}
                <button type="button" onClick={() => setAttachedCsv(null)} aria-label="Remove CSV">
                  <X size={12} />
                </button>
              </span>
            )}
          </div>
        )}

        <form
          className="fq-drawer-foot"
          onSubmit={(e) => {
            e.preventDefault();
            askQuestion(input);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.csv,application/pdf,text/csv"
            multiple
            style={{ display: "none" }}
            onChange={(e) => {
              attachFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <button
            type="button"
            className="ems-btn"
            title="Attach utility bill PDF or 15-min AMR CSV"
            disabled={loading}
            onClick={() => fileInputRef.current?.click()}
          >
            <Paperclip size={14} />
          </button>
          <textarea
            ref={inputRef}
            rows={2}
            value={input}
            placeholder={
              attachedPdf || attachedCsv
                ? "Add optional shift notes or click Ask to compile & size..."
                : activeSessionId
                ? "Continue this conversation with saved context..."
                : "Ask a question, trigger a playbook, or drop a utility PDF / CSV..."
            }
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={loading}
          />
          <button
            type="submit"
            className="ems-btn is-primary"
            disabled={loading || (!input.trim() && !attachedPdf && !attachedCsv)}
          >
            <Send size={14} /> Ask
          </button>
        </form>
      </aside>
    </>
  );
}

function findReportUrl(traces?: CopilotToolTrace[]): string | null {
  if (!traces) return null;
  for (let i = traces.length - 1; i >= 0; i--) {
    const url = traces[i].result?.report_download_url;
    if (typeof url === "string" && url.startsWith("/api/onboarding/report/")) {
      return url;
    }
  }
  return null;
}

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