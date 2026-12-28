import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";
import { MessageSquare, Play, RotateCw } from "lucide-react";
import { EChart } from "./components/EChart";
import type {
  CopilotAlert,
  CopilotAlertsResponse,
  Counterfactual4QChartPayload,
  MarketSyncPreset,
  PeakEvent,
  PlantSimulationConfig,
  SandboxResponse,
  SummaryResponse,
  TraceRecord,
} from "./types";
import "./dashboard.css";
import "./fourq/fourq.css";
import { CopilotDrawer } from "./fourq/CopilotDrawer";
import { FourQuadrantView } from "./fourq/FourQuadrantView";
import type { AppliedCounterfactual } from "./fourq/FourQuadrantView";
import { MarketView } from "./market/MarketView";
import { OnboardingView } from "./onboarding/OnboardingView";

const API_BASE = "http://localhost:8000";

const CONTROLLERS = [
  { id: "p50_mpc", label: "P50 MPC", note: "Supervisory control on the median forecast" },
  { id: "quantile_mpc", label: "Quantile MPC", note: "Guards against the P90 load forecast" },
  { id: "rl_sac", label: "Deep RL (SAC)", note: "Model-free Soft Actor-Critic agent" },
  { id: "rule_based", label: "Rule-based", note: "Fixed heuristic, no optimisation" },
  { id: "oracle", label: "Oracle", note: "Perfect foresight: the theoretical ceiling" },
  { id: "no_bess", label: "No battery", note: "Baseline with no storage installed" },
];
const nameOf = (id: string) => CONTROLLERS.find((c) => c.id === id)?.label ?? id;

type Tab = "4q" | "market" | "onboard" | "monitor" | "benchmark" | "sandbox";
const TABS: { id: Tab; label: string }[] = [
  { id: "4q", label: "4-Quadrant" },
  { id: "market", label: "Market & PV" },
  { id: "onboard", label: "Onboard plant" },
  { id: "monitor", label: "Dispatch" },
  { id: "benchmark", label: "Benchmarks" },
  { id: "sandbox", label: "Sandbox" },
];

/* Chart colours, kept in step with the CSS tokens in dashboard.css */
const C = {
  ink: "#14181d",
  mute: "#5d6672",
  line: "#e1e4e8",
  load: "#a7aeb8",
  grid: "#1f5fae",
  risk: "#c98a06",
  peak: "#d9480f",
  charge: "#0e8476",
};
const FONT = "Archivo, system-ui, sans-serif";

const money = (n: number) => `${n < 0 ? "−" : ""}$${Math.abs(Math.round(n)).toLocaleString()}`;

const reducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const tooltipBase = {
  backgroundColor: C.ink,
  borderWidth: 0,
  padding: [10, 14],
  textStyle: { color: "#fff", fontSize: 12, fontFamily: FONT },
};
const axisText = { color: C.mute, fontSize: 11, fontFamily: FONT };
const valueAxis = (name: string) => ({
  type: "value",
  name,
  nameTextStyle: axisText,
  axisLabel: axisText,
  splitLine: { lineStyle: { color: C.line } },
});
const timeAxis = (rows: TraceRecord[]) => ({
  type: "category",
  data: rows.map((r) => r.timestamp.slice(5)),
  axisLine: { lineStyle: { color: C.line } },
  axisTick: { show: false },
  axisLabel: { ...axisText, hideOverlap: true },
});
const legend = { top: 0, left: 0, icon: "roundRect", itemWidth: 12, itemHeight: 4, itemGap: 18, textStyle: axisText };
const narrow = () => typeof window !== "undefined" && window.innerWidth < 640;
const f1 = (n: number) => Number(n.toFixed(1));

function buildPowerChart(rows: TraceRecord[]) {
  const line = (name: string, key: keyof TraceRecord, color: string, width: number, extra = {}) => ({
    name,
    type: "line",
    data: rows.map((r) => f1(r[key] as number)),
    showSymbol: false,
    itemStyle: { color },
    lineStyle: { color, width },
    ...extra,
  });
  return {
    backgroundColor: "transparent",
    textStyle: { fontFamily: FONT },
    animationDuration: reducedMotion() ? 0 : 900,
    animationEasing: "cubicOut" as const,
    tooltip: { trigger: "axis", ...tooltipBase },
    legend,
    grid: { left: 44, right: 12, top: narrow() ? 76 : 48, bottom: 62 },
    dataZoom: [
      { type: "inside" },
      {
        type: "slider",
        height: 22,
        bottom: 6,
        borderColor: C.line,
        backgroundColor: "transparent",
        fillerColor: "rgba(20,24,29,0.06)",
        dataBackground: { lineStyle: { color: C.load }, areaStyle: { color: C.line } },
        handleStyle: { color: "#fff", borderColor: C.ink },
        textStyle: axisText,
        showDetail: false,
      },
    ],
    xAxis: timeAxis(rows),
    yAxis: valueAxis("kW"),
    series: [
      line("Plant load", "actual_kw", C.load, 1.2),
      line("Grid import", "p_grid_kw", C.grid, 1.8, { areaStyle: { color: "rgba(31,95,174,0.08)" } }),
      line("P90 risk guard", "p90_kw", C.risk, 1, { lineStyle: { color: C.risk, width: 1, type: "dashed" } }),
      line("Monthly peak", "peak_ratchet_kw", C.peak, 2.5, { step: "end" }),
    ],
  };
}

function buildBatteryChart(rows: TraceRecord[]) {
  return {
    backgroundColor: "transparent",
    textStyle: { fontFamily: FONT },
    animationDuration: reducedMotion() ? 0 : 900,
    tooltip: { trigger: "axis", ...tooltipBase },
    legend,
    grid: { left: 44, right: 44, top: narrow() ? 76 : 52, bottom: 28 },
    xAxis: timeAxis(rows),
    yAxis: [valueAxis("kW"), { ...valueAxis("Charge %"), min: 0, max: 100, splitLine: { show: false } }],
    series: [
      {
        name: "Battery power (+ charge, − discharge)",
        type: "bar",
        barMaxWidth: 5,
        itemStyle: { color: C.charge },
        data: rows.map((r) => {
          const v = f1(r.p_charge_kw - r.p_discharge_kw);
          return { value: v, itemStyle: { color: v >= 0 ? C.charge : C.peak } };
        }),
      },
      {
        name: "State of charge",
        type: "line",
        yAxisIndex: 1,
        showSymbol: false,
        itemStyle: { color: C.ink },
        lineStyle: { color: C.ink, width: 1.6 },
        data: rows.map((r) => f1(r.soc_pct)),
      },
    ],
  };
}

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
}

export default function App() {
  const [tab, setTab] = useState<Tab>("4q");
  const [copilotOpen, setCopilotOpen] = useState(false);
  const [applied4Q, setApplied4Q] = useState<AppliedCounterfactual | null>(null);
  const [alerts, setAlerts] = useState<CopilotAlert[]>([]);
  const [marketPreset, setMarketPreset] = useState<MarketSyncPreset | null>(null);

  const [summary, setSummary] = useState<SummaryResponse | null>(null);
  const [controller, setController] = useState("p50_mpc");
  const [weekIndex, setWeekIndex] = useState(0);
  const [traces, setTraces] = useState<TraceRecord[]>([]);
  const [peakEvents, setPeakEvents] = useState<PeakEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const chartRef = useRef<HTMLElement>(null);

  // Sandbox state
  const [sbConfig, setSbConfig] = useState<PlantSimulationConfig | null>(null);
  const [sbController, setSbController] = useState("quantile_mpc");
  const [sbWeek, setSbWeek] = useState(0);
  const [spikePct, setSpikePct] = useState(0);
  const [deratePct, setDeratePct] = useState(0);
  const [carbonPrice, setCarbonPrice] = useState(0);
  const [sbResult, setSbResult] = useState<SandboxResponse | null>(null);
  const [sbRan, setSbRan] = useState({ key: "", week: 0, capexPerKwh: 0 });
  const [sbLoading, setSbLoading] = useState(false);
  const [sbError, setSbError] = useState(false);

  const handleApplyCopilotChart = (label: string, payload: Counterfactual4QChartPayload) => {
    setApplied4Q({ label, payload });
    setTab("4q");
  };

  useEffect(() => {
    const id = "ems-font";
    if (document.getElementById(id)) return;
    const link = document.createElement("link");
    link.id = id;
    link.rel = "stylesheet";
    link.href = "https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..700&display=swap";
    document.head.appendChild(link);
  }, []);

  useEffect(() => {
    fetch(`${API_BASE}/api/copilot/alerts?week_index=2&month=11`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data: CopilotAlertsResponse | null) => {
        if (data?.alerts) setAlerts(data.alerts);
      })
      .catch(() => {});
  }, [attempt]);

  useEffect(() => {
    getJson<SummaryResponse>(`${API_BASE}/api/summary`)
      .then((data) => {
        setSummary(data);
        setSbConfig(structuredClone(data.default_config));
      })
      .catch((err) => {
        console.error("Failed to load /api/summary:", err);
        setError(true);
      });
  }, [attempt]);

  useEffect(() => {
    const abort = new AbortController(); // a slow old request must not overwrite a newer one
    const opts = { signal: abort.signal };
    setLoading(true);
    Promise.all([
      getJson<{ records?: TraceRecord[] }>(
        `${API_BASE}/api/traces?controller=${controller}&week_index=${weekIndex}`,
        opts
      ),
      getJson<{ events?: PeakEvent[] }>(`${API_BASE}/api/peak-events?controller=${controller}`, opts),
    ])
      .then(([traceData, eventData]) => {
        setTraces(traceData.records || []);
        setPeakEvents(eventData.events || []);
        setError(false);
        setLoading(false);
      })
      .catch((err) => {
        if (abort.signal.aborted) return;
        console.error("Failed to load traces:", err);
        setError(true);
        setLoading(false);
      });
    return () => abort.abort();
  }, [controller, weekIndex, attempt]);

  const sbKey = JSON.stringify([sbConfig, sbController, sbWeek, spikePct, deratePct, carbonPrice]);

  const runSandbox = async () => {
    if (!sbConfig) return;
    setSbLoading(true);
    setSbError(false);
    try {
      const data = await getJson<SandboxResponse>(`${API_BASE}/api/sandbox/optimize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          config: sbConfig,
          controller: sbController,
          week_index: sbWeek,
          spike_pct: spikePct,
          inverter_derate_pct: deratePct,
          carbon_price_per_tonne: carbonPrice,
        }),
      });
      setSbResult(data);
      setSbRan({ key: sbKey, week: sbWeek, capexPerKwh: sbConfig.bess.capex_per_kwh });
    } catch (err) {
      console.error("Sandbox run failed:", err);
      setSbError(true);
    } finally {
      setSbLoading(false);
    }
  };

  const applyPreset = (preset: "lfp2026" | "surge" | "fault") => {
    if (!summary) return;
    const base = structuredClone(summary.default_config);
    if (preset === "lfp2026") {
      base.bess.capacity_kwh = 250;
      base.bess.max_power_kw = 150;
      base.bess.capex_per_kwh = 320;
      setSpikePct(0);
      setDeratePct(0);
    } else if (preset === "surge") {
      base.bess.capex_per_kwh = 320;
      setSpikePct(30);
      setDeratePct(0);
    } else if (preset === "fault") {
      base.bess.capex_per_kwh = 320;
      setSpikePct(10);
      setDeratePct(50);
    }
    setSbConfig(base);
  };

  const powerOption = useMemo(() => buildPowerChart(traces), [traces]);
  const batteryOption = useMemo(() => buildBatteryChart(traces), [traces]);
  const sbPowerOption = useMemo(() => buildPowerChart(sbResult?.records || []), [sbResult]);

  const fastest = useMemo(
    () =>
      (summary?.sizing_pareto || [])
        .filter((r) => r.simple_payback_years !== null && r.simple_payback_years > 0)
        .sort((x, y) => (x.simple_payback_years ?? 0) - (y.simple_payback_years ?? 0))[0],
    [summary]
  );

  const paretoOption = useMemo(() => {
    const rows = summary?.sizing_pareto || [];
    const k = (v: number) => `$${v / 1000}k`;
    return {
      backgroundColor: "transparent",
      textStyle: { fontFamily: FONT },
      animationDuration: reducedMotion() ? 0 : 900,
      tooltip: {
        trigger: "item",
        ...tooltipBase,
        formatter: (p: { data: { value: [number, number, string, number, number] } }) => {
          const [capex, savings, name, payback, peak] = p.data.value;
          return (
            `<b>${name}</b><br/>CapEx ${money(capex)}<br/>Saves ${money(savings)} a year<br/>` +
            `Average peak ${peak} kW<br/>Pays back in ${payback} years`
          );
        },
      },
      grid: { left: 56, right: 24, top: 36, bottom: 48 },
      xAxis: {
        ...valueAxis("System CapEx"),
        nameLocation: "middle",
        nameGap: 32,
        scale: true,
        axisLabel: { ...axisText, formatter: k },
      },
      yAxis: { ...valueAxis("Annual savings"), axisLabel: { ...axisText, formatter: k } },
      series: [
        {
          type: "scatter",
          symbolSize: 14,
          data: rows.map((r) => {
            const best = r === fastest;
            return {
              value: [
                r.capex_usd,
                r.annual_savings_usd,
                `${r.capacity_kwh} kWh / ${r.max_power_kw} kW`,
                r.simple_payback_years,
                r.avg_monthly_peak_kw,
              ],
              symbolSize: best ? 22 : 13,
              itemStyle: { color: best ? C.peak : C.grid },
              label: { show: best, position: "right", formatter: "Fastest payback", ...axisText, color: C.ink },
            };
          }),
        },
      ],
    };
  }, [summary, fastest]);

  const bench = summary?.benchmark_summary || [];
  const activeBench = bench.find((b) => b.controller === controller);
  const baseline = bench.find((b) => b.controller === "no_bess");
  const totalWeeks = summary?.total_weeks || 8;
  const demandRate = summary?.default_config.tariff.demand_charge_per_kw;
  const peakWeeks = new Set(peakEvents.map((e) => e.week_index));
  const maxBill = Math.max(1, ...bench.map((b) => b.total_cost_usd));
  const stale = !!sbResult && sbRan.key !== sbKey;

  const jumpToWeek = (w: number) => {
    setWeekIndex(w);
    chartRef.current?.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
  };

  return (
    <div className="ems">
      <header className="ems-top">
        <div className="ems-wrap ems-top-row">
          <div className="ems-brand">
            <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
              <rect width="28" height="28" rx="6" fill={C.ink} />
              <path d="M5 21 L10 10 L12 10 L18 10 L23 19" fill="none" stroke="#fff" strokeWidth="2" strokeLinejoin="round" />
              <path d="M5 10 H23" stroke="#ff6b2c" strokeWidth="2" />
            </svg>
            <span>VOLTGUARD</span>
          </div>
          <Segmented label="Views" options={TABS} value={tab} onChange={setTab} />
          <div className="fq-top-right">
            <div className={`ems-status ${error ? "is-down" : summary ? "is-up" : ""}`} role="status">
              <i />
              {error ? "Server unreachable" : summary ? "Connected" : "Connecting"}
            </div>
            <button
              type="button"
              className="ems-btn fq-copilot-trigger"
              onClick={() => setCopilotOpen(true)}
            >
              <MessageSquare size={14} /> Copilot
              {alerts.length > 0 && <span className="fq-alert-badge">{alerts.length}</span>}
            </button>
          </div>
        </div>
      </header>

      <main className="ems-wrap ems-main">
        {error && (
          <div className="ems-alert" role="alert">
            <span>
              Couldn’t load data from {API_BASE}. Check that the backend is running, then try again.
            </span>
            <button
              className="ems-btn"
              onClick={() => {
                setError(false);
                setAttempt((n) => n + 1);
              }}
            >
              <RotateCw size={14} /> Retry
            </button>
          </div>
        )}

        {tab === "4q" && (
          <FourQuadrantView
            apiBase={API_BASE}
            appliedOverride={applied4Q}
            onClearOverride={() => setApplied4Q(null)}
            onApplyOverride={setApplied4Q}
          />
        )}

        {tab === "market" && (
          <MarketView apiBase={API_BASE} externalPreset={marketPreset} />
        )}

        {tab === "onboard" && <OnboardingView apiBase={API_BASE} />}

        {tab === "monitor" && (
          <div className="ems-view">
            <PageHead title="VOLTGUARD peak shaving control">
              November to December holdout period, 15-minute readings
              {demandRate ? `, $${demandRate} per kW monthly demand charge` : ""}.
            </PageHead>

            <section className="ems-hero" aria-label="Result for the selected controller">
              <div className="ems-hero-money">
                <p className="ems-hero-label">
                  {controller === "no_bess" ? "Two-month bill without a battery" : "Saved on the two-month bill"}
                </p>
                <p className="ems-hero-figure">
                  <Num
                    value={controller === "no_bess" ? activeBench?.total_cost_usd : activeBench?.savings_usd}
                    format={money}
                  />
                </p>
                <p className="ems-hero-sub">
                  {activeBench && baseline
                    ? controller === "no_bess"
                      ? "Every other controller is measured against this."
                      : `${Math.abs(activeBench.savings_pct)}% ${activeBench.savings_usd >= 0 ? "below" : "above"} the ${money(baseline.total_cost_usd)} no-battery bill.`
                    : "Waiting for results."}
                </p>
              </div>
              <PeakCut base={baseline?.avg_monthly_peak_kw} now={activeBench?.avg_monthly_peak_kw} />
            </section>

            <dl className="ems-facts">
              <Fact term="15-minute forecast error" value={summary?.forecast_metrics.test_wmape_p50_15m} unit="%" note="wMAPE, lower is better" />
              <Fact term="1-hour forecast error" value={summary?.forecast_metrics.test_wmape_p50_1h} unit="%" note="wMAPE, lower is better" />
              <Fact term="80% band coverage" value={summary?.forecast_metrics.coverage_80pct_cqr} unit="%" note="Calibrated P10 to P90 range" />
              <Fact term="Battery cycles" value={activeBench?.equivalent_full_cycles} unit="" note="Equivalent full cycles" />
            </dl>

            <section className="ems-panel ems-anchor" ref={chartRef}>
              <div className="ems-controls">
                <div>
                  <Segmented label="Controller" options={CONTROLLERS} value={controller} onChange={setController} />
                  <p className="ems-note">{CONTROLLERS.find((c) => c.id === controller)?.note}</p>
                </div>
                <div>
                  <div className="ems-weeks" role="group" aria-label="Test week">
                    <span>Week</span>
                    {Array.from({ length: totalWeeks }, (_, i) => (
                      <button
                        key={i}
                        aria-pressed={i === weekIndex}
                        aria-label={`Week ${i + 1}${peakWeeks.has(i) ? ", new peak set" : ""}`}
                        className={peakWeeks.has(i) ? "has-peak" : ""}
                        onClick={() => setWeekIndex(i)}
                      >
                        {i + 1}
                      </button>
                    ))}
                  </div>
                  <p className="ems-note">A dot marks a week that set a new peak.</p>
                </div>
              </div>
              <div className={`ems-progress ${loading ? "is-on" : ""}`} />
              <div className={`ems-charts ${loading ? "is-busy" : ""}`} aria-busy={loading}>
                <h2>What the grid sees</h2>
                <p className="ems-note">Drag the strip below the chart to zoom into furnace spikes.</p>
                <EChart option={powerOption} height="360px" />
                <h2>What the battery does</h2>
                <EChart option={batteryOption} height="270px" />
              </div>
            </section>

            <section className="ems-panel">
              <h2>Moments the monthly peak rose</h2>
              <p className="ems-note">Select a row to open that week in the chart.</p>
              {peakEvents.length === 0 ? (
                <p className="ems-empty">{loading ? "Loading events." : "No peak increases recorded for this controller."}</p>
              ) : (
                <div className="ems-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Time</th><th>Week</th><th>Plant load</th><th>Grid import</th>
                        <th>New peak</th><th>Increase</th><th>Battery charge</th>
                      </tr>
                    </thead>
                    <tbody>
                      {peakEvents.slice(0, 10).map((ev, i) => (
                        <tr
                          key={`${ev.timestamp}-${i}`}
                          tabIndex={0}
                          className={`is-link ${ev.week_index === weekIndex ? "is-current" : ""}`}
                          onClick={() => jumpToWeek(ev.week_index)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              jumpToWeek(ev.week_index);
                            }
                          }}
                        >
                          <td>{ev.timestamp}</td>
                          <td>{ev.week_index + 1}</td>
                          <td>{ev.actual_kw} kW</td>
                          <td>{ev.p_grid_kw} kW</td>
                          <td className="is-peak">{ev.peak_ratchet_kw} kW</td>
                          <td>+{ev.jump_kw} kW</td>
                          <td>{ev.soc_pct}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </div>
        )}

        {tab === "benchmark" && (
          <div className="ems-view">
            <PageHead title="Five controllers, one bill">
              Total cost over the November to December holdout. Shorter bars are cheaper.
            </PageHead>
            {!summary ? (
              <p className="ems-empty">Waiting for benchmark data.</p>
            ) : (
              <>
                <section className="ems-panel">
                  <div className="ems-bars">
                    {[...bench].sort((x, y) => x.total_cost_usd - y.total_cost_usd).map((r, i) => (
                      <div key={r.controller} className={`ems-bar ${r.controller === controller ? "is-current" : ""}`}>
                        <span>{nameOf(r.controller)}</span>
                        <div className="ems-track">
                          <Split row={r} max={maxBill} delay={i * 60} />
                        </div>
                        <b>{money(r.total_cost_usd)}</b>
                      </div>
                    ))}
                  </div>
                  <p className="ems-key">
                    <span><i className="k-energy" />Energy</span>
                    <span><i className="k-demand" />Demand charge</span>
                    <span><i className="k-wear" />Battery wear</span>
                  </p>
                  <div className="ems-scroll">
                    <table className="is-numeric">
                      <thead>
                        <tr>
                          <th>Controller</th><th>Energy</th><th>Demand</th><th>Wear</th>
                          <th>Total</th><th>Average peak</th><th>Cycles</th><th>Savings</th><th>CO₂ avoided</th>
                        </tr>
                      </thead>
                      <tbody>
                        {bench.map((row) => (
                          <tr key={row.controller} className={row.controller === controller ? "is-current" : ""}>
                            <td>{nameOf(row.controller)}</td>
                            <td>{money(row.energy_cost_usd)}</td>
                            <td>{money(row.demand_cost_usd)}</td>
                            <td>{money(row.degradation_cost_usd)}</td>
                            <td><b>{money(row.total_cost_usd)}</b></td>
                            <td>{row.avg_monthly_peak_kw} kW</td>
                            <td>{row.equivalent_full_cycles}</td>
                            <td>{money(row.savings_usd)} ({row.savings_pct}%)</td>
                            <td>{row.co2_avoided_tonnes >= 0 ? `+${row.co2_avoided_tonnes.toFixed(2)} t` : `${row.co2_avoided_tonnes.toFixed(2)} t`}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>

                {!!summary.sizing_pareto?.length && (
                  <section className="ems-panel">
                    <h2>How big should the battery be?</h2>
                    <p className="ems-note">
                      {fastest
                        ? `${fastest.capacity_kwh} kWh / ${fastest.max_power_kw} kW pays back fastest, in ${fastest.simple_payback_years} years.`
                        : "Annual savings against system cost."}
                    </p>
                    <EChart option={paretoOption} height="380px" />
                  </section>
                )}
              </>
            )}
          </div>
        )}

        {tab === "sandbox" && (
          <div className="ems-view">
            <PageHead title="Stress-test the battery">
              Resize the system, inject a fault, and solve one week with the HiGHS optimiser.
            </PageHead>
            {!sbConfig ? (
              <p className="ems-empty">Waiting for the default configuration.</p>
            ) : (
              <div className="ems-split">
                <form
                  className="ems-panel ems-form"
                  onSubmit={(e) => {
                    e.preventDefault();
                    runSandbox();
                  }}
                >
                  <h2>Scenario</h2>
                  <div className="ems-presets">
                    <button type="button" className="ems-btn" onClick={() => applyPreset("lfp2026")}>2026 LFP</button>
                    <button type="button" className="ems-btn" onClick={() => applyPreset("surge")}>Load +30%</button>
                    <button type="button" className="ems-btn" onClick={() => applyPreset("fault")}>Inverter −50%</button>
                  </div>

                  <SliderField label="Battery capacity" value={sbConfig.bess.capacity_kwh} min={200} max={1200} step={50} unit="kWh"
                    onChange={(v) => setSbConfig({ ...sbConfig, bess: { ...sbConfig.bess, capacity_kwh: v } })} />
                  <SliderField label="Inverter power" value={sbConfig.bess.max_power_kw} min={100} max={400} step={25} unit="kW"
                    onChange={(v) => setSbConfig({ ...sbConfig, bess: { ...sbConfig.bess, max_power_kw: v } })} />
                  <SliderField label="Installed cost" value={sbConfig.bess.capex_per_kwh} min={250} max={550} step={10} unit="$/kWh"
                    onChange={(v) => setSbConfig({ ...sbConfig, bess: { ...sbConfig.bess, capex_per_kwh: v } })} />
                  <SliderField label="Monthly demand charge" value={sbConfig.tariff.demand_charge_per_kw} min={10} max={30} step={1} unit="$/kW"
                    onChange={(v) => setSbConfig({ ...sbConfig, tariff: { ...sbConfig.tariff, demand_charge_per_kw: v } })} />
                  <label className="ems-slider">
                    <span>
                      Carbon Price
                      <strong>${carbonPrice}/t CO₂</strong>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={150}
                      step={10}
                      value={carbonPrice}
                      style={{ "--fill": `${(carbonPrice / 150) * 100}%` } as CSSProperties}
                      onChange={(e) => setCarbonPrice(Number(e.target.value))}
                    />
                  </label>

                  <h3>Faults</h3>
                  <SliderField label="Unforecast furnace spike" value={spikePct} min={0} max={50} step={5} unit="%" onChange={setSpikePct} />
                  <SliderField label="Inverter derating" value={deratePct} min={0} max={75} step={5} unit="%" onChange={setDeratePct} />

                  <div className="ems-selects">
                    <label>
                      Controller
                      <select value={sbController} onChange={(e) => setSbController(e.target.value)}>
                        {CONTROLLERS.filter((c) => c.id !== "no_bess").map((c) => (
                          <option key={c.id} value={c.id}>{c.label}</option>
                        ))}
                      </select>
                    </label>
                    <label>
                      Test week
                      <select value={sbWeek} onChange={(e) => setSbWeek(Number(e.target.value))}>
                        {Array.from({ length: totalWeeks }, (_, i) => (
                          <option key={i} value={i}>Week {i + 1}</option>
                        ))}
                      </select>
                    </label>
                  </div>

                  <button type="submit" className="ems-btn is-primary" disabled={sbLoading}>
                    <Play size={15} />
                    {sbLoading ? "Solving" : "Run optimisation"}
                  </button>
                </form>

                <div className="ems-results" aria-live="polite">
                  <div className={`ems-progress ${sbLoading ? "is-on" : ""}`} />
                  {sbError && (
                    <div className="ems-alert" role="alert">
                      The optimisation didn’t finish. Check the backend log, then run it again.
                    </div>
                  )}
                  {sbResult ? (
                    <div className={`ems-result ${stale || sbLoading ? "is-busy" : ""}`}>
                      {stale && <p className="ems-stale">Settings changed. Run again to update these results.</p>}
                      <dl className="ems-facts is-result">
                        <Fact term="Saved this week" value={sbResult.weekly_savings_usd} format={money} note={`Peak ${sbResult.summary.avg_monthly_peak_kw} kW`} />
                        <Fact term="Estimated per year" value={sbResult.estimated_annual_savings_usd} format={money} note="52× energy, wear + carbon; 12× monthly demand" />
                        <Fact term="System cost" value={sbResult.capex_usd} format={money} note={`$${sbRan.capexPerKwh}/kWh`} />
                        <Fact term="Simple payback" value={sbResult.simple_payback_years || undefined} unit=" yrs" note="Energy, demand + carbon savings" />
                      </dl>
                      <section className="ems-panel">
                        <h2>Week {sbRan.week + 1} dispatch</h2>
                        <EChart option={sbPowerOption} height="400px" />
                      </section>
                    </div>
                  ) : (
                    <div className="ems-placeholder">
                      <h2>{sbLoading ? "Solving the week" : "No run yet"}</h2>
                      <p>Choose a preset or move the sliders, then run the optimisation.</p>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </main>

      <footer className="ems-wrap ems-foot">
        <span>Data: UCI #851 steel industry energy consumption, 15-minute intervals.</span>
        <span>Forecaster: two-regime XGBoost &amp; 2D conformal. Solvers: CLARABEL (4Q SOCP) &amp; HiGHS.</span>
      </footer>

      <CopilotDrawer
        open={copilotOpen}
        apiBase={API_BASE}
        alerts={alerts}
        onClose={() => setCopilotOpen(false)}
        onApplyChartPayload={handleApplyCopilotChart}
        onNavigateTab={(nextTab) => setTab(nextTab)}
        onSyncMarketParams={(preset) => setMarketPreset(preset)}
      />
    </div>
  );
}

/* Counts from the previous value to the new one, so a change is visible */
function Num({ value, format }: { value: number | undefined; format: (n: number) => string }) {
  const [shown, setShown] = useState(0);
  const current = useRef(0);
  useEffect(() => {
    if (value === undefined) return;
    const from = current.current;
    const duration = reducedMotion() ? 0 : 700;
    const start = performance.now();
    let frame = 0;
    const tick = (t: number) => {
      const p = duration ? Math.min(1, Math.max(0, (t - start) / duration)) : 1;
      current.current = from + (value - from) * (1 - Math.pow(1 - p, 4));
      setShown(current.current);
      if (p < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [value]);
  return <>{value === undefined ? "—" : format(shown)}</>;
}

/* The signature graphic: the peak without a battery, and how much was cut off it */
function PeakCut({ base, now }: { base?: number; now?: number }) {
  const ready = base !== undefined && now !== undefined && base > 0;
  const scale = ready ? Math.max(base, now) : 1;
  const nowPct = ready ? (now / scale) * 100 : 100;
  const basePct = ready ? (base / scale) * 100 : 100;
  const cut = ready ? base - now : 0;
  const [drawn, setDrawn] = useState(false);
  useEffect(() => {
    const f = requestAnimationFrame(() => setDrawn(true));
    return () => cancelAnimationFrame(f);
  }, []);
  return (
    <div className="ems-cut">
      <p className="ems-hero-label">Average monthly peak drawn from the grid</p>
      <div className="ems-cut-row">
        <span>No battery</span>
        <div className="ems-cut-track">
          <div className="ems-cut-base" style={{ width: `${basePct}%` }} />
        </div>
        <b>{base ?? "—"} kW</b>
      </div>
      <div className="ems-cut-row">
        <span>Selected</span>
        <div className="ems-cut-track">
          <div className="ems-cut-now" style={{ width: drawn ? `${nowPct}%` : `${basePct}%` }} />
          <div
            className="ems-cut-gone"
            style={{ left: drawn ? `${nowPct}%` : `${basePct}%`, width: drawn ? `${Math.max(0, basePct - nowPct)}%` : 0 }}
          />
        </div>
        <b>{now ?? "—"} kW</b>
      </div>
      <p className="ems-cut-total">
        {cut > 0.05 ? (
          <>
            <strong>
              <Num value={cut} format={(n) => `${n.toFixed(1)} kW`} />
            </strong>{" "}
            cut from the billed peak
          </>
        ) : ready ? (
          "No reduction in the billed peak"
        ) : (
          "Waiting for results"
        )}
      </p>
    </div>
  );
}

/* A row of choices with a highlight that slides to the selected one */
function Segmented<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: { id: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [pill, setPill] = useState<CSSProperties>({ opacity: 0 });
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const place = () => {
      const on = el.querySelector<HTMLElement>('[aria-pressed="true"]');
      if (on) setPill({ width: on.offsetWidth, transform: `translateX(${on.offsetLeft}px)` });
    };
    place();
    const ro = new ResizeObserver(place);
    el.querySelectorAll("button").forEach((b) => ro.observe(b));
    return () => ro.disconnect();
  }, [value]);
  return (
    <div className="ems-seg" role="group" aria-label={label} ref={box}>
      <span className="ems-seg-pill" style={pill} />
      {options.map((o) => (
        <button key={o.id} type="button" aria-pressed={o.id === value} onClick={() => onChange(o.id)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

function PageHead({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="ems-head">
      <h1>{title}</h1>
      <p>{children}</p>
    </div>
  );
}

function Split({
  row,
  max,
  delay,
}: {
  row: SummaryResponse["benchmark_summary"][number];
  max: number;
  delay: number;
}) {
  return (
    <div className="ems-stack" style={{ width: `${(row.total_cost_usd / max) * 100}%`, animationDelay: `${delay}ms` }}>
      <i className="k-energy" style={{ flexGrow: row.energy_cost_usd }} />
      <i className="k-demand" style={{ flexGrow: row.demand_cost_usd }} />
      <i className="k-wear" style={{ flexGrow: row.degradation_cost_usd }} />
    </div>
  );
}

function Fact({
  term,
  value,
  unit = "",
  note,
  format,
}: {
  term: string;
  value: number | undefined;
  unit?: string;
  note: string;
  format?: (n: number) => string;
}) {
  return (
    <div>
      <dt>{term}</dt>
      <dd>
        {value === undefined ? "—" : format ? <Num value={value} format={format} /> : `${value}${unit}`}
      </dd>
      <dd className="ems-note">{note}</dd>
    </div>
  );
}

function SliderField({
  label,
  value,
  min,
  max,
  step,
  unit,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  onChange: (v: number) => void;
}) {
  const fill = { "--fill": `${((value - min) / (max - min)) * 100}%` } as CSSProperties;
  return (
    <label className="ems-slider">
      <span>
        {label}
        <b>
          {value} {unit}
        </b>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={fill}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  );
}