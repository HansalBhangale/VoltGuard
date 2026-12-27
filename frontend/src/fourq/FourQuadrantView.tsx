import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { Play, RotateCcw, RotateCw } from "lucide-react";
import { EChart } from "../components/EChart";
import type {
  ColdStartForecastResponse,
  Controller4QRow,
  Counterfactual4QChartPayload,
  Counterfactual4QRequest,
  Counterfactual4QResponse,
  PeakAutopsyResponse,
  PQAnomaliesResponse,
  PQSummaryResponse,
  PQTracesResponse,
  PQWatchdogResponse,
} from "../types";
import {
  buildApparentPowerChart,
  buildColdStartChart,
  buildPowerFactorChart,
  buildPQCapabilityChart,
  extractChartSeries,
} from "./charts";

const CTRL_META: Record<string, { label: string; note: string }> = {
  dfl_conformal_socp: {
    label: "DFL-Conformal 4Q",
    note: "4-quadrant CLARABEL SOCP with 2D conformal SoC reserve (recommended)",
  },
  xgb_indep_socp: {
    label: "XGBoost 4Q",
    note: "Two-regime XGBoost P & Q forecasts driving 4-quadrant SOCP",
  },
  multitask_socp: {
    label: "Joint PQ Net 4Q",
    note: "PyTorch multi-task (P, Q) forecaster driving 4-quadrant SOCP",
  },
  dfl_socp: {
    label: "KKT-DFL 4Q",
    note: "Decision-focused dual-trained neural forecaster with 4-quadrant SOCP",
  },
  active_only_mpc: {
    label: "Active-only MPC",
    note: "v1 active-power LP control (no reactive Q compensation)",
  },
  oracle_socp: {
    label: "4Q Oracle",
    note: "Perfect foresight upper bound over the 4-quadrant capability circle",
  },
  no_bess: {
    label: "No battery",
    note: "Uncontrolled plant baseline billed on kVA peak and PF penalties",
  },
};

const labelOf = (id: string) => CTRL_META[id]?.label ?? id;

const ROOT_CAUSE_LABELS: Record<string, string> = {
  NEAR_ORACLE_OPTIMAL: "Near Oracle optimal",
  SOC_STARVATION_AFTER_ARBITRAGE: "SoC starvation after arbitrage",
  INVERTER_CAPABILITY_CIRCLE_SATURATION: "Inverter capability limit reached",
  SUPERVISORY_TARGET_CAP_LIMIT: "Supervisory target cap limit",
};

const PERIOD_LABELS: Record<string, string> = {
  ON_PEAK: "On-peak",
  MID_PEAK: "Mid-peak",
  OFF_PEAK: "Off-peak",
};
const SAFETY_MODE_META: Record<
  PQWatchdogResponse["dispatch_safety_mode"],
  { label: string; tone: "is-ok" | "is-warn" | "is-crit" }
> = {
  NORMAL_4Q_SOCP: { label: "Normal 4Q SOCP", tone: "is-ok" },
  CONSERVATIVE_RESERVE_GUARD: { label: "Conservative reserve guard", tone: "is-warn" },
  SAFE_PASSIVE_FALLBACK: { label: "Safe passive fallback", tone: "is-crit" },
};

const FAULT_LABELS: Record<string, string> = {
  METER_TELEMETRY_CORRUPTION: "Meter corruption",
  CAPACITOR_BANK_TRIP: "Capacitor bank trip",
  INDUCTIVE_DRIFT_OR_MOTOR_FAULT: "Inductive drift",
  UNFORECAST_FURNACE_SURGE: "Furnace surge",
};

const money = (n: number) => `${n < 0 ? "−" : ""}$${Math.abs(Math.round(n)).toLocaleString()}`;

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
}

const DEFAULT_CF: Counterfactual4QRequest = {
  week_index: 2,
  capacity_kwh: 500,
  s_max_kva: 250,
  load_spike_pct: 0,
  tariff_peak_mult: 1.0,
  demand_charge_per_kva: 18,
  pf_penalty_per_kvarh: 0.04,
  carbon_price_per_tonne: 0,
  shift_start_hour: null,
  shift_end_hour: null,
  shift_delta_hours: 0,
  use_conformal_reserve: true,
  capex_per_kwh: 320,
};

export interface AppliedCounterfactual {
  label: string;
  payload: Counterfactual4QChartPayload;
}

interface FourQuadrantViewProps {
  apiBase: string;
  appliedOverride: AppliedCounterfactual | null;
  onClearOverride: () => void;
  onApplyOverride: (ov: AppliedCounterfactual) => void;
}

export function FourQuadrantView({
  apiBase,
  appliedOverride,
  onClearOverride,
  onApplyOverride,
}: FourQuadrantViewProps) {
  const [summary, setSummary] = useState<PQSummaryResponse | null>(null);
  const [controller, setController] = useState("dfl_conformal_socp");
  const [weekIndex, setWeekIndex] = useState(2);
  const [traceRes, setTraceRes] = useState<PQTracesResponse | null>(null);
  const [anomalies, setAnomalies] = useState<PQAnomaliesResponse | null>(null);
  const [watchdog, setWatchdog] = useState<PQWatchdogResponse | null>(null);
  const [csDays, setCsDays] = useState(7);
  const [csHorizon, setCsHorizon] = useState(48);
  const [csPreferTsfm, setCsPreferTsfm] = useState(true);
  const [csResult, setCsResult] = useState<ColdStartForecastResponse | null>(null);
  const [csLoading, setCsLoading] = useState(false);
  const [csError, setCsError] = useState<string | null>(null);
  const [autopsyMonth, setAutopsyMonth] = useState<11 | 12>(11);
  const [autopsy, setAutopsy] = useState<PeakAutopsyResponse | null>(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  // Live 4-Quadrant counterfactual state
  const [cfReq, setCfReq] = useState<Counterfactual4QRequest>(DEFAULT_CF);
  const [shiftEnabled, setShiftEnabled] = useState(false);
  const [cfResult, setCfResult] = useState<Counterfactual4QResponse | null>(null);
  const [cfRanKey, setCfRanKey] = useState("");
  const [cfLoading, setCfLoading] = useState(false);
  const [cfError, setCfError] = useState<string | null>(null);

  const chartAnchorRef = useRef<HTMLElement>(null);

  useEffect(() => {
    getJson<PQSummaryResponse>(`${apiBase}/api/pq/summary`)
      .then((data) => {
        setSummary(data);
        setError(null);
      })
      .catch((err) => {
        console.error("Failed to load /api/pq/summary:", err);
        setError("Couldn’t load 4-quadrant benchmark data from the API.");
      });
  }, [apiBase, attempt]);

  useEffect(() => {
    const abort = new AbortController();
    const opts = { signal: abort.signal };
    setLoading(true);

    Promise.all([
      getJson<PQTracesResponse>(
        `${apiBase}/api/pq/traces?controller=${controller}&week_index=${weekIndex}&stride=2`,
        opts
      ),
      getJson<PQAnomaliesResponse>(`${apiBase}/api/pq/anomalies?week_index=${weekIndex}`, opts),
      getJson<PQWatchdogResponse>(`${apiBase}/api/pq/watchdog?week_index=${weekIndex}`, opts),
    ])
      .then(([tr, anom, wd]) => {
        setTraceRes(tr);
        setAnomalies(anom);
        setWatchdog(wd);
        setError(null);
        setLoading(false);
      })
      .catch((err) => {
        if (abort.signal.aborted) return;
        console.error("Failed to load 4Q traces:", err);
        setError("Couldn’t load weekly 4-quadrant telemetry.");
        setLoading(false);
      });

    return () => abort.abort();
  }, [apiBase, controller, weekIndex, attempt]);

  useEffect(() => {
    if (controller === "no_bess") {
      setAutopsy(null);
      return;
    }
    const abort = new AbortController();
    getJson<PeakAutopsyResponse>(
      `${apiBase}/api/pq/diagnose?controller=${controller}&month=${autopsyMonth}`,
      { signal: abort.signal }
    )
      .then(setAutopsy)
      .catch((err) => {
        if (!abort.signal.aborted) {
          console.error("Failed to load peak autopsy:", err);
          setAutopsy(null);
        }
      });
    return () => abort.abort();
  }, [apiBase, controller, autopsyMonth, attempt]);

  const effectiveCfReq = useMemo<Counterfactual4QRequest>(
    () => ({
      ...cfReq,
      shift_start_hour: shiftEnabled ? cfReq.shift_start_hour ?? 14 : null,
      shift_end_hour: shiftEnabled ? cfReq.shift_end_hour ?? 18 : null,
      shift_delta_hours: shiftEnabled ? cfReq.shift_delta_hours || 8 : 0,
    }),
    [cfReq, shiftEnabled]
  );

  const cfKey = JSON.stringify(effectiveCfReq);
  const cfStale = !!cfResult && cfRanKey !== cfKey;

  const runCounterfactual = async () => {
    setCfLoading(true);
    setCfError(null);
    try {
      const res = await getJson<Counterfactual4QResponse>(`${apiBase}/api/pq/counterfactual`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(effectiveCfReq),
      });
      setCfResult(res);
      setCfRanKey(cfKey);
    } catch (err) {
      console.error("4Q counterfactual failed:", err);
      setCfError("The CLARABEL 4-quadrant solve didn’t finish. Check the backend log and retry.");
    } finally {
      setCfLoading(false);
    }
  };

  const runColdStart = async () => {
    setCsLoading(true);
    setCsError(null);
    try {
      const res = await getJson<ColdStartForecastResponse>(
        `${apiBase}/api/pq/cold-start-forecast?history_days=${csDays}&horizon_steps=${csHorizon}&prefer_tsfm=${csPreferTsfm}`
      );
      setCsResult(res);
    } catch (err) {
      console.error("Cold-start forecast failed:", err);
      setCsError("Couldn’t run the cold-start forecast. Check the backend log and retry.");
    } finally {
      setCsLoading(false);
    }
  };

  const coldStartOption = useMemo(
    () => (csResult ? buildColdStartChart(csResult.forecast) : null),
    [csResult]
  );

  const rows = summary?.controllers ?? [];
  const activeRow = rows.find((r) => r.controller === controller);
  const baselineRow = rows.find((r) => r.controller === "no_bess");
  const totalWeeks = summary?.total_weeks ?? 9;
  const maxBill = Math.max(1, ...rows.map((r) => r.total_cost_usd));

  const controllerOptions = useMemo(() => {
    const order = [
      "dfl_conformal_socp",
      "xgb_indep_socp",
      "multitask_socp",
      "dfl_socp",
      "active_only_mpc",
      "oracle_socp",
      "no_bess",
    ];
    const available = new Set(summary?.available_controllers ?? order);
    return order.filter((id) => available.has(id)).map((id) => ({ id, label: labelOf(id) }));
  }, [summary]);

  const chartData = useMemo(
    () =>
      extractChartSeries(
        traceRes?.records ?? [],
        traceRes?.pq_circle_points ?? [],
        traceRes?.s_max_kva ?? summary?.default_s_max_kva ?? 250,
        appliedOverride?.payload ?? null
      ),
    [traceRes, summary, appliedOverride]
  );

  const activeSeriesLabel = appliedOverride ? appliedOverride.label : labelOf(controller);

  const pqOption = useMemo(
    () => buildPQCapabilityChart(chartData.pqPoints, chartData.sMaxKva),
    [chartData]
  );
  const pfOption = useMemo(
    () =>
      buildPowerFactorChart(
        chartData.timestamps,
        chartData.baselinePf,
        chartData.optimizedPf,
        activeSeriesLabel
      ),
    [chartData, activeSeriesLabel]
  );
  const apparentOption = useMemo(
    () =>
      buildApparentPowerChart(
        chartData.timestamps,
        chartData.baselineS,
        chartData.optimizedS,
        chartData.socPct,
        activeSeriesLabel
      ),
    [chartData, activeSeriesLabel]
  );

  const basePeak = baselineRow?.avg_monthly_peak_kva;
  const nowPeak = activeRow?.avg_monthly_peak_kva;
  const peakScale = basePeak && nowPeak ? Math.max(basePeak, nowPeak) : 1;
  const basePct = basePeak ? (basePeak / peakScale) * 100 : 100;
  const nowPct = nowPeak ? (nowPeak / peakScale) * 100 : 100;
  const peakCut = basePeak !== undefined && nowPeak !== undefined ? basePeak - nowPeak : 0;

  return (
    <div className="ems-view">
      <div className="ems-head">
        <h1>Four-quadrant apparent power control</h1>
        <p>
          Simulated on UCI Steel #851 (November to December holdout, 500 kWh / 250 kVA inverter) billed
          on monthly kVA demand peaks and Power Factor penalties below 0.90.
        </p>
      </div>

      {error && (
        <div className="ems-alert" role="alert">
          <span>{error} Check that the FastAPI backend is running on {apiBase}, then retry.</span>
          <button
            type="button"
            className="ems-btn"
            onClick={() => {
              setError(null);
              setAttempt((n) => n + 1);
            }}
          >
            <RotateCw size={14} /> Retry
          </button>
        </div>
      )}

      {/* Hero: Two-month kVA bill savings + Apparent Power Peak Cut */}
      <section className="ems-hero" aria-label="Four-quadrant holdout summary">
        <div className="ems-hero-money">
          <p className="ems-hero-label">
            {controller === "no_bess" ? "Two-month bill without a battery" : "Saved on the two-month kVA bill"}
          </p>
          <p className="ems-hero-figure">
            {activeRow
              ? money(controller === "no_bess" ? activeRow.total_cost_usd : activeRow.savings_usd)
              : "—"}
          </p>
          <p className="ems-hero-sub">
            {activeRow && baselineRow
              ? controller === "no_bess"
                ? `Includes ${money(activeRow.pf_penalty_cost_usd)} in Power Factor penalties.`
                : `${Math.abs(activeRow.savings_pct).toFixed(1)}% below the ${money(baselineRow.total_cost_usd)} no-battery bill (${activeRow.oracle_capture_pct.toFixed(1)}% of perfect-foresight Oracle).`
              : "Loading holdout summary."}
          </p>
        </div>

        <div className="ems-cut">
          <p className="ems-hero-label">Average monthly apparent peak drawn from the grid</p>
          <div className="ems-cut-row">
            <span>No battery</span>
            <div className="ems-cut-track">
              <div className="ems-cut-base" style={{ width: `${basePct}%` }} />
            </div>
            <b>{basePeak !== undefined ? `${basePeak.toFixed(1)} kVA` : "—"}</b>
          </div>
          <div className="ems-cut-row">
            <span>Selected</span>
            <div className="ems-cut-track">
              <div className="ems-cut-now" style={{ width: `${nowPct}%` }} />
              <div
                className="ems-cut-gone"
                style={{ left: `${nowPct}%`, width: `${Math.max(0, basePct - nowPct)}%` }}
              />
            </div>
            <b>{nowPeak !== undefined ? `${nowPeak.toFixed(1)} kVA` : "—"}</b>
          </div>
          <p className="ems-cut-total">
            {peakCut > 0.05 ? (
              <>
                <strong>{peakCut.toFixed(1)} kVA</strong> cut from the billed apparent peak
              </>
            ) : activeRow ? (
              "No reduction in the billed apparent peak"
            ) : (
              "Loading holdout results"
            )}
          </p>
        </div>
      </section>

      {/* Ruled 4-fact strip */}
      <dl className="ems-facts">
        <div>
          <dt>Oracle capture</dt>
          <dd>{activeRow ? `${activeRow.oracle_capture_pct.toFixed(1)}%` : "—"}</dd>
          <dd className="ems-note">Share of theoretical 4Q ceiling</dd>
        </div>
        <div>
          <dt>Intervals below 0.90 PF</dt>
          <dd>{activeRow ? `${activeRow.pf_violation_pct.toFixed(2)}%` : "—"}</dd>
          <dd className="ems-note">
            {baselineRow ? `Baseline without battery: ${baselineRow.pf_violation_pct.toFixed(1)}%` : "Active plant intervals"}
          </dd>
        </div>
        <div>
          <dt>Conformal anomalies</dt>
          <dd>{anomalies ? `${anomalies.conformal_anomaly_count}` : "—"}</dd>
          <dd className="ems-note">
            {anomalies ? `${anomalies.conformal_anomaly_pct.toFixed(1)}% outside 2D ellipse (week ${weekIndex + 1})` : "2D Mahalanobis audit"}
          </dd>
        </div>
        <div>
          <dt>Battery cycles</dt>
          <dd>{activeRow ? activeRow.equivalent_full_cycles.toFixed(1) : "—"}</dd>
          <dd className="ems-note">Equivalent full cycles in Nov–Dec</dd>
        </div>
      </dl>

      {/* Main Control & Telemetry Panel */}
      <section className="ems-panel ems-anchor" ref={chartAnchorRef}>
        {appliedOverride && (
          <div className="fq-banner" role="status">
            <span>
              Viewing live CLARABEL counterfactual: <strong>{appliedOverride.label}</strong>.
            </span>
            <button type="button" className="ems-btn" onClick={onClearOverride}>
              <RotateCcw size={14} /> Return to holdout
            </button>
          </div>
        )}

        <div className="ems-controls" style={{ marginTop: appliedOverride ? 14 : 0 }}>
          <div>
            <SegmentedInline
              label="Four-quadrant controller"
              options={controllerOptions}
              value={controller}
              onChange={(next) => {
                onClearOverride();
                setController(next);
              }}
            />
            <p className="ems-note">{CTRL_META[controller]?.note ?? "Holdout controller trace."}</p>
          </div>
          <div>
            <div className="ems-weeks" role="group" aria-label="Holdout week">
              <span>Week</span>
              {Array.from({ length: totalWeeks }, (_, i) => (
                <button
                  key={i}
                  type="button"
                  aria-pressed={!appliedOverride && i === weekIndex}
                  onClick={() => {
                    onClearOverride();
                    setWeekIndex(i);
                  }}
                >
                  {i + 1}
                </button>
              ))}
            </div>
            <p className="ems-note">
              {traceRes ? `${traceRes.window_start.slice(0, 10)} to ${traceRes.window_end.slice(0, 10)}` : "15-minute intervals"}
            </p>
          </div>
        </div>

        <div className={`ems-progress ${loading ? "is-on" : ""}`} />

        <div className={`ems-charts ${loading ? "is-busy" : ""}`} aria-busy={loading}>
          <div className="fq-chart-grid">
            <div className="fq-chart-block">
              <h2>Inverter capability circle</h2>
              <p className="ems-note">
                Every dispatch stays inside P² + Q² ≤ {chartData.sMaxKva.toFixed(0)} kVA.
              </p>
              {chartData.pqPoints.length > 0 ? (
                <EChart option={pqOption} height="340px" />
              ) : (
                <p className="ems-empty">{loading ? "Loading capability points." : "No inverter operating points for this window."}</p>
              )}
            </div>

            <div className="fq-chart-block">
              <h2>Power factor recovery</h2>
              <p className="ems-note">
                Reactive Q injection lifts lagging furnace power factor above the 0.90 billing limit.
              </p>
              {chartData.timestamps.length > 0 ? (
                <EChart option={pfOption} height="340px" />
              ) : (
                <p className="ems-empty">{loading ? "Loading Power Factor trace." : "No Power Factor readings available."}</p>
              )}
            </div>
          </div>

          <div className="fq-divider">
            <h2>Grid apparent power and state of charge</h2>
            <p className="ems-note">
              Drag the strip below the chart to inspect 15-minute arc-furnace surges.
            </p>
            {chartData.timestamps.length > 0 ? (
              <EChart option={apparentOption} height="340px" />
            ) : (
              <p className="ems-empty">{loading ? "Loading apparent power trace." : "No grid telemetry available."}</p>
            )}
          </div>
        </div>
      </section>

      {/* Live 4-Quadrant Counterfactual Stress-Test */}
      <section className="ems-panel">
        <div className="fq-diag-head">
          <div>
            <h2>Live four-quadrant stress test</h2>
            <p className="ems-note">
              Adjust inverter rating, tariffs, surges or furnace shift timing and solve one week with CLARABEL.
            </p>
          </div>
        </div>

        <div className="ems-split" style={{ marginTop: 16 }}>
          <form
            className="ems-form"
            onSubmit={(e) => {
              e.preventDefault();
              runCounterfactual();
            }}
          >
            <div className="ems-presets">
              <button
                type="button"
                className="ems-btn"
                onClick={() => {
                  setCfReq({ ...DEFAULT_CF, week_index: 2, tariff_peak_mult: 1.25 });
                  setShiftEnabled(true);
                  setCfReq((prev) => ({
                    ...prev,
                    tariff_peak_mult: 1.25,
                    shift_start_hour: 14,
                    shift_end_hour: 18,
                    shift_delta_hours: 8,
                  }));
                }}
              >
                Tariff +25% + night shift
              </button>
              <button
                type="button"
                className="ems-btn"
                onClick={() => {
                  setShiftEnabled(false);
                  setCfReq({ ...DEFAULT_CF, load_spike_pct: 15, use_conformal_reserve: true });
                }}
              >
                Furnace surge +15%
              </button>
              <button
                type="button"
                className="ems-btn"
                onClick={() => {
                  setShiftEnabled(false);
                  setCfReq(DEFAULT_CF);
                }}
              >
                Reset defaults
              </button>
            </div>

            <RangeControl
              label="Battery capacity"
              value={cfReq.capacity_kwh}
              min={200}
              max={1200}
              step={50}
              unit="kWh"
              onChange={(v) => setCfReq({ ...cfReq, capacity_kwh: v })}
            />
            <RangeControl
              label="Inverter rating (S_max)"
              value={cfReq.s_max_kva}
              min={100}
              max={500}
              step={25}
              unit="kVA"
              onChange={(v) => setCfReq({ ...cfReq, s_max_kva: v })}
            />
            <RangeControl
              label="Installed battery cost"
              value={cfReq.capex_per_kwh}
              min={220}
              max={500}
              step={10}
              unit="$/kWh"
              onChange={(v) => setCfReq({ ...cfReq, capex_per_kwh: v })}
            />
            <RangeControl
              label="Monthly kVA demand charge"
              value={cfReq.demand_charge_per_kva}
              min={10}
              max={35}
              step={1}
              unit="$/kVA"
              onChange={(v) => setCfReq({ ...cfReq, demand_charge_per_kva: v })}
            />
            <RangeControl
              label="On-peak tariff multiplier"
              value={cfReq.tariff_peak_mult}
              min={0.8}
              max={2.0}
              step={0.05}
              unit="×"
              onChange={(v) => setCfReq({ ...cfReq, tariff_peak_mult: Number(v.toFixed(2)) })}
            />
            <RangeControl
              label="Plant load surge (P & Q)"
              value={cfReq.load_spike_pct}
              min={0}
              max={40}
              step={5}
              unit="%"
              onChange={(v) => setCfReq({ ...cfReq, load_spike_pct: v })}
            />

            <label className="fq-check">
              <input
                type="checkbox"
                checked={cfReq.use_conformal_reserve}
                onChange={(e) => setCfReq({ ...cfReq, use_conformal_reserve: e.target.checked })}
              />
              Enable 2D conformal dynamic SoC reserve
            </label>

            <label className="fq-check">
              <input
                type="checkbox"
                checked={shiftEnabled}
                onChange={(e) => setShiftEnabled(e.target.checked)}
              />
              Reschedule a furnace melt window
            </label>

            {shiftEnabled && (
              <div className="fq-shift-grid">
                <label>
                  Start hour
                  <select
                    value={cfReq.shift_start_hour ?? 14}
                    onChange={(e) => setCfReq({ ...cfReq, shift_start_hour: Number(e.target.value) })}
                  >
                    {[8, 10, 12, 14, 16, 18].map((h) => (
                      <option key={h} value={h}>{`${String(h).padStart(2, "0")}:00`}</option>
                    ))}
                  </select>
                </label>
                <label>
                  End hour
                  <select
                    value={cfReq.shift_end_hour ?? 18}
                    onChange={(e) => setCfReq({ ...cfReq, shift_end_hour: Number(e.target.value) })}
                  >
                    {[12, 14, 16, 18, 20, 22].map((h) => (
                      <option key={h} value={h}>{`${String(h).padStart(2, "0")}:00`}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Shift by
                  <select
                    value={cfReq.shift_delta_hours || 8}
                    onChange={(e) => setCfReq({ ...cfReq, shift_delta_hours: Number(e.target.value) })}
                  >
                    {[-8, -6, -4, 4, 6, 8, 10].map((d) => (
                      <option key={d} value={d}>{d > 0 ? `+${d} h` : `${d} h`}</option>
                    ))}
                  </select>
                </label>
              </div>
            )}

            <div className="ems-selects">
              <label>
                Holdout week
                <select
                  value={cfReq.week_index}
                  onChange={(e) => setCfReq({ ...cfReq, week_index: Number(e.target.value) })}
                >
                  {Array.from({ length: totalWeeks }, (_, i) => (
                    <option key={i} value={i}>Week {i + 1}</option>
                  ))}
                </select>
              </label>
              <label>
                PF penalty
                <select
                  value={cfReq.pf_penalty_per_kvarh}
                  onChange={(e) => setCfReq({ ...cfReq, pf_penalty_per_kvarh: Number(e.target.value) })}
                >
                  <option value={0.0}>$0.00 / kVArh</option>
                  <option value={0.04}>$0.04 / kVArh</option>
                  <option value={0.08}>$0.08 / kVArh</option>
                  <option value={0.12}>$0.12 / kVArh</option>
                </select>
              </label>
            </div>

            <button type="submit" className="ems-btn is-primary" disabled={cfLoading}>
              <Play size={15} />
              {cfLoading ? "Solving with CLARABEL" : "Run 4-quadrant solve"}
            </button>
          </form>

          <div className="ems-results" aria-live="polite">
            <div className={`ems-progress ${cfLoading ? "is-on" : ""}`} />
            {cfError && (
              <div className="ems-alert" role="alert">
                <span>{cfError}</span>
                <button type="button" className="ems-btn" onClick={runCounterfactual}>
                  <RotateCw size={14} /> Retry
                </button>
              </div>
            )}
            {cfResult ? (
              <div className={`ems-result ${cfStale || cfLoading ? "is-busy" : ""}`}>
                {cfStale && <p className="ems-stale">Settings changed. Run again to update these results.</p>}
                <dl className="ems-facts is-result">
                  <div>
                    <dt>Saved this week</dt>
                    <dd>{money(cfResult.delta.week_bill_saved_usd)}</dd>
                    <dd className="ems-note">
                      {cfResult.delta.week_savings_pct.toFixed(1)}% below {money(cfResult.baseline_no_bess.total_cost_usd)} baseline
                    </dd>
                  </div>
                  <div>
                    <dt>Peak kVA cut</dt>
                    <dd>{cfResult.delta.peak_kva_shaved.toFixed(1)} kVA</dd>
                    <dd className="ems-note">
                      {cfResult.optimized_4q_socp.avg_monthly_peak_kva.toFixed(1)} kVA final peak
                    </dd>
                  </div>
                  <div>
                    <dt>Annualised savings</dt>
                    <dd>{money(cfResult.delta.annualized_savings_usd)}</dd>
                    <dd className="ems-note">CapEx {money(cfResult.hardware.total_capex_usd)}</dd>
                  </div>
                  <div>
                    <dt>Simple payback</dt>
                    <dd>
                      {cfResult.delta.simple_payback_years !== null
                        ? `${cfResult.delta.simple_payback_years.toFixed(2)} yrs`
                        : "—"}
                    </dd>
                    <dd className="ems-note">
                      Solved in {cfResult.solve_time_ms.toFixed(0)} ms · PF below 0.90: {cfResult.optimized_4q_socp.pf_violation_pct.toFixed(2)}%
                    </dd>
                  </div>
                </dl>

                {cfResult.chart_payload && (
                  <div className="fq-summary-box">
                    <div className="fq-diag-head" style={{ marginBottom: 0 }}>
                      <p>
                        <strong>Week {cfResult.week_index + 1} verified solve:</strong>{" "}
                        {cfResult.hardware.capacity_kwh} kWh / {cfResult.hardware.s_max_kva} kVA inverter
                        eliminated {cfResult.delta.pf_violations_eliminated_pct.toFixed(1)}% of Power Factor violations.
                      </p>
                      <button
                        type="button"
                        className="ems-btn"
                        onClick={() => {
                          onApplyOverride({
                            label: `Week ${cfResult.week_index + 1} (${cfResult.hardware.capacity_kwh} kWh / ${cfResult.hardware.s_max_kva} kVA)`,
                            payload: cfResult.chart_payload!,
                          });
                          chartAnchorRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
                        }}
                      >
                        Apply to charts
                      </button>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="ems-placeholder">
                <h2>{cfLoading ? "Solving with CLARABEL" : "No counterfactual run yet"}</h2>
                <p>Pick a preset or adjust inverter, tariff or shift controls, then run the 4-quadrant solve.</p>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* 7-Way Holdout Ablation Scorecard */}
      <section className="ems-panel">
        <h2>Seven-way ablation on November to December holdout</h2>
        <p className="ems-note">
          4-quadrant SOCP captures 89.9% of Oracle on lightweight XGBoost and 91.7% with 2D conformal reserves. Shorter bars are cheaper.
        </p>

        {rows.length === 0 ? (
          <p className="ems-empty">Waiting for 4-quadrant ablation summary.</p>
        ) : (
          <>
            <div className="ems-bars" style={{ marginTop: 18 }}>
              {[...rows]
                .sort((a, b) => a.total_cost_usd - b.total_cost_usd)
                .map((r, i) => (
                  <div key={r.controller} className={`fq-bar ${r.controller === controller ? "is-current" : ""}`}>
                    <span>{labelOf(r.controller)}</span>
                    <div className="ems-track">
                      <Split4Q row={r} max={maxBill} delay={i * 50} />
                    </div>
                    <b>{money(r.total_cost_usd)}</b>
                  </div>
                ))}
            </div>
            <p className="fq-key">
              <span><i className="k-energy" />Energy</span>
              <span><i className="k-demand" />kVA demand</span>
              <span><i className="k-pf" />PF penalty</span>
              <span><i className="k-wear" />Battery wear</span>
            </p>

            <div className="ems-scroll">
              <table className="is-numeric fq-table">
                <thead>
                  <tr>
                    <th>Controller</th>
                    <th>Energy</th>
                    <th>kVA demand</th>
                    <th>PF penalty</th>
                    <th>Total bill</th>
                    <th>Average peak</th>
                    <th>PF &lt; 0.90</th>
                    <th>Savings</th>
                    <th>Oracle capture</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr
                      key={row.controller}
                      tabIndex={0}
                      className={`is-link ${row.controller === controller ? "is-selected" : ""}`}
                      onClick={() => {
                        onClearOverride();
                        setController(row.controller);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          onClearOverride();
                          setController(row.controller);
                        }
                      }}
                    >
                      <td>{labelOf(row.controller)}</td>
                      <td>{money(row.energy_cost_usd)}</td>
                      <td>{money(row.demand_cost_kva_usd)}</td>
                      <td>{money(row.pf_penalty_cost_usd)}</td>
                      <td><b>{money(row.total_cost_usd)}</b></td>
                      <td>{row.avg_monthly_peak_kva.toFixed(1)} kVA</td>
                      <td className={row.pf_violation_pct === 0 ? "fq-ok" : ""}>
                        {row.pf_violation_pct.toFixed(2)}%
                      </td>
                      <td>{money(row.savings_usd)} ({row.savings_pct.toFixed(1)}%)</td>
                      <td>{row.oracle_capture_pct.toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      {/* Peak Ratchet Autopsy + 2D Conformal Anomaly Audit */}
      <div className="fq-diag-grid">
        <section className="ems-panel">
          <div className="fq-diag-head">
            <div>
              <h2>Peak ratchet autopsy</h2>
              <p className="ems-note">Why {labelOf(controller)} set its monthly peak compared with the 4Q Oracle.</p>
            </div>
            <SegmentedInline
              label="Autopsy month"
              options={[
                { id: "11", label: "November" },
                { id: "12", label: "December" },
              ]}
              value={String(autopsyMonth)}
              onChange={(v) => setAutopsyMonth(v === "12" ? 12 : 11)}
            />
          </div>

          {controller === "no_bess" ? (
            <p className="ems-empty">Select a battery controller to diagnose its peak gap against the 4Q Oracle.</p>
          ) : !autopsy ? (
            <p className="ems-empty">Loading peak autopsy.</p>
          ) : (
            <>
              <div className="fq-summary-box">
                <div className="fq-diag-head" style={{ marginBottom: 0 }}>
                  <span
                    className={`fq-tag ${
                      autopsy.root_cause === "NEAR_ORACLE_OPTIMAL" ? "is-ok" : "is-warn"
                    }`}
                  >
                    {ROOT_CAUSE_LABELS[autopsy.root_cause] ?? autopsy.root_cause}
                  </span>
                  <span className="ems-note">{autopsy.peak_timestamp}</span>
                </div>
                <p>{autopsy.explanation}</p>
                <div className="fq-meta-strip">
                  <span>Grid peak: <strong>{autopsy.peak_grid_kva.toFixed(1)} kVA</strong></span>
                  <span>Oracle: <strong>{autopsy.oracle_peak_kva.toFixed(1)} kVA</strong></span>
                  <span>Gap cost: <strong>{money(autopsy.gap_monthly_cost_usd)}/mo</strong></span>
                  <span>SoC at peak: <strong>{autopsy.soc_at_peak_pct.toFixed(1)}%</strong></span>
                </div>
              </div>

              <div className="ems-scroll">
                <table className="is-numeric fq-table">
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Tariff</th>
                      <th>Plant S</th>
                      <th>Grid S</th>
                      <th>Discharge</th>
                      <th>Reactive Q</th>
                      <th>SoC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {autopsy.context_window.map((w) => (
                      <tr
                        key={w.timestamp}
                        className={
                          autopsy.peak_timestamp.includes(w.timestamp) ? "is-selected" : ""
                        }
                      >
                        <td>{w.timestamp}</td>
                        <td>{PERIOD_LABELS[w.tou_period] ?? w.tou_period}</td>
                        <td>{w.actual_s_kva.toFixed(1)} kVA</td>
                        <td>{w.grid_s_kva.toFixed(1)} kVA</td>
                        <td>{w.p_discharge_kw.toFixed(1)} kW</td>
                        <td>{w.q_inv_kvar.toFixed(1)} kVAr</td>
                        <td>{w.soc_pct.toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </section>

        <section className="ems-panel">
          <div className="fq-diag-head">
            <div>
              <h2>SCADA power-quality watchdog</h2>
              <p className="ems-note">
                Week {weekIndex + 1} fault classification and inverter dispatch safety gate.
              </p>
            </div>
            {watchdog && (
              <span className={`fq-tag ${SAFETY_MODE_META[watchdog.dispatch_safety_mode].tone}`}>
                {SAFETY_MODE_META[watchdog.dispatch_safety_mode].label}
              </span>
            )}
          </div>

          {!watchdog || !anomalies ? (
            <p className="ems-empty">Loading SCADA watchdog audit.</p>
          ) : (
            <>
              <div className="fq-summary-box">
                <p>{watchdog.safety_reason}</p>
                <div className="fq-meta-strip">
                  <span>Worst baseline PF: <strong>{anomalies.worst_active_pf.toFixed(3)}</strong></span>
                  <span>Peak lagging Q: <strong>{anomalies.peak_lagging_q_kvar.toFixed(1)} kVAr</strong></span>
                  <span>Out-of-ellipse: <strong>{anomalies.conformal_anomaly_count} ({anomalies.conformal_anomaly_pct.toFixed(1)}%)</strong></span>
                </div>
              </div>

              <dl className="fq-fault-strip">
                <div>
                  <dt>Meter corruption</dt>
                  <dd>{watchdog.fault_counts.METER_TELEMETRY_CORRUPTION ?? 0}</dd>
                </div>
                <div>
                  <dt>Capacitor trips</dt>
                  <dd>{watchdog.fault_counts.CAPACITOR_BANK_TRIP ?? 0}</dd>
                </div>
                <div>
                  <dt>Inductive drift</dt>
                  <dd>{watchdog.fault_counts.INDUCTIVE_DRIFT_OR_MOTOR_FAULT ?? 0}</dd>
                </div>
                <div>
                  <dt>Furnace surges</dt>
                  <dd>{watchdog.fault_counts.UNFORECAST_FURNACE_SURGE ?? 0}</dd>
                </div>
              </dl>

              {watchdog.top_fault_events.length === 0 ? (
                <p className="ems-empty">No SCADA power-quality faults detected in this week.</p>
              ) : (
                <div className="ems-scroll">
                  <table className="is-numeric fq-table">
                    <thead>
                      <tr>
                        <th>Timestamp</th>
                        <th>Fault</th>
                        <th>Active P</th>
                        <th>Reactive Q</th>
                        <th>PF</th>
                        <th>Ellipse</th>
                        <th>Recommended action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {watchdog.top_fault_events.map((ev, idx) => (
                        <tr key={`${ev.timestamp}-${idx}`}>
                          <td>{ev.timestamp.slice(5, 16)}</td>
                          <td>{FAULT_LABELS[ev.fault_type] ?? ev.fault_type}</td>
                          <td>{ev.actual_p_kw.toFixed(1)} kW</td>
                          <td>{ev.actual_q_kvar.toFixed(1)} kVAr</td>
                          <td>{ev.power_factor.toFixed(3)}</td>
                          <td>{ev.conformal_ellipse_ratio.toFixed(2)}×</td>
                          <td className="fq-action-cell" style={{ textAlign: "left" }}>
                            {ev.recommended_action}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </section>
      </div>

      {/* Day-1 Cold-Start Forecaster (Chronos-2 -> 30-Day XGBoost Promotion Gate) */}
      <section className="ems-panel">
        <div className="fq-diag-head">
          <div>
            <h2>Day-1 cold-start forecaster</h2>
            <p className="ems-note">
              Sites with under 30 days of meter history run zero-shot Chronos-2; sites at 30 days or more
              qualify for site-tuned two-regime XGBoost with 2D conformal reserves.
            </p>
          </div>
          {csResult && (
            <span
              className={`fq-tag ${
                csResult.lifecycle_stage === "READY_FOR_SITE_XGBOOST" ? "is-ok" : "is-warn"
              }`}
            >
              {csResult.lifecycle_stage === "READY_FOR_SITE_XGBOOST"
                ? "Ready for site XGBoost"
                : "Cold-start zero-shot"}
            </span>
          )}
        </div>

        <form
          className="fq-cold-controls"
          onSubmit={(e) => {
            e.preventDefault();
            runColdStart();
          }}
        >
          <label>
            Available meter history
            <select value={csDays} onChange={(e) => setCsDays(Number(e.target.value))}>
              <option value={3}>3 days (Day-3 site)</option>
              <option value={7}>7 days (Week-1 site)</option>
              <option value={14}>14 days (Week-2 site)</option>
              <option value={30}>30 days (Promotion gate)</option>
              <option value={45}>45 days (Mature site)</option>
            </select>
          </label>

          <label>
            Forecast horizon
            <select value={csHorizon} onChange={(e) => setCsHorizon(Number(e.target.value))}>
              <option value={48}>12 hours (48 intervals)</option>
              <option value={96}>24 hours (96 intervals)</option>
            </select>
          </label>

          <label className="fq-check" style={{ paddingBottom: 8 }}>
            <input
              type="checkbox"
              checked={csPreferTsfm}
              onChange={(e) => setCsPreferTsfm(e.target.checked)}
            />
            Use zero-shot Chronos-2 (uncheck for fast seasonal fallback)
          </label>

          <button type="submit" className="ems-btn is-primary" disabled={csLoading}>
            <Play size={15} />
            {csLoading ? "Forecasting" : "Run cold-start forecast"}
          </button>
        </form>

        <div className={`ems-progress ${csLoading ? "is-on" : ""}`} />

        {csError && (
          <div className="ems-alert" role="alert">
            <span>{csError}</span>
            <button type="button" className="ems-btn" onClick={runColdStart}>
              <RotateCw size={14} /> Retry
            </button>
          </div>
        )}

        {csResult && coldStartOption ? (
          <div className={`ems-result ${csLoading ? "is-busy" : ""}`}>
            <dl className="ems-facts is-result">
              <div>
                <dt>Predicted P50 peak</dt>
                <dd>{csResult.summary.peak_p50_kw.toFixed(1)} kW</dd>
                <dd className="ems-note">Mean {csResult.summary.mean_p50_kw.toFixed(1)} kW</dd>
              </div>
              <div>
                <dt>Predicted S50 peak</dt>
                <dd>{csResult.summary.peak_s50_kva.toFixed(1)} kVA</dd>
                <dd className="ems-note">Apparent median demand</dd>
              </div>
              <div>
                <dt>Predicted S90 risk</dt>
                <dd>{csResult.summary.peak_s90_kva.toFixed(1)} kVA</dd>
                <dd className="ems-note">Upper 90% apparent envelope</dd>
              </div>
              <div>
                <dt>Active engine</dt>
                <dd style={{ fontSize: 16, lineHeight: 1.4 }}>{csResult.engine_used}</dd>
                <dd className="ems-note">
                  {csResult.history_days} of {csResult.promotion_threshold_days} days to promotion
                </dd>
              </div>
            </dl>
            <EChart option={coldStartOption} height="300px" />
          </div>
        ) : (
          <p className="ems-empty">
            {csLoading
              ? "Running zero-shot multivariate forecast."
              : "Choose a simulated site history length and run a cold-start forecast."}
          </p>
        )}
      </section>
    </div>
  );
}

function Split4Q({ row, max, delay }: { row: Controller4QRow; max: number; delay: number }) {
  return (
    <div
      className="ems-stack"
      style={{ width: `${(row.total_cost_usd / max) * 100}%`, animationDelay: `${delay}ms` }}
    >
      <i className="k-energy" style={{ flexGrow: Math.max(0.01, row.energy_cost_usd) }} />
      <i className="k-demand" style={{ flexGrow: Math.max(0.01, row.demand_cost_kva_usd) }} />
      <i className="k-pf" style={{ flexGrow: Math.max(0, row.pf_penalty_cost_usd) }} />
      <i className="k-wear" style={{ flexGrow: Math.max(0.01, row.degradation_cost_usd) }} />
    </div>
  );
}

function RangeControl({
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

function SegmentedInline<T extends string>({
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
  }, [value, options.length]);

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