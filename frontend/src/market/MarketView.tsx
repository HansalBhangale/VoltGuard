import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { Play, RotateCw } from "lucide-react";
import { EChart } from "../components/EChart";
import { buildPQCapabilityChart } from "../fourq/charts";
import type { MarketPVADRRequest, MarketPVADRResponse, MarketSyncPreset } from "../types";
import { buildMarketDispatchChart } from "./charts";
import "./market.css";

const money = (n: number) => `${n < 0 ? "−" : ""}$${Math.abs(Math.round(n)).toLocaleString()}`;
const signedMoney = (n: number) => `${n > 0 ? "+" : n < 0 ? "−" : ""}$${Math.abs(Math.round(n)).toLocaleString()}`;

const FILTER_LABELS: Record<
  MarketPVADRResponse["safety_filter"]["status"],
  { label: string; tone: "is-ok" | "is-warn" }
> = {
  APPROVED_FULL_BID: { label: "Approved full bid", tone: "is-ok" },
  CLAMPED_FOR_PQ_CAPABILITY: { label: "Clamped for P-Q capability", tone: "is-warn" },
  CLAMPED_FOR_SOC_DURATION: { label: "Clamped for SoC duration", tone: "is-warn" },
};

const AGENT_MODES: { id: MarketPVADRRequest["agent_mode"]; label: string }[] = [
  { id: "safe_rl", label: "Autonomous AI (Beta-PPO)" },
  { id: "manual", label: "Manual bid override" },
];

const DEFAULT_REQ: MarketPVADRRequest = {
  week_index: 2,
  pv_capacity_kw: 250,
  capacity_kwh: 500,
  s_max_kva: 250,
  spot_volatility: 1.6,
  export_feed_in_rate: 0.05,
  adr_bid_kw: 150,
  adr_payout_per_kwh: 0.9,
  adr_start_hour: 17,
  adr_end_hour: 20,
  allow_grid_export: true,
  agent_mode: "safe_rl",
};

function mergePreset(base: MarketPVADRRequest, preset: MarketSyncPreset): MarketPVADRRequest {
  const modeStr = preset.agent_mode as string | undefined;
  const agentMode: MarketPVADRRequest["agent_mode"] =
    modeStr === "manual" ? "manual" : modeStr === "safe_rl" ? "safe_rl" : base.agent_mode;

  return {
    ...base,
    week_index: preset.week_index ?? base.week_index,
    pv_capacity_kw: preset.pv_capacity_kw ?? base.pv_capacity_kw,
    spot_volatility: preset.spot_volatility ?? base.spot_volatility,
    adr_payout_per_kwh: preset.adr_payout_per_kwh ?? base.adr_payout_per_kwh,
    agent_mode: agentMode,
  };
}

export function MarketView({
  apiBase,
  externalPreset,
}: {
  apiBase: string;
  externalPreset?: MarketSyncPreset | null;
}) {
  const [req, setReq] = useState<MarketPVADRRequest>(() =>
    externalPreset ? mergePreset(DEFAULT_REQ, externalPreset) : DEFAULT_REQ
  );
  const [result, setResult] = useState<MarketPVADRResponse | null>(null);
  const [ranKey, setRanKey] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const lastPresetNonce = useRef<number | null>(externalPreset?.nonce ?? null);

  const reqKey = JSON.stringify(req);
  const stale = !!result && ranKey !== reqKey;

  const runSimulation = async (payload: MarketPVADRRequest = req) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${apiBase}/api/market/simulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        let msg = `${res.status} ${res.statusText}`;
        try {
          const b = (await res.json()) as { detail?: string };
          if (b.detail) msg = b.detail;
        } catch {
          // keep HTTP status text
        }
        throw new Error(msg);
      }
      const data = (await res.json()) as MarketPVADRResponse;
      setResult(data);
      setRanKey(JSON.stringify(payload));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Market simulation failed.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runSimulation(req);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiBase]);

  useEffect(() => {
    if (!externalPreset || externalPreset.nonce === lastPresetNonce.current) return;
    lastPresetNonce.current = externalPreset.nonce;
    const next = mergePreset(req, externalPreset);
    setReq(next);
    runSimulation(next);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalPreset]);

  const dispatchOption = useMemo(
    () => (result ? buildMarketDispatchChart(result.chart_payload) : null),
    [result]
  );

  const pqOption = useMemo(
    () =>
      result
        ? buildPQCapabilityChart(result.chart_payload.pq_circle_points, result.parameters.s_max_kva)
        : null,
    [result]
  );

  const stackItems = useMemo(() => {
    if (!result) return [];
    const s = result.revenue_stack_usd;
    return [
      { label: "Solar PV self-consumption", val: s.pv_self_consumption_usd, cls: "is-pv" },
      { label: "Monthly kVA peak shaving", val: s.kva_demand_shaving_usd, cls: "is-demand" },
      { label: "BESS spot arbitrage", val: s.bess_spot_arbitrage_usd, cls: "is-bess" },
      { label: "Power Factor penalties avoided", val: s.pf_penalty_avoided_usd, cls: "is-grid" },
      { label: "OpenADR curtailment payout", val: s.adr_net_revenue_usd, cls: "is-bess" },
      { label: "Battery cycle wear", val: s.battery_wear_cost_usd, cls: "is-wear" },
    ];
  }, [result]);

  const maxStack = Math.max(1, ...stackItems.map((i) => Math.abs(i.val)));

  return (
    <div className="ems-view mkt-root">
      <div className="ems-head">
        <h1>Autonomous solar PV, spot and ADR control</h1>
        <p>
          A Beta-PPO market agent sets OpenADR bids, pre-charge SoC targets, and peak floors from
          online-corrected forecasts, while CLARABEL enforces 4-quadrant capability and 0.90 Power Factor limits.
        </p>
      </div>

      {result && (
        <section className="ems-hero" aria-label="Market value stack summary">
          <div className="ems-hero-money">
            <p className="ems-hero-label">
              Total weekly value stacked (week {result.week_index + 1},{" "}
              {result.agent_mode === "safe_rl" ? "Beta-PPO + CLARABEL" : "manual bid"})
            </p>
            <p className="ems-hero-figure">{money(result.revenue_stack_usd.total_week_value_usd)}</p>
            <p className="ems-hero-sub">
              {result.bills.savings_pct.toFixed(1)}% below the {money(result.bills.baseline_no_pv_no_bess_usd)}{" "}
              no-PV, no-battery spot bill ({money(result.revenue_stack_usd.annualized_value_usd)} annualised).
            </p>
          </div>

          <div className="ems-cut">
            <p className="ems-hero-label">
              {result.agent_mode === "safe_rl"
                ? "Beta-PPO proposed bid vs. CLARABEL safety filter"
                : "Manual bid vs. CLARABEL safety filter"}
            </p>
            <div className="ems-cut-row">
              <span>Proposed</span>
              <div className="ems-cut-track">
                <div className="ems-cut-base" style={{ width: "100%" }} />
              </div>
              <b>{result.safety_filter.proposed_bid_kw.toFixed(1)} kW</b>
            </div>
            <div className="ems-cut-row">
              <span>Approved</span>
              <div className="ems-cut-track">
                <div
                  className="ems-cut-now"
                  style={{
                    width: `${
                      result.safety_filter.proposed_bid_kw > 0
                        ? (result.safety_filter.approved_bid_kw / result.safety_filter.proposed_bid_kw) * 100
                        : 100
                    }%`,
                  }}
                />
                {result.safety_filter.clamped_kw > 0.1 && (
                  <div
                    className="ems-cut-gone"
                    style={{
                      left: `${
                        (result.safety_filter.approved_bid_kw / result.safety_filter.proposed_bid_kw) * 100
                      }%`,
                      width: `${
                        (result.safety_filter.clamped_kw / result.safety_filter.proposed_bid_kw) * 100
                      }%`,
                    }}
                  />
                )}
              </div>
              <b>{result.safety_filter.approved_bid_kw.toFixed(1)} kW</b>
            </div>
            <p className="ems-cut-total">
              <strong>{result.adr_performance.compliance_pct.toFixed(1)}%</strong> verified event delivery ·{" "}
              {money(result.adr_performance.net_revenue_usd)} net payout
            </p>
          </div>
        </section>
      )}

      <div className="ems-split">
        <form
          className="ems-panel ems-form"
          onSubmit={(e) => {
            e.preventDefault();
            runSimulation(req);
          }}
        >
          <h2>Control mode and scenario</h2>

          <div>
            <MarketSegmented
              label="Market agent mode"
              options={AGENT_MODES}
              value={req.agent_mode}
              onChange={(mode) => {
                const next = { ...req, agent_mode: mode };
                setReq(next);
                runSimulation(next);
              }}
            />
            <p className="ems-note" style={{ marginTop: 6 }}>
              {req.agent_mode === "safe_rl"
                ? "Beta-PPO sets ADR bid, pre-charge SoC target, and peak floor automatically from forecasts."
                : "Manual override fixes the proposed ADR bid so you can stress-test the CLARABEL clamp."}
            </p>
          </div>

          <div className="ems-presets">
            <button
              type="button"
              className="ems-btn"
              onClick={() => {
                const next: MarketPVADRRequest = {
                  ...DEFAULT_REQ,
                  agent_mode: "safe_rl",
                  pv_capacity_kw: 300,
                  spot_volatility: 2.2,
                  adr_payout_per_kwh: 1.15,
                };
                setReq(next);
                runSimulation(next);
              }}
            >
              High volatility (AI)
            </button>
            <button
              type="button"
              className="ems-btn"
              onClick={() => {
                const next: MarketPVADRRequest = {
                  ...DEFAULT_REQ,
                  agent_mode: "manual",
                  adr_bid_kw: 245,
                  s_max_kva: 250,
                  capacity_kwh: 500,
                };
                setReq(next);
                runSimulation(next);
              }}
            >
              Unsafe 245 kW bid
            </button>
            <button
              type="button"
              className="ems-btn"
              onClick={() => {
                setReq(DEFAULT_REQ);
                runSimulation(DEFAULT_REQ);
              }}
            >
              Reset defaults
            </button>
          </div>

          <MarketSlider
            label="Rooftop Solar PV"
            value={req.pv_capacity_kw}
            min={0}
            max={600}
            step={25}
            unit="kW"
            onChange={(v) => setReq({ ...req, pv_capacity_kw: v })}
          />

          {req.agent_mode === "manual" && (
            <MarketSlider
              label="Manual proposed ADR bid"
              value={req.adr_bid_kw}
              min={0}
              max={300}
              step={10}
              unit="kW"
              onChange={(v) => setReq({ ...req, adr_bid_kw: v })}
            />
          )}

          <MarketSlider
            label="ADR payout rate"
            value={req.adr_payout_per_kwh}
            min={0.2}
            max={2.0}
            step={0.05}
            unit="$/kWh"
            onChange={(v) => setReq({ ...req, adr_payout_per_kwh: Number(v.toFixed(2)) })}
          />
          <MarketSlider
            label="Spot price volatility"
            value={req.spot_volatility}
            min={1.0}
            max={2.8}
            step={0.1}
            unit="×"
            onChange={(v) => setReq({ ...req, spot_volatility: Number(v.toFixed(1)) })}
          />
          <MarketSlider
            label="Battery capacity"
            value={req.capacity_kwh}
            min={250}
            max={1000}
            step={50}
            unit="kWh"
            onChange={(v) => setReq({ ...req, capacity_kwh: v })}
          />
          <MarketSlider
            label="Inverter rating (S_max)"
            value={req.s_max_kva}
            min={150}
            max={400}
            step={25}
            unit="kVA"
            onChange={(v) => setReq({ ...req, s_max_kva: v })}
          />

          <div className="ems-selects">
            <label>
              Holdout week
              <select
                value={req.week_index}
                onChange={(e) => setReq({ ...req, week_index: Number(e.target.value) })}
              >
                {Array.from({ length: 9 }, (_, i) => (
                  <option key={i} value={i}>Week {i + 1}</option>
                ))}
              </select>
            </label>
            <label>
              ADR event window
              <select
                value={`${req.adr_start_hour}-${req.adr_end_hour}`}
                onChange={(e) => {
                  const [s, en] = e.target.value.split("-").map(Number);
                  setReq({ ...req, adr_start_hour: s, adr_end_hour: en });
                }}
              >
                <option value="17-20">17:00 to 20:00</option>
                <option value="18-21">18:00 to 21:00</option>
                <option value="14-17">14:00 to 17:00</option>
              </select>
            </label>
          </div>

          <label className="fq-check">
            <input
              type="checkbox"
              checked={req.allow_grid_export}
              onChange={(e) => setReq({ ...req, allow_grid_export: e.target.checked })}
            />
            Allow surplus PV export at ${req.export_feed_in_rate.toFixed(2)}/kWh
          </label>

          <button type="submit" className="ems-btn is-primary" disabled={loading}>
            <Play size={15} />
            {loading
              ? "Running agent & CLARABEL"
              : req.agent_mode === "safe_rl"
                ? "Run autonomous Safe-RL"
                : "Run manual market dispatch"}
          </button>
        </form>

        <div className="ems-results" aria-live="polite">
          <div className={`ems-progress ${loading ? "is-on" : ""}`} />
          {error && (
            <div className="ems-alert" role="alert">
              <span>{error}</span>
              <button type="button" className="ems-btn" onClick={() => runSimulation(req)}>
                <RotateCw size={14} /> Retry
              </button>
            </div>
          )}

          {result ? (
            <div className={`ems-result ${stale || loading ? "is-busy" : ""}`}>
              {stale && <p className="ems-stale">Settings changed. Run again to update these results.</p>}

              {/* Autonomous AI Policy Strip */}
              <dl className="ems-facts is-result" aria-label="Autonomous AI policy metrics">
                <div>
                  <dt>AI chosen ADR bid</dt>
                  <dd>{result.agent_decision.proposed_adr_bid_kw.toFixed(1)} kW</dd>
                  <dd className="ems-note">
                    {result.agent_decision.active_in_dispatch
                      ? `Active · ${result.agent_decision.confidence_pct.toFixed(0)}% policy confidence`
                      : `Shadowed by manual ${result.safety_filter.proposed_bid_kw.toFixed(1)} kW bid`}
                  </dd>
                </div>
                <div>
                  <dt>Pre-charge SoC target</dt>
                  <dd>{Math.round(result.agent_decision.pre_charge_soc_target * 100)}%</dd>
                  <dd className="ems-note">
                    Peak floor multiplier {result.agent_decision.peak_cap_mult.toFixed(2)}×
                  </dd>
                </div>
                <div>
                  <dt>Lift vs. static MPC</dt>
                  <dd>{signedMoney(result.agent_decision.profit_lift_vs_static_mpc_usd)}</dd>
                  <dd className="ems-note">
                    {signedMoney(result.agent_decision.profit_lift_vs_unshielded_rl_usd)} vs. unshielded RL
                  </dd>
                </div>
                <div>
                  <dt>Spot forecast error cut</dt>
                  <dd>{result.forecast_accuracy.spot_error_reduction_pct.toFixed(1)}%</dd>
                  <dd className="ems-note">
                    {result.forecast_accuracy.raw_spot_wmape_pct.toFixed(1)}% raw to{" "}
                    {result.forecast_accuracy.corrected_spot_wmape_pct.toFixed(1)}% online wMAPE
                  </dd>
                </div>
              </dl>

              {/* 3-Way AI Benchmark Table */}
              <section className="ems-panel">
                <div className="mkt-filter-head">
                  <div>
                    <h2>Three-way AI strategy benchmark</h2>
                    <p className="ems-note">
                      Same week, noisy PV and spot forecasts. Unshielded RL shows why the CLARABEL 4-quadrant shield is required.
                    </p>
                  </div>
                  <span className="fq-tag is-ok">
                    {result.agent_decision.algorithm.split(" ")[0]} · {result.agent_decision.episodes_trained} eps
                  </span>
                </div>

                {result.ai_benchmark.length === 0 ? (
                  <p className="ems-empty">No benchmark rows returned.</p>
                ) : (
                  <div className="ems-scroll">
                    <table className="is-numeric fq-table">
                      <thead>
                        <tr>
                          <th>Strategy</th>
                          <th>Weekly value</th>
                          <th>Peak kVA</th>
                          <th>PF &lt; 0.90</th>
                          <th>ADR delivery</th>
                          <th>ADR net</th>
                          <th>4Q circle</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.ai_benchmark.map((row, idx) => (
                          <tr key={row.strategy} className={idx === 0 ? "is-selected" : ""}>
                            <td>{row.strategy}</td>
                            <td><b>{money(row.weekly_value_usd)}</b></td>
                            <td>{row.peak_kva.toFixed(1)} kVA</td>
                            <td className={row.pf_violation_pct === 0 ? "fq-ok" : "is-peak"}>
                              {row.pf_violation_pct.toFixed(2)}%
                            </td>
                            <td>{row.adr_compliance_pct.toFixed(1)}%</td>
                            <td>{money(row.adr_net_revenue_usd)}</td>
                            <td className={row.circle_compliant ? "fq-ok" : "is-peak"}>
                              {row.circle_compliant ? "Pass" : "Violated"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>

              {/* CLARABEL Hard Physics Safety Filter Audit */}
              <div
                className={`mkt-filter-box ${
                  result.safety_filter.clamped_kw > 0 ? "is-clamped" : ""
                }`}
              >
                <div className="mkt-filter-head">
                  <h2>CLARABEL ADR safety filter</h2>
                  <span className={`fq-tag ${FILTER_LABELS[result.safety_filter.status].tone}`}>
                    {FILTER_LABELS[result.safety_filter.status].label}
                  </span>
                </div>
                <p>{result.safety_filter.reason}</p>
                <div className="fq-meta-strip">
                  <span>Event: <strong>{result.parameters.adr_event_window}</strong></span>
                  <span>P-Q headroom: <strong>{result.safety_filter.pq_headroom_kw.toFixed(1)} kW</strong></span>
                  <span>SoC limit: <strong>{result.safety_filter.soc_duration_limit_kw.toFixed(1)} kW</strong></span>
                  <span>
                    Max inverter S:{" "}
                    <strong>
                      {result.physics_verification.max_inverter_s_kva.toFixed(1)} / {result.parameters.s_max_kva} kVA
                    </strong>
                  </span>
                </div>
              </div>

              {/* 5-Stream Revenue Stack */}
              <section className="ems-panel">
                <h2>Weekly value stack</h2>
                <p className="ems-note">
                  Solved in {result.solve_time_ms.toFixed(0)} ms · PV generated{" "}
                  {result.physics_verification.pv_generation_kwh.toLocaleString()} kWh (online PV wMAPE{" "}
                  {result.forecast_accuracy.corrected_pv_wmape_pct.toFixed(1)}%) · PF below 0.90:{" "}
                  {result.physics_verification.optimized_pf_violation_pct.toFixed(2)}%.
                </p>

                <div className="mkt-stack-rows">
                  {stackItems.map((item) => (
                    <div key={item.label} className="mkt-stack-row">
                      <span>{item.label}</span>
                      <div className="mkt-bar-track">
                        <div
                          className={`mkt-bar-fill ${item.cls}`}
                          style={{ width: `${(Math.abs(item.val) / maxStack) * 100}%` }}
                        />
                      </div>
                      <b>{money(item.val)}</b>
                    </div>
                  ))}
                  <div className="mkt-stack-row mkt-row-total">
                    <span>Net weekly value</span>
                    <span className="ems-note">
                      Peak cut from {result.bills.baseline_peak_kva.toFixed(1)} to{" "}
                      {result.bills.optimized_peak_kva.toFixed(1)} kVA
                    </span>
                    <b>{money(result.revenue_stack_usd.total_week_value_usd)}</b>
                  </div>
                </div>
              </section>
            </div>
          ) : (
            <div className="ems-placeholder">
              <h2>{loading ? "Running Beta-PPO and CLARABEL" : "No market run yet"}</h2>
              <p>Configure Solar PV, spot volatility, and OpenADR parameters, then run the agent.</p>
            </div>
          )}
        </div>
      </div>

      {/* Market Dispatch + Verified P-Q Circle */}
      {result && dispatchOption && pqOption && (
        <div className="mkt-sub-charts">
          <section className="ems-panel">
            <h2>Grid load, solar PV and spot prices</h2>
            <p className="ems-note">
              Shaded band marks the active OpenADR event ({result.parameters.adr_event_window}).
            </p>
            <EChart option={dispatchOption} height="360px" />
          </section>

          <section className="ems-panel">
            <h2>Verified capability circle</h2>
            <p className="ems-note">
              All market dispatch points stay inside {result.parameters.s_max_kva} kVA.
            </p>
            <EChart option={pqOption} height="360px" />
          </section>
        </div>
      )}
    </div>
  );
}

function MarketSlider({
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

function MarketSegmented<T extends string>({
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