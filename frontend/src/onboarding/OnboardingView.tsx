import { useMemo, useState } from "react";
import type { CSSProperties, DragEvent } from "react";
import { Download, FileText, Play, RotateCw, Upload } from "lucide-react";
import { EChart } from "../components/EChart";
import {
  buildApparentPowerChart,
  buildPowerFactorChart,
  buildPQCapabilityChart,
} from "../fourq/charts";
import type {
  BYODPlantAnalysisResponse,
  CompiledPlantSpec,
  OnboardingSampleResponse,
} from "../types";
import "./onboarding.css";

const SHIFT_ACTION_LABELS: Record<string, string> = {
  protected_melt_window: "Protected melt window",
  shiftable_to_off_peak: "Shiftable to off-peak",
  maintenance_shutdown: "Maintenance window",
};

const SAFETY_MODE_META: Record<
  BYODPlantAnalysisResponse["watchdog"]["dispatch_safety_mode"],
  { label: string; tone: "is-ok" | "is-warn" | "is-crit" }
> = {
  NORMAL_4Q_SOCP: { label: "Normal 4Q SOCP", tone: "is-ok" },
  CONSERVATIVE_RESERVE_GUARD: { label: "Conservative reserve guard", tone: "is-warn" },
  SAFE_PASSIVE_FALLBACK: { label: "Safe passive fallback", tone: "is-crit" },
};

const fmtMoney = (n: number, sym: string) =>
  `${n < 0 ? "−" : ""}${sym}${Math.abs(Math.round(n)).toLocaleString()}`;

export function OnboardingView({ apiBase }: { apiBase: string }) {
  // Step 1: Utility bill PDF / text + shift notes compiler state
  const [plantName, setPlantName] = useState("Apex Precision Foundry (Furnace Bay 2)");
  const [billText, setBillText] = useState("");
  const [shiftNotes, setShiftNotes] = useState("");
  const [provider, setProvider] = useState<"auto" | "gemini" | "ollama" | "regex">("auto");
  const [billPdf, setBillPdf] = useState<File | null>(null);
  const [pdfDragOver, setPdfDragOver] = useState(false);

  const [spec, setSpec] = useState<CompiledPlantSpec | null>(null);
  const [compiling, setCompiling] = useState(false);
  const [compileError, setCompileError] = useState<string | null>(null);

  // Step 2: BYOD CSV ingestion & CLARABEL 4Q-SOCP sizing sweep state
  const [meterCsv, setMeterCsv] = useState<File | null>(null);
  const [csvDragOver, setCsvDragOver] = useState(false);
  const [useSampleCsv, setUseSampleCsv] = useState(true);
  const [sampleDays, setSampleDays] = useState(14);
  const [capexPerKwh, setCapexPerKwh] = useState(320);
  const [maxPayback, setMaxPayback] = useState(4.0);

  const [analysis, setAnalysis] = useState<BYODPlantAnalysisResponse | null>(null);
  const [ranKey, setRanKey] = useState("");
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);

  const currentRunKey = useMemo(
    () =>
      JSON.stringify([
        spec,
        meterCsv?.name ?? null,
        meterCsv?.size ?? null,
        useSampleCsv,
        sampleDays,
        capexPerKwh,
        maxPayback,
      ]),
    [spec, meterCsv, useSampleCsv, sampleDays, capexPerKwh, maxPayback]
  );
  const isStale = !!analysis && ranKey !== currentRunKey;

  const loadSampleBill = async () => {
    setCompileError(null);
    try {
      const res = await fetch(`${apiBase}/api/onboarding/sample`);
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      const data = (await res.json()) as OnboardingSampleResponse;
      setPlantName(data.plant_name);
      setBillText(data.bill_text);
      setShiftNotes(data.shift_notes);
      setBillPdf(null);
    } catch (err) {
      setCompileError(err instanceof Error ? err.message : "Couldn’t load sample utility bill.");
    }
  };

  const compileBill = async () => {
    setCompiling(true);
    setCompileError(null);
    try {
      const fd = new FormData();
      fd.append("plant_name", plantName);
      fd.append("bill_text", billText);
      fd.append("shift_notes", shiftNotes);
      fd.append("provider", provider);
      if (billPdf) fd.append("bill_pdf", billPdf);

      const res = await fetch(`${apiBase}/api/onboarding/compile-tariff`, {
        method: "POST",
        body: fd,
      });
      if (!res.ok) {
        let detail = `${res.status} ${res.statusText}`;
        try {
          const b = (await res.json()) as { detail?: string };
          if (b.detail) detail = b.detail;
        } catch {
          // keep status text
        }
        throw new Error(detail);
      }
      const compiled = (await res.json()) as CompiledPlantSpec;
      setSpec(compiled);
      setPlantName(compiled.plant_name);
    } catch (err) {
      setCompileError(err instanceof Error ? err.message : "Tariff compilation failed.");
    } finally {
      setCompiling(false);
    }
  };

  const runAnalysis = async () => {
    if (!spec) return;
    if (!meterCsv && !useSampleCsv) {
      setAnalyzeError("Upload a 15-minute AMR CSV file or enable the 14-day sample factory CSV.");
      return;
    }

    setAnalyzing(true);
    setAnalyzeError(null);
    try {
      const fd = new FormData();
      fd.append("compiled_spec_json", JSON.stringify(spec));
      fd.append("capex_per_kwh", String(capexPerKwh));
      fd.append("max_payback_years", String(maxPayback));
      fd.append("use_sample_csv", String(!meterCsv && useSampleCsv));
      fd.append("sample_days", String(sampleDays));
      if (meterCsv) fd.append("meter_csv", meterCsv);

      const res = await fetch(`${apiBase}/api/onboarding/analyze-plant`, {
        method: "POST",
        body: fd,
      });
      if (!res.ok) {
        let detail = `${res.status} ${res.statusText}`;
        try {
          const b = (await res.json()) as { detail?: string };
          if (b.detail) detail = b.detail;
        } catch {
          // keep status text
        }
        throw new Error(detail);
      }
      const data = (await res.json()) as BYODPlantAnalysisResponse;
      setAnalysis(data);
      setRanKey(currentRunKey);
    } catch (err) {
      setAnalyzeError(err instanceof Error ? err.message : "Plant sizing analysis failed.");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleDrop = (
    e: DragEvent<HTMLLabelElement>,
    kind: "pdf" | "csv"
  ) => {
    e.preventDefault();
    if (kind === "pdf") setPdfDragOver(false);
    else setCsvDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    if (kind === "pdf") {
      setBillPdf(file);
    } else {
      setMeterCsv(file);
      setUseSampleCsv(false);
    }
  };

  const updateTariffField = <K extends keyof CompiledPlantSpec["tariff"]>(
    key: K,
    value: CompiledPlantSpec["tariff"][K]
  ) => {
    if (!spec) return;
    setSpec({
      ...spec,
      tariff: {
        ...spec.tariff,
        [key]: value,
      },
    });
  };

  const pqOption = useMemo(
    () =>
      analysis
        ? buildPQCapabilityChart(
            analysis.chart_payload.pq_circle_points,
            analysis.chart_payload.s_max_kva
          )
        : null,
    [analysis]
  );

  const pfOption = useMemo(
    () =>
      analysis
        ? buildPowerFactorChart(
            analysis.chart_payload.timestamps,
            analysis.chart_payload.baseline_pf,
            analysis.chart_payload.optimized_pf,
            `${analysis.recommended_bess.capacity_kwh} kWh / ${analysis.recommended_bess.s_max_kva} kVA`
          )
        : null,
    [analysis]
  );

  const apparentOption = useMemo(
    () =>
      analysis
        ? buildApparentPowerChart(
            analysis.chart_payload.timestamps,
            analysis.chart_payload.baseline_s_kva,
            analysis.chart_payload.optimized_s_kva,
            analysis.chart_payload.soc_pct,
            `${analysis.recommended_bess.capacity_kwh} kWh / ${analysis.recommended_bess.s_max_kva} kVA`
          )
        : null,
    [analysis]
  );

  const cur = analysis?.compiled_spec.tariff.currency_symbol ?? spec?.tariff.currency_symbol ?? "$";
  const basis = analysis?.compiled_spec.tariff.billing_basis ?? spec?.tariff.billing_basis ?? "kVA";
  const rec = analysis?.recommended_bess;

  return (
    <div className="ems-view onb-root">
      <div className="ems-head">
        <h1>Onboard any industrial plant</h1>
        <p>
          Upload a utility bill PDF and 15-minute meter CSV to compile tariffs, audit power quality,
          run a four-size CLARABEL 4-quadrant sizing sweep, and export a CFO feasibility PDF.
        </p>
      </div>

      {/* Two-step BYOD intake workspace */}
      <div className="onb-grid">
        {/* Step 1: Utility Bill & Shift Compiler */}
        <form
          className="ems-panel ems-form"
          onSubmit={(e) => {
            e.preventDefault();
            compileBill();
          }}
        >
          <div className="onb-section-head">
            <div>
              <h2>1. Utility bill and shift compiler</h2>
              <p className="ems-note">
                Extracts kVA demand charges, ToU windows, PF surcharges, and melt shift rules.
              </p>
            </div>
            <button type="button" className="ems-btn" onClick={loadSampleBill}>
              Load sample bill
            </button>
          </div>

          <label className="onb-field">
            <span>Plant name</span>
            <input
              type="text"
              value={plantName}
              onChange={(e) => setPlantName(e.target.value)}
              placeholder="e.g. Apex Precision Foundry"
            />
          </label>

          <label
            className={`onb-dropzone ${pdfDragOver ? "is-over" : ""} ${billPdf ? "has-file" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setPdfDragOver(true);
            }}
            onDragLeave={() => setPdfDragOver(false)}
            onDrop={(e) => handleDrop(e, "pdf")}
          >
            <input
              type="file"
              accept=".pdf,application/pdf"
              onChange={(e) => setBillPdf(e.target.files?.[0] ?? null)}
            />
            <div className="onb-drop-head">
              <FileText size={15} />
              <span>{billPdf ? billPdf.name : "Drop utility bill PDF or click to browse"}</span>
            </div>
            <span className="ems-note">
              {billPdf
                ? `${Math.max(1, Math.round(billPdf.size / 1024))} KB attached — click to replace`
                : "Optional if pasting tariff clauses below"}
            </span>
          </label>

          <label className="onb-field">
            <span>Utility tariff text (optional if PDF uploaded)</span>
            <textarea
              value={billText}
              onChange={(e) => setBillText(e.target.value)}
              placeholder="Paste demand charge ($/kVA), on-peak / mid-peak / off-peak rates, and Power Factor penalty clauses..."
            />
          </label>

          <label className="onb-field">
            <span>Operator shift notes</span>
            <textarea
              style={{ minHeight: 68 }}
              value={shiftNotes}
              onChange={(e) => setShiftNotes(e.target.value)}
              placeholder="e.g. Primary arc furnace runs 09:00 to 16:00 (protected). Heat-treatment 17:00 to 20:00 can shift to off-peak."
            />
          </label>

          <div className="onb-inline-row">
            <label className="onb-field">
              <span>Compiler engine</span>
              <select
                value={provider}
                onChange={(e) => setProvider(e.target.value as "auto" | "gemini" | "ollama" | "regex")}
              >
                <option value="auto">Auto (LLM + regex fallback)</option>
                <option value="gemini">Gemini API</option>
                <option value="ollama">Local Ollama</option>
                <option value="regex">Deterministic parser only</option>
              </select>
            </label>
            <div style={{ display: "flex", alignItems: "flex-end" }}>
              <button
                type="submit"
                className="ems-btn is-primary"
                style={{ width: "100%" }}
                disabled={compiling}
              >
                <Play size={15} />
                {compiling ? "Compiling tariff" : "Compile tariff"}
              </button>
            </div>
          </div>

          {compileError && (
            <div className="ems-alert" role="alert" style={{ marginBottom: 0 }}>
              <span>{compileError}</span>
              <button type="button" className="ems-btn" onClick={compileBill}>
                <RotateCw size={14} /> Retry
              </button>
            </div>
          )}
        </form>

        {/* Step 2: Verified Tariff Review + BYOD CSV Upload & CLARABEL Sizing */}
        <div className="ems-panel ems-form">
          <div className="onb-section-head">
            <div>
              <h2>2. Verify tariff and upload 15-minute meter CSV</h2>
              <p className="ems-note">
                Inspect or adjust compiled rates, attach plant AMR data, and solve four BESS sizes.
              </p>
            </div>
            {spec && (
              <span className="fq-tag is-ok">
                {spec.compiler_engine} · {spec.confidence_pct.toFixed(0)}% confidence
              </span>
            )}
          </div>

          {!spec ? (
            <div className="ems-placeholder" style={{ minHeight: 280 }}>
              <h2>No compiled tariff yet</h2>
              <p>
                Click <strong>Load sample bill</strong> and <strong>Compile tariff</strong> on the left
                (or drop your own utility PDF) to populate verified billing parameters.
              </p>
            </div>
          ) : (
            <>
              <div className="onb-spec-grid">
                <label className="onb-field">
                  <span>Billing basis</span>
                  <select
                    value={spec.tariff.billing_basis}
                    onChange={(e) => updateTariffField("billing_basis", e.target.value as "kVA" | "kW")}
                  >
                    <option value="kVA">Apparent power (kVA)</option>
                    <option value="kW">Active power (kW)</option>
                  </select>
                </label>
                <label className="onb-field">
                  <span>Demand charge ({spec.tariff.currency_symbol}/{spec.tariff.billing_basis})</span>
                  <input
                    type="number"
                    step="0.5"
                    min="0"
                    value={spec.tariff.demand_charge_per_kva}
                    onChange={(e) =>
                      updateTariffField("demand_charge_per_kva", Number(e.target.value) || 0)
                    }
                  />
                </label>
                <label className="onb-field">
                  <span>PF limit / surcharge</span>
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    value={spec.tariff.pf_penalty_per_kvarh}
                    onChange={(e) =>
                      updateTariffField("pf_penalty_per_kvarh", Number(e.target.value) || 0)
                    }
                  />
                </label>
                <label className="onb-field">
                  <span>On-peak ({spec.tariff.currency_symbol}/kWh)</span>
                  <input
                    type="number"
                    step="0.01"
                    min="0.01"
                    value={spec.tariff.on_peak_rate}
                    onChange={(e) => updateTariffField("on_peak_rate", Number(e.target.value) || 0.01)}
                  />
                </label>
                <label className="onb-field">
                  <span>Mid-peak ({spec.tariff.currency_symbol}/kWh)</span>
                  <input
                    type="number"
                    step="0.01"
                    min="0.01"
                    value={spec.tariff.mid_peak_rate}
                    onChange={(e) => updateTariffField("mid_peak_rate", Number(e.target.value) || 0.01)}
                  />
                </label>
                <label className="onb-field">
                  <span>Off-peak ({spec.tariff.currency_symbol}/kWh)</span>
                  <input
                    type="number"
                    step="0.01"
                    min="0.01"
                    value={spec.tariff.off_peak_rate}
                    onChange={(e) => updateTariffField("off_peak_rate", Number(e.target.value) || 0.01)}
                  />
                </label>
              </div>

              {spec.extracted_clauses.length > 0 && (
                <div>
                  <span className="ems-note">Extracted clauses ({spec.tariff.utility_name}):</span>
                  <ul className="onb-clauses">
                    {spec.extracted_clauses.map((cl, idx) => (
                      <li key={idx}>{cl}</li>
                    ))}
                  </ul>
                </div>
              )}

              {spec.shift_constraints.length > 0 && (
                <div className="onb-shifts">
                  {spec.shift_constraints.map((sc, idx) => (
                    <div key={idx} className="onb-shift-item">
                      <span>
                        <strong>
                          {String(sc.start_hour).padStart(2, "0")}:00 to{" "}
                          {String(sc.end_hour).padStart(2, "0")}:00
                        </strong>{" "}
                        — {sc.notes}
                      </span>
                      <span
                        className={`fq-tag ${
                          sc.action === "shiftable_to_off_peak" ? "is-ok" : ""
                        }`}
                      >
                        {SHIFT_ACTION_LABELS[sc.action] ?? sc.action}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              {spec.warnings.length > 0 && (
                <div className="onb-warn-box">{spec.warnings.join(" ")}</div>
              )}

              {/* Meter CSV dropzone */}
              <h3>15-minute meter data (CSV)</h3>
              <label
                className={`onb-dropzone ${csvDragOver ? "is-over" : ""} ${meterCsv ? "has-file" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setCsvDragOver(true);
                }}
                onDragLeave={() => setCsvDragOver(false)}
                onDrop={(e) => handleDrop(e, "csv")}
              >
                <input
                  type="file"
                  accept=".csv,text/csv"
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    setMeterCsv(f);
                    if (f) setUseSampleCsv(false);
                  }}
                />
                <div className="onb-drop-head">
                  <Upload size={15} />
                  <span>
                    {meterCsv
                      ? meterCsv.name
                      : "Drop factory 15-minute AMR CSV (kW / kWh, kVAr or PF)"}
                  </span>
                </div>
                <span className="ems-note">
                  {meterCsv
                    ? `${Math.max(1, Math.round(meterCsv.size / 1024))} KB ready — auto-maps kWh, kVArh, and PF columns`
                    : "Or leave empty and run with the built-in sample factory CSV below"}
                </span>
              </label>

              <div className="onb-actions">
                <label className="fq-check">
                  <input
                    type="checkbox"
                    checked={!meterCsv && useSampleCsv}
                    onChange={(e) => {
                      setUseSampleCsv(e.target.checked);
                      if (e.target.checked) setMeterCsv(null);
                    }}
                  />
                  Use built-in {sampleDays}-day sample factory CSV
                </label>

                <a
                  className="ems-btn"
                  href={`${apiBase}/api/onboarding/sample-csv?days=${sampleDays}`}
                  download
                  style={{ textDecoration: "none", marginLeft: "auto" }}
                >
                  <Download size={14} /> Download sample CSV
                </a>
              </div>

              <div className="onb-spec-grid">
                <RangeControl
                  label="Installed CapEx"
                  value={capexPerKwh}
                  min={220}
                  max={550}
                  step={10}
                  unit={`${spec.tariff.currency_symbol}/kWh`}
                  onChange={setCapexPerKwh}
                />
                <RangeControl
                  label="Payback target"
                  value={maxPayback}
                  min={2.0}
                  max={8.0}
                  step={0.5}
                  unit="yrs"
                  onChange={setMaxPayback}
                />
                <label className="onb-field">
                  <span>Sample history length</span>
                  <select
                    value={sampleDays}
                    disabled={!!meterCsv}
                    onChange={(e) => setSampleDays(Number(e.target.value))}
                  >
                    <option value={7}>7 days (Cold-start TSFM)</option>
                    <option value={14}>14 days (Cold-start TSFM)</option>
                    <option value={35}>35 days (Site XGBoost ready)</option>
                  </select>
                </label>
              </div>

              <button
                type="button"
                className="ems-btn is-primary"
                disabled={analyzing}
                onClick={runAnalysis}
              >
                <Play size={15} />
                {analyzing ? "Solving 4-size CLARABEL sweep" : "Run 4-quadrant sizing and audit"}
              </button>

              {analyzeError && (
                <div className="ems-alert" role="alert" style={{ marginBottom: 0 }}>
                  <span>{analyzeError}</span>
                  <button type="button" className="ems-btn" onClick={runAnalysis}>
                    <RotateCw size={14} /> Retry
                  </button>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      <div className={`ems-progress ${analyzing ? "is-on" : ""}`} />

      {/* Step 3: Live Sizing Recommendation, SCADA Audit, Charts & CFO PDF Export */}
      {analysis && rec && (
        <div className={`ems-result ${isStale || analyzing ? "is-busy" : ""}`} aria-live="polite">
          {isStale && (
            <p className="ems-stale">
              Tariff, CapEx, or CSV inputs changed. Run the sizing sweep again to refresh results.
            </p>
          )}

          {/* Hero Recommendation + Peak Cut */}
          <section className="ems-hero" aria-label="Recommended battery configuration">
            <div className="ems-hero-money">
              <p className="ems-hero-label">
                Recommended for {analysis.plant_name}: {rec.capacity_kwh} kWh / {rec.s_max_kva} kVA
              </p>
              <p className="ems-hero-figure">
                {fmtMoney(rec.expected_annual_savings_usd, cur)}
              </p>
              <p className="ems-hero-sub">
                Expected annual savings (discounted to{" "}
                {analysis.assumptions.realized_capture_ratio_pct.toFixed(1)}% verified real-time capture).
                CapEx {fmtMoney(rec.capex_usd, cur)} ·{" "}
                {rec.simple_payback_years !== null
                  ? `${rec.simple_payback_years.toFixed(2)} year simple payback.`
                  : "Payback above horizon."}
              </p>
            </div>

            <div className="ems-cut">
              <p className="ems-hero-label">Peak {basis} drawn from the utility meter</p>
              <div className="ems-cut-row">
                <span>No battery</span>
                <div className="ems-cut-track">
                  <div className="ems-cut-base" style={{ width: "100%" }} />
                </div>
                <b>
                  {rec.baseline_peak.toFixed(1)} {basis}
                </b>
              </div>
              <div className="ems-cut-row">
                <span>Recommended</span>
                <div className="ems-cut-track">
                  <div
                    className="ems-cut-now"
                    style={{
                      width: `${(rec.optimized_peak / Math.max(rec.baseline_peak, 1)) * 100}%`,
                    }}
                  />
                  <div
                    className="ems-cut-gone"
                    style={{
                      left: `${(rec.optimized_peak / Math.max(rec.baseline_peak, 1)) * 100}%`,
                      width: `${(Math.max(0, rec.peak_cut) / Math.max(rec.baseline_peak, 1)) * 100}%`,
                    }}
                  />
                </div>
                <b>
                  {rec.optimized_peak.toFixed(1)} {basis}
                </b>
              </div>
              <p className="ems-cut-total">
                <strong>
                  {rec.peak_cut.toFixed(1)} {basis}
                </strong>{" "}
                cut from the billed peak · PF &lt;{" "}
                {analysis.compiled_spec.tariff.pf_penalty_threshold.toFixed(2)} reduced from{" "}
                {rec.baseline_pf_violation_pct.toFixed(1)}% to{" "}
                {rec.optimized_pf_violation_pct.toFixed(2)}%
              </p>
            </div>
          </section>

          {/* Ruled 4-Fact Governance & Ingestion Strip */}
          <dl className="ems-facts">
            <div>
              <dt>Uploaded meter history</dt>
              <dd>{analysis.data_audit.history_days} days</dd>
              <dd className="ems-note">
                {analysis.data_audit.intervals.toLocaleString()} intervals · peak{" "}
                {analysis.data_audit.peak_plant_kva.toFixed(1)} kVA
              </dd>
            </div>
            <div>
              <dt>Forecaster lifecycle</dt>
              <dd style={{ fontSize: 18, lineHeight: 1.45 }}>
                {analysis.data_audit.lifecycle_stage === "READY_FOR_SITE_XGBOOST"
                  ? "Site XGBoost ready"
                  : "Cold-start Chronos-2"}
              </dd>
              <dd className="ems-note">
                {analysis.data_audit.history_days} of {analysis.data_audit.promotion_threshold_days}{" "}
                days to promotion
              </dd>
            </div>
            <div>
              <dt>SCADA PQ watchdog</dt>
              <dd style={{ fontSize: 18, lineHeight: 1.45 }}>
                {SAFETY_MODE_META[analysis.watchdog.dispatch_safety_mode].label}
              </dd>
              <dd className="ems-note">Solved in {analysis.solve_time_ms.toFixed(0)} ms</dd>
            </div>
            <div>
              <dt>CFO feasibility report</dt>
              <dd style={{ paddingTop: 4 }}>
                <a
                  className="ems-btn is-primary"
                  href={`${apiBase}/api/onboarding/report/${analysis.report_id}`}
                  download
                  style={{ textDecoration: "none" }}
                >
                  <Download size={14} /> Download CFO PDF
                </a>
              </dd>
              <dd className="ems-note">Includes tariff audit &amp; 4-size sweep</dd>
            </div>
          </dl>

          {/* 4-Configuration CLARABEL Sizing Sweep Table */}
          <section className="ems-panel">
            <div className="onb-section-head">
              <div>
                <h2>Four-size CLARABEL 4-quadrant sizing sweep</h2>
                <p className="ems-note">
                  Analyzed peak window: {analysis.data_audit.window_start} to{" "}
                  {analysis.data_audit.window_end}. Highlighted row maximizes expected savings within
                  your {analysis.assumptions.max_payback_years}-year payback target.
                </p>
              </div>
              <span
                className={`fq-tag ${SAFETY_MODE_META[analysis.watchdog.dispatch_safety_mode].tone}`}
              >
                {SAFETY_MODE_META[analysis.watchdog.dispatch_safety_mode].label}
              </span>
            </div>

            <div className="ems-scroll">
              <table className="is-numeric fq-table">
                <thead>
                  <tr>
                    <th>Battery / inverter</th>
                    <th>CapEx</th>
                    <th>Final peak</th>
                    <th>Peak cut</th>
                    <th>PF violations</th>
                    <th>Expected / yr</th>
                    <th>Payback</th>
                    <th>4Q circle</th>
                  </tr>
                </thead>
                <tbody>
                  {analysis.sizing_sweep.map((row) => {
                    const isRec =
                      row.capacity_kwh === rec.capacity_kwh && row.s_max_kva === rec.s_max_kva;
                    return (
                      <tr
                        key={`${row.capacity_kwh}-${row.s_max_kva}`}
                        className={isRec ? "is-selected" : ""}
                      >
                        <td>
                          {row.capacity_kwh} kWh / {row.s_max_kva} kVA
                          {isRec ? " (Recommended)" : ""}
                        </td>
                        <td>{fmtMoney(row.capex_usd, cur)}</td>
                        <td>
                          {row.optimized_peak.toFixed(1)} {basis}
                        </td>
                        <td>
                          −{row.peak_cut.toFixed(1)} {basis}
                        </td>
                        <td className={row.optimized_pf_violation_pct === 0 ? "fq-ok" : ""}>
                          {row.optimized_pf_violation_pct.toFixed(2)}%
                        </td>
                        <td>
                          <b>{fmtMoney(row.expected_annual_savings_usd, cur)}</b>
                        </td>
                        <td>
                          {row.simple_payback_years !== null
                            ? `${row.simple_payback_years.toFixed(2)} yrs`
                            : "—"}
                        </td>
                        <td className={row.circle_compliant ? "fq-ok" : "is-peak"}>
                          {row.circle_compliant ? "Pass" : "Violated"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {analysis.data_audit.ingestion_notes.length > 0 && (
              <ul className="onb-clauses" style={{ marginTop: 14 }}>
                {analysis.data_audit.ingestion_notes.map((n, i) => (
                  <li key={i}>{n}</li>
                ))}
              </ul>
            )}
          </section>

          {/* Verified Capability Circle + PF Recovery + Apparent Power Charts */}
          {pqOption && pfOption && apparentOption && (
            <>
              <div className="onb-chart-pair">
                <section className="ems-panel">
                  <h2>Verified capability circle</h2>
                  <p className="ems-note">
                    Recommended {rec.s_max_kva} kVA inverter dispatch stays inside P² + Q² ≤ S²_max.
                  </p>
                  <EChart option={pqOption} height="340px" />
                </section>

                <section className="ems-panel">
                  <h2>Power factor recovery</h2>
                  <p className="ems-note">
                    Reactive compensation eliminates lagging PF penalties on your uploaded meter data.
                  </p>
                  <EChart option={pfOption} height="340px" />
                </section>
              </div>

              <section className="ems-panel">
                <h2>Uploaded plant apparent load and state of charge</h2>
                <p className="ems-note">
                  Peak 7-day window shaved with the recommended {rec.capacity_kwh} kWh /{" "}
                  {rec.s_max_kva} kVA configuration.
                </p>
                <EChart option={apparentOption} height="340px" />
              </section>
            </>
          )}
        </div>
      )}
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