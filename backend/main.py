import json
import os
from pathlib import Path
from typing import Any, Literal, Optional
from unittest import result

import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.copilot import VoltGuardCopilot
from config import PlantSimulationConfig
from mcp_server import ems_tools
from optimizer.run_benchmarks import simulate_controller
import uuid
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from onboarding.bill_compiler import (
    CompiledPlantSpec,
    SAMPLE_SHIFT_NOTES,
    SAMPLE_UTILITY_BILL_TEXT,
    compile_utility_bill,
)
from onboarding.byod_pipeline import generate_sample_factory_csv, run_byod_plant_analysis
from onboarding.cfo_report import (
    build_cfo_pdf_report,
    get_stored_cfo_report,
    store_cfo_report,
)
from pathlib import Path
from dotenv import load_dotenv
import json
from fastapi.responses import Response, StreamingResponse
from agents.autonomy import (
    derive_followups,
    derive_ui_actions,
    list_audit_log,
    resolve_proposal,
    scan_plant_alerts,
)
from agents.sessions import (
    create_session,
    delete_session,
    get_session,
    get_session_llm_history,
    list_sessions,
    save_exchange,
    update_proposal_in_sessions,
    save_session_snapshot
)

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

PROCESSED_DIR = Path("data/processed")

app = FastAPI(title="VoltGuard 4-Quadrant Industrial EMS API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Lock down in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load Cached v1 Artifacts on Startup ---
with open(PROCESSED_DIR / "forecast_metrics.json") as f:
    FORECAST_METRICS = json.load(f)

with open(PROCESSED_DIR / "benchmark_summary.json") as f:
    BENCHMARK_SUMMARY = json.load(f)

TRACES_DF = pd.read_parquet(PROCESSED_DIR / "benchmark_traces.parquet")
TRACES_DF["timestamp"] = pd.to_datetime(TRACES_DF["timestamp"])

FORECAST_ARCHIVE = np.load(PROCESSED_DIR / "test_forecasts.npz", allow_pickle=True)
ALL_TIMESTAMPS = pd.to_datetime(FORECAST_ARCHIVE["timestamps"])
ALL_ACTUAL_KW = FORECAST_ARCHIVE["actual_kw"].astype(np.float64)
ALL_P50 = FORECAST_ARCHIVE["p50"].astype(np.float64)
ALL_P90 = FORECAST_ARCHIVE["p90"].astype(np.float64)

STEPS_PER_WEEK = 672  # 7 days * 96 intervals


# ==============================================================================
# REQUEST SCHEMAS
# ==============================================================================


class SandboxRequest(BaseModel):
    config: PlantSimulationConfig = Field(default_factory=PlantSimulationConfig)
    controller: str = Field("p50_mpc", pattern="^(rule_based|p50_mpc|quantile_mpc|oracle|rl_sac)$")
    carbon_price_per_tonne: float = 0.0
    week_index: int = Field(0, ge=0, le=7)
    spike_pct: float = Field(0.0, ge=0.0, le=50.0)
    inverter_derate_pct: float = Field(0.0, ge=0.0, le=75.0)


class Counterfactual4QRequest(BaseModel):
    week_index: int = Field(2, ge=0, le=8)
    capacity_kwh: float = Field(500.0, ge=100.0, le=2500.0)
    s_max_kva: float = Field(250.0, ge=50.0, le=1000.0)
    load_spike_pct: float = Field(0.0, ge=-30.0, le=60.0)
    tariff_peak_mult: float = Field(1.0, ge=0.5, le=3.0)
    demand_charge_per_kva: float = Field(18.0, ge=5.0, le=60.0)
    pf_penalty_per_kvarh: float = Field(0.04, ge=0.0, le=0.50)
    carbon_price_per_tonne: float = Field(0.0, ge=0.0, le=250.0)
    shift_start_hour: Optional[int] = Field(None, ge=0, le=23)
    shift_end_hour: Optional[int] = Field(None, ge=1, le=24)
    shift_delta_hours: int = Field(0, ge=-12, le=12)
    use_conformal_reserve: bool = True
    capex_per_kwh: float = Field(320.0, ge=150.0, le=800.0)


class Sizing4QRequest(BaseModel):
    capex_per_kwh: float = Field(320.0, ge=150.0, le=800.0)
    demand_charge_per_kva: float = Field(18.0, ge=5.0, le=60.0)
    pf_penalty_per_kvarh: float = Field(0.04, ge=0.0, le=0.50)
    max_payback_years: float = Field(4.0, ge=1.0, le=15.0)


class CopilotTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class CopilotAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    history: list[CopilotTurn] = Field(default_factory=list)
    provider: Literal["auto", "ollama", "gemini"] = "auto"
    model: Optional[str] = None
    session_id: Optional[str] = None

class MarketPVADRRequest(BaseModel):
    week_index: int = Field(2, ge=0, le=8)
    pv_capacity_kw: float = Field(250.0, ge=0.0, le=1500.0)
    capacity_kwh: float = Field(500.0, ge=100.0, le=2500.0)
    s_max_kva: float = Field(250.0, ge=50.0, le=1000.0)
    spot_volatility: float = Field(1.5, ge=1.0, le=3.0)
    export_feed_in_rate: float = Field(0.05, ge=0.0, le=0.30)
    adr_bid_kw: float = Field(150.0, ge=0.0, le=500.0)
    adr_payout_per_kwh: float = Field(0.85, ge=0.0, le=5.0)
    adr_start_hour: int = Field(17, ge=0, le=22)
    adr_end_hour: int = Field(20, ge=1, le=24)
    allow_grid_export: bool = True
    agent_mode: Literal["safe_rl", "manual"] = "safe_rl"

# ==============================================================================
# v1 ACTIVE-ONLY ENDPOINTS (Preserved for Backwards Compatibility)
# ==============================================================================


@app.get("/api/summary")
def get_summary():
    return {
        "forecast_metrics": FORECAST_METRICS,
        "benchmark_summary": BENCHMARK_SUMMARY,
        "default_config": PlantSimulationConfig().model_dump(),
        "total_weeks": len(ALL_TIMESTAMPS) // STEPS_PER_WEEK,
    }


@app.get("/api/traces")
def get_traces(
    controller: str = Query("p50_mpc"),
    week_index: int = Query(0, ge=0, le=8),
):
    sub = TRACES_DF[TRACES_DF["controller"] == controller].reset_index(drop=True)
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Unknown controller: {controller}")

    start = week_index * STEPS_PER_WEEK
    end = min(start + STEPS_PER_WEEK, len(sub))
    window = sub.iloc[start:end].copy()
    window["timestamp"] = window["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    return {
        "controller": controller,
        "week_index": week_index,
        "records": window.to_dict(orient="records"),
    }


@app.get("/api/peak-events")
def get_peak_events(controller: str = Query("p50_mpc")):
    """Return timestamps where the monthly peak ratchet jumped by > 15 kW."""
    sub = TRACES_DF[TRACES_DF["controller"] == controller].reset_index(drop=True)
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Unknown controller: {controller}")

    diffs = sub["peak_ratchet_kw"].diff().fillna(0.0)
    jumps = sub[diffs > 15.0].copy()
    jumps["jump_kw"] = diffs[diffs > 15.0].round(1)
    jumps["week_index"] = (jumps.index // STEPS_PER_WEEK).astype(int)
    jumps["timestamp"] = jumps["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    cols = ["timestamp", "week_index", "actual_kw", "p_grid_kw", "peak_ratchet_kw", "jump_kw", "soc_pct"]
    return {"controller": controller, "events": jumps[cols].round(1).to_dict(orient="records")}


@app.post("/api/sandbox/optimize")
def run_sandbox_optimization(req: SandboxRequest):
    """Run live HiGHS optimization on a selected week with custom BESS/Tariff/Fault settings."""
    start = req.week_index * STEPS_PER_WEEK
    end = min(start + STEPS_PER_WEEK, len(ALL_TIMESTAMPS))

    ts = ALL_TIMESTAMPS[start:end]
    actual = ALL_ACTUAL_KW[start:end].copy()
    p50 = ALL_P50[start:end]
    p90 = ALL_P90[start:end]

    if req.spike_pct > 0:
        high_mask = actual >= np.percentile(actual, 95)
        actual[high_mask] *= (1.0 + req.spike_pct / 100.0)

    cfg = req.config.model_copy(deep=True)
    cfg.tariff.carbon_price_per_tonne = req.carbon_price_per_tonne
    if req.inverter_derate_pct > 0:
        cfg.bess.max_power_kw *= (1.0 - req.inverter_derate_pct / 100.0)

    _, base_summary = simulate_controller("no_bess", ts, actual, p50, p90, cfg)
    trace_df, opt_summary = simulate_controller(req.controller, ts, actual, p50, p90, cfg)

    weekly_savings = base_summary["total_cost_usd"] - opt_summary["total_cost_usd"]
    annual_energy_deg_carbon_savings = (
        (base_summary["energy_cost_usd"] - opt_summary["energy_cost_usd"])
        + (base_summary["degradation_cost_usd"] - opt_summary["degradation_cost_usd"])
        + (base_summary["carbon_cost_usd"] - opt_summary["carbon_cost_usd"])
    ) * 52.0
    annual_demand_savings = (
        base_summary["demand_cost_usd"] - opt_summary["demand_cost_usd"]
    ) * 12.0
    annual_savings = annual_energy_deg_carbon_savings + annual_demand_savings
    capex = cfg.bess.capacity_kwh * cfg.bess.capex_per_kwh
    payback_years = round(capex / annual_savings, 1) if annual_savings > 0 else None

    trace_df["timestamp"] = trace_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    return {
        "summary": opt_summary,
        "baseline_cost_usd": base_summary["total_cost_usd"],
        "weekly_savings_usd": round(weekly_savings, 2),
        "estimated_annual_savings_usd": round(annual_savings, 2),
        "capex_usd": round(capex, 2),
        "simple_payback_years": payback_years,
        "records": trace_df.to_dict(orient="records"),
    }


# ==============================================================================
# v2 4-QUADRANT PHYSICS KERNEL & VOLTGUARD COPILOT ENDPOINTS
# ==============================================================================


@app.get("/api/pq/summary")
def get_pq_summary(sort_by: str = Query("total_cost_usd")):
    """7-way Nov-Dec 4-Quadrant ablation summary with Oracle capture ratios."""
    art = ems_tools._load_artifacts()
    summary = ems_tools.compare_4q_controllers(sort_by=sort_by)
    n_steps = len(art["forecasts"]["actual_p"])
    available_controllers = sorted(art["traces_4q"]["controller"].unique().tolist())

    return {
        **summary,
        "total_weeks": max(1, (n_steps + STEPS_PER_WEEK - 1) // STEPS_PER_WEEK),
        "available_controllers": available_controllers,
        "default_s_max_kva": ems_tools._get_s_max_kva(PlantSimulationConfig().bess),
    }


@app.get("/api/pq/traces")
def get_pq_traces(
    controller: str = Query("dfl_conformal_socp"),
    week_index: int = Query(2, ge=0, le=8),
    stride: int = Query(1, ge=1, le=4),
):
    """Return 4-Quadrant weekly telemetry + verified P-Q Capability Circle points."""
    art = ems_tools._load_artifacts()
    df = art["traces_4q"]
    sub = df[df["controller"] == controller].reset_index(drop=True)
    if sub.empty:
        valid = sorted(df["controller"].unique().tolist())
        raise HTTPException(status_code=404, detail=f"Unknown 4Q controller '{controller}'. Valid: {valid}")

    start = week_index * STEPS_PER_WEEK
    end = min(start + STEPS_PER_WEEK, len(sub))
    if start >= len(sub):
        raise HTTPException(status_code=400, detail=f"week_index {week_index} out of range.")

    window = sub.iloc[start:end:stride].copy()
    p_net = (window["p_charge_kw"] - window["p_discharge_kw"]).to_numpy(dtype=np.float64)
    q_inv = window["q_inv_kvar"].to_numpy(dtype=np.float64)

    pq_circle_points = [
        [float(np.trunc(p_net[i] * 10.0) / 10.0), float(np.trunc(q_inv[i] * 10.0) / 10.0)]
        for i in range(len(window))
    ]

    # Also grab No-BESS baseline on the exact same timestamps for direct PF / kVA overlay
    base_sub = df[df["controller"] == "no_bess"].reset_index(drop=True)
    base_win = base_sub.iloc[start:end:stride].reset_index(drop=True)

    window = window.reset_index(drop=True)
    if len(base_win) == len(window):
        window["baseline_s_kva"] = base_win["s_grid_kva"].round(2)
        window["baseline_pf"] = base_win["pf_grid"].round(4)

    window["timestamp"] = window["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    return {
        "controller": controller,
        "week_index": week_index,
        "s_max_kva": ems_tools._get_s_max_kva(PlantSimulationConfig().bess),
        "window_start": window["timestamp"].iloc[0],
        "window_end": window["timestamp"].iloc[-1],
        "pq_circle_points": pq_circle_points,
        "records": window.to_dict(orient="records"),
    }


@app.get("/api/pq/diagnose")
def get_pq_diagnose(
    controller: str = Query("dfl_conformal_socp"),
    month: int = Query(11, ge=11, le=12),
):
    """Run root-cause peak ratchet autopsy against the 4Q Oracle."""
    res = ems_tools.diagnose_peak_ratchet(controller=controller, month=month)
    if "error" in res:
        raise HTTPException(status_code=400, detail=res["error"])
    return res

@app.get("/api/pq/watchdog")
def get_pq_watchdog(
    week_index: int = Query(2, ge=0, le=8),
    mahalanobis_ratio_thresh: float = Query(1.0, ge=0.5, le=3.0),
):
    """Classify 2D conformal anomalies into SCADA faults and return the inverter safety mode."""
    return ems_tools.diagnose_pq_faults(
        week_index=week_index,
        mahalanobis_ratio_thresh=mahalanobis_ratio_thresh,
    )


@app.get("/api/pq/cold-start-forecast")
def get_cold_start_forecast(
    history_days: int = Query(7, ge=1, le=60),
    horizon_steps: int = Query(96, ge=4, le=192),
    prefer_tsfm: bool = Query(True),
):
    """Run Day-1 zero-shot Chronos-2/3 cold-start forecast or report XGBoost promotion readiness."""
    return ems_tools.forecast_cold_start_site(
        history_days=history_days,
        horizon_steps=horizon_steps,
        prefer_tsfm=prefer_tsfm,
    )

@app.get("/api/pq/anomalies")
def get_pq_anomalies(
    week_index: int = Query(2, ge=0, le=8),
    mahalanobis_ratio_thresh: float = Query(1.0, ge=0.5, le=3.0),
):
    """Audit PF < 0.90 episodes and 2D Mahalanobis Conformal Ellipse anomalies."""
    return ems_tools.audit_power_quality_anomalies(
        week_index=week_index,
        mahalanobis_ratio_thresh=mahalanobis_ratio_thresh,
    )


@app.post("/api/pq/counterfactual")
def post_pq_counterfactual(req: Counterfactual4QRequest):
    """Run live 1-week CLARABEL 4Q-SOCP stress test (hardware, tariff, surge, or shift move)."""
    return ems_tools.run_4q_counterfactual(**req.model_dump())


@app.post("/api/pq/sizing")
def post_pq_sizing(req: Sizing4QRequest):
    """Run live 4-config 4Q-SOCP BESS sizing & CapEx payback sweep."""
    return ems_tools.recommend_bess_sizing(**req.model_dump())

@app.post("/api/market/simulate")
def post_market_simulate(req: MarketPVADRRequest):
    """Run Pillar 4 Solar PV + Volatile Spot + OpenADR simulation with CLARABEL safety filter."""
    if req.adr_end_hour <= req.adr_start_hour:
        raise HTTPException(status_code=400, detail="adr_end_hour must be greater than adr_start_hour.")
    return ems_tools.run_market_pv_adr_simulation(**req.model_dump())


@app.get("/api/copilot/status")
def get_copilot_status():
    """Check availability of Gemini API and local Ollama models for the VoltGuard Copilot drawer."""
    gemini_configured = bool(os.getenv("GEMINI_API_KEY", "").strip())
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    ollama_models: list[str] = []
    ollama_online = False

    try:
        with httpx.Client(timeout=1.5) as client:
            r = client.get(f"{ollama_url}/api/tags")
            if r.status_code == 200:
                ollama_online = True
                ollama_models = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        ollama_online = False

    default_provider = "gemini" if gemini_configured else "ollama"
    default_model = (
        os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        if default_provider == "gemini"
        else os.getenv("OLLAMA_MODEL", "qwen3.5:9b")
    )

    return {
        "default_provider": default_provider,
        "default_model": default_model,
        "gemini_configured": gemini_configured,
        "ollama_online": ollama_online,
        "ollama_models": ollama_models,
        "registered_tools": list(ems_tools.TOOL_FUNCTIONS.keys()),
    }


@app.post("/api/copilot/ask")
def post_copilot_ask(req: CopilotAskRequest):
    """Invoke VoltGuard Copilot with verified CLARABEL physics tools and return answer + chart payload."""
    try:
        copilot = VoltGuardCopilot(provider=req.provider, model=req.model)
        history = [turn.model_dump() for turn in req.history]
        return copilot.ask(req.question, history=history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to local Ollama server (http://localhost:11434). Start Ollama or switch provider to 'gemini'.",
        )
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LLM provider error ({exc.response.status_code}): {exc.response.text[:300]}",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Copilot error: {type(exc).__name__}: {exc}")


# ==============================================================================
# PILLAR 1: BYOD CSV + UTILITY BILL COMPILER & CFO PDF REPORT ENDPOINTS
# ==============================================================================




@app.get("/api/onboarding/sample")
def get_onboarding_sample():
    """Return realistic sample utility bill text and shift notes for instant testing."""
    return {
        "plant_name": "Apex Precision Foundry (Furnace Bay 2)",
        "bill_text": SAMPLE_UTILITY_BILL_TEXT.strip(),
        "shift_notes": SAMPLE_SHIFT_NOTES,
    }


@app.get("/api/onboarding/sample-csv")
def get_onboarding_sample_csv(days: int = Query(14, ge=3, le=45)):
    """Download a realistic 15-minute industrial AMR CSV (P, Q, PF) for drag-and-drop testing."""
    csv_str = generate_sample_factory_csv(days=days)
    return Response(
        content=csv_str.encode("utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="voltguard_sample_plant_{days}d.csv"'},
    )


@app.post("/api/onboarding/compile-tariff")
async def post_compile_tariff(
    plant_name: str = Form("Industrial Plant"),
    bill_text: str = Form(""),
    shift_notes: str = Form(""),
    provider: Literal["auto", "ollama", "gemini", "regex"] = Form("auto"),
    bill_pdf: Optional[UploadFile] = File(None),
):
    """Compile a utility bill PDF or tariff clauses + shift notes into a validated CompiledPlantSpec."""
    pdf_bytes = await bill_pdf.read() if bill_pdf is not None else None
    try:
        spec = compile_utility_bill(
            bill_text=bill_text,
            pdf_bytes=pdf_bytes,
            shift_notes=shift_notes,
            plant_name=plant_name,
            provider=provider,
        )
        return spec.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Tariff compilation failed: {exc}")


@app.post("/api/onboarding/analyze-plant")
async def post_analyze_plant(
    compiled_spec_json: str = Form(...),
    capex_per_kwh: float = Form(320.0),
    max_payback_years: float = Form(4.0),
    use_sample_csv: bool = Form(False),
    sample_days: int = Form(14),
    meter_csv: Optional[UploadFile] = File(None),
):
    """Run BYOD 15-min CSV ingestion, SCADA Watchdog, 4-config CLARABEL 4Q-SOCP sweep & CFO PDF build."""
    try:
        spec = CompiledPlantSpec.model_validate_json(compiled_spec_json)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid compiled_spec_json: {exc}")

    if meter_csv is not None:
        csv_bytes = await meter_csv.read()
    elif use_sample_csv:
        csv_bytes = generate_sample_factory_csv(days=int(np.clip(sample_days, 3, 45))).encode("utf-8")
    else:
        raise HTTPException(status_code=400, detail="Upload a meter CSV file or set use_sample_csv=true.")

    try:
        result = run_byod_plant_analysis(
            csv_bytes=csv_bytes,
            spec=spec,
            capex_per_kwh=float(np.clip(capex_per_kwh, 150.0, 900.0)),
            max_payback_years=float(np.clip(max_payback_years, 1.0, 15.0)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    pdf_bytes = build_cfo_pdf_report(result)
    report_id = uuid.uuid4().hex[:12]
    result["report_id"] = store_cfo_report(spec.plant_name, pdf_bytes)
    return result

@app.get("/api/onboarding/report/{report_id}")
def get_cfo_report(report_id: str):
    """Download the generated CFO Feasibility PDF report."""
    item = get_stored_cfo_report(report_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Report not found or expired. Re-run plant analysis.")
    filename, pdf_bytes = item
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ==============================================================================
# AUTONOMOUS & INTERACTIVE COPILOT ENDPOINTS (SSE, ALERTS, HITL, FILE UPLOAD)
# ==============================================================================


class ProposalDecisionRequest(BaseModel):
    decision: Literal["approved", "dismissed"]
    operator_note: str = Field("", max_length=240)


@app.post("/api/copilot/stream")
def post_copilot_stream(req: CopilotAskRequest):
    """Stream live ReAct tool progress, HITL proposals, UI actions, and final answer over SSE."""
    copilot = VoltGuardCopilot(provider=req.provider, model=req.model)
    history = [{"role": t.role, "content": t.content} for t in req.history]

    def event_stream():
        try:
            for evt in copilot.ask_stream(req.question, history=history):
                yield f"event: {evt['event']}\ndata: {json.dumps(evt['data'])}\n\n"
        except Exception as exc:
            err_payload = {"detail": f"{type(exc).__name__}: {exc}"}
            yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/copilot/alerts")
def get_copilot_alerts(
    week_index: int = Query(2, ge=0, le=8),
    month: int = Query(11, ge=11, le=12),
):
    """Proactive deterministic plant watchdog & peak-ratchet alert scanner (~10 ms, zero LLM cost)."""
    return scan_plant_alerts(week_index=week_index, month=month)


@app.post("/api/copilot/proposals/{proposal_id}/decision")
def post_copilot_proposal_decision(proposal_id: str, req: ProposalDecisionRequest):
    """Approve or dismiss an operator HITL dispatch proposal and record it in the audit ledger."""
    try:
        updated = resolve_proposal(proposal_id, decision=req.decision, operator_note=req.operator_note)
        update_proposal_in_sessions(updated)
        return updated
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/copilot/audit-log")
def get_copilot_audit_log(limit: int = Query(40, ge=1, le=200)):
    """Return recent HITL proposals and operator Approve/Dismiss decisions."""
    return {"entries": list_audit_log(limit=limit)}


@app.post("/api/copilot/upload")
async def post_copilot_upload(
    question: str = Form(""),
    plant_name: str = Form("Uploaded Industrial Plant"),
    provider: Literal["auto", "ollama", "gemini"] = Form("auto"),
    capex_per_kwh: float = Form(320.0),
    max_payback_years: float = Form(4.0),
    session_id: Optional[str] = Form(None),
    bill_pdf: Optional[UploadFile] = File(None),
    meter_csv: Optional[UploadFile] = File(None),
):
    """
    In-drawer PDF/CSV drop endpoint: compiles attached utility PDF, ingests attached 15-min CSV
    (or 14-day sample CSV if only a bill PDF is attached), solves 4-size CLARABEL sweep, builds
    downloadable CFO PDF, and generates a grounded Copilot briefing.
    """
    if bill_pdf is None and meter_csv is None:
        raise HTTPException(status_code=400, detail="Attach a utility bill PDF, a 15-minute meter CSV, or both.")

    pdf_bytes = await bill_pdf.read() if bill_pdf is not None else None
    csv_bytes = await meter_csv.read() if meter_csv is not None else generate_sample_factory_csv(days=14).encode("utf-8")

    try:
        spec = compile_utility_bill(
            bill_text="",
            pdf_bytes=pdf_bytes,
            shift_notes=question,
            plant_name=plant_name,
            provider="regex" if pdf_bytes is None else provider,
        )
        analysis = run_byod_plant_analysis(
            csv_bytes=csv_bytes,
            spec=spec,
            capex_per_kwh=float(np.clip(capex_per_kwh, 150.0, 900.0)),
            max_payback_years=float(np.clip(max_payback_years, 1.0, 15.0)),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"File analysis failed: {exc}")

    cfo_pdf_bytes = build_cfo_pdf_report(analysis)
    report_id = store_cfo_report(spec.plant_name, cfo_pdf_bytes)
    report_url = f"/api/onboarding/report/{report_id}"

    chart_payload = analysis.pop("chart_payload", None)
    analysis["report_id"] = report_id
    analysis["report_download_url"] = report_url

    rec = analysis["recommended_bess"]
    tariff = analysis["compiled_spec"]["tariff"]
    cur = tariff.get("currency_symbol", "$")
    basis = tariff.get("billing_basis", "kVA")
    audit = analysis["data_audit"]
    wd = analysis["watchdog"]

    pb_text = f"{rec['simple_payback_years']:.2f} years" if rec["simple_payback_years"] is not None else "N/A"
    attached_names = [f.filename for f in (bill_pdf, meter_csv) if f is not None and f.filename]

    briefing = (
        f"### Uploaded Plant Feasibility Complete ({spec.plant_name})\n"
        f"- **Files processed:** {', '.join(attached_names) or 'Uploaded attachment'} "
        f"({audit['history_days']} days, {audit['intervals']:,} intervals, lifecycle `{audit['lifecycle_stage']}`)\n"
        f"- **Compiled tariff ({tariff['utility_name']}):** {cur}{tariff['demand_charge_per_kva']:.2f}/{basis} demand charge, "
        f"on-peak {cur}{tariff['on_peak_rate']:.3f}/kWh, PF penalty {cur}{tariff['pf_penalty_per_kvarh']:.3f}/kVArh below {tariff['pf_penalty_threshold']:.2f}\n"
        f"- **Recommended 4Q BESS:** **{rec['capacity_kwh']:.0f} kWh / {rec['s_max_kva']:.0f} kVA** "
        f"(CapEx {cur}{rec['capex_usd']:,.0f}, expected **{cur}{rec['expected_annual_savings_usd']:,.0f}/yr**, simple payback **{pb_text}**)\n"
        f"- **Power quality & safety:** Peak cut **−{rec['peak_cut']:.1f} {basis}**, PF violations reduced from "
        f"**{rec['baseline_pf_violation_pct']:.1f}% → {rec['optimized_pf_violation_pct']:.2f}%**, "
        f"SCADA Watchdog `{wd['dispatch_safety_mode']}`."
    )

    traces = [
        {
            "tool": "run_byod_feasibility_and_report",
            "args": {
                "attached_files": attached_names,
                "plant_name": spec.plant_name,
                "capex_per_kwh": capex_per_kwh,
                "max_payback_years": max_payback_years,
            },
            "result": analysis,
        }
    ]
    response_payload = {
        "answer": briefing,
        "provider": "voltguard-byod",
        "model": spec.compiler_engine,
        "tool_traces": traces,
        "chart_payload": chart_payload,
        "proposals": [],
        "ui_actions": derive_ui_actions(traces, chart_payload),
        "followups": derive_followups(traces),
    }
    user_label = (
        f"{question.strip()} [Attached: {', '.join(attached_names)}]"
        if question.strip()
        else f"Analyze uploaded plant files: {', '.join(attached_names) or 'attachment'}"
    )
    saved = save_exchange(session_id, user_label, response_payload)
    response_payload["session_id"] = saved["session_id"]
    response_payload["session_title"] = saved["title"]
    return response_payload



class CreateSessionRequest(BaseModel):
    title: str = Field("New conversation", max_length=120)


@app.get("/api/copilot/sessions")
def get_copilot_sessions(limit: int = Query(50, ge=1, le=200)):
    """List saved Copilot conversations ordered by most recently updated."""
    return {"sessions": list_sessions(limit=limit)}


@app.post("/api/copilot/sessions")
def post_copilot_session(req: CreateSessionRequest):
    """Create a fresh empty Copilot conversation."""
    return create_session(title=req.title)


@app.get("/api/copilot/sessions/{session_id}")
def get_copilot_session_detail(session_id: str):
    """Load full conversation messages, solver traces, proposals, and UI actions."""
    sess = get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return sess


@app.delete("/api/copilot/sessions/{session_id}")
def delete_copilot_session(session_id: str):
    """Delete a saved Copilot conversation and its message history."""
    if not delete_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {"deleted": True, "session_id": session_id}


@app.post("/api/copilot/stream")
def post_copilot_stream(req: CopilotAskRequest):
    """Stream live ReAct tool progress, persist completed turns, and continue saved session context."""
    copilot = VoltGuardCopilot(provider=req.provider, model=req.model)
    if req.history:
        history = [{"role": t.role, "content": t.content} for t in req.history]
    else:
        history = get_session_llm_history(req.session_id)

    def event_stream():
        try:
            for evt in copilot.ask_stream(req.question, history=history):
                if evt["event"] == "done":
                    data = dict(evt["data"])
                    saved = save_exchange(req.session_id, req.question, data)
                    data["session_id"] = saved["session_id"]
                    data["session_title"] = saved["title"]
                    yield f"event: done\ndata: {json.dumps(data)}\n\n"
                else:
                    yield f"event: {evt['event']}\ndata: {json.dumps(evt['data'])}\n\n"
        except Exception as exc:
            err_payload = {"detail": f"{type(exc).__name__}: {exc}"}
            yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

class SaveSessionSnapshotRequest(BaseModel):
    session_id: Optional[str] = None
    title: Optional[str] = None
    messages: list[dict[str, Any]] = Field(default_factory=list)


@app.post("/api/copilot/sessions/snapshot")
def post_copilot_session_snapshot(req: SaveSessionSnapshotRequest):
    """Save the current in-progress conversation snapshot before switching to a new chat."""
    return save_session_snapshot(
        messages=req.messages,
        session_id=req.session_id,
        title=req.title,
    )