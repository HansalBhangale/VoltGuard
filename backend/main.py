import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import PlantSimulationConfig
from optimizer.run_benchmarks import simulate_controller

PROCESSED_DIR = Path("data/processed")

app = FastAPI(title="Industrial EMS & BESS Optimizer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Lock down in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load Cached Artifacts on Startup ---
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


class SandboxRequest(BaseModel):
    config: PlantSimulationConfig = Field(default_factory=PlantSimulationConfig)
    controller: str = Field("p50_mpc", pattern="^(rule_based|p50_mpc|quantile_mpc|oracle|rl_sac)$")
    carbon_price_per_tonne: float = 0.0
    week_index: int = Field(0, ge=0, le=7)
    spike_pct: float = Field(0.0, ge=0.0, le=50.0)          # Fault injection: +% unpredicted load spike
    inverter_derate_pct: float = Field(0.0, ge=0.0, le=75.0)  # Fault injection: -% max inverter power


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
    # Ignore month-boundary resets (negative diffs)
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

    # Fault Injection 1: Unpredicted furnace spike (+spike_pct on top 5% load intervals)
    if req.spike_pct > 0:
        high_mask = actual >= np.percentile(actual, 95)
        actual[high_mask] *= (1.0 + req.spike_pct / 100.0)

    # Fault Injection 2: Inverter derating
    cfg = req.config.model_copy(deep=True)
    cfg.tariff.carbon_price_per_tonne = req.carbon_price_per_tonne
    if req.inverter_derate_pct > 0:
        cfg.bess.max_power_kw *= (1.0 - req.inverter_derate_pct / 100.0)

    # Baseline (No-BESS) on the exact same stressed week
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