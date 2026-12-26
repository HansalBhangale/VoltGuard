# Steel EMS — Industrial Load Forecasting & BESS Peak-Shaving Optimizer

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SciPy HiGHS](https://img.shields.io/badge/Solver-HiGHS%20MILP%2FLP-1f5fae)](https://highs.dev/)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%20%2B%20TS%20%2B%20ECharts-61DAFB?logo=react&logoColor=black)](https://react.dev/)

An end-to-end **Forecast-then-Optimize Energy Management System (EMS)** engineered for an industrial steel plant (**UCI Steel Industry Energy Consumption Dataset #851**). The platform combines a **2-Regime Conformalized Quantile XGBoost** load forecaster with a **HiGHS Supervisory Model Predictive Controller (MPC)**, a closed-loop real-time peak tracker, and an interactive **React + ECharts** control room to minimize Time-of-Use (ToU) energy charges and monthly peak-demand ratchets without disrupting arc-furnace production.

---

## 1. Executive Summary & Business Impact

Industrial Commercial & Industrial (C&I) electricity bills are governed by two competing cost drivers:
1. **Time-of-Use (ToU) Energy Charges (`$/kWh`):** Power costs 3× more during afternoon peak windows (`$0.26/kWh`) than overnight/weekends (`$0.08/kWh`).
2. **Monthly Peak Demand Ratchet (`$/kW`):** Utilities bill **$18/kW** based on the *single highest 15-minute grid import* recorded during the entire billing month. One unmitigated arc-furnace spike permanently ratchets up the month's bill.

**Steel EMS** solves both simultaneously using a behind-the-meter Battery Energy Storage System (BESS):
* **10.35% total bill reduction** (`$4,843` saved over the 2-month Nov–Dec holdout; `~$29,000/yr` annualized) on a default `500 kWh / 250 kW` BESS—**more than 2× the savings** of a standard industrial rule-based controller (`4.77%`).
* **78.7 kW peak demand shaved** (`612.7 kW → 534.0 kW` average monthly peak).
* **4.92-year simple payback** at optimal sizing (`250 kWh / 150 kW` at `$450/kWh` CapEx), dropping to **3.50 years** at 2026 turnkey LFP pricing (`$320/kWh`).

---

## 2. System Architecture

```mermaid
flowchart TD
    %% Styling
    classDef data fill:#1e293b,stroke:#475569,color:#f8fafc
    classDef ml fill:#0f172a,stroke:#f59e0b,color:#fef3c7
    classDef opt fill:#0f172a,stroke:#10b981,color:#d1fae5
    classDef api fill:#0f172a,stroke:#38bdf8,color:#e0f2fe
    classDef ui fill:#14181d,stroke:#ff6b2c,color:#ffffff

    %% Data Layer
    subgraph DATA["Data Layer"]
        UCI["UCI Steel Dataset #851<br/>15-min Intervals · Nov–Dec Holdout"]:::data
    end

    %% Stage 1: Forecasting
    subgraph ML["Stage 1: Load Forecasting Engine"]
        FE["Feature Engineering<br/>Target-Aligned Lags (24h/7d/14d)<br/>Shift-Jitter Smoothing · KR Holidays"]:::ml
        SHORT["Short-Regime XGBoost<br/>Horizon: 15m – 1h (17.48% wMAPE)"]:::ml
        LONG["Long-Regime XGBoost<br/>Horizon: 1h15m – 24h"]:::ml
        CQR["Horizon-Aware CQR Calibration<br/>P10 / P50 / P90 (83.87% Coverage)"]:::ml
    end

    %% Stage 2: Optimization & Simulation
    subgraph OPT["Stage 2: Supervisory MPC & Physics Engine"]
        HIGHS["HiGHS LP/MILP Solver<br/>ToU Energy + $18/kW Peak Ratchet<br/>+ Degradation + Terminal SoC Value"]:::opt
        TRACKER["Real-Time Peak Tracker<br/>Closed-Loop Live Cap Guard (380 kW DCT)"]:::opt
        ENV["BESSEnv Physics Simulator<br/>SoC Bounds (10–90%) · 95% Efficiency<br/>No Grid Export · Monthly Ratchet"]:::opt
        SWEEP["Offline Benchmarks & Pareto Sweep<br/>5 Controllers + 12 CapEx/Payback Configs"]:::opt
    end

    %% Storage / Artifacts
    CACHE[("data/processed/<br/>test_forecasts.npz · benchmark_traces.parquet<br/>benchmark_summary.json · sizing_pareto.json")]:::data

    %% Stage 3: Backend
    subgraph API["Stage 3: FastAPI Backend (:8000)"]
        GET["GET /api/summary<br/>GET /api/traces<br/>GET /api/peak-events"]:::api
        POST["POST /api/sandbox/optimize<br/>Live HiGHS + Fault Injection"]:::api
    end

    %% Stage 4: Frontend
    subgraph UI["Stage 4: React + TypeScript + ECharts Control Room (:5173)"]
        MON["Dispatch Monitor<br/>Week Scrubber · Peak-Jump Table"]:::ui
        BENCH["Benchmarks & Sizing<br/>5-Way Bill Split · CapEx Pareto"]:::ui
        SB["Live HiGHS Sandbox<br/>BESS/CapEx Sliders · Surge & Derate Faults"]:::ui
    end

    %% Connections
    UCI --> FE
    FE --> SHORT & LONG
    SHORT & LONG --> CQR
    CQR --> HIGHS
    CQR --> CACHE

    HIGHS -->|"SoC Reserve & Target Peak Cap"| TRACKER
    TRACKER -->|"Charge / Discharge Cmd"| ENV
    ENV -->|"Live SoC & Monthly Peak"| HIGHS
    ENV --> SWEEP
    SWEEP --> CACHE

    CACHE --> GET
    POST <-->|"Live 1-Week Solve"| HIGHS

    GET --> MON & BENCH
    POST <--> SB
```

---

## 3. Stage 1: Load Forecasting & Error Analysis

Steel plant load is highly bimodal: ~55% of 15-minute intervals are idle (`< 20 kW`), while active arc-furnace surges hit **628.7 kW**. Rather than fitting a single black-box model, we ran iterative error analysis on the Sep–Oct validation split:

| Iteration | Engineering Upgrade | 15m wMAPE | 1h wMAPE | Overall 24h wMAPE | 80% Band Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v1 Baseline** | Single 96-step XGBoost, origin-only lags | ~38.9% | ~38.9% | 38.88% | 66.19% |
| **v2 Target-Aligned + CQR** | Same-time-of-day lags (`24h/7d/14d`) + Horizon-Aware CQR | ~35.9% | 35.90% | 37.81% | 81.27% |
| **v3 Final (2-Regime)** | Split Short (`h=1..4`) vs. Long (`h=5..96`), Korean holidays (`is_day_off`), 3-week median, `±30m` shift-jitter smoothing | **17.48%** | **20.53%** | **35.53%** | **83.87%** |

### Key Forecasting Findings
* **Weekly Schedule Dominates Daily:** `Lag 7d` ($r = 0.679$) and `Lag 14d` ($r = 0.663$) correlate more strongly with furnace load than `Lag 24h` ($r = 0.613$).
* **Hidden Holiday Anomalies:** 12 weekday "idle" days in the dataset corresponded to South Korean public holidays and plant shutdowns (Seollal, Labor Day, Summer Shutdown, Chuseok). Adding `is_day_off` prevented false-positive furnace predictions on holidays like Christmas.
* **Solving Horizon Dilution:** A single 96-step model under-weighted recent meter readings because 96% of its training rows were long-horizon. Splitting into a **Short Regime (`h=1..4`)** and **Long Regime (`h=5..96`)** cut 1-hour error nearly in half.
* **Natural Noise Floor:** Without an external factory production schedule, 24-hour wMAPE floors near ~35%, motivating calibrated uncertainty intervals (`83.87%` empirical coverage on the `P10–P90` band) and closed-loop real-time control.

---

## 4. Stage 2: Mathematical Formulation & Supervisory MPC

### HiGHS Rolling-Horizon Optimization (`optimizer/milp_solver.py`)

At each re-optimization step (every 1 hour, over a 24-hour horizon $H = 96$ with $\Delta t = 0.25\text{ h}$), the solver minimizes total electricity cost, battery degradation, and monthly peak demand while rewarding terminal reserve energy:

$$\min_{p^{\text{ch}},\, p^{\text{dis}},\, p^{\text{grid}},\, e,\, p^{\text{peak}}} \sum_{t=0}^{H-1} \left( c^{\text{ToU}}_t \, p^{\text{grid}}_t \, \Delta t + c^{\text{deg}} \, p^{\text{dis}}_t \, \Delta t \right) + c^{\text{dem}} \, p^{\text{peak}} - v^{\text{term}} \, e_{H-1}$$

Subject to:
1. **State of Charge (SoC) Dynamics:**
   $$e_t = e_{t-1} + \eta_{\text{ch}} \, p^{\text{ch}}_t \, \Delta t - \frac{p^{\text{dis}}_t}{\eta_{\text{dis}}} \, \Delta t, \quad \forall t \in \{0, \dots, H-1\}$$
2. **Energy Balance (No Grid Export):**
   $$p^{\text{grid}}_t \ge \hat{L}^{\text{P50}}_t + p^{\text{ch}}_t - p^{\text{dis}}_t, \quad p^{\text{grid}}_t \ge 0$$
3. **Monthly Peak Demand Ratchet Guard:**
   $$p^{\text{peak}} \ge \hat{L}^{\text{peak}}_t + p^{\text{ch}}_t - p^{\text{dis}}_t, \quad p^{\text{peak}} \ge \max\left(P^{\text{ratchet}}_{\text{so far}},\, P^{\text{DCT}}\right)$$
   where $\hat{L}^{\text{peak}}_t$ is $\hat{L}^{\text{P50}}_t$ for P50-MPC and $\hat{L}^{\text{P90}}_t$ for Quantile-MPC.
4. **Physical Hardware Bounds:**
   $$0 \le p^{\text{ch}}_t, p^{\text{dis}}_t \le P_{\max}, \quad E_{\min} \le e_t \le E_{\max}$$

### Critical Engineering Discovery: Open-Loop vs. Supervisory MPC
* **Open-Loop Failure:** Executing fixed 1-hour discharge commands from the forecast matched the Oracle on ToU energy arbitrage (`~$22,044`), but *lost* to the Rule-Based heuristic on peak shaving (`596 kW` vs. `557 kW`) because it ignored unforecast real-time furnace spikes.
* **Supervisory MPC + Real-Time Peak Tracker:** HiGHS acts as the supervisory planner—setting optimal charging windows, SoC reserves (via terminal SoC shadow price $v^{\text{term}} = \$0.14/\text{kWh}$ and Monthly Demand Target $P^{\text{DCT}} = 380\text{ kW}$), and a `target_peak_kw` cap. At every 15-minute tick, a closed-loop inverter tracker compares live plant load against `max(peak_so_far_kw, target_peak_kw)`, immediately curtailing charging or boosting discharge to hold the peak cap. This **more than doubled** MPC savings (`5.53% → 10.35%`).

---

## 5. Empirical Benchmarks & 2026 Industry Comparison

### 5-Way Controller Benchmark (Nov–Dec Holdout, `500 kWh / 250 kW` BESS)

| Controller | ToU Energy | Demand Charge | Degradation | Total Bill | Avg Monthly Peak | Cycles (EFC) | Savings vs. No-BESS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No-BESS Baseline** | $24,719.24 | $22,057.92 | $0.00 | **$46,777.16** | 612.7 kW | 0.0 | — |
| **Rule-Based Heuristic** | $24,240.41 | $20,057.04 | $246.17 | **$44,543.62** | 557.1 kW | 12.3 | $2,233.54 (**4.77%**) |
| **Quantile-MPC (P90)** | $22,095.30 | $19,222.56 | $647.16 | **$41,965.03** | 534.0 kW | 32.4 | $4,812.13 (**10.29%**) |
| **P50-MPC (Supervisory)** | $22,077.40 | $19,222.56 | $633.84 | **$41,933.80** | 534.0 kW | 31.7 | $4,843.36 (**10.35%**) |
| **Oracle (Perfect Foresight)** | $22,098.78 | $13,212.68 | $714.28 | **$36,025.73** | 367.0 kW | 35.7 | $10,751.43 (**22.98%**) |

### BESS Sizing & CapEx Pareto Sweep (`optimizer/sizing_sweep.py`)

Evaluated across 12 hardware configurations (`250–1,000 kWh` × `150–350 kW`) using `quantile_mpc` at `$450/kWh` baseline CapEx:

| Capacity | Inverter Power | CapEx (`$450/kWh`) | Avg Monthly Peak | Annual Savings | Simple Payback |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **250 kWh** | **150 kW** | $112,500 | 534.0 kW | $22,845 | **4.92 yrs** *(Fastest Payback)* |
| 500 kWh | 150 kW | $225,000 | 533.2 kW | $28,870 | 7.79 yrs |
| 500 kWh | 250 kW | $225,000 | 534.0 kW | $28,873 | 7.79 yrs |
| **750 kWh** | **150 kW** | $337,500 | **496.0 kW** | $42,757 | **7.89 yrs** *(Peak-Shaving Knee)* |
| 1000 kWh | 250 kW | $450,000 | 491.1 kW | $49,743 | 9.05 yrs |

> **Engineering Insight:** At identical energy capacities, **150 kW inverters outperformed 250–350 kW inverters** (e.g., `750 kWh / 150 kW` achieved a `496.0 kW` peak vs. `533.2 kW` for `750 kWh / 250 kW`). A smaller inverter naturally rate-limits discharge during ToU arbitrage, preserving SoC in the tank to survive multi-hour furnace surges.

### Alignment with 2026 C&I BESS Standards
* **Bill Reduction:** Real-world grid-only C&I BESS deployments (Peak Shaving + ToU, without Solar/Diesel) achieve **10%–17%** bill cuts. Our **10.35%** result sits squarely inside industry reality.
* **CapEx & Payback:** At 2026 turnkey LFP pricing (`~$320/kWh`, configurable via live slider in the Sandbox), payback for `500 kWh / 250 kW` drops from `7.79 yrs → 5.54 yrs`, and `250 kWh / 150 kW` drops to `3.50 yrs`.

---

## 6. FastAPI Backend & API Reference (`backend/main.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/summary` | Returns Stage 1 forecast metrics, 5-way benchmark table, default `PlantSimulationConfig`, total test weeks, and the 12-point `sizing_pareto` archive. |
| `GET` | `/api/traces?controller=p50_mpc&week_index=0` | Returns 672 15-minute dispatch records (`actual_kw`, `p50_kw`, `p90_kw`, `p_grid_kw`, `p_charge_kw`, `p_discharge_kw`, `soc_pct`, `peak_ratchet_kw`) for the selected controller and week. |
| `GET` | `/api/peak-events?controller=p50_mpc` | Auto-detects every timestamp where the monthly peak ratchet jumped by `> 15 kW`, returning week index, jump magnitude, and battery SoC. |
| `POST` | `/api/sandbox/optimize` | Runs live HiGHS optimization on a selected week with custom BESS/Tariff parameters and optional **Fault Injection** (`spike_pct`, `inverter_derate_pct`). |

---

## 7. Project Structure

```text
industrial-ems/
├── config.py                     # Pydantic BESSConfig, TariffConfig, PlantSimulationConfig
├── forecasting/                  # Stage 1: 2-regime XGBoost + CQR training & evaluation
├── optimizer/
│   ├── battery_env.py            # Stateful BESSEnv physics, ToU pricing & billing KPIs
│   ├── milp_solver.py            # HiGHS rolling-horizon LP/MILP solver
│   ├── rule_based.py             # Threshold-based peak-shaving heuristic
│   ├── run_benchmarks.py         # 5-way closed-loop simulator & artifact generator
│   └── sizing_sweep.py           # 12-point CapEx / Payback Pareto sweep
├── backend/
│   └── main.py                   # FastAPI server (cached traces + live HiGHS sandbox)
├── frontend/                     # React + TypeScript + Vite + ECharts Control Room
│   ├── src/
│   │   ├── App.tsx               # Dispatch Monitor, Benchmarks & Live Sandbox views
│   │   ├── dashboard.css         # Editorial light-mode SCADA design system
│   │   ├── types.ts              # Shared TypeScript interfaces
│   │   └── components/EChart.tsx # Responsive ResizeObserver ECharts wrapper
│   └── vite.config.ts
├── tests/
│   └── test_engine.py            # Pytest physics, conservation & economic dominance suite
└── data/processed/               # Cached forecasts, benchmark traces & Pareto JSON
```

---

## 8. Quick Start

### Prerequisites
* Python 3.11+
* Node.js 18+

### 1. Backend & Optimization Engine
```bash
# Install Python dependencies
pip install numpy pandas scipy scikit-learn xgboost fastapi uvicorn pydantic pyarrow pytest

# Run the 5-way benchmark and 12-point sizing Pareto sweep
python -m optimizer.run_benchmarks
python -m optimizer.sizing_sweep

# Run the automated physics & economic verification suite
python -m pytest -v

# Start the FastAPI server on http://localhost:8000
uvicorn backend.main:app --reload --port 8000
```
Interactive Swagger API docs are available at `http://localhost:8000/docs`.

### 2. Frontend Control Room
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## 9. Verification Suite (`tests/test_engine.py`)

Run `python -m pytest -v` to validate:
* **`test_bess_energy_conservation`:** Verifies exact asymmetric charge/discharge efficiency physics ($\eta_{\text{ch}} = \eta_{\text{dis}} = 0.95$) within $10^{-6}\text{ kWh}$.
* **`test_no_physical_violations`:** Audits all 5,760 test intervals across all 5 controllers for zero SoC bound violations (`10%–90%`), zero inverter power violations, zero illegal grid export, and zero simultaneous charge/discharge steps.
* **`test_economic_dominance`:** Asserts $\text{Oracle} \le \text{MPC} < \text{Rule-Based} < \text{No-BESS}$.

---

## 10. Roadmap
* **Apparent Power (`kVA`) & Power Factor Audit:** Extend the tariff engine to incorporate reactive power (`kVarh`) and power-factor penalties below `0.90`.
* **Solar PV + BESS Co-Optimization:** Add rooftop PV generation profiles to evaluate stacked self-consumption + peak-shaving ROI.
* **Deep RL Controller (v2):** Wrap `BESSEnv` in a Gymnasium interface to benchmark PPO/SAC against HiGHS Supervisory MPC.