# PeakForge (Steel EMS) — Industrial Load Forecasting & BESS Peak-Shaving Optimizer

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SciPy HiGHS](https://img.shields.io/badge/Solver-HiGHS%20MILP%2FLP-1f5fae)](https://highs.dev/)
[![Stable-Baselines3](https://img.shields.io/badge/Deep%20RL-SAC%20(SB3)-EE4C2C?logo=pytorch&logoColor=white)](https://stable-baselines3.readthedocs.io/)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%20%2B%20TS%20%2B%20ECharts-61DAFB?logo=react&logoColor=black)](https://react.dev/)

An end-to-end **Forecast-then-Optimize Energy Management System (EMS)** engineered for an industrial steel plant (**UCI Steel Industry Energy Consumption Dataset #851**). The platform combines a **2-Regime Conformalized Quantile XGBoost** load forecaster, a **carbon-aware HiGHS Supervisory Model Predictive Controller (MPC)**, a closed-loop real-time peak tracker, a **Deep Reinforcement Learning (SAC)** benchmark controller, and an interactive **React + ECharts** landing page and control room to minimize Time-of-Use (ToU) energy charges, monthly peak-demand ratchets, and grid carbon emissions without disrupting arc-furnace production.

---

## 1. Executive Summary & Business Impact

Industrial Commercial & Industrial (C&I) electricity bills are governed by three interacting drivers:
1. **Time-of-Use (ToU) Energy Charges (`$/kWh`):** Power costs 3× more during afternoon peak windows (`$0.26/kWh`) than overnight/weekends (`$0.08/kWh`).
2. **Monthly Peak Demand Ratchet (`$/kW`):** Utilities bill **$18/kW** based on the *single highest 15-minute grid import* recorded during the entire billing month. One unmitigated arc-furnace spike permanently ratchets up the month's bill.
3. **Marginal Grid Carbon Intensity (`gCO₂/kWh`):** Evening peaker ramps carry significantly higher emissions (`540–560 gCO₂/kWh`) than overnight baseload (`360–385 gCO₂/kWh`), exposing heavy industry to Scope 2 carbon pricing.

**PeakForge** optimizes all three using a behind-the-meter Battery Energy Storage System (BESS):
- **10.35% total bill reduction** (`$4,843` saved over the 2-month Nov–Dec holdout; `~$29,000/yr` annualized) on a default `500 kWh / 250 kW` BESS—**more than 2× the savings** of a standard industrial rule-based controller (`4.77%`).
- **78.7 kW peak demand shaved** (`612.7 kW → 534.0 kW` average monthly peak) across both HiGHS Supervisory MPC and the trained Deep RL (SAC) agent.
- **Exact LP vs. Model-Free Deep RL Benchmark:** A Soft Actor-Critic (SAC) agent trained with incremental peak-ratchet reward shaping achieves **7.56% savings (`$3,535`)**—beating heuristics by **+58%** and matching MPC's peak cap—while quantifying why exact linear programming still dominates on tight multi-objective ToU + degradation trade-offs.
- **Net Carbon Reduction (`+0.440 t CO₂` avoided at `$0/t`):** Even without a carbon tax, HiGHS MPC lowers Scope 2 emissions by shifting charging into cleaner overnight baseload hours, whereas rule-based heuristics *increase* net emissions (`-0.182 t CO₂`) due to round-trip efficiency losses.
- **4.92-year simple payback** at optimal sizing (`250 kWh / 150 kW` at `$450/kWh` CapEx), dropping to **3.50 years** at 2026 turnkey LFP pricing (`$320/kWh`).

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
        UCI["UCI Steel Dataset #851<br/>15-min Intervals · Jan–Oct Train / Nov–Dec Holdout"]:::data
        TARIFF["Tariff & ESG Profile<br/>ToU Rates · $18/kW Ratchet · 24h Marginal gCO₂/kWh"]:::data
    end

    %% Stage 1: Forecasting
    subgraph ML["Stage 1: Load Forecasting Engine"]
        FE["Feature Engineering<br/>Target-Aligned Lags (24h/7d/14d)<br/>Shift-Jitter Smoothing · KR Holidays"]:::ml
        SHORT["Short-Regime XGBoost<br/>Horizon: 15m – 1h (17.48% wMAPE)"]:::ml
        LONG["Long-Regime XGBoost<br/>Horizon: 1h15m – 24h"]:::ml
        CQR["Horizon-Aware CQR Calibration<br/>P10 / P50 / P90 (83.87% Coverage)"]:::ml
    end

    %% Stage 2: Optimization & Simulation
    subgraph OPT["Stage 2: Supervisory MPC, Deep RL & Physics Engine"]
        HIGHS["HiGHS LP/MILP Solver<br/>ToU + Carbon Price + $18/kW Peak Ratchet<br/>+ Degradation + Terminal SoC Value"]:::opt
        TRACKER["Real-Time Peak Tracker<br/>Closed-Loop Live Cap Guard (380 kW DCT)"]:::opt
        SAC["Deep RL Agent (SB3 SAC)<br/>BESSGymEnv · 11-Dim State · Incremental Peak Reward"]:::opt
        ENV["BESSEnv Physics Simulator<br/>SoC Bounds (10–90%) · 95% Efficiency<br/>No Grid Export · Monthly Ratchet · CO₂ Ledger"]:::opt
        SWEEP["Offline Benchmarks & Pareto Sweep<br/>6 Controllers + 12 CapEx/Payback Configs"]:::opt
    end

    %% Storage / Artifacts
    CACHE[("data/processed/<br/>test_forecasts.npz · sac_bess.zip<br/>benchmark_traces.parquet · benchmark_summary.json<br/>sizing_pareto.json")]:::data

    %% Stage 3: Backend
    subgraph API["Stage 3: FastAPI Backend (:8000)"]
        GET["GET /api/summary<br/>GET /api/traces<br/>GET /api/peak-events"]:::api
        POST["POST /api/sandbox/optimize<br/>Live HiGHS + Carbon Price + Fault Injection"]:::api
    end

    %% Stage 4: Frontend
    subgraph UI["Stage 4: React + TypeScript + ECharts Control Room (:5173)"]
        LAND["Product Landing Page (/landing.html)<br/>Editorial Overview · Direct Launch to Control Room"]:::ui
        MON["Dispatch Monitor<br/>6 Controllers · Week Scrubber · Peak-Jump Table"]:::ui
        BENCH["Benchmarks & Sizing<br/>6-Way Bill & CO₂ Split · CapEx Pareto"]:::ui
        SB["Live HiGHS Sandbox<br/>BESS/CapEx/Carbon Sliders · Surge & Derate Faults"]:::ui
    end

    %% Connections
    UCI --> FE
    FE --> SHORT & LONG
    SHORT & LONG --> CQR
    CQR --> HIGHS & SAC
    CQR --> CACHE
    TARIFF --> HIGHS & SAC & ENV

    HIGHS -->|"SoC Reserve & Target Peak Cap"| TRACKER
    TRACKER -->|"Charge / Discharge Cmd"| ENV
    SAC -->|"Continuous Action [-1, 1]"| ENV
    ENV -->|"Live SoC & Monthly Peak"| HIGHS & SAC
    ENV --> SWEEP
    SWEEP --> CACHE

    CACHE --> GET
    POST <-->|"Live 1-Week Solve"| HIGHS

    LAND --> MON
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
- **Weekly Schedule Dominates Daily:** `Lag 7d` ($r = 0.679$) and `Lag 14d` ($r = 0.663$) correlate more strongly with furnace load than `Lag 24h` ($r = 0.613$).
- **Hidden Holiday Anomalies:** 12 weekday "idle" days in the dataset corresponded to South Korean public holidays and plant shutdowns (Seollal, Labor Day, Summer Shutdown, Chuseok). Adding `is_day_off` prevented false-positive furnace predictions on holidays like Christmas.
- **Solving Horizon Dilution:** A single 96-step model under-weighted recent meter readings because 96% of its training rows were long-horizon. Splitting into a **Short Regime (`h=1..4`)** and **Long Regime (`h=5..96`)** cut 1-hour error nearly in half.
- **Natural Noise Floor:** Without an external factory production schedule, 24-hour wMAPE floors near ~35%, motivating calibrated uncertainty intervals (`83.87%` empirical coverage on the `P10–P90` band) and closed-loop real-time control.

---

## 4. Stage 2: Mathematical Formulation, Supervisory MPC & Deep RL

### Carbon-Aware HiGHS Rolling-Horizon Optimization (`optimizer/milp_solver.py`)

At each re-optimization step (every 1 hour, over a 24-hour horizon $H = 96$ with $\Delta t = 0.25\text{ h}$), the solver minimizes total electricity cost, carbon liability, battery degradation, and monthly peak demand while rewarding terminal reserve energy:

$$\min_{p^{\text{ch}},\, p^{\text{dis}},\, p^{\text{grid}},\, e,\, p^{\text{peak}}} \sum_{t=0}^{H-1} \left( c^{\text{eff}}_t \, p^{\text{grid}}_t \, \Delta t + c^{\text{deg}} \, p^{\text{dis}}_t \, \Delta t \right) + c^{\text{dem}} \, p^{\text{peak}} - v^{\text{term}} \, e_{H-1}$$

where the effective grid import price linearly folds in marginal Scope 2 carbon pricing without adding extra MILP variables:

$$c^{\text{eff}}_t = c^{\text{ToU}}_t + \frac{g^{\text{CO}_2}_t}{10^6} \cdot p^{\text{carbon}}$$

with $g^{\text{CO}_2}_t$ denoting the 24-hour marginal grid carbon intensity (`360–560 gCO₂/kWh`) and $p^{\text{carbon}} \in [\$0, \$150/\text{t CO}_2]$ controlled live in the Sandbox.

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
- **Open-Loop Failure:** Executing fixed 1-hour discharge commands from the forecast matched the Oracle on ToU energy arbitrage (`~$22,044`), but *lost* to the Rule-Based heuristic on peak shaving (`596 kW` vs. `557 kW`) because it ignored unforecast real-time furnace spikes.
- **Supervisory MPC + Real-Time Peak Tracker:** HiGHS acts as the supervisory planner—setting optimal charging windows, SoC reserves (via terminal SoC shadow price $v^{\text{term}} = \$0.14/\text{kWh}$ and Monthly Demand Target $P^{\text{DCT}} = 380\text{ kW}$), and a `target_peak_kw` cap. At every 15-minute tick, a closed-loop inverter tracker compares live plant load against `max(peak_so_far_kw, target_peak_kw)`, immediately curtailing charging or boosting discharge to hold the peak cap. This **more than doubled** MPC savings (`5.53% → 10.35%`).

### Deep Reinforcement Learning Benchmark (`optimizer/rl_env.py`, `optimizer/train_rl.py`)
To benchmark exact linear programming against model-free continuous control on identical plant physics:
- **Gymnasium Environment (`BESSGymEnv`):** Exposes an **11-dimensional normalized observation space** (SoC %, live load, monthly peak-so-far, ToU price, hourly CO₂ intensity, cyclical hour $\sin/\cos$, weekend indicator, and 1h P50 / 1h P90 / 4h P50 forecast features) and a continuous action space $a \in [-1, 1]$ mapped to feasible inverter charge/discharge bounds.
- **Incremental Peak-Ratchet Reward Shaping:** Instead of sparse end-of-month demand penalties, the agent receives the exact marginal billing cost at every 15-minute step:
  $$r_t = -\frac{c^{\text{ToU}}_t p^{\text{grid}}_t \Delta t + c^{\text{carbon}}_t + c^{\text{deg}}_t + c^{\text{dem}} \cdot \max\left(0,\, p^{\text{grid}}_t - P^{\text{ratchet}}_{t-1}\right)}{100}$$
- **Training Discipline:** Trained with **Stable-Baselines3 Soft Actor-Critic (SAC)** (`MlpPolicy`, $\gamma = 0.995$, `150,000` timesteps, 1-week rolling episodes) strictly on **January–October** data (`29,184` intervals) with zero leakage from the November–December holdout set, then evaluated deterministically inside `BESSEnv`.

---

## 5. Empirical Benchmarks & 2026 Industry Comparison

### 6-Way Controller Benchmark (Nov–Dec Holdout, `500 kWh / 250 kW` BESS, `$0/t CO₂`)

| Controller | ToU Energy | Demand Charge | Degradation | Total Bill | Avg Monthly Peak | Cycles (EFC) | Savings vs. No-BESS | CO₂ Avoided |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No-BESS Baseline** | $24,719.24 | $22,057.92 | $0.00 | **$46,777.16** | 612.7 kW | 0.0 | — | 0.000 t |
| **Rule-Based Heuristic** | $24,240.41 | $20,057.04 | $246.17 | **$44,543.62** | 557.1 kW | 12.3 | $2,233.54 (**4.77%**) | -0.182 t |
| **Deep RL (SAC)** | $23,033.21 | $19,222.56 | $986.60 | **$43,242.37** | **534.0 kW** | 49.3 | $3,534.79 (**7.56%**) | +0.105 t |
| **Quantile-MPC (P90)** | $22,095.30 | $19,222.56 | $647.16 | **$41,965.03** | **534.0 kW** | 32.4 | $4,812.13 (**10.29%**) | +0.415 t |
| **P50-MPC (Supervisory)** | $22,077.40 | $19,222.56 | $633.84 | **$41,933.80** | **534.0 kW** | 31.7 | **$4,843.36 (10.35%)** | **+0.440 t** |
| **Oracle (Perfect Foresight)** | $22,098.78 | $13,212.68 | $714.28 | **$36,025.73** | 367.0 kW | 35.7 | $10,751.43 (**22.98%**) | +0.596 t |

> **Exact Optimization vs. Deep RL & ESG Takeaways:**
> - **SAC beats heuristics decisively** (`+58%` higher net savings) and learns the monthly peak-ratchet cliff well enough to tie HiGHS MPC's exact `534.0 kW` average monthly peak.
> - **Why HiGHS MPC still wins:** SAC over-cycled the battery (`49.3 EFC` vs. `31.7 EFC`), paying `$352` more in degradation and conceding `~$956` on ToU arbitrage. Exact LP/MILP remains superior when hard physical constraints and tight multi-objective cost trade-offs are known analytically.
> - **Carbon Alignment:** Even at `$0/tonne CO₂`, `rule_based` *increased* net emissions (`-0.182 t CO₂`) because 90.25% round-trip efficiency losses outweighed blind scheduling, while `p50_mpc` naturally avoided `+0.440 t CO₂` by charging during cleaner overnight baseload hours.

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
- **Bill Reduction:** Real-world grid-only C&I BESS deployments (Peak Shaving + ToU, without Solar/Diesel) achieve **10%–17%** bill cuts. Our **10.35%** result sits squarely inside industry reality.
- **CapEx & Payback:** At 2026 turnkey LFP pricing (`~$320/kWh`, configurable via live slider in the Sandbox), payback for `500 kWh / 250 kW` drops from `7.79 yrs → 5.54 yrs`, and `250 kWh / 150 kW` drops to `3.50 yrs`.

---

## 6. FastAPI Backend & API Reference (`backend/main.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/summary` | Returns Stage 1 forecast metrics, 6-way benchmark table (including `rl_sac` and `co2_avoided_tonnes`), default `PlantSimulationConfig`, total test weeks, and the 12-point `sizing_pareto` archive. |
| `GET` | `/api/traces?controller=p50_mpc&week_index=0` | Returns 672 15-minute dispatch records (`actual_kw`, `p50_kw`, `p90_kw`, `p_grid_kw`, `p_charge_kw`, `p_discharge_kw`, `soc_pct`, `peak_ratchet_kw`, `co2_kg`, `carbon_cost_usd`) for any of the 6 controllers (`no_bess`, `rule_based`, `p50_mpc`, `quantile_mpc`, `rl_sac`, `oracle`) and selected week. |
| `GET` | `/api/peak-events?controller=p50_mpc` | Auto-detects every timestamp where the monthly peak ratchet jumped by `> 15 kW`, returning week index, jump magnitude, and battery SoC. |
| `POST` | `/api/sandbox/optimize` | Runs live carbon-aware HiGHS optimization on a selected week with custom BESS/Tariff parameters, **Carbon Price (`carbon_price_per_tonne`, `$0–$150/t CO₂`)**, optional **Fault Injection** (`spike_pct`, `inverter_derate_pct`), and split annualization (`52×` weekly energy/degradation/carbon savings + `12×` monthly demand-charge savings) for accurate ROI and payback. |

---

## 7. Project Structure

```text
industrial-ems/
├── config.py                     # Pydantic BESSConfig, TariffConfig (incl. 24h CO₂ & carbon price), PlantSimulationConfig
├── forecasting/                  # Stage 1: 2-regime XGBoost + CQR training & evaluation
├── optimizer/
│   ├── battery_env.py            # Stateful BESSEnv physics, ToU pricing, CO₂ ledger & billing KPIs
│   ├── milp_solver.py            # Carbon-aware HiGHS rolling-horizon LP/MILP solver
│   ├── rule_based.py             # Threshold-based peak-shaving heuristic
│   ├── rl_env.py                 # Continuous-action Gymnasium environment (BESSGymEnv)
│   ├── train_rl.py               # Stable-Baselines3 SAC training pipeline (Jan–Oct split)
│   ├── run_benchmarks.py         # 6-way closed-loop simulator & artifact generator
│   └── sizing_sweep.py           # 12-point CapEx / Payback Pareto sweep
├── backend/
│   └── main.py                   # FastAPI server (cached traces + live carbon-aware HiGHS sandbox)
├── frontend/                     # React + TypeScript + Vite + ECharts Control Room
│   ├── landing.html              # Product landing page (default Vite dev entry point)
│   ├── index.html                # Control Room application entry
│   ├── src/
│   │   ├── App.tsx               # Dispatch Monitor (6 controllers), Benchmarks (w/ CO₂) & Live Sandbox
│   │   ├── dashboard.css         # Editorial light-mode SCADA design system
│   │   ├── types.ts              # Shared TypeScript interfaces
│   │   └── components/EChart.tsx # Responsive ResizeObserver ECharts wrapper
│   └── vite.config.ts            # Multi-page build config launching /landing.html
├── tests/
│   └── test_engine.py            # Pytest physics, conservation & economic dominance suite
└── data/processed/               # Cached forecasts, sac_bess.zip, benchmark traces & Pareto JSON
```

---

## 8. Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+

### 1. Backend, Deep RL Training & Optimization Engine
```bash
# Install Python dependencies
pip install numpy pandas scipy scikit-learn xgboost fastapi uvicorn pydantic pyarrow pytest gymnasium stable-baselines3 torch

# (Optional) Train the Deep RL (SAC) agent on Jan–Oct data -> data/processed/sac_bess.zip
python -m optimizer.train_rl

# Run the 6-way benchmark and 12-point sizing Pareto sweep
python -m optimizer.run_benchmarks
python -m optimizer.sizing_sweep

# Run the automated physics & economic verification suite
python -m pytest -v

# Start the FastAPI server on http://localhost:8000
uvicorn backend.main:app --reload --port 8000
```
*(For NVIDIA GPU training on Windows/Linux, install PyTorch from the CUDA wheel index, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu126`.)*

Interactive Swagger API docs are available at `http://localhost:8000/docs`.

### 2. Frontend Landing Page & Control Room
```bash
cd frontend
npm install
npm run dev
```
Vite opens directly to the product landing page at **`http://localhost:5173/landing.html`**, with one-click navigation into the live Control Room at **`http://localhost:5173/`**.

---

## 9. Verification Suite (`tests/test_engine.py`)

Run `python -m pytest -v` to validate:
- **`test_bess_energy_conservation`:** Verifies exact asymmetric charge/discharge efficiency physics ($\eta_{\text{ch}} = \eta_{\text{dis}} = 0.95$) within $10^{-6}\text{ kWh}$.
- **`test_no_physical_violations`:** Audits all 5,760 test intervals across the benchmark controllers for zero SoC bound violations (`10%–90%`), zero inverter power violations, zero illegal grid export, and zero simultaneous charge/discharge steps.
- **`test_economic_dominance`:** Asserts $\text{Oracle} \le \text{MPC} < \text{Rule-Based} < \text{No-BESS}$ (with Deep RL SAC verified between Rule-Based and Supervisory MPC in the 6-way benchmark).

---

## 10. Roadmap
- **Apparent Power (`kVA`) & Power Factor Audit:** Extend the tariff engine to incorporate reactive power (`kVarh`) and power-factor penalties below `0.90`.
- **Solar PV + BESS Co-Optimization:** Add rooftop PV generation profiles to evaluate stacked self-consumption + peak-shaving ROI.
- **One-Command Containerization & Live Cloud Demo:** Package FastAPI + Vite in `docker-compose.yml` and deploy the frontend (Vercel) + backend (Render) for public interactive demos.
- **Executive Report Export:** Add one-click CSV / PDF report export from the Benchmarks and Live Sandbox views.