# VoltGuard — Industrial 4-Quadrant EMS, Safe-RL Market Optimizer & Autonomous Energy Copilot

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![CLARABEL + HiGHS](https://img.shields.io/badge/Solvers-CLARABEL%20SOCP%20%2B%20HiGHS%20LP-1f5fae)](https://clarabel.org/)
[![Safe-RL + Chronos-2](https://img.shields.io/badge/ML-XGBoost%20%7C%20Beta--PPO%20%7C%20Chronos--2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gemini + MCP Copilot](https://img.shields.io/badge/Copilot-Gemini%20API%20%2B%2011%20MCP%20Tools-0e8476)](https://ai.google.dev/)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%20%2B%20TS%20%2B%20ECharts-61DAFB?logo=react&logoColor=black)](https://react.dev/)

An end-to-end **Behind-the-Meter Industrial Energy Management System (EMS)** engineered for heavy industry and validated on the **UCI Steel Industry Energy Consumption Dataset #851**. VoltGuard combines **4-Quadrant Apparent Power (`kVA`) SOCP optimization (`CLARABEL`)**, **carbon-aware active-power supervisory MPC (`HiGHS`)**, **2-Regime Conformalized XGBoost + zero-shot Chronos-2 forecasting**, a **Beta-PPO Safe-RL Solar PV & OpenADR market agent**, a **BYOD utility-bill & CFO PDF onboarding pipeline**, and an **autonomous 11-tool MCP/SSE Energy Copilot** with Human-in-the-Loop (HITL) dispatch governance and persistent SQLite sessions.

---

## 1. Executive Summary & Business Impact

Commercial & Industrial (C&I) electricity bills are driven by four coupled physical and tariff constraints:
1. **Time-of-Use (ToU) & Spot Energy Charges (`$/kWh`):** Afternoon peak power costs 3× overnight baseload, while volatile spot markets and OpenADR curtailment events create stacked revenue opportunities.
2. **Monthly Peak Demand Ratchets (`$/kW` & `$/kVA`):** Utilities bill **$18/kW** (or **$/kVA** apparent power) on the single highest 15-minute interval of the month—one unmitigated arc-furnace spike permanently ratchets up the bill.
3. **Power Factor Penalties (`PF < 0.90`):** Inductive furnace loads draw heavy reactive power (`kVAr`), triggering utility `kVArh` penalties unless the inverter supplies 4-quadrant reactive compensation within its circular capability limit ($P^2 + Q^2 \le S_{\max}^2$).
4. **Marginal Grid Carbon Intensity (`gCO₂/kWh`):** Evening peaker ramps carry significantly higher Scope 2 emissions (`540–560 gCO₂/kWh`) than overnight baseload (`360–385 gCO₂/kWh`).

### Verified Platform Capabilities
- **4-Quadrant Apparent Power (`P` & `Q`) Control (`CLARABEL`):** Enforces $P^2 + Q^2 \le S_{\max}^2$ and recovers $\text{PF} \ge 0.90$ across a 7-controller benchmark (`dfl_conformal_socp`, `xgb_indep_socp`, 4Q Oracle, etc.), paired with 2D conformal reserves and live 1-week counterfactuals.
- **Proven Active-Power Holdout Savings (`HiGHS` + `SAC`):** **10.35% total bill reduction** (`$4,843` saved over Nov–Dec; `~$29,000/yr` annualized) on a `500 kWh / 250 kW` BESS—more than **2×** a standard heuristic (`4.77%`)—with **78.7 kW** peak demand shaved (`612.7 → 534.0 kW`), **`+0.440 t CO₂`** avoided even at `$0/t`, and **3.50-year simple payback** at 2026 LFP pricing (`$320/kWh`, `250 kWh / 150 kW`).
- **Shielded Solar PV + OpenADR Safe-RL (`Beta-PPO`):** Autonomously sets OpenADR curtailment bids, pre-charge SoC targets, and peak floors from online-corrected PV/spot forecasts while a hard **CLARABEL physics safety filter** clamps unsafe bids to guarantee `0%` PF violations and circular capability compliance.
- **Day-1 Cold-Start & SCADA Watchdog:** Zero-shot **Chronos-2** forecasting handles newly onboarded plants before promoting to 30-day trained XGBoost; a deterministic **SCADA Power-Quality Watchdog** flags capacitor trips and lagging PF drift in ~10 ms.
- **BYOD Plant Onboarding & CFO PDF Export:** Compiles raw utility bill PDFs/text and 15-minute AMR meter CSVs into a 4-size CLARABEL sweep and a downloadable **Executive CFO Feasibility PDF**.
- **Autonomous 11-Tool Energy Copilot (`SSE` + `HITL` + `SQLite`):** Streams live tool execution, proactively scans plant telemetry for alerts, proposes physics-checked HITL dispatch cards (**Approve / Dismiss** with JSONL audit logging), syncs UI tabs/sliders bidirectionally, accepts drag-and-drop PDF/CSV files in chat, persists multi-turn threads in SQLite, and passes **11/11** live Gemini evaluation scenarios.

---

## 2. System Architecture

```mermaid
flowchart TD
    classDef data fill:#1e293b,stroke:#475569,color:#f8fafc
    classDef ml fill:#0f172a,stroke:#f59e0b,color:#fef3c7
    classDef opt fill:#0f172a,stroke:#10b981,color:#d1fae5
    classDef agent fill:#1e1b4b,stroke:#a78bfa,color:#ede9fe
    classDef api fill:#0f172a,stroke:#38bdf8,color:#e0f2fe
    classDef ui fill:#14181d,stroke:#ff6b2c,color:#ffffff

    subgraph DATA["Data & BYOD Ingestion Layer"]
        UCI["UCI Steel Dataset #851<br/>15-min P & Q · Jan–Oct Train / Nov–Dec Holdout"]:::data
        BYOD["BYOD Plant Onboarding<br/>Utility Bill PDF/Text Compiler · 15-min AMR CSV"]:::data
    end

    subgraph ML["Forecasting & SCADA Diagnostics"]
        XGB["2-Regime XGBoost + CQR<br/>Short (15m–1h: 17.48% wMAPE) · Long (24h)<br/>83.87% Coverage · 2D Conformal Reserves"]:::ml
        CHR["Chronos-2 Zero-Shot Forecaster<br/>Day-1 Cold-Start → 30-Day XGBoost Promotion"]:::ml
        WD["SCADA Power-Quality Watchdog<br/>Cap-Bank Trips · PF Drift · Safety Mode Escalation"]:::ml
    end

    subgraph OPT["Physics Optimization & Safe-RL Engines"]
        CLAR["CLARABEL 4Q-SOCP Solver<br/>P² + Q² <= S_max² · PF >= 0.90 · kVA Ratchet"]:::opt
        PPO["Beta-PPO Safe-RL Market Agent<br/>Solar PV · Spot Volatility · OpenADR Shield"]:::opt
        HIGHS["HiGHS Carbon-Aware Supervisory MPC<br/>+ Real-Time Peak Tracker · SB3 SAC Benchmark"]:::opt
        PDF["Executive CFO Feasibility PDF Builder<br/>4-Size CLARABEL Sweep + PyMuPDF Export"]:::opt
    end

    subgraph AGENT["Autonomous Copilot & MCP Layer"]
        MCP["MCP Tool Registry (11 Verified Tools)<br/>mcp_server/ems_tools.py & server.py"]:::agent
        COP["VoltGuardCopilot ReAct Engine<br/>Gemini 3.5 Flash-Lite (Retry/Failover) + Ollama<br/>8-Step Playbooks · Live SSE Generator"]:::agent
        GOV["HITL Governance & Persistence<br/>Physics-Checked Proposals · JSONL Audit Log<br/>SQLite Multi-Thread Session Store"]:::agent
    end

    subgraph API["FastAPI Backend (:8000)"]
        CORE_API["/api/summary · /api/traces · /api/sandbox/optimize<br/>/api/4q/* · /api/market/simulate · /api/onboarding/*"]:::api
        COP_API["/api/copilot/stream (SSE) · /api/copilot/alerts<br/>/api/copilot/proposals/*/decision · /audit-log<br/>/api/copilot/upload · /api/copilot/sessions"]:::api
    end

    subgraph UI["React + TypeScript + ECharts Control Room (:5173)"]
        TABS["6-Tab Workspace<br/>4-Quadrant · Market & PV · Onboard Plant<br/>Dispatch · Benchmarks · Sandbox"]:::ui
        DRAWER["Interactive Copilot Drawer<br/>Alert Badge · Live Solver Chips · HITL Cards<br/>PDF/CSV Drop · Bidirectional UI Sync · History"]:::ui
    end

    UCI --> XGB & WD
    BYOD --> CHR & CLAR & PDF
    XGB & CHR --> CLAR & PPO & HIGHS
    WD --> CLAR & COP
    CLAR & PPO & HIGHS & PDF --> MCP
    MCP <--> COP
    COP <--> GOV

    CLAR & PPO & HIGHS & PDF --> CORE_API
    COP & GOV & WD --> COP_API

    CORE_API <--> TABS
    COP_API <--> DRAWER
    DRAWER <-->|"Chart Overrides & Slider Sync"| TABS
```

---

## 3. Core Engineering Pillars

### Pillar 1: 2-Regime Conformal Forecasting & Day-1 Cold-Start (`Chronos-2`)
Steel plant load is highly bimodal: ~55% of 15-minute intervals are idle (`< 20 kW`), while active arc-furnace surges hit **628.7 kW**. Iterative error analysis on the Sep–Oct validation split drove three upgrades:

| Iteration | Engineering Upgrade | 15m wMAPE | 1h wMAPE | Overall 24h wMAPE | 80% Band Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v1 Baseline** | Single 96-step XGBoost, origin-only lags | ~38.9% | ~38.9% | 38.88% | 66.19% |
| **v2 Target-Aligned + CQR** | Same-time-of-day lags (`24h/7d/14d`) + Horizon-Aware CQR | ~35.9% | 35.90% | 37.81% | 81.27% |
| **v3 Final (2-Regime)** | Short (`h=1..4`) vs. Long (`h=5..96`), Korean holidays (`is_day_off`), 3-week median, `±30m` shift-jitter smoothing | **17.48%** | **20.53%** | **35.53%** | **83.87%** |

- **2D Conformal Uncertainty Reserves:** Extends scalar quantile bounds to joint active/reactive (`P–Q`) conformal ellipses so the 4Q inverter holds headroom against correlated furnace spikes.
- **Zero-Shot Cold-Start (`Chronos-2`):** New BYOD plants with as little as 7–14 days of meter data launch immediately on Chronos-2 zero-shot forecasts and automatically track readiness for promotion to a site-trained 30-day XGBoost model.

---

### Pillar 2: 4-Quadrant Apparent Power SOCP (`CLARABEL`) & Carbon-Aware Supervisory MPC (`HiGHS`)

#### 4-Quadrant Apparent Power Optimization (`CLARABEL`)
Active-power-only batteries ignore reactive power (`kVAr`), leaving plants exposed to `PF < 0.90` penalties and `kVA` demand ratchets. VoltGuard solves a Second-Order Cone Program (SOCP) via **CLARABEL** enforcing the exact inverter capability circle and apparent-power peak envelope:

$$\sqrt{(p^{\text{bess}}_t)^2 + (q^{\text{bess}}_t)^2} \le S_{\max}, \qquad \sqrt{(p^{\text{grid}}_t)^2 + (q^{\text{grid}}_t)^2} \le S^{\text{peak}}_{\text{month}}, \qquad \text{PF}_t = \frac{p^{\text{grid}}_t}{\sqrt{(p^{\text{grid}}_t)^2 + (q^{\text{grid}}_t)^2}} \ge 0.90$$

- **7-Controller 4Q Benchmark:** Compares `dfl_conformal_socp`, `xgb_indep_socp`, and baseline/oracle variants across monthly `kVA` ratchets, PF violation rates, and total bills.
- **Interactive 4Q Counterfactuals & Peak Autopsy:** Simulates furnace shift moves (e.g., shifting `14:00–18:00` by `+8h`), tariff peak multipliers, inverter $S_{\max}$ upgrades, and enabling/disabling 2D conformal reserves, syncing live dispatch and P–Q capability-circle plots to the **4-Quadrant** view.

#### Carbon-Aware Active-Power Supervisory MPC (`optimizer/milp_solver.py`)
At each hourly re-optimization over a 24-hour horizon ($H = 96$, $\Delta t = 0.25\text{ h}$), HiGHS minimizes electricity cost, Scope 2 carbon liability, battery wear, and monthly peak demand while valuing terminal reserve energy:

$$\min_{p^{\text{ch}},\, p^{\text{dis}},\, p^{\text{grid}},\, e,\, p^{\text{peak}}} \sum_{t=0}^{H-1} \left( c^{\text{eff}}_t \, p^{\text{grid}}_t \, \Delta t + c^{\text{deg}} \, p^{\text{dis}}_t \, \Delta t \right) + c^{\text{dem}} \, p^{\text{peak}} - v^{\text{term}} \, e_{H-1}$$

$$c^{\text{eff}}_t = c^{\text{ToU}}_t + \frac{g^{\text{CO}_2}_t}{10^6} \cdot p^{\text{carbon}}, \quad p^{\text{carbon}} \in [\$0, \$150/\text{t CO}_2]$$

Paired with a **Closed-Loop Real-Time Peak Tracker** (holding `max(peak_so_far_kw, target_peak_kw)` on every 15-minute tick with $v^{\text{term}} = \$0.14/\text{kWh}$ and $P^{\text{DCT}} = 380\text{ kW}$), supervisory control more than doubled open-loop MPC savings (`5.53% → 10.35%`).

---

### Pillar 3: SCADA Power-Quality Watchdog, Solar PV & OpenADR Safe-RL (`Beta-PPO`)
- **SCADA Watchdog (`diagnose_pq_faults`, `audit_power_quality_anomalies`):** Classifies power-quality faults (capacitor-bank trips, inductive drift, out-of-ellipse conformal anomalies) and escalates inverter dispatch posture (`NORMAL_4Q_SOCP` → `CONSERVATIVE_RESERVE_GUARD` → `SAFE_PASSIVE_FALLBACK`).
- **Beta-PPO Safe-RL Market Agent (`/api/market/simulate`):** Sets OpenADR curtailment bids, pre-charge SoC targets, and peak floor multipliers from online-corrected PV and spot-price forecasts.
- **Hard CLARABEL Safety Filter:** Audits every RL or manual bid against P–Q headroom and SoC duration limits (`APPROVED_FULL_BID`, `CLAMPED_FOR_PQ_CAPABILITY`, `CLAMPED_FOR_SOC_DURATION`), guaranteeing `0%` PF violations and 4Q capability compliance.
- **3-Way AI Benchmark & 5-Stream Value Stack:** Quantifies **Beta-PPO + CLARABEL Shield** vs. **Static MPC** vs. **Unshielded RL** across Solar PV self-consumption, kVA demand shaving, BESS spot arbitrage, PF penalties avoided, OpenADR curtailment payout, and cycle wear.

---

### Pillar 4: BYOD Plant Onboarding & Autonomous 11-Tool Energy Copilot

#### BYOD Bill Compiler & CFO Feasibility PDF (`onboarding/`)
- Parses uploaded utility bill PDFs (PyMuPDF + Gemini/regex extraction) and 15-minute AMR CSVs (or a generated 14-day foundry dataset).
- Runs a 4-size CLARABEL 4Q sweep, SCADA watchdog check, and cold-start lifecycle audit, outputting a downloadable **Executive CFO PDF Report** (`/api/onboarding/report/{report_id}`).

#### Autonomous & Interactive Copilot (`agents/copilot.py`, `agents/autonomy.py`, `agents/sessions.py`)
- **11 Verified Tools (1:1 Parity Across ReAct Copilot & MCP Server):**

| # | Tool Name | Engineering Role |
| :---: | :--- | :--- |
| 1 | `compare_4q_controllers` | Audits the 7-controller 4Q Nov–Dec holdout benchmark |
| 2 | `diagnose_peak_ratchet` | Autopsies monthly `kVA` demand gaps & inverter saturation root causes |
| 3 | `run_4q_counterfactual` | Solves 1-week CLARABEL 4Q counterfactuals & returns live chart payloads |
| 4 | `audit_power_quality_anomalies` | Audits lagging PF violations and 2D conformal anomaly intervals |
| 5 | `diagnose_pq_faults` | Runs the SCADA PQ watchdog and reports dispatch safety posture |
| 6 | `recommend_bess_sizing` | Recommends optimal 4Q `kWh / kVA` hardware under CapEx & payback caps |
| 7 | `run_market_pv_adr_simulation` | Runs Beta-PPO Safe-RL + CLARABEL shield for Solar PV, spot & OpenADR |
| 8 | `run_cold_start_forecast` | Evaluates Day-1 Chronos-2 zero-shot readiness vs. 30-day XGBoost promotion |
| 9 | `compile_utility_tariff_from_text` | Compiles unstructured tariff text/PDFs into validated structured rates |
| 10 | `run_byod_feasibility_and_report` | Executes end-to-end BYOD sizing sweep and generates a downloadable CFO PDF |
| 11 | `propose_dispatch_action` | Creates physics-checked (`P² + Q² <= S_max²`) HITL operator approval cards |

- **Resilient Gemini API & Local Ollama Support:** Defaults to **`gemini-3.5-flash-lite`** via `parametersJsonSchema` and `x-goog-api-key` auth, with exponential backoff, 25 s per-attempt timeout, multi-model failover (`gemini-4-hydrogen`, `gemini-helium`, `gemini-3.8-flash`), `thinkingLevel: "low"`, and `thoughtSignature` preservation—plus full local Ollama fallback.
- **Live SSE Streaming & Autonomous Playbooks:** Streams `status`, `tool_start`, `tool_done` (with exact millisecond timings), `proposal`, and `done` events over `POST /api/copilot/stream` with a live **Stop** button and 8-step multi-tool playbooks (e.g., fault detection → reserve counterfactual → HITL proposal).
- **Proactive Watchdog Alerts & HITL Governance:** `GET /api/copilot/alerts` scans telemetry (~10 ms, zero LLM cost) to display an alert badge on the top-bar **Copilot** button with 1-click **Investigate & mitigate**. Operational dispatch recommendations render inline **Approve & apply / Dismiss** cards logged to `data/processed/copilot_audit_log.jsonl`.
- **Bidirectional Control Room Control & In-Drawer File Drop:** One-click buttons push counterfactual charts to **4-Quadrant**, sync sliders and trigger live runs on **Market & PV**, download **CFO PDFs**, or drop utility PDFs / 15-min CSVs directly into the drawer (`POST /api/copilot/upload`), followed by context-aware next-step chips.
- **SQLite Persistent Conversation Threads:** Saves every exchange, solver trace, chart payload, and updated HITL decision in `data/processed/copilot_sessions.db` (WAL mode), supporting **+ New** (with automatic snapshot persistence), **History** browsing, deletion, and full context continuation across reloads.

---

## 4. Empirical Active-Power Benchmarks & Sizing Analysis

### 6-Way Active-Power Controller Benchmark (Nov–Dec Holdout, `500 kWh / 250 kW` BESS, `$0/t CO₂`)

| Controller | ToU Energy | Demand Charge | Degradation | Total Bill | Avg Monthly Peak | Cycles (EFC) | Savings vs. No-BESS | CO₂ Avoided |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No-BESS Baseline** | $24,719.24 | $22,057.92 | $0.00 | **$46,777.16** | 612.7 kW | 0.0 | — | 0.000 t |
| **Rule-Based Heuristic** | $24,240.41 | $20,057.04 | $246.17 | **$44,543.62** | 557.1 kW | 12.3 | $2,233.54 (**4.77%**) | -0.182 t |
| **Deep RL (SAC)** | $23,033.21 | $19,222.56 | $986.60 | **$43,242.37** | **534.0 kW** | 49.3 | $3,534.79 (**7.56%**) | +0.105 t |
| **Quantile-MPC (P90)** | $22,095.30 | $19,222.56 | $647.16 | **$41,965.03** | **534.0 kW** | 32.4 | $4,812.13 (**10.29%**) | +0.415 t |
| **P50-MPC (Supervisory)** | $22,077.40 | $19,222.56 | $633.84 | **$41,933.80** | **534.0 kW** | 31.7 | **$4,843.36 (10.35%)** | **+0.440 t** |
| **Oracle (Perfect Foresight)** | $22,098.78 | $13,212.68 | $714.28 | **$36,025.73** | 367.0 kW | 35.7 | $10,751.43 (**22.98%**) | +0.596 t |

### BESS Sizing & CapEx Pareto Sweep (`optimizer/sizing_sweep.py`, `$450/kWh` Baseline)

| Capacity | Inverter Power | CapEx (`$450/kWh`) | Avg Monthly Peak | Annual Savings | Simple Payback (`$450` / `$320` LFP) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **250 kWh** | **150 kW** | $112,500 | 534.0 kW | $22,845 | **4.92 yrs / 3.50 yrs** *(Fastest)* |
| 500 kWh | 150 kW | $225,000 | 533.2 kW | $28,870 | 7.79 yrs / 5.54 yrs |
| 500 kWh | 250 kW | $225,000 | 534.0 kW | $28,873 | 7.79 yrs / 5.54 yrs |
| **750 kWh** | **150 kW** | $337,500 | **496.0 kW** | $42,757 | **7.89 yrs / 5.61 yrs** *(Peak Knee)* |
| 1000 kWh | 250 kW | $450,000 | 491.1 kW | $49,743 | 9.05 yrs / 6.44 yrs |

> **Key Engineering Takeaways:**
> - **Exact LP/SOCP vs. Unshielded RL:** SAC beats rule-based heuristics by **+58%** and matches MPC's `534.0 kW` peak, but over-cycles (`49.3` vs. `31.7 EFC`), proving why combining RL market policies with a hard convex optimization shield (`Beta-PPO + CLARABEL`) captures the best of both paradigms.
> - **Inverter Rate-Limiting Effect:** At identical energy capacity (`750 kWh`), a `150 kW` inverter beat `250 kW` (`496.0 kW` vs. `533.2 kW` peak) by naturally conserving SoC during ToU arbitrage for multi-hour furnace surges.

---

## 5. FastAPI Backend & API Reference (`backend/main.py`)

| Domain | Method & Endpoint | Description |
| :--- | :--- | :--- |
| **Active-Power EMS** | `GET /api/summary`, `/api/traces`, `/api/peak-events` | Forecast KPIs, 6-way benchmarks, 15-min dispatch traces, and peak-jump logs |
| **HiGHS Sandbox** | `POST /api/sandbox/optimize` | Live 1-week carbon-aware HiGHS solve with BESS/tariff/carbon sliders & fault injection |
| **4-Quadrant SOCP** | `GET /api/4q/*`, `POST /api/4q/*` | 7-way 4Q benchmarks, SCADA watchdog, P–Q capability traces & live CLARABEL counterfactuals |
| **Market, PV & ADR** | `POST /api/market/simulate` | Beta-PPO Safe-RL vs. Static MPC vs. Unshielded RL + CLARABEL ADR safety filter |
| **BYOD & CFO PDF** | `POST /api/onboarding/*`, `GET /api/onboarding/report/{id}` | Utility PDF/CSV onboarding, 4-size CLARABEL sweep & executive CFO PDF download |
| **Copilot Core** | `GET /api/copilot/status`, `POST /api/copilot/ask` | Provider health, 11-tool registry & synchronous ReAct endpoint (eval-compatible) |
| **Copilot Streaming** | `POST /api/copilot/stream` | Live Server-Sent Events (`status`, `tool_start`, `tool_done`, `proposal`, `done`) with persistence |
| **Proactive Alerts** | `GET /api/copilot/alerts?week_index=2&month=11` | ~10 ms deterministic SCADA fault, PF dip & peak-ratchet alert scanner |
| **HITL Governance** | `POST /api/copilot/proposals/{id}/decision`, `GET /api/copilot/audit-log` | Operator Approve/Dismiss decisions synced to SQLite sessions & JSONL audit ledger |
| **In-Drawer Drop** | `POST /api/copilot/upload` | Multipart utility PDF / 15-min CSV analysis directly inside the Copilot chat thread |
| **Session Store** | `GET/POST /api/copilot/sessions`, `GET/DELETE /api/copilot/sessions/{id}`, `POST /api/copilot/sessions/snapshot` | List, create, load, snapshot-save, and delete persistent SQLite conversations |

---

## 6. Project Structure

```text
industrial-ems/
├── config.py                       # Pydantic BESSConfig, TariffConfig (ToU + 24h CO₂), PlantSimulationConfig
├── forecasting/                    # 2-regime XGBoost + CQR, 2D conformal reserves & Chronos-2 cold-start
├── optimizer/
│   ├── battery_env.py              # Stateful BESSEnv physics, ToU pricing, CO₂ ledger & billing KPIs
│   ├── milp_solver.py              # Carbon-aware HiGHS rolling-horizon LP/MILP solver
│   ├── rule_based.py               # Threshold-based peak-shaving heuristic
│   ├── rl_env.py                   # Continuous-action Gymnasium environment (BESSGymEnv)
│   ├── train_rl.py                 # Stable-Baselines3 SAC training pipeline (Jan–Oct split)
│   ├── run_benchmarks.py           # 6-way closed-loop simulator & artifact generator
│   └── sizing_sweep.py             # 12-point CapEx / Payback Pareto sweep
├── onboarding/
│   ├── bill_compiler.py            # Utility bill PDF/text tariff compiler (PyMuPDF + Gemini/regex)
│   ├── byod_pipeline.py            # End-to-end BYOD CSV ingestion, 4-size CLARABEL sweep & watchdog
│   └── cfo_report.py               # Executive CFO Feasibility PDF generator
├── mcp_server/
│   ├── ems_tools.py                # 11 verified physics, CLARABEL, Safe-RL, BYOD & HITL tool implementations + schemas
│   └── server.py                   # Model Context Protocol (MCP) server exposing all 11 tools
├── agents/
│   ├── copilot.py                  # VoltGuardCopilot (Gemini retry/failover, Ollama, SSE ask_stream, 8-step playbooks)
│   ├── autonomy.py                 # Physics-checked HITL proposals, JSONL audit log, watchdog scanner, UI actions & follow-ups
│   └── sessions.py                 # SQLite WAL persistent conversation & snapshot store
├── backend/
│   └── main.py                     # FastAPI server (4Q, Market/PV, BYOD, Legacy EMS & Autonomous Copilot APIs)
├── frontend/                       # React + TypeScript + Vite + ECharts Control Room
│   ├── landing.html                # Product landing page (default Vite dev entry)
│   ├── index.html                  # Control Room application entry
│   └── src/
│       ├── App.tsx                 # 6-tab shell, proactive alert badge, Dispatch/Benchmarks/Sandbox & Copilot wiring
│       ├── types.ts                # Shared TypeScript contracts (4Q, Market, BYOD, SSE, HITL, Sessions)
│       ├── fourq/                  # FourQuadrantView.tsx, CopilotDrawer.tsx (SSE/HITL/Upload/History), charts & CSS
│       ├── market/                 # MarketView.tsx (Beta-PPO Safe-RL, slider sync preset, 5-stream stack)
│       ├── onboarding/             # OnboardingView.tsx (BYOD utility PDF/CSV onboarding & CFO PDF export)
│       └── components/EChart.tsx   # Responsive ResizeObserver ECharts wrapper
├── scripts/
│   └── eval_copilot.py             # Tier 1 tool-context parity & Tier 2 11-scenario live LLM evaluation harness
├── tests/
│   ├── test_engine.py              # Physics conservation, zero-violation & economic dominance suite
│   ├── test_copilot_wiring.py      # Tool schema/function parity & backend wiring tests
│   ├── test_copilot_autonomy.py    # HITL physics guard, alert scanner, audit log & file upload tests
│   └── test_copilot_sessions.py    # SQLite conversation persistence, context resumption & proposal sync tests
└── data/processed/                 # Cached forecasts, benchmark artifacts, copilot_sessions.db & copilot_audit_log.jsonl
```

---

## 7. Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+
- A Google AI Studio API key (`GEMINI_API_KEY`) for cloud Copilot inference, or local [Ollama](https://ollama.com/) (`qwen2.5:7b` / `qwen3.5:9b`) for offline mode.

### 1. Environment Configuration
Create a `.env` file in the repository root (`backend/main.py`, `agents/copilot.py`, and `onboarding/bill_compiler.py` load it automatically on import):

```env
GEMINI_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 2. Backend, Optimization & MCP Server
```bash
# Install Python dependencies
pip install numpy pandas scipy clarabel cvxpy scikit-learn xgboost fastapi uvicorn pydantic python-dotenv httpx pyarrow pymupdf python-multipart pytest gymnasium stable-baselines3 torch

# (Optional) Regenerate active-power RL model, 6-way benchmarks & Pareto sweep
python -m optimizer.train_rl
python -m optimizer.run_benchmarks
python -m optimizer.sizing_sweep

# Start the FastAPI backend on http://localhost:8000
python -m uvicorn backend.main:app --reload --port 8000
```

Interactive Swagger docs are available at **`http://localhost:8000/docs`**.

You can also interact with VoltGuard Copilot from the CLI:
```bash
python -m agents.copilot --provider gemini --query "Autopsy the November kVA peak ratchet on xgb_indep_socp."
```

### 3. Frontend Landing Page & Control Room
```bash
cd frontend
npm install
npm run dev
```
Vite opens the product landing page at **`http://localhost:5173/landing.html`**, launching directly into the 6-tab Control Room & Autonomous Copilot at **`http://localhost:5173/`**.

---

## 8. Verification & Live Copilot Evaluation Suite

### Automated Backend & Autonomy Unit Tests
```bash
python -m pytest tests/test_engine.py tests/test_copilot_wiring.py tests/test_copilot_autonomy.py tests/test_copilot_sessions.py -v
```
Validates:
- Exact asymmetric charge/discharge physics conservation ($\eta = 0.95$, within $10^{-6}\text{ kWh}$), zero SoC/inverter violations across all 5,760 test intervals, and economic dominance ($\text{Oracle} \le \text{MPC} < \text{Rule-Based} < \text{No-BESS}$).
- 11/11 MCP tool schema-to-function parity and `parametersJsonSchema` compatibility.
- HITL physics envelope blocking (`adr_bid_kw > s_max_kva`), Approve/Dismiss audit logging, proactive alert scanning, in-drawer CSV/PDF upload, and SQLite conversation persistence.

### Two-Tier Copilot Evaluation Harness (`scripts/eval_copilot.py`)
```bash
# Tier 1 (Tool context, token budgets, chart payloads & CFO PDF checks) + Tier 2 (11 live LLM scenarios)
python scripts/eval_copilot.py --mode both --provider gemini --workers 1
```
Verified **11/11 live pass** on `gemini-3.5-flash-lite` across `compare_4q`, `peak_autopsy`, `pq_anomalies`, `counterfactual_4q`, `bess_sizing`, `scada_watchdog`, `market_pv_adr`, `cold_start`, `compile_tariff`, `byod_report`, and `multiturn_context`, saving full traces to `scripts/copilot_eval_report.json`.

### Frontend Type-Check & Production Build
```bash
cd frontend
npx tsc --noEmit
npm run build
```

---

## 9. Roadmap
- **Landing Page Synchronization (`landing.html`):** Update the product overview and capability highlights to showcase all four pillars (4Q-SOCP, SCADA Watchdog + Chronos-2, Beta-PPO Safe-RL, BYOD + Autonomous Copilot).
- **Unified Design Token Consolidation (`tokens.css`):** Merge shared CSS variables across `dashboard.css`, `fourq.css`, `market.css`, and `onboarding.css`.
- **One-Command Containerization & Cloud Demo:** Package the multi-stage Vite build and FastAPI/CLARABEL runtime in `Dockerfile` + `docker-compose.yml` for reproducible deployment.