/* Every figure here comes from the project README. Update both together. */

/** Where "Open the dashboard" goes. */
export const DASHBOARD_URL = "/";

export const PEAK_BEFORE = 612.7;
export const PEAK_AFTER = 534.0;
export const DEMAND_RATE = 18;

export const ITERATIONS = [
  { id: "v1", name: "Baseline", what: "One XGBoost model for all 96 steps, using only lags from the forecast origin.", m15: 38.9, h1: 38.9, h24: 38.88, cover: 66.19, approx: true },
  { id: "v2", name: "Aligned lags", what: "Same-time-of-day lags from 1, 7 and 14 days back, plus horizon-aware conformal calibration.", m15: 35.9, h1: 35.9, h24: 37.81, cover: 81.27, approx: true },
  { id: "v3", name: "Two regimes", what: "Separate short and long models, Korean holidays, a 3-week median and shift-jitter smoothing.", m15: 17.48, h1: 20.53, h24: 35.53, cover: 83.87, approx: false },
];

export const CONTROLLERS = [
  { id: "none", name: "No battery", total: 46777.16, peak: 612.7, saved: 0, pct: 0 },
  { id: "rule", name: "Rule-based", total: 44543.62, peak: 557.1, saved: 2233.54, pct: 4.77 },
  { id: "q", name: "Quantile MPC", total: 41965.03, peak: 534.0, saved: 4812.13, pct: 10.29 },
  { id: "p50", name: "P50 MPC", total: 41933.8, peak: 534.0, saved: 4843.36, pct: 10.35, ours: true },
  { id: "oracle", name: "Oracle", total: 36025.73, peak: 367.0, saved: 10751.43, pct: 22.98, ceiling: true },
];

export const SIZES = [
  { kwh: 250, kw: 150, peak: 534.0, yearly: 22845 },
  { kwh: 500, kw: 150, peak: 533.2, yearly: 28870 },
  { kwh: 500, kw: 250, peak: 534.0, yearly: 28873 },
  { kwh: 750, kw: 150, peak: 496.0, yearly: 42757 },
  { kwh: 1000, kw: 250, peak: 491.1, yearly: 49743 },
];

export const RUN = `pip install numpy pandas scipy scikit-learn xgboost fastapi uvicorn pydantic pyarrow pytest
python -m optimizer.run_benchmarks
python -m optimizer.sizing_sweep
uvicorn backend.main:app --reload --port 8000

# second terminal
cd frontend && npm install && npm run dev`;
