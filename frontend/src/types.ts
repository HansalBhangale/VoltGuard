export interface BESSConfig {
  capacity_kwh: number;
  max_power_kw: number;
  soc_min: number;
  soc_max: number;
  soc_init: number;
  eta_charge: number;
  eta_discharge: number;
  degradation_cost_per_kwh: number;
  capex_per_kwh: number;
}

export interface TariffConfig {
  off_peak_rate: number;
  mid_peak_rate: number;
  on_peak_rate: number;
  on_peak_hours: number[];
  mid_peak_hours: number[];
  weekend_is_off_peak: boolean;
  demand_charge_per_kw: number;
  dt_hours: number;
  carbon_price_per_tonne: number;
  hourly_co2_g_per_kwh: number[];
}

export interface PlantSimulationConfig {
  bess: BESSConfig;
  tariff: TariffConfig;
  horizon_steps: number;
  risk_quantile: string;
}

export interface BenchmarkRow {
  controller: string;
  energy_cost_usd: number;
  demand_cost_usd: number;
  degradation_cost_usd: number;
  carbon_cost_usd: number;
  total_co2_tonnes: number;
  co2_avoided_tonnes: number;
  total_cost_usd: number;
  avg_monthly_peak_kw: number;
  equivalent_full_cycles: number;
  savings_usd: number;
  savings_pct: number;
}

export interface ParetoRow {
  capacity_kwh: number;
  max_power_kw: number;
  capex_usd: number;
  two_month_savings_usd: number;
  annual_savings_usd: number;
  simple_payback_years: number | null;
  avg_monthly_peak_kw: number;
  equivalent_full_cycles: number;
}

export interface TraceRecord {
  timestamp: string;
  controller: string;
  actual_kw: number;
  p50_kw: number;
  p90_kw: number;
  tou_price: number;
  p_charge_kw: number;
  p_discharge_kw: number;
  p_grid_kw: number;
  soc_pct: number;
  peak_ratchet_kw: number;
  co2_kg?: number;
  carbon_cost_usd?: number;
}

export interface PeakEvent {
  timestamp: string;
  week_index: number;
  actual_kw: number;
  p_grid_kw: number;
  peak_ratchet_kw: number;
  jump_kw: number;
  soc_pct: number;
}

export interface SummaryResponse {
  forecast_metrics: Record<string, number>;
  benchmark_summary: BenchmarkRow[];
  default_config: PlantSimulationConfig;
  total_weeks: number;
  sizing_pareto?: ParetoRow[];
}

export interface SandboxSummary {
  controller: string;
  energy_cost_usd: number;
  demand_cost_usd: number;
  degradation_cost_usd: number;
  carbon_cost_usd: number;
  total_co2_tonnes: number;
  total_cost_usd: number;
  avg_monthly_peak_kw: number;
  equivalent_full_cycles: number;
}

export interface SandboxResponse {
  summary: SandboxSummary;
  baseline_cost_usd: number;
  weekly_savings_usd: number;
  estimated_annual_savings_usd: number;
  capex_usd: number;
  simple_payback_years: number | null;
  records: TraceRecord[];
}