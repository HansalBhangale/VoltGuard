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


// ==============================================================================
// v2 4-QUADRANT CONTROL ROOM & VOLTGUARD COPILOT TYPES
// ==============================================================================

export interface Controller4QRow {
  controller: string;
  energy_cost_usd: number;
  demand_cost_kva_usd: number;
  pf_penalty_cost_usd: number;
  degradation_cost_usd: number;
  carbon_cost_usd?: number;
  total_cost_usd: number;
  avg_monthly_peak_kva: number;
  pf_violation_pct: number;
  min_active_pf?: number;
  equivalent_full_cycles: number;
  savings_usd: number;
  savings_pct: number;
  oracle_capture_pct: number;
}

export interface PQSummaryResponse {
  dataset: string;
  hardware: string;
  sorted_by: string;
  controllers: Controller4QRow[];
  total_weeks: number;
  available_controllers: string[];
  default_s_max_kva: number;
}

export interface PQTraceRecord {
  timestamp: string;
  controller: string;
  month: number;
  tou_price: number;
  actual_s_kva: number;
  s_grid_kva: number;
  baseline_s_kva?: number;
  pf_grid: number;
  baseline_pf?: number;
  soc_pct: number;
  p_charge_kw: number;
  p_discharge_kw: number;
  q_inv_kvar: number;
  actual_p_kw?: number;
  actual_q_kvar?: number;
  p_grid_kw?: number;
  q_grid_kvar?: number;
}

export interface PQTracesResponse {
  controller: string;
  week_index: number;
  s_max_kva: number;
  window_start: string;
  window_end: string;
  pq_circle_points: [number, number][];
  records: PQTraceRecord[];
}

export interface PeakAutopsyWindowRow {
  timestamp: string;
  tou_price: number;
  tou_period: "ON_PEAK" | "MID_PEAK" | "OFF_PEAK";
  actual_s_kva: number;
  grid_s_kva: number;
  soc_pct: number;
  p_discharge_kw: number;
  q_inv_kvar: number;
  pf_grid: number;
}

export interface PeakAutopsyResponse {
  controller: string;
  month: number;
  peak_timestamp: string;
  peak_grid_kva: number;
  oracle_peak_kva: number;
  gap_to_oracle_kva: number;
  gap_monthly_cost_usd: number;
  actual_plant_s_kva: number;
  soc_at_peak_pct: number;
  inverter_utilization_kva: number;
  root_cause: string;
  explanation: string;
  context_window: PeakAutopsyWindowRow[];
}

export interface PQAnomalyEvent {
  timestamp: string;
  actual_p_kw: number;
  actual_q_kvar: number;
  actual_s_kva: number;
  power_factor: number;
  conformal_ellipse_ratio: number;
}

export interface PQAnomaliesResponse {
  week_index: number;
  window_start: string;
  window_end: string;
  active_intervals: number;
  pf_below_90_pct: number;
  worst_active_pf: number;
  peak_lagging_q_kvar: number;
  conformal_anomaly_count: number;
  conformal_anomaly_pct: number;
  top_anomaly_events: PQAnomalyEvent[];
}

export interface Counterfactual4QRequest {
  week_index: number;
  capacity_kwh: number;
  s_max_kva: number;
  load_spike_pct: number;
  tariff_peak_mult: number;
  demand_charge_per_kva: number;
  pf_penalty_per_kvarh: number;
  carbon_price_per_tonne: number;
  shift_start_hour?: number | null;
  shift_end_hour?: number | null;
  shift_delta_hours: number;
  use_conformal_reserve: boolean;
  capex_per_kwh: number;
}

export interface Counterfactual4QChartPayload {
  type: "4q_counterfactual";
  s_max_kva: number;
  timestamps: string[];
  baseline_s_kva: number[];
  optimized_s_kva: number[];
  baseline_pf: number[];
  optimized_pf: number[];
  soc_pct: number[];
  pq_circle_points: [number, number][];
}

export interface Counterfactual4QResponse {
  week_index: number;
  window_start: string;
  window_end: string;
  solve_time_ms: number;
  hardware: {
    capacity_kwh: number;
    s_max_kva: number;
    capex_per_kwh_usd: number;
    total_capex_usd: number;
  };
  baseline_no_bess: Controller4QRow;
  optimized_4q_socp: Controller4QRow;
  delta: {
    week_bill_saved_usd: number;
    week_savings_pct: number;
    peak_kva_shaved: number;
    pf_violations_eliminated_pct: number;
    annualized_savings_usd: number;
    simple_payback_years: number | null;
  };
  chart_payload?: Counterfactual4QChartPayload;
}

export interface Sizing4QConfigRow {
  capacity_kwh: number;
  s_max_kva: number;
  capex_usd: number;
  peak_kva: number;
  pf_violation_pct: number;
  annual_savings_usd: number;
  simple_payback_years: number | null;
}

export interface Sizing4QResponse {
  assumptions: {
    capex_per_kwh_usd: number;
    demand_charge_per_kva_usd: number;
    pf_penalty_per_kvarh_usd: number;
    max_payback_years: number;
  };
  fastest_payback_option: Sizing4QConfigRow;
  best_savings_within_payback_target: Sizing4QConfigRow;
  all_configurations: Sizing4QConfigRow[];
}

export interface CopilotTurn {
  role: "user" | "assistant";
  content: string;
}

export interface CopilotToolTrace {
  tool: string;
  args: Record<string, unknown>;
  result: Record<string, unknown>;
}

export interface CopilotAskRequest {
  question: string;
  history?: CopilotTurn[];
  provider?: "auto" | "ollama" | "gemini";
  model?: string | null;
}

export interface CopilotAskResponse {
  answer: string;
  provider: string;
  model: string;
  tool_traces: CopilotToolTrace[];
  chart_payload?: Counterfactual4QChartPayload | null;
  ui_actions?: CopilotUIAction[];
  proposals?: CopilotProposal[];
  followups?: CopilotFollowUp[];
}

export interface CopilotStatusResponse {
  default_provider: "ollama" | "gemini";
  default_model: string;
  gemini_configured: boolean;
  ollama_online: boolean;
  ollama_models: string[];
  registered_tools: string[];
}

export interface PQWatchdogFaultEvent {
  timestamp: string;
  fault_type:
    | "METER_TELEMETRY_CORRUPTION"
    | "CAPACITOR_BANK_TRIP"
    | "INDUCTIVE_DRIFT_OR_MOTOR_FAULT"
    | "UNFORECAST_FURNACE_SURGE";
  severity: "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";
  actual_p_kw: number;
  actual_q_kvar: number;
  power_factor: number;
  conformal_ellipse_ratio: number;
  recommended_action: string;
}

export interface PQWatchdogResponse {
  week_index: number;
  dispatch_safety_mode:
    | "NORMAL_4Q_SOCP"
    | "CONSERVATIVE_RESERVE_GUARD"
    | "SAFE_PASSIVE_FALLBACK";
  safety_reason: string;
  total_intervals: number;
  fault_counts: Record<string, number>;
  top_fault_events: PQWatchdogFaultEvent[];
}

export interface ColdStartForecastResponse {
  lifecycle_stage: "COLD_START_ZERO_SHOT" | "READY_FOR_SITE_XGBOOST";
  history_days: number;
  promotion_threshold_days: number;
  horizon_steps: number;
  engine_used: string;
  fallback_reason: string | null;
  summary: {
    peak_p50_kw: number;
    peak_s50_kva: number;
    peak_s90_kva: number;
    mean_p50_kw: number;
  };
  forecast: {
    p10: number[];
    p50: number[];
    p90: number[];
    q10: number[];
    q50: number[];
    q90: number[];
  };
}

// ==============================================================================
// PILLAR 4: SOLAR PV + SPOT + OPENADR SAFE-RL MARKET AGENT TYPES
// ==============================================================================

export interface MarketPVADRRequest {
  week_index: number;
  pv_capacity_kw: number;
  capacity_kwh: number;
  s_max_kva: number;
  spot_volatility: number;
  export_feed_in_rate: number;
  adr_bid_kw: number;
  adr_payout_per_kwh: number;
  adr_start_hour: number;
  adr_end_hour: number;
  allow_grid_export: boolean;
  agent_mode: "safe_rl" | "manual";
}

export interface MarketAIBenchmarkRow {
  strategy: string;
  weekly_value_usd: number;
  peak_kva: number;
  pf_violation_pct: number;
  adr_compliance_pct: number;
  adr_net_revenue_usd: number;
  circle_compliant: boolean;
}

export interface MarketPVADRResponse {
  week_index: number;
  agent_mode: "safe_rl" | "manual";
  window_start: string;
  window_end: string;
  solve_time_ms: number;
  agent_decision: {
    proposed_adr_bid_kw: number;
    pre_charge_soc_target: number;
    peak_cap_mult: number;
    confidence_pct: number;
    critic_expected_gain_score: number;
    algorithm: string;
    episodes_trained: number;
    training_daily_gain_vs_static_usd: number;
    active_in_dispatch: boolean;
    profit_lift_vs_static_mpc_usd: number;
    profit_lift_vs_unshielded_rl_usd: number;
  };
  forecast_accuracy: {
    raw_pv_wmape_pct: number;
    corrected_pv_wmape_pct: number;
    raw_spot_wmape_pct: number;
    corrected_spot_wmape_pct: number;
    spot_error_reduction_pct: number;
  };
  ai_benchmark: MarketAIBenchmarkRow[];
  parameters: {
    pv_capacity_kw: number;
    spot_volatility: number;
    export_feed_in_rate: number;
    adr_payout_per_kwh: number;
    adr_event_window: string;
    adr_event_day_index: number;
    s_max_kva: number;
    capacity_kwh: number;
  };
  safety_filter: {
    status: "APPROVED_FULL_BID" | "CLAMPED_FOR_PQ_CAPABILITY" | "CLAMPED_FOR_SOC_DURATION";
    proposed_bid_kw: number;
    approved_bid_kw: number;
    clamped_kw: number;
    pq_headroom_kw: number;
    soc_duration_limit_kw: number;
    worst_event_q_req_kvar: number;
    event_duration_hours: number;
    reason: string;
  };
  physics_verification: {
    max_inverter_s_kva: number;
    s_max_kva: number;
    circle_compliant: boolean;
    baseline_pf_violation_pct: number;
    optimized_pf_violation_pct: number;
    pv_generation_kwh: number;
    grid_export_kwh: number;
  };
  adr_performance: {
    committed_kwh: number;
    delivered_kwh: number;
    shortfall_kwh: number;
    compliance_pct: number;
    gross_revenue_usd: number;
    clawback_usd: number;
    net_revenue_usd: number;
  };
  revenue_stack_usd: {
    pv_self_consumption_usd: number;
    bess_spot_arbitrage_usd: number;
    kva_demand_shaving_usd: number;
    pf_penalty_avoided_usd: number;
    adr_net_revenue_usd: number;
    battery_wear_cost_usd: number;
    total_week_value_usd: number;
    annualized_value_usd: number;
  };
  bills: {
    baseline_no_pv_no_bess_usd: number;
    optimized_net_bill_usd: number;
    baseline_peak_kva: number;
    optimized_peak_kva: number;
    savings_pct: number;
  };
  chart_payload: {
    timestamps: string[];
    baseline_s_kva: number[];
    optimized_s_kva: number[];
    pv_kw: number[];
    spot_price: number[];
    soc_pct: number[];
    adr_active: boolean[];
    pq_circle_points: [number, number][];
  };
}


// ==============================================================================
// PILLAR 1: BYOD CSV + UTILITY BILL COMPILER & CFO REPORT TYPES
// ==============================================================================

export interface CompiledTariffSpec {
  utility_name: string;
  currency_symbol: string;
  billing_basis: "kVA" | "kW";
  off_peak_rate: number;
  mid_peak_rate: number;
  on_peak_rate: number;
  on_peak_hours: number[];
  mid_peak_hours: number[];
  weekend_is_off_peak: boolean;
  demand_charge_per_kva: number;
  pf_penalty_threshold: number;
  pf_penalty_per_kvarh: number;
}

export interface CompiledShiftConstraint {
  label: string;
  start_hour: number;
  end_hour: number;
  action: "protected_melt_window" | "shiftable_to_off_peak" | "maintenance_shutdown";
  notes: string;
}

export interface CompiledPlantSpec {
  plant_name: string;
  tariff: CompiledTariffSpec;
  shift_constraints: CompiledShiftConstraint[];
  extracted_clauses: string[];
  compiler_engine: string;
  confidence_pct: number;
  warnings: string[];
}

export interface OnboardingSampleResponse {
  plant_name: string;
  bill_text: string;
  shift_notes: string;
}

export interface BYODSizingRow {
  capacity_kwh: number;
  s_max_kva: number;
  capex_usd: number;
  baseline_peak: number;
  optimized_peak: number;
  peak_cut: number;
  baseline_pf_violation_pct: number;
  optimized_pf_violation_pct: number;
  ceiling_annual_savings_usd: number;
  expected_annual_savings_usd: number;
  simple_payback_years: number | null;
  circle_compliant: boolean;
  max_inverter_s_kva: number;
}

export interface BYODPlantAnalysisResponse {
  plant_name: string;
  solve_time_ms: number;
  report_id: string;
  compiled_spec: CompiledPlantSpec;
  data_audit: {
    intervals: number;
    history_days: number;
    window_start: string;
    window_end: string;
    lifecycle_stage: "COLD_START_ZERO_SHOT" | "READY_FOR_SITE_XGBOOST";
    promotion_threshold_days: number;
    mapped_columns: {
      timestamp: string | null;
      active_p: string | null;
      reactive_q: string | null;
      power_factor: string | null;
    };
    ingestion_notes: string[];
    peak_plant_kva: number;
    mean_plant_kw: number;
  };
  watchdog: {
    dispatch_safety_mode:
      | "NORMAL_4Q_SOCP"
      | "CONSERVATIVE_RESERVE_GUARD"
      | "SAFE_PASSIVE_FALLBACK";
    safety_reason: string;
    fault_counts: Record<string, number>;
  };
  assumptions: {
    capex_per_kwh: number;
    max_payback_years: number;
    realized_capture_ratio_pct: number;
  };
  recommended_bess: BYODSizingRow;
  sizing_sweep: BYODSizingRow[];
  chart_payload: Counterfactual4QChartPayload;
}


export interface MarketSyncPreset {
  nonce: number;
  week_index?: number;
  pv_capacity_kw?: number;
  spot_volatility?: number;
  adr_payout_per_kwh?: number;
  agent_mode?: "safe_rl" | "static_mpc";
}

export interface CopilotUIAction {
  type: "apply_4q_chart" | "sync_market_params" | "navigate_tab" | "download_cfo_pdf";
  label: string;
  tab?: "4q" | "market" | "onboard";
  url?: string;
  params?: Record<string, unknown>;
}

export interface CopilotProposal {
  proposal_id: string;
  action_type: string;
  title: string;
  rationale: string;
  parameters: Record<string, unknown>;
  estimated_impact_usd: number | null;
  target_tab: "4q" | "market" | "onboard";
  physics_verified: boolean;
  physics_note: string;
  status: "PENDING" | "APPROVED" | "DISMISSED" | "BLOCKED_BY_PHYSICS";
  ui_action?: CopilotUIAction | null;
  created_at: string;
  decided_at: string | null;
  operator_note: string | null;
}

export interface CopilotFollowUp {
  label: string;
  prompt: string;
}

export interface CopilotAlert {
  id: string;
  severity: "critical" | "warning" | "info";
  category: string;
  title: string;
  summary: string;
  metric: string;
  target_tab: "4q" | "market" | "onboard";
  recommended_prompt: string;
}

export interface CopilotAlertsResponse {
  week_index: number;
  month: number;
  scanned_at: string;
  alert_count: number;
  critical_count: number;
  alerts: CopilotAlert[];
}

export interface CopilotSessionSummary {
  session_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  last_preview: string;
  message_count: number;
}

export interface CopilotSavedMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
  provider?: string;
  model?: string;
  tool_traces?: CopilotToolTrace[];
  chart_payload?: Counterfactual4QChartPayload | null;
  proposals?: CopilotProposal[];
  ui_actions?: CopilotUIAction[];
  followups?: CopilotFollowUp[];
}

export interface CopilotSessionDetail extends CopilotSessionSummary {
  messages: CopilotSavedMessage[];
}