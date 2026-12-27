import argparse
from typing import Optional
from mcp.server.mcpserver import MCPServer

from mcp_server import ems_tools

mcp = MCPServer(
    "voltguard-4Q-EMS",
    instructions=(
        "voltguard 4-Quadrant Industrial EMS physics kernel. Use these tools to run verified "
        "CLARABEL 4Q-SOCP counterfactuals, diagnose monthly kVA peak ratchets, audit 2D conformal "
        "power-quality anomalies, and evaluate BESS CapEx payback on UCI Steel #851."
    ),
)


@mcp.tool()
def compare_4q_controllers(sort_by: str = "total_cost_usd") -> dict:
    """Compare all 7 Nov-Dec 4-Quadrant holdout controllers with Oracle capture percentages."""
    return ems_tools.compare_4q_controllers(sort_by=sort_by)


@mcp.tool()
def diagnose_peak_ratchet(controller: str = "dfl_conformal_socp", month: int = 11) -> dict:
    """Root-cause autopsy of a monthly kVA peak ratchet event vs. the 4Q perfect-foresight Oracle."""
    return ems_tools.diagnose_peak_ratchet(controller=controller, month=month)


@mcp.tool()
def run_4q_counterfactual(
    week_index: int = 2,
    capacity_kwh: float = 500.0,
    s_max_kva: float = 250.0,
    load_spike_pct: float = 0.0,
    tariff_peak_mult: float = 1.0,
    demand_charge_per_kva: float = 18.0,
    pf_penalty_per_kvarh: float = 0.04,
    carbon_price_per_tonne: float = 0.0,
    shift_start_hour: Optional[int] = None,
    shift_end_hour: Optional[int] = None,
    shift_delta_hours: int = 0,
    use_conformal_reserve: bool = True,
    capex_per_kwh: float = 320.0,
) -> dict:
    """Run a live 1-week CLARABEL 4Q-SOCP counterfactual (hardware, tariff, surge, or shift rescheduling)."""
    res = ems_tools.run_4q_counterfactual(
        week_index=week_index,
        capacity_kwh=capacity_kwh,
        s_max_kva=s_max_kva,
        load_spike_pct=load_spike_pct,
        tariff_peak_mult=tariff_peak_mult,
        demand_charge_per_kva=demand_charge_per_kva,
        pf_penalty_per_kvarh=pf_penalty_per_kvarh,
        carbon_price_per_tonne=carbon_price_per_tonne,
        shift_start_hour=shift_start_hour,
        shift_end_hour=shift_end_hour,
        shift_delta_hours=shift_delta_hours,
        use_conformal_reserve=use_conformal_reserve,
        capex_per_kwh=capex_per_kwh,
    )
    res.pop("chart_payload", None)
    return res


@mcp.tool()
def audit_power_quality_anomalies(week_index: int = 2, mahalanobis_ratio_thresh: float = 1.0) -> dict:
    """Audit PF < 0.90 violation rates and 2D Mahalanobis Conformal Ellipse anomalies for a week."""
    return ems_tools.audit_power_quality_anomalies(
        week_index=week_index, mahalanobis_ratio_thresh=mahalanobis_ratio_thresh
    )


@mcp.tool()
def recommend_bess_sizing(
    capex_per_kwh: float = 320.0,
    demand_charge_per_kva: float = 18.0,
    pf_penalty_per_kvarh: float = 0.04,
    max_payback_years: float = 4.0,
) -> dict:
    """Evaluate 4 BESS hardware sizes via live 4Q-SOCP and recommend optimal ROI & savings."""
    return ems_tools.recommend_bess_sizing(
        capex_per_kwh=capex_per_kwh,
        demand_charge_per_kva=demand_charge_per_kva,
        pf_penalty_per_kvarh=pf_penalty_per_kvarh,
        max_payback_years=max_payback_years,
    )



@mcp.tool()
def run_market_pv_adr_simulation(
    week_index: int = 2,
    pv_capacity_kw: float = 250.0,
    capacity_kwh: float = 500.0,
    s_max_kva: float = 250.0,
    spot_volatility: float = 1.5,
    adr_bid_kw: float = 150.0,
    adr_payout_per_kwh: float = 0.85,
    agent_mode: str = "safe_rl",
) -> dict:
    """Simulate Solar PV, volatile spot pricing, and OpenADR bidding via Beta-PPO Safe-RL and CLARABEL shield."""
    res = ems_tools.run_market_pv_adr_simulation(
        week_index=week_index,
        pv_capacity_kw=pv_capacity_kw,
        capacity_kwh=capacity_kwh,
        s_max_kva=s_max_kva,
        spot_volatility=spot_volatility,
        adr_bid_kw=adr_bid_kw,
        adr_payout_per_kwh=adr_payout_per_kwh,
        agent_mode=agent_mode,
    )
    res.pop("chart_payload", None)
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="voltguard 4Q-EMS MCP Server")
    parser.add_argument("--http", action="store_true", help="Serve via streamable-http instead of stdio")
    args = parser.parse_args()
    mcp.run(transport="streamable-http" if args.http else "stdio")