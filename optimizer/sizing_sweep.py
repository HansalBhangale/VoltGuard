import json
from pathlib import Path
import numpy as np
import pandas as pd

from config import PlantSimulationConfig
from optimizer.run_benchmarks import simulate_controller

PROCESSED_DIR = Path("data/processed")

CAPACITIES_KWH = [250.0, 500.0, 750.0, 1000.0]
POWERS_KW = [150.0, 250.0, 350.0]


def main() -> None:
    data = np.load(PROCESSED_DIR / "test_forecasts.npz", allow_pickle=True)
    timestamps = pd.to_datetime(data["timestamps"])
    actual_kw = data["actual_kw"].astype(np.float64)
    p50_mat = data["p50"].astype(np.float64)
    p90_mat = data["p90"].astype(np.float64)

    base_cfg = PlantSimulationConfig()
    _, base_summary = simulate_controller("no_bess", timestamps, actual_kw, p50_mat, p90_mat, base_cfg)
    base_cost = base_summary["total_cost_usd"]

    results = []
    for cap in CAPACITIES_KWH:
        for pwr in POWERS_KW:
            cfg = PlantSimulationConfig()
            cfg.bess.capacity_kwh = cap
            cfg.bess.max_power_kw = pwr

            _, summary = simulate_controller("quantile_mpc", timestamps, actual_kw, p50_mat, p90_mat, cfg)
            two_month_savings = base_cost - summary["total_cost_usd"]
            annual_savings = two_month_savings * 6.0  # 2 months -> 12 months
            capex = cap * cfg.bess.capex_per_kwh
            payback_yrs = round(capex / annual_savings, 2) if annual_savings > 0 else None

            row = {
                "capacity_kwh": cap,
                "max_power_kw": pwr,
                "capex_usd": round(capex, 2),
                "two_month_savings_usd": round(two_month_savings, 2),
                "annual_savings_usd": round(annual_savings, 2),
                "simple_payback_years": payback_yrs,
                "avg_monthly_peak_kw": summary["avg_monthly_peak_kw"],
                "equivalent_full_cycles": summary["equivalent_full_cycles"],
            }
            results.append(row)
            print(
                f"  {cap:6.0f} kWh / {pwr:3.0f} kW -> "
                f"Peak: {row['avg_monthly_peak_kw']:5.1f} kW | "
                f"Annual Savings: ${row['annual_savings_usd']:9,.2f} | "
                f"Payback: {payback_yrs} yrs"
            )

    df_pareto = pd.DataFrame(results).sort_values("simple_payback_years")
    print("\n=== BESS Sizing Pareto (Sorted by Fastest Payback) ===")
    print(df_pareto.to_string(index=False))

    with open(PROCESSED_DIR / "sizing_pareto.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved sizing Pareto archive to {PROCESSED_DIR / 'sizing_pareto.json'}")


if __name__ == "__main__":
    main()