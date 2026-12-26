import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from config import PlantSimulationConfig
from optimizer.battery_env import BESSEnv

PROCESSED_DIR = Path("data/processed")


@pytest.fixture(scope="module")
def traces_df() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "benchmark_traces.parquet")


@pytest.fixture(scope="module")
def summary_by_ctrl() -> dict[str, dict]:
    with open(PROCESSED_DIR / "benchmark_summary.json") as f:
        rows = json.load(f)
    return {r["controller"]: r for r in rows}


def test_bess_energy_conservation():
    """Verify BESSEnv obeys exact asymmetric efficiency physics."""
    cfg = PlantSimulationConfig()
    env = BESSEnv(cfg)
    dt = cfg.tariff.dt_hours

    # Step 1: Charge 100 kW for 15 min
    soc_before = env.soc_kwh
    out = env.step(actual_load_kw=200.0, cmd_charge_kw=100.0, cmd_discharge_kw=0.0)
    expected_soc = soc_before + cfg.bess.eta_charge * 100.0 * dt
    assert np.isclose(out["soc_kwh"], expected_soc, atol=1e-6)
    assert np.isclose(out["p_grid_kw"], 300.0, atol=1e-6)

    # Step 2: Discharge 100 kW for 15 min
    soc_before = env.soc_kwh
    out = env.step(actual_load_kw=200.0, cmd_charge_kw=0.0, cmd_discharge_kw=100.0)
    expected_soc = soc_before - (100.0 / cfg.bess.eta_discharge) * dt
    assert np.isclose(out["soc_kwh"], expected_soc, atol=1e-6)
    assert np.isclose(out["p_grid_kw"], 100.0, atol=1e-6)


def test_no_physical_violations(traces_df: pd.DataFrame):
    """Ensure zero SoC, inverter power, export, or simultaneous charge/discharge violations."""
    cfg = PlantSimulationConfig()
    min_pct = cfg.bess.soc_min * 100.0 - 1e-4
    max_pct = cfg.bess.soc_max * 100.0 + 1e-4

    assert (traces_df["soc_pct"] >= min_pct).all(), "SoC dropped below soc_min"
    assert (traces_df["soc_pct"] <= max_pct).all(), "SoC exceeded soc_max"
    assert (traces_df["p_grid_kw"] >= -1e-6).all(), "Illegal grid export detected"
    assert (traces_df["p_charge_kw"] <= cfg.bess.max_power_kw + 1e-4).all()
    assert (traces_df["p_discharge_kw"] <= cfg.bess.max_power_kw + 1e-4).all()

    simultaneous = (traces_df["p_charge_kw"] > 1e-3) & (traces_df["p_discharge_kw"] > 1e-3)
    assert not simultaneous.any(), f"Simultaneous charge/discharge on {simultaneous.sum()} steps"


def test_economic_dominance(summary_by_ctrl: dict[str, dict]):
    """Oracle must beat MPC, and MPC must beat both Rule-Based and No-BESS."""
    no_bess = summary_by_ctrl["no_bess"]["total_cost_usd"]
    rb = summary_by_ctrl["rule_based"]["total_cost_usd"]
    p50 = summary_by_ctrl["p50_mpc"]["total_cost_usd"]
    q_mpc = summary_by_ctrl["quantile_mpc"]["total_cost_usd"]
    oracle = summary_by_ctrl["oracle"]["total_cost_usd"]

    assert oracle <= p50 < rb < no_bess
    assert oracle <= q_mpc < rb < no_bess


def test_carbon_accounting_per_step():
    """Track grid emissions and their carbon cost at the selected hour."""
    cfg = PlantSimulationConfig()
    cfg.tariff.carbon_price_per_tonne = 100.0
    env = BESSEnv(cfg)

    out = env.step(
        actual_load_kw=200.0,
        cmd_charge_kw=0.0,
        cmd_discharge_kw=0.0,
        hour=18,
    )

    expected_co2_kg = 200.0 * cfg.tariff.dt_hours * (560.0 / 1000.0)
    expected_carbon_cost_usd = (expected_co2_kg / 1000.0) * 100.0
    assert np.isclose(out["co2_kg"], expected_co2_kg)
    assert np.isclose(out["carbon_cost_usd"], expected_carbon_cost_usd)
    assert env.get_summary() == {
        "carbon_cost_usd": round(expected_carbon_cost_usd, 2),
        "total_co2_tonnes": round(expected_co2_kg / 1000.0, 3),
    }