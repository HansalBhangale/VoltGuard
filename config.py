from pydantic import BaseModel, Field


class BESSConfig(BaseModel):
    capacity_kwh: float = Field(500.0, gt=0)
    max_power_kw: float = Field(250.0, gt=0)
    soc_min: float = Field(0.10, ge=0.0, lt=0.5)
    soc_max: float = Field(0.90, gt=0.5, le=1.0)
    soc_init: float = Field(0.50, ge=0.1, le=0.9)
    eta_charge: float = Field(0.95, gt=0.5, le=1.0)
    eta_discharge: float = Field(0.95, gt=0.5, le=1.0)
    degradation_cost_per_kwh: float = Field(0.04, ge=0.0)
    capex_per_kwh: float = Field(450.0, gt=0)


class TariffConfig(BaseModel):
    off_peak_rate: float = 0.08
    mid_peak_rate: float = 0.14
    on_peak_rate: float = 0.26
    on_peak_hours: list[int] = Field(default_factory=lambda: [14, 15, 16, 17, 18])
    mid_peak_hours: list[int] = Field(
        default_factory=lambda: [6, 7, 8, 9, 10, 11, 12, 13, 19, 20, 21]
    )
    weekend_is_off_peak: bool = True
    demand_charge_per_kw: float = 18.00
    dt_hours: float = 0.25


class PlantSimulationConfig(BaseModel):
    bess: BESSConfig = Field(default_factory=BESSConfig)
    tariff: TariffConfig = Field(default_factory=TariffConfig)
    horizon_steps: int = 96
    risk_quantile: str = "p90"