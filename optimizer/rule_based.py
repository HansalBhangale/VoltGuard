from config import PlantSimulationConfig


class RuleBasedController:
    """Shave demand above threshold; recharge during Off-Peak windows."""

    def __init__(self, config: PlantSimulationConfig, shave_threshold_kw: float = 320.0):
        self.config = config
        self.bess = config.bess
        self.dt = config.tariff.dt_hours
        self.e_min = self.bess.soc_min * self.bess.capacity_kwh
        self.e_max = self.bess.soc_max * self.bess.capacity_kwh
        self.shave_threshold_kw = shave_threshold_kw

    def act(self, actual_load_kw: float, tou_price: float, soc_kwh: float) -> tuple[float, float]:
        if actual_load_kw > self.shave_threshold_kw and soc_kwh > self.e_min:
            needed_kw = actual_load_kw - self.shave_threshold_kw
            max_dis_kw = min(
                self.bess.max_power_kw,
                (soc_kwh - self.e_min) * self.bess.eta_discharge / self.dt,
            )
            return 0.0, min(needed_kw, max_dis_kw)

        if tou_price <= self.config.tariff.off_peak_rate + 1e-6 and soc_kwh < self.e_max:
            max_ch_kw = min(
                self.bess.max_power_kw,
                (self.e_max - soc_kwh) / (self.bess.eta_charge * self.dt),
            )
            return max_ch_kw, 0.0

        return 0.0, 0.0