import gymnasium as gym
import numpy as np
from gymnasium import spaces
from config import PlantSimulationConfig


class BESSGymEnv(gym.Env):
    """Continuous-action Gymnasium environment for BESS peak-shaving & ToU/CO2 arbitrage."""

    def __init__(
        self,
        actual_kw: np.ndarray,
        p50_1h: np.ndarray,
        p90_1h: np.ndarray,
        p50_4h: np.ndarray,
        tou_prices: np.ndarray,
        co2_g_per_kwh: np.ndarray,
        hours: np.ndarray,
        is_weekend: np.ndarray,
        month_ids: np.ndarray,
        config: PlantSimulationConfig,
        episode_len: int = 672,  # 1 week (672 x 15-min steps)
        deterministic: bool = False,
    ):
        super().__init__()
        self.actual_kw = actual_kw
        self.p50_1h = p50_1h
        self.p90_1h = p90_1h
        self.p50_4h = p50_4h
        self.tou_prices = tou_prices
        self.co2_g_per_kwh = co2_g_per_kwh
        self.hours = hours
        self.is_weekend = is_weekend
        self.month_ids = month_ids
        self.cfg = config
        self.episode_len = episode_len
        self.deterministic = deterministic

        # Action: normalized inverter power in [-1, 1] (-1 = max discharge, +1 = max charge)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # 11-dim normalized observation space
        self.observation_space = spaces.Box(low=-2.0, high=5.0, shape=(11,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.deterministic:
            self.start_idx = 0
            self.end_idx = len(self.actual_kw) - 1
        else:
            max_start = max(1, len(self.actual_kw) - self.episode_len - 1)
            self.start_idx = int(self.np_random.integers(0, max_start))
            self.end_idx = self.start_idx + self.episode_len

        self.idx = self.start_idx
        self.soc_kwh = self.cfg.bess.capacity_kwh * self.cfg.bess.soc_init
        self.monthly_peak_kw = 0.0
        self.current_month = self.month_ids[self.idx]
        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        i = self.idx
        bess = self.cfg.bess
        soc_pct = self.soc_kwh / bess.capacity_kwh
        angle = 2.0 * np.pi * (self.hours[i] / 24.0)
        return np.array(
            [
                soc_pct,
                self.actual_kw[i] / 650.0,
                self.monthly_peak_kw / 650.0,
                self.tou_prices[i] / 0.30,
                self.co2_g_per_kwh[i] / 600.0,
                np.sin(angle),
                np.cos(angle),
                float(self.is_weekend[i]),
                self.p50_1h[i] / 650.0,
                self.p90_1h[i] / 650.0,
                self.p50_4h[i] / 650.0,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        i = self.idx
        bess = self.cfg.bess
        tariff = self.cfg.tariff
        dt = tariff.dt_hours

        # Reset monthly peak ratchet on month boundary
        if self.month_ids[i] != self.current_month:
            self.monthly_peak_kw = 0.0
            self.current_month = self.month_ids[i]

        # Map action in [-1, 1] to feasible charge/discharge power
        raw_cmd = float(np.clip(action[0], -1.0, 1.0)) * bess.max_power_kw
        e_min = bess.capacity_kwh * bess.soc_min
        e_max = bess.capacity_kwh * bess.soc_max

        if raw_cmd >= 0:
            max_ch = min(bess.max_power_kw, (e_max - self.soc_kwh) / (bess.eta_charge * dt))
            p_ch, p_dis = max(0.0, min(raw_cmd, max_ch)), 0.0
        else:
            max_dis = min(
                bess.max_power_kw,
                (self.soc_kwh - e_min) * bess.eta_discharge / dt,
                self.actual_kw[i],  # no grid export
            )
            p_ch, p_dis = 0.0, max(0.0, min(-raw_cmd, max_dis))

        # Physics update
        self.soc_kwh += (p_ch * bess.eta_charge - p_dis / bess.eta_discharge) * dt
        p_grid = self.actual_kw[i] + p_ch - p_dis

        # Exact incremental billing cost
        energy_cost = p_grid * dt * self.tou_prices[i]
        carbon_cost = (p_grid * dt * self.co2_g_per_kwh[i] / 1_000_000.0) * tariff.carbon_price_per_tonne
        deg_cost = (p_ch + p_dis) * dt * bess.degradation_cost_per_kwh

        old_peak = self.monthly_peak_kw
        self.monthly_peak_kw = max(self.monthly_peak_kw, p_grid)
        peak_jump_cost = (self.monthly_peak_kw - old_peak) * tariff.demand_charge_per_kw

        # Scale reward for stable SAC gradients
        reward = -(energy_cost + carbon_cost + deg_cost + peak_jump_cost) / 100.0

        self.idx += 1
        terminated = self.idx >= self.end_idx
        return self._get_obs(), float(reward), terminated, False, {"p_grid": p_grid, "p_ch": p_ch, "p_dis": p_dis}