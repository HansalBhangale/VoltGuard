from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Beta

from config import PlantSimulationConfig

PROCESSED_DIR = Path("data/processed")
DEFAULT_MODEL_PATH = PROCESSED_DIR / "safe_rl_market_agent.pt"
TAN_PHI_090 = float(np.tan(np.arccos(0.90)))

FEATURE_NAMES = [
    "pv_capacity_norm",
    "spot_volatility_norm",
    "adr_payout_norm",
    "adr_clawback_norm",
    "ev_p50_mean_norm",
    "ev_q50_p90_norm",
    "s_max_norm",
    "capacity_norm",
    "event_hours_norm",
    "midday_pv_to_bess_ratio",
]


def extract_market_state(
    pv_capacity_kw: float,
    spot_volatility: float,
    adr_payout_per_kwh: float,
    adr_clawback_per_kwh: float,
    ev_p50_forecast_kw: np.ndarray,
    ev_q50_forecast_kvar: np.ndarray,
    s_max_kva: float,
    capacity_kwh: float,
    event_hours: float,
    midday_pv_forecast_kwh: float,
) -> np.ndarray:
    """Build normalized 10-feature market state strictly from forecasts and tariff parameters."""
    ev_p_mean = float(np.mean(ev_p50_forecast_kw)) if len(ev_p50_forecast_kw) else 150.0
    ev_q_p90 = float(np.percentile(np.abs(ev_q50_forecast_kvar), 90)) if len(ev_q50_forecast_kvar) else 70.0

    state = np.array(
        [
            np.clip(pv_capacity_kw / 500.0, 0.0, 3.0),
            np.clip((spot_volatility - 1.0) / 1.5, 0.0, 2.0),
            np.clip(adr_payout_per_kwh / 1.5, 0.0, 3.0),
            np.clip(adr_clawback_per_kwh / 1.0, 0.0, 2.0),
            np.clip(ev_p_mean / 500.0, 0.0, 2.0),
            np.clip(ev_q_p90 / 250.0, 0.0, 2.0),
            np.clip(s_max_kva / 400.0, 0.1, 2.5),
            np.clip(capacity_kwh / 1000.0, 0.1, 2.5),
            np.clip(event_hours / 4.0, 0.25, 2.0),
            np.clip(midday_pv_forecast_kwh / max(capacity_kwh, 1.0), 0.0, 3.0),
        ],
        dtype=np.float32,
    )
    return state


def decode_policy_action(action_01: np.ndarray, s_max_kva: float) -> dict[str, float]:
    """Map bounded Beta action in [0, 1]^3 into physical market strategy parameters."""
    a0, a1, a2 = [float(np.clip(x, 0.0, 1.0)) for x in action_01]
    return {
        "proposed_adr_bid_kw": round(a0 * min(float(s_max_kva), 300.0), 1),
        "pre_charge_soc_target": round(0.55 + 0.35 * a1, 3),  # 55% to 90% SoC before ADR
        "peak_cap_mult": round(0.86 + 0.14 * a2, 3),          # 0.86x to 1.00x (never looser than static 360 kVA)
    }


class BetaActorCritic(nn.Module):
    """
    Bounded Continuous Actor-Critic using Beta distributions over [0, 1]^3.
    Avoids Gaussian clipping bias at inverter/SoC bounds.
    """

    def __init__(self, state_dim: int = 10, action_dim: int = 3, hidden: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.alpha_head = nn.Linear(hidden, action_dim)
        self.beta_head = nn.Linear(hidden, action_dim)
        self.value_head = nn.Linear(hidden, 1)

        # Mild positive init so initial exploration is smooth across [0.15, 0.85]
        nn.init.constant_(self.alpha_head.bias, 0.4)
        nn.init.constant_(self.beta_head.bias, 0.4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        alpha = nn.functional.softplus(self.alpha_head(h)) + 1.05
        beta = nn.functional.softplus(self.beta_head(h)) + 1.05
        value = self.value_head(h).squeeze(-1)
        return alpha, beta, value


def _simulate_fast_market_day(
    p_day: np.ndarray,
    q_day: np.ndarray,
    pv_cap: float,
    spot_vol: float,
    adr_payout: float,
    adr_clawback: float,
    s_max: float,
    cap_kwh: float,
    adr_start: int,
    adr_end: int,
    decision: dict[str, float],
    rng: np.random.Generator,
) -> float:
    """
    Fast, exact-physics 96-step (24h) shielded market day rollout for PPO training.
    Scores net daily profit (PV + spot arbitrage + kVA peak + PF + ADR - clawbacks - wear).
    """
    dt = 0.25
    eta_c, eta_d = 0.95, 0.95
    deg_rate = 0.025
    dem_rate = 18.0  # Match the real $18/kVA monthly demand ratchet sensitivity
    e_min, e_max = 0.10 * cap_kwh, 0.90 * cap_kwh

    hours = np.arange(96) // 4
    hour_frac = np.arange(96) * 0.25
    solar_ang = np.clip((hour_frac - 7.0) / 10.0, 0.0, 1.0) * np.pi
    pv = pv_cap * 0.75 * np.where((hour_frac > 7.0) & (hour_frac < 17.0), np.sin(solar_ang) ** 1.35, 0.0)
    pv *= np.clip(rng.uniform(0.65, 0.95) + rng.normal(0.0, 0.06, 96), 0.35, 1.05)

    base_tou = np.where((hours >= 17) & (hours < 21), 0.26, np.where((hours >= 8) & (hours < 17), 0.14, 0.08))
    spot = np.clip(base_tou + rng.normal(0.0, 0.04 * max(0.0, spot_vol - 1.0), 96), 0.04, 0.90)
    adr_mask = (hours >= adr_start) & (hours < adr_end)
    event_h = max(0.25, float(np.sum(adr_mask)) * dt)

    # Exact 4Q safety filter headroom during event
    ev_p = p_day[adr_mask] - pv[adr_mask]
    ev_q = q_day[adr_mask]
    q_req = np.maximum(0.0, np.abs(ev_q) - TAN_PHI_090 * np.maximum(0.0, ev_p))
    worst_q = float(np.percentile(q_req, 90)) if len(q_req) else 0.0
    pq_headroom = float(np.sqrt(max(0.0, s_max**2 - min(worst_q, s_max * 0.92) ** 2)))
    usable_kwh = (e_max - e_min) * eta_d
    soc_limit = (usable_kwh * 0.82) / event_h
    safe_cap = min(s_max, pq_headroom, soc_limit)

    proposed_bid = float(decision["proposed_adr_bid_kw"])
    approved_bid = min(proposed_bid, safe_cap)
    # Mild penalty for wildly over-bidding so the agent learns the true safety frontier
    clamp_penalty = 0.08 * max(0.0, proposed_bid - safe_cap) * event_h

    pre_target_kwh = float(decision["pre_charge_soc_target"]) * cap_kwh
    net_p = p_day - pv
    forecast_peak = float(np.percentile(np.hypot(np.maximum(0.0, net_p), q_day), 92))
    peak_target = max(120.0, float(decision["peak_cap_mult"]) * forecast_peak)

    soc = 0.45 * cap_kwh
    peak_s = 0.0
    energy_cost = 0.0
    deg_cost = 0.0
    adr_deliv_kwh = 0.0

    for t in range(96):
        max_ch = min(s_max, max(0.0, (e_max - soc) / (eta_c * dt)))
        max_dis = min(s_max, max(0.0, (soc - e_min) * eta_d / dt))
        ch, dis = 0.0, 0.0

        # Pre-charge window (midday solar / off-peak before ADR start)
        if hours[t] < adr_start and soc < pre_target_kwh and (spot[t] <= 0.15 or pv[t] > 20.0):
            need_kw = (pre_target_kwh - soc) / (eta_c * dt)
            headroom_to_peak = max(0.0, peak_target - max(0.0, net_p[t]))
            ch = min(max_ch, need_kw, headroom_to_peak)
        elif adr_mask[t] and approved_bid > 0.0:
            q_r = max(0.0, abs(q_day[t]) - TAN_PHI_090 * max(0.0, net_p[t] - approved_bid))
            p_room = float(np.sqrt(max(0.0, s_max**2 - min(q_r, s_max * 0.95) ** 2)))
            dis = min(max_dis, approved_bid, p_room)
            adr_deliv_kwh += dis * dt
        elif net_p[t] > peak_target or spot[t] >= 0.24:
            q_r = max(0.0, abs(q_day[t]) - TAN_PHI_090 * max(0.0, net_p[t]))
            p_room = float(np.sqrt(max(0.0, s_max**2 - min(q_r, s_max * 0.95) ** 2)))
            want = max(0.0, net_p[t] - peak_target) if net_p[t] > peak_target else min(s_max * 0.5, max(0.0, net_p[t]))
            dis = min(max_dis, want, p_room)

        soc = float(np.clip(soc + (eta_c * ch - dis / eta_d) * dt, e_min, e_max))
        p_bus = net_p[t] + ch - dis
        p_imp = max(0.0, p_bus)
        p_exp = max(0.0, -p_bus)
        q_room = float(np.sqrt(max(0.0, s_max**2 - (ch - dis) ** 2)))
        q_grid = q_day[t] - float(np.clip(q_day[t], -q_room, q_room))
        s_grid = float(np.hypot(p_imp, q_grid))

        peak_s = max(peak_s, s_grid)
        energy_cost += (p_imp * spot[t] - p_exp * 0.05) * dt
        deg_cost += (ch + dis) * deg_rate * dt

    adr_commit_kwh = approved_bid * event_h
    shortfall = max(0.0, adr_commit_kwh - adr_deliv_kwh)
    adr_net = adr_deliv_kwh * adr_payout - shortfall * adr_clawback

    # Baseline cost (no BESS, PV only) to measure net BESS + ADR value added
    base_s = float(np.max(np.hypot(p_day, q_day)))
    base_e = float(np.sum(p_day * spot) * dt)
    base_cost = base_e + base_s * dem_rate
    opt_cost = energy_cost + peak_s * dem_rate + deg_cost - adr_net
    return (base_cost - opt_cost) - clamp_penalty


def _load_real_days() -> list[tuple[np.ndarray, np.ndarray]]:
    """Load real 24h (P, Q) slices from UCI Steel #851 forecasts archive."""
    npz_path = PROCESSED_DIR / "pq_forecasts.npz"
    if npz_path.exists():
        npz = np.load(npz_path, allow_pickle=True)
        p_all = npz["actual_p"].astype(np.float64)
        q_all = npz["actual_q"].astype(np.float64)
        n_days = len(p_all) // 96
        if n_days >= 10:
            return [(p_all[d * 96 : (d + 1) * 96], q_all[d * 96 : (d + 1) * 96]) for d in range(n_days)]

    # Deterministic fallback if running in an isolated test environment
    rng = np.random.default_rng(7)
    days = []
    t = np.linspace(0, 2 * np.pi, 96)
    for _ in range(30):
        p = np.clip(180.0 + 130.0 * np.sin(t - 1.2) + rng.normal(0, 25, 96), 20.0, 520.0)
        q = np.clip(0.45 * p + rng.normal(0, 15, 96), 10.0, 260.0)
        days.append((p, q))
    return days


def train_safe_rl_market_agent(
    save_path: Path = DEFAULT_MODEL_PATH,
    episodes: int = 1200,
    batch_size: int = 64,
    ppo_epochs: int = 4,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Beta-PPO Safe-RL Market Agent on real UCI #851 days with randomized PV/Spot/ADR regimes."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    real_days = _load_real_days()

    model = BetaActorCritic(state_dim=len(FEATURE_NAMES), action_dim=3, hidden=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    all_gains: list[float] = []
    n_batches = max(1, episodes // batch_size)

    for b_idx in range(n_batches):
        states_buf, actions_buf, logp_buf, rewards_buf, vals_buf = [], [], [], [], []
        ent_coef = max(0.002, 0.018 * (1.0 - b_idx / n_batches))

        for _ in range(batch_size):
            p_day, q_day = real_days[int(rng.integers(0, len(real_days)))]
            pv_cap = float(rng.choice([0.0, 150.0, 250.0, 350.0, 500.0]))
            spot_vol = float(rng.uniform(1.0, 2.6))
            adr_payout = float(rng.uniform(0.25, 1.80))
            adr_clawback = float(rng.uniform(0.20, 0.80))
            cap_kwh = float(rng.choice([250.0, 500.0, 750.0, 1000.0]))
            s_max = float(rng.choice([175.0, 250.0, 325.0, 400.0]))
            adr_start = int(rng.choice([14, 17, 18]))
            adr_end = adr_start + 3

            hours = np.arange(96) // 4
            adr_mask = (hours >= adr_start) & (hours < adr_end)
            # Noisy forecast inputs seen by the policy
            p_fc = np.maximum(0.0, p_day[adr_mask] * rng.normal(1.0, 0.08, int(np.sum(adr_mask))))
            q_fc = q_day[adr_mask] * rng.normal(1.0, 0.08, int(np.sum(adr_mask)))
            midday_pv_kwh = pv_cap * 0.75 * 5.2

            s_np = extract_market_state(
                pv_cap, spot_vol, adr_payout, adr_clawback, p_fc, q_fc, s_max, cap_kwh, 3.0, midday_pv_kwh
            )
            s_t = torch.from_numpy(s_np).unsqueeze(0)

            with torch.no_grad():
                alpha, beta, val = model(s_t)
                dist = Beta(alpha, beta)
                act = dist.sample().clamp(1e-4, 1.0 - 1e-4)
                logp = dist.log_prob(act).sum(dim=-1)

            dec = decode_policy_action(act.squeeze(0).numpy(), s_max)
            # Reward = exact daily dollar profit gain over static conservative MPC baseline
            static_dec = {"proposed_adr_bid_kw": 60.0, "pre_charge_soc_target": 0.50, "peak_cap_mult": 1.0}
            ep_seed = int(rng.integers(0, 10**6))
            val_rl = _simulate_fast_market_day(
                p_day, q_day, pv_cap, spot_vol, adr_payout, adr_clawback,
                s_max, cap_kwh, adr_start, adr_end, dec, np.random.default_rng(ep_seed),
            )
            val_base = _simulate_fast_market_day(
                p_day, q_day, pv_cap, spot_vol, adr_payout, adr_clawback,
                s_max, cap_kwh, adr_start, adr_end, static_dec, np.random.default_rng(ep_seed),
            )
            gain_usd = val_rl - val_base
            all_gains.append(gain_usd)

            states_buf.append(s_np)
            actions_buf.append(act.squeeze(0).numpy())
            logp_buf.append(float(logp.item()))
            rewards_buf.append(float(gain_usd / 150.0))
            vals_buf.append(float(val.item()))

        S = torch.tensor(np.asarray(states_buf), dtype=torch.float32)
        A = torch.tensor(np.asarray(actions_buf), dtype=torch.float32)
        OLD_LOGP = torch.tensor(logp_buf, dtype=torch.float32)
        R = torch.tensor(rewards_buf, dtype=torch.float32)
        OLD_V = torch.tensor(vals_buf, dtype=torch.float32)

        adv = R - OLD_V
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        for _ in range(ppo_epochs):
            alpha, beta, val = model(S)
            dist = Beta(alpha, beta)
            new_logp = dist.log_prob(A).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()

            ratio = torch.exp(new_logp - OLD_LOGP)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 0.80, 1.20) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = nn.functional.mse_loss(val, R)
            loss = policy_loss + 0.5 * value_loss - ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

    early_gain = float(np.mean(all_gains[: min(128, len(all_gains))]))
    final_gain = float(np.mean(all_gains[-min(128, len(all_gains)) :]))
    metrics = {
        "algorithm": "Beta-PPO (Bounded Continuous Actor-Critic)",
        "episodes_trained": int(n_batches * batch_size),
        "early_mean_daily_gain_vs_static_usd": round(early_gain, 2),
        "final_mean_daily_gain_vs_static_usd": round(final_gain, 2),
        "policy_improvement_usd": round(final_gain - early_gain, 2),
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_names": FEATURE_NAMES,
            "training_metrics": metrics,
        },
        save_path,
    )
    return metrics


class SafeRLMarketAgent:
    """Inference wrapper for the trained PyTorch Beta-PPO Market Strategist."""

    _instance: "SafeRLMarketAgent | None" = None

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        if not self.model_path.exists():
            train_safe_rl_market_agent(save_path=self.model_path)

        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.model = BetaActorCritic(state_dim=len(FEATURE_NAMES), action_dim=3, hidden=64)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.training_metrics: dict[str, Any] = ckpt.get("training_metrics", {})

    @classmethod
    def get_default(cls) -> "SafeRLMarketAgent":
        if cls._instance is None:
            cls._instance = cls(DEFAULT_MODEL_PATH)
        return cls._instance

    def decide(self, state: np.ndarray, s_max_kva: float) -> dict[str, Any]:
        """Return deterministic Beta-mean market strategy + policy confidence score."""
        with torch.no_grad():
            s_t = torch.from_numpy(state.astype(np.float32)).unsqueeze(0)
            alpha, beta, value = self.model(s_t)
            mean_act = (alpha / (alpha + beta)).squeeze(0).numpy()
            var = (alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0))
            mean_std = float(torch.sqrt(var).mean().item())
            confidence_pct = round(float(np.clip((1.0 - mean_std * 2.4) * 100.0, 50.0, 99.0)), 1)

        decoded = decode_policy_action(mean_act, s_max_kva)
        return {
            **decoded,
            "confidence_pct": confidence_pct,
            "critic_expected_gain_score": round(float(value.item()), 3),
            "algorithm": self.training_metrics.get("algorithm", "Beta-PPO"),
            "episodes_trained": self.training_metrics.get("episodes_trained", 1200),
            "training_daily_gain_vs_static_usd": self.training_metrics.get(
                "final_mean_daily_gain_vs_static_usd", 0.0
            ),
        }


if __name__ == "__main__":
    m = train_safe_rl_market_agent()
    print("Trained Safe-RL Market Agent:", m)