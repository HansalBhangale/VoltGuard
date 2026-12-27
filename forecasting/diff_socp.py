import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import PlantSimulationConfig


class Differentiable4QSOCP(nn.Module):
    """
    GPU-native, pure-PyTorch Differentiable 4-Quadrant SOCP layer.
    Uses vectorized smooth conic relaxation + exact analytical projection onto the
    inverter capability circle ||(p_net, q_inv)||_2 <= S_max, with truncated unrolling
    (K_warm warm steps + K_diff create_graph=True steps) for clean, NaN-free DFL gradients.
    """

    def __init__(
        self,
        config: PlantSimulationConfig,
        k_warm: int = 24,
        k_diff: int = 8,
        inner_lr: float = 0.08,
        peak_temp: float = 12.0,
    ):
        super().__init__()
        self.config = config
        self.k_warm = k_warm
        self.k_diff = k_diff
        self.inner_lr = inner_lr
        self.peak_temp = peak_temp

        bess = config.bess
        tariff = config.tariff
        self.dt = float(tariff.dt_hours)
        self.e_min = float(bess.soc_min * bess.capacity_kwh)
        self.e_max = float(bess.soc_max * bess.capacity_kwh)
        self.p_max = float(bess.max_power_kw)
        self.s_max = float(getattr(bess, "s_max_kva", bess.max_power_kw))
        self.eta_ch = float(bess.eta_charge)
        self.eta_dis = float(bess.eta_discharge)
        self.c_deg = float(bess.degradation_cost_per_kwh)
        self.c_q = float(getattr(bess, "q_loss_cost_per_kvarh", 0.002))
        self.c_dem = float(getattr(tariff, "demand_charge_per_kva", tariff.demand_charge_per_kw))
        self.tan_phi = float(math.tan(math.acos(getattr(tariff, "pf_threshold", 0.90))))
        self.c_pf = float(getattr(tariff, "pf_penalty_per_kvarh", 0.04))
        self.v_term = float(tariff.mid_peak_rate)

    @staticmethod
    def _project_circle(u_n: torch.Tensor, q_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Analytical Euclidean projection onto the unit 4-quadrant capability disk."""
        norm = torch.sqrt(u_n.pow(2) + q_n.pow(2) + 1e-8)
        scale = torch.clamp(norm, min=1.0)
        return u_n / scale, q_n / scale

    def _inner_objective(
        self,
        u_n: torch.Tensor,
        q_n: torch.Tensor,
        p50: torch.Tensor,
        q50: torch.Tensor,
        p_pk: torch.Tensor,
        q_pk: torch.Tensor,
        c_eff: torch.Tensor,
        e_init: torch.Tensor,
        s_floor: torch.Tensor,
    ) -> torch.Tensor:
        """Smooth C^2 conic objective so mixed second derivatives d^2J / (du dP_hat) are non-zero."""
        p_net = u_n * self.s_max
        q_inv = q_n * self.s_max

        # Smooth charge/discharge split (beta=0.4 gives sharp separation with smooth curvature)
        p_ch = F.softplus(p_net, beta=0.4)
        p_dis = F.softplus(-p_net, beta=0.4)

        # Vectorized SoC trajectory + smooth quadratic barrier outside [e_min, e_max]
        delta_e = self.dt * (self.eta_ch * p_ch - p_dis / self.eta_dis)
        e = e_init[:, None] + torch.cumsum(delta_e, dim=1)
        soc_pen = 0.08 * (
            F.softplus(self.e_min - e, beta=0.5).pow(2)
            + F.softplus(e - self.e_max, beta=0.5).pow(2)
        ).sum(dim=1)

        p_grid = F.softplus(p50 + p_net, beta=0.4)
        p_grid_pk = F.softplus(p_pk + p_net, beta=0.4)
        q_grid = q50 - q_inv
        q_grid_pk = q_pk - q_inv

        s_grid_pk = torch.sqrt(p_grid_pk.pow(2) + q_grid_pk.pow(2) + 1.0)
        s_cat = torch.cat([s_grid_pk, s_floor[:, None]], dim=1)
        s_peak_smooth = self.peak_temp * torch.logsumexp(s_cat / self.peak_temp, dim=1)

        q_grid_abs = torch.sqrt(q_grid.pow(2) + 1.0)
        xi_pf = F.softplus(q_grid_abs - self.tan_phi * p_grid, beta=0.4)
        q_inv_abs = torch.sqrt(q_inv.pow(2) + 1.0)

        cost = (
            (c_eff * p_grid * self.dt).sum(dim=1)
            + (self.c_deg * p_dis * self.dt).sum(dim=1)
            + (self.c_pf * xi_pf * self.dt).sum(dim=1)
            + (self.c_q * q_inv_abs * self.dt).sum(dim=1)
            + self.c_dem * s_peak_smooth
            - self.v_term * e[:, -1]
            + soc_pen
        )
        return cost

    def forward(
        self,
        p50: torch.Tensor,
        q50: torch.Tensor,
        p_pk: torch.Tensor,
        q_pk: torch.Tensor,
        c_eff: torch.Tensor,
        e_init: torch.Tensor,
        s_floor: torch.Tensor,
        differentiate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns differentiable optimal dispatch plan (p_ch, p_dis, q_inv) in kW / kVAr."""
        bsz, H = p50.shape
        device, dtype = p50.device, p50.dtype

        # Warm initialization: cancel reactive load inside disk + slight discharge on predicted peaks
        u_n = torch.zeros((bsz, H), device=device, dtype=dtype)
        q_n = torch.clamp(q50.detach() / self.s_max, -0.95, 0.95)
        u_n, q_n = self._project_circle(u_n, q_n)

        v_u = torch.ones_like(u_n)
        v_q = torch.ones_like(q_n)
        total_steps = self.k_warm + (self.k_diff if differentiate else 0)

        with torch.enable_grad():
            for step in range(total_steps):
                track = differentiate and (step >= self.k_warm)
                if not track:
                    u_n = u_n.detach().requires_grad_(True)
                    q_n = q_n.detach().requires_grad_(True)

                obj = self._inner_objective(u_n, q_n, p50, q50, p_pk, q_pk, c_eff, e_init, s_floor)
                g_u, g_q = torch.autograd.grad(obj.sum(), (u_n, q_n), create_graph=track)

                # Detached diagonal RMS preconditioner keeps ToU, PF & peak gradients balanced
                v_u = 0.85 * v_u.detach() + 0.15 * g_u.detach().pow(2)
                v_q = 0.85 * v_q.detach() + 0.15 * g_q.detach().pow(2)

                lr_t = self.inner_lr * (0.97 ** step)
                u_n = u_n - lr_t * g_u / (v_u.sqrt() + 1e-2)
                q_n = q_n - lr_t * g_q / (v_q.sqrt() + 1e-2)
                u_n, q_n = self._project_circle(u_n, q_n)

        p_net = u_n * self.s_max
        p_ch = F.relu(p_net)
        p_dis = F.relu(-p_net)
        q_inv = q_n * self.s_max
        return p_ch, p_dis, q_inv

    def evaluate_true_bill(
        self,
        p_ch_plan: torch.Tensor,
        p_dis_plan: torch.Tensor,
        q_inv_plan: torch.Tensor,
        y_p: torch.Tensor,
        y_q: torch.Tensor,
        c_eff: torch.Tensor,
        e_init: torch.Tensor,
        s_floor: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Evaluates a forecast-planned dispatch on TRUE ground-truth (y_p, y_q) with exact
        sequential SoC bounds and 4-quadrant capability-circle clipping.
        Running out of battery SoC during an under-predicted furnace surge immediately
        triggers the $18/kVA peak ratchet in the returned bill.
        """
        bsz, H = y_p.shape
        soc = e_init
        p_grid_list, q_grid_list, p_dis_list, q_inv_list = [], [], [], []

        for t in range(H):
            max_ch = torch.clamp((self.e_max - soc) / (self.eta_ch * self.dt), min=0.0, max=self.p_max)
            max_dis = torch.clamp((soc - self.e_min) * self.eta_dis / self.dt, min=0.0, max=self.p_max)

            p_ch = torch.minimum(p_ch_plan[:, t], max_ch)
            p_dis = torch.minimum(p_dis_plan[:, t], torch.minimum(max_dis, y_p[:, t] + p_ch))
            p_net = p_ch - p_dis

            q_headroom = torch.sqrt(torch.clamp(self.s_max * self.s_max - p_net.pow(2), min=1e-6))
            q_inv = torch.clamp(q_inv_plan[:, t], -q_headroom, q_headroom)

            p_grid = F.relu(y_p[:, t] + p_net)
            q_grid = y_q[:, t] - q_inv

            m_t = mask[:, t]
            soc = torch.clamp(
                soc + m_t * self.dt * (self.eta_ch * p_ch - p_dis / self.eta_dis),
                min=self.e_min,
                max=self.e_max,
            )

            p_grid_list.append(p_grid * m_t)
            q_grid_list.append(q_grid * m_t)
            p_dis_list.append(p_dis * m_t)
            q_inv_list.append(q_inv * m_t)

        p_grid_all = torch.stack(p_grid_list, dim=1)
        q_grid_all = torch.stack(q_grid_list, dim=1)
        p_dis_all = torch.stack(p_dis_list, dim=1)
        q_inv_all = torch.stack(q_inv_list, dim=1)

        s_grid_all = torch.sqrt(p_grid_all.pow(2) + q_grid_all.pow(2) + 1e-4)
        s_peak = torch.maximum(s_grid_all.max(dim=1).values, s_floor)
        xi_pf = F.relu(torch.abs(q_grid_all) - self.tan_phi * p_grid_all)

        bill = (
            (c_eff * p_grid_all * self.dt).sum(dim=1)
            + (self.c_deg * p_dis_all * self.dt).sum(dim=1)
            + (self.c_pf * xi_pf * self.dt).sum(dim=1)
            + (self.c_q * torch.abs(q_inv_all) * self.dt).sum(dim=1)
            + self.c_dem * s_peak
            - self.v_term * soc
        )
        return bill