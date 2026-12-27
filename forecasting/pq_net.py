import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from forecasting.pq_dataset import HORIZON, P_SCALE, Q_SCALE, S_SCALE


class JointPQNet(nn.Module):
    """
    Regularized Multi-Task Joint (P, Q) Residual Forecaster:
      - Anchors output with a learnable horizon-decay gate blending live persistence (t-1)
        and the holiday-masked 3-week seasonal median
      - Predicts coupled (P, Q) residuals + non-crossing P90/Q90 spreads + Load_Type logits
    """

    def __init__(
        self,
        hist_dim: int = 8,
        fut_dim: int = 14,
        hidden_dim: int = 64,
        horizon: int = HORIZON,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.horizon = horizon

        # Initialize persistence gate: high at h=0 (~0.90), decaying smoothly into 3-week median
        h_idx = torch.arange(horizon, dtype=torch.float32)
        init_gate = (0.88 * torch.exp(-h_idx / 4.0) + 0.02).clamp(0.01, 0.99)
        init_logit = torch.log(init_gate / (1.0 - init_gate)).unsqueeze(0)  # (1, H)
        self.pers_logit_p = nn.Parameter(init_logit.clone())
        self.pers_logit_q = nn.Parameter(init_logit.clone())

        self.hist_gru = nn.GRU(
            input_size=hist_dim,
            hidden_size=48,
            num_layers=1,
            batch_first=True,
        )
        self.horizon_emb = nn.Parameter(torch.randn(1, horizon, 12) * 0.02)

        in_dim = fut_dim + 48 + 12 + 4  # fut + hist_ctx + h_emb + last (P, Q, S, PF)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dec_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dec_norm = nn.LayerNorm(hidden_dim)
        self.dec_drop = nn.Dropout(dropout)

        # Modular head (trainable during Phase 3 DFL fine-tuning)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 48),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(48, 7),  # [delta_p50, dp90, delta_q50, dq90, lt0, lt1, lt2]
        )
        # Near-zero residual init so Epoch 0 starts at the clean persistence-seasonal anchor
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head[-1].bias)

    def freeze_backbone(self) -> None:
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith(("head.", "pers_logit_"))

    def unfreeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, x_hist: torch.Tensor, x_fut: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, h_steps, _ = x_fut.shape

        # Explicit residual anchor from strictly causal inputs
        p_last = x_hist[:, -1, 0:1] * P_SCALE
        q_last = x_hist[:, -1, 1:2] * Q_SCALE
        is_off = x_fut[:, :, 5]
        p_med3w = x_fut[:, :, 12] * P_SCALE
        q_med3w = x_fut[:, :, 13] * Q_SCALE

        gate_p = torch.sigmoid(self.pers_logit_p[:, :h_steps])
        gate_q = torch.sigmoid(self.pers_logit_q[:, :h_steps])
        p_base = gate_p * p_last + (1.0 - gate_p) * (1.0 - is_off) * p_med3w
        q_base = gate_q * q_last + (1.0 - gate_q) * (1.0 - is_off) * q_med3w

        _, h_n = self.hist_gru(x_hist)
        ctx = h_n[-1].unsqueeze(1).expand(-1, h_steps, -1)
        last_state = x_hist[:, -1, :4].unsqueeze(1).expand(-1, h_steps, -1)
        h_emb = self.horizon_emb[:, :h_steps, :].expand(bsz, -1, -1)

        z = self.in_proj(torch.cat([x_fut, ctx, h_emb, last_state], dim=-1))
        dec_out, _ = self.dec_gru(z)
        h = self.dec_drop(self.dec_norm(z + dec_out))

        raw = self.head(h)
        p50 = F.relu(p_base + raw[..., 0] * P_SCALE)
        p90 = p50 + F.softplus(raw[..., 1]) * P_SCALE
        q50 = q_base + raw[..., 2] * Q_SCALE
        q90 = q50 + F.softplus(raw[..., 3]) * Q_SCALE
        lt_logits = raw[..., 4:7]

        return {
            "p50": p50,
            "p90": p90,
            "q50": q50,
            "q90": q90,
            "lt_logits": lt_logits,
        }


def pinball_loss(y_true: torch.Tensor, y_pred: torch.Tensor, q: float) -> torch.Tensor:
    err = y_true - y_pred
    return torch.maximum(q * err, (q - 1.0) * err)


def joint_pq_loss(
    out: dict[str, torch.Tensor],
    y_p: torch.Tensor,
    y_q: torch.Tensor,
    y_lt: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Unbiased multi-horizon loss:
      - 4x horizon weight on short horizons (h=0..3) to prevent 92-step dilution
      - Strictly unbiased q=0.50 median loss on (P, Q, S) for sharp wMAPE
      - Peak-aware q=0.90 tail loss on high-load surges (S > 300 kVA)
    """
    y_s = torch.sqrt(y_p.pow(2) + y_q.pow(2) + 1e-4)
    s50 = torch.sqrt(out["p50"].pow(2) + out["q50"].pow(2) + 1e-4)
    s90 = torch.sqrt(out["p90"].pow(2) + out["q90"].pow(2) + 1e-4)

    # Horizon weighting: give 1h window (h=0..3) 4x weight so it isn't drowned by h=4..95
    h_w = torch.ones((1, mask.shape[1]), device=mask.device, dtype=mask.dtype)
    h_w[:, :4] = 4.0

    w50 = mask * h_w
    w90 = mask * h_w * (1.0 + 0.5 * (y_s > 300.0).float())

    loss_50 = (
        pinball_loss(y_p / P_SCALE, out["p50"] / P_SCALE, 0.50)
        + pinball_loss(y_q / Q_SCALE, out["q50"] / Q_SCALE, 0.50)
        + 0.8 * pinball_loss(y_s / S_SCALE, s50 / S_SCALE, 0.50)
    )
    loss_90 = (
        pinball_loss(y_p / P_SCALE, out["p90"] / P_SCALE, 0.90)
        + pinball_loss(y_q / Q_SCALE, out["q90"] / Q_SCALE, 0.90)
        + 0.8 * pinball_loss(y_s / S_SCALE, s90 / S_SCALE, 0.90)
    )

    reg_loss = (loss_50 * w50).sum() / w50.sum().clamp_min(1.0) + 0.6 * (loss_90 * w90).sum() / w90.sum().clamp_min(1.0)

    ce_raw = F.cross_entropy(
        out["lt_logits"].reshape(-1, 3),
        y_lt.reshape(-1),
        reduction="none",
    ).reshape_as(mask)
    cls_loss = (ce_raw * mask).sum() / mask.sum().clamp_min(1.0)

    return reg_loss + 0.08 * cls_loss