import math
from pathlib import Path
import numpy as np


class ConformalEllipse2D:
    """
    Horizon-aware 2D Mahalanobis Conformal Prediction Ellipses for correlated (P, Q) forecasts.
    Calibrated on validation residuals to guarantee >= (1 - alpha) finite-sample joint coverage,
    and projected analytically along the apparent-power growth direction for SOCP peak guards.
    """

    def __init__(self, alpha: float = 0.10, cov_reg: float = 25.0):
        self.alpha = alpha
        self.cov_reg = cov_reg
        self.mean: np.ndarray | None = None      # (H, 2)
        self.cov: np.ndarray | None = None       # (H, 2, 2)
        self.inv_cov: np.ndarray | None = None   # (H, 2, 2)
        self.radii: np.ndarray | None = None     # (H,)

    def fit(
        self,
        y_p: np.ndarray,
        y_q: np.ndarray,
        pred_p: np.ndarray,
        pred_q: np.ndarray,
    ) -> "ConformalEllipse2D":
        n, H = y_p.shape
        res = np.stack([y_p - pred_p, y_q - pred_q], axis=-1).astype(np.float64)  # (N, H, 2)

        self.mean = np.zeros((H, 2), dtype=np.float64)
        self.cov = np.zeros((H, 2, 2), dtype=np.float64)
        self.inv_cov = np.zeros((H, 2, 2), dtype=np.float64)
        self.radii = np.zeros(H, dtype=np.float64)

        q_level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / n)

        for h in range(H):
            r = res[:, h, :]
            mu = np.mean(r, axis=0)
            diff = r - mu
            cov_h = np.cov(diff, rowvar=False) + self.cov_reg * np.eye(2)
            inv_h = np.linalg.inv(cov_h)
            dists = np.sqrt(np.maximum(0.0, np.einsum("ni,ij,nj->n", diff, inv_h, diff)))

            self.mean[h] = mu
            self.cov[h] = cov_h
            self.inv_cov[h] = inv_h
            self.radii[h] = float(np.quantile(dists, q_level))

        return self

    def evaluate_coverage(
        self,
        y_p: np.ndarray,
        y_q: np.ndarray,
        pred_p: np.ndarray,
        pred_q: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, float]:
        res = np.stack([y_p - pred_p, y_q - pred_q], axis=-1).astype(np.float64)
        diff = res - self.mean[None, :, :]
        dists = np.sqrt(np.maximum(0.0, np.einsum("nhi,hij,nhj->nh", diff, self.inv_cov, diff)))
        inside = (dists <= self.radii[None, :]).astype(np.float64)

        if valid_mask is None:
            valid_mask = np.ones_like(inside)

        overall = float((inside * valid_mask).sum() / valid_mask.sum())
        short_1h = float((inside[:, :4] * valid_mask[:, :4]).sum() / valid_mask[:, :4].sum())
        long_24h = float((inside[:, 4:] * valid_mask[:, 4:]).sum() / valid_mask[:, 4:].sum())
        return {
            "overall_2d_coverage": round(overall * 100.0, 2),
            "short_1h_coverage": round(short_1h * 100.0, 2),
            "long_24h_coverage": round(long_24h * 100.0, 2),
        }

    def project_apparent_power_upper(
        self,
        pred_p: np.ndarray,
        pred_q: np.ndarray,
        radius_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Analytical support point of the calibrated 2D ellipse maximizing apparent power S = ||(P, Q)||_2:
            delta* = (scale * r_h) * (Sigma_h @ u) / sqrt(u^T @ Sigma_h @ u)
        """
        p_c = np.maximum(0.0, pred_p + self.mean[None, :, 0])
        q_c = pred_q + self.mean[None, :, 1]
        norm = np.hypot(p_c, q_c)

        # Default arc-furnace ignition vector (~PF 0.894) when plant is currently idle
        u_p = np.where(norm > 25.0, p_c / np.maximum(norm, 1e-6), 0.8944)
        u_q = np.where(norm > 25.0, q_c / np.maximum(norm, 1e-6), 0.4472)
        u = np.stack([u_p, u_q], axis=-1)  # (N, H, 2)

        sigma_u = np.einsum("hij,nhj->nhi", self.cov, u)
        denom = np.sqrt(np.maximum(1e-8, np.einsum("nhi,nhi->nh", u, sigma_u)))
        delta = (radius_scale * self.radii[None, :, None]) * sigma_u / denom[:, :, None]

        p_upper = np.maximum(0.0, p_c + delta[..., 0]).astype(np.float32)
        q_upper = (q_c + delta[..., 1]).astype(np.float32)
        return p_upper, q_upper

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            alpha=self.alpha,
            cov_reg=self.cov_reg,
            mean=self.mean,
            cov=self.cov,
            inv_cov=self.inv_cov,
            radii=self.radii,
        )

    @classmethod
    def load(cls, path: str | Path) -> "ConformalEllipse2D":
        d = np.load(path)
        obj = cls(alpha=float(d["alpha"]), cov_reg=float(d["cov_reg"]))
        obj.mean = d["mean"]
        obj.cov = d["cov"]
        obj.inv_cov = d["inv_cov"]
        obj.radii = d["radii"]
        return obj