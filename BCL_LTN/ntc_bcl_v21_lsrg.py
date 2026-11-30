"""G5: EM-Posterior Guided Semantic Reliability Gating (LSRG).

This module implements:
1. Sample-level Bayesian clean-label posterior estimation under the online
   blended (prior, transition) model:
       p_clean(c | x_i) = normalize_c(p_bal(c | x_i) * pi_hat_c)
       gamma_i(c)       = normalize_c(p_clean(c | x_i) * T_hat[c, y_tilde_i])
       r_i              = gamma_i(y_tilde_i)
       g_i              = w_min + (1 - w_min) * r_i
2. An explicit source_index -> dataset_position cache verifying observed-label
   alignment on every training mini-batch before supplying detached g_i gates.

Transition orientation strictly follows BCL_LTN convention:
    T_hat[c, j] = P(observed label = j | true clean class = c).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

VALID_G5_MODES = ("off", "fc", "bcl", "joint")


@dataclass(frozen=True)
class G5Config:
    """Configuration for G5 EM-posterior semantic reliability gating."""

    mode: str = "off"
    start_epoch: int = 161
    w_min: float = 0.25
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if self.mode not in VALID_G5_MODES:
            raise ValueError(f"g5_mode must be one of {VALID_G5_MODES}, got {self.mode!r}")
        if int(self.start_epoch) < 2:
            raise ValueError(f"g5_start_epoch must be >= 2 so an EM init epoch precedes it, got {self.start_epoch}")
        if not math.isfinite(float(self.w_min)) or not 0.0 < float(self.w_min) <= 1.0:
            raise ValueError(f"g5_w_min must be finite in (0, 1], got {self.w_min}")
        if not math.isfinite(float(self.eps)) or float(self.eps) <= 0.0:
            raise ValueError(f"g5_eps must be finite and positive, got {self.eps}")

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def use_fc_weight(self) -> bool:
        return self.mode in ("fc", "joint")

    @property
    def use_bcl_gate(self) -> bool:
        return self.mode in ("bcl", "joint")

    @property
    def init_em_epoch(self) -> int:
        return int(self.start_epoch) - 1


def build_g5_config(args) -> G5Config:
    """Construct and schedule-validate G5Config from CLI args."""
    cfg = G5Config(
        mode=str(getattr(args, "g5_mode", "off")),
        start_epoch=int(getattr(args, "g5_start_epoch", 161)),
        w_min=float(getattr(args, "g5_w_min", 0.25)),
        eps=float(getattr(args, "g5_eps", 1e-12)),
    )
    if cfg.enabled:
        warmup = int(getattr(args, "warmup_epochs", 20))
        interval = int(getattr(args, "estimate_interval", 5))
        epochs = int(getattr(args, "epochs", 200))
        init_ep = cfg.init_em_epoch
        if init_ep < warmup or init_ep >= epochs or ((init_ep - warmup) % interval != 0):
            raise ValueError(
                f"g5_start_epoch={cfg.start_epoch} requires init_em_epoch={init_ep} to be a valid "
                f"EM update epoch (warmup={warmup}, interval={interval}, epochs={epochs})"
            )
    return cfg


@torch.no_grad()
def compute_em_bayes_clean_posterior(
    teacher_probs: torch.Tensor,
    observed_labels: torch.Tensor,
    clean_prior: torch.Tensor,
    transition: torch.Tensor,
    *,
    w_min: float = 0.25,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Compute detached clean-label posterior gamma, reliability r, and gate g."""
    if not math.isfinite(float(w_min)) or not 0.0 < float(w_min) <= 1.0:
        raise ValueError("w_min must be finite in (0, 1]")
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError("eps must be positive and finite")

    probs = teacher_probs.detach().to(device="cpu", dtype=torch.float64)
    obs = observed_labels.detach().to(device="cpu", dtype=torch.long)
    pi = clean_prior.detach().to(device="cpu", dtype=torch.float64)
    t_mat = transition.detach().to(device="cpu", dtype=torch.float64)

    if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] < 2:
        raise ValueError("teacher_probs must have shape [N, K] with K >= 2")
    n_samples, num_classes = probs.shape
    if obs.shape != (n_samples,) or bool(torch.any((obs < 0) | (obs >= num_classes))):
        raise ValueError("observed_labels must be valid class IDs with shape [N]")
    if pi.shape != (num_classes,) or not bool(torch.isfinite(pi).all()) or bool(torch.any(pi <= 0)):
        raise ValueError("clean_prior must be a positive finite [K] tensor")
    if (
        t_mat.shape != (num_classes, num_classes)
        or not bool(torch.isfinite(t_mat).all())
        or bool(torch.any(t_mat < 0))
    ):
        raise ValueError("transition must be finite non-negative [K, K]")

    pi = pi / pi.sum()
    p_clean_joint = probs * pi.unsqueeze(0)
    p_clean_mass = p_clean_joint.sum(dim=1, keepdim=True)
    if not bool(torch.isfinite(p_clean_mass).all()) or bool(torch.any(p_clean_mass <= 0)):
        raise RuntimeError("G5 p_clean normalization encountered non-positive mass")
    p_clean = p_clean_joint / p_clean_mass

    likelihood = t_mat[:, obs].T  # [N, K], where T[c, j] = P(y_tilde=j | y=c)
    post_joint = p_clean * likelihood
    post_denom = post_joint.sum(dim=1, keepdim=True) + float(eps)
    gamma = post_joint / post_denom

    row_ids = torch.arange(n_samples, dtype=torch.long)
    r = gamma[row_ids, obs].clamp(0.0, 1.0)
    g = (float(w_min) + (1.0 - float(w_min)) * r).clamp(float(w_min), 1.0)
    return {
        "gamma": gamma.to(torch.float32).detach(),
        "r": r.to(torch.float32).detach(),
        "g": g.to(torch.float32).detach(),
    }


class SampleReliabilityCache:
    """Maps CIFAR source indices to dataset positions and stores detached (r_i, g_i)."""

    def __init__(self, source_indices, observed_labels: torch.Tensor):
        idx_t = torch.as_tensor(source_indices, dtype=torch.long).detach().cpu()
        obs_t = observed_labels.detach().cpu().to(torch.long)
        if idx_t.ndim != 1 or idx_t.numel() == 0 or obs_t.shape != idx_t.shape:
            raise ValueError("source_indices and observed_labels must have matching 1-D shapes")
        if bool(torch.any(idx_t < 0)) or torch.unique(idx_t).numel() != idx_t.numel():
            raise ValueError("source_indices must contain unique non-negative integers")

        self.dataset_indices = idx_t.clone()
        self.expected_observed = obs_t.clone()
        self.num_samples = int(idx_t.numel())
        self.max_source_index = int(idx_t.max().item())

        lut = torch.full((self.max_source_index + 1,), -1, dtype=torch.long)
        lut[idx_t] = torch.arange(self.num_samples, dtype=torch.long)
        self.source_to_pos = lut

        self.r_values: Optional[torch.Tensor] = None
        self.weights: Optional[torch.Tensor] = None
        self.last_updated_epoch: Optional[int] = None

    @torch.no_grad()
    def update_from_em(
        self,
        *,
        epoch: int,
        teacher_probs: torch.Tensor,
        clean_prior: torch.Tensor,
        transition: torch.Tensor,
        cfg: G5Config,
    ) -> Dict[str, object]:
        if teacher_probs.shape[0] != self.num_samples:
            raise ValueError("teacher_probs row count does not match cache size")
        res = compute_em_bayes_clean_posterior(
            teacher_probs,
            self.expected_observed,
            clean_prior,
            transition,
            w_min=cfg.w_min,
            eps=cfg.eps,
        )
        r = res["r"]
        g = res["g"]
        if not bool(torch.isfinite(r).all()) or not bool(torch.isfinite(g).all()):
            raise RuntimeError("Non-finite G5 reliability or gate weights computed")
        if bool(torch.any(g < cfg.w_min - 1e-6)) or bool(torch.any(g > 1.0 + 1e-6)):
            raise RuntimeError("G5 gate weights fell outside [w_min, 1.0]")

        self.r_values = r
        self.weights = g
        self.last_updated_epoch = int(epoch)

        return {
            "epoch": int(epoch),
            "r_mean": float(r.mean().item()),
            "r_median": float(r.median().item()),
            "r_q10": float(torch.quantile(r, 0.10).item()),
            "r_q90": float(torch.quantile(r, 0.90).item()),
            "r_lt_02_count": int((r < 0.2).sum().item()),
            "r_lt_05_count": int((r < 0.5).sum().item()),
            "g_mean": float(g.mean().item()),
            "g_median": float(g.median().item()),
            "g_min": float(g.min().item()),
            "g_max": float(g.max().item()),
        }

    @torch.no_grad()
    def lookup_batch(
        self,
        batch_source_indices: torch.Tensor,
        batch_observed: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.weights is None or self.r_values is None:
            raise RuntimeError("G5 reliability cache queried before EM initialization")
        src = batch_source_indices.detach().cpu().to(torch.long)
        obs = batch_observed.detach().cpu().to(torch.long)
        if src.ndim != 1 or obs.shape != src.shape:
            raise ValueError("Batch source indices and observed labels must share shape [B]")
        if bool(torch.any((src < 0) | (src > self.max_source_index))):
            raise RuntimeError("Batch source index out of valid dataset range")
        pos = self.source_to_pos[src]
        if bool(torch.any(pos < 0)):
            raise RuntimeError("Batch source index missing from training split LUT")
        if not torch.equal(self.expected_observed[pos], obs):
            raise RuntimeError("G5 source_index->position lookup failed observed label parity check")
        return self.weights[pos].detach().clone(), self.r_values[pos].detach().clone()
