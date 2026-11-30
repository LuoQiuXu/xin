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

VALID_G5_MODES = ("off", "fc", "fc_cc", "bcl", "joint")
G5_GROUP_NAMES = ("Many", "Medium", "Few")


@dataclass(frozen=True)
class G5Config:
    """Configuration for G5 EM-posterior semantic reliability gating."""

    mode: str = "off"
    start_epoch: int = 161
    w_min: float = 0.25
    eps: float = 1e-12
    cc_anchor_threshold: float = 0.65
    cc_anchor_power: float = 2.0
    cc_shrinkage_mass: float = 50.0
    cc_max_logit_shift: float = 0.35
    cc_min_anchor_mass: float = 10.0
    cc_many_count_threshold: float = 100.0
    cc_few_count_threshold: float = 20.0

    def __post_init__(self) -> None:
        if self.mode not in VALID_G5_MODES:
            raise ValueError(f"g5_mode must be one of {VALID_G5_MODES}, got {self.mode!r}")
        if int(self.start_epoch) < 2:
            raise ValueError(f"g5_start_epoch must be >= 2 so an EM init epoch precedes it, got {self.start_epoch}")
        if not math.isfinite(float(self.w_min)) or not 0.0 < float(self.w_min) <= 1.0:
            raise ValueError(f"g5_w_min must be finite in (0, 1], got {self.w_min}")
        if not math.isfinite(float(self.eps)) or float(self.eps) <= 0.0:
            raise ValueError(f"g5_eps must be finite and positive, got {self.eps}")
        if not 0.0 < float(self.cc_anchor_threshold) < 1.0:
            raise ValueError("g5_cc_anchor_threshold must be in (0, 1)")
        if not math.isfinite(float(self.cc_anchor_power)) or float(self.cc_anchor_power) <= 0.0:
            raise ValueError("g5_cc_anchor_power must be finite and positive")
        if not math.isfinite(float(self.cc_shrinkage_mass)) or float(self.cc_shrinkage_mass) < 0.0:
            raise ValueError("g5_cc_shrinkage_mass must be finite and non-negative")
        if not math.isfinite(float(self.cc_max_logit_shift)) or float(self.cc_max_logit_shift) < 0.0:
            raise ValueError("g5_cc_max_logit_shift must be finite and non-negative")
        if not math.isfinite(float(self.cc_min_anchor_mass)) or float(self.cc_min_anchor_mass) < 0.0:
            raise ValueError("g5_cc_min_anchor_mass must be finite and non-negative")
        if not math.isfinite(float(self.cc_many_count_threshold)) or float(self.cc_many_count_threshold) <= 0.0:
            raise ValueError("g5_cc_many_count_threshold must be finite and positive")
        if not math.isfinite(float(self.cc_few_count_threshold)) or float(self.cc_few_count_threshold) <= 0.0:
            raise ValueError("g5_cc_few_count_threshold must be finite and positive")
        if float(self.cc_few_count_threshold) > float(self.cc_many_count_threshold):
            raise ValueError("g5_cc_few_count_threshold cannot exceed g5_cc_many_count_threshold")

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def use_fc_weight(self) -> bool:
        return self.mode in ("fc", "fc_cc", "joint")

    @property
    def use_bcl_gate(self) -> bool:
        return self.mode in ("bcl", "joint")

    @property
    def use_class_conditional_calibration(self) -> bool:
        return self.mode == "fc_cc"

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
        cc_anchor_threshold=float(getattr(args, "g5_cc_anchor_threshold", 0.65)),
        cc_anchor_power=float(getattr(args, "g5_cc_anchor_power", 2.0)),
        cc_shrinkage_mass=float(getattr(args, "g5_cc_shrinkage_mass", 50.0)),
        cc_max_logit_shift=float(getattr(args, "g5_cc_max_logit_shift", 0.35)),
        cc_min_anchor_mass=float(getattr(args, "g5_cc_min_anchor_mass", 10.0)),
        cc_many_count_threshold=float(getattr(args, "g5_cc_many_count_threshold", 100.0)),
        cc_few_count_threshold=float(getattr(args, "g5_cc_few_count_threshold", 20.0)),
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
        "p_clean": p_clean.to(torch.float32).detach(),
        "gamma": gamma.to(torch.float32).detach(),
        "r": r.to(torch.float32).detach(),
        "g": g.to(torch.float32).detach(),
    }


@torch.no_grad()
def calibrate_class_conditional_reliability(
    raw_reliability: torch.Tensor,
    clean_probabilities: torch.Tensor,
    clean_prior: torch.Tensor,
    *,
    w_min: float = 0.25,
    anchor_threshold: float = 0.65,
    anchor_power: float = 2.0,
    shrinkage_mass: float = 50.0,
    max_logit_shift: float = 0.35,
    min_anchor_mass: float = 10.0,
    many_count_threshold: float = 100.0,
    few_count_threshold: float = 20.0,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Calibrate only systematic low-reliability offsets across frequency groups.

    Group membership is inferred from the estimated clean prior (N*pi), and
    samples are softly assigned with p_clean. Anchor weights depend only on
    the model-derived posterior reliability. No clean/noisy truth is accepted.

    The correction is positive-only and capped: it can lift an under-confident
    group but cannot further suppress a group or arbitrarily amplify its gates.
    """
    if not 0.0 < float(w_min) <= 1.0:
        raise ValueError("w_min must be in (0, 1]")
    if not 0.0 < float(anchor_threshold) < 1.0:
        raise ValueError("anchor_threshold must be in (0, 1)")
    if float(anchor_power) <= 0.0 or not math.isfinite(float(anchor_power)):
        raise ValueError("anchor_power must be finite and positive")
    if float(shrinkage_mass) < 0.0 or not math.isfinite(float(shrinkage_mass)):
        raise ValueError("shrinkage_mass must be finite and non-negative")
    if float(max_logit_shift) < 0.0 or not math.isfinite(float(max_logit_shift)):
        raise ValueError("max_logit_shift must be finite and non-negative")
    if float(min_anchor_mass) < 0.0 or not math.isfinite(float(min_anchor_mass)):
        raise ValueError("min_anchor_mass must be finite and non-negative")
    if (
        not math.isfinite(float(many_count_threshold))
        or not math.isfinite(float(few_count_threshold))
        or float(many_count_threshold) <= 0.0
        or float(few_count_threshold) <= 0.0
    ):
        raise ValueError("frequency count thresholds must be finite and positive")
    if float(few_count_threshold) > float(many_count_threshold):
        raise ValueError("few_count_threshold cannot exceed many_count_threshold")
    if float(eps) <= 0.0 or not math.isfinite(float(eps)):
        raise ValueError("eps must be finite and positive")

    r = raw_reliability.detach().to(device="cpu", dtype=torch.float64)
    p_clean = clean_probabilities.detach().to(device="cpu", dtype=torch.float64)
    pi = clean_prior.detach().to(device="cpu", dtype=torch.float64)
    if r.ndim != 1 or r.numel() == 0:
        raise ValueError("raw_reliability must have shape [N]")
    n_samples = int(r.numel())
    if p_clean.ndim != 2 or p_clean.shape[0] != n_samples or p_clean.shape[1] < 2:
        raise ValueError("clean_probabilities must have shape [N, K]")
    num_classes = int(p_clean.shape[1])
    if pi.shape != (num_classes,):
        raise ValueError("clean_prior must have shape [K]")
    if not bool(torch.isfinite(r).all()) or bool(torch.any((r < 0.0) | (r > 1.0))):
        raise ValueError("raw_reliability must be finite and in [0, 1]")
    if not bool(torch.isfinite(p_clean).all()) or bool(torch.any(p_clean < 0.0)):
        raise ValueError("clean_probabilities must be finite and non-negative")
    if not torch.allclose(p_clean.sum(dim=1), torch.ones(n_samples, dtype=p_clean.dtype), atol=1e-5, rtol=0):
        raise ValueError("clean_probabilities rows must sum to one")
    if not bool(torch.isfinite(pi).all()) or bool(torch.any(pi <= 0.0)):
        raise ValueError("clean_prior must be positive and finite")
    pi = pi / pi.sum()

    expected_counts = pi * float(n_samples)
    many_ids = expected_counts > float(many_count_threshold)
    medium_ids = (expected_counts >= float(few_count_threshold)) & (
        expected_counts <= float(many_count_threshold)
    )
    few_ids = expected_counts < float(few_count_threshold)
    class_groups = (many_ids, medium_ids, few_ids)
    if any(int(mask.sum().item()) == 0 for mask in class_groups):
        raise ValueError(
            "Estimated clean prior must populate Many, Medium, and Few groups; "
            f"expected counts range=[{float(expected_counts.min()):.4f}, "
            f"{float(expected_counts.max()):.4f}]"
        )

    group_probabilities = torch.stack(
        [p_clean[:, class_mask].sum(dim=1) for class_mask in class_groups], dim=1
    ).clamp_min(0.0)
    group_probabilities = group_probabilities / group_probabilities.sum(dim=1, keepdim=True).clamp_min(eps)

    # High-reliability samples act as unlabeled anchors. The smooth ramp avoids
    # a discontinuous hard selection and reduces the influence of low-r samples.
    anchor_weights = (
        (r - float(anchor_threshold)).clamp_min(0.0) / (1.0 - float(anchor_threshold))
    ).clamp(0.0, 1.0).pow(float(anchor_power))
    logit_r = torch.logit(r.clamp(float(eps), 1.0 - float(eps)))
    global_anchor_mass = anchor_weights.sum()
    if float(global_anchor_mass.item()) > float(eps):
        global_center = (anchor_weights * logit_r).sum() / global_anchor_mass
    else:
        global_center = torch.zeros((), dtype=torch.float64)

    group_support = torch.zeros(3, dtype=torch.float64)
    group_centers = global_center.repeat(3)
    group_offsets = torch.zeros(3, dtype=torch.float64)
    for group_index in range(3):
        soft_anchor = anchor_weights * group_probabilities[:, group_index]
        support = soft_anchor.sum()
        group_support[group_index] = support
        if float(support.item()) < float(min_anchor_mass) or float(global_anchor_mass.item()) <= float(eps):
            continue
        raw_center = (soft_anchor * logit_r).sum() / support
        shrunk_center = (
            support * raw_center + float(shrinkage_mass) * global_center
        ) / (support + float(shrinkage_mass)).clamp_min(float(eps))
        group_centers[group_index] = shrunk_center
        # Positive-only correction: preserve already high-reliability groups.
        group_offsets[group_index] = (global_center - shrunk_center).clamp(
            min=0.0, max=float(max_logit_shift)
        )

    sample_shift = group_probabilities @ group_offsets
    calibrated_r = torch.sigmoid(logit_r + sample_shift).clamp(0.0, 1.0)
    raw_g = float(w_min) + (1.0 - float(w_min)) * r
    calibrated_g = float(w_min) + (1.0 - float(w_min)) * calibrated_r
    return {
        "r_calibrated": calibrated_r.to(torch.float32).detach(),
        "g_raw": raw_g.to(torch.float32).detach(),
        "g_calibrated": calibrated_g.clamp(float(w_min), 1.0).to(torch.float32).detach(),
        "group_probabilities": group_probabilities.to(torch.float32).detach(),
        "group_offsets": group_offsets.to(torch.float32).detach(),
        "group_support": group_support.to(torch.float32).detach(),
        "group_centers": group_centers.to(torch.float32).detach(),
        "anchor_weights": anchor_weights.to(torch.float32).detach(),
        "global_anchor_mass": global_anchor_mass.to(torch.float32).detach(),
        "global_anchor_center": global_center.to(torch.float32).detach(),
        "expected_class_counts": expected_counts.to(torch.float32).detach(),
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
        self.calibrated_r_values: Optional[torch.Tensor] = None
        self.raw_weights: Optional[torch.Tensor] = None
        self.weights: Optional[torch.Tensor] = None
        self.clean_probabilities: Optional[torch.Tensor] = None
        self.group_probabilities: Optional[torch.Tensor] = None
        self.group_offsets: Optional[torch.Tensor] = None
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
        raw_r = res["r"]
        raw_g = res["g"]
        if cfg.use_class_conditional_calibration:
            cc = calibrate_class_conditional_reliability(
                raw_r,
                res["p_clean"],
                clean_prior,
                w_min=cfg.w_min,
                anchor_threshold=cfg.cc_anchor_threshold,
                anchor_power=cfg.cc_anchor_power,
                shrinkage_mass=cfg.cc_shrinkage_mass,
                max_logit_shift=cfg.cc_max_logit_shift,
                min_anchor_mass=cfg.cc_min_anchor_mass,
                many_count_threshold=cfg.cc_many_count_threshold,
                few_count_threshold=cfg.cc_few_count_threshold,
                eps=max(cfg.eps, 1e-6),
            )
            calibrated_r = cc["r_calibrated"]
            effective_g = cc["g_calibrated"]
            self.group_probabilities = cc["group_probabilities"]
            self.group_offsets = cc["group_offsets"]
            cc_meta = {
                "cc_global_anchor_mass": float(cc["global_anchor_mass"].item()),
                "cc_global_anchor_center": float(cc["global_anchor_center"].item()),
                "cc_group_support": cc["group_support"].tolist(),
                "cc_group_centers": cc["group_centers"].tolist(),
                "cc_group_offsets": cc["group_offsets"].tolist(),
                "cc_expected_class_counts_min": float(cc["expected_class_counts"].min().item()),
                "cc_expected_class_counts_max": float(cc["expected_class_counts"].max().item()),
                "cc_calibrated_r_mean": float(calibrated_r.mean().item()),
                "cc_calibrated_g_mean": float(effective_g.mean().item()),
                "cc_mean_positive_logit_shift": float(
                    (self.group_probabilities @ self.group_offsets).mean().item()
                ),
            }
        else:
            calibrated_r = raw_r
            effective_g = raw_g
            self.group_probabilities = None
            self.group_offsets = None
            cc_meta = {}

        if not bool(torch.isfinite(raw_r).all()) or not bool(torch.isfinite(effective_g).all()):
            raise RuntimeError("Non-finite G5 reliability or gate weights computed")
        if bool(torch.any(effective_g < cfg.w_min - 1e-6)) or bool(torch.any(effective_g > 1.0 + 1e-6)):
            raise RuntimeError("G5 gate weights fell outside [w_min, 1.0]")

        self.r_values = raw_r
        self.calibrated_r_values = calibrated_r
        self.raw_weights = raw_g
        self.weights = effective_g
        self.clean_probabilities = res["p_clean"]
        self.last_updated_epoch = int(epoch)

        return {
            "epoch": int(epoch),
            "r_mean": float(raw_r.mean().item()),
            "r_median": float(raw_r.median().item()),
            "r_q10": float(torch.quantile(raw_r, 0.10).item()),
            "r_q90": float(torch.quantile(raw_r, 0.90).item()),
            "r_lt_02_count": int((raw_r < 0.2).sum().item()),
            "r_lt_05_count": int((raw_r < 0.5).sum().item()),
            "g_mean": float(effective_g.mean().item()),
            "g_median": float(effective_g.median().item()),
            "g_min": float(effective_g.min().item()),
            "g_max": float(effective_g.max().item()),
            "g_raw_mean": float(raw_g.mean().item()),
            "r_calibrated_mean": float(calibrated_r.mean().item()),
            **cc_meta,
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
