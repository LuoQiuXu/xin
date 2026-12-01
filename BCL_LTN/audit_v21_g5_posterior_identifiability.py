"""Offline Posterior Identifiability Audit for G5 EM-Bayes Reliability Gating.

Tests whether G5's poor Clean_Few vs Noisy_Few_to_Medium separation on
CIFAR-100N Real is driven by transition estimation (T), clean prior estimation
(pi), joint T/pi coupling, or the underlying EMA visual posterior (p_bal) itself.

Evaluates the primary empirical-Oracle factorial conditions alongside direct raw
visual scoring s_i = p_bal(y_obs_i | x_i) and Jeffreys (alpha=0.5) smoothing
sensitivity controls across Ep160, Ep180, Ep200 checkpoints:
    E/E              : (pi_hat,      T_hat)
    E/O_emp          : (pi_hat,      T_emp)          [unsmoothed true_transition.npy]
    O/E_emp          : (pi_emp,      T_hat)
    O/O_emp          : (pi_emp,      T_emp)          [empirical TRAIN oracle counterfactual]
    p_bal_obs        : s_i = p_bal(y_obs_i | x_i)    [direct visual posterior score]
    E/O_jeffreys_0_5 : (pi_hat,      T_jeffreys_0_5) [smoothing sensitivity control]
    O/E_jeffreys_0_5 : (pi_jeff_0_5, T_hat)          [smoothing sensitivity control]
    O/O_jeffreys_0_5 : (pi_jeff_0_5, T_jeffreys_0_5) [smoothing sensitivity control]

Strictly offline: never modifies training code, launches training, constructs
candidates from truth, or accesses official CIFAR-100 TEST.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_LTN.audit_v21_g5_fc_cc import _average_precision, _ece, _roc_auc
from BCL_LTN.make_noisy_lt import group_class_ids
from BCL_LTN.train_noisy_bcl import OfficialTestAudit
from BCL_LTN.train_ntc_bcl_v2 import (
    K,
    N,
    RegimeTruthGate,
    checked_file,
    configure_fp32_determinism,
    evaluate_deterministic_train_probabilities,
    load_regime_observed_inputs,
    read_json,
    safe_torch_load,
    state_dict_sha256,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = (
    WORKTREE_ROOT.parents[1]
    if WORKTREE_ROOT.parent.name == ".worktrees"
    else WORKTREE_ROOT
)
DEFAULT_DATA_ROOT = MAIN_REPO_ROOT / "H2T" / "data" / "cifar100"
DEFAULT_STAGE1_DATA_ROOT = MAIN_REPO_ROOT / "BCL_LTN" / "outputs" / "ntc_bcl_v2_stage1_data_20261126"
DEFAULT_INDICES = (
    MAIN_REPO_ROOT
    / "BCL_AUDIT"
    / "outputs"
    / "data_audit_recheck_20261122_01"
    / "cifar100lt_if100_train_indices_seed0.npy"
)
RUN_NAME = "NTC_BCL_V21_G5_A1_FC_cifar100n_real_seed42_20261130"
DEFAULT_OUT_DIR = (
    WORKTREE_ROOT
    / "BCL_LTN"
    / "outputs"
    / "NTC_BCL_V21_G5_POSTERIOR_IDENTIFIABILITY_AUDIT_20261130"
)

EXPECTED_OBSERVED_MANIFEST_SHA256 = (
    "a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c"
)
CHECKPOINT_SPECS: Dict[int, Dict[str, str]] = {
    160: {
        "file_sha256": "4edb93f246fa73e9b02f862ef27f683200f630bd543b8ca6f002ccb7255bbe42",
        "ema_state_sha256": "2f2b880c3b61f46c87c33f5a3728a24eb48d7489aed5e65c6434e4471a0bfda4",
    },
    180: {
        "file_sha256": "84e62c10e122ab1627ac9db395fd596fc94d5de5288e9b9eb0b5bcbdae04313b",
        "ema_state_sha256": "04011a43dee8e1c3fa1b1dd01fcd37406e02b3d30445f3602cdb3748db6a6cf6",
    },
    200: {
        "file_sha256": "ba62dd22231fbb2061aa4ef70db0d395d475e7f312295f1e61842d0d4a487951",
        "ema_state_sha256": "5baf492c59f5c1116ad0728cc9a42942484aef75c7d2f7517f716b120aadd242",
    },
}
AUDIT_EPOCHS = (160, 180, 200)
EMPIRICAL_COUNTERFACTUALS = ("E/O_emp", "O/E_emp", "O/O_emp")
JEFFREYS_SENSITIVITY_CONTROLS = ("E/O_jeffreys_0_5", "O/E_jeffreys_0_5", "O/O_jeffreys_0_5")
CONDITION_ORDER = (
    "E/E",
    *EMPIRICAL_COUNTERFACTUALS,
    "p_bal_obs",
    *JEFFREYS_SENSITIVITY_CONTROLS,
)
SUBSET_ORDER = (
    "Clean_Few",
    "Clean_Medium",
    "Noisy_Few_to_Medium",
    "Noisy_Few",
    "Noisy_Medium",
    "Noisy_Overall",
)
CONTEXT_SUBSETS = ("Clean_Many", "Clean_Overall", "Noisy_Many")
EVAL_TRANSFORM_IDENTIFIER = (
    "BCL_AUDIT.cifar100lt.data.build_cifar_transforms()[2]: "
    "Compose(ToTensor(), Normalize(mean=(0.4914, 0.4822, 0.4465), "
    "std=(0.2023, 0.1994, 0.201)))"
)


def resolve_default_run_dir() -> Path:
    """Resolve the verified A1-G5-FC run directory containing checkpoints (SHA-checked later)."""
    candidates = [
        WORKTREE_ROOT / "BCL_LTN" / "outputs" / RUN_NAME,
        MAIN_REPO_ROOT / "BCL_LTN" / "outputs" / RUN_NAME,
        MAIN_REPO_ROOT / ".worktrees" / "g5" / "BCL_LTN" / "outputs" / RUN_NAME,
    ]
    for path in candidates:
        if all((path / "checkpoints" / f"epoch_{ep:03d}.pth").is_file() for ep in AUDIT_EPOCHS):
            return path
    return candidates[0]


@torch.no_grad()
def compute_posterior_counterfactual(
    p_bal: torch.Tensor,
    observed_labels: torch.Tensor,
    clean_prior: torch.Tensor,
    transition: torch.Tensor,
    *,
    w_min: float = 0.25,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Compute EM-Bayes clean posterior counterfactual holding p_bal fixed.

    Row orientation strictly follows T[c, j] = P(observed = j | clean = c).
    Rejects non-finite values, invalid shapes, out-of-range labels, and zero or
    non-stochastic transition rows. Does not mutate inputs.
    """
    if not math.isfinite(float(w_min)) or not 0.0 < float(w_min) <= 1.0:
        raise ValueError(f"w_min must be finite in (0, 1], got {w_min}")
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps}")
    for name, val in (
        ("p_bal", p_bal),
        ("observed_labels", observed_labels),
        ("clean_prior", clean_prior),
        ("transition", transition),
    ):
        if not isinstance(val, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

    probs = p_bal.detach().to(device="cpu", dtype=torch.float64)
    obs = observed_labels.detach().to(device="cpu", dtype=torch.long)
    pi = clean_prior.detach().to(device="cpu", dtype=torch.float64)
    t_mat = transition.detach().to(device="cpu", dtype=torch.float64)

    if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] < 2:
        raise ValueError("p_bal must have shape [N, K] with K >= 2")
    n_samples, num_classes = probs.shape
    if obs.shape != (n_samples,):
        raise ValueError(f"observed_labels must have shape ({n_samples},), got {tuple(obs.shape)}")
    if bool(torch.any((obs < 0) | (obs >= num_classes))):
        raise ValueError("observed_labels contains out-of-range class IDs")
    if not bool(torch.isfinite(probs).all()) or bool(torch.any(probs < 0.0)):
        raise ValueError("p_bal must be finite and non-negative")
    prob_sums = probs.sum(dim=1)
    if not torch.allclose(prob_sums, torch.ones(n_samples, dtype=torch.float64), atol=1e-4, rtol=0.0):
        raise ValueError("p_bal rows must be finite probability vectors summing to 1")

    if pi.shape != (num_classes,) or not bool(torch.isfinite(pi).all()) or bool(torch.any(pi <= 0.0)):
        raise ValueError(f"clean_prior must be a positive finite [{num_classes}] tensor")
    if (
        t_mat.shape != (num_classes, num_classes)
        or not bool(torch.isfinite(t_mat).all())
        or bool(torch.any(t_mat < 0.0))
    ):
        raise ValueError(f"transition must be a finite non-negative [{num_classes}, {num_classes}] tensor")

    row_sums = t_mat.sum(dim=1)
    if bool(torch.any(row_sums <= 0.0)):
        raise ValueError("transition contains zero-sum row(s); expected T[clean, observed]")
    if not torch.allclose(row_sums, torch.ones(num_classes, dtype=torch.float64), atol=1e-4, rtol=0.0):
        raise ValueError("transition rows must sum to 1 (orientation T[clean, observed])")

    pi = pi / pi.sum()
    p_clean_joint = probs * pi.unsqueeze(0)
    p_clean_mass = p_clean_joint.sum(dim=1, keepdim=True)
    if not bool(torch.isfinite(p_clean_mass).all()) or bool(torch.any(p_clean_mass <= 0.0)):
        raise RuntimeError("p_clean normalization encountered non-positive mass")
    p_clean = p_clean_joint / p_clean_mass

    likelihood = t_mat[:, obs].T  # [N, K], row=sample, col=candidate clean class c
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
def extract_raw_visual_observed_score(
    p_bal: torch.Tensor,
    observed_labels: torch.Tensor,
) -> np.ndarray:
    """Extract raw EMA visual probability s_i = p_bal(y_obs_i | x_i) without (pi, T) Bayes."""
    if not isinstance(p_bal, torch.Tensor) or not isinstance(observed_labels, torch.Tensor):
        raise TypeError("p_bal and observed_labels must be torch.Tensor objects")
    probs = p_bal.detach().to(device="cpu", dtype=torch.float64)
    obs = observed_labels.detach().to(device="cpu", dtype=torch.long)
    if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] < 2:
        raise ValueError("p_bal must have shape [N, K] with K >= 2")
    n_samples, num_classes = probs.shape
    if obs.shape != (n_samples,) or bool(torch.any((obs < 0) | (obs >= num_classes))):
        raise ValueError("observed_labels shape or class index out of range")
    if not bool(torch.isfinite(probs).all()) or bool(torch.any(probs < 0.0)):
        raise ValueError("p_bal must be finite and non-negative")
    row_ids = torch.arange(n_samples, dtype=torch.long)
    return probs[row_ids, obs].numpy().astype(np.float64, copy=True)


def build_oracle_prior_and_transition(
    clean_labels: np.ndarray,
    observed_labels: np.ndarray,
    *,
    num_classes: int = K,
    smoothing: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Construct unsmoothed empirical and Jeffreys-smoothed oracle prior/transition.

    Row orientation strictly satisfies T[clean_class, observed_class]. Inputs
    are never mutated.
    """
    if not math.isfinite(float(smoothing)) or float(smoothing) <= 0.0:
        raise ValueError(f"smoothing must be finite and positive, got {smoothing}")
    clean = np.asarray(clean_labels)
    obs = np.asarray(observed_labels)
    if clean.ndim != 1 or obs.ndim != 1 or clean.shape != obs.shape or clean.size == 0:
        raise ValueError("clean_labels and observed_labels must be non-empty 1-D arrays of equal length")
    if not np.issubdtype(clean.dtype, np.integer) or not np.issubdtype(obs.dtype, np.integer):
        raise TypeError("clean_labels and observed_labels must be integer arrays")
    clean_i = np.array(clean, dtype=np.int64, copy=True)
    obs_i = np.array(obs, dtype=np.int64, copy=True)
    if np.any((clean_i < 0) | (clean_i >= num_classes)) or np.any((obs_i < 0) | (obs_i >= num_classes)):
        raise ValueError("Labels contain out-of-range class IDs")

    clean_counts = np.bincount(clean_i, minlength=num_classes).astype(np.int64)
    obs_counts = np.bincount(obs_i, minlength=num_classes).astype(np.int64)
    if np.any(clean_counts <= 0):
        raise ValueError("Unsmoothed empirical transition has zero-support clean class row")

    trans_counts = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(trans_counts, (clean_i, obs_i), 1)

    alpha = float(smoothing)
    n_total = float(clean_i.size)
    pi_emp = clean_counts.astype(np.float64) / n_total
    pi_oracle = (clean_counts.astype(np.float64) + alpha) / (n_total + alpha * float(num_classes))

    t_emp = trans_counts.astype(np.float64) / clean_counts[:, None].astype(np.float64)
    t_smoothed = trans_counts.astype(np.float64) + alpha
    t_oracle = t_smoothed / t_smoothed.sum(axis=1, keepdims=True)
    return {
        "empirical_clean_counts": clean_counts,
        "empirical_observed_counts": obs_counts,
        "empirical_transition_counts": trans_counts,
        "pi_empirical": pi_emp,
        "t_empirical": t_emp,
        "pi_oracle": pi_oracle,
        "t_oracle": t_oracle,
    }


def _summarize_subset(
    r_values: np.ndarray,
    mask: np.ndarray,
    w_min: float = 0.25,
    *,
    include_gate: bool = True,
) -> Dict[str, object]:
    cnt = int(mask.sum())
    if cnt == 0:
        return {
            "count": 0,
            "mean_r": None,
            "median_r": None,
            "q10_r": None,
            "q90_r": None,
            "r_lt_02_pct": None,
            "r_lt_05_pct": None,
            "mean_g": None,
        }
    vals = np.asarray(r_values[mask], dtype=np.float64)
    g_vals = float(w_min) + (1.0 - float(w_min)) * vals
    return {
        "count": cnt,
        "mean_r": float(vals.mean()),
        "median_r": float(np.median(vals)),
        "q10_r": float(np.quantile(vals, 0.10)),
        "q90_r": float(np.quantile(vals, 0.90)),
        "r_lt_02_pct": float(100.0 * (vals < 0.2).mean()),
        "r_lt_05_pct": float(100.0 * (vals < 0.5).mean()),
        "mean_g": float(g_vals.mean()) if include_gate else None,
    }


def stratified_bootstrap_pairwise_auroc(
    clean_scores: np.ndarray,
    noisy_scores: np.ndarray,
    *,
    seed: int = 42,
    n_replicates: int = 1000,
) -> Dict[str, object]:
    """Compute stratified bootstrap 95% CI for pairwise AUROC(clean vs noisy)."""
    pos = np.array(clean_scores, dtype=np.float64, copy=True)
    neg = np.array(noisy_scores, dtype=np.float64, copy=True)
    if pos.ndim != 1 or neg.ndim != 1 or pos.size == 0 or neg.size == 0:
        raise ValueError("clean_scores and noisy_scores must be non-empty 1-D arrays")
    if not np.isfinite(pos).all() or not np.isfinite(neg).all():
        raise ValueError("Bootstrap scores must be finite")
    if int(n_replicates) <= 0:
        raise ValueError("n_replicates must be positive")

    y_full = np.concatenate([np.ones(pos.size, dtype=bool), np.zeros(neg.size, dtype=bool)])
    s_full = np.concatenate([pos, neg])
    point_auroc = _roc_auc(y_full, s_full)

    rng = np.random.RandomState(int(seed))
    boot_vals: List[float] = []
    n_pos, n_neg = pos.size, neg.size
    for _ in range(int(n_replicates)):
        p_idx = rng.randint(0, n_pos, size=n_pos)
        n_idx = rng.randint(0, n_neg, size=n_neg)
        p_sample = pos[p_idx]
        n_sample = neg[n_idx]
        if p_sample.size == 0 or n_sample.size == 0:
            continue
        y_b = np.concatenate([np.ones(n_pos, dtype=bool), np.zeros(n_neg, dtype=bool)])
        s_b = np.concatenate([p_sample, n_sample])
        val = _roc_auc(y_b, s_b)
        if val is not None and math.isfinite(val):
            boot_vals.append(float(val))

    if not boot_vals:
        raise RuntimeError("No valid bootstrap replicates retained")
    arr = np.asarray(boot_vals, dtype=np.float64)
    return {
        "n_clean": int(n_pos),
        "n_noisy": int(n_neg),
        "point_auroc": point_auroc,
        "bootstrap_seed": int(seed),
        "requested_replicates": int(n_replicates),
        "retained_replicates": int(arr.size),
        "bootstrap_mean_auroc": float(arr.mean()),
        "ci_95_low": float(np.quantile(arr, 0.025)),
        "ci_95_high": float(np.quantile(arr, 0.975)),
    }


def stratified_bootstrap_paired_auroc_diff(
    clean_scores_cand: np.ndarray,
    noisy_scores_cand: np.ndarray,
    clean_scores_ref: np.ndarray,
    noisy_scores_ref: np.ndarray,
    *,
    seed: int = 42,
    n_replicates: int = 1000,
) -> Dict[str, object]:
    """Paired stratified bootstrap 95% CI for AUROC(cand) - AUROC(ref) on identical samples."""
    pos_c = np.array(clean_scores_cand, dtype=np.float64, copy=True)
    neg_c = np.array(noisy_scores_cand, dtype=np.float64, copy=True)
    pos_r = np.array(clean_scores_ref, dtype=np.float64, copy=True)
    neg_r = np.array(noisy_scores_ref, dtype=np.float64, copy=True)
    if pos_c.shape != pos_r.shape or neg_c.shape != neg_r.shape:
        raise ValueError("Candidate and reference pairwise score vectors must align")

    rng = np.random.RandomState(int(seed))
    diffs: List[float] = []
    n_pos, n_neg = pos_c.size, neg_c.size
    y_b = np.concatenate([np.ones(n_pos, dtype=bool), np.zeros(n_neg, dtype=bool)])
    for _ in range(int(n_replicates)):
        p_idx = rng.randint(0, n_pos, size=n_pos)
        n_idx = rng.randint(0, n_neg, size=n_neg)
        au_c = _roc_auc(y_b, np.concatenate([pos_c[p_idx], neg_c[n_idx]]))
        au_r = _roc_auc(y_b, np.concatenate([pos_r[p_idx], neg_r[n_idx]]))
        if au_c is not None and au_r is not None and math.isfinite(au_c - au_r):
            diffs.append(float(au_c - au_r))
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "bootstrap_seed": int(seed),
        "requested_replicates": int(n_replicates),
        "retained_replicates": int(arr.size),
        "point_diff": float(
            (_roc_auc(y_b, np.concatenate([pos_c, neg_c])) or 0.0)
            - (_roc_auc(y_b, np.concatenate([pos_r, neg_r])) or 0.0)
        ),
        "mean_diff": float(arr.mean()),
        "ci_95_low": float(np.quantile(arr, 0.025)),
        "ci_95_high": float(np.quantile(arr, 0.975)),
    }


def _pairwise_metrics(
    r_values: np.ndarray,
    clean_mask: np.ndarray,
    noisy_mask: np.ndarray,
    *,
    seed: int = 42,
    n_replicates: int = 1000,
) -> Dict[str, object]:
    pos_r = r_values[clean_mask]
    neg_r = r_values[noisy_mask]
    y_clean = np.concatenate([np.ones(pos_r.size, dtype=bool), np.zeros(neg_r.size, dtype=bool)])
    s_clean = np.concatenate([pos_r, neg_r])
    y_noisy = ~y_clean
    s_noisy = 1.0 - s_clean
    boot = stratified_bootstrap_pairwise_auroc(
        pos_r, neg_r, seed=seed, n_replicates=n_replicates
    )
    return {
        "n_clean": int(pos_r.size),
        "n_noisy": int(neg_r.size),
        "total_samples": int(pos_r.size + neg_r.size),
        "auroc": boot["point_auroc"],
        "ap_clean_positive": _average_precision(y_clean, s_clean),
        "ap_noisy_positive": _average_precision(y_noisy, s_noisy),
        "auroc_bootstrap_ci": boot,
    }


def evaluate_condition_diagnostics(
    condition: str,
    r_values: np.ndarray,
    noisy: np.ndarray,
    clean_groups: np.ndarray,
    observed_groups: np.ndarray,
    *,
    w_min: float = 0.25,
    include_gate: bool = True,
    score_semantics: str = "posterior r_i = gamma_i(y_obs)",
    bootstrap_seed: int = 42,
    bootstrap_replicates: int = 1000,
) -> Dict[str, object]:
    """Evaluate subset reliability, overall calibration/discrimination, and pairwise AUROC/AP."""
    clean_target = ~noisy
    masks = {
        "Clean_Overall": clean_target,
        "Clean_Many": clean_target & (clean_groups == "Many"),
        "Clean_Medium": clean_target & (clean_groups == "Medium"),
        "Clean_Few": clean_target & (clean_groups == "Few"),
        "Noisy_Overall": noisy,
        "Noisy_Many": noisy & (clean_groups == "Many"),
        "Noisy_Medium": noisy & (clean_groups == "Medium"),
        "Noisy_Few": noisy & (clean_groups == "Few"),
        "Noisy_Few_to_Medium": noisy & (clean_groups == "Few") & (observed_groups == "Medium"),
    }
    subsets = {
        name: _summarize_subset(r_values, masks[name], w_min=w_min, include_gate=include_gate)
        for name in (*SUBSET_ORDER, *CONTEXT_SUBSETS)
    }

    overall = {
        "n_total": int(noisy.size),
        "n_clean": int(clean_target.sum()),
        "n_noisy": int(noisy.sum()),
        "brier_clean": float(np.mean((r_values - clean_target.astype(np.float64)) ** 2)),
        "ece_clean": _ece(r_values, clean_target),
        "roc_auc": _roc_auc(noisy, 1.0 - r_values),
        "ap_noisy_positive": _average_precision(noisy, 1.0 - r_values),
        "ap_clean_positive": _average_precision(clean_target, r_values),
    }

    pairwise = {
        "Clean_Few_vs_Noisy_Few_to_Medium": _pairwise_metrics(
            r_values,
            masks["Clean_Few"],
            masks["Noisy_Few_to_Medium"],
            seed=bootstrap_seed,
            n_replicates=bootstrap_replicates,
        ),
        "Clean_Few_vs_Noisy_Few": _pairwise_metrics(
            r_values,
            masks["Clean_Few"],
            masks["Noisy_Few"],
            seed=bootstrap_seed,
            n_replicates=bootstrap_replicates,
        ),
    }
    return {
        "condition": condition,
        "score_semantics": score_semantics,
        "subsets": subsets,
        "overall_discrimination": overall,
        "pairwise_discrimination": pairwise,
    }


def _matrix_and_prior_errors(
    pi_hat: np.ndarray,
    t_hat: np.ndarray,
    pi_ref: np.ndarray,
    t_ref: np.ndarray,
    class_groups: Dict[str, np.ndarray],
    pi_eps: float = 1e-12,
) -> Dict[str, object]:
    diag_err = np.abs(np.diag(t_hat) - np.diag(t_ref))
    row_tv = 0.5 * np.abs(t_hat - t_ref).sum(axis=1)
    many_ids, few_ids = class_groups["Many"], class_groups["Few"]
    return {
        "noise_rate_hat": float(1.0 - np.dot(pi_hat, np.diag(t_hat))),
        "noise_rate_ref": float(1.0 - np.dot(pi_ref, np.diag(t_ref))),
        "T_diag_mae": float(diag_err.mean()),
        "T_row_tv_mean": float(row_tv.mean()),
        "T_group_diag_mae": {g: float(diag_err[ids].mean()) for g, ids in class_groups.items()},
        "T_group_row_tv_mean": {g: float(row_tv[ids].mean()) for g, ids in class_groups.items()},
        "pi_mae": float(np.abs(pi_hat - pi_ref).mean()),
        "pi_kl": float(np.sum(pi_ref * np.log((pi_ref + pi_eps) / (pi_hat + pi_eps)))),
        "few_to_many_prior_ratio_hat": float(pi_hat[few_ids].sum() / max(float(pi_hat[many_ids].sum()), pi_eps)),
        "few_to_many_prior_ratio_ref": float(pi_ref[few_ids].sum() / max(float(pi_ref[many_ids].sum()), pi_eps)),
    }


def compute_estimation_error_diagnostics(
    pi_hat: np.ndarray,
    t_hat: np.ndarray,
    oracle: Dict[str, np.ndarray],
    class_groups: Dict[str, np.ndarray],
) -> Dict[str, object]:
    """Compute Section 4C transition/prior errors vs both Jeffreys oracle and unsmoothed empirical."""
    pi_oracle = oracle["pi_oracle"]
    t_oracle = oracle["t_oracle"]
    pi_emp = oracle["pi_empirical"]
    t_emp = oracle["t_empirical"]
    clean_counts = oracle["empirical_clean_counts"]
    obs_counts = oracle["empirical_observed_counts"]
    trans_counts = oracle["empirical_transition_counts"]

    med_ids = class_groups["Medium"]
    few_ids = class_groups["Few"]

    def _pooled_few_to_med(pi_vec: np.ndarray, t_mat: np.ndarray) -> Dict[str, float]:
        few_mass = float(pi_vec[few_ids].sum())
        row_to_med = t_mat[few_ids][:, med_ids].sum(axis=1)
        joint_mass = float(np.dot(pi_vec[few_ids], row_to_med))
        return {
            "joint_prior_weighted_mass": joint_mass,
            "conditional_given_few_clean": float(joint_mass / max(few_mass, 1e-12)),
            "unweighted_mean_few_row_mass": float(row_to_med.mean()),
        }

    few_rows: List[Dict[str, object]] = []
    for cid in few_ids.tolist():
        c_sup = int(clean_counts[cid])
        med_emp_cnt = int(trans_counts[cid, med_ids].sum())
        few_rows.append({
            "class_id": int(cid),
            "clean_row_support": c_sup,
            "observed_count": int(obs_counts[cid]),
            "empirical_diag_count": int(trans_counts[cid, cid]),
            "empirical_to_medium_count": med_emp_cnt,
            "T_hat_diag": float(t_hat[cid, cid]),
            "T_oracle_diag": float(t_oracle[cid, cid]),
            "T_empirical_diag": float(t_emp[cid, cid]),
            "row_tv_hat_vs_oracle": float(0.5 * np.abs(t_hat[cid] - t_oracle[cid]).sum()),
            "row_tv_hat_vs_empirical": float(0.5 * np.abs(t_hat[cid] - t_emp[cid]).sum()),
            "T_hat_row_to_medium_mass": float(t_hat[cid, med_ids].sum()),
            "T_oracle_row_to_medium_mass": float(t_oracle[cid, med_ids].sum()),
            "T_empirical_row_to_medium_mass": float(t_emp[cid, med_ids].sum()),
        })

    return {
        "vs_oracle_jeffreys_0_5": _matrix_and_prior_errors(pi_hat, t_hat, pi_oracle, t_oracle, class_groups),
        "vs_empirical_unsmoothed": _matrix_and_prior_errors(pi_hat, t_hat, pi_emp, t_emp, class_groups),
        "pooled_few_to_medium_transition_mass": {
            "estimated": _pooled_few_to_med(pi_hat, t_hat),
            "oracle_jeffreys_0_5": _pooled_few_to_med(pi_oracle, t_oracle),
            "empirical_unsmoothed": _pooled_few_to_med(pi_emp, t_emp),
        },
        "few_clean_rows": few_rows,
    }


def compute_noisy_few_to_medium_decomposition(
    p_bal: np.ndarray,
    clean: np.ndarray,
    observed: np.ndarray,
    nfm_mask: np.ndarray,
    pi_hat: np.ndarray,
    t_hat: np.ndarray,
    pi_emp: np.ndarray,
    t_emp: np.ndarray,
    pi_jeffreys: np.ndarray,
    t_jeffreys: np.ndarray,
    r_by_cond: Dict[str, np.ndarray],
    p_clean_by_cond: Dict[str, np.ndarray],
) -> Dict[str, object]:
    """Decompose 51 Noisy_Few_to_Medium posteriors into visual p_bal, prior, and T likelihoods."""
    idx = np.flatnonzero(nfm_mask)
    c_true = clean[idx]
    y_obs = observed[idx]
    eps = 1e-12

    pbal_true = p_bal[idx, c_true]
    pbal_obs = p_bal[idx, y_obs]
    pclean_ee_true = p_clean_by_cond["E/E"][idx, c_true]
    pclean_ee_obs = p_clean_by_cond["E/E"][idx, y_obs]
    pclean_oe_emp_true = p_clean_by_cond["O/E_emp"][idx, c_true]
    pclean_oe_emp_obs = p_clean_by_cond["O/E_emp"][idx, y_obs]

    t_hat_c_y = t_hat[c_true, y_obs]
    t_hat_y_y = t_hat[y_obs, y_obs]
    t_emp_c_y = t_emp[c_true, y_obs]
    t_emp_y_y = t_emp[y_obs, y_obs]
    t_jef_c_y = t_jeffreys[c_true, y_obs]
    t_jef_y_y = t_jeffreys[y_obs, y_obs]

    log_vis = np.log((pbal_obs + eps) / (pbal_true + eps))
    log_pi_hat = np.log((pi_hat[y_obs] + eps) / (pi_hat[c_true] + eps))
    log_pi_emp = np.log((pi_emp[y_obs] + eps) / (pi_emp[c_true] + eps))
    log_pi_jef = np.log((pi_jeffreys[y_obs] + eps) / (pi_jeffreys[c_true] + eps))
    log_t_hat = np.log((t_hat_y_y + eps) / (t_hat_c_y + eps))
    log_t_emp = np.log((t_emp_y_y + eps) / (t_emp_c_y + eps))
    log_t_jef = np.log((t_jef_y_y + eps) / (t_jef_c_y + eps))

    r_ee = r_by_cond["E/E"][idx]
    r_eo_emp = r_by_cond["E/O_emp"][idx]
    r_oe_emp = r_by_cond["O/E_emp"][idx]
    r_oo_emp = r_by_cond["O/O_emp"][idx]
    r_eo_jef = r_by_cond["E/O_jeffreys_0_5"][idx]
    r_oo_jef = r_by_cond["O/O_jeffreys_0_5"][idx]

    return {
        "count": int(idx.size),
        "p_bal_on_clean_truth": {
            "mean": float(pbal_true.mean()),
            "median": float(np.median(pbal_true)),
            "q10": float(np.quantile(pbal_true, 0.10)),
            "q90": float(np.quantile(pbal_true, 0.90)),
        },
        "p_bal_on_observed": {
            "mean": float(pbal_obs.mean()),
            "median": float(np.median(pbal_obs)),
            "q10": float(np.quantile(pbal_obs, 0.10)),
            "q90": float(np.quantile(pbal_obs, 0.90)),
        },
        "pct_p_bal_observed_gt_clean_truth": float(100.0 * (pbal_obs > pbal_true).mean()),
        "p_clean_estimated_prior": {
            "mean_on_clean_truth": float(pclean_ee_true.mean()),
            "mean_on_observed": float(pclean_ee_obs.mean()),
            "pct_observed_gt_clean_truth": float(100.0 * (pclean_ee_obs > pclean_ee_true).mean()),
        },
        "p_clean_empirical_prior": {
            "mean_on_clean_truth": float(pclean_oe_emp_true.mean()),
            "mean_on_observed": float(pclean_oe_emp_obs.mean()),
            "pct_observed_gt_clean_truth": float(100.0 * (pclean_oe_emp_obs > pclean_oe_emp_true).mean()),
        },
        "likelihoods_estimated_T": {
            "mean_T_clean_to_obs": float(t_hat_c_y.mean()),
            "median_T_clean_to_obs": float(np.median(t_hat_c_y)),
            "mean_T_obs_diag": float(t_hat_y_y.mean()),
            "mean_ratio_diag_over_offdiag": float((t_hat_y_y / np.maximum(t_hat_c_y, eps)).mean()),
            "median_ratio_diag_over_offdiag": float(np.median(t_hat_y_y / np.maximum(t_hat_c_y, eps))),
        },
        "likelihoods_empirical_T_unsmoothed": {
            "mean_T_clean_to_obs": float(t_emp_c_y.mean()),
            "median_T_clean_to_obs": float(np.median(t_emp_c_y)),
            "mean_T_obs_diag": float(t_emp_y_y.mean()),
            "mean_ratio_diag_over_offdiag": float((t_emp_y_y / np.maximum(t_emp_c_y, eps)).mean()),
            "median_ratio_diag_over_offdiag": float(np.median(t_emp_y_y / np.maximum(t_emp_c_y, eps))),
        },
        "likelihoods_jeffreys_0_5_sensitivity": {
            "mean_T_clean_to_obs": float(t_jef_c_y.mean()),
            "median_T_clean_to_obs": float(np.median(t_jef_c_y)),
            "mean_T_obs_diag": float(t_jef_y_y.mean()),
            "mean_ratio_diag_over_offdiag": float((t_jef_y_y / np.maximum(t_jef_c_y, eps)).mean()),
            "median_ratio_diag_over_offdiag": float(np.median(t_jef_y_y / np.maximum(t_jef_c_y, eps))),
        },
        "pairwise_log_odds_obs_over_clean_truth": {
            "mean_log_visual_p_bal": float(log_vis.mean()),
            "median_log_visual_p_bal": float(np.median(log_vis)),
            "mean_log_prior_hat": float(log_pi_hat.mean()),
            "mean_log_prior_empirical": float(log_pi_emp.mean()),
            "mean_log_prior_jeffreys_0_5": float(log_pi_jef.mean()),
            "mean_log_transition_hat": float(log_t_hat.mean()),
            "mean_log_transition_empirical": float(log_t_emp.mean()),
            "mean_log_transition_jeffreys_0_5": float(log_t_jef.mean()),
            "mean_total_E_E": float((log_vis + log_pi_hat + log_t_hat).mean()),
            "mean_total_E_O_emp": float((log_vis + log_pi_hat + log_t_emp).mean()),
            "mean_total_O_E_emp": float((log_vis + log_pi_emp + log_t_hat).mean()),
            "mean_total_O_O_emp": float((log_vis + log_pi_emp + log_t_emp).mean()),
            "mean_total_E_O_jeffreys_0_5": float((log_vis + log_pi_hat + log_t_jef).mean()),
            "mean_total_O_O_jeffreys_0_5": float((log_vis + log_pi_jef + log_t_jef).mean()),
        },
        "r_comparison_on_51_samples": {
            "E/E_mean_r": float(r_ee.mean()),
            "E/O_emp_mean_r": float(r_eo_emp.mean()),
            "O/E_emp_mean_r": float(r_oe_emp.mean()),
            "O/O_emp_mean_r": float(r_oo_emp.mean()),
            "delta_E_O_emp_minus_E_E": float((r_eo_emp - r_ee).mean()),
            "pct_E_O_emp_r_ge_0_5": float(100.0 * (r_eo_emp >= 0.5).mean()),
            "pct_O_O_emp_r_ge_0_5": float(100.0 * (r_oo_emp >= 0.5).mean()),
            "E/O_jeffreys_0_5_mean_r": float(r_eo_jef.mean()),
            "O/O_jeffreys_0_5_mean_r": float(r_oo_jef.mean()),
        },
    }


def _compare_condition_vs_ee(
    conds: Dict[str, Dict[str, object]],
    r_arrays: Dict[str, np.ndarray],
    cf_mask: np.ndarray,
    nfm_mask: np.ndarray,
    cname: str,
    *,
    ee_cf_r: float,
    ee_nfm_r: float,
    ee_auroc: float,
    bootstrap_seed: int,
    bootstrap_replicates: int,
) -> Dict[str, object]:
    c = conds[cname]
    c_cf_r = float(c["subsets"]["Clean_Few"]["mean_r"])
    c_nfm_r = float(c["subsets"]["Noisy_Few_to_Medium"]["mean_r"])
    c_auroc = float(c["pairwise_discrimination"]["Clean_Few_vs_Noisy_Few_to_Medium"]["auroc"])
    delta_nfm = c_nfm_r - ee_nfm_r
    delta_cf = c_cf_r - ee_cf_r
    delta_au = c_auroc - ee_auroc

    paired_boot = stratified_bootstrap_paired_auroc_diff(
        r_arrays[cname][cf_mask],
        r_arrays[cname][nfm_mask],
        r_arrays["E/E"][cf_mask],
        r_arrays["E/E"][nfm_mask],
        seed=bootstrap_seed,
        n_replicates=bootstrap_replicates,
    )

    pass_nfm = delta_nfm <= -0.10
    pass_cf = delta_cf >= -0.03
    pass_auroc = delta_au >= 0.05
    return {
        "clean_few_mean_r": c_cf_r,
        "noisy_few_to_med_mean_r": c_nfm_r,
        "pairwise_auroc_cf_vs_nfm": c_auroc,
        "delta_clean_few_mean_r_vs_EE": delta_cf,
        "delta_noisy_few_to_med_mean_r_vs_EE": delta_nfm,
        "delta_pairwise_auroc_vs_EE": delta_au,
        "paired_bootstrap_auroc_diff": paired_boot,
        "pass_nfm_decrease_ge_0_10": pass_nfm,
        "pass_cf_decrease_le_0_03": pass_cf,
        "pass_auroc_increase_ge_0_05": pass_auroc,
        "passes_pre_registered_gate": bool(pass_nfm and pass_cf and pass_auroc),
    }


def _classify_outcome(any_passes: Dict[str, bool], eo_key: str, oe_key: str, oo_key: str) -> Tuple[str, str, str]:
    if any_passes[eo_key]:
        return (
            "A",
            "Outcome A: Transition estimation (T) is a primary bottleneck under the pre-registered empirical Oracle gate.",
            "Recommend ONE matched future experiment using the already offline-screened "
            "A3_soft transition-drift treatment with G5-FC/CNW disabled (separate explicit approval required).",
        )
    if any_passes[oe_key]:
        return (
            "B",
            "Outcome B: Clean prior estimation (pi) is a primary bottleneck under the pre-registered empirical Oracle gate.",
            "Investigate Module B clean prior estimation before any further G5 training.",
        )
    if any_passes[oo_key]:
        return (
            "C",
            "Outcome C: Joint T/pi coupling is required (only O/O_emp passes the pre-registered empirical Oracle gate).",
            "Recommend ONE future joint T/pi estimator correction experiment, not a new sample-weight gate.",
        )
    return (
        "D",
        "Outcome D: Even unsmoothed empirical TRAIN Oracle (O/O_emp) fails the pre-registered separation gate; "
        "current global T + EMA p_bal combination is insufficient for tail G5 reliability gating.",
        "Stop the G5-FC/CNW/CC family and focus NTC-BCL v2.1 on transition/prior estimation.",
    )


def evaluate_pre_registered_decision(
    epochs_data: Dict[int, Dict[str, object]],
    *,
    bootstrap_seed: int = 42,
    bootstrap_replicates: int = 1000,
) -> Dict[str, object]:
    """Evaluate Section 5 pre-registered A/B/C/D decision gate on empirical Oracle controls."""
    per_epoch: Dict[str, object] = {}
    any_passes_emp = {k: False for k in EMPIRICAL_COUNTERFACTUALS}
    any_passes_jef = {k: False for k in JEFFREYS_SENSITIVITY_CONTROLS}

    for ep in sorted(epochs_data):
        conds = epochs_data[ep]["conditions"]
        r_arrays = epochs_data[ep]["_r_arrays"]
        cf_mask = epochs_data[ep]["_cf_mask"]
        nfm_mask = epochs_data[ep]["_nfm_mask"]

        ee = conds["E/E"]
        ee_cf_r = float(ee["subsets"]["Clean_Few"]["mean_r"])
        ee_nfm_r = float(ee["subsets"]["Noisy_Few_to_Medium"]["mean_r"])
        ee_auroc = float(ee["pairwise_discrimination"]["Clean_Few_vs_Noisy_Few_to_Medium"]["auroc"])

        comp_emp = {}
        for cname in EMPIRICAL_COUNTERFACTUALS:
            row = _compare_condition_vs_ee(
                conds, r_arrays, cf_mask, nfm_mask, cname,
                ee_cf_r=ee_cf_r, ee_nfm_r=ee_nfm_r, ee_auroc=ee_auroc,
                bootstrap_seed=bootstrap_seed, bootstrap_replicates=bootstrap_replicates,
            )
            if row["passes_pre_registered_gate"]:
                any_passes_emp[cname] = True
            comp_emp[cname] = row

        raw_pbal_cmp = _compare_condition_vs_ee(
            conds, r_arrays, cf_mask, nfm_mask, "p_bal_obs",
            ee_cf_r=ee_cf_r, ee_nfm_r=ee_nfm_r, ee_auroc=ee_auroc,
            bootstrap_seed=bootstrap_seed, bootstrap_replicates=bootstrap_replicates,
        )

        comp_jef = {}
        for cname in JEFFREYS_SENSITIVITY_CONTROLS:
            row = _compare_condition_vs_ee(
                conds, r_arrays, cf_mask, nfm_mask, cname,
                ee_cf_r=ee_cf_r, ee_nfm_r=ee_nfm_r, ee_auroc=ee_auroc,
                bootstrap_seed=bootstrap_seed, bootstrap_replicates=bootstrap_replicates,
            )
            if row["passes_pre_registered_gate"]:
                any_passes_jef[cname] = True
            comp_jef[cname] = row

        per_epoch[str(ep)] = {
            "baseline_EE": {
                "clean_few_mean_r": ee_cf_r,
                "noisy_few_to_med_mean_r": ee_nfm_r,
                "pairwise_auroc_cf_vs_nfm": ee_auroc,
            },
            "empirical_oracle_comparisons_vs_EE": comp_emp,
            "raw_p_bal_obs_vs_EE": raw_pbal_cmp,
            "jeffreys_0_5_sensitivity_vs_EE": comp_jef,
        }

    outcome, summary_label, recommendation = _classify_outcome(
        any_passes_emp, "E/O_emp", "O/E_emp", "O/O_emp"
    )
    jef_outcome, _, _ = _classify_outcome(
        any_passes_jef, "E/O_jeffreys_0_5", "O/E_jeffreys_0_5", "O/O_jeffreys_0_5"
    )

    return {
        "criteria": {
            "noisy_few_to_med_mean_r_delta_le": -0.10,
            "clean_few_mean_r_delta_ge": -0.03,
            "pairwise_auroc_cf_vs_nfm_delta_ge": 0.05,
        },
        "primary_oracle_type": "unsmoothed_empirical_train (pi_emp = n_c/N, T_emp = true_transition.npy)",
        "outcome": outcome,
        "summary": summary_label,
        "recommendation": recommendation,
        "any_epoch_passes_empirical": any_passes_emp,
        "jeffreys_0_5_sensitivity_outcome": jef_outcome,
        "any_epoch_passes_jeffreys_0_5": any_passes_jef,
        "per_epoch": per_epoch,
    }


def _fmt(v: Optional[float], digits: int = 4) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def _build_markdown(summary: Dict[str, object]) -> str:
    lines = [
        "# G5 Posterior Reliability Identifiability Audit — CIFAR-100N Real / Seed 42",
        "",
        "## 0. Provenance, Hashes & Leakage Guardrails",
        "",
        f"- Baseline run directory: `{summary['baseline_run_dir']}`",
        f"- Observed TRAIN manifest SHA256: `{summary['observed_manifest_sha256']}`",
        f"- Evaluation transform: `{summary['eval_transform_identifier']}`",
        f"- `candidate_construction_before_truth`: `{summary['candidate_construction_before_truth']}` (for all `E/E` conditions across Ep160/180/200)",
        f"- `truth_opens`: `{summary['truth_opens']}` | `official_test_opens`: `{summary['official_test_opens']}`",
        "- Training code modified: `False` | Official TEST accessed: `False` | 200-epoch training launched: `False`",
        "",
        "| Epoch | Checkpoint File SHA256 | EMA State SHA256 | Prior/Transition Source |",
        "| ---: | --- | --- | --- |",
    ]
    for ep_str, meta in summary["checkpoints"].items():
        lines.append(
            f"| {ep_str} | `{meta['file_sha256']}` | `{meta['ema_state_sha256']}` | checkpoint (`estimated_clean_prior`, `estimated_transition`) |"
        )

    lines.extend([
        "",
        "## 1A. Primary Decision Gate — Unsmoothed Empirical TRAIN Oracle & Raw p_bal(y_obs | x)",
        "",
        f"- **Primary Oracle**: `{summary['decision']['primary_oracle_type']}`",
        f"- **Verdict**: **{summary['decision']['outcome']}** — {summary['decision']['summary']}",
        f"- **Recommendation**: {summary['decision']['recommendation']}",
        "",
        "| Epoch | Compare vs E/E | Clean_Few r/s (delta) | Noisy Fe->Me r/s (delta) | Pairwise AUROC (delta [95% CI]) | Pass NFM <= -0.10 | Pass CF >= -0.03 | Pass AUROC >= +0.05 | Gate Pass |",
        "| ---: | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for ep in AUDIT_EPOCHS:
        ep_dec = summary["decision"]["per_epoch"][str(ep)]
        base = ep_dec["baseline_EE"]
        lines.append(
            f"| {ep} | E/E (base) | {base['clean_few_mean_r']:.4f} (+0.0000) | "
            f"{base['noisy_few_to_med_mean_r']:.4f} (+0.0000) | {base['pairwise_auroc_cf_vs_nfm']:.4f} (+0.0000) | - | - | - | - |"
        )
        for cname in EMPIRICAL_COUNTERFACTUALS:
            row = ep_dec["empirical_oracle_comparisons_vs_EE"][cname]
            pboot = row["paired_bootstrap_auroc_diff"]
            lines.append(
                f"| {ep} | {cname} | {row['clean_few_mean_r']:.4f} ({row['delta_clean_few_mean_r_vs_EE']:+.4f}) | "
                f"{row['noisy_few_to_med_mean_r']:.4f} ({row['delta_noisy_few_to_med_mean_r_vs_EE']:+.4f}) | "
                f"{row['pairwise_auroc_cf_vs_nfm']:.4f} ({row['delta_pairwise_auroc_vs_EE']:+.4f} "
                f"[{pboot['ci_95_low']:+.4f}, {pboot['ci_95_high']:+.4f}]) | "
                f"{row['pass_nfm_decrease_ge_0_10']} | {row['pass_cf_decrease_le_0_03']} | "
                f"{row['pass_auroc_increase_ge_0_05']} | **{row['passes_pre_registered_gate']}** |"
            )
        raw_row = ep_dec["raw_p_bal_obs_vs_EE"]
        rboot = raw_row["paired_bootstrap_auroc_diff"]
        lines.append(
            f"| {ep} | p_bal_obs (raw vis) | {raw_row['clean_few_mean_r']:.4f} ({raw_row['delta_clean_few_mean_r_vs_EE']:+.4f}) | "
            f"{raw_row['noisy_few_to_med_mean_r']:.4f} ({raw_row['delta_noisy_few_to_med_mean_r_vs_EE']:+.4f}) | "
            f"{raw_row['pairwise_auroc_cf_vs_nfm']:.4f} ({raw_row['delta_pairwise_auroc_vs_EE']:+.4f} "
            f"[{rboot['ci_95_low']:+.4f}, {rboot['ci_95_high']:+.4f}]) | - | - | - | baseline |"
        )

    lines.extend([
        "",
        "## 1B. Smoothing Sensitivity Control — Jeffreys alpha=0.5 (Not an Oracle Upper Bound)",
        "",
        f"- Jeffreys 0.5 Sensitivity Outcome: `{summary['decision']['jeffreys_0_5_sensitivity_outcome']}` "
        "(adds +50.0 pseudo-counts per row across K=100 columns, distorting Few rows with n=5..19).",
        "",
        "| Epoch | Compare vs E/E | Clean_Few r (delta) | Noisy Fe->Me r (delta) | Pairwise AUROC (delta [95% CI]) | Pass NFM <= -0.10 | Pass CF >= -0.03 | Pass AUROC >= +0.05 | Gate Pass |",
        "| ---: | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for ep in AUDIT_EPOCHS:
        ep_dec = summary["decision"]["per_epoch"][str(ep)]
        for cname in JEFFREYS_SENSITIVITY_CONTROLS:
            row = ep_dec["jeffreys_0_5_sensitivity_vs_EE"][cname]
            pboot = row["paired_bootstrap_auroc_diff"]
            lines.append(
                f"| {ep} | {cname} | {row['clean_few_mean_r']:.4f} ({row['delta_clean_few_mean_r_vs_EE']:+.4f}) | "
                f"{row['noisy_few_to_med_mean_r']:.4f} ({row['delta_noisy_few_to_med_mean_r_vs_EE']:+.4f}) | "
                f"{row['pairwise_auroc_cf_vs_nfm']:.4f} ({row['delta_pairwise_auroc_vs_EE']:+.4f} "
                f"[{pboot['ci_95_low']:+.4f}, {pboot['ci_95_high']:+.4f}]) | "
                f"{row['pass_nfm_decrease_ge_0_10']} | {row['pass_cf_decrease_le_0_03']} | "
                f"{row['pass_auroc_increase_ge_0_05']} | **{row['passes_pre_registered_gate']}** |"
            )

    lines.extend([
        "",
        "## 2. Subset Reliability / Visual Score across Epochs & Conditions (Section 4A)",
        "",
        "| Epoch | Cond | Subset (n) | Mean r/s | Median | q10 / q90 | <0.2% | <0.5% | Mean g |",
        "| ---: | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ])
    for ep in AUDIT_EPOCHS:
        conds = summary["epochs"][str(ep)]["conditions"]
        for cname in CONDITION_ORDER:
            subs = conds[cname]["subsets"]
            for sname in SUBSET_ORDER:
                s = subs[sname]
                lines.append(
                    f"| {ep} | {cname} | {sname} ({s['count']}) | {_fmt(s['mean_r'])} | "
                    f"{_fmt(s['median_r'])} | {_fmt(s['q10_r'])} / {_fmt(s['q90_r'])} | "
                    f"{_fmt(s['r_lt_02_pct'], 2)}% | {_fmt(s['r_lt_05_pct'], 2)}% | {_fmt(s['mean_g'])} |"
                )

    lines.extend([
        "",
        "## 3. Overall & Pairwise Discrimination with Stratified Bootstrap 95% CIs (Section 4B)",
        "",
        "| Epoch | Cond | Overall Brier / ECE / AUROC / AP(noisy) | Clean_Few vs Noisy_Fe->Me (n) AUROC [95% CI] (ret) / AP(cln/nsy) | Clean_Few vs Noisy_Few (n) AUROC [95% CI] (ret) / AP(cln/nsy) |",
        "| ---: | --- | --- | --- | --- |",
    ])
    for ep in AUDIT_EPOCHS:
        conds = summary["epochs"][str(ep)]["conditions"]
        for cname in CONDITION_ORDER:
            ov = conds[cname]["overall_discrimination"]
            p1 = conds[cname]["pairwise_discrimination"]["Clean_Few_vs_Noisy_Few_to_Medium"]
            b1 = p1["auroc_bootstrap_ci"]
            p2 = conds[cname]["pairwise_discrimination"]["Clean_Few_vs_Noisy_Few"]
            b2 = p2["auroc_bootstrap_ci"]
            ov_s = (
                f"{ov['brier_clean']:.4f} / {ov['ece_clean']:.4f} / "
                f"{ov['roc_auc']:.4f} / {ov['ap_noisy_positive']:.4f}"
            )
            p1_s = (
                f"({p1['n_clean']} vs {p1['n_noisy']}) {p1['auroc']:.4f} "
                f"[{b1['ci_95_low']:.4f}, {b1['ci_95_high']:.4f}] ({b1['retained_replicates']}) / "
                f"{p1['ap_clean_positive']:.4f} / {p1['ap_noisy_positive']:.4f}"
            )
            p2_s = (
                f"({p2['n_clean']} vs {p2['n_noisy']}) {p2['auroc']:.4f} "
                f"[{b2['ci_95_low']:.4f}, {b2['ci_95_high']:.4f}] ({b2['retained_replicates']}) / "
                f"{p2['ap_clean_positive']:.4f} / {p2['ap_noisy_positive']:.4f}"
            )
            lines.append(f"| {ep} | {cname} | {ov_s} | {p1_s} | {p2_s} |")

    lines.extend([
        "",
        "## 4. Transition & Prior Estimation Error by Epoch (Section 4C)",
        "",
        "| Epoch | Ref | Est Noise / Ref Noise | T Diag MAE | T Row-TV | Group Diag MAE (Ma / Me / Fe) | pi MAE / KL | Few/Many Prior Ratio (hat / ref) | Pooled Fe->Me Joint Mass (hat / ref) |",
        "| ---: | --- | --- | ---: | ---: | --- | --- | --- | --- |",
    ])
    for ep in AUDIT_EPOCHS:
        ee = summary["epochs"][str(ep)]["estimation_errors"]
        pooled = ee["pooled_few_to_medium_transition_mass"]
        for ref_key, ref_label, p_ref_key in (
            ("vs_empirical_unsmoothed", "Empirical(true_transition)", "empirical_unsmoothed"),
            ("vs_oracle_jeffreys_0_5", "Jeffreys(0.5 sensitivity)", "oracle_jeffreys_0_5"),
        ):
            m = ee[ref_key]
            gd = m["T_group_diag_mae"]
            lines.append(
                f"| {ep} | {ref_label} | {100*m['noise_rate_hat']:.2f}% / {100*m['noise_rate_ref']:.2f}% | "
                f"{m['T_diag_mae']:.4f} | {m['T_row_tv_mean']:.4f} | "
                f"{gd['Many']:.4f} / {gd['Medium']:.4f} / {gd['Few']:.4f} | "
                f"{m['pi_mae']:.5f} / {m['pi_kl']:.4f} | "
                f"{m['few_to_many_prior_ratio_hat']:.4f} / {m['few_to_many_prior_ratio_ref']:.4f} | "
                f"{pooled['estimated']['joint_prior_weighted_mass']:.5f} / {pooled[p_ref_key]['joint_prior_weighted_mass']:.5f} |"
            )

    lines.extend([
        "",
        "## 5. Noisy Few->Medium (n=51) Posterior & Log-Odds Decomposition (Section 4D)",
        "",
        "| Epoch | p_bal clean / obs | % p_bal obs > clean | T_hat / T_emp / T_jef (c*,y) | T_hat / T_emp / T_jef (y,y) | Log-odds vis / pi_emp / T_hat / T_emp | r: E/E -> E/O_emp -> O/O_emp | % O/O_emp r>=0.5 |",
        "| ---: | --- | ---: | --- | --- | --- | --- | ---: |",
    ])
    for ep in AUDIT_EPOCHS:
        dec = summary["epochs"][str(ep)]["noisy_few_to_medium_decomposition"]
        lo = dec["pairwise_log_odds_obs_over_clean_truth"]
        rc = dec["r_comparison_on_51_samples"]
        le = dec["likelihoods_estimated_T"]
        lm = dec["likelihoods_empirical_T_unsmoothed"]
        lj = dec["likelihoods_jeffreys_0_5_sensitivity"]
        lines.append(
            f"| {ep} | {dec['p_bal_on_clean_truth']['mean']:.4f} / {dec['p_bal_on_observed']['mean']:.4f} | "
            f"{dec['pct_p_bal_observed_gt_clean_truth']:.2f}% | "
            f"{le['mean_T_clean_to_obs']:.4f} / {lm['mean_T_clean_to_obs']:.4f} / {lj['mean_T_clean_to_obs']:.4f} | "
            f"{le['mean_T_obs_diag']:.4f} / {lm['mean_T_obs_diag']:.4f} / {lj['mean_T_obs_diag']:.4f} | "
            f"{lo['mean_log_visual_p_bal']:+.3f} / {lo['mean_log_prior_empirical']:+.3f} / {lo['mean_log_transition_hat']:+.3f} / {lo['mean_log_transition_empirical']:+.3f} | "
            f"{rc['E/E_mean_r']:.4f} -> {rc['E/O_emp_mean_r']:.4f} -> {rc['O/O_emp_mean_r']:.4f} | "
            f"{rc['pct_O_O_emp_r_ge_0_5']:.2f}% |"
        )

    lines.extend([
        "",
        "## 6. Few Clean-Class Row Support & T_hat vs T_oracle (Section 4C Detail)",
        "",
        "> Note: Under Jeffreys 0.5 smoothing across K=100 columns, pseudo-count weight per row is `0.5 * 100 = 50.0`, which dominates small Few clean-row supports (`n = 5..19`). Unsmoothed empirical counts/rates are therefore shown alongside smoothed oracle rates.",
        "",
        "| Epoch | Class ID | Clean Support | Obs Count | Emp Diag Cnt / Fe->Me Cnt | T_hat diag / T_ora diag / T_emp diag | T_hat->Med / T_ora->Med / T_emp->Med | Row-TV vs Ora |",
        "| ---: | ---: | ---: | ---: | --- | --- | --- | ---: |",
    ])
    for ep in AUDIT_EPOCHS:
        rows = summary["epochs"][str(ep)]["estimation_errors"]["few_clean_rows"]
        for r in rows:
            lines.append(
                f"| {ep} | {r['class_id']} | {r['clean_row_support']} | {r['observed_count']} | "
                f"{r['empirical_diag_count']} / {r['empirical_to_medium_count']} | "
                f"{r['T_hat_diag']:.4f} / {r['T_oracle_diag']:.4f} / {r['T_empirical_diag']:.4f} | "
                f"{r['T_hat_row_to_medium_mass']:.4f} / {r['T_oracle_row_to_medium_mass']:.4f} / {r['T_empirical_row_to_medium_mass']:.4f} | "
                f"{r['row_tv_hat_vs_oracle']:.4f} |"
            )

    lines.extend([
        "",
        "## 7. Guardrails",
        "",
        "- Primary counterfactuals `E/O_emp`, `O/E_emp`, and `O/O_emp` use unsmoothed empirical TRAIN truth `pi_emp = n_c / N` and verified `true_transition.npy`, constructed strictly after freezing all `E/E` posteriors.",
        "- `E/O_jeffreys_0_5`, `O/E_jeffreys_0_5`, and `O/O_jeffreys_0_5` are retained solely as smoothing sensitivity controls (not Oracle upper bounds).",
        "- `p_bal_obs` evaluates raw EMA visual probability `s_i = p_bal(y_obs_i | x_i)` without `(pi, T)` Bayesian recombination.",
        "- No training parameter, prior/transition estimator, or checkpoint was altered, and official TEST was never opened.",
    ])
    return "\n".join(lines) + "\n"


def run_audit(
    *,
    run_dir: Optional[Path] = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    data_root: Path = DEFAULT_DATA_ROOT,
    stage1_data_root: Path = DEFAULT_STAGE1_DATA_ROOT,
    indices_file: Path = DEFAULT_INDICES,
    device_name: str = "cuda:0",
    epochs: Sequence[int] = AUDIT_EPOCHS,
    bootstrap_seed: int = 42,
    bootstrap_replicates: int = 1000,
) -> Dict[str, object]:
    """Execute the factorial Ep160/180/200 Posterior Identifiability Audit."""
    resolved_run_dir = resolve_default_run_dir() if run_dir is None else run_dir
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    regime_dir = stage1_data_root / "cifar100n_real"
    truth_gate = RegimeTruthGate(regime_dir)
    truth_gate.install()
    test_gate = OfficialTestAudit(data_root)

    # Phase 1: Observed-only dataset & checkpoint loading + deterministic EMA eval.
    dataset, _, manifest = load_regime_observed_inputs(regime_dir, data_root, indices_file)
    if len(dataset.observed) != N or len(dataset.indices) != N:
        raise RuntimeError("Observed TRAIN split size does not match frozen N=10,847 protocol")
    if manifest.get("observed_labels_sha256") != EXPECTED_OBSERVED_MANIFEST_SHA256:
        raise RuntimeError(
            f"Observed manifest SHA256 mismatch: {manifest.get('observed_labels_sha256')} != {EXPECTED_OBSERVED_MANIFEST_SHA256}"
        )
    observed = dataset.observed.astype(np.int64, copy=True)
    observed_t = torch.from_numpy(observed).long()

    run_summary = read_json(resolved_run_dir / "run_summary.json")
    if run_summary.get("regime") != "cifar100n_real":
        raise RuntimeError("Baseline run must be cifar100n_real")
    summary_ckpts = {int(c["epoch"]): c for c in run_summary.get("checkpoints", [])}

    device = torch.device(device_name)
    configure_fp32_determinism(device)

    epoch_cache: Dict[int, Dict[str, object]] = {}
    ckpt_provenance: Dict[str, Dict[str, str]] = {}

    for ep in epochs:
        ep = int(ep)
        if ep not in CHECKPOINT_SPECS:
            raise ValueError(f"Unsupported checkpoint epoch {ep}; expected subset of {tuple(CHECKPOINT_SPECS)}")
        spec = CHECKPOINT_SPECS[ep]
        ckpt_path = resolved_run_dir / "checkpoints" / f"epoch_{ep:03d}.pth"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing required Ep{ep} checkpoint: {ckpt_path}")
        if ep in summary_ckpts:
            if summary_ckpts[ep].get("sha256") != spec["file_sha256"]:
                raise RuntimeError(f"Ep{ep} run_summary SHA does not match pinned spec")
            if summary_ckpts[ep].get("ema_state_sha256") != spec["ema_state_sha256"]:
                raise RuntimeError(f"Ep{ep} run_summary EMA SHA does not match pinned spec")

        checked_file(ckpt_path, spec["file_sha256"])
        checkpoint = safe_torch_load(ckpt_path, torch.device("cpu"))
        if int(checkpoint.get("epoch", -1)) != ep:
            raise RuntimeError(f"Loaded checkpoint epoch mismatch: expected {ep}, got {checkpoint.get('epoch')}")

        model = BCLCIFARModel()
        model.load_state_dict(checkpoint["ema_model_state"], strict=True)
        actual_ema_sha = state_dict_sha256(model.state_dict())
        if actual_ema_sha != spec["ema_state_sha256"]:
            raise RuntimeError(
                f"Ep{ep} EMA state SHA mismatch: {actual_ema_sha} != {spec['ema_state_sha256']}"
            )
        model.to(device).eval()

        pi_hat_np = np.asarray(checkpoint["estimated_clean_prior"], dtype=np.float64).copy()
        t_hat_np = np.asarray(checkpoint["estimated_transition"], dtype=np.float64).copy()
        pi_hat_t = torch.from_numpy(pi_hat_np)
        t_hat_t = torch.from_numpy(t_hat_np)

        p_bal_t, _ = evaluate_deterministic_train_probabilities(model, dataset, device)
        del model

        # Phase 2 (before opening truth): Freeze E/E posterior counterfactual for this epoch.
        ee_post = compute_posterior_counterfactual(
            p_bal_t, observed_t, pi_hat_t, t_hat_t, w_min=0.25, eps=1e-12
        )
        epoch_cache[ep] = {
            "p_bal_t": p_bal_t.detach().cpu(),
            "pi_hat_t": pi_hat_t,
            "t_hat_t": t_hat_t,
            "pi_hat_np": pi_hat_np,
            "t_hat_np": t_hat_np,
            "E/E": ee_post,
        }
        ckpt_provenance[str(ep)] = {
            "path": str(ckpt_path),
            "file_sha256": spec["file_sha256"],
            "ema_state_sha256": actual_ema_sha,
        }

    if truth_gate.opens or truth_gate.denied or test_gate.opens or test_gate.denied:
        raise RuntimeError("Truth or TEST gate accessed prematurely while constructing E/E posteriors")

    # Phase 3: Open sealed TRAIN truth ONCE strictly for post-hoc factorial evaluation.
    truth_dir = regime_dir / "truth"
    with truth_gate.offline_only():
        t_manifest = read_json(truth_dir / "truth_manifest.json")
        clean_path = truth_dir / "clean_labels.npy"
        noisy_path = truth_dir / "is_noisy.npy"
        trans_path = truth_dir / "true_transition.npy"
        checked_file(clean_path, str(t_manifest["clean_labels_sha256"]))
        checked_file(noisy_path, str(t_manifest["is_noisy_sha256"]))
        checked_file(trans_path, str(t_manifest["true_transition_sha256"]))
        clean = np.load(clean_path, allow_pickle=False).astype(np.int64)
        noisy = np.load(noisy_path, allow_pickle=False).astype(bool)
        true_t_saved = np.load(trans_path, allow_pickle=False).astype(np.float64)

    if clean.shape != (N,) or noisy.shape != (N,) or not np.array_equal(noisy, clean != observed):
        raise RuntimeError("Sealed TRAIN truth arrays do not match observed TRAIN labels")

    oracle = build_oracle_prior_and_transition(clean, observed, num_classes=K, smoothing=0.5)
    if not np.allclose(oracle["t_empirical"], true_t_saved, atol=1e-12, rtol=0.0):
        raise RuntimeError("Constructed empirical T[clean, observed] disagrees with verified true_transition.npy")

    pi_emp_t = torch.from_numpy(oracle["pi_empirical"])
    t_emp_t = torch.from_numpy(true_t_saved)
    pi_jef_t = torch.from_numpy(oracle["pi_oracle"])
    t_jef_t = torch.from_numpy(oracle["t_oracle"])

    clean_counts = oracle["empirical_clean_counts"]
    class_groups = group_class_ids(clean_counts)
    class_to_group = np.empty(K, dtype=object)
    for gname, cids in class_groups.items():
        class_to_group[cids] = gname
    clean_groups = class_to_group[clean]
    observed_groups = class_to_group[observed]

    cf_mask = (~noisy) & (clean_groups == "Few")
    nfm_mask = noisy & (clean_groups == "Few") & (observed_groups == "Medium")

    epochs_output: Dict[str, object] = {}
    decision_input: Dict[int, Dict[str, object]] = {}

    for ep in sorted(epoch_cache):
        st = epoch_cache[ep]
        p_bal_t = st["p_bal_t"]
        pi_hat_t = st["pi_hat_t"]
        t_hat_t = st["t_hat_t"]

        cond_posts = {
            "E/E": st["E/E"],
            "E/O_emp": compute_posterior_counterfactual(p_bal_t, observed_t, pi_hat_t, t_emp_t, w_min=0.25, eps=1e-12),
            "O/E_emp": compute_posterior_counterfactual(p_bal_t, observed_t, pi_emp_t, t_hat_t, w_min=0.25, eps=1e-12),
            "O/O_emp": compute_posterior_counterfactual(p_bal_t, observed_t, pi_emp_t, t_emp_t, w_min=0.25, eps=1e-12),
            "E/O_jeffreys_0_5": compute_posterior_counterfactual(p_bal_t, observed_t, pi_hat_t, t_jef_t, w_min=0.25, eps=1e-12),
            "O/E_jeffreys_0_5": compute_posterior_counterfactual(p_bal_t, observed_t, pi_jef_t, t_hat_t, w_min=0.25, eps=1e-12),
            "O/O_jeffreys_0_5": compute_posterior_counterfactual(p_bal_t, observed_t, pi_jef_t, t_jef_t, w_min=0.25, eps=1e-12),
        }
        p_bal_obs_np = extract_raw_visual_observed_score(p_bal_t, observed_t)

        cond_diags: Dict[str, object] = {}
        r_arrays: Dict[str, np.ndarray] = {}
        p_clean_arrays: Dict[str, np.ndarray] = {}
        for cname in CONDITION_ORDER:
            if cname == "p_bal_obs":
                r_np = p_bal_obs_np
                r_arrays[cname] = r_np
                cond_diags[cname] = evaluate_condition_diagnostics(
                    cname,
                    r_np,
                    noisy,
                    clean_groups,
                    observed_groups,
                    w_min=0.25,
                    include_gate=False,
                    score_semantics="raw visual probability s_i = p_bal(y_obs_i | x_i)",
                    bootstrap_seed=bootstrap_seed,
                    bootstrap_replicates=bootstrap_replicates,
                )
            else:
                r_np = cond_posts[cname]["r"].cpu().numpy().astype(np.float64)
                pc_np = cond_posts[cname]["p_clean"].cpu().numpy().astype(np.float64)
                r_arrays[cname] = r_np
                p_clean_arrays[cname] = pc_np
                cond_diags[cname] = evaluate_condition_diagnostics(
                    cname,
                    r_np,
                    noisy,
                    clean_groups,
                    observed_groups,
                    w_min=0.25,
                    include_gate=True,
                    score_semantics="posterior r_i = gamma_i(y_obs)",
                    bootstrap_seed=bootstrap_seed,
                    bootstrap_replicates=bootstrap_replicates,
                )

        est_errors = compute_estimation_error_diagnostics(
            st["pi_hat_np"], st["t_hat_np"], oracle, class_groups
        )
        nfm_decomp = compute_noisy_few_to_medium_decomposition(
            p_bal_t.numpy().astype(np.float64),
            clean,
            observed,
            nfm_mask,
            st["pi_hat_np"],
            st["t_hat_np"],
            oracle["pi_empirical"],
            true_t_saved,
            oracle["pi_oracle"],
            oracle["t_oracle"],
            r_arrays,
            p_clean_arrays,
        )

        epochs_output[str(ep)] = {
            "epoch": ep,
            "conditions": cond_diags,
            "estimation_errors": est_errors,
            "noisy_few_to_medium_decomposition": nfm_decomp,
        }
        decision_input[ep] = {
            "conditions": cond_diags,
            "_r_arrays": r_arrays,
            "_cf_mask": cf_mask,
            "_nfm_mask": nfm_mask,
        }

    decision = evaluate_pre_registered_decision(
        decision_input,
        bootstrap_seed=bootstrap_seed,
        bootstrap_replicates=bootstrap_replicates,
    )

    if test_gate.opens or test_gate.denied:
        raise RuntimeError("Official TEST access violation")

    summary: Dict[str, object] = {
        "regime": "cifar100n_real",
        "baseline_run_dir": str(resolved_run_dir),
        "observed_manifest_sha256": str(manifest["observed_labels_sha256"]),
        "eval_transform_identifier": EVAL_TRANSFORM_IDENTIFIER,
        "candidate_construction_before_truth": True,
        "official_test_opens": int(test_gate.opens),
        "truth_opens": int(truth_gate.opens),
        "no_training_code_modified": True,
        "checkpoints": ckpt_provenance,
        "oracle_construction": {
            "primary_empirical_oracle": "unsmoothed pi_emp = n_c / N and T_emp = true_transition.npy (verified SHA256)",
            "sensitivity_control": "Jeffreys smoothing alpha=0.5 retained strictly as smoothing sensitivity control",
            "jeffreys_smoothing": 0.5,
            "num_classes": K,
            "num_samples": N,
            "empirical_clean_counts": clean_counts.tolist(),
            "empirical_observed_counts": oracle["empirical_observed_counts"].tolist(),
        },
        "epochs": epochs_output,
        "decision": decision,
    }
    (out_dir / "g5_posterior_identifiability_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "G5_POSTERIOR_IDENTIFIABILITY_REPORT.md").write_text(
        _build_markdown(summary), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline G5 Posterior Identifiability Audit")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--stage1-data-root", type=Path, default=DEFAULT_STAGE1_DATA_ROOT)
    parser.add_argument("--indices-file", type=Path, default=DEFAULT_INDICES)
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_audit(
        run_dir=args.run_dir,
        out_dir=args.out_dir,
        data_root=args.data_root,
        stage1_data_root=args.stage1_data_root,
        indices_file=args.indices_file,
        device_name=args.device,
    )
    print(
        f"Completed G5 posterior identifiability audit: epochs={list(summary['epochs'].keys())}, "
        f"outcome={summary['decision']['outcome']}, "
        f"truth_opens={summary['truth_opens']}, official_test_opens={summary['official_test_opens']}"
    )


if __name__ == "__main__":
    main()
