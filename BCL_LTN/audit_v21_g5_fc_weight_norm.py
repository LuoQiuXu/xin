"""Offline counterfactual audit for G5-FC Class-Normalized Reliability Weighting (CNW).

Evaluates class-support normalization on top of the frozen Ep160 EM posterior
gate g_i without modifying r_i, training code, or official TEST.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_LTN.audit_v21_g5_fc_cc import _average_precision, _ece, _roc_auc
from BCL_LTN.make_noisy_lt import group_class_ids
from BCL_LTN.ntc_bcl_v21_lsrg import (
    calibrate_class_conditional_reliability,
    compute_em_bayes_clean_posterior,
)
from BCL_LTN.train_noisy_bcl import OfficialTestAudit
from BCL_LTN.train_ntc_bcl import array_hash
from BCL_LTN.train_ntc_bcl_v2 import (
    K,
    N,
    RegimeTruthGate,
    checked_file,
    configure_fp32_determinism,
    evaluate_deterministic_train_probabilities,
    load_regime_observed_inputs,
    make_train_loader,
    read_json,
    safe_torch_load,
    seed_epoch,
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
DEFAULT_RUN_DIR = (
    WORKTREE_ROOT
    / "BCL_LTN"
    / "outputs"
    / "NTC_BCL_V21_G5_A1_FC_cifar100n_real_seed42_20261130"
)
DEFAULT_OUT_DIR = (
    WORKTREE_ROOT
    / "BCL_LTN"
    / "outputs"
    / "NTC_BCL_V21_G5_FC_WEIGHT_NORM_AUDIT_20261130"
)

SUBSET_ORDER = (
    "Clean_Many",
    "Clean_Medium",
    "Clean_Few",
    "Noisy_Many",
    "Noisy_Medium",
    "Noisy_Few",
    "Noisy_Few_to_Medium",
)


@torch.no_grad()
def compute_class_normalized_fc_weights(
    raw_gate: torch.Tensor,
    clean_probabilities: torch.Tensor,
    *,
    alpha: float,
    support_pseudocount: float = 10.0,
    max_class_multiplier: float = 2.0,
    eps: float = 1e-12,
) -> Dict[str, object]:
    """Compute detached one-sided CNW weights normalized to preserve total raw gate mass."""
    if not math.isfinite(float(alpha)) or float(alpha) < 0.0:
        raise ValueError(f"alpha must be finite and non-negative, got {alpha}")
    if not math.isfinite(float(support_pseudocount)) or float(support_pseudocount) < 0.0:
        raise ValueError(f"support_pseudocount must be finite and non-negative, got {support_pseudocount}")
    if not math.isfinite(float(max_class_multiplier)) or float(max_class_multiplier) < 1.0:
        raise ValueError(f"max_class_multiplier must be finite and >= 1.0, got {max_class_multiplier}")
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps}")

    if not isinstance(raw_gate, torch.Tensor) or not isinstance(clean_probabilities, torch.Tensor):
        raise TypeError("raw_gate and clean_probabilities must be torch.Tensor objects")
    if raw_gate.ndim != 1 or raw_gate.numel() == 0:
        raise ValueError("raw_gate must be a non-empty 1-D tensor")
    n_samples = int(raw_gate.numel())
    if (
        clean_probabilities.ndim != 2
        or clean_probabilities.shape[0] != n_samples
        or clean_probabilities.shape[1] < 2
    ):
        raise ValueError("clean_probabilities must have shape [N, K] with K >= 2")

    g = raw_gate.detach().to(device="cpu", dtype=torch.float64)
    p_clean = clean_probabilities.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(g).all()) or bool(torch.any(g <= 0.0)):
        raise ValueError("raw_gate must contain strictly positive finite values")
    if not bool(torch.isfinite(p_clean).all()) or bool(torch.any(p_clean < 0.0)):
        raise ValueError("clean_probabilities must be finite and non-negative")
    row_sums = p_clean.sum(dim=1)
    if not torch.allclose(row_sums, torch.ones(n_samples, dtype=torch.float64), atol=1e-5, rtol=0.0):
        raise ValueError("clean_probabilities rows must sum to one")

    tau = float(support_pseudocount)
    a_max = float(max_class_multiplier)
    eff_support = (g.unsqueeze(1) * p_clean).sum(dim=0)
    if not bool(torch.isfinite(eff_support).all()) or bool(torch.any((eff_support + tau) <= 0.0)):
        raise RuntimeError("Effective support plus pseudocount must remain strictly positive and finite")

    ref_support = torch.quantile(eff_support, 0.5)
    ratio = (ref_support + tau) / (eff_support + tau).clamp_min(float(eps))
    class_multipliers = ratio.pow(float(alpha)).clamp(1.0, a_max)
    sample_multiplier = (p_clean @ class_multipliers).clamp(1.0, a_max)
    u_raw = g * sample_multiplier

    raw_gate_sum = float(g.sum().item())
    u_raw_sum = float(u_raw.sum().item())
    if not math.isfinite(u_raw_sum) or u_raw_sum <= 0.0:
        raise RuntimeError("Rescaling denominator must be finite and positive")
    global_scale = raw_gate_sum / u_raw_sum
    normalized_weights = u_raw * global_scale

    norm_f32 = normalized_weights.to(torch.float32).detach()
    mult_f32 = class_multipliers.to(torch.float32).detach()
    samp_mult_f32 = sample_multiplier.to(torch.float32).detach()
    supp_f32 = eff_support.to(torch.float32).detach()
    norm_sum = float(norm_f32.to(torch.float64).sum().item())

    if not bool(torch.isfinite(norm_f32).all()) or bool(torch.any(norm_f32 <= 0.0)):
        raise RuntimeError("Normalized sample weights must be strictly positive and finite")
    if bool(torch.any((mult_f32 < 1.0 - 1e-6) | (mult_f32 > a_max + 1e-6))):
        raise RuntimeError("Class multipliers violated [1, a_max] bound")
    if bool(torch.any((samp_mult_f32 < 1.0 - 1e-6) | (samp_mult_f32 > a_max + 1e-6))):
        raise RuntimeError("Sample multipliers violated [1, a_max] bound")

    return {
        "normalized_sample_weights": norm_f32,
        "class_effective_support": supp_f32,
        "reference_support": float(ref_support.item()),
        "class_multipliers": mult_f32,
        "sample_multiplier": samp_mult_f32,
        "raw_gate_sum": raw_gate_sum,
        "normalized_weight_sum": norm_sum,
        "max_sample_multiplier": float(samp_mult_f32.max().item()),
        "global_rescale_factor": float(global_scale),
    }


def reconstruct_ep161_batch_positions(
    dataset,
    run_dir: Path,
) -> Dict[str, object]:
    """Reconstruct Ep161 mini-batch dataset position partition and verify sample_order_sha256."""
    loader, generator = make_train_loader(dataset)
    dummy_opt = torch.optim.SGD([torch.zeros(1)], lr=0.1)
    seed_epoch(160, generator, dummy_opt)

    idx_to_pos = {int(src): pos for pos, src in enumerate(dataset.indices.tolist())}
    batches_pos: List[np.ndarray] = []
    source_order_parts: List[np.ndarray] = []
    for _, _, src_indices in loader:
        arr = src_indices.numpy().astype(np.int64, copy=False)
        source_order_parts.append(arr.copy())
        batches_pos.append(np.asarray([idx_to_pos[int(s)] for s in arr], dtype=np.int64))

    reconstructed_sha = array_hash(np.concatenate(source_order_parts))
    recorded_sha = None
    hist_path = run_dir / "history.jsonl"
    if hist_path.is_file():
        for line in hist_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("epoch", -1)) == 161:
                recorded_sha = row.get("sample_order_sha256")
                break
    return {
        "exact_match": bool(recorded_sha is not None and reconstructed_sha == recorded_sha),
        "reconstructed_sample_order_sha256": reconstructed_sha,
        "recorded_sample_order_sha256": recorded_sha,
        "num_batches": len(batches_pos),
        "batches_pos": batches_pos,
    }


def _batch_normalized_weights(weights: np.ndarray, batches_pos: List[np.ndarray]) -> np.ndarray:
    out = np.empty_like(weights, dtype=np.float64)
    for pos in batches_pos:
        bw = weights[pos]
        out[pos] = float(len(pos)) * (bw / float(bw.sum()))
    return out


def _evaluate_candidate(
    *,
    name: str,
    weights: np.ndarray,
    batch_weights: Optional[np.ndarray],
    r_for_diag: np.ndarray,
    clean: np.ndarray,
    noisy: np.ndarray,
    clean_groups: np.ndarray,
    observed_groups: np.ndarray,
    diagnostics: Dict[str, object],
) -> Dict[str, object]:
    clean_target = ~noisy
    total_mass = float(weights.sum())
    noisy_mass = float(weights[noisy].sum())
    subset_masks = {
        f"Clean_{g}": clean_target & (clean_groups == g) for g in ("Many", "Medium", "Few")
    }
    subset_masks.update({
        f"Noisy_{g}": noisy & (clean_groups == g) for g in ("Many", "Medium", "Few")
    })
    subset_masks["Noisy_Few_to_Medium"] = (
        noisy & (clean_groups == "Few") & (observed_groups == "Medium")
    )

    subsets: Dict[str, object] = {}
    for sname in SUBSET_ORDER:
        m = subset_masks[sname]
        cnt = int(m.sum())
        w_sub = weights[m]
        b_mass = float(batch_weights[m].sum()) if (batch_weights is not None and cnt > 0) else None
        b_mean = float(batch_weights[m].mean()) if (batch_weights is not None and cnt > 0) else None
        subsets[sname] = {
            "count": cnt,
            "mean_weight": float(w_sub.mean()) if cnt > 0 else None,
            "weight_mass": float(w_sub.sum()) if cnt > 0 else 0.0,
            "batch_norm_mean_weight": b_mean,
            "batch_norm_weight_mass": b_mass,
        }

    clean_few_mass = subsets["Clean_Few"]["weight_mass"]
    clean_many_mass = subsets["Clean_Many"]["weight_mass"]
    clean_few_batch_mass = subsets["Clean_Few"]["batch_norm_weight_mass"]
    clean_many_batch_mass = subsets["Clean_Many"]["batch_norm_weight_mass"]
    return {
        "candidate": name,
        "diagnostics": diagnostics,
        "total_weight_mass": total_mass,
        "overall_noisy_weight_fraction": float(noisy_mass / max(total_mass, 1e-12)),
        "overall_noisy_batch_weight_fraction": (
            float(batch_weights[noisy].sum() / max(float(batch_weights.sum()), 1e-12))
            if batch_weights is not None
            else None
        ),
        "clean_few_to_many_mass_ratio": float(clean_few_mass / max(clean_many_mass, 1e-12)),
        "clean_few_to_many_batch_mass_ratio": (
            float(clean_few_batch_mass / max(clean_many_batch_mass, 1e-12))
            if clean_few_batch_mass is not None and clean_many_batch_mass is not None
            else None
        ),
        "r_reliability": {
            "brier_clean": float(np.mean((r_for_diag - clean_target.astype(np.float64)) ** 2)),
            "ece_clean": _ece(r_for_diag, clean_target),
            "noisy_roc_auc": _roc_auc(noisy, 1.0 - r_for_diag),
            "noisy_pr_auc": _average_precision(noisy, 1.0 - r_for_diag),
        },
        "subsets": subsets,
    }


def evaluate_safety_screen(
    candidates: List[Dict[str, object]],
    *,
    a_max: float = 2.0,
) -> List[Dict[str, object]]:
    """Evaluate pre-registered CNW screening conditions strictly without selecting by truth."""
    raw = next(c for c in candidates if c["candidate"] == "FC_raw")
    raw_cf_mass = raw["subsets"]["Clean_Few"]["weight_mass"]
    raw_nfm_mass = raw["subsets"]["Noisy_Few_to_Medium"]["weight_mass"]
    raw_noisy_frac = raw["overall_noisy_weight_fraction"]
    raw_rel = raw["r_reliability"]

    results = []
    for c in candidates:
        name = c["candidate"]
        cf_mass = c["subsets"]["Clean_Few"]["weight_mass"]
        nfm_mass = c["subsets"]["Noisy_Few_to_Medium"]["weight_mass"]
        noisy_frac = c["overall_noisy_weight_fraction"]
        cf_rel_delta_pct = float(100.0 * (cf_mass - raw_cf_mass) / max(raw_cf_mass, 1e-12))
        nfm_rel_delta_pct = float(100.0 * (nfm_mass - raw_nfm_mass) / max(raw_nfm_mass, 1e-12))
        noisy_frac_delta_pp = float(100.0 * (noisy_frac - raw_noisy_frac))

        diag = c["diagnostics"]
        max_mult = diag.get("max_class_multiplier", 1.0)
        max_samp_mult = diag.get("max_sample_multiplier", 1.0)
        bounds_ok = (max_mult <= a_max + 1e-6) and (max_samp_mult <= a_max + 1e-6)

        rel = c["r_reliability"]
        r_unchanged = (
            abs(rel["brier_clean"] - raw_rel["brier_clean"]) <= 1e-10
            and abs(rel["ece_clean"] - raw_rel["ece_clean"]) <= 1e-10
            and abs(rel["noisy_roc_auc"] - raw_rel["noisy_roc_auc"]) <= 1e-10
            and abs(rel["noisy_pr_auc"] - raw_rel["noisy_pr_auc"]) <= 1e-10
        )

        cond1 = cf_rel_delta_pct >= 10.0
        cond2 = nfm_rel_delta_pct <= 5.0
        cond3 = noisy_frac_delta_pp <= 1.0
        cond4 = bounds_ok
        cond5 = r_unchanged
        results.append({
            "candidate": name,
            "clean_few_mass_delta_pct": cf_rel_delta_pct,
            "noisy_few_to_med_mass_delta_pct": nfm_rel_delta_pct,
            "noisy_few_to_med_mass_ratio_to_raw": float(nfm_mass / max(raw_nfm_mass, 1e-12)),
            "overall_noisy_frac_delta_pp": noisy_frac_delta_pp,
            "cond1_clean_few_ge_10pct": cond1,
            "cond2_noisy_few_med_le_5pct": cond2,
            "cond3_noisy_frac_le_1pp": cond3,
            "cond4_multipliers_in_1_2": cond4,
            "cond5_r_diagnostics_unchanged": cond5,
            "eligible_for_matched_training": bool(cond1 and cond2 and cond3 and cond4 and cond5),
        })
    return results


def _build_markdown(summary: Dict[str, object]) -> str:
    batch_exact = summary["ep161_batch_reconstruction"]["exact_match"]
    lines = [
        "# G5-FC Class-Normalized Reliability Weighting (CNW) Offline Audit — CIFAR-100N Real / Seed 42",
        "",
        "- Baseline posterior source: completed `A1-G5-FC` Ep160 EMA checkpoint + Ep160 blended EM prior/transition.",
        "- All CNW & control weights were constructed strictly before opening sealed TRAIN truth (`candidate_construction_before_truth=true`).",
        f"- Deterministic Ep161 mini-batch partition match (`sample_order_sha256`): `{batch_exact}` (num_batches=`{summary['ep161_batch_reconstruction']['num_batches']}`).",
        "- Notice: whole-TRAIN mass sum (`sum(u)==sum(g)`) and exact Ep161 mini-batch-normalized effective mass are both reported below.",
        f"- Leakage audit: `official_test_opens={summary['official_test_opens']}`, `truth_opens={summary['truth_opens']}`.",
        "",
        "## 1. Overall Allocation, Tail Ratio & Reliability Comparison",
        "",
        "| Candidate | Clean Ma / Me / Fe mass | Clean Fe/Ma ratio | Noisy Ma / Me / Fe mass | Noisy Few->Med mass (vs FC_raw) | Overall Noisy Frac | Brier / ECE / AUROC / AP |",
        "| --- | --- | ---: | --- | --- | ---: | --- |",
    ]
    scr_map = {s["candidate"]: s for s in summary["safety_screen"]}
    for c in summary["candidates"]:
        sub = c["subsets"]
        sc = scr_map[c["candidate"]]
        cln = " / ".join(f"{sub[k]['weight_mass']:.1f}" for k in ("Clean_Many", "Clean_Medium", "Clean_Few"))
        nsy = " / ".join(f"{sub[k]['weight_mass']:.1f}" for k in ("Noisy_Many", "Noisy_Medium", "Noisy_Few"))
        nfm = sub["Noisy_Few_to_Medium"]["weight_mass"]
        rel = c["r_reliability"]
        rel_str = (
            f"{rel['brier_clean']:.5f} / {rel['ece_clean']:.5f} / "
            f"{rel['noisy_roc_auc']:.5f} / {rel['noisy_pr_auc']:.5f}"
        )
        lines.append(
            f"| {c['candidate']} | {cln} | {c['clean_few_to_many_mass_ratio']:.4f} | {nsy} | "
            f"{nfm:.2f} ({sc['noisy_few_to_med_mass_delta_pct']:+.2f}%) | "
            f"{100.0 * c['overall_noisy_weight_fraction']:.2f}% ({sc['overall_noisy_frac_delta_pp']:+.2f} pp) | {rel_str} |"
        )

    lines.extend([
        "",
        "## 2. Subset Mean Weights & Ep161 Mini-Batch-Normalized Mass",
        "",
        "| Candidate | Clean Mean (Ma / Me / Fe) | Noisy Mean (Ma / Me / Fe / Fe->Me) | Batch-Norm Clean Fe/Ma | Batch-Norm Clean Few Mass | Batch-Norm Noisy Fe->Me Mass |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ])
    for c in summary["candidates"]:
        sub = c["subsets"]
        cm = " / ".join(f"{sub[k]['mean_weight']:.4f}" for k in ("Clean_Many", "Clean_Medium", "Clean_Few"))
        nm = " / ".join(
            f"{sub[k]['mean_weight']:.4f}"
            for k in ("Noisy_Many", "Noisy_Medium", "Noisy_Few", "Noisy_Few_to_Medium")
        )
        b_ratio = f"{c['clean_few_to_many_batch_mass_ratio']:.4f}" if c["clean_few_to_many_batch_mass_ratio"] is not None else "-"
        b_cf = f"{sub['Clean_Few']['batch_norm_weight_mass']:.2f}" if sub["Clean_Few"]["batch_norm_weight_mass"] is not None else "-"
        b_nfm = f"{sub['Noisy_Few_to_Medium']['batch_norm_weight_mass']:.2f}" if sub["Noisy_Few_to_Medium"]["batch_norm_weight_mass"] is not None else "-"
        lines.append(f"| {c['candidate']} | {cm} | {nm} | {b_ratio} | {b_cf} | {b_nfm} |")

    lines.extend([
        "",
        "## 3. Effective Class Support & CNW Multipliers",
        "",
        "| Candidate | Support min / median / max | Multiplier min / median / max | Max-Cap (2.0) Class Count | Global Scale Factor |",
        "| --- | --- | --- | ---: | ---: |",
    ])
    for c in summary["candidates"]:
        d = c["diagnostics"]
        if "class_effective_support" not in d:
            continue
        supp = np.asarray(d["class_effective_support"], dtype=np.float64)
        mult = np.asarray(d["class_multipliers"], dtype=np.float64)
        cap_cnt = len(d["classes_at_max_cap"])
        lines.append(
            f"| {c['candidate']} | {supp.min():.2f} / {d['reference_support']:.2f} / {supp.max():.2f} | "
            f"{mult.min():.4f} / {np.median(mult):.4f} / {mult.max():.4f} | {cap_cnt} | {d['global_rescale_factor']:.6f} |"
        )

    lines.extend([
        "",
        "## 4. Pre-Registered Safety Screen Results",
        "",
        "| Candidate | Clean Few >= +10% | Noisy Fe->Me <= +5% | Noisy Frac <= +1.0 pp | Mult in [1,2] | r Unchanged | Eligible |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for sc in summary["safety_screen"]:
        lines.append(
            f"| {sc['candidate']} | {sc['clean_few_mass_delta_pct']:+.2f}% ({sc['cond1_clean_few_ge_10pct']}) | "
            f"{sc['noisy_few_to_med_mass_delta_pct']:+.2f}% ({sc['cond2_noisy_few_med_le_5pct']}) | "
            f"{sc['overall_noisy_frac_delta_pp']:+.2f} pp ({sc['cond3_noisy_frac_le_1pp']}) | "
            f"{sc['cond4_multipliers_in_1_2']} | {sc['cond5_r_diagnostics_unchanged']} | **{sc['eligible_for_matched_training']}** |"
        )
    lines.extend([
        "",
        "## 5. Interpretation Guardrails",
        "",
        "- Pre-registered safety thresholds only test whether a candidate avoids gross noisy-tail amplification; passing does not prove TEST accuracy gains.",
        "- If batch_exact is False, whole-TRAIN weight mass is only an offline proxy; when batch_exact is True, batch-norm mass reflects exact Ep161 batch denominator normalization.",
    ])
    return "\n".join(lines) + "\n"


def run_audit(
    *,
    run_dir: Path = DEFAULT_RUN_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    data_root: Path = DEFAULT_DATA_ROOT,
    stage1_data_root: Path = DEFAULT_STAGE1_DATA_ROOT,
    indices_file: Path = DEFAULT_INDICES,
    device_name: str = "cuda:0",
) -> Dict[str, object]:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    regime_dir = stage1_data_root / "cifar100n_real"
    truth_gate = RegimeTruthGate(regime_dir)
    truth_gate.install()
    test_gate = OfficialTestAudit(data_root)

    # Phase 1: load observed TRAIN inputs, verify Ep160 EMA checkpoint & EM snapshot.
    dataset, _, manifest = load_regime_observed_inputs(regime_dir, data_root, indices_file)
    if len(dataset.observed) != N or len(dataset.indices) != N:
        raise RuntimeError("Observed TRAIN split size does not match frozen N=10,847 protocol")
    observed = dataset.observed.astype(np.int64, copy=True)

    run_summary = read_json(run_dir / "run_summary.json")
    if run_summary.get("regime") != "cifar100n_real":
        raise RuntimeError("Baseline run must be cifar100n_real")
    ckpt_meta = next((item for item in run_summary["checkpoints"] if int(item["epoch"]) == 160), None)
    if ckpt_meta is None:
        raise RuntimeError("Baseline run does not contain required Ep160 checkpoint")
    ckpt_path = Path(ckpt_meta["path"])
    if not ckpt_path.is_file():
        ckpt_path = run_dir / "checkpoints" / "epoch_160.pth"
    checked_file(ckpt_path, str(ckpt_meta["sha256"]))

    device = torch.device(device_name)
    configure_fp32_determinism(device)
    checkpoint = safe_torch_load(ckpt_path, torch.device("cpu"))
    if int(checkpoint.get("epoch", -1)) != 160:
        raise RuntimeError("Loaded checkpoint is not Ep160")
    model = BCLCIFARModel()
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    actual_ema_sha = state_dict_sha256(model.state_dict())
    if actual_ema_sha != ckpt_meta["ema_state_sha256"]:
        raise RuntimeError("Ep160 EMA checkpoint SHA mismatch")
    model.to(device).eval()

    em_path = run_dir / "em_snapshots" / "epoch_160.npz"
    if not em_path.is_file():
        raise FileNotFoundError(f"Missing Ep160 EM snapshot: {em_path}")
    with np.load(em_path, allow_pickle=False) as em:
        clean_prior = torch.from_numpy(em["blended_prior"].astype(np.float64, copy=True))
        transition = torch.from_numpy(em["blended_transition"].astype(np.float64, copy=True))

    teacher_probs, _ = evaluate_deterministic_train_probabilities(model, dataset, device)
    posterior = compute_em_bayes_clean_posterior(
        teacher_probs,
        torch.from_numpy(observed).long(),
        clean_prior,
        transition,
        w_min=0.25,
        eps=1e-12,
    )
    raw_r = posterior["r"]
    raw_g = posterior["g"]
    p_clean = posterior["p_clean"]
    raw_r_np = raw_r.cpu().numpy().astype(np.float64)
    raw_g_np = raw_g.cpu().numpy().astype(np.float64)

    batch_recon = reconstruct_ep161_batch_positions(dataset, run_dir)
    batches_pos = batch_recon["batches_pos"] if batch_recon["exact_match"] else None

    # Phase 2: Construct all candidate weights strictly BEFORE opening truth.
    cc_def = calibrate_class_conditional_reliability(
        raw_r, p_clean, clean_prior,
        w_min=0.25, anchor_threshold=0.65, anchor_power=2.0,
        shrinkage_mass=50.0, max_logit_shift=0.35, min_anchor_mass=10.0,
        many_count_threshold=100.0, few_count_threshold=20.0,
    )
    cc_r_np = cc_def["r_calibrated"].cpu().numpy().astype(np.float64)
    cc_g_unscaled = cc_def["g_calibrated"].cpu().numpy().astype(np.float64)
    cc_scale = float(raw_g_np.sum() / max(cc_g_unscaled.sum(), 1e-12))
    cc_g_rescaled = cc_g_unscaled * cc_scale

    cnw_sqrt = compute_class_normalized_fc_weights(
        raw_g, p_clean, alpha=0.5, support_pseudocount=10.0, max_class_multiplier=2.0
    )
    cnw_lin = compute_class_normalized_fc_weights(
        raw_g, p_clean, alpha=1.0, support_pseudocount=10.0, max_class_multiplier=2.0
    )

    if truth_gate.opens or truth_gate.denied or test_gate.opens or test_gate.denied:
        raise RuntimeError("Truth or TEST gate accessed prematurely during candidate construction")

    # Phase 3: Open sealed TRAIN truth solely for post-hoc evaluation.
    truth_dir = regime_dir / "truth"
    with truth_gate.offline_only():
        t_manifest = read_json(truth_dir / "truth_manifest.json")
        clean_path = truth_dir / "clean_labels.npy"
        noisy_path = truth_dir / "is_noisy.npy"
        checked_file(clean_path, str(t_manifest["clean_labels_sha256"]))
        checked_file(noisy_path, str(t_manifest["is_noisy_sha256"]))
        clean = np.load(clean_path, allow_pickle=False).astype(np.int64)
        noisy = np.load(noisy_path, allow_pickle=False).astype(bool)

    if clean.shape != (N,) or noisy.shape != (N,) or not np.array_equal(noisy, clean != observed):
        raise RuntimeError("Sealed TRAIN truth arrays do not match observed labels")

    clean_counts = np.bincount(clean, minlength=K)
    class_groups = group_class_ids(clean_counts)
    class_to_group = np.empty(K, dtype=object)
    for gname, cids in class_groups.items():
        class_to_group[cids] = gname
    clean_groups = class_to_group[clean]
    observed_groups = class_to_group[observed]

    def cnw_diag(res: Dict[str, object], alpha_val: float) -> Dict[str, object]:
        mult = res["class_multipliers"].cpu().numpy()
        supp = res["class_effective_support"].cpu().numpy()
        at_cap = [int(i) for i, v in enumerate(mult.tolist()) if v >= 2.0 - 1e-6]
        return {
            "alpha": alpha_val,
            "tau": 10.0,
            "max_class_multiplier": float(mult.max()),
            "min_class_multiplier": float(mult.min()),
            "median_class_multiplier": float(np.median(mult)),
            "max_sample_multiplier": res["max_sample_multiplier"],
            "global_rescale_factor": res["global_rescale_factor"],
            "reference_support": res["reference_support"],
            "classes_at_max_cap": at_cap,
            "class_effective_support": supp.tolist(),
            "class_multipliers": mult.tolist(),
        }

    candidates = [
        _evaluate_candidate(
            name="FC_raw",
            weights=raw_g_np,
            batch_weights=_batch_normalized_weights(raw_g_np, batches_pos) if batches_pos is not None else None,
            r_for_diag=raw_r_np,
            clean=clean,
            noisy=noisy,
            clean_groups=clean_groups,
            observed_groups=observed_groups,
            diagnostics={"identity": True, "max_class_multiplier": 1.0, "max_sample_multiplier": 1.0},
        ),
        _evaluate_candidate(
            name="FC_CC_default",
            weights=cc_g_rescaled,
            batch_weights=_batch_normalized_weights(cc_g_rescaled, batches_pos) if batches_pos is not None else None,
            r_for_diag=cc_r_np,
            clean=clean,
            noisy=noisy,
            clean_groups=clean_groups,
            observed_groups=observed_groups,
            diagnostics={
                "negative_control": True,
                "global_rescale_factor": cc_scale,
                "group_offsets": cc_def["group_offsets"].cpu().tolist(),
                "max_class_multiplier": 1.0,
                "max_sample_multiplier": 1.0,
            },
        ),
        _evaluate_candidate(
            name="FC_CNW_sqrt_cap2",
            weights=cnw_sqrt["normalized_sample_weights"].cpu().numpy().astype(np.float64),
            batch_weights=(
                _batch_normalized_weights(cnw_sqrt["normalized_sample_weights"].cpu().numpy().astype(np.float64), batches_pos)
                if batches_pos is not None
                else None
            ),
            r_for_diag=raw_r_np,
            clean=clean,
            noisy=noisy,
            clean_groups=clean_groups,
            observed_groups=observed_groups,
            diagnostics=cnw_diag(cnw_sqrt, 0.5),
        ),
        _evaluate_candidate(
            name="FC_CNW_linear_cap2",
            weights=cnw_lin["normalized_sample_weights"].cpu().numpy().astype(np.float64),
            batch_weights=(
                _batch_normalized_weights(cnw_lin["normalized_sample_weights"].cpu().numpy().astype(np.float64), batches_pos)
                if batches_pos is not None
                else None
            ),
            r_for_diag=raw_r_np,
            clean=clean,
            noisy=noisy,
            clean_groups=clean_groups,
            observed_groups=observed_groups,
            diagnostics=cnw_diag(cnw_lin, 1.0),
        ),
    ]

    safety_screen = evaluate_safety_screen(candidates, a_max=2.0)
    summary: Dict[str, object] = {
        "regime": "cifar100n_real",
        "baseline_run_dir": str(run_dir),
        "baseline_epoch": 160,
        "baseline_ema_state_sha256": actual_ema_sha,
        "observed_manifest_sha256": manifest["observed_labels_sha256"],
        "candidate_construction_before_truth": True,
        "official_test_opens": test_gate.opens,
        "truth_opens": truth_gate.opens,
        "ep161_batch_reconstruction": {
            "exact_match": batch_recon["exact_match"],
            "reconstructed_sample_order_sha256": batch_recon["reconstructed_sample_order_sha256"],
            "recorded_sample_order_sha256": batch_recon["recorded_sample_order_sha256"],
            "num_batches": batch_recon["num_batches"],
        },
        "candidates": candidates,
        "safety_screen": safety_screen,
    }
    (out_dir / "g5_fc_weight_norm_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "G5_FC_WEIGHT_NORM_AUDIT_REPORT.md").write_text(
        _build_markdown(summary), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline counterfactual audit for G5-FC CNW")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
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
        f"Completed G5-FC CNW audit: candidates={len(summary['candidates'])}, "
        f"truth_opens={summary['truth_opens']}, official_test_opens={summary['official_test_opens']}, "
        f"ep161_batch_exact={summary['ep161_batch_reconstruction']['exact_match']}"
    )


if __name__ == "__main__":
    main()
