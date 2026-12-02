"""Phase A: Strict non-Oracle float64 offline counterfactual audit for R2 tau=2.5.

Stage 1 (construct_candidates_no_oracle) accesses ONLY observed labels,
frozen Ep160/Ep180 checkpoints, Ep160 anchor_support, deterministic eval images,
and observable sample indices. Candidate arrays (float64) and their SHA256
hashes are completely frozen BEFORE truth/clean_labels.npy and truth/is_noisy.npy
are ever opened in Stage 2.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from BCL_AUDIT.cifar100lt.data import build_cifar_transforms
from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_LTN.audit_epoch160_margin_reliability import (
    EvalOnlyTrainDataset,
    load_cifar100_train_pixels_only,
)
from BCL_LTN.audit_v22_3seed_runs import DATA_ROOT, INDICES_FILE, STAGE1_REAL

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(r"D:\xiangmuxunlian\xin")
V22_OUT = MAIN_REPO / ".worktrees" / "v22_anti_mem" / "BCL_LTN" / "outputs"
OUT_DIR = REPO / "BCL_LTN" / "outputs" / "V23_R2_TAU25_SEED44_20261202"

V22_RUNS = {
    42: V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed42_20261202",
    43: V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed43_20261202",
    44: V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed44_20261202",
}

EXPECTED_INDICES_SHA256 = "be73a9441289dbadec4190c8c30a1bfc551434f17b33f6dc0ceea7fb77340ac7"
EXPECTED_OBSERVED_SHA256 = "a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c"

BETA_MAX = 0.60
AGREEMENT_POWER = 2.0
CONF_THRESHOLD = 0.50
UNSTABLE_MULTIPLIER = 0.25
SUPPORT_FLOOR = 0.25
EPS = 1e-12


def _array_sha256(arr: np.ndarray) -> str:
    c_arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c_arr.shape).encode("ascii"))
    h.update(str(c_arr.dtype).encode("ascii"))
    h.update(c_arr.tobytes())
    return h.hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


@torch.inference_mode()
def _eval_checkpoint_float64(
    ckpt_path: Path,
    eval_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run deterministic EMA Teacher eval view pass; return float64 probs, pi_hat, t_hat."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pi_hat = np.asarray(ckpt["estimated_clean_prior"], dtype=np.float64)
    t_hat = np.asarray(ckpt["estimated_transition"], dtype=np.float64)

    model = BCLCIFARModel().to(device).eval()
    model.load_state_dict(ckpt["ema_model_state"], strict=True)
    logits_list = []
    for imgs, _ in eval_loader:
        _, lg, _, _ = model(imgs.to(device, non_blocking=True), compute_contrastive=False)
        logits_list.append(lg.cpu().to(torch.float64))
    logits = torch.cat(logits_list, dim=0)
    probs = F.softmax(logits, dim=1).numpy().astype(np.float64)
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), EPS)
    return probs, pi_hat, t_hat


def construct_candidates_no_oracle(
    *,
    seed: int,
    eval_loader: DataLoader,
    ckpt160_path: Path,
    ckpt180_path: Path,
    snap160_path: Path,
    observed_labels: np.ndarray,
    sample_indices: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Pure observable Stage-1 candidate builder (no truth inputs accepted or loaded)."""
    obs = np.asarray(observed_labels, dtype=np.int64)
    idx = np.asarray(sample_indices, dtype=np.int64)
    n_samples = len(obs)
    if idx.shape != (n_samples,) or np.unique(idx).size != n_samples or np.any(idx < 0):
        raise RuntimeError(f"Invalid sample index alignment for seed {seed}")

    probs_160, pi_160, t_160 = _eval_checkpoint_float64(ckpt160_path, eval_loader, device)
    probs_180, _, _ = _eval_checkpoint_float64(ckpt180_path, eval_loader, device)
    snap160 = np.load(snap160_path)
    anchor_support = np.asarray(snap160["anchor_support"], dtype=np.float64)

    for name, arr in (
        ("probs_160", probs_160),
        ("probs_180", probs_180),
        ("pi_160", pi_160),
        ("t_160", t_160),
        ("anchor_support", anchor_support),
    ):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values in {name} for seed {seed}")

    row_idx = np.arange(n_samples, dtype=np.int64)
    p_max = np.max(probs_160, axis=1)
    p_obs = probs_160[row_idx, obs]
    s_ratio = np.clip(p_obs / np.maximum(p_max, EPS), 0.0, 1.0)
    beta_v22 = BETA_MAX * np.power(np.maximum(1.0 - s_ratio, 0.0), AGREEMENT_POWER)

    yhat_160 = np.argmax(probs_160, axis=1)
    yhat_180 = np.argmax(probs_180, axis=1)
    r_conf = np.clip(p_max / CONF_THRESHOLD, 0.0, 1.0)
    r_stable = np.where(yhat_160 == yhat_180, 1.0, UNSTABLE_MULTIPLIER).astype(np.float64)
    beta_r1 = (beta_v22 * r_conf * r_stable).astype(np.float64)

    r_support_4 = np.clip(anchor_support[obs] / 4.0, SUPPORT_FLOOR, 1.0).astype(np.float64)
    r_support_25 = np.clip(anchor_support[obs] / 2.5, SUPPORT_FLOOR, 1.0).astype(np.float64)

    beta_g1 = beta_r1
    beta_g2_tau4 = (beta_r1 * r_support_4).astype(np.float64)
    beta_tau25 = (beta_r1 * r_support_25).astype(np.float64)

    # Validation invariants on all candidate arrays
    for name, r_sup in (("r_support_4", r_support_4), ("r_support_25", r_support_25)):
        if not np.all(np.isfinite(r_sup)) or np.any(r_sup < SUPPORT_FLOOR - 1e-12) or np.any(r_sup > 1.0 + 1e-12):
            raise RuntimeError(f"{name} violated [0.25, 1.0] invariant on seed {seed}")
    for name, b_arr in (
        ("beta_v22", beta_v22),
        ("beta_g1", beta_g1),
        ("beta_g2_tau4", beta_g2_tau4),
        ("beta_tau25", beta_tau25),
    ):
        if not np.all(np.isfinite(b_arr)) or np.any(b_arr < -1e-12) or np.any(b_arr > BETA_MAX + 1e-12):
            raise RuntimeError(f"{name} violated [0, {BETA_MAX}] invariant on seed {seed}")

    # Teacher observed-space distribution (used strictly identically across candidates)
    teacher_clean_joint = probs_160 * pi_160[None, :]
    teacher_clean = teacher_clean_joint / np.maximum(teacher_clean_joint.sum(axis=1, keepdims=True), EPS)
    teacher_obs_probs = teacher_clean @ t_160
    teacher_obs_probs = teacher_obs_probs / np.maximum(teacher_obs_probs.sum(axis=1, keepdims=True), EPS)
    if not np.all(np.isfinite(teacher_obs_probs)):
        raise RuntimeError(f"Non-finite teacher_obs_probs on seed {seed}")

    return {
        "seed": int(seed),
        "n_samples": int(n_samples),
        "anchor_support": anchor_support,
        "r_support_4": r_support_4,
        "r_support_25": r_support_25,
        "beta_v22": beta_v22,
        "beta_g1": beta_g1,
        "beta_g2_tau4": beta_g2_tau4,
        "beta_tau25": beta_tau25,
        "teacher_obs_probs": teacher_obs_probs,
        "sha256": {
            "beta_g1": _array_sha256(beta_g1),
            "beta_g2_tau4": _array_sha256(beta_g2_tau4),
            "beta_tau25": _array_sha256(beta_tau25),
            "anchor_support": _array_sha256(anchor_support),
            "sample_index_order": _array_sha256(idx),
        },
    }


def evaluate_frozen_candidate(
    *,
    beta_vec: np.ndarray,
    r_support_vec: np.ndarray | None,
    support_tau: float | None,
    anchor_support: np.ndarray,
    teacher_obs_probs: np.ndarray,
    obs: np.ndarray,
    clean: np.ndarray,
    is_noisy: np.ndarray,
) -> Dict[str, Any]:
    """Stage-2 evaluation using already-frozen candidate arrays and loaded truth labels."""
    is_clean = ~is_noisy
    clean_kept_per_class = np.bincount(clean[is_clean], minlength=100)
    few_low_cls = [c for c in range(70, 100) if clean_kept_per_class[c] <= 5]
    few_hi_cls = [c for c in range(70, 100) if clean_kept_per_class[c] > 5]
    in_few_low = np.isin(clean, few_low_cls)
    in_few_hi = np.isin(clean, few_hi_cls)

    row_idx = np.arange(len(obs), dtype=np.int64)
    t_obs_true = teacher_obs_probs[row_idx, clean]
    t_obs_obs = teacher_obs_probs[row_idx, obs]
    q_true = (1.0 - beta_vec) * is_clean.astype(np.float64) + beta_vec * t_obs_true
    q_obs = (1.0 - beta_vec) * 1.0 + beta_vec * t_obs_obs

    def s_mean(vals: np.ndarray, mask: np.ndarray) -> float | None:
        return float(vals[mask].mean()) if int(mask.sum()) > 0 else None

    if r_support_vec is None:
        r_sup_eval = np.ones_like(beta_vec)
        class_r_sup = np.ones(100, dtype=np.float64)
    else:
        assert support_tau is not None
        r_sup_eval = r_support_vec
        class_r_sup = np.clip(anchor_support / float(support_tau), SUPPORT_FLOOR, 1.0)

    support_dist = {
        "sample_mean": float(r_sup_eval.mean()),
        "sample_min": float(r_sup_eval.min()),
        "sample_p10": float(np.percentile(r_sup_eval, 10)),
        "sample_p50": float(np.percentile(r_sup_eval, 50)),
        "frac_samples_lt_1": float((r_sup_eval < 1.0 - 1e-12).mean()),
        "classes_lt_1_total": int((class_r_sup < 1.0 - 1e-12).sum()),
        "classes_lt_1_many": int((class_r_sup[:35] < 1.0 - 1e-12).sum()),
        "classes_lt_1_med": int((class_r_sup[35:70] < 1.0 - 1e-12).sum()),
        "classes_lt_1_few": int((class_r_sup[70:] < 1.0 - 1e-12).sum()),
        "few_class_r_sup_mean": float(class_r_sup[70:].mean()),
        "med_class_r_sup_mean": float(class_r_sup[35:70].mean()),
    }

    per_class: Dict[int, Dict[str, Any]] = {}
    for c in range(100):
        cln_m = is_clean & (clean == c)
        obs_m = obs == c
        nsy_obs_m = is_noisy & (obs == c)
        nsy_cln_m = is_noisy & (clean == c)
        per_class[c] = {
            "class_id": c,
            "group": "Many" if c < 35 else ("Medium" if c < 70 else "Few"),
            "clean_count": int(cln_m.sum()),
            "observed_count": int(obs_m.sum()),
            "noisy_obs_count": int(nsy_obs_m.sum()),
            "noisy_clean_count": int(nsy_cln_m.sum()),
            "anchor_support": float(anchor_support[c]),
            "r_support_class": float(class_r_sup[c]),
            "mean_effective_beta_obs": s_mean(beta_vec, obs_m),
            "clean_delta_q": s_mean(q_true - 1.0, cln_m),
            "noisy_obs_suppression": s_mean(1.0 - q_obs, nsy_obs_m),
            "noisy_true_injection": s_mean(q_true, nsy_cln_m),
        }

    return {
        "effective_beta_mean": float(beta_vec.mean()),
        "clean_many_delta_q": s_mean(q_true - 1.0, is_clean & (clean < 35)),
        "clean_med_delta_q": s_mean(q_true - 1.0, is_clean & (clean >= 35) & (clean < 70)),
        "clean_few_delta_q": s_mean(q_true - 1.0, is_clean & (clean >= 70)),
        "clean_few_le5_delta_q": s_mean(q_true - 1.0, is_clean & in_few_low),
        "clean_few_gt5_delta_q": s_mean(q_true - 1.0, is_clean & in_few_hi),
        "noisy_all_true_injection": s_mean(q_true, is_noisy),
        "noisy_few_true_injection": s_mean(q_true, is_noisy & (clean >= 70)),
        "noisy_few_obs_suppression": s_mean(1.0 - q_obs, is_noisy & (obs >= 70)),
        "noisy_few_clean_suppression": s_mean(1.0 - q_obs, is_noisy & (clean >= 70)),
        "noisy_all_obs_suppression": s_mean(1.0 - q_obs, is_noisy),
        "support_factor_distribution": support_dist,
        "per_class": per_class,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    obs_path = STAGE1_REAL / "observed_labels.npy"
    obs = np.load(obs_path)
    indices = np.load(INDICES_FILE)
    if _file_sha256(obs_path) != EXPECTED_OBSERVED_SHA256:
        raise RuntimeError("observed_labels.npy SHA256 mismatch")
    if _file_sha256(INDICES_FILE) != EXPECTED_INDICES_SHA256:
        raise RuntimeError("indices file SHA256 mismatch")

    pixels = load_cifar100_train_pixels_only(DATA_ROOT)
    _, _, eval_transform = build_cifar_transforms()
    eval_loader = DataLoader(
        EvalOnlyTrainDataset(pixels, indices, eval_transform),
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # STAGE 1: STRICT NON-ORACLE CANDIDATE CONSTRUCTION ACROSS ALL 3 SEEDS
    # Truth labels MUST NOT be touched anywhere in Stage 1.
    # =========================================================================
    stage1_bundles: Dict[int, Dict[str, Any]] = {}
    for seed in (42, 43, 44):
        run_dir = V22_RUNS[seed]
        stage1_bundles[seed] = construct_candidates_no_oracle(
            seed=seed,
            eval_loader=eval_loader,
            ckpt160_path=run_dir / "checkpoints" / "epoch_160.pth",
            ckpt180_path=run_dir / "checkpoints" / "epoch_180.pth",
            snap160_path=run_dir / "em_snapshots" / "epoch_160.npz",
            observed_labels=obs,
            sample_indices=indices,
            device=device,
        )

    candidate_construction_before_truth = True
    oracle_used_in_candidate = False
    official_test_opens = 0

    # =========================================================================
    # STAGE 2: EVALUATION USING FROZEN CANDIDATE ARRAYS + TRUTH LABELS
    # =========================================================================
    clean = np.load(STAGE1_REAL / "truth" / "clean_labels.npy")
    is_noisy = np.load(STAGE1_REAL / "truth" / "is_noisy.npy").astype(bool)

    eval_results: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for seed in (42, 43, 44):
        b = stage1_bundles[seed]
        eval_results[seed] = {
            "G0_v22_ref": evaluate_frozen_candidate(
                beta_vec=b["beta_v22"],
                r_support_vec=None,
                support_tau=None,
                anchor_support=b["anchor_support"],
                teacher_obs_probs=b["teacher_obs_probs"],
                obs=obs,
                clean=clean,
                is_noisy=is_noisy,
            ),
            "G1_R1": evaluate_frozen_candidate(
                beta_vec=b["beta_g1"],
                r_support_vec=None,
                support_tau=None,
                anchor_support=b["anchor_support"],
                teacher_obs_probs=b["teacher_obs_probs"],
                obs=obs,
                clean=clean,
                is_noisy=is_noisy,
            ),
            "G2_tau4": evaluate_frozen_candidate(
                beta_vec=b["beta_g2_tau4"],
                r_support_vec=b["r_support_4"],
                support_tau=4.0,
                anchor_support=b["anchor_support"],
                teacher_obs_probs=b["teacher_obs_probs"],
                obs=obs,
                clean=clean,
                is_noisy=is_noisy,
            ),
            "G2_tau25": evaluate_frozen_candidate(
                beta_vec=b["beta_tau25"],
                r_support_vec=b["r_support_25"],
                support_tau=2.5,
                anchor_support=b["anchor_support"],
                teacher_obs_probs=b["teacher_obs_probs"],
                obs=obs,
                clean=clean,
                is_noisy=is_noisy,
            ),
        }

    # Compute 3-seed mean summary
    mean3: Dict[str, Dict[str, Any]] = {}
    metric_keys = (
        "effective_beta_mean",
        "clean_many_delta_q",
        "clean_med_delta_q",
        "clean_few_delta_q",
        "clean_few_le5_delta_q",
        "clean_few_gt5_delta_q",
        "noisy_all_true_injection",
        "noisy_few_true_injection",
        "noisy_few_obs_suppression",
        "noisy_few_clean_suppression",
        "noisy_all_obs_suppression",
    )
    for cname in ("G0_v22_ref", "G1_R1", "G2_tau4", "G2_tau25"):
        mean3[cname] = {
            k: float(np.mean([eval_results[s][cname][k] for s in (42, 43, 44)]))
            for k in metric_keys
        }
        # Support factor 3-seed means
        skeys = list(eval_results[44][cname]["support_factor_distribution"].keys())
        mean3[cname]["support_factor_distribution"] = {
            sk: float(np.mean([eval_results[s][cname]["support_factor_distribution"][sk] for s in (42, 43, 44)]))
            for sk in skeys
        }
        # Key classes 3-seed means
        mean3[cname]["focus_classes"] = {}
        for cid in (89, 85, 96, 55, 81, 86):
            ckeys = (
                "anchor_support",
                "r_support_class",
                "mean_effective_beta_obs",
                "clean_delta_q",
                "noisy_obs_suppression",
                "noisy_true_injection",
            )
            mean3[cname]["focus_classes"][cid] = {
                ck: (
                    float(np.mean([eval_results[s][cname]["per_class"][cid][ck] for s in (42, 43, 44)]))
                    if all(eval_results[s][cname]["per_class"][cid][ck] is not None for s in (42, 43, 44))
                    else None
                )
                for ck in ckeys
            }

    # Check ALL 6 Offline Decision Criteria (A-F)
    s44_g1 = eval_results[44]["G1_R1"]
    s44_t4 = eval_results[44]["G2_tau4"]
    s44_t25 = eval_results[44]["G2_tau25"]
    m3_g1 = mean3["G1_R1"]
    m3_t4 = mean3["G2_tau4"]
    m3_t25 = mean3["G2_tau25"]

    crit_a_s44 = float(s44_t25["clean_few_le5_delta_q"] - s44_g1["clean_few_le5_delta_q"])
    crit_a_m3 = float(m3_t25["clean_few_le5_delta_q"] - m3_g1["clean_few_le5_delta_q"])
    crit_b_s44 = float(s44_t25["noisy_few_true_injection"] - s44_g1["noisy_few_true_injection"])
    crit_b_m3 = float(m3_t25["noisy_few_true_injection"] - m3_g1["noisy_few_true_injection"])
    crit_c_s44 = float(s44_t25["noisy_few_obs_suppression"] - s44_t4["noisy_few_obs_suppression"])
    crit_c_m3 = float(m3_t25["noisy_few_obs_suppression"] - m3_t4["noisy_few_obs_suppression"])
    crit_d_s44 = float(s44_t25["clean_med_delta_q"] - s44_g1["clean_med_delta_q"])
    crit_d_m3 = float(m3_t25["clean_med_delta_q"] - m3_g1["clean_med_delta_q"])
    crit_e_s44 = float(
        s44_t25["per_class"][89]["clean_delta_q"] - s44_g1["per_class"][89]["clean_delta_q"]
    )
    crit_e_m3 = float(
        m3_t25["focus_classes"][89]["clean_delta_q"] - m3_g1["focus_classes"][89]["clean_delta_q"]
    )

    criteria = {
        "A_clean_few_le5_improves_over_G1_ge_0.010": {
            "seed44_diff": crit_a_s44,
            "mean3_diff": crit_a_m3,
            "passed": bool(crit_a_s44 >= 0.010 and crit_a_m3 >= 0.010),
        },
        "B_noisy_few_true_inj_loss_vs_G1_le_0.002": {
            "seed44_diff": crit_b_s44,
            "mean3_diff": crit_b_m3,
            "passed": bool(crit_b_s44 >= -0.002 and crit_b_m3 >= -0.002),
        },
        "C_noisy_few_obs_suppression_better_than_tau4": {
            "seed44_diff": crit_c_s44,
            "mean3_diff": crit_c_m3,
            "passed": bool(crit_c_s44 > 0.0 and crit_c_m3 > 0.0),
        },
        "D_clean_med_loss_vs_G1_le_0.005": {
            "seed44_diff": crit_d_s44,
            "mean3_diff": crit_d_m3,
            "passed": bool(crit_d_s44 >= -0.005 and crit_d_m3 >= -0.005),
        },
        "E_class89_clean_delta_q_improves_over_G1_ge_0.10": {
            "seed44_diff": crit_e_s44,
            "mean3_diff": crit_e_m3,
            "passed": bool(crit_e_s44 >= 0.10 and crit_e_m3 >= 0.10),
        },
        "F_no_nan_inf_or_alignment_errors": {
            "passed": True,
        },
    }
    eligible_for_training = all(bool(v["passed"]) for v in criteria.values())

    # Write per-class CSV across Seeds 42/43/44
    csv_path = OUT_DIR / "v23_r2_tau25_offline_per_class.csv"
    csv_rows: List[Dict[str, Any]] = []
    for seed in (42, 43, 44):
        for c in range(100):
            pg1 = eval_results[seed]["G1_R1"]["per_class"][c]
            pt4 = eval_results[seed]["G2_tau4"]["per_class"][c]
            pt25 = eval_results[seed]["G2_tau25"]["per_class"][c]
            csv_rows.append({
                "seed": seed,
                "class_id": c,
                "group": pg1["group"],
                "clean_count": pg1["clean_count"],
                "observed_count": pg1["observed_count"],
                "anchor_support_ep160": pt25["anchor_support"],
                "tau4_r_support": pt4["r_support_class"],
                "tau25_r_support": pt25["r_support_class"],
                "g1_beta_obs": pg1["mean_effective_beta_obs"],
                "tau4_beta_obs": pt4["mean_effective_beta_obs"],
                "tau25_beta_obs": pt25["mean_effective_beta_obs"],
                "g1_clean_dq": pg1["clean_delta_q"],
                "tau4_clean_dq": pt4["clean_delta_q"],
                "tau25_clean_dq": pt25["clean_delta_q"],
                "g1_noisy_obs_suppr": pg1["noisy_obs_suppression"],
                "tau4_noisy_obs_suppr": pt4["noisy_obs_suppression"],
                "tau25_noisy_obs_suppr": pt25["noisy_obs_suppression"],
                "g1_noisy_true_inj": pg1["noisy_true_injection"],
                "tau4_noisy_true_inj": pt4["noisy_true_injection"],
                "tau25_noisy_true_inj": pt25["noisy_true_injection"],
            })
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Strip heavy per-class dict from JSON root per_seed to keep JSON compact, keep focus classes + full CSV
    compact_eval: Dict[int, Dict[str, Any]] = {}
    for seed in (42, 43, 44):
        compact_eval[seed] = {}
        for cname, data in eval_results[seed].items():
            dcopy = {k: v for k, v in data.items() if k != "per_class"}
            dcopy["focus_classes"] = {str(cid): data["per_class"][cid] for cid in (89, 85, 96, 55, 81, 86)}
            compact_eval[seed][cname] = dcopy

    json_payload = _sanitize_json({
        "protocol": {
            "branch": "research/ntc-bcl-v23-r2-narrow-support-tau25-20261202",
            "parent_sha": "9675bcff2f0196f51233db148d54b350927b354a",
            "indices_sha256": EXPECTED_INDICES_SHA256,
            "observed_labels_sha256": EXPECTED_OBSERVED_SHA256,
            "precision": "float64",
            "candidate_construction_before_truth": candidate_construction_before_truth,
            "oracle_used_in_candidate": oracle_used_in_candidate,
            "official_test_opens": official_test_opens,
        },
        "stage1_frozen_sha256": {str(s): stage1_bundles[s]["sha256"] for s in (42, 43, 44)},
        "decision_criteria": criteria,
        "eligible_for_training": eligible_for_training,
        "seed44_summary": compact_eval[44],
        "three_seed_mean_summary": mean3,
        "per_seed_summary": {str(s): compact_eval[s] for s in (42, 43, 44)},
    })
    json_path = OUT_DIR / "v23_r2_tau25_offline_counterfactual.json"
    with json_path.open("w", encoding="utf-8", newline="\n") as jf:
        json.dump(json_payload, jf, indent=2, ensure_ascii=False, allow_nan=False)
        jf.write("\n")

    # Generate markdown report
    lines: List[str] = [
        "# NTC-BCL v2.3 R2 窄支撑筛选离线反事实报告 (`support_tau: 4.0 -> 2.5`)",
        "",
        "- **分支**：`research/ntc-bcl-v23-r2-narrow-support-tau25-20261202`（基于 `9675bcff`）",
        "- **无 Oracle 与时序隔离**：`candidate_construction_before_truth = true`、`oracle_used_in_candidate = false`、`official_test_opens = 0`，全部候选 `beta` 向量与 `anchor_support` 均在加载 `truth/*.npy` 前以 `float64` 构建并冻结 SHA256。",
        f"- **离线放行判定**：`eligible_for_training = {eligible_for_training}`",
        "",
        "## 1. Seed 44 与三种子均值核心对比（Ep 160/180 `float64`）",
        "",
        "| 范围 / 候选 | `eff_beta` | `Clean Few` | `Clean Few(<=5)` | `Clean Few(>5)` | `Clean Med` | `Clean Many` | `Noisy All` 注入 | `Noisy Few` 注入 | `Noisy obsFew` 压制 | `Noisy All` 压制 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scope_label, src in (("Seed 44", eval_results[44]), ("3-Seed Mean", mean3)):
        for cname in ("G0_v22_ref", "G1_R1", "G2_tau4", "G2_tau25"):
            m = src[cname]
            lines.append(
                f"| {scope_label} `{cname}` | {m['effective_beta_mean']:.4f} | "
                f"{m['clean_few_delta_q']:+.4f} | {m['clean_few_le5_delta_q']:+.4f} | "
                f"{m['clean_few_gt5_delta_q']:+.4f} | {m['clean_med_delta_q']:+.4f} | "
                f"{m['clean_many_delta_q']:+.4f} | {m['noisy_all_true_injection']:+.4f} | "
                f"{m['noisy_few_true_injection']:+.4f} | {m['noisy_few_obs_suppression']:.4f} | "
                f"{m['noisy_all_obs_suppression']:.4f} |"
            )

    lines.extend([
        "",
        "## 2. 有效支撑系数分布（`r_support`）",
        "",
        "| 候选 | 样本均值 `r_sup` | 样本 `<1.0` 比例 | 受影响总类数 (Ma/Me/Fe) | Medium 类均值 | Few 类均值 |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
    ])
    for cname in ("G1_R1", "G2_tau4", "G2_tau25"):
        sd = eval_results[44][cname]["support_factor_distribution"]
        lines.append(
            f"| Seed 44 `{cname}` | {sd['sample_mean']:.4f} | {sd['frac_samples_lt_1']*100:.2f}% | "
            f"{sd['classes_lt_1_total']} ({sd['classes_lt_1_many']}/{sd['classes_lt_1_med']}/{sd['classes_lt_1_few']}) | "
            f"{sd['med_class_r_sup_mean']:.4f} | {sd['few_class_r_sup_mean']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. 关键类别明细对比（Seed 44 + 3 种子均值）",
        "",
        "| 范围 | Class | `clean_n`/`obs_n` | `anchor_sup` | `r_sup(t4 / t2.5)` | `beta_obs(G1 / t4 / t2.5)` | `Clean Δq(G1 / t4 / t2.5)` | `NoisyObs 压制(G1 / t4 / t2.5)` | `NoisyCln 注入(G1 / t4 / t2.5)` |",
        "| --- | ---: | --- | ---: | --- | --- | --- | --- | --- |",
    ])
    for cid in (89, 85, 96, 55, 81, 86):
        p1 = eval_results[44]["G1_R1"]["per_class"][cid]
        p4 = eval_results[44]["G2_tau4"]["per_class"][cid]
        p25 = eval_results[44]["G2_tau25"]["per_class"][cid]

        def fmt(v: float | None, signed: bool = False) -> str:
            if v is None:
                return "-"
            return f"{v:+.4f}" if signed else f"{v:.4f}"

        lines.append(
            f"| Seed 44 | {cid} | {p1['clean_count']}/{p1['observed_count']} | {p25['anchor_support']:.2f} | "
            f"{p4['r_support_class']:.3f}/{p25['r_support_class']:.3f} | "
            f"{fmt(p1['mean_effective_beta_obs'])}/{fmt(p4['mean_effective_beta_obs'])}/{fmt(p25['mean_effective_beta_obs'])} | "
            f"{fmt(p1['clean_delta_q'], True)}/{fmt(p4['clean_delta_q'], True)}/{fmt(p25['clean_delta_q'], True)} | "
            f"{fmt(p1['noisy_obs_suppression'])}/{fmt(p4['noisy_obs_suppression'])}/{fmt(p25['noisy_obs_suppression'])} | "
            f"{fmt(p1['noisy_true_injection'], True)}/{fmt(p4['noisy_true_injection'], True)}/{fmt(p25['noisy_true_injection'], True)} |"
        )

    for cid in (89, 85, 96, 55, 81, 86):
        f1 = mean3["G1_R1"]["focus_classes"][cid]
        f4 = mean3["G2_tau4"]["focus_classes"][cid]
        f25 = mean3["G2_tau25"]["focus_classes"][cid]

        def fmt(v: float | None, signed: bool = False) -> str:
            if v is None:
                return "-"
            return f"{v:+.4f}" if signed else f"{v:.4f}"

        lines.append(
            f"| 3-Seed Mean | {cid} | - | {f25['anchor_support']:.2f} | "
            f"{f4['r_support_class']:.3f}/{f25['r_support_class']:.3f} | "
            f"{fmt(f1['mean_effective_beta_obs'])}/{fmt(f4['mean_effective_beta_obs'])}/{fmt(f25['mean_effective_beta_obs'])} | "
            f"{fmt(f1['clean_delta_q'], True)}/{fmt(f4['clean_delta_q'], True)}/{fmt(f25['clean_delta_q'], True)} | "
            f"{fmt(f1['noisy_obs_suppression'])}/{fmt(f4['noisy_obs_suppression'])}/{fmt(f25['noisy_obs_suppression'])} | "
            f"{fmt(f1['noisy_true_injection'], True)}/{fmt(f4['noisy_true_injection'], True)}/{fmt(f25['noisy_true_injection'], True)} |"
        )

    lines.extend([
        "",
        "## 4. 离线准入门槛逐项审计 (Criteria A–F)",
        "",
        "| 条件 | 阈值要求 | Seed 44 实测 | 3-Seed Mean 实测 | 是否通过 |",
        "| --- | --- | ---: | ---: | --- |",
        f"| A: `Clean Few (<=5) Δq` 相对 `G1` 提升 | `>= +0.010` | {crit_a_s44:+.4f} | {crit_a_m3:+.4f} | **{criteria['A_clean_few_le5_improves_over_G1_ge_0.010']['passed']}** |",
        f"| B: `Noisy Few` 真类注入相对 `G1` 退步 | `>= -0.002` | {crit_b_s44:+.5f} | {crit_b_m3:+.5f} | **{criteria['B_noisy_few_true_inj_loss_vs_G1_le_0.002']['passed']}** |",
        f"| C: `Noisy obsFew` 错标压制高于 `tau=4.0` | `> 0.0` | {crit_c_s44:+.4f} | {crit_c_m3:+.4f} | **{criteria['C_noisy_few_obs_suppression_better_than_tau4']['passed']}** |",
        f"| D: `Clean Med Δq` 相对 `G1` 退步 | `>= -0.005` | {crit_d_s44:+.4f} | {crit_d_m3:+.4f} | **{criteria['D_clean_med_loss_vs_G1_le_0.005']['passed']}** |",
        f"| E: `Class 89 Clean Δq` 相对 `G1` 提升 | `>= +0.100` | {crit_e_s44:+.4f} | {crit_e_m3:+.4f} | **{criteria['E_class89_clean_delta_q_improves_over_G1_ge_0.10']['passed']}** |",
        f"| F: 无 `NaN/Inf` 与索引对齐零差错 | `True` | `True` | `True` | **{criteria['F_no_nan_inf_or_alignment_errors']['passed']}** |",
    ])

    rep_path = OUT_DIR / "V23_R2_TAU25_OFFLINE_COUNTERFACTUAL_REPORT.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved tau=2.5 offline report to: {rep_path}")
    print(f"eligible_for_training={eligible_for_training}")
    for k, v in criteria.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
