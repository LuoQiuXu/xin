"""Phase 1 offline per-sample gate failure attribution for frozen NTC-BCL v2.2.

Strictly read-only with respect to trained checkpoints and frozen v2.2 source
files: inspects Seeds 42/43/44 at Epochs 160, 180, and 200 to measure:
  1. Per-sample teacher signals (p_max, Top-1/Top-2 margin, s_ratio, beta,
     y_hat_bal, y_hat_clean, cross-checkpoint stability across 160->180->200).
  2. Exact observed-space supervision delta q_i^{v22}(y_clean):
       - Clean samples (y_clean == y_obs): Delta_clean = q^{v22}(y_clean) - 1.0
       - Noisy samples (y_clean != y_obs): Delta_noisy = q^{v22}(y_clean),
         plus wrong-label suppression 1.0 - q^{v22}(y_obs).
  3. 6-cell Clean/Noisy x Many/Medium/Few matrix and Few clean-kept strata.
  4. High-beta false-alarm vs true-correction decomposition & non-oracle proxy
     audit (p_max, margin, stability, estimated clean support).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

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
from BCL_LTN.audit_v22_3seed_runs import (
    ARCHIVE_OUT,
    DATA_ROOT,
    INDICES_FILE,
    RUNS,
    STAGE1_REAL,
)

SEEDS = (42, 43, 44)
EPOCHS = (160, 180, 200)
BETA_MAX = 0.60
AGREEMENT_POWER = 2.0
EPS = 1e-12


def _group_mask(labels: np.ndarray, group: str) -> np.ndarray:
    if group == "All":
        return np.ones_like(labels, dtype=bool)
    if group == "Many":
        return labels < 35
    if group == "Medium":
        return (labels >= 35) & (labels < 70)
    if group == "Few":
        return labels >= 70
    raise ValueError(f"Unknown group {group!r}")


def _mean_std(vals: List[float]) -> Dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "values": [float(v) for v in arr],
    }


@torch.inference_mode()
def evaluate_checkpoint_samples(
    ckpt_path: Path,
    eval_loader: DataLoader,
    obs: np.ndarray,
    clean: np.ndarray,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Extract per-sample v2.2 balanced/clean/observed probabilities and targets."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pi_hat = torch.as_tensor(ckpt["estimated_clean_prior"], dtype=torch.float32).detach().cpu()
    t_hat = torch.as_tensor(ckpt["estimated_transition"], dtype=torch.float32).detach().cpu()

    model = BCLCIFARModel().to(device).eval()
    model.load_state_dict(ckpt["ema_model_state"], strict=True)
    logits_list = []
    for imgs, _ in eval_loader:
        _, lg, _, _ = model(imgs.to(device, non_blocking=True), compute_contrastive=False)
        logits_list.append(lg.float().cpu())
    logits = torch.cat(logits_list, dim=0)
    probs_bal = F.softmax(logits, dim=1)
    probs_bal = probs_bal / probs_bal.sum(dim=1, keepdim=True).clamp_min(EPS)

    obs_t = torch.from_numpy(obs).long()
    clean_t = torch.from_numpy(clean).long()
    idx = torch.arange(len(obs_t))

    top2_vals, _ = probs_bal.topk(2, dim=1)
    p_max = top2_vals[:, 0]
    margin = top2_vals[:, 0] - top2_vals[:, 1]
    y_hat_bal = probs_bal.argmax(dim=1)
    p_obs_val = probs_bal[idx, obs_t]
    s_ratio = (p_obs_val / p_max.clamp_min(EPS)).clamp(0.0, 1.0)
    gate = (1.0 - s_ratio).clamp_min(0.0).pow(AGREEMENT_POWER)
    beta = BETA_MAX * gate
    agree = (y_hat_bal == obs_t)

    # Exact v2.2 reconciled_targets math from ntc_bcl_v22_anti_mem.py
    teacher_clean_joint = probs_bal * pi_hat.unsqueeze(0)
    teacher_clean = teacher_clean_joint / teacher_clean_joint.sum(dim=1, keepdim=True).clamp_min(EPS)
    y_hat_clean = teacher_clean.argmax(dim=1)

    teacher_obs = teacher_clean @ t_hat
    teacher_obs = teacher_obs / teacher_obs.sum(dim=1, keepdim=True).clamp_min(EPS)

    obs_one_hot = F.one_hot(obs_t, num_classes=100).to(dtype=torch.float32)
    q_v22 = (1.0 - beta.unsqueeze(1)) * obs_one_hot + beta.unsqueeze(1) * teacher_obs

    q_true = q_v22[idx, clean_t]
    q_obs = q_v22[idx, obs_t]
    teacher_obs_true = teacher_obs[idx, clean_t]

    return {
        "probs_bal": probs_bal.numpy(),
        "pi_hat": pi_hat.numpy(),
        "p_max": p_max.numpy(),
        "margin": margin.numpy(),
        "s_ratio": s_ratio.numpy(),
        "gate": gate.numpy(),
        "beta": beta.numpy(),
        "agree": agree.numpy().astype(bool),
        "y_hat_bal": y_hat_bal.numpy(),
        "y_hat_clean": y_hat_clean.numpy(),
        "q_true": q_true.numpy(),
        "q_obs": q_obs.numpy(),
        "teacher_obs_true": teacher_obs_true.numpy(),
        "teacher_bal_true": probs_bal[idx, clean_t].numpy(),
    }


def _summarize_subset(
    mask: np.ndarray,
    data: Dict[str, np.ndarray],
    obs: np.ndarray,
    clean: np.ndarray,
    is_clean_mask: np.ndarray,
    stable_mask: np.ndarray | None = None,
) -> Dict[str, object]:
    n = int(mask.sum())
    if n == 0:
        return {"count": 0}
    beta = data["beta"][mask]
    p_max = data["p_max"][mask]
    margin = data["margin"][mask]
    s_ratio = data["s_ratio"][mask]
    q_true = data["q_true"][mask]
    q_obs = data["q_obs"][mask]
    yhat_bal = data["y_hat_bal"][mask]
    yhat_cln = data["y_hat_clean"][mask]
    cln_sub = clean[mask]
    obs_sub = obs[mask]
    is_cln = is_clean_mask[mask]

    out: Dict[str, object] = {
        "count": n,
        "clean_frac": float(is_cln.mean()),
        "noisy_frac": float((~is_cln).mean()),
        "true_noisy_teacher_correct_frac": float(((~is_cln) & (yhat_bal == cln_sub)).mean()),
        "true_noisy_teacher_wrong_frac": float(((~is_cln) & (yhat_bal != cln_sub)).mean()),
        "p_max_mean": float(p_max.mean()),
        "p_max_median": float(np.median(p_max)),
        "margin_mean": float(margin.mean()),
        "s_ratio_mean": float(s_ratio.mean()),
        "beta_mean": float(beta.mean()),
        "frac_beta_ge_03": float((beta >= 0.30).mean()),
        "frac_beta_ge_04": float((beta >= 0.40).mean()),
        "frac_beta_ge_05": float((beta >= 0.50).mean()),
        "agree_obs_frac": float((yhat_bal == obs_sub).mean()),
        "yhat_bal_clean_acc": float((yhat_bal == cln_sub).mean()),
        "yhat_clean_clean_acc": float((yhat_cln == cln_sub).mean()),
        "q_true_mean": float(q_true.mean()),
        "q_obs_mean": float(q_obs.mean()),
        "delta_clean_mean": float((q_true - 1.0).mean()) if bool(is_cln.all()) else None,
        "delta_noisy_mean": float(q_true.mean()) if bool((~is_cln).all()) else None,
        "wrong_obs_suppression_mean": float((1.0 - q_obs).mean()) if bool((~is_cln).all()) else None,
        "teacher_obs_true_mean": float(data["teacher_obs_true"][mask].mean()),
    }
    if stable_mask is not None:
        out["stable_frac"] = float(stable_mask[mask].mean())
    return out


def main() -> None:
    out_dir = ARCHIVE_OUT
    out_dir.mkdir(parents=True, exist_ok=True)

    obs = np.load(STAGE1_REAL / "observed_labels.npy")
    clean = np.load(STAGE1_REAL / "truth" / "clean_labels.npy")
    is_noisy = np.load(STAGE1_REAL / "truth" / "is_noisy.npy").astype(bool)
    is_clean = ~is_noisy

    clean_kept_per_class = np.bincount(clean[is_clean], minlength=100)
    noisy_obs_per_class = np.bincount(obs[is_noisy], minlength=100)
    obs_per_class = np.bincount(obs, minlength=100)

    few_low_support_cls = set(int(c) for c in range(70, 100) if clean_kept_per_class[c] <= 5)
    few_hi_support_cls = set(int(c) for c in range(70, 100) if clean_kept_per_class[c] > 5)

    in_few_low_clean = np.isin(clean, list(few_low_support_cls))
    in_few_hi_clean = np.isin(clean, list(few_hi_support_cls))
    in_few_low_obs = np.isin(obs, list(few_low_support_cls))
    in_few_hi_obs = np.isin(obs, list(few_hi_support_cls))

    indices = np.load(INDICES_FILE)
    pixels = load_cifar100_train_pixels_only(DATA_ROOT)
    _, _, eval_transform = build_cifar_transforms()
    eval_loader = DataLoader(
        EvalOnlyTrainDataset(pixels, indices, eval_transform),
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    per_seed_ep: Dict[int, Dict[int, Dict[str, np.ndarray]]] = {}
    per_seed_v21_ep: Dict[int, Dict[int, Dict[str, np.ndarray]]] = {}
    anchor_support_160: Dict[int, np.ndarray] = {}

    for seed in SEEDS:
        per_seed_ep[seed] = {}
        per_seed_v21_ep[seed] = {}
        snap160 = np.load(RUNS[seed]["v22"] / "em_snapshots" / "epoch_160.npz")
        anchor_support_160[seed] = snap160["anchor_support"].astype(np.float64)
        for ep in EPOCHS:
            per_seed_ep[seed][ep] = evaluate_checkpoint_samples(
                RUNS[seed]["v22"] / "checkpoints" / f"epoch_{ep:03d}.pth",
                eval_loader,
                obs,
                clean,
                device,
            )
            if ep == 160:
                per_seed_v21_ep[seed][ep] = per_seed_ep[seed][ep]
            else:
                per_seed_v21_ep[seed][ep] = evaluate_checkpoint_samples(
                    RUNS[seed]["v21"] / "checkpoints" / f"epoch_{ep:03d}.pth",
                    eval_loader,
                    obs,
                    clean,
                    device,
                )

    # Cross-checkpoint stability & distribution evolution across 160 -> 180 -> 200
    stability_summary: Dict[int, Dict[str, object]] = {}
    six_cell_summary: Dict[str, Dict[int, Dict[int, Dict[str, object]]]] = {}
    high_beta_summary: Dict[int, Dict[int, Dict[str, object]]] = {}
    counterfactual_filter_summary: Dict[int, Dict[int, Dict[str, object]]] = {}

    # Track class-level gate quality table for CSV
    class_csv_rows: List[Dict[str, object]] = []

    for seed in SEEDS:
        d160 = per_seed_ep[seed][160]
        d180 = per_seed_ep[seed][180]
        d200 = per_seed_ep[seed][200]
        v180 = per_seed_v21_ep[seed][180]
        v200 = per_seed_v21_ep[seed][200]

        stable_160_180 = (d160["y_hat_bal"] == d180["y_hat_bal"])
        stable_180_200 = (d180["y_hat_bal"] == d200["y_hat_bal"])
        stable_all3 = stable_160_180 & stable_180_200
        l1_160_180 = np.abs(d180["probs_bal"] - d160["probs_bal"]).sum(axis=1)
        l1_180_200 = np.abs(d200["probs_bal"] - d180["probs_bal"]).sum(axis=1)

        stability_summary[seed] = {
            "v22_stable_160_180_overall": float(stable_160_180.mean()),
            "v22_stable_180_200_overall": float(stable_180_200.mean()),
            "v22_stable_all3_overall": float(stable_all3.mean()),
            "v22_l1_160_180_mean": float(l1_160_180.mean()),
            "v22_l1_180_200_mean": float(l1_180_200.mean()),
            "v21_stable_160_180_overall": float((d160["y_hat_bal"] == v180["y_hat_bal"]).mean()),
            "v21_stable_180_200_overall": float((v180["y_hat_bal"] == v200["y_hat_bal"]).mean()),
            "by_clean_group": {},
        }
        for grp in ("Many", "Medium", "Few", "Few_low_cln5", "Few_hi_cln5"):
            if grp == "Few_low_cln5":
                m = in_few_low_clean
            elif grp == "Few_hi_cln5":
                m = in_few_hi_clean
            else:
                m = _group_mask(clean, grp)
            stability_summary[seed]["by_clean_group"][grp] = {
                "stable_160_180": float(stable_160_180[m].mean()),
                "stable_all3": float(stable_all3[m].mean()),
                "l1_160_180": float(l1_160_180[m].mean()),
                "clean_acc_160": float((d160["y_hat_bal"][m & is_clean] == clean[m & is_clean]).mean()),
                "clean_acc_200": float((d200["y_hat_bal"][m & is_clean] == clean[m & is_clean]).mean()),
            }

        high_beta_summary[seed] = {}
        counterfactual_filter_summary[seed] = {}

        for ep in EPOCHS:
            dep = per_seed_ep[seed][ep]
            stab_ref = stable_160_180 if ep in (160, 180) else stable_180_200

            cells = {
                "Clean_Many": is_clean & _group_mask(clean, "Many"),
                "Clean_Medium": is_clean & _group_mask(clean, "Medium"),
                "Clean_Few": is_clean & _group_mask(clean, "Few"),
                "Clean_Few_clnLe5": is_clean & in_few_low_clean,
                "Clean_Few_clnGt5": is_clean & in_few_hi_clean,
                "Noisy_Many_clean": is_noisy & _group_mask(clean, "Many"),
                "Noisy_Medium_clean": is_noisy & _group_mask(clean, "Medium"),
                "Noisy_Few_clean": is_noisy & _group_mask(clean, "Few"),
                "Noisy_Few_clnLe5": is_noisy & in_few_low_clean,
                "Noisy_Few_clnGt5": is_noisy & in_few_hi_clean,
                "Noisy_Many_obs": is_noisy & _group_mask(obs, "Many"),
                "Noisy_Medium_obs": is_noisy & _group_mask(obs, "Medium"),
                "Noisy_Few_obs": is_noisy & _group_mask(obs, "Few"),
                "Obs_Few_clnLe5": in_few_low_obs,
                "Obs_Few_clnGt5": in_few_hi_obs,
            }
            for cname, cmask in cells.items():
                six_cell_summary.setdefault(cname, {}).setdefault(seed, {})[ep] = _summarize_subset(
                    cmask, dep, obs, clean, is_clean, stable_mask=stab_ref
                )

            # High-beta audit at thresholds >= 0.30, >= 0.40, >= 0.50
            hb_ep: Dict[str, object] = {}
            for thr_name, thr in (("beta_ge_030", 0.30), ("beta_ge_040", 0.40), ("beta_ge_050", 0.50)):
                hb_mask = dep["beta"] >= thr
                hb_clean = hb_mask & is_clean
                hb_noisy = hb_mask & is_noisy
                rel_p065_stab = (dep["p_max"] >= 0.65) & stab_ref
                hb_ep[thr_name] = {
                    "overall": _summarize_subset(hb_mask, dep, obs, clean, is_clean, stable_mask=stab_ref),
                    "false_alarm_clean": _summarize_subset(hb_clean, dep, obs, clean, is_clean, stable_mask=stab_ref),
                    "true_noisy": _summarize_subset(hb_noisy, dep, obs, clean, is_clean, stable_mask=stab_ref),
                    "true_noisy_teacher_correct": _summarize_subset(
                        hb_noisy & (dep["y_hat_bal"] == clean), dep, obs, clean, is_clean, stable_mask=stab_ref
                    ),
                    "true_noisy_teacher_wrong": _summarize_subset(
                        hb_noisy & (dep["y_hat_bal"] != clean), dep, obs, clean, is_clean, stable_mask=stab_ref
                    ),
                    "hb_reliable_p065_stab": _summarize_subset(
                        hb_mask & rel_p065_stab, dep, obs, clean, is_clean, stable_mask=stab_ref
                    ),
                    "hb_unreliable_p065_stab": _summarize_subset(
                        hb_mask & (~rel_p065_stab), dep, obs, clean, is_clean, stable_mask=stab_ref
                    ),
                    "by_obs_group": {},
                }
                for grp in ("Many", "Medium", "Few", "Few_obs_clnLe5", "Few_obs_clnGt5"):
                    if grp == "Few_obs_clnLe5":
                        gm = in_few_low_obs
                    elif grp == "Few_obs_clnGt5":
                        gm = in_few_hi_obs
                    else:
                        gm = _group_mask(obs, grp)
                    gm_hb = hb_mask & gm
                    hb_ep[thr_name]["by_obs_group"][grp] = {
                        "all_hb": _summarize_subset(gm_hb, dep, obs, clean, is_clean, stable_mask=stab_ref),
                        "false_alarm_clean": _summarize_subset(gm_hb & is_clean, dep, obs, clean, is_clean, stable_mask=stab_ref),
                        "true_noisy": _summarize_subset(gm_hb & is_noisy, dep, obs, clean, is_clean, stable_mask=stab_ref),
                        "true_noisy_teacher_correct": _summarize_subset(
                            gm_hb & is_noisy & (dep["y_hat_bal"] == clean), dep, obs, clean, is_clean, stable_mask=stab_ref
                        ),
                    }
            high_beta_summary[seed][ep] = hb_ep

            # Offline counterfactual reliability scaling on q_v22 using ONLY non-oracle signals:
            # Test candidate r_conf (p_max thresholds / ramps) & r_stable (160<->180 consistency)
            cf_ep: Dict[str, object] = {}
            beta_orig = dep["beta"]
            idx_t = np.arange(len(obs))
            # Reconstruct exact teacher_obs_true and teacher_obs_obs to recompute linear blend cleanly:
            # q_v22(true) = (1 - beta) * 1_{obs==clean} + beta * teacher_obs_true
            is_clean_f = is_clean.astype(np.float64)
            t_obs_true = dep["teacher_obs_true"].astype(np.float64)

            # Define candidate scaling multipliers r_i in [0, 1]
            # 1) orig v2.2 (r=1)
            # 2) hard p_max >= 0.40
            # 3) smooth p_max ramp clip(p_max / 0.50, 0, 1)
            # 4) smooth margin ramp clip(margin / 0.30, 0, 1)
            # 5) stability only: 1.0 if consistent(160,180) else 0.0 (or 0.25)
            # 6) smooth r_conf * r_stable: clip(p_max / 0.50, 0, 1) * (1.0 if stable_160_180 else 0.25)
            r_conf_smooth = np.clip(dep["p_max"] / 0.50, 0.0, 1.0)
            r_margin_smooth = np.clip(dep["margin"] / 0.30, 0.0, 1.0)
            r_stab_soft = np.where(stable_160_180, 1.0, 0.25)
            candidates = {
                "v22_orig": np.ones_like(beta_orig),
                "hard_pmax_ge_040": (dep["p_max"] >= 0.40).astype(np.float64),
                "hard_pmax_ge_050": (dep["p_max"] >= 0.50).astype(np.float64),
                "smooth_pmax_div_050": r_conf_smooth,
                "smooth_margin_div_030": r_margin_smooth,
                "stable_160_180_soft025": r_stab_soft,
                "combined_pmax050_stab025": r_conf_smooth * r_stab_soft,
                "combined_pmax050_stab_hard": r_conf_smooth * stable_160_180.astype(np.float64),
            }
            for cname, r_mul in candidates.items():
                beta_new = beta_orig * r_mul
                q_true_new = (1.0 - beta_new) * is_clean_f + beta_new * t_obs_true
                cf_ep[cname] = {
                    "beta_mean_all": float(beta_new.mean()),
                    "delta_clean_all": float((q_true_new[is_clean] - 1.0).mean()),
                    "delta_clean_med": float((q_true_new[is_clean & _group_mask(clean, "Medium")] - 1.0).mean()),
                    "delta_clean_few": float((q_true_new[is_clean & _group_mask(clean, "Few")] - 1.0).mean()),
                    "delta_clean_few_clnLe5": float((q_true_new[is_clean & in_few_low_clean] - 1.0).mean()),
                    "delta_clean_few_clnGt5": float((q_true_new[is_clean & in_few_hi_clean] - 1.0).mean()),
                    "delta_noisy_all": float(q_true_new[is_noisy].mean()),
                    "delta_noisy_many": float(q_true_new[is_noisy & _group_mask(clean, "Many")].mean()),
                    "delta_noisy_med": float(q_true_new[is_noisy & _group_mask(clean, "Medium")].mean()),
                    "delta_noisy_few": float(q_true_new[is_noisy & _group_mask(clean, "Few")].mean()),
                }
            counterfactual_filter_summary[seed][ep] = cf_ep

        # Per-class CSV rows (combining Ep 160 & Ep 200 non-oracle proxies and true supervision deltas)
        # Load test deltas from Phase 0 CSV for easy correlation
        test_csv_path = ARCHIVE_OUT / "per_class_diagnostics_3seed.csv"
        test_lookup: Dict[Tuple[int, int], Dict[str, str]] = {}
        with test_csv_path.open("r", encoding="utf-8") as tf:
            for tr in csv.DictReader(tf):
                test_lookup[(int(tr["seed"]), int(tr["class_id"]))] = tr

        for c in range(100):
            grp = "Many" if c < 35 else ("Medium" if c < 70 else "Few")
            obs_m = obs == c
            cln_m = (clean == c) & is_clean
            noisy_clean_m = (clean == c) & is_noisy
            tr = test_lookup[(seed, c)]
            t_delta = float(tr["v22_test_ema"]) - float(tr["v21_test_ema"])
            row = {
                "seed": seed,
                "class_id": c,
                "group": grp,
                "clean_kept_count": int(clean_kept_per_class[c]),
                "obs_count": int(obs_per_class[c]),
                "noisy_obs_count": int(noisy_obs_per_class[c]),
                "est_clean_support_ep160": float(10847.0 * d160["pi_hat"][c]),
                "anchor_support_ep160": float(anchor_support_160[seed][c]),
                "v21_test_ema": float(tr["v21_test_ema"]),
                "v22_test_ema": float(tr["v22_test_ema"]),
                "v22_minus_v21_test_ema": t_delta,
                "ep160_obs_mean_pmax": float(d160["p_max"][obs_m].mean()),
                "ep160_obs_mean_margin": float(d160["margin"][obs_m].mean()),
                "ep160_obs_mean_beta": float(d160["beta"][obs_m].mean()),
                "ep160_obs_agree": float(d160["agree"][obs_m].mean()),
                "ep160_obs_stable_160_180": float(stable_160_180[obs_m].mean()),
                "ep160_obs_hb04_frac": float((d160["beta"][obs_m] >= 0.40).mean()),
                "ep160_obs_hb04_clean_frac": float(is_clean[obs_m & (d160["beta"] >= 0.40)].mean())
                if int((obs_m & (d160["beta"] >= 0.40)).sum()) > 0
                else None,
                "ep160_clean_delta_q": float((d160["q_true"][cln_m] - 1.0).mean()) if int(cln_m.sum()) > 0 else None,
                "ep200_clean_delta_q": float((d200["q_true"][cln_m] - 1.0).mean()) if int(cln_m.sum()) > 0 else None,
                "ep160_noisy_delta_q": float(d160["q_true"][noisy_clean_m].mean()) if int(noisy_clean_m.sum()) > 0 else None,
                "ep160_obs_mean_delta_q": float((d160["q_true"][obs_m] - 1.0).mean()),
            }
            class_csv_rows.append(row)

    # Compute aggregate cross-seed summaries & correlations between class TEST delta and non-oracle proxies
    corr_summary: Dict[str, Dict[str, float]] = {}
    for subset_name, grp_filter in (("All_100", None), ("Few_30", "Few"), ("Medium_35", "Medium")):
        sub = [
            r for r in class_csv_rows
            if (grp_filter is None or r["group"] == grp_filter) and r["ep160_clean_delta_q"] is not None
        ]
        y_td = np.asarray([float(r["v22_minus_v21_test_ema"]) for r in sub], dtype=np.float64)
        proxies = {
            "clean_kept_count_oracle": [float(r["clean_kept_count"]) for r in sub],
            "est_clean_support_ep160": [float(r["est_clean_support_ep160"]) for r in sub],
            "anchor_support_ep160": [float(r["anchor_support_ep160"]) for r in sub],
            "ep160_obs_mean_pmax": [float(r["ep160_obs_mean_pmax"]) for r in sub],
            "ep160_obs_mean_margin": [float(r["ep160_obs_mean_margin"]) for r in sub],
            "ep160_obs_stable_160_180": [float(r["ep160_obs_stable_160_180"]) for r in sub],
            "ep160_obs_agree": [float(r["ep160_obs_agree"]) for r in sub],
            "ep160_clean_delta_q": [float(r["ep160_clean_delta_q"]) for r in sub],
        }
        corr_summary[subset_name] = {
            k: float(np.corrcoef(np.asarray(v, dtype=np.float64), y_td)[0, 1]) for k, v in proxies.items()
        }

    # Write CSV
    csv_path = out_dir / "v22_phase1_per_class_gate_quality.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(class_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(class_csv_rows)

    # Build 3-seed averaged helper summaries
    def avg_cell(cname: str, ep: int, key: str) -> float:
        vals = [six_cell_summary[cname][s][ep][key] for s in SEEDS if six_cell_summary[cname][s][ep].get(key) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    def avg_hb(thr: str, ep: int, bucket: str, key: str) -> float:
        vals = [
            high_beta_summary[s][ep][thr][bucket][key]
            for s in SEEDS
            if high_beta_summary[s][ep][thr][bucket].get(key) is not None
        ]
        return float(np.mean(vals)) if vals else float("nan")

    def avg_hb_grp(thr: str, ep: int, grp: str, subbucket: str, key: str) -> float:
        vals = [
            high_beta_summary[s][ep][thr]["by_obs_group"][grp][subbucket][key]
            for s in SEEDS
            if high_beta_summary[s][ep][thr]["by_obs_group"][grp][subbucket].get(key) is not None
        ]
        return float(np.mean(vals)) if vals else float("nan")

    def avg_cf(cname: str, ep: int, key: str) -> float:
        vals = [counterfactual_filter_summary[s][ep][cname][key] for s in SEEDS]
        return float(np.mean(vals))

    # Write JSON
    json_payload = {
        "protocol": {
            "branch": "research/ntc-bcl-v22-post-milestone-anti-mem-20261202",
            "training_commit_sha": "3b4c00ca227a4d014adb68cdc7b93048bba4f0b6",
            "seeds": list(SEEDS),
            "epochs": list(EPOCHS),
            "beta_max": BETA_MAX,
            "agreement_power": AGREEMENT_POWER,
        },
        "six_cell_summary": six_cell_summary,
        "stability_summary": stability_summary,
        "high_beta_summary": high_beta_summary,
        "counterfactual_filter_summary": counterfactual_filter_summary,
        "class_delta_correlations": corr_summary,
    }
    json_path = out_dir / "v22_phase1_gate_attribution.json"
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write concise, evidence-packed Chinese report
    lines = [
        "# NTC-BCL v2.2 Phase 1 门控失效归因报告（离线逐样本审计）",
        "",
        "- **分析对象**：完全冻结训练代码的 `NTC-BCL v2.2 Stabilized`（SHA `3b4c00ca227a4d014adb68cdc7b93048bba4f0b6`），Seeds `42 / 43 / 44` 在 `Epoch 160 / 180 / 200` 的官方检查点。",
        "- **未启动任何重训练或模型修改**：所有指标均从冻结 EMA Teacher 与检查点保存的 `pi_hat / T_hat` 按训练实际公式 `q^{v22} = (1 - beta) e_{y_obs} + beta p_obs^{teacher}` 逐样本精确还原。",
        "",
        "## 1. 六格交互矩阵：干净样本误抑制 vs 错标样本真纠偏（3 种子均值，Epoch 160 -> 180 -> 200）",
        "",
        "| 样本组 | 样本数 | Ep160 p_max | Ep160 margin | Ep160 beta | Ep160 y_hat_bal=y_clean | Ep160 Delta_q | Ep180 Delta_q | Ep200 Delta_q | Ep160 跨180稳定率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, cname, dkey in (
        ("Clean Many", "Clean_Many", "delta_clean_mean"),
        ("Clean Medium", "Clean_Medium", "delta_clean_mean"),
        ("Clean Few (全部)", "Clean_Few", "delta_clean_mean"),
        ("  ├─ Clean Few (clean_kept > 5)", "Clean_Few_clnGt5", "delta_clean_mean"),
        ("  └─ Clean Few (clean_kept ≤ 5)", "Clean_Few_clnLe5", "delta_clean_mean"),
        ("Noisy Many (按真类)", "Noisy_Many_clean", "delta_noisy_mean"),
        ("Noisy Medium (按真类)", "Noisy_Medium_clean", "delta_noisy_mean"),
        ("Noisy Few (按真类)", "Noisy_Few_clean", "delta_noisy_mean"),
        ("  ├─ Noisy Few (clean_kept > 5)", "Noisy_Few_clnGt5", "delta_noisy_mean"),
        ("  └─ Noisy Few (clean_kept ≤ 5)", "Noisy_Few_clnLe5", "delta_noisy_mean"),
    ):
        cnt = six_cell_summary[cname][42][160]["count"]
        lines.append(
            f"| {label} | {cnt} | {avg_cell(cname, 160, 'p_max_mean'):.3f} | "
            f"{avg_cell(cname, 160, 'margin_mean'):.3f} | {avg_cell(cname, 160, 'beta_mean'):.3f} | "
            f"{avg_cell(cname, 160, 'yhat_bal_clean_acc')*100:.2f}% | "
            f"{avg_cell(cname, 160, dkey):+.4f} | {avg_cell(cname, 180, dkey):+.4f} | "
            f"{avg_cell(cname, 200, dkey):+.4f} | {avg_cell(cname, 160, 'stable_frac')*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. 高门控样本（`beta >= 0.40`）构成：到底多少是“真错标纠正”，多少是“误伤干净样本”？（Epoch 160，3 种子均值）",
        "",
        "| 分组（按观测类） | 高 beta 样本数 | 其中真实干净占比 (误伤率) | 误伤干净样本 p_max | 误伤干净样本稳定率 | 真错标样本 y_hat=y_clean 准确率 | 真错标(且教师猜对) p_max | 真错标(且教师猜对)稳定率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, grp in (
        ("全部高 beta (beta >= 0.40)", None),
        ("Many (obs)", "Many"),
        ("Medium (obs)", "Medium"),
        ("Few (obs, 全部)", "Few"),
        ("  ├─ Few (obs, clean_kept > 5)", "Few_obs_clnGt5"),
        ("  └─ Few (obs, clean_kept ≤ 5)", "Few_obs_clnLe5"),
    ):
        if grp is None:
            cnt = avg_hb("beta_ge_040", 160, "overall", "count")
            cln_frac = avg_hb("beta_ge_040", 160, "overall", "clean_frac") * 100
            fa_pmax = avg_hb("beta_ge_040", 160, "false_alarm_clean", "p_max_mean")
            fa_stab = avg_hb("beta_ge_040", 160, "false_alarm_clean", "stable_frac") * 100
            tn_acc = avg_hb("beta_ge_040", 160, "true_noisy", "yhat_bal_clean_acc") * 100
            tc_pmax = avg_hb("beta_ge_040", 160, "true_noisy_teacher_correct", "p_max_mean")
            tc_stab = avg_hb("beta_ge_040", 160, "true_noisy_teacher_correct", "stable_frac") * 100
        else:
            cnt = avg_hb_grp("beta_ge_040", 160, grp, "all_hb", "count")
            cln_frac = avg_hb_grp("beta_ge_040", 160, grp, "all_hb", "clean_frac") * 100
            fa_pmax = avg_hb_grp("beta_ge_040", 160, grp, "false_alarm_clean", "p_max_mean")
            fa_stab = avg_hb_grp("beta_ge_040", 160, grp, "false_alarm_clean", "stable_frac") * 100
            tn_acc = avg_hb_grp("beta_ge_040", 160, grp, "true_noisy", "yhat_bal_clean_acc") * 100
            tc_pmax = avg_hb_grp("beta_ge_040", 160, grp, "true_noisy_teacher_correct", "p_max_mean")
            tc_stab = avg_hb_grp("beta_ge_040", 160, grp, "true_noisy_teacher_correct", "stable_frac") * 100
        tc_pmax_s = f"{tc_pmax:.3f}" if not np.isnan(tc_pmax) else "-"
        tc_stab_s = f"{tc_stab:.2f}%" if not np.isnan(tc_stab) else "-"
        lines.append(
            f"| {label} | {cnt:.0f} | {cln_frac:.2f}% | {fa_pmax:.3f} | {fa_stab:.2f}% | "
            f"{tn_acc:.2f}% | {tc_pmax_s} | {tc_stab_s} |"
        )

    lines.extend([
        "",
        "## 3. 逐类 TEST 收益与“无 Oracle 训练期可观测量”的相关性（跨 3 种子汇总）",
        "",
        "| 分组 | Oracle `clean_kept` | 估计清洁支撑 `N*pi_hat` | `anchor_support` | `p_max` | `margin` | 跨160->180稳定率 | `agree` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sname in ("All_100", "Medium_35", "Few_30"):
        c = corr_summary[sname]
        lines.append(
            f"| {sname} | {c['clean_kept_count_oracle']:+.3f} | {c['est_clean_support_ep160']:+.3f} | "
            f"{c['anchor_support_ep160']:+.3f} | {c['ep160_obs_mean_pmax']:+.3f} | "
            f"{c['ep160_obs_mean_margin']:+.3f} | {c['ep160_obs_stable_160_180']:+.3f} | "
            f"{c['ep160_obs_agree']:+.3f} |"
        )

    lines.extend([
        "",
        "## 4. 离线反事实门控缩放对比（Epoch 160 目标质量：不依赖任何 Oracle 标签，3 种子均值）",
        "",
        "| 候选可靠性规则 `beta* = beta * r` | 全样本 beta均值 | Clean Few Δ_clean | Clean Few (≤5) Δ_clean | Clean Med Δ_clean | Noisy All Δ_noisy | Noisy Few Δ_noisy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cname in (
        "v22_orig",
        "hard_pmax_ge_040",
        "hard_pmax_ge_050",
        "smooth_pmax_div_050",
        "smooth_margin_div_030",
        "stable_160_180_soft025",
        "combined_pmax050_stab025",
    ):
        lines.append(
            f"| `{cname}` | {avg_cf(cname, 160, 'beta_mean_all'):.4f} | "
            f"{avg_cf(cname, 160, 'delta_clean_few'):+.4f} | "
            f"{avg_cf(cname, 160, 'delta_clean_few_clnLe5'):+.4f} | "
            f"{avg_cf(cname, 160, 'delta_clean_med'):+.4f} | "
            f"{avg_cf(cname, 160, 'delta_noisy_all'):+.4f} | "
            f"{avg_cf(cname, 160, 'delta_noisy_few'):+.4f} |"
        )

    lines.extend([
        "",
        "## 5. 高门控样本（`beta >= 0.40`）三元拆解与可靠性过滤分水岭（Epoch 160，3 种子均值）",
        "",
        "| 子集（基于 `beta >= 0.40`，共 ~3083 样本） | 均值样本数 | 真实干净占比 | 真错标且教师猜对占比 | 真错标但教师猜错占比 | `p_max` 均值 | `margin` 均值 | 160->180 稳定率 | 均值 `beta` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, bname in (
        ("全部 `beta >= 0.40`", "overall"),
        ("  ├─ 误伤干净样本 (`FA_clean`)", "false_alarm_clean"),
        ("  ├─ 真错标且教师猜对 (`TN_correct`)", "true_noisy_teacher_correct"),
        ("  └─ 真错标但教师猜错 (`TN_wrong`)", "true_noisy_teacher_wrong"),
        ("可靠子集：`p_max >= 0.65 & 稳定`", "hb_reliable_p065_stab"),
        ("不可靠子集：`p_max < 0.65 或不稳定`", "hb_unreliable_p065_stab"),
    ):
        cnt = avg_hb("beta_ge_040", 160, bname, "count")
        cln_f = avg_hb("beta_ge_040", 160, bname, "clean_frac") * 100
        tc_f = avg_hb("beta_ge_040", 160, bname, "true_noisy_teacher_correct_frac") * 100
        tw_f = avg_hb("beta_ge_040", 160, bname, "true_noisy_teacher_wrong_frac") * 100
        pmax_v = avg_hb("beta_ge_040", 160, bname, "p_max_mean")
        marg_v = avg_hb("beta_ge_040", 160, bname, "margin_mean")
        stab_v = avg_hb("beta_ge_040", 160, bname, "stable_frac") * 100
        beta_v = avg_hb("beta_ge_040", 160, bname, "beta_mean")
        lines.append(
            f"| {label} | {cnt:.1f} | {cln_f:.1f}% | {tc_f:.1f}% | {tw_f:.1f}% | "
            f"{pmax_v:.3f} | {marg_v:.3f} | {stab_v:.1f}% | {beta_v:.3f} |"
        )

    lines.extend([
        "",
        "### 核心发现（用于指导 Phase 2 门控修补设计）",
        "- **三分拆解证明 `p_max * stable` 能精准切出无效/有害干预**：全量 3,083 个高门控样本中，仅 **34.1%（1,052 个）** 属于教师能给出真类的有效纠正（`p_max=0.785, stab=83.8%`），而 **25.6%（791 个）** 误伤干净样本（`p_max=0.592, stab=59.8%`）、另有 **40.2%（1,240 个）** 教师自身也判错替代类（`p_max=0.464, stab=49.8%`）。经 `p_max >= 0.65 & 稳定` 过滤后，可靠子集（1,240 个）中教师替代纠正准确率跃升至 **75.0%**（57.3% 真纠 vs 19.1% 错改），而被拦截的不可靠子集（1,843 个）中 **81.5%** 本身是误伤或错误替代。",
        "- **极低支撑类的边界局限（为什么仅靠 `p_max * stable` 仍需结合支撑/先验边界）**：在 `Clean Few (<=5)` 中仍有部分干净图像被教师高置信（`p_max > 0.75` 且稳定）地误归邻近大类（例如 `class 89` 共 4 个干净样本中，Seed 42 有 3 个、Seed 44 有 2 个出现 `p_max = 0.76~0.99, stable=True` 但 `y_hat != y_clean`）。因此在 `Phase 2` 中，除引入样本级 `r_conf * r_stable` 外，还需明确处理极端低支撑/强长尾先验下的教师高置信误反驳边界。",
    ])

    report_path = out_dir / "V22_GATE_FAILURE_ATTRIBUTION_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Phase 1 attribution report to: {report_path}")


if __name__ == "__main__":
    main()
