"""Post-hoc TRAIN-only mechanism diagnostics from already-frozen epoch_200 predictions.

Run strictly AFTER all formal training and final TEST evaluations are completed.
Produces a pure JSON diagnostic summary (Clean Few<=5, Mem obsFew, NoisyRec Macro/Few Macro/Few Micro,
per-class Mem/NoisyRec, and classifier W norms) so audit_v23_g1_g2_multiseed.py stays strictly
metadata/JSON/CSV-only without ever opening Oracle truth, datasets, or TEST.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

MAIN_REPO = Path(r"D:\xiangmuxunlian\xin")
REPO = Path(__file__).resolve().parents[1]
STAGE1_REAL = MAIN_REPO / "BCL_LTN" / "outputs" / "ntc_bcl_v2_stage1_data_20261126" / "cifar100n_real"
OUT_ROOT = REPO / "BCL_LTN" / "outputs" / "V23_G1_G2_MULTISEED_CONFIRMATION_20261203"

V22_OUT = MAIN_REPO / ".worktrees" / "v22_anti_mem" / "BCL_LTN" / "outputs"
V21_PAIRED = MAIN_REPO / ".worktrees" / "v21_paired_s43_44" / "BCL_LTN" / "outputs" / "NTC_BCL_PAIRED_SEED43_44_20261202"
V23_P2_OUT = MAIN_REPO / ".worktrees" / "v23_phase2" / "BCL_LTN" / "outputs" / "V23_PHASE2_SEED44_20261202"

ALL_RUNS: Dict[str, Dict[int, Path]] = {
    "v2.1": {
        42: MAIN_REPO / "BCL_LTN" / "outputs" / "NTC_BCL_V21_ESTIMATOR_ONLY_cifar100n_real_seed42_20261201",
        43: V21_PAIRED / "seed43" / "estimator_only",
        44: V21_PAIRED / "seed44" / "estimator_only",
    },
    "v2.2": {
        42: V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed42_20261202",
        43: V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed43_20261202",
        44: V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed44_20261202",
    },
    "G1": {
        42: OUT_ROOT / "G1_R1_SEED42",
        43: OUT_ROOT / "G1_R1_SEED43",
        44: V23_P2_OUT / "G1_v23_r1_cifar100n_real_seed44",
    },
    "G2": {
        42: OUT_ROOT / "G2_R2_SEED42",
        43: OUT_ROOT / "G2_R2_SEED43",
        44: V23_P2_OUT / "G2_v23_r2_cifar100n_real_seed44",
    },
}


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _compute_role_mech(
    pred: np.ndarray, obs: np.ndarray, clean: np.ndarray, is_noisy: np.ndarray
) -> Dict[str, Any]:
    is_clean = ~is_noisy
    clean_kept = np.bincount(clean[is_clean], minlength=100)
    few_le5_cls = [c for c in range(70, 100) if int(clean_kept[c]) <= 5]
    low_m = np.isin(clean, few_le5_cls)
    hi_m = np.isin(clean, [c for c in range(70, 100) if int(clean_kept[c]) > 5])

    def rate(mask: np.ndarray, target: np.ndarray) -> float | None:
        return float((pred[mask] == target[mask]).mean() * 100.0) if int(mask.sum()) > 0 else None

    rec_all, rec_many, rec_med, rec_few = [], [], [], []
    per_class = {}
    for c in range(100):
        m_cln = is_clean & (clean == c)
        m_obs_nsy = is_noisy & (obs == c)
        m_tru_nsy = is_noisy & (clean == c)
        r_rec = rate(m_tru_nsy, clean)
        if r_rec is not None:
            rec_all.append(r_rec)
            if c < 35:
                rec_many.append(r_rec)
            elif c < 70:
                rec_med.append(r_rec)
            else:
                rec_few.append(r_rec)
        if c in (55, 75, 81, 85, 86, 89, 96):
            per_class[str(c)] = {
                "clean_acc": rate(m_cln, clean),
                "mem_obs": rate(m_obs_nsy, obs),
                "noisy_rec": r_rec,
                "n_clean": int(m_cln.sum()),
                "n_noisy_obs": int(m_obs_nsy.sum()),
                "n_noisy_true": int(m_tru_nsy.sum()),
            }

    mfew = is_noisy & (clean >= 70)
    return {
        "clean_overall": rate(is_clean, clean),
        "clean_many": rate(is_clean & (clean < 35), clean),
        "clean_med": rate(is_clean & (clean >= 35) & (clean < 70), clean),
        "clean_few": rate(is_clean & (clean >= 70), clean),
        "clean_few_le5": rate(is_clean & low_m, clean),
        "clean_few_gt5": rate(is_clean & hi_m, clean),
        "mem_overall": rate(is_noisy, obs),
        "mem_obs_few": rate(is_noisy & (obs >= 70), obs),
        "mem_clean_few": rate(is_noisy & (clean >= 70), obs),
        "noisy_rec_macro": float(np.mean(rec_all)),
        "noisy_rec_macro_many": float(np.mean(rec_many)),
        "noisy_rec_macro_med": float(np.mean(rec_med)),
        "noisy_rec_macro_few": float(np.mean(rec_few)),
        "noisy_rec_macro_few_classes": len(rec_few),
        "noisy_rec_micro": rate(is_noisy, clean),
        "noisy_rec_micro_n": int(is_noisy.sum()),
        "noisy_rec_micro_few": rate(mfew, clean),
        "noisy_rec_micro_few_correct": int((pred[mfew] == clean[mfew]).sum()),
        "noisy_rec_micro_few_n": int(mfew.sum()),
        "critical_classes": per_class,
    }


@torch.inference_mode()
def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    obs = np.load(STAGE1_REAL / "observed_labels.npy")
    clean = np.load(STAGE1_REAL / "truth" / "clean_labels.npy")
    is_noisy = np.load(STAGE1_REAL / "truth" / "is_noisy.npy").astype(bool)
    is_clean = ~is_noisy
    clean_kept = np.bincount(clean[is_clean], minlength=100)
    few_le5_ids = [int(c) for c in range(70, 100) if int(clean_kept[c]) <= 5]

    payload: Dict[str, Any] = {
        "few_clean_kept_le5_class_ids": few_le5_ids,
        "critical_class_metadata": {
            str(c): {
                "group": "Many" if c < 35 else ("Medium" if c < 70 else "Few"),
                "clean_kept": int(clean_kept[c]),
                "noisy_obs_count": int((is_noisy & (obs == c)).sum()),
                "noisy_true_count": int((is_noisy & (clean == c)).sum()),
            }
            for c in (55, 75, 81, 85, 86, 89, 96)
        },
        "runs": {},
    }

    for arm, seed_map in ALL_RUNS.items():
        payload["runs"][arm] = {}
        for seed, run_dir in seed_map.items():
            z = np.load(run_dir / "train_predictions" / "epoch_200.npz")
            idx_arr = np.ascontiguousarray(z["original_train_index"].astype(np.int64))
            idx_arr_sha = hashlib.sha256(idx_arr.tobytes()).hexdigest()
            ckpt = torch.load(run_dir / "checkpoints" / "epoch_200.pth", map_location="cpu", weights_only=False)
            ema_w = ckpt["ema_model_state"]["classifier.weight"].float().norm(dim=1).tolist()
            stu_w = ckpt["model_state"]["classifier.weight"].float().norm(dim=1).tolist()
            payload["runs"][arm][str(seed)] = {
                "indices_array_sha256": idx_arr_sha,
                "ema_teacher": _compute_role_mech(z["ema_predicted_class"], obs, clean, is_noisy),
                "student": _compute_role_mech(z["student_predicted_class"], obs, clean, is_noisy),
                "critical_w_norm": {
                    str(c): {"ema": float(ema_w[c]), "student": float(stu_w[c])}
                    for c in (55, 75, 81, 85, 86, 89, 96)
                },
            }

    out_path = OUT_ROOT / "posthoc_mechanism_diag.json"
    out_path.write_text(
        json.dumps(_sanitize(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved posthoc mechanism diagnostics to {out_path}")


if __name__ == "__main__":
    main()
