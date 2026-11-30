"""Late-Stage Sample Reliability diagnostics on frozen v2.1 checkpoints (G3, G3-E, G4).

Strict two-stage anti-leakage design:
- Stage A (truth & TEST locked): loads only CIFAR-100 TRAIN pixels, fixed IF=100 indices,
  observed labels/manifests, and saved checkpoints; verifies external run_summary.json
  checkpoint/state SHA256s, deterministic FP32 cuDNN execution, pre/post model state SHA256
  invariance, and agreement with frozen train_predictions; saves local-only logits + sealed
  receipt while truth_opens == 0 and official_test_opens == 0.
- Stage B (offline truth audit, unlocked only after Stage A receipt seals): loads sealed
  TRAIN clean_labels.npy & is_noisy.npy under RegimeTruthGate to run Diagnostics A, B, C:
    A. Wrong-Label Confidence Evolution (p_obs, m_obs)
    B. Teacher-Student Resonance (Neither / Student-only / Teacher-only / Both & transitions)
    C. Class-Conditional Memorization (R_c + 3x3 True-Group -> Observed-Group flow)
  Official CIFAR-100 TEST is NEVER opened.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from BCL_AUDIT.cifar100lt.data import build_cifar_transforms
from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_AUDIT.cifar100lt.train import file_sha256, state_dict_sha256
from BCL_LTN.audit_epoch160_margin_reliability import (
    EvalOnlyTrainDataset,
    load_cifar100_train_pixels_only,
)
from BCL_LTN.audit_v2_exact_estimator_alignment import (
    average_ranks,
    spearman_rank_correlation,
)
from BCL_LTN.extract_v2_train_logits import EXPECTED_INDICES_SHA256, EXPECTED_TRAIN_SHA256
from BCL_LTN.make_noisy_lt import group_class_ids
from BCL_LTN.train_noisy_bcl import OfficialTestAudit, json_dump, safe_torch_load
from BCL_LTN.train_ntc_bcl_v2 import (
    BATCH_SIZE,
    DEFAULT_DATA_ROOT,
    DEFAULT_INDICES,
    DEFAULT_STAGE1_DATA_ROOT,
    K,
    N,
    RegimeTruthGate,
    checked_file,
    read_json,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_LATE_STAGE_RELIABILITY_20261129"

DEFAULT_TARGETS: Tuple[Tuple[str, str, Path, Tuple[int, ...]], ...] = (
    (
        "cifar100n_real",
        "G3",
        ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3_cifar100n_real_seed42_20261127",
        (100, 160, 180, 200),
    ),
    (
        "cifar100n_real",
        "G3-E",
        ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3E_cifar100n_real_seed42_20261129",
        (100, 160, 180, 200),
    ),
    (
        "cifar100n_real",
        "G4",
        ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G4_cifar100n_real_seed42_20261129",
        (100, 160, 180, 200),
    ),
    (
        "sym04",
        "G3-E",
        ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3E_sym04_seed42_20261129",
        (160, 180, 200),
    ),
)

RESONANCE_BUCKETS = ("Neither", "Student_only", "Teacher_only", "Both")
GROUP_ORDER = ("Overall", "Many", "Medium", "Few")


def configure_deterministic_eval(device: torch.device) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for Stage A extraction but unavailable")
        torch.cuda.init()
        torch.cuda.set_device(device)


@torch.inference_mode()
def extract_state_logits(
    *,
    state_dict: Dict[str, torch.Tensor],
    dataset: EvalOnlyTrainDataset,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
) -> Tuple[np.ndarray, str]:
    """Run deterministic FP32 eval pass and assert exact pre/post model state SHA256 invariance."""
    model = BCLCIFARModel()
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    before_sha = state_dict_sha256(model.state_dict())

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    n_samples = len(dataset)
    logits = np.empty((n_samples, K), dtype=np.float32)
    seen = np.zeros(n_samples, dtype=np.bool_)
    for images, positions in loader:
        pos = positions.numpy()
        if seen[pos].any():
            raise RuntimeError("Duplicate TRAIN position encountered during extraction")
        _, out, _, _ = model(images.to(device, non_blocking=True), compute_contrastive=False)
        if out.shape != (len(pos), K) or not bool(torch.isfinite(out).all()):
            raise RuntimeError("Invalid or non-finite TRAIN logits during extraction")
        logits[pos] = out.float().cpu().numpy()
        seen[pos] = True
    if not seen.all():
        raise RuntimeError("Extraction missed TRAIN positions")

    after_sha = state_dict_sha256(model.state_dict())
    if after_sha != before_sha:
        raise RuntimeError(f"Model state mutated during inference: {before_sha} != {after_sha}")
    return logits, after_sha


def stage_a_extract_all(
    *,
    targets: Sequence[Tuple[str, str, Path, Tuple[int, ...]]],
    out_root: Path,
    data_root: Path,
    stage1_data_root: Path,
    indices_file: Path,
    device: torch.device,
    truth_gates: Dict[str, RegimeTruthGate],
    test_gate: OfficialTestAudit,
) -> Dict[str, object]:
    """Stage A: truth-locked extraction of Student & EMA logits with SHA256 verification."""
    logits_dir = out_root / "stage_a_logits"
    receipt_path = out_root / "stage_a_extraction_receipt.json"
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite Stage A receipt: {receipt_path}")

    train_file = data_root / "cifar-100-python" / "train"
    checked_file(indices_file, EXPECTED_INDICES_SHA256)
    checked_file(train_file, EXPECTED_TRAIN_SHA256)
    indices = np.load(indices_file, allow_pickle=False)
    if (
        indices.shape != (N,)
        or indices.dtype != np.int64
        or np.unique(indices).size != N
        or np.any((indices < 0) | (indices >= 50_000))
    ):
        raise RuntimeError("Invalid fixed IF=100 TRAIN indices")

    pixels = load_cifar100_train_pixels_only(data_root)
    eval_transform = build_cifar_transforms()[2]
    dataset = EvalOnlyTrainDataset(pixels, indices, eval_transform)
    configure_deterministic_eval(device)

    observed_by_regime: Dict[str, np.ndarray] = {}
    for regime in sorted({t[0] for t in targets}):
        manifest = read_json(stage1_data_root / regime / "manifest.json")
        obs_name = str(manifest.get("observed_labels_file", "observed_labels.npy"))
        obs_path = stage1_data_root / regime / obs_name
        checked_file(obs_path, str(manifest["observed_labels_sha256"]))
        obs = np.load(obs_path, allow_pickle=False)
        if obs.shape != (N,) or obs.dtype != np.int64:
            raise RuntimeError(f"Invalid observed labels shape in {obs_path}")
        observed_by_regime[regime] = obs

    logits_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, object]] = []
    for regime, variant, run_dir, epochs in targets:
        summary = read_json(run_dir / "run_summary.json")
        ckpt_by_epoch = {int(c["epoch"]): c for c in summary["checkpoints"]}
        for ep in epochs:
            if ep not in ckpt_by_epoch:
                raise KeyError(f"Epoch {ep} checkpoint missing in {run_dir / 'run_summary.json'}")
            expected_entry = ckpt_by_epoch[ep]
            ckpt_path = run_dir / "checkpoints" / f"epoch_{ep:03d}.pth"
            actual_ckpt_sha = file_sha256(ckpt_path)
            if actual_ckpt_sha != expected_entry["sha256"]:
                raise RuntimeError(
                    f"Checkpoint SHA256 mismatch vs run_summary.json for {ckpt_path}: "
                    f"{actual_ckpt_sha} != {expected_entry['sha256']}"
                )

            ckpt = safe_torch_load(ckpt_path, torch.device("cpu"))
            s_state = ckpt["model_state"]
            e_state = ckpt["ema_model_state"]
            if state_dict_sha256(s_state) != expected_entry["model_state_sha256"]:
                raise RuntimeError(f"Student state SHA mismatch in {ckpt_path}")
            if state_dict_sha256(e_state) != expected_entry["ema_state_sha256"]:
                raise RuntimeError(f"EMA state SHA mismatch in {ckpt_path}")

            s_logits, s_sha = extract_state_logits(state_dict=s_state, dataset=dataset, device=device)
            e_logits, e_sha = extract_state_logits(state_dict=e_state, dataset=dataset, device=device)
            if s_sha != expected_entry["model_state_sha256"] or e_sha != expected_entry["ema_state_sha256"]:
                raise RuntimeError("Post-inference SHA mismatch against run_summary.json")

            # Verify exact top-1 agreement against frozen train_predictions saved during training.
            frozen_pred_path = run_dir / "train_predictions" / f"epoch_{ep:03d}.npz"
            frozen_match = None
            if frozen_pred_path.is_file():
                with np.load(frozen_pred_path, allow_pickle=False) as fp:
                    s_match = bool(np.array_equal(s_logits.argmax(axis=1), fp["student_predicted_class"]))
                    e_match = bool(np.array_equal(e_logits.argmax(axis=1), fp["ema_predicted_class"]))
                    if not (s_match and e_match):
                        raise RuntimeError(
                            f"Extracted logits argmax diverges from frozen train_predictions for {regime} {variant} Ep{ep}"
                        )
                    frozen_match = True

            slug = variant.lower().replace("-", "")
            npz_path = logits_dir / f"{regime}_{slug}_ep{ep:03d}.npz"
            with npz_path.open("xb") as sf:
                np.savez_compressed(
                    sf,
                    indices=indices,
                    observed_labels=observed_by_regime[regime],
                    student_logits=s_logits,
                    ema_logits=e_logits,
                )
            records.append({
                "regime": regime,
                "variant": variant,
                "epoch": ep,
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": actual_ckpt_sha,
                "student_state_sha256": s_sha,
                "ema_state_sha256": e_sha,
                "logits_npz_path": str(npz_path),
                "logits_npz_sha256": file_sha256(npz_path),
                "frozen_predictions_exact_match": frozen_match,
                "model_state_unchanged": True,
            })

    truth_opens = sum(g.opens for g in truth_gates.values())
    truth_denied = sum(g.denied for g in truth_gates.values())
    if truth_opens != 0 or truth_denied != 0 or test_gate.opens != 0 or test_gate.denied != 0:
        raise RuntimeError(
            f"Leakage gate violated during Stage A: truth=({truth_opens},{truth_denied}), "
            f"test=({test_gate.opens},{test_gate.denied})"
        )

    receipt = {
        "stage_a_sealed": True,
        "truth_opens": truth_opens,
        "truth_denied": truth_denied,
        "official_test_opens": test_gate.opens,
        "official_test_denied": test_gate.denied,
        "indices_sha256": EXPECTED_INDICES_SHA256,
        "train_source_sha256": EXPECTED_TRAIN_SHA256,
        "device": str(device),
        "extractions": records,
    }
    json_dump(receipt_path, receipt)
    return receipt


def compute_target_probs_and_margin(
    logits: np.ndarray,
    target_labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (P(target | x), z_target - max_{k != target} z_k, top1_pred) in float64."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(target_labels, dtype=np.int64)
    if z.ndim != 2 or y.shape != (z.shape[0],):
        raise ValueError("Mismatched logits and target_labels shapes")
    z_shift = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z_shift)
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)

    rows = np.arange(z.shape[0])
    p_target = probs[rows, y]
    z_other = z.copy()
    z_other[rows, y] = -np.inf
    m_target = z[rows, y] - z_other.max(axis=1)
    pred = z.argmax(axis=1).astype(np.int64)
    return p_target, m_target, pred


def summarize_distribution(p_vals: np.ndarray, m_vals: np.ndarray, mask: np.ndarray) -> Dict[str, object]:
    sub_p = p_vals[mask]
    sub_m = m_vals[mask]
    cnt = int(mask.sum())
    if cnt == 0:
        return {"count": 0}
    return {
        "count": cnt,
        "p_mean": float(sub_p.mean()),
        "p_median": float(np.median(sub_p)),
        "p_q75": float(np.quantile(sub_p, 0.75)),
        "p_q90": float(np.quantile(sub_p, 0.90)),
        "m_mean": float(sub_m.mean()),
        "m_median": float(np.median(sub_m)),
        "m_q75": float(np.quantile(sub_m, 0.75)),
        "m_q90": float(np.quantile(sub_m, 0.90)),
        "pct_m_pos": float(100.0 * np.mean(sub_m > 0.0)),
        "pct_p_ge_0_5": float(100.0 * np.mean(sub_p >= 0.5)),
        "pct_p_ge_0_8": float(100.0 * np.mean(sub_p >= 0.8)),
        "pct_p_ge_0_9": float(100.0 * np.mean(sub_p >= 0.9)),
    }


def classify_resonance_buckets(m_s: np.ndarray, m_t: np.ndarray) -> np.ndarray:
    """Return integer codes 0=Neither, 1=Student_only, 2=Teacher_only, 3=Both."""
    ms = np.asarray(m_s, dtype=bool)
    mt = np.asarray(m_t, dtype=bool)
    return (ms.astype(np.int64) + 2 * mt.astype(np.int64))


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    dx = x - x.mean()
    dy = y - y.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    return float(np.sum(dx * dy) / denom) if denom > 1e-15 else 0.0


def compute_resonance_summary(
    *,
    pred_s: np.ndarray,
    pred_t: np.ndarray,
    p_obs_s: np.ndarray,
    p_obs_t: np.ndarray,
    m_obs_s: np.ndarray,
    m_obs_t: np.ndarray,
    noisy_mask: np.ndarray,
    clean_labels: np.ndarray,
    observed_labels: np.ndarray,
    groups: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, object]]:
    ms = (pred_s == observed_labels)
    mt = (pred_t == observed_labels)
    codes = classify_resonance_buckets(ms, mt)
    out: Dict[str, Dict[str, object]] = {}
    for gname in GROUP_ORDER:
        gmask = noisy_mask if gname == "Overall" else (noisy_mask & np.isin(clean_labels, groups[gname]))
        n_tot = int(gmask.sum())
        row: Dict[str, object] = {"noisy_count": n_tot}
        if n_tot > 0:
            for code, bname in enumerate(RESONANCE_BUCKETS):
                bmask = gmask & (codes == code)
                cnt = int(bmask.sum())
                row[f"{bname}_count"] = cnt
                row[f"{bname}_pct"] = float(100.0 * cnt / n_tot)
            both_mask = gmask & (codes == 3)
            neither_mask = gmask & (codes == 0)
            row["student_p_obs_mean"] = float(p_obs_s[gmask].mean())
            row["ema_p_obs_mean"] = float(p_obs_t[gmask].mean())
            row["both_student_p_obs_mean"] = float(p_obs_s[both_mask].mean()) if both_mask.any() else None
            row["both_ema_p_obs_mean"] = float(p_obs_t[both_mask].mean()) if both_mask.any() else None
            row["neither_student_p_obs_mean"] = float(p_obs_s[neither_mask].mean()) if neither_mask.any() else None
            row["neither_ema_p_obs_mean"] = float(p_obs_t[neither_mask].mean()) if neither_mask.any() else None
            row["p_obs_corr_student_ema"] = _safe_pearson(p_obs_s[gmask], p_obs_t[gmask])
            row["m_obs_corr_student_ema"] = _safe_pearson(m_obs_s[gmask], m_obs_t[gmask])
        out[gname] = row
    return out


def compute_resonance_transition_matrix(
    *,
    codes_a: np.ndarray,
    codes_b: np.ndarray,
    noisy_mask: np.ndarray,
    clean_labels: np.ndarray,
    groups: Dict[str, np.ndarray],
) -> Dict[str, List[Dict[str, object]]]:
    """Compute exact 4x4 transition counts from epoch A to epoch B per true source group."""
    res: Dict[str, List[Dict[str, object]]] = {}
    for gname in GROUP_ORDER:
        gmask = noisy_mask if gname == "Overall" else (noisy_mask & np.isin(clean_labels, groups[gname]))
        rows = []
        for ca, na in enumerate(RESONANCE_BUCKETS):
            from_mask = gmask & (codes_a == ca)
            from_cnt = int(from_mask.sum())
            entry: Dict[str, object] = {"from_state": na, "from_count": from_cnt}
            for cb, nb in enumerate(RESONANCE_BUCKETS):
                to_cnt = int((from_mask & (codes_b == cb)).sum())
                entry[f"to_{nb}_count"] = to_cnt
                entry[f"to_{nb}_pct_of_from"] = float(100.0 * to_cnt / from_cnt) if from_cnt > 0 else 0.0
            rows.append(entry)
        res[gname] = rows
    return res


def compute_class_and_flow_memorization(
    *,
    pred_s: np.ndarray,
    pred_t: np.ndarray,
    clean_labels: np.ndarray,
    observed_labels: np.ndarray,
    noisy_mask: np.ndarray,
    clean_counts: np.ndarray,
    observed_counts: np.ndarray,
    groups: Dict[str, np.ndarray],
    num_classes: int = K,
) -> Dict[str, object]:
    """Compute per-class R_c, concentration metrics, and 3x3 True-Group -> Observed-Group flow."""
    class_to_group = {}
    for gname in ("Many", "Medium", "Few"):
        for cid in groups[gname]:
            class_to_group[int(cid)] = gname

    mem_s = noisy_mask & (pred_s == observed_labels)
    mem_t = noisy_mask & (pred_t == observed_labels)

    per_class: List[Dict[str, object]] = []
    for c in range(num_classes):
        cm = noisy_mask & (clean_labels == c)
        n_noisy = int(cm.sum())
        ms_c = int((cm & mem_s).sum())
        mt_c = int((cm & mem_t).sum())
        mb_c = int((cm & mem_s & mem_t).sum())
        per_class.append({
            "class_id": c,
            "true_group": class_to_group[c],
            "clean_count": int(clean_counts[c]),
            "observed_count": int(observed_counts[c]),
            "noisy_source_count": n_noisy,
            "student_mem_count": ms_c,
            "ema_mem_count": mt_c,
            "both_mem_count": mb_c,
            "student_R_c_pct": float(100.0 * ms_c / n_noisy) if n_noisy > 0 else None,
            "ema_R_c_pct": float(100.0 * mt_c / n_noisy) if n_noisy > 0 else None,
        })

    valid = [r for r in per_class if r["noisy_source_count"] > 0]
    r_s = np.asarray([r["student_R_c_pct"] for r in valid], dtype=np.float64)
    r_t = np.asarray([r["ema_R_c_pct"] for r in valid], dtype=np.float64)
    cc_v = np.asarray([r["clean_count"] for r in valid], dtype=np.float64)
    oc_v = np.asarray([r["observed_count"] for r in valid], dtype=np.float64)
    mc_s = np.asarray([r["student_mem_count"] for r in valid], dtype=np.float64)

    # Top-10 class share of all Student wrong-label memorizations & class R_c concentration
    tot_mem_s = float(mc_s.sum())
    top10_mem_share = (
        float(100.0 * np.sort(mc_s)[-10:].sum() / tot_mem_s) if tot_mem_s > 0 else 0.0
    )
    concentration = {
        "valid_classes": len(valid),
        "student_R_c_min": float(r_s.min()),
        "student_R_c_median": float(np.median(r_s)),
        "student_R_c_mean": float(r_s.mean()),
        "student_R_c_max": float(r_s.max()),
        "student_R_c_std": float(r_s.std(ddof=0)),
        "ema_R_c_mean": float(r_t.mean()),
        "ema_R_c_std": float(r_t.std(ddof=0)),
        "top10_classes_share_of_student_mem_pct": top10_mem_share,
        "spearman_student_R_c_vs_clean_count": spearman_rank_correlation(r_s, cc_v) if len(valid) >= 2 else 0.0,
        "spearman_student_R_c_vs_observed_count": spearman_rank_correlation(r_s, oc_v) if len(valid) >= 2 else 0.0,
    }

    # 3x3 True Source Group -> Observed Target Group flow (using canonical LT group of each class ID)
    flow_3x3: List[Dict[str, object]] = []
    obs_group_arr = np.asarray([class_to_group[int(lbl)] for lbl in observed_labels])
    clean_group_arr = np.asarray([class_to_group[int(lbl)] for lbl in clean_labels])
    for src_g in ("Many", "Medium", "Few"):
        for dst_g in ("Many", "Medium", "Few"):
            cell = noisy_mask & (clean_group_arr == src_g) & (obs_group_arr == dst_g)
            cnt = int(cell.sum())
            sc = int((cell & mem_s).sum())
            ec = int((cell & mem_t).sum())
            bc = int((cell & mem_s & mem_t).sum())
            flow_3x3.append({
                "true_group": src_g,
                "observed_group": dst_g,
                "noisy_count": cnt,
                "student_mem_count": sc,
                "ema_mem_count": ec,
                "both_mem_count": bc,
                "student_mem_pct": float(100.0 * sc / cnt) if cnt > 0 else None,
                "ema_mem_pct": float(100.0 * ec / cnt) if cnt > 0 else None,
            })

    # Also compute R_c grouped strictly by OBSERVED destination group vs TRUE source group
    obs_group_mem = {}
    for gname in ("Many", "Medium", "Few"):
        om = noisy_mask & (obs_group_arr == gname)
        cnt = int(om.sum())
        obs_group_mem[gname] = {
            "noisy_count": cnt,
            "student_mem_pct": float(100.0 * (om & mem_s).sum() / cnt) if cnt > 0 else None,
            "ema_mem_pct": float(100.0 * (om & mem_t).sum() / cnt) if cnt > 0 else None,
        }

    return {
        "per_class": per_class,
        "concentration": concentration,
        "flow_3x3": flow_3x3,
        "observed_destination_group_mem": obs_group_mem,
    }


def load_regime_truth_for_stage_b(
    regime: str,
    stage1_data_root: Path,
    truth_gate: RegimeTruthGate,
    expected_indices: np.ndarray,
    expected_observed: np.ndarray,
) -> Dict[str, object]:
    """Load clean_labels & is_noisy strictly inside truth_gate.offline_only()."""
    truth_dir = stage1_data_root / regime / "truth"
    with truth_gate.offline_only():
        t_manifest = read_json(truth_dir / "truth_manifest.json")
        clean_path = truth_dir / "clean_labels.npy"
        noisy_path = truth_dir / "is_noisy.npy"
        checked_file(clean_path, str(t_manifest["clean_labels_sha256"]))
        checked_file(noisy_path, str(t_manifest["is_noisy_sha256"]))
        clean = np.load(clean_path, allow_pickle=False)
        is_noisy = np.load(noisy_path, allow_pickle=False)

    if (
        clean.shape != expected_observed.shape
        or is_noisy.shape != expected_observed.shape
        or not np.array_equal(is_noisy, clean != expected_observed)
    ):
        raise RuntimeError(f"Truth alignment mismatch for {regime}")
    clean_counts = np.bincount(clean, minlength=K)
    obs_counts = np.bincount(expected_observed, minlength=K)
    groups = group_class_ids(clean_counts)
    return {
        "clean_labels": clean,
        "is_noisy": is_noisy,
        "clean_counts": clean_counts,
        "observed_counts": obs_counts,
        "groups": groups,
        "realized_noise_rate": float(t_manifest["realized_noise_rate"]),
    }


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def load_sealed_stage_a_receipt(out_root: Path) -> Dict[str, object]:
    """Load and integrity-check an already-sealed Stage A logits receipt."""
    receipt_path = out_root / "stage_a_extraction_receipt.json"
    receipt = read_json(receipt_path)
    if not receipt.get("stage_a_sealed"):
        raise RuntimeError(f"Stage A receipt is not sealed: {receipt_path}")
    if (
        int(receipt.get("truth_opens", -1)) != 0
        or int(receipt.get("truth_denied", -1)) != 0
        or int(receipt.get("official_test_opens", -1)) != 0
        or int(receipt.get("official_test_denied", -1)) != 0
    ):
        raise RuntimeError(f"Stage A receipt has non-zero leak audit counts: {receipt_path}")
    for rec in receipt["extractions"]:
        checked_file(Path(rec["logits_npz_path"]), str(rec["logits_npz_sha256"]))
    return receipt


def binary_auroc(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    """Tie-aware AUROC P(score_pos > score_neg) + 0.5*P(tie)."""
    y = np.asarray(pos_mask, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = average_ranks(s)
    rank_sum_pos = float(ranks[y].sum())
    return float((rank_sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg))


def compute_probs_entropy_and_em_clean_posterior(
    logits: np.ndarray,
    observed_labels: np.ndarray,
    prior: np.ndarray,
    transition: np.ndarray,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Compute softmax probs, entropy, and Forward-Correction Bayes clean posterior P(y=y_tilde|x,y_tilde)."""
    z = np.asarray(logits, dtype=np.float64)
    y_obs = np.asarray(observed_labels, dtype=np.int64)
    pi = np.asarray(prior, dtype=np.float64)
    t = np.asarray(transition, dtype=np.float64)
    z_shift = z - z.max(axis=1, keepdims=True)
    probs = np.exp(z_shift)
    probs /= probs.sum(axis=1, keepdims=True)
    entropy = -(probs * np.log(np.clip(probs, eps, None))).sum(axis=1)

    z_adj = z + np.log(np.clip(pi, eps, None))[None, :]
    z_adj_shift = z_adj - z_adj.max(axis=1, keepdims=True)
    p_clean = np.exp(z_adj_shift)
    p_clean /= p_clean.sum(axis=1, keepdims=True)

    # Numerator: P_clean(y_obs | x) * T[y_obs, y_obs]; Denominator: sum_c P_clean(c | x) * T[c, y_obs]
    t_col = t[:, y_obs].T
    joint = p_clean * t_col
    denom = np.clip(joint.sum(axis=1), eps, None)
    rows = np.arange(z.shape[0])
    r_bayes_clean = np.clip(joint[rows, y_obs] / denom, 0.0, 1.0)
    fc_loss = -np.log(denom)
    return {
        "probs": probs,
        "entropy": entropy,
        "max_prob": probs.max(axis=1),
        "r_bayes_clean": r_bayes_clean,
        "fc_loss": fc_loss,
    }


def compute_clean_vs_noisy_preaudit(
    *,
    regime: str,
    variant: str,
    epoch: int,
    s_logits: np.ndarray,
    e_logits: np.ndarray,
    observed: np.ndarray,
    clean: np.ndarray,
    noisy: np.ndarray,
    groups: Dict[str, np.ndarray],
    em_prior: Optional[np.ndarray],
    em_transition: Optional[np.ndarray],
    alt_cls_s_prev: Optional[np.ndarray],
    codes_next: Optional[np.ndarray],
    pred_s_next: Optional[np.ndarray],
) -> Dict[str, object]:
    """Audit Clean vs Noisy Teacher_only enrichment, signal AUROC, and Few->Medium coverage."""
    ps, ms, pred_s = compute_target_probs_and_margin(s_logits, observed)
    pt, mt, pred_t = compute_target_probs_and_margin(e_logits, observed)
    codes = classify_resonance_buckets(pred_s == observed, pred_t == observed)

    zs = np.asarray(s_logits, dtype=np.float64)
    zs_p = np.exp(zs - zs.max(axis=1, keepdims=True))
    zs_p /= zs_p.sum(axis=1, keepdims=True)
    ent_s = -(zs_p * np.log(np.clip(zs_p, 1e-12, None))).sum(axis=1)
    max_ps = zs_p.max(axis=1)
    rows_idx = np.arange(len(observed))
    zs_alt = zs_p.copy()
    zs_alt[rows_idx, observed] = -1.0
    alt_cls_s = zs_alt.argmax(axis=1)

    zt = np.asarray(e_logits, dtype=np.float64)
    zt_p = np.exp(zt - zt.max(axis=1, keepdims=True))
    zt_p /= zt_p.sum(axis=1, keepdims=True)
    ent_t = -(zt_p * np.log(np.clip(zt_p, 1e-12, None))).sum(axis=1)
    max_pt = zt_p.max(axis=1)
    zt_alt = zt_p.copy()
    zt_alt[rows_idx, observed] = -1.0
    max_alt_pt = zt_alt.max(axis=1)

    r_bayes_clean = None
    fc_loss_t = None
    if em_prior is not None and em_transition is not None:
        em_stats = compute_probs_entropy_and_em_clean_posterior(
            e_logits, observed, em_prior, em_transition
        )
        r_bayes_clean = em_stats["r_bayes_clean"]
        fc_loss_t = em_stats["fc_loss"]

    clean_mask = ~noisy
    total_n = len(observed)
    base_noisy_pct = float(100.0 * noisy.sum() / max(1, total_n))

    # 1. Clean vs Noisy bucket & Teacher_only summary
    bucket_rows: List[Dict[str, object]] = []
    for subset_name, mask in (("Clean", clean_mask), ("Noisy", noisy)):
        n_sub = int(mask.sum())
        to_mask = mask & (codes == 2)
        n_to = int(to_mask.sum())
        row: Dict[str, object] = {
            "regime": regime,
            "variant": variant,
            "epoch": epoch,
            "subset": subset_name,
            "subset_count": n_sub,
        }
        for code, bname in enumerate(RESONANCE_BUCKETS):
            cnt = int((mask & (codes == code)).sum())
            row[f"{bname}_count"] = cnt
            row[f"{bname}_pct"] = float(100.0 * cnt / max(1, n_sub))
        if n_to > 0:
            row["to_pt_mean"] = float(pt[to_mask].mean())
            row["to_mt_mean"] = float(mt[to_mask].mean())
            row["to_ps_mean"] = float(ps[to_mask].mean())
            row["to_ms_mean"] = float(ms[to_mask].mean())
            row["to_ent_s_mean"] = float(ent_s[to_mask].mean())
            row["to_ent_t_mean"] = float(ent_t[to_mask].mean())
            if codes_next is not None:
                n_both_next = int((to_mask & (codes_next == 3)).sum())
                n_neith_next = int((to_mask & (codes_next == 0)).sum())
                row["to_next_both_count"] = n_both_next
                row["to_next_both_pct"] = float(100.0 * n_both_next / n_to)
                row["to_next_neither_pct"] = float(100.0 * n_neith_next / n_to)
            if alt_cls_s_prev is not None:
                same_cnt = int((to_mask & (alt_cls_s == alt_cls_s_prev)).sum())
                row["to_alt_cls_stable_pct"] = float(100.0 * same_cnt / n_to)
        bucket_rows.append(row)

    # 2. Few -> Medium risk coverage across buckets
    class_to_group = {}
    for gname in ("Many", "Medium", "Few"):
        for cid in groups[gname]:
            class_to_group[int(cid)] = gname
    obs_grp = np.asarray([class_to_group[int(y)] for y in observed])
    cln_grp = np.asarray([class_to_group[int(y)] for y in clean])
    fm_mask = noisy & (cln_grp == "Few") & (obs_grp == "Medium")
    fm_coverage = {
        "few_to_medium_noisy_count": int(fm_mask.sum()),
        "epoch_buckets": {bname: int((fm_mask & (codes == code)).sum()) for code, bname in enumerate(RESONANCE_BUCKETS)},
        "next_epoch_buckets": (
            {bname: int((fm_mask & (codes_next == code)).sum()) for code, bname in enumerate(RESONANCE_BUCKETS)}
            if codes_next is not None
            else None
        ),
    }

    # 3. Signal enrichment table
    mem_next_new = (
        (noisy & (pred_s != observed) & (pred_s_next == observed))
        if pred_s_next is not None
        else np.zeros_like(noisy, dtype=bool)
    )
    mem_next_all = (
        (noisy & (pred_s_next == observed))
        if pred_s_next is not None
        else np.zeros_like(noisy, dtype=bool)
    )
    gates: List[Tuple[str, np.ndarray]] = [
        ("all_Teacher_only", codes == 2),
        ("Teacher_only & pt >= 0.7", (codes == 2) & (pt >= 0.7)),
        ("Teacher_only & pt < 0.5", (codes == 2) & (pt < 0.5)),
        ("Teacher_only & max_ps>=0.6 & ms<-2", (codes == 2) & (max_ps >= 0.6) & (ms < -2.0)),
    ]
    if alt_cls_s_prev is not None:
        gates.append(("Teacher_only & stable_alt(100->160)", (codes == 2) & (alt_cls_s == alt_cls_s_prev)))
        gates.append(("Teacher_only & pt>=0.5 & stable_alt", (codes == 2) & (pt >= 0.5) & (alt_cls_s == alt_cls_s_prev)))
    gates.extend([
        ("Student_only", codes == 1),
        ("Both", codes == 3),
        ("Neither (all)", codes == 0),
        ("Neither & ps < 0.1", (codes == 0) & (ps < 0.1)),
        ("Neither & max_pt >= 0.7", (codes == 0) & (max_pt >= 0.7)),
    ])
    if r_bayes_clean is not None:
        gates.append(("EM_Bayes_clean_posterior < 0.5", r_bayes_clean < 0.5))
        gates.append(("EM_Bayes_clean_posterior < 0.2", r_bayes_clean < 0.2))

    enrichment_rows: List[Dict[str, object]] = []
    for label, gmask in gates:
        n_sel = int(gmask.sum())
        n_noisy = int((gmask & noisy).sum())
        n_clean = int((gmask & clean_mask).sum())
        noisy_share = float(100.0 * n_noisy / max(1, n_sel))
        enrichment_rows.append({
            "regime": regime,
            "variant": variant,
            "epoch": epoch,
            "signal_gate": label,
            "total_selected": n_sel,
            "noisy_selected": n_noisy,
            "clean_selected": n_clean,
            "noisy_precision_pct": noisy_share,
            "enrichment_vs_base": float(noisy_share / max(base_noisy_pct, 1e-12)),
            "noisy_recall_pct": float(100.0 * n_noisy / max(1, int(noisy.sum()))),
            "few_to_med_covered": int((gmask & fm_mask).sum()),
            "next_ep_all_noisy_mem_captured": int((gmask & mem_next_all).sum()) if pred_s_next is not None else None,
            "next_ep_new_noisy_mem_captured": int((gmask & mem_next_new).sum()) if pred_s_next is not None else None,
        })

    # 4. Continuous Clean-vs-Noisy AUROC scores
    auroc_scores: Dict[str, float] = {
        "1_minus_p_obs_T": binary_auroc(1.0 - pt, noisy),
        "1_minus_p_obs_S": binary_auroc(1.0 - ps, noisy),
        "non_obs_max_p_T_minus_p_obs_T": binary_auroc(max_alt_pt - pt, noisy),
        "entropy_T": binary_auroc(ent_t, noisy),
        "p_obs_T_minus_p_obs_S": binary_auroc(pt - ps, noisy),
    }
    if r_bayes_clean is not None and fc_loss_t is not None:
        auroc_scores["1_minus_em_bayes_clean_posterior_T"] = binary_auroc(1.0 - r_bayes_clean, noisy)
        auroc_scores["em_fc_loss_T"] = binary_auroc(fc_loss_t, noisy)

    to_all_mask = (codes == 2)
    auroc_inside_teacher_only: Dict[str, float] = {}
    if int((to_all_mask & noisy).sum()) > 0 and int((to_all_mask & clean_mask).sum()) > 0:
        to_noisy = noisy[to_all_mask]
        auroc_inside_teacher_only = {
            "1_minus_p_obs_T_inside_Teacher_only": binary_auroc((1.0 - pt)[to_all_mask], to_noisy),
            "entropy_T_inside_Teacher_only": binary_auroc(ent_t[to_all_mask], to_noisy),
        }
        if r_bayes_clean is not None:
            auroc_inside_teacher_only["1_minus_r_bayes_clean_inside_Teacher_only"] = binary_auroc(
                (1.0 - r_bayes_clean)[to_all_mask], to_noisy
            )

    return {
        "base_noisy_pct": base_noisy_pct,
        "clean_vs_noisy_buckets": bucket_rows,
        "few_to_medium_coverage": fm_coverage,
        "enrichment_rows": enrichment_rows,
        "auroc_clean_vs_noisy_overall": auroc_scores,
        "auroc_clean_vs_noisy_inside_teacher_only": auroc_inside_teacher_only,
    }


def run_stage_b_analysis(
    *,
    stage_a_receipt: Dict[str, object],
    out_root: Path,
    stage1_data_root: Path,
    truth_gates: Dict[str, RegimeTruthGate],
    test_gate: OfficialTestAudit,
) -> Dict[str, object]:
    if not stage_a_receipt.get("stage_a_sealed"):
        raise RuntimeError("Stage B requires sealed Stage A extraction receipt")
    if test_gate.opens != 0 or test_gate.denied != 0:
        raise RuntimeError("Official TEST gate must remain unopened")

    extractions = stage_a_receipt["extractions"]
    truth_cache: Dict[str, Dict[str, object]] = {}
    sample_cache: Dict[Tuple[str, str, int], Dict[str, object]] = {}

    diag_a_rows: List[Dict[str, object]] = []
    diag_b_rows: List[Dict[str, object]] = []
    diag_b_trans_rows: List[Dict[str, object]] = []
    diag_c_class_rows: List[Dict[str, object]] = []
    diag_c_flow_rows: List[Dict[str, object]] = []
    summary_tree: Dict[str, object] = {}

    for rec in extractions:
        regime = rec["regime"]
        variant = rec["variant"]
        epoch = int(rec["epoch"])
        npz_path = Path(rec["logits_npz_path"])
        checked_file(npz_path, rec["logits_npz_sha256"])

        with np.load(npz_path, allow_pickle=False) as z:
            indices = z["indices"].astype(np.int64)
            observed = z["observed_labels"].astype(np.int64)
            s_logits = z["student_logits"]
            e_logits = z["ema_logits"]

        if regime not in truth_cache:
            truth_cache[regime] = load_regime_truth_for_stage_b(
                regime, stage1_data_root, truth_gates[regime], indices, observed
            )
        tr = truth_cache[regime]
        clean = tr["clean_labels"]
        noisy = tr["is_noisy"]
        clean_mask = ~noisy
        groups = tr["groups"]

        p_obs_s, m_obs_s, pred_s = compute_target_probs_and_margin(s_logits, observed)
        p_obs_t, m_obs_t, pred_t = compute_target_probs_and_margin(e_logits, observed)
        p_cln_s, m_cln_s, _ = compute_target_probs_and_margin(s_logits, clean)
        p_cln_t, m_cln_t, _ = compute_target_probs_and_margin(e_logits, clean)

        ms = (pred_s == observed)
        mt = (pred_t == observed)
        codes = classify_resonance_buckets(ms, mt)
        s_alt_logits = np.asarray(s_logits, dtype=np.float64).copy()
        s_alt_logits[np.arange(len(observed)), observed] = -np.inf
        alt_cls_s = s_alt_logits.argmax(axis=1)
        sample_cache[(regime, variant, epoch)] = {
            "p_obs_s": p_obs_s, "m_obs_s": m_obs_s, "pred_s": pred_s, "mem_s": noisy & ms,
            "p_obs_t": p_obs_t, "m_obs_t": m_obs_t, "pred_t": pred_t, "mem_t": noisy & mt,
            "codes": codes,
            "alt_cls_s": alt_cls_s,
            "s_logits": s_logits,
            "e_logits": e_logits,
            "observed": observed,
            "run_dir": Path(rec["checkpoint_path"]).parents[1],
        }

        # Diagnostic A rows
        for state_name, p_obs, m_obs, pred in (
            ("student", p_obs_s, m_obs_s, pred_s),
            ("ema", p_obs_t, m_obs_t, pred_t),
        ):
            mem_mask = noisy & (pred == observed)
            unmem_mask = noisy & (pred != observed)
            for subset_name, smask in (
                ("Clean", clean_mask),
                ("Noisy_All", noisy),
                ("Noisy_Memorized", mem_mask),
                ("Noisy_Unmemorized", unmem_mask),
            ):
                for gname in GROUP_ORDER:
                    full_mask = smask if gname == "Overall" else (smask & np.isin(clean, groups[gname]))
                    stats = summarize_distribution(p_obs, m_obs, full_mask)
                    if stats["count"] > 0:
                        diag_a_rows.append({
                            "regime": regime,
                            "variant": variant,
                            "epoch": epoch,
                            "state": state_name,
                            "subset": subset_name,
                            "true_group": gname,
                            **stats,
                        })

        # Diagnostic B rows
        res_sum = compute_resonance_summary(
            pred_s=pred_s, pred_t=pred_t,
            p_obs_s=p_obs_s, p_obs_t=p_obs_t,
            m_obs_s=m_obs_s, m_obs_t=m_obs_t,
            noisy_mask=noisy, clean_labels=clean, observed_labels=observed, groups=groups,
        )
        for gname, stats in res_sum.items():
            diag_b_rows.append({"regime": regime, "variant": variant, "epoch": epoch, "true_group": gname, **stats})

        # Diagnostic C rows
        c_sum = compute_class_and_flow_memorization(
            pred_s=pred_s, pred_t=pred_t,
            clean_labels=clean, observed_labels=observed, noisy_mask=noisy,
            clean_counts=tr["clean_counts"], observed_counts=tr["observed_counts"],
            groups=groups,
        )
        for cr in c_sum["per_class"]:
            diag_c_class_rows.append({"regime": regime, "variant": variant, "epoch": epoch, **cr})
        for fr in c_sum["flow_3x3"]:
            diag_c_flow_rows.append({"regime": regime, "variant": variant, "epoch": epoch, **fr})

        reg_tree = summary_tree.setdefault(regime, {}).setdefault(variant, {})
        reg_tree[str(epoch)] = {
            "clean_obs_student_p_mean": float(p_cln_s[clean_mask].mean()),
            "clean_obs_ema_p_mean": float(p_cln_t[clean_mask].mean()),
            "noisy_student_p_obs": summarize_distribution(p_obs_s, m_obs_s, noisy),
            "noisy_ema_p_obs": summarize_distribution(p_obs_t, m_obs_t, noisy),
            "resonance": res_sum,
            "class_concentration": c_sum["concentration"],
            "flow_3x3": c_sum["flow_3x3"],
            "observed_destination_group_mem": c_sum["observed_destination_group_mem"],
        }

    # Longitudinal Resonance Transitions (160->180, 180->200, 160->200) + G4-vs-G3E sample diffs
    transitions_tree: Dict[str, object] = {}
    for regime, variant in (
        ("cifar100n_real", "G3"),
        ("cifar100n_real", "G3-E"),
        ("cifar100n_real", "G4"),
        ("sym04", "G3-E"),
    ):
        tr = truth_cache[regime]
        for ep_a, ep_b in ((160, 180), (180, 200), (160, 200)):
            if (regime, variant, ep_a) not in sample_cache or (regime, variant, ep_b) not in sample_cache:
                continue
            tm = compute_resonance_transition_matrix(
                codes_a=sample_cache[(regime, variant, ep_a)]["codes"],
                codes_b=sample_cache[(regime, variant, ep_b)]["codes"],
                noisy_mask=tr["is_noisy"],
                clean_labels=tr["clean_labels"],
                groups=tr["groups"],
            )
            transitions_tree.setdefault(f"{regime}:{variant}", {})[f"{ep_a}->{ep_b}"] = tm
            for gname, rows in tm.items():
                for row in rows:
                    diag_b_trans_rows.append({
                        "regime": regime,
                        "variant": variant,
                        "span": f"{ep_a}->{ep_b}",
                        "true_group": gname,
                        **row,
                    })

    # Causal G4 vs G3-E sample comparison at Ep160, Ep180, Ep200 on cifar100n_real
    tr_real = truth_cache["cifar100n_real"]
    g4_vs_g3e_samples = {}
    for ep in (160, 180, 200):
        s_3e = sample_cache[("cifar100n_real", "G3-E", ep)]
        s_g4 = sample_cache[("cifar100n_real", "G4", ep)]
        clean = tr_real["clean_labels"]
        mem_s_3e = s_3e["mem_s"]
        mem_s_g4 = s_g4["mem_s"]
        mem_t_3e = s_3e["mem_t"]
        mem_t_g4 = s_g4["mem_t"]
        g4_vs_g3e_samples[str(ep)] = {
            "max_student_p_obs_diff": float(np.max(np.abs(s_g4["p_obs_s"] - s_3e["p_obs_s"]))),
            "noisy_student_mem_gain_in_g4": int((mem_s_g4 & ~mem_s_3e).sum()),
            "noisy_student_mem_drop_in_g4": int((~mem_s_g4 & mem_s_3e).sum()),
            "noisy_ema_mem_gain_in_g4": int((mem_t_g4 & ~mem_t_3e).sum()),
            "noisy_ema_mem_drop_in_g4": int((~mem_t_g4 & mem_t_3e).sum()),
            "few_noisy_student_gained": int(((mem_s_g4 & ~mem_s_3e) & np.isin(clean, tr_real["groups"]["Few"])).sum()),
            "few_noisy_student_dropped": int(((~mem_s_g4 & mem_s_3e) & np.isin(clean, tr_real["groups"]["Few"])).sum()),
        }

    # Pre-audit: Clean vs Noisy Teacher_only separability, EM Bayes posterior, and online signal enrichment @ Ep160
    diag_b_clean_vs_noisy_rows: List[Dict[str, object]] = []
    diag_b_enrichment_rows: List[Dict[str, object]] = []
    preaudit_tree: Dict[str, object] = {}
    for regime, variant in (
        ("cifar100n_real", "G3"),
        ("cifar100n_real", "G3-E"),
        ("cifar100n_real", "G4"),
        ("sym04", "G3-E"),
    ):
        if (regime, variant, 160) not in sample_cache:
            continue
        cur = sample_cache[(regime, variant, 160)]
        prev = sample_cache.get((regime, variant, 100))
        nxt = sample_cache.get((regime, variant, 180))
        tr = truth_cache[regime]
        em_snap_path = cur["run_dir"] / "em_snapshots" / "epoch_160.npz"
        em_prior = None
        em_transition = None
        if em_snap_path.exists():
            with np.load(em_snap_path, allow_pickle=False) as em_arr:
                em_prior = em_arr["blended_prior"].astype(np.float64)
                em_transition = em_arr["blended_transition"].astype(np.float64)
        preaudit = compute_clean_vs_noisy_preaudit(
            regime=regime,
            variant=variant,
            epoch=160,
            s_logits=cur["s_logits"],
            e_logits=cur["e_logits"],
            observed=cur["observed"],
            clean=tr["clean_labels"],
            noisy=tr["is_noisy"],
            groups=tr["groups"],
            em_prior=em_prior,
            em_transition=em_transition,
            alt_cls_s_prev=prev["alt_cls_s"] if prev is not None else None,
            codes_next=nxt["codes"] if nxt is not None else None,
            pred_s_next=nxt["pred_s"] if nxt is not None else None,
        )
        diag_b_clean_vs_noisy_rows.extend(preaudit["clean_vs_noisy_buckets"])
        diag_b_enrichment_rows.extend(preaudit["enrichment_rows"])
        preaudit_tree[f"{regime}:{variant}@160"] = preaudit

    _write_csv(out_root / "diagnostic_a_confidence_evolution.csv", diag_a_rows)
    _write_csv(out_root / "diagnostic_b_resonance_buckets.csv", diag_b_rows)
    _write_csv(out_root / "diagnostic_b_resonance_transitions.csv", diag_b_trans_rows)
    _write_csv(out_root / "diagnostic_b_clean_vs_noisy_teacher_only.csv", diag_b_clean_vs_noisy_rows)
    _write_csv(out_root / "diagnostic_b_online_signal_enrichment.csv", diag_b_enrichment_rows)
    _write_csv(out_root / "diagnostic_c_class_memorization.csv", diag_c_class_rows)
    _write_csv(out_root / "diagnostic_c_group_flow_3x3.csv", diag_c_flow_rows)

    full_summary = {
        "official_test_opens": test_gate.opens,
        "truth_opens_total": sum(g.opens for g in truth_gates.values()),
        "regimes": summary_tree,
        "resonance_transitions": transitions_tree,
        "g4_vs_g3e_cifar100n_sample_diff": g4_vs_g3e_samples,
        "clean_vs_noisy_preaudit": preaudit_tree,
    }
    summary_json_path = out_root / "late_stage_reliability_summary.json"
    if summary_json_path.exists():
        summary_json_path.unlink()
    json_dump(summary_json_path, full_summary)
    report_text = build_markdown_report(summary_tree, transitions_tree, g4_vs_g3e_samples, preaudit_tree)
    (out_root / "LATE_STAGE_SAMPLE_RELIABILITY_REPORT.md").write_text(report_text, encoding="utf-8")
    return full_summary


def build_markdown_report(
    summary_tree: Dict[str, object],
    transitions_tree: Dict[str, object],
    g4_vs_g3e_samples: Dict[str, object],
    preaudit_tree: Optional[Dict[str, object]] = None,
) -> str:
    lines = [
        "# Late-Stage Sample Reliability Diagnostics (Offline Checkpoint Audit)",
        "",
        "- Strictly decoupled two-stage protocol: Stage A (truth/TEST locked) -> Stage B (TRAIN clean/noisy truth unlocked offline after receipt seal; official TEST never opened).",
        "",
    ]
    for regime in ("cifar100n_real", "sym04"):
        if regime not in summary_tree:
            continue
        lines.extend([f"## {regime}", ""])
        for variant, ep_map in summary_tree[regime].items():
            lines.extend([
                f"### {variant} — Diagnostic A (Noisy-Sample Observed-Label Confidence & Margin)",
                "| Epoch | Student p_obs (mean/med/q90) | Student m_obs>0% | EMA p_obs (mean/med/q90) | EMA m_obs>0% | Clean p_true Student/EMA |",
                "| ---: | --- | ---: | --- | ---: | --- |",
            ])
            for ep_str in sorted(ep_map, key=int):
                d = ep_map[ep_str]
                ns = d["noisy_student_p_obs"]
                ne = d["noisy_ema_p_obs"]
                lines.append(
                    f"| {ep_str} | {ns['p_mean']:.3f} / {ns['p_median']:.3f} / {ns['p_q90']:.3f} | {ns['pct_m_pos']:.2f}% | "
                    f"{ne['p_mean']:.3f} / {ne['p_median']:.3f} / {ne['p_q90']:.3f} | {ne['pct_m_pos']:.2f}% | "
                    f"{d['clean_obs_student_p_mean']:.3f} / {d['clean_obs_ema_p_mean']:.3f} |"
                )

            lines.extend([
                "",
                f"### {variant} — Diagnostic B (Teacher-Student Resonance on Noisy Samples)",
                "| Epoch | Group | Noisy N | Neither | Student_only | Teacher_only | Both | Both S/E p_obs | corr(p_S, p_E) |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
            ])
            for ep_str in sorted(ep_map, key=int):
                res = ep_map[ep_str]["resonance"]
                for gname in GROUP_ORDER:
                    r = res[gname]
                    bs = f"{r['both_student_p_obs_mean']:.3f}/{r['both_ema_p_obs_mean']:.3f}" if r.get("both_student_p_obs_mean") is not None else "-"
                    lines.append(
                        f"| {ep_str} | {gname} | {r['noisy_count']} | {r['Neither_pct']:.2f}% | "
                        f"{r['Student_only_pct']:.2f}% | {r['Teacher_only_pct']:.2f}% | {r['Both_pct']:.2f}% | "
                        f"{bs} | {r['p_obs_corr_student_ema']:.3f} |"
                    )

            tkey = f"{regime}:{variant}"
            if tkey in transitions_tree and "160->180" in transitions_tree[tkey]:
                lines.extend([
                    "",
                    f"### {variant} — Ep160 -> Ep180 Overall Transition Flow",
                    "| From Ep160 | N | -> Neither | -> Student_only | -> Teacher_only | -> Both |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |",
                ])
                for trow in transitions_tree[tkey]["160->180"]["Overall"]:
                    lines.append(
                        f"| {trow['from_state']} | {trow['from_count']} | "
                        f"{trow['to_Neither_count']} ({trow['to_Neither_pct_of_from']:.1f}%) | "
                        f"{trow['to_Student_only_count']} ({trow['to_Student_only_pct_of_from']:.1f}%) | "
                        f"{trow['to_Teacher_only_count']} ({trow['to_Teacher_only_pct_of_from']:.1f}%) | "
                        f"{trow['to_Both_count']} ({trow['to_Both_pct_of_from']:.1f}%) |"
                    )

            # Ep160 vs Ep200 3x3 True->Observed Group Flow
            ep_last = str(max(int(k) for k in ep_map))
            cc = ep_map[ep_last]["class_concentration"]
            lines.extend([
                "",
                f"### {variant} — Diagnostic C (Ep{ep_last} Class Concentration & 3x3 True->Observed Flow)",
                f"- Class `R_c` (Student): min `{cc['student_R_c_min']:.1f}%`, median `{cc['student_R_c_median']:.1f}%`, "
                f"mean `{cc['student_R_c_mean']:.1f}%`, max `{cc['student_R_c_max']:.1f}%`, std `{cc['student_R_c_std']:.1f}%`; "
                f"top-10 classes carry `{cc['top10_classes_share_of_student_mem_pct']:.1f}%` of Student wrong-label memorizations; "
                f"Spearman(`R_c`, clean_count)=`{cc['spearman_student_R_c_vs_clean_count']:.3f}`, "
                f"Spearman(`R_c`, obs_count)=`{cc['spearman_student_R_c_vs_observed_count']:.3f}`.",
                "",
                "| True -> Observed | Noisy N | Student Mem% | EMA Mem% |",
                "| --- | ---: | ---: | ---: |",
            ])
            for fr in ep_map[ep_last]["flow_3x3"]:
                sm = f"{fr['student_mem_pct']:.2f}%" if fr["student_mem_pct"] is not None else "-"
                em = f"{fr['ema_mem_pct']:.2f}%" if fr["ema_mem_pct"] is not None else "-"
                lines.append(f"| {fr['true_group']} -> {fr['observed_group']} | {fr['noisy_count']} | {sm} | {em} |")
            lines.append("")

    lines.extend([
        "## Matched Causal Check: G4 vs G3-E on `cifar100n_real`",
        "",
        "| Epoch | max |p_obs diff| | Student Mem (+gain / -drop) | EMA Mem (+gain / -drop) | Few Student (+gain / -drop) |",
        "| ---: | ---: | --- | --- | --- |",
    ])
    for ep_str, d in g4_vs_g3e_samples.items():
        lines.append(
            f"| {ep_str} | {d['max_student_p_obs_diff']:.2e} | "
            f"+{d['noisy_student_mem_gain_in_g4']} / -{d['noisy_student_mem_drop_in_g4']} | "
            f"+{d['noisy_ema_mem_gain_in_g4']} / -{d['noisy_ema_mem_drop_in_g4']} | "
            f"+{d['few_noisy_student_gained']} / -{d['few_noisy_student_dropped']} |"
        )

    if preaudit_tree:
        lines.extend([
            "",
            "## Clean vs Noisy Pre-Audit (Ep160 Teacher_only, Enrichment & Signal AUROC)",
            "",
        ])
        for key, pa in preaudit_tree.items():
            fm = pa["few_to_medium_coverage"]
            fm_ep = fm["epoch_buckets"]
            fm_nxt = fm["next_epoch_buckets"]
            fm_nxt_str = (
                f" | Ep180: N={fm_nxt['Neither']}, S={fm_nxt['Student_only']}, "
                f"T={fm_nxt['Teacher_only']}, B={fm_nxt['Both']}"
                if fm_nxt is not None
                else ""
            )
            lines.extend([
                f"### {key} (base Noisy={pa['base_noisy_pct']:.2f}%)",
                f"- `Few -> Medium` Noisy (`n={fm['few_to_medium_noisy_count']}`): Ep160 "
                f"N={fm_ep['Neither']}, S={fm_ep['Student_only']}, T={fm_ep['Teacher_only']}, B={fm_ep['Both']}{fm_nxt_str}",
                "",
                "| Subset | Total | Neither | Student_only | Teacher_only | Both | TO pt/mt | TO ps/ms | TO ent_s/ent_t | TO->Both@180 | TO alt_cls_stable% |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |",
            ])
            for br in pa["clean_vs_noisy_buckets"]:
                to_ptmt = f"{br['to_pt_mean']:.3f}/{br['to_mt_mean']:+.2f}" if "to_pt_mean" in br else "-"
                to_psms = f"{br['to_ps_mean']:.3f}/{br['to_ms_mean']:+.2f}" if "to_ps_mean" in br else "-"
                to_ent = f"{br['to_ent_s_mean']:.2f}/{br['to_ent_t_mean']:.2f}" if "to_ent_s_mean" in br else "-"
                to_next = (
                    f"{br['to_next_both_pct']:.1f}% ({br['to_next_both_count']})"
                    if "to_next_both_pct" in br
                    else "-"
                )
                to_stab = f"{br['to_alt_cls_stable_pct']:.1f}%" if "to_alt_cls_stable_pct" in br else "-"
                lines.append(
                    f"| {br['subset']} | {br['subset_count']} | "
                    f"{br['Neither_count']} ({br['Neither_pct']:.1f}%) | "
                    f"{br['Student_only_count']} ({br['Student_only_pct']:.1f}%) | "
                    f"{br['Teacher_only_count']} ({br['Teacher_only_pct']:.1f}%) | "
                    f"{br['Both_count']} ({br['Both_pct']:.1f}%) | "
                    f"{to_ptmt} | {to_psms} | {to_ent} | {to_next} | {to_stab} |"
                )
            lines.extend([
                "",
                "| Online Signal Gate | Selected | Noisy | Clean | Noisy% | Enrichment | Noisy Recall | Few->Med | Ep180 New Mem |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for er in pa["enrichment_rows"]:
                new_mem = (
                    str(er["next_ep_new_noisy_mem_captured"])
                    if er["next_ep_new_noisy_mem_captured"] is not None
                    else "-"
                )
                lines.append(
                    f"| `{er['signal_gate']}` | {er['total_selected']} | {er['noisy_selected']} | {er['clean_selected']} | "
                    f"{er['noisy_precision_pct']:.2f}% | {er['enrichment_vs_base']:.2f}x | {er['noisy_recall_pct']:.2f}% | "
                    f"{er['few_to_med_covered']} | {new_mem} |"
                )
            lines.extend([
                "",
                "| Continuous Score (AUROC: Noisy=1 vs Clean=0) | Scope | AUROC |",
                "| --- | --- | ---: |",
            ])
            for sname, aval in pa["auroc_clean_vs_noisy_overall"].items():
                lines.append(f"| `{sname}` | All TRAIN | {aval:.4f} |")
            for sname, aval in pa["auroc_clean_vs_noisy_inside_teacher_only"].items():
                lines.append(f"| `{sname}` | Inside Teacher_only | {aval:.4f} |")
            lines.append("")

    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-stage Late-Stage Sample Reliability audit")
    parser.add_argument("--output", type=Path, default=OUT_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--stage1-data-root", type=Path, default=DEFAULT_STAGE1_DATA_ROOT)
    parser.add_argument("--indices-file", type=Path, default=DEFAULT_INDICES)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--reuse-sealed-stage-a",
        action="store_true",
        help="Reuse existing sealed Stage A logits receipt under --output and run Stage B only.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    truth_gates = {
        regime: RegimeTruthGate(args.stage1_data_root / regime)
        for regime in sorted({t[0] for t in DEFAULT_TARGETS})
    }
    for g in truth_gates.values():
        g.install()
    test_gate = OfficialTestAudit(args.data_root)

    if args.reuse_sealed_stage_a:
        receipt = load_sealed_stage_a_receipt(args.output)
    else:
        receipt = stage_a_extract_all(
            targets=DEFAULT_TARGETS,
            out_root=args.output,
            data_root=args.data_root,
            stage1_data_root=args.stage1_data_root,
            indices_file=args.indices_file,
            device=torch.device(args.device),
            truth_gates=truth_gates,
            test_gate=test_gate,
        )
    run_stage_b_analysis(
        stage_a_receipt=receipt,
        out_root=args.output,
        stage1_data_root=args.stage1_data_root,
        truth_gates=truth_gates,
        test_gate=test_gate,
    )
    print(f"Completed Stage A & B in {args.output} (test_opens={test_gate.opens}, truth_opens={sum(g.opens for g in truth_gates.values())})")


if __name__ == "__main__":
    main()
