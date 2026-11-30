"""Offline counterfactual audit for G5-FC class-conditional reliability calibration.

The script reconstructs the Ep160 EMA posterior from the completed G5-FC run.
It computes candidate gates before opening sealed TRAIN truth; truth is used
only afterwards for diagnostic evaluation. Official TEST is never accessed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from BCL_AUDIT.cifar100lt.models import BCLCIFARModel
from BCL_LTN.make_noisy_lt import group_class_ids
from BCL_LTN.ntc_bcl_v21_lsrg import (
    calibrate_class_conditional_reliability,
    compute_em_bayes_clean_posterior,
)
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
    / "NTC_BCL_V21_G5_FC_CC_OFFLINE_AUDIT_20261130"
)

# Fixed before reading TRAIN truth. Do not rank/tune hyperparameters by
# maximizing hidden-truth metrics; report every candidate.
CANDIDATES = {
    "CC_conservative": {
        "anchor_threshold": 0.65,
        "anchor_power": 2.0,
        "shrinkage_mass": 100.0,
        "max_logit_shift": 0.25,
        "min_anchor_mass": 10.0,
    },
    "CC_default": {
        "anchor_threshold": 0.65,
        "anchor_power": 2.0,
        "shrinkage_mass": 50.0,
        "max_logit_shift": 0.35,
        "min_anchor_mass": 10.0,
    },
    "CC_low_threshold": {
        "anchor_threshold": 0.55,
        "anchor_power": 2.0,
        "shrinkage_mass": 50.0,
        "max_logit_shift": 0.50,
        "min_anchor_mass": 10.0,
    },
    "CC_high_threshold": {
        "anchor_threshold": 0.75,
        "anchor_power": 2.0,
        "shrinkage_mass": 50.0,
        "max_logit_shift": 0.50,
        "min_anchor_mass": 10.0,
    },
}


def _roc_auc(binary_target: np.ndarray, score: np.ndarray) -> Optional[float]:
    y = np.asarray(binary_target, dtype=np.bool_)
    s = np.asarray(score, dtype=np.float64)
    pos = int(y.sum())
    neg = int((~y).sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    start = 0
    while start < len(s):
        end = start + 1
        while end < len(s) and sorted_s[end] == sorted_s[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    rank_sum_pos = float(ranks[y].sum())
    return (rank_sum_pos - pos * (pos + 1) / 2.0) / float(pos * neg)


def _average_precision(binary_target: np.ndarray, score: np.ndarray) -> Optional[float]:
    y = np.asarray(binary_target, dtype=np.bool_)
    s = np.asarray(score, dtype=np.float64)
    positives = int(y.sum())
    if positives == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = fp = 0
    previous_recall = 0.0
    ap = 0.0
    start = 0
    while start < len(ys):
        end = start + 1
        while end < len(ys) and ss[end] == ss[start]:
            end += 1
        tp += int(ys[start:end].sum())
        fp += int((~ys[start:end]).sum())
        recall = tp / float(positives)
        precision = tp / float(max(tp + fp, 1))
        ap += (recall - previous_recall) * precision
        previous_recall = recall
        start = end
    return float(ap)


def _ece(probability: np.ndarray, binary_target: np.ndarray, bins: int = 10) -> Optional[float]:
    p = np.asarray(probability, dtype=np.float64)
    y = np.asarray(binary_target, dtype=np.float64)
    if p.size == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(len(p))
    value = 0.0
    for i in range(bins):
        if i == bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        if mask.any():
            value += float(mask.sum()) / total * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return value


def _mean(values: np.ndarray, mask: np.ndarray) -> Optional[float]:
    if not bool(mask.any()):
        return None
    return float(np.asarray(values, dtype=np.float64)[mask].mean())


def _fmt(value: Optional[float], digits: int = 5) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _evaluate_candidate(
    name: str,
    raw_r: np.ndarray,
    raw_g: np.ndarray,
    calibrated_r: np.ndarray,
    calibrated_g: np.ndarray,
    clean: np.ndarray,
    noisy: np.ndarray,
    observed: np.ndarray,
    clean_groups: np.ndarray,
    observed_groups: np.ndarray,
    diagnostics: Dict[str, object],
) -> Dict[str, object]:
    clean_target = ~noisy
    noisy_score = 1.0 - calibrated_r
    row: Dict[str, object] = {
        "candidate": name,
        "calibration": diagnostics,
        "reliability": {
            "raw_brier_clean": float(np.mean((raw_r - clean_target.astype(np.float64)) ** 2)),
            "calibrated_brier_clean": float(np.mean((calibrated_r - clean_target.astype(np.float64)) ** 2)),
            "raw_ece_clean": _ece(raw_r, clean_target),
            "calibrated_ece_clean": _ece(calibrated_r, clean_target),
            "noisy_roc_auc": _roc_auc(noisy, noisy_score),
            "noisy_pr_auc": _average_precision(noisy, noisy_score),
        },
        "subsets": {},
    }

    subset_masks = {
        f"Clean_{group}": clean_target & (clean_groups == group)
        for group in ("Many", "Medium", "Few")
    }
    subset_masks.update({
        f"Noisy_{group}": noisy & (clean_groups == group)
        for group in ("Many", "Medium", "Few")
    })
    subset_masks["Noisy_Few_to_Medium"] = (
        noisy & (clean_groups == "Few") & (observed_groups == "Medium")
    )
    for subset_name, mask in subset_masks.items():
        count = int(mask.sum())
        row["subsets"][subset_name] = {
            "count": count,
            "raw_g_mean": _mean(raw_g, mask),
            "calibrated_g_mean": _mean(calibrated_g, mask),
            "delta_g_mean": _mean(calibrated_g - raw_g, mask),
            "raw_weight_mass": float(raw_g[mask].sum()) if count else 0.0,
            "calibrated_weight_mass": float(calibrated_g[mask].sum()) if count else 0.0,
            "raw_r_mean": _mean(raw_r, mask),
            "calibrated_r_mean": _mean(calibrated_r, mask),
            "calibrated_noisy_roc_auc": (
                _roc_auc(noisy[mask], (1.0 - calibrated_r)[mask]) if count else None
            ),
            "calibrated_noisy_pr_auc": (
                _average_precision(noisy[mask], (1.0 - calibrated_r)[mask]) if count else None
            ),
        }
    row["per_group_noise_detection"] = {}
    for group in ("Many", "Medium", "Few"):
        group_mask = clean_groups == group
        row["per_group_noise_detection"][group] = {
            "count": int(group_mask.sum()),
            "noisy_count": int(noisy[group_mask].sum()),
            "noisy_roc_auc": _roc_auc(noisy[group_mask], (1.0 - calibrated_r)[group_mask]),
            "noisy_pr_auc": _average_precision(noisy[group_mask], (1.0 - calibrated_r)[group_mask]),
        }
    few_to_medium = subset_masks["Noisy_Few_to_Medium"]
    row["few_to_medium_r_lt_05_pct"] = (
        float(100.0 * (raw_r[few_to_medium] < 0.5).mean())
        if bool(few_to_medium.any()) else None
    )
    clean_few = row["subsets"]["Clean_Few"]["calibrated_g_mean"]
    clean_many = row["subsets"]["Clean_Many"]["calibrated_g_mean"]
    row["clean_few_to_many_gate_ratio"] = (
        clean_few / max(clean_many, 1e-12)
        if clean_few is not None and clean_many is not None else None
    )
    return row


def _build_markdown(summary: Dict[str, object]) -> str:
    lines = [
        "# G5-FC-CC Offline Counterfactual Audit — CIFAR-100N Real / Seed 42",
        "",
        "- Posterior source: completed G5-FC Ep160 EMA checkpoint + Ep160 blended EM prior/transition.",
        "- Candidate gates were computed before sealed TRAIN truth was opened.",
        "- Hidden TRAIN truth is used only for offline diagnostic metrics; it is not used to fit gates.",
        "- Official TEST access: 0.",
        "",
        "## Gate Distribution by Clean/Noisy and Frequency Group",
        "",
        "| Candidate | Clean Many raw→cal | Clean Medium raw→cal | Clean Few raw→cal | Noisy Few→Medium raw→cal | Clean Few/Many |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for candidate in summary["candidates"]:
        sub = candidate["subsets"]
        def fmt_pair(key: str) -> str:
            return f"{_fmt(sub[key]['raw_g_mean'], 4)}→{_fmt(sub[key]['calibrated_g_mean'], 4)}"
        few_to_medium = "Noisy_Few_to_Medium"
        lines.append(
            f"| {candidate['candidate']} | {fmt_pair('Clean_Many')} | {fmt_pair('Clean_Medium')} | "
            f"{fmt_pair('Clean_Few')} | {fmt_pair(few_to_medium)} | "
            f"{_fmt(candidate['clean_few_to_many_gate_ratio'], 4)} |"
        )
    lines.extend([
        "",
        "## Noisy Gate Means, Few->Medium Risk & Effective Weight Mass",
        "",
        "| Candidate | Noisy Many raw→cal | Noisy Medium raw→cal | Noisy Few raw→cal | Few->Med raw r<0.5% | Clean Mass (Ma / Me / Fe) | Noisy Mass (Ma / Me / Fe) |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ])
    for candidate in summary["candidates"]:
        sub = candidate["subsets"]
        def fmt_pair_n(key: str) -> str:
            return f"{_fmt(sub[key]['raw_g_mean'], 4)}→{_fmt(sub[key]['calibrated_g_mean'], 4)}"
        cln_mass = " / ".join(f"{sub[k]['calibrated_weight_mass']:.1f}" for k in ("Clean_Many", "Clean_Medium", "Clean_Few"))
        nsy_mass = " / ".join(f"{sub[k]['calibrated_weight_mass']:.1f}" for k in ("Noisy_Many", "Noisy_Medium", "Noisy_Few"))
        lines.append(
            f"| {candidate['candidate']} | {fmt_pair_n('Noisy_Many')} | {fmt_pair_n('Noisy_Medium')} | "
            f"{fmt_pair_n('Noisy_Few')} | {_fmt(candidate['few_to_medium_r_lt_05_pct'], 2)}% | "
            f"{cln_mass} | {nsy_mass} |"
        )
    lines.extend([
        "",
        "## Estimated Prior Group Support, Offsets & Class-Count Range",
        "",
        "| Candidate | Anchor Support (Ma / Me / Fe) | Group Logit Offsets (Ma / Me / Fe) | Expected Count Range |",
        "| --- | --- | --- | --- |",
    ])
    for candidate in summary["candidates"]:
        cal = candidate["calibration"]
        if "group_support" not in cal:
            continue
        sup = " / ".join(f"{v:.1f}" for v in cal["group_support"])
        off = " / ".join(f"{v:.4f}" for v in cal["group_offsets"])
        cnts = cal["expected_class_counts"]
        lines.append(
            f"| {candidate['candidate']} | {sup} | {off} | [{min(cnts):.2f}, {max(cnts):.2f}] |"
        )
    lines.extend([
        "",
        "## Overall Reliability Calibration Diagnostics",
        "",
        "| Candidate | Brier raw→cal | ECE raw→cal | Noisy AUROC | Noisy AP |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for candidate in summary["candidates"]:
        r = candidate["reliability"]
        lines.append(
            f"| {candidate['candidate']} | {_fmt(r['raw_brier_clean'])}→{_fmt(r['calibrated_brier_clean'])} | "
            f"{_fmt(r['raw_ece_clean'])}→{_fmt(r['calibrated_ece_clean'])} | "
            f"{_fmt(r['noisy_roc_auc'])} | {_fmt(r['noisy_pr_auc'])} |"
        )
    lines.extend([
        "",
        "## Per-Group Noise Detection",
        "",
        "| Candidate | True group | Noisy AUROC | Noisy AP |",
        "| --- | --- | ---: | ---: |",
    ])
    for candidate in summary["candidates"]:
        for group in ("Many", "Medium", "Few"):
            metric = candidate["per_group_noise_detection"][group]
            lines.append(
                f"| {candidate['candidate']} | {group} (N={metric['count']}) | "
                f"{_fmt(metric['noisy_roc_auc'])} | "
                f"{_fmt(metric['noisy_pr_auc'])} |"
            )
    lines.extend([
        "",
        "## Interpretation Guardrails",
        "",
        "- Do not select a hyperparameter by maximizing metrics on sealed TRAIN truth.",
        "- Treat this as a counterfactual safety screen, not evidence of end-to-end TEST improvement.",
        "- A1-CC still requires a matched 200-epoch causal run and later multi-seed validation.",
        "",
        f"- truth_opens: {summary['truth_opens']}",
        f"- official_test_opens: {summary['official_test_opens']}",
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

    # Phase 1: observed-only data, checkpoint, and EM posterior. No truth read.
    dataset, _, manifest = load_regime_observed_inputs(regime_dir, data_root, indices_file)
    if len(dataset.observed) != N or len(dataset.indices) != N:
        raise RuntimeError("Observed TRAIN split size does not match the frozen N=10,847 protocol")
    observed = dataset.observed.astype(np.int64, copy=True)

    run_summary = read_json(run_dir / "run_summary.json")
    if run_summary.get("regime") != "cifar100n_real":
        raise RuntimeError("The supplied baseline run is not cifar100n_real")
    checkpoint_meta = next(
        (item for item in run_summary["checkpoints"] if int(item["epoch"]) == 160),
        None,
    )
    if checkpoint_meta is None:
        raise RuntimeError("G5-FC baseline does not contain the required Ep160 checkpoint")
    checkpoint_path = Path(checkpoint_meta["path"])
    if not checkpoint_path.is_file():
        checkpoint_path = run_dir / "checkpoints" / "epoch_160.pth"
    checked_file(checkpoint_path, str(checkpoint_meta["sha256"]))

    device = torch.device(device_name)
    configure_fp32_determinism(device)
    checkpoint = safe_torch_load(checkpoint_path, torch.device("cpu"))
    if int(checkpoint.get("epoch", -1)) != 160:
        raise RuntimeError("Loaded baseline checkpoint is not Ep160")
    model = BCLCIFARModel()
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    actual_ema_sha = state_dict_sha256(model.state_dict())
    if actual_ema_sha != checkpoint_meta["ema_state_sha256"]:
        raise RuntimeError("Ep160 EMA checkpoint SHA does not match run_summary.json")
    model.to(device).eval()

    em_path = run_dir / "em_snapshots" / "epoch_160.npz"
    if not em_path.is_file():
        raise FileNotFoundError(f"Missing Ep160 blended EM snapshot: {em_path}")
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
    raw_r = posterior["r"].cpu().numpy().astype(np.float64)
    raw_g = posterior["g"].cpu().numpy().astype(np.float64)
    p_clean = posterior["p_clean"]

    if truth_gate.opens or truth_gate.denied:
        raise RuntimeError("Sealed TRAIN truth was accessed before candidate gate construction")

    # Phase 2: fixed candidate transformations, still without any truth labels.
    candidate_tensors = []
    for name, params in CANDIDATES.items():
        result = calibrate_class_conditional_reliability(
            posterior["r"],
            p_clean,
            clean_prior,
            w_min=0.25,
            many_count_threshold=100.0,
            few_count_threshold=20.0,
            **params,
        )
        candidate_tensors.append((
            name,
            params,
            result["r_calibrated"].cpu().numpy().astype(np.float64),
            result["g_calibrated"].cpu().numpy().astype(np.float64),
            {
                "group_offsets": result["group_offsets"].cpu().tolist(),
                "group_support": result["group_support"].cpu().tolist(),
                "expected_class_counts": result["expected_class_counts"].cpu().tolist(),
                "global_anchor_mass": float(result["global_anchor_mass"].item()),
                "global_anchor_center": float(result["global_anchor_center"].item()),
            },
        ))

    # Phase 3: open sealed TRAIN truth only for post-hoc evaluation.
    truth_dir = regime_dir / "truth"
    with truth_gate.offline_only():
        truth_manifest = read_json(truth_dir / "truth_manifest.json")
        clean_path = truth_dir / "clean_labels.npy"
        noisy_path = truth_dir / "is_noisy.npy"
        checked_file(clean_path, str(truth_manifest["clean_labels_sha256"]))
        checked_file(noisy_path, str(truth_manifest["is_noisy_sha256"]))
        clean = np.load(clean_path, allow_pickle=False).astype(np.int64)
        noisy = np.load(noisy_path, allow_pickle=False).astype(bool)

    if clean.shape != (N,) or noisy.shape != (N,):
        raise RuntimeError("Sealed TRAIN truth arrays do not match N=10,847")
    if not np.array_equal(noisy, clean != observed):
        raise RuntimeError("Sealed TRAIN noisy mask does not match clean/observed labels")

    clean_counts = np.bincount(clean, minlength=K)
    class_groups = group_class_ids(clean_counts)
    class_to_group = np.empty(K, dtype=object)
    for group_name, class_ids in class_groups.items():
        class_to_group[class_ids] = group_name
    clean_groups = class_to_group[clean]
    observed_groups = class_to_group[observed]

    candidates = [
        _evaluate_candidate(
            "FC_raw", raw_r, raw_g, raw_r, raw_g,
            clean, noisy, observed, clean_groups, observed_groups,
            {"identity": True},
        )
    ]
    for name, params, calibrated_r, calibrated_g, diagnostics in candidate_tensors:
        candidates.append(_evaluate_candidate(
            name, raw_r, raw_g, calibrated_r, calibrated_g,
            clean, noisy, observed, clean_groups, observed_groups,
            {"parameters": params, **diagnostics},
        ))

    summary: Dict[str, object] = {
        "regime": "cifar100n_real",
        "baseline_run_dir": str(run_dir),
        "baseline_epoch": 160,
        "baseline_ema_state_sha256": actual_ema_sha,
        "observed_manifest_sha256": manifest["observed_labels_sha256"],
        "candidate_construction_before_truth": True,
        "official_test_opens": 0,
        "truth_opens": truth_gate.opens,
        "candidates": candidates,
    }
    (out_dir / "g5_fc_cc_offline_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "G5_FC_CC_OFFLINE_AUDIT_REPORT.md").write_text(
        _build_markdown(summary), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline counterfactual audit for G5-FC-CC")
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
        f"Completed G5-FC-CC offline audit: candidates={len(summary['candidates'])}, "
        f"truth_opens={summary['truth_opens']}, official_test_opens={summary['official_test_opens']}"
    )


if __name__ == "__main__":
    main()
