"""V23 3-Seed Confirmation Audit & Pre-Committed Selection (JSON/CSV metadata-only)."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(r"D:\xiangmuxunlian\xin")
OUT_ROOT = REPO / "BCL_LTN" / "outputs" / "V23_G1_G2_MULTISEED_CONFIRMATION_20261203"
V22_OUT = MAIN_REPO / ".worktrees" / "v22_anti_mem" / "BCL_LTN" / "outputs"
V21_PAIRED = MAIN_REPO / ".worktrees" / "v21_paired_s43_44" / "BCL_LTN" / "outputs" / "NTC_BCL_PAIRED_SEED43_44_20261202"
V23_P2_OUT = MAIN_REPO / ".worktrees" / "v23_phase2" / "BCL_LTN" / "outputs" / "V23_PHASE2_SEED44_20261202"

EXPECTED_OBSERVED_SHA256 = "a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c"
EXPECTED_INDICES_SHA256 = "be73a9441289dbadec4190c8c30a1bfc551434f17b33f6dc0ceea7fb77340ac7"
EXPECTED_INDICES_ARRAY_SHA256 = "e0d58a4d2700c46062da852554e5d185bbee74d3c612b052ea2a839bdadf939e"
EXPECTED_TEST_FILE_SHA256 = "4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864"

EXPECTED_INIT_MODEL_SHA256 = {
    42: "11c52fe9e2b082b0c36ef025f19ae2d963dbc19c456e0d5aa17aac14fffdf440",
    43: "e0331cf2eb7aefbe71f69258d252995f4fab6d880e63c95b841c56a6d47546c6",
    44: "5571242b5af0162a235f65e0a28bb7a415173a72ea3963cc2cd2df1c5a95164f",
}
EXPECTED_EP160_SHAS = {
    42: {
        "model_state_sha256": "e5223e4426e23b652060292ae1343dbecd6ec9c93b02146176f83ca8c4d6511c",
        "ema_state_sha256": "a6b1d9bfa4f84d3f4cd0b8385c31df44e924a8abecfd944ffea37109bd4a3dc8",
    },
    43: {
        "model_state_sha256": "09af4e905cb00b51c0bacccf944650f88eb225ab07d5d2a5f5cf3df5a4100171",
        "ema_state_sha256": "3dc7cf5682357204be751bb3c8d9d7e704891fe4fe1bf129db62b5f1335b42f2",
    },
    44: {
        "model_state_sha256": "dd4ded822ff81fd6a12872f6240e5d0c5ad4da63fa8ba670c9c13c7a765d9f31",
        "ema_state_sha256": "9f4f0170a017e4e31c309b90a8366c99f0aefbc48df16e7a30818b5a2a1829bc",
    },
}


def default_run_dirs(out_root: Path = OUT_ROOT) -> Dict[str, Dict[int, Path]]:
    return {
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
            42: out_root / "G1_R1_SEED42",
            43: out_root / "G1_R1_SEED43",
            44: V23_P2_OUT / "G1_v23_r1_cifar100n_real_seed44",
        },
        "G2": {
            42: out_root / "G2_R2_SEED42",
            43: out_root / "G2_R2_SEED43",
            44: V23_P2_OUT / "G2_v23_r2_cifar100n_real_seed44",
        },
    }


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


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_history(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def mean_std_ddof1(vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    clean_vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean_vals:
        return {"mean": None, "std": None, "n": 0, "values": list(vals)}
    arr = np.asarray(clean_vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
        "values": [None if v is None else float(v) for v in vals],
    }


def paired_stats(
    cand_vals: Sequence[Optional[float]],
    base_vals: Sequence[Optional[float]],
    *,
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    deltas: List[Optional[float]] = []
    wins, ties, losses = 0, 0, 0
    for c, b in zip(cand_vals, base_vals):
        if c is None or b is None or not (math.isfinite(float(c)) and math.isfinite(float(b))):
            deltas.append(None)
            continue
        diff = float(c) - float(b)
        deltas.append(diff)
        eff = diff if higher_is_better else -diff
        if abs(eff) < 1e-12:
            ties += 1
        elif eff > 0.0:
            wins += 1
        else:
            losses += 1
    valid_d = [d for d in deltas if d is not None]
    arr = np.asarray(valid_d, dtype=np.float64) if valid_d else np.asarray([], dtype=np.float64)
    return {
        "deltas": deltas,
        "mean_delta": float(arr.mean()) if arr.size > 0 else None,
        "std_delta": float(arr.std(ddof=1)) if arr.size > 1 else (0.0 if arr.size == 1 else None),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "valid_n": int(arr.size),
        "win_ratio": f"{wins}/{arr.size}" if arr.size > 0 else "0/0",
    }


def evaluate_precommitted_selection(
    arm_stats: Dict[str, Dict[str, Dict[str, Any]]],
    paired_g2_vs_g1: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate Section 10 pre-committed G2 vs G1 and candidate vs v2.1/v2.2 rules."""
    ema_few_delta = paired_g2_vs_g1["ema_test_Few"]["mean_delta"]
    g2_few_vals = arm_stats["G2"]["ema_test_Few"]["values"]
    g1_few_vals = arm_stats["G1"]["ema_test_Few"]["values"]
    few_ge_cnt = sum(1 for a, b in zip(g2_few_vals, g1_few_vals) if float(a) >= float(b))
    ema_overall_delta = paired_g2_vs_g1["ema_test_Overall"]["mean_delta"]
    zero_g2_sum = int(sum(int(v) for v in arm_stats["G2"]["ema_zero_acc_count"]["values"]))
    zero_g1_sum = int(sum(int(v) for v in arm_stats["G1"]["ema_zero_acc_count"]["values"]))

    stu_few_delta = paired_g2_vs_g1["stu_test_Few"]["mean_delta"]
    stu_overall_delta = paired_g2_vs_g1["stu_test_Overall"]["mean_delta"]
    stu_zero_g2_sum = int(sum(int(v) for v in arm_stats["G2"]["stu_zero_acc_count"]["values"]))
    stu_zero_g1_sum = int(sum(int(v) for v in arm_stats["G1"]["stu_zero_acc_count"]["values"]))
    stu_not_worse_opposite = bool(
        stu_few_delta is not None
        and stu_few_delta >= -0.20
        and stu_overall_delta is not None
        and stu_overall_delta >= -0.30
        and stu_zero_g2_sum <= stu_zero_g1_sum
    )

    g2_checks = {
        "ema_few_mean_delta_ge_0.30": bool(ema_few_delta is not None and ema_few_delta >= 0.30),
        "ema_few_ge_g1_at_least_2_of_3": bool(few_ge_cnt >= 2),
        "ema_overall_mean_delta_ge_neg0.20": bool(ema_overall_delta is not None and ema_overall_delta >= -0.20),
        "ema_zero_classes_total_le_g1": bool(zero_g2_sum <= zero_g1_sum),
        "student_consistent_and_not_worse": stu_not_worse_opposite,
    }
    g2_beats_g1 = all(g2_checks.values())
    pref_cand = "G2" if g2_beats_g1 else "G1"

    cand_overall = float(arm_stats[pref_cand]["ema_test_Overall"]["mean"])
    cand_few = float(arm_stats[pref_cand]["ema_test_Few"]["mean"])
    cand_zero = int(sum(int(v) for v in arm_stats[pref_cand]["ema_zero_acc_count"]["values"]))
    cand_mem = float(arm_stats[pref_cand]["ema_mem_overall"]["mean"])

    v21_overall = float(arm_stats["v2.1"]["ema_test_Overall"]["mean"])
    v22_overall = float(arm_stats["v2.2"]["ema_test_Overall"]["mean"])
    best_base_overall = max(v21_overall, v22_overall)
    v21_few = float(arm_stats["v2.1"]["ema_test_Few"]["mean"])
    v22_few = float(arm_stats["v2.2"]["ema_test_Few"]["mean"])
    v21_zero = int(sum(int(v) for v in arm_stats["v2.1"]["ema_zero_acc_count"]["values"]))
    v22_zero = int(sum(int(v) for v in arm_stats["v2.2"]["ema_zero_acc_count"]["values"]))
    v21_mem = float(arm_stats["v2.1"]["ema_mem_overall"]["mean"])

    overall_gap_vs_best_base = cand_overall - best_base_overall
    has_compensation = (
        cand_few > max(v21_few, v22_few) + 0.15
        or cand_zero < min(v21_zero, v22_zero)
        or (cand_mem < v21_mem - 1.5 and cand_zero <= min(v21_zero, v22_zero) and cand_overall >= best_base_overall - 0.30)
    )
    overall_within_margin = overall_gap_vs_best_base >= -0.30
    candidate_accepted = overall_within_margin and (cand_overall >= best_base_overall - 0.05 or has_compensation)

    if candidate_accepted:
        final_choice = pref_cand
    else:
        final_choice = "v2.2" if v22_overall >= v21_overall and v22_mem_ok(arm_stats) else "v2.1"

    return {
        "g2_vs_g1_checks": g2_checks,
        "g2_vs_g1_metrics": {
            "ema_few_mean_delta": ema_few_delta,
            "ema_few_ge_g1_count": few_ge_cnt,
            "ema_overall_mean_delta": ema_overall_delta,
            "ema_zero_total_g2": zero_g2_sum,
            "ema_zero_total_g1": zero_g1_sum,
            "stu_few_mean_delta": stu_few_delta,
            "stu_overall_mean_delta": stu_overall_delta,
            "stu_zero_total_g2": stu_zero_g2_sum,
            "stu_zero_total_g1": stu_zero_g1_sum,
        },
        "g2_passed_precommitted_gate": g2_beats_g1,
        "preferred_v23_candidate": pref_cand,
        "candidate_vs_baselines": {
            "best_baseline_ema_overall": best_base_overall,
            "candidate_ema_overall": cand_overall,
            "overall_gap_vs_best_baseline": overall_gap_vs_best_base,
            "overall_within_neg0.30_pp": overall_within_margin,
            "has_clear_few_zero_or_mem_compensation": has_compensation,
            "candidate_accepted_over_baselines": candidate_accepted,
        },
        "final_recommended_method": final_choice,
    }


def v22_mem_ok(arm_stats: Dict[str, Dict[str, Dict[str, Any]]]) -> bool:
    return int(sum(int(v) for v in arm_stats["v2.2"]["ema_zero_acc_count"]["values"])) <= int(
        sum(int(v) for v in arm_stats["v2.1"]["ema_zero_acc_count"]["values"])
    )


def verify_and_extract_run(
    arm: str,
    seed: int,
    run_dir: Path,
    *,
    v22_hist_ref: List[Dict[str, Any]],
    posthoc_diag: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate provenance, pairing, and extract saved metrics purely from JSON/CSV."""
    rs = _read_json(run_dir / "run_summary.json")
    ft = _read_json(run_dir / "final_test_metrics.json")
    prov = dict(rs.get("provenance") or {})
    hp = dict(prov.get("hyperparams") or {})
    diag200_path = run_dir / "train_diagnostics" / "epoch_200.json"
    diag200 = _read_json(diag200_path) if diag200_path.is_file() else {}
    hist_path = run_dir / "history.jsonl"
    hist = _read_history(hist_path)
    hist_by_ep = {int(r["epoch"]): r for r in hist}

    is_smoke = "smoke" in run_dir.name.lower() or "smoke_receipt.json" in [p.name for p in run_dir.iterdir()]
    method_mode = rs.get("method_mode") or prov.get("method_mode")
    if method_mode is None and arm == "v2.1" and bool(hp.get("estimator_only", False)):
        method_mode = "v21_estimator_only_historical_seed42"
    obs_sha = rs.get("observed_labels_sha256") or rs.get("regime_manifest_observed_sha256") or prov.get("regime_manifest_observed_sha256")
    idx_sha = rs.get("indices_sha256") or prov.get("indices_sha256")
    init_sha = (
        rs.get("init_model_state_sha256")
        or prov.get("init_model_state_sha256")
        or (prov.get("init") or {}).get("model_state_sha256")
    )
    rs_seed = rs.get("seed", prov.get("seed", hp.get("seed")))
    epochs_completed = int(rs.get("epochs_completed", 0))
    resumed_from_ep = prov.get("resumed_from_epoch")
    v2_dirty = rs.get("v2_source_dirty")
    if v2_dirty is None:
        v2_dirty = prov.get("v2_source_dirty")

    # Checkpoint SHA linkage to final_test_metrics.json
    ckpts = {int(c["epoch"]): c for c in rs.get("checkpoints", [])}
    ep200_meta = ckpts.get(200, {})
    ep160_meta = ckpts.get(160, {})
    ft_matches_ep200 = (
        ft.get("checkpoint_sha256") == ep200_meta.get("sha256")
        and ft.get("model_state_sha256") == ep200_meta.get("model_state_sha256")
        and ft.get("ema_state_sha256") == ep200_meta.get("ema_state_sha256")
    )

    is_resumed_g1_g2 = arm in ("G1", "G2") and seed in (42, 43)
    expected_hist_start = 101 if is_resumed_g1_g2 else 1
    hist_contiguous = sorted(hist_by_ep.keys()) == list(range(expected_hist_start, 201))

    v22_hist_by_ep = {int(r["epoch"]): r for r in v22_hist_ref}
    so_101_160_ok = all(
        hist_by_ep[ep]["sample_order_sha256"] == v22_hist_by_ep[ep]["sample_order_sha256"]
        for ep in range(101, 161)
        if ep in hist_by_ep and ep in v22_hist_by_ep
    )
    so_161_200_ok = all(
        hist_by_ep[ep]["sample_order_sha256"] == v22_hist_by_ep[ep]["sample_order_sha256"]
        for ep in range(161, 201)
        if ep in hist_by_ep and ep in v22_hist_by_ep
    )

    ep160_stu_ok = ep160_meta.get("model_state_sha256") == EXPECTED_EP160_SHAS[seed]["model_state_sha256"]
    ep160_ema_ok = ep160_meta.get("ema_state_sha256") == EXPECTED_EP160_SHAS[seed]["ema_state_sha256"]

    # Cache leakage & telemetry verification for G1 / G2
    leak_ok = True
    first_lookup: Dict[str, Any] = {}
    telem_summary: Dict[str, Any] = {}
    if arm in ("G1", "G2"):
        lk = _read_json(run_dir / "v22_cache_leakage_audit.json")
        lookups = lk.get("epoch_lookups", [])
        first_lookup = lookups[0] if lookups else {}
        leak_ok = bool(
            lk.get("uses_oracle_truth") is False
            and lk.get("all_lookups_strictly_causal") is True
            and len(lookups) == 40
            and int(first_lookup.get("query_epoch", -1)) == 161
            and int(first_lookup.get("used_cur_epoch", -1)) == 160
            and int(first_lookup.get("used_prev_epoch", -1)) == 155
        )
        act = [hist_by_ep[ep] for ep in range(161, 201) if ep in hist_by_ep]
        telem_summary = {
            "raw_beta_mean": float(np.mean([r["v22_raw_beta_mean"] for r in act])),
            "beta_mean": float(np.mean([r["v22_beta_mean"] for r in act])),
            "r_conf_mean": float(np.mean([r["v22_rel_conf_mean"] for r in act])),
            "r_stable_mean": float(np.mean([r["v22_rel_stable_mean"] for r in act])),
            "r_support_mean": float(np.mean([r["v22_rel_support_mean"] for r in act])),
            "loss_cons_mean": float(np.mean([r["loss_cons"] for r in act])),
        }
        if arm == "G1":
            leak_ok = leak_ok and all(float(r.get("v22_rel_support_mean", 0.0)) == 1.0 for r in act)
        else:
            leak_ok = leak_ok and any(float(r.get("v22_rel_support_mean", 1.0)) < 1.0 for r in act)

    expected_mode = {
        "v2.1": ("controlled_v21_estimator_only", "v21_estimator_only_historical_seed42", "estimator_only"),
        "v2.2": ("v22_stabilized",),
        "G1": ("v23_r1_gate_reliability",),
        "G2": ("v23_r2_gate_reliability_support",),
    }[arm]

    idx_arr_sha = (posthoc_diag or {}).get("indices_array_sha256")
    idx_arr_ok = (idx_arr_sha is None) or (idx_arr_sha == EXPECTED_INDICES_ARRAY_SHA256)

    valid = bool(
        not is_smoke
        and rs.get("regime") == "cifar100n_real"
        and (rs_seed is None or int(rs_seed) == seed)
        and method_mode in expected_mode
        and epochs_completed == 200
        and int(rs.get("official_test_opens", -1)) == 1
        and int(ft.get("official_test_opens", -1)) == 1
        and ft.get("test_file_sha256") == EXPECTED_TEST_FILE_SHA256
        and obs_sha == EXPECTED_OBSERVED_SHA256
        and (idx_sha is None or idx_sha == EXPECTED_INDICES_SHA256)
        and idx_arr_ok
        and init_sha == EXPECTED_INIT_MODEL_SHA256[seed]
        and v2_dirty is False
        and ft_matches_ep200
        and hist_contiguous
        and (not is_resumed_g1_g2 or resumed_from_ep == 100)
        and ep160_stu_ok
        and ep160_ema_ok
        and so_101_160_ok
        and (not (arm in ("G1", "G2") and seed in (42, 43)) or so_161_200_ok)
        and leak_ok
    )

    ema_t = ft["ema_teacher"]
    stu_t = ft["student"]
    ema_zero = [i for i, c in enumerate(ema_t["per_class_correct"]) if int(c) == 0]
    stu_zero = [i for i, c in enumerate(stu_t["per_class_correct"]) if int(c) == 0]

    # Mechanism metrics: prefer epoch_200.json for Clean All/Few & Mem All, posthoc_diag for obsFew/NoisyRec
    ema_d200_clean = diag200.get("ema_clean_subset_accuracy", {})
    stu_d200_clean = diag200.get("clean_subset_accuracy", {})
    ema_d200_mem = diag200.get("ema_noisy_subset_wrong_label_memorization_rate", {})
    stu_d200_mem = diag200.get("noisy_subset_wrong_label_memorization_rate", {})

    ph_ema = (posthoc_diag or {}).get("ema_teacher", {})
    ph_stu = (posthoc_diag or {}).get("student", {})

    metrics = {
        "ema_test_Overall": float(ema_t["metrics"]["Overall"]),
        "ema_test_Many": float(ema_t["metrics"]["Many"]),
        "ema_test_Medium": float(ema_t["metrics"]["Medium"]),
        "ema_test_Few": float(ema_t["metrics"]["Few"]),
        "ema_zero_acc_count": len(ema_zero),
        "ema_zero_acc_classes": ema_zero,
        "stu_test_Overall": float(stu_t["metrics"]["Overall"]),
        "stu_test_Many": float(stu_t["metrics"]["Many"]),
        "stu_test_Medium": float(stu_t["metrics"]["Medium"]),
        "stu_test_Few": float(stu_t["metrics"]["Few"]),
        "stu_zero_acc_count": len(stu_zero),
        "stu_zero_acc_classes": stu_zero,
        "ema_clean_overall": ema_d200_clean.get("Overall", {}).get("accuracy_percent", ph_ema.get("clean_overall")),
        "ema_clean_few": ema_d200_clean.get("Few", {}).get("accuracy_percent", ph_ema.get("clean_few")),
        "ema_clean_few_le5": ph_ema.get("clean_few_le5"),
        "ema_mem_overall": ema_d200_mem.get("Overall", {}).get("memorization_rate_percent", ph_ema.get("mem_overall")),
        "ema_mem_obs_few": ph_ema.get("mem_obs_few"),
        "ema_noisy_rec_macro": ph_ema.get("noisy_rec_macro"),
        "ema_noisy_rec_macro_few": ph_ema.get("noisy_rec_macro_few"),
        "ema_noisy_rec_micro_few": ph_ema.get("noisy_rec_micro_few"),
        "ema_noisy_rec_micro": ph_ema.get("noisy_rec_micro"),
        "stu_clean_overall": stu_d200_clean.get("Overall", {}).get("accuracy_percent", ph_stu.get("clean_overall")),
        "stu_clean_few": stu_d200_clean.get("Few", {}).get("accuracy_percent", ph_stu.get("clean_few")),
        "stu_clean_few_le5": ph_stu.get("clean_few_le5"),
        "stu_mem_overall": stu_d200_mem.get("Overall", {}).get("memorization_rate_percent", ph_stu.get("mem_overall")),
        "stu_mem_obs_few": ph_stu.get("mem_obs_few"),
        "stu_noisy_rec_macro": ph_stu.get("noisy_rec_macro"),
        "stu_noisy_rec_macro_few": ph_stu.get("noisy_rec_macro_few"),
        "stu_noisy_rec_micro_few": ph_stu.get("noisy_rec_micro_few"),
        "stu_noisy_rec_micro": ph_stu.get("noisy_rec_micro"),
        "ema_test_per_class": [int(x) for x in ema_t["per_class_correct"]],
        "stu_test_per_class": [int(x) for x in stu_t["per_class_correct"]],
        "critical_classes_posthoc": ph_ema.get("critical_classes"),
        "critical_w_norm": (posthoc_diag or {}).get("critical_w_norm"),
    }

    audit_info = {
        "valid": valid,
        "run_dir": str(run_dir),
        "method_mode": method_mode,
        "seed": seed,
        "git_head": rs.get("git_head") or prov.get("git_head"),
        "v2_source_dirty": v2_dirty,
        "epochs_completed": epochs_completed,
        "resumed_from_epoch": resumed_from_ep,
        "official_test_opens": int(ft.get("official_test_opens", -1)),
        "run_summary_official_test_opens": int(rs.get("official_test_opens", -1)),
        "test_file_sha256": ft.get("test_file_sha256"),
        "observed_labels_sha256": obs_sha,
        "indices_sha256": idx_sha,
        "indices_array_sha256": idx_arr_sha,
        "init_model_state_sha256": init_sha,
        "ep160_match_v22": ep160_stu_ok and ep160_ema_ok,
        "ep101_160_sample_order_match_v22": so_101_160_ok,
        "ep161_200_sample_order_match_v22": so_161_200_ok,
        "final_test_sha_matches_ep200": ft_matches_ep200,
        "history_window": [min(hist_by_ep), max(hist_by_ep)] if hist_by_ep else None,
        "history_contiguous": hist_contiguous,
        "cache_leakage_strictly_causal": leak_ok,
        "first_ep161_lookup": first_lookup,
        "post160_telemetry": telem_summary,
        "ep200_ckpt_sha256": ep200_meta.get("sha256"),
        "v2_source_sha256": rs.get("v2_source_sha256") or prov.get("v2_source_sha256"),
        "v22_config": hp.get("v22_config"),
    }
    return {"audit": audit_info, "metrics": metrics}


def run_multiseed_audit(
    run_dirs: Dict[str, Dict[int, Path]],
    out_dir: Path,
    *,
    posthoc_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    posthoc_data: Dict[str, Any] = _read_json(posthoc_json_path) if (posthoc_json_path and posthoc_json_path.is_file()) else {}
    posthoc_runs = posthoc_data.get("runs", {})
    few_le5_ids = posthoc_data.get("few_clean_kept_le5_class_ids", [])

    v22_hist_by_seed = {
        seed: _read_history(run_dirs["v2.2"][seed] / "history.jsonl")
        for seed in (42, 43, 44)
    }

    records: Dict[str, Dict[int, Dict[str, Any]]] = {}
    all_valid = True
    for arm in ("v2.1", "v2.2", "G1", "G2"):
        records[arm] = {}
        for seed in (42, 43, 44):
            ph = posthoc_runs.get(arm, {}).get(str(seed))
            rec = verify_and_extract_run(
                arm,
                seed,
                run_dirs[arm][seed],
                v22_hist_ref=v22_hist_by_seed[seed],
                posthoc_diag=ph,
            )
            records[arm][seed] = rec
            if not rec["audit"]["valid"]:
                all_valid = False

    # Same-seed G1 vs G2 exact Ep160 & sample order parity
    same_seed_g1_g2_ep160_match = {}
    same_seed_g1_g2_sample_order_match = {}
    for seed in (42, 43, 44):
        g1_rs = _read_json(run_dirs["G1"][seed] / "run_summary.json")
        g2_rs = _read_json(run_dirs["G2"][seed] / "run_summary.json")
        g1_ck = {int(c["epoch"]): c for c in g1_rs["checkpoints"]}[160]
        g2_ck = {int(c["epoch"]): c for c in g2_rs["checkpoints"]}[160]
        same_seed_g1_g2_ep160_match[seed] = (
            g1_ck["model_state_sha256"] == g2_ck["model_state_sha256"]
            and g1_ck["ema_state_sha256"] == g2_ck["ema_state_sha256"]
        )
        h1 = {int(r["epoch"]): r for r in _read_history(run_dirs["G1"][seed] / "history.jsonl")}
        h2 = {int(r["epoch"]): r for r in _read_history(run_dirs["G2"][seed] / "history.jsonl")}
        same_seed_g1_g2_sample_order_match[seed] = all(
            h1[ep]["sample_order_sha256"] == h2[ep]["sample_order_sha256"]
            for ep in range(101, 201)
            if ep in h1 and ep in h2
        )
        if not (same_seed_g1_g2_ep160_match[seed] and same_seed_g1_g2_sample_order_match[seed]):
            all_valid = False

    scalar_keys = [
        ("ema_test_Overall", True),
        ("ema_test_Many", True),
        ("ema_test_Medium", True),
        ("ema_test_Few", True),
        ("ema_zero_acc_count", False),
        ("stu_test_Overall", True),
        ("stu_test_Many", True),
        ("stu_test_Medium", True),
        ("stu_test_Few", True),
        ("stu_zero_acc_count", False),
        ("ema_clean_overall", True),
        ("ema_clean_few", True),
        ("ema_clean_few_le5", True),
        ("ema_mem_overall", False),
        ("ema_mem_obs_few", False),
        ("ema_noisy_rec_macro", True),
        ("ema_noisy_rec_macro_few", True),
        ("ema_noisy_rec_micro_few", True),
        ("ema_noisy_rec_micro", True),
        ("stu_clean_overall", True),
        ("stu_clean_few", True),
        ("stu_clean_few_le5", True),
        ("stu_mem_overall", False),
        ("stu_mem_obs_few", False),
        ("stu_noisy_rec_macro", True),
        ("stu_noisy_rec_macro_few", True),
        ("stu_noisy_rec_micro_few", True),
        ("stu_noisy_rec_micro", True),
    ]

    # Add Few(clean_kept <= 5) TEST mean from per_class_correct if few_le5_ids provided
    for arm in ("v2.1", "v2.2", "G1", "G2"):
        for seed in (42, 43, 44):
            m = records[arm][seed]["metrics"]
            if few_le5_ids:
                m["ema_test_few_le5"] = float(np.mean([m["ema_test_per_class"][c] for c in few_le5_ids]))
                m["stu_test_few_le5"] = float(np.mean([m["stu_test_per_class"][c] for c in few_le5_ids]))
            else:
                m["ema_test_few_le5"] = None
                m["stu_test_few_le5"] = None
    scalar_keys.extend([("ema_test_few_le5", True), ("stu_test_few_le5", True)])

    arm_stats: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm in ("v2.1", "v2.2", "G1", "G2"):
        arm_stats[arm] = {}
        for k, _ in scalar_keys:
            arm_stats[arm][k] = mean_std_ddof1([records[arm][s]["metrics"][k] for s in (42, 43, 44)])

    comparisons = [
        ("G2_vs_G1", "G2", "G1"),
        ("G1_vs_v2.1", "G1", "v2.1"),
        ("G1_vs_v2.2", "G1", "v2.2"),
        ("G2_vs_v2.1", "G2", "v2.1"),
        ("G2_vs_v2.2", "G2", "v2.2"),
    ]
    paired: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for comp_name, cand, base in comparisons:
        paired[comp_name] = {}
        for k, hib in scalar_keys:
            paired[comp_name][k] = paired_stats(
                [records[cand][s]["metrics"][k] for s in (42, 43, 44)],
                [records[base][s]["metrics"][k] for s in (42, 43, 44)],
                higher_is_better=hib,
            )

    selection = evaluate_precommitted_selection(arm_stats, paired["G2_vs_G1"]) if all_valid else {
        "error": "INVALID_RUN_DETECTED",
        "final_recommended_method": "INVALID",
    }

    # Write CSV 1: per-seed & mean±std metrics
    metrics_csv_rows: List[Dict[str, Any]] = []
    for arm in ("v2.1", "v2.2", "G1", "G2"):
        for seed in (42, 43, 44):
            m = records[arm][seed]["metrics"]
            row: Dict[str, Any] = {"method": arm, "seed": str(seed), "valid": records[arm][seed]["audit"]["valid"]}
            for k, _ in scalar_keys:
                row[k] = m[k]
            metrics_csv_rows.append(row)
        mean_row: Dict[str, Any] = {"method": arm, "seed": "mean", "valid": True}
        std_row: Dict[str, Any] = {"method": arm, "seed": "std_ddof1", "valid": True}
        for k, _ in scalar_keys:
            mean_row[k] = arm_stats[arm][k]["mean"]
            std_row[k] = arm_stats[arm][k]["std"]
        metrics_csv_rows.extend([mean_row, std_row])

    with (out_dir / "v23_g1_g2_multiseed_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(metrics_csv_rows)

    # Write CSV 2: paired deltas
    delta_rows: List[Dict[str, Any]] = []
    for comp_name, _, _ in comparisons:
        for k, _ in scalar_keys:
            st = paired[comp_name][k]
            delta_rows.append({
                "comparison": comp_name,
                "metric": k,
                "delta_seed42": st["deltas"][0],
                "delta_seed43": st["deltas"][1],
                "delta_seed44": st["deltas"][2],
                "mean_delta": st["mean_delta"],
                "std_delta": st["std_delta"],
                "win_ratio": st["win_ratio"],
            })
    with (out_dir / "v23_g1_g2_multiseed_paired_deltas.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(delta_rows[0].keys()))
        w.writeheader()
        w.writerows(delta_rows)

    bundle = {
        "experiment": "V23_G1_G2_MULTISEED_CONFIRMATION_20261203",
        "branch": "research/ntc-bcl-v23-g1-g2-multiseed-confirmation-20261203",
        "all_runs_valid": all_valid,
        "same_seed_g1_g2_ep160_match": same_seed_g1_g2_ep160_match,
        "same_seed_g1_g2_sample_order_match": same_seed_g1_g2_sample_order_match,
        "few_clean_kept_le5_class_ids": few_le5_ids,
        "audits": {arm: {str(s): records[arm][s]["audit"] for s in (42, 43, 44)} for arm in ("v2.1", "v2.2", "G1", "G2")},
        "arm_stats": arm_stats,
        "paired_comparisons": paired,
        "precommitted_selection": selection,
    }
    (out_dir / "V23_G1_G2_MULTISEED_AUDIT.json").write_text(
        json.dumps(_sanitize_json(bundle), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    def _fmt(v: Optional[float], dec: int = 2) -> str:
        return "NA" if v is None else f"{v:.{dec}f}"

    def _ms(arm: str, key: str, dec: int = 2) -> str:
        s = arm_stats[arm][key]
        if s["mean"] is None:
            return "NA"
        return f"{s['mean']:.{dec}f} ± {s['std']:.{dec}f}"

    rep: List[str] = [
        "# NTC-BCL V23 G1 / G2 Multi-Seed Confirmation Report (`CIFAR-100N Real`, `Seeds 42 / 43 / 44`)",
        "",
        f"- **工程状态**：`{'VALID' if all_valid else 'INVALID'}`（`all_runs_valid={all_valid}`）",
        "- **注意**：`N = 3` 仅报告均值 ± 样本标准差（`ddof=1`）、逐种子配对差与胜出次数（`3/3`, `2/3`, `1/3`），不做统计显著性检验。",
        "",
        "## 一、四组新增续训与基线工程核验（Seeds 42 / 43 / 44）",
        "",
        "| 方法 | Seed | Valid | Git Head | Dirty | Method Mode | Resumed Ep | Ep160 == v2.2 | Order 101-160 / 161-200 | Causal / No-Oracle | Ep200 Ckpt SHA | TEST Opens |",
        "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    for arm in ("v2.1", "v2.2", "G1", "G2"):
        for s in (42, 43, 44):
            a = records[arm][s]["audit"]
            rep.append(
                f"| `{arm}` | {s} | `{a['valid']}` | `{str(a['git_head'])[:8]}` | `{a['v2_source_dirty']}` | `{a['method_mode']}` | "
                f"`{a['resumed_from_epoch']}` | `{a['ep160_match_v22']}` | "
                f"`{a['ep101_160_sample_order_match_v22']}` / `{a['ep161_200_sample_order_match_v22']}` | "
                f"`{a['cache_leakage_strictly_causal']}` | `{str(a['ep200_ckpt_sha256'])[:12]}` | {a['official_test_opens']} |"
            )

    rep.extend([
        "",
        "## 二、三种子官方 TEST 总表（Mean ± Std, `ddof=1`，单位：%）",
        "",
        "| 方法 | 视角 | Overall | Many | Medium | Few | Few(`<=5`) | 0% 死亡类总数（逐Seed） |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for arm in ("v2.1", "v2.2", "G1", "G2"):
        for pfx, lbl in (("ema", "EMA"), ("stu", "STU")):
            zvals = [int(v) for v in arm_stats[arm][f"{pfx}_zero_acc_count"]["values"]]
            rep.append(
                f"| `{arm}` | {lbl} | {_ms(arm, f'{pfx}_test_Overall')} | {_ms(arm, f'{pfx}_test_Many')} | "
                f"{_ms(arm, f'{pfx}_test_Medium')} | {_ms(arm, f'{pfx}_test_Few')} | {_ms(arm, f'{pfx}_test_few_le5')} | "
                f"{sum(zvals)} ({zvals}) |"
            )

    rep.extend([
        "",
        "## 三、逐种子详细 TEST 与 Ep 200 训练机制指标",
        "",
        "| 方法 | Seed | EMA TEST (O / Ma / Me / Fe) | 0%类 ID | STU TEST (O / Ma / Me / Fe) | EMA Clean All / Few | EMA Mem All↓ / obsFew↓ | EMA NoisyRec Mac / FewMac / FewMic(n=141) |",
        "| --- | ---: | --- | --- | --- | --- | --- | --- |",
    ])
    for arm in ("v2.1", "v2.2", "G1", "G2"):
        for s in (42, 43, 44):
            m = records[arm][s]["metrics"]
            rep.append(
                f"| `{arm}` | {s} | {m['ema_test_Overall']:.2f} / {m['ema_test_Many']:.2f} / {m['ema_test_Medium']:.2f} / {m['ema_test_Few']:.2f} | "
                f"`{m['ema_zero_acc_classes'] or '0'}` | "
                f"{m['stu_test_Overall']:.2f} / {m['stu_test_Many']:.2f} / {m['stu_test_Medium']:.2f} / {m['stu_test_Few']:.2f} | "
                f"{_fmt(m['ema_clean_overall'])} / {_fmt(m['ema_clean_few'])} | "
                f"{_fmt(m['ema_mem_overall'])} / {_fmt(m['ema_mem_obs_few'])} | "
                f"{_fmt(m['ema_noisy_rec_macro'])} / {_fmt(m['ema_noisy_rec_macro_few'])} / {_fmt(m['ema_noisy_rec_micro_few'])} |"
            )

    rep.extend([
        "",
        "## 四、关键机制指标三种子均值 ± 标准差（EMA & Student）",
        "",
        "| 方法 | 视角 | Clean All | Clean Few | Clean Few(`<=5`) | Mem All↓ | Mem obsFew↓ | NoisyRec Mac↑ | NoisyRec FewMac (诊断) | NoisyRec FewMic(141)↑ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ("v2.1", "v2.2", "G1", "G2"):
        for pfx, lbl in (("ema", "EMA"), ("stu", "STU")):
            rep.append(
                f"| `{arm}` | {lbl} | {_ms(arm, f'{pfx}_clean_overall')} | {_ms(arm, f'{pfx}_clean_few')} | "
                f"{_ms(arm, f'{pfx}_clean_few_le5')} | {_ms(arm, f'{pfx}_mem_overall')} | {_ms(arm, f'{pfx}_mem_obs_few')} | "
                f"{_ms(arm, f'{pfx}_noisy_rec_macro')} | {_ms(arm, f'{pfx}_noisy_rec_macro_few')} | {_ms(arm, f'{pfx}_noisy_rec_micro_few')} |"
            )

    rep.extend([
        "",
        "## 五、配对差值表（Paired Deltas: 逐种子 S42 / S43 / S44，均值，胜出）",
        "",
        "| 对比 | 指标 | S42 / S43 / S44 差值 (pp) | 平均差值 (pp) | 胜出 |",
        "| --- | --- | --- | ---: | ---: |",
    ])
    for comp_name, _, _ in comparisons:
        for k in (
            "ema_test_Overall",
            "ema_test_Many",
            "ema_test_Medium",
            "ema_test_Few",
            "ema_test_few_le5",
            "stu_test_Overall",
            "stu_test_Few",
            "ema_clean_few",
            "ema_mem_overall",
            "ema_mem_obs_few",
            "ema_noisy_rec_macro",
            "ema_noisy_rec_macro_few",
            "ema_noisy_rec_micro_few",
        ):
            st = paired[comp_name][k]
            ds = " / ".join(_fmt(d) if d is None else f"{d:+.2f}" for d in st["deltas"])
            md = "NA" if st["mean_delta"] is None else f"{st['mean_delta']:+.2f}"
            rep.append(f"| `{comp_name}` | `{k}` | {ds} | {md} | {st['win_ratio']} |")

    rep.extend([
        "",
        "## 六、重点个体类别 TEST 表现（`class 89 / 85 / 96 / 55 / 86`，EMA TEST %）",
        "",
        "| Class | Seed | `v2.1` | `v2.2` | `G1` | `G2` |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cid in (89, 85, 96, 55, 86):
        for s in (42, 43, 44):
            rep.append(
                f"| {cid} | {s} | "
                f"{records['v2.1'][s]['metrics']['ema_test_per_class'][cid]} | "
                f"{records['v2.2'][s]['metrics']['ema_test_per_class'][cid]} | "
                f"{records['G1'][s]['metrics']['ema_test_per_class'][cid]} | "
                f"{records['G2'][s]['metrics']['ema_test_per_class'][cid]} |"
            )

    rep.extend([
        "",
        "## 七、按 Section 10 预先固定规则的选型核验",
        "",
        f"- **最终推荐方法（严格按既定门槛自动判定）**：**`{selection.get('final_recommended_method')}`**",
        f"- `G2 vs G1` 门槛核验：`{json.dumps(selection.get('g2_vs_g1_checks'), ensure_ascii=False)}`",
        f"- `G2 vs G1` 关键数值：`{json.dumps(selection.get('g2_vs_g1_metrics'), ensure_ascii=False)}`",
        f"- 优先候选 vs `v2.1 / v2.2` 对比：`{json.dumps(selection.get('candidate_vs_baselines'), ensure_ascii=False)}`",
    ])

    (out_dir / "V23_G1_G2_MULTISEED_CONFIRMATION_REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"Saved multi-seed audit deliverables to {out_dir}")
    print(f"all_runs_valid={all_valid}, final_recommended_method={selection.get('final_recommended_method')}")
    return bundle


def main() -> None:
    run_dirs = default_run_dirs(OUT_ROOT)
    posthoc_json = OUT_ROOT / "posthoc_mechanism_diag.json"
    run_multiseed_audit(
        run_dirs,
        OUT_ROOT,
        posthoc_json_path=posthoc_json if posthoc_json.is_file() else None,
    )


if __name__ == "__main__":
    main()
