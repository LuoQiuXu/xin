"""Strict paired multi-seed audit tool (Smoke & Formal) for NTC-BCL v2 vs v2.1 Estimator-only.

Safety invariants:
1. Never imports or reads regime `truth/` directories or labels.
2. Never opens CIFAR-100 official TEST binary files or runs model inference.
3. Never averages across seeds if ANY per-seed pairing or integrity hash check fails.
4. Treats n=3 strictly as descriptive stability summary (mean, sample std ddof=1, paired diffs),
   never cherry-picking seeds and never claiming statistical significance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from BCL_AUDIT.cifar100lt.data import cifar100lt_class_counts
from BCL_LTN.make_noisy_lt import group_class_ids

SEED42_FILE_SHA256 = "6a86b7fe21062c079970856f08489c844543942ae260291c87e518572a3e2421"
SEED42_MODEL_SHA256 = "11c52fe9e2b082b0c36ef025f19ae2d963dbc19c456e0d5aa17aac14fffdf440"
FIXED_INDICES_SHA256 = "be73a9441289dbadec4190c8c30a1bfc551434f17b33f6dc0ceea7fb77340ac7"
HISTORICAL_SEED42_HEADS = {
    "bc222c341463b6aaf98fe039adb98527c76cbcb8",
    "fef72e3d4c878f584d0b0ba39ef6a154f3fdfaf0",
}
DEFAULT_SEEDS = (42, 43, 44)
TARGET_CKPT_EPOCHS = (40, 100, 160, 180, 200)
DIAG_AUDIT_EPOCHS = (160, 180, 200)
GROUPS = ("Overall", "Many", "Medium", "Few")


def _main_repo_root() -> Path:
    if ROOT.parent.name == ".worktrees":
        return ROOT.parent.parent
    return ROOT


def _resolve_existing_dir(rel_path: str, probe_rel: str = "") -> Path:
    candidate = ROOT / rel_path
    c_probe = candidate / probe_rel if probe_rel else candidate
    if c_probe.exists():
        return candidate
    main_candidate = _main_repo_root() / rel_path
    m_probe = main_candidate / probe_rel if probe_rel else main_candidate
    if m_probe.exists():
        return main_candidate
    return candidate


def _resolve_existing_run_dir(rel_path: str) -> Path:
    candidate = ROOT / rel_path
    if (candidate / "run_summary.json").is_file() and (candidate / "history.jsonl").is_file():
        return candidate
    main_candidate = _main_repo_root() / rel_path
    if main_candidate.is_dir():
        return main_candidate
    return candidate


def _read_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _mean_std(values: Sequence[float]) -> Dict[str, Optional[float]]:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean": None, "std_ddof1": None, "min": None, "max": None}
    std = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {
        "n": len(vals),
        "mean": float(statistics.mean(vals)),
        "std_ddof1": float(std),
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def _first_present(d: Optional[Dict[str, object]], keys: Sequence[str]):
    if not d:
        return None
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _extract_receipt_hashes(receipt: Dict[str, object]) -> Dict[str, object]:
    prov = receipt.get("provenance") or {}
    init = prov.get("init") or {}
    return {
        "regime": receipt.get("regime", prov.get("regime")),
        "seed": _first_present(receipt, ("seed",)) or _first_present(prov, ("seed",)),
        "init_model_state_sha256": _first_present(
            receipt, ("init_model_state_sha256",)
        )
        or _first_present(prov, ("init_model_state_sha256",))
        or init.get("model_state_sha256"),
        "init_file_sha256": _first_present(receipt, ("init_file_sha256",))
        or _first_present(prov, ("init_file_sha256",))
        or init.get("file_sha256"),
        "regime_manifest_observed_sha256": _first_present(
            receipt, ("regime_manifest_observed_sha256",)
        )
        or _first_present(prov, ("regime_manifest_observed_sha256",)),
        "indices_sha256": _first_present(receipt, ("indices_sha256",))
        or _first_present(prov, ("indices_sha256",)),
        "observed_labels_sha256": _first_present(receipt, ("observed_labels_sha256",))
        or _first_present(prov, ("observed_labels_sha256",))
        or _first_present(prov, ("regime_manifest_observed_sha256",)),
        "g5_mode": _first_present(prov, ("g5_mode",))
        or _first_present(prov.get("hyperparams"), ("g5_mode",)),
    }


def _compare_smoke_phase(
    leg_phase: Dict[str, object], est_phase: Dict[str, object], phase_name: str, errors: List[str]
) -> Dict[str, object]:
    diffs = []
    if leg_phase.get("epoch_seed") != est_phase.get("epoch_seed"):
        diffs.append(f"{phase_name}.epoch_seed mismatch")
    if not math.isclose(
        float(leg_phase.get("lr", float("nan"))),
        float(est_phase.get("lr", float("nan"))),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        diffs.append(f"{phase_name}.lr mismatch")
    if leg_phase.get("identity") != est_phase.get("identity"):
        diffs.append(f"{phase_name}.identity mismatch")
    if leg_phase.get("raw_three_view_logits_sha256") != est_phase.get("raw_three_view_logits_sha256"):
        diffs.append(f"{phase_name}.raw_three_view_logits_sha256 mismatch")
    if leg_phase.get("actual_calls") != est_phase.get("actual_calls"):
        diffs.append(f"{phase_name}.actual_calls mismatch")
    for loss_key in ("loss_lc", "loss_bcl"):
        if not math.isclose(
            float(leg_phase.get(loss_key, float("nan"))),
            float(est_phase.get(loss_key, float("nan"))),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            diffs.append(f"{phase_name}.{loss_key} mismatch")
    errors.extend(diffs)
    return {
        "matched": len(diffs) == 0,
        "epoch_seed": leg_phase.get("epoch_seed"),
        "lr": leg_phase.get("lr"),
        "augmented_views_sha256": (leg_phase.get("identity") or {}).get("augmented_views_sha256"),
        "raw_three_view_logits_sha256": leg_phase.get("raw_three_view_logits_sha256"),
        "loss_lc": leg_phase.get("loss_lc"),
        "loss_bcl": leg_phase.get("loss_bcl"),
        "actual_calls": leg_phase.get("actual_calls"),
        "mismatches": diffs,
    }


def _check_smoke_baseline_regression(
    current: Dict[str, object], baseline: Dict[str, object], label: str, errors: List[str]
) -> None:
    cur_h = _extract_receipt_hashes(current)
    base_h = _extract_receipt_hashes(baseline)
    if cur_h["init_model_state_sha256"] != base_h["init_model_state_sha256"]:
        errors.append(f"{label} Seed42 baseline init.model_state_sha256 changed")
    if int(current.get("official_test_opens", -1)) != 0 or int(current.get("truth_opens", -1)) != 0:
        errors.append(f"{label} Seed42 smoke opened test or truth")
    for phase in ("warmup_instance", "semantic_active"):
        cp = (current.get("phases") or {}).get(phase) or {}
        bp = (baseline.get("phases") or {}).get(phase) or {}
        if cp.get("epoch_seed") != bp.get("epoch_seed"):
            errors.append(f"{label} Seed42 {phase}.epoch_seed differs from baseline")
        if cp.get("identity") != bp.get("identity"):
            errors.append(f"{label} Seed42 {phase}.identity differs from baseline")
        if cp.get("raw_three_view_logits_sha256") != bp.get("raw_three_view_logits_sha256"):
            errors.append(f"{label} Seed42 {phase}.raw_three_view_logits_sha256 differs from baseline")
        if cp.get("actual_calls") != bp.get("actual_calls"):
            errors.append(f"{label} Seed42 {phase}.actual_calls differs from baseline")
        for loss_key in ("loss_lc", "loss_bcl"):
            if not math.isclose(
                float(cp.get(loss_key, float("nan"))),
                float(bp.get(loss_key, float("nan"))),
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                errors.append(f"{label} Seed42 {phase}.{loss_key} differs from baseline")


def run_smoke_pairing_audit(
    *,
    smoke_root: Path,
    output_dir: Optional[Path] = None,
    verify_seed42_regression: bool = True,
    seed42_legacy_baseline: Optional[Path] = None,
    seed42_est_baseline: Optional[Path] = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    write_artifacts: bool = True,
) -> Dict[str, object]:
    """Verify 6 GPU Smoke receipts and same-seed pairing invariants."""
    out_dir = output_dir or smoke_root
    errors: List[str] = []
    per_seed: Dict[str, object] = {}
    init_shas_by_seed: Dict[int, str] = {}
    dataset_hashes: List[Tuple[int, str, object, object, object]] = []

    for seed in seeds:
        leg_path = smoke_root / f"seed{seed}" / "legacy_v2" / "smoke_receipt.json"
        est_path = smoke_root / f"seed{seed}" / "estimator_only" / "smoke_receipt.json"
        seed_errors: List[str] = []
        if not leg_path.is_file() or not est_path.is_file():
            if not leg_path.is_file():
                seed_errors.append(f"Missing {leg_path}")
            if not est_path.is_file():
                seed_errors.append(f"Missing {est_path}")
            errors.extend(seed_errors)
            per_seed[str(seed)] = {"passed": False, "errors": seed_errors}
            continue

        leg = _read_json(leg_path)
        est = _read_json(est_path)
        lh = _extract_receipt_hashes(leg)
        eh = _extract_receipt_hashes(est)

        for tag, r, h in (("legacy_v2", leg, lh), ("estimator_only", est, eh)):
            if not r.get("passed", False):
                seed_errors.append(f"seed{seed}/{tag} passed != true")
            if int(r.get("official_test_opens", -1)) != 0:
                seed_errors.append(f"seed{seed}/{tag} official_test_opens != 0")
            if int(r.get("truth_opens", -1)) != 0:
                seed_errors.append(f"seed{seed}/{tag} truth_opens != 0")
            if str(h.get("g5_mode")) != "off":
                seed_errors.append(f"seed{seed}/{tag} g5_mode != off ({h.get('g5_mode')})")
            if h.get("seed") != seed:
                seed_errors.append(f"seed{seed}/{tag} seed={h.get('seed')} != {seed}")
            if str(h.get("regime")) != "cifar100n_real":
                seed_errors.append(f"seed{seed}/{tag} regime={h.get('regime')} != cifar100n_real")

        if lh["init_model_state_sha256"] != eh["init_model_state_sha256"]:
            seed_errors.append(f"seed{seed} init_model_state_sha256 mismatch")
        if seed == 42 and lh["init_model_state_sha256"] != SEED42_MODEL_SHA256:
            seed_errors.append(f"seed42 init_model_state_sha256 != {SEED42_MODEL_SHA256}")
        init_shas_by_seed[seed] = str(lh["init_model_state_sha256"])

        for h in (lh, eh):
            dataset_hashes.append(
                (
                    seed,
                    str(h["regime"]),
                    h["regime_manifest_observed_sha256"],
                    h["indices_sha256"],
                    h["observed_labels_sha256"],
                )
            )

        leg_sem = (leg.get("phases") or {}).get("semantic_active") or {}
        est_sem = (est.get("phases") or {}).get("semantic_active") or {}
        leg_em = leg_sem.get("em_check") or leg_sem.get("em_test") or {}
        est_em = est_sem.get("em_check") or est_sem.get("em_test") or {}
        if leg_em.get("em_mode") != "legacy_v2" or leg_em.get("calibration_applied") is not False:
            seed_errors.append(f"seed{seed} legacy smoke missing em_mode=legacy_v2 / calibration_applied=false")
        if est_em.get("em_mode") != "controlled_v21" or est_em.get("calibration_applied") is not True:
            seed_errors.append(f"seed{seed} estimator_only smoke missing controlled_v21 / calibration_applied=true")

        phase_cmp = {}
        for phase in ("warmup_instance", "semantic_active"):
            phase_cmp[phase] = _compare_smoke_phase(
                (leg.get("phases") or {}).get(phase) or {},
                (est.get("phases") or {}).get(phase) or {},
                f"seed{seed}.{phase}",
                seed_errors,
            )

        if verify_seed42_regression and seed == 42:
            b_leg = seed42_legacy_baseline or (
                ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V2_cifar100n_real_seed42_smoke_20261127" / "smoke_receipt.json"
            )
            b_est = seed42_est_baseline or (
                ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_ESTIMATOR_ONLY_cifar100n_real_smoke_20261201" / "smoke_receipt.json"
            )
            if not b_leg.is_file() or not b_est.is_file():
                seed_errors.append("Seed42 smoke baseline receipt missing for regression check")
            else:
                _check_smoke_baseline_regression(leg, _read_json(b_leg), "legacy_v2", seed_errors)
                _check_smoke_baseline_regression(est, _read_json(b_est), "estimator_only", seed_errors)

        errors.extend(seed_errors)
        per_seed[str(seed)] = {
            "passed": len(seed_errors) == 0,
            "seed": seed,
            "init_model_state_sha256": lh["init_model_state_sha256"],
            "init_file_sha256": lh["init_file_sha256"],
            "observed_labels_sha256": lh["observed_labels_sha256"],
            "indices_sha256": lh["indices_sha256"],
            "legacy_em_mode": leg_em.get("em_mode"),
            "estimator_only_em_mode": est_em.get("em_mode"),
            "phases": phase_cmp,
            "errors": seed_errors,
        }

    distinct_init_count = len(set(init_shas_by_seed.values()))
    if len(init_shas_by_seed) == len(seeds) and distinct_init_count != len(seeds):
        errors.append(
            f"Seeds must have distinct init_model_state_sha256, found {distinct_init_count}/{len(seeds)}"
        )
    if dataset_hashes:
        ref_data = dataset_hashes[0][1:]
        for entry in dataset_hashes[1:]:
            if entry[1:] != ref_data:
                errors.append(f"Dataset hash mismatch on seed{entry[0]}: {entry[1:]} != {ref_data}")

    status = "PASSED" if not errors else "FAILED"
    summary = {
        "mode": "smoke",
        "status": status,
        "seeds": list(seeds),
        "distinct_init_sha256_count": distinct_init_count,
        "init_sha256_by_seed": {str(k): v for k, v in sorted(init_shas_by_seed.items())},
        "per_seed": per_seed,
        "errors": errors,
    }
    if write_artifacts:
        _write_json(out_dir / "smoke_pairing_audit.json", summary)

        lines = [
            "# Paired Seed Smoke Audit Report",
            "",
            f"- Status: **{status}**",
            f"- Distinct init SHAs across seeds `{list(seeds)}`: `{distinct_init_count}/{len(seeds)}`",
            "",
            "| Seed | Init Model SHA256 (prefix) | Warmup Identical | Semantic Identical | Warmup EpochSeed | Semantic EpochSeed | Status |",
            "| ---: | --- | --- | --- | ---: | ---: | --- |",
        ]
        for seed in seeds:
            ps = per_seed.get(str(seed), {})
            ph = ps.get("phases") or {}
            w = ph.get("warmup_instance") or {}
            s = ph.get("semantic_active") or {}
            lines.append(
                f"| {seed} | `{str(ps.get('init_model_state_sha256', '-'))[:16]}` | "
                f"`{w.get('matched', False)}` | `{s.get('matched', False)}` | "
                f"`{w.get('epoch_seed', '-')}` | `{s.get('epoch_seed', '-')}` | "
                f"`{'PASS' if ps.get('passed') else 'FAIL'}` |"
            )
        if errors:
            lines.extend(["", "## Errors", ""])
            lines.extend(f"- {e}" for e in errors)
        (out_dir / "SMOKE_PAIRING_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if errors:
        raise RuntimeError(f"Smoke pairing audit failed with {len(errors)} error(s): {errors[0]}")
    return summary


def _resolve_seed_for_run(
    run_dir: Path, run_summary: Dict[str, object], history_rows: List[Dict[str, object]], expected_seed: int
) -> Tuple[Optional[int], str]:
    prov = run_summary.get("provenance") or {}
    top_seed = run_summary.get("seed")
    prov_seed = prov.get("seed")
    if top_seed is not None or prov_seed is not None:
        resolved = int(top_seed if top_seed is not None else prov_seed)
        if top_seed is not None and prov_seed is not None and int(top_seed) != int(prov_seed):
            return None, f"{run_dir}: conflicting top-level seed ({top_seed}) vs provenance.seed ({prov_seed})"
        if resolved != expected_seed:
            return None, f"{run_dir}: seed {resolved} != expected {expected_seed}"
        return resolved, "explicit"

    # Legacy Seed-42 run_summary.json written before explicit top-level seed parameterization:
    # confirm strictly from recorded init artifact source, SHAs, and epoch_seed history (never guess).
    init = prov.get("init") or {}
    init_src = Path(str(init.get("source", ""))).name
    init_file_sha = init.get("file_sha256")
    init_model_sha = init.get("model_state_sha256")
    ep1_seed = history_rows[0].get("epoch_seed") if history_rows else None
    if (
        expected_seed == 42
        and init_src == "init_seed42.pth"
        and init_file_sha == SEED42_FILE_SHA256
        and init_model_sha == SEED42_MODEL_SHA256
        and ep1_seed == 4200000
    ):
        return 42, "verified_legacy_seed42_init_and_epoch_seed"
    return None, f"{run_dir}: missing seed metadata and failed Seed-42 provenance proof"


def _read_jsonl(path: Path) -> List[Dict[str, object]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _load_train_diagnostics(run_dir: Path) -> Dict[int, Dict[str, object]]:
    out: Dict[int, Dict[str, object]] = {}
    for ep in DIAG_AUDIT_EPOCHS:
        ep_json = run_dir / "train_diagnostics" / f"epoch_{ep:03d}.json"
        if ep_json.is_file():
            data = _read_json(ep_json)
            out[ep] = {
                "student_clean": {
                    g: float(data["clean_subset_accuracy"][g]["accuracy_percent"]) for g in GROUPS
                },
                "student_mem": {
                    g: float(data["noisy_subset_wrong_label_memorization_rate"][g]["memorization_rate_percent"])
                    for g in GROUPS
                },
                "ema_clean": {
                    g: float(data["ema_clean_subset_accuracy"][g]["accuracy_percent"]) for g in GROUPS
                },
                "ema_mem": {
                    g: float(data["ema_noisy_subset_wrong_label_memorization_rate"][g]["memorization_rate_percent"])
                    for g in GROUPS
                },
            }
    csv_path = run_dir / "train_diagnostics.csv"
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                ep = int(row["epoch"])
                if ep in DIAG_AUDIT_EPOCHS and ep not in out:
                    out.setdefault(ep, {"student_clean": {}, "student_mem": {}, "ema_clean": None, "ema_mem": None})
                if ep in out and isinstance(out[ep].get("student_clean"), dict) and len(out[ep]["student_clean"]) < len(GROUPS):
                    grp = row["clean_source_group"]
                    out[ep]["student_clean"][grp] = float(row["clean_accuracy_pct"])
                    out[ep]["student_mem"][grp] = float(row["wrong_label_memorization_pct"])
    return out


def _load_final_estimator_metrics(run_dir: Path) -> Dict[str, Optional[float]]:
    audit_path = run_dir / "online_em_truth_audit.json"
    rows = (_read_json(audit_path).get("rows") or []) if audit_path.is_file() else []
    last = rows[-1] if rows else {}
    group_csv = run_dir / "online_em_group_trajectory.csv"
    last_csv: Dict[str, str] = {}
    if group_csv.is_file():
        with group_csv.open("r", encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
            if csv_rows:
                last_csv = csv_rows[-1]

    def _fval(v) -> Optional[float]:
        return None if v is None or v == "" else float(v)

    return {
        "em_epoch": int(last["epoch"]) if "epoch" in last else None,
        "realized_noise_rate": _fval(last.get("realized_noise_rate")),
        "raw_estimated_noise_rate": _fval(last.get("raw_estimated_noise_rate")),
        "blended_estimated_noise_rate": _fval(last.get("blended_estimated_noise_rate")),
        "blended_T_mae": _fval(last.get("blended_T_mae")),
        "blended_T_diag_mae": _fval(last.get("blended_T_diag_mae")),
        "blended_row_tv_mean": _fval(last.get("blended_row_tv_mean"))
        or _fval(last_csv.get("blended_Row_TV_emp")),
        "blended_prior_mae": _fval(last.get("blended_prior_mae")),
        "blended_prior_kl": _fval(last.get("blended_prior_kl")),
        "blended_many_T_diag_mae": _fval(last.get("blended_many_T_diag_mae"))
        or _fval(last_csv.get("blended_many_diag_mae")),
        "blended_med_T_diag_mae": _fval(last.get("blended_med_T_diag_mae"))
        or _fval(last_csv.get("blended_med_diag_mae")),
        "blended_few_T_diag_mae": _fval(last.get("blended_few_T_diag_mae"))
        or _fval(last_csv.get("blended_few_diag_mae")),
        "blended_many_row_tv_mean": _fval(last.get("blended_many_row_tv_mean")),
        "blended_med_row_tv_mean": _fval(last.get("blended_med_row_tv_mean")),
        "blended_few_row_tv_mean": _fval(last.get("blended_few_row_tv_mean")),
        "blended_many_prior_mae": _fval(last.get("blended_many_prior_mae")),
        "blended_med_prior_mae": _fval(last.get("blended_med_prior_mae")),
        "blended_few_prior_mae": _fval(last.get("blended_few_prior_mae")),
    }


def _few_class_distribution(per_class_correct: Sequence[int], few_ids: Sequence[int]) -> Dict[str, object]:
    # CIFAR-100 official TEST has 100 examples per class -> exact percentage equals correct count.
    values = {int(cid): float(per_class_correct[int(cid)]) for cid in few_ids}
    accs = list(values.values())
    sorted_vals = sorted(accs)
    return {
        "num_few_classes": len(accs),
        "per_class_accuracy_pct": {str(cid): values[cid] for cid in sorted(values)},
        "min_accuracy_pct": float(min(accs)),
        "median_accuracy_pct": float(statistics.median(accs)),
        "mean_accuracy_pct": float(statistics.mean(accs)),
        "max_accuracy_pct": float(max(accs)),
        "classes_below_10pct_count": int(sum(1 for a in accs if a < 10.0)),
        "classes_zero_pct_count": int(sum(1 for a in accs if a == 0.0)),
        "worst_5_class_accs": sorted_vals[:5],
    }


def _extract_indices_array_sha256(run_dir: Path) -> Optional[str]:
    pred_path = run_dir / "train_predictions" / "epoch_200.npz"
    if not pred_path.is_file():
        return None
    with np.load(pred_path, allow_pickle=False) as saved:
        if "original_train_index" not in saved.files:
            return None
        idx_arr = np.ascontiguousarray(saved["original_train_index"].astype(np.int64))
    return hashlib.sha256(idx_arr.tobytes()).hexdigest()


def _verify_method_identity(
    summary: Dict[str, object],
    history: List[Dict[str, object]],
    expected_seed: int,
    method_label: str,
    is_historical_seed42: bool,
    errors: List[str],
) -> Dict[str, object]:
    prov = summary.get("provenance") or {}
    hp = prov.get("hyperparams") or {}
    em_rows = [
        (int(row.get("epoch", -1)), row["em_update"])
        for row in history
        if row.get("em_update") is not None
    ]

    for row in history:
        if row.get("g5_active") is True:
            errors.append(
                f"seed{expected_seed}/{method_label}: epoch {row.get('epoch')} had g5_active=True"
            )
            break
        row_g5 = row.get("g5_mode")
        if row_g5 is not None and str(row_g5) != "off":
            errors.append(
                f"seed{expected_seed}/{method_label}: epoch {row.get('epoch')} had g5_mode={row_g5}"
            )
            break

    tb = hp.get("transition_blend")
    if tb is None or not math.isclose(float(tb), 0.35, rel_tol=0.0, abs_tol=1e-12):
        errors.append(
            f"seed{expected_seed}/{method_label}: expected hyperparams.transition_blend=0.35, got {tb}"
        )

    if method_label == "legacy_v2":
        if is_historical_seed42:
            forbidden_hp = (
                "estimator_only",
                "module_a_mode",
                "module_b",
                "g5_mode",
                "prior_calibration_transition_source",
                "prior_calibration_lambda_h",
            )
            present_forbidden = [k for k in forbidden_hp if k in hp]
            if present_forbidden:
                errors.append(
                    f"seed{expected_seed}/legacy_v2: historical baseline unexpectedly contains {present_forbidden}"
                )
            for ep, em in em_rows:
                if (
                    em.get("module_a") is not None
                    or em.get("prior_calibration") is not None
                    or em.get("g5_update") is not None
                ):
                    errors.append(
                        f"seed{expected_seed}/legacy_v2: epoch {ep} em_update unexpectedly enabled v2.1/G5 module"
                    )
                    break
            return {
                "method_mode": "legacy_v2",
                "historical_baseline": True,
                "piw_applied": False,
                "prior_calibration_applied": False,
                "module_a_mode": "none",
                "g5_mode": "off",
                "transition_blend": tb,
            }

        for container_name, d in (("run_summary", summary), ("provenance", prov), ("hyperparams", hp)):
            if d.get("em_mode") != "legacy_v2":
                errors.append(
                    f"seed{expected_seed}/legacy_v2: {container_name}.em_mode={d.get('em_mode')} != legacy_v2"
                )
            if d.get("PiW_applied") is not False:
                errors.append(
                    f"seed{expected_seed}/legacy_v2: {container_name}.PiW_applied={d.get('PiW_applied')} != False"
                )
            if d.get("prior_calibration_applied") is not False:
                errors.append(
                    f"seed{expected_seed}/legacy_v2: {container_name}.prior_calibration_applied={d.get('prior_calibration_applied')} != False"
                )
            if d.get("legacy_v2_em") is not True:
                errors.append(
                    f"seed{expected_seed}/legacy_v2: {container_name}.legacy_v2_em={d.get('legacy_v2_em')} != True"
                )
        for container_name, d in (("run_summary", summary), ("provenance", prov)):
            if d.get("method_mode") != "legacy_v2":
                errors.append(
                    f"seed{expected_seed}/legacy_v2: {container_name}.method_mode={d.get('method_mode')} != legacy_v2"
                )
        if prov.get("module_a_mode") != "none" or hp.get("module_a_mode") != "none":
            errors.append(
                f"seed{expected_seed}/legacy_v2: module_a_mode must be 'none' (prov={prov.get('module_a_mode')}, hp={hp.get('module_a_mode')})"
            )
        if prov.get("g5_mode") != "off" or hp.get("g5_mode") != "off":
            errors.append(
                f"seed{expected_seed}/legacy_v2: g5_mode must be 'off' (prov={prov.get('g5_mode')}, hp={hp.get('g5_mode')})"
            )
        if hp.get("estimator_only") is not False:
            errors.append(
                f"seed{expected_seed}/legacy_v2: hyperparams.estimator_only must be False"
            )
        if hp.get("prior_calibration_transition_source") != "not_applied_legacy_v2":
            errors.append(
                f"seed{expected_seed}/legacy_v2: prior_calibration_transition_source={hp.get('prior_calibration_transition_source')} != not_applied_legacy_v2"
            )
        if not em_rows:
            errors.append(f"seed{expected_seed}/legacy_v2: no em_update rows found in history")
        for ep, em in em_rows:
            if (
                em.get("em_mode") != "legacy_v2"
                or em.get("piw_applied") is not False
                or em.get("calibration_applied") is not False
                or em.get("calibration_transition_source") != "not_applied_legacy_v2"
                or em.get("module_a") is not None
                or em.get("g5_update") is not None
            ):
                errors.append(
                    f"seed{expected_seed}/legacy_v2: epoch {ep} em_update violates legacy identity"
                )
                break
        return {
            "method_mode": "legacy_v2",
            "historical_baseline": False,
            "piw_applied": False,
            "prior_calibration_applied": False,
            "module_a_mode": "none",
            "g5_mode": "off",
            "transition_blend": tb,
        }

    # Estimator-only checks (both historical fef72e3 Seed 42 and new Seed 42/43/44).
    if hp.get("estimator_only") is not True:
        errors.append(f"seed{expected_seed}/estimator_only: hyperparams.estimator_only != True")
    if hp.get("module_a_mode") != "a3_soft_nojs_continuous":
        errors.append(
            f"seed{expected_seed}/estimator_only: hyperparams.module_a_mode={hp.get('module_a_mode')} != a3_soft_nojs_continuous"
        )
    if hp.get("prior_calibration_transition_source") != "raw":
        errors.append(
            f"seed{expected_seed}/estimator_only: prior_calibration_transition_source={hp.get('prior_calibration_transition_source')} != raw"
        )
    if hp.get("module_b") != "PiW(raw_S)+KL-Hellinger_prior_calibration+safe_floor":
        errors.append(
            f"seed{expected_seed}/estimator_only: unexpected module_b={hp.get('module_b')}"
        )
    if hp.get("g5_mode") != "off":
        errors.append(f"seed{expected_seed}/estimator_only: hyperparams.g5_mode={hp.get('g5_mode')} != off")
    if not math.isclose(float(hp.get("prior_calibration_lambda_h", float("nan"))), 1.0, rel_tol=0.0, abs_tol=1e-12):
        errors.append(
            f"seed{expected_seed}/estimator_only: prior_calibration_lambda_h={hp.get('prior_calibration_lambda_h')} != 1.0"
        )
    if not math.isclose(float(hp.get("prior_min_count", float("nan"))), 5.0, rel_tol=0.0, abs_tol=1e-12):
        errors.append(
            f"seed{expected_seed}/estimator_only: prior_min_count={hp.get('prior_min_count')} != 5.0"
        )
    if not em_rows:
        errors.append(f"seed{expected_seed}/estimator_only: no em_update rows found in history")
    for ep, em in em_rows:
        ma = em.get("module_a")
        if (
            not isinstance(ma, dict)
            or ma.get("mode") != "a3_soft_nojs_continuous"
            or ma.get("d_js_enabled") is not False
            or em.get("prior_calibration") is None
            or em.get("calibration_transition_source") != "raw"
            or em.get("g5_update") is not None
        ):
            errors.append(
                f"seed{expected_seed}/estimator_only: epoch {ep} em_update violates Estimator-only identity"
            )
            break
    if not is_historical_seed42:
        for container_name, d in (("run_summary", summary), ("provenance", prov), ("hyperparams", hp)):
            if d.get("em_mode") != "controlled_v21":
                errors.append(
                    f"seed{expected_seed}/estimator_only: {container_name}.em_mode={d.get('em_mode')} != controlled_v21"
                )
            if d.get("PiW_applied") is not True:
                errors.append(
                    f"seed{expected_seed}/estimator_only: {container_name}.PiW_applied={d.get('PiW_applied')} != True"
                )
            if d.get("prior_calibration_applied") is not True:
                errors.append(
                    f"seed{expected_seed}/estimator_only: {container_name}.prior_calibration_applied={d.get('prior_calibration_applied')} != True"
                )
            if d.get("legacy_v2_em") is not False:
                errors.append(
                    f"seed{expected_seed}/estimator_only: {container_name}.legacy_v2_em={d.get('legacy_v2_em')} != False"
                )
        for container_name, d in (("run_summary", summary), ("provenance", prov)):
            if d.get("method_mode") != "estimator_only":
                errors.append(
                    f"seed{expected_seed}/estimator_only: {container_name}.method_mode={d.get('method_mode')} != estimator_only"
                )
        if prov.get("module_a_mode") != "a3_soft_nojs_continuous" or prov.get("g5_mode") != "off":
            errors.append(
                f"seed{expected_seed}/estimator_only: provenance module_a_mode/g5_mode mismatch"
            )
        for ep, em in em_rows:
            if (
                em.get("em_mode") != "controlled_v21"
                or em.get("piw_applied") is not True
                or em.get("calibration_applied") is not True
            ):
                errors.append(
                    f"seed{expected_seed}/estimator_only: epoch {ep} em_update flags violate controlled_v21"
                )
                break

    return {
        "method_mode": "estimator_only",
        "historical_baseline": is_historical_seed42,
        "piw_applied": True,
        "prior_calibration_applied": True,
        "module_a_mode": "a3_soft_nojs_continuous",
        "g5_mode": "off",
        "transition_blend": tb,
    }


def _validate_and_load_run(
    run_dir: Path, expected_seed: int, method_label: str, errors: List[str]
) -> Optional[Dict[str, object]]:
    req_files = (
        run_dir / "run_summary.json",
        run_dir / "final_test_metrics.json",
        run_dir / "history.jsonl",
        run_dir / "online_em_truth_audit.json",
        run_dir / "train_diagnostics.csv",
    )
    missing = [str(p) for p in req_files if not p.is_file()]
    if missing:
        errors.append(f"seed{expected_seed}/{method_label} missing required result file(s): {missing}")
        return None

    summary = _read_json(run_dir / "run_summary.json")
    test_metrics = _read_json(run_dir / "final_test_metrics.json")
    history = _read_jsonl(run_dir / "history.jsonl")
    prov = summary.get("provenance") or {}
    init = prov.get("init") or {}

    resolved_seed, seed_proof = _resolve_seed_for_run(run_dir, summary, history, expected_seed)
    if resolved_seed != expected_seed:
        errors.append(seed_proof)

    epochs_completed = int(summary.get("epochs_completed", -1))
    updates = int(summary.get("total_optimizer_updates", -1))
    if epochs_completed != 200 or len(history) != 200:
        errors.append(
            f"seed{expected_seed}/{method_label}: expected 200 epochs, got epochs_completed={epochs_completed}, history_len={len(history)}"
        )
    if updates != 8600:
        errors.append(f"seed{expected_seed}/{method_label}: expected 8600 updates, got {updates}")

    sum_opens = int(summary.get("official_test_opens", -1))
    test_opens = int(test_metrics.get("official_test_opens", -1))
    if sum_opens != 1 or test_opens != 1:
        errors.append(
            f"seed{expected_seed}/{method_label}: official_test_opens must be 1 (summary={sum_opens}, final_test_metrics={test_opens})"
        )

    ckpts = summary.get("checkpoints") or []
    ckpt_epochs = [int(c.get("epoch", -1)) for c in ckpts]
    if ckpt_epochs != list(TARGET_CKPT_EPOCHS):
        errors.append(f"seed{expected_seed}/{method_label}: unexpected checkpoint epochs {ckpt_epochs}")
    for c in ckpts:
        if not c.get("sha256") or not c.get("model_state_sha256") or not c.get("ema_state_sha256"):
            errors.append(f"seed{expected_seed}/{method_label}: checkpoint epoch {c.get('epoch')} missing SHA256")
            break
        ckpt_file = run_dir / "checkpoints" / f"epoch_{int(c['epoch']):03d}.pth"
        if not ckpt_file.is_file():
            errors.append(f"seed{expected_seed}/{method_label}: missing checkpoint file {ckpt_file}")

    init_model_sha = (
        summary.get("init_model_state_sha256")
        or prov.get("init_model_state_sha256")
        or init.get("model_state_sha256")
    )
    if expected_seed == 42 and init_model_sha != SEED42_MODEL_SHA256:
        errors.append(f"seed42/{method_label}: init_model_state_sha256 {init_model_sha} != {SEED42_MODEL_SHA256}")

    reg_obs_sha = summary.get("regime_manifest_observed_sha256") or prov.get("regime_manifest_observed_sha256")
    obs_sha = summary.get("observed_labels_sha256") or prov.get("observed_labels_sha256") or reg_obs_sha
    if not reg_obs_sha or not obs_sha:
        errors.append(
            f"seed{expected_seed}/{method_label}: missing regime_manifest_observed_sha256 / observed_labels_sha256"
        )

    git_head = str(summary.get("git_head") or prov.get("git_head") or "")
    is_historical_seed42 = (
        expected_seed == 42
        and git_head in HISTORICAL_SEED42_HEADS
        and summary.get("method_mode") is None
        and prov.get("method_mode") is None
    )

    sum_idx = summary.get("indices_sha256")
    prov_idx = prov.get("indices_sha256")
    if sum_idx is not None and prov_idx is not None and sum_idx != prov_idx:
        errors.append(
            f"seed{expected_seed}/{method_label}: top-level indices_sha256 != provenance.indices_sha256"
        )
    idx_sha = sum_idx if sum_idx is not None else prov_idx
    idx_arr_sha = _extract_indices_array_sha256(run_dir)
    if not is_historical_seed42:
        if not idx_sha:
            errors.append(f"seed{expected_seed}/{method_label}: missing required indices_sha256")
        elif idx_sha != FIXED_INDICES_SHA256:
            errors.append(
                f"seed{expected_seed}/{method_label}: indices_sha256 {idx_sha} != {FIXED_INDICES_SHA256}"
            )
    if not idx_arr_sha:
        errors.append(
            f"seed{expected_seed}/{method_label}: missing train_predictions/epoch_200.npz original_train_index hash"
        )

    method_identity = _verify_method_identity(
        summary, history, expected_seed, method_label, is_historical_seed42, errors
    )

    test_sha = test_metrics.get("test_file_sha256")
    sum_test_sha = (summary.get("test_summary") or {}).get("test_file_sha256")
    if not test_sha or test_sha != sum_test_sha:
        errors.append(f"seed{expected_seed}/{method_label}: test_file_sha256 missing or mismatch between final_test_metrics and run_summary")

    return {
        "run_dir": str(run_dir),
        "seed": expected_seed,
        "seed_proof": seed_proof,
        "is_historical_seed42": is_historical_seed42,
        "method_mode": method_label,
        "method_identity": method_identity,
        "init_model_state_sha256": init_model_sha,
        "regime_manifest_observed_sha256": reg_obs_sha,
        "observed_labels_sha256": obs_sha,
        "indices_sha256": idx_sha,
        "indices_array_sha256": idx_arr_sha,
        "test_file_sha256": test_sha,
        "official_test_opens": sum_opens,
        "total_optimizer_updates": updates,
        "history": history,
        "test_metrics": test_metrics,
        "estimator_final": _load_final_estimator_metrics(run_dir),
        "train_diagnostics": _load_train_diagnostics(run_dir),
    }


def _aggregate_paired_runs(
    per_seed_runs: Dict[int, Dict[str, Dict[str, object]]],
    seeds: Sequence[int],
    few_ids: Sequence[int],
) -> Dict[str, object]:
    test_summary: Dict[str, object] = {}
    for evaluator in ("ema_teacher", "student"):
        eval_block: Dict[str, object] = {}
        for metric in GROUPS:
            leg_vals = [float(per_seed_runs[s]["legacy_v2"]["test_metrics"][evaluator]["metrics"][metric]) for s in seeds]
            est_vals = [float(per_seed_runs[s]["estimator_only"]["test_metrics"][evaluator]["metrics"][metric]) for s in seeds]
            diffs = [e - l for e, l in zip(est_vals, leg_vals)]
            eval_block[metric] = {
                "legacy_v2": {
                    "per_seed": {str(s): v for s, v in zip(seeds, leg_vals)},
                    **_mean_std(leg_vals),
                },
                "estimator_only": {
                    "per_seed": {str(s): v for s, v in zip(seeds, est_vals)},
                    **_mean_std(est_vals),
                },
                "paired_diff_estimator_minus_legacy": {
                    "per_seed": {str(s): d for s, d in zip(seeds, diffs)},
                    **_mean_std(diffs),
                },
            }
        test_summary[evaluator] = eval_block

    few_dist: Dict[str, object] = {}
    for method in ("legacy_v2", "estimator_only"):
        few_dist[method] = {}
        for evaluator in ("ema_teacher", "student"):
            per_seed_few = {}
            for s in seeds:
                pcc = per_seed_runs[s][method]["test_metrics"][evaluator]["per_class_correct"]
                per_seed_few[str(s)] = _few_class_distribution(pcc, few_ids)
            few_dist[method][evaluator] = {
                "per_seed": per_seed_few,
                "min_accuracy_pct_mean_std": _mean_std([per_seed_few[str(s)]["min_accuracy_pct"] for s in seeds]),
                "classes_below_10pct_mean_std": _mean_std([per_seed_few[str(s)]["classes_below_10pct_count"] for s in seeds]),
                "classes_zero_pct_mean_std": _mean_std([per_seed_few[str(s)]["classes_zero_pct_count"] for s in seeds]),
            }

    estimator_keys = (
        "realized_noise_rate",
        "raw_estimated_noise_rate",
        "blended_estimated_noise_rate",
        "blended_T_mae",
        "blended_T_diag_mae",
        "blended_row_tv_mean",
        "blended_prior_mae",
        "blended_prior_kl",
        "blended_many_T_diag_mae",
        "blended_med_T_diag_mae",
        "blended_few_T_diag_mae",
        "blended_many_row_tv_mean",
        "blended_med_row_tv_mean",
        "blended_few_row_tv_mean",
        "blended_many_prior_mae",
        "blended_med_prior_mae",
        "blended_few_prior_mae",
    )
    est_summary: Dict[str, object] = {}
    for k in estimator_keys:
        leg_s = [per_seed_runs[s]["legacy_v2"]["estimator_final"].get(k) for s in seeds]
        est_s = [per_seed_runs[s]["estimator_only"]["estimator_final"].get(k) for s in seeds]
        diffs = [
            (e - l) if (e is not None and l is not None) else None for e, l in zip(est_s, leg_s)
        ]
        all_valid = all(v is not None for v in leg_s) and all(v is not None for v in est_s)
        est_summary[k] = {
            "legacy_v2": {
                "per_seed": {str(s): v for s, v in zip(seeds, leg_s)},
                **(_mean_std([v for v in leg_s if v is not None]) if all(v is not None for v in leg_s) else {"mean": None, "std_ddof1": None}),
            },
            "estimator_only": {
                "per_seed": {str(s): v for s, v in zip(seeds, est_s)},
                **(_mean_std([v for v in est_s if v is not None]) if all(v is not None for v in est_s) else {"mean": None, "std_ddof1": None}),
            },
            "paired_diff_estimator_minus_legacy": (
                {
                    "per_seed": {str(s): d for s, d in zip(seeds, diffs)},
                    **_mean_std([d for d in diffs if d is not None]),
                }
                if all_valid
                else {"per_seed": {str(s): d for s, d in zip(seeds, diffs)}, "mean": None, "std_ddof1": None}
            ),
        }

    train_diag_summary: Dict[str, object] = {}
    for ep in DIAG_AUDIT_EPOCHS:
        ep_block: Dict[str, object] = {}
        for diag_kind in ("ema_clean", "ema_mem", "student_clean", "student_mem"):
            kind_block: Dict[str, object] = {}
            for grp in GROUPS:
                leg_vals = [
                    (per_seed_runs[s]["legacy_v2"]["train_diagnostics"].get(ep, {}).get(diag_kind) or {}).get(grp)
                    for s in seeds
                ]
                est_vals = [
                    (per_seed_runs[s]["estimator_only"]["train_diagnostics"].get(ep, {}).get(diag_kind) or {}).get(grp)
                    for s in seeds
                ]
                valid = all(v is not None for v in leg_vals) and all(v is not None for v in est_vals)
                kind_block[grp] = {
                    "legacy_v2": {
                        "per_seed": {str(s): v for s, v in zip(seeds, leg_vals)},
                        **(_mean_std([v for v in leg_vals if v is not None]) if all(v is not None for v in leg_vals) else {"mean": None, "std_ddof1": None}),
                    },
                    "estimator_only": {
                        "per_seed": {str(s): v for s, v in zip(seeds, est_vals)},
                        **(_mean_std([v for v in est_vals if v is not None]) if all(v is not None for v in est_vals) else {"mean": None, "std_ddof1": None}),
                    },
                    "paired_diff_estimator_minus_legacy": (
                        {
                            "per_seed": {str(s): e - l for s, e, l in zip(seeds, est_vals, leg_vals)},
                            **_mean_std([e - l for e, l in zip(est_vals, leg_vals)]),
                        }
                        if valid
                        else {"mean": None, "std_ddof1": None}
                    ),
                }
            ep_block[diag_kind] = kind_block
        train_diag_summary[str(ep)] = ep_block

    return {
        "note": "Descriptive n=3 summary (mean and sample std ddof=1). Do not claim statistical significance or select best seed.",
        "official_test": test_summary,
        "few_class_distribution": few_dist,
        "estimator_error_final_em": est_summary,
        "train_clean_and_memorization": train_diag_summary,
    }


def _fmt_ms(stats: Optional[Dict[str, object]], fmt: str = ".2f", suffix: str = "") -> str:
    if not stats or stats.get("mean") is None:
        return "N/A"
    std_v = stats.get("std_ddof1")
    std_s = f"{float(std_v):{fmt}}" if std_v is not None else "N/A"
    return f"{float(stats['mean']):{fmt}}{suffix} ± {std_s}{suffix}"


def _write_formal_markdown_report(
    out_dir: Path, payload: Dict[str, object], seeds: Sequence[int]
) -> None:
    lines = [
        "# NTC-BCL v2 vs v2.1 Estimator-only Paired Multi-Seed Confirmation Report",
        "",
        f"- Audit Status: **{payload['status']}**",
        f"- Seeds: `{list(seeds)}` (n={len(seeds)}; sample std with ddof=1; no statistical significance claim for n=3; no seed cherry-picking)",
        "- Isolation checks: official TEST binary untouched (`official_test_opens==1` per completed run, read strictly from existing artifacts); `truth/` never read.",
        "",
        "## Per-Seed Pairing Integrity Checks",
        "",
        "| Seed | Init Model SHA256 (prefix) | Indices Array SHA (prefix) | Test File SHA256 (prefix) | Same Epoch Order (200 ep) | Method Identity Verified | Updates | Test Opens | Status |",
        "| ---: | --- | --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for s in seeds:
        ps = payload["pairing_checks"][str(s)]
        lines.append(
            f"| {s} | `{str(ps.get('init_model_state_sha256', '-'))[:16]}` | "
            f"`{str(ps.get('indices_array_sha256', '-'))[:16]}` | "
            f"`{str(ps.get('test_file_sha256', '-'))[:16]}` | `{ps.get('epoch_order_matched', False)}` | "
            f"`{ps.get('method_identity_ok', False)}` | "
            f"`{ps.get('updates_ok', False)}` | `{ps.get('official_test_opens_ok', False)}` | "
            f"`{'PASS' if ps.get('passed') else 'FAIL'}` |"
        )
    if payload["errors"]:
        lines.extend(["", "## Integrity Failures (Aggregation Blocked)", ""])
        lines.extend(f"- {err}" for err in payload["errors"])
        (out_dir / "PAIRED_SEED43_44_CONFIRMATION_REPORT.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        return

    agg = payload["aggregated_across_seeds"]
    for title, ev in (("Primary Table: EMA Teacher Official TEST (%)", "ema_teacher"), ("Secondary Table: Student Official TEST (%)", "student")):
        lines.extend(["", f"## {title}", ""])
        seed_cols = " | ".join(f"Seed {s} (Est-Leg)" for s in seeds)
        lines.append(f"| Metric | Legacy v2 (mean ± std) | Estimator-only (mean ± std) | Paired Diff (Est - Leg) | {seed_cols} |")
        lines.append("| --- | ---: | ---: | ---: |" + " ---: |" * len(seeds))
        for m in GROUPS:
            blk = agg["official_test"][ev][m]
            per_s = " | ".join(
                f"{blk['estimator_only']['per_seed'][str(s)]:.2f}-{blk['legacy_v2']['per_seed'][str(s)]:.2f} ({blk['paired_diff_estimator_minus_legacy']['per_seed'][str(s)]:+.2f})"
                for s in seeds
            )
            lines.append(
                f"| {m} | {_fmt_ms(blk['legacy_v2'], '.2f', '%')} | {_fmt_ms(blk['estimator_only'], '.2f', '%')} | "
                f"{_fmt_ms(blk['paired_diff_estimator_minus_legacy'], '+.2f', '%')} | {per_s} |"
            )

    lines.extend(["", "## Few Per-Class TEST Distribution (30 Few Classes, EMA Teacher & Student)", ""])
    lines.append("| Method | Evaluator | Min Acc (mean ± std) | <10% Classes (mean ± std) | 0% Classes (mean ± std) |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for m in ("legacy_v2", "estimator_only"):
        for ev in ("ema_teacher", "student"):
            fd = agg["few_class_distribution"][m][ev]
            lines.append(
                f"| {m} | {ev} | {_fmt_ms(fd['min_accuracy_pct_mean_std'], '.2f', '%')} | "
                f"{_fmt_ms(fd['classes_below_10pct_mean_std'], '.2f')} | {_fmt_ms(fd['classes_zero_pct_mean_std'], '.2f')} |"
            )

    lines.extend(["", "## Estimator Error Summary (Final EM Epoch)", ""])
    lines.append("| Metric | Legacy v2 (mean ± std) | Estimator-only (mean ± std) | Paired Diff (Est - Leg) |")
    lines.append("| --- | ---: | ---: | ---: |")
    for k, blk in agg["estimator_error_final_em"].items():
        lines.append(
            f"| {k} | {_fmt_ms(blk['legacy_v2'], '.5f')} | {_fmt_ms(blk['estimator_only'], '.5f')} | "
            f"{_fmt_ms(blk['paired_diff_estimator_minus_legacy'], '+.5f')} |"
        )

    lines.extend(["", "## TRAIN Clean Accuracy & Wrong-Label Memorization (Epoch 160 / 180 / 200)", ""])
    lines.append("| Epoch | Model | Metric | Group | Legacy v2 (mean ± std) | Estimator-only (mean ± std) | Paired Diff |")
    lines.append("| ---: | --- | --- | --- | ---: | ---: | ---: |")
    for ep in DIAG_AUDIT_EPOCHS:
        ep_blk = agg["train_clean_and_memorization"][str(ep)]
        for model_label, clean_k, mem_k in (
            ("EMA Teacher", "ema_clean", "ema_mem"),
            ("Student", "student_clean", "student_mem"),
        ):
            for m_label, dk in (("Clean Acc%", clean_k), ("Wrong-Label Mem%", mem_k)):
                for grp in GROUPS:
                    gb = ep_blk[dk][grp]
                    lines.append(
                        f"| {ep} | {model_label} | {m_label} | {grp} | "
                        f"{_fmt_ms(gb['legacy_v2'], '.2f', '%')} | {_fmt_ms(gb['estimator_only'], '.2f', '%')} | "
                        f"{_fmt_ms(gb['paired_diff_estimator_minus_legacy'], '+.2f', '%')} |"
                    )

    (out_dir / "PAIRED_SEED43_44_CONFIRMATION_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_formal_paired_audit(
    *,
    run_dirs: Dict[int, Dict[str, Path]],
    output_dir: Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> Dict[str, object]:
    """Audit 3-seed paired formal results strictly from saved result artifacts."""
    errors: List[str] = []
    loaded: Dict[int, Dict[str, Dict[str, object]]] = {}
    pairing_checks: Dict[str, object] = {}
    init_shas_by_seed: Dict[int, str] = {}
    data_signatures = []
    test_shas = set()

    for seed in seeds:
        seed_errors: List[str] = []
        leg = _validate_and_load_run(run_dirs[seed]["legacy_v2"], seed, "legacy_v2", seed_errors)
        est = _validate_and_load_run(run_dirs[seed]["estimator_only"], seed, "estimator_only", seed_errors)
        ep_order_ok = False
        updates_ok = False
        opens_ok = False
        init_sha = None
        indices_arr_sha = None
        test_sha = None

        if leg is not None and est is not None:
            init_sha = leg["init_model_state_sha256"]
            if leg["init_model_state_sha256"] != est["init_model_state_sha256"]:
                seed_errors.append(
                    f"seed{seed} init_model_state_sha256 mismatch: {leg['init_model_state_sha256']} != {est['init_model_state_sha256']}"
                )
            init_shas_by_seed[seed] = str(init_sha)

            if leg["regime_manifest_observed_sha256"] != est["regime_manifest_observed_sha256"]:
                seed_errors.append(f"seed{seed} regime_manifest_observed_sha256 mismatch")
            if leg["observed_labels_sha256"] != est["observed_labels_sha256"]:
                seed_errors.append(f"seed{seed} observed_labels_sha256 mismatch")
            if (
                not leg["is_historical_seed42"]
                and not est["is_historical_seed42"]
                and leg["indices_sha256"] != est["indices_sha256"]
            ):
                seed_errors.append(f"seed{seed} indices_sha256 mismatch")
            if not leg["indices_array_sha256"] or leg["indices_array_sha256"] != est["indices_array_sha256"]:
                seed_errors.append(
                    f"seed{seed} indices_array_sha256 missing or mismatch: {leg['indices_array_sha256']} != {est['indices_array_sha256']}"
                )
            else:
                indices_arr_sha = leg["indices_array_sha256"]
            if leg["test_file_sha256"] != est["test_file_sha256"]:
                seed_errors.append(f"seed{seed} test_file_sha256 mismatch")
            else:
                test_sha = leg["test_file_sha256"]
                test_shas.add(test_sha)

            data_signatures.append(
                (
                    seed,
                    leg["regime_manifest_observed_sha256"],
                    leg["observed_labels_sha256"],
                    leg["indices_array_sha256"],
                )
            )
            data_signatures.append(
                (
                    seed,
                    est["regime_manifest_observed_sha256"],
                    est["observed_labels_sha256"],
                    est["indices_array_sha256"],
                )
            )

            lh = leg["history"]
            eh = est["history"]
            ep_order_ok = len(lh) == len(eh) == 200 and all(
                r1.get("epoch") == r2.get("epoch") == idx + 1
                and r1.get("sample_order_sha256") == r2.get("sample_order_sha256")
                and r1.get("epoch_seed") == r2.get("epoch_seed")
                for idx, (r1, r2) in enumerate(zip(lh, eh))
            )
            if not ep_order_ok:
                seed_errors.append(f"seed{seed} per-epoch sample_order_sha256 / epoch_seed mismatch")

            updates_ok = leg["total_optimizer_updates"] == 8600 and est["total_optimizer_updates"] == 8600
            opens_ok = leg["official_test_opens"] == 1 and est["official_test_opens"] == 1
            loaded[seed] = {"legacy_v2": leg, "estimator_only": est}

        errors.extend(seed_errors)
        method_id_ok = not any(
            "method_mode" in e
            or "em_mode" in e
            or "PiW_applied" in e
            or "prior_calibration" in e
            or "legacy_v2_em" in e
            or "module_a_mode" in e
            or "g5_mode" in e
            or "g5_active" in e
            or "g5_update" in e
            or "transition_blend" in e
            or "estimator_only" in e
            or "module_b" in e
            or "historical baseline" in e
            or "em_update" in e
            for e in seed_errors
        )
        pairing_checks[str(seed)] = {
            "passed": len(seed_errors) == 0,
            "init_model_state_sha256": init_sha,
            "indices_array_sha256": indices_arr_sha,
            "test_file_sha256": test_sha,
            "epoch_order_matched": ep_order_ok,
            "method_identity_ok": method_id_ok,
            "updates_ok": updates_ok,
            "official_test_opens_ok": opens_ok,
            "method_identities": (
                {
                    "legacy_v2": leg["method_identity"],
                    "estimator_only": est["method_identity"],
                }
                if (leg is not None and est is not None)
                else None
            ),
            "errors": seed_errors,
        }

    if len(init_shas_by_seed) == len(seeds) and len(set(init_shas_by_seed.values())) != len(seeds):
        errors.append("Cross-seed init_model_state_sha256 collision detected")
    if len(test_shas) > 1:
        errors.append(f"Cross-seed official TEST file SHA256 mismatch: {sorted(test_shas)}")
    if data_signatures:
        ref_sig = data_signatures[0][1:]
        for s_item in data_signatures[1:]:
            if s_item[1:] != ref_sig:
                errors.append(f"Cross-seed observed dataset SHA256 mismatch on seed{s_item[0]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    if errors:
        payload = {
            "mode": "formal",
            "status": "PAIRING_FAILED",
            "seeds": list(seeds),
            "pairing_checks": pairing_checks,
            "errors": errors,
            "aggregated_across_seeds": None,
        }
        _write_json(output_dir / "paired_seed_summary.json", payload)
        _write_formal_markdown_report(output_dir, payload, seeds)
        raise RuntimeError(f"Formal paired audit refused to aggregate due to {len(errors)} error(s): {errors[0]}")

    groups = group_class_ids(cifar100lt_class_counts())
    aggregated = _aggregate_paired_runs(loaded, seeds, groups["Few"])
    payload = {
        "mode": "formal",
        "status": "PASSED",
        "seeds": list(seeds),
        "pairing_checks": pairing_checks,
        "errors": [],
        "per_seed_runs": {
            str(s): {
                m: {
                    "run_dir": loaded[s][m]["run_dir"],
                    "seed_proof": loaded[s][m]["seed_proof"],
                    "init_model_state_sha256": loaded[s][m]["init_model_state_sha256"],
                    "test_file_sha256": loaded[s][m]["test_file_sha256"],
                    "official_test_opens": loaded[s][m]["official_test_opens"],
                    "total_optimizer_updates": loaded[s][m]["total_optimizer_updates"],
                    "ema_teacher_test": loaded[s][m]["test_metrics"]["ema_teacher"]["metrics"],
                    "student_test": loaded[s][m]["test_metrics"]["student"]["metrics"],
                    "estimator_final": loaded[s][m]["estimator_final"],
                }
                for m in ("legacy_v2", "estimator_only")
            }
            for s in seeds
        },
        "aggregated_across_seeds": aggregated,
    }
    _write_json(output_dir / "paired_seed_summary.json", payload)
    _write_formal_markdown_report(output_dir, payload, seeds)
    return payload


def run_preflight_and_init_check(
    *,
    stage1_data_root: Path,
    base_root: Path,
    indices_file: Path,
    data_root: Path,
    require_cuda: bool = True,
) -> Dict[str, object]:
    """Verify runtime, locked observed hashes, and deterministic Seed 42/43/44 initializations."""
    import hashlib
    import torch
    import BCL_LTN.train_ntc_bcl_v2 as train_v2_mod

    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for smoke/formal runs")
    for req_dir in (data_root / "cifar-100-python", stage1_data_root / "cifar100n_real"):
        if not req_dir.is_dir():
            raise FileNotFoundError(req_dir)
    if not indices_file.is_file():
        raise FileNotFoundError(indices_file)

    man_path = stage1_data_root / "cifar100n_real" / "manifest.json"
    obs_path = stage1_data_root / "cifar100n_real" / "observed_labels.npy"
    man = _read_json(man_path)
    obs_sha = hashlib.sha256(obs_path.read_bytes()).hexdigest()
    expected_obs_sha = "a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c"
    if obs_sha != man.get("observed_labels_sha256") or obs_sha != expected_obs_sha:
        raise RuntimeError(
            f"cifar100n_real observed_labels SHA256 mismatch: disk={obs_sha}, manifest={man.get('observed_labels_sha256')}"
        )
    idx_sha = hashlib.sha256(indices_file.read_bytes()).hexdigest()
    if idx_sha != man.get("indices_sha256") or idx_sha != train_v2_mod.FIXED_INDICES_SHA256:
        raise RuntimeError(f"indices SHA256 mismatch: disk={idx_sha}, manifest={man.get('indices_sha256')}")

    init_results = {}
    for seed in DEFAULT_SEEDS:
        _, meta = train_v2_mod.verified_paired_initialization(base_root, seed)
        init_results[str(seed)] = meta
    if init_results["42"]["model_state_sha256"] != SEED42_MODEL_SHA256:
        raise RuntimeError("Seed-42 model SHA256 mismatch")
    if init_results["42"].get("file_sha256") != SEED42_FILE_SHA256:
        raise RuntimeError("Seed-42 init file SHA256 mismatch")
    model_shas = {init_results[str(s)]["model_state_sha256"] for s in DEFAULT_SEEDS}
    if len(model_shas) != len(DEFAULT_SEEDS):
        raise RuntimeError("Paired initializations did not produce 3 distinct SHA256 hashes")

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "observed_labels_sha256": obs_sha,
        "initializations": init_results,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict paired Seed 42/43/44 Smoke & Formal auditor")
    parser.add_argument("--mode", choices=("init-check", "smoke", "formal"), default="formal")
    parser.add_argument(
        "--paired-root",
        type=Path,
        default=ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_PAIRED_SEED43_44_20261202",
    )
    parser.add_argument("--smoke-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--stage1-data-root", type=Path, default=None)
    parser.add_argument("--indices-file", type=Path, default=None)
    parser.add_argument("--base-root", type=Path, default=None)
    parser.add_argument("--no-require-cuda", action="store_true")
    parser.add_argument("--verify-seed42-regression", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--seed42-legacy-smoke-baseline", type=Path, default=None)
    parser.add_argument("--seed42-est-smoke-baseline", type=Path, default=None)
    parser.add_argument("--seed42-legacy", type=Path, default=None)
    parser.add_argument("--seed42-est", type=Path, default=None)
    parser.add_argument("--seed43-legacy", type=Path, default=None)
    parser.add_argument("--seed43-est", type=Path, default=None)
    parser.add_argument("--seed44-legacy", type=Path, default=None)
    parser.add_argument("--seed44-est", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.mode == "init-check":
        res = run_preflight_and_init_check(
            stage1_data_root=args.stage1_data_root
            or _resolve_existing_dir(
                "BCL_LTN/outputs/ntc_bcl_v2_stage1_data_20261126",
                "cifar100n_real/observed_labels.npy",
            ),
            base_root=args.base_root
            or _resolve_existing_dir("BCL_LTN/outputs/BCL_sym04_seed42", "init_seed42.pth"),
            indices_file=args.indices_file
            or _resolve_existing_dir("BCL_AUDIT/outputs/data_audit_recheck_20261122_01/cifar100lt_if100_train_indices_seed0.npy"),
            data_root=args.data_root or _resolve_existing_dir("H2T/data/cifar100", "cifar-100-python/train"),
            require_cuda=not bool(args.no_require_cuda),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    if args.mode == "smoke":
        smoke_root = args.smoke_root or (args.paired_root / "smoke")
        run_smoke_pairing_audit(
            smoke_root=smoke_root,
            output_dir=args.output_dir or smoke_root,
            verify_seed42_regression=bool(args.verify_seed42_regression),
            seed42_legacy_baseline=args.seed42_legacy_smoke_baseline,
            seed42_est_baseline=args.seed42_est_smoke_baseline,
            write_artifacts=not bool(args.check_only),
        )
        return

    run_dirs = {
        42: {
            "legacy_v2": args.seed42_legacy
            or _resolve_existing_run_dir("BCL_LTN/outputs/NTC_BCL_V2_cifar100n_real_seed42_20261127"),
            "estimator_only": args.seed42_est
            or _resolve_existing_run_dir("BCL_LTN/outputs/NTC_BCL_V21_ESTIMATOR_ONLY_cifar100n_real_seed42_20261201"),
        },
        43: {
            "legacy_v2": args.seed43_legacy or (args.paired_root / "seed43" / "legacy_v2"),
            "estimator_only": args.seed43_est or (args.paired_root / "seed43" / "estimator_only"),
        },
        44: {
            "legacy_v2": args.seed44_legacy or (args.paired_root / "seed44" / "legacy_v2"),
            "estimator_only": args.seed44_est or (args.paired_root / "seed44" / "estimator_only"),
        },
    }
    run_formal_paired_audit(run_dirs=run_dirs, output_dir=args.output_dir or args.paired_root)


if __name__ == "__main__":
    main()
