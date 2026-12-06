"""Paired 4-arm 3-seed audit for CIFAR-10N-LT (IF=100, worse_label, K=10).

Strictly reads saved JSON files from completed training outputs (never opens
CIFAR-10 TEST data or model checkpoints). Compares:
- Original BCL (Student)
- v2.1 Estimator-only (Student & EMA)
- v2.2 Stabilized (Student & EMA)
- G2 Frozen (Student & EMA)
across paired Seeds 42, 43, 44.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from BCL_LTN.audit_g2_original_bcl_paired_3seed import _sanitize_json
from BCL_LTN.audit_v23_g1_g2_multiseed import mean_std_ddof1, paired_stats


REPO = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
ARMS = ("original_bcl", "v2_1", "v2_2", "g2")
ARM_LABELS = {
    "original_bcl": "Original BCL",
    "v2_1": "v2.1 (Estimator-only)",
    "v2_2": "v2.2 (Stabilized)",
    "g2": "G2 (Frozen)",
}
DEFAULT_P2_ROOT = REPO / "BCL_LTN" / "outputs" / "G2_EXTERNAL_VALIDATION_20261204" / "cifar10n_lt_runs"
DEFAULT_STAGE1_ROOT = REPO / "BCL_LTN" / "outputs" / "cifar10n_lt_if100_worse_data_20261206"


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required audit file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def default_cifar10n_run_dirs(p2_root: Path = DEFAULT_P2_ROOT) -> Dict[str, Dict[int, Path]]:
    return {arm: {s: p2_root / f"{arm}_seed{s}" for s in SEEDS} for arm in ARMS}


def extract_cifar10n_run(
    arm: str,
    seed: int,
    run_dir: Path,
    *,
    expected_indices_sha256: str,
    expected_observed_sha256: str,
) -> Dict[str, Any]:
    rs = _read_json(run_dir / "run_summary.json")
    ft = _read_json(run_dir / "final_test_metrics.json")
    truth_diag = rs.get("offline_truth_summary") or {}

    ep_list = truth_diag.get("train_checkpoint_diagnostics") or []
    diag_last = ep_list[-1] if ep_list else {}
    est_list = truth_diag.get("estimator_diagnostics") or []
    est_last = est_list[-1] if est_list else {}

    def _pack_eval(block: Optional[Dict[str, Any]], tag: str) -> Optional[Dict[str, Any]]:
        if block is None:
            return None
        m = block["metrics"]
        pc = [float(x) for x in block["per_class_accuracy_percent"]]
        if len(pc) != 10:
            raise RuntimeError(f"Expected 10 classes in {arm} seed {seed}, got {len(pc)}")
        mem = (diag_last.get(f"{tag}_noisy_memorization_rate") or {}).get("Overall", {}).get("memorization_rate_percent")
        cln = (diag_last.get(f"{tag}_clean_accuracy") or {}).get("Overall", {}).get("accuracy_percent")
        return {
            "Overall": float(m["Overall"]),
            "Many": float(m["Many"]),
            "Medium": float(m["Medium"]),
            "Few": float(m["Few"]),
            "dead_class_count": int(block.get("dead_class_count", sum(1 for x in pc if x == 0.0))),
            "per_class_accuracy_percent": pc,
            "train_noisy_mem_overall": None if mem is None else float(mem),
            "train_clean_acc_overall": None if cln is None else float(cln),
        }

    return {
        "arm": arm,
        "label": ARM_LABELS[arm],
        "seed": int(seed),
        "run_dir": str(run_dir),
        "init_state_sha256": rs.get("init_state_sha256"),
        "indices_sha_ok": rs.get("indices_sha256") == expected_indices_sha256,
        "observed_sha_ok": rs.get("observed_labels_sha256") == expected_observed_sha256,
        "epochs_completed": int(rs.get("epochs_completed", -1)),
        "optimizer_updates": int(rs.get("total_optimizer_updates", -1)),
        "official_test_opens": int(rs.get("official_test_opens", -1)),
        "official_test_denied": int(rs.get("official_test_denied", -1)),
        "truth_denied": int(rs.get("truth_denied", -1)),
        "training_seconds": float(rs.get("total_training_seconds", 0.0)),
        "student": _pack_eval(ft.get("student"), "student"),
        "ema_teacher": _pack_eval(ft.get("ema_teacher"), "ema_teacher"),
        "final_prior_kl": est_last.get("blended_prior_kl"),
        "final_row_tv": est_last.get("blended_row_tv"),
    }


def _aggregate_arm(runs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for metric in ("Overall", "Many", "Medium", "Few", "dead_class_count", "train_noisy_mem_overall"):
        vals = [r[key][metric] for r in runs if r[key] is not None]
        out[metric] = mean_std_ddof1(vals)
    per_cls = []
    for c in range(10):
        c_vals = [r[key]["per_class_accuracy_percent"][c] for r in runs if r[key] is not None]
        per_cls.append(mean_std_ddof1(c_vals))
    out["per_class_accuracy_percent"] = per_cls
    return out


def _paired_arm_delta(
    cand_runs: List[Dict[str, Any]],
    cand_key: str,
    base_runs: List[Dict[str, Any]],
    base_key: str,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for metric, hib in (
        ("Overall", True),
        ("Many", True),
        ("Medium", True),
        ("Few", True),
        ("dead_class_count", False),
    ):
        c_vals = [r[cand_key][metric] for r in cand_runs]
        b_vals = [r[base_key][metric] for r in base_runs]
        out[metric] = paired_stats(c_vals, b_vals, higher_is_better=hib)
    return out


def build_cifar10n_report(
    run_dirs: Dict[str, Dict[int, Path]],
    stage1_root: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    manifest = _read_json(stage1_root / "cifar10n_worse" / "manifest.json")
    expected_idx_sha = str(manifest["indices_sha256"])
    expected_obs_sha = str(manifest["observed_labels_sha256"])
    class_names = list(manifest["class_names"])

    runs_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for arm in ARMS:
        runs_by_arm[arm] = [
            extract_cifar10n_run(
                arm,
                s,
                run_dirs[arm][s],
                expected_indices_sha256=expected_idx_sha,
                expected_observed_sha256=expected_obs_sha,
            )
            for s in SEEDS
        ]

    # Verify per-seed identical initialization SHA across all 4 arms and provenance checks.
    seed_init_hashes = {}
    init_match_by_seed = {}
    for idx, s in enumerate(SEEDS):
        shas = {arm: runs_by_arm[arm][idx]["init_state_sha256"] for arm in ARMS}
        seed_init_hashes[str(s)] = shas
        init_match_by_seed[str(s)] = len(set(shas.values())) == 1 and None not in shas.values()

    all_provenance_valid = all(init_match_by_seed.values()) and all(
        r["indices_sha_ok"]
        and r["observed_sha_ok"]
        and r["epochs_completed"] == 200
        and r["optimizer_updates"] == 9800
        and r["official_test_opens"] == 1
        and r["official_test_denied"] == 0
        and r["truth_denied"] == 0
        for arm in ARMS
        for r in runs_by_arm[arm]
    )
    if not all_provenance_valid:
        raise RuntimeError("Provenance or TEST/Truth isolation audit failed across CIFAR-10N-LT runs")

    aggregates: Dict[str, Any] = {}
    for arm in ARMS:
        aggregates[f"{arm}__student"] = _aggregate_arm(runs_by_arm[arm], "student")
        if arm != "original_bcl":
            aggregates[f"{arm}__ema_teacher"] = _aggregate_arm(runs_by_arm[arm], "ema_teacher")

    paired = {
        "g2_student_vs_original_bcl_student": _paired_arm_delta(runs_by_arm["g2"], "student", runs_by_arm["original_bcl"], "student"),
        "g2_ema_vs_original_bcl_student": _paired_arm_delta(runs_by_arm["g2"], "ema_teacher", runs_by_arm["original_bcl"], "student"),
        "g2_student_vs_v2_1_student": _paired_arm_delta(runs_by_arm["g2"], "student", runs_by_arm["v2_1"], "student"),
        "g2_ema_vs_v2_1_ema": _paired_arm_delta(runs_by_arm["g2"], "ema_teacher", runs_by_arm["v2_1"], "ema_teacher"),
        "g2_student_vs_v2_2_student": _paired_arm_delta(runs_by_arm["g2"], "student", runs_by_arm["v2_2"], "student"),
        "g2_ema_vs_v2_2_ema": _paired_arm_delta(runs_by_arm["g2"], "ema_teacher", runs_by_arm["v2_2"], "ema_teacher"),
        "v2_2_ema_vs_v2_1_ema": _paired_arm_delta(runs_by_arm["v2_2"], "ema_teacher", runs_by_arm["v2_1"], "ema_teacher"),
    }

    summary = _sanitize_json(
        {
            "benchmark": "CIFAR-10N-LT IF=100 (worse_label, N=12,406, K=10)",
            "class_names": class_names,
            "manifest_sha256_inputs": {
                "indices_sha256": expected_idx_sha,
                "observed_labels_sha256": expected_obs_sha,
                "human_pt_sha256": manifest.get("human_pt_sha256"),
                "full_worse_noise_rate": manifest.get("full_dataset_noise_rates", {}).get("worse_label"),
            },
            "metric_groups_policy": "rank_quantile_k10_reporting_only (top-3 Many / mid-4 Medium / bottom-3 Few)",
            "all_provenance_valid": all_provenance_valid,
            "init_match_by_seed": init_match_by_seed,
            "seed_init_hashes": seed_init_hashes,
            "runs_by_arm": runs_by_arm,
            "aggregates": aggregates,
            "paired_comparisons": paired,
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "G2_CIFAR10N_LT_IF100_3SEED_REPORT.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "G2_CIFAR10N_LT_IF100_3SEED_REPORT.md").write_text(
        _format_md(summary), encoding="utf-8"
    )
    return summary


def _fmt_ms(stat: Dict[str, Any]) -> str:
    return f"{stat['mean']:.2f} ± {stat['std']:.2f}"


def _format_md(summary: Dict[str, Any]) -> str:
    lines = [
        "# CIFAR-10N-LT (IF=100, worse_label) 4-Arm 3-Seed Generalization Report",
        "",
        f"- Benchmark: `{summary['benchmark']}`",
        f"- All provenance, shared-seed init SHA256, and single-use TEST audits valid: `{summary['all_provenance_valid']}`",
        f"- Metric groups note: `{summary['metric_groups_policy']}` — this is a rank-quantile grouping for K=10 (classes 0..2 / 3..6 / 7..9) for reporting only, not identical in absolute threshold to CIFAR-100N.",
        "- Scope note: CIFAR-10N-LT provides **cross-dataset / cross-class-count human-noise validation within the CIFAR-N family** (K=10 vs K=100), not full natural-image domain generalization.",
        "- Statistics: `N=3` paired seeds (`ddof=1` sample std, per-seed deltas, win counts out of 3; no p-values claimed).",
        "",
        "## 1. Three-Seed Summary (`mean ± std`, `ddof=1`)",
        "",
        "| Arm | Eval Model | Overall | Many (top-3) | Medium (mid-4) | Few (bottom-3) | Dead Classes |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    rows = [
        ("Original BCL", "Student", "original_bcl__student"),
        ("v2.1 (Estimator-only)", "Student", "v2_1__student"),
        ("v2.1 (Estimator-only)", "EMA", "v2_1__ema_teacher"),
        ("v2.2 (Stabilized)", "Student", "v2_2__student"),
        ("v2.2 (Stabilized)", "EMA", "v2_2__ema_teacher"),
        ("G2 (Frozen)", "Student", "g2__student"),
        ("G2 (Frozen)", "EMA", "g2__ema_teacher"),
    ]
    agg = summary["aggregates"]
    for label, model_tag, key in rows:
        a = agg[key]
        lines.append(
            f"| {label} | {model_tag} | {_fmt_ms(a['Overall'])} | {_fmt_ms(a['Many'])} | {_fmt_ms(a['Medium'])} | {_fmt_ms(a['Few'])} | {_fmt_ms(a['dead_class_count'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Comparisons (`Δ_42 / Δ_43 / Δ_44`, Mean ± Std, Win Count)",
            "",
            "| Comparison | Metric | Δ Seed 42 | Δ Seed 43 | Δ Seed 44 | Mean Δ ± Std | Win Count |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    comp_labels = [
        ("G2 Student - Orig BCL Student (Primary)", "g2_student_vs_original_bcl_student"),
        ("G2 EMA - Orig BCL Student (Secondary)", "g2_ema_vs_original_bcl_student"),
        ("G2 Student - v2.1 Student", "g2_student_vs_v2_1_student"),
        ("G2 EMA - v2.1 EMA", "g2_ema_vs_v2_1_ema"),
        ("G2 Student - v2.2 Student", "g2_student_vs_v2_2_student"),
        ("G2 EMA - v2.2 EMA", "g2_ema_vs_v2_2_ema"),
        ("v2.2 EMA - v2.1 EMA", "v2_2_ema_vs_v2_1_ema"),
    ]
    paired = summary["paired_comparisons"]
    for clabel, ckey in comp_labels:
        block = paired[ckey]
        for metric in ("Overall", "Many", "Medium", "Few", "dead_class_count"):
            p = block[metric]
            ds = p["deltas"]
            lines.append(
                f"| {clabel} | {metric} | {ds[0]:+.2f} | {ds[1]:+.2f} | {ds[2]:+.2f} | {p['mean_delta']:+.2f} ± {p['std_delta']:.2f} | {p['win_ratio']} |"
            )

    lines.extend(["", "## 3. Per-Class Test Accuracy (%, 3-Seed Mean ± Std)", ""])
    header = "| Class | Group | Orig BCL (Stu) | v2.1 (EMA) | v2.2 (EMA) | G2 (Stu) | G2 (EMA) |"
    lines.extend([header, "|---|---|---:|---:|---:|---:|---:|"])
    cnames = summary["class_names"]
    for c in range(10):
        grp = "Many" if c <= 2 else ("Medium" if c <= 6 else "Few")
        lines.append(
            f"| {c}: {cnames[c]} | {grp} | "
            f"{_fmt_ms(agg['original_bcl__student']['per_class_accuracy_percent'][c])} | "
            f"{_fmt_ms(agg['v2_1__ema_teacher']['per_class_accuracy_percent'][c])} | "
            f"{_fmt_ms(agg['v2_2__ema_teacher']['per_class_accuracy_percent'][c])} | "
            f"{_fmt_ms(agg['g2__student']['per_class_accuracy_percent'][c])} | "
            f"{_fmt_ms(agg['g2__ema_teacher']['per_class_accuracy_percent'][c])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit 4-arm 3-seed CIFAR-10N-LT runs.")
    parser.add_argument("--p2-root", type=Path, default=DEFAULT_P2_ROOT)
    parser.add_argument("--stage1-root", type=Path, default=DEFAULT_STAGE1_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "BCL_LTN" / "outputs" / "G2_EXTERNAL_VALIDATION_20261204",
    )
    args = parser.parse_args()
    summary = build_cifar10n_report(default_cifar10n_run_dirs(args.p2_root), args.stage1_root, args.output_dir)
    print(json.dumps(summary["paired_comparisons"]["g2_student_vs_original_bcl_student"], indent=2))


if __name__ == "__main__":
    main()
