"""Paired 3-seed audit: Original BCL Student vs Frozen G2 (CIFAR-100N Real).

Strictly reads saved JSON metadata/metrics artifacts (no model execution,
no dataset/TEST file opening, no checkpoints loaded). Evaluates:
- Primary fairness comparison: Original BCL Student vs G2 Student
- Secondary reference comparison: Original BCL Student vs G2 EMA Teacher
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from BCL_LTN.audit_v23_g1_g2_multiseed import (
    EXPECTED_INDICES_SHA256,
    EXPECTED_INIT_MODEL_SHA256,
    EXPECTED_OBSERVED_SHA256,
    EXPECTED_TEST_FILE_SHA256,
    mean_std_ddof1,
    paired_stats,
)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(r"D:\xiangmuxunlian\xin")
SEEDS = (42, 43, 44)
DEFAULT_OUT_DIR = REPO / "BCL_LTN" / "outputs" / "G2_EXTERNAL_VALIDATION_20261204"

# Verified IF=100 CIFAR-100-LT Few class IDs (clean_counts < 20): classes 65..99.
FEW_CLASS_IDS = list(range(65, 100))


def default_original_bcl_dirs(val_root: Path = DEFAULT_OUT_DIR) -> Dict[int, Path]:
    return {
        42: MAIN_REPO / "BCL_LTN" / "outputs" / "BCL_cifar100n_real_seed42_20261127",
        43: val_root / "original_bcl_seed43",
        44: val_root / "original_bcl_seed44",
    }


def default_g2_dirs() -> Dict[int, Path]:
    return {
        42: MAIN_REPO / ".worktrees" / "v23_multiseed" / "BCL_LTN" / "outputs" / "V23_G1_G2_MULTISEED_CONFIRMATION_20261203" / "G2_R2_SEED42",
        43: MAIN_REPO / ".worktrees" / "v23_multiseed" / "BCL_LTN" / "outputs" / "V23_G1_G2_MULTISEED_CONFIRMATION_20261203" / "G2_R2_SEED43",
        44: MAIN_REPO / ".worktrees" / "v23_phase2" / "BCL_LTN" / "outputs" / "V23_PHASE2_SEED44_20261202" / "G2_v23_r2_cifar100n_real_seed44",
    }


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required audit file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def extract_original_bcl_run(seed: int, root_dir: Path) -> Dict[str, Any]:
    env = _read_json(root_dir / "environment.json")
    run_subdir = root_dir / f"BCL_cifar100n_real_seed{seed}"
    ft = _read_json(run_subdir / "final_test_metrics.json")
    ts = _read_json(run_subdir / "training_summary.json")

    class_acc_pct = [float(x) * 100.0 for x in ft["class_accuracy"]]
    if len(class_acc_pct) != 100:
        raise RuntimeError(f"Expected 100 classes in Original BCL seed {seed}, got {len(class_acc_pct)}")
    few_vals = [class_acc_pct[c] for c in FEW_CLASS_IDS]

    opens_before = int(ft.get("official_test_opens_before_gate", ts.get("official_test_opens_before_gate", -1)))
    eval_passes = int(ft.get("official_test_eval_passes", -1))
    init_sha = ts.get("initial_model_state_sha256")
    idx_sha = env.get("indices_sha256")
    obs_sha = env.get("noisy_labels_sha256")

    return {
        "arm": "Original BCL",
        "seed": int(seed),
        "run_dir": str(root_dir),
        "epochs_completed": int(ts.get("epochs_completed", -1)),
        "optimizer_updates": int(ts.get("optimizer_updates", -1)),
        "init_sha256": init_sha,
        "init_sha_ok": init_sha == EXPECTED_INIT_MODEL_SHA256[seed],
        "indices_sha_ok": idx_sha == EXPECTED_INDICES_SHA256,
        "observed_sha_ok": obs_sha == EXPECTED_OBSERVED_SHA256,
        "official_test_opens_before_gate": opens_before,
        "official_test_eval_passes": eval_passes,
        "single_test_policy_ok": bool(opens_before == 0 and eval_passes == 1),
        "metrics_student": {
            "Overall": float(ft["overall"]),
            "Many": float(ft["Many"]),
            "Medium": float(ft["Medium"]),
            "Few": float(ft["Few"]),
            "zero_class_count": int(sum(1 for x in class_acc_pct if x == 0.0)),
            "few_le_5_count": int(sum(1 for x in few_vals if x <= 5.0)),
            "per_class_accuracy_percent": class_acc_pct,
        },
        "training_seconds": float(ts.get("total_training_seconds", 0.0)),
    }


def extract_g2_run(seed: int, run_dir: Path) -> Dict[str, Any]:
    rs = _read_json(run_dir / "run_summary.json")
    ft = _read_json(run_dir / "final_test_metrics.json")
    prov = dict(rs.get("provenance") or {})
    init_sha = rs.get("init_model_state_sha256") or prov.get("init_model_state_sha256")
    idx_sha = rs.get("indices_sha256") or prov.get("indices_sha256")
    obs_sha = rs.get("observed_labels_sha256") or rs.get("regime_manifest_observed_sha256")
    test_opens = int(ft.get("official_test_opens", -1))

    def _summarize(block: Dict[str, Any]) -> Dict[str, Any]:
        # On balanced CIFAR-100 TEST (100 images/class), per_class_correct equals %.
        pc = [float(x) for x in block["per_class_correct"]]
        if len(pc) != 100:
            raise RuntimeError(f"Expected 100 classes in G2 seed {seed}")
        few_vals = [pc[c] for c in FEW_CLASS_IDS]
        m = block["metrics"]
        return {
            "Overall": float(m["Overall"]),
            "Many": float(m["Many"]),
            "Medium": float(m["Medium"]),
            "Few": float(m["Few"]),
            "zero_class_count": int(sum(1 for x in pc if x == 0.0)),
            "few_le_5_count": int(sum(1 for x in few_vals if x <= 5.0)),
            "per_class_accuracy_percent": pc,
        }

    return {
        "arm": "G2",
        "seed": int(seed),
        "run_dir": str(run_dir),
        "epochs_completed": int(rs.get("epochs_completed", -1)),
        "optimizer_updates": int(rs.get("total_optimizer_updates", -1)),
        "init_sha256": init_sha,
        "init_sha_ok": init_sha == EXPECTED_INIT_MODEL_SHA256[seed],
        "indices_sha_ok": idx_sha == EXPECTED_INDICES_SHA256,
        "observed_sha_ok": obs_sha == EXPECTED_OBSERVED_SHA256,
        "test_file_sha_ok": ft.get("test_file_sha256") == EXPECTED_TEST_FILE_SHA256,
        "official_test_opens": test_opens,
        "single_test_policy_ok": bool(test_opens == 1),
        "metrics_student": _summarize(ft["student"]),
        "metrics_ema": _summarize(ft["ema_teacher"]),
        "training_seconds": float(rs.get("total_seconds", 0.0)),
    }


def _aggregate_block(runs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for metric in ("Overall", "Many", "Medium", "Few", "zero_class_count", "few_le_5_count"):
        vals = [r[key][metric] for r in runs]
        out[metric] = mean_std_ddof1(vals)
    return out


def _paired_comparison(g2_runs: List[Dict[str, Any]], bcl_runs: List[Dict[str, Any]], g2_key: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for metric, hib in (
        ("Overall", True),
        ("Many", True),
        ("Medium", True),
        ("Few", True),
        ("zero_class_count", False),
        ("few_le_5_count", False),
    ):
        g_vals = [r[g2_key][metric] for r in g2_runs]
        b_vals = [r["metrics_student"][metric] for r in bcl_runs]
        out[metric] = paired_stats(g_vals, b_vals, higher_is_better=hib)
    return out


def build_report(
    bcl_dirs: Dict[int, Path],
    g2_dirs: Dict[int, Path],
    output_dir: Path,
) -> Dict[str, Any]:
    bcl_runs = [extract_original_bcl_run(s, bcl_dirs[s]) for s in SEEDS]
    g2_runs = [extract_g2_run(s, g2_dirs[s]) for s in SEEDS]

    all_provenance_valid = all(
        r["epochs_completed"] == 200
        and r["optimizer_updates"] == 8600
        and r["init_sha_ok"]
        and r["indices_sha_ok"]
        and r["observed_sha_ok"]
        and r["single_test_policy_ok"]
        for r in bcl_runs + g2_runs
    )
    if not all_provenance_valid:
        raise RuntimeError("Provenance or TEST policy check failed across Original BCL / G2 runs")

    agg = {
        "Original BCL (Student)": _aggregate_block(bcl_runs, "metrics_student"),
        "G2 (Student)": _aggregate_block(g2_runs, "metrics_student"),
        "G2 (EMA)": _aggregate_block(g2_runs, "metrics_ema"),
    }
    paired_primary = _paired_comparison(g2_runs, bcl_runs, "metrics_student")
    paired_secondary = _paired_comparison(g2_runs, bcl_runs, "metrics_ema")

    summary = _sanitize_json(
        {
            "benchmark": "CIFAR-100N Real (IF=100, fixed 10,847-sample TRAIN IDs)",
            "seeds": list(SEEDS),
            "all_provenance_valid": all_provenance_valid,
            "runs_original_bcl": bcl_runs,
            "runs_g2": g2_runs,
            "aggregates": agg,
            "paired_primary_g2_student_vs_original_bcl_student": paired_primary,
            "paired_secondary_g2_ema_vs_original_bcl_student": paired_secondary,
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "G2_VS_ORIGINAL_BCL_CIFAR100N_3SEED_REPORT.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = _format_markdown_report(summary)
    (output_dir / "G2_VS_ORIGINAL_BCL_CIFAR100N_3SEED_REPORT.md").write_text(md, encoding="utf-8")
    return summary


def _fmt_ms(stat: Dict[str, Any], digits: int = 2) -> str:
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def _format_markdown_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# CIFAR-100N Real Paired 3-Seed Comparison: Original BCL vs Frozen G2",
        "",
        "- Benchmark: `cifar100n_real` (`IF=100`, `N=10,847`, `K=100`, Seeds `42 / 43 / 44`)",
        f"- All provenance & single-use TEST audits valid: `{summary['all_provenance_valid']}`",
        "- Primary evaluation convention: **Original BCL Student vs G2 Student** (fair single-model control, since Original BCL has no EMA teacher); **G2 EMA** is reported separately as a secondary reference.",
        "- Statistical note: `N=3` paired seeds (`ddof=1` sample std, per-seed deltas, win counts out of 3; no p-values claimed).",
        "",
        "## 1. Per-Seed Final TEST Metrics (%)",
        "",
        "| Seed | Arm | Eval Model | Overall | Many | Medium | Few | Dead (`0%`) | Few `<=5%` | Init SHA Match |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for b, g in zip(summary["runs_original_bcl"], summary["runs_g2"]):
        bs = b["metrics_student"]
        gs = g["metrics_student"]
        ge = g["metrics_ema"]
        lines.append(
            f"| {b['seed']} | Original BCL | Student | {bs['Overall']:.2f} | {bs['Many']:.2f} | {bs['Medium']:.2f} | {bs['Few']:.2f} | {bs['zero_class_count']} | {bs['few_le_5_count']} | `{b['init_sha_ok']}` |"
        )
        lines.append(
            f"| {g['seed']} | G2 (frozen) | Student | {gs['Overall']:.2f} | {gs['Many']:.2f} | {gs['Medium']:.2f} | {gs['Few']:.2f} | {gs['zero_class_count']} | {gs['few_le_5_count']} | `{g['init_sha_ok']}` |"
        )
        lines.append(
            f"| {g['seed']} | G2 (frozen) | EMA (ref) | {ge['Overall']:.2f} | {ge['Many']:.2f} | {ge['Medium']:.2f} | {ge['Few']:.2f} | {ge['zero_class_count']} | {ge['few_le_5_count']} | `{g['init_sha_ok']}` |"
        )

    agg = summary["aggregates"]
    lines.extend(
        [
            "",
            "## 2. Three-Seed Summary (`mean ± std`, `ddof=1`)",
            "",
            "| Arm & Model | Overall | Many | Medium | Few | Dead (`0%`) | Few `<=5%` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label in ("Original BCL (Student)", "G2 (Student)", "G2 (EMA)"):
        a = agg[label]
        lines.append(
            f"| {label} | {_fmt_ms(a['Overall'])} | {_fmt_ms(a['Many'])} | {_fmt_ms(a['Medium'])} | {_fmt_ms(a['Few'])} | {_fmt_ms(a['zero_class_count'])} | {_fmt_ms(a['few_le_5_count'])} |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired Deltas (`G2 - Original BCL`)",
            "",
            "| Comparison | Metric | Δ Seed 42 | Δ Seed 43 | Δ Seed 44 | Mean Δ ± Std | Win Count |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, block in (
        ("Primary: G2 Student - Orig BCL Student", summary["paired_primary_g2_student_vs_original_bcl_student"]),
        ("Secondary: G2 EMA - Orig BCL Student", summary["paired_secondary_g2_ema_vs_original_bcl_student"]),
    ):
        for metric in ("Overall", "Many", "Medium", "Few", "zero_class_count", "few_le_5_count"):
            p = block[metric]
            ds = p["deltas"]
            lines.append(
                f"| {label} | {metric} | {ds[0]:+.2f} | {ds[1]:+.2f} | {ds[2]:+.2f} | {p['mean_delta']:+.2f} ± {p['std_delta']:.2f} | {p['win_ratio']} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit 3-seed Original BCL vs G2 on CIFAR-100N Real.")
    parser.add_argument("--val-root", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    summary = build_report(default_original_bcl_dirs(args.val_root), default_g2_dirs(), args.val_root)
    print(json.dumps(summary["paired_primary_g2_student_vs_original_bcl_student"], indent=2))


if __name__ == "__main__":
    main()
