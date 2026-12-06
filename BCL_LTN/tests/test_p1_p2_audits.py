"""Unit tests for P1 (CIFAR-100N Original BCL vs G2) and P2 (CIFAR-10N-LT) JSON audits."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from BCL_LTN.audit_cifar10n_lt_4arm_3seed import ARMS, SEEDS, build_cifar10n_report
from BCL_LTN.audit_g2_original_bcl_paired_3seed import (
    EXPECTED_INDICES_SHA256,
    EXPECTED_INIT_MODEL_SHA256,
    EXPECTED_OBSERVED_SHA256,
    EXPECTED_TEST_FILE_SHA256,
    build_report,
)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def test_p1_paired_audit_synthetic(tmp_path: Path):
    bcl_dirs = {}
    g2_dirs = {}
    for seed in (42, 43, 44):
        broot = tmp_path / f"bcl_{seed}"
        bsub = broot / f"BCL_cifar100n_real_seed{seed}"
        _write_json(
            broot / "environment.json",
            {
                "indices_sha256": EXPECTED_INDICES_SHA256,
                "noisy_labels_sha256": EXPECTED_OBSERVED_SHA256,
            },
        )
        cls_acc = [0.45] * 100
        cls_acc[90] = 0.0
        _write_json(
            bsub / "final_test_metrics.json",
            {
                "official_test_opens_before_gate": 0,
                "official_test_eval_passes": 1,
                "overall": 40.0 + (seed - 42),
                "Many": 50.0,
                "Medium": 40.0,
                "Few": 25.0,
                "class_accuracy": cls_acc,
            },
        )
        _write_json(
            bsub / "training_summary.json",
            {
                "epochs_completed": 200,
                "optimizer_updates": 8600,
                "official_test_opens_before_gate": 0,
                "initial_model_state_sha256": EXPECTED_INIT_MODEL_SHA256[seed],
                "total_training_seconds": 3300.0,
            },
        )
        bcl_dirs[seed] = broot

        gdir = tmp_path / f"g2_{seed}"
        stu_pc = [46] * 100
        ema_pc = [48] * 100
        _write_json(
            gdir / "run_summary.json",
            {
                "seed": seed,
                "init_model_state_sha256": EXPECTED_INIT_MODEL_SHA256[seed],
                "indices_sha256": EXPECTED_INDICES_SHA256,
                "observed_labels_sha256": EXPECTED_OBSERVED_SHA256,
                "epochs_completed": 200,
                "total_optimizer_updates": 8600,
                "total_seconds": 2200.0,
            },
        )
        _write_json(
            gdir / "final_test_metrics.json",
            {
                "official_test_opens": 1,
                "test_file_sha256": EXPECTED_TEST_FILE_SHA256,
                "student": {
                    "metrics": {"Overall": 42.0 + (seed - 42), "Many": 52.0, "Medium": 42.0, "Few": 28.0},
                    "per_class_correct": stu_pc,
                },
                "ema_teacher": {
                    "metrics": {"Overall": 43.0 + (seed - 42), "Many": 53.0, "Medium": 43.0, "Few": 29.0},
                    "per_class_correct": ema_pc,
                },
            },
        )
        g2_dirs[seed] = gdir

    out_dir = tmp_path / "report_out"
    summary = build_report(bcl_dirs, g2_dirs, out_dir)
    assert summary["all_provenance_valid"] is True
    assert summary["paired_primary_g2_student_vs_original_bcl_student"]["Few"]["mean_delta"] == pytest.approx(3.0)
    assert summary["paired_primary_g2_student_vs_original_bcl_student"]["Few"]["win_ratio"] == "3/3"
    assert (out_dir / "G2_VS_ORIGINAL_BCL_CIFAR100N_3SEED_REPORT.md").is_file()


def test_p2_4arm_audit_synthetic(tmp_path: Path):
    stage1_root = tmp_path / "stage1"
    _write_json(
        stage1_root / "cifar10n_worse" / "manifest.json",
        {
            "indices_sha256": "idx_sha_10n",
            "observed_labels_sha256": "obs_sha_10n",
            "human_pt_sha256": "human_sha_10n",
            "class_names": [f"c{i}" for i in range(10)],
            "full_dataset_noise_rates": {"worse_label": 0.40208},
        },
    )

    p2_root = tmp_path / "p2"
    run_dirs = {arm: {} for arm in ARMS}
    for arm_idx, arm in enumerate(ARMS):
        for seed in SEEDS:
            rdir = p2_root / f"{arm}_seed{seed}"
            run_dirs[arm][seed] = rdir
            stu_acc = [45.0 + arm_idx] * 10
            ema_acc = [47.0 + arm_idx] * 10
            ft = {
                "student": {
                    "metrics": {"Overall": 45.0 + arm_idx, "Many": 60.0, "Medium": 40.0, "Few": 30.0 + arm_idx},
                    "per_class_accuracy_percent": stu_acc,
                    "dead_class_count": 0,
                }
            }
            if arm != "original_bcl":
                ft["ema_teacher"] = {
                    "metrics": {"Overall": 47.0 + arm_idx, "Many": 62.0, "Medium": 42.0, "Few": 33.0 + arm_idx},
                    "per_class_accuracy_percent": ema_acc,
                    "dead_class_count": 0,
                }
            _write_json(rdir / "final_test_metrics.json", ft)
            _write_json(
                rdir / "run_summary.json",
                {
                    "init_state_sha256": f"init_sha_{seed}",
                    "indices_sha256": "idx_sha_10n",
                    "observed_labels_sha256": "obs_sha_10n",
                    "epochs_completed": 200,
                    "total_optimizer_updates": 9800,
                    "official_test_opens": 1,
                    "official_test_denied": 0,
                    "truth_denied": 0,
                    "total_training_seconds": 1500.0,
                    "offline_truth_summary": {},
                },
            )

    out_dir = tmp_path / "p2_report"
    summary = build_cifar10n_report(run_dirs, stage1_root, out_dir)
    assert summary["all_provenance_valid"] is True
    assert all(summary["init_match_by_seed"].values())
    assert summary["paired_comparisons"]["g2_student_vs_original_bcl_student"]["Few"]["mean_delta"] == pytest.approx(3.0)
    assert summary["paired_comparisons"]["g2_student_vs_original_bcl_student"]["Few"]["win_ratio"] == "3/3"
    assert (out_dir / "G2_CIFAR10N_LT_IF100_3SEED_REPORT.md").is_file()
