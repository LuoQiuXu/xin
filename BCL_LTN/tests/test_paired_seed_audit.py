"""Unit tests for strict paired Seed 42/43/44 smoke & formal auditing."""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Dict

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import BCL_LTN.audit_paired_seed_runs as auditor


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _make_smoke_receipt(seed: int, method: str, init_sha: str, loss_lc: float = 7.1) -> Dict[str, object]:
    is_leg = method == "legacy_v2"
    return {
        "passed": True,
        "regime": "cifar100n_real",
        "seed": seed,
        "method_mode": method,
        "paired_group_id": f"cifar100n_real_seed{seed}",
        "init_model_state_sha256": init_sha,
        "init_file_sha256": f"file_{init_sha}",
        "initialization_method": "unit_test",
        "official_test_opens": 0,
        "truth_opens": 0,
        "provenance": {
            "regime": "cifar100n_real",
            "seed": seed,
            "init_model_state_sha256": init_sha,
            "init_file_sha256": f"file_{init_sha}",
            "regime_manifest_observed_sha256": "obs_sha_fixed",
            "indices_sha256": "idx_sha_fixed",
            "observed_labels_sha256": "obs_sha_fixed",
            "PiW_applied": not is_leg,
            "prior_calibration_applied": not is_leg,
            "g5_mode": "off",
            "init": {"model_state_sha256": init_sha},
            "hyperparams": {"g5_mode": "off"},
        },
        "phases": {
            "warmup_instance": {
                "epoch_seed": seed * 100000,
                "lr": 0.03,
                "identity": {
                    "source_indices_sha256": "src_w",
                    "observed_labels_sha256": "obs_w",
                    "augmented_views_sha256": f"aug_w_{seed}",
                },
                "raw_three_view_logits_sha256": f"logits_w_{seed}",
                "actual_calls": {"backbone": 1, "sample_mlp": 1, "prototype_mlp": 0, "optimizer": 1},
                "loss_lc": loss_lc,
                "loss_bcl": 6.5,
            },
            "semantic_active": {
                "epoch_seed": seed * 100000 + 20,
                "lr": 0.10,
                "identity": {
                    "source_indices_sha256": "src_s",
                    "observed_labels_sha256": "obs_s",
                    "augmented_views_sha256": f"aug_s_{seed}",
                },
                "raw_three_view_logits_sha256": f"logits_s_{seed}",
                "actual_calls": {"backbone": 1, "sample_mlp": 1, "prototype_mlp": 1, "optimizer": 1},
                "loss_lc": 7.2,
                "loss_bcl": 1.6,
                "em_check": {
                    "em_mode": "legacy_v2" if is_leg else "controlled_v21",
                    "calibration_applied": not is_leg,
                    "calibration_transition_source": "not_applied_legacy_v2" if is_leg else "raw",
                    "raw_em_noise_rate": 0.31 if is_leg else 0.49,
                },
            },
        },
    }


def _make_formal_run(
    run_dir: Path,
    seed: int,
    method: str,
    init_sha: str,
    *,
    ema_overall: float,
    student_overall: float,
    tamper_epoch_hash: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    checkpoints = []
    for ep in (40, 100, 160, 180, 200):
        (ckpt_dir / f"epoch_{ep:03d}.pth").write_bytes(b"stub")
        checkpoints.append(
            {
                "epoch": ep,
                "path": str(ckpt_dir / f"epoch_{ep:03d}.pth"),
                "sha256": f"ckpt_sha_{ep}",
                "model_state_sha256": f"m_{ep}",
                "ema_state_sha256": f"e_{ep}",
            }
        )

    pcc_ema = [60] * 100
    pcc_ema[99] = 0
    pcc_ema[98] = 5
    pcc_stu = [58] * 100
    pcc_stu[99] = 0
    test_metrics = {
        "official_test_opens": 1,
        "test_file_sha256": "cifar100_test_sha_fixed",
        "ema_teacher": {
            "metrics": {
                "Overall": ema_overall,
                "Many": ema_overall + 10.0,
                "Medium": ema_overall + 1.0,
                "Few": ema_overall - 15.0,
            },
            "per_class_correct": pcc_ema,
        },
        "student": {
            "metrics": {
                "Overall": student_overall,
                "Many": student_overall + 10.0,
                "Medium": student_overall + 1.0,
                "Few": student_overall - 15.0,
            },
            "per_class_correct": pcc_stu,
        },
    }
    _write_json(run_dir / "final_test_metrics.json", test_metrics)

    is_legacy_42 = seed == 42 and method == "legacy_v2"
    init_block = {
        "source": f"D:/repo/init_seed{seed}.pth",
        "file_sha256": auditor.SEED42_FILE_SHA256 if seed == 42 else f"file_{seed}",
        "model_state_sha256": init_sha,
    }
    prov = {
        "regime": "cifar100n_real",
        "regime_manifest_observed_sha256": "obs_sha_fixed",
        "init": init_block,
    }
    if not is_legacy_42:
        prov.update(
            {
                "seed": seed,
                "init_model_state_sha256": init_sha,
                "indices_sha256": "idx_sha_fixed",
                "observed_labels_sha256": "obs_sha_fixed",
            }
        )
    summary = {
        "regime": "cifar100n_real",
        "epochs_completed": 200,
        "total_optimizer_updates": 8600,
        "official_test_opens": 1,
        "truth_opens": 0,
        "provenance": prov,
        "checkpoints": checkpoints,
        "test_summary": test_metrics,
    }
    if not is_legacy_42:
        summary["seed"] = seed
        summary["init_model_state_sha256"] = init_sha
        summary["indices_sha256"] = "idx_sha_fixed"
        summary["observed_labels_sha256"] = "obs_sha_fixed"
    _write_json(run_dir / "run_summary.json", summary)

    with (run_dir / "history.jsonl").open("w", encoding="utf-8") as hf:
        for ep_idx in range(200):
            s_hash = f"order_{seed}_{ep_idx}"
            if tamper_epoch_hash and ep_idx == 77:
                s_hash = "TAMPERED_ORDER"
            hf.write(
                json.dumps(
                    {
                        "epoch": ep_idx + 1,
                        "epoch_index": ep_idx,
                        "epoch_seed": seed * 100000 + ep_idx,
                        "sample_order_sha256": s_hash,
                    }
                )
                + "\n"
            )

    _write_json(
        run_dir / "online_em_truth_audit.json",
        {
            "rows": [
                {
                    "epoch": 195,
                    "realized_noise_rate": 0.3597,
                    "raw_estimated_noise_rate": 0.28 if method == "legacy_v2" else 0.31,
                    "blended_estimated_noise_rate": 0.27 if method == "legacy_v2" else 0.32,
                    "blended_T_mae": 0.007 if method == "legacy_v2" else 0.0065,
                    "blended_T_diag_mae": 0.17 if method == "legacy_v2" else 0.15,
                    "blended_row_tv_mean": 0.34 if method == "legacy_v2" else 0.32,
                    "blended_prior_mae": 0.0034 if method == "legacy_v2" else 0.0028,
                    "blended_prior_kl": 0.13 if method == "legacy_v2" else 0.088,
                    "blended_many_T_diag_mae": 0.14,
                    "blended_med_T_diag_mae": 0.15,
                    "blended_few_T_diag_mae": 0.21,
                    "blended_many_row_tv_mean": 0.28,
                    "blended_med_row_tv_mean": 0.32,
                    "blended_few_row_tv_mean": 0.39,
                    "blended_many_prior_mae": 0.003,
                    "blended_med_prior_mae": 0.002,
                    "blended_few_prior_mae": 0.001,
                }
            ]
        },
    )

    diag_dir = run_dir / "train_diagnostics"
    diag_dir.mkdir(exist_ok=True)
    with (run_dir / "train_diagnostics.csv").open("w", encoding="utf-8", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(
            [
                "epoch",
                "clean_source_group",
                "clean_correct",
                "clean_total",
                "clean_accuracy_pct",
                "wrong_label_memorized",
                "noisy_total",
                "wrong_label_memorization_pct",
            ]
        )
        for ep in (160, 180, 200):
            base = 60.0 if method == "legacy_v2" else 62.0
            _write_json(
                diag_dir / f"epoch_{ep:03d}.json",
                {
                    "epoch": ep,
                    "clean_subset_accuracy": {
                        g: {"accuracy_percent": base + i} for i, g in enumerate(auditor.GROUPS)
                    },
                    "noisy_subset_wrong_label_memorization_rate": {
                        g: {"memorization_rate_percent": 18.0 + i} for i, g in enumerate(auditor.GROUPS)
                    },
                    "ema_clean_subset_accuracy": {
                        g: {"accuracy_percent": base + 12.0 + i} for i, g in enumerate(auditor.GROUPS)
                    },
                    "ema_noisy_subset_wrong_label_memorization_rate": {
                        g: {"memorization_rate_percent": 22.0 + i} for i, g in enumerate(auditor.GROUPS)
                    },
                },
            )
            for i, g in enumerate(auditor.GROUPS):
                writer.writerow([ep, g, 100, 200, base + i, 20, 100, 18.0 + i])


def test_smoke_pairing_audit_passes_and_detects_mismatch(tmp_path: Path) -> None:
    smoke_root = tmp_path / "smoke"
    init_map = {
        42: auditor.SEED42_MODEL_SHA256,
        43: "seed43_sha_distinct",
        44: "seed44_sha_distinct",
    }
    for s, isha in init_map.items():
        for m in ("legacy_v2", "estimator_only"):
            _write_json(
                smoke_root / f"seed{s}" / m / "smoke_receipt.json",
                _make_smoke_receipt(s, m, isha),
            )
    summary = auditor.run_smoke_pairing_audit(
        smoke_root=smoke_root, verify_seed42_regression=False
    )
    assert summary["status"] == "PASSED"
    assert (smoke_root / "smoke_pairing_audit.json").is_file()
    assert (smoke_root / "SMOKE_PAIRING_REPORT.md").is_file()

    # Corrupt loss_lc on seed43 estimator_only -> must fail closed.
    _write_json(
        smoke_root / "seed43" / "estimator_only" / "smoke_receipt.json",
        _make_smoke_receipt(43, "estimator_only", init_map[43], loss_lc=9.99),
    )
    with pytest.raises(RuntimeError, match="Smoke pairing audit failed"):
        auditor.run_smoke_pairing_audit(smoke_root=smoke_root, verify_seed42_regression=False)


def test_formal_paired_audit_stats_and_refuses_mismatched_hashes(tmp_path: Path) -> None:
    init_map = {
        42: auditor.SEED42_MODEL_SHA256,
        43: "seed43_sha_distinct",
        44: "seed44_sha_distinct",
    }
    scores = {
        42: (41.82, 42.39, 42.02, 42.26),
        43: (41.00, 42.50, 41.20, 42.20),
        44: (42.50, 43.40, 42.10, 43.10),
    }
    run_dirs = {}
    for s in (42, 43, 44):
        l_ema, e_ema, l_stu, e_stu = scores[s]
        run_dirs[s] = {
            "legacy_v2": tmp_path / f"s{s}_leg",
            "estimator_only": tmp_path / f"s{s}_est",
        }
        _make_formal_run(
            run_dirs[s]["legacy_v2"],
            s,
            "legacy_v2",
            init_map[s],
            ema_overall=l_ema,
            student_overall=l_stu,
        )
        _make_formal_run(
            run_dirs[s]["estimator_only"],
            s,
            "estimator_only",
            init_map[s],
            ema_overall=e_ema,
            student_overall=e_stu,
        )

    out_dir = tmp_path / "audit_ok"
    res = auditor.run_formal_paired_audit(run_dirs=run_dirs, output_dir=out_dir)
    assert res["status"] == "PASSED"
    assert (out_dir / "paired_seed_summary.json").is_file()
    report_txt = (out_dir / "PAIRED_SEED43_44_CONFIRMATION_REPORT.md").read_text(encoding="utf-8")
    assert "do not claim statistical significance" in report_txt.lower() or "ddof=1" in report_txt

    ema_ov = res["aggregated_across_seeds"]["official_test"]["ema_teacher"]["Overall"]
    expected_est_mean = statistics.mean([42.39, 42.50, 43.40])
    expected_est_std = statistics.stdev([42.39, 42.50, 43.40])
    assert ema_ov["estimator_only"]["mean"] == pytest.approx(expected_est_mean, abs=1e-12)
    assert ema_ov["estimator_only"]["std_ddof1"] == pytest.approx(expected_est_std, abs=1e-12)
    assert res["aggregated_across_seeds"]["few_class_distribution"]["estimator_only"]["ema_teacher"]["per_seed"]["42"]["classes_zero_pct_count"] == 1
    assert res["aggregated_across_seeds"]["few_class_distribution"]["estimator_only"]["ema_teacher"]["per_seed"]["42"]["classes_below_10pct_count"] == 2

    # Tamper sample_order_sha256 in seed44 estimator_only -> refuse 3-seed aggregation!
    _make_formal_run(
        run_dirs[44]["estimator_only"],
        44,
        "estimator_only",
        init_map[44],
        ema_overall=43.40,
        student_overall=43.10,
        tamper_epoch_hash=True,
    )
    out_bad = tmp_path / "audit_bad"
    with pytest.raises(RuntimeError, match="refused to aggregate"):
        auditor.run_formal_paired_audit(run_dirs=run_dirs, output_dir=out_bad)
    bad_summary = json.loads((out_bad / "paired_seed_summary.json").read_text(encoding="utf-8"))
    assert bad_summary["status"] == "PAIRING_FAILED"
    assert bad_summary["aggregated_across_seeds"] is None
