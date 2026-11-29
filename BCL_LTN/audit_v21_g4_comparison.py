"""Offline export & G4-vs-G3 comparison audit for NTC-BCL v2.1 G4.

Reads ONLY already-completed G3 and G4 artifacts (`history.jsonl`, `em_snapshots`,
`train_diagnostics`, `final_test_metrics.json`, `online_em_truth_audit.json`,
`run_summary.json`) plus sealed TRAIN truth under RegimeTruthGate (never opening
official CIFAR-100 TEST).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from BCL_LTN.audit_v2_exact_estimator_alignment import compute_detailed_prior_and_group_metrics
from BCL_LTN.make_noisy_lt import group_class_ids
from BCL_LTN.train_noisy_bcl import OfficialTestAudit, json_dump
from BCL_LTN.train_ntc_bcl_v2 import (
    BATCH_SIZE,
    DEFAULT_DATA_ROOT,
    DEFAULT_INDICES,
    DEFAULT_STAGE1_DATA_ROOT,
    K,
    N,
    RegimeTruthGate,
    load_regime_observed_inputs,
    read_json,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G4_COMPARISON_20261129"

RUNS = {
    "cifar100n_real": {
        "g3": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3_cifar100n_real_seed42_20261127",
        "g4": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G4_cifar100n_real_seed42_20261129",
    },
    "sym04": {
        "g3": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3_sym04_seed42_20261127",
        "g4": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G4_sym04_seed42_20261129",
    },
}


def export_history_csv(run_dir: Path) -> Path:
    rows_raw = [
        json.loads(line)
        for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    has_g4 = any((r.get("em_update") or {}).get("module_a") is not None for r in rows_raw)
    fieldnames = [
        "epoch", "epoch_index", "epoch_seed", "lr", "semantic_ramp",
        "loss_lc", "loss_bcl", "loss_total", "observed_accuracy_percent",
        "q_entropy_mean", "anchor_positive_mass_mean", "denominator_weight_min",
        "classifier_weight_norm_min", "classifier_weight_norm_median",
        "classifier_weight_norm_max", "small_weight_count",
        "raw_mean_offdiag_cosine", "raw_max_offdiag_cosine",
        "dir_mean_offdiag_cosine", "dir_max_offdiag_cosine",
        "em_raw_estimated_noise_rate", "em_calibrated_estimated_noise_rate",
        "em_blended_estimated_noise_rate", "em_global_diagonal_retention",
        "em_blended_prior_min", "em_blended_prior_max",
        "em_iterations", "em_converged",
        "em_f_top20", "em_f_top50", "em_f_all_macro",
        "em_kkt_residual", "em_frank_wolfe_gap", "em_hellinger_tether_final",
        "epoch_seconds", "sample_order_sha256",
    ]
    if has_g4:
        fieldnames.extend([
            "em_alpha_pi_applied", "em_alpha_t_applied",
            "em_ctrl_state_before", "em_ctrl_state_after",
            "em_ctrl_event", "em_history_eligible",
            "em_d3_raw_T", "em_hist_q_raw_T",
            "em_d3_blended_T", "em_hist_q_blended_T",
        ])

    out_rows = []
    for r in rows_raw:
        ph = r["prototype_health"]
        em = r.get("em_update") or {}
        pc = em.get("prior_calibration") or {}
        ma = em.get("module_a") or {}
        dd = ma.get("detector_decision") or {}
        out = {
            "epoch": r["epoch"],
            "epoch_index": r["epoch_index"],
            "epoch_seed": r["epoch_seed"],
            "lr": r["lr"],
            "semantic_ramp": r["semantic_ramp"],
            "loss_lc": r["loss_lc"],
            "loss_bcl": r["loss_bcl"],
            "loss_total": r["loss_total"],
            "observed_accuracy_percent": r["observed_accuracy_percent"],
            "q_entropy_mean": r["q_entropy_mean"],
            "anchor_positive_mass_mean": r["anchor_positive_mass_mean"],
            "denominator_weight_min": r["denominator_weight_min"],
            "classifier_weight_norm_min": ph["classifier_weight_norm_min"],
            "classifier_weight_norm_median": ph["classifier_weight_norm_median"],
            "classifier_weight_norm_max": ph["classifier_weight_norm_max"],
            "small_weight_count": ph["small_weight_count"],
            "raw_mean_offdiag_cosine": ph["raw_mean_offdiag_cosine"],
            "raw_max_offdiag_cosine": ph["raw_max_offdiag_cosine"],
            "dir_mean_offdiag_cosine": ph["dir_mean_offdiag_cosine"],
            "dir_max_offdiag_cosine": ph["dir_max_offdiag_cosine"],
            "em_raw_estimated_noise_rate": em.get("raw_estimated_noise_rate", ""),
            "em_calibrated_estimated_noise_rate": em.get("calibrated_estimated_noise_rate", ""),
            "em_blended_estimated_noise_rate": em.get("blended_estimated_noise_rate", ""),
            "em_global_diagonal_retention": em.get("global_diagonal_retention", ""),
            "em_blended_prior_min": em.get("blended_prior_min", ""),
            "em_blended_prior_max": em.get("blended_prior_max", ""),
            "em_iterations": em.get("em_iterations", ""),
            "em_converged": em.get("em_converged", ""),
            "em_f_top20": em.get("f_top20", ""),
            "em_f_top50": em.get("f_top50", ""),
            "em_f_all_macro": em.get("f_all_macro", ""),
            "em_kkt_residual": pc.get("max_kkt_residual", ""),
            "em_frank_wolfe_gap": pc.get("frank_wolfe_gap", ""),
            "em_hellinger_tether_final": pc.get("hellinger_tether_final", pc.get("hellinger_tether", "")),
            "epoch_seconds": r["epoch_seconds"],
            "sample_order_sha256": r["sample_order_sha256"],
        }
        if has_g4:
            out.update({
                "em_alpha_pi_applied": em.get("alpha_pi_applied", ""),
                "em_alpha_t_applied": em.get("alpha_t_applied", ""),
                "em_ctrl_state_before": ma.get("controller_state_before", ""),
                "em_ctrl_state_after": ma.get("controller_state_after", ""),
                "em_ctrl_event": ma.get("controller_event", ""),
                "em_history_eligible": ma.get("history_eligible", ""),
                "em_d3_raw_T": "" if dd.get("d3_raw_T") is None else dd.get("d3_raw_T"),
                "em_hist_q_raw_T": "" if dd.get("hist_q_raw_T") is None else dd.get("hist_q_raw_T"),
                "em_d3_blended_T": "" if dd.get("d3_blended_T") is None else dd.get("d3_blended_T"),
                "em_hist_q_blended_T": "" if dd.get("hist_q_blended_T") is None else dd.get("hist_q_blended_T"),
            })
        out_rows.append(out)

    csv_path = run_dir / "history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)
    return csv_path


def load_regime_truth_arrays(regime: str, truth_gate: RegimeTruthGate):
    dataset, _, _ = load_regime_observed_inputs(
        DEFAULT_STAGE1_DATA_ROOT / regime, DEFAULT_DATA_ROOT, DEFAULT_INDICES
    )
    truth_dir = DEFAULT_STAGE1_DATA_ROOT / regime / "truth"
    with truth_gate.offline_only():
        clean = np.load(truth_dir / "clean_labels.npy", allow_pickle=False)
        t_ref = np.load(truth_dir / "true_transition.npy", allow_pickle=False)
    clean_counts = np.bincount(clean, minlength=K)
    pi_true = clean_counts.astype(np.float64) / float(N)
    t_emp = np.zeros((K, K), dtype=np.float64)
    for c in range(K):
        mask = clean == c
        cnt = int(mask.sum())
        if cnt > 0:
            t_emp[c] = np.bincount(dataset.observed[mask], minlength=K).astype(np.float64) / float(cnt)
    groups = group_class_ids(clean_counts)
    return clean_counts, pi_true, t_ref, t_emp, groups


def export_em_group_trajectory(
    run_dir: Path,
    clean_counts: np.ndarray,
    pi_true: np.ndarray,
    t_ref: np.ndarray,
    t_emp: np.ndarray,
    groups: Dict[str, np.ndarray],
) -> List[Dict[str, object]]:
    em_hist = {
        int(r["epoch"]): r["em_update"]
        for r in (
            json.loads(line)
            for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if r.get("em_update") is not None
    }
    snap_paths = sorted((run_dir / "em_snapshots").glob("epoch_*.npz"))
    rows: List[Dict[str, object]] = []
    for sp in snap_paths:
        ep = int(sp.stem.split("_")[1])
        with np.load(sp, allow_pickle=False) as arr:
            raw_pi = arr["raw_em_prior"].astype(np.float64)
            raw_t = arr["raw_em_transition"].astype(np.float64)
            cal_pi = arr["calibrated_prior"].astype(np.float64)
            bld_pi = arr["blended_prior"].astype(np.float64)
            bld_t = arr["blended_transition"].astype(np.float64)
            cal_t = bld_t if "alpha_t_applied" in arr.files else raw_t

        raw_det = compute_detailed_prior_and_group_metrics(raw_pi, raw_t, pi_true, t_ref, t_emp, clean_counts, groups)
        cal_det = compute_detailed_prior_and_group_metrics(cal_pi, cal_t, pi_true, t_ref, t_emp, clean_counts, groups)
        bld_det = compute_detailed_prior_and_group_metrics(bld_pi, bld_t, pi_true, t_ref, t_emp, clean_counts, groups)
        eu = em_hist[ep]
        pc = eu["prior_calibration"]
        row = {
            "epoch": ep,
            "raw_noise_est": float(1.0 - np.dot(raw_pi, np.diag(raw_t))),
            "calibrated_noise_est": float(1.0 - np.dot(cal_pi, np.diag(cal_t))),
            "blended_noise_est": float(1.0 - np.dot(bld_pi, np.diag(bld_t))),
            "blended_T_diag_mae_emp": bld_det["global_t_diag_mae_emp"],
            "blended_Row_TV_emp": bld_det["global_row_tv_mean_emp"],
            "blended_many_diag_mae": bld_det["groups"]["Many"]["t_diag_mae_emp"],
            "blended_med_diag_mae": bld_det["groups"]["Medium"]["t_diag_mae_emp"],
            "blended_few_diag_mae": bld_det["groups"]["Few"]["t_diag_mae_emp"],
            "blended_overall_spearman": bld_det["overall_spearman_prior"],
            "blended_many_pi_ratio": bld_det["groups"]["Many"]["prior_mass_ratio"],
            "blended_med_pi_ratio": bld_det["groups"]["Medium"]["prior_mass_ratio"],
            "blended_few_pi_ratio": bld_det["groups"]["Few"]["prior_mass_ratio"],
            "raw_few_spearman": raw_det["groups"]["Few"]["spearman_prior"],
            "calibrated_few_spearman": cal_det["groups"]["Few"]["spearman_prior"],
            "blended_few_spearman": bld_det["groups"]["Few"]["spearman_prior"],
            "blended_few_cv": bld_det["groups"]["Few"]["cv_estimated"],
            "blended_few_under_0_5x": bld_det["groups"]["Few"]["classes_under_0_5x_true"],
            "blended_few_over_2_0x": bld_det["groups"]["Few"]["classes_over_2_0x_true"],
            "many_noise_true_emp": bld_det["groups"]["Many"]["group_noise_true_emp"],
            "med_noise_true_emp": bld_det["groups"]["Medium"]["group_noise_true_emp"],
            "few_noise_true_emp": bld_det["groups"]["Few"]["group_noise_true_emp"],
            "many_noise_est": bld_det["groups"]["Many"]["group_noise_estimated"],
            "med_noise_est": bld_det["groups"]["Medium"]["group_noise_estimated"],
            "few_noise_est": bld_det["groups"]["Few"]["group_noise_estimated"],
            "f_top20": eu["f_top20"],
            "f_top50": eu["f_top50"],
            "f_all_macro": eu["f_all_macro"],
            "kkt_residual": pc.get("max_kkt_residual", 0.0),
            "frank_wolfe_gap": pc.get("frank_wolfe_gap", 0.0),
            "active_floor_count": pc.get("active_floor_count", 0),
        }
        rows.append(row)

    csv_path = run_dir / "online_em_group_trajectory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    truth_gates = {r: RegimeTruthGate(DEFAULT_STAGE1_DATA_ROOT / r) for r in RUNS}
    for g in truth_gates.values():
        g.install()
    test_gate = OfficialTestAudit(DEFAULT_DATA_ROOT)

    comp: Dict[str, object] = {}
    md_lines = ["# NTC-BCL v2.1 G4 vs G3 Experimental Audit", ""]

    for regime in ("cifar100n_real", "sym04"):
        g3_dir = RUNS[regime]["g3"]
        g4_dir = RUNS[regime]["g4"]
        export_history_csv(g4_dir)
        clean_counts, pi_true, t_ref, t_emp, groups = load_regime_truth_arrays(regime, truth_gates[regime])
        g4_traj = export_em_group_trajectory(g4_dir, clean_counts, pi_true, t_ref, t_emp, groups)
        g3_traj_rows = list(csv.DictReader((g3_dir / "online_em_group_trajectory.csv").open(encoding="utf-8")))
        g3_by_ep = {int(r["epoch"]): {k: float(v) for k, v in r.items() if k != "epoch"} for r in g3_traj_rows}
        g4_by_ep = {int(r["epoch"]): r for r in g4_traj}

        g3_test = read_json(g3_dir / "final_test_metrics.json")
        g4_test = read_json(g4_dir / "final_test_metrics.json")
        g3_diag = {
            (int(r["epoch"]), r["clean_source_group"]): r
            for r in csv.DictReader((g3_dir / "train_diagnostics.csv").open(encoding="utf-8"))
        }
        g4_diag = {
            (int(r["epoch"]), r["clean_source_group"]): r
            for r in csv.DictReader((g4_dir / "train_diagnostics.csv").open(encoding="utf-8"))
        }

        g3_audit = {r["epoch"]: r for r in read_json(g3_dir / "online_em_truth_audit.json")["rows"]}
        g4_audit = {r["epoch"]: r for r in read_json(g4_dir / "online_em_truth_audit.json")["rows"]}

        # Early Ep20-40 divergence check (calibrated_prior & blended_prior difference due to T_effective vs raw_T)
        early_diff = []
        for ep in (20, 25, 30, 35, 40):
            with np.load(g3_dir / "em_snapshots" / f"epoch_{ep:03d}.npz", allow_pickle=False) as z3, np.load(
                g4_dir / "em_snapshots" / f"epoch_{ep:03d}.npz", allow_pickle=False
            ) as z4:
                early_diff.append({
                    "epoch": ep,
                    "raw_T_max_abs_diff": float(np.max(np.abs(z4["raw_em_transition"] - z3["raw_em_transition"]))),
                    "raw_pi_max_abs_diff": float(np.max(np.abs(z4["raw_em_prior"] - z3["raw_em_prior"]))),
                    "cal_pi_max_abs_diff": float(np.max(np.abs(z4["calibrated_prior"] - z3["calibrated_prior"]))),
                    "cal_pi_l1_diff": float(np.sum(np.abs(z4["calibrated_prior"] - z3["calibrated_prior"]))),
                    "blended_pi_max_abs_diff": float(np.max(np.abs(z4["blended_prior"] - z3["blended_prior"]))),
                    "blended_T_max_abs_diff": float(np.max(np.abs(z4["blended_transition"] - z3["blended_transition"]))),
                    "g3_few_pi_ratio": g3_by_ep[ep]["blended_few_pi_ratio"],
                    "g4_few_pi_ratio": g4_by_ep[ep]["blended_few_pi_ratio"],
                    "g3_many_pi_ratio": g3_by_ep[ep]["blended_many_pi_ratio"],
                    "g4_many_pi_ratio": g4_by_ep[ep]["blended_many_pi_ratio"],
                })

        # Controller events from history.jsonl
        ctrl_events = []
        for l in (g4_dir / "history.jsonl").read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            eu = r.get("em_update")
            if eu and eu.get("module_a"):
                ma = eu["module_a"]
                if ma["controller_event"] != "STAY_NORMAL":
                    ctrl_events.append({
                        "epoch": r["epoch"],
                        "state": f"{ma['controller_state_before']}->{ma['controller_state_after']}",
                        "event": ma["controller_event"],
                        "alpha_t_applied": ma["alpha_t_applied"],
                        "next_alpha_t": ma["next_alpha_t"],
                    })

        test_delta = {}
        for ev in ("student", "ema_teacher"):
            test_delta[ev] = {
                grp: g4_test[ev]["metrics"][grp] - g3_test[ev]["metrics"][grp]
                for grp in ("Overall", "Many", "Medium", "Few")
            }

        late_traj = {}
        for ep in (160, 170, 175, 180, 185, 190, 195):
            late_traj[str(ep)] = {
                "g3": {
                    "blended_noise_est": g3_by_ep[ep]["blended_noise_est"],
                    "raw_noise_est": g3_by_ep[ep]["raw_noise_est"],
                    "blended_T_diag_mae_emp": g3_by_ep[ep]["blended_T_diag_mae_emp"],
                    "blended_Row_TV_emp": g3_by_ep[ep]["blended_Row_TV_emp"],
                    "blended_prior_kl": g3_audit[ep]["blended_prior_kl"],
                    "blended_few_pi_ratio": g3_by_ep[ep]["blended_few_pi_ratio"],
                    "blended_few_spearman": g3_by_ep[ep]["blended_few_spearman"],
                },
                "g4": {
                    "blended_noise_est": g4_by_ep[ep]["blended_noise_est"],
                    "raw_noise_est": g4_by_ep[ep]["raw_noise_est"],
                    "blended_T_diag_mae_emp": g4_by_ep[ep]["blended_T_diag_mae_emp"],
                    "blended_Row_TV_emp": g4_by_ep[ep]["blended_Row_TV_emp"],
                    "blended_prior_kl": g4_audit[ep]["blended_prior_kl"],
                    "blended_few_pi_ratio": g4_by_ep[ep]["blended_few_pi_ratio"],
                    "blended_few_spearman": g4_by_ep[ep]["blended_few_spearman"],
                },
            }

        comp[regime] = {
            "g3_test": {k: g3_test[k]["metrics"] for k in ("student", "ema_teacher")},
            "g4_test": {k: g4_test[k]["metrics"] for k in ("student", "ema_teacher")},
            "test_delta_pp": test_delta,
            "controller_events": ctrl_events,
            "ep195_audit_g3": g3_audit[195],
            "ep195_audit_g4": g4_audit[195],
            "ep195_group_g3": g3_by_ep[195],
            "ep195_group_g4": g4_by_ep[195],
            "late_ep160_195_trajectory": late_traj,
            "early_ep20_40_divergence": early_diff,
            "train_diag_milestones": {
                str(ep): {
                    grp: {
                        "g3_clean": float(g3_diag[(ep, grp)]["clean_accuracy_pct"]),
                        "g4_clean": float(g4_diag[(ep, grp)]["clean_accuracy_pct"]),
                        "g3_mem": float(g3_diag[(ep, grp)]["wrong_label_memorization_pct"]),
                        "g4_mem": float(g4_diag[(ep, grp)]["wrong_label_memorization_pct"]),
                    }
                    for grp in ("Overall", "Many", "Medium", "Few")
                }
                for ep in (40, 100, 160, 180, 200)
            },
        }

        md_lines.extend([
            f"## {regime}",
            "",
            "### Official TEST (G4 vs G3)",
            "| Evaluator | Model | Overall | Many | Medium | Few |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for ev in ("student", "ema_teacher"):
            m3 = g3_test[ev]["metrics"]
            m4 = g4_test[ev]["metrics"]
            d = test_delta[ev]
            md_lines.append(f"| {ev} | G3 | {m3['Overall']:.2f}% | {m3['Many']:.2f}% | {m3['Medium']:.2f}% | {m3['Few']:.2f}% |")
            md_lines.append(f"| {ev} | G4 | {m4['Overall']:.2f}% | {m4['Many']:.2f}% | {m4['Medium']:.2f}% | {m4['Few']:.2f}% |")
            md_lines.append(f"| {ev} | Delta (G4-G3) | {d['Overall']:+.2f} | {d['Many']:+.2f} | {d['Medium']:+.2f} | {d['Few']:+.2f} |")
        md_lines.extend([
            "",
            "### TRAIN Clean Subset & Wrong-Label Memorization (Student)",
            "| Epoch | G3 Clean (O/Ma/Me/Fe) | G4 Clean (O/Ma/Me/Fe) | G3 Mem% (O/Ma/Me/Fe) | G4 Mem% (O/Ma/Me/Fe) |",
            "| ---: | --- | --- | --- | --- |",
        ])
        for ep in (40, 100, 160, 180, 200):
            tm = comp[regime]["train_diag_milestones"][str(ep)]
            c3 = " / ".join(f"{tm[g]['g3_clean']:.2f}" for g in ("Overall", "Many", "Medium", "Few"))
            c4 = " / ".join(f"{tm[g]['g4_clean']:.2f}" for g in ("Overall", "Many", "Medium", "Few"))
            m3 = " / ".join(f"{tm[g]['g3_mem']:.2f}" for g in ("Overall", "Many", "Medium", "Few"))
            m4 = " / ".join(f"{tm[g]['g4_mem']:.2f}" for g in ("Overall", "Many", "Medium", "Few"))
            md_lines.append(f"| {ep} | {c3} | {c4} | {m3} | {m4} |")
        md_lines.extend([
            "",
            "### Late-Epoch Online EM Trajectory (Ep160-195)",
            "| Epoch | G3 blend_eta | G4 blend_eta | G3 T_diag_MAE | G4 T_diag_MAE | G3 prior_KL | G4 prior_KL | G3 few_pi | G4 few_pi |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for ep in (160, 170, 175, 180, 185, 190, 195):
            lt = late_traj[str(ep)]
            md_lines.append(
                f"| {ep} | {lt['g3']['blended_noise_est']:.4f} | {lt['g4']['blended_noise_est']:.4f} | "
                f"{lt['g3']['blended_T_diag_mae_emp']:.4f} | {lt['g4']['blended_T_diag_mae_emp']:.4f} | "
                f"{lt['g3']['blended_prior_kl']:.5f} | {lt['g4']['blended_prior_kl']:.5f} | "
                f"{lt['g3']['blended_few_pi_ratio']:.3f}x | {lt['g4']['blended_few_pi_ratio']:.3f}x |"
            )
        md_lines.extend([
            "",
            "### Early Normal-State Divergence (Ep20-40, `T_effective` vs `raw_T` in `calibrate_clean_prior`)",
            "| Epoch | raw_T max_diff | cal_pi L1_diff | blended_T max_diff | G3 few_pi | G4 few_pi |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for ed in early_diff:
            md_lines.append(
                f"| {ed['epoch']} | {ed['raw_T_max_abs_diff']:.2e} | {ed['cal_pi_l1_diff']:.6f} | "
                f"{ed['blended_T_max_abs_diff']:.2e} | {ed['g3_few_pi_ratio']:.3f}x | {ed['g4_few_pi_ratio']:.3f}x |"
            )
        md_lines.extend([
            "",
            f"- Controller events: `{ctrl_events}`",
            f"- Ep195 blended noise: G3 `{g3_audit[195]['blended_estimated_noise_rate']:.4f}` vs G4 `{g4_audit[195]['blended_estimated_noise_rate']:.4f}` (realized `{g4_audit[195]['realized_noise_rate']:.4f}`)",
            f"- Ep195 blended `T` diag MAE (true/emp): G3 `{g3_audit[195]['blended_T_diag_mae']:.4f}` / `{g3_by_ep[195]['blended_T_diag_mae_emp']:.4f}` vs G4 `{g4_audit[195]['blended_T_diag_mae']:.4f}` / `{g4_by_ep[195]['blended_T_diag_mae_emp']:.4f}`",
            f"- Ep195 blended prior KL / Few ratio: G3 `{g3_audit[195]['blended_prior_kl']:.5f}` / `{g3_by_ep[195]['blended_few_pi_ratio']:.3f}x` vs G4 `{g4_audit[195]['blended_prior_kl']:.5f}` / `{g4_by_ep[195]['blended_few_pi_ratio']:.3f}x`",
            "",
        ])

    summary = {
        "official_test_opens": test_gate.opens,
        "truth_opens": sum(g.opens for g in truth_gates.values()),
        "regimes": comp,
    }
    comp_json = OUT_ROOT / "g4_vs_g3_comparison.json"
    if comp_json.exists():
        comp_json.unlink()
    json_dump(comp_json, summary)
    (OUT_ROOT / "G4_VS_G3_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print((OUT_ROOT / "G4_VS_G3_REPORT.md").read_text(encoding="utf-8"))
    print(f"test_opens={test_gate.opens}, truth_opens={summary['truth_opens']}")


if __name__ == "__main__":
    main()
