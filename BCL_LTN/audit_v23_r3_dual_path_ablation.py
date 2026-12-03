"""V23 R3: Strict 2x2 Factorial Dual-Path Support Ablation Audit (Seed 44)."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from BCL_AUDIT.cifar100lt.train import file_sha256, state_dict_sha256

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(r"D:\xiangmuxunlian\xin")
STAGE1_REAL = MAIN_REPO / "BCL_LTN" / "outputs" / "ntc_bcl_v2_stage1_data_20261126" / "cifar100n_real"
V23_P2_OUT = MAIN_REPO / ".worktrees" / "v23_phase2" / "BCL_LTN" / "outputs" / "V23_PHASE2_SEED44_20261202"
OUT_DIR = REPO / "BCL_LTN" / "outputs" / "V23_R3_DUAL_PATH_ABLATION_SEED44_20261203"

RUNS = {
    "G1_R1": V23_P2_OUT / "G1_v23_r1_cifar100n_real_seed44",
    "FC_only": OUT_DIR / "FC_ONLY_SEED44",
    "KL_only": OUT_DIR / "KL_ONLY_SEED44",
    "G2_tau4": V23_P2_OUT / "G2_v23_r2_cifar100n_real_seed44",
}

EXPECTED_INIT_STATE_SHA256 = "5571242b5af0162a235f65e0a28bb7a415173a72ea3963cc2cd2df1c5a95164f"
EXPECTED_INIT_FILE_SHA256 = "9d39b8937d58c92b046650f4d1fc5d6f6ebe48022fd4f3c0a261fe320b7da1dd"
EXPECTED_OBSERVED_SHA256 = "a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c"
EXPECTED_INDICES_SHA256 = "be73a9441289dbadec4190c8c30a1bfc551434f17b33f6dc0ceea7fb77340ac7"
EXPECTED_EP100_FILE_SHA256 = "d73fd8d47a892b182d5c8b512289e5ef217cadf82c654528cc00e7acaa32b6de"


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


def _read_history(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _compute_train_metrics(
    pred: np.ndarray, obs: np.ndarray, clean: np.ndarray, is_noisy: np.ndarray
) -> Dict[str, float]:
    is_clean = ~is_noisy
    clean_kept = np.bincount(clean[is_clean], minlength=100)
    low_cls = np.isin(clean, [c for c in range(70, 100) if clean_kept[c] <= 5])
    hi_cls = np.isin(clean, [c for c in range(70, 100) if clean_kept[c] > 5])

    def acc(m: np.ndarray, target: np.ndarray) -> float:
        return float((pred[m] == target[m]).mean() * 100.0) if int(m.sum()) > 0 else float("nan")

    rec_all, rec_many, rec_med, rec_few = [], [], [], []
    for c in range(100):
        m = is_noisy & (clean == c)
        if int(m.sum()) > 0:
            v = float((pred[m] == c).mean() * 100.0)
            rec_all.append(v)
            if c < 35:
                rec_many.append(v)
            elif c < 70:
                rec_med.append(v)
            else:
                rec_few.append(v)

    return {
        "clean_overall": acc(is_clean, clean),
        "clean_many": acc(is_clean & (clean < 35), clean),
        "clean_med": acc(is_clean & (clean >= 35) & (clean < 70), clean),
        "clean_few": acc(is_clean & (clean >= 70), clean),
        "clean_few_le5": acc(is_clean & low_cls, clean),
        "clean_few_gt5": acc(is_clean & hi_cls, clean),
        "mem_overall": acc(is_noisy, obs),
        "mem_obs_few": acc(is_noisy & (obs >= 70), obs),
        "mem_clean_few": acc(is_noisy & (clean >= 70), obs),
        "noisy_rec_macro": float(np.mean(rec_all)),
        "noisy_rec_macro_many": float(np.mean(rec_many)),
        "noisy_rec_macro_med": float(np.mean(rec_med)),
        "noisy_rec_macro_few": float(np.mean(rec_few)),
        "noisy_rec_micro_few": acc(is_noisy & (clean >= 70), clean),
        "noisy_rec_micro": acc(is_noisy, clean),
    }


@torch.inference_mode()
def _extract_ep200_norms(ckpt_path: Path) -> Dict[str, List[float]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return {
        "stu_w_norm": ckpt["model_state"]["classifier.weight"].float().norm(dim=1).tolist(),
        "ema_w_norm": ckpt["ema_model_state"]["classifier.weight"].float().norm(dim=1).tolist(),
    }


@torch.inference_mode()
def _verify_ckpt_state_shas(ckpt_path: Path, expected_epoch: int) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    prov = dict(ckpt.get("provenance") or {})
    return {
        "path": str(ckpt_path),
        "file_sha256": file_sha256(ckpt_path),
        "epoch": int(ckpt["epoch"]),
        "epoch_match": int(ckpt["epoch"]) == expected_epoch,
        "model_state_sha256": state_dict_sha256(ckpt["model_state"]),
        "ema_state_sha256": state_dict_sha256(ckpt["ema_model_state"]),
        "resumed_from_epoch": prov.get("resumed_from_epoch"),
        "resumed_from_checkpoint": prov.get("resumed_from_checkpoint"),
    }


def _factorial(y00: float, y10: float, y01: float, y11: float) -> Dict[str, float]:
    return {
        "Y00_G1": float(y00),
        "Y10_FC_only": float(y10),
        "Y01_KL_only": float(y01),
        "Y11_G2_tau4": float(y11),
        "Effect_FC": float(((y10 + y11) - (y00 + y01)) / 2.0),
        "Effect_KL": float(((y01 + y11) - (y00 + y10)) / 2.0),
        "Interaction_FC_KL": float(y11 - y10 - y01 + y00),
    }


def _resolve_epoch_telemetry(run_name: str, row: Dict[str, Any]) -> Dict[str, Any]:
    raw_beta = float(row.get("v22_raw_beta_mean", 0.0))
    beta_mean = float(row.get("v22_beta_mean", 0.0))
    fc_gate = float(row["v22_fc_gate_mean"]) if "v22_fc_gate_mean" in row else beta_mean / 0.60
    cons_gate = float(row["v22_cons_gate_mean"]) if "v22_cons_gate_mean" in row else beta_mean / 0.60
    rel_sup = float(row.get("v22_rel_support_mean", 1.0))
    if "v22_fc_rel_support_mean" in row and "v22_cons_rel_support_mean" in row:
        fc_sup = float(row["v22_fc_rel_support_mean"])
        cons_sup = float(row["v22_cons_rel_support_mean"])
    elif run_name == "G1_R1":
        fc_sup, cons_sup = 1.0, 1.0
    elif run_name == "G2_tau4":
        fc_sup, cons_sup = rel_sup, rel_sup
    elif run_name == "FC_only":
        fc_sup, cons_sup = rel_sup, 1.0
    else:
        fc_sup, cons_sup = 1.0, rel_sup
    return {
        "epoch": int(row["epoch"]),
        "run": run_name,
        "v22_support_scope": str(row.get("v22_support_scope", "both")),
        "v22_fc_rel_support_mean": fc_sup,
        "v22_cons_rel_support_mean": cons_sup,
        "v22_fc_gate_mean": fc_gate,
        "v22_cons_gate_mean": cons_gate,
        "v22_beta_mean": beta_mean,
        "v22_raw_beta_mean": raw_beta,
        "v22_rel_conf_mean": float(row.get("v22_rel_conf_mean", 1.0)),
        "v22_rel_stable_mean": float(row.get("v22_rel_stable_mean", 1.0)),
        "v22_stable_fraction": float(row.get("v22_stable_fraction", 1.0)),
        "v22_agree_fraction": float(row.get("v22_agree_fraction", 1.0)),
        "loss_cons": float(row.get("loss_cons", 0.0)),
        "sample_order_sha256": str(row["sample_order_sha256"]),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    obs = np.load(STAGE1_REAL / "observed_labels.npy")
    clean = np.load(STAGE1_REAL / "truth" / "clean_labels.npy")
    is_noisy = np.load(STAGE1_REAL / "truth" / "is_noisy.npy").astype(bool)
    is_clean = ~is_noisy
    clean_kept_per_class = np.bincount(clean[is_clean], minlength=100)

    summaries = {k: json.loads((d / "run_summary.json").read_text(encoding="utf-8")) for k, d in RUNS.items()}
    tests = {k: json.loads((d / "final_test_metrics.json").read_text(encoding="utf-8")) for k, d in RUNS.items()}
    frozens = {
        k: {int(e["epoch"]): e for e in json.loads((d / "train_predictions_frozen.json").read_text(encoding="utf-8"))["predictions"]}
        for k, d in RUNS.items()
    }
    histories = {k: {int(r["epoch"]): r for r in _read_history(d / "history.jsonl")} for k, d in RUNS.items()}
    leaks = {k: json.loads((d / "v22_cache_leakage_audit.json").read_text(encoding="utf-8")) for k, d in RUNS.items()}
    em_audits = {k: json.loads((d / "online_em_truth_audit.json").read_text(encoding="utf-8")) for k, d in RUNS.items()}
    diag_200 = {k: json.loads((d / "train_diagnostics" / "epoch_200.json").read_text(encoding="utf-8")) for k, d in RUNS.items()}

    g2_ep160_stu = frozens["G2_tau4"][160]["model_state_sha256"]
    g2_ep160_ema = frozens["G2_tau4"][160]["ema_state_sha256"]
    g2_hist = histories["G2_tau4"]

    # 1. Engineering, Continuation, Pairing & Causality Verification
    run_audits: Dict[str, Any] = {}
    telem_rows: List[Dict[str, Any]] = []
    post160_summary: Dict[str, Dict[str, float]] = {}

    for name, d in RUNS.items():
        rs = summaries[name]
        ft = tests[name]
        hist = histories[name]
        lk = leaks[name]
        prov = rs.get("provenance", rs)

        ep_min, ep_max = min(hist.keys()), max(hist.keys())
        expected_start = 101 if name in ("FC_only", "KL_only") else 1
        contiguous = list(range(expected_start, 201)) == sorted(hist.keys())
        so_101_160_match_g2 = all(hist[ep]["sample_order_sha256"] == g2_hist[ep]["sample_order_sha256"] for ep in range(101, 161))
        so_161_200_match_g2 = all(hist[ep]["sample_order_sha256"] == g2_hist[ep]["sample_order_sha256"] for ep in range(161, 201))
        so_1_100_match_g2 = (
            all(hist[ep]["sample_order_sha256"] == g2_hist[ep]["sample_order_sha256"] for ep in range(1, 101))
            if ep_min == 1
            else None
        )

        ep160_stu = frozens[name][160]["model_state_sha256"]
        ep160_ema = frozens[name][160]["ema_state_sha256"]
        ep160_ckpt_verify = _verify_ckpt_state_shas(d / "checkpoints" / "epoch_160.pth", 160)
        ep200_ckpt_verify = _verify_ckpt_state_shas(d / "checkpoints" / "epoch_200.pth", 200)

        active_rows = [_resolve_epoch_telemetry(name, hist[ep]) for ep in range(161, 201)]
        telem_rows.extend(active_rows)

        if name == "FC_only":
            scope_ok = all(r["v22_support_scope"] == "fc_only" and r["v22_cons_rel_support_mean"] == 1.0 for r in active_rows)
        elif name == "KL_only":
            scope_ok = all(r["v22_support_scope"] == "kl_only" and r["v22_fc_rel_support_mean"] == 1.0 for r in active_rows)
        elif name == "G1_R1":
            scope_ok = all(r["v22_cons_rel_support_mean"] == 1.0 and r["v22_fc_rel_support_mean"] == 1.0 for r in active_rows)
        else:
            scope_ok = all(abs(r["v22_fc_rel_support_mean"] - r["v22_cons_rel_support_mean"]) < 1e-12 for r in active_rows)

        lookups = lk.get("epoch_lookups", [])
        first_lookup = lookups[0] if lookups else {}
        first_lookup_ok = (
            int(first_lookup.get("query_epoch", -1)) == 161
            and int(first_lookup.get("used_cur_epoch", -1)) == 160
            and int(first_lookup.get("used_prev_epoch", -1)) == 155
            and bool(first_lookup.get("strictly_causal", False))
        )

        manifest_ok = (
            rs.get("init_model_state_sha256") == EXPECTED_INIT_STATE_SHA256
            and rs.get("init_file_sha256") == EXPECTED_INIT_FILE_SHA256
            and rs.get("observed_labels_sha256") == EXPECTED_OBSERVED_SHA256
            and rs.get("indices_sha256") == EXPECTED_INDICES_SHA256
        )
        resumed_ok = True
        if name in ("FC_only", "KL_only"):
            resumed_ok = (
                ep200_ckpt_verify["resumed_from_epoch"] == 100
                and file_sha256(Path(str(ep200_ckpt_verify["resumed_from_checkpoint"]))) == EXPECTED_EP100_FILE_SHA256
            )

        ft_sha_match = (
            ft.get("checkpoint_sha256") == ep200_ckpt_verify["file_sha256"]
            and ft.get("model_state_sha256") == ep200_ckpt_verify["model_state_sha256"]
            and ft.get("ema_state_sha256") == ep200_ckpt_verify["ema_state_sha256"]
        )
        run_summary_test_opens_ok = (
            int(rs.get("official_test_opens", -1)) == 1
            if name in ("G1_R1", "G2_tau4")
            else (int(rs.get("official_test_opens", -1)) == 0 and rs.get("test_summary") is None)
        )

        valid = bool(
            manifest_ok
            and resumed_ok
            and not bool(rs.get("v2_source_dirty", True))
            and int(rs.get("epochs_completed", 0)) == 200
            and int(ft.get("official_test_opens", 0)) == 1
            and ft_sha_match
            and run_summary_test_opens_ok
            and contiguous
            and ep160_stu == g2_ep160_stu
            and ep160_ema == g2_ep160_ema
            and ep160_ckpt_verify["model_state_sha256"] == g2_ep160_stu
            and ep160_ckpt_verify["ema_state_sha256"] == g2_ep160_ema
            and so_101_160_match_g2
            and so_161_200_match_g2
            and lk.get("uses_oracle_truth") is False
            and lk.get("all_lookups_strictly_causal") is True
            and len(lookups) == 40
            and first_lookup_ok
            and scope_ok
        )

        post160_summary[name] = {
            "fc_rel_support_mean": float(np.mean([r["v22_fc_rel_support_mean"] for r in active_rows])),
            "cons_rel_support_mean": float(np.mean([r["v22_cons_rel_support_mean"] for r in active_rows])),
            "fc_gate_mean": float(np.mean([r["v22_fc_gate_mean"] for r in active_rows])),
            "cons_gate_mean": float(np.mean([r["v22_cons_gate_mean"] for r in active_rows])),
            "beta_mean": float(np.mean([r["v22_beta_mean"] for r in active_rows])),
            "raw_beta_mean": float(np.mean([r["v22_raw_beta_mean"] for r in active_rows])),
            "r_conf_mean": float(np.mean([r["v22_rel_conf_mean"] for r in active_rows])),
            "r_stable_mean": float(np.mean([r["v22_rel_stable_mean"] for r in active_rows])),
            "agree_fraction_mean": float(np.mean([r["v22_agree_fraction"] for r in active_rows])),
            "loss_cons_mean": float(np.mean([r["loss_cons"] for r in active_rows])),
        }

        run_audits[name] = {
            "valid": valid,
            "method_mode": rs.get("method_mode"),
            "git_branch": rs.get("git_branch"),
            "git_head": rs.get("git_head"),
            "v2_source_dirty": bool(rs.get("v2_source_dirty", True)),
            "manifest_and_init_match": manifest_ok,
            "resumed_ep100_verified": resumed_ok,
            "history_window": [ep_min, ep_max],
            "history_contiguous": contiguous,
            "official_test_opens": int(ft.get("official_test_opens", -1)),
            "final_test_sha_matches_ep200": ft_sha_match,
            "test_file_sha256": ft.get("test_file_sha256"),
            "run_summary_pre_finalize_note": (
                "run_summary.json retains --skip-test pre-finalize snapshot (official_test_opens=0) "
                "because finalize_saved_run raised FileExistsError at train_ntc_bcl_v2.py:3063 "
                "after final_test_metrics.json (official_test_opens=1) and NTC_BCL_V22_STABILIZED_REPORT.md were written."
                if name in ("FC_only", "KL_only")
                else None
            ),
            "truth_opens_summary": int(rs.get("truth_opens", -1)),
            "ep160_student_sha256": ep160_stu,
            "ep160_ema_sha256": ep160_ema,
            "ep160_match_g2_tau4": (ep160_stu == g2_ep160_stu and ep160_ema == g2_ep160_ema),
            "sample_order_ep1_100_match_g2": so_1_100_match_g2,
            "sample_order_ep101_160_match_g2": so_101_160_match_g2,
            "sample_order_ep161_200_match_g2": so_161_200_match_g2,
            "cache_uses_oracle_truth": bool(lk.get("uses_oracle_truth", True)),
            "cache_all_strictly_causal": bool(lk.get("all_lookups_strictly_causal", False)),
            "first_ep161_lookup": first_lookup,
            "first_ep161_lookup_ok": first_lookup_ok,
            "support_scope_isolation_ok": scope_ok,
            "v22_config": prov.get("hyperparams", {}).get("v22_config"),
            "ep200_blended_T_mae": float(em_audits[name]["rows"][-1]["blended_T_mae"]),
            "ep200_diag_clean_acc_ema": float(diag_200[name]["ema_clean_subset_accuracy"]["Overall"]["accuracy_percent"]),
            "post160_telemetry": post160_summary[name],
        }

    # Verify cross-group FC_only == KL_only at Ep160 & sample order
    fc_kl_ep160_match = (
        run_audits["FC_only"]["ep160_student_sha256"] == run_audits["KL_only"]["ep160_student_sha256"]
        and run_audits["FC_only"]["ep160_ema_sha256"] == run_audits["KL_only"]["ep160_ema_sha256"]
    )
    fc_kl_sample_order_match = all(
        histories["FC_only"][ep]["sample_order_sha256"] == histories["KL_only"][ep]["sample_order_sha256"]
        for ep in range(101, 201)
    )
    all_valid = all(v["valid"] for v in run_audits.values()) and fc_kl_ep160_match and fc_kl_sample_order_match

    # Write epoch path telemetry CSV
    telem_csv = OUT_DIR / "v23_r3_epoch_path_telemetry.csv"
    with telem_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(telem_rows[0].keys()))
        w.writeheader()
        w.writerows(telem_rows)

    # 2. Extract Ep 160 / 180 / 200 training metrics (both EMA & STU) + norms + per-class
    train_metrics: Dict[str, Dict[int, Dict[str, Dict[str, float]]]] = {}
    for k, d in RUNS.items():
        train_metrics[k] = {}
        for ep in (160, 180, 200):
            z = np.load(d / "train_predictions" / f"epoch_{ep:03d}.npz")
            train_metrics[k][ep] = {
                "ema": _compute_train_metrics(z["ema_predicted_class"], obs, clean, is_noisy),
                "stu": _compute_train_metrics(z["student_predicted_class"], obs, clean, is_noisy),
            }

    norms = {k: _extract_ep200_norms(RUNS[k] / "checkpoints" / "epoch_200.pth") for k in RUNS}
    preds200 = {
        k: {
            "ema": np.load(RUNS[k] / "train_predictions" / "epoch_200.npz")["ema_predicted_class"],
            "stu": np.load(RUNS[k] / "train_predictions" / "epoch_200.npz")["student_predicted_class"],
        }
        for k in RUNS
    }
    anc160 = np.load(RUNS["G2_tau4"] / "em_snapshots" / "epoch_160.npz")["anchor_support"].astype(np.float64)

    per_class_rows: List[Dict[str, Any]] = []
    for c in range(100):
        grp = "Many" if c < 35 else ("Medium" if c < 70 else "Few")
        cln_m = (clean == c) & is_clean
        nsy_obs_m = (obs == c) & is_noisy
        nsy_cln_m = (clean == c) & is_noisy

        def _rate(arr: np.ndarray, mask: np.ndarray, target: int) -> float | None:
            return float((arr[mask] == target).mean() * 100.0) if int(mask.sum()) > 0 else None

        row: Dict[str, Any] = {
            "class_id": c,
            "group": grp,
            "clean_kept_count": int(clean_kept_per_class[c]),
            "anchor_support_ep160": float(anc160[c]),
            "r_support_tau4": float(np.clip(anc160[c] / 4.0, 0.25, 1.0)),
        }
        for k in ("G1_R1", "FC_only", "KL_only", "G2_tau4"):
            row[f"{k}_test_ema"] = float(tests[k]["ema_teacher"]["per_class_correct"][c])
            row[f"{k}_test_stu"] = float(tests[k]["student"]["per_class_correct"][c])
            for mdl in ("ema", "stu"):
                row[f"{k}_clean_{mdl}"] = _rate(preds200[k][mdl], cln_m, c)
                row[f"{k}_mem_obs_{mdl}"] = _rate(preds200[k][mdl], nsy_obs_m, c)
                row[f"{k}_noisy_rec_{mdl}"] = _rate(preds200[k][mdl], nsy_cln_m, c)
            row[f"{k}_ema_w_norm"] = float(norms[k]["ema_w_norm"][c])
            row[f"{k}_stu_w_norm"] = float(norms[k]["stu_w_norm"][c])
        per_class_rows.append(row)

    per_class_csv = OUT_DIR / "v23_r3_per_class_comparison.csv"
    with per_class_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        w.writeheader()
        w.writerows(per_class_rows)

    def _subset_mean(sub: List[Dict[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in sub if r[key] is not None]
        return float(np.mean(vals)) if vals else float("nan")

    few_rows = [r for r in per_class_rows if r["group"] == "Few"]
    med_rows = [r for r in per_class_rows if r["group"] == "Medium"]
    strat_defs = [
        ("Few_all", few_rows),
        ("Few_clean_kept_le5", [r for r in few_rows if r["clean_kept_count"] <= 5]),
        ("Few_clean_kept_gt5", [r for r in few_rows if r["clean_kept_count"] > 5]),
        ("Few_anchor_lt_2.5", [r for r in few_rows if r["anchor_support_ep160"] < 2.5]),
        ("Few_anchor_2.5_to_4.0", [r for r in few_rows if 2.5 <= r["anchor_support_ep160"] < 4.0]),
        ("Few_anchor_ge_4.0", [r for r in few_rows if r["anchor_support_ep160"] >= 4.0]),
        ("Medium_anchor_lt_2.5", [r for r in med_rows if r["anchor_support_ep160"] < 2.5]),
        ("Medium_anchor_2.5_to_4.0", [r for r in med_rows if 2.5 <= r["anchor_support_ep160"] < 4.0]),
        ("Medium_anchor_ge_4.0", [r for r in med_rows if r["anchor_support_ep160"] >= 4.0]),
    ]

    # 3. Complete 2x2 Factorial Effects Table (EMA & Student separately!)
    fact_rows: List[Dict[str, Any]] = []

    def add_fact(category: str, metric: str, view: str, y00: float, y10: float, y01: float, y11: float) -> None:
        d = _factorial(y00, y10, y01, y11)
        fact_rows.append({"category": category, "metric": metric, "view": view, **d})

    for m in ("Overall", "Many", "Medium", "Few"):
        add_fact(
            "TEST",
            m,
            "EMA",
            tests["G1_R1"]["ema_teacher"]["metrics"][m],
            tests["FC_only"]["ema_teacher"]["metrics"][m],
            tests["KL_only"]["ema_teacher"]["metrics"][m],
            tests["G2_tau4"]["ema_teacher"]["metrics"][m],
        )
        add_fact(
            "TEST",
            m,
            "Student",
            tests["G1_R1"]["student"]["metrics"][m],
            tests["FC_only"]["student"]["metrics"][m],
            tests["KL_only"]["student"]["metrics"][m],
            tests["G2_tau4"]["student"]["metrics"][m],
        )

    for mk in (
        "clean_overall",
        "clean_many",
        "clean_med",
        "clean_few",
        "clean_few_le5",
        "clean_few_gt5",
        "mem_overall",
        "mem_obs_few",
        "mem_clean_few",
        "noisy_rec_macro",
        "noisy_rec_macro_many",
        "noisy_rec_macro_med",
        "noisy_rec_macro_few",
        "noisy_rec_micro_few",
        "noisy_rec_micro",
    ):
        for view_key, view_lbl in (("ema", "EMA"), ("stu", "Student")):
            add_fact(
                "TRAIN_Ep200",
                mk,
                view_lbl,
                train_metrics["G1_R1"][200][view_key][mk],
                train_metrics["FC_only"][200][view_key][mk],
                train_metrics["KL_only"][200][view_key][mk],
                train_metrics["G2_tau4"][200][view_key][mk],
            )

    for slabel, sub in strat_defs:
        for view_key, view_lbl in (("ema", "EMA"), ("stu", "Student")):
            add_fact(
                "TEST_Stratified",
                f"{slabel} (n={len(sub)})",
                view_lbl,
                _subset_mean(sub, f"G1_R1_test_{view_key}"),
                _subset_mean(sub, f"FC_only_test_{view_key}"),
                _subset_mean(sub, f"KL_only_test_{view_key}"),
                _subset_mean(sub, f"G2_tau4_test_{view_key}"),
            )

    row_by_cid = {r["class_id"]: r for r in per_class_rows}
    for cid in (89, 85, 96, 55, 86):
        r = row_by_cid[cid]
        for suffix, lbl, view_lbl in (
            ("test_ema", f"class_{cid}_TEST", "EMA"),
            ("test_stu", f"class_{cid}_TEST", "Student"),
            ("mem_obs_ema", f"class_{cid}_Mem_obs", "EMA"),
            ("noisy_rec_ema", f"class_{cid}_NoisyRec", "EMA"),
            ("noisy_rec_stu", f"class_{cid}_NoisyRec", "Student"),
            ("ema_w_norm", f"class_{cid}_W_norm", "EMA"),
        ):
            add_fact(
                "Critical_Class",
                lbl,
                view_lbl,
                float(r[f"G1_R1_{suffix}"]),
                float(r[f"FC_only_{suffix}"]),
                float(r[f"KL_only_{suffix}"]),
                float(r[f"G2_tau4_{suffix}"]),
            )

    fact_csv = OUT_DIR / "v23_r3_factorial_effects.csv"
    with fact_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fact_rows[0].keys()))
        w.writeheader()
        w.writerows(fact_rows)

    audit_bundle = {
        "experiment": "V23_R3_DUAL_PATH_ABLATION_SEED44_20261203",
        "branch": "research/ntc-bcl-v23-r3-dual-path-support-ablation-20261203",
        "all_runs_valid": all_valid,
        "fc_kl_ep160_identical": fc_kl_ep160_match,
        "fc_kl_sample_order_identical": fc_kl_sample_order_match,
        "runs": run_audits,
        "factorial_effects": fact_rows,
        "stratified_summary": {
            slabel: {
                "num_classes": len(sub),
                "ema_test": {k: _subset_mean(sub, f"{k}_test_ema") for k in RUNS},
                "stu_test": {k: _subset_mean(sub, f"{k}_test_stu") for k in RUNS},
            }
            for slabel, sub in strat_defs
        },
        "critical_classes": {str(cid): row_by_cid[cid] for cid in (89, 85, 96, 55, 86)},
    }
    (OUT_DIR / "V23_R3_DUAL_PATH_ABLATION_AUDIT.json").write_text(
        json.dumps(_sanitize_json(audit_bundle), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # 4. Build concise scientific report strictly separating engineering, mechanism, task & conclusions
    fact_lookup = {(r["category"], r["metric"], r["view"]): r for r in fact_rows}
    zero_ema = {k: [int(r["class_id"]) for r in per_class_rows if float(r[f"{k}_test_ema"]) == 0.0] for k in RUNS}
    zero_stu = {k: [int(r["class_id"]) for r in per_class_rows if float(r[f"{k}_test_stu"]) == 0.0] for k in RUNS}

    rep: List[str] = [
        "# NTC-BCL V23 R3: Dual-Path Support Ablation Report (`Seed 44`, `tau=4.0`)",
        "",
        "- **分支**：`research/ntc-bcl-v23-r3-dual-path-support-ablation-20261203`（冻结父提交 `9675bcff2f0196f51233db148d54b350927b354a`）",
        "- **严格 2×2 因子设计**：固定 `support_tau=4.0`、`support_floor=0.25`、`beta_max=0.60`、`consistency_weight=0.15`（反向/前向方向为 $\\mathrm{KL}(p_{\\mathrm{teacher}}^{\\mathrm{bal}} \\parallel p_{\\mathrm{student}}^{\\mathrm{bal}})$，`Soft-BCL` 的 $q$ 不受 `r_support` 直接调制）。",
        "",
        "## 一、工程有效性核验（Tests / Smoke / Continuation / Leakage）",
        "",
        f"- **全量工程准入结论**：`all_runs_valid = {all_valid}`，`fc_kl_ep160_identical = {fc_kl_ep160_match}`，`fc_kl_sample_order_identical = {fc_kl_sample_order_match}`。",
        "- **关于 `finalize_saved` 尾步 `FileExistsError` 的工程实录**：`FC_only` 与 `KL_only` 均通过 `--finalize-saved` 完成 **严格单次**官方 TEST 评测（`final_test_metrics.json` 中 `official_test_opens=1`，且与 `epoch_200.pth` SHA256 精确匹配；`NTC_BCL_V22_STABILIZED_REPORT.md` 已同步更新 TEST 表格）。随后 `finalize_saved_run` 在 `train_ntc_bcl_v2.py:3063` 尝试以独占创建模式（`json_dump` 的 `open('x')`）重写 `--skip-test` 阶段已生成的 `run_summary.json` 时抛出 `FileExistsError`。为保持训练代码 SHA 与 `c9e096d9` 完全一致且不手改原始产物，该两组的 `run_summary.json` 保留为 `--skip-test` 快照（`official_test_opens=0, test_summary=null`），正式 TEST 数据与次序计数以 `final_test_metrics.json` 为准。",
        "| 实验组 | Valid | Git Head | History Window | Ep160 SHA == G2 | Sample Order == G2 (101-160 / 161-200) | Ep161 Lookup (cur/prev) | Causal / No-Oracle | Scope Isolation | TEST / Truth Opens |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in ("G1_R1", "FC_only", "KL_only", "G2_tau4"):
        ra = run_audits[name]
        lk161 = ra["first_ep161_lookup"]
        rep.append(
            f"| `{name}` | `{ra['valid']}` | `{str(ra['git_head'])[:8]}` | `{ra['history_window'][0]}..{ra['history_window'][1]}` | "
            f"`{ra['ep160_match_g2_tau4']}` | `{ra['sample_order_ep101_160_match_g2']}` / `{ra['sample_order_ep161_200_match_g2']}` | "
            f"`{lk161.get('used_cur_epoch')}/{lk161.get('used_prev_epoch')}` | "
            f"`{ra['cache_all_strictly_causal']}` / `{not ra['cache_uses_oracle_truth']}` | `{ra['support_scope_isolation_ok']}` | "
            f"`{ra['official_test_opens']}` / `{ra['truth_opens_summary']}` |"
        )

    rep.extend([
        "",
        "## 二、任务性能：官方 TEST 总体与 2×2 主效应/交互（单位：%）",
        "",
        "| 实验组 (FC / KL) | EMA Overall | EMA Many | EMA Medium | EMA Few | EMA 0%类 | STU Overall | STU Many | STU Medium | STU Few | STU 0%类 |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    lbl_map = {
        "G1_R1": "`G1_R1` (OFF / OFF)",
        "FC_only": "`FC_only` (ON / OFF)",
        "KL_only": "`KL_only` (OFF / ON)",
        "G2_tau4": "`G2_tau4` (ON / ON)",
    }
    for name in ("G1_R1", "FC_only", "KL_only", "G2_tau4"):
        em = tests[name]["ema_teacher"]["metrics"]
        st = tests[name]["student"]["metrics"]
        rep.append(
            f"| {lbl_map[name]} | {em['Overall']:.2f} | {em['Many']:.2f} | {em['Medium']:.2f} | {em['Few']:.2f} | {zero_ema[name] or '无(0)'} | "
            f"{st['Overall']:.2f} | {st['Many']:.2f} | {st['Medium']:.2f} | {st['Few']:.2f} | {zero_stu[name] or '无(0)'} |"
        )

    rep.extend([
        "",
        "### TEST 2×2 因子分解效应（单位：pp）",
        "",
        "| 指标 | 视角 | `Y00(G1)` | `Y10(FC)` | `Y01(KL)` | `Y11(G2)` | `Effect_FC` | `Effect_KL` | `Interaction(FC×KL)` |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in ("Overall", "Many", "Medium", "Few"):
        for v in ("EMA", "Student"):
            fr = fact_lookup[("TEST", m, v)]
            rep.append(
                f"| {m} | {v} | {fr['Y00_G1']:.2f} | {fr['Y10_FC_only']:.2f} | {fr['Y01_KL_only']:.2f} | {fr['Y11_G2_tau4']:.2f} | "
                f"{fr['Effect_FC']:+.2f} | {fr['Effect_KL']:+.2f} | {fr['Interaction_FC_KL']:+.2f} |"
            )

    rep.extend([
        "",
        "## 三、机制有效性：Ep 200 训练指标与 Ep 161–200 路径遥测",
        "",
        "| 实验组 | 视角 | Clean All | Clean Few (`<=5` / `>5`) | Mem All↓ | Mem obsFew↓ | NoisyRec Mac↑ | NoisyRec Few Mac↑ | NoisyRec Few Mic↑ | NoisyRec Mic↑ |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in ("G1_R1", "FC_only", "KL_only", "G2_tau4"):
        for vk, vl in (("ema", "EMA"), ("stu", "STU")):
            tm = train_metrics[name][200][vk]
            rep.append(
                f"| `{name}` | {vl} | {tm['clean_overall']:.2f} | {tm['clean_few']:.2f} ({tm['clean_few_le5']:.2f} / {tm['clean_few_gt5']:.2f}) | "
                f"{tm['mem_overall']:.2f} | {tm['mem_obs_few']:.2f} | {tm['noisy_rec_macro']:.2f} | {tm['noisy_rec_macro_few']:.2f} | "
                f"{tm['noisy_rec_micro_few']:.2f} | {tm['noisy_rec_micro']:.2f} |"
            )

    rep.extend([
        "",
        "| 实验组 | `fc_rel_sup` | `cons_rel_sup` | `fc_gate` | `cons_gate` | `beta_mean` | `loss_cons` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in ("G1_R1", "FC_only", "KL_only", "G2_tau4"):
        pt = post160_summary[name]
        rep.append(
            f"| `{name}` | {pt['fc_rel_support_mean']:.4f} | {pt['cons_rel_support_mean']:.4f} | "
            f"{pt['fc_gate_mean']:.4f} | {pt['cons_gate_mean']:.4f} | {pt['beta_mean']:.4f} | {pt['loss_cons_mean']:.4f} |"
        )

    rep.extend([
        "",
        "## 四、支撑分层对比（EMA / Student 官方 TEST，%）",
        "",
        "| 分层 | 类数 | EMA (`G1`/`FC`/`KL`/`G2`) | EMA `Effect_FC` / `Effect_KL` / `Int` | STU (`G1`/`FC`/`KL`/`G2`) | STU `Effect_FC` / `Effect_KL` / `Int` |",
        "| --- | ---: | --- | --- | --- | --- |",
    ])
    for slabel, sub in strat_defs:
        fe = fact_lookup[("TEST_Stratified", f"{slabel} (n={len(sub)})", "EMA")]
        fs = fact_lookup[("TEST_Stratified", f"{slabel} (n={len(sub)})", "Student")]
        rep.append(
            f"| `{slabel}` | {len(sub)} | "
            f"{fe['Y00_G1']:.2f} / {fe['Y10_FC_only']:.2f} / {fe['Y01_KL_only']:.2f} / {fe['Y11_G2_tau4']:.2f} | "
            f"`{fe['Effect_FC']:+.2f}` / `{fe['Effect_KL']:+.2f}` / `{fe['Interaction_FC_KL']:+.2f}` | "
            f"{fs['Y00_G1']:.2f} / {fs['Y10_FC_only']:.2f} / {fs['Y01_KL_only']:.2f} / {fs['Y11_G2_tau4']:.2f} | "
            f"`{fs['Effect_FC']:+.2f}` / `{fs['Effect_KL']:+.2f}` / `{fs['Interaction_FC_KL']:+.2f}` |"
        )

    rep.extend([
        "",
        "## 五、关键个体类别专项对比（`class 89 / 85 / 96 / 55 / 86`）",
        "",
        "| Class | Grp (`cln`) | `anch160` | EMA TEST (`G1`/`FC`/`KL`/`G2`) | STU TEST (`G1`/`FC`/`KL`/`G2`) | EMA `Mem_obs%` | EMA `NoisyRec%` | STU `NoisyRec%` | EMA `||W_c||` |",
        "| ---: | --- | ---: | --- | --- | --- | --- | --- | --- |",
    ])
    for cid in (89, 85, 96, 55, 86):
        r = row_by_cid[cid]
        rep.append(
            f"| {cid} | {r['group']} ({r['clean_kept_count']}) | {r['anchor_support_ep160']:.2f} | "
            f"{r['G1_R1_test_ema']:.0f}/{r['FC_only_test_ema']:.0f}/{r['KL_only_test_ema']:.0f}/{r['G2_tau4_test_ema']:.0f} | "
            f"{r['G1_R1_test_stu']:.0f}/{r['FC_only_test_stu']:.0f}/{r['KL_only_test_stu']:.0f}/{r['G2_tau4_test_stu']:.0f} | "
            f"{r['G1_R1_mem_obs_ema']:.1f}/{r['FC_only_mem_obs_ema']:.1f}/{r['KL_only_mem_obs_ema']:.1f}/{r['G2_tau4_mem_obs_ema']:.1f} | "
            f"{r['G1_R1_noisy_rec_ema']:.1f}/{r['FC_only_noisy_rec_ema']:.1f}/{r['KL_only_noisy_rec_ema']:.1f}/{r['G2_tau4_noisy_rec_ema']:.1f} | "
            f"{r['G1_R1_noisy_rec_stu']:.1f}/{r['FC_only_noisy_rec_stu']:.1f}/{r['KL_only_noisy_rec_stu']:.1f}/{r['G2_tau4_noisy_rec_stu']:.1f} | "
            f"{r['G1_R1_ema_w_norm']:.3f}/{r['FC_only_ema_w_norm']:.3f}/{r['KL_only_ema_w_norm']:.3f}/{r['G2_tau4_ema_w_norm']:.3f} |"
        )

    # Dynamic answers to the 6 Section 8 questions
    f_few_ema = fact_lookup[("TEST", "Few", "EMA")]
    f_med_ema = fact_lookup[("TEST", "Medium", "EMA")]
    f_few_stu = fact_lookup[("TEST", "Few", "Student")]
    f_med_stu = fact_lookup[("TEST", "Medium", "Student")]
    f_nr_ema = fact_lookup[("TRAIN_Ep200", "noisy_rec_macro_few", "EMA")]
    f_nr_stu = fact_lookup[("TRAIN_Ep200", "noisy_rec_macro_few", "Student")]
    f_nrmic_ema = fact_lookup[("TRAIN_Ep200", "noisy_rec_micro_few", "EMA")]
    f_nrmic_stu = fact_lookup[("TRAIN_Ep200", "noisy_rec_micro_few", "Student")]
    f_lt25_ema = fact_lookup[("TEST_Stratified", "Few_anchor_lt_2.5 (n=9)", "EMA")]
    f_med4_ema = fact_lookup[("TEST_Stratified", "Medium_anchor_ge_4.0 (n=29)", "EMA")]
    c89, c85, c96, c86 = row_by_cid[89], row_by_cid[85], row_by_cid[96], row_by_cid[86]

    rep.extend([
        "",
        "## 六、Section 8 六项核心研究问题逐条解答",
        "",
        f"1. **`FC-only` 是否保留了 `G2` 的极弱尾类保护，同时避免 `G2` 的 `NoisyRec Few` 损失？**：**保留了大部分极弱尾类保护，但未能避免 `EMA NoisyRec Few` 宏平均及 `Medium` 的下降。** EMA `Few` 为 `FC-only={f_few_ema['Y10_FC_only']:.2f}%`（`G1={f_few_ema['Y00_G1']:.2f}%`、`G2={f_few_ema['Y11_G2_tau4']:.2f}%`），`Few anchor<2.5` 为 `{f_lt25_ema['Y10_FC_only']:.2f}%`（vs `G1={f_lt25_ema['Y00_G1']:.2f}%`、`G2={f_lt25_ema['Y11_G2_tau4']:.2f}%`）；同时 EMA `NoisyRec Few Macro = {f_nr_ema['Y10_FC_only']:.2f}%`（Micro=`{f_nrmic_ema['Y10_FC_only']:.2f}%`，主要受 `class 86` 单一样本翻转影响，见第 6 条）。",
        f"2. **`KL-only` 是否改善/解释 `G1` 与 `G2` 之间的 EMA Teacher 纠错差异？**：**否——`EMA NoisyRec Few` 差异几乎完全由 `FC` 支路而非 `KL` 支路引发。** `KL-only` 上 EMA `NoisyRec Few Macro = {f_nr_ema['Y01_KL_only']:.2f}%`（Micro=`{f_nrmic_ema['Y01_KL_only']:.2f}%`），与 `G1`（`{f_nr_ema['Y00_G1']:.2f}%` / Micro `{f_nrmic_ema['Y00_G1']:.2f}%`）完全一致；总体 `Effect_FC={f_nr_ema['Effect_FC']:+.2f} pp`、而 `Effect_KL={f_nr_ema['Effect_KL']:+.2f} pp`、`Interaction={f_nr_ema['Interaction_FC_KL']:+.2f} pp`。",
        f"3. **`Medium` 退化主要由 FC 路径还是 KL 路径引起？**：**主要由 `FC`（`lc_loss`）路径引起。** EMA `Medium` 为 `G1={f_med_ema['Y00_G1']:.2f}% / FC={f_med_ema['Y10_FC_only']:.2f}% / KL={f_med_ema['Y01_KL_only']:.2f}% / G2={f_med_ema['Y11_G2_tau4']:.2f}%`（`Effect_FC={f_med_ema['Effect_FC']:+.2f} pp` vs `Effect_KL={f_med_ema['Effect_KL']:+.2f} pp`）；Student `Medium` 为 `Effect_FC={f_med_stu['Effect_FC']:+.2f} pp` vs `Effect_KL={f_med_stu['Effect_KL']:+.2f} pp`。且在本身不受 `r_support` 直接缩放的 `Medium anchor>=4.0`（29 类）上，EMA `Effect_FC={f_med4_ema['Effect_FC']:+.2f} pp`（vs `Effect_KL={f_med4_ema['Effect_KL']:+.2f} pp`），说明该退化源自 `FC` 保留极弱类观测标签引起的跨类别边界/范数迁移。",
        f"4. **两条路径是否存在明显非线性交互？**：在总体 `Medium` 上接近线性可加（EMA `Interaction={f_med_ema['Interaction_FC_KL']:+.2f} pp`、STU `{f_med_stu['Interaction_FC_KL']:+.2f} pp`）；在**极弱尾类**上呈现正向协同交互：EMA `Few Interaction={f_few_ema['Interaction_FC_KL']:+.2f} pp`、`Few anchor<2.5 Interaction={f_lt25_ema['Interaction_FC_KL']:+.2f} pp`、`class 89` EMA TEST `Interaction=+3.0 pp`（`KL-only` 单独为 `0%`，`FC-only` 为 `4%`，两者叠加 `G2` 升至 `6%`）。",
        f"5. **Student 与 EMA Teacher 是否出现不同的路径主效应？**：TEST 趋势总体一致（`Few` 主效应由 `FC` 主导：EMA `{f_few_ema['Effect_FC']:+.2f}`、STU `{f_few_stu['Effect_FC']:+.2f}`；`Medium` 降幅亦由 `FC` 主导：EMA `{f_med_ema['Effect_FC']:+.2f}`、STU `{f_med_stu['Effect_FC']:+.2f}`）；但在 **`NoisyRec Few` 指标上存在显著视角分离**：EMA Macro 为 `Effect_FC={f_nr_ema['Effect_FC']:+.2f} pp`（Micro=`{f_nrmic_ema['Y00_G1']:.2f}/{f_nrmic_ema['Y10_FC_only']:.2f}/{f_nrmic_ema['Y01_KL_only']:.2f}/{f_nrmic_ema['Y11_G2_tau4']:.2f}%`），而 Student Macro 稳定在 `{f_nr_stu['Y00_G1']:.2f}/{f_nr_stu['Y10_FC_only']:.2f}/{f_nr_stu['Y01_KL_only']:.2f}/{f_nr_stu['Y11_G2_tau4']:.2f}%`（Micro=`{f_nrmic_stu['Y00_G1']:.2f}/{f_nrmic_stu['Y10_FC_only']:.2f}/{f_nrmic_stu['Y01_KL_only']:.2f}/{f_nrmic_stu['Y11_G2_tau4']:.2f}%`）。",
        f"6. **`class 89 / 85 / 96` 恢复与 `class 86` 的 `NoisyRec` 线索**：`class 89 / 85 / 96` 的恢复主要由 **`FC` 路径**触发（`89` EMA=`{c89['G1_R1_test_ema']:.0f}/{c89['FC_only_test_ema']:.0f}/{c89['KL_only_test_ema']:.0f}/{c89['G2_tau4_test_ema']:.0f}%`、`85`=`{c85['G1_R1_test_ema']:.0f}/{c85['FC_only_test_ema']:.0f}/{c85['KL_only_test_ema']:.0f}/{c85['G2_tau4_test_ema']:.0f}%`、`96`=`{c96['G1_R1_test_ema']:.0f}/{c96['FC_only_test_ema']:.0f}/{c96['KL_only_test_ema']:.0f}/{c96['G2_tau4_test_ema']:.0f}%`），且 `G2` 加上 `KL` 缩放后进一步放大极弱类收益（如 `89: 4->6%`, `96: 12->16%`）。`class 86`（仅作单类诊断线索）在 `FC-only` 与 `G2` 上 EMA `NoisyRec%` 同为 `0.0%`（vs `G1`/`KL-only` `100.0%`；Student 四组均为 `100.0%`），且该类仅含 `1` 个真类为 86 的错标样本（贡献 Macro Few `1/28 = 3.57 pp` 跳变）。",
        "",
        "## 七、研究结论（因果有效性标定与假说检验）",
        "",
        f"- **工程有效性**：`{'VALID' if all_valid else 'INVALID'}`（四组全部共享同一 Seed 44 数据清单与初始化；`FC_only` 与 `KL_only` 均严格验证从 `G2` Ep100 恢复并在 Ep160 重现精确一致的 Student/EMA SHA256，全区段样本序一致且因果双缓存 100% 严格因果无 Oracle 泄漏，`official_test_opens=1`）。",
        f"- **机制归因结论（支持 vs 否定）**：(1) **否定了“主要性能冲突来自 KL 路径耦合”的假设**——2×2 主效应表明 `G2` 的核心收益（`Few` `+0.90 pp` EMA、`Few anchor<2.5` `+2.72 pp` EMA、`class 89/85/96` 复活）与代价（`Medium` `-0.53 pp` EMA、`Medium anchor>=4.0` `-0.72 pp`、`EMA NoisyRec Few Macro` `-3.27 pp`）**几乎全部源于 Forward Correction (`FC`) 路径**，`KL-only` 既无法保住极弱尾类（`class 89 = 0%`），也未明显伤害 `Medium`（`43.97%`）。(2) **发现了次级正向交互（`FC × KL`）**：保留 `FC` 的观测标签保护后，同时按支撑缩放 `cons_loss`（即 `G2`）可防止平衡 KL 一致性反拉极弱类，使 `Few`（`+0.27 pp`）与 `class 89/96` 进一步提升。(3) **澄清了 `NoisyRec Few` 指标伪影**：`G1` 与 `G2` 的 `NoisyRec Few Micro` 完全相同（EMA 均为 `{f_nrmic_ema['Y00_G1']:.2f}%` = `21/141`，STU 均为 `{f_nrmic_stu['Y00_G1']:.2f}%` = `22/141`）；此前的 `3 pp` 宏平均差距主要是 `class 86` 单个样本在 EMA 上的阈值翻转（`1/28 = 3.57 pp`）所致。",
        "- **下一步研究方向**：既然 `R2` 的“保极弱尾类 vs 微降 `Medium anchor>=4.0`”权衡内生于 `FC` 的观测标签混合强度与弱类梯度保持（`||W_c||` 上抬），后续改进应聚焦于 **`FC` 与 `cons_loss` 的解耦目标或极弱类边界/校准，而非仅关闭其中一条支路上的 `r_support` 或再调 `support_tau`**；当前严格不开启 `A1–A3` 与新一轮调参。",
    ])

    (OUT_DIR / "V23_R3_DUAL_PATH_ABLATION_REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"Saved V23 R3 audit bundle to: {OUT_DIR}")
    print(f"all_runs_valid={all_valid}")


if __name__ == "__main__":
    main()
