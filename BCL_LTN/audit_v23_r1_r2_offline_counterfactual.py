"""Offline counterfactual comparison of R1 and R1+R2 non-oracle gate rules.

Evaluates frozen v2.2 checkpoints (from v22_anti_mem archive) strictly without
retraining to measure:
  - Clean Few / Clean Few (<=5) / Clean Medium / Clean Many supervision retention
  - Noisy All / Noisy Few true-class supervision injection and wrong-label suppression
  - Class 89 / Class 85 / Class 96 / Class 55 / Class 86 clean vs noisy trade-off
Outputs V23_R1_R2_OFFLINE_COUNTERFACTUAL_REPORT.md and summary JSON.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(r"D:\xiangmuxunlian\xin")
V22_WT = MAIN_REPO / ".worktrees" / "v22_anti_mem"
if str(V22_WT) not in sys.path:
    sys.path.insert(0, str(REPO))

from BCL_AUDIT.cifar100lt.data import build_cifar_transforms
from BCL_LTN.audit_epoch160_margin_reliability import (
    EvalOnlyTrainDataset,
    load_cifar100_train_pixels_only,
)
from BCL_LTN.audit_v22_phase1_gate_attribution import (
    DATA_ROOT,
    INDICES_FILE,
    STAGE1_REAL,
    evaluate_checkpoint_samples,
)

V22_OUT = V22_WT / "BCL_LTN" / "outputs"
V23_PHASE2_DIR = REPO / "BCL_LTN" / "outputs" / "V23_PHASE2_SEED44_20261202"

V22_RUNS = {
    42: V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed42_20261202",
    43: V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed43_20261202",
    44: V22_OUT / "NTC_BCL_V22_STABILIZED_cifar100n_real_seed44_20261202",
}


def compute_metrics(
    beta_new: np.ndarray,
    dep: Dict[str, np.ndarray],
    obs: np.ndarray,
    clean: np.ndarray,
    is_clean: np.ndarray,
    in_few_low_clean: np.ndarray,
    in_few_hi_clean: np.ndarray,
) -> Dict[str, object]:
    """Compute exact clean/noisy supervision metrics and per-target-class stats."""
    is_noisy = ~is_clean
    is_clean_f = is_clean.astype(np.float64)
    t_obs_true = dep["teacher_obs_true"].astype(np.float64)
    # Note: for obs-label suppression, exact q_obs requires teacher_obs_obs:
    # Since q_true already uses teacher_obs_true, compute exact q_v22(obs) via:
    # Wait: q_obs(orig) = (1 - beta_orig) * 1 + beta_orig * teacher_obs_obs
    # => teacher_obs_obs = (q_obs(orig) - (1 - beta_orig)) / beta_orig (where beta_orig > 0)
    beta_orig = dep["beta"].astype(np.float64)
    q_obs_orig = dep["q_obs"].astype(np.float64)
    t_obs_obs = np.where(
        beta_orig > 1e-8,
        (q_obs_orig - (1.0 - beta_orig)) / np.maximum(beta_orig, 1e-8),
        1.0,
    )
    q_true_new = (1.0 - beta_new) * is_clean_f + beta_new * t_obs_true
    q_obs_new = (1.0 - beta_new) + beta_new * t_obs_obs

    def _safe_mean(arr: np.ndarray, m: np.ndarray) -> float:
        return float(arr[m].mean()) if int(m.sum()) > 0 else float("nan")

    out: Dict[str, object] = {
        "beta_mean_all": float(beta_new.mean()),
        "delta_clean_all": _safe_mean(q_true_new - 1.0, is_clean),
        "delta_clean_many": _safe_mean(q_true_new - 1.0, is_clean & (clean < 35)),
        "delta_clean_med": _safe_mean(q_true_new - 1.0, is_clean & (clean >= 35) & (clean < 70)),
        "delta_clean_few": _safe_mean(q_true_new - 1.0, is_clean & (clean >= 70)),
        "delta_clean_few_le5": _safe_mean(q_true_new - 1.0, is_clean & in_few_low_clean),
        "delta_clean_few_gt5": _safe_mean(q_true_new - 1.0, is_clean & in_few_hi_clean),
        "delta_noisy_all": _safe_mean(q_true_new, is_noisy),
        "delta_noisy_many": _safe_mean(q_true_new, is_noisy & (clean < 35)),
        "delta_noisy_med": _safe_mean(q_true_new, is_noisy & (clean >= 35) & (clean < 70)),
        "delta_noisy_few": _safe_mean(q_true_new, is_noisy & (clean >= 70)),
        "delta_noisy_few_obs": _safe_mean(q_true_new, is_noisy & (obs >= 70)),
        "wrong_obs_suppr_all": _safe_mean(1.0 - q_obs_new, is_noisy),
        "wrong_obs_suppr_obsFew": _safe_mean(1.0 - q_obs_new, is_noisy & (obs >= 70)),
        "per_class": {},
    }
    for cid in (55, 75, 81, 85, 86, 89, 96):
        cln_obs_m = is_clean & (obs == cid)
        nsy_obs_m = is_noisy & (obs == cid)
        nsy_cln_m = is_noisy & (clean == cid)
        out["per_class"][str(cid)] = {
            "clean_n": int(cln_obs_m.sum()),
            "noisy_obs_n": int(nsy_obs_m.sum()),
            "noisy_cln_n": int(nsy_cln_m.sum()),
            "clean_beta": _safe_mean(beta_new, cln_obs_m),
            "clean_delta_q": _safe_mean(q_true_new - 1.0, cln_obs_m),
            "noisy_obs_beta": _safe_mean(beta_new, nsy_obs_m),
            "noisy_obs_wrong_suppr": _safe_mean(1.0 - q_obs_new, nsy_obs_m),
            "noisy_obs_true_inj": _safe_mean(q_true_new, nsy_obs_m),
            "noisy_cln_true_inj": _safe_mean(q_true_new, nsy_cln_m),
        }
    return out


def main() -> None:
    V23_PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    obs = np.load(STAGE1_REAL / "observed_labels.npy")
    clean = np.load(STAGE1_REAL / "truth" / "clean_labels.npy")
    is_noisy = np.load(STAGE1_REAL / "truth" / "is_noisy.npy").astype(bool)
    is_clean = ~is_noisy

    clean_kept_per_class = np.bincount(clean[is_clean], minlength=100)
    few_low_cls = set(int(c) for c in range(70, 100) if clean_kept_per_class[c] <= 5)
    few_hi_cls = set(int(c) for c in range(70, 100) if clean_kept_per_class[c] > 5)
    in_few_low_clean = np.isin(clean, list(few_low_cls))
    in_few_hi_clean = np.isin(clean, list(few_hi_cls))

    indices = np.load(INDICES_FILE)
    pixels = load_cifar100_train_pixels_only(DATA_ROOT)
    _, _, eval_transform = build_cifar_transforms()
    eval_loader = DataLoader(
        EvalOnlyTrainDataset(pixels, indices, eval_transform),
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    results: Dict[int, Dict[str, Dict[str, object]]] = {}
    anchor_table_rows: List[Dict[str, object]] = []

    for seed in (42, 43, 44):
        run_dir = V22_RUNS[seed]
        snap160 = np.load(run_dir / "em_snapshots" / "epoch_160.npz")
        anchor160 = snap160["anchor_support"].astype(np.float64)

        d160 = evaluate_checkpoint_samples(run_dir / "checkpoints" / "epoch_160.pth", eval_loader, obs, clean, device)
        d180 = evaluate_checkpoint_samples(run_dir / "checkpoints" / "epoch_180.pth", eval_loader, obs, clean, device)
        stab160_180 = (d160["y_hat_bal"] == d180["y_hat_bal"])

        # Observable class-level stats at Ep160
        obs_agree_count = np.bincount(obs[d160["agree"]], minlength=100).astype(np.float64)
        obs_soft_mass = np.zeros(100, dtype=np.float64)
        np.add.at(obs_soft_mass, obs, d160["s_ratio"])
        est_clean_sup = 10847.0 * d160["pi_hat"].astype(np.float64)

        if seed == 44:
            for c in (55, 75, 81, 85, 86, 89, 96):
                anchor_table_rows.append({
                    "class_id": c,
                    "clean_kept_oracle": int(clean_kept_per_class[c]),
                    "obs_count": int((obs == c).sum()),
                    "anchor_support": float(anchor160[c]),
                    "obs_agree_count": float(obs_agree_count[c]),
                    "obs_soft_mass": float(obs_soft_mass[c]),
                    "est_clean_support": float(est_clean_sup[c]),
                })

        r_conf = np.clip(d160["p_max"] / 0.50, 0.0, 1.0)
        r_stab = np.where(stab160_180, 1.0, 0.25)
        r1 = r_conf * r_stab
        beta_v22 = d160["beta"].astype(np.float64)
        beta_r1 = beta_v22 * r1

        rules: Dict[str, np.ndarray] = {
            "G0_v22_orig": beta_v22,
            "G1_R1_pmax050_stab025": beta_r1,
            "R2_anch_tau4_f0": beta_r1 * np.clip(anchor160[obs] / 4.0, 0.0, 1.0),
            "R2_anch_tau4_f025": beta_r1 * np.clip(anchor160[obs] / 4.0, 0.25, 1.0),
            "R2_anch_tau5_f025": beta_r1 * np.clip(anchor160[obs] / 5.0, 0.25, 1.0),
            "R2_anch_sqrt4_f025": beta_r1 * np.sqrt(np.clip(anchor160[obs] / 4.0, 0.0, 1.0)).clip(0.25, 1.0),
            "R2_agreeN_tau6_f025": beta_r1 * np.clip(obs_agree_count[obs] / 6.0, 0.25, 1.0),
            "R2_softS_tau10_f025": beta_r1 * np.clip(obs_soft_mass[obs] / 10.0, 0.25, 1.0),
            "R2_estCln_tau15_f025": beta_r1 * np.clip(est_clean_sup[obs] / 15.0, 0.25, 1.0),
        }

        results[seed] = {}
        for name, b_vec in rules.items():
            results[seed][name] = compute_metrics(
                b_vec, d160, obs, clean, is_clean, in_few_low_clean, in_few_hi_clean
            )

    json_path = V23_PHASE2_DIR / "v23_r1_r2_offline_counterfactual.json"
    json_path.write_text(
        json.dumps({"per_seed": results, "seed44_class_observables": anchor_table_rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Render report highlighting Seed 44 + 3-seed mean
    lines = [
        "# V2.3 Phase 2 R1 & R2 离线反事实对比报告（Epoch 160）",
        "",
        "- **严格无 Oracle 原则**：所有候选 `r_support(y_obs)` 均仅使用训练期可获得的统计量（`anchor_support`、`obs_agree_count`、`obs_soft_mass`、`N * pi_hat`），未读取任何真实 `clean_kept`。",
        "- **注意反事实定位**：本报告评估 Epoch 160 目标空间质量 `q_new(y_clean)` 与错标压制 `1 - q_new(y_obs)`，用于筛选进入 Seed 44 200-Epoch 真实训练验证的 `G1/G2` 方案。",
        "",
        "## 1. Seed 44 关键类在 Epoch 160 的可观测量（验证 `r_support` 能否识别极弱类）",
        "",
        "| Class | Group | Oracle `clean_kept` | `obs_count` | `anchor_support` | `obs_agree_count` | `obs_soft_mass` | `est_clean_support` |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in anchor_table_rows:
        grp = "Medium" if row["class_id"] < 70 else "Few"
        lines.append(
            f"| {row['class_id']} | {grp} | {row['clean_kept_oracle']} | {row['obs_count']} | "
            f"{row['anchor_support']:.2f} | {row['obs_agree_count']:.0f} | {row['obs_soft_mass']:.2f} | "
            f"{row['est_clean_support']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Seed 44 离线反事实：R1 与各类 R2(y_obs) 的 Clean 保护 vs Noisy 纠偏权衡",
        "",
        "| 候选规则 | beta均值 | Clean Few Δq | Clean Few(<=5) Δq | Clean Med Δq | Noisy All Δq | Noisy Few Δq | 错标压制 `1-q(y_obs)` All | obsFew 错标压制 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, m in results[44].items():
        lines.append(
            f"| `{name}` | {m['beta_mean_all']:.4f} | {m['delta_clean_few']:+.4f} | "
            f"{m['delta_clean_few_le5']:+.4f} | {m['delta_clean_med']:+.4f} | "
            f"{m['delta_noisy_all']:+.4f} | {m['delta_noisy_few']:+.4f} | "
            f"{m['wrong_obs_suppr_all']:.4f} | {m['wrong_obs_suppr_obsFew']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Seed 44 重点类逐类拆解：`class 89 (4 clean / 47 noisy)` 与 `class 85 / 55 / 96` 的干净保护 vs 错标纠偏代价",
        "",
        "| 规则 | `89` Clean Δq | `89` NoisyObs 压制 | `89` NoisyCln 注入 | `85` Clean Δq | `85` NoisyObs 压制 | `55` Clean Δq | `96` NoisyObs 压制 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, m in results[44].items():
        pc = m["per_class"]
        lines.append(
            f"| `{name}` | {pc['89']['clean_delta_q']:+.4f} | {pc['89']['noisy_obs_wrong_suppr']:.4f} | "
            f"{pc['89']['noisy_cln_true_inj']:+.4f} | {pc['85']['clean_delta_q']:+.4f} | "
            f"{pc['85']['noisy_obs_wrong_suppr']:.4f} | {pc['55']['clean_delta_q']:+.4f} | "
            f"{pc['96']['noisy_obs_wrong_suppr']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. 三种子（42/43/44）均值对比：R1 vs 优选 R2 方案",
        "",
        "| 候选规则 | beta均值 | Clean Few Δq | Clean Few(<=5) Δq | Clean Med Δq | Noisy All Δq | Noisy Few Δq | `89` Clean Δq | `89` NoisyObs 压制 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in results[44].keys():
        def mean3(fn):
            return float(np.mean([fn(results[s][name]) for s in (42, 43, 44)]))
        lines.append(
            f"| `{name}` | {mean3(lambda x: x['beta_mean_all']):.4f} | "
            f"{mean3(lambda x: x['delta_clean_few']):+.4f} | "
            f"{mean3(lambda x: x['delta_clean_few_le5']):+.4f} | "
            f"{mean3(lambda x: x['delta_clean_med']):+.4f} | "
            f"{mean3(lambda x: x['delta_noisy_all']):+.4f} | "
            f"{mean3(lambda x: x['delta_noisy_few']):+.4f} | "
            f"{mean3(lambda x: x['per_class']['89']['clean_delta_q']):+.4f} | "
            f"{mean3(lambda x: x['per_class']['89']['noisy_obs_wrong_suppr']):.4f} |"
        )

    rep_path = V23_PHASE2_DIR / "V23_R1_R2_OFFLINE_COUNTERFACTUAL_REPORT.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved counterfactual report to: {rep_path}")


if __name__ == "__main__":
    main()
