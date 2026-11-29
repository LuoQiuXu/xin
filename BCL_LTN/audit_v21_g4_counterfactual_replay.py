"""G4 Counterfactual Controller Replay on G3 EM Snapshots (purely offline).

Simulates exact G4 controller dynamics (independent alpha_pi=0.35, state-gated
alpha_T in {0.35, 0.10, 0.00}, T_effective calibration in calibrate_clean_prior,
and history_eligible P90 protection) over the 36 saved EM snapshots from G3
BEFORE launching 200-epoch GPU runs. Zero access to truth labels or TEST.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from BCL_LTN.audit_v21_stage25_mg_dtdd_replay import G3_RUNS, load_em_snapshot_sequence
from BCL_LTN.mg_dtdd_detector import (
    MGDTDDConfig,
    TransitionControllerConfig,
    TransitionUpdateController,
)
from BCL_LTN.ntc_bcl_v21_calibration import calibrate_clean_prior
from BCL_LTN.ntc_bcl_v2_losses import blend_prior, blend_transition
from BCL_LTN.train_noisy_bcl import OfficialTestAudit, json_dump
from BCL_LTN.train_ntc_bcl_v2 import (
    DEFAULT_DATA_ROOT,
    DEFAULT_INDICES,
    DEFAULT_STAGE1_DATA_ROOT,
    K,
    N,
    RegimeTruthGate,
    load_regime_observed_inputs,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G4_COUNTERFACTUAL_REPLAY_20261129"


def run_regime_counterfactual(regime: str, observed_counts: np.ndarray) -> List[Dict[str, object]]:
    seq = load_em_snapshot_sequence(G3_RUNS[regime])
    ctrl = TransitionUpdateController(MGDTDDConfig(), TransitionControllerConfig())

    obs_counts_t = torch.as_tensor(observed_counts, dtype=torch.float64)
    cur_prior = obs_counts_t / obs_counts_t.sum()
    cur_transition = torch.eye(K, dtype=torch.float64)

    rows: List[Dict[str, object]] = []
    for item in seq:
        ep = int(item["epoch"])
        raw_pi_np = np.asarray(item["raw_prior"], dtype=np.float64)
        raw_t_np = np.asarray(item["raw_transition"], dtype=np.float64)
        raw_pi_t = torch.from_numpy(raw_pi_np)
        raw_t_t = torch.from_numpy(raw_t_np)

        alpha_pi, alpha_t = ctrl.current_alphas()
        new_t = blend_transition(cur_transition, raw_t_t, blend_alpha=alpha_t)
        cal_pi, cal_diag = calibrate_clean_prior(
            obs_counts_t,
            new_t,
            raw_pi_t,
            prior_min=3.0 / float(N),
            lambda_h=1.0,
            max_iter=200,
            tolerance=1e-8,
        )
        new_pi = blend_prior(cur_prior, cal_pi, blend_alpha=alpha_pi)
        t_step_delta = float((new_t - cur_transition).abs().max().item())
        pi_step_delta = float((new_pi - cur_prior).abs().max().item())

        new_pi_np = new_pi.numpy()
        new_t_np = new_t.numpy()
        step = ctrl.observe_update(
            epoch=ep,
            f_top20=float(item["f_top20"]),
            f_all_macro=float(item["f_all_macro"]),
            raw_prior=raw_pi_np,
            raw_transition=raw_t_np,
            blended_prior=new_pi_np,
            blended_transition=new_t_np,
            alpha_t_applied=alpha_t,
        )
        cur_prior, cur_transition = new_pi, new_t
        dd = step.detector_decision
        g3_b_t = np.asarray(item["blended_transition"], dtype=np.float64)
        g3_b_pi = np.asarray(item["blended_prior"], dtype=np.float64)

        rows.append({
            "epoch": ep,
            "state_before": step.controller_state_before,
            "state_after": step.controller_state_after,
            "event": step.controller_event,
            "alpha_pi": step.alpha_pi_applied,
            "alpha_t": step.alpha_t_applied,
            "next_alpha_t": step.next_alpha_t,
            "history_eligible": step.history_eligible,
            "t_step_max_abs_diff": t_step_delta,
            "pi_step_max_abs_diff": pi_step_delta,
            "raw_eta": dd.raw_eta,
            "g4_blended_eta": dd.blended_eta,
            "g3_blended_eta": float(1.0 - np.dot(g3_b_pi, np.diag(g3_b_t))),
            "d3_raw_T": dd.d3_raw_T,
            "hist_q_raw_T": dd.hist_q_raw_T,
            "d3_blended_T": dd.d3_blended_T,
            "hist_q_blended_T": dd.hist_q_blended_T,
            "raw_T_drift": dd.raw_T_drift,
            "blended_T_drift": dd.blended_T_drift,
            "raw_T_stable": dd.raw_T_stable,
            "cal_eta_effective_T": float(1.0 - np.dot(cal_pi.numpy(), np.diag(new_t_np))),
            "g4_vs_g3_T_diff": float(np.max(np.abs(new_t_np - g3_b_t))),
            "quarantine_steps_taken": step.quarantine_steps_taken,
            "recovery_stable_streak": step.recovery_raw_stable_streak,
            "hist_window_count": dd.history_window_count,
            "cal_kkt_res": float(cal_diag.get("max_kkt_residual", 0.0)),
        })
    return rows


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    truth_gates = {
        regime: RegimeTruthGate(DEFAULT_STAGE1_DATA_ROOT / regime) for regime in G3_RUNS
    }
    for gate in truth_gates.values():
        gate.install()
    test_gate = OfficialTestAudit(DEFAULT_DATA_ROOT)

    summary: Dict[str, object] = {}
    for regime in ("cifar100n_real", "sym04"):
        _, observed_counts, _ = load_regime_observed_inputs(
            DEFAULT_STAGE1_DATA_ROOT / regime,
            DEFAULT_DATA_ROOT,
            DEFAULT_INDICES,
        )
        rows = run_regime_counterfactual(regime, observed_counts)
        csv_path = OUT_ROOT / f"{regime}_g4_counterfactual.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for r in rows:
                writer.writerow({k: ("" if v is None else v) for k, v in r.items()})

        events = [
            {"epoch": r["epoch"], "event": r["event"], "alpha_t": r["alpha_t"], "next_alpha_t": r["next_alpha_t"]}
            for r in rows
            if r["event"] != "STAY_NORMAL"
        ]
        confirmed_zero_diff = all(
            r["t_step_max_abs_diff"] == 0.0 for r in rows if r["state_before"] == "CONFIRMED"
        )
        confirmed_pi_moved = all(
            r["pi_step_max_abs_diff"] > 0.0 for r in rows if r["state_before"] == "CONFIRMED"
        )
        no_non_normal_hist = all(
            r["history_eligible"] is False for r in rows if r["state_before"] != "NORMAL"
        )
        summary[regime] = {
            "total_steps": len(rows),
            "events": events,
            "confirmed_exact_zero_T_delta": confirmed_zero_diff,
            "confirmed_prior_still_updates": confirmed_pi_moved,
            "no_non_normal_history_pollution": no_non_normal_hist,
            "ep170": next((r for r in rows if r["epoch"] == 170), None),
            "ep175": next((r for r in rows if r["epoch"] == 175), None),
            "ep180": next((r for r in rows if r["epoch"] == 180), None),
            "final_ep200": rows[-1],
        }

    gate_report = {
        "truth_opens": sum(g.opens for g in truth_gates.values()),
        "truth_denied": sum(g.denied for g in truth_gates.values()),
        "official_test_opens": test_gate.opens,
        "official_test_denied": test_gate.denied,
        "regimes": summary,
    }
    json_dump(OUT_ROOT / "g4_counterfactual_summary.json", gate_report)
    print("=== G4 Counterfactual Replay Summary ===")
    for regime in ("cifar100n_real", "sym04"):
        s = summary[regime]
        print(f"\n[{regime}] events={s['events']}")
        print(
            f"  confirmed_zero_T_delta={s['confirmed_exact_zero_T_delta']} "
            f"confirmed_prior_updates={s['confirmed_prior_still_updates']} "
            f"no_hist_pollution={s['no_non_normal_history_pollution']}"
        )
    print(f"\nAudit gates: truth_opens={gate_report['truth_opens']}, test_opens={gate_report['official_test_opens']}")


if __name__ == "__main__":
    main()
