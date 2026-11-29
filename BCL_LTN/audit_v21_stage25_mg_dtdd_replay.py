"""Stage 2.5 MG-DTDD Shadow Replay & Sensitivity Audit (purely offline).

Strictly installs RegimeTruthGate and OfficialTestAudit to guarantee ZERO
access to clean labels, noise truth, or official CIFAR-100 TEST during replay.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from BCL_LTN.mg_dtdd_detector import MGDTDDConfig, MGDTDDDecision, MGDTDDDetector
from BCL_LTN.train_noisy_bcl import OfficialTestAudit, json_dump
from BCL_LTN.train_ntc_bcl_v2 import DEFAULT_DATA_ROOT, DEFAULT_STAGE1_DATA_ROOT, RegimeTruthGate

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_STAGE25_MG_DTDD_20261129"

G3_RUNS = {
    "cifar100n_real": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3_cifar100n_real_seed42_20261127",
    "sym04": ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3_sym04_seed42_20261127",
}


def load_em_snapshot_sequence(run_dir: Path) -> List[Dict[str, object]]:
    """Load the 36 G3 EM snapshots + observed fit telemetry (never truth or TEST)."""
    hist_path = run_dir / "history.jsonl"
    if hist_path.is_file():
        rows = [
            json.loads(line)
            for line in hist_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        em_rows = [r for r in rows if r.get("em_update") is not None]
        seq = []
        for r in em_rows:
            ep = int(r["epoch"])
            eu = r["em_update"]
            with np.load(run_dir / "em_snapshots" / f"epoch_{ep:03d}.npz", allow_pickle=False) as z:
                seq.append({
                    "epoch": ep,
                    "f_top20": float(eu["f_top20"]),
                    "f_all_macro": float(eu["f_all_macro"]),
                    "raw_prior": z["raw_em_prior"].astype(np.float64),
                    "raw_transition": z["raw_em_transition"].astype(np.float64),
                    "blended_prior": z["blended_prior"].astype(np.float64),
                    "blended_transition": z["blended_transition"].astype(np.float64),
                })
        return seq

    # Fallback: history.csv when replaying in a minimal clone without history.jsonl
    raise FileNotFoundError(f"Missing {hist_path} for full snapshot replay")


def replay_sequence(seq: List[Dict[str, object]], config: MGDTDDConfig) -> List[MGDTDDDecision]:
    detector = MGDTDDDetector(config)
    decisions: List[MGDTDDDecision] = []
    for item in seq:
        decisions.append(
            detector.observe(
                epoch=int(item["epoch"]),
                f_top20=float(item["f_top20"]),
                f_all_macro=float(item["f_all_macro"]),
                raw_prior=item["raw_prior"],
                raw_transition=item["raw_transition"],
                blended_prior=item["blended_prior"],
                blended_transition=item["blended_transition"],
            )
        )
    return decisions


def write_replay_csv(path: Path, decisions: List[MGDTDDDecision]) -> None:
    rows = [asdict(d) for d in decisions]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if v is None else v) for k, v in row.items()})


def summarize_replay(decisions: List[MGDTDDDecision]) -> Dict[str, object]:
    pending_epochs = [d.epoch for d in decisions if d.transition_event == "ENTER_PENDING"]
    confirmed_epochs = [d.epoch for d in decisions if d.transition_event == "CONFIRMED"]
    cancelled_epochs = [d.epoch for d in decisions if d.transition_event == "CANCELLED"]
    ep110 = next((d for d in decisions if d.epoch == 110), None)
    late_pending = [ep for ep in pending_epochs if ep >= 160]
    late_confirmed = [ep for ep in confirmed_epochs if ep >= 160]
    return {
        "total_em_steps": len(decisions),
        "pending_epochs": pending_epochs,
        "confirmed_epochs": confirmed_epochs,
        "cancelled_epochs": cancelled_epochs,
        "ep110_state": ep110.state if ep110 else None,
        "ep110_candidate": ep110.candidate if ep110 else None,
        "late_any_trigger_from_ep160": bool(late_pending or late_confirmed),
    }


def run_sensitivity_grid(
    sequences: Dict[str, List[Dict[str, object]]]
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    grid_rows: List[Dict[str, object]] = []
    specs = []
    # 1. Maturity + Quantile grid (post-ramp start Ep55, full expanding history)
    for f20_thr in (0.45, 0.48, 0.50, 0.52, 0.55):
        for fall_thr in (0.35, 0.38, 0.40, 0.42, 0.45):
            for q in (0.85, 0.90, 0.95):
                specs.append((f20_thr, fall_thr, q, 20, None, False))
    # 2. History start / rolling baseline sensitivity around defaults (0.50, 0.40, 0.90)
    for ramp_end_override in (15, 20, 25):  # Ep50, Ep55, Ep60 history starts
        specs.append((0.50, 0.40, 0.90, ramp_end_override, None, False))
    for rolling in (10, 12, 16):
        specs.append((0.50, 0.40, 0.90, 20, rolling, False))

    seen = set()
    all_pass_count = 0
    for f20_thr, fall_thr, q, ramp_ep, rolling, cc in specs:
        key = (f20_thr, fall_thr, q, ramp_ep, rolling, cc)
        if key in seen:
            continue
        seen.add(key)
        cfg = MGDTDDConfig(
            f_top20_threshold=f20_thr,
            f_all_macro_threshold=fall_thr,
            quantile=q,
            semantic_ramp_epochs=ramp_ep,
            rolling_history_windows=rolling,
            use_chance_corrected_maturity=cc,
        )
        real_sum = summarize_replay(replay_sequence(sequences["cifar100n_real"], cfg))
        sym_sum = summarize_replay(replay_sequence(sequences["sym04"], cfg))
        acceptance_ok = (
            real_sum["pending_epochs"] == [170]
            and real_sum["confirmed_epochs"] == [175]
            and real_sum["ep110_state"] == "NORMAL"
            and not sym_sum["late_any_trigger_from_ep160"]
            and not sym_sum["pending_epochs"]
            and not sym_sum["confirmed_epochs"]
        )
        if acceptance_ok:
            all_pass_count += 1
        grid_rows.append({
            "f_top20_threshold": f20_thr,
            "f_all_macro_threshold": fall_thr,
            "quantile": q,
            "first_post_ramp_epoch": cfg.first_post_ramp_window_epoch,
            "rolling_history_windows": rolling if rolling is not None else "expanding",
            "real_pending": str(real_sum["pending_epochs"]),
            "real_confirmed": str(real_sum["confirmed_epochs"]),
            "real_cancelled": str(real_sum["cancelled_epochs"]),
            "real_ep110_state": real_sum["ep110_state"],
            "sym04_pending": str(sym_sum["pending_epochs"]),
            "sym04_confirmed": str(sym_sum["confirmed_epochs"]),
            "exact_ep170_175_acceptance": acceptance_ok,
        })

    summary = {
        "total_configs": len(grid_rows),
        "passing_configs": all_pass_count,
    }
    return grid_rows, summary


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    truth_gates = {
        regime: RegimeTruthGate(DEFAULT_STAGE1_DATA_ROOT / regime) for regime in G3_RUNS
    }
    for gate in truth_gates.values():
        gate.install()
    test_gate = OfficialTestAudit(DEFAULT_DATA_ROOT)

    sequences = {regime: load_em_snapshot_sequence(run_dir) for regime, run_dir in G3_RUNS.items()}
    default_cfg = MGDTDDConfig()
    replays = {regime: replay_sequence(seq, default_cfg) for regime, seq in sequences.items()}
    summaries = {regime: summarize_replay(dec) for regime, dec in replays.items()}

    for regime, dec in replays.items():
        write_replay_csv(OUT_ROOT / f"{regime}_mg_dtdd_replay.csv", dec)

    # Cross-check exact equivalence with scalar CSV replay from 978b077
    csv_root = ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3_OFFLINE_ATTRIBUTION_20261128"
    for regime, seq in sequences.items():
        decomp_rows = {
            int(r["epoch_to"]): r
            for r in csv.DictReader((csv_root / f"{regime}_module_a_decomposition.csv").open())
        }
        scalar_det = MGDTDDDetector(default_cfg)
        for item, snap_dec in zip(seq, replays[regime]):
            ep = int(item["epoch"])
            row = decomp_rows.get(ep)
            s_dec = scalar_det.observe_from_scalars(
                epoch=ep,
                f_top20=float(item["f_top20"]),
                f_all_macro=float(item["f_all_macro"]),
                raw_eta=float(1.0 - np.dot(item["raw_prior"], np.diag(item["raw_transition"]))),
                blended_eta=float(1.0 - np.dot(item["blended_prior"], np.diag(item["blended_transition"]))),
                d_raw_eta=float(row["d_raw_total"]) if row else None,
                d_raw_T=float(row["d_raw_T"]) if row else None,
                d_raw_pi=float(row["d_raw_pi"]) if row else None,
                d_blended_eta=float(row["d_bl_total"]) if row else None,
                d_blended_T=float(row["d_bl_T"]) if row else None,
                d_blended_pi=float(row["d_bl_pi"]) if row else None,
            )
            assert s_dec.state == snap_dec.state
            assert s_dec.transition_event == snap_dec.transition_event
            assert s_dec.candidate == snap_dec.candidate

    sens_rows, sens_summary = run_sensitivity_grid(sequences)
    with (OUT_ROOT / "mg_dtdd_threshold_sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader()
        w.writerows(sens_rows)

    real_s = summaries["cifar100n_real"]
    sym_s = summaries["sym04"]
    acceptance = {
        "cifar100n_real_ep170_pending": real_s["pending_epochs"] == [170],
        "cifar100n_real_ep175_confirmed": real_s["confirmed_epochs"] == [175],
        "cifar100n_real_ep110_no_intervention": real_s["ep110_state"] == "NORMAL",
        "sym04_ep160_195_no_trigger": not sym_s["late_any_trigger_from_ep160"],
        "sym04_zero_triggers_overall": not sym_s["pending_epochs"] and not sym_s["confirmed_epochs"],
        "official_test_opens_zero": test_gate.opens == 0 and test_gate.denied == 0,
        "truth_opens_zero": all(g.opens == 0 and g.denied == 0 for g in truth_gates.values()),
    }
    if not all(acceptance.values()):
        raise RuntimeError(f"Stage 2.5 acceptance gate failed: {acceptance}")

    ep170_real = next(d for d in replays["cifar100n_real"] if d.epoch == 170)
    ep175_real = next(d for d in replays["cifar100n_real"] if d.epoch == 175)
    summary_payload = {
        "config": asdict(default_cfg),
        "first_post_ramp_window_epoch": default_cfg.first_post_ramp_window_epoch,
        "acceptance": acceptance,
        "summaries": summaries,
        "cifar100n_ep170_decision": asdict(ep170_real),
        "cifar100n_ep175_decision": asdict(ep175_real),
        "sensitivity": sens_summary,
        "official_test_opens": test_gate.opens,
        "truth_opens": {k: g.opens for k, g in truth_gates.items()},
    }
    json_dump(OUT_ROOT / "stage25_summary.json", summary_payload)

    lines = [
        "# NTC-BCL v2.1 Stage 2.5 — MG-DTDD Shadow Replay Report",
        "",
        f"- Config: `f_top20 >= {default_cfg.f_top20_threshold}`, `f_all_macro >= {default_cfg.f_all_macro_threshold}`, `window_steps={default_cfg.window_steps}`, `quantile={default_cfg.quantile}`, `first_post_ramp_window_epoch={default_cfg.first_post_ramp_window_epoch}`",
        f"- Isolation audit: `official_test_opens={test_gate.opens}`, `truth_opens={summary_payload['truth_opens']}`",
        "",
        "## Acceptance Checklist",
        "",
    ]
    for k, v in acceptance.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        "## Key Replay Milestones (cifar100n_real)",
        "",
        f"- Ep170 (`ENTER_PENDING`): `d3_raw_T={ep170_real.d3_raw_T:.5f} < -{ep170_real.hist_q_raw_T:.5f}`, `d3_blended_T={ep170_real.d3_blended_T:.5f} < -{ep170_real.hist_q_blended_T:.5f}`, `f_top20={ep170_real.f_top20:.4f}`, `f_all_macro={ep170_real.f_all_macro:.4f}`",
        f"- Ep175 (`CONFIRMED`): `d_raw_eta={ep175_real.d_raw_eta:.5f}`, `d_raw_T={ep175_real.d_raw_T:.5f}`, `d_blended_T={ep175_real.d_blended_T:.5f}`, `f_top20={ep175_real.f_top20:.4f}`, `f_all_macro={ep175_real.f_all_macro:.4f}`",
        "",
        f"## Sensitivity Grid: `{sens_summary['passing_configs']}/{sens_summary['total_configs']}` configurations pass all acceptance gates.",
    ])
    (OUT_ROOT / "STAGE25_MG_DTDD_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"STAGE25_OK acceptance={acceptance} sensitivity={sens_summary}")


if __name__ == "__main__":
    main()
