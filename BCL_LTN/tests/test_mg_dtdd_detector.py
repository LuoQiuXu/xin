from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from BCL_LTN.mg_dtdd_detector import (
    MGDTDDConfig,
    MGDTDDDetector,
    decompose_noise_rate_delta,
)

ROOT = Path(__file__).resolve().parents[2]
ATTR_DIR = ROOT / "BCL_LTN" / "outputs" / "NTC_BCL_V21_G3_OFFLINE_ATTRIBUTION_20261128"


def _diag_transition(diag: np.ndarray) -> np.ndarray:
    k = diag.size
    t = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        off = (1.0 - float(diag[i])) / float(k - 1)
        t[i, :] = off
        t[i, i] = float(diag[i])
    return t


def test_symmetric_noise_rate_decomposition_is_exact():
    rng = np.random.default_rng(20261129)
    k = 12
    p0 = rng.dirichlet(np.ones(k))
    p1 = rng.dirichlet(np.ones(k))
    t0 = rng.dirichlet(np.ones(k), size=k)
    t1 = rng.dirichlet(np.ones(k), size=k)

    eta0 = 1.0 - float(np.dot(p0, np.diag(t0)))
    eta1 = 1.0 - float(np.dot(p1, np.diag(t1)))
    d_total, d_t, d_pi = decompose_noise_rate_delta(p0, t0, p1, t1)

    assert d_total == pytest.approx(eta1 - eta0, abs=1e-13)
    assert d_t + d_pi == pytest.approx(d_total, abs=1e-13)


def test_mg_dtdd_is_strictly_causal():
    cfg = MGDTDDConfig(
        f_top20_threshold=0.50,
        f_all_macro_threshold=0.40,
        min_history_windows=3,
        warmup_epochs=10,
        semantic_ramp_epochs=10,
        estimate_interval=5,
    )
    prior = np.array([0.5, 0.3, 0.2], dtype=np.float64)

    def run_prefix(extra_late_spike: float):
        det = MGDTDDDetector(cfg)
        decisions = []
        diags = [0.55, 0.56, 0.55, 0.57, 0.56, 0.58, 0.57, 0.59, 0.62]
        for idx, d in enumerate(diags):
            ep = 20 + 5 * idx
            diag_val = d if idx < len(diags) - 1 else d + extra_late_spike
            t = _diag_transition(np.full(3, diag_val))
            decisions.append(
                det.observe(
                    epoch=ep,
                    f_top20=0.60,
                    f_all_macro=0.50,
                    raw_prior=prior,
                    raw_transition=t,
                    blended_prior=prior,
                    blended_transition=t,
                )
            )
        return decisions

    d_a = run_prefix(0.0)
    d_b = run_prefix(0.25)
    for da, db in zip(d_a[:-1], d_b[:-1]):
        assert da == db


def test_mg_dtdd_state_machine_pending_confirmed_and_cancelled():
    cfg = MGDTDDConfig(
        f_top20_threshold=0.50,
        f_all_macro_threshold=0.40,
        min_history_windows=3,
        warmup_epochs=0,
        semantic_ramp_epochs=0,
        estimate_interval=5,
    )

    def feed_sequence(diag_tail: float):
        det = MGDTDDDetector(cfg)
        prior = np.full(3, 1.0 / 3.0, dtype=np.float64)
        # Epochs 5..35: calm stationary fluctuations around 0.60
        base_diags = [0.600, 0.602, 0.599, 0.601, 0.600, 0.602, 0.600]
        # Cumulative 3-step sharp drop at Ep40,45,50 -> PENDING at Ep50
        drop_diags = [0.610, 0.625, 0.645, diag_tail]
        out = []
        for idx, dv in enumerate(base_diags + drop_diags):
            t = _diag_transition(np.full(3, dv))
            out.append(
                det.observe(
                    epoch=5 * (idx + 1),
                    f_top20=0.60,
                    f_all_macro=0.50,
                    raw_prior=prior,
                    raw_transition=t,
                    blended_prior=prior,
                    blended_transition=t,
                )
            )
        return out

    confirmed_seq = feed_sequence(0.660)
    assert confirmed_seq[-2].transition_event == "ENTER_PENDING"
    assert confirmed_seq[-2].state == "PENDING"
    assert confirmed_seq[-1].transition_event == "CONFIRMED"
    assert confirmed_seq[-1].state == "CONFIRMED"

    cancelled_seq = feed_sequence(0.640)  # rebound in noise -> d_raw_eta > 0 -> CANCELLED
    assert cancelled_seq[-2].state == "PENDING"
    assert cancelled_seq[-1].transition_event == "CANCELLED"
    assert cancelled_seq[-1].state == "CANCELLED"


def test_mg_dtdd_requires_two_consecutive_mature_updates():
    cfg = MGDTDDConfig(
        f_top20_threshold=0.50,
        f_all_macro_threshold=0.40,
        min_history_windows=3,
        warmup_epochs=0,
        semantic_ramp_epochs=0,
        estimate_interval=5,
    )
    det = MGDTDDDetector(cfg)
    prior = np.full(3, 1.0 / 3.0, dtype=np.float64)
    seq = [0.600, 0.602, 0.599, 0.601, 0.600, 0.602, 0.600, 0.610, 0.625, 0.645]
    decisions = []
    for idx, dv in enumerate(seq):
        # Only final step meets maturity (prev_mature is False)
        f20 = 0.60 if idx == len(seq) - 1 else 0.45
        t = _diag_transition(np.full(3, dv))
        decisions.append(
            det.observe(
                epoch=5 * (idx + 1),
                f_top20=f20,
                f_all_macro=0.50,
                raw_prior=prior,
                raw_transition=t,
                blended_prior=prior,
                blended_transition=t,
            )
        )
    assert decisions[-1].current_mature is True
    assert decisions[-1].mature is False
    assert decisions[-1].candidate is False
    assert decisions[-1].state == "NORMAL"


def test_mg_dtdd_replay_matches_stage25_acceptance_on_committed_csvs():
    """Verify Ep170 PENDING, Ep175 CONFIRMED, Ep110 NORMAL on real, and 0 triggers on sym04."""
    def run_csv(regime: str):
        path = ATTR_DIR / f"{regime}_module_a_decomposition.csv"
        rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
        # Recover exact Ep20 eta from first transition row (20->25) + f_top20/f_all_macro < 0.5/0.4 at Ep20
        first = rows[0]
        assert int(first["epoch_from"]) == 20
        det = MGDTDDDetector(MGDTDDConfig())
        decisions = [
            det.observe_from_scalars(
                epoch=20,
                f_top20=0.0,
                f_all_macro=0.0,
                raw_eta=float(first["raw_eta_from"]),
                blended_eta=float(first["bl_eta_from"]),
                d_raw_eta=None,
                d_raw_T=None,
                d_raw_pi=None,
                d_blended_eta=None,
                d_blended_T=None,
                d_blended_pi=None,
            )
        ]
        for r in rows:
            decisions.append(
                det.observe_from_scalars(
                    epoch=int(r["epoch_to"]),
                    f_top20=float(r["f_top20"]),
                    f_all_macro=float(r["f_all_macro"]),
                    raw_eta=float(r["raw_eta_to"]),
                    blended_eta=float(r["bl_eta_to"]),
                    d_raw_eta=float(r["d_raw_total"]),
                    d_raw_T=float(r["d_raw_T"]),
                    d_raw_pi=float(r["d_raw_pi"]),
                    d_blended_eta=float(r["d_bl_total"]),
                    d_blended_T=float(r["d_bl_T"]),
                    d_blended_pi=float(r["d_bl_pi"]),
                )
            )
        return decisions

    real_dec = run_csv("cifar100n_real")
    sym_dec = run_csv("sym04")

    assert [d.epoch for d in real_dec if d.transition_event == "ENTER_PENDING"] == [170]
    assert [d.epoch for d in real_dec if d.transition_event == "CONFIRMED"] == [175]
    ep110 = next(d for d in real_dec if d.epoch == 110)
    assert ep110.state == "NORMAL"
    assert ep110.candidate is False

    ep170 = next(d for d in real_dec if d.epoch == 170)
    assert ep170.d3_raw_T == pytest.approx(-0.0287118, abs=1e-5)
    assert ep170.hist_q_raw_T == pytest.approx(0.01750, abs=1e-4)
    assert ep170.d3_blended_T == pytest.approx(-0.0162274, abs=1e-5)
    assert ep170.hist_q_blended_T == pytest.approx(0.01150, abs=1e-4)

    assert [d.epoch for d in sym_dec if d.transition_event in ("ENTER_PENDING", "CONFIRMED")] == []
