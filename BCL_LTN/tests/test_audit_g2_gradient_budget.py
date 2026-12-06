"""Unit tests for P0 G2 offline gradient-budget audit helpers."""
from __future__ import annotations

import math

import pytest
import torch

from BCL_LTN.audit_g2_gradient_budget import compute_grad_pair_metrics, parse_args


def test_compute_grad_pair_metrics_norms_ratio_and_cosine() -> None:
    g_base = torch.tensor([3.0, 4.0], dtype=torch.float32)  # norm = 5.0
    g_cons = torch.tensor([3.0, 4.0], dtype=torch.float32)  # norm = 5.0, cos = +1.0
    g_raw = torch.tensor([-4.0, 3.0], dtype=torch.float32)  # norm = 5.0, cos = 0.0

    m = compute_grad_pair_metrics(
        g_base, g_cons, grad_cons_raw=g_raw, consistency_weight=0.15
    )
    assert math.isclose(m["base_grad_norm"], 5.0, rel_tol=1e-6)
    assert math.isclose(m["cons_gated_grad_norm"], 5.0, rel_tol=1e-6)
    assert math.isclose(m["cons_weighted_grad_norm"], 0.75, rel_tol=1e-6)
    assert math.isclose(m["cons_weighted_to_base_ratio"], 0.15, rel_tol=1e-6)
    assert math.isclose(m["grad_cosine_base_vs_cons_gated"], 1.0, rel_tol=1e-6)
    assert math.isclose(m["grad_cosine_base_vs_cons_raw"], 0.0, abs_tol=1e-6)


def test_compute_grad_pair_metrics_handles_zero_and_opposite_direction() -> None:
    g_base = torch.tensor([1.0, 0.0])
    g_zero = torch.zeros(2)
    m_zero = compute_grad_pair_metrics(g_base, g_zero, consistency_weight=0.15)
    assert m_zero["cons_weighted_grad_norm"] == 0.0
    assert m_zero["cons_weighted_to_base_ratio"] == 0.0
    assert m_zero["grad_cosine_base_vs_cons_gated"] == 0.0

    g_opp = torch.tensor([-2.0, 0.0])
    m_opp = compute_grad_pair_metrics(g_base, g_opp, consistency_weight=0.15)
    assert math.isclose(m_opp["cons_weighted_to_base_ratio"], 0.30, rel_tol=1e-6)
    assert math.isclose(m_opp["grad_cosine_base_vs_cons_gated"], -1.0, rel_tol=1e-6)


def test_parse_args_defaults() -> None:
    args = parse_args([])
    assert args.seeds == [42, 43, 44]
    assert args.epochs == [160, 180, 200]
    assert args.max_batches is None
