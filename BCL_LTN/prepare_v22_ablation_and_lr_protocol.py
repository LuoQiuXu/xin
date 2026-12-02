"""Preparation manifest for frozen-v2.2 component ablations (A0-A4) & LR counterfactual.

Prepared synchronously alongside Phase 2 gate-reliability work, strictly isolated
from R1/R2 (all A0-A4 runs force gate_reliability_mode='off' on frozen v2.2
semantics). Does NOT launch any training on import or execution; writes and
validates isolated CLI specs and output paths.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from BCL_LTN import train_ntc_bcl_v2 as train_mod

REPO = Path(__file__).resolve().parents[1]
ABLATION_OUT_ROOT = REPO / "BCL_LTN" / "outputs" / "V22_COMPONENT_ABLATION_PREP"


def build_ablation_specs(seed: int = 44, regime: str = "cifar100n_real") -> List[Dict[str, object]]:
    """Build strictly isolated CLI args matching A0-A4 component ablation matrix."""
    common = ["--regime", regime, "--seed", str(int(seed))]
    specs = [
        {
            "group": "A0",
            "label": "v2.1_estimator_only",
            "slow_ema": False,
            "reconciled_fc": False,
            "kl_consistency": False,
            "output": str(ABLATION_OUT_ROOT / f"A0_v21_seed{seed}"),
            "cli_args": [
                *common,
                "--output",
                str(ABLATION_OUT_ROOT / f"A0_v21_seed{seed}"),
                "--estimator-only",
            ],
        },
        {
            "group": "A1",
            "label": "slow_ema_only",
            "slow_ema": True,
            "reconciled_fc": False,
            "kl_consistency": False,
            "output": str(ABLATION_OUT_ROOT / f"A1_slow_ema_only_seed{seed}"),
            "cli_args": [
                *common,
                "--output",
                str(ABLATION_OUT_ROOT / f"A1_slow_ema_only_seed{seed}"),
                "--v22-stabilized",
                "--post-freeze-ema-decay",
                "0.996",
                "--v22-beta-max",
                "0.0",
                "--v22-consistency-weight",
                "0.0",
                "--v22-gate-reliability-mode",
                "off",
            ],
        },
        {
            "group": "A2",
            "label": "reconciled_fc_only",
            "slow_ema": False,
            "reconciled_fc": True,
            "kl_consistency": False,
            "output": str(ABLATION_OUT_ROOT / f"A2_reconciled_fc_only_seed{seed}"),
            "cli_args": [
                *common,
                "--output",
                str(ABLATION_OUT_ROOT / f"A2_reconciled_fc_only_seed{seed}"),
                "--v22-stabilized",
                "--post-freeze-ema-decay",
                "0.99",
                "--v22-beta-max",
                "0.60",
                "--v22-consistency-weight",
                "0.0",
                "--v22-gate-reliability-mode",
                "off",
            ],
        },
        {
            "group": "A3",
            "label": "slow_ema_plus_reconciled_fc",
            "slow_ema": True,
            "reconciled_fc": True,
            "kl_consistency": False,
            "output": str(ABLATION_OUT_ROOT / f"A3_slow_ema_reconciled_fc_seed{seed}"),
            "cli_args": [
                *common,
                "--output",
                str(ABLATION_OUT_ROOT / f"A3_slow_ema_reconciled_fc_seed{seed}"),
                "--v22-stabilized",
                "--post-freeze-ema-decay",
                "0.996",
                "--v22-beta-max",
                "0.60",
                "--v22-consistency-weight",
                "0.0",
                "--v22-gate-reliability-mode",
                "off",
            ],
        },
        {
            "group": "A4",
            "label": "full_v22_frozen_ref",
            "slow_ema": True,
            "reconciled_fc": True,
            "kl_consistency": True,
            "output": str(ABLATION_OUT_ROOT / f"A4_full_v22_seed{seed}"),
            "cli_args": [
                *common,
                "--output",
                str(ABLATION_OUT_ROOT / f"A4_full_v22_seed{seed}"),
                "--v22-stabilized",
                "--post-freeze-ema-decay",
                "0.996",
                "--v22-beta-max",
                "0.60",
                "--v22-consistency-weight",
                "0.15",
                "--v22-gate-reliability-mode",
                "off",
            ],
        },
    ]
    return specs


def main() -> None:
    ABLATION_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    specs = build_ablation_specs(seed=44)
    for spec in specs:
        parsed = train_mod.parse_args(spec["cli_args"])
        assert getattr(parsed, "v22_gate_reliability_mode", "off") == "off"
    manifest = {
        "status": "PREPARED_ONLY_NOT_LAUNCHED",
        "note": "Component ablations A0-A4 strictly keep R1/R2 OFF; run only after Seed 44 G0/G1/G2 gate repair selection.",
        "ablation_matrix": specs,
    }
    out_file = ABLATION_OUT_ROOT / "ablation_a0_a4_manifest.json"
    out_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared and validated A0-A4 specs (NOT launched) at: {out_file}")


if __name__ == "__main__":
    main()
