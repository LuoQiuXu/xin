"""Sequential GPU orchestrator for P2 CIFAR-10N-LT (IF=100, 4 arms x 3 seeds).

Runs all smokes first (fail-fast) and all formal 200-epoch runs strictly
sequentially on cuda:0 (never parallelizes GPU training jobs).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import List


REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(r"D:\xiangmuxunlian\xin")
DEFAULT_DATA_ROOT = MAIN_REPO / "H2T" / "data" / "cifar10"
DEFAULT_STAGE1_ROOT = REPO / "BCL_LTN" / "outputs" / "cifar10n_lt_if100_worse_data_20261206"
DEFAULT_VAL_ROOT = REPO / "BCL_LTN" / "outputs" / "G2_EXTERNAL_VALIDATION_20261204"

METHODS = ("original_bcl", "v2_1", "v2_2", "g2")
SEEDS = (42, 43, 44)


def _run_cmd(cmd: List[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            logf.write(line)
            logf.flush()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)} (see {log_path})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential CIFAR-10N-LT P2 runner.")
    parser.add_argument("--phase", choices=("smokes", "formal", "all"), default="all")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--stage1-data-root", type=Path, default=DEFAULT_STAGE1_ROOT)
    parser.add_argument("--val-root", type=Path, default=DEFAULT_VAL_ROOT)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    smokes_root = args.val_root / "cifar10n_lt_smokes"
    runs_root = args.val_root / "cifar10n_lt_runs"

    if args.phase in ("smokes", "all"):
        for seed in args.seeds:
            seed_shas = {}
            for method in args.methods:
                smoke_out = smokes_root / f"{method}_seed{seed}"
                receipt = smoke_out / "smoke_receipt.json"
                if receipt.is_file():
                    data = json.loads(receipt.read_text(encoding="utf-8"))
                    if data.get("passed") is not True:
                        raise RuntimeError(f"Existing failed smoke receipt found: {receipt}")
                    print(f"[SMOKE SKIP] Using verified receipt: {receipt}", flush=True)
                else:
                    cmd = [
                        sys.executable,
                        "-u",
                        "-B",
                        "-m",
                        "BCL_LTN.train_cifar10n_lt",
                        "--method",
                        method,
                        "--seed",
                        str(seed),
                        "--output",
                        str(smoke_out),
                        "--data-root",
                        str(args.data_root),
                        "--stage1-data-root",
                        str(args.stage1_data_root),
                        "--device",
                        args.device,
                        "--smoke-only",
                    ]
                    _run_cmd(cmd, smokes_root / f"{method}_seed{seed}.log")
                    data = json.loads(receipt.read_text(encoding="utf-8"))
                seed_shas[method] = data["init_state_sha256"]
            if len(set(seed_shas.values())) != 1:
                raise RuntimeError(f"Init SHA256 mismatch across methods for seed {seed}: {seed_shas}")
            print(f"[SMOKE VERIFIED] Seed {seed} shared init SHA256={next(iter(seed_shas.values()))}", flush=True)

    if args.phase in ("formal", "all"):
        for seed in args.seeds:
            for method in args.methods:
                smoke_receipt = smokes_root / f"{method}_seed{seed}" / "smoke_receipt.json"
                if not smoke_receipt.is_file():
                    raise FileNotFoundError(f"Missing passed smoke receipt before formal run: {smoke_receipt}")
                run_out = runs_root / f"{method}_seed{seed}"
                summary_path = run_out / "run_summary.json"
                if summary_path.is_file():
                    print(f"[FORMAL SKIP] Completed run already exists: {summary_path}", flush=True)
                    continue
                if run_out.exists():
                    raise FileExistsError(f"Incomplete run directory blocks restart cleanly: {run_out}")
                cmd = [
                    sys.executable,
                    "-u",
                    "-B",
                    "-m",
                    "BCL_LTN.train_cifar10n_lt",
                    "--method",
                    method,
                    "--seed",
                    str(seed),
                    "--output",
                    str(run_out),
                    "--data-root",
                    str(args.data_root),
                    "--stage1-data-root",
                    str(args.stage1_data_root),
                    "--device",
                    args.device,
                    "--smoke-report",
                    str(smoke_receipt),
                ]
                _run_cmd(cmd, runs_root / f"{method}_seed{seed}.log")


if __name__ == "__main__":
    main()
