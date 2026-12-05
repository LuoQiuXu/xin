"""Offline class-level DaSC and NTC-BCL v2.2 attribution from six frozen archives."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import hashlib
from importlib.metadata import version
import io
from itertools import groupby
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

SEEDS = (42, 43, 44)
CLASS_IDS = tuple(range(100))
GROUPS = {"Many": 35, "Medium": 35, "Few": 30}
TRAIN_SIZE = 10_847
HEADLINE_TOLERANCE_PP = Decimal("0.02")

DASC_ARCHIVE = "BCL_LTN/outputs/G2_EXTERNAL_VALIDATION_20261204"
BCL_ARCHIVE = "BCL_LTN/outputs/NTC_BCL_V22_PAIRED_3SEED_20261202"
INPUT_PATHS = {
    "dasc_report": f"{DASC_ARCHIVE}/DaSC_CIFAR100N_IF100_3SEED_REPORT.md",
    "dasc_alignment": f"{DASC_ARCHIVE}/DASC_PAPER_ALIGNMENT_IMPLEMENTATION_REPORT.md",
    "bcl_classes": f"{BCL_ARCHIVE}/per_class_diagnostics_3seed.csv",
    "bcl_gate": f"{BCL_ARCHIVE}/v22_phase1_per_class_gate_quality.csv",
    "bcl_report": f"{BCL_ARCHIVE}/NTC_BCL_V22_3SEED_CONFIRMATION_REPORT.md",
    "bcl_gate_report": f"{BCL_ARCHIVE}/V22_GATE_FAILURE_ATTRIBUTION_REPORT.md",
}

DASC_HEADER = (
    "类别 ID", "类别组", "固定 clean TRAIN 数量", "观测 TRAIN 标签数量",
    "Seed 42", "Seed 43", "Seed 44",
)
COMMON_FIELDS = ("seed", "class_id", "group", "clean_kept_count", "noisy_obs_count")
BCL_FIELDS = COMMON_FIELDS + ("clean_count", "noisy_out_count", "v21_test_ema", "v22_test_ema")
GATE_FEATURES = ("ep160_obs_agree", "ep160_obs_stable_160_180", "ep160_obs_mean_beta", "anchor_support_ep160")
BCL_GAIN = "v22_minus_v21_test_ema"
GATE_FIELDS = COMMON_FIELDS + ("obs_count", BCL_GAIN) + GATE_FEATURES
BCL_DIFF = "delta_dasc_minus_bcl_v22"
SUPPORT_FEATURES = (
    "clean_kept_count", "clean_retention_rate", "noise_inflow_fraction", "noise_outflow_fraction", "net_count_shift",
)
DASC_STABLE, BCL_STABLE, MIXED = "DASC_STABLE_WIN", "BCL_STABLE_WIN", "MIXED_OR_TIE"
CROSS_GROUPS = (
    "BCL_WIN_V22_IMPROVED", "BCL_WIN_V22_NOT_IMPROVED", "DASC_WIN_V22_IMPROVED", "OTHER_OR_MIXED",
)
REPORT = "DASC_BCL_CLASSWISE_ATTRIBUTION_REPORT.md"
NO_RAW_TEST = "未打开原始官方 TEST 数据文件或图像，仅读取归档 TEST 指标表。"


class ValidationError(ValueError):
    """Incompatible archived inputs, with structured evidence when available."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details


def git_read(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)
    if result.returncode:
        raise ValidationError(f"Git archive read failed for {' '.join(args)}: {result.stderr.decode('utf-8', 'replace').strip()}")
    return result.stdout


def load_archives(root, validation):
    """Read immutable Git blobs, restricted to the six explicit archive paths."""
    commit = git_read(root, "rev-parse", "--verify", "HEAD").decode("ascii").strip()
    validation["input_commit"] = commit
    texts = {}
    for role, path in INPUT_PATHS.items():
        blob_id = git_read(root, "rev-parse", "--verify", f"{commit}:{path}").decode("ascii").strip()
        contents = read_archive_blob(root, commit, path)
        validation["inputs"][role] = {
            "path": path, "git_blob": blob_id, "sha256": hashlib.sha256(contents).hexdigest(),
        }
        try:
            texts[role] = contents.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValidationError(f"{path} is not a valid UTF-8 text archive") from exc
    return texts


def read_archive_blob(root, commit, path):
    if path not in INPUT_PATHS.values():
        raise ValidationError(f"Path is outside the approved archive list: {path}")
    return git_read(root, "cat-file", "blob", f"{commit}:{path}")


def number(value, label, *, optional=False):
    token = value.strip()
    if optional and token.casefold() in ("", "na", "n/a", "nan", "null"):
        return None
    try:
        parsed = Decimal(token)
    except InvalidOperation as exc:
        raise ValidationError(f"Invalid number for {label}: {value!r}") from exc
    if not parsed.is_finite():
        if optional:
            return None
        raise ValidationError(f"Nonfinite value for {label}: {value!r}")
    return parsed


def positive_count(value, label, *, allow_zero=False):
    if not re.fullmatch(r"\d+", value.strip()):
        raise ValidationError(f"Invalid integer for {label}: {value!r}")
    count = int(value)
    if not allow_zero and count == 0:
        raise ValidationError(f"Zero count for {label}")
    return count


def accuracy(value, label):
    score = number(value.strip().removesuffix("%"), label)
    if not 0 <= score <= 100:
        raise ValidationError(f"Percentage out of range for {label}: {value!r}")
    return score


def parse_markdown_table(document, heading, expected_header):
    """Find the table by section heading and header, without parsing neighboring tables."""
    lines = document.splitlines()
    starts = [index for index, line in enumerate(lines) if line.strip() == heading]
    if len(starts) != 1:
        raise ValidationError(f"Expected one Markdown section {heading!r}, found {len(starts)}")
    level = len(heading.partition(" ")[0])
    section = []
    for line in lines[starts[0] + 1:]:
        match = re.match(r"^(#{1,6})\s", line)
        if match and len(match[1]) <= level:
            break
        section.append(line.strip())

    def cells(line):
        return tuple(value.strip() for value in line[1:-1].split("|"))

    starts = [
        index for index, line in enumerate(section)
        if line.startswith("|") and line.endswith("|") and cells(line)[:len(expected_header)] == expected_header
    ]
    if len(starts) != 1:
        raise ValidationError(f"Expected one matching table in {heading!r}, found {len(starts)}")
    index = starts[0]
    width = len(cells(section[index]))
    if index + 1 == len(section):
        raise ValidationError(f"Missing table separator in {heading!r}")
    separator = cells(section[index + 1])
    if len(separator) != width or any(not re.fullmatch(r":?-{2,}:?", field) for field in separator):
        raise ValidationError(f"Invalid table separator in {heading!r}")
    rows = []
    for line in section[index + 2:]:
        if not line.startswith("|"):
            break
        if not line.endswith("|") or len(cells(line)) != width:
            raise ValidationError(f"Malformed table row in {heading!r}: {line}")
        rows.append(cells(line))
    return rows


def parse_dasc_classes(document):
    result = {}
    for row in parse_markdown_table(document, "## 逐类准确率", DASC_HEADER):
        if len(row) != len(DASC_HEADER):
            raise ValidationError(f"Unexpected extra columns in DaSC class row {row[0]}")
        class_id = positive_count(row[0], "DaSC class_id", allow_zero=True)
        if class_id in result:
            raise ValidationError(f"Duplicate DaSC class_id {class_id}")
        if row[1] not in GROUPS:
            raise ValidationError(f"Unknown DaSC group for class {class_id}: {row[1]}")
        scores = {seed: accuracy(value, f"DaSC seed={seed}, class={class_id}") for seed, value in zip(SEEDS, row[4:])}
        if any(value != value.to_integral_value() for value in scores.values()):
            raise ValidationError(f"DaSC class {class_id} accuracy is inconsistent with 100 TEST images per class")
        result[class_id] = {
            "group": row[1], "clean_count": positive_count(row[2], f"DaSC clean_count, class={class_id}"),
            "obs_count": positive_count(row[3], f"DaSC obs_count, class={class_id}"), "scores": scores,
        }
    if set(result) != set(CLASS_IDS):
        raise ValidationError("DaSC class_id coverage is not 0–99", coverage(set(result), set(CLASS_IDS)))
    return result


def coverage(actual, expected):
    return {"rows": len(actual), "missing": sorted(expected - actual), "unexpected": sorted(actual - expected)}


def parse_bcl_classes(document, role):
    fields = BCL_FIELDS if role == "bcl_classes" else GATE_FIELDS
    reader = csv.DictReader(io.StringIO(document, newline=""), strict=True)
    columns = reader.fieldnames or []
    missing = [field for field in fields if field not in columns]
    if len(set(columns)) != len(columns) or missing:
        raise ValidationError(f"Invalid {role} CSV header", {"missing_columns": missing, "columns": columns})
    result = {}
    try:
        for raw in reader:
            if None in raw or None in raw.values():
                raise ValidationError(f"Malformed {role} CSV row {reader.line_num}")
            key = (positive_count(raw["seed"], f"{role} seed"), positive_count(raw["class_id"], f"{role} class_id", allow_zero=True))
            if key in result:
                raise ValidationError(f"Duplicate {role} seed/class key {key}, row {reader.line_num}")
            group = raw["group"].strip()
            if group not in GROUPS:
                raise ValidationError(f"Unknown {role} group for {key}: {group}")
            row = {"group": group}
            for field in fields[3:]:
                label = f"{role} {key} {field}"
                if field in GATE_FEATURES:
                    row[field] = number(raw[field], label, optional=True)
                elif field in ("v21_test_ema", "v22_test_ema"):
                    row[field] = accuracy(raw[field], label)
                elif field == BCL_GAIN:
                    row[field] = number(raw[field], label)
                else:
                    row[field] = positive_count(raw[field], label, allow_zero=field not in ("clean_count", "obs_count"))
            result[key] = row
    except csv.Error as exc:
        raise ValidationError(f"Invalid {role} CSV at row {reader.line_num}: {exc}") from exc
    expected = {(seed, class_id) for seed in SEEDS for class_id in CLASS_IDS}
    if set(result) != expected:
        raise ValidationError(f"Invalid {role} seed/class coverage", coverage(set(result), expected))
    return result


def pair_seed_classes(dasc, bcl, gate, validation):
    group_counts = dict(Counter(record["group"] for record in dasc.values()))
    validation["group_counts"] = group_counts
    if group_counts != GROUPS:
        raise ValidationError("DaSC class group counts must be 35/35/30", group_counts)
    clean_total = sum(record["clean_count"] for record in dasc.values())
    observed_total = sum(record["obs_count"] for record in dasc.values())
    validation["train_totals"] = {"clean": clean_total, "observed": observed_total}
    if clean_total != TRAIN_SIZE or observed_total != TRAIN_SIZE:
        raise ValidationError("TRAIN count totals do not match the frozen subset", validation["train_totals"])

    checks = validation["checks"]
    issues, paired = [], []
    for seed, class_id in sorted(bcl):
        bcl_row, gate_row, dasc_row = bcl[seed, class_id], gate[seed, class_id], dasc[class_id]
        clean, obs = dasc_row["clean_count"], dasc_row["obs_count"]
        kept, inflow, outflow = (bcl_row[field] for field in ("clean_kept_count", "noisy_obs_count", "noisy_out_count"))
        internal_gain = bcl_row["v22_test_ema"] - bcl_row["v21_test_ema"]
        comparisons = {
            "clean_count_across_methods": (clean, bcl_row["clean_count"]),
            "obs_count_across_methods": (obs, gate_row["obs_count"]),
            "clean_count_identity": (clean, kept + outflow),
            "obs_count_identity": (obs, kept + inflow),
            "dasc_bcl_group": (dasc_row["group"], bcl_row["group"]),
            "gate_bcl_group": (gate_row["group"], bcl_row["group"]),
            "clean_kept_across_csvs": (kept, gate_row["clean_kept_count"]),
            "noisy_obs_across_csvs": (inflow, gate_row["noisy_obs_count"]),
            "v22_minus_v21_same_key": (internal_gain, gate_row[BCL_GAIN]),
        }
        for field in ("group", "clean_count", "clean_kept_count", "noisy_obs_count", "noisy_out_count"):
            comparisons[f"seed_invariant_bcl_{field}"] = (bcl[SEEDS[0], class_id][field], bcl_row[field])
        comparisons["seed_invariant_gate_obs_count"] = (gate[SEEDS[0], class_id]["obs_count"], gate_row["obs_count"])
        for check, (expected, actual) in comparisons.items():
            checks[check] = checks.get(check, True) and expected == actual
            if expected != actual:
                issues.append({"check": check, "seed": seed, "class_id": class_id,
                               "first": serializable(expected), "second": serializable(actual)})
        paired.append({
            "seed": seed, "class_id": class_id, "group": dasc_row["group"],
            "clean_count": clean, "obs_count": obs, "clean_kept_count": kept,
            "noisy_obs_count": inflow, "noisy_out_count": outflow,
            "dasc_accuracy": dasc_row["scores"][seed], "v22_test_ema": bcl_row["v22_test_ema"],
            BCL_DIFF: dasc_row["scores"][seed] - bcl_row["v22_test_ema"],
            "v21_test_ema": bcl_row["v21_test_ema"], BCL_GAIN: internal_gain,
            **{name: gate_row[name] for name in GATE_FEATURES},
        })
    if issues:
        raise ValidationError("Archived counts, groups, or BCL internal differences disagree", issues)
    return paired


def serializable(value):
    return str(value) if isinstance(value, Decimal) else value


def stats(values):
    return statistics.mean(values), statistics.stdev(values)


def sign_counts(values):
    return sum(value > 0 for value in values), sum(value < 0 for value in values), sum(value == 0 for value in values)


def stability(deltas):
    wins, losses, _ = sign_counts(deltas)
    return DASC_STABLE if wins == len(SEEDS) else BCL_STABLE if losses == len(SEEDS) else MIXED


def average_gate(values):
    if any(value is None for value in values):
        return None
    return statistics.mean(values)


def summarize_classes(paired):
    by_key = {(row["seed"], row["class_id"]): row for row in paired}
    result = []
    for class_id in CLASS_IDS:
        rows = [by_key[seed, class_id] for seed in SEEDS]
        first = rows[0]
        d_scores = [row["dasc_accuracy"] for row in rows]
        b_scores = [row["v22_test_ema"] for row in rows]
        deltas = [row[BCL_DIFF] for row in rows]
        da_mean, da_sd = stats(d_scores)
        bc_mean, bc_sd = stats(b_scores)
        delta_mean, delta_sd = stats(deltas)
        wins, losses, ties = sign_counts(deltas)
        clean, obs, kept = first["clean_count"], first["obs_count"], first["clean_kept_count"]
        record = {
            "rank": 0, "class_id": class_id, "group": first["group"],
            "clean_count": clean, "obs_count": obs, "clean_kept_count": kept,
            "noisy_obs_count": first["noisy_obs_count"], "noisy_out_count": first["noisy_out_count"],
            "clean_retention_rate": kept / clean,
            "noise_inflow_fraction": first["noisy_obs_count"] / obs,
            "noise_outflow_fraction": first["noisy_out_count"] / clean,
            "net_count_shift": (obs - clean) / clean,
            **{f"dasc_seed{seed}": value for seed, value in zip(SEEDS, d_scores)},
            "dasc_mean": da_mean, "dasc_sample_sd": da_sd,
            **{f"bcl_v22_seed{seed}": value for seed, value in zip(SEEDS, b_scores)},
            "bcl_v22_mean": bc_mean, "bcl_v22_sample_sd": bc_sd,
            **{f"delta_seed{seed}": value for seed, value in zip(SEEDS, deltas)},
            "delta_mean": delta_mean, "delta_sample_sd": delta_sd, "delta_median": statistics.median(deltas),
            "dasc_wins": wins, "bcl_wins": losses, "ties": ties, "direction_stability": stability(deltas),
            BCL_GAIN: statistics.mean(row[BCL_GAIN] for row in rows),
            **{field: average_gate([row[field] for row in rows]) for field in GATE_FEATURES},
        }
        result.append(record)
    for rank, record in enumerate(sorted(result, key=lambda record: (-record["delta_mean"], record["class_id"])), 1):
        record["rank"] = rank
    return sorted(result, key=lambda record: record["rank"])


def summarize_groups(paired, class_summary):
    results = []
    for label in ("Overall", *GROUPS):
        group_rows = [row for row in paired if label == "Overall" or row["group"] == label]
        group_classes = [row for row in class_summary if label == "Overall" or row["group"] == label]
        counts = Counter(row["direction_stability"] for row in group_classes)
        group_metrics = []
        for seed in SEEDS:
            seed_rows = [row for row in group_rows if row["seed"] == seed]
            deltas = [row[BCL_DIFF] for row in seed_rows]
            wins, losses, ties = sign_counts(deltas)
            group_metrics.append({
                "group": label, "row_type": "seed", "seed": seed, "class_count": len(seed_rows),
                "dasc_accuracy": statistics.mean(row["dasc_accuracy"] for row in seed_rows),
                "bcl_v22_accuracy": statistics.mean(row["v22_test_ema"] for row in seed_rows),
                "delta_pp": statistics.mean(deltas), "dasc_sample_sd": None, "bcl_v22_sample_sd": None,
                "delta_sample_sd_pp": None, "paired_dasc_wins": wins, "paired_bcl_wins": losses, "paired_ties": ties,
                "dasc_stable_classes": None, "bcl_stable_classes": None, "mixed_or_tie_classes": None,
            })
        da_mean, da_sd = stats([row["dasc_accuracy"] for row in group_metrics])
        bc_mean, bc_sd = stats([row["bcl_v22_accuracy"] for row in group_metrics])
        delta_mean, delta_sd = stats([row["delta_pp"] for row in group_metrics])
        results.extend(group_metrics)
        results.append({
            "group": label, "row_type": "three_seed_summary", "seed": None, "class_count": len(group_classes),
            "dasc_accuracy": da_mean, "bcl_v22_accuracy": bc_mean, "delta_pp": delta_mean,
            "dasc_sample_sd": da_sd, "bcl_v22_sample_sd": bc_sd, "delta_sample_sd_pp": delta_sd,
            **{key: sum(row[key] for row in group_metrics) for key in ("paired_dasc_wins", "paired_bcl_wins", "paired_ties")},
            "dasc_stable_classes": counts[DASC_STABLE], "bcl_stable_classes": counts[BCL_STABLE], "mixed_or_tie_classes": counts[MIXED],
        })
    return results


def headline_values(dasc_text, bcl_text):
    groups = ("Overall", *GROUPS)
    dasc_table = parse_markdown_table(dasc_text, "## 末轮 TEST 结果", ("Seed", *groups))
    bcl_table = parse_markdown_table(
        bcl_text, "## 1. Core Decision Table (EMA Teacher, Seeds 42 / 43 / 44)",
        ("核心指标", *(f"Seed {seed}" for seed in SEEDS), "v2.2 均值 ± 标准差"),
    )
    if tuple(row[0] for row in dasc_table) != ("42", "43", "44", "**均值 ± 样本标准差**"):
        raise ValidationError("Unexpected seed rows in DaSC headline")
    bcl_by_group = {row[0]: row for row in bcl_table if row[0] in groups}
    if len(bcl_by_group) != len(groups) or sum(row[0] in groups for row in bcl_table) != len(groups):
        raise ValidationError("Missing or duplicate group rows in BCL headline")
    result = {}
    for index, group in enumerate(groups, 1):
        bcl_row = bcl_by_group[group]
        for seed_index, seed in enumerate(SEEDS):
            result["dasc", group, str(seed)] = accuracy(dasc_table[seed_index][index], f"DaSC headline {group}/{seed}")
            result["bcl", group, str(seed)] = accuracy(bcl_row[seed_index + 1], f"BCL headline {group}/{seed}")
        for method, cell in (("dasc", dasc_table[-1][index]), ("bcl", bcl_row[4])):
            values = cell.split("±")
            if len(values) != 2:
                raise ValidationError(f"Invalid mean ± sample SD in {method} headline for {group}: {cell}")
            for stat, value in zip(("mean", "sample_sd"), values):
                result[method, group, stat] = accuracy(value, f"{method} headline {group}/{stat}")
    return result


def validate_headlines(groups, texts, validation):
    archived = headline_values(texts["dasc_report"], texts["bcl_report"])
    checks = []
    for row in groups:
        for method, prefix in (("dasc", "dasc"), ("bcl", "bcl_v22")):
            metrics = {str(row["seed"]): row[f"{prefix}_accuracy"]} if row["seed"] is not None else {
                "mean": row[f"{prefix}_accuracy"], "sample_sd": row[f"{prefix}_sample_sd"],
            }
            for metric, result in metrics.items():
                reported = archived[method, row["group"], metric]
                error = abs(result - reported)
                checks.append({
                    "method": method, "group": row["group"], "metric": metric,
                    "archived": reported, "recomputed": result, "absolute_difference_pp": error,
                    "within_display_tolerance": error <= HEADLINE_TOLERANCE_PP,
                })
    passed = all(row["within_display_tolerance"] for row in checks)
    validation["headline_crosscheck"] = {
        "display_tolerance_pp": HEADLINE_TOLERANCE_PP, "comparisons": checks, "passed": passed,
        "maximum_absolute_difference_pp": max(row["absolute_difference_pp"] for row in checks),
    }
    if not passed:
        raise ValidationError("Recomputed group metrics exceed archived headline display tolerance",
                              [row for row in checks if not row["within_display_tolerance"]])


def midranks(values):
    ranks = [0.0] * len(values)
    ordered = sorted(range(len(values)), key=values.__getitem__)
    start = 1
    for _, tied in groupby(ordered, key=values.__getitem__):
        indices = list(tied)
        end = start + len(indices) - 1
        rank = (start + end) / 2
        for index in indices:
            ranks[index] = rank
        start = end + 1
    return ranks


def correlations(x, y, *, include_pearson=True):
    if len(x) != len(y):
        raise ValueError("Correlation inputs must have equal lengths")
    finite_pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)]
    result = {"n_classes": len(x), "n_complete": len(finite_pairs), "pearson": None, "spearman": None, "na_reason": ""}
    if len(finite_pairs) != len(x):
        result["na_reason"] = "missing_or_nonfinite_values"
    elif len(x) < 2:
        result["na_reason"] = "fewer_than_two_classes"
    elif len(set(x)) < 2:
        result["na_reason"] = "constant_feature"
    elif len(set(y)) < 2:
        result["na_reason"] = "constant_delta"
    else:
        if include_pearson:
            result["pearson"] = statistics.correlation([float(v) for v in x], [float(v) for v in y])
        result["spearman"] = statistics.correlation(midranks(x), midranks(y))
    return result


def by_scope(classes, scope):
    return classes if scope in ("All_100", "Overall") else [row for row in classes if row["group"] == scope.split("_")[0]]


def feature_correlations(classes, scopes, features, *, include_pearson=True):
    results = []
    for scope in scopes:
        selected = by_scope(classes, scope)
        for feature in features:
            corr = correlations([row[feature] for row in selected], [row["delta_mean"] for row in selected],
                                include_pearson=include_pearson)
            results.append({"scope": scope, "feature": feature, **corr})
    return results


def ids(rows):
    return ",".join(str(row["class_id"]) for row in sorted(rows, key=lambda row: row["class_id"]))


def mean_or_none(values):
    return statistics.mean(values) if values else None


def few_stratum(clean_kept_count):
    if clean_kept_count <= 2:
        return "<=2"
    if clean_kept_count <= 5:
        return "3–5"
    return ">=6"


def few_support_strata(few):
    results = []
    for stratum in ("<=2", "3–5", ">=6"):
        selected = [row for row in few if few_stratum(row["clean_kept_count"]) == stratum]
        results.append({
            "stratum_clean_kept_count": stratum, "n_classes": len(selected), "class_ids": ids(selected),
            **{f"mean_{key}": mean_or_none([row[key] for row in selected]) for key in
               ("clean_kept_count", "dasc_mean", "bcl_v22_mean", "delta_mean", *(f"delta_seed{seed}" for seed in SEEDS))},
        })
    return results


def few_noise_cases(few):
    def top(rows, field):
        return sorted(rows, key=lambda row: (-row[field], row["class_id"]))[:5]

    categories = {
        "HIGH_INFLOW": top(few, "noise_inflow_fraction"),
        "HIGH_OUTFLOW": top(few, "noise_outflow_fraction"),
        "LOW_SUPPORT_OBS_RAISED": [row for row in few if row["clean_kept_count"] <= 2 and row["obs_count"] > row["clean_count"]],
        "HIGH_SUPPORT_RETAINED": top([row for row in few if row["clean_kept_count"] >= 6], "clean_retention_rate"),
    }
    fields = ("class_id", "group", "clean_count", "obs_count", "noisy_obs_count", "noisy_out_count",
              *SUPPORT_FEATURES, "dasc_mean", "bcl_v22_mean", "delta_mean")
    result = []
    for row in sorted(few, key=lambda row: row["class_id"]):
        present = [name for name, members in categories.items() if row in members]
        if present:
            result.append({"case_types": "|".join(present), **{name: row[name] for name in fields}})
    return result


def gate_cross_group(delta, gain):
    if delta < 0:
        return CROSS_GROUPS[0] if gain > 0 else CROSS_GROUPS[1]
    if delta > 0 and gain > 0:
        return CROSS_GROUPS[2]
    return CROSS_GROUPS[3]


def gate_context(classes):
    correlations_rows = feature_correlations(classes, ("All_100", "Few_30"), (BCL_GAIN, *GATE_FEATURES),
                                             include_pearson=False)
    rows = [
        {"row_type": "spearman", "scope": row["scope"], "item": row["feature"],
         "n_classes": row["n_classes"], "n_complete": row["n_complete"], "spearman": row["spearman"],
         "na_reason": row["na_reason"], "n_positive_internal_gain": None, "class_ids": ""}
        for row in correlations_rows
    ]
    for scope in ("Overall", *GROUPS):
        scope_classes = by_scope(classes, scope)
        for category in CROSS_GROUPS:
            selected = [row for row in scope_classes if gate_cross_group(row["delta_mean"], row[BCL_GAIN]) == category]
            rows.append({
                "row_type": "cross_classification", "scope": scope, "item": category,
                "n_classes": len(selected), "n_complete": len(selected), "spearman": None, "na_reason": "",
                "n_positive_internal_gain": sum(row[BCL_GAIN] > 0 for row in selected), "class_ids": ids(selected),
            })
    return rows


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |" for row in rows)
    return "\n".join(lines)


def fixed(value, spec=".2f"):
    return "NA" if value is None else format(value, spec)


def source_link(role, label):
    return f"[{label}](../{'/'.join(Path(INPUT_PATHS[role]).parts[-2:])})"


def write_report(output, validation, classes, groups, support, strata, cases, gate):
    grouped = {row["group"]: row for row in groups if row["seed"] is None}
    seeds = {(row["group"], row["seed"]): row for row in groups if row["seed"] is not None}
    support_by = {(row["scope"], row["feature"]): row for row in support}
    gate_scores = [row for row in gate if row["row_type"] == "spearman"]
    gate_cross = [row for row in gate if row["row_type"] == "cross_classification"]
    gate_few = {row["item"]: row for row in gate_cross if row["scope"] == "Few"}
    bcl_win = sum(gate_few[key]["n_classes"] for key in CROSS_GROUPS[:2])
    bcl_win_improved = gate_few[CROSS_GROUPS[0]]["n_classes"]
    few_total = grouped["Few"]["class_count"]
    other_few = few_total - bcl_win
    other_improved = sum(gate_few[key]["n_positive_internal_gain"] for key in CROSS_GROUPS[2:])
    all_improved = bcl_win_improved + other_improved
    bcl_improvement_rate = bcl_win_improved / bcl_win if bcl_win else None
    other_improvement_rate = other_improved / other_few if other_few else None
    if bcl_improvement_rate is None or other_improvement_rate is None:
        concentration = "其中一个比较组为空，无法比较改善比例。"
    elif bcl_improvement_rate > other_improvement_rate:
        concentration = "BCL 相对占优的 Few 类更常出现内部改善。"
    elif bcl_improvement_rate == other_improvement_rate:
        concentration = "两组改善比例相同。"
    else:
        concentration = "在 BCL 相对占优的 Few 类中，内部改善反而较少出现。"

    def fraction(n, denominator):
        return f"{n}/{denominator} ({n / denominator:.1%})" if denominator else "NA"

    lines = [
        "# DaSC 与 NTC-BCL v2.2 类别级离线归因报告",
        "",
        "## 1. 数据核验",
        "",
        f"分析锁定提交 {validation['input_commit']} 中的六份文本归档。DaSC 逐类表有 100 行，"
        "两份 BCL 表各有 300 行。Seeds 42、43、44 各完整覆盖 0–99 类，"
        "Many、Medium、Few 分别为 35、35、30 类。固定 clean 和 observed TRAIN 总数均为 10,847。",
        "",
        "300 组 seed–class 键的分组、计数恒等式和跨 seed 不变性均通过精确校验。"
        "逐行用诊断表的 v2.2 EMA 减去 v2.1 EMA，所得差值与门控表中的归档差值逐键完全一致。"
        f"逐类重算值与两份报告的 40 项汇总交叉核验通过，最大显示差异为 "
        f"{validation['headline_crosscheck']['maximum_absolute_difference_pp']:.3f} pp，容许显示差为 0.02 pp。"
        "源文件哈希以 Git blob 原始字节为准，详见 [数据核验](data_validation.json) 和 [运行凭证](run_manifest.json)。",
        "",
        NO_RAW_TEST + " 分析仅用 CPU，原始 truth 文件、模型和训练入口的访问数均为零。",
        "",
        "## 2. 总体与分组差值",
        "",
        "Δ 为 DaSC 减 BCL v2.2 EMA，单位为百分点。分组指标先在单个 seed 内按类取宏平均，"
        "再在三个 seed 上计算均值与样本标准差（ddof=1）。",
        "",
        markdown_table(
            ("范围", "类数", "DaSC %", "BCL v2.2 %", "Δ pp", "Seed 42 Δ", "Seed 43 Δ", "Seed 44 Δ"),
            [
                (label, row["class_count"],
                 f"{row['dasc_accuracy']:.2f} ± {row['dasc_sample_sd']:.2f}",
                 f"{row['bcl_v22_accuracy']:.2f} ± {row['bcl_v22_sample_sd']:.2f}",
                 f"{row['delta_pp']:+.2f} ± {row['delta_sample_sd_pp']:.2f}",
                 *(fixed(seeds[label, seed]["delta_pp"], "+.2f") for seed in SEEDS))
                for label, row in grouped.items()
            ],
        ),
        "",
        "种子级两种方法的绝对准确率见 [分组表](group_summary.csv)。"
        "同一 seed 标签只用于描述性配对。两套方法的初始化、架构与训练过程独立。",
        "",
        "## 3. 逐类胜负与方向稳定性",
        "",
        "稳定胜出要求同一类别三个 seed 的差值都严格同号。下表右列统计 seed–class 比较，"
        "每个类最多贡献三次。逐类均值严格平局、逐 seed 平局和方向混合在明细表中可分别核对。",
        "",
        markdown_table(
            ("范围", "DaSC 稳定 / BCL 稳定 / 混合或含平局", "DaSC 胜 / BCL 胜 / 平局（seed–class）"),
            [
                (label, " / ".join(str(row[key]) for key in ("dasc_stable_classes", "bcl_stable_classes", "mixed_or_tie_classes")),
                 " / ".join(str(row[key]) for key in ("paired_dasc_wins", "paired_bcl_wins", "paired_ties")))
                for label, row in grouped.items()
            ],
        ),
        "",
    ]
    for status, label in ((DASC_STABLE, "DaSC 稳定胜出"), (BCL_STABLE, "BCL v2.2 稳定胜出"), (MIXED, "混合方向或含平局")):
        selected = [row for row in classes if row["direction_stability"] == status]
        lines.append(f"- **{label}（{len(selected)} 类）** " + (ids(selected).replace(",", "、") or "无"))
    most_dasc, most_bcl = classes[0], classes[-1]
    lines += [
        "",
        f"排序两端为类 {most_dasc['class_id']}（{most_dasc['delta_mean']:+.2f} pp）和"
        f"类 {most_bcl['class_id']}（{most_bcl['delta_mean']:+.2f} pp）。"
        "全部 100 类见 [逐类排名](classwise_summary.csv)，300 条对照见 [种子–类别明细](seed_class_paired_results.csv)。",
        "",
        "![100 类的 DaSC 减 BCL v2.2 准确率差排序](plots/classwise_delta_rank.png)",
        "",
        "## 4. 干净监督支撑与噪声流向",
        "",
        "以下是事后 Oracle 类别级变量。保留率为正确保留数除以原始 clean 数，"
        "流入占比为错标流入数除以 observed 数，流出占比为错标流出数除以原始 clean 数，"
        "相对净计数变化为 observed 减 clean 后除以 clean 数。所有相关均以类为单位。",
        "",
        markdown_table(
            ("范围", "变量", "n", "Spearman ρ", "Pearson r", "NA 原因"),
            [(row["scope"], row["feature"], row["n_classes"], fixed(row["spearman"], "+.3f"),
              fixed(row["pearson"], "+.3f"), row["na_reason"] or "—") for row in support],
        ),
        "",
        "绝对干净支撑与原始长尾频次共变。"
        + "、".join(
            f"{scope.split('_')[0]} 的支撑数与保留率 ρ 分别为 "
            f"{fixed(support_by[scope, 'clean_kept_count']['spearman'], '+.3f')} 和 "
            f"{fixed(support_by[scope, 'clean_retention_rate']['spearman'], '+.3f')}"
            for scope in ("All_100", "Many_35", "Medium_35", "Few_30")
        )
        + "。此处应同时查看组内系数。保留率与流出占比互补，两列镜像关联共享同一计数信息。",
        "",
        "### Few 的固定支撑分层",
        "",
        "档位只由正确保留数量决定。每档中每类等权，分档用于描述，统计完整见 [Few 支撑分层](few_support_strata.csv)。",
        "",
        markdown_table(
            ("正确保留数", "N", "Class ID", "平均保留数", "DaSC %", "BCL v2.2 %", "Δ pp", "Seed 42 Δ", "Seed 43 Δ", "Seed 44 Δ"),
            [(row["stratum_clean_kept_count"], row["n_classes"], row["class_ids"] or "—",
              fixed(row["mean_clean_kept_count"]), fixed(row["mean_dasc_mean"]), fixed(row["mean_bcl_v22_mean"]),
              fixed(row["mean_delta_mean"], "+.2f"), *(fixed(row[f"mean_delta_seed{seed}"], "+.2f") for seed in SEEDS))
             for row in strata],
        ),
        "",
        "![Few 类干净保留数与准确率差](plots/few_delta_vs_clean_kept.png)",
        "",
        "### Few 的噪声流向案例",
        "",
        "高流入与高流出各取相应比例最高的五类。低支撑标签膨胀包括所有保留数 ≤2 且 observed > clean 的类。"
        "高支撑保留在保留数 ≥6 的类中取保留率最高的五类。并列按 class ID 排列。"
        "同一类可命中多个条件，案例选取只用计数和比例。完整比率见 [Few 案例表](few_noise_flow_cases.csv)。",
        "",
        markdown_table(
            ("类", "案例类型", "Clean", "保留", "流入", "流出", "Observed", "DaSC %", "BCL v2.2 %", "Δ pp"),
            [(row["class_id"], row["case_types"].replace("|", "、"), row["clean_count"], row["clean_kept_count"],
              row["noisy_obs_count"], row["noisy_out_count"], row["obs_count"], fixed(row["dasc_mean"]),
              fixed(row["bcl_v22_mean"]), fixed(row["delta_mean"], "+.2f")) for row in cases],
        ),
        "",
        "![Few 类噪声流入和流出占比与准确率差](plots/few_delta_vs_noise_flow.png)",
        "",
        "## 5. 有限门控背景",
        "",
        "先对每个类别的门控字段取三 seed 均值，再计算 Spearman ρ。"
        "v2.2−v2.1 是 BCL EMA 的内部版本差值，跨系统差仍为 DaSC−v2.2。"
        "其余四项来自归档的第 160 轮观测标签分组统计，包括一致性、160 到 180 轮稳定性、平均 β 和 anchor support。"
        f" {source_link('bcl_gate_report', '既有门控字段背景')}",
        "",
        markdown_table(
            ("范围", "变量", "n", "完整 n", "Spearman ρ", "NA 原因"),
            [(row["scope"], row["item"], row["n_classes"], row["n_complete"], fixed(row["spearman"], "+.3f"),
              row["na_reason"] or "—") for row in gate_scores],
        ),
        "",
        "按每类三 seed 平均值判断两条差值的正负。正的内部差值表示 v2.2 相比 v2.1 改善。",
        "",
        markdown_table(
            ("范围", "BCL 优且内部改善", "BCL 优且内部未改善", "DaSC 优且 BCL 内部改善", "其他或混合"),
            [(scope, *(next(row["n_classes"] for row in gate_cross if row["scope"] == scope and row["item"] == category)
                       for category in CROSS_GROUPS)) for scope in grouped],
        ),
        "",
        f"Few 中有 {all_improved}/{few_total} 类出现 BCL 内部改善。"
        f"在 BCL 平均高于 DaSC 的 Few 类中，改善比例为 {fraction(bcl_win_improved, bcl_win)}。"
        f"其余 Few 类的改善比例为 {fraction(other_improved, other_few)}。"
        + concentration
        + "两条差值都含有 v2.2，且符号相反，因此相关系数还含有共享项的数学关联。"
        "交叉分类只描述共同出现的结果。完整 class ID 见 [门控背景表](gate_context_summary.csv)。",
        "",
        "## 6. 结论与局限",
        "",
        f"**直接对照。** DaSC−BCL v2.2 的 Overall、Many、Medium、Few 宏平均差分别为 "
        f"{'、'.join(f'{grouped[label]['delta_pp']:+.2f}' for label in grouped)} pp。"
        f"Few 中 DaSC 和 BCL 分别稳定胜出 {grouped['Few']['dasc_stable_classes']} 和 "
        f"{grouped['Few']['bcl_stable_classes']} 类。"
        "分组差异应与三个 seed 的方向以及完整逐类胜负一起解读。",
        "",
        "**事后关联。** Few 的干净保留数、保留率、噪声流入占比与差值的 Spearman ρ 分别为 "
        + "、".join(fixed(support_by["Few_30", field]["spearman"], "+.3f") for field in
                   ("clean_kept_count", "clean_retention_rate", "noise_inflow_fraction"))
        + "。"
        "对绝对支撑与保留率给出不同方向的范围，以及系数接近零的范围，当前数据不支持将相应变量解释为稳定的跨系统差异来源。"
        "这些 clean-label audit 导出的事后计数在训练时不可用。",
        "",
        "**比较边界。** DaSC 使用两套 PreAct ResNet-18，共 100 Epoch，"
        "BCL v2.2 使用不同的结构与训练协议，此处取其 EMA Teacher。"
        "这是两种完整方案在三个同标签 seed 上的系统级对照，独立重复的尺度为三个 seed。"
        "逐类相关和分层用于解释观察到的差异，现有证据不足以判断任何门控或 DaSC 模块的因果贡献，"
        "也无法预估合并两种方法后的收益。"
        f" {source_link('dasc_alignment', 'DaSC 对齐说明')} · {source_link('bcl_report', 'BCL 确认报告')}",
    ]
    (output / REPORT).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(output, classes, few):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    directory = output / "plots"
    directory.mkdir()
    colors = {"Many": "#236c92", "Medium": "#9c5f11", "Few": "#775597"}
    delta_label = "DaSC minus NTC-BCL v2.2 (pp)"
    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    for group in GROUPS:
        selected = [row for row in classes if row["group"] == group]
        ax.scatter([row["rank"] for row in selected], [float(row["delta_mean"]) for row in selected],
                   s=23, color=colors[group], label=group)
    ax.axhline(0, color="#6b7280", lw=0.9)
    ax.set(xlabel="Class rank by three-seed mean difference", ylabel=delta_label, xlim=(0, 101))
    ax.set_xticks([1, 20, 40, 60, 80, 100])
    ax.legend(frameon=False)
    fig.savefig(directory / "classwise_delta_rank.png", dpi=160)
    plt.close(fig)

    def scatter(axis, field, x_label, multiplier=1):
        axis.scatter([row[field] * multiplier for row in few], [float(row["delta_mean"]) for row in few],
                     s=33, facecolors=colors["Few"], edgecolors="white", linewidths=0.5)
        axis.axhline(0, color="#6b7280", lw=0.9)
        axis.set_xlabel(x_label)

    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    scatter(ax, "clean_kept_count", "Correctly retained clean TRAIN labels (count)")
    ax.set_ylabel(delta_label)
    ax.set_title("Few (30 classes)")
    fig.savefig(directory / "few_delta_vs_clean_kept.png", dpi=160)
    plt.close(fig)

    fig, (inflow, outflow) = plt.subplots(1, 2, figsize=(9.7, 4.2), sharey=True, layout="constrained")
    scatter(inflow, "noise_inflow_fraction", "Mislabeled inflow / observed TRAIN (%)", 100)
    scatter(outflow, "noise_outflow_fraction", "Mislabeled outflow / clean TRAIN (%)", 100)
    inflow.set_ylabel(delta_label)
    fig.suptitle("Few (30 classes)")
    fig.savefig(directory / "few_delta_vs_noise_flow.png", dpi=160)
    plt.close(fig)


def write_json(path, record):
    path.write_text(json.dumps(record, default=serializable, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(output, validation, argv):
    items = [
        {"path": path.relative_to(output).as_posix(), "bytes": path.stat().st_size,
         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(output.rglob("*")) if path.is_file()
    ]
    write_json(output / "run_manifest.json", {
        "status": "completed",
        "analysis_argv": argv,
        "python": sys.version,
        "dependencies": {package: version(package) for package in ("matplotlib", "numpy")},
        "matplotlib_backend": "Agg",
        "source_git_commit": validation["input_commit"],
        "input_digest_basis": "raw bytes of committed Git blobs",
        "inputs": validation["inputs"],
        "outputs": items,
        "manifest_self_hash": "excluded because a file cannot include its own stable digest",
        "device": "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_initialized": False,
        "gpu_used": False,
        "model_or_checkpoint_loaded": False,
        "training_or_evaluation_invoked": False,
        "raw_official_test_open_count": 0,
        "truth_open_count": 0,
        "raw_official_test_access_statement": NO_RAW_TEST,
    })


def run(root, output, argv):
    output.mkdir(parents=True, exist_ok=False)
    validation = {"status": "started", "inputs": {}, "checks": {}, "coverage": {}}
    try:
        texts = load_archives(root, validation)
        dasc = parse_dasc_classes(texts["dasc_report"])
        validation["coverage"]["dasc_report"] = {"rows": len(dasc), "unique_keys": True, "class_ids": list(CLASS_IDS)}
        bcl_tables = {}
        for role in ("bcl_classes", "bcl_gate"):
            bcl_tables[role] = parse_bcl_classes(texts[role], role)
            validation["coverage"][role] = {
                "rows": len(bcl_tables[role]), "unique_keys": True,
                "by_seed": {seed: sorted(class_id for other, class_id in bcl_tables[role] if other == seed) for seed in SEEDS},
            }
        paired = pair_seed_classes(dasc, bcl_tables["bcl_classes"], bcl_tables["bcl_gate"], validation)
        classes = summarize_classes(paired)
        groups = summarize_groups(paired, classes)
        validate_headlines(groups, texts, validation)
    except (ValidationError, csv.Error) as exc:
        validation.update(status="blocked", error=str(exc), details=getattr(exc, "details", None))
        write_json(output / "data_validation.json", validation)
        (output / "DATA_VALIDATION_BLOCKER.md").write_text(
            f"# 类别级归因已停止\n\n归档校验失败。{exc}\n\n[结构化校验结果](data_validation.json)\n", encoding="utf-8"
        )
        raise ValidationError(str(exc)) from exc

    validation.update(status="passed", output_rows={"paired": len(paired), "classes": len(classes)})
    write_json(output / "data_validation.json", validation)
    support = feature_correlations(classes, ("All_100", "Many_35", "Medium_35", "Few_30"), SUPPORT_FEATURES)
    few = by_scope(classes, "Few_30")
    strata = few_support_strata(few)
    cases = few_noise_cases(few)
    gate = gate_context(classes)
    for name, rows in (
        ("seed_class_paired_results.csv", paired),
        ("classwise_summary.csv", classes),
        ("group_summary.csv", groups),
        ("support_noise_correlations.csv", support),
        ("few_support_strata.csv", strata),
        ("few_noise_flow_cases.csv", cases),
        ("gate_context_summary.csv", gate),
    ):
        write_csv(output / name, rows)
    write_plots(output, classes, few)
    write_report(output, validation, classes, groups, support, strata, cases, gate)
    write_manifest(output, validation, argv)
    print(f"PASS: {len(paired)} paired seed-class rows / {len(classes)} classes, outputs in {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    output = root / args.output_dir
    command = list(sys.orig_argv) if argv is None else [sys.executable, str(Path(__file__).name), *argv]
    try:
        run(root, output, command)
    except (FileExistsError, ValidationError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
