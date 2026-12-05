"""Synthetic tests for the offline archive parser and attribution statistics."""
from decimal import Decimal
import csv
import io
import json

import pytest

from BCL_LTN.analysis import dasc_bcl_classwise_attribution as audit


def markdown(header, rows):
    rows = [header, ("---",) * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def csv_text(fields, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


@pytest.fixture
def archives():
    dasc, bcl, gate = [], [], []
    for class_id in range(100):
        if class_id < 35:
            group, count, d_base, b_base = "Many", 200, 63, 60
        elif class_id < 70:
            group, count, d_base, b_base = "Medium", 96, 46, 45
        else:
            group, count, d_base, b_base = "Few", 16 + (class_id < 77), 24, 27
        dasc.append((class_id, group, count, count, d_base - 1, d_base, d_base + 1))
        for i, seed in enumerate(audit.SEEDS):
            v22 = b_base + 3 * (i - 1)
            gain = (class_id % 3) - 1
            shared = {"seed": seed, "class_id": class_id, "group": group,
                      "clean_kept_count": count - 5, "noisy_obs_count": 5}
            bcl.append({**shared, "clean_count": count, "noisy_out_count": 5, "v21_test_ema": v22 - gain, "v22_test_ema": v22})
            gate.append({**shared, "obs_count": count, audit.BCL_GAIN: gain,
                         **{field: "0.25" for field in audit.GATE_FEATURES}})
    ignored_table = markdown(audit.DASC_HEADER, [(999, "Bad", 1, 1, 0, 0, 0)])
    return {
        "dasc_report": "## Different section\n\n" + ignored_table
        + "\n\n## 逐类准确率\n\n" + markdown(audit.DASC_HEADER, dasc)
        + "\n\n## Tail section\n\n" + ignored_table,
        "bcl_classes": csv_text(audit.BCL_FIELDS, bcl),
        "bcl_gate": csv_text(audit.GATE_FIELDS, gate),
    }


@pytest.fixture
def archives_parsed(archives):
    return (audit.parse_dasc_classes(archives["dasc_report"]),
            *(audit.parse_bcl_classes(archives[role], role) for role in ("bcl_classes", "bcl_gate")))


def test_picks_the_correct_markdown_section(archives):
    classes = audit.parse_dasc_classes(archives["dasc_report"])
    assert set(classes) == set(range(100))
    assert classes[0]["scores"] == {42: 62, 43: 63, 44: 64}
    assert classes[99]["group"] == "Few"


def test_duplicate_markdown_class_is_rejected(archives):
    text = archives["dasc_report"].replace("| 99 | Few |", "| 98 | Few |")
    with pytest.raises(audit.ValidationError, match="Duplicate DaSC class_id 98"):
        audit.parse_dasc_classes(text)


@pytest.mark.parametrize("role", ("bcl_classes", "bcl_gate"))
def test_both_csvs_require_300_unique_correct_seed_class_keys(archives, role):
    lines = archives[role].splitlines()
    keys = audit.parse_bcl_classes(archives[role], role)
    assert len(keys) == 300
    assert set(keys) == {(seed, class_id) for seed in (42, 43, 44) for class_id in range(100)}
    with pytest.raises(audit.ValidationError, match="Duplicate"):
        audit.parse_bcl_classes("\n".join([*lines[:-1], lines[1]]), role)
    with pytest.raises(audit.ValidationError, match="coverage"):
        audit.parse_bcl_classes("\n".join(lines[:-1]), role)
    with pytest.raises(audit.ValidationError, match="coverage"):
        audit.parse_bcl_classes("\n".join([lines[0], lines[1].replace("42,", "45,", 1), *lines[2:]]), role)
    with pytest.raises(audit.ValidationError, match="header"):
        audit.parse_bcl_classes(archives[role].replace("clean_kept_count", "unrecognized_column", 1), role)


def test_count_identities_and_matching_seeds(archives_parsed):
    validation = {"checks": {}}
    rows = audit.pair_seed_classes(*archives_parsed, validation)
    assert len(rows) == 300
    assert validation["checks"]["clean_count_identity"]
    assert validation["checks"]["obs_count_identity"]
    assert validation["checks"]["v22_minus_v21_same_key"]
    by_seed = {row["seed"]: row for row in rows if row["class_id"] == 0}
    assert [(row["dasc_accuracy"], row["v22_test_ema"], row[audit.BCL_DIFF]) for row in by_seed.values()] == [
        (62, 57, 5), (63, 60, 3), (64, 63, 1),
    ]


@pytest.mark.parametrize("field, check", (("noisy_out_count", "clean_count_identity"), ("noisy_obs_count", "obs_count_identity")))
def test_count_identity_failure_names_the_conflict(archives_parsed, field, check):
    archives_parsed[1][43, 3][field] += 1
    with pytest.raises(audit.ValidationError) as error:
        audit.pair_seed_classes(*archives_parsed, {"checks": {}})
    assert any(item["seed"] == 43 and item["class_id"] == 3 and item["check"] == check for item in error.value.details)


def test_seed_invariance_is_required_even_when_identities_still_hold(archives_parsed):
    bcl_row, gate_row = (table[44, 7] for table in archives_parsed[1:])
    for row in (bcl_row, gate_row):
        row["clean_kept_count"] -= 1
        row["noisy_obs_count"] += 1
    bcl_row["noisy_out_count"] += 1
    with pytest.raises(audit.ValidationError) as error:
        audit.pair_seed_classes(*archives_parsed, {"checks": {}})
    assert {item["check"] for item in error.value.details} == {
        "seed_invariant_bcl_clean_kept_count", "seed_invariant_bcl_noisy_obs_count", "seed_invariant_bcl_noisy_out_count",
    }


def test_internal_gain_equality_is_exact(archives_parsed):
    archives_parsed[2][42, 0][audit.BCL_GAIN] += Decimal("0.000000001")
    with pytest.raises(audit.ValidationError) as error:
        audit.pair_seed_classes(*archives_parsed, {"checks": {}})
    assert error.value.details[0]["check"] == "v22_minus_v21_same_key"


@pytest.mark.parametrize("deltas, directions, result", [
    ([2, 3, 1], (3, 0, 0), audit.DASC_STABLE),
    ([-1, -2, -3], (0, 3, 0), audit.BCL_STABLE),
    ([-1, 0, 1], (1, 1, 1), audit.MIXED),
    ([1, 0, 1], (2, 0, 1), audit.MIXED),
])
def test_signs_and_stability(deltas, directions, result):
    assert audit.sign_counts(deltas) == directions
    assert audit.stability(deltas) == result


def test_group_mean_and_seed_sample_standard_deviation(archives_parsed):
    paired = audit.pair_seed_classes(*archives_parsed, {"checks": {}})
    classes = audit.summarize_classes(paired)
    assert len(classes) == 100
    groups = {row["group"]: row for row in audit.summarize_groups(paired, classes) if row["seed"] is None}
    for label, n, da, bc in (("Many", 35, 63, 60), ("Medium", 35, 46, 45), ("Few", 30, 24, 27),
                             ("Overall", 100, Decimal("45.35"), Decimal("44.85"))):
        row = groups[label]
        assert (row["class_count"], row["dasc_accuracy"], row["bcl_v22_accuracy"], row["delta_pp"]) == (n, da, bc, da - bc)
        assert (row["dasc_sample_sd"], row["bcl_v22_sample_sd"], row["delta_sample_sd_pp"]) == (1, 3, 2)


def test_few_support_boundary_cases_and_empty_strata():
    few = [
        {"class_id": i, "clean_kept_count": n, "dasc_mean": 5, "bcl_v22_mean": 2, "delta_mean": 3,
         **{f"delta_seed{seed}": 3 for seed in audit.SEEDS}}
        for i, n in enumerate((2, 3, 5, 6))
    ]
    full = audit.few_support_strata(few)
    assert [(row["n_classes"], row["class_ids"]) for row in full] == [(1, "0"), (2, "1,2"), (1, "3")]
    assert full[1]["mean_clean_kept_count"] == 4
    assert full[1]["mean_delta_seed44"] == 3
    empty = audit.few_support_strata(few[:1])
    assert empty[1]["n_classes"] == 0 and empty[1]["mean_delta_mean"] is None


@pytest.mark.parametrize("values, deltas, reason", [
    ([2, 2, 2], [1, 2, 3], "constant_feature"),
    ([1, 2, 3], [2, 2, 2], "constant_delta"),
    ([1, None, 3], [1, 2, 3], "missing_or_nonfinite_values"),
    ([1, float("inf"), 3], [1, 2, 3], "missing_or_nonfinite_values"),
    ([1], [2], "fewer_than_two_classes"),
])
def test_correlation_reports_na_for_undefined_cases(values, deltas, reason):
    result = audit.correlations(values, deltas)
    assert result["pearson"] is None and result["spearman"] is None
    assert result["na_reason"] == reason
    assert result["n_classes"] == len(values)
    assert result["n_complete"] == (len(values) - 1 if reason == "missing_or_nonfinite_values" else len(values))


def test_known_pearson_and_spearman_with_ties():
    assert audit.midranks([1, 3, 1, 2]) == [1.5, 4, 1.5, 3]
    result = audit.correlations([1, 2, 3, 4], [0, 1, 0, 1])
    assert result["pearson"] == pytest.approx(0.2 ** 0.5)
    assert result["spearman"] == pytest.approx(0.2 ** 0.5)


def test_crossclassification_keeps_internal_and_system_deltas_distinct():
    assert audit.gate_cross_group(-2, 3) == "BCL_WIN_V22_IMPROVED"
    assert audit.gate_cross_group(-2, 0) == "BCL_WIN_V22_NOT_IMPROVED"
    assert audit.gate_cross_group(1, 3) == "DASC_WIN_V22_IMPROVED"
    assert audit.gate_cross_group(0, 3) == "OTHER_OR_MIXED"


def test_input_allowlist_blocks_unlisted_path_before_git(monkeypatch, tmp_path):
    def forbidden_git(*_args):
        pytest.fail("Git access must follow the path allowlist")

    monkeypatch.setattr(audit, "git_read", forbidden_git)
    with pytest.raises(audit.ValidationError, match="outside the approved archive list"):
        audit.read_archive_blob(tmp_path, "HEAD", "data/test")


def test_failed_core_validation_only_writes_blocker_and_preserves_it(monkeypatch, tmp_path, archives):
    invalid = dict(archives)
    invalid["bcl_gate"] = "\n".join(invalid["bcl_gate"].splitlines()[:-1])
    monkeypatch.setattr(audit, "load_archives", lambda *_args: invalid)
    output = tmp_path / "output"
    assert audit.main(["--repo-root", str(tmp_path), "--output-dir", "output"]) == 1
    assert {path.name for path in output.iterdir()} == {"data_validation.json", "DATA_VALIDATION_BLOCKER.md"}
    receipt = json.loads((output / "data_validation.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "blocked" and receipt["coverage"]["bcl_classes"]["rows"] == 300
    assert receipt["details"]["missing"] == [[44, 99]]
    original = (output / "data_validation.json").read_bytes()
    assert audit.main(["--repo-root", str(tmp_path), "--output-dir", "output"]) == 1
    assert (output / "data_validation.json").read_bytes() == original
