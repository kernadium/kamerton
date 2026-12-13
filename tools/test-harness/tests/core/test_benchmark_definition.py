"""The benchmark definition: what benchmark v1 is made of, and the check that holds it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.definition import (
    DEFINITION,
    current_definition,
    differences,
    main,
    write_definition,
)

_ROOT = Path(__file__).resolve().parents[4]
_DECISIONS = ("GRAPH-001", "NUMERICS-001", "MEAS-001", "SCEN-001", "TOL-001", "PRNG-001")
_STATUS = "spec/canonical-reference-status.json"
_CALIBRATION = "spec/assets/tolerance/calibration.json"


def _small_tree(root: Path) -> Path:
    """A tree with every input the definition reads, and its recorded definition."""
    for decision_id in _DECISIONS:
        path = root / "spec/decisions" / f"{decision_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"decision_id": decision_id, "revision": 1}), encoding="utf-8")
    for relative in (
        "benchmarks/profiles/network-1-batch1.json",
        "benchmarks/profiles/training-network-1-batch1-adamw32.json",
        "benchmarks/plans/engine-forward-session.json",
        "benchmarks/forward-session-settings.json",
        _CALIBRATION,
    ):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text('{"batch": 1}\n', encoding="utf-8")
    status = {"suite_manifest": {"sha256": "ab" * 32}}
    (root / _STATUS).write_text(json.dumps(status), "utf-8")
    definition = current_definition(root, "v1", None)
    (root / DEFINITION).write_text(json.dumps(definition, indent=2) + "\n", encoding="utf-8")
    return root


def test_should_match_the_recorded_definition_when_the_tree_is_unchanged() -> None:
    # Given: the repository's recorded benchmark definition
    # When: it is compared with the decisions, profiles, plans and answers in the tree
    found = differences(_ROOT)
    # Then: nothing differs; a change needs a reviewed re-record or a new benchmark version
    assert found == []


@pytest.mark.parametrize(
    ("relative", "group"),
    (
        pytest.param("benchmarks/profiles/network-1-batch1.json", "network_profiles", id="profile"),
        pytest.param(
            "benchmarks/profiles/training-network-1-batch1-adamw32.json",
            "training_profiles",
            id="training-profile",
        ),
        pytest.param("benchmarks/plans/engine-forward-session.json", "timing_plans", id="plan"),
        pytest.param("spec/decisions/TOL-001.json", "decisions", id="decision"),
    ),
)
def test_should_report_the_change_when_a_defining_file_changes_under_the_same_version(
    tmp_path: Path, relative: str, group: str
) -> None:
    # Given: a small tree whose recorded definition matched it, and one defining file changed
    root = _small_tree(tmp_path)
    with (root / relative).open("a", encoding="utf-8") as handle:
        handle.write(" ")
    # When: the definition is checked
    found = differences(root)
    status = main(["--repository-root", str(root), "--check"])
    # Then: the file is reported in its group, once as recorded and once as now, and the check fails
    assert [line.split(":")[0] for line in found] == [group, group]
    assert all(relative in line or group == "decisions" for line in found)
    assert status == 1


@pytest.mark.parametrize(
    ("relative", "changed"),
    (
        pytest.param(_STATUS, json.dumps({"suite_manifest": {"sha256": "cd" * 32}}), id="suite"),
        pytest.param(_CALIBRATION, '{"batch": 2}\n', id="tolerance-calibration"),
    ),
)
def test_should_fail_the_check_on_the_stored_answers_when_their_record_changes(
    tmp_path: Path, relative: str, changed: str
) -> None:
    # Given: a small tree whose stored answers now have another suite manifest, or whose tolerance
    # calibration registry changed
    root = _small_tree(tmp_path)
    (root / relative).write_text(changed, encoding="utf-8")
    # When: the definition is checked
    found = differences(root)
    status = main(["--repository-root", str(root), "--check"])
    # Then: the stored answers are reported, and the check fails while the version stays v1
    assert [line.split(":")[0] for line in found] == ["stored_answers"]
    assert status == 1


def test_should_pass_again_when_a_change_is_re_recorded(tmp_path: Path) -> None:
    # Given: a changed plan in a small tree
    root = _small_tree(tmp_path)
    (root / "benchmarks/plans/engine-forward-session.json").write_text('{"batch": 2}\n', "utf-8")
    # When: the change is re-recorded with the published answers package's checksum
    write_definition(root, "ef" * 32)
    recorded = json.loads((root / DEFINITION).read_bytes())
    # Then: the check passes, the benchmark version is unchanged and the package is recorded
    assert differences(root) == []
    assert recorded["benchmark_version"] == "v1"
    assert recorded["stored_answers"]["package_sha256"] == "ef" * 32
