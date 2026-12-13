"""Firing controls for actual current receipt and completed-command rejection boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_core.coverage_gate import CoverageError, canonical_json_bytes
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import coverage_python_core as core

from tools.quality.tests.coverage_core.coverage_core_test_support import (
    ARGV,
    SUITE,
    selected_core_record,
)


def _receipt(root: Path) -> dict[str, Any]:
    record = selected_core_record(root)
    return {
        "commands": [
            {"id": SUITE, "argv": ARGV.copy(), "observed_exit": 0, "python_coverage_core": record}
        ],
        "coverage_input_sha256": "a" * 64,
        "raw_coverage": dict(coverage_artifacts.binding_for_bytes("python", b"")),
        "status": "passed",
    }


def _load(root: Path, document: dict[str, Any]) -> tuple[object, object]:
    path = root / "receipt.json"
    path.write_bytes(canonical_json_bytes(document))
    return coverage_observations.load_execution_observations(
        path,
        "a" * 64,
        [{"id": SUITE, "argv": ARGV.copy(), "expected_exit": 0}, {"id": "verify"}],
        b"",
        coverage_observations.SupplementalExecutionEvidence(
            {}, python_core_required=True, repository_root=root
        ),
    )


def test_should_refuse_missing_root_when_a_registered_receipt_requires_core_proof(
    tmp_path: Path,
) -> None:
    # Given: a valid actual-core record copied into an otherwise matching command observation.
    record = selected_core_record(tmp_path)
    observed = {
        "id": SUITE,
        "argv": ARGV.copy(),
        "observed_exit": 0,
        "python_coverage_core": record,
    }
    # When: admission is requested without a current repository root.
    # Then: copied evidence cannot substitute for the required current repository binding.
    with pytest.raises(CoverageError, match="repository root is required"):
        core.observation_fields(observed, SUITE, True, root=None)


def test_should_refuse_noncoverage_receipt_when_it_copies_a_valid_core_record(
    tmp_path: Path,
) -> None:
    # Given: valid selection evidence, but registered and observed argv both invoke plain pytest.
    record = selected_core_record(tmp_path)
    argv = ["python", "-m", "pytest"]
    command = {"id": SUITE, "argv": argv, "expected_exit": 0}
    observed = {"id": SUITE, "argv": argv, "observed_exit": 0, "python_coverage_core": record}
    core.validate_record(record, SUITE, root=tmp_path)
    # When: receipt admission reaches the actual command-observation validator.
    # Then: matching copied evidence cannot excuse a missing coverage-run route.
    with pytest.raises(CoverageError, match="Python coverage invocation differs"):
        core.validate_command_observation(observed, command, True, tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("observed_exit", 1, id="failed-exit"),
        pytest.param("observed_exit", False, id="boolean-exit"),
        pytest.param("observed_exit", "0", id="string-exit"),
        pytest.param("observed_exit", None, id="null-exit"),
        pytest.param("status", "failed", id="failed-status"),
        pytest.param("status", True, id="boolean-status"),
        pytest.param("status", None, id="null-status"),
    ],
)
def test_should_refuse_receipt_when_selected_command_completion_is_invalid(
    tmp_path: Path, field: str, value: object
) -> None:
    # Given: a current execution receipt with invalid command exit or top-level completion.
    document = _receipt(tmp_path)
    if field == "status":
        document[field] = value
    else:
        document["commands"][0][field] = value
    # When: the public current-receipt loader validates completion evidence.
    # Then: no successful default, boolean-as-integer, or stale status grants admission.
    with pytest.raises(CoverageError, match="COV001_STALE_INTEGRITY_RECEIPT"):
        _load(tmp_path, document)


@pytest.mark.parametrize(
    "missing",
    ("observed_exit", "commands"),
    ids=("missing-command-exit", "missing-observation-census"),
)
def test_should_refuse_receipt_when_required_execution_evidence_is_absent(
    tmp_path: Path, missing: str
) -> None:
    # Given: current completion evidence with exactly one required field removed.
    document = _receipt(tmp_path)
    if missing == "commands":
        document.pop(missing)
    else:
        document["commands"][0].pop(missing)
    # When: the real current receipt loader reads that incomplete proof.
    # Then: absent fields cannot inherit successful defaults from another producer shape.
    with pytest.raises(CoverageError, match="COV001_STALE_INTEGRITY_RECEIPT"):
        _load(tmp_path, document)


def test_should_refuse_receipt_when_selected_command_is_duplicated(
    tmp_path: Path,
) -> None:
    # Given: an otherwise current passed receipt with duplicate selected-command observations.
    document = _receipt(tmp_path)
    document["commands"].append(document["commands"][0].copy())
    # When: the public loader compares the actual registered command denominator.
    # Then: duplicate observations cannot collapse into one convenient successful row.
    with pytest.raises(CoverageError, match="COV001_STALE_INTEGRITY_RECEIPT"):
        _load(tmp_path, document)


def test_should_admit_receipt_when_the_production_command_shape_is_complete(
    tmp_path: Path,
) -> None:
    # Given: actual production command fields without an invented row status field.
    document = _receipt(tmp_path)
    # When: the current receipt loader validates actual exit, scope and current core evidence.
    receipt, rows = _load(tmp_path, document)
    # Then: the complete command is retained verbatim without claiming a synthetic margin.
    assert receipt == document
    assert rows == tuple(document["commands"])
    assert "status" not in document["commands"][0]


def test_should_refuse_missing_report_status_when_other_receipt_fields_are_complete(
    tmp_path: Path,
) -> None:
    # Given: a production-shaped current receipt missing only its top-level completion status.
    document = _receipt(tmp_path)
    document.pop("status")
    # When: the current receipt loader receives that incomplete completion claim.
    # Then: absence is a refusal, never an implicit passed execution.
    with pytest.raises(CoverageError, match="COV001_STALE_INTEGRITY_RECEIPT"):
        _load(tmp_path, document)
