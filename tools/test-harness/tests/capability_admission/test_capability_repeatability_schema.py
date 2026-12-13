"""Closed discovery syntax is not authenticated repeatability or cost evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from benchmark_fake_engine import fake_capability_fixture
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
    validate_public_document,
)

_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA = "cell-artifact-manifest.schema.json"


@pytest.fixture
def capability_report() -> JsonObject:
    """Use the existing synthetic producer, not a fabricated native qualification."""
    capabilities, evidence = fake_capability_fixture()
    route = require_object(
        require_array(capabilities["training_state_residency"], "routes")[0], "route"
    )
    output: JsonObject = {
        "byte_count": str(len(canonical_json_bytes(evidence))),
        "contract_id": "kamerton:engine_protocol:1.0",
        "media_type": "application/json",
        "name": "capability_evidence",
        "path": "outputs/capability.json",
        "sha256": hashlib.sha256(canonical_json_bytes(evidence)).hexdigest(),
    }
    return {
        "capabilities": capabilities,
        "contract_id": "kamerton:engine_protocol:1.0",
        "error": None,
        "exit_code": 0,
        "inputs": [],
        "outputs": [output],
        "provenance": {
            "selftest": None,
            "snapshots": [],
            "source_state_configuration_sha256": None,
            "train_steps": [],
            "update_evidence": None,
        },
        "refusal": None,
        "request_id": "request-" + "a" * 64,
        "request_sha256": "b" * 64,
        "requested_execution": route["resolved_execution"],
        "resolved_execution": route["resolved_execution"],
        "status": "success",
        "verb": "capabilities",
    }


def assessment(report: JsonObject) -> JsonObject:
    capabilities = require_object(report["capabilities"], "capabilities")
    return require_object(
        require_array(capabilities["repeatability"], "assessments")[0], "assessment"
    )


def test_should_admit_unassessed_discovery_when_required_route_rows_are_present(
    capability_report: JsonObject,
) -> None:
    # Given: the existing fake producer now emits the required default metadata.
    # When: its complete engine report enters the actual public validator.
    validate_public_document(_ROOT, _SCHEMA, capability_report)
    # Then: no executed evidence or repeatability success is synthesized.
    assert assessment(capability_report)["status"] == "not_assessed"
    assert "evidence" not in assessment(capability_report)


@pytest.mark.parametrize(
    ("declaration", "status"),
    [
        pytest.param("repeatable", "matched", id="matched"),
        pytest.param("repeatable", "mismatched", id="failed-assessment"),
        pytest.param("not_repeatable", "mismatched", id="exception-syntax"),
        pytest.param("unsupported", "unsupported", id="unsupported-syntax"),
    ],
)
def test_should_admit_only_complete_assessed_syntax_when_references_are_supplied(
    capability_report: JsonObject, declaration: str, status: str
) -> None:
    # Given: complete reference syntax, not authenticated mismatch/cost proof.
    row = assessment(capability_report)
    row.update(declaration=declaration, status=status, evidence=capability_report["outputs"])
    # When: the structural reader sees a permitted declaration/status pair.
    validate_public_document(_ROOT, _SCHEMA, capability_report)
    # Then: syntax validation preserves the claimed status without upgrading its evidence.
    assert row["status"] == status


@pytest.mark.parametrize(
    "fault",
    [
        "missing-roster",
        "unknown-roster-field",
        "missing-row-field",
        "unknown-row-field",
        "unknown-status",
        "unassessed-evidence",
        "empty-evidence",
        "missing-evidence",
        "incomplete-reference",
        "matched-exception",
        "unsupported-repeatable",
    ],
    ids=[
        "missing-roster",
        "unknown-roster-field",
        "missing-row-field",
        "unknown-row-field",
        "unknown-status",
        "unassessed-evidence",
        "empty-evidence",
        "missing-evidence",
        "incomplete-reference",
        "matched-exception",
        "unsupported-repeatable",
    ],
)
def test_should_refuse_malformed_repeatability_when_discovery_is_validated(
    capability_report: JsonObject, fault: str
) -> None:
    # Given: one valid closed capabilities report and one adjacent malformed field.
    row = assessment(capability_report)
    capabilities = require_object(capability_report["capabilities"], "capabilities")
    # When: an omission, unassessed proof claim or impossible assessed pair is planted.
    if fault == "missing-roster":
        capabilities.pop("repeatability")
    elif fault == "unknown-roster-field":
        capabilities["execution_mode"] = "strict"
    elif fault == "missing-row-field":
        row.pop("resolved_execution")
    elif fault in {"unknown-row-field", "unknown-status"}:
        row.update({"passed": True} if fault == "unknown-row-field" else {"status": "passed"})
    elif fault == "unassessed-evidence":
        row["evidence"] = capability_report["outputs"]
    elif fault == "empty-evidence":
        row.update(status="matched", evidence=[])
    elif fault == "missing-evidence":
        row["status"] = "matched"
    elif fault == "incomplete-reference":
        row.update(status="matched", evidence=[{"sha256": "a" * 64}])
    elif fault == "matched-exception":
        row.update(
            status="matched", declaration="not_repeatable", evidence=capability_report["outputs"]
        )
    else:
        row.update(status="unsupported", evidence=capability_report["outputs"])
    # Then: the unchanged public validator refuses, never repairs or normalizes the input.
    with pytest.raises(BenchmarkError, match="validation failed"):
        validate_public_document(_ROOT, _SCHEMA, capability_report)
