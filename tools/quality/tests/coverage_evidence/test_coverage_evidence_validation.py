"""Integrity-receipt and raw-input validation tests for COV-001 evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_quality.checker_controls import checker_controls
from kamerton_quality.coverage_core.coverage_gate import CoverageError, sha256_bytes
from kamerton_quality.coverage_evidence import coverage_evidence as evidence

_INPUT_SHA256 = "a" * 64
_CEILINGS = {
    "SOURCE_MODULE_SIZE": 450,
    "SOURCE_FUNCTION_SIZE": 80,
    "SOURCE_CLASS_SIZE": 300,
    "SOURCE_COMPLEXITY": 10,
}
_SOURCE_CONTROLS = {
    "components": {"fixture": _CEILINGS},
    "checker_ceiling_count": 4,
    "native_profile_count": 1,
}
_SOURCE_EXCEPTIONS = {
    "fixture": {
        "count": 0,
        "paths": {},
        "scope": ".",
        "shared_sites_count_once_per_component": True,
    }
}


@pytest.fixture
def source_record(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    record: dict[str, object] = {
        "source_commit": "a" * 40,
        "source_dirty": False,
        "build": {"executable": "/fixture/python", "python": "3.14.7"},
        "execution_scope": "full",
    }
    monkeypatch.setattr(
        checker_controls, "integrity_input_fields", lambda *_args, **_kwargs: record
    )
    return record


@pytest.mark.parametrize(
    "projection",
    (
        pytest.param("complete", id="complete"),
        pytest.param("missing", id="missing"),
        pytest.param("extra", id="extra"),
        pytest.param("malformed-controls", id="malformed-controls"),
        pytest.param("malformed-exceptions", id="malformed-exceptions"),
    ),
)
def test_should_bind_complete_integrity_receipts_when_denominators_match(
    tmp_path: Path,
    projection: str,
    source_record: dict[str, object],
) -> None:
    # Given: complete checker and mutation receipts with matching denominators
    registry_path = tmp_path / "spec/checker-registry.json"
    registry_path.parent.mkdir(parents=True)
    registry_path.write_text(
        json.dumps(
            {
                "checkers": [
                    {
                        "checker_id": "fixture",
                        "control_id": "FIXTURE_CONTROL",
                        "mutation_ids": ["FIXTURE_MUTATION"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    check_receipt = {
        "checker_ids": ["fixture"],
        **source_record,
        "status": "passed",
        "test_file_count": 1,
        "source_budget_controls": _SOURCE_CONTROLS,
        "source_exceptions": _SOURCE_EXCEPTIONS,
    }
    mutation_receipt = {
        **source_record,
        "executed_control_ids": ["FIXTURE_CONTROL"],
        "executed_mutation_ids": ["FIXTURE_MUTATION"],
        "mutations": {
            "FIXTURE_MUTATION": {
                "argv": ["quality", "mutation-probe"],
                "mutation_id": "FIXTURE_MUTATION",
                "observed_exit": 1,
                "stderr": "FIXTURE_MUTATION\n",
            }
        },
        "status": "passed",
    }
    check_path = tmp_path / "check.json"
    mutation_path = tmp_path / "mutation.json"
    check_path.write_text(json.dumps(check_receipt), encoding="utf-8")
    mutation_path.write_text(json.dumps(mutation_receipt), encoding="utf-8")

    # When: both integrity receipt kinds are loaded
    if projection != "complete":
        _assert_projection_refusal(projection, check_path, tmp_path)
        return
    observed_check = evidence.load_integrity_receipt(
        check_path,
        kind="check",
        repository_root=tmp_path,
    )
    observed_mutation = evidence.load_integrity_receipt(
        mutation_path,
        kind="mutation",
        repository_root=tmp_path,
    )

    # Then: each validated receipt is returned unchanged
    assert observed_check == check_receipt
    assert observed_mutation == mutation_receipt


def _assert_projection_refusal(projection: str, path: Path, root: Path) -> None:
    receipt = json.loads(path.read_bytes())
    if projection == "missing":
        del receipt["source_exceptions"]
    elif projection == "extra":
        receipt["extra"] = {}
    else:
        field = (
            "source_budget_controls" if projection == "malformed-controls" else "source_exceptions"
        )
        receipt[field] = []
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(CoverageError, match="COV001_STALE_INTEGRITY_RECEIPT"):
        evidence.load_integrity_receipt(path, kind="check", repository_root=root)


def test_should_reject_raw_when_duplicate_json_key_is_present(tmp_path: Path) -> None:
    # Given: a raw coverage document containing a duplicate files member
    raw_path = tmp_path / "coverage.json"
    raw_path.write_text('{"files":{},"files":{}}', encoding="utf-8")

    # When: the raw report is loaded
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: duplicate-key ambiguity is rejected as tampering
        evidence.load_raw_report(raw_path)


@pytest.mark.parametrize(
    "field",
    ("source_commit", "source_dirty", "build", "execution_scope"),
    ids=("source-commit", "source-dirty", "build", "execution-scope"),
)
def test_should_reject_integrity_result_when_source_or_build_differs(
    tmp_path: Path, source_record: dict[str, object], field: str
) -> None:
    # Given: a successful check claiming a different source or build observation.
    receipt = {**source_record, "status": "passed"}
    receipt[field] = "different observation"
    path = tmp_path / "check.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    # When: coverage reads the result for the actual current source.
    # Then: stale evidence cannot establish a current integrity pass.
    with pytest.raises(CoverageError, match="source or build changed"):
        evidence.load_integrity_receipt(path, kind="check", repository_root=tmp_path)


@pytest.mark.parametrize(
    "registry",
    (
        {"checkers": {}},
        {"checkers": [[]]},
        {"checkers": [{}]},
        {"checkers": [{"checker_id": "fixture", "control_id": "CONTROL", "mutation_ids": [1]}]},
    ),
    ids=("missing-list", "non-object", "missing-identifiers", "non-string-mutation"),
)
def test_should_reject_registry_when_checker_denominator_is_invalid(
    tmp_path: Path, registry: dict[str, object]
) -> None:
    # Given: one malformed checker denominator.
    path = tmp_path / "spec/checker-registry.json"
    path.parent.mkdir()
    path.write_text(json.dumps(registry), encoding="utf-8")
    # When: integrity resolves the required mutation/control census.
    # Then: malformed or missing work cannot become a successful empty check.
    with pytest.raises(CoverageError):
        evidence._registry_denominators(tmp_path)


@pytest.mark.parametrize(
    "observations",
    (
        {},
        {
            "MUTATION": {
                "argv": [],
                "mutation_id": "MUTATION",
                "observed_exit": 0,
                "stderr": "MUTATION\n",
            }
        },
    ),
    ids=("missing-observation", "unexpected-success"),
)
def test_should_reject_mutation_evidence_when_required_rejection_was_not_observed(
    observations: dict[str, object],
) -> None:
    # Given: absent evidence or a child that unexpectedly accepted its mutation.
    # When: the required mutation observation is checked.
    # Then: both are failures, never a claimed successful negative control.
    with pytest.raises(CoverageError, match="COV001_STALE_INTEGRITY_RECEIPT"):
        evidence._validate_mutation_observations(observations, {"MUTATION"})


def test_should_reject_malformed_execution_when_raw_surfaces_are_checked(tmp_path: Path) -> None:
    # Given: malformed execution receipts and raw coverage documents
    receipt_path = tmp_path / "execution.json"
    commands = (
        {"argv": ["coverage", "json"], "expected_exit": 0, "id": "coverage_json"},
        {"argv": ["quality", "verify"], "expected_exit": 0, "id": "coverage_verify"},
    )
    observed: list[str] = []
    invalid_receipts: tuple[dict[str, object], ...] = (
        {},
        {
            "commands": [{"argv": ["wrong"], "id": "coverage_json", "observed_exit": 0}],
            "coverage_input_sha256": _INPUT_SHA256,
            "raw_coverage": {},
            "status": "passed",
        },
        {
            "commands": [{"argv": commands[0]["argv"], "id": "coverage_json", "observed_exit": 0}],
            "coverage_input_sha256": _INPUT_SHA256,
            "raw_coverage": {"byte_count": 0, "path": "wrong", "sha256": sha256_bytes(b"")},
            "status": "passed",
        },
    )

    # When: each execution and raw-report surface is loaded
    for receipt in invalid_receipts:
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        with pytest.raises(CoverageError) as caught:
            evidence.load_execution_observations(receipt_path, _INPUT_SHA256, commands, b"")
        observed.append(caught.value.rule_id)
    raw_path = tmp_path / "raw.json"
    for raw_bytes in (None, b"{", b"[]"):
        if raw_bytes is not None:
            raw_path.write_bytes(raw_bytes)
        with pytest.raises(CoverageError) as caught:
            evidence.load_raw_report(raw_path)
        observed.append(caught.value.rule_id)
        raw_path.unlink(missing_ok=True)

    # Then: stale receipts and tampered raw inputs report the expected rules
    assert observed == [
        "COV001_STALE_INTEGRITY_RECEIPT",
        "COV001_STALE_INTEGRITY_RECEIPT",
        "COV001_TAMPERED_RAW",
        "COV001_TAMPERED_RAW",
        "COV001_TAMPERED_RAW",
        "COV001_TAMPERED_RAW",
    ]
