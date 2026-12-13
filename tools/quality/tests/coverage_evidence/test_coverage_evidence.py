"""Behavior tests for immutable, truthful COV-001 evidence retention."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import pytest
from kamerton_quality.coverage_core.coverage_gate import (
    CoverageError,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from kamerton_quality.coverage_evidence import coverage_evidence as evidence

_INPUT_SHA256 = "a" * 64
_AUTHORED_COMPONENT_MINIMUM = 9000
_AUTHORED_COMPONENT_TOTAL = 100


def _install_component_minimum(root: Path) -> None:
    """An authored retention control, never a measured floor for repository tools."""
    path = root / "spec/quality-gates.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        canonical_json_bytes(
            {"shared_component_minimums": {"quality_tools": _AUTHORED_COMPONENT_MINIMUM}}
        )
    )


def _component_result(covered: int) -> dict[str, object]:
    return {
        "engine_floor_status": "not_applicable_empty_registry",
        "engines": [],
        "protected_source_subfloors": [],
        "files": [
            {
                "path": "tools/quality/src/kamerton_quality/source.py",
                "owner": "shared",
                "counts": {
                    "covered_statements": covered,
                    "total_statements": _AUTHORED_COMPONENT_TOTAL,
                    "covered_branches": 0,
                    "total_branches": 0,
                },
            }
        ],
        "status": "passed",
    }


def _raw(timestamp: str, covered_lines: int = 9) -> dict[str, object]:
    return {
        "files": {"source.py": {"summary": {"covered_lines": covered_lines}}},
        "meta": {
            "branch_coverage": True,
            "timestamp": timestamp,
            "version": "7.18.0",
        },
    }


def _report(observed_exit: int | None = None) -> dict[str, object]:
    boundary: dict[str, object] = {
        "argv": ["python", "verify"],
        "expected_exit": 0,
        "id": "coverage_verify",
        "observation_boundary": "outer coverage execute runner",
    }
    if observed_exit is not None:
        boundary["observed_exit"] = observed_exit
    return {"execution": {"self_verifying_command": boundary}}


def _write_evidence(directory: Path, raw_document: object, report: object) -> bytes:
    directory.mkdir(parents=True)
    raw_bytes = canonical_json_bytes(raw_document)
    raw_path = directory / "python-coverage.json"
    report_path = directory / "coverage-report.json"
    raw_path.write_bytes(raw_bytes)
    report_path.write_bytes(canonical_json_bytes(report))
    lines = "".join(
        f"{sha256_file(path)}  {path.name}\n" for path in sorted((report_path, raw_path))
    )
    (directory / "SHA256SUMS").write_text(lines, encoding="ascii")
    return raw_bytes


def _request(root: Path) -> evidence.RetentionRequest:
    return evidence.RetentionRequest(
        root,
        root / "build/coverage/python/coverage.json",
        root / "build/coverage/results",
        _INPUT_SHA256,
        {},
        (),
        (),
        root / "check.json",
        root / "mutation.json",
        root / "execution.json",
    )


def test_should_preserve_first_raw_when_only_timestamp_changes(tmp_path: Path) -> None:
    # Given: retained coverage evidence with an initial report timestamp
    directory = tmp_path / _INPUT_SHA256
    first_raw = _write_evidence(directory, _raw("first"), _report(0))
    # When: the same coverage semantics are replayed with a new timestamp
    retained = evidence._verify_existing(directory, _raw("second"), canonical_json_bytes(_report()))
    # Then: the original raw evidence bytes remain authoritative
    assert retained == directory
    assert (retained / "python-coverage.json").read_bytes() == first_raw


def test_should_reject_replay_when_raw_semantics_change(tmp_path: Path) -> None:
    # Given: retained evidence and a replay with different covered-line semantics
    directory = tmp_path / _INPUT_SHA256
    _write_evidence(directory, _raw("first"), _report())
    # When: the changed raw report is verified for replay
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: semantic tampering is rejected
        evidence._verify_existing(
            directory, _raw("second", covered_lines=10), canonical_json_bytes(_report())
        )


def test_should_reject_replay_when_retained_entry_is_symlink(tmp_path: Path) -> None:
    # Given: retained raw evidence replaced by a symlink outside its directory
    directory = tmp_path / _INPUT_SHA256
    _write_evidence(directory, _raw("first"), _report())
    target = tmp_path / "outside.json"
    target.write_text("{}", encoding="utf-8")
    (directory / "python-coverage.json").unlink()
    (directory / "python-coverage.json").symlink_to(target)
    # When: the symlinked evidence is verified for replay
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: the nonregular retained entry is rejected as tampered
        evidence._verify_existing(directory, _raw("first"), canonical_json_bytes(_report()))


def test_should_leave_no_evidence_when_threshold_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an authored component below its own minimum, without any overall floor.
    request = _request(tmp_path)
    _install_component_minimum(tmp_path)
    result = _component_result(89)
    request.raw_path.parent.mkdir(parents=True)
    request.raw_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(evidence, "load_integrity_receipt", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        evidence,
        "load_json_object",
        lambda _path: {
            "execution": {"commands": []},
            "thresholds": {"protected_source_subfloors": []},
        },
    )
    monkeypatch.setattr(evidence, "load_raw_report", lambda _path: (b"{}", {}))
    monkeypatch.setattr(evidence, "load_execution_observations", lambda *_args: ({}, ()))
    monkeypatch.setattr(evidence, "evaluate_raw_report", lambda *_args: result)
    # When: verification attempts to retain the failed evidence
    with pytest.raises(CoverageError, match="COV001_COMPONENT_BELOW"):
        evidence.verify_and_retain(request)
    # Then: no final or pending evidence directory is left behind
    assert not request.output_root.exists()
    assert not (tmp_path / "build/coverage/evidence-pending").exists()
    assert result["status"] == "failed"
    assert result["components"] == [
        {
            "component_id": "quality_tools",
            "covered_units": 89,
            "total_units": _AUTHORED_COMPONENT_TOTAL,
            "minimum_basis_points": _AUTHORED_COMPONENT_MINIMUM,
            "status": "failed",
        }
    ]


def test_should_reject_raw_when_command_output_binding_is_stale(tmp_path: Path) -> None:
    # Given: an execution receipt bound to raw bytes that are later replaced
    raw_path = tmp_path / "coverage.json"
    raw_path.write_text('{"meta":{"timestamp":"first"}}', encoding="utf-8")
    first = raw_path.read_bytes()
    commands = (
        {"argv": ["coverage", "json"], "expected_exit": 0, "id": "coverage_json"},
        {"argv": ["quality", "verify"], "expected_exit": 0, "id": "coverage_verify"},
    )
    receipt = {
        "commands": [{"argv": commands[0]["argv"], "id": "coverage_json", "observed_exit": 0}],
        "coverage_input_sha256": _INPUT_SHA256,
        "raw_coverage": {
            "byte_count": len(first),
            "path": "build/coverage/python/coverage.json",
            "sha256": sha256_bytes(first),
        },
        "status": "passed",
    }
    receipt_path = tmp_path / "execution.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    raw_path.write_text('{"meta":{"timestamp":"forged"}}', encoding="utf-8")
    # When: execution observations load the forged raw output
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: the stale command-output binding is rejected
        evidence.load_execution_observations(
            receipt_path, _INPUT_SHA256, commands, raw_path.read_bytes()
        )


def test_should_stage_self_contained_report_when_all_inputs_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: passing raw, integrity, mutation, execution, and decision inputs
    request = _request(tmp_path)
    _install_component_minimum(tmp_path)
    request.raw_path.parent.mkdir(parents=True)
    raw_document = _raw("first")
    request.raw_path.write_bytes(canonical_json_bytes(raw_document))
    checker = {"status": "passed", "checker_ids": ["fixture"]}
    mutation = {"status": "passed", "mutations": {}}
    execution_receipt = {
        "commands": [],
        "coverage_input_sha256": _INPUT_SHA256,
        "raw_coverage": {},
        "status": "passed",
    }
    request.checker_receipt.write_bytes(canonical_json_bytes(checker))
    request.mutation_receipt.write_bytes(canonical_json_bytes(mutation))
    decision = {
        "denominator": {"generated_source_exclusions": [], "vendor_source_exclusions": []},
        "execution": {
            "commands": [
                {"argv": ["quality", "verify"], "expected_exit": 0, "id": "coverage_verify"}
            ],
            "environment": {"overrides": {}, "remove": []},
            "shell": False,
            "working_directory": "final repository root",
        },
        "thresholds": {"protected_source_subfloors": []},
        "toolchain": {},
    }
    monkeypatch.setattr(
        evidence,
        "load_integrity_receipt",
        lambda path, *_args, **_kwargs: checker if path == request.checker_receipt else mutation,
    )
    monkeypatch.setattr(evidence, "load_json_object", lambda _path: decision)
    monkeypatch.setattr(
        evidence,
        "load_execution_observations",
        lambda *_args: (execution_receipt, ()),
    )
    monkeypatch.setattr(
        evidence,
        "evaluate_raw_report",
        lambda *_args: _component_result(_AUTHORED_COMPONENT_TOTAL),
    )
    # When: the evidence request is verified and retained
    staged = evidence.verify_and_retain(request)
    # Then: a canonical self-contained report is staged with its bindings
    assert staged == tmp_path / "build/coverage/evidence-pending" / _INPUT_SHA256
    normalized_bytes = (staged / "coverage-report.json").read_bytes()
    normalized = json.loads(normalized_bytes)
    assert normalized_bytes == canonical_json_bytes(normalized)
    assert normalized["coverage_input_sha256"] == _INPUT_SHA256
    assert normalized["integrity_receipts"]["check_tests"]["document"] == checker
    assert normalized["raw_reports"]["python"]["adapter_version"] == 1
    assert normalized["raw_reports"]["python"]["raw_sha256"] == sha256_bytes(
        canonical_json_bytes(raw_document)
    )
    assert len(normalized["raw_reports"]["python"]["semantic_sha256"]) == len(_INPUT_SHA256)
    assert normalized["tool_versions"]["observed"]["python"] == platform.python_version()


def test_should_reject_replay_when_retained_raw_bytes_are_tampered(tmp_path: Path) -> None:
    # Given: a retained first-run raw whose bytes change without its SHA256SUMS binding.
    directory = tmp_path / _INPUT_SHA256
    _write_evidence(directory, _raw("first"), _report())
    retained_raw = directory / "python-coverage.json"
    retained_raw.write_bytes(retained_raw.read_bytes() + b" ")

    # When: replay authenticates the retained evidence directory.
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: semantic equivalence cannot excuse retained-byte tampering.
        evidence._verify_existing(directory, _raw("first"), canonical_json_bytes(_report()))
