"""Canonical-suite retention, semantic replay and evidence identity controls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_core import coverage_artifacts, coverage_source
from kamerton_quality.coverage_core.coverage_gate import (
    CoverageError,
    PythonRawReports,
    canonical_json_bytes,
    sha256_bytes,
)
from kamerton_quality.coverage_evidence import coverage_evidence, coverage_observations
from kamerton_quality.coverage_rust import coverage_rust

from tools.quality.tests.coverage_core.coverage_canonical_suite_support import (
    _INPUT_SHA256,
    _PYTHON,
    _SUITE_NAME,
    _SUITE_PATH,
    _boundary_report,
    _file,
    _report,
    _verify_command,
    _write,
    _write_generation,
)
from tools.quality.tests.coverage_evidence.test_coverage_evidence import (
    _component_result,
    _install_component_minimum,
)


def test_should_retain_and_identify_the_suite_report_when_canonical_suite_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a verify request whose prepared command names the canonical-suite input
    _install_component_minimum(tmp_path)
    merged = {**_report({}), "meta": {"branch_coverage": True, "version": "7.18.0", "run": 1}}
    suite = {**_report({}), "meta": {"branch_coverage": True, "version": "7.18.0", "run": 2}}
    suite_bytes = canonical_json_bytes(suite)
    _write(tmp_path, coverage_artifacts.PYTHON_RAW_PATH, canonical_json_bytes(merged))
    _write(tmp_path, _SUITE_PATH, suite_bytes)
    request = coverage_evidence.RetentionRequest(
        tmp_path,
        tmp_path / coverage_artifacts.PYTHON_RAW_PATH,
        tmp_path / "build/coverage/results",
        _INPUT_SHA256,
        {},
        (),
        (),
        tmp_path / "check.json",
        tmp_path / "mutation.json",
        tmp_path / "execution.json",
        commands=(_verify_command(),),
        canonical_suite_raw_path=tmp_path / _SUITE_PATH,
    )
    for name in ("check.json", "mutation.json"):
        _write(tmp_path, name, b"{}")
    decision = {
        "denominator": {"generated_source_exclusions": [], "vendor_source_exclusions": []},
        "execution": {"environment": {}, "shell": False, "working_directory": "root"},
        "thresholds": {"protected_source_subfloors": []},
        "toolchain": {},
    }
    receipt = {"raw_coverage": {}, "status": "passed"}
    judged: list[PythonRawReports] = []

    def evaluate(_root: Path, reports: PythonRawReports, *_args: object) -> dict[str, object]:
        judged.append(reports)
        return _component_result(100)

    monkeypatch.setattr(coverage_evidence, "load_integrity_receipt", lambda *_a, **_k: receipt)
    monkeypatch.setattr(coverage_evidence, "load_json_object", lambda _path: decision)
    monkeypatch.setattr(coverage_evidence, "load_execution_observations", lambda *_a: (receipt, ()))
    monkeypatch.setattr(coverage_evidence, "evaluate_raw_report", evaluate)
    # When: the evidence is verified and retained
    staged = coverage_evidence.verify_and_retain(request)
    # Then: the suite report was judged, retained exactly, checksummed and identity-bound
    normalized = json.loads((staged / "coverage-report.json").read_bytes())
    identity = normalized["raw_reports"]["python_canonical_suite"]
    assert judged == [PythonRawReports(merged, suite, _SUITE_NAME, decision)]
    assert (staged / _SUITE_NAME).read_bytes() == suite_bytes
    assert f"{sha256_bytes(suite_bytes)}  {_SUITE_NAME}\n" in (staged / "SHA256SUMS").read_text()
    assert identity == {
        "adapter_version": coverage_artifacts.PYTHON_COVERAGE_ADAPTER_VERSION,
        "path": _SUITE_PATH,
        "raw_sha256": sha256_bytes(suite_bytes),
        "retained_name": _SUITE_NAME,
        "semantic_sha256": sha256_bytes(coverage_source.semantic_python_report(suite)),
    }
    execution_document = normalized["integrity_receipts"]["execution"]["document"]
    assert execution_document["raw_coverage"]["python_canonical_suite"] == identity


@pytest.mark.parametrize(
    ("declared", "path", "rule"),
    (
        pytest.param(True, None, "COV001_INVALID_INPUT", id="input-absent"),
        pytest.param(False, _SUITE_PATH, "COV001_INVALID_INPUT", id="input-undeclared"),
        pytest.param(True, _SUITE_PATH, "COV001_TAMPERED_RAW", id="raw-file-absent"),
    ),
)
def test_should_refuse_verification_when_the_suite_input_is_not_exact(
    tmp_path: Path, declared: bool, path: str | None, rule: str
) -> None:
    # Given: a prepared verify command and a request that disagree about the suite report
    command = _verify_command()
    if not declared:
        command["argv"] = ["verify", "--input", _PYTHON, "--output-root", "out"]
    request = coverage_evidence.RetentionRequest(
        tmp_path,
        tmp_path / coverage_artifacts.PYTHON_RAW_PATH,
        tmp_path / "out",
        _INPUT_SHA256,
        {},
        (),
        (),
        tmp_path / "check.json",
        tmp_path / "mutation.json",
        tmp_path / "execution.json",
        canonical_suite_raw_path=None if path is None else tmp_path / path,
    )
    # When: the canonical-suite report is loaded for verification
    with pytest.raises(CoverageError, match=rule):
        # Then: the missing or undeclared canonical-suite input is refused
        coverage_evidence._load_canonical_suite(request, (command,))


def test_should_refuse_retention_when_the_retained_suite_bytes_differ(tmp_path: Path) -> None:
    # Given: a staged generation whose canonical-suite file differs from the verified input
    directory = _write_generation(
        tmp_path / "staged", {"python-coverage.json": b"{}", _SUITE_NAME: b'{"retained":1}'}
    )
    # When: the retained raw reports are compared with their inputs
    with pytest.raises(CoverageError, match="retained canonical-suite report differs"):
        # Then: the tampered canonical-suite copy is refused
        coverage_evidence._require_retained_raws(
            directory,
            b"{}",
            None,
            coverage_evidence.RetainedExtras((b'{"input":1}', _report({}))),
        )


def test_should_replay_the_suite_report_when_only_its_volatile_fields_differ(
    tmp_path: Path,
) -> None:
    # Given: a retained canonical-suite generation whose replayed suite report has a new timestamp
    report = canonical_json_bytes(_boundary_report(_verify_command()))
    first = {
        **_report({}),
        "meta": {"branch_coverage": True, "timestamp": "first", "version": "7.18.0"},
    }
    replay = {**first, "meta": {**cast(dict[str, object], first["meta"]), "timestamp": "second"}}
    directory = _write_generation(
        tmp_path / _INPUT_SHA256,
        {
            "coverage-report.json": report,
            "python-coverage.json": canonical_json_bytes(first),
            _SUITE_NAME: canonical_json_bytes(first),
        },
    )
    # When: the generation is replayed with the new canonical-suite bytes
    retained = coverage_evidence._verify_existing(
        directory,
        replay,
        report,
        extras=coverage_evidence.RetainedExtras((canonical_json_bytes(replay), replay)),
    )
    # Then: the replay is authenticated and the first bytes remain authoritative
    assert (retained / _SUITE_NAME).read_bytes() == canonical_json_bytes(first)


@pytest.mark.parametrize(
    ("retained_suite", "replayed_suite"),
    (
        pytest.param(
            _report({"x.py": _file(1, 2)}), _report({"x.py": _file(2, 2)}), id="semantics"
        ),
        pytest.param(None, _report({}), id="file-absent"),
        pytest.param(_report({}), None, id="file-unexpected"),
    ),
)
def test_should_refuse_replay_when_the_retained_suite_report_disagrees(
    tmp_path: Path,
    retained_suite: dict[str, object] | None,
    replayed_suite: dict[str, object] | None,
) -> None:
    # Given: a retained generation whose canonical-suite file disagrees with the replay
    report = canonical_json_bytes(_boundary_report(_verify_command()))
    payloads = {
        "coverage-report.json": report,
        "python-coverage.json": canonical_json_bytes(_report({})),
    }
    if retained_suite is not None:
        payloads[_SUITE_NAME] = canonical_json_bytes(retained_suite)
    directory = _write_generation(tmp_path / _INPUT_SHA256, payloads)
    suite = (
        None if replayed_suite is None else (canonical_json_bytes(replayed_suite), replayed_suite)
    )
    # When: the generation is replayed
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: the disagreement is refused as tampering
        coverage_evidence._verify_existing(
            directory, _report({}), report, extras=coverage_evidence.RetainedExtras(suite)
        )


def test_should_admit_the_suite_report_when_a_canonical_suite_history_profile_is_validated(
    tmp_path: Path,
) -> None:
    # Given: a retained canonical-suite generation with the canonical-suite and Rust reports
    directory = _write_generation(
        tmp_path / _INPUT_SHA256,
        {
            "coverage-report.json": b"{}",
            "python-coverage.json": b"{}",
            coverage_rust.RUST_RETAINED_NAME: b"{}",
            _SUITE_NAME: b"{}",
        },
    )
    # When: the history validator derives the extras and validates the directory
    extras = coverage_artifacts.known_evidence_extras(directory)
    entries = coverage_artifacts.validate_evidence_directory(directory, extras=extras)
    # Then: both extras are admitted, canonical suite first, on top of the base profile
    assert extras == (_SUITE_NAME, coverage_rust.RUST_RETAINED_NAME)
    assert [entry.name for entry in entries] == [
        *coverage_artifacts.BASE_EVIDENCE_NAMES,
        _SUITE_NAME,
        coverage_rust.RUST_RETAINED_NAME,
    ]


def test_should_bind_the_suite_raw_in_the_execution_receipt_when_it_is_verified(
    tmp_path: Path,
) -> None:
    # Given: an execution receipt that bound the merged report but not the canonical suite's
    merged, suite = b'{"merged":1}', b'{"suite":1}'
    receipt = {
        "commands": [],
        "coverage_input_sha256": _INPUT_SHA256,
        "raw_coverage": {"python": coverage_artifacts.binding_for_bytes("python", merged)},
        "status": "passed",
    }
    receipt_path = _write(tmp_path, "execution.json", canonical_json_bytes(receipt))
    evidence = coverage_observations.SupplementalExecutionEvidence(
        {}, canonical_suite_raw_bytes=suite
    )
    # When: verification loads the receipt with the canonical-suite bytes it read
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        # Then: the receipt's raw binding must name the canonical-suite report too
        coverage_observations.load_execution_observations(
            receipt_path, _INPUT_SHA256, (_verify_command(),), merged, evidence
        )
