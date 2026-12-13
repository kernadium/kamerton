"""Digest-bound retained evidence for the approved COV-001 decision."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from ..coverage_core import coverage_artifacts as artifacts
from ..coverage_core import coverage_gate as _coverage_gate
from ..coverage_core import coverage_source
from ..coverage_core.coverage_gate import (
    DOTNET_ENGINE_ID,
    CensusFile,
    CoverageError,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from ..coverage_cpp import coverage_cpp, coverage_cpp_input
from ..coverage_dotnet import coverage_dotnet_build as dotnet_build
from ..coverage_julia import coverage_julia_input
from ..coverage_rust import coverage_rust_input
from ..gate_registry import load_json_object
from . import coverage_observations, coverage_raw_reuse
from . import coverage_retention_results as _coverage_retention_results

_EVIDENCE_NAMES = frozenset(artifacts.BASE_EVIDENCE_NAMES)
_write_sums = artifacts.write_sums
load_execution_observations = coverage_observations.load_execution_observations
RawReport = tuple[bytes, Mapping[str, object]]


@dataclass(frozen=True, slots=True)
class RetentionRequest:
    repository_root: Path
    raw_path: Path
    output_root: Path
    coverage_input_sha256: str
    digests: Mapping[str, object]
    production: Sequence[CensusFile]
    engine_ids: Sequence[str]
    checker_receipt: Path
    mutation_receipt: Path
    execution_receipt: Path
    dotnet_raw_path: Path | None = None
    commands: Sequence[Mapping[str, object]] | None = None
    rust_input: coverage_rust_input.RustVerificationInput | None = None
    canonical_suite_raw_path: Path | None = None
    cpp_input: coverage_cpp_input.CppVerificationInput | None = None
    julia_input: coverage_julia_input.JuliaVerificationInput | None = None


@dataclass(frozen=True, slots=True)
class RetainedExtras:
    """Raw reports retained beside python-coverage.json under COV-001."""

    canonical_suite: RawReport | None = None
    cpp_raw_bytes: bytes | None = None
    julia_raw_bytes: bytes | None = None
    julia_bridge_raw_bytes: bytes | None = None


_NO_EXTRAS = RetainedExtras()

if TYPE_CHECKING:
    from .coverage_raw_reuse import CoveragePart, PartJoinRequest


def verify_part_report(
    path: Path, parts: Sequence[CoveragePart], request: PartJoinRequest
) -> Mapping[str, object]:
    """Reconstruct the explicit development report; fresh-full verification remains separate."""
    content, document = load_raw_report(path)
    origins = document.get("parts")
    if set(document) != {"schema", "status", "result", "parts", "refusals"} or not isinstance(
        origins, list
    ):
        raise CoverageError("COV001_TAMPERED_RAW", "coverage part report envelope differs")
    fresh = frozenset(
        str(row.get("part_id"))
        for row in origins
        if isinstance(row, dict) and row.get("disposition") == "fresh"
    )
    expected = coverage_raw_reuse.join_part_reports(parts, request, fresh=fresh)
    if content != canonical_json_bytes(expected):
        raise CoverageError("COV001_TAMPERED_RAW", "coverage part report differs from projections")
    return expected


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise CoverageError("COV001_INVALID_INPUT", f"{label} must be an object")
    return cast(Mapping[str, object], value)


def load_raw_report(path: Path) -> tuple[bytes, Mapping[str, object]]:
    if path.is_symlink() or not path.is_file():
        raise CoverageError("COV001_TAMPERED_RAW", "raw report is not a regular file")
    try:
        raw_bytes = path.read_bytes()
        document = loads_unique_json(raw_bytes.decode("utf-8", errors="strict"))
    except (OSError, UnicodeError, StrictJsonError) as error:
        raise CoverageError("COV001_TAMPERED_RAW", str(error)) from error
    if not isinstance(document, dict) or not all(isinstance(key, str) for key in document):
        raise CoverageError("COV001_TAMPERED_RAW", "raw report is not an object")
    return raw_bytes, cast(Mapping[str, object], document)


def _normalized_document(
    request: RetentionRequest,
    raw_document: Mapping[str, object],
    result: Mapping[str, object],
    context: artifacts.NormalizationContext,
) -> Mapping[str, object]:
    decision = load_json_object(request.repository_root / "spec/decisions/COV-001.json")
    execution = _mapping(decision["execution"], "decision.execution")
    denominator = _mapping(decision["denominator"], "decision.denominator")
    raw_meta = _mapping(raw_document.get("meta"), "raw coverage meta")
    execution_document = dict(context.receipts["execution"])
    raw_report_identities = context.raw_report_identities
    execution_document["raw_coverage"] = dict(raw_report_identities)
    document: dict[str, object] = {
        "coverage_input_sha256": request.coverage_input_sha256,
        "exclusion_manifest": {
            "generated": denominator["generated_source_exclusions"],
            "vendor": denominator["vendor_source_exclusions"],
        },
        "execution": {
            "observed_commands": list(context.observations),
            "self_verifying_command": {
                "argv": context.commands[-1]["argv"],
                "expected_exit": context.commands[-1]["expected_exit"],
                "id": context.commands[-1]["id"],
                "observation_boundary": "outer coverage execute runner",
            },
            "environment": execution["environment"],
            "shell": execution["shell"],
            "working_directory": execution["working_directory"],
        },
        "input_digests": dict(request.digests),
        "integrity_receipts": {
            "check_tests": {
                "document": context.receipts["check"],
                "sha256": sha256_file(request.checker_receipt),
                "status": context.receipts["check"]["status"],
            },
            "execution": {
                "document": execution_document,
                "sha256": sha256_bytes(canonical_json_bytes(execution_document)),
                "status": "passed",
            },
            "mutate_checkers": {
                "document": context.receipts["mutation"],
                "sha256": sha256_file(request.mutation_receipt),
                "status": context.receipts["mutation"]["status"],
            },
        },
        "raw_reports": dict(context.raw_report_identities),
        "result": result,
        "source_ownership_manifest": coverage_source.source_ownership_manifest(result),
        "status": result["status"],
        "thresholds": decision["thresholds"],
        "tool_versions": {
            "declared": decision["toolchain"],
            "observed": _coverage_retention_results.observed_tool_versions(
                raw_meta, raw_report_identities
            ),
        },
    }
    if DOTNET_ENGINE_ID in request.engine_ids:
        prebuild = request.digests.get("dotnet_prebuild_input_sha256")
        if not isinstance(prebuild, str):
            raise CoverageError("COV001_INVALID_INPUT", ".NET prebuild identity is absent")
        try:
            local = dotnet_build.local_receipt_attestation(
                request.repository_root,
                prebuild,
            )
        except dotnet_build.DotnetBuildError as error:
            raise CoverageError(error.rule_id, str(error)) from error
        document["local_attestations"] = {"dotnet_build_receipt": local}
    return document


def _normalized_semantic_projection(content: bytes) -> bytes:
    try:
        return artifacts.normalized_semantic_projection(content)
    except artifacts.CoverageArtifactError as error:
        raise CoverageError("COV001_TAMPERED_RAW", str(error)) from error


def _require_replayed_semantics(
    path: Path, expected_raw_document: Mapping[str, object], message: str
) -> None:
    _retained_bytes, retained_raw = load_raw_report(path)
    if coverage_source.semantic_python_report(
        retained_raw
    ) != coverage_source.semantic_python_report(expected_raw_document):
        raise CoverageError("COV001_TAMPERED_RAW", message)


def _verify_existing(
    directory: Path,
    expected_raw_document: Mapping[str, object],
    expected_normalized: bytes,
    supplemental: tuple[bytes | None, bytes | None] = (None, None),
    *,
    extras: RetainedExtras = _NO_EXTRAS,
) -> Path:
    canonical_suite = extras.canonical_suite
    try:
        artifacts.validate_replay_evidence(
            directory,
            supplemental[0] is not None,
            coverage_rust_input.extra_evidence_names(
                supplemental[1],
                None if canonical_suite is None else canonical_suite[0],
                extras.cpp_raw_bytes,
                extras.julia_raw_bytes,
                extras.julia_bridge_raw_bytes,
            ),
        )
    except artifacts.CoverageArtifactError as error:
        raise CoverageError("COV001_TAMPERED_RAW", str(error)) from error
    raw_path = directory / "python-coverage.json"
    report_path = directory / "coverage-report.json"
    retained_normalized = report_path.read_bytes()
    try:
        retained_document = loads_unique_json(retained_normalized.decode("utf-8", errors="strict"))
    except (UnicodeError, StrictJsonError) as error:
        raise CoverageError(
            "COV001_TAMPERED_RAW", "retained normalized report is invalid"
        ) from error
    if retained_normalized != canonical_json_bytes(
        _mapping(retained_document, "report")
    ) or _normalized_semantic_projection(retained_normalized) != _normalized_semantic_projection(
        expected_normalized
    ):
        raise CoverageError("COV001_TAMPERED_RAW", "retained normalized report differs")
    _require_replayed_semantics(
        raw_path, expected_raw_document, "retained raw semantics differ from replay"
    )
    if canonical_suite is not None:
        _require_replayed_semantics(
            directory / artifacts.PYTHON_CANONICAL_SUITE_RETAINED_NAME,
            canonical_suite[1],
            "retained canonical-suite raw semantics differ from replay",
        )
    return directory


def _retain_new(
    request: RetentionRequest,
    python: RawReport,
    normalized_bytes: bytes,
    supplemental: tuple[bytes | None, bytes | None] = (None, None),
    *,
    extras: RetainedExtras = _NO_EXTRAS,
) -> Path:
    raw_bytes, raw_document = python
    payloads = {
        "coverage-report.json": normalized_bytes,
        "python-coverage.json": raw_bytes,
    }
    if extras.canonical_suite is not None:
        payloads[artifacts.PYTHON_CANONICAL_SUITE_RETAINED_NAME] = extras.canonical_suite[0]
    if extras.cpp_raw_bytes is not None:
        payloads[coverage_cpp.CPP_RETAINED_NAME] = extras.cpp_raw_bytes
    if extras.julia_raw_bytes is not None:
        payloads[artifacts.JULIA_RETAINED_NAME] = extras.julia_raw_bytes
    if extras.julia_bridge_raw_bytes is not None:
        payloads[artifacts.JULIA_BRIDGE_RETAINED_NAME] = extras.julia_bridge_raw_bytes
    if supplemental[0] is not None:
        payloads[artifacts.DOTNET_RETAINED_NAME] = supplemental[0]
        payloads.update(dotnet_build.evidence_payloads(request.repository_root))
    coverage_rust_input.add_retained_payload(payloads, supplemental[1])
    directory = _pending_directory(request)
    if artifacts.retain_new(directory, payloads):
        if not coverage_rust_input.retained_bytes_match(directory, supplemental[1]):
            raise CoverageError("COV001_TAMPERED_RAW", "retained LLVM coverage report differs")
        return directory
    return _verify_existing(directory, raw_document, normalized_bytes, supplemental, extras=extras)


def _pending_directory(request: RetentionRequest) -> Path:
    repository_root, input_sha256 = request.repository_root, request.coverage_input_sha256
    try:
        return artifacts.prepare_pending_directory(repository_root, input_sha256)
    except artifacts.CoverageArtifactError as error:
        raise CoverageError("COV001_TAMPERED_RAW", str(error)) from error


def _validate_retention_paths(request: RetentionRequest) -> None:
    try:
        artifacts.validate_output_root(request.repository_root, request.output_root)
    except artifacts.CoverageArtifactError as error:
        rule = "COV001_INVALID_INPUT" if "differs" in str(error) else "COV001_TAMPERED_RAW"
        raise CoverageError(rule, str(error)) from error


def _integrity_receipts(
    request: RetentionRequest,
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    checker = load_integrity_receipt(
        request.checker_receipt,
        kind="check",
        repository_root=request.repository_root,
    )
    mutation = load_integrity_receipt(
        request.mutation_receipt,
        kind="mutation",
        repository_root=request.repository_root,
    )
    return checker, mutation


def _execution_evidence(
    request: RetentionRequest,
    commands: Sequence[Mapping[str, object]],
    raw_bytes: bytes,
    supplemental: tuple[bytes | None, bytes | None],
    extras: RetainedExtras,
) -> tuple[Mapping[str, object], tuple[Mapping[str, object], ...]]:
    policy = importlib.import_module(
        "kamerton_quality.coverage_execution.coverage_python_core_policy"
    )
    return load_execution_observations(
        request.execution_receipt,
        request.coverage_input_sha256,
        commands,
        raw_bytes,
        coverage_observations.SupplementalExecutionEvidence(
            request.digests,
            supplemental[0],
            supplemental[1],
            None if extras.canonical_suite is None else extras.canonical_suite[0],
            extras.cpp_raw_bytes,
            extras.julia_raw_bytes,
            extras.julia_bridge_raw_bytes,
            python_core_required=policy.enabled(request.repository_root),
            repository_root=request.repository_root,
        ),
    )


def verify_and_retain(request: RetentionRequest) -> Path:
    _validate_retention_paths(request)
    checker, mutation = _integrity_receipts(request)
    decision = load_json_object(request.repository_root / "spec/decisions/COV-001.json")
    execution = _mapping(decision.get("execution"), "decision.execution")
    commands = tuple(
        request.commands or cast(list[Mapping[str, object]], execution.get("commands"))
    )
    raw_bytes, raw_document = load_raw_report(request.raw_path)
    canonical_suite = _load_canonical_suite(request, commands)
    dotnet_raw_bytes, dotnet_report = _load_dotnet(request)
    rust_raw_bytes, rust_report = _load_rust(request)
    cpp_raw_bytes, cpp_report, cpp_versions = _load_cpp(request)
    julia_raw_bytes, julia_report = _load_julia(request)
    supplemental = (dotnet_raw_bytes, rust_raw_bytes)
    extras = RetainedExtras(
        canonical_suite,
        cpp_raw_bytes,
        julia_raw_bytes,
        None if julia_report is None else julia_report.bridge_raw,
    )
    execution_receipt, observations = _execution_evidence(
        request, commands, raw_bytes, supplemental, extras
    )
    contributions = _coverage_retention_results.contributions(
        request.engine_ids, dotnet_report, rust_report, cpp_report, julia_report
    )
    result = _coverage_retention_results.evaluate_retained_reports(
        request, (raw_document, decision), canonical_suite, contributions
    )
    raw_report_identities = coverage_cpp_input.with_raw_report_identity(
        coverage_rust_input.raw_report_identities(
            request.repository_root,
            (raw_bytes, raw_document),
            (dotnet_raw_bytes, dotnet_report),
            (rust_raw_bytes, rust_report),
            canonical_suite,
        ),
        cpp_raw_bytes,
        cpp_report,
        cpp_versions,
    )
    raw_report_identities = coverage_julia_input.with_raw_report_identity(
        raw_report_identities, julia_raw_bytes, julia_report
    )
    normalized = _normalized_document(
        request,
        raw_document,
        result,
        artifacts.NormalizationContext(
            receipts={"check": checker, "execution": execution_receipt, "mutation": mutation},
            observations=observations,
            commands=commands,
            raw_report_identities=raw_report_identities,
        ),
    )
    normalized_bytes = canonical_json_bytes(normalized)
    evidence_directory = request.output_root / request.coverage_input_sha256
    if evidence_directory.exists() or evidence_directory.is_symlink():
        replayed = _verify_existing(
            evidence_directory, raw_document, normalized_bytes, supplemental, extras=extras
        )
        _replayed_cpp_matches(replayed, request.cpp_input, cpp_report)
        return _replayed_julia_matches(replayed, request.julia_input, julia_report)
    retained = _retain_new(
        request, (raw_bytes, raw_document), normalized_bytes, supplemental, extras=extras
    )
    _require_retained_raws(retained, raw_bytes, dotnet_raw_bytes, extras)
    return retained


PythonRawReports = _coverage_gate.PythonRawReports
evaluate_raw_report = _coverage_gate.evaluate_raw_report
_registry_denominators = _coverage_retention_results._registry_denominators
_validate_mutation_observations = _coverage_retention_results._validate_mutation_observations
load_integrity_receipt = _coverage_retention_results.load_integrity_receipt
_load_dotnet = _coverage_retention_results._load_dotnet
_load_rust = _coverage_retention_results._load_rust
_load_cpp = _coverage_retention_results._load_cpp
_load_julia = _coverage_retention_results._load_julia
_replayed_cpp_matches = _coverage_retention_results._replayed_cpp_matches
_replayed_julia_matches = _coverage_retention_results._replayed_julia_matches
_require_retained_raws = _coverage_retention_results._require_retained_raws
_load_canonical_suite = _coverage_retention_results._load_canonical_suite
