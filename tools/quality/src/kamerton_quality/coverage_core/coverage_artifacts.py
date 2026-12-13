"""Exact raw-report and retained-file identities shared by the COV-001 flow."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import rfc8785
from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from ..coverage_dotnet import coverage_dotnet, coverage_dotnet_build, coverage_dotnet_receipt
from ..coverage_evidence import coverage_raw_bindings
from ..coverage_execution import coverage_command_policy as _command_policy
from ..coverage_execution import coverage_round_state

_object = _command_policy._object
DotnetCoverletSequenceError = _command_policy.DotnetCoverletSequenceError
active_commands = _command_policy.active_commands
dotnet_pair_active = _command_policy.dotnet_pair_active
_DOTNET_COVERLET_COMMAND_IDS = _command_policy._DOTNET_COVERLET_COMMAND_IDS
_DOTNET_COVERLET_TEST_PROJECTS = _command_policy._DOTNET_COVERLET_TEST_PROJECTS
_DOTNET_COVERLET_COMMON = _command_policy._DOTNET_COVERLET_COMMON
_DOTNET_MERGE_WITH = _command_policy._DOTNET_MERGE_WITH
DOTNET_MERGE_WITH = _command_policy.DOTNET_MERGE_WITH

DOTNET_CLI_INPUT = coverage_raw_bindings.DOTNET_CLI_INPUT
DOTNET_RAW_PATH = coverage_raw_bindings.DOTNET_RAW_PATH
DOTNET_RETAINED_NAME = coverage_raw_bindings.DOTNET_RETAINED_NAME
PYTHON_CANONICAL_SUITE_CLI_INPUT = coverage_raw_bindings.PYTHON_CANONICAL_SUITE_CLI_INPUT
PYTHON_CANONICAL_SUITE_COMMAND_ID = coverage_raw_bindings.PYTHON_CANONICAL_SUITE_COMMAND_ID
PYTHON_CANONICAL_SUITE_RAW_PATH = coverage_raw_bindings.PYTHON_CANONICAL_SUITE_RAW_PATH
PYTHON_CANONICAL_SUITE_RETAINED_NAME = coverage_raw_bindings.PYTHON_CANONICAL_SUITE_RETAINED_NAME
PYTHON_CLI_INPUT = coverage_raw_bindings.PYTHON_CLI_INPUT
PYTHON_COVERAGE_ADAPTER_VERSION = coverage_raw_bindings.PYTHON_COVERAGE_ADAPTER_VERSION
PYTHON_RAW_PATH = coverage_raw_bindings.PYTHON_RAW_PATH
PYTHON_RETAINED_NAME = coverage_raw_bindings.PYTHON_RETAINED_NAME
RUST_RETAINED_NAME = coverage_raw_bindings.RUST_RETAINED_NAME
CPP_RETAINED_NAME = coverage_raw_bindings.CPP_RETAINED_NAME
JULIA_RETAINED_NAME = coverage_raw_bindings.JULIA_RETAINED_NAME
JULIA_BRIDGE_RETAINED_NAME = coverage_raw_bindings.JULIA_BRIDGE_RETAINED_NAME
CPP_COLLECTION_COMMAND_ID = coverage_raw_bindings.CPP_COLLECTION_COMMAND_ID
CPP_RAW_PATH = coverage_raw_bindings.CPP_RAW_PATH
CoverageArtifactError = coverage_raw_bindings.CoverageArtifactError
binding_for_bytes = coverage_raw_bindings.binding_for_bytes
normalized_raw_identities = coverage_raw_bindings.normalized_raw_identities
with_dotnet_raw_identity = coverage_raw_bindings.with_dotnet_raw_identity
raw_binding = coverage_raw_bindings.raw_binding
require_canonical_suite_raw_absent = coverage_raw_bindings.require_canonical_suite_raw_absent
receipt_raw_binding = coverage_raw_bindings.receipt_raw_binding
sha256_bytes = coverage_raw_bindings.sha256_bytes
updated_raw_binding = coverage_raw_bindings.updated_raw_binding

BASE_EVIDENCE_NAMES = coverage_round_state.BASE_EVIDENCE_NAMES
DOTNET_EVIDENCE_NAMES = coverage_round_state.DOTNET_EVIDENCE_NAMES
expected_evidence_names = coverage_round_state.expected_evidence_names
_evidence_names = coverage_round_state._evidence_names
known_evidence_extras = coverage_round_state.known_evidence_extras
evidence_has_dotnet = coverage_round_state.evidence_has_dotnet
retained_payloads = coverage_round_state.retained_payloads
write_sums = coverage_round_state.write_sums
validate_evidence_directory = coverage_round_state.validate_evidence_directory
_current_runtime = coverage_round_state.current_report_runtime
retain_new = coverage_round_state.retain_new
prepare_pending_directory = coverage_round_state.prepare_pending_directory
validate_output_root = coverage_raw_bindings.validate_output_root
observed_tool_versions = coverage_raw_bindings.observed_tool_versions
normalized_semantic_projection = coverage_raw_bindings.normalized_semantic_projection

DOTNET_PROJECT_COUNT = len(coverage_dotnet_build.project_names())
DOTNET_ARTIFACT_COUNT = len(coverage_dotnet_build.consumed_paths(Path()))
_SHA256_LENGTH = 64
DOTNET_LIFECYCLE_VERDICTS = {
    "fresh_raw_created": True,
    "post_collection_input_equal": True,
    "post_collection_restore_equal": True,
    "post_collection_restore_file_count": len(coverage_dotnet_build.restore_paths(Path())),
}


@dataclass(frozen=True, slots=True)
class NormalizationContext:
    receipts: Mapping[str, Mapping[str, object]]
    observations: Sequence[Mapping[str, object]]
    commands: Sequence[Mapping[str, object]]
    raw_report_identities: Mapping[str, object]


def dotnet_prebuild_input_fields(
    repository_root: Path,
    census: coverage_dotnet.DotnetCoverageCensus,
    execution: Mapping[str, object],
) -> Mapping[str, object]:
    coverage_round_state.require_safe_roots(repository_root)
    return coverage_dotnet_build.static_input_fields(repository_root, census, execution)


def dotnet_coverage_input_fields(
    repository_root: Path,
    census: coverage_dotnet.DotnetCoverageCensus,
    execution: Mapping[str, object],
    base_fields: Mapping[str, object],
) -> Mapping[str, object]:
    coverage_round_state.require_safe_roots(repository_root)
    static = coverage_dotnet_build.static_input_fields(repository_root, census, execution)
    prebuild_fields = {**base_fields, **static}
    prebuild_sha256 = sha256_bytes(rfc8785.dumps(cast(Any, prebuild_fields)))
    final = coverage_dotnet_build.final_input_fields(repository_root, prebuild_sha256)
    receipt = _object(final["dotnet_build_receipt"], ".NET build receipt")
    _validate_receipt_commands(receipt, execution)
    return {**static, **final}


def _validate_receipt_commands(
    receipt: Mapping[str, object], execution: Mapping[str, object]
) -> None:
    commands = {
        item.get("id"): item.get("argv")
        for item in active_commands(execution, ("dotnet_educational", "dotnet_optimized"))
    }
    observed = tuple(
        _object(receipt.get(field), f".NET receipt {field}").get("argv")
        for field in ("restore", "build")
    )
    expected = tuple(
        commands.get(command_id) for command_id in ("dotnet_restore_locked", "dotnet_build_release")
    )
    if observed != expected:
        raise CoverageArtifactError("retained .NET command argv differs")


def expected_cli_inputs(
    dotnet_active: bool, canonical_suite_active: bool = False
) -> tuple[str, ...]:
    """Order the Python inputs first (merged, then the canonical suite's own), then .NET."""

    python = (
        (PYTHON_CLI_INPUT, PYTHON_CANONICAL_SUITE_CLI_INPUT)
        if canonical_suite_active
        else (PYTHON_CLI_INPUT,)
    )
    return (*python, DOTNET_CLI_INPUT) if dotnet_active else python


def dotnet_lifecycle_verdicts() -> Mapping[str, object]:
    return DOTNET_LIFECYCLE_VERDICTS


def _bound_build_bytes(receipt_bytes: bytes, report_bytes: bytes) -> tuple[bytes, bytes]:
    """Validate a current run's build/report pair and actual pinned SDK."""
    try:
        receipt = _object(
            loads_unique_json(receipt_bytes.decode("utf-8", errors="strict")),
            ".NET build receipt",
        )
        report = _object(
            loads_unique_json(report_bytes.decode("utf-8", errors="strict")),
            "normalized report",
        )
    except (UnicodeError, StrictJsonError) as error:
        raise CoverageArtifactError("current .NET evidence is invalid") from error
    try:
        coverage_dotnet_receipt.validate_report_binding(receipt, receipt_bytes, report)
    except coverage_dotnet_receipt.ReceiptError as error:
        raise CoverageArtifactError("current .NET build/report bindings differ") from error
    if report_bytes != rfc8785.dumps(cast(Any, report)) or receipt_bytes != rfc8785.dumps(
        cast(Any, receipt)
    ):
        raise CoverageArtifactError("current .NET build/report bytes are not canonical")
    artifacts, prebuild = receipt.get("artifacts"), receipt.get("prebuild_input_sha256")
    if not isinstance(artifacts, list) or not isinstance(prebuild, str):
        raise CoverageArtifactError("current .NET build fields differ")
    try:
        coverage_dotnet_build.validate_authenticated_receipt(
            receipt, prebuild, artifacts, _current_runtime(report)
        )
    except (
        coverage_dotnet_build.DotnetBuildError,
        coverage_dotnet_receipt.ReceiptError,
    ) as error:
        raise CoverageArtifactError("current .NET receipt schema differs") from error
    return receipt_bytes, report_bytes


@dataclass(frozen=True, slots=True, init=False)
class RetainedBuildEvidence:
    """An immutable current-run receipt/report pair with runtime integrity checks.

    Construction accepts a directory, never caller-provided receipt or SDK fields.
    The canonical bytes remain bound together for the duration of one resolution.
    """

    _receipt_bytes: bytes
    _report_bytes: bytes

    def __init__(self, directory: Path) -> None:
        entries = validate_evidence_directory(directory, True, known_evidence_extras(directory))
        path = directory / coverage_dotnet_build.BUILD_EVIDENCE_NAMES[0]
        if path not in entries:
            raise CoverageArtifactError("retained .NET receipt is absent")
        receipt_bytes = path.read_bytes()
        report_bytes = (directory / "coverage-report.json").read_bytes()
        receipt_bytes, report_bytes = _bound_build_bytes(receipt_bytes, report_bytes)
        object.__setattr__(self, "_receipt_bytes", receipt_bytes)
        object.__setattr__(self, "_report_bytes", report_bytes)

    @property
    def receipt(self) -> Mapping[str, object]:
        return _object(loads_unique_json(self._receipt_bytes.decode("utf-8")), ".NET build receipt")

    @property
    def report(self) -> Mapping[str, object]:
        return _object(loads_unique_json(self._report_bytes.decode("utf-8")), "normalized report")

    @property
    def receipt_identity(self) -> str:
        return sha256_bytes(self._receipt_bytes)


def _bound_build_receipt(directory: Path, path: Path) -> Mapping[str, object]:
    if path != directory / coverage_dotnet_build.BUILD_EVIDENCE_NAMES[0]:
        raise CoverageArtifactError("retained .NET receipt path differs")
    return RetainedBuildEvidence(directory).receipt


def validate_retained_build_receipt(directory: Path) -> Mapping[str, object]:
    return RetainedBuildEvidence(directory).receipt


def validate_replay_evidence(
    directory: Path, dotnet_active: bool, extras: Sequence[str] = ()
) -> None:
    validate_evidence_directory(directory, dotnet_active, extras)
    if dotnet_active:
        _bound_build_receipt(directory, directory / coverage_dotnet_build.BUILD_EVIDENCE_NAMES[0])


def load_dotnet_artifact(
    repository_root: Path,
    raw_path: Path | None,
    active: bool,
) -> tuple[bytes | None, coverage_dotnet.DotnetCoverageReport | None]:
    expected = repository_root / DOTNET_RAW_PATH
    if active != (raw_path == expected):
        raise CoverageArtifactError("exact active .NET coverage input is required")
    if not active:
        return None, None
    census = coverage_dotnet.build_dotnet_census(repository_root)
    return coverage_dotnet.load_coverlet_report(
        repository_root,
        expected,
        census.reportable,
    )
