"""Rust quality-component activation and portable coverage input bindings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import rfc8785

from ..coverage_core import coverage_artifacts, coverage_source
from ..coverage_core.coverage_source import census_document
from ..coverage_dotnet import coverage_dotnet
from ..gate_registry import load_quality_components
from ..source_ownership.source_ownership import SourceOwnershipError, load_source_ownership
from . import coverage_rust, coverage_rust_roots

RUST_QUALITY_COMPONENT_ID = "rust_educational"
RUST_CARGO_MANIFEST_PATH = "src/rust/Cargo.toml"
RUST_CLI_INPUT = f"rust={coverage_rust.RUST_RAW_PATH}"
RUST_INPUT_PATHS = coverage_rust_roots.BASE_INPUT_PATHS
_RUST_COMMAND_FIELDS = {
    "activation_quality_component_id",
    "argv",
    "environment_id",
    "expected_exit",
    "id",
    "phase",
}


class RustCoverageInputBindingError(coverage_rust.RustCoverageError):
    rule_id = "COV001_RUST_POST_BIND_MUTATION"


class RustCoverageInputPathError(coverage_rust.RustCoverageError):
    rule_id = "COV001_INVALID_INPUT"


class RustDuplicateOwnerError(coverage_rust.RustCoverageError):
    """Expose the language-neutral duplicate-owner refusal through the Rust census."""

    rule_id = "COV001_DUPLICATE_OWNER"


@dataclass(frozen=True, slots=True)
class RustVerificationInput:
    repository_root: Path
    raw_path: Path | None
    source_ownership_path: Path
    component_ids: Sequence[str]
    engine_ids: Sequence[str]
    digests: Mapping[str, object]


def load_component_ids(repository_root: Path, registry_path: Path) -> tuple[str, ...]:
    """Return the quality-component denominator that activates Rust coverage."""

    return tuple(
        component.component_id
        for component in load_quality_components(registry_path, repository_root)
    )


def is_active(component_ids: Sequence[str]) -> bool:
    return RUST_QUALITY_COMPONENT_ID in component_ids


def expected_cli_inputs(
    dotnet_active: bool, rust_active: bool, canonical_suite_active: bool = False
) -> tuple[str, ...]:
    base = coverage_artifacts.expected_cli_inputs(dotnet_active, canonical_suite_active)
    return (*base, RUST_CLI_INPUT) if rust_active else base


def canonical_suite_active(commands: Sequence[Mapping[str, object]]) -> bool:
    """Whether the prepared verify command judges the subfloor from the canonical suite's report."""

    verify = commands[-1] if commands else None
    argv = verify.get("argv") if isinstance(verify, Mapping) else None
    return isinstance(argv, list) and coverage_artifacts.PYTHON_CANONICAL_SUITE_CLI_INPUT in argv


def _split_cli_inputs(argv: Sequence[str]) -> tuple[tuple[str, ...], list[str]]:
    observed: list[str] = []
    without_inputs: list[str] = []
    index = 0
    while index < len(argv):
        if argv[index] != "--input":
            without_inputs.append(argv[index])
            index += 1
            continue
        if index + 1 == len(argv):
            raise coverage_artifacts.CoverageArtifactError("coverage verify input is invalid")
        observed.append(argv[index + 1])
        index += 2
    return tuple(observed), without_inputs


def active_commands(
    execution: Mapping[str, object], engine_ids: Sequence[str], rust_active: bool
) -> tuple[Mapping[str, object], ...]:
    """Add the exact Rust verify input while preserving inactive command bytes."""

    if not rust_active:
        return coverage_artifacts.active_commands(execution, engine_ids)
    raw_commands = execution.get("commands")
    raw_verify = raw_commands[-1] if isinstance(raw_commands, list) and raw_commands else None
    raw_argv = raw_verify.get("argv") if isinstance(raw_verify, dict) else None
    if not isinstance(raw_argv, list) or not all(isinstance(item, str) for item in raw_argv):
        raise coverage_artifacts.CoverageArtifactError("coverage verify argv is invalid")
    raw_inputs, _raw_without_inputs = _split_cli_inputs(raw_argv)
    canonical_and_rust_inputs = (
        coverage_artifacts.PYTHON_CLI_INPUT,
        coverage_artifacts.PYTHON_CANONICAL_SUITE_CLI_INPUT,
        RUST_CLI_INPUT,
    )
    if raw_inputs != canonical_and_rust_inputs:
        raise coverage_artifacts.CoverageArtifactError("coverage verify input denominator differs")
    commands = coverage_artifacts.active_commands(execution, engine_ids)
    verify = dict(commands[-1])
    argv = verify.get("argv")
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        raise coverage_artifacts.CoverageArtifactError("coverage verify argv is invalid")
    observed, without_inputs = _split_cli_inputs(argv)
    dotnet_active = "dotnet_educational" in engine_ids
    expected = expected_cli_inputs(dotnet_active, True, True)
    artifact_inputs = (
        (*raw_inputs, coverage_artifacts.DOTNET_CLI_INPUT) if dotnet_active else raw_inputs
    )
    if observed != artifact_inputs:
        raise coverage_artifacts.CoverageArtifactError("coverage verify input denominator differs")
    try:
        output_index = without_inputs.index("--output-root")
    except ValueError as error:
        raise coverage_artifacts.CoverageArtifactError(
            "coverage verify output marker is absent"
        ) from error
    inputs = [token for item in expected for token in ("--input", item)]
    verify["argv"] = [
        *without_inputs[:output_index],
        *inputs,
        *without_inputs[output_index:],
    ]
    return (*commands[:-1], _rust_collection(execution), verify)


def _rust_collection(execution: Mapping[str, object]) -> Mapping[str, object]:
    """Validate the existing closed collector envelope without altering its argv."""

    rows = execution.get("admitted_language_commands")
    selected = (
        [
            row
            for row in rows
            if isinstance(row, dict)
            and row.get("activation_quality_component_id") == RUST_QUALITY_COMPONENT_ID
        ]
        if isinstance(rows, list)
        else []
    )
    if len(selected) != 1:
        raise coverage_artifacts.CoverageArtifactError("active Rust collection command is absent")
    collection = dict(cast(Mapping[str, object], selected[0]))
    collection_argv = collection.get("argv")
    if (
        execution.get("shell") is not False
        or set(collection) != _RUST_COMMAND_FIELDS
        or collection.get("environment_id") != "rust_coverage_child"
        or collection.get("expected_exit") != 0
        or collection.get("id") != "rust_llvm_cov_json"
        or collection.get("phase") != "before_verify"
        or not isinstance(collection_argv, list)
        or not collection_argv
        or collection_argv[0] != "cargo"
        or not all(isinstance(item, str) and item for item in collection_argv)
    ):
        raise coverage_artifacts.CoverageArtifactError("active Rust collection command differs")
    collection.pop("activation_quality_component_id")
    return collection


def build_census(
    repository_root: Path,
    source_ownership_path: Path,
    engine_ids: Sequence[str],
    decision: Mapping[str, object] | None = None,
    *,
    selected_engines: frozenset[str] | None = None,
) -> coverage_rust.RustCoverageCensus:
    """Build Rust coverage census under the current engine ownership projection."""

    try:
        if decision is not None:
            coverage_rust_roots.require_cov_roots(repository_root, decision)
        ownership = load_source_ownership(source_ownership_path, engine_ids)
        return coverage_rust.build_rust_census(
            repository_root, ownership, selected_engines=selected_engines
        )
    except coverage_rust.RustCoverageError:
        raise
    except SourceOwnershipError as error:
        message = str(error)
        if message in {
            "OWN103 duplicate source ownership path",
        } or message.startswith("OWN106 duplicate ownership for source:"):
            raise RustDuplicateOwnerError(message) from error
        raise coverage_rust.RustMissingSourceReportError(message) from error
    except (OSError, ValueError) as error:
        raise coverage_rust.RustMissingSourceReportError(str(error)) from error


def _file_identity(repository_root: Path, relative: str) -> Mapping[str, object]:
    return coverage_source.file_identity(
        repository_root, relative, coverage_rust.RustMissingSourceReportError, "Rust"
    )


def input_fields(
    repository_root: Path, census: coverage_rust.RustCoverageCensus
) -> Mapping[str, object]:
    """Bind complete Rust source, manifest, and denominator configuration."""

    return {
        "rust_coverage_adapter_version": coverage_rust.RUST_COVERAGE_ADAPTER_VERSION,
        "rust_coverage_input_files": tuple(
            _file_identity(repository_root, relative)
            for relative in coverage_rust_roots.input_paths(repository_root)
        ),
        "rust_coverage_nonreportable_manifest": _file_identity(
            repository_root, coverage_rust.RUST_NONREPORTABLE_PATH
        ),
        "rust_coverage_source_census": {
            "nonreportable": {"files": [{"path": row.path} for row in census.nonreportable]},
            "production": census_document(census.production),
            "reportable": census_document(census.reportable),
            "tests": census_document(census.tests),
        },
    }


def load_raw_report(
    request: RustVerificationInput,
) -> tuple[bytes | None, coverage_rust.RustCoverageReport | None]:
    """Load Rust raw evidence only for its quality-component activation."""

    active = is_active(request.component_ids)
    expected = request.repository_root / coverage_rust.RUST_RAW_PATH
    if active != (request.raw_path == expected):
        raise RustCoverageInputPathError("exact active Rust coverage input is required")
    if not active:
        return None, None
    census = build_census(
        request.repository_root, request.source_ownership_path, request.engine_ids
    )
    current_fields = input_fields(request.repository_root, census)
    if any(
        rfc8785.dumps(cast(Any, request.digests.get(key))) != rfc8785.dumps(cast(Any, value))
        for key, value in current_fields.items()
    ):
        raise RustCoverageInputBindingError("Rust coverage input differs")
    return coverage_rust.load_llvm_report(
        expected,
        census,
        request.repository_root / RUST_CARGO_MANIFEST_PATH,
    )


def coverage_contributions(
    dotnet_report: coverage_dotnet.DotnetCoverageReport | None,
    rust_report: coverage_rust.RustCoverageReport | None,
    engine_ids: Sequence[str],
) -> tuple[coverage_source.CoverageContribution, ...]:
    contributions = []
    if dotnet_report is not None:
        contributions.append(coverage_source.project_dotnet_coverage(dotnet_report, engine_ids))
    if rust_report is not None:
        contributions.append(
            coverage_rust.project_rust_coverage(
                rust_report,
                engine_ids,
                include_in_aggregate=RUST_QUALITY_COMPONENT_ID in engine_ids,
            )
        )
    return tuple(contributions)


def extra_evidence_names(
    raw_bytes: bytes | None,
    canonical_suite_bytes: bytes | None = None,
    cpp_bytes: bytes | None = None,
    julia_bytes: bytes | None = None,
    julia_bridge_bytes: bytes | None = None,
) -> tuple[str, ...]:
    """Name the retained extras in the order known_evidence_extras reports them."""

    reports = (
        (coverage_artifacts.PYTHON_CANONICAL_SUITE_RETAINED_NAME, canonical_suite_bytes),
        (coverage_rust.RUST_RETAINED_NAME, raw_bytes),
        (coverage_artifacts.CPP_RETAINED_NAME, cpp_bytes),
        (coverage_artifacts.JULIA_RETAINED_NAME, julia_bytes),
        (coverage_artifacts.JULIA_BRIDGE_RETAINED_NAME, julia_bridge_bytes),
    )
    return tuple(name for name, content in reports if content is not None)


def add_retained_payload(payloads: dict[str, bytes], raw_bytes: bytes | None) -> None:
    if raw_bytes is not None:
        payloads[coverage_rust.RUST_RETAINED_NAME] = raw_bytes


def retained_bytes_match(directory: Path, raw_bytes: bytes | None) -> bool:
    return (
        raw_bytes is None
        or (directory / coverage_rust.RUST_RETAINED_NAME).read_bytes() == raw_bytes
    )


def validate_replay_evidence(
    directory: Path,
    dotnet_bytes: bytes | None,
    rust_bytes: bytes | None,
    *,
    canonical_suite_bytes: bytes | None = None,
    cpp_bytes: bytes | None = None,
) -> None:
    coverage_artifacts.validate_replay_evidence(
        directory,
        dotnet_bytes is not None,
        extra_evidence_names(rust_bytes, canonical_suite_bytes, cpp_bytes),
    )


def raw_report_identity(
    raw_bytes: bytes, report: coverage_rust.RustCoverageReport
) -> Mapping[str, object]:
    return {
        "adapter_version": report.adapter_version,
        "format_version": report.format_version,
        "path": coverage_rust.RUST_RAW_PATH,
        "raw_sha256": coverage_artifacts.sha256_bytes(raw_bytes),
        "retained_name": coverage_rust.RUST_RETAINED_NAME,
        "semantic_sha256": coverage_artifacts.sha256_bytes(
            coverage_rust.semantic_llvm_report(report)
        ),
        "tool_version": report.tool_version,
    }


def raw_report_identities(
    repository_root: Path,
    python_input: tuple[bytes, Mapping[str, object]],
    dotnet_input: tuple[bytes | None, coverage_dotnet.DotnetCoverageReport | None],
    rust_input: tuple[bytes | None, coverage_rust.RustCoverageReport | None],
    canonical_suite: tuple[bytes, Mapping[str, object]] | None = None,
) -> Mapping[str, object]:
    python_raw_bytes, python_document = python_input
    dotnet_raw_bytes, dotnet_report = dotnet_input
    rust_raw_bytes, rust_report = rust_input
    canonical_suite_identity = (
        None
        if canonical_suite is None
        else (
            canonical_suite[0],
            coverage_artifacts.sha256_bytes(
                coverage_source.semantic_python_report(canonical_suite[1])
            ),
        )
    )
    identities = coverage_artifacts.normalized_raw_identities(
        python_raw_bytes,
        coverage_artifacts.sha256_bytes(coverage_source.semantic_python_report(python_document)),
        canonical_suite_identity,
    )
    if dotnet_raw_bytes is not None and dotnet_report is not None:
        identities = coverage_artifacts.with_dotnet_raw_identity(
            identities,
            dotnet_raw_bytes,
            coverage_artifacts.sha256_bytes(
                coverage_dotnet.semantic_coverlet_report(repository_root, dotnet_raw_bytes)
            ),
            dotnet_report.adapter_version,
            dotnet_report.tool_version,
        )
    return with_raw_report_identity(identities, rust_raw_bytes, rust_report)


def with_raw_report_identity(
    identities: Mapping[str, object],
    raw_bytes: bytes | None,
    report: coverage_rust.RustCoverageReport | None,
) -> Mapping[str, object]:
    if raw_bytes is None or report is None:
        if raw_bytes is not None or report is not None:
            raise coverage_artifacts.CoverageArtifactError("partial Rust raw identity")
        return identities
    return {**identities, "rust": raw_report_identity(raw_bytes, report)}


def with_observed_tool_versions(
    observed: Mapping[str, object], raw_identities: Mapping[str, object]
) -> Mapping[str, object]:
    raw_rust = raw_identities.get("rust")
    if not isinstance(raw_rust, dict):
        return observed
    return {
        **observed,
        "cargo_llvm_cov": raw_rust.get("tool_version"),
        "llvm_coverage_export": raw_rust.get("format_version"),
        "rust_coverage_adapter": raw_rust.get("adapter_version"),
    }
