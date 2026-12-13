"""C++ quality-component activation, collection commands, and portable coverage input bindings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import rfc8785

from ..coverage_core import coverage_artifacts
from ..coverage_core.coverage_source import CoverageContribution, census_document, file_identity
from ..gate_registry import load_json_object, load_quality_components
from ..source_ownership.source_ownership import SourceOwnershipError, load_source_ownership
from ..source_ownership.source_ownership_roots import (
    HARDWARE_LIMITS_COMPONENT_ID,
    hardware_limits_selected,
)
from . import coverage_cpp, coverage_cpp_environment
from .coverage_cpp import CppCoverageCensus, CppCoverageReport
from .coverage_cpp_build_inputs import build_input_paths

CPP_QUALITY_COMPONENT_ID = "cpp_hip"
CPP_ENGINE_ID = "cpp_hip"
CPP_CLI_INPUT = f"cpp={coverage_cpp.CPP_RAW_PATH}"
CPP_HIP_COMMAND_IDS = (
    "cpp_coverage_configure",
    "cpp_coverage_build",
    "cpp_coverage_test",
)
CPP_KOKKOS_COMMAND_IDS = (
    "cpp_kokkos_coverage_configure",
    "cpp_kokkos_coverage_build",
    "cpp_kokkos_coverage_test",
)
CPP_EXPORT_COMMAND_IDS = (
    "cpp_coverage_merge",
    "cpp_llvm_cov_json",
)
CPP_FAMILY_COMMAND_IDS = (
    *CPP_HIP_COMMAND_IDS,
    *CPP_KOKKOS_COMMAND_IDS,
    *CPP_EXPORT_COMMAND_IDS,
)
CPP_DIAGNOSTIC_COMMAND_IDS = tuple(
    f"hardware_limits_{route}_coverage_{phase}"
    for route in ("cpu", "rocm")
    for phase in ("configure", "build", "test")
)
CPP_ALL_COMMAND_IDS = frozenset((*CPP_FAMILY_COMMAND_IDS, *CPP_DIAGNOSTIC_COMMAND_IDS))
CPP_PROFILE_DIRECTORY = "build/coverage/cpp/profiles"
CPP_PROFILE_LIST = "build/coverage/cpp/profile-list.txt"
_COMMAND_FIELDS = frozenset(
    {"activation_quality_component_id", "argv", "environment_id", "expected_exit", "id", "phase"}
)


class CppCoverageInputBindingError(coverage_cpp.CppCoverageError):
    rule_id = "COV001_CPP_POST_BIND_MUTATION"


class CppCoverageInputPathError(coverage_cpp.CppCoverageError):
    rule_id = "COV001_INVALID_INPUT"


class CppDuplicateOwnerError(coverage_cpp.CppCoverageError):
    """Expose the language-neutral duplicate-owner refusal through the C++ census."""

    rule_id = "COV001_DUPLICATE_OWNER"


@dataclass(frozen=True, slots=True)
class CppVerificationInput:
    repository_root: Path
    raw_path: Path | None
    source_ownership_path: Path
    component_ids: Sequence[str]
    engine_ids: Sequence[str]
    digests: Mapping[str, object]
    toolchain: Mapping[str, object] | None = None


def load_component_ids(repository_root: Path, registry_path: Path) -> tuple[str, ...]:
    """Return the quality-component denominator that activates C++ coverage."""

    return tuple(
        component.component_id
        for component in load_quality_components(registry_path, repository_root)
    )


def is_active(component_ids: Sequence[str]) -> bool:
    return CPP_QUALITY_COMPONENT_ID in component_ids


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise coverage_artifacts.CoverageArtifactError(f"{label} is not an object")
    return cast(Mapping[str, object], value)


def _admitted_row(raw: object, command_id: str) -> dict[str, object]:
    row = dict(_object(raw, "admitted C++ command"))
    export = command_id == CPP_EXPORT_COMMAND_IDS[-1]
    fields = _COMMAND_FIELDS | ({"stdout_path"} if export else frozenset())
    argv = row.get("argv")
    valid = (
        frozenset(row) == fields
        and row.get("id") == command_id
        and row.get("activation_quality_component_id") == _command_component(command_id)
        and row.get("environment_id") == coverage_cpp_environment.CPP_ENVIRONMENT_ID
        and row.get("expected_exit") == 0
        and row.get("phase") == "before_verify"
        and isinstance(argv, list)
        and bool(argv)
        and all(isinstance(item, str) and item for item in argv)
        and (not export or row.get("stdout_path") == coverage_cpp.CPP_RAW_PATH)
    )
    if not valid:
        raise coverage_artifacts.CoverageArtifactError(f"active C++ command differs: {command_id}")
    row.pop("activation_quality_component_id")
    return row


def _command_component(command_id: str) -> str:
    if command_id in CPP_DIAGNOSTIC_COMMAND_IDS:
        return HARDWARE_LIMITS_COMPONENT_ID
    return "cpp_kokkos" if command_id in CPP_KOKKOS_COMMAND_IDS else CPP_QUALITY_COMPONENT_ID


def admitted_commands(
    execution: Mapping[str, object], *, diagnostics_active: bool = False
) -> tuple[Mapping[str, object], ...]:
    """Select the registered two-engine C++ family collection in its exact decision order."""

    rows = execution.get("admitted_language_commands")
    selected = [
        row
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict)
        and row.get("activation_quality_component_id")
        in {CPP_QUALITY_COMPONENT_ID, "cpp_kokkos", HARDWARE_LIMITS_COMPONENT_ID}
    ]
    command_ids: tuple[str, ...] = CPP_FAMILY_COMMAND_IDS
    if diagnostics_active:
        command_ids = (*command_ids[:-2], *CPP_DIAGNOSTIC_COMMAND_IDS, *command_ids[-2:])
    if execution.get("shell") is not False or len(selected) != len(command_ids):
        raise coverage_artifacts.CoverageArtifactError("active C++ collection commands are absent")
    return tuple(
        _admitted_row(raw, command_id)
        for raw, command_id in zip(selected, command_ids, strict=True)
    )


def expected_cli_inputs(base: Sequence[str], cpp_active: bool) -> tuple[str, ...]:
    """Append the C++ export after every earlier verify input when C++ is active."""

    return (*base, CPP_CLI_INPUT) if cpp_active else tuple(base)


def with_cpp_commands(
    commands: Sequence[Mapping[str, object]],
    execution: Mapping[str, object],
    cpp_active: bool,
    *,
    multi_engine: bool = False,
    diagnostics_active: bool = False,
) -> tuple[Mapping[str, object], ...]:
    """Run the C++ collection immediately before verify and hand verify its raw export."""

    if not cpp_active:
        if multi_engine or diagnostics_active:
            raise coverage_artifacts.CoverageArtifactError("Kokkos requires active C++ coverage")
        return tuple(commands)
    if not multi_engine:
        raise coverage_artifacts.CoverageArtifactError(
            "C++ coverage requires both cpp_hip and cpp_kokkos"
        )
    if not commands:
        raise coverage_artifacts.CoverageArtifactError("coverage commands are invalid")
    verify = dict(commands[-1])
    argv = verify.get("argv")
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        raise coverage_artifacts.CoverageArtifactError("coverage verify argv is invalid")
    if any(item.startswith("cpp=") for item in argv) or "--output-root" not in argv:
        raise coverage_artifacts.CoverageArtifactError("coverage verify input denominator differs")
    marker = argv.index("--output-root")
    verify["argv"] = [*argv[:marker], "--input", CPP_CLI_INPUT, *argv[marker:]]
    selected = admitted_commands(execution, diagnostics_active=diagnostics_active)
    return (*commands[:-1], *selected, verify)


def cpp_active_in(commands: Sequence[Mapping[str, object]]) -> bool:
    """Whether the prepared verify command consumes the C++ export."""

    verify = commands[-1] if commands else None
    argv = verify.get("argv") if isinstance(verify, Mapping) else None
    return isinstance(argv, list) and CPP_CLI_INPUT in argv


def build_census(
    repository_root: Path, source_ownership_path: Path, engine_ids: Sequence[str]
) -> CppCoverageCensus:
    """Build the C++ coverage census under the current engine ownership projection."""

    try:
        if ("cpp_hip" in engine_ids) != ("cpp_kokkos" in engine_ids):
            raise coverage_cpp.CppMissingSourceReportError(
                "C++ coverage requires both cpp_hip and cpp_kokkos"
            )
        coverage_cpp_environment.require_cov_roots(
            load_json_object(repository_root / "spec/decisions/COV-001.json"),
            diagnostics_active=hardware_limits_selected(repository_root),
        )
        ownership = load_source_ownership(source_ownership_path, engine_ids)
        return coverage_cpp.build_cpp_census(repository_root, ownership)
    except coverage_cpp.CppCoverageError:
        raise
    except SourceOwnershipError as error:
        message = str(error)
        if message == "OWN103 duplicate source ownership path" or message.startswith(
            "OWN106 duplicate ownership for source:"
        ):
            raise CppDuplicateOwnerError(message) from error
        raise coverage_cpp.CppMissingSourceReportError(message) from error
    except (OSError, ValueError) as error:
        raise coverage_cpp.CppMissingSourceReportError(str(error)) from error


def _input_identity(repository_root: Path, relative: str) -> Mapping[str, object]:
    return file_identity(repository_root, relative, coverage_cpp.CppMissingSourceReportError, "C++")


def input_fields(repository_root: Path, census: CppCoverageCensus) -> Mapping[str, object]:
    """Bind the complete C++ source census, configuration inputs and nonreportable manifest."""

    return {
        "cpp_coverage_adapter_version": coverage_cpp.CPP_COVERAGE_ADAPTER_VERSION,
        "cpp_coverage_input_files": tuple(
            _input_identity(repository_root, relative)
            for relative in build_input_paths(repository_root)
        ),
        "cpp_coverage_nonreportable_manifest": _input_identity(
            repository_root, coverage_cpp.CPP_NONREPORTABLE_PATH
        ),
        "cpp_coverage_source_census": {
            "nonreportable": {"files": [{"path": row.path} for row in census.nonreportable]},
            "production": census_document(census.production),
            "reportable": census_document(census.reportable),
            "tests": census_document(census.tests),
        },
    }


def load_raw_report(
    request: CppVerificationInput,
) -> tuple[bytes | None, CppCoverageReport | None]:
    """Load C++ raw evidence only for its quality-component activation."""

    active = is_active(request.component_ids)
    expected = request.repository_root / coverage_cpp.CPP_RAW_PATH
    if active != (request.raw_path == expected):
        raise CppCoverageInputPathError("exact active C++ coverage input is required")
    if not active:
        return None, None
    census = build_census(
        request.repository_root, request.source_ownership_path, request.engine_ids
    )
    require_bound_inputs(request.repository_root, census, request.digests)
    return coverage_cpp.load_llvm_report(expected, census, request.repository_root)


def require_bound_inputs(
    repository_root: Path, census: CppCoverageCensus, digests: Mapping[str, object]
) -> None:
    """Require census, configuration inputs and manifest to equal their precollection binding."""

    current_fields = input_fields(repository_root, census)
    if any(
        rfc8785.dumps(cast(Any, digests.get(key))) != rfc8785.dumps(cast(Any, value))
        for key, value in current_fields.items()
    ):
        raise CppCoverageInputBindingError("C++ coverage input differs")


def observed_tool_versions(request: CppVerificationInput) -> Mapping[str, str] | None:
    """Observe the attested C++ tools against the decision's ``toolchain.cpp`` pins."""

    if not is_active(request.component_ids):
        return None
    if request.toolchain is None:
        raise CppCoverageInputPathError("the C++ toolchain pins are absent")
    host = coverage_cpp_environment.attested_host(request.repository_root)
    return coverage_cpp_environment.require_toolchain(host, request.toolchain)


def coverage_contributions(
    report: CppCoverageReport | None, engine_ids: Sequence[str]
) -> tuple[CoverageContribution, ...]:
    """Project C++ units; they enter the enforced aggregate only once cpp_hip is registered."""

    if report is None:
        return ()
    return (
        coverage_cpp.project_cpp_coverage(
            report, engine_ids, include_in_aggregate=CPP_ENGINE_ID in engine_ids
        ),
    )


def raw_report_identity(
    raw_bytes: bytes, report: CppCoverageReport, tool_versions: Mapping[str, str]
) -> Mapping[str, object]:
    return {
        "adapter_version": report.adapter_version,
        "format_version": report.format_version,
        "path": coverage_cpp.CPP_RAW_PATH,
        "raw_sha256": coverage_artifacts.sha256_bytes(raw_bytes),
        "retained_name": coverage_cpp.CPP_RETAINED_NAME,
        "semantic_sha256": coverage_artifacts.sha256_bytes(
            coverage_cpp.semantic_llvm_report(report)
        ),
        "tool_versions": dict(sorted(tool_versions.items())),
    }


def with_raw_report_identity(
    identities: Mapping[str, object],
    raw_bytes: bytes | None,
    report: CppCoverageReport | None,
    tool_versions: Mapping[str, str] | None,
) -> Mapping[str, object]:
    present = (raw_bytes is not None, report is not None, tool_versions is not None)
    if not any(present):
        return identities
    if not all(present):
        raise coverage_artifacts.CoverageArtifactError("partial C++ raw identity")
    return {
        **identities,
        "cpp": raw_report_identity(
            cast(bytes, raw_bytes),
            cast(CppCoverageReport, report),
            cast(Mapping[str, str], tool_versions),
        ),
    }


def with_observed_tool_versions(
    observed: Mapping[str, object], raw_identities: Mapping[str, object]
) -> Mapping[str, object]:
    raw_cpp = raw_identities.get("cpp")
    if not isinstance(raw_cpp, dict):
        return observed
    versions = raw_cpp.get("tool_versions")
    tools = cast(Mapping[str, object], versions) if isinstance(versions, dict) else {}
    return {
        **observed,
        "cpp_coverage_adapter": raw_cpp.get("adapter_version"),
        **{f"cpp_{name}": value for name, value in sorted(tools.items())},
        "llvm_cpp_coverage_export": raw_cpp.get("format_version"),
    }


def clear_stale_profiles(repository_root: Path) -> None:
    """Remove the previous round's raw profiles so the list holds only this round's.

    Only regular ``*.profraw`` files are removed; anything else in the directory is refused.
    """

    directory = repository_root / CPP_PROFILE_DIRECTORY
    if not directory.exists() and not directory.is_symlink():
        return
    if directory.is_symlink() or not directory.is_dir():
        raise coverage_cpp.CppStaleRawError("C++ raw-profile directory is unsafe")
    entries = tuple(directory.iterdir())
    if any(
        item.is_symlink() or not item.is_file() or item.suffix != ".profraw" for item in entries
    ):
        raise coverage_cpp.CppStaleRawError("C++ raw-profile directory holds a foreign entry")
    for item in entries:
        item.unlink()


def write_profile_list(repository_root: Path) -> Path:
    """Write every produced raw profile, sorted, as the merge command's input list."""

    directory = repository_root / CPP_PROFILE_DIRECTORY
    if directory.is_symlink() or not directory.is_dir():
        raise coverage_cpp.CppStaleRawError("the C++ collection produced no raw-profile directory")
    profiles = sorted(item.resolve(strict=True).as_posix() for item in directory.iterdir())
    if not profiles or any(
        not name.endswith(".profraw") or Path(name).parent != directory.resolve(strict=True)
        for name in profiles
    ):
        raise coverage_cpp.CppStaleRawError("the C++ collection produced no usable raw profiles")
    listing = repository_root / CPP_PROFILE_LIST
    if listing.is_symlink() or (listing.exists() and not listing.is_file()):
        raise coverage_cpp.CppStaleRawError("the C++ raw-profile list is unsafe")
    listing.write_text("".join(f"{name}\n" for name in profiles), encoding="utf-8")
    return listing


__all__ = [
    "CPP_CLI_INPUT",
    "CPP_ENGINE_ID",
    "CPP_EXPORT_COMMAND_IDS",
    "CPP_FAMILY_COMMAND_IDS",
    "CPP_HIP_COMMAND_IDS",
    "CPP_KOKKOS_COMMAND_IDS",
    "CPP_PROFILE_DIRECTORY",
    "CPP_PROFILE_LIST",
    "CPP_QUALITY_COMPONENT_ID",
    "CppCoverageInputBindingError",
    "CppCoverageInputPathError",
    "CppDuplicateOwnerError",
    "CppVerificationInput",
    "admitted_commands",
    "build_census",
    "build_input_paths",
    "clear_stale_profiles",
    "coverage_contributions",
    "cpp_active_in",
    "expected_cli_inputs",
    "input_fields",
    "is_active",
    "load_component_ids",
    "load_raw_report",
    "observed_tool_versions",
    "raw_report_identity",
    "require_bound_inputs",
    "with_cpp_commands",
    "with_observed_tool_versions",
    "with_raw_report_identity",
    "write_profile_list",
]
