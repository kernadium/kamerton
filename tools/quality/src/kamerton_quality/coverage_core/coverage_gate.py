from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import rfc8785

from ..coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from ..coverage_rust import coverage_rust_input
from ..gate_registry import load_engine_ids, load_json_object
from . import coverage_architecture as coverage_arch
from . import coverage_artifacts, coverage_source
from . import coverage_language_inputs as _coverage_language_inputs
from .coverage_floor_report import (
    ENGINE_MINIMUM_BASIS_POINTS,
    disclose_mojo_not_measured,
    floor_lines,
    state,
)
from .coverage_guarantees import CoverageGuaranteeError, verify_coverage_guarantees
from .coverage_language_inputs import verify_python_configuration as _verify_python_configuration

CANONICAL_REFERENCE_MINIMUM_BASIS_POINTS = 9834
CANONICAL_REFERENCE_SOURCE_ROOT = "canonical-reference/src/kamerton_canonical"
DOTNET_ENGINE_ID = "dotnet_educational"
DOTNET_OPTIMIZED_ENGINE_ID = "dotnet_optimized"
CensusFile = coverage_source.CensusFile
CoverageCounts = coverage_source.CoverageCounts


class CoverageError(ValueError):
    def __init__(self, rule_id: str, message: str) -> None:
        super().__init__(f"{rule_id}: {message}")
        self.rule_id = rule_id


@dataclass(frozen=True, slots=True)
class PythonRawReports:
    """One round's merged Python raw report and the canonical suite's own raw report.

    The merged report supplies every file result, the aggregate and the engine totals. The
    canonical-reference subfloor is judged from ``canonical_suite`` alone. ``judged_report`` names
    that report's retained file when the round wrote one; a profile
    whose single Python report is the canonical suite's own passes it twice and names no file.
    The decision member supplies the already authenticated round policy for a declared merged-
    report component subfloor. It is not serialized into raw reports or a new evidence schema;
    isolated count fixtures may omit it, and current recipe authentication stays separate.
    """

    merged: Mapping[str, object]
    canonical_suite: Mapping[str, object]
    judged_report: str | None = None
    decision: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class CoveragePaths:
    checker_registry_path: Path
    configuration_path: Path
    decision_path: Path
    engine_registry_path: Path
    quality_lock_path: Path
    quality_registry_path: Path
    source_ownership_path: Path


def canonical_json_bytes(document: object) -> bytes:
    return rfc8785.dumps(cast(Any, document))


sha256_bytes = coverage_artifacts.sha256_bytes


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_coverage_decision(paths: CoveragePaths) -> Mapping[str, object]:
    decision = load_json_object(paths.decision_path)
    decision_bytes = paths.decision_path.read_bytes()
    if decision_bytes.endswith(b"\n") or canonical_json_bytes(decision) != decision_bytes:
        raise CoverageError("COV001_TAMPERED_DECISION", "COV-001 is not canonical")
    try:
        verify_coverage_guarantees(decision)
    except (CoverageGuaranteeError, AttributeError, TypeError) as error:
        raise CoverageError(
            "COV001_TAMPERED_DECISION", f"COV-001 guarantee differs: {error}"
        ) from error
    _verify_python_configuration(paths.configuration_path, decision)
    return decision


def _execution_context_fields(
    repository_root: Path, decision: Mapping[str, object]
) -> Mapping[str, object]:
    execution_policy = _mapping(decision.get("execution"), "decision.execution")
    _mapping(execution_policy.get("test_reuse"), "decision.execution.test_reuse")
    # A different source/runtime/configuration is a different generation, not a
    # semantic mismatch to be concealed when an old directory is recollected.
    capture_context = cast(
        Callable[[Path], Mapping[str, object]],
        import_module(
            "kamerton_quality.coverage_evidence.coverage_observations"
        ).current_reuse_context,
    )
    context = dict(capture_context(repository_root))
    context.pop("local_environment_sha256")
    return {"test_execution_context_sha256": sha256_bytes(canonical_json_bytes(context))}


def _quality_collection_sha256(path: Path) -> str:
    """Bind every registry collection input, not the post-measurement floor judgement."""
    registry = load_json_object(path)
    collection = {
        name: value for name, value in registry.items() if name != "shared_component_minimums"
    }
    return sha256_bytes(canonical_json_bytes(collection))


def coverage_input(
    repository_root: Path,
    paths: CoveragePaths,
    *,
    prebuild: bool = False,
    architecture_binding: coverage_arch.ArchitectureBinding | None = None,
) -> tuple[str, Mapping[str, object], tuple[CensusFile, ...], tuple[CensusFile, ...]]:
    decision = load_coverage_decision(paths)
    engine_ids = load_engine_ids(paths.engine_registry_path, repository_root=repository_root)
    quality_component_ids = coverage_rust_input.load_component_ids(
        repository_root, paths.quality_registry_path
    )
    production, tests = build_census(
        repository_root, decision, paths.source_ownership_path, engine_ids
    )
    digests: dict[str, object] = {
        "checker_registry_sha256": sha256_file(paths.checker_registry_path),
        "cov_001_decision_sha256": sha256_file(paths.decision_path),
        "engine_registry_sha256": sha256_file(paths.engine_registry_path),
        "python_coverage_configuration_sha256": sha256_file(paths.configuration_path),
        "quality_lock_sha256": sha256_file(paths.quality_lock_path),
        "quality_registry_sha256": _quality_collection_sha256(paths.quality_registry_path),
        "source_census_sha256": sha256_bytes(canonical_json_bytes(census_document(production))),
        "source_ownership_registry_sha256": sha256_file(paths.source_ownership_path),
        "test_census_sha256": sha256_bytes(canonical_json_bytes(census_document(tests))),
    }
    digests.update(_execution_context_fields(repository_root, decision))
    digests.update(
        import_module(
            "kamerton_quality.coverage_execution.coverage_python_core_policy"
        ).input_fields(
            repository_root,
            engine_ids,
        )
    )
    digests.update(
        _coverage_language_inputs.registered_input_fields(
            repository_root,
            paths,
            engine_ids,
            quality_component_ids,
            decision,
        )
    )
    try:
        dotnet_active = coverage_artifacts.dotnet_pair_active(engine_ids)
        if engine_ids:
            digests.update(
                coverage_arch.input_fields(repository_root, engine_ids, architecture_binding)
            )
        if dotnet_active:
            coverage_dotnet.require_cov_ownership(decision)
            dotnet_census = coverage_dotnet.build_dotnet_census(repository_root)
            execution = _mapping(decision.get("execution"), "decision.execution")
            dotnet_fields = (
                coverage_artifacts.dotnet_prebuild_input_fields(
                    repository_root, dotnet_census, execution
                )
                if prebuild
                else coverage_artifacts.dotnet_coverage_input_fields(
                    repository_root, dotnet_census, execution, digests
                )
            )
            digests.update(dotnet_fields)
    except (
        coverage_artifacts.CoverageArtifactError,
        coverage_dotnet_build.DotnetBuildError,
        coverage_dotnet.DotnetCoverageError,
    ) as error:
        raise CoverageError(error.rule_id, str(error)) from error
    return sha256_bytes(canonical_json_bytes(digests)), digests, production, tests


def write_canonical_json(path: Path, document: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(document))


def _integer(summary: Mapping[str, object], field: str) -> int:
    value = summary.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CoverageError("COV001_BRANCH_DATA_MISSING", f"invalid summary.{field}")
    return value


def _coverage_counts(
    raw_file: Mapping[str, object], expected_excluded_lines: Sequence[int] = ()
) -> CoverageCounts:
    summary = _mapping(raw_file.get("summary"), "coverage file summary")
    required = ("covered_lines", "num_statements", "covered_branches", "num_branches")
    if any(field not in summary for field in required):
        raise CoverageError("COV001_BRANCH_DATA_MISSING", "statement or branch count is absent")
    counts = CoverageCounts(*(_integer(summary, field) for field in required))
    if (
        counts.covered_statements > counts.total_statements
        or counts.covered_branches > counts.total_branches
    ):
        raise CoverageError("COV001_INVALID_INPUT", "covered units exceed total units")
    if not coverage_source.exclusions_are_exact(
        raw_file.get("excluded_lines"),
        summary.get("excluded_lines"),
        tuple(expected_excluded_lines),
    ):
        raise CoverageError(
            "COV001_UNBOUND_EXCLUSION",
            "raw exclusions differ from the pinned type-scaffolding allowlist",
        )
    return counts


def _expected_type_scaffolding_exclusions(source_path: Path) -> tuple[int, ...]:
    try:
        analysis = coverage_source.analyze_coverage_source(source_path)
    except coverage_source.CoverageSourceError as error:
        raise CoverageError(error.rule_id, str(error)) from error
    if analysis.has_coverage_pragma:
        raise CoverageError("COV001_SOURCE_PRAGMA", f"coverage pragma in {source_path}")
    return analysis.excluded_lines


def passes_threshold(
    counts: CoverageCounts, minimum_basis_points: int, empty_rule: str = "COV001_EMPTY_DENOMINATOR"
) -> bool:
    if counts.total_units == 0:
        raise CoverageError(empty_rule, "coverage denominator is zero")
    return 10000 * counts.covered_units >= minimum_basis_points * counts.total_units


def require_command_exit(command_id: str, observed_exit: int, expected_exit: int) -> None:
    if observed_exit != expected_exit:
        raise CoverageError("COV001_COMMAND_FAILED", f"{command_id} exited {observed_exit}")


def _engine_documents(
    engine_ids: Sequence[str], engine_totals: Mapping[str, CoverageCounts]
) -> tuple[list[Mapping[str, object]], str]:
    engines: list[Mapping[str, object]] = [
        {
            "counts": coverage_source.counts_document(engine_totals[engine_id]),
            "engine_id": engine_id,
            "status": "passed"
            if passes_threshold(
                engine_totals[engine_id],
                ENGINE_MINIMUM_BASIS_POINTS,
                "COV001_ZERO_ENGINE_AFTER_ADMISSION",
            )
            else "failed",
        }
        for engine_id in engine_ids
    ]
    if not engines:
        return [], "not_applicable_empty_registry"
    status = "passed" if all(item["status"] == "passed" for item in engines) else "failed"
    return engines, status


def _protected_reference_document(
    counts: CoverageCounts, file_count: int, judged_report: str | None
) -> list[Mapping[str, object]]:
    if file_count == 0:
        return []
    if not passes_threshold(
        counts, CANONICAL_REFERENCE_MINIMUM_BASIS_POINTS, "COV001_CANONICAL_REFERENCE_BELOW"
    ):
        raise CoverageError(
            "COV001_CANONICAL_REFERENCE_BELOW", "canonical-reference coverage is below 98.34%"
        )
    row: dict[str, object] = {
        "component_id": "canonical_reference",
        "counts": coverage_source.counts_document(counts),
        "status": "passed",
    }
    if judged_report is not None:
        row["judged_report"] = judged_report
    return [row]


def _in_canonical_reference(path: str) -> bool:
    return path == CANONICAL_REFERENCE_SOURCE_ROOT or path.startswith(
        f"{CANONICAL_REFERENCE_SOURCE_ROOT}/"
    )


def _canonical_suite_counts(
    census_file: CensusFile,
    canonical_suite_files: Mapping[str, object],
    merged: CoverageCounts,
    expected_excluded_lines: Sequence[int],
) -> CoverageCounts:
    """Count one canonical file from the canonical suite's report, a subset of the merged one."""

    counts = _coverage_counts(
        _mapping(canonical_suite_files[census_file.path], census_file.path),
        expected_excluded_lines,
    )
    if (
        counts.covered_statements > merged.covered_statements
        or counts.covered_branches > merged.covered_branches
    ):
        raise CoverageError(
            "COV001_INVALID_INPUT",
            f"canonical-suite coverage exceeds the merged report for {census_file.path}",
        )
    return counts


def _normalized_python_files(
    raw_document: Mapping[str, object],
    production: Sequence[CensusFile],
    engine_ids: Sequence[str],
) -> Mapping[str, object]:
    meta = _mapping(raw_document.get("meta"), "coverage meta")
    if meta.get("version") != "7.18.0":
        raise CoverageError("COV001_TOOL_VERSION", "raw coverage version differs")
    if meta.get("branch_coverage") is not True:
        raise CoverageError("COV001_BRANCH_DATA_MISSING", "branch coverage is disabled")
    raw_files = _mapping(raw_document.get("files"), "coverage files")
    normalized = {_contained_relative(path): value for path, value in raw_files.items()}
    if set(normalized) != {file.path for file in production}:
        raise CoverageError("COV001_MISSING_SOURCE_REPORT", "raw report and source census differ")
    allowed = {"shared", *(f"engine:{engine_id}" for engine_id in engine_ids)}
    if any(file.owner not in allowed for file in production):
        raise CoverageError("COV001_UNCLASSIFIED_SOURCE", "source owner is not admitted")
    return normalized


def evaluate_raw_report(
    repository_root: Path,
    reports: PythonRawReports,
    production: Sequence[CensusFile],
    engine_ids: Sequence[str],
    contributions: Sequence[coverage_source.CoverageContribution] = (),
) -> Mapping[str, object]:
    retention = import_module("kamerton_quality.coverage_evidence.coverage_retention_results")
    normalized_files = _normalized_python_files(reports.merged, production, engine_ids)
    canonical_suite_files = _normalized_python_files(
        reports.canonical_suite, production, engine_ids
    )
    canonical_suite_totals = CoverageCounts(0, 0, 0, 0)
    reference_file_count = 0
    projected = retention.merge_admitted_contributions(contributions, engine_ids)
    totals = projected.counts
    engine_totals = dict(projected.engine_counts)
    owner_names = [*(file.owner for file in production), *projected.owners]
    mojo_admission, measured_engine_ids = _coverage_language_inputs.read_mojo_admission(
        repository_root, reports.decision, engine_ids, owner_names
    )
    file_results = list(projected.files)
    missing_engine_ids = coverage_source.missing_engine_ids(tuple(owner_names), measured_engine_ids)
    if missing_engine_ids:
        raise CoverageError(
            "COV001_ENGINE_REPORT_MISSING",
            f"registered engines lack owned reports: {sorted(missing_engine_ids)}",
        )
    for census_file in production:
        expected_excluded_lines = _expected_type_scaffolding_exclusions(
            repository_root / census_file.path
        )
        counts = _coverage_counts(
            _mapping(normalized_files[census_file.path], census_file.path),
            expected_excluded_lines,
        )
        totals += counts
        if _in_canonical_reference(census_file.path):
            canonical_suite_totals += _canonical_suite_counts(
                census_file, canonical_suite_files, counts, expected_excluded_lines
            )
            reference_file_count += 1
        if census_file.owner.startswith("engine:"):
            engine_id = census_file.owner.removeprefix("engine:")
            engine_totals[engine_id] += counts
        file_results.append(
            {
                "counts": coverage_source.counts_document(counts),
                "owner": census_file.owner,
                "path": census_file.path,
            }
        )
    reference = (
        (canonical_suite_totals, CANONICAL_REFERENCE_MINIMUM_BASIS_POINTS)
        if reference_file_count
        else None
    )
    benchmark, benchmark_counts = retention.benchmark_floor(reports.decision, file_results)
    component_figures = retention.benchmark_component_figures(benchmark, benchmark_counts)
    state(floor_lines(engine_totals, measured_engine_ids, reference, component_figures))
    engines, engine_status = _engine_documents(measured_engine_ids, engine_totals)
    if totals.total_units == 0:
        raise CoverageError("COV001_EMPTY_DENOMINATOR", "coverage measured no executable units")
    result: dict[str, object] = {
        "aggregate": {
            "counts": coverage_source.counts_document(totals),
        },
        "engine_floor_status": engine_status,
        "engines": engines,
        "files": file_results,
        "protected_source_subfloors": _protected_reference_document(
            canonical_suite_totals, reference_file_count, reports.judged_report
        ),
        "status": "passed" if engine_status != "failed" else "failed",
    }
    if projected.language_totals:
        result["language_totals"] = list(projected.language_totals)
    disclose_mojo_not_measured(result, engine_ids, mojo_admission)
    retention.append_benchmark_floor(result, benchmark, benchmark_counts)
    return result


_string_array = _coverage_language_inputs._string_array
_contained_relative = _coverage_language_inputs._contained_relative
_regular_python_files = _coverage_language_inputs._regular_python_files
_classify_repository_python = _coverage_language_inputs._classify_repository_python
build_census = _coverage_language_inputs.build_census
census_document = coverage_source.census_document
write_census = _coverage_language_inputs.write_census
_mapping = _coverage_language_inputs._mapping
