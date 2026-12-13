"""Language report loading, replay and receipt validation for retained coverage evidence."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..coverage_core import coverage_artifacts as artifacts
from ..coverage_core import coverage_benchmark_floor, coverage_components, coverage_source
from ..coverage_core.coverage_gate import CoverageError, sha256_bytes
from ..coverage_cpp import coverage_cpp, coverage_cpp_input
from ..coverage_dotnet import coverage_dotnet
from ..coverage_julia import coverage_julia, coverage_julia_input
from ..coverage_rust import coverage_rust, coverage_rust_input
from ..gate_registry import load_json_object

if TYPE_CHECKING:
    from .coverage_evidence import RawReport, RetainedExtras, RetentionRequest


def _registry_denominators(repository_root: Path) -> tuple[set[str], set[str], set[str]]:
    evidence = importlib.import_module("kamerton_quality.coverage_evidence.coverage_evidence")

    registry = load_json_object(repository_root / "spec/checker-registry.json")
    checkers = registry.get("checkers")
    if not isinstance(checkers, list):
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "checker registry is invalid")
    checker_ids: set[str] = set()
    control_ids: set[str] = set()
    mutation_ids: set[str] = set()
    for raw_checker in checkers:
        checker = evidence._mapping(raw_checker, "checker registry entry")
        checker_id, control_id, mutations = (
            checker.get("checker_id"),
            checker.get("control_id"),
            checker.get("mutation_ids"),
        )
        if not isinstance(checker_id, str) or not isinstance(control_id, str):
            raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "checker IDs are invalid")
        if not isinstance(mutations, list) or not all(isinstance(item, str) for item in mutations):
            raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "mutation IDs are invalid")
        checker_ids.add(checker_id)
        control_ids.add(control_id)
        mutation_ids.update(cast(list[str], mutations))
    return checker_ids, control_ids, mutation_ids


def _validate_mutation_observations(raw_observations: object, expected_ids: set[str]) -> None:
    evidence = importlib.import_module("kamerton_quality.coverage_evidence.coverage_evidence")

    observations = evidence._mapping(raw_observations, "mutation observations")
    if set(observations) != expected_ids:
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "mutation denominator differs")
    for mutation_id, raw_observation in observations.items():
        observation = evidence._mapping(raw_observation, f"mutation {mutation_id}")
        argv = observation.get("argv")
        exact_fields = {"argv", "mutation_id", "observed_exit", "stderr"}
        valid_argv = isinstance(argv, list) and all(isinstance(item, str) for item in argv)
        if (
            set(observation) != exact_fields
            or not valid_argv
            or observation.get("mutation_id") != mutation_id
            or observation.get("observed_exit") != 1
            or observation.get("stderr") != f"{mutation_id}\n"
        ):
            raise CoverageError(
                "COV001_STALE_INTEGRITY_RECEIPT",
                f"mutation {mutation_id} was not observed",
            )


def load_integrity_receipt(
    path: Path,
    *,
    kind: str,
    repository_root: Path,
) -> Mapping[str, object]:
    """Require successful complete checks of this Git source, without a history ledger."""
    receipt = load_json_object(path)
    identity_fields = {"source_commit", "source_dirty", "build", "execution_scope"}
    if receipt.get("status") != "passed" or not identity_fields <= set(receipt):
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", f"stale receipt {path}")
    controls = importlib.import_module("kamerton_quality.checker_controls.checker_controls")
    expected = controls.integrity_input_fields(repository_root, development=False)
    if any(receipt.get(name) != value for name, value in expected.items()):
        raise CoverageError(
            "COV001_STALE_INTEGRITY_RECEIPT", f"source or build changed since {path}"
        )
    checker_ids, control_ids, mutation_ids = _registry_denominators(repository_root)
    if kind == "check":
        fields = identity_fields | {
            "checker_ids",
            "status",
            "test_file_count",
            "source_budget_controls",
            "source_exceptions",
        }
        count = receipt.get("test_file_count")
        valid = set(receipt) == fields and receipt.get("checker_ids") == sorted(checker_ids)
        valid = valid and isinstance(count, int) and not isinstance(count, bool) and count > 0
        valid = valid and all(
            isinstance(receipt.get(field), dict)
            for field in ("source_budget_controls", "source_exceptions")
        )
    elif kind == "mutation":
        fields = identity_fields | {
            "executed_control_ids",
            "executed_mutation_ids",
            "mutations",
            "status",
        }
        valid = (
            set(receipt) == fields
            and receipt.get("executed_control_ids") == sorted(control_ids)
            and receipt.get("executed_mutation_ids") == sorted(mutation_ids)
        )
        if valid:
            _validate_mutation_observations(receipt.get("mutations"), mutation_ids)
    else:
        raise CoverageError("COV001_INVALID_INPUT", f"unknown receipt kind {kind}")
    if not valid:
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", f"incomplete receipt {path}")
    return receipt


def _replayed_cpp_matches(
    directory: Path,
    cpp_input: coverage_cpp_input.CppVerificationInput | None,
    cpp_report: coverage_cpp.CppCoverageReport | None,
) -> Path:
    """Replay authenticates the retained C++ export by its governed semantic projection."""

    if cpp_input is None or cpp_report is None:
        return directory
    try:
        census = coverage_cpp_input.build_census(
            cpp_input.repository_root, cpp_input.source_ownership_path, cpp_input.engine_ids
        )
        _retained, retained_report = coverage_cpp.load_llvm_report(
            directory / coverage_cpp.CPP_RETAINED_NAME, census, cpp_input.repository_root
        )
    except coverage_cpp.CppCoverageError as error:
        raise CoverageError("COV001_TAMPERED_RAW", str(error)) from error
    if coverage_cpp.semantic_llvm_report(retained_report) != coverage_cpp.semantic_llvm_report(
        cpp_report
    ):
        raise CoverageError("COV001_TAMPERED_RAW", "retained C++ semantics differ from replay")
    return directory


def _load_dotnet(
    request: RetentionRequest,
) -> tuple[bytes | None, coverage_dotnet.DotnetCoverageReport | None]:
    try:
        return artifacts.load_dotnet_artifact(
            request.repository_root,
            request.dotnet_raw_path,
            artifacts.dotnet_pair_active(request.engine_ids),
        )
    except artifacts.CoverageArtifactError as error:
        raise CoverageError(error.rule_id, str(error)) from error
    except coverage_dotnet.DotnetCoverageError as error:
        raise CoverageError(error.rule_id, str(error)) from error


def _load_rust(
    request: RetentionRequest,
) -> tuple[bytes | None, coverage_rust.RustCoverageReport | None]:

    if request.rust_input is None:
        return None, None
    try:
        return coverage_rust_input.load_raw_report(request.rust_input)
    except coverage_rust.RustCoverageError as error:
        raise CoverageError(error.rule_id, str(error)) from error


def _replayed_julia_matches(
    directory: Path,
    request: coverage_julia_input.JuliaVerificationInput | None,
    report: coverage_julia_input.JuliaCollectedReports | None,
) -> Path:

    if request is None or report is None:
        return directory
    try:
        coverage_julia_input.replay_retained(directory, request, report)
    except (
        coverage_julia.JuliaCoverageError,
        coverage_cpp.CppCoverageError,
        artifacts.CoverageArtifactError,
    ) as error:
        raise CoverageError("COV001_TAMPERED_RAW", str(error)) from error
    return directory


def _load_julia(
    request: RetentionRequest,
) -> tuple[bytes | None, coverage_julia_input.JuliaCollectedReports | None]:

    if request.julia_input is None:
        if coverage_julia_input.is_active(request.engine_ids):
            raise CoverageError(
                "COV001_INVALID_INPUT", "active Julia native/bridge input is absent"
            )
        return None, None
    try:
        return coverage_julia_input.load_raw_report(request.julia_input)
    except (
        coverage_julia.JuliaCoverageError,
        coverage_cpp.CppCoverageError,
        artifacts.CoverageArtifactError,
    ) as error:
        raise CoverageError(error.rule_id, str(error)) from error


def _load_cpp(
    request: RetentionRequest,
) -> tuple[bytes | None, coverage_cpp.CppCoverageReport | None, Mapping[str, str] | None]:

    if request.cpp_input is None:
        return None, None, None
    try:
        raw_bytes, report = coverage_cpp_input.load_raw_report(request.cpp_input)
        versions = coverage_cpp_input.observed_tool_versions(request.cpp_input)
    except coverage_cpp.CppCoverageError as error:
        raise CoverageError(error.rule_id, str(error)) from error
    return raw_bytes, report, versions


def _require_retained_raws(
    retained: Path,
    raw_bytes: bytes,
    dotnet_raw_bytes: bytes | None,
    extras: RetainedExtras,
) -> None:
    evidence = importlib.import_module("kamerton_quality.coverage_evidence.coverage_evidence")

    canonical_suite = extras.canonical_suite
    if evidence.sha256_file(retained / "python-coverage.json") != sha256_bytes(raw_bytes):
        raise CoverageError("COV001_TAMPERED_RAW", "retained raw report differs")
    if canonical_suite is not None and evidence.sha256_file(
        retained / artifacts.PYTHON_CANONICAL_SUITE_RETAINED_NAME
    ) != sha256_bytes(canonical_suite[0]):
        raise CoverageError("COV001_TAMPERED_RAW", "retained canonical-suite report differs")
    if extras.cpp_raw_bytes is not None and evidence.sha256_file(
        retained / coverage_cpp.CPP_RETAINED_NAME
    ) != sha256_bytes(extras.cpp_raw_bytes):
        raise CoverageError("COV001_TAMPERED_RAW", "retained C++ LLVM report differs")
    if dotnet_raw_bytes is not None and evidence.sha256_file(
        retained / artifacts.DOTNET_RETAINED_NAME
    ) != sha256_bytes(dotnet_raw_bytes):
        raise CoverageError("COV001_TAMPERED_RAW", "retained Coverlet report differs")
    for name, content in (
        (artifacts.JULIA_RETAINED_NAME, extras.julia_raw_bytes),
        (artifacts.JULIA_BRIDGE_RETAINED_NAME, extras.julia_bridge_raw_bytes),
    ):
        if content is not None and evidence.sha256_file(retained / name) != sha256_bytes(content):
            raise CoverageError("COV001_TAMPERED_RAW", f"retained {name} report differs")


def _load_canonical_suite(
    request: RetentionRequest, commands: Sequence[Mapping[str, object]]
) -> RawReport | None:
    """Load the canonical suite's own report exactly when the prepared verify command names it."""
    evidence = importlib.import_module("kamerton_quality.coverage_evidence.coverage_evidence")

    expected = request.repository_root / artifacts.PYTHON_CANONICAL_SUITE_RAW_PATH
    active = coverage_rust_input.canonical_suite_active(commands)
    if active != (request.canonical_suite_raw_path == expected):
        raise CoverageError(
            "COV001_INVALID_INPUT", "exact active canonical-suite coverage input is required"
        )
    return cast("RawReport", evidence.load_raw_report(expected)) if active else None


def observed_tool_versions(
    raw_meta: Mapping[str, object], raw_report_identities: Mapping[str, object]
) -> Mapping[str, object]:
    return coverage_cpp_input.with_observed_tool_versions(
        coverage_rust_input.with_observed_tool_versions(
            artifacts.observed_tool_versions(raw_meta.get("version"), raw_report_identities),
            raw_report_identities,
        ),
        raw_report_identities,
    )


def contributions(
    engine_ids: Sequence[str],
    dotnet_report: coverage_dotnet.DotnetCoverageReport | None,
    rust_report: coverage_rust.RustCoverageReport | None,
    cpp_report: coverage_cpp.CppCoverageReport | None,
    julia_report: coverage_julia_input.JuliaCollectedReports | None,
) -> tuple[coverage_source.CoverageContribution, ...]:
    return tuple(
        sorted(
            (
                *coverage_julia_input.coverage_contributions(julia_report, engine_ids),
                *coverage_cpp_input.coverage_contributions(cpp_report, engine_ids),
                *coverage_rust_input.coverage_contributions(dotnet_report, rust_report, engine_ids),
            ),
            key=lambda item: item.language_id,
        )
    )


def evaluate_retained_reports(
    request: RetentionRequest,
    documents: tuple[Mapping[str, object], Mapping[str, object]],
    canonical_suite: RawReport | None,
    contributions: Sequence[coverage_source.CoverageContribution],
) -> Mapping[str, object]:
    """Judge authenticated merged and suite reports before retaining any evidence."""
    evidence = importlib.import_module("kamerton_quality.coverage_evidence.coverage_evidence")
    raw_document, decision = documents
    reports = (
        evidence.PythonRawReports(raw_document, raw_document, decision=decision)
        if canonical_suite is None
        else evidence.PythonRawReports(
            raw_document,
            canonical_suite[1],
            artifacts.PYTHON_CANONICAL_SUITE_RETAINED_NAME,
            decision,
        )
    )
    result = evidence.evaluate_raw_report(
        request.repository_root, reports, request.production, request.engine_ids, contributions
    )
    try:
        coverage_components.verify_component_floors(
            request.repository_root, decision, cast(dict[str, object], result)
        )
    except coverage_source.CoverageSourceError as error:
        raise CoverageError(error.rule_id, str(error)) from error
    if result["status"] != "passed":
        raise CoverageError(
            "COV001_COMPONENT_BELOW",
            "a component is below its fixed coverage minimum. Each component is checked "
            "separately so unrelated well-tested code cannot mask a gap. Add meaningful tests; "
            "do not lower the minimum, exclude the source, or merge unrelated components. "
            "The minimum is non-waivable without the maintainer's decision.",
        )
    return cast(Mapping[str, object], result)


def merge_admitted_contributions(
    contributions: Sequence[coverage_source.CoverageContribution], engine_ids: Sequence[str]
) -> coverage_source.ContributionProjection:
    """Keep the closed language order check ahead of the existing ownership merge."""
    language_ids = tuple(item.language_id for item in contributions)
    if language_ids != tuple(sorted(set(language_ids))):
        raise CoverageError(
            "COV001_INVALID_INPUT", "language contributions are not unique and sorted"
        )
    return coverage_source.merge_contributions(contributions, engine_ids)


def benchmark_floor(
    decision: Mapping[str, object] | None, file_results: Sequence[Mapping[str, object]]
) -> tuple[coverage_benchmark_floor.BenchmarkFloor | None, coverage_source.CoverageCounts]:
    try:
        benchmark = coverage_benchmark_floor.read_floor(decision)
        counts = coverage_benchmark_floor.component_counts(benchmark, file_results)
    except coverage_source.CoverageSourceError as error:
        raise CoverageError(error.rule_id, str(error)) from error
    return benchmark, counts


def benchmark_component_figures(
    benchmark: coverage_benchmark_floor.BenchmarkFloor | None,
    counts: coverage_source.CoverageCounts,
) -> tuple[tuple[str, coverage_source.CoverageCounts, int], ...]:
    """Expose only the admitted benchmark floor to the existing floor report."""
    if benchmark is None:
        return ()
    return ((coverage_benchmark_floor.COMPONENT_ID, counts, benchmark.minimum_basis_points),)


def append_benchmark_floor(
    result: dict[str, object],
    benchmark: coverage_benchmark_floor.BenchmarkFloor | None,
    benchmark_counts: coverage_source.CoverageCounts,
) -> None:
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")
    if benchmark is not None:
        if not gate.passes_threshold(
            benchmark_counts, benchmark.minimum_basis_points, coverage_benchmark_floor.BELOW_RULE
        ):
            raise CoverageError(
                coverage_benchmark_floor.BELOW_RULE,
                "benchmark coverage is below its decision-declared component floor",
            )
        protected = cast(list[Mapping[str, object]], result["protected_source_subfloors"])
        protected.append(
            {
                "component_id": coverage_benchmark_floor.COMPONENT_ID,
                "counts": coverage_source.counts_document(benchmark_counts),
                "judged_report": benchmark.judged_report,
                "status": "passed",
            }
        )
