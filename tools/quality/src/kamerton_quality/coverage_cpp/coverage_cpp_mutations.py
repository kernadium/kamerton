"""Concrete C++ fixtures for the protected COV-001 negative controls (``cpp_required_ids``)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import rfc8785

from ..coverage_core.coverage_contribution_fixture import evaluate_contribution_fixture
from ..coverage_core.coverage_gate import CoverageError, passes_threshold, write_canonical_json
from ..coverage_core.coverage_native_mutations import (
    GENERIC_MUTATION_IDS,
    llvm_summary,
    tampered_raw_outcome,
    write_duplicate_owner_ownership,
)
from ..coverage_core.coverage_source import CensusFile, CoverageCounts
from ..coverage_rust import coverage_rust_input
from ..gate_registry import RegistryError
from ..source_ownership.source_ownership import SourceOwnershipEntry
from . import coverage_cpp, coverage_cpp_environment, coverage_cpp_input, coverage_cpp_runtime

MUTATION_IDS = frozenset(
    {
        "COV001_CPP_BRANCH_DATA_MISSING",
        "COV001_CPP_BRANCH_MISS",
        "COV001_CPP_ENV_PATH_HOST_SUBSTITUTION",
        "COV001_CPP_ENV_SEMANTIC_OVERRIDE_INJECTION",
        "COV001_CPP_MISSING_SOURCE_REPORT",
        "COV001_CPP_NONDETERMINISTIC_PATH",
        "COV001_CPP_POST_BIND_MUTATION",
        "COV001_CPP_STALE_RAW",
        "COV001_CPP_UNBOUND_EXCLUSION",
    }
)
_FIXTURE_SOURCE = "src/cpp/contracts/source/fixture.cpp"
_FIXTURE_TEST = "src/cpp/test/fixture_tests.cpp"


def _expect(operation: Callable[[], object]) -> str:
    try:
        operation()
    except (CoverageError, coverage_cpp.CppCoverageError) as error:
        return error.rule_id
    return "NOT_REJECTED"


def _source(relative: str, owner: str = "shared") -> CensusFile:
    content = b"int fixture() { return 1; }\n"
    return CensusFile(relative, len(content), hashlib.sha256(content).hexdigest(), owner)


def _summary(counts: CoverageCounts) -> Mapping[str, object]:
    return llvm_summary(counts)


def export_document(
    directory: Path, files: Sequence[tuple[str, CoverageCounts]]
) -> dict[str, object]:
    """Render an ``llvm-cov export`` document naming each file by absolute workspace path."""

    workspace = directory.resolve(strict=True).as_posix()
    totals = sum((counts for _path, counts in files), CoverageCounts(0, 0, 0, 0))
    return {
        "data": [
            {
                "files": [
                    {"filename": f"{workspace}/{path}", "summary": _summary(counts)}
                    for path, counts in files
                ],
                "totals": _summary(totals),
            }
        ],
        "type": coverage_cpp.CPP_LLVM_EXPORT_TYPE,
        "version": coverage_cpp.CPP_LLVM_EXPORT_VERSION,
    }


def _census(*, with_test: bool = True) -> coverage_cpp.CppCoverageCensus:
    production = _source(_FIXTURE_SOURCE)
    tests = (_source(_FIXTURE_TEST, "test"),) if with_test else ()
    return coverage_cpp.CppCoverageCensus((production,), tests, (production,), ())


def _adapter_mutation(mutation_id: str, directory: Path) -> str:
    counts = CoverageCounts(1, 1, 1, 1)
    document = export_document(directory, ((_FIXTURE_SOURCE, counts), (_FIXTURE_TEST, counts)))
    data = cast(list[dict[str, object]], document["data"])
    files = cast(list[dict[str, object]], data[0]["files"])
    if mutation_id == "COV001_CPP_BRANCH_DATA_MISSING":
        cast(dict[str, object], files[0]["summary"]).pop("branches")
    elif mutation_id == "COV001_CPP_MISSING_SOURCE_REPORT":
        drifted: dict[str, object] = {
            "denominator": {"cpp": {"production_roots": [], "test_roots": []}}
        }
        if _expect(lambda: coverage_cpp_environment.require_cov_roots(drifted)) != mutation_id:
            return "NOT_REJECTED"
        files.pop(0)
    elif mutation_id == "COV001_CPP_NONDETERMINISTIC_PATH":
        files[0]["filename"] = "/elsewhere/src/cpp/contracts/source/fixture.cpp"
    else:
        raise CoverageError("COV001_INVALID_INPUT", f"unknown C++ adapter mutation {mutation_id}")
    return _expect(lambda: coverage_cpp.parse_llvm_report(document, _census(), directory))


def _write_repository(
    directory: Path, listed_path: str | None = None
) -> tuple[SourceOwnershipEntry, ...]:
    """Write a minimal C++ tree (one production file, its roots and manifest); return owners."""

    for root in (*coverage_cpp.CPP_PRODUCTION_ROOTS, *coverage_cpp.CPP_TEST_ROOTS):
        (directory / root).mkdir(parents=True, exist_ok=True)
    source = directory / _FIXTURE_SOURCE
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"int fixture() { return 1; }\n")
    rows: list[object] = []
    if listed_path is not None:
        rows.append({"path": listed_path})
    manifest = directory / coverage_cpp.CPP_NONREPORTABLE_PATH
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_bytes(rfc8785.dumps(cast(Any, {"files": rows, "revision": 1})))
    write_canonical_json(
        directory / "spec/decisions/COV-001.json",
        {
            "denominator": {
                "cpp": {
                    "production_roots": list(coverage_cpp.CPP_PRODUCTION_ROOTS),
                    "test_roots": list(coverage_cpp.CPP_TEST_ROOTS),
                }
            }
        },
    )
    return tuple(SourceOwnershipEntry(root, "shared") for root in coverage_cpp.CPP_PRODUCTION_ROOTS)


def _unbound_exclusion(directory: Path) -> str:
    ownership = _write_repository(directory, "src/cpp/hip/source/missing.cpp")
    return _expect(lambda: coverage_cpp.build_cpp_census(directory, ownership))


def _post_bind_mutation(directory: Path) -> str:
    census = coverage_cpp.build_cpp_census(directory, _write_repository(directory))
    return _expect(
        lambda: coverage_cpp_input.require_bound_inputs(
            directory, census, {"cpp_coverage_adapter_version": -1}
        )
    )


def _stale_raw(directory: Path) -> str:
    raw_path = directory / coverage_cpp.CPP_RAW_PATH
    raw_path.parent.mkdir(parents=True)
    raw_path.write_bytes(b"stale")
    return _expect(lambda: coverage_cpp.require_raw_absent(directory))


def _path_substitution(directory: Path) -> str:
    tools = directory / "tools"
    tools.mkdir()
    substitute = directory / "substitute"
    substitute.write_bytes(b"#!/bin/sh\n")
    substitute.chmod(0o755)
    targets = dict.fromkeys(coverage_cpp_environment.CPP_PATH_TOOLS, substitute)
    for name in coverage_cpp_environment.CPP_PATH_TOOLS:
        (tools / name).symlink_to(substitute)
    host = coverage_cpp_environment.CppToolHost(tools, targets, directory.resolve())
    (tools / "cmake").unlink()
    (tools / "cmake").symlink_to(directory / "elsewhere-cmake")
    return _expect(
        lambda: coverage_cpp_environment.require_cpp_process_argv(("cmake", "--version"), host)
    )


def execute(repository_root: Path, mutation_id: str, directory: Path) -> str:
    """Run one C++-specific adjacent mutation through its production seam."""

    if mutation_id not in MUTATION_IDS:
        raise CoverageError("COV001_INVALID_INPUT", f"unknown C++ mutation {mutation_id}")
    operations: Mapping[str, Callable[[], str]] = {
        "COV001_CPP_BRANCH_MISS": lambda: coverage_cpp_runtime.execute_branch_miss(
            repository_root, directory
        ),
        "COV001_CPP_ENV_PATH_HOST_SUBSTITUTION": lambda: _path_substitution(directory),
        "COV001_CPP_ENV_SEMANTIC_OVERRIDE_INJECTION": lambda: _expect(
            lambda: coverage_cpp_environment.reject_caller_overrides({"CXXFLAGS": "-O0"})
        ),
        "COV001_CPP_POST_BIND_MUTATION": lambda: _post_bind_mutation(directory),
        "COV001_CPP_STALE_RAW": lambda: _stale_raw(directory),
        "COV001_CPP_UNBOUND_EXCLUSION": lambda: _unbound_exclusion(directory),
    }
    operation = operations.get(mutation_id)
    return operation() if operation is not None else _adapter_mutation(mutation_id, directory)


def _evaluate_contribution(
    directory: Path,
    files: Sequence[tuple[CensusFile, CoverageCounts]],
    engine_ids: Sequence[str] = (),
) -> Mapping[str, object]:
    report = coverage_cpp.CppCoverageReport(
        tuple(coverage_cpp.CppFileCoverage(source, counts) for source, counts in files),
        sum((counts for _source_file, counts in files), CoverageCounts(0, 0, 0, 0)),
    )
    return evaluate_contribution_fixture(
        directory,
        lambda: coverage_cpp.project_cpp_coverage(report, engine_ids, include_in_aggregate=True),
        engine_ids,
    )


def _duplicate_owner(directory: Path) -> str:
    _write_repository(directory)
    ownership = directory / "ownership.json"
    write_duplicate_owner_ownership(ownership, coverage_cpp.CPP_PRODUCTION_ROOTS)
    return _expect(lambda: coverage_cpp_input.build_census(directory, ownership, ()))


def _tampered_raw(directory: Path) -> str:
    return tampered_raw_outcome(
        directory,
        coverage_cpp.CPP_RETAINED_NAME,
        b'{"cpp":"expected"}',
        lambda evidence, expected: coverage_rust_input.validate_replay_evidence(
            evidence, None, None, cpp_bytes=expected
        ),
    )


def _engine_masked(directory: Path) -> str:
    """A highly covered shared library must not mask an engine below its own floor."""

    shared = _source("src/cpp/contracts/source/shared.cpp")
    engine = _source("src/cpp/hip/source/engine.cpp", "engine:fixture")
    try:
        result = _evaluate_contribution(
            directory,
            (
                (shared, CoverageCounts(899, 899, 1, 1)),
                (engine, CoverageCounts(78, 99, 1, 1)),
            ),
            ("fixture",),
        )
    except CoverageError as error:
        return error.rule_id
    engines = cast(list[Mapping[str, object]], result["engines"])
    fired = result["status"] == "failed" and engines[0]["status"] == "failed"
    return "COV001_ENGINE_MASKED" if fired else "NOT_REJECTED"


def execute_generic(repository_root: Path, mutation_id: str, directory: Path) -> str:
    """Run the concrete C++ half of one language-neutral COV mutation."""

    del repository_root
    if mutation_id not in GENERIC_MUTATION_IDS:
        raise CoverageError("COV001_INVALID_INPUT", f"unknown generic C++ mutation {mutation_id}")
    if mutation_id == "COV001_DUPLICATE_OWNER":
        return _duplicate_owner(directory)
    if mutation_id == "COV001_TAMPERED_RAW":
        return _tampered_raw(directory)
    if mutation_id == "COV001_ROUNDING":
        counts = CoverageCounts(8_998, 9_999, 1, 1)
        return mutation_id if not passes_threshold(counts, 9_000) else "NOT_REJECTED"
    if mutation_id == "COV001_EMPTY_DENOMINATOR":
        source = _source("src/cpp/contracts/source/empty.cpp")
        return _expect(
            lambda: _evaluate_contribution(directory, ((source, CoverageCounts(0, 0, 0, 0)),))
        )
    return _engine_masked(directory)


def require_decision_denominator(decision: Mapping[str, object]) -> None:
    """Require the exact C++ control arrays once an active COV revision declares the C++ row."""

    controls = decision.get("negative_controls")
    denominator = decision.get("denominator")
    cpp_declared = isinstance(denominator, dict) and "cpp" in denominator
    control_declared = isinstance(controls, dict) and bool(
        {"cpp_clean_environment_control", "cpp_required_ids"} & set(controls)
    )
    if not cpp_declared and not control_declared:
        return
    if not isinstance(controls, dict):
        raise RegistryError("COV-001 C++ mutation denominator differs")
    clean = controls.get("cpp_clean_environment_control")
    if controls.get("cpp_required_ids") != sorted(MUTATION_IDS) or not (
        isinstance(clean, str) and clean
    ):
        raise RegistryError("COV-001 C++ mutation denominator differs")


def run_clean_control(repository_root: Path) -> None:
    """The positive control: the exact empty-base child builds, tests and exports the probe."""

    coverage_cpp_runtime.run_clean_control(repository_root)


__all__ = [
    "GENERIC_MUTATION_IDS",
    "MUTATION_IDS",
    "execute",
    "execute_generic",
    "export_document",
    "require_decision_denominator",
    "run_clean_control",
]
