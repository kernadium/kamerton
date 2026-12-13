"""Adjacent fixtures for the protected COV-001 checker."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..coverage_cpp import coverage_cpp_mutations
from ..coverage_dotnet import coverage_dotnet, coverage_dotnet_mutations
from ..coverage_evidence.coverage_evidence import load_integrity_receipt, load_raw_report
from ..coverage_evidence.coverage_raw_bindings import PYTHON_CANONICAL_SUITE_RETAINED_NAME
from ..coverage_julia import coverage_julia_mutations
from ..coverage_rust import coverage_rust_mutations
from ..gate_registry import RegistryError, load_json_object
from . import coverage_architecture, coverage_benchmark_floor, coverage_source
from .coverage_component_mutations import execute_masked
from .coverage_gate import (
    CANONICAL_REFERENCE_SOURCE_ROOT,
    CensusFile,
    CoverageCounts,
    CoverageError,
    CoveragePaths,
    PythonRawReports,
    build_census,
    coverage_input,
    evaluate_raw_report,
    passes_threshold,
    require_command_exit,
    write_canonical_json,
)


def _raw_file(
    covered: int, total: int, *, branches: bool = True, excluded: bool = False
) -> Mapping[str, object]:
    summary: dict[str, object] = {
        "covered_lines": covered,
        "excluded_lines": 1 if excluded else 0,
        "num_statements": total,
    }
    if branches:
        summary.update({"covered_branches": 0, "num_branches": 0})
    return {"excluded_lines": [1] if excluded else [], "summary": summary}


def _raw_report(files: Mapping[str, object], *, version: str = "7.18.0") -> Mapping[str, object]:
    return {"files": dict(files), "meta": {"branch_coverage": True, "version": version}}


def _expect(operation: Callable[[], object]) -> str:
    try:
        operation()
    except CoverageError as error:
        return error.rule_id
    except coverage_dotnet.DotnetCoverageError as error:
        return error.rule_id
    except (
        coverage_architecture.ArchitectureArtifactSetDriftError,
        coverage_architecture.ArchitectureDesignationError,
    ) as error:
        return error.rule_id
    return "NOT_REJECTED"


DOTNET_MUTATION_IDS = coverage_dotnet_mutations.MUTATION_IDS
RUST_MUTATION_IDS = coverage_rust_mutations.MUTATION_IDS
RUST_GENERIC_MUTATION_IDS = coverage_rust_mutations.GENERIC_MUTATION_IDS
CPP_MUTATION_IDS = coverage_cpp_mutations.MUTATION_IDS
JULIA_MUTATION_IDS = coverage_julia_mutations.MUTATION_IDS
CPP_GENERIC_MUTATION_IDS = coverage_cpp_mutations.GENERIC_MUTATION_IDS


@dataclass(frozen=True, slots=True)
class _FixtureOptions:
    engines: Sequence[str] = ()
    owner: str = "shared"
    path: str = "source.py"
    source: str = "value_name = 1\n"
    version: str = "7.18.0"
    canonical_suite_file: Mapping[str, object] | None = None


def _fixture(
    directory: Path,
    raw_file: Mapping[str, object],
    options: _FixtureOptions | None = None,
) -> Mapping[str, object]:
    options = options or _FixtureOptions()
    source_path = directory / options.path
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(options.source, encoding="utf-8")
    census = (CensusFile(options.path, len(options.source.encode()), "0" * 64, options.owner),)
    merged = _raw_report({options.path: raw_file}, version=options.version)
    reports = (
        PythonRawReports(merged, merged)
        if options.canonical_suite_file is None
        else PythonRawReports(
            merged,
            _raw_report({options.path: options.canonical_suite_file}, version=options.version),
            PYTHON_CANONICAL_SUITE_RETAINED_NAME,
        )
    )
    return evaluate_raw_report(directory, reports, census, options.engines)


def _missing_report(directory: Path) -> object:
    (directory / "source.py").write_text("value_name = 1\n", encoding="utf-8")
    census = (CensusFile("source.py", 15, "0" * 64, "shared"),)
    raw = _raw_report({})
    return evaluate_raw_report(directory, PythonRawReports(raw, raw), census, ())


def _coverage_exception(mutation_id: str, directory: Path) -> str:
    operations: Mapping[str, Callable[[], object]] = {
        "COV001_BRANCH_DATA_MISSING": lambda: _fixture(directory, _raw_file(9, 10, branches=False)),
        "COV001_ENGINE_REPORT_MISSING": lambda: _fixture(
            directory, _raw_file(9, 10), _FixtureOptions(engines=("fixture",))
        ),
        "COV001_MISSING_SOURCE_REPORT": lambda: _missing_report(directory),
        "COV001_SOURCE_PRAGMA": lambda: _fixture(
            directory,
            _raw_file(9, 10),
            _FixtureOptions(source="value_name = 1  #pragma: no cover\n"),
        ),
        "COV001_TOOL_VERSION": lambda: _fixture(
            directory, _raw_file(9, 10), _FixtureOptions(version="forged")
        ),
        "COV001_UNBOUND_EXCLUSION": lambda: _fixture(directory, _raw_file(9, 10, excluded=True)),
        "COV001_ZERO_ENGINE_AFTER_ADMISSION": lambda: _fixture(
            directory,
            _raw_file(0, 0),
            _FixtureOptions(engines=("fixture",), owner="engine:fixture"),
        ),
    }
    operation = operations.get(mutation_id)
    if operation is not None:
        return _expect(operation)
    raise CoverageError("COV001_INVALID_INPUT", f"unknown exception mutation {mutation_id}")


def _coverage_file(mutation_id: str, directory: Path) -> str:
    if mutation_id == "COV001_STALE_INTEGRITY_RECEIPT":
        receipt_path = directory / "receipt.json"
        write_canonical_json(receipt_path, {"coverage_input_sha256": "wrong", "status": "passed"})
        return _expect(
            lambda: load_integrity_receipt(receipt_path, kind="check", repository_root=directory)
        )
    if mutation_id == "COV001_TAMPERED_RAW":
        raw_path = directory / "raw.json"
        raw_path.write_bytes(b'{"files":{},"files":{}}')
        return _expect(lambda: load_raw_report(raw_path))
    if mutation_id == "COV001_UNCLASSIFIED_SOURCE":
        return _expect(
            lambda: _fixture(directory, _raw_file(9, 10), _FixtureOptions(owner="other"))
        )
    raise CoverageError("COV001_INVALID_INPUT", f"unknown file mutation {mutation_id}")


def _protected_paths(repository_root: Path, directory: Path) -> CoveragePaths:
    decision_path = directory / "COV-001.json"
    configuration_path = directory / "python.coveragerc"
    decision_path.write_bytes((repository_root / "spec/decisions/COV-001.json").read_bytes())
    configuration_path.write_bytes(
        (repository_root / "spec/coverage/python.coveragerc").read_bytes()
    )
    return CoveragePaths(
        repository_root / "spec/checker-registry.json",
        configuration_path,
        decision_path,
        repository_root / "spec/engines.json",
        repository_root / "requirements/quality.lock.txt",
        repository_root / "spec/quality-gates.json",
        repository_root / "spec/source-ownership.json",
    )


def _write_architecture_decision(
    repository_root: Path, directory: Path, designations: object
) -> None:
    decision = dict(load_json_object(repository_root / "spec/decisions/ARCH-001.json"))
    normative = decision.get("normative_value")
    if not isinstance(normative, dict):
        raise RegistryError("architecture mutation fixture source differs")
    decision["normative_value"] = {
        **normative,
        "architecture_conformance_artifacts": designations,
    }
    write_canonical_json(directory / "spec/decisions/ARCH-001.json", decision)


def _coverage_architecture(repository_root: Path, mutation_id: str, directory: Path) -> str:
    if mutation_id == "COV001_ARCH_ARTIFACT_DESIGNATION_INVALID":
        _write_architecture_decision(repository_root, directory, [])
        return _expect(
            lambda: coverage_architecture.resolve_architecture_binding(
                directory, ("dotnet_educational", "dotnet_optimized")
            )
        )
    if mutation_id == "COV001_ARCH_ARTIFACT_SET_DRIFT":
        designations = [
            {"path": "spec/dotnet-layout.json", "projection_id": "csharp_dotnet"},
            {"path": "spec/rust-layout.json", "projection_id": "rust"},
        ]
        _write_architecture_decision(repository_root, directory, designations)
        for relative in ("spec/decisions/COV-001.json", "spec/dotnet-package-layout.json"):
            target = directory / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((repository_root / relative).read_bytes())
        for row in designations:
            (directory / row["path"]).write_text(row["projection_id"], encoding="utf-8")
        binding = coverage_architecture.resolve_architecture_binding(
            directory, ("dotnet_educational", "dotnet_optimized", "rust_educational")
        )
        receipt = dict(binding.receipt_document())
        receipt["artifacts"] = list(binding.artifacts[:1])
        return _expect(
            lambda: coverage_architecture.validate_receipt_binding(
                receipt, binding.portable_fields()
            )
        )
    raise CoverageError("COV001_INVALID_INPUT", f"unknown architecture mutation {mutation_id}")


def _coverage_boundary(repository_root: Path, mutation_id: str, directory: Path) -> str:
    if mutation_id in {"COV001_TAMPERED_CONFIGURATION", "COV001_TAMPERED_DECISION"}:
        paths = _protected_paths(repository_root, directory)
        target = (
            paths.configuration_path
            if mutation_id.endswith("CONFIGURATION")
            else paths.decision_path
        )
        if mutation_id == "COV001_TAMPERED_CONFIGURATION":
            target.write_text(target.read_text().replace("branch = true", "branch = false"))
        else:
            target.write_bytes(target.read_bytes() + b" ")
        return _expect(lambda: coverage_input(repository_root, paths))
    if mutation_id == "COV001_COMMAND_FAILED":
        return _expect(lambda: require_command_exit("fixture", 1, 0))
    if mutation_id == "COV001_INVALID_INPUT":
        return _expect(lambda: _fixture(directory, _raw_file(11, 10)))
    if mutation_id == "COV001_DUPLICATE_OWNER":
        roots = (
            "tools/quality/src/kamerton_quality",
            "tools/test-harness/src/kamerton_smoke",
        )
        for root in roots:
            source = directory / root / "source.py"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text("value_name = 1\n")
        ownership = directory / "ownership.json"
        entries = [{"owner": "shared", "path": root} for root in roots]
        entries.insert(1, entries[0])
        write_canonical_json(
            ownership,
            {"entries": entries, "ownership_model": "longest_prefix", "revision": 1},
        )
        decision = {
            "denominator": {
                "non_source_roots": [],
                "python": {"production_roots": list(roots), "test_roots": []},
            }
        }
        return _expect(lambda: build_census(directory, decision, ownership))
    raise CoverageError("COV001_INVALID_INPUT", f"unknown boundary mutation {mutation_id}")


def _coverage_status(mutation_id: str, directory: Path) -> str:
    if mutation_id == "COV001_CANONICAL_REFERENCE_BELOW":
        # The merged report holds the canonical file exactly at the floor; only the canonical
        # suite's own report is below it. A gate that judged the merged figure would pass.
        options = _FixtureOptions(
            path=f"{CANONICAL_REFERENCE_SOURCE_ROOT}/source.py",
            canonical_suite_file=_raw_file(9833, 10000),
        )
        return _expect(lambda: _fixture(directory, _raw_file(9834, 10000), options))
    if mutation_id == "COV001_ROUNDING":
        passed = passes_threshold(CoverageCounts(8999, 10000, 0, 0), 9000)
        return mutation_id if not passed else "NOT_REJECTED"
    if mutation_id == "COV001_EMPTY_DENOMINATOR":
        return _expect(lambda: passes_threshold(CoverageCounts(0, 0, 0, 0), 9000))
    if mutation_id == "COV001_ENGINE_MASKED":
        for name in ("shared.py", "engine.py"):
            (directory / name).write_text("value_name = 1\n", encoding="utf-8")
        census = (
            CensusFile("engine.py", 15, "0" * 64, "engine:fixture"),
            CensusFile("shared.py", 15, "0" * 64, "shared"),
        )
        raw = _raw_report({"engine.py": _raw_file(79, 100), "shared.py": _raw_file(900, 900)})
        result = evaluate_raw_report(directory, PythonRawReports(raw, raw), census, ("fixture",))
        engines = cast(list[Mapping[str, object]], result["engines"])
        fired = result["status"] == "failed" and engines[0]["status"] == "failed"
        return mutation_id if fired else "NOT_REJECTED"
    raise CoverageError("COV001_INVALID_INPUT", f"unknown status mutation {mutation_id}")


def _benchmark_fixture(repository_root: Path, directory: Path, offset: int) -> Mapping[str, object]:
    """Exercise the decision's own floor, with enough shared coverage to prevent masking."""

    decision = load_json_object(repository_root / "spec/decisions/COV-001.json")
    try:
        floor = coverage_benchmark_floor.read_floor(decision)
    except coverage_source.CoverageSourceError as error:
        raise CoverageError(error.rule_id, str(error)) from error
    if floor is None:
        raise CoverageError(
            "COV001_INVALID_INPUT", "benchmark mutation requires its declared floor"
        )
    paths = (f"{floor.source_root}/source.py", "shared/source.py")
    census: list[CensusFile] = []
    for relative in paths:
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value_name = 1\n", encoding="utf-8")
        census.append(CensusFile(relative, 15, "0" * 64, "shared"))
    raw = _raw_report(
        {
            paths[0]: _raw_file(floor.minimum_basis_points + offset, 10000),
            paths[1]: _raw_file(100000, 100000),
        }
    )
    return evaluate_raw_report(directory, PythonRawReports(raw, raw, decision=decision), census, ())


def _execute_existing_mutation(repository_root: Path, mutation_id: str, directory: Path) -> str:
    if mutation_id in DOTNET_MUTATION_IDS:
        return coverage_dotnet_mutations.execute(repository_root, mutation_id, directory)
    architecture_ids = {
        "COV001_ARCH_ARTIFACT_DESIGNATION_INVALID",
        "COV001_ARCH_ARTIFACT_SET_DRIFT",
    }
    exception_ids = {
        "COV001_BRANCH_DATA_MISSING",
        "COV001_ENGINE_REPORT_MISSING",
        "COV001_MISSING_SOURCE_REPORT",
        "COV001_SOURCE_PRAGMA",
        "COV001_TOOL_VERSION",
        "COV001_UNBOUND_EXCLUSION",
        "COV001_ZERO_ENGINE_AFTER_ADMISSION",
    }
    file_ids = {
        "COV001_STALE_INTEGRITY_RECEIPT",
        "COV001_TAMPERED_RAW",
        "COV001_UNCLASSIFIED_SOURCE",
    }
    boundary_ids = {
        "COV001_COMMAND_FAILED",
        "COV001_DUPLICATE_OWNER",
        "COV001_INVALID_INPUT",
        "COV001_TAMPERED_CONFIGURATION",
        "COV001_TAMPERED_DECISION",
    }
    if mutation_id in architecture_ids:
        return _coverage_architecture(repository_root, mutation_id, directory)
    if mutation_id in exception_ids:
        return _coverage_exception(mutation_id, directory)
    if mutation_id in file_ids:
        return _coverage_file(mutation_id, directory)
    if mutation_id in boundary_ids:
        return _coverage_boundary(repository_root, mutation_id, directory)
    return _coverage_status(mutation_id, directory)


def execute_mutation(repository_root: Path, mutation_id: str, directory: Path) -> str:
    """Require every governed language realization claimed by one mutation ID."""

    if mutation_id in {"COV001_COMPONENT_MASKED", coverage_benchmark_floor.BELOW_RULE}:
        return (
            execute_masked(repository_root, directory)
            if mutation_id == "COV001_COMPONENT_MASKED"
            else _expect(lambda: _benchmark_fixture(repository_root, directory, -1))
        )
    if mutation_id in RUST_MUTATION_IDS:
        return coverage_rust_mutations.execute(repository_root, mutation_id, directory)
    if mutation_id in CPP_MUTATION_IDS:
        return coverage_cpp_mutations.execute(repository_root, mutation_id, directory)
    if mutation_id in JULIA_MUTATION_IDS:
        return coverage_julia_mutations.execute(repository_root, mutation_id, directory)
    observed = _execute_existing_mutation(repository_root, mutation_id, directory)
    if mutation_id not in RUST_GENERIC_MUTATION_IDS | CPP_GENERIC_MUTATION_IDS:
        return observed
    realizations = [observed]
    for language, generic in (
        ("rust", coverage_rust_mutations.execute_generic),
        ("cpp", coverage_cpp_mutations.execute_generic),
    ):
        fixture = directory / f"{language}-realization"
        fixture.mkdir()
        realizations.append(generic(repository_root, mutation_id, fixture))
    return mutation_id if set(realizations) == {mutation_id} else "NOT_REJECTED"


def run_clean_control(repository_root: Path, temporary_path: Path) -> None:
    options = _FixtureOptions(
        path=f"{CANONICAL_REFERENCE_SOURCE_ROOT}/source.py",
        canonical_suite_file=_raw_file(9834, 10000),
    )
    result = _fixture(temporary_path, _raw_file(9834, 10000), options)
    protected = cast(list[Mapping[str, object]], result["protected_source_subfloors"])
    if not (
        result["status"] == "passed"
        and result["engine_floor_status"] == "not_applicable_empty_registry"
        and result["engines"] == []
        and protected[0]["status"] == "passed"
        and protected[0]["judged_report"] == PYTHON_CANONICAL_SUITE_RETAINED_NAME
    ):
        raise RegistryError("coverage clean control failed")
    decision = load_json_object(repository_root / "spec/decisions/COV-001.json")
    if coverage_benchmark_floor.read_floor(decision) is not None:
        component = _benchmark_fixture(repository_root, temporary_path / "benchmark-clean", 0)
        if component["status"] != "passed":
            raise RegistryError("benchmark coverage clean control failed")
    coverage_dotnet_mutations.run_clean_control(repository_root, temporary_path)
    coverage_rust_mutations.run_clean_control(repository_root)
    coverage_cpp_mutations.run_clean_control(repository_root)
    coverage_julia_mutations.run_clean_control(repository_root, temporary_path)


__all__ = [
    "CPP_GENERIC_MUTATION_IDS",
    "CPP_MUTATION_IDS",
    "DOTNET_MUTATION_IDS",
    "RUST_GENERIC_MUTATION_IDS",
    "RUST_MUTATION_IDS",
    "execute_mutation",
    "run_clean_control",
]
