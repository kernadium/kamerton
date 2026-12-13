"""Synthetic ownership and floor controls, never measurements of the current tools."""

import json
from pathlib import Path

import pytest
from kamerton_quality.coverage_core import coverage_mutations
from kamerton_quality.coverage_core.coverage_components import (
    component_counts,
    component_for_source,
    verify_component_floors,
)
from kamerton_quality.coverage_core.coverage_source import CoverageSourceError
from kamerton_quality.coverage_execution import coverage_python_core_policy

from tools.quality.tests.coverage_core.coverage_core_test_support import install_decision


@pytest.mark.parametrize("family", ("dotnet", "rust"), ids=("native-projects", "native-crates"))
def test_should_keep_shared_packages_distinct_when_quality_commands_share_a_family_root(
    tmp_path: Path, family: str
) -> None:
    # Given: two independently maintained native packages under one quality-command root.
    for name in ("first", "second"):
        package = tmp_path / "src" / family / name
        package.mkdir(parents=True)
        if family == "dotnet":
            (package / f"{name}.csproj").write_text('<Project Sdk="Microsoft.NET.Sdk" />')
        else:
            (package / "Cargo.toml").write_text(f'[package]\nname="{name}"\nversion="0.1.0"\n')
    # When: actual native package boundaries resolve the two shared source owners.
    first = component_for_source(tmp_path, f"src/{family}/first/src/code", "shared")
    second = component_for_source(tmp_path, f"src/{family}/second/src/code", "shared")
    # Then: a broad quality path cannot pool them into one easier coverage floor.
    assert first == f"{family}_shared:first"
    assert second == f"{family}_shared:second"


def test_should_reject_source_when_native_project_ownership_is_ambiguous(tmp_path: Path) -> None:
    # Given: two project files compete for the same source directory.
    package = tmp_path / "src/dotnet/shared"
    package.mkdir(parents=True)
    for name in ("first", "second"):
        (package / f"{name}.csproj").write_text("<Project />")
    # When: the component census resolves its owner.
    # Then: ambiguity fails rather than selecting a convenient component.
    with pytest.raises(CoverageSourceError, match="ambiguous"):
        component_for_source(tmp_path, "src/dotnet/shared/source.cs", "shared")


def _file(path: str, covered: int, total: int) -> dict[str, object]:
    return {
        "path": path,
        "owner": "shared",
        "counts": {
            "covered_statements": covered,
            "total_statements": total,
            "covered_branches": 0,
            "total_branches": 0,
        },
    }


def _registry(root: Path, minimums: dict[str, object]) -> None:
    path = root / "spec/quality-gates.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"shared_component_minimums": minimums}), encoding="utf-8")


@pytest.mark.parametrize(
    ("cpu_units", "gpu_units", "bridge_units", "failed"),
    (
        ((0, 5), (19, 19), (1, 1), {"julia:cpu"}),
        ((20, 20), (0, 4), (1, 1), {"julia:gpu"}),
        ((0, 0), (19, 19), (1, 1), {"julia:cpu"}),
        ((20, 20), (0, 0), (0, 0), {"julia:gpu"}),
        ((4, 5), (3, 4), (1, 1), set()),
    ),
    ids=("cpu-masked", "gpu-masked", "no-cpu-units", "no-gpu-units", "both-at-floor"),
)
def test_should_judge_julia_by_source_even_when_the_combined_engine_passes(
    tmp_path: Path,
    cpu_units: tuple[int, int],
    gpu_units: tuple[int, int],
    bridge_units: tuple[int, int],
    failed: set[str],
) -> None:
    # Given: host tests may hit the CPU branch inside this Reactant adapter.
    _registry(tmp_path, {"julia_shared:Kamerton": 9400})
    package = "src/julia/Kamerton/"
    (tmp_path / package).mkdir(parents=True)
    (tmp_path / package / "Project.toml").write_text('name = "Kamerton"\n')
    source_units = (
        ("ext/runner/enzyme_cpu_training.jl", cpu_units),
        ("src/runner/reactant/runner_reactant_route.jl", gpu_units),
        ("deps/reactant_hip_target/target.cpp", bridge_units),
    )
    rows = [
        {**_file(package + path, *units), "owner": "engine:julia"}
        for path, units in source_units
        if units[1]
    ]
    # LLVM may contribute branches as well as lines; both count once under GPU.
    if bridge_units[1]:
        rows[-1]["counts"] = {
            "covered_statements": 0,
            "total_statements": 0,
            "covered_branches": bridge_units[0],
            "total_branches": bridge_units[1],
        }
    shared_covered, shared_total = 47, 50
    rows.append(_file(package + "src/initialization.jl", shared_covered, shared_total))
    result: dict[str, object] = {
        "engines": [{"engine_id": "julia"}],
        "files": rows,
        "status": "passed",
    }
    # When: the ordinary release verifier judges the source files.
    verify_component_floors(tmp_path, {"thresholds": {"protected_source_subfloors": []}}, result)
    # Then: missing groups fail; the bridge is counted once, never under the CPU floor.
    components = result["components"]
    assert isinstance(components, list)
    by_id = {row["component_id"]: row for row in components}
    assert {key for key, row in by_id.items() if row["status"] == "failed"} == failed
    assert result["status"] == ("failed" if failed else "passed")
    assert by_id["julia:cpu"]["total_units"] == cpu_units[1]
    assert by_id["julia:gpu"]["total_units"] == gpu_units[1] + bridge_units[1]
    assert by_id["julia_shared:Kamerton"]["total_units"] == shared_total
    engine_minimum, shared_minimum = 8000, 9400
    assert by_id["julia:cpu"]["minimum_basis_points"] == engine_minimum
    assert by_id["julia:gpu"]["minimum_basis_points"] == engine_minimum
    assert by_id["julia_shared:Kamerton"]["minimum_basis_points"] == shared_minimum
    expected_total = sum(total for _, (_, total) in source_units) + shared_total
    assert sum(row["total_units"] for row in components) == expected_total


def test_should_require_a_known_group_when_assigning_julia_engine_files(
    tmp_path: Path,
) -> None:
    # Given: the mixed launcher opens OpenBLAS and delegates Reactant to a separate entry.
    package = "src/julia/Kamerton/"
    # When: classify the source of the public dispatcher.
    dispatcher = component_for_source(tmp_path, package + "bin/julia.jl", "engine:julia")
    # Then: ownership follows the whole file, not the device that executed a given line.
    assert dispatcher == "julia:cpu"
    # The same Enzyme implementation is used by both backends and counted once, by file.
    for name in ("enzyme_cpu_rules.jl", "enzyme_cpu_vjp_helpers.jl", "enzyme_graph_backward.jl"):
        assert component_for_source(tmp_path, package + "ext/compute/" + name, "engine:julia") == (
            "julia:cpu"
        )
    for launcher, group in (
        ("cpu_blas_import.jl", "julia:cpu"),
        ("reactant.jl", "julia:gpu"),
        ("reactant_import.jl", "julia:gpu"),
    ):
        assert component_for_source(tmp_path, package + "bin/" + launcher, "engine:julia") == group
    with pytest.raises(CoverageSourceError, match="no CPU or GPU coverage group"):
        component_for_source(tmp_path, package + "bin/unassigned.jl", "engine:julia")


def test_should_reject_masking_when_an_isolated_valid_component_control_is_available(
    tmp_path: Path,
) -> None:
    # Given: the current component mutation with only its disposable authored minima.
    source = Path(__file__).resolve().parents[4]
    registry = source / "spec/quality-gates.json"
    before = registry.read_bytes()
    # When: its real valid control and uncovered-component counterexample are judged.
    observed = coverage_mutations.execute_mutation(source, "COV001_COMPONENT_MASKED", tmp_path)
    # Then: abundant unrelated coverage cannot mask failure or change live unmeasured minima.
    assert observed == "COV001_COMPONENT_MASKED"
    assert registry.read_bytes() == before


@pytest.mark.parametrize(
    ("covered", "total", "expected"),
    ((79, 100, "failed"), (80, 100, "passed"), (0, 0, "failed")),
    ids=("below-local-floor", "exact-local-floor", "empty-component"),
)
def test_should_judge_each_tool_independently_when_another_tool_has_high_coverage(
    tmp_path: Path, covered: int, total: int, expected: str
) -> None:
    # Given: explicit synthetic control floors, not guessed minima for repository tools.
    _registry(tmp_path, {"quality_tools": 8000, "build_tools": 8000})
    decision: dict[str, object] = {"thresholds": {"protected_source_subfloors": []}}
    result: dict[str, object] = {
        "engines": [],
        "protected_source_subfloors": [],
        "status": "passed",
        "files": [
            _file("tools/quality/src/kamerton_quality/source.py", covered, total),
            _file("tools/quality/src/kamerton_build/source.py", 10000, 10000),
        ],
    }
    # When: the same component evaluator used by the actual collection path judges the report.
    verify_component_floors(tmp_path, decision, result)
    # Then: unrelated covered units cannot rescue the missing local evidence.
    assert result["status"] == expected
    components = result["components"]
    assert isinstance(components, list)
    assert {row["component_id"] for row in components} == {"quality_tools", "build_tools"}


def test_should_refuse_coverage_when_a_shared_tool_has_no_measured_minimum(tmp_path: Path) -> None:
    # Given: a shared tool has a report but its measured minimum is missing.
    _registry(tmp_path, {})
    decision: dict[str, object] = {"thresholds": {"protected_source_subfloors": []}}
    result: dict[str, object] = {
        "engines": [],
        "protected_source_subfloors": [],
        "status": "passed",
        "files": [_file("tools/quality/src/kamerton_build/source.py", 100, 100)],
    }
    # When: the component gate reads the current floor policy.
    # Then: it refuses rather than inventing zero or a guessed percentage.
    with pytest.raises(CoverageSourceError, match="no measured minimum") as refusal:
        verify_component_floors(tmp_path, decision, result)
    assert "spec/quality-gates.json" in str(refusal.value)
    assert all(word in str(refusal.value) for word in ("Why:", "Fix:", "non-waivable"))


def test_should_refuse_floor_acceptance_when_empty_registry_can_still_select_collector(
    tmp_path: Path,
) -> None:
    # Given: the actual current collector policy and an empty initial minimum map.
    install_decision(tmp_path)
    result: dict[str, object] = {
        "engines": [],
        "protected_source_subfloors": [],
        "status": "passed",
        "files": [_file("tools/quality/src/kamerton_quality/source.py", 100, 100)],
    }
    # When: collector selection succeeds before the final component judgment runs.
    selected = coverage_python_core_policy.select_core(tmp_path, "python_quality_coverage_run")
    # Then: no fabricated floor enters collection, and even full counts cannot bypass a missing one.
    assert selected["expected_core"] == "SysMonitor"
    assert "minimum_basis_points" not in selected
    with pytest.raises(CoverageSourceError, match="no measured minimum"):
        verify_component_floors(
            tmp_path, {"thresholds": {"protected_source_subfloors": []}}, result
        )
    assert "components" not in result


@pytest.mark.parametrize(
    "minimum",
    (True, "8000", 0, -1, 10001),
    ids=("boolean", "string", "zero", "negative", "above-domain"),
)
def test_should_refuse_invalid_minimum_when_component_judgment_reads_current_registry(
    tmp_path: Path, minimum: object
) -> None:
    # Given: a component with actual counts but an invalid authored judgment minimum.
    _registry(tmp_path, {"quality_tools": minimum})
    result: dict[str, object] = {
        "engines": [],
        "protected_source_subfloors": [],
        "status": "passed",
        "files": [_file("tools/quality/src/kamerton_quality/source.py", 100, 100)],
    }
    # When: the final component gate reads the current registry, not collector metadata.
    # Then: malformed minima refuse at judgment rather than selecting a fake successful floor.
    with pytest.raises(CoverageSourceError, match="fixed nonzero basis points"):
        verify_component_floors(
            tmp_path, {"thresholds": {"protected_source_subfloors": []}}, result
        )


@pytest.mark.parametrize("minimum", (1, 10000), ids=("smallest-nonzero", "whole-fraction"))
def test_should_admit_integer_boundary_when_component_minimum_is_valid(
    tmp_path: Path, minimum: int
) -> None:
    # Given: an authored synthetic floor at a valid endpoint, not a current tool measurement
    _registry(tmp_path, {"quality_tools": minimum})
    result: dict[str, object] = {
        "engines": [],
        "protected_source_subfloors": [],
        "status": "passed",
        "files": [_file("tools/quality/src/kamerton_quality/source.py", 100, 100)],
    }
    # When: the actual component judgment applies the common integer floor validator
    verify_component_floors(tmp_path, {"thresholds": {"protected_source_subfloors": []}}, result)
    # Then: both nonzero endpoints preserve exact integer acceptance
    assert result["components"] == [
        {
            "component_id": "quality_tools",
            "covered_units": 100,
            "total_units": 100,
            "minimum_basis_points": minimum,
            "status": "passed",
        }
    ]


@pytest.mark.parametrize("value", (None, False, 0), ids=("missing", "boolean", "zero"))
def test_should_refuse_missing_map_when_component_judgment_reads_current_registry(
    tmp_path: Path, value: object
) -> None:
    # Given: a missing or non-object minimum map, not merely an unmeasured component entry.
    registry = {} if value is None else {"shared_component_minimums": value}
    path = tmp_path / "spec/quality-gates.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(registry), encoding="utf-8")
    result: dict[str, object] = {"engines": [], "files": [], "status": "passed"}
    # When: final judgment loads its required measured floor map.
    # Then: a scalar map cannot be interpreted as empty or as an invented successful minimum.
    with pytest.raises(CoverageSourceError, match="measured shared component minimums are absent"):
        verify_component_floors(
            tmp_path, {"thresholds": {"protected_source_subfloors": []}}, result
        )


def test_should_refuse_double_counting_when_two_reports_claim_one_source(tmp_path: Path) -> None:
    # Given: two otherwise valid rows claim exactly the same source file.
    source = _file("tools/quality/src/kamerton_quality/source.py", 100, 100)
    # When: current source rows are assigned to their sole components.
    # Then: overlapping ownership cannot inflate coverage or its denominator.
    with pytest.raises(CoverageSourceError, match="counted twice"):
        component_counts(tmp_path, (source, source))


def test_should_name_unowned_source_when_new_file_has_no_component(tmp_path: Path) -> None:
    # Given: a real new source outside the existing designated tool packages.
    source = tmp_path / "tools/quality/src/unowned_package/source.py"
    source.parent.mkdir(parents=True)
    source.write_text("def answer():\n    return 42\n", encoding="utf-8")
    relative = source.relative_to(tmp_path).as_posix()
    source_units = 2
    # When: actual per-file component assignment sees the newly introduced file.
    with pytest.raises(CoverageSourceError) as refused:
        component_counts(tmp_path, (_file(relative, source_units, source_units),))
    destination = tmp_path / "tools/quality/src/kamerton_quality/source.py"
    destination.parent.mkdir()
    source.rename(destination)
    components = component_counts(
        tmp_path, (_file(destination.relative_to(tmp_path).as_posix(), source_units, source_units),)
    )
    # Then: the refusal names the file and real ownership repair, which restores one component.
    assert relative in str(refused.value)
    assert "native package or existing designated shared unit" in str(refused.value)
    assert "do not invent an exclusion or merge unrelated tools" in str(refused.value)
    assert set(components) == {"quality_tools"}
    assert components["quality_tools"].total_units == source_units
    assert destination.read_text(encoding="utf-8") == "def answer():\n    return 42\n"
