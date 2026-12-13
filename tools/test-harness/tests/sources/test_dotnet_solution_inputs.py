"""Fail-closed regression controls for flat .slnx benchmark build authority."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.compiler_inputs.dotnet_source_inputs import (
    dotnet_project_inputs,
    dotnet_solution_inputs,
)
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.runtime import source_binding
from kamerton_smoke.source_inputs import verified_input_tree

from sources.test_dotnet_consumed_inputs import dotnet_repository
from sources.test_source_input_tree import _git, source_repository

__all__ = ["dotnet_repository", "source_repository"]

_ENGINE = "dotnet_educational"
_PROJECT = "src/dotnet/Runner/Runner.csproj"
_SOLUTION = "src/dotnet/Fixture.slnx"
_LAYOUT = "spec/dotnet-package-layout.json"
_QUALITY = "spec/quality-gates.json"


def _configure_solution_build(root: Path, *, shared_compilation: bool = False) -> None:
    registry = json.loads((root / _QUALITY).read_bytes())
    command = list(registry["components"][0]["gates"]["build"][0])
    command[2] = _SOLUTION
    if shared_compilation:
        command[command.index("-p:UseSharedCompilation=false")] = "-p:UseSharedCompilation=true"
    registry["components"][0]["gates"]["build"] = [command]
    (root / _QUALITY).write_text(json.dumps(registry), encoding="utf-8")
    layout = json.loads((root / _LAYOUT).read_bytes())
    layout["consumed_inputs"][_ENGINE].pop("dotnet_projects", None)
    layout["consumed_inputs"][_ENGINE]["dotnet_solution"] = _SOLUTION
    (root / _LAYOUT).write_text(json.dumps(layout), encoding="utf-8")


def _add_independent_project(root: Path, name: str = "Extra", ext: str = ".csproj") -> list[str]:
    directory = root / "src/dotnet" / name
    directory.mkdir(parents=True, exist_ok=True)
    project_rel = f"src/dotnet/{name}/{name}{ext}"
    source_rel = f"src/dotnet/{name}/{name}.cs"
    lock_rel = f"src/dotnet/{name}/packages.lock.json"
    (root / project_rel).write_text('<Project Sdk="Microsoft.NET.Sdk" />', encoding="utf-8")
    (root / source_rel).write_text(f"class {name} {{}}", encoding="utf-8")
    (root / lock_rel).write_text("{}", encoding="utf-8")
    return [project_rel, source_rel, lock_rel]


def test_should_bind_flat_solution_build_when_registered_and_declared_match(
    dotnet_repository: Path,
) -> None:
    # Given: a flat .slnx build with UseSharedCompilation=false matching dotnet_solution.
    root = dotnet_repository
    _configure_solution_build(root, shared_compilation=False)
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture flat solution build")
    # When: source binding captures and verifies the declared solution build inputs.
    binding = source_binding.capture_source_binding(root, _ENGINE)
    paths = cast(list[str], binding["source_input_paths"])
    # Then: the solution, its direct projects, and transitive references bind and verify cleanly.
    assert _SOLUTION in paths
    assert _PROJECT in paths and "src/dotnet/Library/Library.cs" in paths
    source_binding.verify_source_binding(root, root, _ENGINE, binding)


def test_should_refuse_shared_compilation_when_registered_solution_build_enables_it(
    dotnet_repository: Path,
) -> None:
    # Given: a registered .slnx build command that enables Roslyn shared compilation.
    root = dotnet_repository
    _configure_solution_build(root, shared_compilation=True)
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture shared compilation solution build")
    # When: source binding validates the registered build profile.
    # Then: shared compilation is refused fail-closed.
    with pytest.raises(BenchmarkError, match="unresolved input effects"):
        source_binding.declared_source_inputs(root, _ENGINE)


def test_should_refuse_solution_inputs_when_a_folder_contains_an_independent_project(
    dotnet_repository: Path,
) -> None:
    # Given: a solution mixing one direct project with an independent project inside a Folder.
    root = dotnet_repository
    _configure_solution_build(root, shared_compilation=False)
    extra_paths = _add_independent_project(root, "Extra")
    (root / _SOLUTION).write_text(
        "<Solution>\n"
        '  <Project Path="Runner/Runner.csproj" />\n'
        '  <Folder Name="/extra/">\n'
        '    <Project Path="Extra/Extra.csproj" />\n'
        "  </Folder>\n"
        "</Solution>\n",
        encoding="utf-8",
    )
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture solution with nested folder project")
    base_paths = dotnet_project_inputs(root, [_PROJECT])
    retained = verified_input_tree(root, sorted({*base_paths, _SOLUTION, *extra_paths}))
    # When: the solution input reader inspects the working tree, retained tree, and source binding.
    # Then: all three refuse fail-closed rather than omitting the folder-nested project closure.
    with pytest.raises(BenchmarkError, match="unresolved solution project configuration"):
        dotnet_solution_inputs(root, _SOLUTION)
    with pytest.raises(BenchmarkError, match="unresolved solution project configuration"):
        dotnet_solution_inputs(root, _SOLUTION, source_tree=retained.tree)
    with pytest.raises(BenchmarkError, match="unresolved solution project configuration"):
        source_binding.declared_source_inputs(root, _ENGINE)


@pytest.mark.parametrize(
    ("solution_xml", "extra_ext", "expected_message"),
    (
        (
            "<Solution>\n"
            '  <Project Path="Runner/Runner.csproj">\n'
            '    <BuildDependency Project="Extra/Extra.csproj" />\n'
            "  </Project>\n"
            "</Solution>\n",
            ".csproj",
            "unresolved solution project configuration",
        ),
        (
            "<Solution>\n"
            '  <Project Path="Runner/Runner.csproj">\n'
            '    <Build Solution="*|*" Project="false" />\n'
            "  </Project>\n"
            "</Solution>\n",
            ".csproj",
            "unresolved solution project configuration",
        ),
        (
            '<Solution><Project Path="Runner/Runner.csproj" Type="Classic C#" /></Solution>\n',
            ".csproj",
            "unresolved solution project configuration",
        ),
        (
            '<Solution Version="1"><Project Path="Runner/Runner.csproj" /></Solution>\n',
            ".csproj",
            "registered solution format differs",
        ),
        (
            "<Solution>\n"
            '  <Configurations><Platform Name="x64" /></Configurations>\n'
            '  <Project Path="Runner/Runner.csproj" />\n'
            "</Solution>\n",
            ".csproj",
            "unresolved solution project configuration",
        ),
        (
            "<Solution>\n"
            '  <Project Path="Runner/Runner.csproj" />\n'
            '  <Project Path="Extra/Extra.fsproj" />\n'
            "</Solution>\n",
            ".fsproj",
            "registered build root is not a C# project",
        ),
    ),
    ids=(
        "project-child-build-dependency",
        "project-child-build-condition",
        "project-extra-attribute",
        "solution-extra-attribute",
        "solution-configurations-element",
        "non-csharp-project",
    ),
)
def test_should_refuse_solution_inputs_when_unexamined_solution_syntax_appears(
    dotnet_repository: Path,
    solution_xml: str,
    extra_ext: str,
    expected_message: str,
) -> None:
    # Given: a .slnx file outside the flat <Solution><Project Path="..."/></Solution> grammar.
    root = dotnet_repository
    _configure_solution_build(root, shared_compilation=False)
    extra_paths = _add_independent_project(root, "Extra", ext=extra_ext)
    (root / _SOLUTION).write_text(solution_xml, encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture unexamined solution syntax")
    base_paths = dotnet_project_inputs(root, [_PROJECT])
    retained = verified_input_tree(root, sorted({*base_paths, _SOLUTION, *extra_paths}))
    # When: solution inputs are discovered from the working tree or from a retained tree.
    # Then: both paths refuse fail-closed with BENCH_ENGINE_SOURCE.
    with pytest.raises(BenchmarkError, match=expected_message):
        dotnet_solution_inputs(root, _SOLUTION)
    with pytest.raises(BenchmarkError, match=expected_message):
        dotnet_solution_inputs(root, _SOLUTION, source_tree=retained.tree)
