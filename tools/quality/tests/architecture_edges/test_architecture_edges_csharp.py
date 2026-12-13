"""Behavior of the C# namespace and project graph used by the ARCH-001 edge audit."""

from __future__ import annotations

from pathlib import Path

from kamerton_quality.architecture_edges.architecture_edges_csharp import (
    CSharpFamily,
    file_references,
    load_csharp_family,
    package_references,
    project_references,
)
from kamerton_quality.architecture_edges.architecture_edges_csharp_units import audit_csharp_layout
from kamerton_quality.architecture_edges.architecture_edges_model import (
    RULE_PACKAGE_REFERENCE,
    DependencyMatrix,
    MatrixRow,
)
from kamerton_quality.architecture_edges.architecture_edges_units import LayoutInput

_ENGINE = "Kamerton.Fixture"
_CSPROJ = (
    '<Project Sdk="Microsoft.NET.Sdk">\n  <ItemGroup>\n'
    '    <ProjectReference Include="../Shared/Shared.csproj" />\n'
    '    <PackageReference Include="Vendor.Package" />\n'
    '    <Using Include="Kamerton.Shared" />\n'
    '    <Using Include="Kamerton.Fixture.Runner.Host&lt;float&gt;" Alias="HostAlias" />\n'
    "  </ItemGroup>\n</Project>\n"
)


def _family(tmp_path: Path, probe: str) -> CSharpFamily:
    files = {
        "Engine/Engine.csproj": _CSPROJ,
        "Engine/kernels/Probe.cs": probe,
        "Engine/kernels/Local.cs": f"namespace {_ENGINE}.Kernels;\npublic sealed class Plan {{}}\n",
        "Engine/runner/Host.cs": f"namespace {_ENGINE}.Runner;\npublic sealed class Host<T> {{}}\n",
        "Engine/engine/Graph.cs": f"namespace {_ENGINE}.Engine;\npublic sealed class Graph {{}}\n",
        "Shared/Shared.csproj": '<Project Sdk="Microsoft.NET.Sdk" />\n',
        "Shared/Plan.cs": "namespace Kamerton.Shared;\npublic sealed class Plan {}\n"
        "public sealed class Publication {}\npublic static class Publish {}\n",
    }
    for relative, text in files.items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(text, encoding="utf-8")
    return load_csharp_family(
        {"engine": tmp_path / "Engine/Engine.csproj", "shared": tmp_path / "Shared/Shared.csproj"}
    )


def _references(tmp_path: Path, body: str) -> set[tuple[int, str]]:
    family = _family(tmp_path, f"{body}")
    source = next(row for row in family.files if row.path.name == "Probe.cs")
    return {(row.line, row.namespace) for row in file_references(family, source)}


def test_should_record_plain_static_and_alias_usings_when_scanned(tmp_path: Path) -> None:
    # Given: plain, static and alias using directives in a kernels file
    body = (
        f"using System.Text;\nusing static {_ENGINE}.Engine.Graph;\n"
        f"using Alias = {_ENGINE}.Runner.Host<int>;\nnamespace {_ENGINE}.Kernels;\n"
    )
    # When: its references are collected
    observed = _references(tmp_path, body)
    # Then: each directive names its owning namespace on its own line
    assert observed == {
        (1, "System.Text"),
        (2, f"{_ENGINE}.Engine"),
        (3, f"{_ENGINE}.Runner"),
    }


def test_should_resolve_global_usings_and_aliases_when_names_are_simple(tmp_path: Path) -> None:
    # Given: simple names visible only through csproj-level usings and a global alias
    body = (
        f"namespace {_ENGINE}.Kernels;\npublic sealed class Probe\n{{\n"
        "    Publication? Plain;\n    HostAlias? Aliased;\n}\n"
    )
    # When: its references are collected
    observed = _references(tmp_path, body)
    # Then: both resolve to the namespaces the project-global usings import
    assert observed == {(4, "Kamerton.Shared"), (5, f"{_ENGINE}.Runner")}


def test_should_let_own_types_shadow_and_skip_method_calls_when_names_are_simple(
    tmp_path: Path,
) -> None:
    # Given: an own-namespace type sharing an imported name, a same-named method call and a new
    body = (
        f"namespace {_ENGINE}.Kernels;\npublic sealed class Probe\n{{\n    Plan? Own;\n"
        "    void Run() => Publish();\n    object Make() => new Publication();\n}\n"
    )
    # When: its references are collected
    observed = _references(tmp_path, body)
    # Then: shadowed and call names are skipped while the constructor counts
    assert observed == {(6, "Kamerton.Shared")}


def test_should_count_partial_qualification_only_with_a_type_when_relative(tmp_path: Path) -> None:
    # Given: a relative namespace reference with a type and a member access sharing the spelling
    body = (
        f"namespace {_ENGINE}.Kernels;\npublic sealed class Probe\n{{\n"
        "    Engine.Graph? Typed;\n    int Member => Engine.Count;\n"
        f"    object Full => typeof(global::{_ENGINE}.Runner.Host<int>);\n}}\n"
    )
    # When: its references are collected
    observed = _references(tmp_path, body)
    # Then: the typed relative and the fully qualified references count, the member does not
    assert observed == {(4, f"{_ENGINE}.Engine"), (6, f"{_ENGINE}.Runner")}


def test_should_list_project_and_package_references_when_a_project_is_read(
    tmp_path: Path,
) -> None:
    # Given: a project with one project reference and one package reference
    _family(tmp_path, f"namespace {_ENGINE}.Kernels;\n")
    project = tmp_path / "Engine/Engine.csproj"
    # When: both reference kinds are read
    projects = project_references(project)
    packages = package_references(project)
    # Then: each is returned with its line and resolved identity
    assert projects == ((3, (tmp_path / "Shared/Shared.csproj").resolve()),)
    assert packages == ((4, "Vendor.Package"),)


def _fixture_layout(tmp_path: Path, document: dict[str, object]) -> LayoutInput:
    runner_row = MatrixRow(
        owner="runner",
        allowed_roles=frozenset(),
        qualified_roles=frozenset(),
        must_not=frozenset(),
        standard_library_only=False,
        exceptions=(),
    )
    matrix = DependencyMatrix(
        facades=("kernels", "engine", "runner"), rows={"runner": runner_row}, codecs=()
    )
    return LayoutInput(
        repository_root=tmp_path,
        document=document,
        layout_path="spec/dotnet-package-layout.json",
        registered=frozenset({"dotnet_fixture"}),
        decision={"normative_value": {}},
        matrix=matrix,
    )


def _fixture_engine_entry() -> dict[str, object]:
    return {
        "engine_id": "dotnet_fixture",
        "facade_paths": [
            {"facade_id": "kernels", "path": "Engine/kernels"},
            {"facade_id": "engine", "path": "Engine/engine"},
            {"facade_id": "runner", "path": "Engine/runner"},
        ],
        "executable": {"project_id": "engine"},
    }


def test_should_allow_declared_package_and_reject_undeclared_package_when_audited(
    tmp_path: Path,
) -> None:
    # Given: a C# layout whose engine project references one declared and one undeclared package
    _family(tmp_path, f"namespace {_ENGINE}.Kernels;\n")
    project = tmp_path / "Engine/Engine.csproj"
    project.write_text(
        '<Project Sdk="Microsoft.NET.Sdk">\n  <ItemGroup>\n'
        '    <PackageReference Include="System.Numerics.Tensors" />\n'
        '    <PackageReference Include="Undeclared.Package" />\n'
        "  </ItemGroup>\n</Project>\n",
        encoding="utf-8",
    )
    document: dict[str, object] = {
        "schema": "kamerton.dotnet-package-layout/v1",
        "engines": [_fixture_engine_entry()],
        "projects": [
            {
                "id": "engine",
                "kind": "production",
                "owner": "engine:dotnet_fixture",
                "path": "Engine/Engine.csproj",
            },
        ],
        "project_dependency_edges": [
            {
                "owner_project_id": "engine",
                "may_depend_on_project_ids": [],
                "may_depend_on_packages": ["System.Numerics.Tensors"],
            }
        ],
    }

    # When: the shared project-reference audit runs
    units = list(audit_csharp_layout(_fixture_layout(tmp_path, document)))
    findings = [finding for unit in units for finding in unit.findings]

    # Then: the declared package passes while the undeclared package triggers RULE_PACKAGE_REFERENCE
    assert len(findings) == 1
    assert findings[0].rule_id == RULE_PACKAGE_REFERENCE
    assert findings[0].target is not None
    assert findings[0].target.name == "Undeclared.Package"


def test_should_enforce_declared_edges_on_auxiliary_projects_when_audited(tmp_path: Path) -> None:
    # Given: an auxiliary project declaring only 'engine' while referencing 'shared' and a package.
    _family(tmp_path, f"namespace {_ENGINE}.Kernels;\n")
    (tmp_path / "Engine/Engine.csproj").write_text(
        '<Project Sdk="Microsoft.NET.Sdk" />\n', encoding="utf-8"
    )
    aux_path = tmp_path / "Aux/Aux.csproj"
    aux_path.parent.mkdir(parents=True)
    aux_path.write_text(
        '<Project Sdk="Microsoft.NET.Sdk">\n  <ItemGroup>\n'
        '    <ProjectReference Include="../Engine/Engine.csproj" />\n'
        '    <ProjectReference Include="../Shared/Shared.csproj" />\n'
        '    <PackageReference Include="Unexpected.Bench" />\n'
        "  </ItemGroup>\n</Project>\n",
        encoding="utf-8",
    )
    document: dict[str, object] = {
        "schema": "kamerton.dotnet-package-layout/v1",
        "engines": [_fixture_engine_entry()],
        "projects": [
            {
                "id": "engine",
                "kind": "production",
                "owner": "engine:dotnet_fixture",
                "path": "Engine/Engine.csproj",
            },
            {
                "id": "shared",
                "kind": "production",
                "owner": "shared",
                "path": "Shared/Shared.csproj",
            },
        ],
        "auxiliary_projects": [
            {
                "id": "aux_bench",
                "kind": "auxiliary",
                "owner": "engine:dotnet_fixture",
                "path": "Aux/Aux.csproj",
                "may_depend_on_project_ids": ["engine"],
                "may_depend_on_packages": [],
            }
        ],
        "project_dependency_edges": [
            {"owner_project_id": "engine", "may_depend_on_project_ids": []},
            {"owner_project_id": "shared", "may_depend_on_project_ids": []},
        ],
    }

    # When: the C# layout edge audit runs.
    findings = [
        finding
        for unit in audit_csharp_layout(_fixture_layout(tmp_path, document))
        for finding in unit.findings
    ]

    # Then: 'engine' is accepted while undeclared 'shared' and 'Unexpected.Bench' are rejected.
    assert [finding.rule_id for finding in findings] == [
        RULE_PACKAGE_REFERENCE,
        RULE_PACKAGE_REFERENCE,
    ]
    assert {finding.target.name for finding in findings if finding.target is not None} == {
        "shared",
        "Unexpected.Bench",
    }
    assert any(
        finding.message == "auxiliary project aux_bench references package Unexpected.Bench"
        for finding in findings
    )
