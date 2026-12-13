"""The .NET format gates: CSharpier owns the layout, dotnet format the style and analyzer rules."""

from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree

import pytest
from kamerton_build import execution, shared_tools
from kamerton_build.adapters import dotnet, dotnet_tools
from kamerton_build.registry import Registry
from kamerton_quality.gate_registry import load_quality_components

_ROOT = Path(__file__).resolve().parents[4]
_DOTNET_COMPONENTS = ("dotnet_educational", "dotnet_optimized")
_CHECK_ONLY = ("--verify-no-changes", "--no-restore")


def _format_rows() -> dict[str, tuple[tuple[str, ...], ...]]:
    components = load_quality_components(_ROOT / "spec/quality-gates.json", _ROOT)
    return {
        component.component_id: component.gates["format"]
        for component in components
        if component.component_id in _DOTNET_COMPONENTS
    }


def _expanded_projects(target: str) -> list[str]:
    if not target.endswith(".slnx"):
        return [target]
    solution_path = _ROOT / target
    root = ElementTree.parse(solution_path).getroot()
    base = solution_path.parent.relative_to(_ROOT)
    return [(base / element.attrib["Path"]).as_posix() for element in root.iter("Project")]


def _projects(rows: tuple[tuple[str, ...], ...], kind: str) -> list[str]:
    covered: list[str] = []
    for row in rows:
        if row[:3] == ("dotnet", "format", kind):
            covered.extend(_expanded_projects(row[3]))
    return covered


def test_should_cover_every_project_with_style_and_analyzers_when_registered() -> None:
    # Given: registered .NET format gates and the layout's covered and auxiliary projects
    rows = _format_rows()
    layout = json.loads((_ROOT / "spec/dotnet-package-layout.json").read_text(encoding="utf-8"))
    layout_projects = {
        project["path"] for project in (*layout["projects"], *layout.get("auxiliary_projects", ()))
    }
    # When: each component's style and analyzer targets are expanded to projects
    style = {component: _projects(rows[component], "style") for component in rows}
    analyzers = {component: _projects(rows[component], "analyzers") for component in rows}
    # Then: every row is check-only, the two rule sets name the same projects once each, each
    # component stays engine-scoped, and together they cover every project of the layout
    assert set(rows) == set(_DOTNET_COMPONENTS)
    for component, component_rows in rows.items():
        for row in component_rows:
            if row[:2] == ("dotnet", "format"):
                assert row[4:] == _CHECK_ONLY
        assert style[component] == analyzers[component]
        assert len(set(style[component])) == len(style[component])
    assert set().union(*style.values()) == layout_projects
    assert not any("Kamerton.Optimized" in path for path in style["dotnet_educational"])
    assert not any("Kamerton.Educational" in path for path in style["dotnet_optimized"])


def test_should_run_csharpier_over_the_layout_root_when_a_dotnet_format_gate_runs() -> None:
    # Given: the registered .NET format gates and the layout root
    rows = _format_rows()
    layout = json.loads((_ROOT / "spec/dotnet-package-layout.json").read_text(encoding="utf-8"))
    # When: the CSharpier rows of each component are read
    csharpier = {
        component: [row for row in component_rows if row[:2] == ("dotnet", "csharpier")]
        for component, component_rows in rows.items()
    }
    # Then: each component checks the whole layout root once, in check mode
    assert csharpier == {
        component: [("dotnet", "csharpier", "check", layout["layout_root"])]
        for component in _DOTNET_COMPONENTS
    }


def test_should_restore_the_local_tools_once_when_dotnet_rows_are_set_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the build registry's .NET rows, with every native command and tool restore recorded
    registry = Registry.load(_ROOT)
    rows = registry.select("dotnet", None)
    commands: list[list[str]] = []
    restored_from: list[tuple[Path, Path]] = []

    def run(_root: Path, argv: list[str], **_options: object) -> int:
        commands.append(argv)
        return 0

    def restore(root: Path, shared_root: Path, _run: object) -> set[tuple[str, ...]]:
        restored_from.append((root, shared_root))
        return {dotnet_tools.TOOL_RESTORE}

    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "run_command", run)
    monkeypatch.setattr(execution, "restore_local_tools", restore)
    # When: setup runs for both rows
    execution.setup(registry, rows)
    # Then: each row adds only its project restores, and the tools are restored once for both,
    # from the reviewed packages in the shared-tools folder
    project_restores = [dotnet.setup_commands(row, registry) for row in rows]
    assert len(rows) == len(_DOTNET_COMPONENTS)
    assert all(command[:2] == ["dotnet", "restore"] for row in project_restores for command in row)
    assert not any(command[:3] == ["dotnet", "tool", "restore"] for command in commands)
    assert restored_from == [(registry.root, shared_tools.SHARED_TOOLS_ROOT)]


def test_should_keep_shared_compilation_disabled_when_dotnet_gates_are_registered() -> None:
    # Given: the registered .NET build, lint, typecheck, and test gates
    registry = Registry.load(_ROOT)
    rows = registry.select("dotnet", None)
    # When: every registered dotnet build/test command is inspected
    commands = [
        command
        for row in rows
        for gate_id in ("build", "lint", "typecheck", "test")
        for command in row["gates"][gate_id]
    ]
    # Then: every command disables Roslyn shared compilation and MSBuild node reuse
    assert commands
    assert all("-p:UseSharedCompilation=false" in command for command in commands)
    assert all("-p:UseSharedCompilation=true" not in command for command in commands)
    assert all("-nodeReuse:false" in command for command in commands)
