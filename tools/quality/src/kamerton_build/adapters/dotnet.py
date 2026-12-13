"""Native locked NuGet restore; builds/tests may not restore implicitly.

Setup then restores the repository's local .NET tools (.config/dotnet-tools.json: CSharpier,
whose check the format gate runs) into the same work-folder package folder, from their reviewed
packages only (dotnet_tools.restore_local_tools)."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..registry import BuildError, Registry


def setup_commands(row: dict[str, Any], registry: Registry) -> list[list[str]]:
    del registry
    commands = row["gates"].get("build", [])
    if not commands or any(
        not command[2:3]
        or command[:2] != ["dotnet", "build"]
        or not command[2].endswith((".csproj", ".slnx"))
        for command in commands
    ):
        raise BuildError(
            ".NET build requires dotnet build PROJECT.csproj or SOLUTION.slnx; "
            "repair registered argv.",
            2,
        )
    return [
        ["dotnet", "restore", command[2], "--locked-mode", "--disable-build-servers"]
        for command in commands
    ]


def require_dotnet_inputs(root: Path, targets: Sequence[str]) -> None:
    """Validate declared .NET solution and project build roots against closed source inputs."""
    if not targets:
        return
    source = importlib.import_module("kamerton_benchmark.compiler_inputs.dotnet_source_inputs")
    solutions = [target for target in targets if target.endswith(".slnx")]
    projects = [target for target in targets if not target.endswith(".slnx")]
    try:
        for solution in solutions:
            source.dotnet_solution_inputs(root, solution)
        if projects:
            source.dotnet_project_inputs(root, projects)
    except source.BenchmarkError as error:
        raise BuildError(str(error), 2) from error


def validate(command: list[str], required_version: str) -> None:
    del required_version
    if (
        "dotnet" in command
        and any(action in command for action in ("build", "test"))
        and "--no-restore" not in command
    ):
        raise ValueError(".NET checks require --no-restore; repair the registered command.")


def require_environment(environment: Mapping[str, str]) -> None:
    importlib.import_module(
        "kamerton_quality.coverage_execution.coverage_environment"
    ).reject_caller_overrides(environment)


# The other off-switches the .NET toolchain and its ONNX Runtime package read, beside the
# command line's own telemetry opt-out.
OTHER_OFF_SWITCHES = (
    "DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE",
    "DOTNET_SDK_VULNERABILITY_CHECK_DISABLE",
    "ORT_DISABLE_TELEMETRY",
)


def telemetry(environment: Mapping[str, str]) -> dict[str, str]:
    return {
        "setting": environment.get("DOTNET_CLI_TELEMETRY_OPTOUT", "unset"),
        **{name: environment.get(name, "unset") for name in OTHER_OFF_SWITCHES},
    }
