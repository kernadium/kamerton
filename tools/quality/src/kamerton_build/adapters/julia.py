"""Pkg setup and the registered Julia command retain native environment settings."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .. import shared_tools
from ..registry import BuildError, Registry


def setup_commands(row: dict[str, Any], registry: Registry) -> list[list[str]]:
    del registry
    projects = {
        part.removeprefix("--project=")
        for commands in row["gates"].values()
        for command in commands
        for part in command
        if part.startswith("--project=")
    }
    return [
        [
            "julia",
            "--startup-file=no",
            "--history-file=no",
            "--project=" + project,
            "-e",
            "using Pkg; Pkg.instantiate(;verbose=true)",
        ]
        for project in sorted(projects)
    ]


def setup_shared_depot(
    registry: Registry, run: Callable[[list[str], bool, Mapping[str, str]], int]
) -> set[tuple[str, ...]]:
    """Instantiate every registered Julia project once into the shared package depot.

    Installation downloads into the new folder; verification is offline, with the work
    folder's depot first, so Julia only reads the shared folder.
    """
    root = registry.root
    shared_tools.check_locator(root, shared_tools.JULIA_SHARED_DEPOT)
    commands = sorted(
        {
            tuple(command)
            for row in registry.select("julia", None)
            for command in setup_commands(row, registry)
        }
    )
    julia = shutil.which("julia")
    if julia is None:
        raise BuildError("Julia is unavailable; run doctor.")

    lock_inputs = shared_tools.julia_lock_inputs(root)
    executed: set[tuple[str, ...]] = set()

    def run_all(folder: Path, *, offline: bool) -> None:
        depot = (
            f"{shared_tools.julia_work_depot(root)}{os.pathsep}{folder}" if offline else str(folder)
        )
        inputs = {
            "JULIA_DEPOT_PATH": depot,
            "JULIA_PKG_PRECOMPILE_AUTO": shared_tools.JULIA_SHARED_DEPOT_PRECOMPILE_AUTO,
        }
        project_commands = list(commands)
        if shared_tools.JULIA_CPU_ARTIFACT_HELPER in lock_inputs:
            project_commands.append(
                (
                    "julia",
                    "--startup-file=no",
                    "--history-file=no",
                    "--compiled-modules=existing",
                    "--project=" + shared_tools.JULIA_REACTANT_PROJECT,
                    shared_tools.JULIA_CPU_ARTIFACT_HELPER,
                    "verify" if offline else "stage",
                    str(folder),
                )
            )
        for command in project_commands:
            code = run(list(command), offline, inputs)
            if code:
                raise BuildError(f"Julia depot command failed ({code}): {' '.join(command)}", 1)
            executed.add(command)

    install = shared_tools.Install(
        "julia-depot", lock_inputs, {"julia": str(Path(julia).resolve())}
    )
    folder = shared_tools.ensure(
        install,
        lambda created: run_all(created, offline=False),
        lambda folder: run_all(folder, offline=True),
    )
    shared_tools.link(root, shared_tools.JULIA_SHARED_DEPOT, folder)
    return executed


def validate(command: list[str], required_version: str) -> None:
    del required_version
    if "julia" in command and "JULIA_PKG_OFFLINE=true" not in command:
        raise ValueError("Julia checks require JULIA_PKG_OFFLINE=true.")


def telemetry(environment: Mapping[str, str]) -> dict[str, str]:
    return {
        "setting": environment.get("JULIA_PKG_SERVER", "unset"),
        "scope": "package_server_requests_not_all_Julia_telemetry",
    }
