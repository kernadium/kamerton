"""Cargo keeps ownership of lock resolution, packages, targets and profiles."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from ..registry import BuildError, Registry


def _option(command: list[str], name: str) -> str | None:
    if name not in command:
        return None
    values = command[command.index(name) + 1 : command.index(name) + 2]
    if not values or values[0].startswith("-"):
        raise BuildError(f"Cargo option {name} requires a value; repair registered argv.", 2)
    return values[0]


def setup_commands(row: dict[str, Any], registry: Registry) -> list[list[str]]:
    selections: set[tuple[str, str | None]] = set()
    for commands in row["gates"].values():
        for command in commands:
            if "cargo" not in command or command[command.index("cargo") + 2 :][:1] == ["fmt"]:
                continue
            manifest = _option(command, "--manifest-path")
            if manifest is None:
                raise BuildError("Cargo setup requires the native --manifest-path; repair argv.", 2)
            target = _option(command, "--target")
            selections.add((manifest, target))
    # Cargo owns the workspace lock closure, including dev-dependencies.
    return [
        [
            "cargo",
            "+" + registry.version("rust"),
            "fetch",
            "--locked",
            "--manifest-path",
            manifest,
            *(["--target", target] if target else []),
        ]
        for manifest, target in sorted(selections, key=lambda pair: (pair[0], pair[1] or ""))
    ]


def validate(command: list[str], required_version: str) -> None:
    cargo = command.index("cargo") if "cargo" in command else None
    if (cargo is not None and command[cargo + 1 : cargo + 2] != ["+" + required_version]) or (
        command[:2] == ["rustup", "run"] and command[2:3] != [required_version]
    ):
        raise ValueError(
            "Registered Cargo pin differs from rust-toolchain.toml; "
            "repair the registered command to match the native pin."
        )
    if any(action in command for action in ("build", "test", "clippy", "check", "doc")) and (
        "--locked" not in command or "--offline" not in command
    ):
        raise ValueError("Cargo checks require --locked --offline; repair registered argv.")


def require_environment(environment: Mapping[str, str]) -> None:
    importlib.import_module(
        "kamerton_quality.coverage_rust.coverage_rust_environment"
    ).reject_caller_overrides(environment)


def telemetry(environment: Mapping[str, str]) -> dict[str, str]:
    del environment
    return {"setting": "not_applicable_to_registered_Rust_Cargo_commands"}
