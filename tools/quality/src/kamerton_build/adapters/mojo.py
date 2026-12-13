"""Delegate to the native Mojo Makefile without an alternative build recipe."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ..registry import BuildError, Registry, contained


def setup_commands(row: dict[str, Any], registry: Registry) -> list[list[str]]:
    commands = row["gates"].get("build", [])
    if not commands or commands[0][:2] != ["make", "-f"] or not commands[0][3:]:
        raise BuildError("Mojo build requires make -f MAKEFILE TARGET; repair registered argv.", 2)
    command = list(commands[0])
    makefile = contained(registry.root, command[2]).read_text()
    manifest = re.search(r"^FORMATTER_SHIM_MANIFEST := (\S+)$", makefile, re.MULTILINE)
    if manifest is None:
        raise BuildError("Mojo Makefile must declare FORMATTER_SHIM_MANIFEST; repair that file.", 2)
    contained(registry.root, manifest[1])
    command[-1] = "verify-max-toolchain"
    return [
        command,
        [
            "cargo",
            "+" + registry.version("rust"),
            "fetch",
            "--locked",
            "--manifest-path",
            manifest[1],
        ],
    ]


def validate(command: list[str], required_version: str) -> None:
    del required_version
    if "make" not in command and not any(part.startswith(".venv/") for part in command):
        raise ValueError("Mojo check must use its registered native or shared checker command.")


def telemetry(environment: Mapping[str, str]) -> dict[str, str]:
    return {
        "setting": environment.get("MODULAR_TELEMETRY_ENABLED", "unset"),
        "effective_compiler_setting": "not_observed",
    }
