"""Registered Cargo recipe selection and compiler-command derivation for Rust source binding."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kamerton_smoke.source_inputs import SourceInputError

STANDALONE_CPU_FLAG = "--standalone-cpu"
_VALUE_OPTIONS = frozenset(
    {
        "--manifest-path",
        "-p",
        "--package",
        "--features",
        "--target",
        "--target-dir",
        "--profile",
        "--config",
        "--jobs",
        "-j",
        "--exclude",
        "--test",
        "--bin",
        "--example",
        "--bench",
    }
)


@dataclass(frozen=True)
class CargoRecipe:
    command: list[str]
    declaration: dict[str, Any]
    anchor: tuple[str, ...]
    crate: dict[str, Any]
    gate: str
    standalone_cpu: bool = False


def registered_gate_commands(row: dict[str, Any], gate: str) -> list[list[str]]:
    commands = list(row["gates"][gate])
    pre_push = row.get("pre_push_gates")
    if isinstance(pre_push, dict):
        commands.extend(pre_push.get(gate, ()))
    return commands


def standalone_cpu_gate_commands(row: dict[str, Any], gate: str) -> list[list[str]]:
    standalone = row.get("development", {}).get("standalone_cpu_gates")
    if not isinstance(standalone, dict):
        return []
    return list(standalone.get(gate, ()))


def bound_build_argv(
    root: Path, engine: str, command: list[str], *, gate: str = "build"
) -> list[str]:
    """Wrap exact engine recipes; doc/vendor-only tests do not produce engine records."""
    if not engine.startswith("rust_") or "cargo" not in command or gate not in {"build", "test"}:
        return command
    if "--doc" in command or (
        "--lib" in command
        and not any(flag in command for flag in ("--all-targets", "--bins", "--tests"))
    ):
        return command
    registry = json.loads((root / "spec/quality-gates.json").read_bytes())
    rows = [row for row in registry["components"] if row["component_id"] == engine]
    if len(rows) != 1:
        raise SourceInputError("Rust source binding requires an exact registered Cargo recipe")
    commands = registered_gate_commands(rows[0], gate)
    standalone = standalone_cpu_gate_commands(rows[0], gate)
    if command in commands:
        index, extra = commands.index(command), []
    elif command in standalone:
        index, extra = standalone.index(command), [STANDALONE_CPU_FLAG]
    else:
        raise SourceInputError("Rust source binding requires an exact registered Cargo recipe")
    layout = json.loads((root / "spec/rust-package-layout.json").read_bytes())
    crate = next(row for row in layout["crates"] if row["owner"] == "engine:" + engine)
    packages = [command[pos + 1] for pos, word in enumerate(command) if word == "-p"]
    if crate["crate_name"] not in packages:
        return command
    return [
        "/usr/bin/env",
        "PYTHONPATH=canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src",
        "PYTHONDONTWRITEBYTECODE=1",
        sys.executable,
        "-m",
        "kamerton_build.adapters.rust_source_build",
        engine,
        gate,
        str(index),
        *extra,
    ]


def cargo_option(command: list[str], key: str) -> str:
    if command.count(key) != 1 or command.index(key) + 1 == len(command):
        raise SourceInputError("registered Cargo option is absent or ambiguous")
    return command[command.index(key) + 1]


def metadata_command(command: list[str], manifest: str) -> list[str]:
    """Retain the selected Cargo compiler flags, platform and feature resolution."""
    cargo = command.index("cargo")
    prefix = command[: cargo + 2]
    if "--target-dir" in command:
        directory = cargo_option(command, "--target-dir")
        environment = [word for word in command[:cargo] if not word.startswith("CARGO_TARGET_DIR=")]
        prefix = [
            *(environment or ["env"]),
            "CARGO_TARGET_DIR=" + directory,
            *command[cargo : cargo + 2],
        ]
    result = [
        *prefix,
        "metadata",
        "--manifest-path",
        manifest,
        "--format-version",
        "1",
        "--locked",
        "--offline",
        "--filter-platform",
        cargo_option(command, "--target"),
    ]
    result.extend(
        option for option in ("--no-default-features", "--all-features") if option in command
    )
    if "--features" in command:
        result.extend(("--features", cargo_option(command, "--features")))
    return result


def compiler_command(command: list[str], gate: str) -> list[str]:
    """Remove only test runtime filtering/harness arguments, never compilation selections."""
    start = command.index("cargo") + 3
    result = list(command[:start])
    expect_value = False
    for word in command[start:]:
        if word == "--":
            break
        if expect_value:
            result.append(word)
            expect_value = False
        elif word in _VALUE_OPTIONS:
            result.append(word)
            expect_value = True
        elif word.startswith("-"):
            result.append(word)
        elif gate != "test":
            raise SourceInputError("unsupported positional Cargo compilation argument")
        elif re.fullmatch(r"[A-Za-z0-9_:]+", word) is None:
            raise SourceInputError("unsupported test runtime filter")
    if expect_value:
        raise SourceInputError("Cargo compilation option has no value")
    return result


def metadata_manifest(command: list[str], crate_manifest: str) -> str:
    if "--features" in command and "/" in cargo_option(command, "--features"):
        return cargo_option(command, "--manifest-path")
    return crate_manifest


def load_recipe(
    root: Path, engine: str, gate: str, index: int, *, standalone_cpu: bool = False
) -> CargoRecipe:
    registry = json.loads((root / "spec/quality-gates.json").read_bytes())
    row = next(row for row in registry["components"] if row["component_id"] == engine)
    if gate not in {"build", "test"}:
        raise SourceInputError("unsupported registered Cargo recipe selection")
    commands = (
        standalone_cpu_gate_commands(row, gate)
        if standalone_cpu
        else registered_gate_commands(row, gate)
    )
    if index < 0 or index >= len(commands):
        raise SourceInputError("unsupported registered Cargo recipe selection")
    command = commands[index]
    if "--locked" not in command or "--offline" not in command or gate not in command:
        raise SourceInputError("registered Cargo recipe changed its closed offline shape")
    layout = json.loads((root / "spec/rust-package-layout.json").read_bytes())
    declaration = layout["consumed_inputs"][engine]
    if gate == "build":
        section = "standalone_cpu_configured_inputs" if standalone_cpu else "configured_inputs"
        configured = layout[section][engine][index]
        if configured["argv"] != command:
            raise SourceInputError("configured Cargo declaration differs from registered argv")
    crate = next(crate for crate in layout["crates"] if crate["owner"] == "engine:" + engine)
    # These actual recipe reads establish the producing commit, not the compiler closure.
    anchor = tuple(
        sorted(
            {
                crate["manifest_path"],
                "spec/quality-gates.json",
                "spec/rust-package-layout.json",
                declaration["versions_path"],
            },
            key=lambda value: value.encode("utf-8"),
        )
    )
    return CargoRecipe(command, declaration, anchor, crate, gate, standalone_cpu=standalone_cpu)
