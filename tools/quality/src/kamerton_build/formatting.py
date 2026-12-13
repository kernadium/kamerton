"""One native formatter command, with ordinary list sorting and literal extent checks."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import rfc8785

from . import execution
from .generate import _codebook_words
from .registry import BuildError, Registry, contained, read_json

_CPP_SUFFIXES = {".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hip"}


def _cpp_sources(registry: Registry, row: dict[str, Any]) -> list[str]:
    roots = [row["path"], "src/cpp/test"]
    layout = json.loads((registry.root / "spec/cpp-package-layout.json").read_bytes())
    roots.extend(package["path"] for package in layout["shared_packages"])
    return sorted(
        {
            path.relative_to(registry.root).as_posix()
            for root in roots
            for path in contained(registry.root, root).rglob("*")
            if path.is_file()
            and not path.is_symlink()
            and path.suffix in _CPP_SUFFIXES
            and "vendor" not in path.relative_to(registry.root).parts
        }
    )


def _dotnet_commands(row: dict[str, Any]) -> list[list[str]]:
    """dotnet format's style and analyzer fixes first, then CSharpier, which owns the layout and
    so has the last word on it."""
    fixes: list[list[str]] = []
    layout: list[list[str]] = []
    for command in row["gates"]["format"]:
        if command[:3] == ["dotnet", "csharpier", "check"]:
            layout.append(["dotnet", "csharpier", "format", *command[3:]])
        elif command[:2] == ["dotnet", "format"]:
            fixes.append([argument for argument in command if argument != "--verify-no-changes"])
        else:
            raise BuildError(f"unknown .NET format command: {' '.join(command)}", 2)
    return [*fixes, *layout]


def formatter_commands(registry: Registry, row: dict[str, Any]) -> list[list[str]]:
    """Use the registered formatter/profile, replacing only its check-only mode."""
    family = row["development"]["family"]
    if family == "dotnet":
        return _dotnet_commands(row)
    if family == "cpp":
        return [["clang-format", "-i", *_cpp_sources(registry, row)]]
    if family == "mojo":
        command = list(row["gates"]["format"][0])
        command[-1:] = ["verify-mojo-format-toolchain", "verify-mojo-native-toolchain"]
        native = sorted(
            path.relative_to(registry.root).as_posix()
            for path in (registry.root / "src/mojo").rglob("*")
            if path.is_file() and not path.is_symlink() and path.suffix in {".c", ".h"}
        )
        return [
            command,
            [
                "mblack",
                "--target-version",
                "mojo",
                "--safe",
                "--workers",
                "1",
                "--include",
                r"\.mojo$",
                "src/mojo",
            ],
            ["/usr/sbin/clang-format", "--style=LLVM", "-i", *native],
        ]
    result: list[list[str]] = []
    for original in row["gates"]["format"]:
        command = [
            argument
            for argument in original
            if argument not in {"--check", "--verify-no-changes", "--dry-run", "--Werror"}
        ]
        if "clang-format" in command:
            command.insert(command.index("clang-format") + 1, "-i")
        elif family == "julia":
            quality_script = "src/julia/Kamerton/quality.jl"
            index = command.index(quality_script)
            command[index:] = [
                "-e",
                "using JuliaFormatter; format(only(ARGS); overwrite=true, throw_on_error=true)",
                Path(quality_script).parent.as_posix(),
            ]
        elif "ruff" in command:
            imports = list(command)
            imports[imports.index("format")] = "check"
            imports[imports.index("check") + 1 : imports.index("check") + 1] = [
                "--select",
                "I",
                "--fix",
            ]
            result.append(imports)
        if command[-1:] == ["--"]:
            command.pop()
        result.append(command)
    return result


def _sort_changed_lists(root: Path) -> list[str]:
    commands = (
        ["diff", "--name-only", "HEAD", "--", "spec"],
        ["ls-files", "--others", "--exclude-standard", "--", "spec"],
    )
    names: set[str] = set()
    for command in commands:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *command],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode:
            raise BuildError(
                "Cannot discover affected lists; repair Git metadata, not a guessed file roster.", 1
            )
        names.update(result.stdout.splitlines())
    changed = []
    for name in sorted(names):
        path = contained(root, name)
        if path.suffix != ".json" or not path.is_file() or name.startswith("spec/assets/"):
            continue
        original = path.read_text()
        document = read_json(path)
        if name == "spec/source-ownership.json":
            document["entries"].sort(key=lambda row: row["path"])
        # Do not reorder numerical sequences, operation schedules or protocol wire fields.
        payload = (
            json.dumps(document, sort_keys=True, indent=2) + "\n"
            if original.startswith("{\n")
            else rfc8785.dumps(document).decode("utf-8")
        )
        if payload != original:
            path.write_text(payload)
            changed.append(name)
    return changed


def format_sources(registry: Registry, rows: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    execution.require_tools(registry, rows)
    execution._quality_ready(registry.root)
    unique: dict[tuple[str, ...], None] = {}
    for row in rows:
        for command in formatter_commands(registry, row):
            unique[tuple(command)] = None
    failures = []
    for command_key in unique:
        status = execution.run_command(registry.root, list(command_key))
        if status:
            failures.append({"argv": list(command_key), "exit": status})
    if failures:
        raise BuildError(
            "A native formatter failed. Why: one mechanical command must apply each selected "
            "language's real formatting rules. Repair its reported source/tool prerequisite; "
            "do not suppress diagnostics or substitute another formatter. Tool integrity is "
            "non-waivable; tool upgrades are reviewed separately.",
            1,
            {"failures": failures},
        )
    sorted_lists = _sort_changed_lists(registry.root)
    lengths = (
        _codebook_words(registry.root) if (registry.root / "canonical-reference").is_dir() else {}
    )
    return {
        "formatters": [list(command) for command in unique],
        "sorted_lists": sorted_lists,
        "literal_lengths": {name: len(words) for name, words in lengths.items()},
        "generated_answers": (
            "not_regenerated; regenerate once only when generator inputs or format change"
        ),
        "release_evidence": False,
    }
