"""Actual Ninja-emitted C++ module scans, map generation and response-file bytes."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .cpp_build_inputs import (
    atomic_bytes,
    canonical_path,
    command_arguments,
    native_input_errors,
    ninja_inputs,
    regular_bytes,
)
from .source_inputs import SourceInputError


@dataclass(frozen=True, slots=True)
class ModuleScan:
    source: Path
    object_path: Path
    command: tuple[str, ...]
    dependency_target: str
    dependency_payload: str
    recipe: str


@dataclass(frozen=True, slots=True)
class _Recipe:
    directory: Path
    source: Path
    output: str
    arguments: tuple[str, ...]
    command: str


def uses_module_inputs(arguments: list[str]) -> bool:
    return any(argument.startswith("@") and argument.endswith(".modmap") for argument in arguments)


def _ninja(build: Path, *arguments: str) -> str:
    return ninja_inputs(build, *arguments)


def _commands(build: Path, rules: list[str]) -> list[_Recipe]:
    records: object = json.loads(_ninja(build, "compdb", "-x", *rules))
    if not isinstance(records, list) or not records:
        raise SourceInputError("native module dependency command denominator is empty")
    result: list[_Recipe] = []
    for row in records:
        if (
            not isinstance(row, dict)
            or set(row) != {"directory", "file", "output", "command"}
            or any(not isinstance(value, str) for value in row.values())
        ):
            raise SourceInputError("native module dependency command fields differ")
        fields = cast(dict[str, str], row)
        directory = Path(fields["directory"])
        result.append(
            _Recipe(
                directory,
                (directory / fields["file"]).resolve(),
                fields["output"],
                tuple(command_arguments({"command": fields["command"]})),
                fields["command"],
            )
        )
    return result


def _run(arguments: Sequence[str], directory: Path) -> bytes:
    if (
        not arguments
        or not Path(arguments[0]).is_absolute()
        or any(word in {"&&", "||", "|", ";", ">", "<"} for word in arguments)
    ):
        raise SourceInputError("native module dependency command has unresolved shell operations")
    result = subprocess.run(arguments, cwd=directory, capture_output=True, timeout=120, check=False)
    if result.returncode or result.stderr:
        raise SourceInputError(f"native module dependency command failed: {result.stderr!r}")
    return result.stdout


def _scan(row: _Recipe) -> ModuleScan:
    directory = row.directory
    output = row.output
    arguments = list(row.arguments)
    # This is the emitted Ninja redirection/rename, not an arbitrary shell command.
    expected = [">", output + ".tmp", "&&", "mv", output + ".tmp", output]
    if arguments[-len(expected) :] != expected:
        raise SourceInputError("native module scan has an unknown output-publication recipe")
    arguments = arguments[: -len(expected)]
    target = directory / output
    target.parent.mkdir(parents=True, exist_ok=True)
    dependency = (directory / _option_value(arguments, "-MF")).resolve()
    dependency.parent.mkdir(parents=True, exist_ok=True)
    temporary = dependency.with_name(dependency.name + ".compiler-inputs")
    atomic_bytes(temporary, b"")
    try:
        arguments[arguments.index("-MF") + 1] = str(temporary)
        payload = _run(arguments, directory)
        dependency_payload = regular_bytes(temporary)
        atomic_bytes(dependency, dependency_payload)
        atomic_bytes(target, payload)
    finally:
        temporary.unlink(missing_ok=True)
    return ModuleScan(
        row.source,
        (directory / _option_value(arguments, "-o")).resolve(),
        tuple(arguments),
        _option_value(arguments, "-MT"),
        dependency_payload.decode("utf-8"),
        row.command,
    )


@native_input_errors
def prepare_module_inputs(build: Path) -> dict[tuple[Path, Path], ModuleScan]:
    """Run the real generated scan/map recipes before the producer stamp, never a nested build."""
    rules = _ninja(build, "rules").splitlines()
    scans = [rule for rule in rules if rule.startswith("CXX_SCAN__")]
    maps = [rule for rule in rules if rule.startswith("CXX_DYNDEP__")]
    if not scans or not maps:
        raise SourceInputError(
            "compiler response operands have no native module preparation recipe"
        )
    # Two workers use the same two-CPU acceptance envelope; no compiler objects execute here.
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = tuple(workers.map(_scan, _commands(build, scans)))
    _run_maps(_commands(build, maps))
    return {(row.source, row.object_path): row for row in results}


def _run_maps(recipes: Sequence[_Recipe]) -> None:
    pending = {(row.directory / row.output).resolve(): row for row in recipes}
    if len(pending) != len(recipes):
        raise SourceInputError("native module-map recipes repeat an output")
    while pending:
        ready: list[Path] = []
        for directory, row in pending.items():
            arguments = row.arguments
            declarations = [
                word.removeprefix("--tdi=") for word in arguments if word.startswith("--tdi=")
            ]
            if len(declarations) != 1:
                raise SourceInputError("native module map lacks its unique dependency declaration")
            declaration = declarations[0]
            dependencies = _map_dependencies(row.directory / declaration)
            if not any(output.parent in dependencies for output in pending):
                _run(arguments, row.directory)
                ready.append(directory)
        if not ready:
            raise SourceInputError(
                "native module-map generation has an unresolved dependency cycle"
            )
        for directory in ready:
            del pending[directory]


def _option_value(arguments: Sequence[str], option: str) -> str:
    if arguments.count(option) != 1 or arguments[-1] == option:
        raise SourceInputError("native module dependency option lacks its unique value")
    return arguments[arguments.index(option) + 1]


@native_input_errors
def verify_module_command(
    recipe: str, command: list[str], directory: Path, configuration: dict[str, object]
) -> None:
    """Only dependency-output staging may differ from the actual emitted scan recipe."""
    arguments = command_arguments({"command": recipe})
    publication_width = 6
    if len(arguments) < publication_width:
        raise SourceInputError("native module scan recipe is truncated")
    output = arguments[-1]
    if arguments[-publication_width:] != [
        ">",
        output + ".tmp",
        "&&",
        "mv",
        output + ".tmp",
        output,
    ]:
        raise SourceInputError("native module scan publication recipe differs")
    arguments = arguments[:-publication_width]
    dependency = canonical_path(directory / _option_value(arguments, "-MF"), configuration)
    expected = str(dependency.with_name(dependency.name + ".compiler-inputs"))
    if _option_value(command, "-MF") != expected:
        raise SourceInputError(
            "native scan dependency output differs from its authenticated staging path"
        )
    arguments[arguments.index("-MF") + 1] = expected
    if arguments != command:
        raise SourceInputError("native module dependency command differs from its emitted recipe")


def _map_dependencies(declaration: Path) -> list[Path]:
    inputs: object = json.loads(regular_bytes(declaration))
    if not isinstance(inputs, dict):
        raise SourceInputError("native module-map dependency declaration is malformed")
    result: list[Path] = []
    for key in ("linked-target-dirs", "forward-modules-from-target-dirs"):
        values = inputs.get(key)
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise SourceInputError("native module-map dependency directories are malformed")
        result.extend(Path(value).resolve() for value in cast(list[str], values))
    return result


@native_input_errors
def response_inputs(
    arguments: list[str], directory: Path, *, record: dict[str, object] | None = None
) -> list[dict[str, object]]:
    """Record actual response bytes unchanged; absent/recursive inputs refuse, not empty."""
    records: list[dict[str, object]] = []
    for argument in arguments:
        if not argument.startswith("@"):
            continue
        path = canonical_path(directory / argument[1:], record or {})
        if path.is_symlink() or path.resolve(strict=True) != path.absolute():
            raise SourceInputError("compiler response input traverses a symlink")
        payload = path.read_bytes()
        text = payload.decode("utf-8")
        if any(value.startswith("@") for value in shlex.split(text)):
            raise SourceInputError("nested compiler response inputs require explicit discovery")
        records.append(
            {
                "path": str(path),
                "contents": text,
                "byte_count": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return records


@native_input_errors
def verify_response_inputs(records: object, *, live: bool) -> None:
    if not isinstance(records, list):
        raise SourceInputError("compiler response evidence is malformed")
    for record in records:
        if not isinstance(record, dict) or set(record) != {
            "path",
            "contents",
            "byte_count",
            "sha256",
        }:
            raise SourceInputError("compiler response evidence fields differ")
        contents, path = record["contents"], record["path"]
        if (
            not isinstance(contents, str)
            or not isinstance(path, str)
            or not Path(path).is_absolute()
        ):
            raise SourceInputError("compiler response evidence lacks original bytes or location")
        if type(record["byte_count"]) is not int:
            raise SourceInputError("compiler response evidence byte count is not an integer")
        payload = contents.encode("utf-8")
        if (record["byte_count"], record["sha256"]) != (
            len(payload),
            hashlib.sha256(payload).hexdigest(),
        ):
            raise SourceInputError("compiler response evidence digest differs from original bytes")
        if live:
            target = Path(path)
            if target.is_symlink() or target.resolve(strict=True) != target.absolute():
                raise SourceInputError("compiler response input traverses a symlink")
            if regular_bytes(target) != payload:
                raise SourceInputError("compiler response input changed after native discovery")
