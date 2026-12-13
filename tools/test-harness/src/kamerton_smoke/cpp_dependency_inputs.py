"""Compiler-derived dependency modes, including every HIP host/device frontend."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .cpp_build_inputs import (
    canonical_path,
    native_input_errors,
    object_value,
    recorded_project_paths,
    require_identity,
    retained_text,
    string_list,
    text_value,
)
from .cpp_module_inputs import verify_module_command, verify_response_inputs
from .input_ownership import GENERATED_OUTPUT_PATTERNS
from .make_dependencies import parse_make_dependencies
from .process import selected_executable
from .source_inputs import SourceInputError

_DEPENDENCY_FLAGS = frozenset({"-MD", "-MMD", "-MP", "-c"})
_OUTPUT_OPTIONS = frozenset({"-o", "-MF", "-MT", "-MQ"})


def dependency_arguments(arguments: Sequence[str]) -> tuple[str, ...]:
    """Preserve preprocessing options; omit output bookkeeping and link-only pairs."""
    result: list[str] = []
    cursor = 0
    while cursor < len(arguments):
        argument = arguments[cursor]
        offload_linker = argument == "-Xoffload-linker" or argument.startswith("-Xoffload-linker=")
        if offload_linker and argument.endswith("="):
            raise SourceInputError("compiler offload-linker option lacks its target")
        if argument in _OUTPUT_OPTIONS or offload_linker:
            if cursor + 1 == len(arguments) or not arguments[cursor + 1]:
                role = "offload-linker" if offload_linker else "output"
                raise SourceInputError(f"compiler {role} option lacks its value")
            # -M/-### has no device-link action: Clang correctly diagnoses these
            # as unused under -Werror. The original compile argv remains intact
            # in each unit and is checked against both real CMake/Ninja databases.
            cursor += 2
            continue
        if argument not in _DEPENDENCY_FLAGS:
            result.append(argument)
        cursor += 1
    if not result:
        raise SourceInputError("compiler dependency command is empty")
    return (*result, "-M", "-MT", "kamerton-inputs")


@native_input_errors
def dependency_paths(
    payload: str, directory: Path, target_name: str = "kamerton-inputs"
) -> tuple[Path, ...]:
    """Decode strict Make dependencies, never assume an empty offload bundle is complete."""
    names = parse_make_dependencies(payload, expected_target=target_name)
    return tuple(Path(name) if Path(name).is_absolute() else directory / name for name in names)


@dataclass(frozen=True, slots=True)
class DependencyJob:
    command: tuple[str, ...]
    paths: tuple[Path, ...]
    output: str


@dataclass(frozen=True, slots=True)
class DependencyDiscovery:
    command: tuple[str, ...]
    driver_plan: str
    jobs: tuple[DependencyJob, ...]


@dataclass(frozen=True, slots=True)
class NativePathAliases:
    """Only ambiguous native spellings, never an inferred dependency union."""

    files: frozenset[str]
    directories: frozenset[str]

    def require_unambiguous(self, path: Path) -> None:
        observed = os.path.normpath(path.absolute())
        if observed in self.files or any(
            str(parent) in self.directories for parent in Path(observed).parents
        ):
            raise SourceInputError(
                "compiler-native dependency spelling aliases a literal backslash input"
            )


@native_input_errors
def compiler_path_aliases(repository: Path) -> NativePathAliases:
    """One linear Git namespace query; lookups never enumerate path substitutions."""
    program = selected_executable(repository, "git")
    result = subprocess.run(
        (
            program,
            "--no-optional-locks",
            "--no-replace-objects",
            "-C",
            str(repository),
            "ls-files",
            "--cached",
            "--others",
            "-z",
            *(f"--exclude={pattern}" for pattern in GENERATED_OUTPUT_PATTERNS),
        ),
        capture_output=True,
        timeout=30,
        check=False,
        env={name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
    )
    if result.returncode:
        raise SourceInputError("cannot establish native dependency spelling ambiguities")
    files: set[str] = set()
    directories: set[str] = set()
    for name in result.stdout.split(b"\0"):
        candidate = repository / os.fsdecode(name)
        if not name or "\\" not in str(candidate) or not candidate.exists():
            continue
        normalized = os.path.normpath(str(candidate).replace("\\", "/"))
        if candidate.is_dir():
            directories.add(normalized)
        else:
            files.add(normalized)
    return NativePathAliases(frozenset(files), frozenset(directories))


def _hip_architectures(arguments: Sequence[str]) -> set[str]:
    return {
        word.removeprefix("--offload-arch=")
        for word in arguments
        if word.startswith("--offload-arch=")
    }


def requires_frontend_plan(arguments: Sequence[str]) -> bool:
    return bool(_hip_architectures(arguments)) and ("-xhip" in arguments or "hip" in arguments)


def clang_print_arguments(line: str) -> list[str]:
    """Decode LLVM sys::printArg quoting, which is not POSIX shlex quoting."""
    result: list[str] = []
    cursor = 0
    for match in re.finditer(r'"((?:[^"\\]|\\["\\$])*)"', line):
        if line[cursor : match.start()].strip():
            raise SourceInputError("native compiler printed argument has unknown quoting")
        result.append(re.sub(r'\\(["\\$])', r"\1", match[1]))
        cursor = match.end()
    if line[cursor:].strip() or not result:
        raise SourceInputError("native compiler printed argument is unterminated or absent")
    return result


@native_input_errors
def frontend_dependency_commands(plan: str, command: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """Authenticate the emitted frontend denominator; change only dependency-file output."""
    jobs: list[tuple[str, ...]] = []
    devices: list[str] = []
    hosts = 0
    for line in plan.splitlines():
        if not line.lstrip().startswith('"'):
            continue
        arguments = clang_print_arguments(line)
        if "-cc1" not in arguments:
            if Path(arguments[0]).name not in {"clang-offload-bundler", "llvm-offload-binary"}:
                raise SourceInputError("native dependency plan has an unknown tool job")
            continue
        if "-Eonly" not in arguments or not Path(arguments[0]).is_absolute():
            raise SourceInputError("native dependency plan lacks an original preprocessing job")
        if "-fcuda-is-device" in arguments:
            if "-target-cpu" not in arguments or arguments[-1] == "-target-cpu":
                raise SourceInputError("native dependency device job lacks its actual target")
            devices.append(arguments[arguments.index("-target-cpu") + 1])
        else:
            hosts += 1
        jobs.append(_dependency_output(arguments))
    architectures = _hip_architectures(command)
    if (
        hosts != 1
        or not architectures
        or set(devices) != architectures
        or len(devices) != len(architectures)
    ):
        raise SourceInputError("native dependency plan omits a host or device frontend")
    return tuple(jobs)


def _dependency_output(arguments: list[str]) -> tuple[str, ...]:
    if arguments[-1] == "-dependency-file":
        raise SourceInputError("native compiler dependency output lacks its location")
    if "-dependency-file" in arguments:
        arguments[arguments.index("-dependency-file") + 1] = "-"
    else:
        arguments.extend(("-dependency-file", "-"))
    return tuple(arguments)


@native_input_errors
def discover_dependencies(arguments: list[str], directory: Path) -> DependencyDiscovery:
    command = dependency_arguments(arguments)
    if requires_frontend_plan(arguments):
        plan = subprocess.run(
            (*command, "-###"),
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if plan.returncode or plan.stdout:
            raise SourceInputError("native dependency driver did not emit its preprocessing plan")
        commands = frontend_dependency_commands(plan.stderr, command)
        return DependencyDiscovery(
            command, plan.stderr, tuple(_run(row, directory) for row in commands)
        )
    return DependencyDiscovery(command, "", (_run(command, directory),))


def _run(command: tuple[str, ...], directory: Path) -> DependencyJob:
    result = subprocess.run(
        command, cwd=directory, capture_output=True, text=True, check=False, timeout=120
    )
    if result.returncode or result.stderr:
        raise SourceInputError(f"native dependency discovery failed: {result.stderr}")
    return DependencyJob(command, dependency_paths(result.stdout, directory), result.stdout)


def unit_paths(value: object, recipe: dict[str, object]) -> list[str]:
    unit = object_value(value)
    if set(unit) != {
        "source",
        "directory",
        "paths",
        "arguments",
        "compiler",
        "compiler_identity",
        "dependency_command",
        "dependency_tool_identity",
        "dependency_driver_plan",
        "dependency_jobs",
        "dependency_output",
        "dependency_recipe",
        "response_inputs",
    }:
        raise SourceInputError("native translation-unit evidence is malformed")
    arguments, command = string_list(unit["arguments"]), string_list(unit["dependency_command"])
    if not arguments or not command or not Path(command[0]).is_absolute():
        raise SourceInputError("native dependency tool command is missing")
    if not Path(text_value(unit["compiler"])).is_absolute():
        raise SourceInputError("native compiler identity is missing")
    require_identity(unit["compiler_identity"])
    require_identity(unit["dependency_tool_identity"])
    verify_response_inputs(unit["response_inputs"], live=False)
    directory = Path(text_value(unit["directory"]))
    responses = cast(list[dict[str, object]], unit["response_inputs"])
    if not directory.is_absolute() or [row["path"] for row in responses] != [
        str(canonical_path(directory / argument[1:], recipe))
        for argument in arguments
        if argument.startswith("@")
    ]:
        raise SourceInputError("native response evidence omits a compiler input operand")
    paths = string_list(unit["paths"])
    if not paths or unit["source"] not in paths:
        raise SourceInputError("native translation-unit evidence omits its source")
    _verify_commands(unit, arguments, command, recipe)
    _verify_output_paths(unit, recipe, directory, paths)
    return paths


def _verify_commands(
    unit: dict[str, object],
    arguments: list[str],
    command: list[str],
    configuration: dict[str, object],
) -> None:
    plan, jobs = unit["dependency_driver_plan"], unit["dependency_jobs"]
    if not isinstance(plan, str) or not isinstance(jobs, list):
        raise SourceInputError("native frontend dependency evidence is malformed")
    recipe = unit["dependency_recipe"]
    if not isinstance(recipe, str):
        raise SourceInputError("native dependency scan recipe is malformed")
    if recipe:
        verify_module_command(recipe, command, Path(text_value(unit["directory"])), configuration)
    elif tuple(command) != dependency_arguments(arguments):
        raise SourceInputError("native dependency command differs from its compiler derivation")
    if not plan:
        if jobs or requires_frontend_plan(command):
            raise SourceInputError("native frontend dependency jobs lack their original plan")
        return
    if recipe:
        raise SourceInputError("native dependency scan cannot replace an offload driver plan")
    if _recorded_job_commands(jobs) != frontend_dependency_commands(plan, command):
        raise SourceInputError("native frontend dependency evidence omits an emitted job")


def _recorded_job_commands(jobs: list[object]) -> tuple[tuple[str, ...], ...]:
    observed: list[tuple[str, ...]] = []
    for value in jobs:
        job = object_value(value)
        if set(job) != {"command", "compiler_identity", "paths", "output"}:
            raise SourceInputError("native frontend dependency job fields differ")
        require_identity(job["compiler_identity"])
        observed.append(tuple(string_list(job["command"])))
    return tuple(observed)


def _verify_output_paths(
    unit: dict[str, object],
    recipe: dict[str, object],
    directory: Path,
    paths: list[str],
) -> None:
    root, build = text_value(recipe["repository"]), text_value(recipe["build"])
    outputs: set[str] = set()
    jobs = cast(list[dict[str, object]], unit["dependency_jobs"])
    for job in jobs:
        observed = recorded_project_paths(
            root, build, dependency_paths(retained_text(job["output"]), directory), record=recipe
        )
        if observed != job["paths"] or unit["source"] not in observed:
            raise SourceInputError("native frontend dependency paths differ from original output")
        outputs.update(observed)
    payload = retained_text(unit["dependency_output"])
    if jobs:
        if payload:
            raise SourceInputError("native dependency output repeats offload frontend evidence")
    else:
        command = string_list(unit["dependency_command"])
        if command.count("-MT") != 1 or command[-1] == "-MT":
            raise SourceInputError("native dependency command lacks its unique target")
        target = command[command.index("-MT") + 1]
        outputs.update(
            recorded_project_paths(
                root, build, dependency_paths(payload, directory, target), record=recipe
            )
        )
    responses = cast(list[dict[str, object]], unit["response_inputs"])
    outputs.update(
        recorded_project_paths(
            root, build, [Path(text_value(row["path"])) for row in responses], record=recipe
        )
    )
    if sorted(outputs) != paths:
        raise SourceInputError(
            "native translation-unit paths differ from original dependency output"
        )
