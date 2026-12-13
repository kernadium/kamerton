"""Exact registered Python/.NET coverage command activation and Coverlet ordering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from ..coverage_evidence.coverage_raw_bindings import DOTNET_CLI_INPUT, CoverageArtifactError
from . import coverage_python_runtime

DOTNET_ENGINE_IDS = ("dotnet_educational", "dotnet_optimized")
_DOTNET_COVERLET_COMMAND_IDS = (
    "dotnet_coverlet_data_types_json",
    "dotnet_coverlet_educational_json",
    "dotnet_coverlet_optimized_json",
    "dotnet_coverlet_random_number_generation_json",
    "dotnet_coverlet_tensorpack_json",
)
_DOTNET_COVERLET_TEST_PROJECTS = (
    "Kamerton.DataTypes.Tests",
    "Kamerton.Educational.Tests",
    "Kamerton.Optimized.Tests",
    "Kamerton.RandomNumberGeneration.Tests",
    "Kamerton.TensorPack.Tests",
)
_DOTNET_GLOBAL_PACKAGES_QUERY_ID = "dotnet_global_packages_query"
_DOTNET_RESTORE_COMMAND_ID = "dotnet_restore_locked"
_DOTNET_BUILD_COMMAND_ID = "dotnet_build_release"
_DOTNET_PREPARATION_SPEC = (
    ("dotnet_educational", _DOTNET_GLOBAL_PACKAGES_QUERY_ID, "activation_before_staging"),
    ("dotnet_educational", _DOTNET_RESTORE_COMMAND_ID, "before_integrity"),
    ("dotnet_educational", _DOTNET_BUILD_COMMAND_ID, "before_integrity"),
)
_DOTNET_COVERLET_COMMON = (
    "-t:CollectKamertonTestCoverage",
    "-p:Configuration=Release",
    "-nologo",
    "-nodeReuse:false",
    "/p:CollectCoverage=true",
    "/p:CoverletOutput=../../../build/coverage/dotnet/coverlet.json",
    "/p:CoverletOutputFormat=json",
    "/p:DeterministicReport=true",
    "/p:SingleHit=true",
    "/p:ExcludeByAttribute=GeneratedCodeAttribute",
    "/p:IncludeTestAssembly=false",
    "/p:UseSourceLink=false",
)
_DOTNET_MERGE_WITH = "/p:MergeWith=../../../build/coverage/dotnet/coverlet.json"


def coverlet_arguments(command_id: str, project_path: str) -> tuple[str, ...]:
    """Return the registered test options only for the matching command and project."""
    for index, (identifier, project) in enumerate(
        zip(_DOTNET_COVERLET_COMMAND_IDS, _DOTNET_COVERLET_TEST_PROJECTS, strict=True)
    ):
        if command_id == identifier and project_path == f"src/dotnet/{project}/{project}.csproj":
            options = list(_DOTNET_COVERLET_COMMON)
            options.insert(
                options.index("-nodeReuse:false") + 1,
                f"-flp:Verbosity=detailed;LogFile=build/coverage/dotnet/{identifier}.log",
            )
            if index:
                options.append(_DOTNET_MERGE_WITH)
            return tuple(options)
    return ()


DOTNET_MERGE_WITH = _DOTNET_MERGE_WITH


class DotnetCoverletSequenceError(CoverageArtifactError):
    rule_id = "COV001_DOTNET_COVERLET_SEQUENCE"


def dotnet_pair_active(engine_ids: Sequence[str]) -> bool:
    """Return whether both .NET engines are registered; refuse single-engine sets."""

    present = sum(engine_id in engine_ids for engine_id in DOTNET_ENGINE_IDS)
    if present == 1:
        raise DotnetCoverletSequenceError(
            ".NET coverage requires both dotnet_educational and dotnet_optimized"
        )
    return present == len(DOTNET_ENGINE_IDS)


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise CoverageArtifactError(f"{label} is not an object")
    return cast(Mapping[str, object], value)


def _dotnet_merge_commands(execution: Mapping[str, object]) -> tuple[dict[str, object], ...]:
    merge = _object(execution.get("dotnet_coverlet_merge_commands"), ".NET Coverlet merge")
    rows = merge.get("commands")
    command_ids = merge.get("command_ids")
    valid_header = (
        set(merge)
        == {
            "activation_engine_id",
            "activation_route_pointer",
            "command_ids",
            "commands",
            "rule",
        }
        and merge.get("activation_engine_id") == "dotnet_optimized"
        and merge.get("activation_route_pointer")
        == "/denominator/csharp_dotnet/two_engine_profile/activation"
        and isinstance(command_ids, list)
        and tuple(command_ids) == _DOTNET_COVERLET_COMMAND_IDS
        and isinstance(rows, list)
        and len(rows) == len(_DOTNET_COVERLET_COMMAND_IDS)
    )
    if not valid_header:
        raise DotnetCoverletSequenceError("the .NET Coverlet merge header differs")
    commands: list[dict[str, object]] = []
    for raw, command_id, project in zip(
        cast(list[object], rows),
        _DOTNET_COVERLET_COMMAND_IDS,
        _DOTNET_COVERLET_TEST_PROJECTS,
        strict=True,
    ):
        command = dict(_object(raw, ".NET Coverlet merge command"))
        project_path = f"src/dotnet/{project}/{project}.csproj"
        expected_argv = [
            "dotnet",
            "msbuild",
            project_path,
            *coverlet_arguments(command_id, project_path),
        ]
        valid = (
            set(command) == {"activation_engine_id", "argv", "expected_exit", "id", "phase"}
            and command.get("activation_engine_id") == "dotnet_optimized"
            and command.get("id") == command_id
            and command.get("phase") == "after_python"
            and command.get("expected_exit") == 0
            and command.get("argv") == expected_argv
        )
        if not valid:
            raise DotnetCoverletSequenceError("the .NET Coverlet command sequence differs")
        command.pop("activation_engine_id")
        commands.append(command)
    return tuple(commands)


def _dotnet_two_engine_commands(
    execution: Mapping[str, object], commands: list[dict[str, object]]
) -> tuple[Mapping[str, object], ...]:
    raw_preparation = execution.get("dotnet_preparation_commands")
    if not isinstance(raw_preparation, list):
        raise CoverageArtifactError(".NET preparation coverage commands are invalid")
    preparation = [dict(_object(item, ".NET preparation command")) for item in raw_preparation]
    observed = tuple(
        (item.get("activation_engine_id"), item.get("id"), item.get("phase"))
        for item in preparation
    )
    if observed != _DOTNET_PREPARATION_SPEC:
        raise CoverageArtifactError("active .NET coverage command denominator differs")
    for item in preparation:
        item.pop("activation_engine_id")
    by_id = {cast(str, item["id"]): item for item in preparation}
    merge_commands = _dotnet_merge_commands(execution)
    verify = commands[-1]
    argv = verify.get("argv")
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        raise CoverageArtifactError("coverage verify argv is invalid")
    try:
        output_index = argv.index("--output-root")
    except ValueError as error:
        raise CoverageArtifactError("coverage verify output marker is absent") from error
    verify["argv"] = [*argv[:output_index], "--input", DOTNET_CLI_INPUT, *argv[output_index:]]
    return (
        by_id[_DOTNET_RESTORE_COMMAND_ID],
        by_id[_DOTNET_BUILD_COMMAND_ID],
        *commands[:-1],
        *merge_commands,
        verify,
    )


def active_commands(
    execution: Mapping[str, object], engine_ids: Sequence[str]
) -> tuple[Mapping[str, object], ...]:
    raw_commands = execution.get("commands")
    if not isinstance(raw_commands, list) or not raw_commands:
        raise CoverageArtifactError("coverage commands are invalid")
    commands = [dict(_object(item, "coverage command")) for item in raw_commands]
    selected: list[dict[str, object]] = []
    for command in commands:
        if command.get("id") in coverage_python_runtime.SDK_COMMAND_IDS:
            engine_id = str(command["id"]).removesuffix("_coverage_run")
            if command.get("activation_engine_id") != engine_id:
                raise CoverageArtifactError("Python SDK command activation differs")
            if engine_id not in engine_ids:
                continue
            command.pop("activation_engine_id")
        selected.append(command)
    commands = selected
    if not dotnet_pair_active(engine_ids):
        return tuple(commands)
    return _dotnet_two_engine_commands(execution, commands)
