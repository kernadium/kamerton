"""Adjacent mutation fixtures for all seventeen active COV-001 .NET controls."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import cast

from ..coverage_core import coverage_artifacts
from ..coverage_execution import coverage_environment
from ..gate_registry import RegistryError
from . import coverage_dotnet, coverage_dotnet_build

MUTATION_IDS = frozenset(
    {
        "COV001_DOTNET_BRANCH_DATA_MISSING",
        "COV001_DOTNET_BUILD_NONDETERMINISTIC",
        "COV001_DOTNET_BUILD_SKIPPED",
        "COV001_DOTNET_COVERLET_SEQUENCE",
        "COV001_DOTNET_ENV_PATH_HOST_SUBSTITUTION",
        "COV001_DOTNET_ENV_PROPS_INJECTION",
        "COV001_DOTNET_ENV_SDK_REDIRECT",
        "COV001_DOTNET_ENV_SEMANTIC_OVERRIDE_INJECTION",
        "COV001_DOTNET_ENV_TEST_FILTER",
        "COV001_DOTNET_MISSING_SOURCE_REPORT",
        "COV001_DOTNET_NONDETERMINISTIC_PATH",
        "COV001_DOTNET_POST_BIND_MUTATION",
        "COV001_DOTNET_RESTORE_DRIFT",
        "COV001_DOTNET_STALE_RAW",
        "COV001_DOTNET_TOOL_CACHE_MISSING",
        "COV001_DOTNET_TOOL_VERSION",
        "COV001_DOTNET_UNBOUND_EXCLUSION",
    }
)

DOTNET_CHILD_EXACT_VALUES = {
    "COVERAGE_FILE": "build/coverage/python/.coverage",
    "LC_ALL": "C.UTF-8",
    "PYTEST_ADDOPTS": "",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONIOENCODING": "utf-8",
    "PYTHONNOUSERSITE": "1",
    "PYTHONPATH": (
        "tools/quality/src:tools/test-harness/src:canonical-reference/src:canonical-reference"
    ),
    "PYTHONUTF8": "1",
    "SOURCE_DATE_EPOCH": "0",
    "TZ": "UTC",
}
DOTNET_CHILD_ROOTS = {
    "DOTNET_CLI_HOME": {"repository_relative_path": "build/coverage/dotnet/home"},
    "NUGET_PACKAGES": {},
    "PATH": {"repository_relative_path": "build/coverage/path"},
    "TMPDIR": {"repository_relative_path": "build/coverage/tmp"},
}


def _expect(operation: Callable[[], object]) -> str:
    try:
        operation()
    except (coverage_dotnet.DotnetCoverageError, coverage_dotnet_build.DotnetBuildError) as error:
        return error.rule_id
    return "NOT_REJECTED"


def _write_sources(directory: Path, *, excluded: bool = False) -> None:
    manifest = directory / coverage_dotnet.DOTNET_NONREPORTABLE_PATH
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_bytes(b'{"files":[],"revision":1}\n')
    for ordinal, root in enumerate(coverage_dotnet.DOTNET_PRODUCTION_ROOTS):
        source = directory / root / f"Source{ordinal}.cs"
        source.parent.mkdir(parents=True)
        content = (
            '[System.CodeDom.Compiler.GeneratedCodeAttribute("fixture", "1")]\nclass Source {}\n'
            if excluded and ordinal == 0
            else "class Source {}\n"
        )
        source.write_text(content, encoding="utf-8")
    for root in coverage_dotnet.DOTNET_TEST_ROOTS:
        tests = directory / root / "SourceTests.cs"
        tests.parent.mkdir(parents=True, exist_ok=True)
        tests.write_text("class SourceTests {}\n", encoding="utf-8")


def _coverage_fixture(
    directory: Path, *, include_branches: bool = True
) -> tuple[tuple[coverage_dotnet.DotnetSourceFile, ...], dict[str, object]]:
    _write_sources(directory)
    production = coverage_dotnet.build_dotnet_census(directory).reportable
    method: dict[str, object] = {"Lines": {"1": 1}}
    if include_branches:
        method["Branches"] = []
    documents = {
        source.path: {"Fixture.Type": {"System.Void Execute()": dict(method)}}
        for source in production
    }
    return production, {"Fixture.dll": documents}


def _seed_toolchain(repository_root: Path, directory: Path) -> Path:
    props = directory / "Directory.Packages.props"
    props.write_bytes((repository_root / props.name).read_bytes())
    lock_relative = Path("src/dotnet/Kamerton.Educational.Tests/packages.lock.json")
    lock = directory / lock_relative
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_bytes((repository_root / lock_relative).read_bytes())
    lock_document = cast(Mapping[str, object], json.loads(lock.read_bytes()))
    targets = cast(Mapping[str, object], lock_document["dependencies"])
    locked = [
        cast(Mapping[str, object], cast(Mapping[str, object], target)["coverlet.msbuild"])
        for target in targets.values()
        if "coverlet.msbuild" in cast(Mapping[str, object], target)
    ]
    assets_relative = Path("build/dotnet/obj/Kamerton.Educational.Tests/project.assets.json")
    source_assets = cast(
        Mapping[str, object], json.loads((repository_root / assets_relative).read_bytes())
    )
    folders = cast(Mapping[str, object], source_assets["packageFolders"])
    candidates = [
        Path(folder)
        / "coverlet.msbuild"
        / coverage_dotnet.COVERLET_MSBUILD_VERSION
        / f"coverlet.msbuild.{coverage_dotnet.COVERLET_MSBUILD_VERSION}.nupkg"
        for folder in folders
    ]
    installed = [path for path in candidates if path.is_file() and not path.is_symlink()]
    if len(locked) != 1 or len(installed) != 1:
        raise RegistryError("Coverlet mutation fixture source differs")
    package = (
        directory
        / "nuget/coverlet.msbuild"
        / coverage_dotnet.COVERLET_MSBUILD_VERSION
        / installed[0].name
    )
    package.parent.mkdir(parents=True, exist_ok=True)
    package.write_bytes(installed[0].read_bytes())
    with zipfile.ZipFile(package) as archive:
        for name in archive.namelist():
            if name.startswith(("build/net10.0/", "buildMultiTargeting/", "tasks/net10.0/")):
                archive.extract(name, package.parent)
    assets = directory / assets_relative
    assets.parent.mkdir(parents=True, exist_ok=True)
    assets.write_text(
        json.dumps(
            {
                "libraries": {
                    f"coverlet.msbuild/{coverage_dotnet.COVERLET_MSBUILD_VERSION}": {
                        "path": f"coverlet.msbuild/{coverage_dotnet.COVERLET_MSBUILD_VERSION}",
                        "sha512": locked[0]["contentHash"],
                        "type": "package",
                    }
                },
                "packageFolders": {f"{directory / 'nuget'}/": {}},
            }
        ),
        encoding="utf-8",
    )
    return package


def _report_mutation(repository_root: Path, mutation_id: str, directory: Path) -> str:
    if mutation_id == "COV001_DOTNET_UNBOUND_EXCLUSION":
        _write_sources(directory, excluded=True)
        return _expect(lambda: coverage_dotnet.build_dotnet_census(directory))
    package = _seed_toolchain(repository_root, directory)
    production, report = _coverage_fixture(
        directory,
        include_branches=mutation_id != "COV001_DOTNET_BRANCH_DATA_MISSING",
    )
    documents = cast(dict[str, object], report["Fixture.dll"])
    if mutation_id == "COV001_DOTNET_MISSING_SOURCE_REPORT":
        documents.pop(next(iter(documents)))
    elif mutation_id == "COV001_DOTNET_NONDETERMINISTIC_PATH":
        path = next(iter(documents))
        documents[f"/workspace/{path}"] = documents.pop(path)
    elif mutation_id == "COV001_DOTNET_TOOL_VERSION":
        package.write_bytes(package.read_bytes() + b"forged")
    return _expect(lambda: coverage_dotnet.evaluate_coverlet_report(directory, report, production))


def dotnet_child_environment_policy() -> Mapping[str, object]:
    return {
        "allowlist": {
            "authenticated_roots": DOTNET_CHILD_ROOTS,
            "exact_values": DOTNET_CHILD_EXACT_VALUES,
        },
        "base": "empty",
        "schema": "kamerton.coverage-child-environment/v1",
    }


def _execution() -> Mapping[str, object]:
    return {
        "artifact_staging": {
            "destination": "build/coverage/dotnet/offline-feed/coverlet.msbuild.10.1.1.nupkg",
            "identity": {
                "artifact": "coverlet.msbuild.10.1.1.nupkg",
                "byte_count": 4_623_269,
                "sha256": "008c1c0d55a02b24c631afa6b9ad17286b1eba3347a4559841c2c2d6cc95b126",
            },
        },
        "environment": dotnet_child_environment_policy(),
        "dotnet_preparation_commands": [
            {
                "argv": ["dotnet", "nuget", "locals", "global-packages", "--list"],
                "environment_id": "dotnet_global_packages_discovery",
                "expected_exit": 0,
                "id": "dotnet_global_packages_query",
                "phase": "activation_before_staging",
            }
        ],
    }


def _lifecycle_mutation(mutation_id: str, directory: Path) -> str:
    if mutation_id == "COV001_DOTNET_BUILD_NONDETERMINISTIC":
        schema = "kamerton.coverage-dotnet-build-receipt/v1"
        left = {"prebuild_input_sha256": "a" * 64, "schema": schema, "value": 1}
        right = {"prebuild_input_sha256": "a" * 64, "schema": schema, "value": 2}
        return _expect(lambda: coverage_dotnet_build.require_portable_equal(left, right))
    if mutation_id == "COV001_DOTNET_BUILD_SKIPPED":
        return _expect(
            lambda: coverage_dotnet_build.build_receipt_document(
                coverage_dotnet_build.BuildReceiptInputs("a" * 64, (), (), (), 0, {}, {})
            )
        )
    if mutation_id == "COV001_DOTNET_POST_BIND_MUTATION":
        return _expect(lambda: coverage_dotnet_build.require_post_bind_equal("before", "after"))
    if mutation_id == "COV001_DOTNET_RESTORE_DRIFT":
        return _expect(lambda: coverage_dotnet_build.require_restore_equal((), ({"x": 1},)))
    if mutation_id == "COV001_DOTNET_STALE_RAW":
        raw = directory / "coverlet.json"
        raw.write_text("{}", encoding="utf-8")
        return _expect(lambda: coverage_dotnet_build.require_raw_absent(raw))
    if mutation_id == "COV001_DOTNET_TOOL_CACHE_MISSING":
        missing = directory / "missing-global-packages"
        missing.mkdir()
        return _expect(
            lambda: coverage_dotnet_build.stage_coverlet(directory, _execution(), missing)
        )
    raise RegistryError(f"unknown .NET lifecycle mutation {mutation_id}")


def _environment_mutation(mutation_id: str) -> str:
    if mutation_id == "COV001_DOTNET_ENV_PATH_HOST_SUBSTITUTION":
        host = coverage_environment.DotnetHost(Path("/trusted/dotnet"), 1, "a" * 64)
        return _expect(
            lambda: coverage_environment.require_dotnet_process_argv(("substituted",), host)
        )
    variables = {
        "COV001_DOTNET_ENV_PROPS_INJECTION": {"directorybuildpropspath": "forged"},
        "COV001_DOTNET_ENV_SDK_REDIRECT": {"DotNet_Root": "forged"},
        "COV001_DOTNET_ENV_SEMANTIC_OVERRIDE_INJECTION": {"Coverlet_Output": "forged"},
        "COV001_DOTNET_ENV_TEST_FILTER": {"vstest_filter": "forged"},
    }
    return _expect(lambda: coverage_environment.reject_caller_overrides(variables[mutation_id]))


def _live_execution(repository_root: Path) -> dict[str, object]:
    try:
        decision = json.loads((repository_root / "spec/decisions/COV-001.json").read_bytes())
    except (OSError, json.JSONDecodeError) as error:
        raise RegistryError("the active coverage decision is unreadable") from error
    if not isinstance(decision, dict) or not isinstance(decision.get("execution"), dict):
        raise RegistryError("the active coverage execution contract is invalid")
    return cast(dict[str, object], decision["execution"])


def _coverlet_merge_commands(execution: dict[str, object]) -> list[object]:
    merge = execution.get("dotnet_coverlet_merge_commands")
    if not isinstance(merge, dict) or not isinstance(merge.get("commands"), list):
        raise RegistryError("the .NET Coverlet merge fixture is absent")
    return cast(list[object], merge["commands"])


def _command_index(commands: Sequence[object], command_id: str) -> int:
    matches = [
        index
        for index, row in enumerate(commands)
        if isinstance(row, dict) and row.get("id") == command_id
    ]
    if len(matches) != 1:
        raise RegistryError(f"the .NET Coverlet merge command {command_id!r} is absent")
    return matches[0]


def _sequence_mutation_fixtures(
    execution: dict[str, object],
) -> tuple[tuple[str, dict[str, object]], ...]:
    missing = deepcopy(execution)
    missing_commands = _coverlet_merge_commands(missing)
    missing_commands.pop(
        _command_index(missing_commands, "dotnet_coverlet_random_number_generation_json")
    )

    reordered = deepcopy(execution)
    reordered_commands = _coverlet_merge_commands(reordered)
    educational = _command_index(reordered_commands, "dotnet_coverlet_educational_json")
    optimized = _command_index(reordered_commands, "dotnet_coverlet_optimized_json")
    reordered_commands[educational], reordered_commands[optimized] = (
        reordered_commands[optimized],
        reordered_commands[educational],
    )

    duplicated = deepcopy(execution)
    duplicated_commands = _coverlet_merge_commands(duplicated)
    opt_index = _command_index(duplicated_commands, "dotnet_coverlet_optimized_json")
    tensorpack_index = _command_index(duplicated_commands, "dotnet_coverlet_tensorpack_json")
    duplicated_commands[tensorpack_index] = deepcopy(duplicated_commands[opt_index])

    invalid_merge = deepcopy(execution)
    invalid_merge_commands = _coverlet_merge_commands(invalid_merge)
    educational_row = invalid_merge_commands[
        _command_index(invalid_merge_commands, "dotnet_coverlet_educational_json")
    ]
    if not isinstance(educational_row, dict) or not isinstance(educational_row.get("argv"), list):
        raise RegistryError("the .NET Coverlet merge fixture is invalid")
    educational_argv = cast(list[object], educational_row["argv"])
    educational_row["argv"] = [
        value for value in educational_argv if value != coverage_artifacts.DOTNET_MERGE_WITH
    ]

    return (
        ("missing", missing),
        ("reordered", reordered),
        ("duplicated_replaced", duplicated),
        ("invalid_merge_chain", invalid_merge),
    )


def _require_sequence_rejection(
    execution: dict[str, object],
    case_id: str,
    engine_ids: tuple[str, ...] = ("dotnet_educational", "dotnet_optimized"),
) -> None:
    try:
        coverage_artifacts.active_commands(execution, engine_ids)
    except coverage_artifacts.DotnetCoverletSequenceError as error:
        if error.rule_id == "COV001_DOTNET_COVERLET_SEQUENCE":
            return
        raise RegistryError(f"{case_id} selected the wrong .NET sequence rule") from error
    raise RegistryError(f"{case_id} did not reject the .NET Coverlet sequence")


def _coverlet_sequence_mutation(repository_root: Path) -> str:
    execution = _live_execution(repository_root)
    _require_sequence_rejection(execution, "educational-only", ("dotnet_educational",))
    _require_sequence_rejection(execution, "optimized-only", ("dotnet_optimized",))
    for case_id, mutated in _sequence_mutation_fixtures(execution):
        _require_sequence_rejection(mutated, case_id)
    return "COV001_DOTNET_COVERLET_SEQUENCE"


def execute(repository_root: Path, mutation_id: str, directory: Path) -> str:
    report_ids = {
        "COV001_DOTNET_BRANCH_DATA_MISSING",
        "COV001_DOTNET_MISSING_SOURCE_REPORT",
        "COV001_DOTNET_NONDETERMINISTIC_PATH",
        "COV001_DOTNET_TOOL_VERSION",
        "COV001_DOTNET_UNBOUND_EXCLUSION",
    }
    if mutation_id in report_ids:
        return _report_mutation(repository_root, mutation_id, directory)
    if mutation_id.startswith("COV001_DOTNET_ENV_"):
        return _environment_mutation(mutation_id)
    if mutation_id == "COV001_DOTNET_COVERLET_SEQUENCE":
        return _coverlet_sequence_mutation(repository_root)
    return _lifecycle_mutation(mutation_id, directory)


def run_clean_environment_control(directory: Path) -> None:
    packages = directory / "global-packages"
    packages.mkdir()
    child = coverage_environment.build_closed_environment(directory, _execution(), packages)
    expected = {*DOTNET_CHILD_EXACT_VALUES, *DOTNET_CHILD_ROOTS}
    if set(child) != expected or child["NUGET_PACKAGES"] != packages.resolve().as_posix():
        raise RegistryError(".NET closed-environment clean control failed")


def _mapping_path(root: object, *keys: str) -> Mapping[str, object] | None:
    current = root
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return cast(Mapping[str, object], current) if isinstance(current, Mapping) else None


def _unique_strings(value: object) -> tuple[str, ...] | None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    strings = tuple(cast(list[str], value))
    return strings if len(strings) == len(set(strings)) else None


def require_decision_denominator(decision: Mapping[str, object]) -> None:
    """Require the exact .NET base and activation_registry control sets declared in COV-001."""

    controls = decision.get("negative_controls")
    denominator = decision.get("denominator")
    dotnet_declared = isinstance(denominator, dict) and "csharp_dotnet" in denominator
    control_declared = isinstance(controls, dict) and bool(
        {"csharp_dotnet_clean_environment_control", "csharp_dotnet_required_ids"} & set(controls)
    )
    if not dotnet_declared and not control_declared:
        return
    registry = _mapping_path(
        denominator,
        "csharp_dotnet",
        "two_engine_profile",
        "coverlet_merge",
        "sequence_control",
        "activation_registry",
    )
    if not isinstance(controls, dict) or registry is None:
        raise RegistryError("COV-001 .NET mutation denominator differs")
    base_ids = _unique_strings(controls.get("csharp_dotnet_required_ids"))
    additional_ids = _unique_strings(registry.get("additional_ids"))
    clean = controls.get("csharp_dotnet_clean_environment_control")
    valid = (
        base_ids is not None
        and list(base_ids) == sorted(base_ids)
        and additional_ids is not None
        and bool(additional_ids)
        and registry.get("base_ids_pointer") == "/negative_controls/csharp_dotnet_required_ids"
        and frozenset(base_ids).isdisjoint(additional_ids)
        and (frozenset(base_ids) | frozenset(additional_ids)) == MUTATION_IDS
        and isinstance(clean, str)
        and bool(clean)
    )
    if not valid:
        raise RegistryError("COV-001 .NET mutation denominator differs")


def run_clean_control(repository_root: Path, directory: Path) -> None:
    run_clean_environment_control(directory)
    execution = _live_execution(repository_root)
    commands = coverage_artifacts.active_commands(
        execution,
        ("dotnet_educational", "dotnet_optimized"),
    )
    merge_command_ids = tuple(
        command.get("id")
        for command in commands
        if isinstance(command.get("id"), str)
        and cast(str, command["id"]).startswith("dotnet_coverlet_")
    )
    if merge_command_ids != (
        "dotnet_coverlet_data_types_json",
        "dotnet_coverlet_educational_json",
        "dotnet_coverlet_optimized_json",
        "dotnet_coverlet_random_number_generation_json",
        "dotnet_coverlet_tensorpack_json",
    ):
        raise RegistryError(".NET Coverlet sequence clean control failed")
    _seed_toolchain(repository_root, directory)
    production, report = _coverage_fixture(directory)
    result = coverage_dotnet.evaluate_coverlet_report(directory, report, production)
    expected_units = len(production)
    if (
        len(result.files) != expected_units
        or result.counts.covered_units != expected_units
        or result.counts.total_units != expected_units
        or result.tool_version != coverage_dotnet.COVERLET_MSBUILD_VERSION
    ):
        raise RegistryError(".NET coverage clean control failed")


__all__ = [
    "MUTATION_IDS",
    "execute",
    "require_decision_denominator",
    "run_clean_control",
    "run_clean_environment_control",
]
