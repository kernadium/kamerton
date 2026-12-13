"""Observed CMake configuration custody across fresh, ordinary and regenerated builds."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from uuid import UUID

from .cpp_build_inputs import (
    atomic_bytes,
    canonical_path,
    native_input_errors,
    object_value,
    recorded_project_paths,
    regular_bytes,
    require_identity,
    retain_text,
    retained_text,
    string_list,
    text_value,
)
from .source_inputs import SourceInputError

CONFIGURE_INPUTS = "compiler-configure-inputs.json"
CACHE_INPUTS = "compiler-cache-inputs.txt"
_FLAG_FIELDS = 3
_ROOT_FLAG_WIDTH = 2
# These describe the cache file itself, not a project/compiler configuration.
# Directory/source/tool locations remain in the record and relevant cache.
_CACHE_METADATA = frozenset(
    {
        "CMAKE_CACHE_MAJOR_VERSION",
        "CMAKE_CACHE_MINOR_VERSION",
        "CMAKE_CACHE_PATCH_VERSION",
        "CMAKE_CACHEFILE_DIR",
        # Added after project configure: cache-editor UI and configure progress only.
        "CMAKE_EDIT_COMMAND",
        "CMAKE_NUMBER_OF_MAKEFILES",
    }
)
_FLAG_ENVIRONMENT = ("CXXFLAGS", "HIPFLAGS", "CPPFLAGS", "CFLAGS", "LDFLAGS")


def _cmake_executable(path: Path) -> dict[str, object]:
    executable = path.resolve(strict=True)
    payload = regular_bytes(executable)
    return {
        "path": str(executable),
        "identity": {"byte_count": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
    }


def _configure_ancestor() -> dict[str, object]:
    process = os.getppid()
    for _depth in range(16):
        location = Path("/proc") / str(process)
        arguments = (location / "cmdline").read_bytes().decode("utf-8").split("\0")[:-1]
        if (
            arguments
            and Path(arguments[0]).name == "cmake"
            and not any(
                word in arguments for word in ("-E", "--build", "--install", "--open", "-P")
            )
        ):
            return {
                "argv": arguments,
                "directory": str((location / "cwd").resolve(strict=True)),
                "cmake": _cmake_executable(location / "exe"),
                "environment": {
                    name: os.environ[name] for name in _FLAG_ENVIRONMENT if os.environ.get(name)
                },
                # Invocation custody only: never part of portable source/tool equivalence.
                "process": {
                    "pid": process,
                    "start_ticks": (location / "stat").read_text().rpartition(")")[2].split()[19],
                    "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                },
            }
        parents = [
            line.split()[1]
            for line in (location / "status").read_text().splitlines()
            if line.startswith("PPid:")
        ]
        if len(parents) != 1 or parents[0] == "0":
            break
        process = int(parents[0])
    raise SourceInputError("native configuration has no actual CMake invocation ancestor")


def _options(arguments: list[str]) -> list[str]:
    result: list[str] = []
    for word in arguments:
        if word.startswith(("-S", "-B")) and len(word) > _ROOT_FLAG_WIDTH:
            result.extend((word[:_ROOT_FLAG_WIDTH], word[_ROOT_FLAG_WIDTH:]))
        else:
            result.append(word)
    return result


def _root_aliases(
    repository: Path, build: Path, source: Path, invocation: dict[str, object]
) -> list[dict[str, str]]:
    pairs = [
        (Path(os.path.normpath(value.absolute())), value.resolve(strict=True))
        for value in (repository, build, source)
    ]
    argv, directory = (
        _options(string_list(invocation["argv"])),
        Path(text_value(invocation["directory"])),
    )
    for flag, actual in (("-S", source.resolve(strict=True)), ("-B", build.resolve(strict=True))):
        if argv.count(flag) == 1 and argv[-1] != flag:
            spelling = Path(os.path.normpath(directory / argv[argv.index(flag) + 1]))
            if spelling.resolve(strict=True) == actual:
                pairs.append((spelling, actual))
                if flag == "-S":
                    relative = actual.relative_to(repository.resolve(strict=True))
                    candidate = spelling
                    for _part in relative.parts:
                        candidate = candidate.parent
                    if candidate.resolve(strict=True) == repository.resolve(strict=True):
                        pairs.append((candidate, repository.resolve(strict=True)))
    return [
        {"spelling": str(spelling), "canonical": str(actual)}
        for spelling, actual in sorted(set(pairs), key=lambda pair: str(pair[0]))
        if spelling != actual
    ]


def _cache_inputs(build: Path) -> dict[str, object]:
    result: dict[str, object] = {}
    for line in regular_bytes(build / CACHE_INPUTS).decode("ascii").splitlines():
        fields = line.split(":")
        if len(fields) != _FLAG_FIELDS:
            raise SourceInputError("native CMake cache evidence has malformed fields")
        name, kind, value = (bytes.fromhex(field).decode("utf-8") for field in fields)
        if name in result or not name or not kind:
            raise SourceInputError("native CMake cache evidence has duplicate or absent names")
        if name not in _CACHE_METADATA:
            result[name] = {"type": kind, "value": value}
    if not result:
        raise SourceInputError("native CMake cache evidence is empty")
    return result


@native_input_errors
def capture_configure_inputs(repository: Path, build: Path, source: Path, flags: list[str]) -> None:
    invocation = _configure_ancestor()
    if len(flags) % _FLAG_FIELDS:
        raise SourceInputError("native configure flag evidence is incomplete")
    record: dict[str, object] = {
        **invocation,
        "repository": str(repository.resolve(strict=True)),
        "build": str(build.resolve(strict=True)),
        "source": str(source.resolve(strict=True)),
        "aliases": _root_aliases(repository, build, source, invocation),
        "cache": _cache_inputs(build.resolve(strict=True)),
        "flags": [
            flags[index : index + _FLAG_FIELDS] for index in range(0, len(flags), _FLAG_FIELDS)
        ],
    }
    record["origin_cache"] = record["cache"]
    record["configuration"] = invocation
    target = build.resolve(strict=True) / CONFIGURE_INPUTS
    if "--regenerate-during-build" in string_list(invocation["argv"]) and target.exists():
        prior = object_value(json.loads(regular_bytes(target)))
        if set(record) <= set(prior):
            for name in ("argv", "directory", "environment", "cmake", "process", "origin_cache"):
                record[name] = prior[name]
            initial = {row[0]: row[2] for row in _flag_rows(prior["flags"])}
            record["flags"] = [
                [row[0], row[1], initial.get(row[0], row[2])] for row in _flag_rows(record["flags"])
            ]
            record["aliases"] = prior["aliases"]
    atomic_bytes(target, json.dumps(record, sort_keys=True).encode())


def _normalized_recipe(
    arguments: list[str], directory: Path, record: dict[str, object]
) -> list[str]:
    if not arguments or Path(arguments[0]).name != "cmake":
        raise SourceInputError("native configure recipe does not invoke CMake")
    result = ["cmake", *_options(arguments[1:])]
    for flag in ("-S", "-B"):
        if result.count(flag) != 1 or result[-1] == flag:
            raise SourceInputError("native configure recipe lacks unique source/build roots")
        index = result.index(flag) + 1
        result[index] = str(canonical_path(directory / result[index], record))
    return result


def configure_marker(record: dict[str, object]) -> Path:
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return Path(text_value(record["build"])) / f"compiler-configure-{digest}.cmake"


@native_input_errors
def configure_file_evidence(build: Path) -> dict[str, object]:
    """Read only the unique completed index and its requested CMake interpreter-file reply."""
    directory = build / ".cmake/api/v1/reply"
    indices = tuple(directory.glob("index-*.json"))
    if len(indices) != 1 or tuple(directory.glob("error-*.json")):
        raise SourceInputError("native CMake file API has no unique successful completed index")
    index = regular_bytes(indices[0]).decode("utf-8")
    document = object_value(json.loads(index))
    reference = _file_reference(document)
    name = text_value(reference["jsonFile"])
    if Path(name).name != name or name in {".", ".."}:
        raise SourceInputError("native CMake file API reply reference escapes its directory")
    spelling = text_value(object_value(object_value(document["cmake"])["paths"])["cmake"])
    return {
        "index": retain_text(index),
        "input_file": name,
        "inputs": retain_text(regular_bytes(directory / name).decode("utf-8")),
        "cmake": {"spelling": spelling, **_cmake_executable(Path(spelling))},
    }


def _file_reference(index: dict[str, object]) -> dict[str, object]:
    reference = object_value(object_value(index["reply"])["cmakeFiles-v1"])
    version = object_value(reference["version"])
    if (
        set(reference) != {"kind", "version", "jsonFile"}
        or reference["kind"] != "cmakeFiles"
        or version.get("major") != 1
    ):
        raise SourceInputError("native CMake file API query association differs")
    return reference


@native_input_errors
def configure_file_paths(value: object, record: dict[str, object]) -> tuple[Path, ...]:
    evidence = object_value(value)
    if set(evidence) != {"index", "input_file", "inputs", "cmake"}:
        raise SourceInputError("native CMake interpreter evidence fields differ")
    index = object_value(json.loads(retained_text(evidence["index"])))
    reference = _file_reference(index)
    if reference["jsonFile"] != evidence["input_file"]:
        raise SourceInputError("native CMake file API reply reference differs")
    cmake = object_value(index["cmake"])
    executable = dict(object_value(evidence["cmake"]))
    spelling = text_value(executable.pop("spelling"))
    if (
        not Path(spelling).is_absolute()
        or object_value(cmake["paths"])["cmake"] != spelling
        or executable != record["cmake"]
        or object_value(cmake["generator"])["name"] != "Ninja"
    ):
        raise SourceInputError("native CMake file API executable or generator differs")
    inputs = object_value(json.loads(retained_text(evidence["inputs"])))
    if inputs["kind"] != reference["kind"] or inputs["version"] != reference["version"]:
        raise SourceInputError("native CMake interpreter reply kind/version differs")
    roots = object_value(inputs["paths"])
    for key in ("source", "build"):
        if canonical_path(Path(text_value(roots[key])), record) != Path(text_value(record[key])):
            raise SourceInputError("native CMake interpreter reply roots differ")
    entries = inputs["inputs"]
    if not isinstance(entries, list) or not entries:
        raise SourceInputError("native CMake interpreter reply has no inputs")
    source = Path(text_value(record["source"]))
    paths = tuple(
        canonical_path(source / text_value(object_value(entry)["path"]), record)
        for entry in entries
    )
    if configure_marker(record) not in paths:
        raise SourceInputError("native CMake interpreter reply is stale for this configuration")
    return paths


def verify_configure_files(value: object, record: dict[str, object], paths: set[str]) -> None:
    expected = recorded_project_paths(
        text_value(record["repository"]),
        text_value(record["build"]),
        configure_file_paths(value, record),
        record=record,
    )
    if not set(expected) <= paths:
        raise SourceInputError("native configure inputs omit an original CMake interpreter file")


@native_input_errors
def verify_registered_recipe(value: object, registry: object, engine: str) -> None:
    record = object_value(value)
    if set(record) != {
        "argv",
        "directory",
        "environment",
        "cmake",
        "repository",
        "build",
        "source",
        "aliases",
        "cache",
        "origin_cache",
        "flags",
        "configuration",
        "process",
    }:
        raise SourceInputError("native configure invocation evidence fields differ")
    repository, build = Path(text_value(record["repository"])), Path(text_value(record["build"]))
    directory = Path(text_value(record["directory"]))
    if (
        not repository.is_absolute()
        or directory != repository
        or not build.is_relative_to(repository)
    ):
        raise SourceInputError("native configure invocation directory differs from registered root")
    argv = string_list(record["argv"])
    if "--fresh" not in argv:
        raise SourceInputError("native benchmark proof requires a fresh registered configuration")
    observed = _normalized_recipe(argv, directory, record)
    components = object_value(registry).get("components")
    if not isinstance(components, list):
        raise SourceInputError("native original build registry is malformed")
    commands: list[object] = []
    for component in components:
        row = object_value(component)
        if row.get("component_id") == engine:
            build_rows = object_value(row["gates"])["build"]
            if not isinstance(build_rows, list):
                raise SourceInputError("native registered build commands are malformed")
            commands.extend(build_rows)
    matches = [
        command
        for command in commands
        if isinstance(command, list)
        and "-S" in command
        and "-B" in command
        and _normalized_recipe(string_list(command), repository, record) == observed
    ]
    if len(matches) != 1 or observed[observed.index("-B") + 1] != str(build):
        raise SourceInputError("native compiler receipt differs from the exact registered recipe")
    _verify_state(record)
    _verify_flags(record["flags"], observed)


def _verify_state(record: dict[str, object]) -> None:
    _verify_aliases(record)
    if record["environment"]:
        raise SourceInputError(
            "native configure environment overrides the registered compiler flags"
        )
    if record["cache"] != record["origin_cache"]:
        raise SourceInputError("native relevant CMake cache changed since fresh configuration")
    configuration = object_value(record["configuration"])
    if set(configuration) != {"argv", "directory", "environment", "cmake", "process"}:
        raise SourceInputError("native current CMake invocation fields differ")
    string_list(configuration["argv"])
    if not Path(text_value(configuration["directory"])).is_absolute():
        raise SourceInputError("native current CMake invocation directory is not absolute")
    for entry in (record["cmake"], configuration["cmake"]):
        tool = object_value(entry)
        if set(tool) != {"path", "identity"} or not Path(text_value(tool["path"])).is_absolute():
            raise SourceInputError("native CMake executable identity is malformed")
        require_identity(tool["identity"])
    if record["cmake"] != configuration["cmake"]:
        raise SourceInputError("native CMake executable changed across configuration")
    for process in (record["process"], configuration["process"]):
        _verify_process(process)


def _verify_process(value: object) -> None:
    process = object_value(value)
    if (
        set(process) != {"pid", "start_ticks", "boot_id"}
        or type(process["pid"]) is not int
        or process["pid"] <= 0
        or not text_value(process["start_ticks"]).isdigit()
        or str(UUID(text_value(process["boot_id"]))) != process["boot_id"]
    ):
        raise SourceInputError("native configure invocation process custody is malformed")


def _verify_aliases(record: dict[str, object]) -> None:
    roots = {text_value(record[name]) for name in ("repository", "build", "source")}
    aliases = record["aliases"]
    if not isinstance(aliases, list):
        raise SourceInputError("native configuration aliases are malformed")
    spellings: set[str] = set()
    for value in aliases:
        alias = object_value(value)
        spelling = text_value(alias["spelling"])
        if (
            set(alias) != {"spelling", "canonical"}
            or alias["canonical"] not in roots
            or not Path(spelling).is_absolute()
            or os.path.normpath(spelling) != spelling
            or spelling in spellings
        ):
            raise SourceInputError("native configuration alias is not a unique observed root")
        spellings.add(spelling)


def _flag_rows(value: object) -> list[list[str]]:
    if not isinstance(value, list) or not value:
        raise SourceInputError("native configure flag denominator is empty")
    result: list[list[str]] = []
    for entry in value:
        row = string_list(entry)
        if len(row) != _FLAG_FIELDS:
            raise SourceInputError("native configure flag evidence is malformed")
        result.append(row)
    return result


def _verify_flags(value: object, arguments: list[str]) -> None:
    for name, actual, initial in _flag_rows(value):
        selected = [
            word.partition("=")[2] for word in arguments if word.startswith("-D" + name + "=")
        ]
        if actual.strip() != (selected[0] if selected else initial).strip():
            raise SourceInputError("native compiler flags differ from the registered configuration")


if __name__ == "__main__":
    _script, repository, build, source, *flags = sys.argv
    capture_configure_inputs(Path(repository), Path(build), Path(source), flags)
