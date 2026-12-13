"""C++ input discovery from the configured compiler's dependency-only invocations."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import cast

from .cpp_build_inputs import (
    atomic_bytes,
    canonical_path,
    command_arguments,
    configured_make_program,
    native_compile_database,
    native_input_errors,
    regular_bytes,
    retain_text,
    verify_compile_database,
)
from .cpp_build_inputs import (
    object_value as _object,
)
from .cpp_build_inputs import (
    project_path as _project_path,
)
from .cpp_build_inputs import (
    require_digest as _require_digest,
)
from .cpp_build_inputs import (
    require_identity as _require_identity,
)
from .cpp_build_inputs import (
    string_list as _strings,
)
from .cpp_build_inputs import (
    text_value as _text,
)
from .cpp_configure_inputs import (
    CONFIGURE_INPUTS,
    configure_file_evidence,
    configure_file_paths,
    verify_configure_files,
)
from .cpp_dependency_inputs import (
    DependencyDiscovery,
    NativePathAliases,
    compiler_path_aliases,
    dependency_paths,
    discover_dependencies,
    unit_paths,
)
from .cpp_module_inputs import (
    prepare_module_inputs,
    response_inputs,
    uses_module_inputs,
    verify_response_inputs,
)
from .cpp_receipt_inputs import SCHEMA, encode_receipt
from .source_inputs import (
    SourceInputError,
    input_tree_file,
    verified_input_tree,
    verify_input_tree_object,
)

RECEIPT_NAME = "compiler-source-inputs.json"
_SOURCE_SUFFIXES = frozenset({".cpp", ".cxx", ".cc", ".c", ".hip", ".hpp", ".h"})


@dataclass
class _InputPaths:
    repository: Path
    build: Path
    recipe: dict[str, object]
    collisions: NativePathAliases = field(init=False)

    def __post_init__(self) -> None:
        self.collisions = compiler_path_aliases(self.repository)

    def project(
        self, paths: Sequence[Path], responses: Sequence[dict[str, object]] = ()
    ) -> list[str]:
        actual = tuple(
            canonical_path(path, self.recipe)
            for path in (*paths, *(Path(_text(record["path"])) for record in responses))
        )
        for path in actual:
            self.collisions.require_unambiguous(path)
        return sorted(
            {
                selected
                for path in actual
                if (selected := _project_path(self.repository, self.build, path, self.recipe))
                is not None
            }
        )


@native_input_errors
def compiler_inputs(
    repository: Path, build: Path, recipe: dict[str, object]
) -> tuple[dict[str, object], ...]:
    """Execute each actual CMake compile command without code generation, never guessed flags."""
    commands: object = json.loads(regular_bytes(build / "compile_commands.json"))
    if not isinstance(commands, list) or not commands:
        raise SourceInputError("native compile command database is missing or empty")
    units: list[dict[str, object]] = []
    identities: dict[str, dict[str, object]] = {}
    projection = _InputPaths(repository, build, recipe)
    module_scans = None
    for value in commands:
        driver_plan = ""
        dependency_output = ""
        dependency_recipe = ""
        dependency_jobs: list[dict[str, object]] = []
        row = _object(value)
        directory = canonical_path(Path(_text(row["directory"])), recipe)
        if directory.resolve(strict=True) != directory or not directory.is_relative_to(build):
            raise SourceInputError(
                "native compile directory traverses an alias or escapes its build"
            )
        arguments = command_arguments(row, ninja_escaped=True)
        if not arguments or not Path(arguments[0]).is_absolute():
            raise SourceInputError("native compiler executable is not explicit")
        compiler = str(Path(arguments[0]).resolve(strict=True))
        compiler_identity = _tool_identity(compiler, identities)
        source = Path(_text(row["file"]))
        relative = _project_path(
            repository, build, source if source.is_absolute() else directory / source, recipe
        )
        if relative is None:
            raise SourceInputError("native translation unit is not an authenticated project input")
        if uses_module_inputs(arguments):
            if module_scans is None:
                module_scans = prepare_module_inputs(build)
            object_path = directory / _text(
                row.get("output") or arguments[arguments.index("-o") + 1]
            )
            scan = module_scans.get(((directory / source).resolve(), object_path.resolve()))
            if scan is None:
                raise SourceInputError("native module scanner omitted a compiled translation unit")
            dependency_command = scan.command
            dependency_recipe = scan.recipe
            dependency_output = scan.dependency_payload
            dependencies = dependency_paths(
                scan.dependency_payload, directory, scan.dependency_target
            )
        else:
            discovery = discover_dependencies(arguments, directory)
            dependency_command = discovery.command
            dependencies = tuple(path for job in discovery.jobs for path in job.paths)
            driver_plan = discovery.driver_plan
            dependency_output = "" if driver_plan else discovery.jobs[0].output
            dependency_jobs = _job_evidence(discovery, projection, identities)
        responses = response_inputs(arguments, directory, record=recipe)
        dependency_tool = str(Path(dependency_command[0]).resolve(strict=True))
        dependency_tool_identity = _tool_identity(dependency_tool, identities)
        paths = projection.project(dependencies, responses)
        if relative not in paths:
            raise SourceInputError("compiler dependency output omits its translation unit")
        units.append(
            {
                "source": relative,
                "directory": str(directory),
                "paths": paths,
                "arguments": arguments,
                "compiler": compiler,
                "compiler_identity": compiler_identity,
                "dependency_command": list(dependency_command),
                "dependency_tool_identity": dependency_tool_identity,
                "dependency_driver_plan": driver_plan,
                "dependency_jobs": dependency_jobs,
                "dependency_output": retain_text(dependency_output),
                "dependency_recipe": dependency_recipe,
                "response_inputs": responses,
            }
        )
    return tuple(units)


def _job_evidence(
    discovery: DependencyDiscovery,
    projection: _InputPaths,
    identities: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    if not discovery.driver_plan:
        return []
    return [
        {
            "command": list(job.command),
            "compiler_identity": _tool_identity(job.command[0], identities),
            "output": retain_text(job.output),
            "paths": projection.project(job.paths),
        }
        for job in discovery.jobs
    ]


@native_input_errors
def receipt_paths(receipt: dict[str, object]) -> tuple[str, ...]:
    """Replay the nonempty per-unit native dependency union and actual configure inputs."""
    if set(receipt) != {
        "schema",
        "engine_id",
        "source_tree",
        "configure_inputs",
        "translation_units",
        "files",
        "compile_commands_sha256",
        "compile_commands",
        "build_recipe",
        "ninja_compile_commands",
        "build_tool",
        "linker",
        "cmake_cache_sha256",
        "configure_files",
    }:
        raise SourceInputError("native compiler receipt fields differ")
    if receipt["schema"] != SCHEMA:
        raise SourceInputError("native compiler receipt schema differs")
    _require_digest(receipt["compile_commands_sha256"])
    _require_digest(receipt["cmake_cache_sha256"])
    build_tool = _object(receipt["build_tool"])
    if set(build_tool) != {"path", "identity"} or not Path(_text(build_tool["path"])).is_absolute():
        raise SourceInputError("native build-tool identity is malformed")
    _require_identity(build_tool["identity"])
    linker = _object(receipt["linker"])
    if set(linker) != {"path", "identity"} or not Path(_text(linker["path"])).is_absolute():
        raise SourceInputError("native linker identity is malformed")
    _require_identity(linker["identity"])
    configured, units = receipt["configure_inputs"], receipt["translation_units"]
    if (
        not isinstance(configured, list)
        or not configured
        or not isinstance(units, list)
        or not units
    ):
        raise SourceInputError("native compiler receipt has an empty input denominator")
    paths = set(_strings(configured))
    recipe = _object(receipt["build_recipe"])
    verify_configure_files(receipt["configure_files"], recipe, paths)
    for unit in units:
        paths.update(unit_paths(unit, recipe))
    verify_compile_database(receipt, units)
    result = tuple(sorted(paths))
    files = receipt["files"]
    if not isinstance(files, dict) or tuple(sorted(files)) != result:
        raise SourceInputError("native compiler file census differs from its dependency evidence")
    for identity in files.values():
        _require_identity(identity)
    return result


def _identity(payload: bytes) -> dict[str, object]:
    return {"byte_count": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def _tool_identity(program: str, cache: dict[str, dict[str, object]]) -> dict[str, object]:
    if program not in cache:
        cache[program] = _identity(Path(program).read_bytes())
    return cache[program]


@native_input_errors
def verify_receipt(
    repository: Path,
    receipt: dict[str, object],
    engine: str,
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> tuple[str, ...]:
    """Refuse missing/stale inputs; retained verification reads original Git objects only."""
    paths = receipt_paths(receipt)
    if receipt["engine_id"] != engine or not receipt["source_tree"]:
        raise SourceInputError("native compiler receipt is unbound or belongs to another engine")
    if source_tree is not None and receipt["source_tree"] != source_tree:
        raise SourceInputError("retained native compiler receipt and claimed source tree differ")
    if source_tree is not None:
        verify_input_tree_object(repository, source_tree, paths, git_executable=git_executable)
    else:
        observed = verified_input_tree(repository, paths, git_executable=git_executable)
        if observed.tree != receipt["source_tree"]:
            raise SourceInputError(
                "native compiler receipt no longer identifies the committed build"
            )
    files = receipt["files"]
    assert isinstance(files, dict)
    for path in paths:
        payload = (
            regular_bytes(repository / path)
            if source_tree is None
            else input_tree_file(repository, source_tree, path, git_executable=git_executable)
        )
        if files[path] != {
            "byte_count": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }:
            raise SourceInputError("native compiler receipt input is stale or incomplete")
    if source_tree is None:
        _verify_compilers(receipt)
    return paths


def _verify_compilers(receipt: dict[str, object]) -> None:
    compilers: dict[str, dict[str, object]] = {}
    _verify_configured_build_tools(receipt, compilers)
    for unit in cast(list[dict[str, object]], receipt["translation_units"]):
        commands = _strings(unit["dependency_command"])
        for compiler, identity in (
            (_text(unit["compiler"]), unit["compiler_identity"]),
            (commands[0], unit["dependency_tool_identity"]),
        ):
            if compiler not in compilers:
                compilers[compiler] = _identity(Path(compiler).read_bytes())
            if compilers[compiler] != identity:
                raise SourceInputError(
                    "native compiler identity changed after dependency discovery"
                )
        for value in cast(list[dict[str, object]], unit["dependency_jobs"]):
            program = _strings(value["command"])[0]
            if _tool_identity(program, compilers) != value["compiler_identity"]:
                raise SourceInputError("native frontend compiler changed after discovery")
        verify_response_inputs(unit["response_inputs"], live=True)


def _verify_configured_build_tools(
    receipt: dict[str, object], compilers: dict[str, dict[str, object]]
) -> None:
    recipe = _object(receipt["build_recipe"])
    cmake = _object(recipe["cmake"])
    if _tool_identity(_text(cmake["path"]), compilers) != cmake["identity"]:
        raise SourceInputError("native CMake executable changed after configuration")
    if (
        hashlib.sha256(regular_bytes(Path(_text(recipe["build"])) / "CMakeCache.txt")).hexdigest()
        != receipt["cmake_cache_sha256"]
    ):
        raise SourceInputError("native CMake configuration changed after discovery")
    build_tool = _object(receipt["build_tool"])
    if _tool_identity(_text(build_tool["path"]), compilers) != build_tool["identity"]:
        raise SourceInputError("configured native build tool changed after discovery")
    linker = _object(receipt["linker"])
    if _tool_identity(_text(linker["path"]), compilers) != linker["identity"]:
        raise SourceInputError("configured native linker changed after discovery")


def _configured_linker_identity(recipe: dict[str, object]) -> dict[str, object]:
    """Record the configured linker executable from CMake's observed cache, never PATH."""
    cache = _object(recipe["cache"])
    linker = _object(cache.get("CMAKE_LINKER"))
    path = Path(_text(linker.get("value")))
    if linker.get("type") != "FILEPATH" or not path.is_absolute():
        raise SourceInputError("configured native linker executable is absent or ambiguous")
    resolved = path.resolve(strict=True)
    payload = regular_bytes(resolved)
    return {"path": str(resolved), "identity": _identity(payload)}


def _make_escape(path: Path) -> str:
    result: list[str] = []
    backslashes = 0
    for character in str(path):
        if character == "\\":
            backslashes += 1
            continue
        if character in "\r\n\0;|":
            raise SourceInputError("native invalidation path has unsupported Make delimiters")
        if character in " \t":
            result.append("\\" * (2 * backslashes + 1) + character)
        elif character in "#:":
            result.append("\\" * (backslashes + 1) + character)
        else:
            result.append("\\" * backslashes + ("$$" if character == "$" else character))
        backslashes = 0
    if backslashes % 2:
        raise SourceInputError("native invalidation path has an unresolved backslash delimiter")
    return "".join(result) + "\\" * backslashes


def _module_source_path(module: object) -> Path | None:
    """Return a real filesystem path for an imported module, skipping synthetic proxies."""
    name = getattr(module, "__file__", None)
    if not isinstance(name, str) or not name:
        return None
    spec = getattr(module, "__spec__", None)
    if isinstance(spec, ModuleSpec):
        return Path(name) if spec.has_location else None
    path = Path(name)
    return path if path.is_absolute() else None


@native_input_errors
def write_compiler_metadata(repository: Path, build: Path, engine: str, manifest: Path) -> None:
    """Build-time producer binding; dirty development is usable but never source evidence."""
    repository, build = repository.resolve(strict=True), build.resolve(strict=True)
    recipe = _object(json.loads(regular_bytes(build / CONFIGURE_INPUTS)))
    units = compiler_inputs(repository, build, recipe)
    linker = _configured_linker_identity(recipe)
    configure_files = configure_file_evidence(build)
    configured = {
        path
        for path in regular_bytes(manifest).decode("utf-8").splitlines()
        if Path(path).suffix not in _SOURCE_SUFFIXES
    }
    for path in configure_file_paths(configure_files, recipe):
        selected = _project_path(repository, build, path, recipe)
        if selected is not None:
            configured.add(selected)
    # Include the actual project Python import closure rather than a maintained module vector.
    for module in tuple(sys.modules.values()):
        module_path = _module_source_path(module)
        if (
            module_path is not None
            and (selected := _project_path(repository, build, module_path, recipe)) is not None
        ):
            configured.add(selected)
    paths = tuple(sorted(configured | {path for unit in units for path in _strings(unit["paths"])}))
    try:
        tree = verified_input_tree(repository, paths).tree
    except SourceInputError:
        tree = ""
    receipt: dict[str, object] = {
        "schema": SCHEMA,
        "engine_id": engine,
        "source_tree": tree,
        "configure_inputs": sorted(configured),
        "translation_units": list(units),
        "files": {path: _identity(regular_bytes(repository / path)) for path in paths},
        "build_recipe": recipe,
        "configure_files": configure_files,
        "compile_commands": regular_bytes(build / "compile_commands.json").decode("utf-8"),
        "ninja_compile_commands": native_compile_database(build),
        "build_tool": {
            "path": str(configured_make_program(build)),
            "identity": _identity(configured_make_program(build).read_bytes()),
        },
        "linker": linker,
        "cmake_cache_sha256": hashlib.sha256(regular_bytes(build / "CMakeCache.txt")).hexdigest(),
        "compile_commands_sha256": hashlib.sha256(
            regular_bytes(build / "compile_commands.json")
        ).hexdigest(),
    }
    receipt_paths(receipt)
    _publish_binding(build, receipt, paths)
    # Ninja invalidates discovery on actual transitive headers and imported Python,
    # not just the conservative configure-time candidate invalidation set.
    atomic_bytes(
        build / "compiler-source.d",
        (
            _make_escape(build / "compiler-source.stamp")
            + ": "
            + " ".join(_make_escape(repository / path) for path in paths)
            + "\n"
        ).encode("utf-8"),
    )


def _publish_binding(build: Path, receipt: dict[str, object], paths: tuple[str, ...]) -> None:
    tree = _text(receipt["source_tree"]) if receipt["source_tree"] else ""
    encoded_receipt = json.dumps(encode_receipt(receipt), sort_keys=True, separators=(",", ":"))
    receipt_location = json.dumps(str(build / RECEIPT_NAME))
    receipt_digest = hashlib.sha256(encoded_receipt.encode()).hexdigest()
    roots = ",".join(f"std::string_view{{{json.dumps(path)}}}" for path in paths)
    header = (
        "#pragma once\n#include <array>\n#include <string_view>\n"
        "namespace kamerton::configuration::compiler_source {\n"
        f"inline constexpr bool committed = {'true' if tree else 'false'};\n"
        f'inline constexpr std::string_view tree = "{tree}";\n'
        f"inline constexpr std::string_view receipt_path = {receipt_location};\n"
        f'inline constexpr std::string_view receipt_sha256 = "{receipt_digest}";\n'
        f"inline constexpr std::array roots{{{roots}}};\n}}\n"
    )
    for target, payload in (
        (build / RECEIPT_NAME, encoded_receipt),
        (build / "compiler_source_build.hpp", header),
    ):
        if not target.exists() or regular_bytes(target) != payload.encode("utf-8"):
            atomic_bytes(target, payload.encode("utf-8"))


if __name__ == "__main__":
    _script, repository, build, engine, manifest = sys.argv
    write_compiler_metadata(Path(repository), Path(build), engine, Path(manifest))
