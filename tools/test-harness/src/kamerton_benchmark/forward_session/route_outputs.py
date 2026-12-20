"""Bind a forward-session route to this checkout's own build outputs, per engine family.

A .NET runner is bound as its registered output directory, producer assembly first. Cargo links
the Rust executable twice, so a run uses a checked, separately staged copy of it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from contextlib import closing
from pathlib import Path
from typing import cast

from ..compiler_inputs.cpp import compiler_receipt_reference, cpp_output_path
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    regular_descriptor_identity,
    require_array,
    require_object,
    require_string,
    validate_relative_path,
)
from ..measurement.measurement_build import registered_build_commands
from ..runtime.build_stamp import require_current_stamp
from ..runtime.dotnet_adapters import dotnet_adapter, is_dotnet_engine, resolve_executable
from ..runtime.registered_output_staging import StagingSource, stage_registered_outputs
from ..runtime.standalone_cpu_build import (
    MOJO_STANDALONE_CPU_OUTPUT,
    refuse_samefile_or_symlink_alias,
)
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from .runtime_routes import runtime_outputs, runtime_route, uses_runtime

_DOTNET_LAYOUT = Path("spec/dotnet-package-layout.json")
DOTNET_RUNTIME_INPUTS = ("global.json", "Directory.Build.props", "Directory.Packages.props")
# The system tools that list an executable's dynamic dependencies (readelf -d, then ldd).
_DEPENDENCY_TOOLS = ("readelf", "ldd")
# This staging route copies one executable, not a private library closure. SDK or
# application libraries need a separately recorded deployment, never a system label.
_SYSTEM_LIBRARY_ROOTS = tuple(Path(path) for path in ("/lib", "/lib64", "/usr/lib", "/usr/lib64"))
# The Mojo image and the four Rust executables embed the engine source tree they are built from;
# the .NET assemblies do not (their build leaves a stamp instead), C++ sessions bind a fresh build
# intent instead of a built file, and Julia and Python routes authenticate their source through
# the runtime observation.
TREE_EMBEDDING_ENGINES = frozenset(
    {"mojo", "rust_burn", "rust_cubecl", "rust_educational", "rust_optimized"}
)


def _dotnet_deployment(root: Path, engine_id: str) -> tuple[Path, Path, Path]:
    adapter = dotnet_adapter(engine_id)
    # The layout row names the engine's FP32 configuration, but the same runner also serves its
    # BF16 configuration, so the row is selected by engine and backend; the caller checks the
    # configuration against the reviewed session routes.
    executable, output, _version = resolve_executable(
        root,
        load_json(root / _DOTNET_LAYOUT, ".NET package layout"),
        engine_id,
        adapter.backend_id,
    )
    return executable, output, output / adapter.assembly_name


def _dotnet_deployment_paths(executable: Path, output: Path, producer: Path) -> tuple[Path, ...]:
    if output.resolve() != output:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", ".NET output directory path uses a symlink")
    others = (
        sorted(
            path
            for path in output.iterdir()
            if path not in (executable, producer)
            and path.suffix in {".dll", ".json"}
            and (path.is_file() or path.is_symlink())
        )
        if output.exists()
        else []
    )
    return producer, *sorted((executable, *others))


def dotnet_deployment_paths(root: Path, engine_id: str) -> tuple[Path, ...]:
    """List the registered launch artifacts, including any stale symlinks before a build."""
    return _dotnet_deployment_paths(*_dotnet_deployment(root, engine_id))


def dotnet_outputs(
    root: Path, engine_id: str, execution: JsonObject
) -> tuple[list[str], list[JsonObject], list[JsonObject]]:
    """The registered runner directory: the producer assembly first, then every bound output."""
    adapter = dotnet_adapter(engine_id)
    if (execution["backend_id"], execution["provider_id"]) != (
        adapter.backend_id,
        adapter.provider_id,
    ):
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "requested .NET backend or provider differs")
    executable, output, producer = _dotnet_deployment(root, engine_id)
    if not executable.is_file():
        raise BenchmarkError("BENCH_ENGINE_BUILD", "build the engine before preparing its plan")
    outputs = [
        _output_record(root, path)
        for path in _dotnet_deployment_paths(executable, output, producer)
    ]
    runtime = [file_record(root, root / name) for name in DOTNET_RUNTIME_INPUTS]
    return [str(executable)], outputs, runtime


def route_command_and_outputs(
    root: Path, engine_id: str, execution: JsonObject, *, standalone_cpu: bool = False
) -> tuple[list[str], list[JsonObject], list[JsonObject]]:
    """Resolve one registered engine's launch argv, built outputs, and runtime inputs."""
    if uses_runtime(engine_id):
        return runtime_outputs(root, engine_id)
    if engine_id == "mojo":
        return mojo_outputs(root, standalone_cpu=standalone_cpu)
    if engine_id in {"cpp_hip", "cpp_kokkos"}:
        return cpp_outputs(root, engine_id, execution)
    if engine_id.startswith("rust_"):
        binary = rust_executable(root, engine_id, standalone_cpu=standalone_cpu)
        return (
            [str(binary)],
            [_output_record(root, binary)],
            [file_record(root, root / "src/rust/Cargo.lock")],
        )
    return dotnet_outputs(root, engine_id, execution)


def built_outputs(
    root: Path, engine_id: str, execution: JsonObject, *, standalone_cpu: bool = False
) -> tuple[list[JsonObject], list[JsonObject]]:
    """The built files a plan binds and their runtime inputs, read in place before any staging."""
    _argv, outputs, runtime = route_command_and_outputs(
        root, engine_id, execution, standalone_cpu=standalone_cpu
    )
    return outputs, runtime


def require_current_build(root: Path, engine_id: str, tree: str, outputs: list[JsonObject]) -> None:
    """Refuse a built output that was not built from the engine's current source tree.

    The run's registered build rebuilds from the current tree, so a plan bound to an output of
    an older tree could only fail later, at the run's post-build identity check, with an unclear
    BENCH_ROUTE_INPUT. Outputs that embed their tree are checked for it; .NET outputs embed none
    and are checked against the stamp their build left. C++ sessions bind a build intent that the
    run recomputes from the current tree, and Julia reads its sources in place.
    """
    if is_dotnet_engine(engine_id):
        require_current_stamp(root, engine_id, tree, outputs)
        return
    if engine_id not in TREE_EMBEDDING_ENGINES:
        return
    for record in outputs:
        path = root / validate_relative_path(require_string(record["path"], "output"), "output")
        if tree.encode("ascii") not in path.read_bytes():
            raise BenchmarkError(
                "BENCH_ENGINE_BUILD",
                f"{path.name} was built from another source tree than the current "
                f"{tree[:12]}; build the engine again before preparing its plan",
            )


def cpp_outputs(
    root: Path, engine_id: str, execution: JsonObject
) -> tuple[list[str], list[JsonObject], list[JsonObject]]:
    """Bind the registered device executable and its compiler/source receipt, never a host twin."""
    root = root.resolve(strict=True)
    if engine_id not in {"cpp_hip", "cpp_kokkos"} or execution.get("engine_id") != engine_id:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "requested C++ engine differs")
    # Reuse ordinary backend/provider/configuration admission, not a preparer-only route table.
    runtime_route(root, execution)
    binary = root / cpp_output_path(root, engine_id, registered_build_commands(root, engine_id))
    if not binary.is_file():
        raise BenchmarkError("BENCH_ENGINE_BUILD", "build the engine before preparing its plan")
    try:
        receipt = compiler_receipt_reference(root, engine_id)
    except BenchmarkError as error:
        if error.code != "BENCH_FILE_READ":
            raise
        raise BenchmarkError(
            "BENCH_ENGINE_BUILD", "build the engine before preparing its plan"
        ) from error
    if binary.resolve(strict=True) != binary:
        raise BenchmarkError("BENCH_ENGINE_BUILD", "C++ shipping output traverses a symlink")
    return (
        [str(binary)],
        [_output_record(root, binary)],
        [receipt],
    )


def mojo_outputs(
    root: Path, *, standalone_cpu: bool = False
) -> tuple[list[str], list[JsonObject], list[JsonObject]]:
    """Bind the shipping or standalone CPU AOT image in place, refusing mixed/CPU aliases."""
    layout = load_json(root / "spec/mojo-package-layout.json", "Mojo package layout")
    rows = [
        require_object(value, "Mojo engine")
        for value in require_array(layout["engines"], "Mojo engines")
        if require_object(value, "Mojo engine").get("engine_id") == "mojo"
    ]
    if len(rows) != 1:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "Mojo shipping executable is ambiguous")
    executable = require_object(rows[0]["executable"], "Mojo executable")
    mixed_path = validate_relative_path(
        require_string(executable["output_path"], "Mojo output"), "Mojo output"
    )
    mixed_binary = root / mixed_path
    if standalone_cpu:
        binary = root / MOJO_STANDALONE_CPU_OUTPUT
        if not binary.is_file():
            raise BenchmarkError(
                "BENCH_ENGINE_BUILD",
                "build Mojo standalone CPU engine (--route cpu) before preparing its plan",
            )
        refuse_samefile_or_symlink_alias(binary, mixed_binary, "Mojo standalone CPU executable")
        return (
            [str(binary)],
            [_output_record(root, binary)],
            [
                file_record(root, root / "src/mojo/Makefile"),
                file_record(root, root / "src/mojo/quality-gates.mk"),
            ],
        )
    if not mixed_binary.is_file():
        raise BenchmarkError("BENCH_ENGINE_BUILD", "build the engine before preparing its plan")
    # The build recipe records the installed SDK requirements. Existing compiler-input and
    # capability joins still authenticate the producer; this is not a runtime-library audit.
    return (
        [str(mixed_binary)],
        [_output_record(root, mixed_binary)],
        [file_record(root, root / "src/mojo/Makefile")],
    )


def rust_outputs(
    root: Path,
    storage: tuple[FileStore, Path],
    engine_id: str,
    child: JsonObject,
    *,
    standalone_cpu: bool = False,
) -> tuple[list[str], list[JsonObject], list[JsonObject]]:
    """Cargo links its output twice, so the run uses a checked, separately staged copy."""
    store, directory = storage
    binary = rust_executable(root, engine_id, standalone_cpu=standalone_cpu)
    record = _output_record(root, binary)
    store.create_once_json(
        store.root / "dependency-witness.json", dependency_witness(binary, record, child)
    )
    witness = file_record(root, root / directory / "dependency-witness.json")
    (root / directory / "deployment").mkdir()
    with closing(FileStore(root / directory / "deployment")) as deployment:
        staged, receipt = stage_registered_outputs(
            root,
            [record],
            binary,
            deployment,
            source=StagingSource(engine_id, witness, standalone_cpu=standalone_cpu),
        )
    if receipt is None:
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "expected a multiply linked Cargo output")
    runtime = [file_record(root, root / "src/rust/Cargo.lock"), witness, receipt]
    return [str(staged)], [record], runtime


def _rust_binary_from_command(root: Path, engine_id: str, raw_command: JsonValue) -> Path:
    command = [
        require_string(item, "build argument") for item in require_array(raw_command, "build argv")
    ]
    target = next((item for item in command if item.startswith("CARGO_TARGET_DIR=")), None)
    if target is None or "--release" not in command or "--target" not in command:
        raise BenchmarkError("BENCH_ENGINE_BUILD", "the native build is not a release target build")
    triple = command[command.index("--target") + 1]
    return root / target.partition("=")[2] / triple / "release" / f"kamerton-engine-{engine_id}"


def rust_executable(root: Path, engine_id: str, *, standalone_cpu: bool = False) -> Path:
    """Follow the registered native or standalone CPU build target directory, triple and release."""
    binary = _rust_binary_from_command(
        root,
        engine_id,
        registered_build_commands(root, engine_id, standalone_cpu=standalone_cpu)[0],
    )
    if not binary.is_file():
        raise BenchmarkError("BENCH_ENGINE_BUILD", "build the engine before preparing its plan")
    if standalone_cpu:
        mixed_binary = _rust_binary_from_command(
            root, engine_id, registered_build_commands(root, engine_id, standalone_cpu=False)[0]
        )
        refuse_samefile_or_symlink_alias(
            binary, mixed_binary, f"{engine_id} standalone CPU executable"
        )
    return binary


def dependency_witness(binary: Path, record: JsonObject, child: JsonObject) -> JsonObject:
    """Observe that the executable loads only system libraries, never a neighbouring file."""
    if any(not isinstance(value, str) for value in child.values()):
        raise BenchmarkError("BENCH_SCHEMA_TYPE", "child environment values must be strings")
    environment = cast(dict[str, str], dict(child))
    if any(name.startswith("LD_") for name in environment):
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "loader overrides are not admitted")
    tools = {
        name: shutil.which(name, path=environment.get("PATH", os.defpath))
        for name in _DEPENDENCY_TOOLS
    }
    missing = sorted(name for name, path in tools.items() if path is None)
    if missing:
        raise BenchmarkError("BENCH_OUTPUT_STAGING", f"{', '.join(missing)} required to check it")
    observations = [
        _observe([cast(str, tools["readelf"]), "-d", str(binary)], environment),
        _observe([cast(str, tools["ldd"]), str(binary)], environment),
    ]
    dynamic = require_string(observations[0]["stdout"], "dynamic section")
    if any(marker in dynamic for marker in ("(RPATH)", "(RUNPATH)", "$ORIGIN")):
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "the executable loads neighbouring libraries")
    resolved = _resolved_libraries(require_string(observations[1]["stdout"], "loader output"))
    return {
        "binary": record,
        "no_executable_relative_dependencies": True,
        "needed_libraries": _bind_needed_libraries(dynamic, resolved),
        "resolved_libraries": cast(JsonObject, resolved),
        "environment": cast(JsonObject, environment),
        "observations": cast(list[JsonValue], observations),
        "scope": "Actual native dependency observation; no performance or numerical claim.",
    }


def _bind_needed_libraries(dynamic: str, resolved: dict[str, str]) -> list[JsonValue]:
    """Join each declared soname or absolute dependency to the loader's actual resolution."""
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dynamic)
    if not needed or len(needed) != dynamic.count("(NEEDED)") or len(set(needed)) != len(needed):
        raise BenchmarkError("BENCH_OUTPUT_STAGING", "dynamic dependencies are absent or ambiguous")
    dependencies: list[JsonValue] = []
    for name in needed:
        path = resolved.get(name)
        if path is None and "/" not in name:
            # ldd prints the ELF interpreter as an absolute path without an
            # arrow, even when its DT_NEEDED entry contains only the soname.
            matches = [
                value
                for key, value in resolved.items()
                if Path(key).is_absolute() and Path(key).name == name
            ]
            if len(matches) == 1:
                path = matches[0]
        if path is None:
            raise BenchmarkError(
                "BENCH_OUTPUT_STAGING", f"dependency {name} has no loader resolution"
            )
        dependencies.append({"needed": name, "resolved_path": path})
    return dependencies


def _resolved_libraries(output: str) -> dict[str, str]:
    """Retain direct and transitive loader resolutions; refuse unknown or missing entries."""
    resolved: dict[str, str] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or re.fullmatch(r"linux-vdso\.so\.\d+ \(0x[0-9a-fA-F]+\)", line):
            continue
        match = re.fullmatch(r"(?:(\S+) => )?(/\S+) \(0x[0-9a-fA-F]+\)", line)
        if match is None:
            raise BenchmarkError("BENCH_OUTPUT_STAGING", "unresolved or unsupported loader entry")
        name, spelling = match.groups()
        name = spelling if name is None else name
        try:
            physical = Path(spelling).resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise BenchmarkError(
                "BENCH_OUTPUT_STAGING", "resolved library is unavailable"
            ) from error
        if not physical.is_file() or not any(
            physical.is_relative_to(root) for root in _SYSTEM_LIBRARY_ROOTS
        ):
            raise BenchmarkError("BENCH_OUTPUT_STAGING", "resolved library is outside system roots")
        if name in resolved:
            raise BenchmarkError("BENCH_OUTPUT_STAGING", "duplicate loader resolution")
        resolved[name] = str(physical)
    return resolved


def _observe(argv: list[str], environment: dict[str, str]) -> JsonObject:
    completed = subprocess.run(
        argv, env=environment, capture_output=True, text=True, check=False, timeout=60
    )
    if completed.returncode != 0:
        raise BenchmarkError("BENCH_OUTPUT_STAGING", f"{Path(argv[0]).name} could not read it")
    return {
        "argv": cast(list[JsonValue], argv),
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def _output_record(root: Path, path: Path) -> JsonObject:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        count, digest = regular_descriptor_identity(descriptor)
    finally:
        os.close(descriptor)
    return {"path": path.relative_to(root).as_posix(), "byte_count": count, "sha256": digest}
