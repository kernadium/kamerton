"""Existing supervised worker for actual registry build argv; no new process runner."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    require_array,
    require_object,
    require_string,
)
from ..streams import verify_stream_record
from ..supervision.worker import LaunchBinding, WorkerClient

if TYPE_CHECKING:
    from ..compiler_inputs.rust import NativeProducer

_DISABLED_INSTRUMENTATION_OPTIONS = frozenset(
    {"-DKAMERTON_ENABLE_CXX_COVERAGE=OFF", "-DKAMERTON_ENABLE_CLANG_TIDY=OFF"}
)
_NATIVE_REUSE_FIELDS = (
    "source_commit",
    "source_tree",
    "source_input_paths",
    "engine_id",
    "repository_root",
    "layout",
    "route",
    "engine_registry_sha256",
    "quality_registry_sha256",
    "build_commands",
    "build_configuration",
    "runtime_inputs",
    "build_outputs",
    "argv",
    "environment",
    "executable_byte_count",
    "executable_sha256",
    "build_timeout_seconds",
)


def native_build_reuse_identity(
    binding: JsonObject, *, allow_origin: bool = False
) -> JsonObject | None:
    """Return only a complete HIP build identity with its current compiler receipt present."""
    if binding.get("engine_id") != "cpp_hip" or ("build_origin" in binding and not allow_origin):
        return None
    if any(field not in binding for field in _NATIVE_REUSE_FIELDS):
        return None
    runtime = [
        require_object(value, "native runtime input")
        for value in require_array(binding["runtime_inputs"], "native runtime inputs")
    ]
    if not any(
        require_string(value.get("path"), "native receipt path").endswith(
            "compiler-source-inputs.json"
        )
        for value in runtime
    ):
        return None
    return {field: binding[field] for field in _NATIVE_REUSE_FIELDS}


def native_builds_match(candidate: JsonObject, current: JsonObject) -> bool:
    """Require every declared source, tool, invocation, target and artifact identity to match."""
    original = native_build_reuse_identity(candidate)
    observed = native_build_reuse_identity(current, allow_origin=True)
    return original is not None and observed is not None and original == observed


@dataclass(frozen=True, slots=True)
class BuildRunOptions:
    timeout_seconds: int
    standalone_cpu: bool = False


def registered_build(
    root: Path,
    engine_id: str,
    environment: dict[str, str],
    log_root: Path,
    *,
    options: BuildRunOptions,
) -> list[JsonValue]:
    timeout_seconds, standalone_cpu = options.timeout_seconds, options.standalone_cpu
    commands = registered_build_commands(root, engine_id, standalone_cpu=standalone_cpu)
    build_environment = dict(environment)
    if engine_id == "julia" and "KAMERTON_JULIA_ROCM_DEPOT_PATH" not in build_environment:
        shared = importlib.import_module("kamerton_build.shared_tools")
        try:
            build_environment["JULIA_DEPOT_PATH"] = shared.julia_depot_path(
                root, reactant_route="cpu"
            )
            if not standalone_cpu:
                build_environment["KAMERTON_JULIA_ROCM_DEPOT_PATH"] = shared.julia_depot_path(
                    root, reactant_route="rocm"
                )
        except (RuntimeError, OSError) as error:
            raise BenchmarkError(
                "BENCH_ENGINE_BUILD", "failed to resolve Reactant build depots"
            ) from error
    log_root.mkdir(parents=True, exist_ok=True)
    descriptor = os.open("/usr/bin/env", os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        digest = descriptor_identity(descriptor)[1]
        for ordinal, value in enumerate(commands):
            argv = tuple(
                require_string(item, "build argv") for item in require_array(value, "argv")
            )
            directory = log_root / f"{ordinal:04d}"
            directory.mkdir()
            actual_argv = list(argv)
            if engine_id.startswith("rust_"):
                source = importlib.import_module("kamerton_build.adapters.rust_source_build")
                actual_argv = source.bound_build_argv(root, engine_id, actual_argv)
            prefix = ("/usr/bin/env", "--chdir", str(root), *actual_argv)
            _retain(
                directory / "command.json",
                {
                    "argv": list(argv),
                    "actual_argv": cast(JsonValue, actual_argv),
                    "cwd": str(root),
                    "environment": cast(JsonObject, build_environment),
                    "launcher_sha256": digest,
                    "timeout_seconds": timeout_seconds,
                },
            )
            with WorkerClient.for_route(
                descriptor,
                digest,
                log_root.parent,
                LaunchBinding(engine_id=engine_id, prefix=prefix, environment=build_environment),
            ) as worker:
                response = worker.execute(
                    directory.relative_to(log_root.parent).as_posix(),
                    timeout_seconds,
                    "registered_build",
                    measure=False,
                )
            _retain(directory / "worker-response.json", response)
            if response["status"] != "succeeded" or response["exit_code"] != 0:
                code = (
                    "BENCH_CANCELLED" if response["status"] == "cancelled" else "BENCH_ENGINE_BUILD"
                )
                raise BenchmarkError(
                    code, "actual registered build failed; worker evidence retained"
                )
    finally:
        os.close(descriptor)
    return commands


def _expected_reactant_depots(
    binding: JsonObject, bound: JsonObject
) -> tuple[str, str, str] | None:
    shared = importlib.import_module("kamerton_build.shared_tools")
    rocm_setting = str(shared.JULIA_ROCM_DEPOT_SETTING)
    bound_depot = bound.get("JULIA_DEPOT_PATH")
    repo = binding.get("repository_root")
    if not isinstance(bound_depot, str) or not isinstance(repo, str):
        return None
    cpu_work = str(Path(repo) / str(shared.JULIA_WORK_DEPOT))
    rocm_work = str(Path(repo) / str(shared.JULIA_ROCM_WORK_DEPOT))
    work_depot, separator, shared_suffix = bound_depot.partition(os.pathsep)
    if work_depot not in {cpu_work, rocm_work} or not separator or not shared_suffix:
        return None
    return (
        rocm_setting,
        f"{cpu_work}{separator}{shared_suffix}",
        f"{rocm_work}{separator}{shared_suffix}",
    )


def _build_command_environment_matches(command_environment: JsonValue, binding: JsonObject) -> bool:
    recorded = require_object(command_environment, "build command environment")
    bound = require_object(binding["environment"], "environment")
    if binding.get("engine_id") != "julia" or "KAMERTON_JULIA_ROCM_DEPOT_PATH" in bound:
        return recorded == bound
    depots = _expected_reactant_depots(binding, bound)
    if depots is None:
        return False
    rocm_setting, expected_cpu, expected_rocm = depots
    if binding.get("standalone_cpu_build") is True:
        if recorded.get("JULIA_DEPOT_PATH") != expected_cpu or rocm_setting in recorded:
            return False
        return {key: value for key, value in recorded.items() if key != "JULIA_DEPOT_PATH"} == {
            key: value for key, value in bound.items() if key != "JULIA_DEPOT_PATH"
        }
    if (
        recorded.get("JULIA_DEPOT_PATH") != expected_cpu
        or recorded.get(rocm_setting) != expected_rocm
    ):
        return False
    depot_keys = {"JULIA_DEPOT_PATH", rocm_setting}
    return {key: value for key, value in recorded.items() if key not in depot_keys} == {
        key: value for key, value in bound.items() if key != "JULIA_DEPOT_PATH"
    }


def verify_build_responses(bundle: Path, binding: JsonObject, timeout_seconds: int) -> None:
    for ordinal, argv in enumerate(require_array(binding["build_commands"], "build commands")):
        directory = bundle / "build-logs" / f"{ordinal:04d}"
        command = load_json(directory / "command.json", "build command", canonical=True)
        if (
            command["argv"] != argv
            or command["cwd"] != binding["repository_root"]
            or not _build_command_environment_matches(command["environment"], binding)
            or command["timeout_seconds"] != timeout_seconds
        ):
            raise BenchmarkError("BENCH_ENGINE_BUILD", "retained build invocation differs")
        response = load_json(directory / "worker-response.json", "build response", canonical=True)
        if (
            response["status"] != "succeeded"
            or response["exit_code"] != 0
            or response["duration_ns"] is not None
            or response["descendant_cleanup_status"]
            != "linux_subreaper_procfs_no_survivor_observed"
        ):
            raise BenchmarkError("BENCH_ENGINE_BUILD", "registered build did not join successfully")
        for name in ("stdout", "stderr"):
            verify_stream_record(directory, response[name], "build " + name)


def registered_build_commands(
    root: Path, engine_id: str, *, standalone_cpu: bool = False
) -> list[JsonValue]:
    registry = load_json(root / "spec/quality-gates.json", "actual quality registry")
    rows = [
        require_object(value, "component")
        for value in require_array(registry.get("components"), "components")
    ]
    selected = [row for row in rows if row.get("component_id") == engine_id]
    if len(selected) != 1:
        raise BenchmarkError("BENCH_ENGINE_BUILD", "registered engine build component is absent")
    if standalone_cpu:
        development = require_object(selected[0].get("development"), "development")
        standalone = require_object(development.get("standalone_cpu_gates"), "standalone CPU gates")
        if "build" not in standalone:
            raise BenchmarkError(
                "BENCH_ENGINE_BUILD", "this component has no standalone CPU build route"
            )
        commands = require_array(standalone["build"], "standalone CPU build commands")
    else:
        gates = require_object(selected[0].get("gates"), "gates")
        if "build" not in gates:
            raise BenchmarkError(
                "BENCH_ENGINE_BUILD", "this component has no registered build route"
            )
        commands = require_array(gates["build"], "build commands")
    if not commands:
        raise BenchmarkError("BENCH_ENGINE_BUILD", "registered build route is empty")
    for value in commands:
        for item in require_array(value, "build argv"):
            require_string(item, "build argument")
    return commands


def build_configuration(
    commands: list[JsonValue],
    *,
    measured: bool,
    producer: NativeProducer | None = None,
    standalone_cpu: bool = False,
) -> JsonObject:
    """Attest only explicit optimized, non-instrumented ordinary build commands.

    With a receipt-verified native producer, only that registered command must prove that it is
    optimized and not instrumented: the other commands (for example a WASM build and its
    copy-only packaging) still run and are retained, and the result states that they are not
    attested.
    """
    attested = commands if producer is None else [_producer_command(commands, producer)]
    arguments = [
        require_string(item, "build argument")
        for command in attested
        for item in require_array(command, "build argv")
    ]
    cmake_configurations: dict[str, bool] = {}
    optimization_states = [
        _command_optimization(
            require_array(command, "argv"), cmake_configurations, standalone_cpu=standalone_cpu
        )
        for command in attested
    ]
    optimized = bool(optimization_states) and all(optimization_states)
    forbidden = any(
        "debug" in value.lower()
        or "sanitize" in value.lower()
        or "coverage" in value.lower()
        or "clang_tidy" in value.lower()
        or "clang-tidy" in value.lower()
        or "instrument" in value.lower()
        for value in arguments
        if value not in _DISABLED_INSTRUMENTATION_OPTIONS
    )
    if measured and (not optimized or forbidden):
        raise BenchmarkError(
            "BENCH_MEAS_BUILD",
            "timing requires an explicit optimized, non-instrumented registered build",
        )
    configuration: JsonObject = {
        "optimized": optimized,
        "instrumented_or_debug": forbidden,
        "basis": "retained_actual_registry_build_argv",
        "commands": commands,
    }
    if producer is not None:
        configuration["optimization_scope"] = {
            "kind": "native_compiler_producer",
            "build_index": producer.build_index,
            "statement": (
                "Only the native executable's compiler producer, the registered command at "
                "build_index whose compiler receipt verified, is attested optimized and "
                "non-instrumented. The other registered commands ran and are retained; no "
                "optimization is claimed for them."
            ),
        }
    return configuration


def _producer_command(commands: list[JsonValue], producer: NativeProducer) -> JsonValue:
    if not 0 <= producer.build_index < len(commands) or (
        commands[producer.build_index] != producer.argv
    ):
        raise BenchmarkError(
            "BENCH_MEAS_BUILD", "the verified native producer is not the registered build command"
        )
    return commands[producer.build_index]


def _command_optimization(
    command: list[JsonValue], configured: dict[str, bool], *, standalone_cpu: bool = False
) -> bool:
    """Every contributing command needs its own profile, or its exact CMake configure join."""
    julia = _julia_optimization_state(command)
    if julia is not None:
        return julia
    arguments = [require_string(value, "build argument") for value in command]
    if arguments and Path(arguments[0]).name == "cmake":
        return _cmake_optimization(arguments, configured)
    release_markers = (
        {"Release", "--release", "Release-cpu"}
        if standalone_cpu
        else {
            "Release",
            "--release",
        }
    )
    return any(value in release_markers for value in arguments)


def _option_value(arguments: list[str], option: str) -> str | None:
    """Read the last explicit value; later overrides must not inherit an earlier profile."""
    selected = None
    for index, value in enumerate(arguments):
        if value.startswith(option + "="):
            selected = value.removeprefix(option + "=")
        elif value == option:
            selected = arguments[index + 1] if index + 1 < len(arguments) else None
    return selected


def _cmake_optimization(arguments: list[str], configured: dict[str, bool]) -> bool:
    directory = _option_value(arguments, "--build")
    if directory is not None:
        configuration = _option_value(arguments, "--config")
        return configured.get(directory, False) and configuration in {None, "Release"}
    optimized = _option_value(arguments, "-DCMAKE_BUILD_TYPE") == "Release"
    directory = _option_value(arguments, "-B")
    if directory is not None:
        configured[directory] = optimized
    return optimized


_JULIA_VALUE_OPTIONS = frozenset(
    {
        "-t",
        "--threads",
        "-p",
        "--procs",
        "-J",
        "--sysimage",
        "-C",
        "--cpu-target",
        "-H",
        "--home",
        "--machine-file",
        "--gcthreads",
        "--startup-file",
        "--handle-signals",
        "--sysimage-native-code",
        "--compiled-modules",
        "--pkgimages",
        "--banner",
        "--color",
        "--history-file",
        "--depwarn",
        "--warn-overwrite",
        "--warn-scope",
        "--min-optlevel",
        "--inline",
        "--check-bounds",
        "--math-mode",
        "--heap-size-hint",
        "--compile",
        "--output-o",
        "--output-ji",
        "--output-unopt-bc",
        "--output-bc",
        "--output-asm",
        "--compress-sysimage",
        "--output-incremental",
        "--timeout-for-safepoint-straggler",
        "--trace-compile",
        "--task-metrics",
        "--permalloc-pkgimg",
        "--trim",
        "--trace-eval",
        "--hard-heap-limit",
        "--heap-target-increment",
    }
)
_JULIA_ATTACHED_OPTIONS = frozenset({"--project", "-g", "--debug-info"})
_JULIA_SWITCHES = frozenset(
    {
        "--strip-metadata",
        "--strip-ir",
        "--experimental",
        "--trace-compile-timing",
        "--image-codegen",
        "--gc-sweep-always-full",
    }
)
_JULIA_CODE_OPTIONS = frozenset({"-e", "--eval", "-E", "--print", "-L", "--load", "-m", "--module"})


def _julia_option_arity(text: str) -> int | None:
    """Zero means an attached/optional value; one consumes exactly one separate value."""
    option = text.split("=", 1)[0]
    if option in _JULIA_VALUE_OPTIONS:
        return 0 if "=" in text else 1
    if option in _JULIA_ATTACHED_OPTIONS or option in _JULIA_SWITCHES:
        return 0
    # Julia also permits attached short required values, e.g. -t1 or -Hjulia-home.
    if any(
        text.startswith(short) and text != short for short in ("-t", "-p", "-J", "-C", "-H", "-g")
    ):
        return 0
    return None


def _julia_options_optimized(arguments: list[JsonValue]) -> bool:
    """Read pinned Julia's option grammar only up to its program, never program arguments.

    Optional values such as --project are attached-only. Unknown options and immediate
    code execution cannot attest an ordinary optimized script build.
    """
    optimized = False
    index = 0
    while index < len(arguments):
        text = require_string(arguments[index], "Julia argument")
        if text == "--":
            return optimized and index + 1 < len(arguments)
        if not text.startswith("-"):
            return optimized
        option = text.split("=", 1)[0]
        if option in _JULIA_CODE_OPTIONS or any(
            text.startswith(short) for short in ("-e", "-E", "-L", "-m")
        ):
            return False
        if text.startswith("-O") or option == "--optimize":
            optimized = text in {"-O2", "--optimize=2"}
            arity: int | None = 0
        else:
            arity = _julia_option_arity(text)
        if arity is None or index + arity >= len(arguments):
            return False
        index += arity + 1
    return False


def _julia_optimization_state(command: list[JsonValue]) -> bool | None:
    """A hidden Julia command is unproven, never masked by a different Release command."""
    for index, value in enumerate(command):
        if Path(require_string(value, "command argument")).name != "julia":
            continue
        if index and not (
            Path(require_string(command[0], "launcher")).name == "env"
            and all(
                "=" in require_string(item, "environment assignment") for item in command[1:index]
            )
        ):
            return False
        return _julia_options_optimized(command[index + 1 :])
    return None


def _retain(path: Path, document: JsonObject) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(canonical_json_bytes(document))
        stream.flush()
        os.fsync(stream.fileno())
