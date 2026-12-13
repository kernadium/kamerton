"""Prepare the exact instrumented Rust collector with verified compiler source bindings."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from kamerton_build.adapters import rust_source_build
from kamerton_build.adapters.rust_source_inputs import cargo_messages
from kamerton_build.strict_json import load_unique_json
from kamerton_smoke.source_inputs import SourceInputError

from .. import execution_cancellation, execution_resources, integrated_gpu_authority
from ..coverage_rust import coverage_rust_environment, coverage_rust_partial
from ..coverage_rust.coverage_rust import RustCoverageError
from . import auxiliary
from . import outputs as coverage_rust_outputs

_PHASE = "KAMERTON_RUST_SOURCE_PHASE"
_WRAPPER = "__CARGO_LLVM_COV_RUSTC_WRAPPER"
_EXPORTED = frozenset(
    {
        "LLVM_PROFILE_FILE",
        "RUSTC_WRAPPER",
        "CARGO_LLVM_COV",
        "CARGO_LLVM_COV_SHOW_ENV",
        "CARGO_LLVM_COV_TARGET_DIR",
        "CARGO_LLVM_COV_BUILD_DIR",
        _WRAPPER,
        _WRAPPER + "_RUSTFLAGS",
        _WRAPPER + "_CRATE_NAMES",
    }
)
_BUILD_VALUES = frozenset({"--manifest-path", "-p", "--features", "--color"})
_BUILD_FLAGS = frozenset({"--no-default-features", "--all-targets", "--locked", "--offline"})
_REPORT_VALUES = frozenset({"--failure-mode", "--ignore-filename-regex", "--output-path"})
_REPORT_FLAGS = frozenset(
    {"--json", "--summary-only", "--no-default-ignore-filename-regex", "--no-clean"}
)
_INSTRUMENT_FLAGS = frozenset({"--branch", "--remap-path-prefix"})


class RustSourceBindingError(RustCoverageError):
    """A collector cannot prove fresh, source-bound, unchanged instrumented outputs."""

    rule_id = "COV001_RUST_COMPILER_INPUT_BINDING"


@dataclass(frozen=True)
class CollectorRecipe:
    prefix: tuple[str, ...]
    build: tuple[str, ...]
    instrumentation: tuple[str, ...]
    packages: tuple[str, ...]


def collector_recipe(argv: Sequence[str]) -> CollectorRecipe:
    """Keep Cargo selections verbatim; only recognized report options are removed."""
    if tuple(argv[:3]) != ("cargo", "+nightly-2026-08-27", "llvm-cov"):
        raise RustSourceBindingError("instrumented collector toolchain differs")
    build: list[str] = []
    instrumentation: list[str] = []
    packages = [argv[index + 1] for index, word in enumerate(argv[:-1]) if word == "-p"]
    index = 3
    while index < len(argv):
        word = argv[index]
        if word in _BUILD_VALUES | _REPORT_VALUES:
            if index + 1 == len(argv) or not argv[index + 1] or argv[index + 1].startswith("-"):
                raise RustSourceBindingError("instrumented collector option has no operand")
            if word in _BUILD_VALUES:
                build.extend(argv[index : index + 2])
            index += 2
        elif word in _BUILD_FLAGS | _REPORT_FLAGS | _INSTRUMENT_FLAGS:
            if word in _BUILD_FLAGS:
                build.append(word)
            if word in _INSTRUMENT_FLAGS:
                instrumentation.append(word)
            index += 1
        else:
            raise RustSourceBindingError(f"unsupported instrumented collector option {word}")
    if (
        argv.count("--no-clean") != 1
        or argv.count("--manifest-path") != 1
        or argv[argv.index("--manifest-path") + 1] != "src/rust/Cargo.toml"
        or not packages
        or len(packages) != len(set(packages))
        or not {"--locked", "--offline", "--all-targets"}.issubset(build)
        or set(instrumentation) != _INSTRUMENT_FLAGS
        or len(instrumentation) != len(_INSTRUMENT_FLAGS)
    ):
        raise RustSourceBindingError("instrumented collector selection differs")
    return CollectorRecipe(tuple(argv[:2]), tuple(build), tuple(instrumentation), tuple(packages))


def collection_environment(root: Path, child: Mapping[str, str], payload: bytes) -> dict[str, str]:
    """Project only pinned cargo-llvm-cov show-env exports; never evaluate shell source."""
    values: dict[str, str] = {}
    for line in payload.decode("utf-8").splitlines():
        tokens = shlex.split(line, posix=True)
        if len(tokens) != 1 or "=" not in tokens[0] or "\0" in tokens[0]:
            raise RustSourceBindingError("unsupported cargo-llvm-cov show-env record")
        key, value = tokens[0].split("=", 1)
        if key in values or not value:
            raise RustSourceBindingError("duplicate or empty cargo-llvm-cov export")
        values[key] = value
    if set(values) != _EXPORTED:
        raise RustSourceBindingError("cargo-llvm-cov show-env export fields differ")
    base = root / "build/coverage/rust/target"
    target = base / "llvm-cov-target"
    expected_wrapper = Path(child["CARGO_HOME"]) / "bin/cargo-llvm-cov"
    wrapper = Path(values["RUSTC_WRAPPER"])
    if (
        values["CARGO_LLVM_COV"] != "1"
        or values["CARGO_LLVM_COV_SHOW_ENV"] != "1"
        or values[_WRAPPER] != "1"
        or values["CARGO_LLVM_COV_TARGET_DIR"] != str(target)
        or values["CARGO_LLVM_COV_BUILD_DIR"] != str(target)
        or not wrapper.is_absolute()
        or wrapper.resolve(strict=True) != expected_wrapper.resolve(strict=True)
        or not wrapper.is_file()
        or not os.access(wrapper, os.X_OK)
    ):
        raise RustSourceBindingError("cargo-llvm-cov instrumentation host or target differs")
    flags = values[_WRAPPER + "_RUSTFLAGS"].split("\x1f")
    if flags != [
        "-C",
        "instrument-coverage",
        "-Z",
        "coverage-options=branch",
        "--cfg=coverage",
        "--cfg=coverage_nightly",
        "--remap-path-prefix",
        f"{root}/src/rust/=",
    ]:
        raise RustSourceBindingError("pinned cargo-llvm-cov instrumentation flags differ")
    if (
        re.fullmatch(
            r"[A-Za-z_][A-Za-z_0-9]*(,[A-Za-z_][A-Za-z_0-9]*)*", values[_WRAPPER + "_CRATE_NAMES"]
        )
        is None
    ):
        raise RustSourceBindingError("pinned cargo-llvm-cov crate-name export differs")
    profile = values["LLVM_PROFILE_FILE"]
    expected = re.escape(str(target / "rust-%p-")) + r"%[1-9][0-9]*m\.profraw"
    if re.fullmatch(expected, profile) is None:
        raise RustSourceBindingError("pinned cargo-llvm-cov show-env profile differs")
    # show-env uses nextest's pool size; the ordinary collector uses the unbounded %m form.
    values["LLVM_PROFILE_FILE"] = str(target / "rust-%p-%m.profraw")
    del values["CARGO_LLVM_COV_SHOW_ENV"]
    return {**child, **values, "CARGO_TARGET_DIR": str(target), _PHASE: "verified-builder"}


def _target(root: Path, child: Mapping[str, str]) -> Path:
    base = root / "build/coverage/rust/target"
    if child.get("CARGO_TARGET_DIR") != str(base) or _PHASE in child:
        raise RustSourceBindingError("Rust collector target or private phase differs")
    target = base / "llvm-cov-target"
    for directory in (root, *reversed(target.parents), target):
        if directory.is_relative_to(root) and (
            directory.is_symlink() or (directory.exists() and not directory.is_dir())
        ):
            raise RustSourceBindingError("unsafe instrumented target ancestor")
    return target


def _export_census(metadata: Mapping[str, Any], environment: Mapping[str, str]) -> None:
    packages = {row["id"]: row for row in metadata["packages"]}
    names: list[str] = []
    for identity in metadata["workspace_members"]:
        package = packages[identity]
        name = package["name"].replace("-", "_")
        names.extend((name, name + "_tests"))
        names.extend(target["name"].replace("-", "_") for target in package["targets"])
    if environment[_WRAPPER + "_CRATE_NAMES"] != ",".join(names):
        raise RustSourceBindingError("instrumented crate-name census differs from metadata")


def _capture(
    root: Path,
    host: coverage_rust_environment.RustCargoHost,
    command: Sequence[str],
    environment: Mapping[str, str],
    output: Path,
) -> bytes:
    process = coverage_rust_environment.require_cargo_process_argv(command, host)
    with (
        output.open("xb") as stdout,
        output.with_suffix(output.suffix + ".stderr").open("xb") as stderr,
    ):
        if (
            execution_cancellation.current_cancellation() is not None
            or integrated_gpu_authority.active_plan() is not None
        ):
            route = execution_resources.StreamRoute(
                stdout_target=stdout,
                retain_stderr_line=lambda line: (stderr.write(line), True)[1],
            )
            returncode = execution_resources.run_forwarded(
                process, cwd=root, env=environment, route=route
            )
        else:
            returncode = subprocess.run(
                process, cwd=root, env=environment, stdout=stdout, stderr=stderr, check=False
            ).returncode
    if returncode:
        raise RustSourceBindingError(
            f"instrumented preparation failed ({returncode}); retained {output}"
        )
    return output.read_bytes()


@dataclass(frozen=True, slots=True)
class _AttemptScope:
    attempt: Path
    commit: str
    selected_engines: frozenset[str] | None = None


def _bindings(
    root: Path,
    metadata: dict[str, Any],
    messages: list[dict[str, Any]],
    scope: _AttemptScope,
) -> tuple[rust_source_build.CompilerBinding, ...]:
    layout = cast(dict[str, Any], load_unique_json(root / "spec/rust-package-layout.json"))
    all_engines = {row["engine_id"] for row in layout["engines"]}
    engines = all_engines if scope.selected_engines is None else set(scope.selected_engines)
    if not engines <= all_engines:
        raise RustSourceBindingError("instrumented engine binding census differs")
    result = []
    for crate in layout["crates"]:
        engine = crate["owner"].removeprefix("engine:")
        if engine in engines:
            directory = scope.attempt / engine
            directory.mkdir()
            result.append(
                rust_source_build.bind_discovered_inputs(
                    root,
                    engine,
                    layout["consumed_inputs"][engine],
                    crate,
                    rust_source_build.CompilerDiscovery(
                        metadata,
                        messages,
                        directory,
                        scope.commit,
                        ("spec/decisions/COV-001.json",),
                    ),
                )
            )
    if {binding.engine for binding in result} != engines or not result:
        raise RustSourceBindingError("instrumented engine binding census differs")
    return tuple(result)


def _metadata_command(recipe: CollectorRecipe) -> list[str]:
    features = (
        recipe.build[recipe.build.index("--features") : recipe.build.index("--features") + 2]
        if "--features" in recipe.build
        else ()
    )
    command = [
        *recipe.prefix,
        "metadata",
        "--manifest-path",
        "src/rust/Cargo.toml",
        "--format-version",
        "1",
        "--locked",
        "--offline",
        *features,
    ]
    if "--no-default-features" in recipe.build:
        command.append("--no-default-features")
    return command


def _verify_bindings(
    bindings: Sequence[rust_source_build.CompilerBinding],
    messages: list[dict[str, Any]],
    *,
    require_fresh: bool = False,
) -> None:
    if require_fresh and any(
        row.get("fresh") is not True for row in messages if row["reason"] == "compiler-artifact"
    ):
        raise RustSourceBindingError("final compiler verification rebuilt an instrumented output")
    for binding in bindings:
        rust_source_build.verify_final_inputs(binding, messages)


def _verify_collected_artifacts(
    bindings: Sequence[rust_source_build.CompilerBinding],
    prepared: Mapping[Path, coverage_rust_outputs.OutputIdentity],
    final: list[dict[str, Any]],
    tool: Path,
    tool_identity: coverage_rust_outputs.OutputIdentity,
) -> None:
    """Match the fresh final compiler graph, prepared outputs and instrumentation tool."""
    _verify_bindings(bindings, final, require_fresh=True)
    if coverage_rust_outputs.prepared_outputs(bindings, final) != prepared:
        raise RustSourceBindingError("final compiler outputs differ from the prepared collector")
    if coverage_rust_outputs.output_identity(tool) != tool_identity:
        raise RustSourceBindingError("instrumentation tool changed during collection")


def _expected_tool_version(root: Path) -> str:
    """Read the pinned cargo-llvm-cov version string from COV-001."""
    decision = cast(dict[str, Any], load_unique_json(root / "spec/decisions/COV-001.json"))
    execution = decision.get("execution")
    preparation = (
        execution.get("rust_compiler_input_preparation") if isinstance(execution, dict) else None
    )
    tool_version = preparation.get("tool_version") if isinstance(preparation, dict) else None
    if not isinstance(tool_version, str) or not tool_version.startswith("cargo-llvm-cov "):
        raise RustSourceBindingError(
            "COV-001 rust_compiler_input_preparation.tool_version is invalid"
        )
    return tool_version


def _prepare_instrumented_workspace(
    root: Path,
    recipe: CollectorRecipe,
    target: Path,
    scope: _AttemptScope,
    activated: coverage_rust_environment.RustCoverageEnvironment,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Verify the pinned llvm-cov tool, clean workspace outputs, and export instrumented env."""
    attempt = scope.attempt
    child = activated.child
    manifest = ["--manifest-path", "src/rust/Cargo.toml"]
    target_environment = {**child, "CARGO_TARGET_DIR": str(target)}
    expected_version = _expected_tool_version(root)
    version = _capture(
        root,
        activated.host,
        [*recipe.prefix, "llvm-cov", "--version"],
        child,
        attempt / "version.txt",
    )
    if version != f"{expected_version}\n".encode():
        raise RustSourceBindingError(f"instrumented source preparation requires {expected_version}")
    metadata = json.loads(
        _capture(
            root,
            activated.host,
            _metadata_command(recipe),
            target_environment,
            attempt / "metadata.json",
        )
    )
    names = {
        row["name"] for row in metadata["packages"] if row["id"] in metadata["workspace_members"]
    }
    expected_packages = (
        names
        if scope.selected_engines is None
        else set(coverage_rust_partial.selected_package_names(root, scope.selected_engines))
    )
    if (
        set(recipe.packages) != expected_packages
        or not expected_packages <= names
        or Path(metadata["target_directory"]) != target
        or Path(metadata["workspace_root"]) != root / "src/rust"
    ):
        raise RustSourceBindingError("cleanup scope differs from the exact selected workspace")
    previous = coverage_rust_outputs.selected_outputs(target, metadata)
    _capture(
        root,
        activated.host,
        [*recipe.prefix, "llvm-cov", "clean", "--workspace", *manifest, "--locked", "--offline"],
        child,
        attempt / "clean.log",
    )
    if b"warning:" in (attempt / "clean.log.stderr").read_bytes():
        raise RustSourceBindingError("instrumented cleanup reported a suppressed failure")
    coverage_rust_outputs.require_cleanup(target, previous)
    exported = _capture(
        root,
        activated.host,
        [*recipe.prefix, "llvm-cov", "show-env", *manifest, *recipe.instrumentation],
        target_environment,
        attempt / "show-env.txt",
    )
    instrumented = collection_environment(root, child, exported)
    _export_census(metadata, instrumented)
    return metadata, instrumented


def _run_collector(
    root: Path,
    argv: tuple[str, ...],
    activated: coverage_rust_environment.RustCoverageEnvironment,
    log_stem: Path | None,
    *,
    selected_engines: frozenset[str] | None = None,
) -> int:
    """Clean, discover, embed, compile, collect unchanged tests, and prove no rebuild occurred."""
    recipe = collector_recipe(argv)
    target = _target(root, activated.child)
    directory = root / "build/coverage/rust/source-bindings"
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink() or directory.resolve(strict=True) != directory:
        raise RustSourceBindingError("instrumented source evidence directory is unsafe")
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
    child = dict(activated.child)
    scope = _AttemptScope(attempt, child["KAMERTON_SOURCE_COMMIT"], selected_engines)

    def capture(command: Sequence[str], environment: Mapping[str, str], name: str) -> bytes:
        return _capture(root, activated.host, command, environment, attempt / name)

    metadata, instrumented = _prepare_instrumented_workspace(root, recipe, target, scope, activated)
    tool = Path(instrumented["RUSTC_WRAPPER"])
    tool_identity = coverage_rust_outputs.output_identity(tool)
    compile_argv = [*recipe.prefix, "test", *recipe.build, "--no-run", "--message-format=json"]
    # Discovery compiles the same unit graph as the final compile. A `cargo check` graph gave
    # the Burn and CubeCL build scripts, which have build-dependencies, other output folders,
    # so the bound file was never consumed (run 26570). Outside the verified phase each build
    # script writes its placeholder; the verified phase reruns it in the same folder, keeps the
    # bound file, and recompiles the engine crates that embed it.
    unverified = {key: value for key, value in instrumented.items() if key != _PHASE}
    discovered = cargo_messages(capture(compile_argv, unverified, "discovery.jsonl"))
    bindings = _bindings(root, metadata, discovered, scope)
    compiled = cargo_messages(capture(compile_argv, instrumented, "compile.jsonl"))
    _verify_bindings(bindings, compiled)
    prepared = coverage_rust_outputs.prepared_outputs(bindings, compiled)
    if coverage_rust_outputs.output_identity(tool) != tool_identity:
        raise RustSourceBindingError("instrumentation tool changed during preparation")
    # Standalone wrappers are real instrumented native test legs, not workspace members
    # or independent percentage reports. Their objects feed the same final LLVM export.
    auxiliary_collections = (
        tuple(
            auxiliary.prepare(root, attempt, selected, instrumented, capture)
            for selected in auxiliary.recipes(root)
        )
        if selected_engines is None
        or coverage_rust_partial.include_auxiliary_wasm(selected_engines)
        else ()
    )
    report_environment = {**child, _PHASE: "verified-builder"}
    response: tuple[str, Path, coverage_rust_outputs.OutputIdentity] | None = None
    if auxiliary_collections:
        response = auxiliary.export_objects(root, attempt, auxiliary_collections)
        report_environment["LLVM_COV_FLAGS"] = response[0]
    process = coverage_rust_environment.require_cargo_process_argv(argv, activated.host)
    profile_files = coverage_rust_outputs.debug_profile_files(target)
    status = execution_resources.run_forwarded(
        process, cwd=root, env=report_environment, log_stem=log_stem
    )
    coverage_rust_outputs.verify_collection_outputs(target, prepared, profile_files)
    final = cargo_messages(capture(compile_argv, instrumented, "final.jsonl"))
    _verify_collected_artifacts(bindings, prepared, final, tool, tool_identity)
    auxiliary.verify_export(auxiliary_collections, response, capture)
    return status


def run_collector(
    root: Path,
    argv: tuple[str, ...],
    activated: coverage_rust_environment.RustCoverageEnvironment,
    *,
    log_stem: Path | None = None,
    selected_engines: frozenset[str] | None = None,
) -> int:
    """Expose compiler-input failures through the coverage runner's stable refusal rule."""
    try:
        return _run_collector(root, argv, activated, log_stem, selected_engines=selected_engines)
    except (SourceInputError, OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        if isinstance(error, RustSourceBindingError):
            raise
        raise RustSourceBindingError(str(error)) from error
