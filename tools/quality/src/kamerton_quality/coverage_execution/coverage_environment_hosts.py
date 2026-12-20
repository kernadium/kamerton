"""Resolved coverage child hosts, runtime attestation and language child activation."""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import os
import platform
import re
import shutil
import subprocess
import tempfile
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

import rfc8785
from kamerton_build import process_environment, shared_tools
from kamerton_build.process_environment import optional_answers_root
from kamerton_build.strict_json import StrictJsonError, loads_unique_json
from kamerton_smoke.process import (
    StagedExecutableError,
    staged_executable,
    staged_rust_tools,
    validate_rust_fixture_tools,
)

from ..coverage_cpp import coverage_cpp_environment
from ..coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from ..gate_registry import RegistryError, load_engine_ids, load_json_object

if TYPE_CHECKING:
    from ..coverage_rust.coverage_rust_environment import RustCoverageEnvironment
    from .coverage_environment import DotnetHost


class JuliaSourceBindingError(coverage_dotnet.DotnetCoverageError):
    rule_id = "COV001_JULIA_ORCHESTRATION_SOURCE_BINDING_INVALID"


def _julia_orchestration_source(runner_environment: Mapping[str, str]) -> dict[str, str]:
    names = ("KAMERTON_SOURCE_COMMIT", "KAMERTON_SOURCE_TREE")
    source = {name: runner_environment.get(name, "") for name in names}
    if any(
        not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{40}", value) is None
        for value in source.values()
    ):
        raise JuliaSourceBindingError(
            "Julia coverage requires both orchestration source identities "
            "as lowercase 40-hex values"
        )
    return source


def _digest(path: Path) -> tuple[int, str]:
    content = path.read_bytes()
    return len(content), hashlib.sha256(content).hexdigest()


resolve_executable_host = process_environment.resolve_executable_host


def stage_test_git_executable(
    root: Path,
    runner_environment: Mapping[str, str],
    *,
    rust_environment: RustCoverageEnvironment | None = None,
    include_rust: bool = False,
) -> None:
    """Supply resolved test tools, independently of coverage generation.

    This is a local executable locator, not an authenticated coverage/build receipt.
    The child PATH stays empty; the existing test consumers use this exact host.
    """
    host_api = importlib.import_module("kamerton_quality.coverage_execution.coverage_environment")

    executable = host_api.resolve_executable_host("git", runner_environment)
    tools: dict[str, str | dict[str, str]] = {
        "git_executable": executable.as_posix(),
        "schema": "kamerton.coverage-test-tools/v1",
    }
    for optional_tool in ("julia", "node"):
        with suppress(FileNotFoundError):  # Inactive languages acquire no runtime requirement.
            tools[f"{optional_tool}_executable"] = host_api.resolve_executable_host(
                optional_tool, runner_environment
            ).as_posix()
    if include_rust or rust_environment is not None:
        rust = _rust_fixture_tools(root, runner_environment, rust_environment)
        if rust is not None:
            tools["rust"] = validate_rust_fixture_tools(dict(rust))
    receipt_path = host_api._root(root, "build/coverage/tmp") / "test-tools.json"
    _publish_test_tools_receipt(receipt_path, tools)


@contextmanager
def _locked_receipt_directory(directory: Path) -> Iterator[None]:
    """Serialize read-merge-write receipt publication across processes and threads."""
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _publish_test_tools_receipt(receipt_path: Path, tools: dict[str, str | dict[str, str]]) -> None:
    with _locked_receipt_directory(receipt_path.parent):
        if receipt_path.is_symlink() or (receipt_path.exists() and not receipt_path.is_file()):
            raise coverage_dotnet_build.DotnetBuildError(f"unsafe stale build path: {receipt_path}")
        if "rust" not in tools:
            kept = _kept_rust_fixture_tools(receipt_path)
            if kept is not None:
                tools["rust"] = kept
        payload = rfc8785.dumps(tools)
        if receipt_path.is_file():
            with suppress(OSError):
                if receipt_path.read_bytes() == payload:
                    return
        descriptor, temp_name = tempfile.mkstemp(prefix=".test-tools.", dir=receipt_path.parent)
        temp_path = Path(temp_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
            temp_path.replace(receipt_path)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise


def _kept_rust_fixture_tools(receipt_path: Path) -> dict[str, str] | None:
    """The Rust locator of an earlier staging, when it is still valid.

    A later setup of another family must not wipe what the Rust setup staged.
    """
    try:
        document = loads_unique_json(receipt_path.read_text(encoding="utf-8"))
    except OSError, UnicodeError, StrictJsonError:
        return None
    earlier = document.get("rust") if isinstance(document, dict) else None
    try:
        return None if earlier is None else validate_rust_fixture_tools(earlier)
    except StagedExecutableError:
        return None


def _rust_fixture_tools(
    root: Path,
    runner: Mapping[str, str],
    activated: RustCoverageEnvironment | None,
) -> Mapping[str, str] | None:
    registry = root / "spec/engines.json"
    if not registry.exists() or not any(
        name.startswith("rust_") for name in load_engine_ids(registry, repository_root=root)
    ):
        return None
    owner = importlib.import_module("kamerton_quality.coverage_rust.coverage_rust_environment")
    if activated is None:
        prerequisites = importlib.import_module("kamerton_build.prerequisites.host_prerequisites")
        try:
            cargo_home, rustup_home = prerequisites.ordinary_rust_homes(runner)
        except ValueError as error:
            raise RegistryError(f"Rust fixture preparation failed: {error}") from error
        # The fixtures need only the Cargo and Rustup hosts, not the native engines' inputs
        # (LLVM data, ROCm, canonical Python) that a coverage run adds.
        # Setup pins RUSTUP_AUTO_INSTALL=0 in every command it starts; the closed child sets its
        # own value, and the semantic-override check rejects a caller's.
        caller = {
            name: value
            for name, value in runner.items()
            if (name, value) != ("RUSTUP_AUTO_INSTALL", "0")
        }
        caller["CARGO_HOME"] = cargo_home.as_posix()
        caller["RUSTUP_HOME"] = rustup_home.as_posix()
        activated = owner.activate_standalone_cpu_rust_environment(
            root,
            caller,
            cargo_home,
            rustup_home,
        )
    assert activated is not None
    channel = tomllib.loads((root / "src/rust/rust-toolchain.toml").read_text())["toolchain"][
        "channel"
    ]
    tools = {
        "channel": channel,
        "cargo_home": activated.child["CARGO_HOME"],
        "rustup_home": activated.child["RUSTUP_HOME"],
        "rustup_executable": activated.host.target.as_posix(),
        "native_linker_executable": activated.host.native_linker.as_posix(),
        "native_ld_executable": activated.host.native_ld.as_posix(),
        "c_compiler_executable": activated.host.native_linker.as_posix(),
    }
    for name in ("cargo", "rustc"):
        observed = (
            subprocess.run(
                (activated.host.target.as_posix(), "which", "--toolchain", channel, name),
                cwd=root,
                env=activated.child,
                check=True,
                capture_output=True,
                timeout=30,
            )
            .stdout.decode("utf-8")
            .strip()
        )
        tools[f"{name}_executable"] = Path(observed).resolve(strict=True).as_posix()
    return tools


_TEST_TOOLS_RELATIVE = Path("build/coverage/tmp/test-tools.json")


def _resolve_locator_root(root: Path, fallback_root: Path | None) -> Path:
    """Keep root's own locator authoritative when present; fall back only when absent."""
    local = root / _TEST_TOOLS_RELATIVE
    if local.exists() or local.is_symlink():
        return root
    if fallback_root is None:
        return root
    fallback = fallback_root / _TEST_TOOLS_RELATIVE
    if fallback.exists() or fallback.is_symlink():
        return fallback_root
    raise RegistryError(f"staged test-tools locator is missing under {root} and {fallback_root}")


def staged_test_executable(root: Path, name: str) -> Path:
    """Read only the closed local locator, with no caller environment injection."""
    try:
        return staged_executable(root, name)
    except StagedExecutableError as error:
        raise RegistryError(str(error)) from error


def selected_test_executable(root: Path, name: str, *, fallback_root: Path | None = None) -> str:
    """Use the ordinary PATH host, or its staged exact locator when PATH is closed."""
    executable = shutil.which(name)
    if executable is not None:
        return executable
    return staged_test_executable(_resolve_locator_root(root, fallback_root), name).as_posix()


def selected_rust_tools(root: Path, *, fallback_root: Path | None = None) -> dict[str, str]:
    """Read the closed local Rust fixture locator, failing closed with RegistryError."""
    target = _resolve_locator_root(root, fallback_root)
    try:
        return staged_rust_tools(target)
    except StagedExecutableError as error:
        raise RegistryError(str(error)) from error


def _with_authenticated_julia_source(root: Path, runner: Mapping[str, str]) -> dict[str, str]:
    """Authenticate this clean repository root when orchestration did not export source vars."""
    if "KAMERTON_SOURCE_COMMIT" in runner or "KAMERTON_SOURCE_TREE" in runner:
        return dict(runner)
    reuse = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_reuse")
    bindings = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_bindings")
    try:
        git = Path(selected_test_executable(root, "git")).resolve(strict=True)
        source, dirty = reuse.reuse_source_identity(root, git)
    except OSError, RegistryError, bindings.CoverageArtifactError:
        return dict(runner)
    if dirty:
        return dict(runner)
    return {**runner, "KAMERTON_SOURCE_COMMIT": source[1], "KAMERTON_SOURCE_TREE": source[2]}


def julia_test_child(root: Path, closed: Mapping[str, str], *, coverage: bool) -> Mapping[str, str]:
    """Use the admitted native projection for registered Julia's ordinary Python tests."""
    registry = root / "spec/engines.json"
    if not registry.is_file() or "julia" not in load_engine_ids(registry, repository_root=root):
        return closed
    host = Path(selected_test_executable(root, "julia")).resolve(strict=True)
    runner = {**os.environ, "JULIA_DEPOT_PATH": shared_tools.julia_depot_path(root)}
    if coverage:
        runner = _with_authenticated_julia_source(root, runner)
    return _julia_child_environment(closed, runner, host=host, coverage=coverage)[1]


def _version_output(root: Path, environment: Mapping[str, str], argv: tuple[str, ...]) -> str:
    try:
        result = subprocess.run(
            argv, cwd=root, env=environment, check=False, capture_output=True, shell=False
        )
        output = result.stdout.decode("utf-8", errors="strict").strip()
    except (OSError, UnicodeError) as error:
        raise coverage_dotnet.DotnetToolVersionError("the .NET SDK cannot be attested") from error
    if result.returncode != 0 or result.stderr or not output or "\n" in output:
        raise coverage_dotnet.DotnetToolVersionError("the observed .NET SDK identity differs")
    return output


def runtime_attestation(
    root: Path,
    environment: Mapping[str, str],
    host: DotnetHost,
    requirements: Mapping[str, object],
) -> Mapping[str, object]:
    host_api = importlib.import_module("kamerton_quality.coverage_execution.coverage_environment")

    try:
        raw = loads_unique_json((root / "global.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, StrictJsonError) as error:
        raise coverage_dotnet.DotnetToolVersionError("the .NET runtime pin is invalid") from error
    if set(requirements) != {"dotnet_version", "netcore_sdk_version"}:
        raise coverage_dotnet.DotnetToolVersionError("the .NET toolchain requirements are invalid")
    expected_version = requirements.get("dotnet_version")
    sdk = {
        "allowPrerelease": False,
        "rollForward": "disable",
        "version": expected_version,
    }
    if not isinstance(raw, dict) or set(raw) != {"sdk"} or raw.get("sdk") != sdk:
        raise coverage_dotnet.DotnetToolVersionError("the global .NET SDK pin differs")
    attestation: Mapping[str, object] = {
        "architecture": platform.machine() or "unknown",
        "dotnet_version": _version_output(
            root, environment, host_api.require_dotnet_process_argv(("dotnet", "--version"), host)
        ),
        "netcore_sdk_version": _version_output(
            root,
            environment,
            host_api.require_dotnet_process_argv(
                (
                    "dotnet",
                    "msbuild",
                    "src/dotnet/Kamerton.Contracts/Kamerton.Contracts.csproj",
                    "-getProperty:NETCoreSdkVersion",
                    "--nologo",
                ),
                host,
            ),
        ),
        "operating_system": platform.system().lower() or "unknown",
    }
    if any(attestation.get(name) != value for name, value in requirements.items()):
        raise coverage_dotnet.DotnetToolVersionError("the protected .NET toolchain differs")
    return attestation


def triton_c_compiler(repository_root: Path) -> Path:
    """Resolve only the existing pinned ROCm clang, never caller CC or caller PATH."""
    decision = load_json_object(repository_root / "spec/decisions/COV-001.json")
    toolchain = decision.get("toolchain")
    if not isinstance(toolchain, dict) or not isinstance(toolchain.get("cpp"), dict):
        raise RegistryError("Triton C compiler lacks the existing C++ toolchain pin")
    paths, versions = coverage_cpp_environment.pinned_toolchain(toolchain["cpp"])
    rocm_root = coverage_cpp_environment.authenticate_rocm_root({})
    c_driver = Path(paths["clang"]).with_name("clang")
    compiler = coverage_cpp_environment._resolved_executable(
        c_driver.as_posix(), "Triton C compiler"
    )
    if not compiler.is_relative_to(rocm_root):
        raise RegistryError("Triton C compiler escapes the authenticated ROCm root")
    observed = coverage_cpp_environment._version(
        "clang",
        coverage_cpp_environment._first_line((compiler.as_posix(), "--version")),
        "Triton C compiler",
    )
    if observed != versions["clang"]:
        raise RegistryError("Triton C compiler differs from the existing AMD clang pin")
    return compiler


def python_triton_child(
    repository_root: Path, closed: Mapping[str, str], *, prepare: bool = True
) -> Mapping[str, str]:
    """Add the internally authenticated C compiler and the dedicated fresh Triton cache."""
    host_api = importlib.import_module("kamerton_quality.coverage_execution.coverage_environment")

    if "CC" in closed:
        raise host_api.DotnetEnvironmentError("Triton C compiler is internally selected only")
    compiler = triton_c_compiler(repository_root)
    workspace = repository_root.resolve(strict=True)
    path = repository_root / host_api._TRITON_CACHE_ROOT
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise host_api.DotnetEnvironmentError(
            f"authenticated root is unsafe: {host_api._TRITON_CACHE_ROOT}"
        )
    if path.exists():
        if workspace not in path.resolve(strict=True).parents:
            raise host_api.DotnetEnvironmentError(
                f"authenticated root escapes workspace: {host_api._TRITON_CACHE_ROOT}"
            )
        if prepare:
            shutil.rmtree(path)
    if not prepare:
        return {**closed, "TRITON_CACHE_DIR": path.as_posix(), "CC": compiler.as_posix()}
    parent = host_api._root(repository_root, Path(host_api._TRITON_CACHE_ROOT).parent.as_posix())
    cache = Path(tempfile.mkdtemp(prefix="triton-cache-", dir=parent)).resolve(strict=True)
    if workspace not in cache.parents:
        raise host_api.DotnetEnvironmentError(
            f"authenticated root escapes workspace: {host_api._TRITON_CACHE_ROOT}"
        )
    if any(cache.iterdir()):
        raise host_api.DotnetEnvironmentError(
            f"authenticated root is not empty: {host_api._TRITON_CACHE_ROOT}"
        )
    return {**closed, "TRITON_CACHE_DIR": cache.as_posix(), "CC": compiler.as_posix()}


def julia_native_child(
    closed: Mapping[str, str], runner_environment: Mapping[str, str], *, host: Path | None = None
) -> tuple[Path, Mapping[str, str]]:
    """Coverage always authenticates the orchestration source pair before activation."""
    return _julia_child_environment(closed, runner_environment, host=host, coverage=True)


def _julia_child_environment(
    closed: Mapping[str, str],
    runner_environment: Mapping[str, str],
    *,
    host: Path | None,
    coverage: bool,
) -> tuple[Path, Mapping[str, str]]:
    """Share host/depot confinement; ordinary tests own their fixture source identities."""
    host_api = importlib.import_module("kamerton_quality.coverage_execution.coverage_environment")

    try:
        if host is None:
            host = host_api.resolve_executable_host("julia", runner_environment)
        if (
            not host.is_absolute()
            or host.is_symlink()
            or not host.is_file()
            or host.resolve(strict=True) != host
            or not os.access(host, os.X_OK)
        ):
            raise OSError("Julia host must be a resolved executable")
        depot_text = runner_environment.get("JULIA_DEPOT_PATH", "")
        depots = tuple(Path(value) for value in depot_text.split(os.pathsep))
        if not depot_text or any(not path.is_absolute() or not path.is_dir() for path in depots):
            raise OSError("Julia cached depots must be explicit absolute directories")
        resolved = tuple(path.resolve(strict=True).as_posix() for path in depots)
    except OSError as error:
        raise host_api.DotnetEnvironmentError(
            f"Julia coverage child cannot be activated: {error}"
        ) from error
    answers = optional_answers_root(runner_environment, error_type=host_api.DotnetEnvironmentError)
    child = {
        **{
            name: value
            for name, value in closed.items()
            if not name.startswith(("JULIA_", "REACTANT_", "KAMERTON_", "HSA_", "LLVM_", "LD_"))
        },
        **(_julia_orchestration_source(runner_environment) if coverage else {}),
        **answers,
        "DISABLE_AMEND_COVERAGE_FROM_SRC": "no",
        "JULIA_DEPOT_PATH": os.pathsep.join(resolved),
        "JULIA_LOAD_PATH": "@:@stdlib",
        "JULIA_NUM_THREADS": "1",
        "JULIA_NUM_PRECOMPILE_TASKS": "1",
        "JULIA_PKG_OFFLINE": "true",
        "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND": "rocm",
        "XLA_REACTANT_GPU_PREALLOCATE": "false",
        "XLA_REACTANT_GPU_MEM_FRACTION": "0.25",
    }
    return host, child
