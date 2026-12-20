"""Minimal closed environment for native Rust coverage commands."""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from kamerton_build.adapters import rust_native_inputs
from kamerton_build.process_environment import (
    optional_answers_root,
    repository_directory,
    resolved_executable,
)

from .. import gate_registry
from ..coverage_cpp.coverage_cpp_environment import CppEnvironmentError, authenticate_rocm_root
from ..coverage_evidence.coverage_parts_annex import load_parts_annex
from ..coverage_evidence.coverage_raw_reuse import source_environment
from .coverage_rust import RustCoverageError

_NATIVE_LINKER_VARIABLE = "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER"
_ROOT_VARIABLES = ("CARGO_HOME", "RUSTUP_HOME")
_LLVM_IMAGE_DATA_ROOT = rust_native_inputs.LLVM_IMAGE_DATA_ROOT
_LLVM_IMAGE_CACHE_ROOT = rust_native_inputs.LLVM_IMAGE_CACHE_ROOT
LLVM_IMAGE_DATA_ROOT = _LLVM_IMAGE_DATA_ROOT
LLVM_IMAGE_CACHE_ROOT = _LLVM_IMAGE_CACHE_ROOT
_EXACT_CHILD_VALUES = {
    "CARGO_NET_OFFLINE": "true",
    "LC_ALL": "C.UTF-8",
    "SOURCE_DATE_EPOCH": "0",
    "TZ": "UTC",
}
_REPOSITORY_ROOTS = {
    "CARGO_TARGET_DIR": "build/coverage/rust/target",
    "TMPDIR": "build/coverage/tmp",
}
_COMPILER_NAMES = (
    "ar arflags as asflags bindgen_extra_clang_args cc clang clang_path cppflags "
    "cxx cflags cxxflags ld ldflags libclang_path library_path linker pkg_config ranlib "
    "target_ar target_cc target_cflags target_cxx target_cxxflags"
)
_COMPILER_SUFFIXES = tuple(f"_{name}" for name in _COMPILER_NAMES.split())
_COMPILER_PREFIXES = tuple(f"{name}_" for name in _COMPILER_NAMES.split())


class RustEnvironmentError(RustCoverageError):
    """Reject an unsafe root, host executable, or protected PATH."""

    rule_id = "COV001_RUST_ENV_PATH_HOST_SUBSTITUTION"


class RustSemanticOverrideError(RustEnvironmentError):
    """Reject caller-provided Rust, Cargo, LLVM, compiler, or linker policy."""

    rule_id = "COV001_RUST_ENV_SEMANTIC_OVERRIDE_INJECTION"


@dataclass(frozen=True, slots=True)
class RustCargoHost:
    """Resolved native hosts required by the closed child."""

    proxy: Path
    target: Path
    native_linker: Path
    native_ld: Path
    ld_entry: Path
    hipconfig: Path | None = None
    native_tools: tuple[tuple[str, Path], ...] = ()


@dataclass(frozen=True, slots=True)
class RustCoverageEnvironment:
    """Exact empty-base child and its resolved process hosts."""

    child: Mapping[str, str]
    host: RustCargoHost


def _matching_override(name: str) -> bool:
    folded = name.casefold()
    if folded in {item.casefold() for item in _ROOT_VARIABLES}:
        return False
    return (
        folded.startswith(("cargo_", "rust", "llvm_", "__cargo_llvm_cov_"))
        or folded == "kamerton_rust_source_phase"
        or folded.startswith(_COMPILER_PREFIXES)
        or f" {folded} " in f" {_COMPILER_NAMES} "
        or folded.endswith(_COMPILER_SUFFIXES)
    )


def reject_caller_overrides(runner_environment: Mapping[str, str]) -> None:
    """Reject ambient names that can silently change Rust build semantics."""

    matches = sorted(name for name in runner_environment if _matching_override(name))
    if matches:
        raise RustSemanticOverrideError(f"caller environment contains rejected name {matches[0]}")


def _canonical_directory(path: Path, label: str) -> Path:
    return rust_native_inputs.canonical_strict_directory(
        path, label, error_type=RustEnvironmentError
    )


def _canonical_input_root(name: str, expected: Path, runner_environment: Mapping[str, str]) -> Path:
    return rust_native_inputs.canonical_input_root(
        name,
        expected,
        runner_environment,
        env_error=RustEnvironmentError,
        override_error=RustSemanticOverrideError,
    )


def _repository_directory(repository_root: Path, relative: str) -> Path:
    workspace = _canonical_directory(repository_root, "repository root")
    return repository_directory(workspace, relative, RustEnvironmentError)


def _resolved_executable(candidate: str | None, label: str) -> Path:
    return resolved_executable(candidate, label, RustEnvironmentError)


def _path_targets(host: RustCargoHost) -> Mapping[str, Path]:
    targets = {"ld": host.native_ld}
    if host.hipconfig is not None:
        if tuple(name for name, _path in host.native_tools) != ("c++", "ar", "as"):
            raise RustEnvironmentError("native build tool denominator differs")
        targets.update(hipconfig=host.hipconfig, cc=host.native_linker)
        targets.update(host.native_tools)
    elif host.native_tools:
        raise RustEnvironmentError("standard Rust PATH contains native build tools")
    return targets


def _validate_protected_path(host: RustCargoHost) -> Path:
    try:
        parent = host.ld_entry.parent.resolve(strict=True)
        entries = tuple(parent.iterdir())
    except OSError as error:
        raise RustEnvironmentError("protected ld PATH is unavailable") from error
    targets = _path_targets(host)
    if parent != host.ld_entry.parent or {entry.name for entry in entries} != set(targets):
        raise RustEnvironmentError("protected ld PATH differs")
    for name, expected in targets.items():
        entry = parent / name
        try:
            target = entry.resolve(strict=True)
        except OSError as error:
            raise RustEnvironmentError(f"protected {name} PATH is unavailable") from error
        if not entry.is_symlink() or target != expected:
            raise RustEnvironmentError(f"protected {name} PATH differs")
        _resolved_executable(target.as_posix(), name)
    return parent


def _validate_host(host: RustCargoHost) -> None:
    try:
        proxy_target = host.proxy.resolve(strict=True)
    except OSError as error:
        raise RustEnvironmentError("cargo proxy is unavailable") from error
    if (
        not host.proxy.is_absolute()
        or host.proxy.name != "cargo"
        or not host.proxy.is_symlink()
        or proxy_target != host.target
        or host.target.name != "rustup"
    ):
        raise RustEnvironmentError("cargo proxy differs")
    for path, label in (
        (host.target, "rustup target"),
        (host.native_linker, "native linker"),
        (host.native_ld, "native ld"),
    ):
        _resolved_executable(path.as_posix(), label)
    if host.hipconfig is not None:
        _resolved_executable(host.hipconfig.as_posix(), "HIP configuration host")
    _validate_protected_path(host)


def _registered_engines(repository_root: Path) -> frozenset[str]:
    return rust_native_inputs.registered_engines(repository_root, env_error=RustEnvironmentError)


def _rocm_root(runner_environment: Mapping[str, str]) -> Path:
    try:
        return authenticate_rocm_root(runner_environment)
    except CppEnvironmentError as error:
        raise RustEnvironmentError("registered Rust ROCm root cannot be authenticated") from error


def registered_native_inputs(
    repository_root: Path,
    runner_environment: Mapping[str, str],
    *,
    selected_engines: frozenset[str] | None = None,
    fixed_image: bool = True,
    standalone_cpu_engines: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Bind only registered native consumers; educational empty-base child stays unchanged."""

    return rust_native_inputs.registered_native_inputs(
        repository_root,
        runner_environment,
        selected_engines=selected_engines,
        standalone_cpu_engines=standalone_cpu_engines,
        policy=rust_native_inputs.NativeInputPolicy(
            llvm_data_root=_LLVM_IMAGE_DATA_ROOT,
            llvm_cache_root=_LLVM_IMAGE_CACHE_ROOT,
            rocm_root_fn=_rocm_root if fixed_image else None,
            env_error=RustEnvironmentError,
            override_error=RustSemanticOverrideError,
            fixed_image=fixed_image,
        ),
    )


def registered_gate_inputs(
    repository_root: Path,
    components: Sequence[gate_registry.QualityComponent],
    runner_environment: Mapping[str, str],
    fixed_image: bool = True,
    *,
    standalone_cpu_engines: frozenset[str] = frozenset(),
) -> Mapping[str, str]:
    """Apply the shared native policy only when the actual ordinary commands invoke Cargo."""

    cargo_engines = frozenset(
        component.component_id
        for component in components
        if any("cargo" in command for commands in component.gates.values() for command in commands)
    )
    return (
        registered_native_inputs(
            repository_root,
            runner_environment,
            selected_engines=cargo_engines,
            fixed_image=fixed_image,
            standalone_cpu_engines=standalone_cpu_engines & cargo_engines,
        )
        if cargo_engines
        else {}
    )


def _reject_native_runtime_configuration(
    repository_root: Path, runner_environment: Mapping[str, str]
) -> None:
    """Refuse the pinned libraries' ambient environment and upward TOML lookup."""

    rust_native_inputs.reject_native_runtime_configuration(
        repository_root, runner_environment, override_error=RustSemanticOverrideError
    )


def resolve_cargo_host(
    repository_root: Path,
    runner_environment: Mapping[str, str],
    *,
    standalone_cpu: bool = False,
) -> RustCargoHost:
    """Resolve the rustup proxy and exact standard or locked native build-tool PATH."""

    reject_caller_overrides(runner_environment)
    runner_path = runner_environment.get("PATH")
    if not runner_path:
        raise RustEnvironmentError("runner PATH is absent")
    cargo_candidate = shutil.which("cargo", path=runner_path)
    if cargo_candidate is None:
        raise RustEnvironmentError("cargo is absent from runner PATH")
    proxy = Path(cargo_candidate)
    try:
        target = proxy.resolve(strict=True)
    except OSError as error:
        raise RustEnvironmentError("cargo proxy cannot be resolved") from error
    if (
        not proxy.is_absolute()
        or proxy.name != "cargo"
        or not proxy.is_symlink()
        or target.name != "rustup"
    ):
        raise RustEnvironmentError("cargo is not an absolute rustup proxy")
    native_linker = _resolved_executable(shutil.which("cc", path=runner_path), "native linker")
    native_ld = _resolved_executable(shutil.which("ld", path=runner_path), "native ld")
    protected_relative = (
        "build/coverage/rust-standalone-cpu/path" if standalone_cpu else "build/coverage/rust/path"
    )
    protected = _repository_directory(repository_root, protected_relative)
    ld_entry = protected / "ld"
    entries = tuple(protected.iterdir())
    if not entries:
        ld_entry.symlink_to(native_ld)
    hipconfig = None
    native_tools: tuple[tuple[str, Path], ...] = ()
    if not standalone_cpu and _registered_engines(repository_root) & {"rust_cubecl", "rust_burn"}:
        rocm = _rocm_root(runner_environment)
        hipconfig = _resolved_executable(
            (rocm / "bin/hipconfig").as_posix(), "HIP configuration host"
        )
        native_tools = tuple(
            (name, _resolved_executable(shutil.which(name, path=runner_path), name))
            for name in ("c++", "ar", "as")
        )
    host = RustCargoHost(proxy, target, native_linker, native_ld, ld_entry, hipconfig, native_tools)
    for name, tool in _path_targets(host).items():
        entry = protected / name
        if not entry.exists() and not entry.is_symlink():
            entry.symlink_to(tool)
    _validate_host(host)
    return host


def require_cargo_process_argv(argv: Sequence[str], host: RustCargoHost) -> tuple[str, ...]:
    """Replace the logical Cargo token with the resolved absolute rustup proxy."""

    if not argv or argv[0] != "cargo":
        raise RustEnvironmentError("protected argv has no logical cargo token")
    _validate_host(host)
    return (host.proxy.as_posix(), *argv[1:])


def build_closed_environment(
    repository_root: Path,
    cargo_home: Path,
    rustup_home: Path,
    runner_environment: Mapping[str, str],
    host: RustCargoHost,
) -> Mapping[str, str]:
    """Build the exact child from an empty base."""

    return _closed_environment(
        repository_root, (cargo_home, rustup_home), runner_environment, host, None
    )


def _closed_environment(
    repository_root: Path,
    homes: tuple[Path, Path],
    runner_environment: Mapping[str, str],
    host: RustCargoHost,
    selected_engines: frozenset[str] | None,
) -> Mapping[str, str]:
    """The exact child; only the selected engines (all registered ones by default) add inputs."""

    cargo_home, rustup_home = homes
    reject_caller_overrides(runner_environment)
    load_parts_annex(repository_root)
    cargo = _canonical_input_root("CARGO_HOME", cargo_home, runner_environment)
    rustup = _canonical_input_root("RUSTUP_HOME", rustup_home, runner_environment)
    _validate_host(host)
    roots = {
        name: _repository_directory(repository_root, relative).as_posix()
        for name, relative in _REPOSITORY_ROOTS.items()
    }
    return {
        "CARGO_HOME": cargo.as_posix(),
        **source_environment(repository_root, runner_environment),
        **optional_answers_root(runner_environment, error_type=RustEnvironmentError),
        **_EXACT_CHILD_VALUES,
        _NATIVE_LINKER_VARIABLE: host.native_linker.as_posix(),
        **roots,
        "PATH": _validate_protected_path(host).as_posix(),
        "RUSTUP_HOME": rustup.as_posix(),
        **registered_native_inputs(
            repository_root, runner_environment, selected_engines=selected_engines
        ),
        # Preserve the pinned Rust target's bundled linker through the explicit gcc driver.
        # This is host archive resolution, not a numerical/optimization compiler setting.
        **(
            {"RUSTFLAGS": "-Z unstable-options -C linker-features=+lld"}
            if host.hipconfig is not None
            else {}
        ),
    }


def activate_rust_environment(
    repository_root: Path,
    runner_environment: Mapping[str, str],
    cargo_home: Path,
    rustup_home: Path,
    *,
    selected_engines: frozenset[str] | None = None,
) -> RustCoverageEnvironment:
    """Resolve hosts and construct the minimal closed child."""

    host = resolve_cargo_host(repository_root, runner_environment)
    child = _closed_environment(
        repository_root, (cargo_home, rustup_home), runner_environment, host, selected_engines
    )
    return RustCoverageEnvironment(child, host)


def activate_standalone_cpu_rust_environment(
    repository_root: Path,
    runner_environment: Mapping[str, str],
    cargo_home: Path,
    rustup_home: Path,
) -> RustCoverageEnvironment:
    """Resolve CPU-only Rust fixture hosts in an isolated protected PATH without ROCm."""

    host = resolve_cargo_host(repository_root, runner_environment, standalone_cpu=True)
    child = _closed_environment(
        repository_root, (cargo_home, rustup_home), runner_environment, host, frozenset()
    )
    return RustCoverageEnvironment(child, host)


def registered_routed_gate_inputs(
    root: Path,
    rows: Sequence[Mapping[str, object]],
    selected: Sequence[gate_registry.QualityComponent],
    route: str | None,
    caller: Mapping[str, str],
) -> dict[str, str]:
    """Bind registered Rust native inputs, omitting ROCm only for standalone CPU rows."""
    standalone = (
        frozenset(
            str(row["component_id"])
            for row in rows
            if isinstance(development := row.get("development"), Mapping)
            and "standalone_cpu_gates" in development
        )
        if route == "cpu"
        else frozenset()
    )
    return dict(
        registered_gate_inputs(root, selected, caller, False, standalone_cpu_engines=standalone)
    )


__all__ = [
    "RustCargoHost",
    "RustCoverageEnvironment",
    "RustEnvironmentError",
    "RustSemanticOverrideError",
    "activate_rust_environment",
    "activate_standalone_cpu_rust_environment",
    "build_closed_environment",
    "registered_gate_inputs",
    "registered_native_inputs",
    "registered_routed_gate_inputs",
    "reject_caller_overrides",
    "require_cargo_process_argv",
    "resolve_cargo_host",
    "source_environment",
]
