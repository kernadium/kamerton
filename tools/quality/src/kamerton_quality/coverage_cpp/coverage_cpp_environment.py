"""Minimal closed environment for the native C++ coverage commands (``cpp_coverage_child``)."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from kamerton_build.process_environment import (
    optional_answers_root,
    repository_directory,
    resolved_executable,
)
from kamerton_build.rocm_environment import (
    DEFAULT_ROCM_ROOT,
)
from kamerton_build.rocm_environment import (
    authenticate_rocm_root as _authenticate_rocm_root,
)
from kamerton_build.rocm_environment import (
    canonical_directory as _rocm_canonical_directory,
)

from ..source_ownership.source_ownership_roots import hardware_limits_designation
from . import coverage_cpp
from .coverage_cpp import CppCoverageError


def require_cov_roots(decision: Mapping[str, object], *, diagnostics_active: bool = False) -> None:
    """Bind the selected collector census to the authenticated COV production and test roots."""

    denominator = decision.get("denominator")
    cpp = denominator.get("cpp") if isinstance(denominator, Mapping) else None
    if not isinstance(cpp, Mapping) or (
        cpp.get("production_roots") != list(coverage_cpp.CPP_PRODUCTION_ROOTS)
        or cpp.get("test_roots") != list(coverage_cpp.CPP_TEST_ROOTS)
    ):
        raise coverage_cpp.CppMissingSourceReportError(
            "COV C++ roots differ from the selected collector census"
        )
    if cpp.get("diagnostic_tools", []) != (
        [hardware_limits_designation()] if diagnostics_active else []
    ):
        raise coverage_cpp.CppMissingSourceReportError("COV C++ diagnostic scopes differ")


CPP_ENVIRONMENT_ID = "cpp_coverage_child"
CPP_ROCM_LINK = DEFAULT_ROCM_ROOT
CPP_TOOL_DIRECTORY = "build/coverage/cpp/path"
CPP_TEMPORARY_DIRECTORY = "build/coverage/tmp"
CPP_PATH_TOOLS = ("cmake", "ctest", "ld", "ninja")
_ROOT_VARIABLE = "ROCM_PATH"
_KOKKOS_ROOT_VARIABLES = ("Kokkos_ROOT", "KokkosKernels_ROOT")
_EXACT_CHILD_VALUES = {"LC_ALL": "C.UTF-8", "SOURCE_DATE_EPOCH": "0", "TZ": "UTC"}
CPP_REJECTED_NAMES = (
    "AR",
    "ARFLAGS",
    "AS",
    "ASFLAGS",
    "BINDGEN_EXTRA_CLANG_ARGS",
    "CC",
    "CFLAGS",
    "CLANG",
    "CLANG_PATH",
    "CPPFLAGS",
    "CXX",
    "CXXFLAGS",
    "HIPCC_COMPILE_FLAGS_APPEND",
    "HIPCC_LINK_FLAGS_APPEND",
    "HIPFLAGS",
    "HSA_OVERRIDE_GFX_VERSION",
    "LD",
    "LDFLAGS",
    "LIBCLANG_PATH",
    "LIBRARY_PATH",
    "LINKER",
    "LLVM_PROFILE_FILE",
    "PKG_CONFIG",
    "RANLIB",
    "TARGET_AR",
    "TARGET_CC",
    "TARGET_CFLAGS",
    "TARGET_CXX",
    "TARGET_CXXFLAGS",
)
CPP_REJECTED_PREFIXES = ("CMAKE_", "CTEST_", "HIP_", "LLVM_", "ROCM_")
_TOOL_VERSION_PATTERNS = {
    "clang": re.compile(r"^AMD clang version (\S+) \(\S+ ([0-9a-f]{40})\)$"),
    "llvm": re.compile(r"^AMD LLVM version (\S+)$"),
    "cmake": re.compile(r"^cmake version (\S+)$"),
    "ninja": re.compile(r"^(\d+(?:\.\d+)+)$"),
}
_HIP_RUNTIME = re.compile(r"^libamdhip64\.so\.(\d+\.\d+\.\d+)-\d+$")


class CppEnvironmentError(CppCoverageError):
    """Reject an unsafe ROCm root, host executable, or protected PATH."""

    rule_id = "COV001_CPP_ENV_PATH_HOST_SUBSTITUTION"


class CppSemanticOverrideError(CppEnvironmentError):
    """Reject a caller-provided compiler, CMake, CTest, HIP, LLVM or ROCm policy."""

    rule_id = "COV001_CPP_ENV_SEMANTIC_OVERRIDE_INJECTION"


class CppToolVersionError(CppCoverageError):
    """An observed C++ collection tool differs from its COV-001 pin."""

    rule_id = "COV001_TOOL_VERSION"


@dataclass(frozen=True, slots=True)
class CppToolHost:
    """The attested PATH directory, its resolved targets, and the canonical ROCm root."""

    tool_directory: Path
    targets: Mapping[str, Path]
    rocm_root: Path


@dataclass(frozen=True, slots=True)
class CppCoverageEnvironment:
    """Exact empty-base child and its resolved process hosts."""

    child: Mapping[str, str]
    host: CppToolHost
    kokkos_roots: Mapping[str, str] = field(default_factory=dict)


def _matching_override(name: str) -> bool:
    folded = name.casefold()
    if folded.startswith(tuple(prefix.casefold() for prefix in CPP_REJECTED_PREFIXES)):
        return folded != _ROOT_VARIABLE.casefold()
    return any(
        folded == base or folded.startswith(f"{base}_") or folded.endswith(f"_{base}")
        for base in (item.casefold() for item in CPP_REJECTED_NAMES)
    )


def reject_caller_overrides(runner_environment: Mapping[str, str]) -> None:
    """Reject ambient names that can silently change C++ build or collection semantics."""

    matches = sorted(name for name in runner_environment if _matching_override(name))
    if matches:
        raise CppSemanticOverrideError(f"caller environment contains rejected name {matches[0]}")


def _canonical_directory(path: Path, label: str) -> Path:
    return _rocm_canonical_directory(path, label, error_type=CppEnvironmentError)


def authenticate_rocm_root(runner_environment: Mapping[str, str]) -> Path:
    """Resolve the registered ROCm root independently. A caller ROCM_PATH is resolved by the
    runner as well and must lead to that same root, so the installation's usual link passes
    while a link or folder elsewhere, or a missing path, is refused. Children get the resolved
    root."""

    return _authenticate_rocm_root(
        runner_environment,
        rocm_link=CPP_ROCM_LINK,
        env_error=CppEnvironmentError,
        override_error=CppSemanticOverrideError,
    )


def _repository_directory(repository_root: Path, relative: str) -> Path:
    workspace = _canonical_directory(repository_root, "repository root")
    return repository_directory(workspace, relative, CppEnvironmentError)


def _resolved_executable(candidate: str | None, label: str) -> Path:
    return resolved_executable(candidate, label, CppEnvironmentError)


def validate_host(host: CppToolHost) -> None:
    """Require the attested PATH directory to hold exactly its four symlinks."""

    try:
        entries = tuple(sorted(item.name for item in host.tool_directory.iterdir()))
        targets = {name: (host.tool_directory / name).resolve(strict=True) for name in entries}
    except OSError as error:
        raise CppEnvironmentError("protected C++ PATH is unavailable") from error
    valid = (
        entries == CPP_PATH_TOOLS
        and all((host.tool_directory / name).is_symlink() for name in entries)
        and targets == dict(host.targets)
    )
    if not valid:
        raise CppEnvironmentError("protected C++ PATH differs")
    for name, target in host.targets.items():
        _resolved_executable(target.as_posix(), name)


def resolve_cpp_host(repository_root: Path, runner_environment: Mapping[str, str]) -> CppToolHost:
    """Resolve cmake, ctest, ld and ninja once and attest them in the protected PATH."""

    rocm_root = authenticate_rocm_root(runner_environment)
    runner_path = runner_environment.get("PATH")
    if not runner_path:
        raise CppEnvironmentError("runner PATH is absent")
    targets = {
        name: _resolved_executable(shutil.which(name, path=runner_path), name)
        for name in CPP_PATH_TOOLS
    }
    directory = _repository_directory(repository_root, CPP_TOOL_DIRECTORY)
    if not tuple(directory.iterdir()):
        for name, target in targets.items():
            (directory / name).symlink_to(target)
    host = CppToolHost(directory, targets, rocm_root)
    validate_host(host)
    return host


def attested_host(repository_root: Path) -> CppToolHost:
    """Re-read the protected PATH a coverage round attested, for a closed child."""

    directory = repository_root / CPP_TOOL_DIRECTORY
    if directory.is_symlink() or not directory.is_dir():
        raise CppEnvironmentError("protected C++ PATH was not attested")
    try:
        targets = {name: (directory / name).resolve(strict=True) for name in CPP_PATH_TOOLS}
    except OSError as error:
        raise CppEnvironmentError("protected C++ PATH is unavailable") from error
    host = CppToolHost(
        directory.resolve(strict=True), targets, _canonical_directory(CPP_ROCM_LINK, "ROCm root")
    )
    validate_host(host)
    return host


def require_cpp_process_argv(argv: Sequence[str], host: CppToolHost) -> tuple[str, ...]:
    """Map a logical PATH tool to its attested entry, or admit one absolute ROCm tool."""

    if not argv:
        raise CppEnvironmentError("protected C++ argv is empty")
    validate_host(host)
    head = argv[0]
    if head in CPP_PATH_TOOLS:
        return ((host.tool_directory / head).as_posix(), *argv[1:])
    tool = Path(head)
    if not tool.is_absolute() or CPP_ROCM_LINK not in tool.parents:
        raise CppEnvironmentError(f"protected C++ argv names an unattested tool: {head}")
    resolved = _resolved_executable(head, head)
    if host.rocm_root not in resolved.parents:
        raise CppEnvironmentError(f"C++ tool escapes the authenticated ROCm root: {head}")
    return tuple(argv)


def kokkos_configure_argv(argv: tuple[str, ...], roots: Mapping[str, str]) -> tuple[str, ...]:
    """Apply the two standard package settings only to the registered configure."""

    flags: list[str] = []
    for name in _KOKKOS_ROOT_VARIABLES:
        if name not in roots:
            continue
        raw = roots[name]
        if not Path(raw).is_absolute() or any(char in raw for char in "\0\r\n;"):
            raise CppEnvironmentError(f"{name} must be one absolute install prefix")
        flags.append(f"-D{name}={_canonical_directory(Path(raw), name)}")
    if "Kokkos_ROOT" in roots:
        argv = tuple(arg for arg in argv if not arg.startswith("-DKokkos_DIR="))
    return (*argv, *flags)


def build_closed_environment(
    repository_root: Path,
    host: CppToolHost,
    runner_environment: Mapping[str, str] | None = None,
) -> Mapping[str, str]:
    """Build the exact child from an empty base."""

    validate_host(host)
    temporary = _repository_directory(repository_root, CPP_TEMPORARY_DIRECTORY)
    answers = (
        {}
        if runner_environment is None
        else optional_answers_root(runner_environment, error_type=CppEnvironmentError)
    )
    return {
        **_EXACT_CHILD_VALUES,
        "PATH": host.tool_directory.as_posix(),
        _ROOT_VARIABLE: host.rocm_root.as_posix(),
        "TMPDIR": temporary.as_posix(),
        **answers,
    }


def activate_cpp_environment(
    repository_root: Path, runner_environment: Mapping[str, str]
) -> CppCoverageEnvironment:
    """Reject caller overrides, resolve hosts, and construct the minimal closed child."""

    reject_caller_overrides(runner_environment)
    host = resolve_cpp_host(repository_root, runner_environment)
    return CppCoverageEnvironment(
        build_closed_environment(repository_root, host, runner_environment),
        host,
        {
            name: runner_environment[name]
            for name in _KOKKOS_ROOT_VARIABLES
            if name in runner_environment
        },
    )


def _first_line(argv: Sequence[str]) -> str:
    try:
        result = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            env={"LC_ALL": "C.UTF-8"},
            shell=False,
            text=True,
        )
    except OSError as error:
        raise CppToolVersionError(f"{argv[0]} cannot report its version") from error
    lines = result.stdout.splitlines()
    if result.returncode != 0 or not lines:
        raise CppToolVersionError(f"{argv[0]} did not report its version")
    return lines[0].strip()


def _version(kind: str, line: str, label: str) -> str:
    match = _TOOL_VERSION_PATTERNS[kind].fullmatch(line)
    if match is None:
        raise CppToolVersionError(f"{label} version output is not recognised: {line!r}")
    if kind == "clang":
        return f"AMD clang {match.group(1)} {match.group(2)}"
    if kind == "llvm":
        return f"AMD LLVM {match.group(1)}"
    return match.group(1)


def _hip_runtime(rocm_root: Path) -> str:
    versions = sorted(
        match.group(1)
        for item in (rocm_root / "lib").glob("libamdhip64.so.*")
        if (match := _HIP_RUNTIME.fullmatch(item.name)) is not None
    )
    if len(versions) != 1:
        raise CppToolVersionError("the HIP runtime library version is not unique")
    return versions[0]


def observe_toolchain(host: CppToolHost, tool_paths: Mapping[str, str]) -> Mapping[str, str]:
    """Observe the pinned C++ tools: clang, cmake, llvm-cov, llvm-profdata, ninja and HIP."""

    return {
        "clang": _version("clang", _first_line((tool_paths["clang"], "--version")), "clang"),
        "cmake": _version(
            "cmake", _first_line(((host.tool_directory / "cmake").as_posix(), "--version")), "cmake"
        ),
        "hip_runtime": _hip_runtime(host.rocm_root),
        "llvm_cov": _version("llvm", _first_line((tool_paths["llvm_cov"], "--version")), "cov"),
        "llvm_profdata": _version(
            "llvm", _first_line((tool_paths["llvm_profdata"], "--version")), "profdata"
        ),
        "ninja": _version(
            "ninja", _first_line(((host.tool_directory / "ninja").as_posix(), "--version")), "ninja"
        ),
    }


def pinned_toolchain(
    toolchain: Mapping[str, object],
) -> tuple[Mapping[str, str], Mapping[str, str]]:
    """Return the pinned tool paths and versions from COV-001 ``toolchain.cpp``."""

    def row(name: str) -> Mapping[str, object]:
        value = toolchain.get(name)
        if not isinstance(value, dict):
            raise CppToolVersionError(f"toolchain.cpp.{name} is absent")
        return value

    versions: dict[str, str] = {}
    for name in ("clang", "cmake", "llvm_cov", "llvm_profdata", "ninja"):
        version = row(name).get("version")
        if not isinstance(version, str) or not version:
            raise CppToolVersionError(f"toolchain.cpp.{name}.version is absent")
        versions[name] = version
    hip_runtime = row("rocm").get("hip_runtime")
    if not isinstance(hip_runtime, str) or not hip_runtime:
        raise CppToolVersionError("toolchain.cpp.rocm.hip_runtime is absent")
    versions["hip_runtime"] = hip_runtime
    paths: dict[str, str] = {}
    for name in ("clang", "llvm_cov", "llvm_profdata"):
        path = row(name).get("path")
        if not isinstance(path, str) or not path.startswith(f"{CPP_ROCM_LINK.as_posix()}/"):
            raise CppToolVersionError(f"toolchain.cpp.{name}.path is not a ROCm tool")
        paths[name] = path
    return paths, versions


def require_toolchain(host: CppToolHost, toolchain: Mapping[str, object]) -> Mapping[str, str]:
    """Observe every pinned tool and require exact equality with ``toolchain.cpp``."""

    paths, versions = pinned_toolchain(toolchain)
    observed = observe_toolchain(host, paths)
    if dict(observed) != versions:
        differing = sorted(name for name in versions if observed.get(name) != versions[name])
        raise CppToolVersionError(f"C++ tool versions differ from their pins: {differing}")
    return observed


__all__ = [
    "CPP_ENVIRONMENT_ID",
    "CPP_PATH_TOOLS",
    "CPP_REJECTED_NAMES",
    "CPP_REJECTED_PREFIXES",
    "CPP_ROCM_LINK",
    "CPP_TOOL_DIRECTORY",
    "CppCoverageEnvironment",
    "CppEnvironmentError",
    "CppSemanticOverrideError",
    "CppToolHost",
    "CppToolVersionError",
    "activate_cpp_environment",
    "attested_host",
    "authenticate_rocm_root",
    "build_closed_environment",
    "observe_toolchain",
    "pinned_toolchain",
    "reject_caller_overrides",
    "require_cpp_process_argv",
    "require_toolchain",
    "resolve_cpp_host",
    "validate_host",
]
