"""Bounded subprocess supervision and GNU/libgomp-verified probe binary builds."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from ..jsonio import BenchmarkError
from .bounded_command import run_bounded_command

CPU_ACQUIRE_BUILD_DIR = Path("build/hardware-limits/cpu-acquire-release")
ROCM_ACQUIRE_BUILD_DIR = Path("build/hardware-limits/rocm-acquire-release")
ROCM_TOOLCHAIN_RELATIVE_PATH = Path("src/cpp/configuration/cmake/rocm_toolchain.cmake")
PROBE_BUILD_TIMEOUT_SECONDS = 1800.0
_READELF_TIMEOUT_SECONDS = 30.0
_MAX_STDERR_SNIPPET = 400
_CACHE_ENTRY_PATTERN = re.compile(r"^([A-Za-z0-9_]+):[A-Za-z]+=(.*)$")
_CMAKE_COMPILER_ID_PATTERN = re.compile(
    r'^\s*set\(\s*CMAKE_CXX_COMPILER_ID\s+"?([A-Za-z0-9_+-]+)"?\s*\)'
)
_NEEDED_LIB_PATTERN = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]")
_FORBIDDEN_OMP_LIBRARIES = ("libomp.so", "libiomp")
_SIGNAL_CANCEL_EXIT_CODES = frozenset({128 + int(signal.SIGINT), 128 + int(signal.SIGTERM)})

type DeviceTarget = Literal["cpu", "gpu"]
type CommandRunner = Callable[[Sequence[str], Path], subprocess.CompletedProcess[str]]
type CpuRuntimeVerifier = Callable[[Path, Path], str | None]


@dataclass(frozen=True, slots=True)
class ProbeBuildHooks:
    """Injectable build command runner, stop flag, and GNU/libgomp verifier hooks."""

    command_runner: CommandRunner | None = None
    gnu_cxx_compiler: Path | None = None
    cpu_runtime_verifier: CpuRuntimeVerifier | None = None
    stopped: Callable[[], bool] | None = None


@dataclass(frozen=True, slots=True)
class ProbeBuildResult:
    """Outcome of configuring, building, and verifying one native probe executable."""

    target: DeviceTarget
    status: Literal["built", "failed", "skipped", "reused", "interrupted"]
    executable: Path | None
    reason: str | None = None


def default_command_runner(argv: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run one build command under the bounded build timeout with joined descendant cleanup."""
    return run_bounded_command(argv, cwd, timeout_seconds=PROBE_BUILD_TIMEOUT_SECONDS)


def _read_cmake_cache(build_dir: Path) -> dict[str, str]:
    cache_path = build_dir / "CMakeCache.txt"
    if cache_path.is_symlink() or not cache_path.is_file():
        return {}
    entries: dict[str, str] = {}
    try:
        content = cache_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    for line in content.splitlines():
        matched = _CACHE_ENTRY_PATTERN.match(line.strip())
        if matched is not None:
            entries[matched.group(1)] = matched.group(2).strip()
    return entries


def _parse_compiler_id_file(path: Path) -> str | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in content.splitlines():
        matched = _CMAKE_COMPILER_ID_PATTERN.match(line)
        if matched is not None:
            return matched.group(1).strip()
    return None


def _read_cmake_cxx_compiler_id(
    build_dir: Path, cache: dict[str, str]
) -> tuple[str | None, str | None]:
    """Read the configure-generated C++ compiler identity from CMakeFiles/<ver>/CMakeCXXCompiler."""
    cmake_files = build_dir / "CMakeFiles"
    if cmake_files.is_symlink() or not cmake_files.is_dir():
        return None, None
    major = cache.get("CMAKE_CACHE_MAJOR_VERSION", "")
    minor = cache.get("CMAKE_CACHE_MINOR_VERSION", "")
    patch = cache.get("CMAKE_CACHE_PATCH_VERSION", "")
    if major.isdigit() and minor.isdigit() and patch.isdigit():
        active = cmake_files / f"{major}.{minor}.{patch}" / "CMakeCXXCompiler.cmake"
        compiler_id = _parse_compiler_id_file(active)
        if compiler_id is not None:
            return compiler_id, None
    candidates = sorted(cmake_files.glob("*/CMakeCXXCompiler.cmake"))
    found = {parsed for candidate in candidates if (parsed := _parse_compiler_id_file(candidate))}
    if len(found) > 1:
        return None, f"ambiguous CMakeCXXCompiler.cmake compiler IDs: {sorted(found)}"
    if len(found) == 1:
        return next(iter(found)), None
    return None, None


def _is_clang_compiler_path(raw_path: str) -> bool:
    candidate = Path(raw_path)
    if "clang" in candidate.name.casefold():
        return True
    return candidate.exists() and "clang" in candidate.resolve().name.casefold()


def resolve_gnu_cxx_compiler(explicit: Path | None = None) -> Path | None:
    """Resolve an executable GNU g++ binary (refusing Clang aliases or missing compilers)."""
    candidate = explicit
    if candidate is None:
        discovered = shutil.which("g++")
        if discovered is None:
            return None
        candidate = Path(discovered)
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        return None
    resolved = candidate.resolve(strict=True)
    if "clang" in resolved.name.casefold():
        return None
    return resolved


def _check_preexisting_cpu_cache(build_dir: Path, expected_cxx: Path) -> str | None:
    cache = _read_cmake_cache(build_dir)
    compiler_id, id_error = _read_cmake_cxx_compiler_id(build_dir, cache)
    if id_error is not None:
        return id_error
    if compiler_id is not None and compiler_id != "GNU":
        return (
            f"pre-existing CPU acquire build uses compiler {compiler_id!r}, "
            "not GNU; remove stale build dir before production CPU acquisition"
        )
    cached_cxx = cache.get("CMAKE_CXX_COMPILER")
    if cached_cxx:
        if _is_clang_compiler_path(cached_cxx):
            return (
                f"pre-existing CPU acquire cache pins Clang compiler {cached_cxx!r}; "
                "production CPU acquisition requires GNU/libgomp"
            )
        cached_path = Path(cached_cxx)
        if cached_path.exists() and cached_path.resolve() != expected_cxx:
            return (
                f"pre-existing CPU acquire cache compiler {cached_cxx!r} "
                f"differs from pinned GNU g++ {expected_cxx}"
            )
    return None


def _verify_cpu_compiler_identity(build_dir: Path) -> str | None:
    cache = _read_cmake_cache(build_dir)
    compiler_id, id_error = _read_cmake_cxx_compiler_id(build_dir, cache)
    if id_error is not None:
        return id_error
    if compiler_id != "GNU":
        return (
            f"CPU probe CMakeCXXCompiler.cmake declares CMAKE_CXX_COMPILER_ID={compiler_id!r}; "
            "production CPU acquisition requires GNU"
        )
    cached_cxx = cache.get("CMAKE_CXX_COMPILER")
    if cached_cxx and _is_clang_compiler_path(cached_cxx):
        return (
            f"CPU probe CMakeCache pins Clang compiler {cached_cxx!r}; "
            "production CPU acquisition requires GNU/libgomp"
        )
    return None


def default_verify_cpu_gnu_libgomp(build_dir: Path, binary_path: Path) -> str | None:
    """Verify the built CPU probe used GNU C++ and dynamically links libgomp (never libomp)."""
    compiler_error = _verify_cpu_compiler_identity(build_dir)
    if compiler_error is not None:
        return compiler_error
    readelf = shutil.which("readelf")
    if readelf is None:
        return "readelf is unavailable to verify CPU probe libgomp linkage"
    completed = run_bounded_command(
        (readelf, "-d", str(binary_path)),
        binary_path.parent,
        timeout_seconds=_READELF_TIMEOUT_SECONDS,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()[-_MAX_STDERR_SNIPPET:]
        return f"readelf failed inspecting CPU probe linkage: {detail}"
    needed = _NEEDED_LIB_PATTERN.findall(completed.stdout)
    if any(lib.startswith(_FORBIDDEN_OMP_LIBRARIES) for lib in needed):
        return f"CPU probe links forbidden OpenMP runtime ({needed}); GNU libgomp is required"
    if not any(lib.startswith("libgomp.so") for lib in needed):
        return f"CPU probe does not link libgomp.so (NEEDED={needed})"
    return None


def _prepare_target_build(
    root: Path,
    target: DeviceTarget,
    gnu_cxx: Path | None,
) -> tuple[tuple[str, Path, Path, tuple[str, ...]] | None, str | None]:
    if target == "cpu":
        resolved_cxx = resolve_gnu_cxx_compiler(gnu_cxx)
        if resolved_cxx is None:
            return None, "GNU g++ compiler not found for production CPU probe acquisition"
        build_dir = root / CPU_ACQUIRE_BUILD_DIR
        cache_error = _check_preexisting_cpu_cache(build_dir, resolved_cxx)
        if cache_error is not None:
            return None, cache_error
        return (
            "tools/test-harness/probes/hardware_limits/cpu",
            build_dir,
            build_dir / "cpu-roof-probe",
            (f"-DCMAKE_CXX_COMPILER={resolved_cxx}",),
        ), None
    build_dir = root / ROCM_ACQUIRE_BUILD_DIR
    return (
        "tools/test-harness/probes/hardware_limits/rocm",
        build_dir,
        build_dir / "rocm-roof-probe",
        (f"-DCMAKE_TOOLCHAIN_FILE={root / ROCM_TOOLCHAIN_RELATIVE_PATH}",),
    ), None


def _verify_built_binary(
    root: Path,
    target: DeviceTarget,
    build_dir: Path,
    binary_path: Path,
    cpu_verifier: CpuRuntimeVerifier,
) -> tuple[Path | None, str | None]:
    if binary_path.is_symlink() or not binary_path.is_file() or not os.access(binary_path, os.X_OK):
        return None, f"{target} probe executable missing or not executable: {binary_path}"
    resolved = binary_path.resolve(strict=True)
    if not resolved.is_relative_to(root):
        return None, f"{target} probe executable escaped repository root: {resolved}"
    if target == "cpu":
        runtime_error = cpu_verifier(build_dir, resolved)
        if runtime_error is not None:
            return None, runtime_error
    return resolved, None


def _build_command_interrupted(
    completed: subprocess.CompletedProcess[str], stopped: Callable[[], bool]
) -> bool:
    if stopped():
        return True
    return (
        completed.returncode in _SIGNAL_CANCEL_EXIT_CODES
        and "command cancelled" in (completed.stderr or "").casefold()
    )


def _run_build_phases(
    root: Path,
    target: DeviceTarget,
    phases: Sequence[tuple[str, tuple[str, ...]]],
    runner: CommandRunner,
    stopped: Callable[[], bool],
) -> ProbeBuildResult | None:
    for phase, command in phases:
        if stopped():
            return ProbeBuildResult(
                target=target, status="interrupted", executable=None, reason="operator_stop"
            )
        try:
            completed = runner(command, root)
        except KeyboardInterrupt:
            return ProbeBuildResult(
                target=target, status="interrupted", executable=None, reason="operator_stop"
            )
        if _build_command_interrupted(completed, stopped):
            return ProbeBuildResult(
                target=target, status="interrupted", executable=None, reason="operator_stop"
            )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()[-_MAX_STDERR_SNIPPET:]
            return ProbeBuildResult(
                target=target,
                status="failed",
                executable=None,
                reason=f"{target} probe {phase} exited {completed.returncode}: {detail}",
            )
    return None


def _build_one_probe(
    root: Path,
    target: DeviceTarget,
    parallelism: int,
    hooks: ProbeBuildHooks,
) -> ProbeBuildResult:
    stopped = hooks.stopped or (lambda: False)
    if stopped():
        return ProbeBuildResult(
            target=target, status="interrupted", executable=None, reason="operator_stop"
        )
    prepared, prep_error = _prepare_target_build(root, target, hooks.gnu_cxx_compiler)
    if prep_error is not None or prepared is None:
        return ProbeBuildResult(target=target, status="failed", executable=None, reason=prep_error)
    source_dir, build_dir, binary_path, extra_cmake = prepared
    configure_cmd = (
        "cmake",
        "-S",
        source_dir,
        "-B",
        str(build_dir),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=OFF",
        *extra_cmake,
    )
    build_cmd = ("cmake", "--build", str(build_dir), "--parallel", str(parallelism))
    runner = hooks.command_runner or default_command_runner
    phase_failure = _run_build_phases(
        root, target, (("configure", configure_cmd), ("build", build_cmd)), runner, stopped
    )
    if phase_failure is not None:
        return phase_failure
    if stopped():
        return ProbeBuildResult(
            target=target, status="interrupted", executable=None, reason="operator_stop"
        )
    verifier = hooks.cpu_runtime_verifier or default_verify_cpu_gnu_libgomp
    resolved, verify_error = _verify_built_binary(root, target, build_dir, binary_path, verifier)
    if verify_error is not None or resolved is None:
        return ProbeBuildResult(
            target=target, status="failed", executable=None, reason=verify_error
        )
    return ProbeBuildResult(target=target, status="built", executable=resolved)


def ensure_probe_binaries(
    root: Path,
    selected_devices: frozenset[DeviceTarget],
    *,
    parallelism: int = 4,
    command_runner: CommandRunner | None = None,
    hooks: ProbeBuildHooks | None = None,
) -> dict[str, ProbeBuildResult]:
    """Build only the requested native probe executables, halting immediately on operator stop."""
    if parallelism < 1:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "build_parallelism must be at least 1")
    canonical_root = root.resolve(strict=True)
    effective_hooks = hooks or ProbeBuildHooks(command_runner=command_runner)
    if hooks is not None and command_runner is not None and hooks.command_runner is None:
        effective_hooks = ProbeBuildHooks(
            command_runner=command_runner,
            gnu_cxx_compiler=hooks.gnu_cxx_compiler,
            cpu_runtime_verifier=hooks.cpu_runtime_verifier,
            stopped=hooks.stopped,
        )
    stopped = effective_hooks.stopped or (lambda: False)
    halted = False
    results: dict[str, ProbeBuildResult] = {}
    for target in cast(tuple[DeviceTarget, ...], ("cpu", "gpu")):
        if target not in selected_devices:
            results[target] = ProbeBuildResult(target=target, status="skipped", executable=None)
            continue
        if halted or stopped():
            results[target] = ProbeBuildResult(
                target=target, status="interrupted", executable=None, reason="operator_stop"
            )
            halted = True
            continue
        build_res = _build_one_probe(canonical_root, target, parallelism, effective_hooks)
        results[target] = build_res
        if build_res.status == "interrupted" or stopped():
            halted = True
    return results


__all__ = [
    "CPU_ACQUIRE_BUILD_DIR",
    "PROBE_BUILD_TIMEOUT_SECONDS",
    "ROCM_ACQUIRE_BUILD_DIR",
    "ROCM_TOOLCHAIN_RELATIVE_PATH",
    "CommandRunner",
    "CpuRuntimeVerifier",
    "DeviceTarget",
    "ProbeBuildHooks",
    "ProbeBuildResult",
    "default_command_runner",
    "default_verify_cpu_gnu_libgomp",
    "ensure_probe_binaries",
    "resolve_gnu_cxx_compiler",
    "run_bounded_command",
]
