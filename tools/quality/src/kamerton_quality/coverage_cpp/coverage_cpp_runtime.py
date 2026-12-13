"""Real C++ toolchain controls: the closed-environment probe and its branch-miss mutation.

The probe builds ``tools/quality/tests/fixtures/coverage/cpp-branch-miss`` with the pinned ROCm
clang++ through the attested cmake, ninja and ctest, merges its raw profile, exports it with the
pinned llvm-cov and normalizes the export with the production C++ adapter. It needs no GPU.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from ..coverage_core.coverage_floor_report import ENGINE_MINIMUM_BASIS_POINTS
from ..coverage_core.coverage_gate import passes_threshold
from ..coverage_core.coverage_source import CensusFile, CoverageCounts
from ..gate_registry import RegistryError
from . import coverage_cpp, coverage_cpp_environment

_PROBE_FIXTURE = Path("tools/quality/tests/fixtures/coverage/cpp-branch-miss")
_PROBE_FILES = ("CMakeLists.txt", "probe.cpp")
_PROBE_SOURCE = "src/probe.cpp"
_EXPECTED_BRANCH_PROBE = CoverageCounts(8, 12, 2, 4)


def _rocm_tool(name: str) -> str:
    return (coverage_cpp_environment.CPP_ROCM_LINK / "lib/llvm/bin" / name).as_posix()


class CppProbeError(RuntimeError):
    """One step of the C++ toolchain probe did not complete."""


def runner_host(repository_root: Path) -> coverage_cpp_environment.CppToolHost:
    """Attest the runner's C++ tools, or re-read those a round attested for its closed child."""

    runner_path = os.environ.get("PATH", "")
    if all(
        shutil.which(name, path=runner_path) for name in coverage_cpp_environment.CPP_PATH_TOOLS
    ):
        return coverage_cpp_environment.resolve_cpp_host(repository_root, {"PATH": runner_path})
    return coverage_cpp_environment.attested_host(repository_root)


def _run(
    argv: Sequence[str],
    directory: Path,
    child: Mapping[str, str],
    host: coverage_cpp_environment.CppToolHost,
    stdout_path: Path | None = None,
) -> None:
    process_argv = coverage_cpp_environment.require_cpp_process_argv(argv, host)
    if stdout_path is None:
        result = subprocess.run(
            process_argv, cwd=directory, env=child, check=False, capture_output=True, shell=False
        )
    else:
        with stdout_path.open("xb") as stdout:
            result = subprocess.run(
                process_argv,
                cwd=directory,
                env=child,
                check=False,
                stdout=stdout,
                stderr=subprocess.PIPE,
                shell=False,
            )
    if result.returncode != 0:
        raise CppProbeError(f"C++ probe step {argv[0]} exited {result.returncode}")


def run_probe(repository_root: Path, directory: Path) -> coverage_cpp.CppCoverageReport:
    """Configure, build, test, merge and export the fixture, then normalize its export."""

    fixture = repository_root / _PROBE_FIXTURE
    source_root = directory / "src"
    source_root.mkdir(parents=True)
    for name in _PROBE_FILES:
        (source_root / name).write_bytes((fixture / name).read_bytes())
    host = runner_host(repository_root)
    child = coverage_cpp_environment.build_closed_environment(repository_root, host)
    _run(
        (
            "cmake",
            "-S",
            "src",
            "-B",
            "build/probe",
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Debug",
            f"-DCMAKE_CXX_COMPILER={_rocm_tool('clang++')}",
            "-DCMAKE_CXX_SCAN_FOR_MODULES=OFF",
        ),
        directory,
        child,
        host,
    )
    _run(("cmake", "--build", "build/probe"), directory, child, host)
    _run(("ctest", "--test-dir", "build/probe", "--output-on-failure"), directory, child, host)
    profiles = sorted(
        item.resolve().as_posix() for item in (directory / "build/profiles").iterdir()
    )
    listing = directory / "profile-list.txt"
    listing.write_text("".join(f"{name}\n" for name in profiles), encoding="utf-8")
    merged = "merged.profdata"
    _run(
        (
            _rocm_tool("llvm-profdata"),
            "merge",
            "-sparse",
            "--input-files",
            listing.name,
            "-o",
            merged,
        ),
        directory,
        child,
        host,
    )
    export = directory / "llvm-cov.json"
    _run(
        (
            _rocm_tool("llvm-cov"),
            "export",
            "-summary-only",
            "-format=text",
            "-instr-profile",
            merged,
            "build/probe/branch_probe",
        ),
        directory,
        child,
        host,
        stdout_path=export,
    )
    content = (source_root / "probe.cpp").read_bytes()
    source = CensusFile(_PROBE_SOURCE, len(content), hashlib.sha256(content).hexdigest(), "shared")
    census = coverage_cpp.CppCoverageCensus((source,), (), (source,), ())
    try:
        document = loads_unique_json(export.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, StrictJsonError) as error:
        raise CppProbeError("the C++ probe export is not strict JSON") from error
    if not isinstance(document, dict):
        raise CppProbeError("the C++ probe export is not an object")
    return coverage_cpp.parse_llvm_report(document, census, directory)


def execute_branch_miss(repository_root: Path, directory: Path) -> str:
    """Require the measured 10/16 probe, which misses the 8,000-basis-point engine floor."""

    try:
        report = run_probe(repository_root, directory)
    except CppProbeError, coverage_cpp.CppCoverageError, OSError:
        return "NOT_REJECTED"
    missed = report.counts == _EXPECTED_BRANCH_PROBE and not passes_threshold(
        report.counts, ENGINE_MINIMUM_BASIS_POINTS
    )
    return "COV001_CPP_BRANCH_MISS" if missed else "NOT_REJECTED"


def run_clean_control(repository_root: Path) -> None:
    """Run the probe through the exact empty-base child; it must build, test and export."""

    with tempfile.TemporaryDirectory(prefix="kamerton-cpp-control-") as temporary:
        try:
            report = run_probe(repository_root, Path(temporary))
        except (CppProbeError, coverage_cpp.CppCoverageError, OSError) as error:
            raise RegistryError("C++ coverage closed-environment control failed") from error
    if report.counts != _EXPECTED_BRANCH_PROBE:
        raise RegistryError("C++ coverage closed-environment control counts differ")


__all__ = ["CppProbeError", "execute_branch_miss", "run_clean_control", "run_probe", "runner_host"]
