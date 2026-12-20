"""Concurrency lane sizing and shared-output/device resource tags for registered gates."""

from __future__ import annotations

import importlib
import os
import re
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .coverage_evidence.coverage_scope import CoverageScope
    from .gate_registry import QualityComponent

# Runtime scheduling policy, not numerical/toolchain policy:
# up to sixteen independent check commands run side by side by default, and the setting may
# only lower that number. Lanes never outnumber the available CPUs, and every child keeps the
# attested parent affinity and every registered one-thread pin, so the lane count changes
# throughput only, never a numerical result.
SIDE_BY_SIDE_SETTING = "KAMERTON_SIDE_BY_SIDE_COMMANDS"
_SIDE_BY_SIDE_COMMANDS = 16
_JULIA_QUALITY_SCRIPT = "src/julia/Kamerton/quality.jl"
# Match shared paths under build/coverage without treating scratch TMPDIR paths under
# build/coverage/tmp as shared coverage evidence.
_SHARED_COVERAGE_PATH = re.compile(
    r"(?:^|[\s'\"/=])build/coverage(?!/tmp(?:/|$|['\"\s]))(?:/|$|['\"\s])"
)


def worker_count() -> int:
    """Lanes for independent registered commands: the setting, never more than the CPUs."""
    text = os.environ.get(SIDE_BY_SIDE_SETTING, str(_SIDE_BY_SIDE_COMMANDS))
    if re.fullmatch(r"[1-9][0-9]?", text) is None or int(text) > _SIDE_BY_SIDE_COMMANDS:
        raise ValueError(
            f"{SIDE_BY_SIDE_SETTING} must be a whole number from 1 to {_SIDE_BY_SIDE_COMMANDS} "
            f"(up to {_SIDE_BY_SIDE_COMMANDS} side by side are allowed); "
            f"found {text!r}"
        )
    return min(int(text), len(os.sched_getaffinity(0)))


def _julia_uses_device(argv: Sequence[str]) -> bool:
    # The Julia build precompiles the ROCm backend in a child; the bridge's CMake build does not.
    return "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND=rocm" in argv or tuple(argv[-2:]) == (
        _JULIA_QUALITY_SCRIPT,
        "build",
    )


def gate_resources(component: str, gate: str, argv: Sequence[str]) -> frozenset[str]:
    """Identify actual shared-output and device consumers, not a second command registry."""
    resources: set[str] = set()
    if component == "hardware_limits_native" and gate != "duplication":
        resources.add("gpu")
    if component.startswith("rust_"):
        resources.add("rust-target")
    if component.startswith("dotnet_"):
        resources.add("dotnet-output")
    # Serialize only commands that genuinely read or write shared paths under build/coverage.
    if any(_SHARED_COVERAGE_PATH.search(arg) is not None for arg in argv):
        resources.add("coverage-evidence")
    if gate == "test" and (
        (component.startswith("cpp_") and any("gate-device" in arg for arg in argv))
        # Only Mojo's GPU test row runs on device; CPU gate targets are host-only.
        or (component == "python_iree" and "not rocm" not in argv)
        or (
            component == "mojo"
            and "test-mojo-cpu-gates" not in argv
            and "test-mojo-cpu-only-gates" not in argv
        )
        # The JAX test gate's second row runs the ROCm-marked tests on the device.
        or (component == "python_jax" and "JAX_PLATFORMS=rocm" in argv)
        # The Triton test gate's last row selects the ROCm-marked tests; its host row does not.
        or (component == "python_triton" and "rocm" in argv)
        or (component == "rust_burn" and any("rocm" in arg for arg in argv))
        or (component == "rust_cubecl" and ("hip" in argv or "cubecl-hip-sys" in argv))
    ):
        resources.add("gpu")
    if component == "julia" and _julia_uses_device(argv):
        resources.add("gpu")
    # The Mojo build and test gates build the formatter shim into the shared Rust build folder.
    if component == "mojo" and gate in {"build", "test"}:
        resources.add("rust-target")
    return frozenset(resources)


_TIMING_EXCLUSIVE_COVERAGE_COMMANDS = frozenset(
    {"python_harness_coverage_run", "dotnet_coverlet_optimized_json"}
)


def _timing_marker_selection(argv: Sequence[str]) -> bool | None:
    """Return True if argv selects timing, False if it excludes timing, else None."""
    for index, token in enumerate(argv[:-1]):
        if token == "-m":
            expression = argv[index + 1]
            if re.search(r"\bnot\s+timing\b", expression):
                return False
            if re.search(r"\btiming\b", expression):
                return True
    return None


def _dotnet_allocation_selection(argv: Sequence[str]) -> bool | None:
    """Return True if dotnet test selects Category=Allocation, False if !=, else None."""
    if not any(
        Path(first).name == "dotnet" and second == "test" for first, second in pairwise(argv)
    ):
        return None
    for index, token in enumerate(argv):
        if token == "--filter" and index + 1 < len(argv):
            expression = argv[index + 1]
        elif token.startswith("--filter="):
            expression = token.split("=", 1)[1]
        else:
            continue
        if expression == "Category=Allocation":
            return True
        if expression == "Category!=Allocation":
            return False
    return None


def is_timing_exclusive_gate(component: str, gate: str, argv: Sequence[str]) -> bool:
    """Timing-sensitive and process-reaping test commands must run alone without overlap."""
    if gate != "test":
        return False
    marker = _timing_marker_selection(argv)
    if marker is not None:
        return marker
    dotnet_allocation = _dotnet_allocation_selection(argv)
    if dotnet_allocation is not None:
        return dotnet_allocation
    # Unfiltered quality_tools and smoke_harness pytest selections include timing/reaping suites.
    return component in {"quality_tools", "smoke_harness"} and "pytest" in argv


def is_timing_exclusive_coverage(command: Mapping[str, object]) -> bool:
    """Coverage suites that execute timing-sensitive or process-reaping tests run exclusively."""
    return str(command.get("id", "")) in _TIMING_EXCLUSIVE_COVERAGE_COMMANDS


def reads_built_dotnet_runners(component: str, gate: str) -> bool:
    """The harness tests start the .NET runners that the dotnet build gates leave behind."""
    return component == "smoke_harness" and gate == "test"


def coverage_resources(command: Mapping[str, object]) -> frozenset[str]:
    """Identify shared-output and device consumers for registered coverage runs."""
    identifier = str(command["id"])
    resources: set[str] = set()
    if identifier.startswith("hardware_limits_"):
        resources.add("gpu")
    if identifier.startswith("python_"):
        resources.add("python-coverage-database")
    if identifier.startswith("dotnet_"):
        resources.add("dotnet-output")
    if identifier.startswith("rust_"):
        resources.update(("rust-target", "gpu"))
    if identifier.startswith("julia_"):
        resources.add("julia-coverage-output")
    if identifier in {"integrity_check_tests", "integrity_mutate_checkers", "coverage_census"}:
        resources.add("preflight")
    if identifier in {
        "python_triton_coverage_run",
        "python_iree_coverage_run",
        "cpp_coverage_test",
        "cpp_kokkos_coverage_test",
        "julia_reactant_line_coverage",
    }:
        resources.add("gpu")
    return frozenset(resources)


def language_uses_gpu(
    components: Sequence[QualityComponent],
    *,
    root: Path,
    part_id: str | None = None,
    collects_coverage: bool = False,
    coverage_scope: CoverageScope | None = None,
) -> bool:
    """Classify a language family from registered ordinary and coverage resources (fail-closed)."""
    for component in components:
        for gate_name, commands in component.gates.items():
            if any(
                "gpu" in gate_resources(component.component_id, gate_name, argv)
                for argv in commands
            ):
                return True
    if not collects_coverage or part_id is None:
        return False
    dependencies = importlib.import_module(
        "kamerton_quality.coverage_execution.coverage_execution_dependencies"
    )
    try:
        commands = (
            dependencies.registered_part_commands(root, part_id)
            if coverage_scope is None
            else dependencies.registered_part_commands(root, part_id, scope=coverage_scope)
        )
    except Exception:
        return True
    return any("gpu" in coverage_resources(command) for command in commands)
