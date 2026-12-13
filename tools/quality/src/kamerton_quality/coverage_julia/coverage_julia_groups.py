"""Assign engine-owned Julia files to source floors, independently of the executing device."""

from pathlib import PurePosixPath

from ..coverage_core.coverage_source import CoverageSourceError

CPU_GROUP = "julia:cpu"
GPU_GROUP = "julia:gpu"
ENGINE_GROUPS = (CPU_GROUP, GPU_GROUP)
SHARED_PACKAGE = "julia_shared:Kamerton"
REQUIRED_COMPONENTS = (*ENGINE_GROUPS, SHARED_PACKAGE)

_PACKAGE = PurePosixPath("src/julia/Kamerton")
# The public entry opens the OpenBLAS executor itself and delegates Reactant to its own file.
_CPU_FILES = frozenset(
    {
        "bin/cpu_blas_import.jl",
        "bin/julia.jl",
        "ext/KamertonEnzymeExt.jl",
        "ext/compute/enzyme_cpu_rules.jl",
        "ext/compute/enzyme_cpu_vjp_helpers.jl",
        "ext/compute/enzyme_graph_backward.jl",
        "ext/runner/enzyme_cpu_cache.jl",
        "ext/runner/enzyme_cpu_selftest.jl",
        "ext/runner/enzyme_cpu_training.jl",
    }
)
_REACTANT_FILES = frozenset(
    {
        "bin/reactant.jl",
        "bin/reactant_import.jl",
        "deps/reactant_hip_target/target.cpp",
        "ext/KamertonReactantExt.jl",
        "src/reactant_backend.jl",
        "src/runner/capabilities/runner_capabilities_reactant.jl",
    }
)
_REACTANT_PREFIXES = (
    "ext/compute/reactant_",
    "ext/runner/reactant_",
    "ext/runtime/reactant_",
    "src/runner/reactant/",
)


def engine_source_group(relative: str) -> str:
    """Shared files are classified by their package before this engine-only boundary."""
    source = PurePosixPath(relative)
    if source.is_relative_to(_PACKAGE):
        local = source.relative_to(_PACKAGE).as_posix()
        if local in _CPU_FILES:
            return CPU_GROUP
        if local in _REACTANT_FILES or local.startswith(_REACTANT_PREFIXES):
            return GPU_GROUP
    raise CoverageSourceError(f"Julia engine source has no CPU or GPU coverage group: {relative}")
