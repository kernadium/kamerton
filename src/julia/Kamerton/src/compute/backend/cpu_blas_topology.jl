# Process-wide physical-core count and resolution basis cached via
# `Kamerton.allowed_physical_cores_with_basis` (runtime_query).
# Deliberate exception to `@NamedTuple{...}`: pinned CoverageTools 1.4.2 falls back to
# repo-root `VERSION` (`0.1.0`) and throws `Base.Meta.ParseError` on `@NamedTuple{...}`
# (guarded by `src/julia/Kamerton/test/quality_coverage_tests.jl`).
const _CpuPhysicalCoreTopology = NamedTuple{(:count, :basis),Tuple{Int,String}}
const _CPU_PHYSICAL_CORE_TOPOLOGY =
    OncePerProcess{_CpuPhysicalCoreTopology}(allowed_physical_cores_with_basis)
_CPU_PHYSICAL_CORES() = _CPU_PHYSICAL_CORE_TOPOLOGY().count
_CPU_PHYSICAL_CORES_BASIS() = _CPU_PHYSICAL_CORE_TOPOLOGY().basis
