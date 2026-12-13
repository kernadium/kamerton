"""One borrowed unit-stride operand, including its native BLAS orientation."""
struct _CpuBlasOperand{Storage}
    data::Ptr{Storage}
    transpose::UInt8
    leading_dimension::LinearAlgebra.BlasInt
    rows::LinearAlgebra.BlasInt
    columns::LinearAlgebra.BlasInt
end

"""
The installed direct BLAS entry for the stored input type, or `C_NULL` when it is absent.

`sgemm_` takes FP32 inputs and `sbgemm_` stored BF16 inputs; both accumulate and store FP32.
The integer interface follows the loaded BLAS (compile_target: 8-byte `BlasInt` is ILP64).
"""
function _cpu_blas_direct_entry(::Type{Storage}) where {Storage<:Union{Float32,BFloat16}}
    symbol = Storage === Float32 ? "sgemm_" : "sbgemm_"
    interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64
    return LinearAlgebra.BLAS.lbt_get_forward(symbol, interface)
end

"""Report whether the installed BLAS has the direct entry for the stored input type."""
function _cpu_blas_direct_entry_available(
    ::Type{Storage},
) where {Storage<:Union{Float32,BFloat16}}
    return _cpu_blas_direct_entry(Storage) != C_NULL
end

Base.@noinline function _cpu_blas_direct_entry_address(
    ::Type{Storage},
)::UInt where {Storage<:Union{Float32,BFloat16}}
    return UInt(_cpu_blas_direct_entry(Storage))
end

"""Invoke only a direct entry point over the stored input element representation."""
# Resolve the symbol address as a UInt across a noinline boundary so Enzyme's LLVM
# SimpleGVN pass never inspects a pointer-returning call as an indirect callee operand.
Base.@noinline function _cpu_blas_gemm!(
    result::Matrix{Float32},
    left::_CpuBlasOperand{Storage},
    right::_CpuBlasOperand{Storage},
    beta::Float32 = 0.0f0,
) where {Storage<:Union{Float32,BFloat16}}
    entry_address = _cpu_blas_direct_entry_address(Storage)
    entry_address == UInt(0) && return false
    # One raw ABI adapter serves FP32 and direct BF16; LinearAlgebra has no sbgemm! API.
    # Thread count: _cpu_blas_use_available_cpus! (shipped launcher) or a command's pin.
    # Same Fortran ABI as the pinned LinearAlgebra.gemm!: sbgemm only replaces
    # the two input pointer element types, retaining binary32 alpha/beta/output.
    # beta = 0 overwrites every element unconditionally; beta = 1 accumulates in place.
    ccall(
        Ptr{Cvoid}(entry_address),
        Cvoid,
        (
            Ref{UInt8},
            Ref{UInt8},
            Ref{LinearAlgebra.BlasInt},
            Ref{LinearAlgebra.BlasInt},
            Ref{LinearAlgebra.BlasInt},
            Ref{Float32},
            Ptr{Storage},
            Ref{LinearAlgebra.BlasInt},
            Ptr{Storage},
            Ref{LinearAlgebra.BlasInt},
            Ref{Float32},
            Ptr{Float32},
            Ref{LinearAlgebra.BlasInt},
            Clong,
            Clong,
        ),
        left.transpose,
        right.transpose,
        left.rows,
        right.columns,
        left.columns,
        1.0f0,
        left.data,
        left.leading_dimension,
        right.data,
        right.leading_dimension,
        beta,
        result,
        size(result, 1),
        1,
        1,
    )
    return true
end

const _CPU_BLAS_THREADS_BASIS_STATE = Ref{Union{Nothing,String}}(nothing)

function _cpu_blas_topology_basis(cores::Int, topology_basis::String)
    return cores < 2 ? "floor_2_$(topology_basis)" : topology_basis
end

"""
Run OpenBLAS on every physical core this process may use, but never on one thread.

The affinity mask sets the count (`Kamerton.allowed_physical_cores_with_basis`), so a
caller's CPU pinning still decides. Output bytes repeat exactly for the same machine,
thread count and OpenBLAS kernel set, while some kernel sets change bytes across thread
counts (Haswell kernels change 81 of 90 test products between two and eight threads;
Cooperlake kernels change none), so capability evidence records both the count and the
kernel set. Only the shipped launcher calls this; registered test and check commands keep
OPENBLAS_NUM_THREADS=1.
"""
function _cpu_blas_use_available_cpus!()
    # Floor of 2 even when only one CPU is allowed: OpenBLAS's single-thread driver groups
    # a long shared-dimension tail differently from its threaded driver, and two threads on
    # one CPU are slow yet keep output bytes independent of a single-CPU limit. Measured on
    # network 2 forward (Cooperlake, 16 physical cores / 32 hardware threads, dry-run):
    # batch 1 ran 364 / 395 / 446 ms and batch 1,024 ran 4,007 / 6,027 / 6,990 ms at
    # 2 / 16 / 32 threads with identical output bytes; hyperthreads slowed shared caches.
    topology = _CPU_PHYSICAL_CORE_TOPOLOGY()
    LinearAlgebra.BLAS.set_num_threads(max(2, topology.count))
    _CPU_BLAS_THREADS_BASIS_STATE[] =
        _cpu_blas_topology_basis(topology.count, topology.basis)
    return nothing
end

"""Resolution basis for the active OpenBLAS thread count (topology/floor or runtime pin)."""
function _cpu_blas_threads_basis()
    configured_basis = _CPU_BLAS_THREADS_BASIS_STATE[]
    if configured_basis !== nothing &&
       LinearAlgebra.BLAS.get_num_threads() == max(2, _CPU_PHYSICAL_CORES())
        return configured_basis
    end
    return "runtime_pin"
end

"""
The kernel set OpenBLAS selected for this process, its "core name" (runtime_query).

OpenBLAS picks its kernels for the running CPU, or as `OPENBLAS_CORETYPE` forces, and output
bytes depend on that choice. A loaded BLAS without OpenBLAS's core-name query reports
"unreported" rather than a guess.
"""
function _cpu_blas_kernel_set()
    interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64
    for library in LinearAlgebra.BLAS.lbt_get_config().loaded_libs
        library.interface === interface || continue
        core_name_query = Base.Libc.Libdl.dlsym(
            library.handle,
            Symbol("openblas_get_corename", library.suffix);
            throw_error = false,
        )
        core_name_query === nothing ||
            return unsafe_string(ccall(core_name_query, Cstring, ()))
    end
    return "unreported"
end
