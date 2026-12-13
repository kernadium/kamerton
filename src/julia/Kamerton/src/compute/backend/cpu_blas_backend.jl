"""
CPU BLAS backend for the generic `AbstractArray{T}` Julia compute engine.

Uses OpenBLAS `sgemm_` (FP32) and `sbgemm_` (BF16 when available, otherwise widens
BF16 inputs to FP32 and calls OpenBLAS `sgemm_` — no unmeasured scalar BF16 loop).
"""

struct CpuBlasBackend <: AbstractComputeBackend
    sbgemm_available::Bool
end

"""
Construct the CPU BLAS backend, capturing whether direct OpenBLAS `sbgemm_` is
available in the loaded BLAS library.
"""
function cpu_blas_backend()
    return CpuBlasBackend(_cpu_blas_direct_entry_available(BFloat16))
end

function Kamerton.backend_capabilities(backend::CpuBlasBackend)
    # Measured on Julia 1.13.4 with OpenBLAS 0.3.30
    # (`OpenBLAS 0.3.30  USE64BITINT DYNAMIC_ARCH NO_AFFINITY Cooperlake MAX_THREADS=512`,
    # core name `Cooperlake`): direct BF16 `sbgemm_` executes AVX-512 BF16 `vdpbf16ps`
    # instructions (`sbgemm_kernel_COOPERLAKE`) that apply hardware DAZ on BF16 subnormal
    # inputs and hardware FTZ on subnormal products to `+0.0f0` regardless of `MXCSR`
    # (`0x00001fbb`, FTZ=false, DAZ=false), while `beta = 1` FP32 accumulator additions,
    # direct FP32 `sgemm_`, widened BF16 (`CpuBlasBackend(false)`), and non-AVX-512-BF16
    # OpenBLAS kernels (`Haswell`, `SkylakeX`, `Zen`) preserve subnormals.
    mechanism =
        backend.sbgemm_available ? :pinned_sbgemm_ftz_daz_permitted :
        :pinned_sgemm_widened_bf16
    return (;
        backend_kind = :cpu_blas,
        julia_threads = Threads.nthreads(:default),
        julia_threads_basis = Kamerton._julia_threads_basis(),
        blas_threads = LinearAlgebra.BLAS.get_num_threads(),
        blas_threads_basis = _cpu_blas_threads_basis(),
        physical_cores = _CPU_PHYSICAL_CORES(),
        physical_cores_basis = _CPU_PHYSICAL_CORES_BASIS(),
        blas_kernel_set = _cpu_blas_kernel_set(),
        matrix_mechanism = mechanism,
        subnormal_flush_policy = backend.sbgemm_available ? :bf16_sbgemm_ftz_daz_permitted :
                                 :ieee_subnormal_preserved,
        beta_product_ftz_disclosure = nothing,
        blockwise_q8_supported = true,
        blockwise_q8_refusal = nothing,
        dtypes = (Core.BFloat16, Float32),
    )
end

Kamerton.backend_prefers_widened_prediction_weights(backend::CpuBlasBackend) =
    !backend.sbgemm_available

const _CPU_BLAS_GEMM_STORAGE = Union{Float32,Core.BFloat16,BFloat16}
const _CPU_BLAS_BF16_STORAGE = Union{Core.BFloat16,BFloat16}

Base.@noinline function _cpu_blas_gemm_bf16!(
    result::Matrix{Float32},
    trans_a::UInt8,
    trans_b::UInt8,
    m::Int,
    n::Int,
    k::Int,
    a::Matrix{InputStorage},
    b::Matrix{InputStorage},
    beta::Float32 = 0.0f0,
) where {InputStorage<:_CPU_BLAS_BF16_STORAGE}
    GC.@preserve a b result begin
        left = _CpuBlasOperand{BFloat16}(
            Ptr{BFloat16}(UInt(pointer(a))),
            trans_a,
            LinearAlgebra.BlasInt(size(a, 1)),
            LinearAlgebra.BlasInt(m),
            LinearAlgebra.BlasInt(k),
        )
        right = _CpuBlasOperand{BFloat16}(
            Ptr{BFloat16}(UInt(pointer(b))),
            trans_b,
            LinearAlgebra.BlasInt(size(b, 1)),
            LinearAlgebra.BlasInt(k),
            LinearAlgebra.BlasInt(n),
        )
        return _cpu_blas_gemm!(result, left, right, beta)
    end
end

function _cpu_blas_gemm_into!(
    backend::CpuBlasBackend,
    result::Matrix{Float32},
    trans_a::UInt8,
    trans_b::UInt8,
    m::Int,
    n::Int,
    k::Int,
    left::AbstractMatrix{Storage},
    right::AbstractMatrix{Storage},
    beta::Float32 = 0.0f0,
) where {Storage<:_CPU_BLAS_GEMM_STORAGE}
    size(result) == (m, n) ||
        throw(OperatorError(:invalid_shape, "matmul destination shape differs"))
    a = left isa Matrix{Storage} ? left : Matrix{Storage}(left)
    b = right isa Matrix{Storage} ? right : Matrix{Storage}(right)
    if Storage === Float32
        # Direct BLAS symbol call avoids indirect function-pointer ccalls inside Enzyme's LLVM module.
        return LinearAlgebra.BLAS.gemm!(
            Char(trans_a),
            Char(trans_b),
            1.0f0,
            a,
            b,
            beta,
            result,
        )
    end
    if backend.sbgemm_available
        _cpu_blas_gemm_bf16!(result, trans_a, trans_b, m, n, k, a, b, beta) && return result
        throw(CapabilityRefused("blas_direct_gemm_call_failed"))
    end
    # BF16 widened path executes only when !backend.sbgemm_available (matching
    # backend_capabilities' :pinned_sgemm_widened_bf16 declaration).
    a32 = Kamerton.compute_cast(Float32, a)
    b32 = Kamerton.compute_cast(Float32, b)
    return LinearAlgebra.BLAS.gemm!(
        Char(trans_a),
        Char(trans_b),
        1.0f0,
        a32,
        b32,
        beta,
        result,
    )
end

function _cpu_blas_gemm_f32(
    backend::CpuBlasBackend,
    trans_a::UInt8,
    trans_b::UInt8,
    m::Int,
    n::Int,
    k::Int,
    left::AbstractMatrix{Storage},
    right::AbstractMatrix{Storage},
) where {Storage<:_CPU_BLAS_GEMM_STORAGE}
    return _cpu_blas_gemm_into!(
        backend,
        Matrix{Float32}(undef, m, n),
        trans_a,
        trans_b,
        m,
        n,
        k,
        left,
        right,
        0.0f0,
    )
end

function Kamerton.backend_gemm_f32_nt(
    backend::CpuBlasBackend,
    left::AbstractMatrix{Storage},
    right::AbstractMatrix{Storage},
) where {Storage<:_CPU_BLAS_GEMM_STORAGE}
    m, k = size(left)
    n, k2 = size(right)
    k == k2 ||
        throw(OperatorError(:shared_dimension_mismatch, "NT matmul dimensions differ"))
    return _cpu_blas_gemm_f32(backend, UInt8('N'), UInt8('T'), m, n, k, left, right)
end

function Kamerton.backend_gemm_f32_nt!(
    ::CpuBlasBackend,
    dest::Matrix{Float32},
    left::Matrix{Float32},
    right::Matrix{Float32},
)
    m, k = size(left)
    n, k2 = size(right)
    k == k2 ||
        throw(OperatorError(:shared_dimension_mismatch, "NT matmul dimensions differ"))
    size(dest) == (m, n) ||
        throw(OperatorError(:invalid_shape, "NT matmul destination shape differs"))
    return LinearAlgebra.BLAS.gemm!('N', 'T', 1.0f0, left, right, 0.0f0, dest)
end

function Kamerton.backend_gemm_f32_nt!(
    backend::CpuBlasBackend,
    dest::Matrix{Float32},
    left::Matrix{Storage},
    right::Matrix{Storage},
) where {Storage<:_CPU_BLAS_BF16_STORAGE}
    m, k = size(left)
    n, k2 = size(right)
    k == k2 ||
        throw(OperatorError(:shared_dimension_mismatch, "NT matmul dimensions differ"))
    size(dest) == (m, n) ||
        throw(OperatorError(:invalid_shape, "NT matmul destination shape differs"))
    if backend.sbgemm_available
        _cpu_blas_gemm_bf16!(dest, UInt8('N'), UInt8('T'), m, n, k, left, right) &&
            return dest
        throw(CapabilityRefused("blas_direct_gemm_call_failed"))
    end
    a32 = Kamerton.compute_cast(Float32, left)
    b32 = Kamerton.compute_cast(Float32, right)
    return LinearAlgebra.BLAS.gemm!('N', 'T', 1.0f0, a32, b32, 0.0f0, dest)
end

function Kamerton.backend_gemm_f32_nn(
    backend::CpuBlasBackend,
    left::AbstractMatrix{Storage},
    right::AbstractMatrix{Storage},
) where {Storage<:_CPU_BLAS_GEMM_STORAGE}
    m, k = size(left)
    k2, n = size(right)
    k == k2 ||
        throw(OperatorError(:shared_dimension_mismatch, "NN matmul dimensions differ"))
    return _cpu_blas_gemm_f32(backend, UInt8('N'), UInt8('N'), m, n, k, left, right)
end

function Kamerton.backend_gemm_f32_tn(
    backend::CpuBlasBackend,
    left::AbstractMatrix{Storage},
    right::AbstractMatrix{Storage},
) where {Storage<:_CPU_BLAS_GEMM_STORAGE}
    k, m = size(left)
    k2, n = size(right)
    k == k2 ||
        throw(OperatorError(:shared_dimension_mismatch, "TN matmul dimensions differ"))
    return _cpu_blas_gemm_f32(backend, UInt8('T'), UInt8('N'), m, n, k, left, right)
end

function Kamerton.backend_gemm_f32_tn_add!(
    backend::CpuBlasBackend,
    dest::Matrix{Float32},
    left::AbstractMatrix{Storage},
    right::AbstractMatrix{Storage},
) where {Storage<:_CPU_BLAS_GEMM_STORAGE}
    k, m = size(left)
    k2, n = size(right)
    k == k2 ||
        throw(OperatorError(:shared_dimension_mismatch, "TN matmul dimensions differ"))
    return _cpu_blas_gemm_into!(
        backend,
        dest,
        UInt8('T'),
        UInt8('N'),
        m,
        n,
        k,
        left,
        right,
        1.0f0,
    )
end
