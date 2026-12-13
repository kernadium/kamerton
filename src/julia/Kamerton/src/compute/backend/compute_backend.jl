"""
Backend contract for the generic `AbstractArray{T}` Julia compute engine.

Every device or compilation route implements five hooks on a subtype of
`AbstractComputeBackend`:
1. `backend_array(backend, host_array)` — place host data onto the route's array type
2. `backend_to_host(backend, values)` — copy route data back to a plain host `Array`
3. `backend_gemm_f32_{nt,nn,tn}(backend, left, right)` — matrix product accumulating in `Float32`
4. `backend_compile_step(backend, step_fn)` — compile a whole step (`identity` on CPU BLAS)
5. `backend_capabilities(backend)` — report active thread counts, flush policy, and matrix mechanism
"""
abstract type AbstractComputeBackend end

# These are dispatch points on the common backend contract. OpenBLAS kernels and
# the Reactant extension supply their concrete methods below or at load.
function backend_capabilities end
function backend_gemm_f32_nn end
function backend_gemm_f32_nt end
function backend_gemm_f32_nt! end
function backend_gemm_f32_tn end
function backend_gemm_f32_tn_add! end
function backend_prefers_widened_prediction_weights end

const _COMPUTE_SCALAR = Union{Float32,Core.BFloat16}

@inline function _f32_to_bf16(value::Float32)
    bits = reinterpret(UInt32, value)
    is_nan = (bits & 0x7fff_ffff) > 0x7f80_0000
    nan_bits = UInt16((bits >> 16) | 0x0040)
    rounding_bias = UInt32(0x0000_7fff) + ((bits >> 16) & UInt32(1))
    rounded_bits = UInt16((bits + rounding_bias) >> 16)
    return reinterpret(Core.BFloat16, ifelse(is_nan, nan_bits, rounded_bits))
end

@inline function _bf16_to_f32(value::Core.BFloat16)
    return reinterpret(Float32, UInt32(reinterpret(UInt16, value)) << 16)
end

compute_scalar_type(::AbstractArray{T}) where {T} = T
compute_cast_scalar(::Type{T}, value::T) where {T} = value
compute_cast_scalar(::Type{Core.BFloat16}, value::Float32) = _f32_to_bf16(value)
compute_cast_scalar(::Type{Core.BFloat16}, value::BFloat16) =
    reinterpret(Core.BFloat16, value.bits)
compute_cast_scalar(::Type{Float32}, value::Core.BFloat16) = _bf16_to_f32(value)
compute_cast_scalar(::Type{BFloat16}, value::Float32) =
    BFloat16(reinterpret(UInt16, _f32_to_bf16(value)))
compute_cast_scalar(::Type{BFloat16}, value::Core.BFloat16) =
    BFloat16(reinterpret(UInt16, value))
compute_cast_scalar(::Type{Float32}, value::BFloat16) =
    reinterpret(Float32, UInt32(value.bits) << 16)
function compute_cast_scalar(::Type{T}, value::BFloat16) where {T}
    T === BFloat16 && return value
    T === Core.BFloat16 && return reinterpret(Core.BFloat16, value.bits)
    return compute_cast_scalar(T, reinterpret(Float32, UInt32(value.bits) << 16))
end
compute_cast_scalar(::Type{T}, value) where {T} = T(value)
@inline _compute_zero_scalar(::Type{T}) where {T} = zero(T)
@inline _compute_zero_scalar(::Type{Core.BFloat16}) = reinterpret(Core.BFloat16, UInt16(0))
compute_zeros_like(values::AbstractArray{T}) where {T} = zero(values)
compute_zeros_like(values::Array{Core.BFloat16}) =
    fill(_compute_zero_scalar(Core.BFloat16), size(values))
Base.@noinline compute_cast(::Type{T}, values::AbstractArray{T}) where {T} = values
Base.@noinline compute_cast(::Type{T}, values::AbstractArray) where {T} =
    map(v -> compute_cast_scalar(T, v), values)
backend_array(::AbstractComputeBackend, values::AbstractArray) = values
backend_to_host(::AbstractComputeBackend, values::AbstractArray) = Array(values)
backend_to_host(::AbstractComputeBackend, value::Number) = value
backend_compile_step(
    ::AbstractComputeBackend,
    step_fn;
    donate::Bool = false,
    sync::Bool = true,
) = step_fn
backend_prepare_step(
    backend::AbstractComputeBackend,
    step_fn,
    sample_args...;
    donate::Bool = false,
    sync::Bool = true,
) = backend_compile_step(backend, step_fn; donate, sync)
backend_synchronize(::AbstractComputeBackend, value) = nothing
backend_execution_scope(operation::Function, ::AbstractComputeBackend) = operation()
backend_uses_prediction_workspace(::AbstractComputeBackend) = true
backend_prefers_widened_prediction_weights(::AbstractComputeBackend) = true
_compute_prediction_subnormal_status(::AbstractComputeBackend, output) = true

"""Read the launcher-recorded Julia thread-count resolution basis."""
function _julia_threads_basis(env = ENV)
    return get(env, "KAMERTON_JULIA_THREADS_BASIS", "direct_invocation")
end

"""Matrix product `left * transpose(right)` accumulating and returning `Float32`; concrete backends own every admitted operand combination."""
backend_gemm_f32_nt(
    backend::AbstractComputeBackend,
    left::AbstractMatrix,
    right::AbstractMatrix,
) = throw(MethodError(backend_gemm_f32_nt, (backend, left, right)))

"""In-place `dest .= left * transpose(right)` accumulating in `Float32`; concrete backends own every admitted operand combination."""
backend_gemm_f32_nt!(
    backend::AbstractComputeBackend,
    dest::Matrix{Float32},
    left::AbstractMatrix,
    right::AbstractMatrix,
) = throw(MethodError(backend_gemm_f32_nt!, (backend, dest, left, right)))

"""Matrix product `left * right` accumulating and returning `Float32`; concrete backends own every admitted operand combination."""
backend_gemm_f32_nn(
    backend::AbstractComputeBackend,
    left::AbstractMatrix,
    right::AbstractMatrix,
) = throw(MethodError(backend_gemm_f32_nn, (backend, left, right)))

"""Matrix product `transpose(left) * right` accumulating and returning `Float32`; concrete backends own every admitted operand combination."""
backend_gemm_f32_tn(
    backend::AbstractComputeBackend,
    left::AbstractMatrix,
    right::AbstractMatrix,
) = throw(MethodError(backend_gemm_f32_tn, (backend, left, right)))

"""In-place accumulating `dest .+= transpose(left) * right` (`beta = 1`) in `Float32`."""
backend_gemm_f32_tn_add!(
    backend::AbstractComputeBackend,
    dest::AbstractMatrix,
    left::AbstractMatrix,
    right::AbstractMatrix,
) = (dest .+= backend_gemm_f32_tn(backend, left, right); dest)

"""
Single activation precision boundary (`Float32` -> compute storage `T`).

Forward rounds to `T`. Custom autodiff rules on this boundary round incoming
activation cotangents to `T` before widening back to `Float32`, preserving
GRAPH-001 activation-gradient storage semantics without duplicating layer math.
"""
Base.@noinline function compute_activation_store(
    ::Type{T},
    values::AbstractArray,
) where {T<:_COMPUTE_SCALAR}
    return compute_cast(T, values)
end

"""
Single compute-parameter precision boundary (`Float32` master -> compute value in `Float32`).

Forward rounds master values through `T` and returns the exact `T`-quantized values
in `Float32` so downstream whole-array math runs in `Float32` while autodiff keeps
master parameter gradients in full `Float32` precision (no BF16 gradient truncation).
"""
Base.@noinline function compute_param_quantize_f32(
    ::Type{T},
    values::AbstractArray,
) where {T<:_COMPUTE_SCALAR}
    return T === Float32 ? values : compute_cast(Float32, compute_cast(T, values))
end

"""
Linear projection `input * transpose(T.(weight_f32))` accumulating in `Float32`.

Keeping `weight_f32` in `Float32` across this single hook lets custom autodiff
rules compute `dInput = backend_gemm_f32_nn(backend, T.(dY), T.(weight_f32))` and
`dWeight = backend_gemm_f32_tn(backend, T.(dY), input)` in full `Float32` without
truncating weight gradients through `BFloat16`.
"""
Base.@noinline function compute_linear_f32(
    backend::AbstractComputeBackend,
    input::AbstractMatrix,
    weight_f32::AbstractMatrix,
)
    T = compute_scalar_type(input)
    compute_weight = T === Float32 ? weight_f32 : compute_cast(T, weight_f32)
    return backend_gemm_f32_nt(backend, input, compute_weight)
end

"""Identity in forward passes; zero cotangent in reverse-mode AD."""
Base.@noinline compute_stop_gradient(values::AbstractArray) = values

"""Pin a stage-boundary cotangent against cross-stage BF16 conversion folding."""
@inline compute_cotangent_barrier(values::AbstractArray) = values

"""Squeeze a `(batch, 1)` column matrix into a dense `(batch,)` vector."""
@inline compute_squeeze_col(values::AbstractMatrix) = reshape(values, size(values, 1))

"""
Scalarized linear VJP `sum(compute_linear_f32(backend, input, weight_f32) .* Float32.(cotangent_t))`.

In `ReactantComputeBackend`, Enzyme-MLIR differentiates through `compute_linear_f32`
and MLIR dead-code elimination removes the unused forward `dot_general`.
On host CPU backends, `KamertonEnzymeExt` overrides `EnzymeRules` on this matrix-product
hook so cached backward runs only the backward GEMMs without executing a forward GEMM.
"""
Base.@noinline function compute_linear_vjp_scalar(
    backend::AbstractComputeBackend,
    input::AbstractMatrix,
    weight_f32::AbstractMatrix,
    cotangent_t::AbstractMatrix,
)
    acc = compute_linear_f32(backend, input, weight_f32)
    return sum(acc .* compute_cast(Float32, cotangent_t))
end

@inline _compute_scalar_isfinite(value) = isfinite(value)
@inline _compute_scalar_isfinite(value::Core.BFloat16) =
    (reinterpret(UInt16, value) & UInt16(0x7f80)) != UInt16(0x7f80)

_compute_array_all_finite(arr::AbstractArray) = all(_compute_scalar_isfinite, arr)

_compute_all_broadcast(f, primary::AbstractArray, args...) =
    all(Base.Broadcast.broadcasted(f, primary, args...))

"""Branch-free whole-array finiteness check valid on `Array` and `TracedRArray`."""
function compute_all_finite(arrays...)
    ok = true
    for arr in arrays
        arr === nothing && continue
        ok = ok & _compute_array_all_finite(arr)
    end
    return ok
end

"""Convert a flat row-major TensorPack payload into a column-major `(rows, cols)` matrix."""
function matrix_from_row_major(values::AbstractVector{T}, rows::Int, cols::Int) where {T}
    length(values) == rows * cols || throw(
        EngineError(:invalid_shape, "row-major payload length disagrees with matrix shape"),
    )
    return permutedims(reshape(Vector{T}(values), (cols, rows)))
end

"""Convert a column-major `(rows, cols)` matrix into a flat row-major `Vector{T}`."""
function row_major_from_matrix(matrix::AbstractMatrix{T}) where {T}
    return vec(permutedims(Array{T}(matrix)))
end

@inline function _compute_native_f32_array(dims::Tuple, values::AbstractVector{Float32})
    return length(dims) == 2 ? matrix_from_row_major(values, Int(dims[1]), Int(dims[2])) :
           Vector{Float32}(values)
end

@inline _compute_flat_f32_vector(arr::AbstractArray) =
    arr isa AbstractMatrix ? row_major_from_matrix(arr) : Vector{Float32}(arr)

"""Enzyme reverse-mode cached-activation backward kernel for generic `AbstractComputeBackend`."""
function _compute_enzyme_cached_backward end

"""Return whether the optional `KamertonEnzymeExt` package extension is currently loaded."""
_compute_enzyme_extension_loaded() =
    Base.get_extension(@__MODULE__, :KamertonEnzymeExt) !== nothing

"""
Differentiate `compute_graph_loss` with respect to `params` and `input`.

Host `AbstractComputeBackend` routes dispatch to `Enzyme.autodiff` (`KamertonEnzymeExt`);
`ReactantComputeBackend` overrides via multiple dispatch (`KamertonReactantExt`) to enforce
BF16 rounding boundaries and fail-closed finite/subnormal checks in StableHLO.
"""
compute_graph_backward(backend, args...) =
    throw(MethodError(compute_graph_backward, (backend, args...)))

"""
Differentiate from a retained `ComputeActivationCache` without rerunning forward projections.

Consumes cached intermediates through Enzyme / Enzyme-MLIR stage VJPs while preserving
GRAPH-001 BF16 rounding boundaries and fail-closed status checks.
"""
compute_graph_backward_from_cache(backend, args...) =
    throw(MethodError(compute_graph_backward_from_cache, (backend, args...)))
