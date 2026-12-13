"""
Zero-temporary fused forward/residual helpers for cached CPU BLAS execution.

Every helper is written over generic `AbstractArray` (`Array`, `SubArray`, etc.) and
preserves bit-exact parity with the uncached `compute_forward.jl` definitions while
leaving `compute_graph_loss` (uncached AD) and compiled `ReactantComputeBackend`
execution paths unchanged.
"""

@inline _compute_abs2_f32(v) = abs2(compute_cast_scalar(Float32, v))

@inline function _compute_residual_store_scalar(::Type{T}, a, b) where {T<:_COMPUTE_SCALAR}
    return compute_cast_scalar(
        T,
        compute_cast_scalar(Float32, a) + compute_cast_scalar(Float32, b),
    )
end

@inline function _compute_swiglu_store_scalar(
    ::Type{T},
    up_el,
    gate_el,
) where {T<:_COMPUTE_SCALAR}
    uf = compute_cast_scalar(Float32, up_el)
    gf = compute_cast_scalar(Float32, gate_el)
    exp_neg_abs = exp(-abs(gf))
    s = ifelse(gf >= 0.0f0, inv(1.0f0 + exp_neg_abs), exp_neg_abs / (1.0f0 + exp_neg_abs))
    s_safe = ifelse(isfinite(gf), s, NaN32)
    return compute_cast_scalar(T, uf * (gf * s_safe))
end

@inline function _compute_rms_norm_store_scalar(
    ::Type{T},
    x_el,
    inv_rms::Float32,
    scale_q::Float32,
) where {T<:_COMPUTE_SCALAR}
    return compute_cast_scalar(T, (compute_cast_scalar(Float32, x_el) * inv_rms) * scale_q)
end

_compute_cached_residual(
    ::AbstractComputeBackend,
    residual_stream::AbstractMatrix,
    block_delta::AbstractMatrix,
) = compute_residual(residual_stream, block_delta)

function _compute_cached_residual(
    ::CpuBlasBackend,
    residual_stream::AbstractMatrix,
    block_delta::AbstractMatrix,
)
    T = compute_scalar_type(residual_stream)
    return _compute_residual_store_scalar.(T, residual_stream, block_delta)
end

_compute_cached_swiglu(
    ::AbstractComputeBackend,
    up_projection::AbstractMatrix,
    gate_projection::AbstractMatrix,
) = compute_swiglu(up_projection, gate_projection)

function _compute_cached_swiglu(
    ::CpuBlasBackend,
    up_projection::AbstractMatrix,
    gate_projection::AbstractMatrix,
)
    T = compute_scalar_type(up_projection)
    return _compute_swiglu_store_scalar.(T, up_projection, gate_projection)
end

_compute_cached_rms_norm_with_stats(
    ::AbstractComputeBackend,
    residual_stream::AbstractMatrix,
    scale_f32::AbstractVector,
    rms_epsilon::Float32,
) = compute_rms_norm_with_stats(residual_stream, scale_f32, rms_epsilon)

function _compute_cached_rms_norm_with_stats(
    ::CpuBlasBackend,
    residual_stream::AbstractMatrix,
    scale_f32::AbstractVector,
    rms_epsilon::Float32,
)
    T = compute_scalar_type(residual_stream)
    rows, cols = size(residual_stream)
    width = Float32(cols)
    mean_square = similar(residual_stream, Float32, rows, 1)
    sum!(_compute_abs2_f32, mean_square, residual_stream)
    mean_square ./= width
    inv_rms = inv.(sqrt.(mean_square .+ rms_epsilon))
    scale_q = reshape(compute_param_quantize_f32(T, scale_f32), 1, :)
    normalized = _compute_rms_norm_store_scalar.(T, residual_stream, inv_rms, scale_q)
    return (;
        mean_square = compute_squeeze_col(mean_square),
        inverse_root_mean_square = compute_squeeze_col(inv_rms),
        normalized,
    )
end
