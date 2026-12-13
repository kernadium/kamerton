"""Generic AbstractArray scalar and stage reverse helpers for CPU Enzyme VJP rules."""

@inline function _compute_acc_scalar(dst_el::Core.BFloat16, src_f32::Float32)
    s = Kamerton.compute_cast_scalar(Core.BFloat16, src_f32)
    return Kamerton.compute_cast_scalar(
        Core.BFloat16,
        Kamerton.compute_cast_scalar(Float32, dst_el) +
        Kamerton.compute_cast_scalar(Float32, s),
    )
end

@inline _compute_acc_scalar(dst_el::Float32, src_f32::Float32) = dst_el + src_f32

@inline function _compute_accumulate_tangent!(
    dst::AbstractArray{T},
    src::AbstractArray,
) where {T}
    dst .= _compute_acc_scalar.(dst, Kamerton.compute_cast_scalar.(Float32, src))
    return nothing
end

@inline function _compute_param_quantize_scalar(::Type{T}, value) where {T}
    v_f32 = Kamerton.compute_cast_scalar(Float32, value)
    T === Float32 && return v_f32
    return Kamerton.compute_cast_scalar(
        Float32,
        Kamerton.compute_cast_scalar(Core.BFloat16, v_f32),
    )
end

@inline function _compute_swiglu_sigmoid(gf::Float32)
    e = exp(-abs(gf))
    return ifelse(gf >= 0.0f0, inv(1.0f0 + e), e / (1.0f0 + e))
end

@inline function _compute_swiglu_du_acc(du_el, g_el, c_el, dret::Float32)
    gf = Kamerton.compute_cast_scalar(Float32, g_el)
    cf = Kamerton.compute_cast_scalar(Float32, c_el)
    dy = dret === 1.0f0 ? cf : cf * dret
    return _compute_acc_scalar(du_el, dy * (gf * _compute_swiglu_sigmoid(gf)))
end

@inline function _compute_swiglu_dg_acc(dg_el, u_el, g_el, c_el, dret::Float32)
    uf = Kamerton.compute_cast_scalar(Float32, u_el)
    gf = Kamerton.compute_cast_scalar(Float32, g_el)
    cf = Kamerton.compute_cast_scalar(Float32, c_el)
    dy = dret === 1.0f0 ? cf : cf * dret
    s = _compute_swiglu_sigmoid(gf)
    d_inner = dy * uf
    return _compute_acc_scalar(dg_el, (d_inner * s) + ((d_inner * gf) * (s * (1.0f0 - s))))
end

function _compute_swiglu_reverse_both!(
    du::AbstractMatrix,
    dg::AbstractMatrix,
    u::AbstractMatrix,
    g::AbstractMatrix,
    c::AbstractMatrix,
    dret::Float32,
)
    for idx in eachindex(du, dg, u, g, c)
        @inbounds begin
            uf = Kamerton.compute_cast_scalar(Float32, u[idx])
            gf = Kamerton.compute_cast_scalar(Float32, g[idx])
            cf = Kamerton.compute_cast_scalar(Float32, c[idx])
            dy = dret === 1.0f0 ? cf : cf * dret
            s = _compute_swiglu_sigmoid(gf)
            d_inner = dy * uf
            du[idx] = _compute_acc_scalar(du[idx], dy * (gf * s))
            dg[idx] = _compute_acc_scalar(
                dg[idx],
                (d_inner * s) + ((d_inner * gf) * (s * (1.0f0 - s))),
            )
        end
    end
    return nothing
end

function _compute_rms_norm_check_axes(
    x_val::AbstractMatrix,
    scale_val::AbstractVector,
    inv_rms::AbstractVector,
    cot::AbstractMatrix,
)
    rows, cols = axes(x_val)
    axes(cot) == (rows, cols) ||
        throw(DimensionMismatch("cotangent axes differ from RMSNorm input"))
    axes(inv_rms, 1) == rows ||
        throw(DimensionMismatch("inv_rms axes differ from RMSNorm input rows"))
    axes(scale_val, 1) == cols ||
        throw(DimensionMismatch("scale axes differ from RMSNorm input cols"))
    return rows, cols
end

function _compute_pairwise_sum(f::F, lo::Int, hi::Int) where {F}
    n = hi - lo + 1
    if n <= 64
        acc = 0.0f0
        for k = lo:hi
            acc += f(k)
        end
        return acc
    end
    mid = lo + (n >>> 1) - 1
    return _compute_pairwise_sum(f, lo, mid) + _compute_pairwise_sum(f, mid + 1, hi)
end

function _compute_rms_norm_reverse_pass1!(
    row_dot::Union{Nothing,AbstractVector{Float32}},
    dscale::Union{Nothing,AbstractVector},
    x::AbstractMatrix,
    scale::AbstractVector,
    inv_rms::AbstractVector,
    cot::AbstractMatrix,
    dret::Float32,
    rows,
    cols,
)
    T = Kamerton.compute_scalar_type(x)
    r_lo, r_hi = first(rows), last(rows)
    for j in cols
        @inbounds sq = _compute_param_quantize_scalar(T, scale[j])
        if dscale !== nothing
            d_scale_j = _compute_pairwise_sum(r_lo, r_hi) do i
                @inbounds begin
                    xf = Kamerton.compute_cast_scalar(Float32, x[i, j])
                    cf = Kamerton.compute_cast_scalar(Float32, cot[i, j])
                    dy = dret === 1.0f0 ? cf : cf * dret
                    r = Kamerton.compute_cast_scalar(Float32, inv_rms[i])
                    (xf * r) * dy
                end
            end
            @inbounds dscale[j] += d_scale_j
        end
        if row_dot !== nothing
            for i in rows
                @inbounds begin
                    xf = Kamerton.compute_cast_scalar(Float32, x[i, j])
                    cf = Kamerton.compute_cast_scalar(Float32, cot[i, j])
                    dy = dret === 1.0f0 ? cf : cf * dret
                    row_dot[i] += (dy * sq) * xf
                end
            end
        end
    end
    return nothing
end

function _compute_rms_norm_reverse_dx!(
    dx::AbstractMatrix,
    x::AbstractMatrix,
    scale::AbstractVector,
    inv_rms::AbstractVector,
    cot::AbstractMatrix,
    row_dot::AbstractVector{Float32},
    dret::Float32,
    rows,
    cols,
)
    T = Kamerton.compute_scalar_type(x)
    width = Float32(length(cols))
    for i in rows
        @inbounds begin
            r = Kamerton.compute_cast_scalar(Float32, inv_rms[i])
            row_dot[i] = (-(0.5f0 * (r * r * r)) * row_dot[i]) / width
        end
    end
    for j in cols
        @inbounds sq = _compute_param_quantize_scalar(T, scale[j])
        for i in rows
            @inbounds begin
                xf = Kamerton.compute_cast_scalar(Float32, x[i, j])
                cf = Kamerton.compute_cast_scalar(Float32, cot[i, j])
                dy = dret === 1.0f0 ? cf : cf * dret
                r = Kamerton.compute_cast_scalar(Float32, inv_rms[i])
                dx_f32 = ((dy * sq) * r) + (2.0f0 * xf) * row_dot[i]
                dx[i, j] = _compute_acc_scalar(dx[i, j], dx_f32)
            end
        end
    end
    return nothing
end

struct _ComputeBoundLinearWeight{M<:AbstractMatrix,Q<:AbstractMatrix}
    master::M
    quantized::Q
    function _ComputeBoundLinearWeight(
        master::M,
        ::Type{T},
    ) where {M<:AbstractMatrix,T<:Kamerton._COMPUTE_SCALAR}
        quantized = Kamerton.compute_cast(T, master)
        return new{M,typeof(quantized)}(master, quantized)
    end
end

struct _ComputePreparedBlockWeights{
    U<:_ComputeBoundLinearWeight,
    G<:_ComputeBoundLinearWeight,
    D<:_ComputeBoundLinearWeight,
}
    up_weight::U
    gate_weight::G
    down_weight::D
end

struct _ComputePreparedModelWeights{
    I<:_ComputeBoundLinearWeight,
    B<:Tuple,
    O<:_ComputeBoundLinearWeight,
}
    input_weight::I
    blocks::B
    output_weight::O
end

function _require_bound_linear_weight(
    weight_f32::AbstractMatrix,
    prepared::_ComputeBoundLinearWeight,
    ::Type{T},
) where {T<:Kamerton._COMPUTE_SCALAR}
    prepared.master === weight_f32 || throw(
        ArgumentError(
            "prepared quantized weight is bound to a different master weight matrix",
        ),
    )
    w_t = prepared.quantized
    (Kamerton.compute_scalar_type(w_t) === T && axes(w_t) == axes(weight_f32)) ||
        throw(DimensionMismatch("prepared quantized weight shape or scalar type disagrees"))
    return w_t
end

function _prepare_bound_block_weights(
    blk::Kamerton.ComputeBlockParameters,
    ::Type{T},
) where {T<:Kamerton._COMPUTE_SCALAR}
    up_w = _ComputeBoundLinearWeight(blk.up_weight, T)
    gate_w = _ComputeBoundLinearWeight(blk.gate_weight, T)
    down_w = _ComputeBoundLinearWeight(blk.down_weight, T)
    fwd_blk = Kamerton.ComputeBlockParameters(
        blk.normalization_scale,
        up_w.quantized,
        gate_w.quantized,
        down_w.quantized,
    )
    return fwd_blk, _ComputePreparedBlockWeights(up_w, gate_w, down_w)
end

_prepare_bound_blocks(::Tuple{}, ::Type{T}) where {T<:Kamerton._COMPUTE_SCALAR} = (), ()

function _prepare_bound_blocks(blocks::Tuple, ::Type{T}) where {T<:Kamerton._COMPUTE_SCALAR}
    fwd_head, bound_head = _prepare_bound_block_weights(first(blocks), T)
    fwd_tail, bound_tail = _prepare_bound_blocks(Base.tail(blocks), T)
    return (fwd_head, fwd_tail...), (bound_head, bound_tail...)
end

function _prepare_bound_model_weights(
    params::Kamerton.ComputeModelParameters,
    ::Type{T},
) where {T<:Kamerton._COMPUTE_SCALAR}
    input_w = _ComputeBoundLinearWeight(params.input_weight, T)
    fwd_blocks, bound_blocks = _prepare_bound_blocks(params.blocks, T)
    output_w = _ComputeBoundLinearWeight(params.output_weight, T)
    fwd_params = Kamerton.ComputeModelParameters(
        input_w.quantized,
        fwd_blocks,
        params.final_scale,
        output_w.quantized,
        params.output_bias,
    )
    return fwd_params, _ComputePreparedModelWeights(input_w, bound_blocks, output_w)
end
