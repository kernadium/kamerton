"""
Generic `AbstractArray{T}` forward pass, loss, and Enzyme/Reactant backward entrypoints.

Every mathematical step is written once over generic `AbstractArray` with compute
element type `T <: Union{Float32, BFloat16}` (never hard-coded to BF16) and
master parameters in `Float32`.
"""

struct ComputeBlockParameters{M<:AbstractMatrix,V<:AbstractVector}
    normalization_scale::V
    up_weight::M
    gate_weight::M
    down_weight::M
end

struct ComputeModelParameters{
    M<:AbstractMatrix,
    V<:AbstractVector,
    B<:Union{Nothing,V},
    Blocks<:Tuple,
}
    input_weight::M
    blocks::Blocks
    final_scale::V
    output_weight::M
    output_bias::B
end

function _compute_model_params_all_finite(p::ComputeModelParameters)
    ok = compute_all_finite(p.input_weight, p.final_scale, p.output_weight, p.output_bias)
    for b in p.blocks
        ok =
            ok & compute_all_finite(
                b.normalization_scale,
                b.up_weight,
                b.gate_weight,
                b.down_weight,
            )
    end
    return ok
end

function _compute_require_finite_backward(
    bwd,
    message::String = "backward produced a non-finite loss or gradient",
)
    isfinite(bwd.loss) &&
    compute_all_finite(bwd.input_gradient) &&
    _compute_model_params_all_finite(bwd.param_gradients) ||
        throw(DataTypeError(:nonfinite_backward_output, message))
    return bwd
end

function _map_compute_parameters(fn, params::ComputeModelParameters)
    mapped_blocks = map(params.blocks) do blk
        ComputeBlockParameters(
            fn(blk.normalization_scale),
            fn(blk.up_weight),
            fn(blk.gate_weight),
            fn(blk.down_weight),
        )
    end
    mapped_bias = params.output_bias === nothing ? nothing : fn(params.output_bias)
    return ComputeModelParameters(
        fn(params.input_weight),
        mapped_blocks,
        fn(params.final_scale),
        fn(params.output_weight),
        mapped_bias,
    )
end

compute_zero_parameters(params::ComputeModelParameters) =
    _map_compute_parameters(zero, params)

compute_place_parameters(backend::AbstractComputeBackend, params::ComputeModelParameters) =
    _map_compute_parameters(arr -> backend_array(backend, arr), params)

compute_parameters_to_host(
    backend::AbstractComputeBackend,
    params::ComputeModelParameters,
) = _map_compute_parameters(arr -> backend_to_host(backend, arr), params)

function _compute_rms_norm_core(
    residual_stream::AbstractMatrix,
    scale_f32::AbstractVector,
    rms_epsilon::Float32,
)
    T = compute_scalar_type(residual_stream)
    xf = compute_cast(Float32, residual_stream)
    width = Float32(size(xf, 2))
    mean_square = sum(abs2, xf; dims = 2) ./ width
    inv_rms = inv.(sqrt.(mean_square .+ rms_epsilon))
    scale_q = compute_param_quantize_f32(T, scale_f32)
    normalized = (xf .* inv_rms) .* reshape(scale_q, 1, :)
    return mean_square, inv_rms, compute_activation_store(T, normalized)
end

"""GRAPH-001 RMSNorm returning `(; mean_square, inverse_root_mean_square, normalized)`."""
function compute_rms_norm_with_stats(
    residual_stream::AbstractMatrix,
    scale_f32::AbstractVector,
    rms_epsilon::Float32,
)
    mean_square, inv_rms, normalized =
        _compute_rms_norm_core(residual_stream, scale_f32, rms_epsilon)
    return (;
        mean_square = compute_squeeze_col(mean_square),
        inverse_root_mean_square = compute_squeeze_col(inv_rms),
        normalized,
    )
end

"""GRAPH-001 RMSNorm: `q = mean(x^2); r = 1/sqrt(q + eps); y = T(x * r * T(scale))`."""
function compute_rms_norm(
    residual_stream::AbstractMatrix,
    scale_f32::AbstractVector,
    rms_epsilon::Float32,
)
    _, _, normalized = _compute_rms_norm_core(residual_stream, scale_f32, rms_epsilon)
    return normalized
end

"""
Stage VJP scalar for RMSNorm consuming cached `inverse_root_mean_square` without
recomputing `sqrt`/`inv`.

`r_surrogate = r - 0.5 * r^3 * (mean_sq - stop_gradient(mean_sq))` equals exact `r`
while carrying exact `dr/dx = -r^3 * x / width` under Enzyme and Enzyme-MLIR.
"""
function _compute_rms_norm_vjp_scalar(
    x::AbstractMatrix,
    scale_f32::AbstractVector,
    inv_rms::AbstractVector,
    cot::AbstractMatrix,
)
    T, xf = compute_scalar_type(x), compute_cast(Float32, x)
    r = reshape(inv_rms, :, 1)
    q = sum(abs2, xf; dims = 2) ./ Float32(size(xf, 2))
    r_surr = r .- (0.5f0 .* (r .* r .* r)) .* (q .- compute_stop_gradient(q))
    sq = reshape(compute_param_quantize_f32(T, scale_f32), 1, :)
    return sum(((xf .* r_surr) .* sq) .* compute_cast(Float32, cot))
end

_compute_swiglu_vjp_scalar(up::AbstractMatrix, gate::AbstractMatrix, cot::AbstractMatrix) =
    sum(_compute_swiglu_f32(up, gate) .* compute_cast(Float32, cot))

_compute_bias_vjp_scalar(bias_f32::AbstractVector, cot::AbstractMatrix) = sum(
    reshape(compute_param_quantize_f32(compute_scalar_type(cot), bias_f32), 1, :) .*
    compute_cast(Float32, cot),
)

function _compute_swiglu_f32(up_projection::AbstractMatrix, gate_projection::AbstractMatrix)
    uf = compute_cast(Float32, up_projection)
    gf = compute_cast(Float32, gate_projection)
    # exp(-|g|) is always in (0, 1], preventing Inf*0 NaN in both forward and Enzyme reverse.
    exp_neg_abs = exp.(.-abs.(gf))
    sigmoid_raw = ifelse.(
        gf .>= 0.0f0,
        inv.(1.0f0 .+ exp_neg_abs),
        exp_neg_abs ./ (1.0f0 .+ exp_neg_abs),
    )
    # Analytical sigmoid surrogate `s + s*(1-s)*(g - stop_gradient(g))` preserves exact
    # primal sigmoid values while giving Enzyme / Enzyme-MLIR the division-free derivative
    # `s*(1-s)` without quotient-rule cancellation drift across XLA fusion boundaries.
    s = compute_stop_gradient(sigmoid_raw)
    g_const = compute_stop_gradient(gf)
    return uf .* (gf .* (s .+ (s .* (1.0f0 .- s)) .* (gf .- g_const)))
end

"""GRAPH-001 SwiGLU: `T(up * (gate * sigmoid(gate)))` with overflow-free sigmoid."""
function compute_swiglu(up_projection::AbstractMatrix, gate_projection::AbstractMatrix)
    T = compute_scalar_type(up_projection)
    return compute_activation_store(T, _compute_swiglu_f32(up_projection, gate_projection))
end

"""GRAPH-001 residual addition: `T(Float32(stream) + Float32(delta))`."""
function compute_residual(residual_stream::AbstractMatrix, block_delta::AbstractMatrix)
    T = compute_scalar_type(residual_stream)
    return compute_activation_store(
        T,
        compute_cast(Float32, residual_stream) .+ compute_cast(Float32, block_delta),
    )
end

"""GRAPH-001 dense projection: `T(input * transpose(T(weight)) + optional T(bias))`."""
function compute_dense(
    backend::AbstractComputeBackend,
    input::AbstractMatrix,
    weight_f32::AbstractMatrix,
    bias_f32::Union{Nothing,AbstractVector},
)
    T = compute_scalar_type(input)
    acc = compute_linear_f32(backend, input, weight_f32)
    if bias_f32 !== nothing
        bias_q = compute_param_quantize_f32(T, bias_f32)
        acc = acc .+ reshape(bias_q, 1, :)
    end
    return compute_activation_store(T, acc)
end

"""GRAPH-001 MSE loss: `sum((prediction - target)^2) / length(prediction)` in `Float32`."""
function compute_mse_loss(prediction::AbstractMatrix, target::AbstractMatrix)
    diff = compute_cast(Float32, prediction) .- compute_cast(Float32, target)
    return sum(abs2, diff) / Float32(length(diff))
end

function _compute_softmax_ce_row_losses(
    logits::AbstractMatrix,
    onehot_target::AbstractMatrix,
)
    lf = compute_cast(Float32, logits)
    target_f32 = compute_cast(Float32, onehot_target)
    row_max = maximum(lf; dims = 2)
    shifted = lf .- row_max
    exps = exp.(shifted)
    cols = size(lf, 2)
    col_ids = reshape(collect(Int32(1):Int32(cols)), 1, :)
    first_max_col = minimum(ifelse.(lf .== row_max, col_ids, Int32(cols + 1)); dims = 2)
    is_first_max = col_ids .== first_max_col
    non_max_exps = ifelse.(is_first_max, exps .- 1.0f0, exps)
    non_max_sum = sum(non_max_exps; dims = 2)
    selected = sum(lf .* target_f32; dims = 2)
    return log1p.(non_max_sum) .+ (row_max .- selected), size(lf, 1)
end

"""
GRAPH-001 Softmax cross-entropy loss in pure `Float32` with binary32 `log1p`.

Separating the first row-maximum column `k` replaces `log(sum_j exp(z_j - m))` with
`log1p(sum_{j != k} exp(z_j - m))`, avoiding near-zero `log(1 + s)` cancellation in
binary32 while preserving exact `p_j - onehot_j` gradients (including tied maxima)
through `exps .- 1.0f0` at `k` without any `Float64` widening.
"""
function compute_softmax_ce_loss(logits::AbstractMatrix, onehot_target::AbstractMatrix)
    row_loss, batch_size = _compute_softmax_ce_row_losses(logits, onehot_target)
    return sum(row_loss) / Float32(batch_size)
end

function _compute_per_sample_losses(
    prediction::AbstractMatrix,
    target::AbstractMatrix,
    ::Val{:mse},
)
    diff = compute_cast(Float32, prediction) .- compute_cast(Float32, target)
    return compute_squeeze_col(sum(abs2, diff; dims = 2) ./ Float32(size(diff, 2)))
end

_compute_per_sample_losses(
    logits::AbstractMatrix,
    onehot_target::AbstractMatrix,
    ::Val{:softmax_cross_entropy},
) = compute_squeeze_col(first(_compute_softmax_ce_row_losses(logits, onehot_target)))

struct ComputeBlockActivationCache{M<:AbstractMatrix,V<:AbstractVector}
    residual_stream::M
    mean_square::V
    inverse_root_mean_square::V
    normalized::M
    up_projection::M
    gate_projection::M
    gated_activation::M
    next_residual_stream::M
end

struct ComputeFinalNormCache{M<:AbstractMatrix,V<:AbstractVector}
    residual_stream::M
    mean_square::V
    inverse_root_mean_square::V
    normalized::M
end

struct ComputeActivationCache{M<:AbstractMatrix,V<:AbstractVector,Blocks<:Tuple}
    input::M
    input_projection::M
    blocks::Blocks
    final_normalization::ComputeFinalNormCache{M,V}
    output::M
end

@inline function _compute_block_mlp_step(
    backend::AbstractComputeBackend,
    stream::AbstractMatrix,
    normalized::AbstractMatrix,
    blk::ComputeBlockParameters,
    ::Val{RetainCache} = Val(false),
) where {RetainCache}
    up_proj = compute_dense(backend, normalized, blk.up_weight, nothing)
    gate_proj = compute_dense(backend, normalized, blk.gate_weight, nothing)
    gated =
        RetainCache ? _compute_cached_swiglu(backend, up_proj, gate_proj) :
        compute_swiglu(up_proj, gate_proj)
    delta = compute_dense(backend, gated, blk.down_weight, nothing)
    next_s =
        RetainCache ? _compute_cached_residual(backend, stream, delta) :
        compute_residual(stream, delta)
    return up_proj, gate_proj, gated, next_s
end

function _compute_forward_blocks(
    ::AbstractComputeBackend,
    stream::AbstractMatrix,
    ::Tuple{},
    ::Float32,
    ::Val,
)
    return stream, ()
end

function _compute_forward_blocks(
    backend::AbstractComputeBackend,
    stream::AbstractMatrix,
    blocks::Tuple,
    rms_epsilon::Float32,
    retain::Val{RetainCache},
) where {RetainCache}
    blk = first(blocks)
    if RetainCache
        norm = _compute_cached_rms_norm_with_stats(
            backend,
            stream,
            blk.normalization_scale,
            rms_epsilon,
        )
        up, gate, gated, next_s =
            _compute_block_mlp_step(backend, stream, norm.normalized, blk, Val(true))
        entry = ComputeBlockActivationCache(
            stream,
            norm.mean_square,
            norm.inverse_root_mean_square,
            norm.normalized,
            up,
            gate,
            gated,
            next_s,
        )
    else
        normalized = compute_rms_norm(stream, blk.normalization_scale, rms_epsilon)
        _, gate, _, next_s = _compute_block_mlp_step(backend, stream, normalized, blk)
        entry = (; normalized, gate_projection = gate, next_residual_stream = next_s)
    end
    final_stream, rest =
        _compute_forward_blocks(backend, next_s, Base.tail(blocks), rms_epsilon, retain)
    return final_stream, (entry, rest...)
end

"""Evaluate the complete GRAPH-001 forward pass over generic `AbstractArray{T}`."""
function compute_graph_forward(
    backend::AbstractComputeBackend,
    params::ComputeModelParameters,
    input::AbstractMatrix,
    rms_epsilon::Float32,
)
    stream0 = compute_dense(backend, input, params.input_weight, nothing)
    final_stream, block_outputs =
        _compute_forward_blocks(backend, stream0, params.blocks, rms_epsilon, Val(false))
    final_norm = compute_rms_norm(final_stream, params.final_scale, rms_epsilon)
    output = compute_dense(backend, final_norm, params.output_weight, params.output_bias)
    return (; output, final_normalization = final_norm, block_outputs)
end

"""
Evaluate GRAPH-001 forward over generic `AbstractArray{T}` and retain every activation
intermediate needed for `dump-activations` and `compute_graph_backward_from_cache`.
"""
function compute_graph_forward_with_cache(
    backend::AbstractComputeBackend,
    params::ComputeModelParameters,
    input::AbstractMatrix,
    rms_epsilon::Float32,
)
    stream0 = compute_dense(backend, input, params.input_weight, nothing)
    final_stream, cached_blocks =
        _compute_forward_blocks(backend, stream0, params.blocks, rms_epsilon, Val(true))
    final_norm = _compute_cached_rms_norm_with_stats(
        backend,
        final_stream,
        params.final_scale,
        rms_epsilon,
    )
    output = compute_dense(
        backend,
        final_norm.normalized,
        params.output_weight,
        params.output_bias,
    )
    final_cache = ComputeFinalNormCache(
        final_stream,
        final_norm.mean_square,
        final_norm.inverse_root_mean_square,
        final_norm.normalized,
    )
    cache = ComputeActivationCache(input, stream0, cached_blocks, final_cache, output)
    block_outputs = map(
        blk -> (;
            normalized = blk.normalized,
            gate_projection = blk.gate_projection,
            next_residual_stream = blk.next_residual_stream,
        ),
        cached_blocks,
    )
    return (; output, final_normalization = final_norm.normalized, block_outputs, cache)
end

function compute_graph_forward_with_cache(
    backend::AbstractComputeBackend,
    params::ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    fwd = compute_graph_forward_with_cache(backend, params, input, rms_epsilon)
    loss = _compute_loss_from_output(fwd.output, target, loss_kind)
    return (; fwd.output, fwd.final_normalization, fwd.block_outputs, fwd.cache, loss)
end

function _compute_forward_loss_kernel(
    backend,
    params,
    input,
    target,
    loss_kind,
    rms_epsilon,
)
    output, finite_ok, subnormal_ok =
        _compute_prediction_kernel(backend, params, input, rms_epsilon)
    loss = _compute_loss_from_output(output, target, loss_kind)
    return output,
    fill(loss),
    finite_ok & _compute_model_params_all_finite(params) & compute_all_finite(target) &
    isfinite(loss),
    subnormal_ok
end

_compute_loss_from_output(output::AbstractMatrix, target, ::Val{:mse}) =
    compute_mse_loss(output, target)

_compute_loss_from_output(
    output::AbstractMatrix,
    onehot_target::AbstractMatrix,
    ::Val{:softmax_cross_entropy},
) = compute_softmax_ce_loss(output, onehot_target)

"""Evaluate the complete GRAPH-001 forward pass + scalar `Float32` loss."""
function compute_graph_loss(
    backend::AbstractComputeBackend,
    params::ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    fwd = compute_graph_forward(backend, params, input, rms_epsilon)
    return _compute_loss_from_output(fwd.output, target, loss_kind)
end

"""Enzyme reverse-mode loss-and-gradient kernel for generic `AbstractComputeBackend`."""
_compute_enzyme_loss_and_grad(
    backend,
    params::ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
) = throw(
    MethodError(
        _compute_enzyme_loss_and_grad,
        (backend, params, input, target, loss_kind, rms_epsilon),
    ),
)

"""
Traced/whole-step loss-and-gradient hook returning
`(loss, input_gradient, param_gradients, finite_ok, subnormal_ok)` with no host read.
"""
function _compute_traced_loss_and_grad(
    backend::AbstractComputeBackend,
    params::ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    raw = _compute_enzyme_loss_and_grad(
        backend,
        params,
        input,
        target,
        loss_kind,
        rms_epsilon,
    )
    finite_ok =
        isfinite(raw.loss) & compute_all_finite(raw.input_gradient) &
        _compute_model_params_all_finite(raw.param_gradients)
    return raw.loss, raw.input_gradient, raw.param_gradients, finite_ok, true
end
