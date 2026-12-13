# Differentiate the model graph, either from its inputs or from retained forward activations.

function Kamerton._compute_enzyme_loss_and_grad(
    backend::Kamerton.AbstractComputeBackend,
    params::Kamerton.ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    dparams, dinput =
        Kamerton.compute_zero_parameters(params), Kamerton.compute_zeros_like(input)
    _, loss = Enzyme.autodiff(
        Enzyme.ReverseWithPrimal,
        Kamerton.compute_graph_loss,
        Active,
        Const(backend),
        Duplicated(params, dparams),
        Duplicated(input, dinput),
        Const(target),
        Const(loss_kind),
        Const(rms_epsilon),
    )
    return (;
        loss = Kamerton.compute_cast_scalar(Float32, loss),
        input_gradient = dinput,
        param_gradients = dparams,
    )
end

"""Use the same saved activations and Enzyme reverse for ordinary and cached CPU BLAS steps."""
function Kamerton._compute_enzyme_loss_and_grad(
    backend::Kamerton.CpuBlasBackend,
    params::Kamerton.ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    T = Kamerton.compute_scalar_type(input)
    fwd_params, bound_weights =
        T === Core.BFloat16 ? _prepare_bound_model_weights(params, Core.BFloat16) :
        (params, nothing)
    retained =
        Kamerton.compute_graph_forward_with_cache(backend, fwd_params, input, rms_epsilon)
    return Kamerton._compute_enzyme_cached_backward(
        backend,
        params,
        retained.cache,
        target,
        loss_kind;
        weight_cache = bound_weights,
    )
end

function _compute_enzyme_stage_linear_vjp(
    backend::Kamerton.AbstractComputeBackend,
    input::AbstractMatrix,
    weight_f32::AbstractMatrix,
    cotangent_t::AbstractMatrix,
    prepared::Union{Nothing,_ComputeBoundLinearWeight} = nothing,
)
    dinput, dweight = Kamerton.compute_zeros_like(input), zero(weight_f32)
    cot_bar = Kamerton.compute_cotangent_barrier(cotangent_t)
    if prepared === nothing
        Enzyme.autodiff(
            Enzyme.Reverse,
            Kamerton.compute_linear_vjp_scalar,
            Active,
            Const(backend),
            Duplicated(input, dinput),
            Duplicated(weight_f32, dweight),
            Const(cot_bar),
        )
    else
        Enzyme.autodiff(
            Enzyme.Reverse,
            _compute_bound_linear_vjp_scalar,
            Active,
            Const(backend),
            Duplicated(input, dinput),
            Duplicated(weight_f32, dweight),
            Const(cot_bar),
            Const(prepared),
        )
    end
    return dinput, dweight
end

function _compute_stage_vjp2(fn, a, da, b, db, const_args...)
    Enzyme.autodiff(
        Enzyme.Reverse,
        fn,
        Active,
        Duplicated(a, da),
        Duplicated(b, db),
        map(Const, const_args)...,
    )
    return da, db
end

_compute_enzyme_stage_rms_norm_vjp(x, s, r, cot) = _compute_stage_vjp2(
    Kamerton._compute_rms_norm_vjp_scalar,
    x,
    Kamerton.compute_zeros_like(x),
    s,
    zero(s),
    r,
    Kamerton.compute_cotangent_barrier(cot),
)

_compute_enzyme_stage_swiglu_vjp(u, g, cot) = _compute_stage_vjp2(
    Kamerton._compute_swiglu_vjp_scalar,
    u,
    Kamerton.compute_zeros_like(u),
    g,
    Kamerton.compute_zeros_like(g),
    Kamerton.compute_cotangent_barrier(cot),
)

_compute_enzyme_cached_backward_blocks(
    ::Kamerton.AbstractComputeBackend,
    ::Tuple{},
    ::Tuple{},
    d_residual::AbstractMatrix,
    ::Val{Capture} = Val(false),
    ::Union{Nothing,Tuple} = nothing,
) where {Capture} = Capture ? (d_residual, (), (), ()) : (d_residual, ())

function _compute_enzyme_cached_backward_blocks(
    backend::Kamerton.AbstractComputeBackend,
    blocks_params::Tuple,
    blocks_cache::Tuple,
    d_residual::AbstractMatrix,
    capture::Val{Capture} = Val(false),
    blocks_q::Union{Nothing,Tuple} = nothing,
) where {Capture}
    # Differentiate blocks in reverse order (L down to 1); return grads in forward order (1 to L).
    tail = _compute_enzyme_cached_backward_blocks(
        backend,
        Base.tail(blocks_params),
        Base.tail(blocks_cache),
        d_residual,
        capture,
        blocks_q === nothing ? nothing : Base.tail(blocks_q),
    )
    d_next, tail_grads = tail[1], tail[2]
    blk_p, blk_c = first(blocks_params), first(blocks_cache)
    blk_q = blocks_q === nothing ? nothing : first(blocks_q)
    d_gated, d_down = _compute_enzyme_stage_linear_vjp(
        backend,
        blk_c.gated_activation,
        blk_p.down_weight,
        d_next,
        blk_q === nothing ? nothing : blk_q.down_weight,
    )
    d_up, d_gate = _compute_enzyme_stage_swiglu_vjp(
        blk_c.up_projection,
        blk_c.gate_projection,
        d_gated,
    )
    d_norm_up, d_up_w = _compute_enzyme_stage_linear_vjp(
        backend,
        blk_c.normalized,
        blk_p.up_weight,
        d_up,
        blk_q === nothing ? nothing : blk_q.up_weight,
    )
    d_norm_gate, d_gate_w = _compute_enzyme_stage_linear_vjp(
        backend,
        blk_c.normalized,
        blk_p.gate_weight,
        d_gate,
        blk_q === nothing ? nothing : blk_q.gate_weight,
    )
    d_stream_norm, d_scale = _compute_enzyme_stage_rms_norm_vjp(
        blk_c.residual_stream,
        blk_p.normalization_scale,
        blk_c.inverse_root_mean_square,
        Kamerton._compute_cached_residual(backend, d_norm_up, d_norm_gate),
    )
    blk_grad = Kamerton.ComputeBlockParameters(d_scale, d_up_w, d_gate_w, d_down)
    d_in, grads = Kamerton._compute_cached_residual(backend, d_next, d_stream_norm),
    (blk_grad, tail_grads...)
    return Capture ? (d_in, grads, (d_gated, tail[3]...), (d_next, tail[4]...)) :
           (d_in, grads)
end

function _compute_enzyme_output_bias_vjp(bias, d_output::AbstractMatrix)
    bias === nothing && return nothing
    db = zero(bias)
    Enzyme.autodiff(
        Enzyme.Reverse,
        Kamerton._compute_bias_vjp_scalar,
        Active,
        Duplicated(bias, db),
        Const(Kamerton.compute_cotangent_barrier(d_output)),
    )
    return db
end

function _compute_output_loss_gradient(output, target, loss_kind)
    gradient = Kamerton.compute_zeros_like(output)
    _, loss = Enzyme.autodiff(
        Enzyme.ReverseWithPrimal,
        Kamerton._compute_loss_from_output,
        Active,
        Duplicated(output, gradient),
        Const(target),
        Const(loss_kind),
    )
    return loss, _restore_output_zero_signs!(gradient, output, target, loss_kind)
end

_restore_output_zero_signs!(gradient, output, target, loss_kind) = gradient

function _restore_output_zero_signs!(
    gradient::Matrix{T},
    output::Matrix{T},
    target::Matrix{T},
    ::Val{:mse},
) where {T<:Kamerton._COMPUTE_SCALAR}
    # A zero MSE derivative has the residual's sign: 2*(output-target)/count.
    # Enzyme adds into +0, which can erase that sign. Keep its nonzero words intact.
    map!(gradient, gradient, output, target) do derivative, prediction, expected
        derivative_f32 = Kamerton.compute_cast_scalar(Float32, derivative)
        if iszero(derivative_f32)
            residual =
                Kamerton.compute_cast_scalar(Float32, prediction) -
                Kamerton.compute_cast_scalar(Float32, expected)
            return Kamerton.compute_cast_scalar(T, copysign(derivative_f32, residual))
        end
        return derivative
    end
    return gradient
end

function Kamerton._compute_enzyme_cached_backward(
    backend::Kamerton.AbstractComputeBackend,
    params::Kamerton.ComputeModelParameters,
    cache::Kamerton.ComputeActivationCache,
    target,
    loss_kind::Val;
    capture::Val{Capture} = Val(false),
    weight_cache::Union{Nothing,_ComputePreparedModelWeights} = nothing,
) where {Capture}
    length(params.blocks) == length(cache.blocks) || throw(
        Kamerton.EngineError(
            :stale_or_missing_cache,
            "activation cache block count disagrees with model parameters",
        ),
    )
    loss, d_output = _compute_output_loss_gradient(cache.output, target, loss_kind)
    fn = cache.final_normalization
    d_fn, d_out_w = _compute_enzyme_stage_linear_vjp(
        backend,
        fn.normalized,
        params.output_weight,
        d_output,
        weight_cache === nothing ? nothing : weight_cache.output_weight,
    )
    d_out_b = _compute_enzyme_output_bias_vjp(params.output_bias, d_output)
    d_final_stream, d_final_scale = _compute_enzyme_stage_rms_norm_vjp(
        fn.residual_stream,
        params.final_scale,
        fn.inverse_root_mean_square,
        d_fn,
    )
    blk_rev = _compute_enzyme_cached_backward_blocks(
        backend,
        params.blocks,
        cache.blocks,
        d_final_stream,
        capture,
        weight_cache === nothing ? nothing : weight_cache.blocks,
    )
    d_stream0, block_grads = blk_rev[1], blk_rev[2]
    d_input, d_input_w = _compute_enzyme_stage_linear_vjp(
        backend,
        cache.input,
        params.input_weight,
        d_stream0,
        weight_cache === nothing ? nothing : weight_cache.input_weight,
    )
    base = (;
        loss = Kamerton.compute_cast_scalar(Float32, loss),
        input_gradient = d_input,
        param_gradients = Kamerton.ComputeModelParameters(
            d_input_w,
            block_grads,
            d_final_scale,
            d_out_w,
            d_out_b,
        ),
    )
    Capture || return base
    return merge(
        base,
        (;
            output_gradient = d_output,
            gated_activation_gradients = blk_rev[3],
            layer_activation_gradients = (blk_rev[4]..., d_fn),
            per_sample_losses = Kamerton._compute_per_sample_losses(
                cache.output,
                target,
                loss_kind,
            ),
        ),
    )
end

Kamerton.compute_graph_backward(b::Kamerton.AbstractComputeBackend, p, x, t, k::Val, e) =
    Kamerton._compute_enzyme_loss_and_grad(b, p, x, t, k, e)

function Kamerton.compute_graph_backward_from_cache(
    b::Kamerton.AbstractComputeBackend,
    p::Kamerton.ComputeModelParameters,
    c::Kamerton.ComputeActivationCache,
    t,
    k::Val,
)
    Kamerton._require_activation_cache_finite(c)
    r = Kamerton._compute_enzyme_cached_backward(b, p, c, t, k)
    return Kamerton._compute_require_finite_backward(
        r,
        "cached backward produced a non-finite loss or gradient",
    )
end

function Kamerton.compute_graph_backward_from_cache(
    b::Kamerton.AbstractComputeBackend,
    p::Kamerton.ComputeModelParameters,
    auth::Kamerton.ComputeAuthenticatedActivationCache,
    model::Kamerton.ModelConfiguration,
    gen::Kamerton.ParameterGenerationId,
    batch::AbstractString,
    dtype::Symbol,
    t,
    k::Val;
    host_params::Union{Nothing,Kamerton.ComputeModelParameters} = nothing,
    include_aliases::Bool = auth.include_aliases,
)
    v = Kamerton.compute_validate_activation_cache(
        auth,
        model,
        gen,
        batch,
        dtype;
        params = host_params,
        include_aliases,
    )
    return Kamerton.compute_graph_backward_from_cache(
        b,
        p,
        Kamerton.compute_place_activation_cache(b, v),
        t,
        k,
    )
end
