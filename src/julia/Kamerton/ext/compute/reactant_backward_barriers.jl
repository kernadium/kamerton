"""
Fail-closed single-compile backward execution and subnormal preservation probes for
`ReactantComputeBackend`.

Compiled once through `Kamerton.backend_compile_step` with pre-inline
`Reactant.Compiler.enzyme_pass` and `xla_allow_excess_precision = false`, preserving
`NUMERICS-001` BF16 rounding boundaries across both forward and backward passes while
verifying finite loss/gradients and live subnormal semantics before returning outputs.
"""

function _traced_reactant_subnormal_ops(
    ::Type{Storage},
    values,
) where {Storage<:Union{Float32,Core.BFloat16}}
    sample = Reactant.Ops.reshape(values, length(values))[1:1]
    wide = Reactant.TracedRNumber{Float64}.(sample)
    # Optimization barriers prevent XLA from constant-folding the witness away so the
    # executed hardware/backend subnormal behavior is actually observed across conversion,
    # elementwise arithmetic, and dot_general matrix multiplication.
    sub_storage = only(
        Reactant.Ops.optimization_barrier(
            Reactant.TracedRNumber{Storage}.(
                (wide .- wide .+ 1.1754943508222875e-38) .* 0.5,
            ),
        ),
    )
    sub_f32 =
        Storage === Float32 ? sub_storage : Reactant.TracedRNumber{Float32}.(sub_storage)
    half_f32 = only(
        Reactant.Ops.optimization_barrier(
            Reactant.TracedRNumber{Float32}.(wide .- wide .+ 0.5),
        ),
    )
    # 16x16 crosses XLA's GEMM rewrite threshold (> 100 elements); scale 2^-5 makes every
    # product 2^-132 and the 16-term dot 16 * 2^-132 = 2^-128 (subnormal in FP32 and BF16).
    gemm_scale_f32 = only(
        Reactant.Ops.optimization_barrier(
            Reactant.TracedRNumber{Float32}.(wide .- wide .+ 0.03125),
        ),
    )
    elem_add = Reactant.TracedRNumber{Storage}.(sub_f32 .+ sub_f32)
    elem_mul = Reactant.TracedRNumber{Storage}.(sub_f32 .* half_f32)
    dot_out = Reactant.Ops.dot_general(
        repeat(Reactant.Ops.reshape(sub_f32, 1, 1), 16, 16),
        repeat(Reactant.Ops.reshape(gemm_scale_f32, 1, 1), 16, 16);
        contracting_dimensions = ([2], [1]),
        algorithm = Reactant.DotGeneralAlgorithmPreset.F32_F32_F32,
    )
    dot_stored = Reactant.TracedRNumber{Storage}.(dot_out)
    zero_val = Kamerton.compute_cast_scalar(Storage, 0.0f0)
    return (
        all(sub_storage .!= zero_val),
        all(elem_add .!= zero_val),
        all(elem_mul .!= zero_val),
        all(dot_stored .!= zero_val),
    )
end

function _reactant_compute_subnormal_status(::Type{Storage}, values) where {Storage}
    _REACTANT_SUBNORMAL_PROBE_REQUIRED[] || return Reactant.Ops.constant(true)
    isempty(values) && return Reactant.Ops.constant(true)
    conv_ok, add_ok, mul_ok, dot_ok = _traced_reactant_subnormal_ops(Storage, values)
    return conv_ok & add_ok & mul_ok & dot_ok
end

Kamerton._compute_prediction_subnormal_status(
    ::ReactantComputeBackend,
    output::Reactant.TracedRArray,
) = _reactant_compute_subnormal_status(Kamerton.compute_scalar_type(output), output)

"""Probe conversion, elementwise add/mul, and dot_general subnormal preservation on `backend`."""
function _reactant_subnormal_probe(backend::ReactantComputeBackend)
    seed_f32 = Kamerton.backend_array(backend, Float32[1.0f0])
    seed_bf16 = Kamerton.backend_array(
        backend,
        Core.BFloat16[Kamerton.compute_cast_scalar(Core.BFloat16, 1.0f0)],
    )
    probe_f32 = Kamerton.backend_compile_step(
        backend,
        x -> _traced_reactant_subnormal_ops(Float32, x),
    )
    probe_bf16 = Kamerton.backend_compile_step(
        backend,
        x -> _traced_reactant_subnormal_ops(Core.BFloat16, x),
    )
    f32_flags = map(v -> Bool(Reactant.to_number(v)), probe_f32(seed_f32))
    bf16_flags = map(v -> Bool(Reactant.to_number(v)), probe_bf16(seed_bf16))
    return (;
        backend_name = backend.backend_name,
        fp32_conversion_preserved = f32_flags[1],
        fp32_elementwise_add_preserved = f32_flags[2],
        fp32_elementwise_mul_preserved = f32_flags[3],
        fp32_dot_general_preserved = f32_flags[4],
        bf16_conversion_preserved = bf16_flags[1],
        bf16_elementwise_add_preserved = bf16_flags[2],
        bf16_elementwise_mul_preserved = bf16_flags[3],
        bf16_dot_general_preserved = bf16_flags[4],
    )
end

function _reactant_finalize_backward_status(raw)
    loss_arr = fill(raw.loss)
    finite_ok =
        isfinite(raw.loss) & all(isfinite.(raw.input_gradient)) &
        Kamerton._compute_model_params_all_finite(raw.param_gradients)
    subnormal_ok = _reactant_compute_subnormal_status(
        Kamerton.compute_scalar_type(raw.input_gradient),
        raw.input_gradient,
    )
    return (loss_arr, raw.input_gradient, raw.param_gradients, finite_ok, subnormal_ok)
end

function Kamerton._compute_traced_loss_and_grad(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    raw = Kamerton._compute_enzyme_loss_and_grad(
        backend,
        params,
        input,
        target,
        loss_kind,
        rms_epsilon,
    )
    finite_ok =
        isfinite(raw.loss) & all(isfinite.(raw.input_gradient)) &
        Kamerton._compute_model_params_all_finite(raw.param_gradients)
    subnormal_ok = _reactant_compute_subnormal_status(
        Kamerton.compute_scalar_type(raw.input_gradient),
        raw.input_gradient,
    )
    return (raw.loss, raw.input_gradient, raw.param_gradients, finite_ok, subnormal_ok)
end

function _reactant_traced_backward_with_status(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    raw = Kamerton._compute_enzyme_loss_and_grad(
        backend,
        params,
        input,
        target,
        loss_kind,
        rms_epsilon,
    )
    return _reactant_finalize_backward_status(raw)
end

function _reactant_all_cache_finite(cache::Kamerton.ComputeActivationCache)
    fn = cache.final_normalization
    ok =
        all(isfinite.(cache.input)) & all(isfinite.(cache.input_projection)) &
        all(isfinite.(fn.residual_stream)) & all(isfinite.(fn.mean_square)) &
        all(isfinite.(fn.inverse_root_mean_square)) & all(isfinite.(fn.normalized)) &
        all(isfinite.(cache.output))
    for blk in cache.blocks
        ok =
            ok & all(isfinite.(blk.residual_stream)) & all(isfinite.(blk.mean_square)) &
            all(isfinite.(blk.inverse_root_mean_square)) & all(isfinite.(blk.normalized)) &
            all(isfinite.(blk.up_projection)) & all(isfinite.(blk.gate_projection)) &
            all(isfinite.(blk.gated_activation)) & all(isfinite.(blk.next_residual_stream))
    end
    return ok
end

function _reactant_traced_cached_backward_with_status(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    cache::Kamerton.ComputeActivationCache,
    target,
    loss_kind::Val,
)
    cache_finite_ok = _reactant_all_cache_finite(cache)
    raw =
        Kamerton._compute_enzyme_cached_backward(backend, params, cache, target, loss_kind)
    return (cache_finite_ok, _reactant_finalize_backward_status(raw)...)
end

function _reactant_execute_backward(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    compiled_step =
        Kamerton.backend_compile_step(backend, _reactant_traced_backward_with_status)
    loss, input_gradient, param_gradients, finite_ok, subnormal_ok =
        compiled_step(backend, params, input, target, loss_kind, rms_epsilon)
    Kamerton._require_compute_status(
        backend,
        finite_ok,
        subnormal_ok;
        finite_code = :nonfinite_backward_output,
        finite_message = "Reactant backward produced a non-finite loss or gradient",
    )
    return (; loss, input_gradient, param_gradients, finite_ok, subnormal_ok)
end

function _reactant_capture_all_finite(raw)
    ok = all(isfinite.(raw.output_gradient)) & all(isfinite.(raw.per_sample_losses))
    for arr in raw.gated_activation_gradients
        ok = ok & all(isfinite.(arr))
    end
    for arr in raw.layer_activation_gradients
        ok = ok & all(isfinite.(arr))
    end
    return ok
end

function _reactant_traced_forward_backward_capture_with_status(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    inputs_ok =
        Kamerton.compute_all_finite(input, target) &
        Kamerton._compute_model_params_all_finite(params)
    fwd = Kamerton.compute_graph_forward_with_cache(backend, params, input, rms_epsilon)
    cache_ok = _reactant_all_cache_finite(fwd.cache)
    raw = Kamerton._compute_enzyme_cached_backward(
        backend,
        params,
        fwd.cache,
        target,
        loss_kind;
        capture = Val(true),
    )
    loss_arr, ig, pg, bwd_ok, sub_ok = _reactant_finalize_backward_status(raw)
    finite_ok = inputs_ok & cache_ok & bwd_ok & _reactant_capture_all_finite(raw)
    return (
        fwd.cache,
        loss_arr,
        ig,
        pg,
        raw.output_gradient,
        raw.gated_activation_gradients,
        raw.layer_activation_gradients,
        raw.per_sample_losses,
        finite_ok,
        sub_ok,
    )
end

function _reactant_traced_cached_backward_capture_with_status(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    cache::Kamerton.ComputeActivationCache,
    target,
    loss_kind::Val,
)
    cache_finite_ok = _reactant_all_cache_finite(cache)
    raw = Kamerton._compute_enzyme_cached_backward(
        backend,
        params,
        cache,
        target,
        loss_kind;
        capture = Val(true),
    )
    loss_arr, ig, pg, bwd_ok, sub_ok = _reactant_finalize_backward_status(raw)
    finite_ok = bwd_ok & _reactant_capture_all_finite(raw)
    return (
        cache_finite_ok,
        loss_arr,
        ig,
        pg,
        raw.output_gradient,
        raw.gated_activation_gradients,
        raw.layer_activation_gradients,
        raw.per_sample_losses,
        finite_ok,
        sub_ok,
    )
end

function _reactant_execute_forward_backward_capture(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    input::AbstractMatrix,
    target,
    loss_kind::Val,
    rms_epsilon::Float32,
)
    compiled_step = Kamerton.backend_compile_step(
        backend,
        _reactant_traced_forward_backward_capture_with_status,
    )
    cache,
    loss,
    input_gradient,
    param_gradients,
    output_gradient,
    gated_activation_gradients,
    layer_activation_gradients,
    per_sample_losses,
    finite_ok,
    subnormal_ok = Kamerton.backend_execution_scope(backend) do
        compiled_step(backend, params, input, target, loss_kind, rms_epsilon)
    end
    Kamerton._require_compute_status(
        backend,
        finite_ok,
        subnormal_ok;
        finite_code = :nonfinite_backward_output,
        finite_message = "Reactant backward produced a non-finite loss or gradient",
    )
    return (;
        cache,
        loss,
        input_gradient,
        param_gradients,
        output_gradient,
        gated_activation_gradients,
        layer_activation_gradients,
        per_sample_losses,
        finite_ok,
        subnormal_ok,
    )
end

function _reactant_execute_cached_backward_capture(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    cache::Kamerton.ComputeActivationCache,
    target,
    loss_kind::Val,
)
    compiled_step = Kamerton.backend_compile_step(
        backend,
        _reactant_traced_cached_backward_capture_with_status,
    )
    cache_finite_ok,
    loss,
    input_gradient,
    param_gradients,
    output_gradient,
    gated_activation_gradients,
    layer_activation_gradients,
    per_sample_losses,
    finite_ok,
    subnormal_ok = Kamerton.backend_execution_scope(backend) do
        compiled_step(backend, params, cache, target, loss_kind)
    end
    Bool(Kamerton.backend_to_host(backend, cache_finite_ok)) || throw(
        Kamerton.DataTypeError(
            :nonfinite_activation_cache,
            "activation cache contains a nonfinite value",
        ),
    )
    Kamerton._require_compute_status(
        backend,
        finite_ok,
        subnormal_ok;
        finite_code = :nonfinite_backward_output,
        finite_message = "Reactant backward produced a non-finite loss or gradient",
    )
    return (;
        loss,
        input_gradient,
        param_gradients,
        output_gradient,
        gated_activation_gradients,
        layer_activation_gradients,
        per_sample_losses,
        finite_ok,
        subnormal_ok,
    )
end

function _reactant_execute_cached_backward(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    cache::Kamerton.ComputeActivationCache,
    target,
    loss_kind::Val,
)
    compiled_step =
        Kamerton.backend_compile_step(backend, _reactant_traced_cached_backward_with_status)
    cache_finite_ok, loss, input_gradient, param_gradients, finite_ok, subnormal_ok =
        compiled_step(backend, params, cache, target, loss_kind)
    Bool(Kamerton.backend_to_host(backend, cache_finite_ok)) || throw(
        Kamerton.DataTypeError(
            :nonfinite_activation_cache,
            "activation cache contains a nonfinite value",
        ),
    )
    Kamerton._require_compute_status(
        backend,
        finite_ok,
        subnormal_ok;
        finite_code = :nonfinite_backward_output,
        finite_message = "Reactant backward produced a non-finite loss or gradient",
    )
    return (; loss, input_gradient, param_gradients, finite_ok, subnormal_ok)
end
