# Shared backend-agnostic cached-backward parity, consumption-control, and refusal helpers.

mutable struct _CountingGemmBackend <: Kamerton.AbstractComputeBackend
    nt_calls::Int
    nn_calls::Int
    tn_calls::Int
end

_CountingGemmBackend() = _CountingGemmBackend(0, 0, 0)

function Kamerton.backend_gemm_f32_nt(
    backend::_CountingGemmBackend,
    left::AbstractMatrix,
    right::AbstractMatrix,
)
    backend.nt_calls += 1
    return Kamerton.backend_gemm_f32_nt(Kamerton.cpu_blas_backend(), left, right)
end

function Kamerton.backend_gemm_f32_nn(
    backend::_CountingGemmBackend,
    left::AbstractMatrix,
    right::AbstractMatrix,
)
    backend.nn_calls += 1
    return Kamerton.backend_gemm_f32_nn(Kamerton.cpu_blas_backend(), left, right)
end

function Kamerton.backend_gemm_f32_tn(
    backend::_CountingGemmBackend,
    left::AbstractMatrix,
    right::AbstractMatrix,
)
    backend.tn_calls += 1
    return Kamerton.backend_gemm_f32_tn(Kamerton.cpu_blas_backend(), left, right)
end

function _cache_max_grad_diff(model, g1, g2)
    r1 = Kamerton.compute_gradient_records(model, g1)
    r2 = Kamerton.compute_gradient_records(model, g2)
    return maximum(
        maximum(
            abs.(
                Kamerton._float32_values(a.payload_storage) .-
                Kamerton._float32_values(b.payload_storage),
            ),
        ) for (a, b) in zip(r1, r2)
    )
end

function _exact_dyadic_parity_fixture(::Type{T}, bias::Bool, loss_kind) where {T}
    # Balanced power-of-two weights keep mean_square + rms_epsilon == 1.0f0 exact at every
    # RMSNorm (so inv(sqrt(q+eps)) and the cached inv_rms surrogate agree bit-for-bit) while
    # producing strictly non-zero gradients on every parameter tensor and input_gradient.
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(4),
        model_width = UInt64(4),
        intermediate_width = UInt64(2),
        output_width = UInt64(2),
        block_count = UInt64(2),
        output_bias = bias,
        rms_epsilon = 0.75f0,
    )
    w_in = Float32[1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]
    w_up = Float32[0.5 0.5 0.0 0.0; 0.0 0.0 0.5 0.5]
    w_gate = Float32[0.5 0.5 0.0 0.0; 0.0 0.0 0.5 0.5]
    w_down = Float32[0.5 -0.5; -0.5 0.5; 0.5 -0.5; -0.5 0.5]
    blk =
        () -> Kamerton.ComputeBlockParameters(
            ones(Float32, 4),
            copy(w_up),
            copy(w_gate),
            copy(w_down),
        )
    w_out = Float32[0.5 -0.25 0.5 -0.25; -0.25 0.5 -0.25 0.5]
    b_out = bias ? Float32[0.25, -0.25] : nothing
    params_h = Kamerton.ComputeModelParameters(
        w_in,
        (blk(), blk()),
        ones(Float32, 4),
        w_out,
        b_out,
    )
    input_h = Kamerton.compute_cast(T, Float32[0.5 0.5 0.5 0.5; -0.5 -0.5 -0.5 -0.5])
    target_h =
        loss_kind === Val(:mse) ?
        Kamerton.compute_cast(T, Float32[0.25 -0.5; -0.125 0.75]) :
        Float32[1.0 0.0; 0.0 1.0]
    return model, params_h, input_h, target_h
end

function assert_compute_cached_backward_parity(backend)
    for (T, bias, loss_kind) in (
        (Core.BFloat16, true, Val(:mse)),
        (Core.BFloat16, false, Val(:softmax_cross_entropy)),
        (Float32, true, Val(:mse)),
        (Float32, false, Val(:softmax_cross_entropy)),
    )
        model, params_h, input_h, target_h =
            _exact_dyadic_parity_fixture(T, bias, loss_kind)
        params_d = Kamerton.compute_place_parameters(backend, params_h)
        input_d = Kamerton.backend_array(backend, input_h)
        target_d = Kamerton.backend_array(backend, target_h)
        rms_eps = Float32(model.rms_epsilon)

        fwd_step = Kamerton.backend_compile_step(
            backend,
            (p, x) -> Kamerton.compute_graph_forward_with_cache(backend, p, x, rms_eps),
        )
        fwd = fwd_step(params_d, input_d)
        bwd_plain = Kamerton.compute_graph_backward(
            backend,
            params_d,
            input_d,
            target_d,
            loss_kind,
            rms_eps,
        )
        bwd_cached1 = Kamerton.compute_graph_backward_from_cache(
            backend,
            params_d,
            fwd.cache,
            target_d,
            loss_kind,
        )
        bwd_cached2 = Kamerton.compute_graph_backward_from_cache(
            backend,
            params_d,
            fwd.cache,
            target_d,
            loss_kind,
        )
        lp = Float32(only(Kamerton.backend_to_host(backend, bwd_plain.loss)))
        lc1 = Float32(only(Kamerton.backend_to_host(backend, bwd_cached1.loss)))
        lc2 = Float32(only(Kamerton.backend_to_host(backend, bwd_cached2.loss)))
        dip = Kamerton.backend_to_host(backend, bwd_plain.input_gradient)
        dic1 = Kamerton.backend_to_host(backend, bwd_cached1.input_gradient)
        dic2 = Kamerton.backend_to_host(backend, bwd_cached2.input_gradient)
        gp = Kamerton.compute_parameters_to_host(backend, bwd_plain.param_gradients)
        gc1 = Kamerton.compute_parameters_to_host(backend, bwd_cached1.param_gradients)
        gc2 = Kamerton.compute_parameters_to_host(backend, bwd_cached2.param_gradients)

        # Bit-exact parity across loss, input_gradient, and every non-zero parameter gradient
        @test lp === lc1
        @test dip == dic1
        @test _cache_max_grad_diff(model, gp, gc1) === 0.0f0
        @test any(!iszero, Kamerton.compute_cast(Float32, dic1))
        @test all(
            r -> any(!iszero, Kamerton._float32_values(r.payload_storage)),
            Kamerton.compute_gradient_records(model, gc1),
        )
        # Repeat immutability: identical retained cache yields bit-identical outputs twice
        @test lc1 === lc2
        @test dic1 == dic2
        @test _cache_max_grad_diff(model, gc1, gc2) === 0.0f0
    end
    return nothing
end

function _assert_cached_consumption_mutations(
    backend,
    params_d,
    fwd_cache,
    base_grads,
    target_d,
)
    # Scaling cached gated_activation by an exact power of two (4x, zero BF16 mantissa rounding)
    # scales d_down_weight by exact 4x while leaving block 2 untouched
    scaled_gated = deepcopy(fwd_cache)
    scaled_gated.blocks[1].gated_activation .= Kamerton.compute_cast(
        Core.BFloat16,
        4.0f0 .* Kamerton.compute_cast(Float32, scaled_gated.blocks[1].gated_activation),
    )
    gated_bwd = Kamerton.compute_graph_backward_from_cache(
        backend,
        params_d,
        Kamerton.compute_place_activation_cache(backend, scaled_gated),
        target_d,
        Val(:mse),
    )
    gated_grads = Kamerton.compute_parameters_to_host(backend, gated_bwd.param_gradients)
    @test gated_grads.blocks[1].down_weight == 4.0f0 .* base_grads.blocks[1].down_weight
    @test gated_grads.blocks[2].down_weight == base_grads.blocks[2].down_weight

    # Scaling cached inverse_root_mean_square by exact 2x scales d_normalization_scale by exact 2x
    scaled_inv = deepcopy(fwd_cache)
    scaled_inv.blocks[1].inverse_root_mean_square .*= 2.0f0
    inv_bwd = Kamerton.compute_graph_backward_from_cache(
        backend,
        params_d,
        Kamerton.compute_place_activation_cache(backend, scaled_inv),
        target_d,
        Val(:mse),
    )
    inv_grads = Kamerton.compute_parameters_to_host(backend, inv_bwd.param_gradients)
    @test inv_grads.blocks[1].normalization_scale ==
          2.0f0 .* base_grads.blocks[1].normalization_scale
    return nothing
end

function _assert_cached_backward_refusals(backend, params_d, fwd_cache, target_d)
    short_cache = Kamerton.ComputeActivationCache(
        fwd_cache.input,
        fwd_cache.input_projection,
        (fwd_cache.blocks[1],),
        fwd_cache.final_normalization,
        fwd_cache.output,
    )
    block_err = captured_test_failure(
        () -> Kamerton.compute_graph_backward_from_cache(
            backend,
            params_d,
            Kamerton.compute_place_activation_cache(backend, short_cache),
            target_d,
            Val(:mse),
        ),
    )
    @test block_err isa EngineError && block_err.code === :stale_or_missing_cache
    @test occursin("block count", block_err.message)

    # Even an unconsumed cache tensor (mean_square) with NaN must fail closed.
    nan_cache = deepcopy(fwd_cache)
    nan_cache.blocks[1].mean_square[1] = NaN32
    nan_cache_err = captured_test_failure(
        () -> Kamerton.compute_graph_backward_from_cache(
            backend,
            params_d,
            Kamerton.compute_place_activation_cache(backend, nan_cache),
            target_d,
            Val(:mse),
        ),
    )
    @test nan_cache_err isa DataTypeError &&
          nan_cache_err.code === :nonfinite_activation_cache
    @test occursin("nonfinite value", nan_cache_err.message)

    # A clean cache with a non-finite target must still fail closed on backward output.
    nan_target_h = copy(Kamerton.backend_to_host(backend, target_d))
    nan_target_h[1, 1] = Kamerton.compute_cast_scalar(Core.BFloat16, NaN32)
    nan_out_err = captured_test_failure(
        () -> Kamerton.compute_graph_backward_from_cache(
            backend,
            params_d,
            Kamerton.compute_place_activation_cache(backend, fwd_cache),
            Kamerton.backend_array(backend, nan_target_h),
            Val(:mse),
        ),
    )
    @test nan_out_err isa DataTypeError && nan_out_err.code === :nonfinite_backward_output
    @test occursin("non-finite loss or gradient", nan_out_err.message)
    return nothing
end

function assert_compute_cached_backward_controls(backend)
    init = test_initialization_input(29)
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(4),
        model_width = UInt64(4),
        intermediate_width = UInt64(6),
        output_width = UInt64(2),
        block_count = UInt64(2),
        output_bias = true,
        rms_epsilon = 1.0f-5,
    )
    reg1 = Kamerton.initialize_parameters(model, init)
    reg2 = Kamerton.initialize_parameters(model, test_initialization_input(31))
    params_h = Kamerton.compute_parameters_from_registry(model, reg1)
    params_d = Kamerton.compute_place_parameters(backend, params_h)
    input_h = Kamerton.compute_cast(
        Core.BFloat16,
        Float32[0.5 -0.25 0.75 -0.5; -0.5 0.25 -0.125 0.5],
    )
    target_h = Kamerton.compute_cast(Core.BFloat16, Float32[0.25 -0.5; -0.125 0.75])
    target_d = Kamerton.backend_array(backend, target_h)
    fwd_h = Kamerton.compute_graph_forward_with_cache(
        Kamerton.cpu_blas_backend(),
        params_h,
        input_h,
        Float32(model.rms_epsilon),
    )
    auth = Kamerton.compute_authenticate_activation_cache(
        fwd_h.cache,
        model,
        reg1.parameter_generation_id,
        "ctrl_batch",
    )
    auth_bwd = Kamerton.compute_graph_backward_from_cache(
        backend,
        params_d,
        auth,
        model,
        reg1.parameter_generation_id,
        "ctrl_batch",
        :bf16,
        target_d,
        Val(:mse),
    )
    base_grads = Kamerton.compute_parameters_to_host(backend, auth_bwd.param_gradients)
    stale_err = captured_test_failure(
        () -> Kamerton.compute_graph_backward_from_cache(
            backend,
            params_d,
            auth,
            model,
            reg2.parameter_generation_id,
            "ctrl_batch",
            :bf16,
            target_d,
            Val(:mse),
        ),
    )
    @test stale_err isa EngineError && stale_err.code === :stale_or_missing_cache
    @test occursin("parameter generation", stale_err.message)
    _assert_cached_consumption_mutations(
        backend,
        params_d,
        fwd_h.cache,
        base_grads,
        target_d,
    )
    _assert_cached_backward_refusals(backend, params_d, fwd_h.cache, target_d)
    return nothing
end
