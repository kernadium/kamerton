# Full-write GEMM, zero-copy cached forward/residual, and weight-cast reuse verification.

@testset "Should overwrite NaN-poisoned destinations bit-for-bit and accumulate in place when full-write and beta-1 GEMM helpers run [$Storage]" for Storage in
                                                                                                                                                     (
    Float32,
    Core.BFloat16,
)
    # Given: dense and strided SubArray operands plus NaN32-poisoned full-write destinations and seeded beta-1 accumulators.
    backend = Kamerton.cpu_blas_backend()
    a_dense = Kamerton.compute_cast(
        Storage,
        Float32[0.5 -0.25 0.75 -0.5; -1.0 0.25 0.5 -0.75; 0.125 -0.5 0.25 1.0],
    )
    b_dense =
        Kamerton.compute_cast(Storage, Float32[0.25 -0.5; 0.75 0.125; -0.25 0.5; 1.0 -0.75])
    a_parent = Kamerton.compute_cast(Storage, fill(-9.0f0, 6, 8))
    b_parent = Kamerton.compute_cast(Storage, fill(9.0f0, 8, 4))
    a_view = @view a_parent[1:2:end, 1:2:end]
    b_view = @view b_parent[1:2:end, 1:2:end]
    a_view .= a_dense
    b_view .= b_dense

    # When: _cpu_blas_gemm_into! overwrites NaN32-poisoned buffers with beta=0 and backend_gemm_f32_tn_add! accumulates with beta=1.
    nn_ref = Kamerton.backend_gemm_f32_nn(backend, a_dense, b_dense)
    nn_poison = fill(NaN32, size(nn_ref))
    Kamerton._cpu_blas_gemm_into!(
        backend,
        nn_poison,
        UInt8('N'),
        UInt8('N'),
        size(a_view, 1),
        size(b_view, 2),
        size(a_view, 2),
        a_view,
        b_view,
        0.0f0,
    )

    c_dense = Kamerton.compute_cast(Storage, Float32[0.5 -0.5; -0.25 0.75; 1.0 -0.125])
    tn_ref = Kamerton.backend_gemm_f32_tn(backend, a_dense, c_dense)
    tn_poison = fill(NaN32, size(tn_ref))
    Kamerton._cpu_blas_gemm_into!(
        backend,
        tn_poison,
        UInt8('T'),
        UInt8('N'),
        size(a_view, 2),
        size(c_dense, 2),
        size(a_view, 1),
        a_view,
        c_dense,
        0.0f0,
    )

    seed = Float32[0.25 -0.5; 0.5 0.25; -0.125 0.75; 1.0 -0.25]
    tn_add_dense = copy(seed)
    Kamerton.backend_gemm_f32_tn_add!(backend, tn_add_dense, a_dense, c_dense)

    tn_add_parent = fill(-13.0f0, 8, 4)
    tn_add_view = @view tn_add_parent[1:2:end, 1:2:end]
    tn_add_view .= seed
    Kamerton.backend_gemm_f32_tn_add!(backend, tn_add_view, a_view, c_dense)

    # Then: every poisoned NaN element is overwritten bit-for-bit, beta-1 accumulation matches seed + tn_ref, and unviewed entries stay untouched.
    @test all(isfinite, nn_poison)
    @test all(isfinite, tn_poison)
    @test reinterpret(UInt32, nn_poison) == reinterpret(UInt32, nn_ref)
    @test reinterpret(UInt32, tn_poison) == reinterpret(UInt32, tn_ref)
    @test reinterpret(UInt32, tn_add_dense) == reinterpret(UInt32, seed .+ tn_ref)
    @test reinterpret(UInt32, collect(tn_add_view)) == reinterpret(UInt32, seed .+ tn_ref)
    @test all(==(-13.0f0), tn_add_parent[2:2:end, :])
    @test all(==(-13.0f0), tn_add_parent[:, 2:2:end])
end

@testset "Should match uncached forward ops bit-for-bit across edge inputs and SubArray views when fused cached ops run [$Storage]" for Storage in
                                                                                                                                        (
    Float32,
    Core.BFloat16,
)
    # Given: edge-case dense and strided SubArray fixtures covering normal, extreme, subnormal, and signed-zero values.
    backend = Kamerton.cpu_blas_backend()
    up_d, gate_d, cot_d = _swiglu_edge_fixture(Storage)
    x_d, scale_d, _, _ = _rms_norm_edge_fixture(Storage)
    up_parent =
        Kamerton.compute_cast(Storage, fill(7.0f0, 2 * size(up_d, 1), 2 * size(up_d, 2)))
    gate_parent = Kamerton.compute_cast(Storage, fill(-7.0f0, size(up_parent)))
    x_parent =
        Kamerton.compute_cast(Storage, fill(5.0f0, 2 * size(x_d, 1), 2 * size(x_d, 2)))
    up_v = @view up_parent[1:2:end, 1:2:end]
    gate_v = @view gate_parent[1:2:end, 1:2:end]
    x_v = @view x_parent[1:2:end, 1:2:end]
    up_v .= up_d
    gate_v .= gate_d
    x_v .= x_d

    # When: fused cached SwiGLU, residual, and RMSNorm run on both dense arrays and strided SubArray views.
    swiglu_ref = Kamerton.compute_swiglu(up_d, gate_d)
    swiglu_cached = Kamerton._compute_cached_swiglu(backend, up_v, gate_v)
    res_ref = Kamerton.compute_residual(up_d, cot_d)
    res_cached = Kamerton._compute_cached_residual(backend, up_v, cot_d)
    rms_ref = Kamerton.compute_rms_norm_with_stats(x_d, scale_d, 1.0f-5)
    rms_cached = Kamerton._compute_cached_rms_norm_with_stats(backend, x_v, scale_d, 1.0f-5)

    # Then: every stored word matches the uncached forward operators bit-for-bit.
    @test _raw_words(swiglu_cached) == _raw_words(swiglu_ref)
    @test _raw_words(res_cached) == _raw_words(res_ref)
    @test _raw_words(rms_cached.mean_square) == _raw_words(rms_ref.mean_square)
    @test _raw_words(rms_cached.inverse_root_mean_square) ==
          _raw_words(rms_ref.inverse_root_mean_square)
    @test _raw_words(rms_cached.normalized) == _raw_words(rms_ref.normalized)
end

@testset "Should preserve immutable FP32 master weights and match uncached gradients bit-for-bit when BF16 weight-cast reuse runs" begin
    # Given: a 2-block BF16 model and snapshot copies of its master FP32 weights.
    backend = Kamerton.cpu_blas_backend()
    model, params, input, target =
        _exact_dyadic_parity_fixture(Core.BFloat16, true, Val(:mse))
    master_before = deepcopy(params)

    # When: _compute_enzyme_loss_and_grad runs with single-cast weight reuse vs direct cached backward without reuse.
    bwd_reused = Kamerton._compute_enzyme_loss_and_grad(
        backend,
        params,
        input,
        target,
        Val(:mse),
        Float32(model.rms_epsilon),
    )
    fwd_plain = Kamerton.compute_graph_forward_with_cache(
        backend,
        params,
        input,
        Float32(model.rms_epsilon),
    )
    bwd_plain = Kamerton._compute_enzyme_cached_backward(
        backend,
        params,
        fwd_plain.cache,
        target,
        Val(:mse),
    )

    # Then: master weights remain untouched and every loss, input gradient, and parameter gradient word matches bit-for-bit.
    @test _cache_max_grad_diff(model, params, master_before) === 0.0f0
    @test reinterpret(UInt32, bwd_reused.loss) == reinterpret(UInt32, bwd_plain.loss)
    @test _raw_words(bwd_reused.input_gradient) == _raw_words(bwd_plain.input_gradient)
    @test _cache_max_grad_diff(
        model,
        bwd_reused.param_gradients,
        bwd_plain.param_gradients,
    ) === 0.0f0
end

@testset "Should bind freshly quantized weight words to their master and refuse mismatched prepared weights when bound linear VJP executes" begin
    # Given: scalar and model fixtures pairing master weights against freshly constructed bindings, same-shape wrong bindings, and wrong dtypes.
    backend = Kamerton.cpu_blas_backend()
    bound_type = ENZYME_EXTENSION._ComputeBoundLinearWeight
    bound_fn = ENZYME_EXTENSION._compute_bound_linear_vjp_scalar
    bf16_one = Kamerton.compute_cast_scalar(Core.BFloat16, 1.0f0)
    bf16_zero = Kamerton._compute_zero_scalar(Core.BFloat16)
    x_bf16 = fill(bf16_one, 1, 1)
    cot_bf16 = fill(bf16_one, 1, 1)
    master_two = fill(2.0f0, 1, 1)
    other_three = fill(3.0f0, 1, 1)
    wrong_prepared = bound_type(other_three, Core.BFloat16)

    mixed_master = Float32[2.0f0 -0.0f0; 0.0f0 -3.125f0]
    fresh_bf16 = bound_type(mixed_master, Core.BFloat16)
    fresh_f32 = bound_type(mixed_master, Float32)

    x_f32 = fill(1.0f0, 1, 1)
    cot_f32 = fill(1.0f0, 1, 1)
    valid_bf16_prepared = bound_type(master_two, Core.BFloat16)
    valid_f32_prepared = bound_type(master_two, Float32)

    model, params, input, target =
        _exact_dyadic_parity_fixture(Core.BFloat16, true, Val(:mse))
    fwd = Kamerton.compute_graph_forward_with_cache(
        backend,
        params,
        input,
        Float32(model.rms_epsilon),
    )
    other_params = deepcopy(params)
    other_params.output_weight .+= 1.0f0
    _, wrong_model_weights =
        ENZYME_EXTENSION._prepare_bound_model_weights(other_params, Core.BFloat16)

    # When: freshly built bindings are inspected and mismatched or wrong-dtype prepared weights are passed to primal and Enzyme reverse entry points.
    dx_wrong = fill(bf16_zero, 1, 1)
    dw_wrong = fill(0.0f0, 1, 1)

    # Then: fresh bindings match compute_cast word-for-word, no five-argument generic linear VJP or two-matrix constructor exists, and every mismatch is refused.
    @test fresh_bf16.master === mixed_master
    @test _raw_words(fresh_bf16.quantized) ==
          _raw_words(Kamerton.compute_cast(Core.BFloat16, mixed_master))
    @test fresh_f32.master === mixed_master
    @test fresh_f32.quantized === mixed_master
    @test _raw_words(fresh_f32.quantized) ==
          _raw_words(Kamerton.compute_cast(Float32, mixed_master))
    @test !hasmethod(
        Kamerton.compute_linear_vjp_scalar,
        Tuple{
            Kamerton.CpuBlasBackend,
            Matrix{Core.BFloat16},
            Matrix{Float32},
            Matrix{Core.BFloat16},
            Matrix{Core.BFloat16},
        },
    )
    @test !hasmethod(bound_type, Tuple{Matrix{Float32},Matrix{Core.BFloat16}})

    @test_throws ArgumentError bound_fn(
        backend,
        x_bf16,
        master_two,
        cot_bf16,
        wrong_prepared,
    )
    @test_throws ArgumentError Enzyme.autodiff(
        Enzyme.Reverse,
        bound_fn,
        Active,
        Const(backend),
        Duplicated(x_bf16, dx_wrong),
        Duplicated(master_two, dw_wrong),
        Const(cot_bf16),
        Const(wrong_prepared),
    )
    @test_throws ArgumentError Enzyme.autodiff(
        Enzyme.ReverseWithPrimal,
        bound_fn,
        Active,
        Const(backend),
        Duplicated(x_bf16, dx_wrong),
        Duplicated(master_two, dw_wrong),
        Const(cot_bf16),
        Const(wrong_prepared),
    )
    @test _raw_words(dx_wrong) == UInt16[0x0000;;]
    @test _raw_words(dw_wrong) == UInt32[0x00000000;;]

    @test_throws MethodError bound_fn(
        backend,
        x_f32,
        master_two,
        cot_f32,
        valid_bf16_prepared,
    )
    @test_throws MethodError Enzyme.autodiff(
        Enzyme.Reverse,
        bound_fn,
        Active,
        Const(backend),
        Duplicated(x_f32, zero(x_f32)),
        Duplicated(master_two, zero(master_two)),
        Const(cot_f32),
        Const(valid_bf16_prepared),
    )
    @test_throws MethodError bound_fn(
        backend,
        x_bf16,
        master_two,
        cot_bf16,
        valid_f32_prepared,
    )
    @test_throws DimensionMismatch ENZYME_EXTENSION._require_bound_linear_weight(
        master_two,
        valid_bf16_prepared,
        Float32,
    )
    @test_throws ArgumentError Kamerton._compute_enzyme_cached_backward(
        backend,
        params,
        fwd.cache,
        target,
        Val(:mse);
        weight_cache = wrong_model_weights,
    )
end

@testset "Should match four-argument linear VJP primal and reverse bit-for-bit across dense and SubArray views when bound weights execute [$Storage]" for Storage in
                                                                                                                                                          (
    Float32,
    Core.BFloat16,
)
    # Given: dense matrices and strided SubArray views with validly bound prepared weights and sentinel-filled shadow parents.
    backend = Kamerton.cpu_blas_backend()
    bound_type = ENZYME_EXTENSION._ComputeBoundLinearWeight
    bound_fn = ENZYME_EXTENSION._compute_bound_linear_vjp_scalar
    zero_s = Kamerton._compute_zero_scalar(Storage)
    x_dense = Kamerton.compute_cast(
        Storage,
        Float32[0.5 -0.25 0.75 -0.5; -1.0 0.25 0.5 -0.75; 0.125 -0.5 0.25 1.0],
    )
    w_dense = Float32[0.25 -0.5 0.75 -0.125; -0.75 0.125 0.5 1.0]
    cot_dense = Kamerton.compute_cast(Storage, Float32[0.5 -0.25; -0.75 1.0; 0.125 -0.5])

    x_parent = Kamerton.compute_cast(Storage, fill(-9.0f0, 6, 8))
    w_parent = fill(7.0f0, 4, 8)
    cot_parent = Kamerton.compute_cast(Storage, fill(3.0f0, 6, 4))
    x_view = @view x_parent[1:2:end, 1:2:end]
    w_view = @view w_parent[1:2:end, 1:2:end]
    cot_view = @view cot_parent[1:2:end, 1:2:end]
    x_view .= x_dense
    w_view .= w_dense
    cot_view .= cot_dense

    # When: four-argument compute_linear_vjp_scalar and private bound ReverseWithPrimal run on dense arrays and strided SubArray views.
    prepared_dense = bound_type(w_dense, Storage)
    dx_ref_d, dw_ref_d = Kamerton.compute_zeros_like(x_dense), zero(w_dense)
    _, primal_ref_d = Enzyme.autodiff(
        Enzyme.ReverseWithPrimal,
        Kamerton.compute_linear_vjp_scalar,
        Active,
        Const(backend),
        Duplicated(x_dense, dx_ref_d),
        Duplicated(w_dense, dw_ref_d),
        Const(cot_dense),
    )
    dx_bound_d, dw_bound_d = Kamerton.compute_zeros_like(x_dense), zero(w_dense)
    _, primal_bound_d = Enzyme.autodiff(
        Enzyme.ReverseWithPrimal,
        bound_fn,
        Active,
        Const(backend),
        Duplicated(x_dense, dx_bound_d),
        Duplicated(w_dense, dw_bound_d),
        Const(cot_dense),
        Const(prepared_dense),
    )
    direct_primal_d = bound_fn(backend, x_dense, w_dense, cot_dense, prepared_dense)

    sentinel_s = Kamerton.compute_cast_scalar(Storage, -11.0f0)
    dx_parent = fill(sentinel_s, size(x_parent))
    dw_parent = fill(-13.0f0, size(w_parent))
    dx_view = @view dx_parent[1:2:end, 1:2:end]
    dw_view = @view dw_parent[1:2:end, 1:2:end]
    dx_view .= zero_s
    dw_view .= 0.0f0
    prepared_view = bound_type(w_view, Storage)
    _, primal_bound_v = Enzyme.autodiff(
        Enzyme.ReverseWithPrimal,
        bound_fn,
        Active,
        Const(backend),
        Duplicated(x_view, dx_view),
        Duplicated(w_view, dw_view),
        Const(cot_view),
        Const(prepared_view),
    )
    direct_primal_v = bound_fn(backend, x_view, w_view, cot_view, prepared_view)

    # Then: dense and SubArray primals and gradients match four-argument compute_linear_vjp_scalar bit-for-bit, leaving unviewed elements untouched.
    @test reinterpret(UInt32, direct_primal_d) == reinterpret(UInt32, primal_ref_d)
    @test reinterpret(UInt32, primal_bound_d) == reinterpret(UInt32, primal_ref_d)
    @test _raw_words(dx_bound_d) == _raw_words(dx_ref_d)
    @test _raw_words(dw_bound_d) == _raw_words(dw_ref_d)
    @test reinterpret(UInt32, direct_primal_v) == reinterpret(UInt32, primal_ref_d)
    @test reinterpret(UInt32, primal_bound_v) == reinterpret(UInt32, primal_ref_d)
    @test _raw_words(dx_view) == _raw_words(dx_ref_d)
    @test _raw_words(dw_view) == _raw_words(dw_ref_d)
    @test all(==(sentinel_s), dx_parent[2:2:end, :])
    @test all(==(sentinel_s), dx_parent[:, 2:2:end])
    @test all(==(-13.0f0), dw_parent[2:2:end, :])
    @test all(==(-13.0f0), dw_parent[:, 2:2:end])
end
