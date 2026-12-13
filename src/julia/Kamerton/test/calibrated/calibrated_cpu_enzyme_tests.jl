# Registered 6-scenario (801-role) BF16 calibrated proof for the host CPU Enzyme path.
isdefined(@__MODULE__, :run_calibrated_bf16_suite) ||
    include("calibrated_suite_comparison_support.jl")
isdefined(@__MODULE__, :assert_compute_cached_backward_parity) ||
    include("compute_cache_enzyme_tests.jl")
include("single_store_tests.jl")
assert_single_store_rounding(Kamerton.cpu_blas_backend())
include("normalization_store_tests.jl")
assert_residual_normalization_storage(Kamerton.cpu_blas_backend())
include("activation_loss_tests.jl")
assert_activation_loss_storage(Kamerton.cpu_blas_backend())
include("optimizer_storage_edge_tests.jl")
assert_corrected_moment_overflow(Kamerton.cpu_blas_backend())
assert_blockwise_codec_edges(Kamerton.cpu_blas_backend(), (1, 255, 256, 257))

@testset "Should retain subnormal gate values and signed zero when host training differentiates extreme FP32 inputs" begin
    # Given: the unflushed host path, with both signs of zero and both stable sigmoid branches.
    gate = Float32[-100 -0.0 0.0 100]
    up = ones(Float32, size(gate))
    enzyme = Base.get_extension(Kamerton, :KamertonEnzymeExt)
    # When: use the graph's own gates and loss rather than a separate scalar operator.
    activation = Kamerton.compute_swiglu(up, gate)
    _, gradient = enzyme._compute_enzyme_stage_swiglu_vjp(up, gate, up)
    mse, mse_gradient = loss_gradient_observation(Float32[-0.0;;], Float32[0;;], Val(:mse))
    mixed_loss, mixed_gradient = loss_gradient_observation(
        Float32[-0.0 0.0 -2.0 2.0],
        zeros(Float32, 1, 4),
        Val(:mse),
    )
    bf16_neg_zero = fill(reinterpret(Core.BFloat16, UInt16(0x8000)), 1, 1)
    bf16_pos_zero = fill(reinterpret(Core.BFloat16, UInt16(0x0000)), 1, 1)
    bf16_mse, bf16_mse_gradient =
        loss_gradient_observation(bf16_neg_zero, bf16_pos_zero, Val(:mse))
    # Then: the far-negative value and derivative are finite negative subnormals; -0 is not +0.
    @test issubnormal(first(activation)) && signbit(first(activation))
    @test issubnormal(first(gradient)) && signbit(first(gradient))
    @test activation[1, 2] === -0.0f0 && activation[1, 3] === 0.0f0
    @test last(activation) === 100.0f0 && last(gradient) === 1.0f0
    @test mse === 0.0f0 && only(mse_gradient) === -0.0f0
    @test mixed_loss === 2.0f0
    @test isequal(mixed_gradient, Float32[-0.0 0.0 -1.0 1.0])
    @test bf16_mse === 0.0f0
    @test reinterpret(UInt16, only(bf16_mse_gradient)) == UInt16(0x8000)
end

@testset "Should pass all six BF16 scenarios through the canonical judge when host CPU Enzyme runs [use_cache=$use_cache]" for use_cache in
                                                                                                                               (
    false,
    true,
)
    # Given: the generic AbstractArray{T} core on widened CPU BLAS with Enzyme reverse-mode differentiation
    backend = Kamerton.CpuBlasBackend(false)

    # When: all 15 BF16 graph phases, all 13 optimizer applies, and 2 planted negative controls execute
    suite = run_calibrated_bf16_suite(backend; include_backward = true, use_cache)

    # Then: all 801 roles match exact per-scenario TOL-001 counts
    totals = assert_six_scenario_totals(suite)
    @test totals.refused_q8_count == 0
    @test totals.total_roles == 801
end

@testset "Should consume cached activations with zero forward GEMMs when CPU Enzyme cached backward runs" begin
    # Given: a counting backend wrapping CpuBlasBackend on a 2-block BF16 model
    counter = _CountingGemmBackend()
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(4),
        model_width = UInt64(4),
        intermediate_width = UInt64(6),
        output_width = UInt64(2),
        block_count = UInt64(2),
        output_bias = true,
        rms_epsilon = 1.0f-5,
    )
    reg = Kamerton.initialize_parameters(model, test_initialization_input(37))
    params = Kamerton.compute_parameters_from_registry(model, reg)
    input_t = Kamerton.compute_cast(
        Core.BFloat16,
        Float32[0.5 -0.25 0.75 -0.5; -0.5 0.25 -0.125 0.5],
    )
    target_t = Kamerton.compute_cast(Core.BFloat16, Float32[0.25 -0.5; -0.125 0.75])

    # When: forward_with_cache runs, counters reset, and backward_from_cache runs
    fwd = Kamerton.compute_graph_forward_with_cache(
        counter,
        params,
        input_t,
        Float32(model.rms_epsilon),
    )
    fwd_nt, fwd_nn, fwd_tn = counter.nt_calls, counter.nn_calls, counter.tn_calls
    counter.nt_calls = 0
    counter.nn_calls = 0
    counter.tn_calls = 0
    Kamerton.compute_graph_backward_from_cache(
        counter,
        params,
        fwd.cache,
        target_t,
        Val(:mse),
    )

    # Then: forward ran 8 NT GEMMs, cached backward ran 0 NT GEMMs and 8 NN + 8 TN GEMMs, and all parity/controls pass
    @test (fwd_nt, fwd_nn, fwd_tn) == (8, 0, 0)
    @test (counter.nt_calls, counter.nn_calls, counter.tn_calls) == (0, 8, 8)
    assert_compute_cached_backward_parity(Kamerton.cpu_blas_backend())
    assert_compute_cached_backward_controls(Kamerton.cpu_blas_backend())
end

@testset "Should compute finite row losses on strided large logits and charge an off-maximum class when the CPU cross-entropy loss runs" begin
    # Given: offset, strided rows with large logits and each row's winning class.
    padded_logits = fill(-17.0f0, 4, 3)
    logits = @view padded_logits[2:2:4, :]
    logits .= Float32[1000 999 998; -1000 -1001 -999]
    classes = Float32[1 0 0; 0 0 1]
    source_before = copy(padded_logits)
    loss_kind = Val(:softmax_cross_entropy)

    # When: the ordinary loss and its per-sample readout see the same two rows.
    row_losses = Kamerton._compute_per_sample_losses(logits, classes, loss_kind)
    batch_loss = Kamerton._compute_loss_from_output(logits, classes, loss_kind)

    # Then: neither offset overflows; translating each row to its maximum changes no loss.
    @test row_losses isa Vector{Float32}
    @test size(row_losses) == (2,)
    @test all(isfinite, row_losses)
    @test isfinite(batch_loss)
    @test row_losses ==
          Kamerton._compute_per_sample_losses(Float32[0 -1 -2; -1 -2 0], classes, loss_kind)
    @test batch_loss === sum(row_losses) / 2.0f0
    @test !Base.mightalias(row_losses, logits)
    @test padded_logits == source_before
    # exp(-200) rounds to zero in binary32: selecting class two costs exactly 200 then 0.
    @test Kamerton._compute_loss_from_output(
        Float32[0 -200; -200 0],
        Float32[0 1; 0 1],
        loss_kind,
    ) === 100.0f0
end

@testset "Should round the output gradient only after subtracting the class when OpenBLAS trains with BF16 logits" begin
    # Given: one example whose output layer produces the exact BF16 words 0000 and bec0.
    backend = Kamerton.cpu_blas_backend()
    loss_kind = Val(:softmax_cross_entropy)
    model, params, input, _ = _exact_dyadic_parity_fixture(Core.BFloat16, true, loss_kind)
    fill!(params.output_weight, 0.0f0)
    params.output_bias .= Float32[0, -0.375]
    forward = Kamerton.compute_graph_forward_with_cache(
        backend,
        params,
        input[1:1, :],
        Float32(model.rms_epsilon),
    )
    class_zero = Float32[1 0]

    # When: the same cached backward used by the ordinary CPU training step returns its gradient.
    backward = Kamerton._compute_enzyme_cached_backward(
        backend,
        params,
        forward.cache,
        class_zero,
        loss_kind;
        capture = Val(true),
    )

    # Then: rounding the probability before subtracting one would incorrectly produce bed0.
    @test reinterpret(UInt16, forward.output) == UInt16[0x0000 0xbec0]
    @test backward.output_gradient isa Matrix{Core.BFloat16}
    @test reinterpret(UInt16, backward.output_gradient) == UInt16[0xbed1 0x3ed1]
    @test isfinite(backward.loss)
    @test !Base.mightalias(forward.output, backward.output_gradient)
    @test !Base.mightalias(class_zero, backward.output_gradient)
end
