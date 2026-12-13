# Shared backend-neutral unit tests for CpuBlasBackend compute contracts,
# loss/gradient record helpers, and fail-closed Q8 refusal diagnostics.

struct _StubQ8RefusalBackend <: Kamerton.AbstractComputeBackend
    refusal::Union{Nothing,String}
end

function Kamerton.backend_capabilities(backend::_StubQ8RefusalBackend)
    return (;
        backend_kind = :stub_q8_refusal,
        julia_threads = 1,
        julia_threads_basis = "direct_invocation",
        blas_threads = nothing,
        blas_kernel_set = nothing,
        matrix_mechanism = :stub_q8_refusal,
        subnormal_flush_policy = :ieee_subnormal_preserved,
        blockwise_q8_supported = false,
        blockwise_q8_refusal = backend.refusal,
        dtypes = (Core.BFloat16, Float32),
    )
end

@testset "Should preserve scalar casts, zeros, GEMM layouts, finiteness, and row-major packing when CpuBlasBackend runs" begin
    # Given: typed host scalars/arrays, small matrices, and finite vs non-finite inputs
    backend = Kamerton.cpu_blas_backend()
    kbf = Kamerton.BFloat16(UInt16(0x3fc0))
    cbf = reinterpret(Core.BFloat16, UInt16(0x3fc0))
    left = Float32[1.0f0 2.0f0; 3.0f0 4.0f0]
    right_nt = Float32[5.0f0 6.0f0; 7.0f0 8.0f0]
    right_nn = Float32[5.0f0 7.0f0; 6.0f0 8.0f0]
    left_tn = Float32[1.0f0 3.0f0; 2.0f0 4.0f0]

    # When: scalar casts, zero constructors, all three GEMM layouts, finiteness, and row-major helpers execute
    same_f32 = Kamerton.compute_cast_scalar(Float32, 1.5f0)
    same_cbf = Kamerton.compute_cast_scalar(Core.BFloat16, cbf)
    kbf_to_cbf = Kamerton.compute_cast_scalar(Core.BFloat16, kbf)
    cbf_to_kbf = Kamerton.compute_cast_scalar(Kamerton.BFloat16, cbf)
    kbf_to_f32 = Kamerton.compute_cast_scalar(Float32, kbf)
    kbf_to_f64 = Kamerton.compute_cast_scalar(Float64, kbf)
    zero_f32 = Kamerton._compute_zero_scalar(Float32)
    zero_cbf = Kamerton._compute_zero_scalar(Core.BFloat16)
    zeros_f32 = Kamerton.compute_zeros_like(Float32[1.0f0, -2.0f0])
    zeros_cbf = Kamerton.compute_zeros_like(Core.BFloat16[cbf, cbf])
    gemm_nt = Kamerton.backend_gemm_f32_nt(backend, left, right_nt)
    gemm_nn = Kamerton.backend_gemm_f32_nn(backend, left, right_nn)
    gemm_tn = Kamerton.backend_gemm_f32_tn(backend, left_tn, right_nn)
    finite_ok = Kamerton.compute_all_finite(left, Core.BFloat16[cbf], nothing)
    finite_nan_f32 = Kamerton.compute_all_finite(Float32[1.0f0, NaN32])
    finite_inf_bf16 = Kamerton.compute_all_finite(
        Core.BFloat16[cbf, reinterpret(Core.BFloat16, UInt16(0x7f80))],
    )
    packed = Kamerton.matrix_from_row_major(Float32[1, 2, 3, 4, 5, 6], 2, 3)
    unpacked = Kamerton.row_major_from_matrix(packed)
    shape_err =
        captured_test_failure(() -> Kamerton.matrix_from_row_major(Float32[1, 2, 3], 2, 2))

    # Then: casts, zeros, GEMM layouts, finiteness checks, and row-major packing match exact contracts
    @test same_f32 === 1.5f0
    @test same_cbf === cbf
    @test kbf_to_cbf === cbf
    @test cbf_to_kbf == kbf
    @test kbf_to_f32 === 1.5f0
    @test kbf_to_f64 === 1.5
    @test zero_f32 === 0.0f0
    @test reinterpret(UInt16, zero_cbf) == UInt16(0)
    @test zeros_f32 == Float32[0.0f0, 0.0f0]
    @test reinterpret.(UInt16, zeros_cbf) == UInt16[0, 0]
    @test gemm_nt == Float32[17.0f0 23.0f0; 39.0f0 53.0f0]
    @test gemm_nn == gemm_nt
    @test gemm_tn == gemm_nt
    @test_throws MethodError Kamerton.backend_gemm_f32_nt(
        backend,
        Float64[1.0 2.0; 3.0 4.0],
        Float64[5.0 6.0; 7.0 8.0],
    )
    @test_throws MethodError Kamerton.backend_gemm_f32_nn(
        backend,
        Float64[1.0 2.0; 3.0 4.0],
        Float64[5.0 6.0; 7.0 8.0],
    )
    @test_throws MethodError Kamerton.backend_gemm_f32_tn(
        backend,
        Float64[1.0 2.0; 3.0 4.0],
        Float64[5.0 6.0; 7.0 8.0],
    )
    @test_throws MethodError Kamerton.backend_gemm_f32_nt!(
        backend,
        zeros(Float32, 2, 2),
        Float64[1.0 2.0; 3.0 4.0],
        Float64[5.0 6.0; 7.0 8.0],
    )
    @test finite_ok
    @test !finite_nan_f32
    @test !finite_inf_bf16
    @test packed == Float32[1 2 3; 4 5 6]
    @test unpacked == Float32[1, 2, 3, 4, 5, 6]
    @test shape_err isa EngineError
    @test shape_err.code === :invalid_shape
end

@testset "Should match forward losses and canonical gradient TensorRecords when CpuBlasBackend evaluates compute_forward [output_bias=$output_bias]" for output_bias in
                                                                                                                                                         (
    true,
    false,
)
    # Given: a deterministic one-block model registry placed on CpuBlasBackend with synthetic inputs and targets
    backend = Kamerton.cpu_blas_backend()
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(2),
        model_width = UInt64(2),
        intermediate_width = UInt64(3),
        output_width = UInt64(2),
        block_count = UInt64(1),
        output_bias,
        rms_epsilon = 1.0f-5,
    )
    registry = Kamerton.initialize_parameters(model, test_initialization_input(7))
    params = Kamerton.compute_parameters_from_registry(model, registry)
    input = Float32[0.5f0 -0.25f0; -0.75f0 0.125f0]
    mse_target = Float32[0.25f0 -0.5f0; 0.0f0 0.75f0]
    onehot_target = Float32[1.0f0 0.0f0; 0.0f0 1.0f0]

    # When: parameter zeroing, host copy, MSE/softmax-CE losses, and gradient record serialization execute
    zeroed = Kamerton.compute_zero_parameters(params)
    host_copy = Kamerton.compute_parameters_to_host(backend, params)
    rms_eps = Float32(model.rms_epsilon)
    fwd = Kamerton.compute_graph_forward(backend, params, input, rms_eps)
    mse_direct = Kamerton.compute_mse_loss(fwd.output, mse_target)
    mse_graph =
        Kamerton.compute_graph_loss(backend, params, input, mse_target, Val(:mse), rms_eps)
    ce_direct = Kamerton.compute_softmax_ce_loss(fwd.output, onehot_target)
    ce_graph = Kamerton.compute_graph_loss(
        backend,
        params,
        input,
        onehot_target,
        Val(:softmax_cross_entropy),
        rms_eps,
    )
    records = Kamerton.compute_gradient_records(model, params)

    # Then: zeroed/copied parameters, losses, and canonical TensorRecords preserve shapes, order, and exact values
    @test all(iszero, zeroed.input_weight)
    @test all(iszero, zeroed.final_scale)
    @test all(iszero, zeroed.output_weight)
    @test all(iszero, only(zeroed.blocks).up_weight)
    @test output_bias ? all(iszero, zeroed.output_bias) : zeroed.output_bias === nothing
    @test host_copy.input_weight == params.input_weight
    @test host_copy.output_weight == params.output_weight
    @test output_bias ? (host_copy.output_bias == params.output_bias) :
          (host_copy.output_bias === nothing)
    @test Kamerton.compute_mse_loss(Float32[1 3; 5 7], Float32[1 1; 1 1]) === 14.0f0
    @test Kamerton.compute_mse_loss(
        Kamerton.compute_cast(Core.BFloat16, Float32[1 3; 5 7]),
        Kamerton.compute_cast(Core.BFloat16, Float32[1 1; 1 1]),
    ) === 14.0f0
    @test Kamerton.compute_softmax_ce_loss(Float32[0 0; 0 0], Float32[1 0; 0 1]) ===
          log1p(1.0f0)
    @test mse_graph === mse_direct
    @test ce_graph === ce_direct
    @test isfinite(mse_graph) && mse_graph > 0.0f0
    @test isfinite(ce_graph) && ce_graph > 0.0f0
    @test length(records) == length(registry)
    @test [rec.name for rec in records] == [entry.descriptor.name.canonical_name for entry in registry]
    @test first(records).shape == (UInt64(2), UInt64(2))
    @test first(records).dtype === Kamerton.FP32
    @test reinterpret(Float32, Kamerton._payload_bytes(first(records))) ==
          Kamerton.row_major_from_matrix(params.input_weight)
    if output_bias
        @test last(records).name == "output_projection.bias"
        @test last(records).shape == (UInt64(2),)
        @test reinterpret(Float32, Kamerton._payload_bytes(last(records))) ==
              params.output_bias
    else
        @test last(records).name == "output_projection.weight"
        @test last(records).shape == (UInt64(2), UInt64(2))
    end
end

@testset "Should square the gradient before weighting it when the Julia CPU computes the AdamW second moment" begin
    # Given: a binary32 input for which the two multiplication orders differ by one ULP.
    gradient = reinterpret(Float32, UInt32(0x3d00000b))
    gradients = Float32[gradient]
    beta_two = 0.999f0

    # When: the whole-array optimizer updates one active element with no prior moment.
    update = Kamerton.compute_adamw_update(
        Float32[1],
        gradients,
        Float32[0],
        Float32[0],
        Float32[0.9],
        Float32[beta_two],
        Bool[true];
        beta_one = 0.9f0,
        beta_two,
        learning_rate = 0.01f0,
        optimizer_epsilon = 1.0f-8,
        decay_multiplier = 1.0f0,
    )

    # Then: this CPU case distinguishes square-first from an early multiplication by the weight.
    @test update.all_finite
    @test reinterpret(UInt32, only(update.second_moments)) == UInt32(0x35831217)
    weighted_first = ((1.0f0 - beta_two) * gradient) * gradient
    @test reinterpret(UInt32, weighted_first) == UInt32(0x35831216)
    @test gradients == Float32[gradient]
end

@testset "Should report default and explicit Q8 refusal reasons and reject mismatched moment storage when compute_optimizer checks invariants" begin
    # Given: stub backends without Q8 support (default and custom refusal) and a mismatched moment storage pair
    default_backend = _StubQ8RefusalBackend(nothing)
    custom_backend = _StubQ8RefusalBackend("custom_q8_refusal_reason")
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(2),
        model_width = UInt64(2),
        intermediate_width = UInt64(2),
        output_width = UInt64(2),
        block_count = UInt64(1),
        output_bias = false,
        rms_epsilon = 1.0f-5,
    )
    registry = Kamerton.initialize_parameters(model, test_initialization_input(11))
    entry = registry[1]
    descriptor = entry.descriptor
    elem_count = Int(descriptor.shape.checked_element_count)
    mismatched_state = Kamerton.OptimizerParameterMomentState(
        descriptor,
        Kamerton.Binary32MomentStorage(
            Kamerton._float32_storage(zeros(Float32, elem_count)),
            Val(:owned),
        ),
        Kamerton._q8_storage(:second, zeros(UInt8, elem_count), zeros(Float32, 1)),
    )

    # When: Q8 capability refusals and mismatched storage pair dispatch are evaluated
    default_msg = Kamerton.compute_blockwise_q8_refusal(default_backend)
    custom_msg = Kamerton.compute_blockwise_q8_refusal(custom_backend)
    refused_err = captured_test_failure(
        () -> Kamerton._require_blockwise_q8_supported(default_backend),
    )
    mismatch_err = captured_test_failure(
        () -> Kamerton._compute_place_moment_entry(
            Kamerton.cpu_blas_backend(),
            mismatched_state,
        ),
    )

    # Then: Q8 refusals preserve fallback/custom text and mixed storage pairs fail closed with OptimizerError
    @test default_msg == "blockwise_q8_storage_unavailable_under_ftz_daz"
    @test custom_msg == "custom_q8_refusal_reason"
    @test refused_err isa CapabilityRefused
    @test refused_err.message == "blockwise_q8_storage_unavailable_under_ftz_daz"
    @test mismatch_err isa OptimizerError
    @test mismatch_err.code === :state_representation_mismatch
end

@testset "Should decode sticky RUN status words and round-trip resident optimizer state when compute_train host contracts run" begin
    # Given: sticky status words across ok, nonfinite, and subnormal domains plus AdamW32 and Q8 states
    backend = Kamerton.cpu_blas_backend()
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(2),
        model_width = UInt64(2),
        # A 2 × 2048 matrix allocates real blockwise moments, not the FP32 fallback.
        intermediate_width = UInt64(2048),
        output_width = UInt64(2),
        block_count = UInt64(1),
        output_bias = true,
        rms_epsilon = 1.0f-5,
    )
    registry = Kamerton.initialize_parameters(model, test_initialization_input(13))
    other_registry = Kamerton.initialize_parameters(model, test_initialization_input(17))
    opt_f32 = Kamerton.OptimizerConfiguration(;
        optimizer_variant = :adamw32,
        variant_payload = Kamerton.OptimizerVariantPayload(),
        learning_rate = 1.0e-3,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1.0e-8,
        weight_decay = 0.01,
    )
    opt_q8 = Kamerton.OptimizerConfiguration(;
        optimizer_variant = :hybrid_blockwise_adamw8bit,
        variant_payload = Kamerton.OptimizerVariantPayload(),
        learning_rate = 1.0e-3,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1.0e-8,
        weight_decay = 0.01,
    )
    init_rec = test_initialization_record(model; seed = 13, optimizer = opt_f32)
    ledger = Kamerton.NeuronResetGenerationLedger(init_rec.sha256, ())
    state_f32 = Kamerton.create_state(opt_f32, model, registry)
    state_q8 = Kamerton.create_state(opt_q8, model, registry)
    cfg_f32 = Kamerton.ConfigurationRecord(;
        contract_id = Kamerton.CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = Kamerton.WorkloadConfiguration(;
            batch_size = UInt64(1),
            loss_identity = :mean_squared_error,
        ),
        optimizer_configuration = opt_f32,
        execution_configuration = cpu_blas_test_execution("compute_train_test"),
    )
    owner = Kamerton.compute_load_training(
        backend,
        cfg_f32,
        registry,
        Kamerton.OptimizerStateAndLedger(state_f32, ledger);
        initialization = init_rec,
    )
    staged_batch = Kamerton.compute_place_training_batch(
        owner,
        Kamerton._runner_canonical_tensor_view(
            Float32[0.25f0, -0.5f0],
            (UInt64(1), UInt64(2)),
            Kamerton.FP32,
        ),
        Kamerton._runner_canonical_tensor_view(
            Float32[0.5f0, 0.25f0],
            (UInt64(1), UInt64(2)),
            Kamerton.FP32,
        ),
    )
    @test staged_batch isa Kamerton.ComputeStagedBatchSlot && isimmutable(staged_batch)
    @test !hasproperty(staged_batch, :input) && !hasproperty(staged_batch, :target)
    freeze = Kamerton.OptimizerFreezeSelection(model)
    bias = Kamerton._COMPUTE_RUN_STATUS_SUBNORMAL_BIAS

    # When: sticky status decoding, state placement/materialization, and admission guards execute
    ok_zero = Kamerton._compute_decode_run_status_word(Int64(0))
    ok_five = Kamerton._compute_decode_run_status_word(Int64(5))
    nf_zero = Kamerton._compute_decode_run_status_word(Int64(-1))
    nf_one = Kamerton._compute_decode_run_status_word(Int64(-2))
    sub_two = Kamerton._compute_decode_run_status_word(-(Int64(3) + bias))
    placed_f32 = Kamerton.compute_place_optimizer_state(
        backend,
        model,
        opt_f32,
        registry.parameter_generation_id,
        state_f32,
        ledger,
    )
    round_f32 =
        Kamerton.compute_optimizer_state_to_host(backend, model, opt_f32, placed_f32)
    placed_q8 = Kamerton.compute_place_optimizer_state(
        backend,
        model,
        opt_q8,
        registry.parameter_generation_id,
        state_q8,
        ledger,
    )
    round_q8 = Kamerton.compute_optimizer_state_to_host(backend, model, opt_q8, placed_q8)
    bad_count_err = captured_test_failure(
        () -> Kamerton.compute_train_run!(owner, (staged_batch,), freeze; count = 0),
    )
    empty_batch_err = captured_test_failure(
        () -> Kamerton.compute_train_run!(owner, (), freeze; count = 1),
    )
    bad_id_err = captured_test_failure(
        () -> Kamerton.compute_train_run!(
            owner,
            (staged_batch,),
            freeze;
            count = 1,
            batch_identities = (),
        ),
    )
    missing_id_err = captured_test_failure(
        () -> Kamerton.compute_train_run!(
            owner,
            ((; input = zeros(Float32, 1, 2), target = zeros(Float32, 1, 2)),),
            freeze;
            count = 1,
        ),
    )
    missing_init_err = captured_test_failure(
        () -> Kamerton.compute_load_training(
            backend,
            cfg_f32,
            registry,
            Kamerton.OptimizerStateAndLedger(state_f32, ledger),
        ),
    )
    crossed_gen_err = captured_test_failure(
        () -> Kamerton.compute_load_training(
            backend,
            cfg_f32,
            other_registry,
            Kamerton.OptimizerStateAndLedger(state_f32, ledger);
            initialization = init_rec,
        ),
    )
    q8_invalid_err = captured_test_failure(
        () -> Kamerton.compute_place_optimizer_state(
            _StubQ8RefusalBackend(nothing),
            model,
            opt_q8,
            other_registry.parameter_generation_id,
            state_q8,
            ledger,
        ),
    )
    q8_refuse_err = captured_test_failure(
        () -> Kamerton.compute_place_optimizer_state(
            _StubQ8RefusalBackend(nothing),
            model,
            opt_q8,
            registry.parameter_generation_id,
            state_q8,
            ledger,
        ),
    )

    # Then: status decoding is exact across all domains, state round-trips bit-exact, and invalid calls fail closed
    @test ok_zero == (:ok, 0)
    @test ok_five == (:ok, 5)
    @test nf_zero == (:nonfinite, 0)
    @test nf_one == (:nonfinite, 1)
    @test sub_two == (:subnormal, 2)
    @test round_f32.optimizer_state == state_f32
    @test round_q8.optimizer_state == state_q8
    @test owner.transfer_counts.full_payload_uploads == UInt64(1)
    @test bad_count_err isa ConfigurationError
    @test empty_batch_err isa ConfigurationError
    @test bad_id_err isa ConfigurationError
    @test missing_id_err isa OptimizerError &&
          missing_id_err.code === :invalid_phase_authority
    @test missing_init_err isa OptimizerError &&
          missing_init_err.code === :invalid_phase_authority
    @test crossed_gen_err isa OptimizerError &&
          crossed_gen_err.code === :parameter_generation_mismatch
    @test q8_invalid_err isa OptimizerError &&
          q8_invalid_err.code === :parameter_generation_mismatch
    @test q8_refuse_err isa CapabilityRefused
    @test Kamerton.backend_capabilities(backend).beta_product_ftz_disclosure === nothing
end

isdefined(@__MODULE__, :assert_compute_prediction_owner_contract) ||
    include("compute_prediction_owner_tests.jl")

@testset "Should match GRAPH-001 forward and fail closed when CpuBlasBackend runs ComputePredictionOwner" begin
    # Given: host fallback backend without vendor runtimes
    backend = Kamerton.cpu_blas_backend()

    # When: unified resident prediction owner executes BF16 and FP32 parity and refusal controls
    assert_compute_prediction_owner_contract(backend)

    # Then: no vendor runtime is loaded during host prediction execution
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
