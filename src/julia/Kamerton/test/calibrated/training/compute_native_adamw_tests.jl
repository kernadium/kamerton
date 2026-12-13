# Native-shape ComputeBinary32Moments, cohort-check bypass safety, atomic rollback,
# checkpoint wire byte parity, and SubArray generic verification.

function _native_adamw_test_fixture()
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(4),
        model_width = UInt64(4),
        intermediate_width = UInt64(6),
        output_width = UInt64(2),
        block_count = UInt64(2),
        output_bias = true,
        rms_epsilon = 1.0f-5,
    )
    optimizer = Kamerton.OptimizerConfiguration(;
        optimizer_variant = :adamw32,
        variant_payload = Kamerton.OptimizerVariantPayload(),
        learning_rate = 0.01,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1.0e-8,
        weight_decay = 0.1,
    )
    params_reg = Kamerton.initialize_parameters(model, test_initialization_input(47))
    init_rec =
        test_initialization_record(model; seed = 47, optimizer, parameters = params_reg)
    opt_state = Kamerton.create_state(optimizer, model, params_reg)
    ledger = Kamerton.NeuronResetGenerationLedger(init_rec.sha256)
    return model, optimizer, params_reg, init_rec, opt_state, ledger
end

@testset "Should refuse bad beta products with atomic rollback through whole-model optimizer step when check_cohorts bypasses per-entry rechecks [$bad_case]" for (
    bad_case,
    bad_bp1,
    bad_bp2,
    bad_beta1,
) in (
    ("nan_beta_one", 1.0f0, 1.0f0, NaN32),
    ("neg_beta_one", 1.0f0, 1.0f0, -0.1f0),
    ("unit_beta_one", 1.0f0, 1.0f0, 1.0f0),
    ("neg_zero_bp1", -0.0f0, 1.0f0, 0.9f0),
    ("inf_bp2", 1.0f0, Inf32, 0.9f0),
)
    # Given: a placed native-shape whole-model resident optimizer state with one corrupted beta/product entry.
    backend = Kamerton.cpu_blas_backend()
    model, optimizer, params_reg, _, opt_state, ledger = _native_adamw_test_fixture()
    gen = Kamerton.parameter_registry_generation(params_reg)
    resident = Kamerton.compute_place_optimizer_state(
        backend,
        model,
        optimizer,
        gen,
        opt_state,
        ledger,
    )
    params_t = Kamerton._compute_params_to_tuple(
        Kamerton.compute_parameters_from_registry(model, params_reg),
    )
    grads_t = map(arr -> fill(0.125f0, size(arr)), params_t)
    specs = Kamerton._compute_parameter_cohort_specs(model)
    active = Kamerton._compute_active_cohort_mask(
        model,
        Kamerton.OptimizerFreezeSelection(model, UInt64[]),
    )
    first_bp = copy(resident.first_beta_products)
    second_bp = copy(resident.second_beta_products)
    first_bp[1] = bad_bp1
    second_bp[1] = bad_bp2
    hyper = Kamerton._ComputeOptimizerHyperparameters(
        bad_beta1,
        Float32(optimizer.beta_two),
        Float32(optimizer.learning_rate),
        Float32(optimizer.optimizer_epsilon),
        Float32(optimizer.learning_rate * optimizer.weight_decay),
    )
    params_before = deepcopy(params_t)
    moments_before = deepcopy(resident.moments)
    bp1_before = copy(first_bp)
    bp2_before = copy(second_bp)

    # When: _compute_whole_model_optimizer_step and _compute_commit_optimizer_state! execute with bad beta input.
    cand_p, cand_m, cand_bp1, cand_bp2, step_ok =
        Kamerton._compute_whole_model_optimizer_step(
            params_t,
            grads_t,
            resident.moments,
            first_bp,
            second_bp,
            active,
            resident.codebooks,
            specs,
            hyper,
        )
    Kamerton._compute_commit_optimizer_state!(
        step_ok,
        params_t,
        cand_p,
        resident.moments,
        cand_m,
        first_bp,
        cand_bp1,
        second_bp,
        cand_bp2,
    )

    # Then: step_ok is false and every parameter, moment, and beta-product word remains untouched (atomic rollback).
    @test !step_ok
    @test all(
        reinterpret(UInt32, a) == reinterpret(UInt32, b) for
        (a, b) in zip(params_t, params_before)
    )
    @test all(
        reinterpret(UInt32, m.first) == reinterpret(UInt32, b.first) &&
            reinterpret(UInt32, m.second) == reinterpret(UInt32, b.second) for
        (m, b) in zip(resident.moments, moments_before)
    )
    @test reinterpret(UInt32, first_bp) == reinterpret(UInt32, bp1_before)
    @test reinterpret(UInt32, second_bp) == reinterpret(UInt32, bp2_before)
end

@testset "Should round-trip canonical TensorPack wire bytes bit-for-bit when ComputeBinary32Moments uses native matrix layout" begin
    # Given: a 2-block AdamW32 model, initial optimizer state, gradients, and a partial freeze selection.
    backend = Kamerton.cpu_blas_backend()
    model, optimizer, params_reg, _, opt_state, ledger = _native_adamw_test_fixture()
    gen = Kamerton.parameter_registry_generation(params_reg)
    resident = Kamerton.compute_place_optimizer_state(
        backend,
        model,
        optimizer,
        gen,
        opt_state,
        ledger,
    )
    plan = Kamerton.plan_parameter_shapes(model)
    grad_views = Dict{String,Kamerton.TensorView}(
        desc.name.canonical_name => begin
            n = Int(desc.shape.checked_element_count)
            vals = Float32[((i % 11) - 5) * 0.0625f0 for i = 1:n]
            Kamerton._runner_canonical_tensor_view(
                vals,
                desc.shape.dimensions,
                Kamerton.FP32,
            )
        end for desc in plan
    )
    grad_reg = Kamerton.GradientRegistry(params_reg, grad_views, Val(:owned))
    freeze = Kamerton.OptimizerFreezeSelection(model, UInt64[1])
    req = Kamerton.OptimizerStepRequest(
        params_reg,
        grad_reg,
        opt_state,
        freeze,
        Kamerton._OptimizerOnlyContext(),
    )

    # When: native-shape compute_apply_optimizer_step runs vs flat row-major OPT-STATE-001 reference and round-trips through TensorPack bytes.
    cand_compute = Kamerton.compute_apply_optimizer_step(backend, model, optimizer, req)
    wire_params_compute = Kamerton.write_tensor_pack(
        Kamerton._engine_state_records(cand_compute.parameter_registry),
    )
    wire_opt_compute = Kamerton.write_tensor_pack(
        Kamerton._optimizer_state_records(cand_compute.optimizer_state, model),
    )
    placed_again = Kamerton.compute_place_optimizer_state(
        backend,
        model,
        optimizer,
        cand_compute.optimizer_state.parameter_generation_id,
        cand_compute.optimizer_state,
        ledger,
    )
    roundtrip_state =
        Kamerton.compute_optimizer_state_to_host(backend, model, optimizer, placed_again).optimizer_state
    wire_opt_roundtrip = Kamerton.write_tensor_pack(
        Kamerton._optimizer_state_records(roundtrip_state, model),
    )
    specs = Kamerton._compute_parameter_cohort_specs(model)
    active_cohorts = Kamerton._compute_active_cohort_mask(model, freeze)
    b1, b2 = Float32(optimizer.beta_one), Float32(optimizer.beta_two)
    lr, eps = Float32(optimizer.learning_rate), Float32(optimizer.optimizer_epsilon)
    decay_f = Float32(lr * Float32(optimizer.weight_decay))
    ref_bp1 = ifelse.(active_cohorts, Float32.(1.0f0 .* b1), 1.0f0)
    ref_bp2 = ifelse.(active_cohorts, Float32.(1.0f0 .* b2), 1.0f0)
    cohorts_ref = Kamerton._ComputeCohortVectors(ref_bp1, ref_bp2, active_cohorts)
    ref_params_list = Vector{Float32}[]
    ref_moments = Kamerton.OptimizerParameterMomentState[]
    for (idx, (entry, ps)) in enumerate(zip(params_reg, opt_state.parameter_states))
        spec = specs[idx]
        cb1, cb2, cact = Kamerton._compute_slice_cohort_vectors(cohorts_ref, spec)
        p_v = Vector{Float32}(Kamerton.parameter_values(entry))
        g_v = Float32[((i % 11) - 5) * 0.0625f0 for i = 1:length(p_v)]
        m1_v = Vector{Float32}(Kamerton.binary32_values(ps.first_moment))
        m2_v = Vector{Float32}(Kamerton.binary32_values(ps.second_moment))
        dec = spec.uses_weight_decay ? Float32(1.0f0 - decay_f) : 1.0f0
        ref_step = Kamerton.compute_adamw_update(
            p_v,
            g_v,
            m1_v,
            m2_v,
            cb1,
            cb2,
            cact;
            beta_one = b1,
            beta_two = b2,
            learning_rate = lr,
            optimizer_epsilon = eps,
            decay_multiplier = dec,
        )
        push!(ref_params_list, ref_step.parameters)
        push!(
            ref_moments,
            Kamerton.OptimizerParameterMomentState(
                plan[idx],
                Kamerton.Binary32MomentStorage(
                    Kamerton._float32_storage(ref_step.first_moments),
                    Val(:owned),
                ),
                Kamerton.Binary32MomentStorage(
                    Kamerton._float32_storage(ref_step.second_moments),
                    Val(:owned),
                ),
            ),
        )
    end
    ref_reg = Kamerton._parameter_registry_from_values(
        model,
        ref_params_list,
        cand_compute.optimizer_state.parameter_generation_id,
    )
    ref_ages = Kamerton.UpdateCohortAgeState(
        Kamerton._float32_storage(ref_bp1),
        Kamerton._float32_storage(ref_bp2),
        UInt64(1),
        Val(:owned),
    )
    ref_opt_state = Kamerton.OptimizerState(
        :adamw32,
        Tuple(ref_moments),
        ref_ages,
        cand_compute.optimizer_state.parameter_generation_id,
        Val(:owned),
    )
    wire_params_ref = Kamerton.write_tensor_pack(Kamerton._engine_state_records(ref_reg))
    wire_opt_ref =
        Kamerton.write_tensor_pack(Kamerton._optimizer_state_records(ref_opt_state, model))

    # Then: resident binary32 moments hold native 2D weight shapes and checkpoint TensorPack wire bytes match bit-for-bit.
    @test all(
        length(plan[i].shape.dimensions) == 2 ?
        (
            resident.moments[i].first isa Matrix{Float32} &&
            size(resident.moments[i].first) == Tuple(Int.(plan[i].shape.dimensions))
        ) : (resident.moments[i].first isa Vector{Float32}) for i in eachindex(plan)
    )
    @test wire_params_compute == wire_params_ref
    @test wire_opt_compute == wire_opt_ref
    @test wire_opt_roundtrip == wire_opt_ref
end

@testset "Should execute fused compute_adamw_update generically when given strided SubArray matrices and reshaped cohort views" begin
    # Given: strided non-contiguous 2D SubArray views and reshaped (rows, 1) and (1, cols) cohort views.
    p_d = Float32[0.5 -0.25 0.75; -1.0 0.25 0.5]
    g_d = Float32[0.125 -0.5 0.25; -0.25 0.75 -0.125]
    m1_d = Float32[0.0625 -0.125 0.25; -0.0625 0.125 -0.25]
    m2_d = Float32[0.25 0.5 0.125; 0.75 0.25 0.5]
    p_buf, g_buf = fill(9.0f0, 4, 6), fill(-9.0f0, 4, 6)
    m1_buf, m2_buf = fill(7.0f0, 4, 6), fill(7.0f0, 4, 6)
    p_v = @view p_buf[1:2:end, 1:2:end]
    g_v = @view g_buf[1:2:end, 1:2:end]
    m1_v = @view m1_buf[1:2:end, 1:2:end]
    m2_v = @view m2_buf[1:2:end, 1:2:end]
    p_v .= p_d
    g_v .= g_d
    m1_v .= m1_d
    m2_v .= m2_d
    bp1_row = reshape(Float32[0.9f0, 0.81f0], 2, 1)
    bp2_row = reshape(Float32[0.999f0, 0.998001f0], 2, 1)
    act_row = reshape(Bool[true, false], 2, 1)

    # When: fused compute_adamw_update runs on 2D SubArray views vs equivalent flat 1D row-major vectors.
    res_view = Kamerton.compute_adamw_update(
        p_v,
        g_v,
        m1_v,
        m2_v,
        bp1_row,
        bp2_row,
        act_row;
        beta_one = 0.9f0,
        beta_two = 0.999f0,
        learning_rate = 0.01f0,
        optimizer_epsilon = 1.0f-8,
        decay_multiplier = 0.999f0,
    )
    res_flat = Kamerton.compute_adamw_update(
        Kamerton.row_major_from_matrix(p_d),
        Kamerton.row_major_from_matrix(g_d),
        Kamerton.row_major_from_matrix(m1_d),
        Kamerton.row_major_from_matrix(m2_d),
        repeat(vec(bp1_row); inner = 3),
        repeat(vec(bp2_row); inner = 3),
        repeat(vec(act_row); inner = 3);
        beta_one = 0.9f0,
        beta_two = 0.999f0,
        learning_rate = 0.01f0,
        optimizer_epsilon = 1.0f-8,
        decay_multiplier = 0.999f0,
    )
    # Also verify direct compute_adamw_update still refuses bad bp1 by default (check_cohorts=true).
    bad_direct = Kamerton.compute_adamw_update(
        p_v,
        g_v,
        m1_v,
        m2_v,
        reshape(Float32[1.0f0, 0.81f0], 2, 1),
        bp2_row,
        act_row;
        beta_one = 0.9f0,
        beta_two = 0.999f0,
        learning_rate = 0.01f0,
        optimizer_epsilon = 1.0f-8,
        decay_multiplier = 0.999f0,
    )

    # Then: 2D SubArray outputs match 1D reference raw words bit-for-bit and direct bad-beta calls refuse.
    @test res_view.all_finite && res_flat.all_finite
    @test !bad_direct.all_finite
    @test reinterpret(UInt32, Kamerton.row_major_from_matrix(res_view.parameters)) ==
          reinterpret(UInt32, res_flat.parameters)
    @test reinterpret(UInt32, Kamerton.row_major_from_matrix(res_view.first_moments)) ==
          reinterpret(UInt32, res_flat.first_moments)
    @test reinterpret(UInt32, Kamerton.row_major_from_matrix(res_view.second_moments)) ==
          reinterpret(UInt32, res_flat.second_moments)
end
