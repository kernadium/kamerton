# Reference stepping, fixture builders, and bit-exact state comparison helpers
# for whole-step compute_train_run! parity, rollback, and reset tests.

function _train_test_fixture(
    optimizer_variant::Symbol;
    loss_identity::Symbol = :mean_squared_error,
    output_bias::Bool = true,
    seed::Int = 19,
    model_width::Int = 4,
    intermediate_width::Int = 6,
    batch_size::Int = 2,
)
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(4),
        model_width = UInt64(model_width),
        intermediate_width = UInt64(intermediate_width),
        output_width = UInt64(3),
        block_count = UInt64(2),
        output_bias,
        rms_epsilon = 1.0f-5,
    )
    opt_cfg = Kamerton.OptimizerConfiguration(;
        optimizer_variant,
        variant_payload = Kamerton.OptimizerVariantPayload(),
        learning_rate = 1.0e-2,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1.0e-8,
        weight_decay = 0.05,
    )
    cfg = Kamerton.ConfigurationRecord(;
        contract_id = Kamerton.CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = Kamerton.WorkloadConfiguration(;
            batch_size = UInt64(batch_size),
            loss_identity,
        ),
        optimizer_configuration = opt_cfg,
        execution_configuration = cpu_blas_test_execution("compute_train_test"),
    )
    init_rec = test_initialization_record(model; seed, optimizer = opt_cfg)
    params = Kamerton.initialize_parameters(model, test_initialization_input(seed))
    state = Kamerton.create_state(opt_cfg, model, params)
    ledger = Kamerton.NeuronResetGenerationLedger(init_rec.sha256)
    return (;
        cfg,
        model,
        opt_cfg,
        init_rec,
        params,
        state_and_ledger = Kamerton.OptimizerStateAndLedger(state, ledger),
    )
end

function _train_quantized_state_fixture(seed)
    # A 4-by-1024 projection has 4096 weights, the first size stored in q8.
    fixture =
        _train_test_fixture(:hybrid_blockwise_adamw8bit; seed, intermediate_width = 1024)
    moments = fixture.state_and_ledger.optimizer_state.parameter_states
    @test any(row -> row.first_moment isa Kamerton.BlockwiseQ8MomentStorage, moments)
    return fixture
end

function _train_f32_tensor_view(mat::Matrix{Float32})
    return Kamerton._runner_canonical_tensor_view(
        Kamerton.row_major_from_matrix(mat),
        (UInt64(size(mat, 1)), UInt64(size(mat, 2))),
        Kamerton.FP32,
    )
end

function _train_u32_tensor_view(classes::Vector{UInt32})
    return Kamerton._runner_canonical_tensor_view(
        classes,
        (UInt64(length(classes)),),
        Kamerton.UINT32,
    )
end

function _train_test_source_views(loss_identity::Symbol)
    x1 = _train_f32_tensor_view(
        Float32[0.5f0 -0.25f0 0.75f0 -0.5f0; -0.5f0 0.25f0 -0.125f0 0.5f0],
    )
    x2 = _train_f32_tensor_view(
        Float32[-0.25f0 0.625f0 -0.375f0 0.25f0; 0.375f0 -0.5f0 0.5f0 -0.25f0],
    )
    if loss_identity === :mean_squared_error
        t1 = _train_f32_tensor_view(Float32[0.25f0 -0.5f0 0.125f0; -0.125f0 0.75f0 -0.25f0])
        t2 = _train_f32_tensor_view(Float32[-0.375f0 0.25f0 0.5f0; 0.5f0 -0.25f0 -0.125f0])
    else
        t1 = _train_u32_tensor_view(UInt32[0, 1])
        t2 = _train_u32_tensor_view(UInt32[2, 0])
    end
    return (x1, t1), (x2, t2)
end

function _train_test_batches(owner::Kamerton.ComputeTrainOwner)
    loss_identity = owner.configuration.workload_configuration.loss_identity
    (x1, t1), (x2, t2) = _train_test_source_views(loss_identity)
    b1 = Kamerton.compute_place_training_batch(owner, x1, t1)
    b2 = Kamerton.compute_place_training_batch(owner, x2, t2)
    ids = (
        (; input_sha256 = b1.input_sha256, target_sha256 = b1.target_sha256),
        (; input_sha256 = b2.input_sha256, target_sha256 = b2.target_sha256),
    )
    return (b1, b2), ids
end

_train_f32_bits(values) = reinterpret(UInt32, collect(values))

_train_load_owner(backend, fixture) = Kamerton.compute_load_training(
    backend,
    fixture.cfg,
    fixture.params,
    fixture.state_and_ledger;
    initialization = fixture.init_rec,
)

function _train_reference_one_step(
    backend,
    fixture,
    reg,
    state,
    batch,
    id_pair,
    freeze,
    ledger_sha::String,
    event_sha,
)
    model = fixture.model
    loss_kind = Kamerton._compute_loss_kind_from_configuration(fixture.cfg)
    p_dev = Kamerton.compute_place_parameters(
        backend,
        Kamerton.compute_parameters_from_registry(model, reg),
    )
    bwd = Kamerton.compute_graph_backward(
        backend,
        p_dev,
        batch.input,
        batch.target,
        loss_kind,
        Float32(model.rms_epsilon),
    )
    loss_val = Float32(only(Kamerton.backend_to_host(backend, bwd.loss)))
    grad_host = Kamerton.compute_parameters_to_host(backend, bwd.param_gradients)
    grad_views = Dict{String,Kamerton.TensorView}(
        rec.name => Kamerton._runner_canonical_tensor_view(
            Kamerton._float32_values(rec.payload_storage),
            rec.shape,
            Kamerton.FP32,
        ) for rec in Kamerton.compute_gradient_records(model, grad_host)
    )
    grad_reg = Kamerton.GradientRegistry(reg, grad_views, Val(:owned))
    step_req = Kamerton.OptimizerStepRequest(
        reg,
        grad_reg,
        state,
        freeze,
        Kamerton._OptimizerOnlyContext(),
    )
    cand = Kamerton.compute_apply_optimizer_step(backend, model, fixture.opt_cfg, step_req)
    sources = Kamerton._OptimizerPhaseSources(
        fixture.cfg,
        id_pair.input_sha256,
        id_pair.target_sha256,
        fixture.init_rec.sha256,
        ledger_sha,
        event_sha,
    )
    next_gen = Kamerton._optimizer_resident_apply_generation(
        sources,
        state.parameter_generation_id,
        state.cohort_ages.update_count + UInt64(1),
        freeze,
    )
    next_reg = Kamerton._parameter_registry_from_values(
        model,
        [Vector{Float32}(Kamerton.parameter_values(e)) for e in cand.parameter_registry],
        next_gen,
    )
    next_state = Kamerton.OptimizerState(
        cand.optimizer_state.optimizer_variant,
        cand.optimizer_state.parameter_states,
        cand.optimizer_state.cohort_ages,
        next_gen,
        Val(:owned),
    )
    return next_reg, next_state, loss_val
end

function _train_reference_step_by_step(
    owner::Kamerton.ComputeTrainOwner,
    fixture,
    batches,
    ids,
    freeze::Kamerton.OptimizerFreezeSelection,
    count::Int;
    start_params = fixture.params,
    start_state = fixture.state_and_ledger,
    last_reset_event = nothing,
)
    backend = owner.backend
    reg, state = start_params, start_state.optimizer_state
    ledger = start_state.neuron_reset_generation_ledger
    ledger_sha = bytes2hex(
        Kamerton.sha256(Kamerton._encode_neuron_reset_ledger(fixture.model, ledger)),
    )
    event_sha = if last_reset_event === nothing
        nothing
    elseif hasproperty(last_reset_event, :event_sha256)
        last_reset_event.event_sha256
    else
        bytes2hex(Kamerton.sha256(Kamerton._encode_reset_event(last_reset_event)))
    end
    last_loss = 0.0f0
    for step_idx = 1:count
        slot = mod1(step_idx, length(batches))
        entry, _ = Kamerton._compute_resolve_staged_batch(owner, batches[slot], slot)
        reg, state, last_loss = _train_reference_one_step(
            backend,
            fixture,
            reg,
            state,
            entry,
            ids[slot],
            freeze,
            ledger_sha,
            event_sha,
        )
    end
    return (;
        parameter_registry = reg,
        state_and_ledger = Kamerton.OptimizerStateAndLedger(state, ledger),
        last_loss,
    )
end

function _train_unrolled_steps(
    backend,
    fixture,
    freeze,
    count::Int;
    start_params = fixture.params,
    start_state = fixture.state_and_ledger,
    last_reset_event = nothing,
)
    owner = Kamerton.compute_load_training(
        backend,
        fixture.cfg,
        start_params,
        start_state;
        initialization = fixture.init_rec,
        last_reset_event,
    )
    batches, ids = _train_test_batches(owner)
    for step_idx = 1:count
        slot = mod1(step_idx, length(batches))
        batch, id_pair = batches[slot], ids[slot]
        Kamerton.compute_train_step!(
            owner,
            batch,
            freeze;
            input_sha256 = id_pair.input_sha256,
            target_sha256 = id_pair.target_sha256,
        )
    end
    loss_val = Kamerton.compute_train_read_last_loss(owner)
    dumped = Kamerton.compute_train_dump_state(owner)
    return (; dumped.parameter_registry, dumped.state_and_ledger, last_loss = loss_val)
end

function _assert_dumped_states_bit_exact(actual, expected)
    @test actual.parameter_registry.parameter_generation_id ==
          expected.parameter_registry.parameter_generation_id
    @test length(actual.parameter_registry) == length(expected.parameter_registry)
    for (ea, ee) in zip(actual.parameter_registry, expected.parameter_registry)
        @test _train_f32_bits(Kamerton.parameter_values(ea)) ==
              _train_f32_bits(Kamerton.parameter_values(ee))
    end
    sa, se =
        actual.state_and_ledger.optimizer_state, expected.state_and_ledger.optimizer_state
    @test sa.optimizer_variant === se.optimizer_variant
    @test sa.parameter_generation_id == se.parameter_generation_id
    @test sa.cohort_ages.update_count == se.cohort_ages.update_count
    @test _train_f32_bits(Kamerton._cohort_products(sa.cohort_ages)[1]) ==
          _train_f32_bits(Kamerton._cohort_products(se.cohort_ages)[1])
    @test _train_f32_bits(Kamerton._cohort_products(sa.cohort_ages)[2]) ==
          _train_f32_bits(Kamerton._cohort_products(se.cohort_ages)[2])
    @test actual.state_and_ledger.neuron_reset_generation_ledger ==
          expected.state_and_ledger.neuron_reset_generation_ledger
    for (pa, pe) in zip(sa.parameter_states, se.parameter_states)
        if pa.first_moment isa Kamerton.Binary32MomentStorage
            @test _train_f32_bits(Kamerton.binary32_values(pa.first_moment)) ==
                  _train_f32_bits(Kamerton.binary32_values(pe.first_moment))
            @test _train_f32_bits(Kamerton.binary32_values(pa.second_moment)) ==
                  _train_f32_bits(Kamerton.binary32_values(pe.second_moment))
        else
            @test collect(Kamerton.q8_codes(pa.first_moment)) ==
                  collect(Kamerton.q8_codes(pe.first_moment))
            @test _train_f32_bits(Kamerton.q8_scales(pa.first_moment)) ==
                  _train_f32_bits(Kamerton.q8_scales(pe.first_moment))
            @test collect(Kamerton.q8_codes(pa.second_moment)) ==
                  collect(Kamerton.q8_codes(pe.second_moment))
            @test _train_f32_bits(Kamerton.q8_scales(pa.second_moment)) ==
                  _train_f32_bits(Kamerton.q8_scales(pe.second_moment))
        end
    end
    return nothing
end

function _train_source_artifact_payload(
    role::String,
    tensor_name::String,
    view::Kamerton.TensorView,
)
    bytes = write_tensor_pack((Kamerton._engine_tensor_record(tensor_name, view),))
    ref = Kamerton.RunnerArtifactReference(
        role,
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "$(role).tensorpack",
        UInt64(length(bytes)),
        bytes2hex(Kamerton.sha256(bytes)),
    )
    return Kamerton.RunnerArtifactPayload(ref, bytes)
end

function _compute_representation_tensorpack_sha256(
    name::String,
    values::Matrix{T},
) where {T<:Union{Float32,Core.BFloat16}}
    entry = (;
        name,
        dtype = T === Float32 ? Kamerton.FP32 : Kamerton.BF16,
        shape = map(UInt64, size(values)),
        payload = Kamerton._compute_cache_payload_bytes(
            Kamerton.row_major_from_matrix(values),
        ),
    )
    return Kamerton._hash_tensor_pack_entries((entry,))
end

function _train_raw_f32_artifact(role::String, tensor_name::String, mat::Matrix{Float32})
    flat = Kamerton.row_major_from_matrix(mat)
    payload = copy(reinterpret(UInt8, flat))
    rec = Kamerton.TensorRecord(;
        name = tensor_name,
        dtype = Kamerton.FP32,
        shape = (UInt64(size(mat, 1)), UInt64(size(mat, 2))),
        payload,
    )
    bytes = write_tensor_pack((rec,))
    ref = Kamerton.RunnerArtifactReference(
        role,
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "$(role).tensorpack",
        UInt64(length(bytes)),
        bytes2hex(Kamerton.sha256(bytes)),
    )
    return Kamerton.RunnerArtifactPayload(ref, bytes)
end

function _train_planted_nonfinite_batches(owner::Kamerton.ComputeTrainOwner)
    (x1, t1), _ =
        _train_test_source_views(owner.configuration.workload_configuration.loss_identity)
    t_art = _train_source_artifact_payload("target", "target", t1)
    nan_in = _train_raw_f32_artifact(
        "input",
        "input",
        Float32[NaN32 0.25f0 -0.5f0 0.125f0; 0.5f0 -0.25f0 0.25f0 -0.125f0],
    )
    overflow_tgt = _train_f32_tensor_view(Float32[1.0f22 0.0f0 0.0f0; 0.0f0 0.0f0 0.0f0])
    nan_batch = Kamerton.compute_place_training_batch(owner, nan_in, t_art)
    overflow_batch = Kamerton.compute_place_training_batch(owner, x1, overflow_tgt)
    return nan_batch, overflow_batch
end

function _train_raw_dump_owner_buffers(backend, fixture, owner)
    Kamerton._compute_synchronize_train_state(owner)
    flat_host = Kamerton._compute_host_flat_params(
        backend,
        Kamerton._compute_params_to_tuple(owner.params),
    )
    registry = Kamerton._parameter_registry_from_values(
        fixture.model,
        flat_host,
        owner.optimizer_state.parameter_generation_id,
    )
    state_and_ledger = Kamerton.compute_optimizer_state_to_host(
        backend,
        fixture.model,
        fixture.opt_cfg,
        owner.optimizer_state,
    )
    last_loss = Float32(only(Kamerton.backend_to_host(backend, owner.last_loss)))
    return (; parameter_registry = registry, state_and_ledger, last_loss)
end

function _train_zero_gradient_registry(params)
    grad_views = Dict{String,Kamerton.TensorView}(
        Kamerton.parameter_registry_descriptor(e).name.canonical_name =>
            Kamerton._runner_canonical_tensor_view(
                zeros(
                    Float32,
                    Int(
                        Kamerton.parameter_registry_descriptor(e).shape.checked_element_count,
                    ),
                ),
                Kamerton.parameter_registry_descriptor(e).shape.dimensions,
                Kamerton.FP32,
            ) for e in params
    )
    return Kamerton.GradientRegistry(params, grad_views, Val(:owned))
end

function _assert_owner_retired(owner, batch, freeze, fixture)
    @test owner.retired == true
    ledger_payload = Kamerton._encode_neuron_reset_ledger(
        fixture.model,
        owner.optimizer_state.neuron_reset_generation_ledger,
    )
    _, auth = _train_reset_authorities(
        fixture,
        (; parameter_registry = fixture.params),
        ledger_payload,
    )
    provider = Kamerton._InitializationResetMaterialProvider(fixture.cfg, fixture.init_rec)
    coords = (Kamerton.OptimizerResetCoordinate(0, 0),)
    (x1, t1), _ = _train_test_source_views(fixture.cfg.workload_configuration.loss_identity)
    ops = (
        () -> Kamerton.compute_place_training_batch(owner, x1, t1),
        () -> Kamerton.compute_train_run!(owner, (batch,), freeze; count = 1),
        () -> Kamerton.compute_train_step!(owner, batch, freeze),
        () -> Kamerton.compute_train_read_last_loss(owner),
        () -> Kamerton.compute_train_dump_state(owner),
        () -> Kamerton.compute_train_reset_neurons!(owner, coords, auth, provider),
    )
    for op in ops
        err = captured_test_failure(op)
        @test err isa OptimizerError && err.code === :invalid_phase_authority
    end
    return nothing
end
