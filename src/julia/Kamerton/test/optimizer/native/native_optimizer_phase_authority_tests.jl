@testset "Should authenticate borrowed apply sources independently of their generation label when given one consumer-owned request composed from an actual original native forward/backward phase" begin
    # Given: one consumer-owned request composed from an actual original native forward/backward phase.
    record, parameters, state, initialization, input, target = native_phase_fixture()
    model = record.model_configuration
    phase = cpu_phase_backward(record, parameters, input, target)
    freeze = OptimizerFreezeSelection(model)
    request = cpu_phase_request(phase, state, initialization, freeze)
    context = request.transaction_context
    before = dump_state(OptimizerStateBindings(record, parameters), state)

    # When: different parameter bytes, state bytes, or optimizer settings reuse the same authority label.
    values = [parameter_values(entry) for entry in parameters]
    values[1][1] = nextfloat(values[1][1])
    different_parameters = Kamerton._parameter_registry_from_values(
        model,
        values,
        parameters.parameter_generation_id,
    )
    changed_parameters = OptimizerStepRequest(
        different_parameters,
        request.gradient_registry,
        request.optimizer_state,
        freeze,
        context,
    )
    ages = state.optimizer_state.cohort_ages
    different_state = OptimizerState(
        state.optimizer_state.optimizer_variant,
        state.optimizer_state.parameter_states,
        UpdateCohortAgeState(
            ages.first_beta_product_storage,
            ages.second_beta_product_storage,
            ages.update_count + UInt64(1),
            Val(:owned),
        ),
        parameters.parameter_generation_id,
        Val(:owned),
    )
    changed_state = OptimizerStepRequest(
        parameters,
        request.gradient_registry,
        different_state,
        freeze,
        context,
    )
    altered_optimizer = configuration_identity_optimizer(
        record.optimizer_configuration;
        learning_rate = 0.02,
    )
    parameter_failure = captured_test_failure(
        () -> Kamerton.compute_apply_optimizer_step(
            Kamerton.cpu_blas_backend(),
            model,
            record.optimizer_configuration,
            changed_parameters,
        ),
    )
    state_failure = captured_test_failure(
        () -> Kamerton.compute_apply_optimizer_step(
            Kamerton.cpu_blas_backend(),
            model,
            record.optimizer_configuration,
            changed_state,
        ),
    )
    configuration_failure = captured_test_failure(
        () -> Kamerton.compute_apply_optimizer_step(
            Kamerton.cpu_blas_backend(),
            model,
            altered_optimizer,
            request,
        ),
    )

    # Then: each independent binding rejects substitution, with no mutation of source state.
    @test parameter_failure isa OptimizerError
    @test parameter_failure.code === :invalid_phase_authority
    @test state_failure isa OptimizerError
    @test state_failure.code === :invalid_phase_authority
    @test configuration_failure isa OptimizerError
    @test configuration_failure.code === :configuration_mismatch
    @test dump_state(OptimizerStateBindings(record, parameters), state).descriptor_storage ==
          before.descriptor_storage
    @test dump_state(OptimizerStateBindings(record, parameters), state).state_tensorpack_storage ==
          before.state_tensorpack_storage
end

@testset "Should refuse changed native authorities without publishing candidate mutation when given an authenticated native phase and complete untouched state/parameters" begin
    # Given: an authenticated native phase and complete untouched state/parameters.
    record, parameters, state, initialization, input, target = native_phase_fixture()
    phase = cpu_phase_backward(record, parameters, input, target)
    freeze = OptimizerFreezeSelection(record.model_configuration)
    before = native_phase_dump(
        record,
        (parameter_registry = parameters, state_and_ledger = state),
    )
    foreign_initialization = test_initialization_record(
        record.model_configuration;
        seed = 1,
        optimizer = record.optimizer_configuration,
    )

    # When: valid-but-foreign lineage, altered gradients, and a nonfinite numeric candidate are attempted.
    @test_throws OptimizerError cpu_phase_apply(
        phase,
        state,
        foreign_initialization,
        freeze,
    )
    first_gradient = phase.gradients[1].tensor
    original = first_gradient[1, 1]
    Kamerton._write_tensor_value!(first_gradient, nextfloat(original), 1, 1)
    changed =
        captured_test_failure(() -> cpu_phase_apply(phase, state, initialization, freeze))
    Kamerton._write_tensor_value!(first_gradient, original, 1, 1)
    prior = state.optimizer_state
    first = prior.parameter_states[1]
    huge = Binary32MomentStorage(
        Kamerton._float32_storage(
            fill(floatmax(Float32), Int(first.descriptor.shape.checked_element_count)),
        ),
        Val(:owned),
    )
    exploding = OptimizerStateAndLedger(
        OptimizerState(
            prior.optimizer_variant,
            (
                OptimizerParameterMomentState(first.descriptor, huge, first.second_moment),
                prior.parameter_states[2:end]...,
            ),
            prior.cohort_ages,
            prior.parameter_generation_id,
            Val(:owned),
        ),
        state.neuron_reset_generation_ledger,
    )
    exploding_before = dump_state(OptimizerStateBindings(record, parameters), exploding)
    failed = captured_test_failure(
        () -> cpu_phase_apply(phase, exploding, initialization, freeze),
    )
    after = native_phase_dump(
        record,
        (parameter_registry = parameters, state_and_ledger = state),
    )

    # Then: failures retain every source member and an exact valid retry remains possible.
    @test changed isa OptimizerError
    @test changed.code === :invalid_phase_authority
    @test failed isa OptimizerError
    @test failed.code === :nonfinite_update
    @test dump_state(OptimizerStateBindings(record, parameters), exploding).state_tensorpack_storage ==
          exploding_before.state_tensorpack_storage
    @test after[1].bytes == before[1].bytes
    @test after[1].artifact.parameter_generation_id ==
          before[1].artifact.parameter_generation_id
    @test after[2].descriptor_storage == before[2].descriptor_storage
    @test after[2].state_tensorpack_storage == before[2].state_tensorpack_storage
    retry = cpu_phase_apply(phase, state, initialization, freeze)
    @test retry.parameter_registry.parameter_generation_id !=
          parameters.parameter_generation_id
end

@testset "Should reject false initial authority before resident state allocation when given genuine published initial bytes and independently authenticated seed lineage" begin
    # Given: genuine published initial bytes and independently authenticated seed lineage.
    record, parameters, state, initialization, _, _ = native_phase_fixture()
    ledger = state.neuron_reset_generation_ledger
    @test Kamerton._native_require_fresh_training_authority(
        record,
        parameters,
        initialization,
        ledger,
    ) === nothing
    wrong_seed =
        initialize_parameters(record.model_configuration, test_initialization_input(1))
    wrong_ledger = NeuronResetGenerationLedger("01"^32)

    # When: either source bytes or lineage are substituted at the fresh admission seam.
    @test_throws OptimizerError Kamerton._native_require_fresh_training_authority(
        record,
        wrong_seed,
        initialization,
        ledger,
    )
    @test_throws OptimizerError Kamerton._native_require_fresh_training_authority(
        record,
        parameters,
        initialization,
        wrong_ledger,
    )

    # Then: no parameter owner or authenticated ledger was changed.
    @test parameters.parameter_generation_id.value == initialization.parameter_generation_id
    @test state.neuron_reset_generation_ledger === ledger
end
