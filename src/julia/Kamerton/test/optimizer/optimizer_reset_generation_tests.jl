function optimizer_reset_same_parameter_fixture(variant)
    record =
        variant === :adamw32 ? optimizer_test_record() :
        optimizer_test_record(
            optimizer_variant = variant,
            input_width = 64,
            model_width = 64,
            intermediate_width = 64,
            output_bias = false,
        )
    model = record.model_configuration
    configuration = record.optimizer_configuration
    initial = initialize_parameters(model, test_initialization_input(0))
    current = OptimizerStateAndLedger(
        create_state(configuration, model, initial),
        optimizer_test_ledger(record),
    )
    bindings, request = optimizer_test_reset_request(record, initial, current)
    provider = OptimizerTestResetProvider(model, false)
    prepared =
        reset_state(model, configuration, bindings.configuration_sha256, request, provider)
    parameters = Kamerton._parameter_registry_from_values(
        model,
        [parameter_values(entry) for entry in prepared.parameter_registry],
    )
    stepped = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        model,
        configuration,
        OptimizerStepRequest(
            parameters,
            optimizer_test_gradients(parameters),
            create_state(configuration, model, parameters),
            OptimizerFreezeSelection(model),
            Kamerton._OptimizerOnlyContext(),
        ),
    )
    # The valid fixture has first-reset parameter bytes, nonzero moments, and an empty ledger.
    state = OptimizerState(
        variant,
        stepped.optimizer_state.parameter_states,
        stepped.optimizer_state.cohort_ages,
        parameters.parameter_generation_id,
        Val(:owned),
    )
    current = OptimizerStateAndLedger(state, optimizer_test_ledger(record))
    bindings, request = optimizer_test_reset_request(record, parameters, current)
    return record, parameters, current, bindings, request, provider
end

@testset "Should preserve all reset members when equal-byte material authentication fails" begin
    # Given: a complete equal-parameter reset and a provider with an invalid slice digest
    record, parameters, current, bindings, request, provider =
        optimizer_reset_same_parameter_fixture(:adamw32)
    before = dump_state(bindings, current)
    parameter_bytes = Tuple(entry.value_storage for entry in parameters)
    generation = parameters.parameter_generation_id.value
    corrupt_provider = OptimizerTestResetProvider(record.model_configuration, true)

    # When: material authentication fails before a retry with the original valid provider
    failure = captured_test_failure(
        () -> reset_state(
            record.model_configuration,
            record.optimizer_configuration,
            bindings.configuration_sha256,
            request,
            corrupt_provider,
        ),
    )
    after = dump_state(bindings, current)
    retry = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        provider,
    )

    # Then: no state, parameter, generation, or ledger mutation escaped the failed attempt
    @test failure isa OptimizerError
    @test failure.code === :invalid_reset_material
    @test Tuple(entry.value_storage for entry in parameters) == parameter_bytes
    @test parameters.parameter_generation_id.value == generation
    @test after.descriptor_storage == before.descriptor_storage
    @test after.state_tensorpack_storage == before.state_tensorpack_storage
    @test after.neuron_reset_generation_ledger_storage ==
          before.neuron_reset_generation_ledger_storage
    @test retry.parameter_registry.parameter_generation_id.value != generation
    @test retry.state_and_ledger.neuron_reset_generation_ledger.entries ==
          (NeuronResetGenerationEntry(0, 1, 1),)
end

@testset "Should advance reset generation when $variant parameter bytes stay unchanged" for variant in
                                                                                            (
    :adamw32,
    :hybrid_blockwise_adamw8bit,
)
    # Given: authenticated reset material already equals the current parameters, but moments are aged
    record, parameters, current, bindings, request, provider =
        optimizer_reset_same_parameter_fixture(variant)
    before = dump_state(bindings, current)

    # When: the same complete transaction is prepared twice without adopting either candidate
    candidate = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        provider,
    )
    replay = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        provider,
    )

    # Then: transaction identity advances independently from bytes and deterministic replay is exact
    generation = candidate.parameter_registry.parameter_generation_id.value
    @test generation != parameters.parameter_generation_id.value
    @test generation !=
          Kamerton._parameter_generation_id(candidate.parameter_registry.entries).value
    @test Tuple(entry.value_storage for entry in candidate.parameter_registry) ==
          Tuple(entry.value_storage for entry in parameters)
    @test replay.parameter_registry.parameter_generation_id.value == generation
    @test replay.event_payload == candidate.event_payload
    @test candidate.event.pre_parameter_generation_id ==
          parameters.parameter_generation_id.value
    @test candidate.event.post_parameter_generation_id == generation
    @test candidate.state_and_ledger.optimizer_state.parameter_generation_id.value ==
          generation
    @test candidate.state_and_ledger.optimizer_state.cohort_ages.update_count == UInt64(1)
    @test candidate.state_and_ledger.neuron_reset_generation_ledger.entries ==
          (NeuronResetGenerationEntry(0, 1, 1),)
    after = dump_state(
        OptimizerStateBindings(record, candidate.parameter_registry),
        candidate.state_and_ledger,
    )
    @test after.state_tensorpack_storage != before.state_tensorpack_storage
    @test dump_state(bindings, current).descriptor_storage == before.descriptor_storage
    @test dump_state(bindings, current).state_tensorpack_storage ==
          before.state_tensorpack_storage
    @test isempty(current.neuron_reset_generation_ledger.entries)
end

@testset "Should preserve reset generation when a native checkpoint is replayed" begin
    # Given: an equal-parameter reset with a distinct authenticated transaction generation
    record, _, _, bindings, request, provider =
        optimizer_reset_same_parameter_fixture(:adamw32)
    candidate = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        provider,
    )
    owner = InitializedEngine(
        record.model_configuration,
        candidate.parameter_registry,
        nothing,
        nothing,
        Val(:owned),
    )
    parameter_dump = dump_state(owner)
    optimizer_dump = dump_state(
        OptimizerStateBindings(record, candidate.parameter_registry),
        candidate.state_and_ledger,
    )
    resumed = initialize(record.model_configuration, test_initialization_input(0))

    # When: both existing authenticated checkpoint members are restored and dumped again
    load_state!(resumed, parameter_dump.bytes, parameter_dump.artifact)
    resumed_bindings = OptimizerStateBindings(record, resumed.parameter_registry)
    restored = load_state(resumed_bindings, optimizer_dump)
    replayed_parameters = dump_state(resumed)
    replayed_optimizer = dump_state(resumed_bindings, restored)
    next_bindings, next_request = optimizer_test_reset_request(
        record,
        candidate.parameter_registry,
        candidate.state_and_ledger,
    )
    replay_bindings, replay_request =
        optimizer_test_reset_request(record, resumed.parameter_registry, restored)
    next_reset = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        next_bindings.configuration_sha256,
        next_request,
        provider,
    )
    replayed_reset = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        replay_bindings.configuration_sha256,
        replay_request,
        provider,
    )

    # Then: replay preserves every member and the next reset continues the same lineage
    @test resumed.parameter_registry.parameter_generation_id.value ==
          candidate.parameter_registry.parameter_generation_id.value
    @test replayed_parameters.bytes == parameter_dump.bytes
    @test replayed_parameters.artifact.sha256 == parameter_dump.artifact.sha256
    @test replayed_parameters.artifact.parameter_generation_id.value ==
          parameter_dump.artifact.parameter_generation_id.value
    @test replayed_optimizer.descriptor_storage == optimizer_dump.descriptor_storage
    @test replayed_optimizer.state_tensorpack_storage ==
          optimizer_dump.state_tensorpack_storage
    @test replayed_optimizer.neuron_reset_generation_ledger_storage ==
          optimizer_dump.neuron_reset_generation_ledger_storage
    @test next_reset.event_payload == replayed_reset.event_payload
    @test next_reset.parameter_registry.parameter_generation_id.value !=
          resumed.parameter_registry.parameter_generation_id.value
    @test replayed_reset.state_and_ledger.neuron_reset_generation_ledger.entries ==
          (NeuronResetGenerationEntry(0, 1, 2),)
end

@testset "Should reject stale gradients when reset leaves parameter bytes unchanged" begin
    # Given: gradients authenticated to the pre-reset generation and a successful equal-byte reset
    record, parameters, _, bindings, request, provider =
        optimizer_reset_same_parameter_fixture(:adamw32)
    stale_gradients = optimizer_test_gradients(parameters)
    candidate = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        provider,
    )
    next_bindings = OptimizerStateBindings(record, candidate.parameter_registry)
    before = dump_state(next_bindings, candidate.state_and_ledger)

    # When: an update tries to join those old gradients to the distinct post-reset generation
    failure = captured_test_failure(
        () -> Kamerton.compute_apply_optimizer_step(
            Kamerton.cpu_blas_backend(),
            record.model_configuration,
            record.optimizer_configuration,
            OptimizerStepRequest(
                candidate.parameter_registry,
                stale_gradients,
                candidate.state_and_ledger.optimizer_state,
                OptimizerFreezeSelection(record.model_configuration),
                Kamerton._OptimizerOnlyContext(),
            ),
        ),
    )

    # Then: generation authentication refuses before publishing or mutating the resumed state
    @test failure isa OptimizerError
    @test failure.code === :parameter_generation_mismatch
    after = dump_state(next_bindings, candidate.state_and_ledger)
    @test after.descriptor_storage == before.descriptor_storage
    @test after.state_tensorpack_storage == before.state_tensorpack_storage
    @test after.neuron_reset_generation_ledger_storage ==
          before.neuron_reset_generation_ledger_storage
end
