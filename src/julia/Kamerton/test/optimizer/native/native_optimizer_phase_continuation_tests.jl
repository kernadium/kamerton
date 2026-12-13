@testset "Should retain authenticated generation and exact continuation when a native checkpoint reloads" begin
    # Given: a byte-identical committed update whose semantic generation is not its fingerprint.
    record, parameters, state, initialization, input, target = native_phase_fixture()
    freeze = OptimizerFreezeSelection(
        record.model_configuration,
        Tuple(UInt64(0):(Kamerton._optimizer_cohort_count(record.model_configuration)-1)),
    )
    current = cpu_resident_update(
        record,
        parameters,
        state,
        initialization,
        input,
        target,
        freeze,
    )
    parameter_dump, optimizer_dump = native_phase_dump(record, current)
    resumed = initialize(record.model_configuration, test_initialization_input(0))

    # When: authenticated parameter and optimizer members reload and replay before another real transaction.
    # Then: exact continuation and corrupt-source refusal have separate controls.
    load_state!(resumed, parameter_dump.bytes, parameter_dump.artifact)
    bindings = OptimizerStateBindings(record, resumed.parameter_registry)
    restored = load_state(bindings, optimizer_dump)
    replay = dump_state(bindings, restored)
    active = OptimizerFreezeSelection(record.model_configuration)
    continuous = cpu_resident_update(
        record,
        current.parameter_registry,
        current.state_and_ledger,
        initialization,
        input,
        target,
        active,
    )
    continued = cpu_resident_update(
        record,
        resumed.parameter_registry,
        restored,
        initialization,
        input,
        target,
        active,
    )
    continuous_parameters, continuous_state = native_phase_dump(record, continuous)
    continued_parameters, continued_state = native_phase_dump(record, continued)

    @testset "Should retain saved authority when authenticated replay continues a real transaction" begin
        # Given: authenticated reloaded state and the corresponding uninterrupted trajectory.
        # When: replay and continuation stores are compared.
        # Then: both saved authority and exact subsequent stores agree.
        @test resumed.parameter_registry.parameter_generation_id ==
              parameter_dump.artifact.parameter_generation_id
        @test dump_state(resumed).bytes == parameter_dump.bytes
        @test replay.descriptor_storage == optimizer_dump.descriptor_storage
        @test replay.state_tensorpack_storage == optimizer_dump.state_tensorpack_storage
        @test replay.neuron_reset_generation_ledger_storage ==
              optimizer_dump.neuron_reset_generation_ledger_storage
        @test continuous_parameters.bytes == continued_parameters.bytes
        @test continuous_parameters.artifact.parameter_generation_id ==
              continued_parameters.artifact.parameter_generation_id
        @test continuous_state.descriptor_storage == continued_state.descriptor_storage
        @test continuous_state.state_tensorpack_storage ==
              continued_state.state_tensorpack_storage
        @test continuous_state.neuron_reset_generation_ledger_storage ==
              continued_state.neuron_reset_generation_ledger_storage
        @test continued.state_and_ledger.source_provenance === nothing

    end
    @testset "Should preserve the committed state when later load bytes are corrupted" begin
        # Given: the saved semantic generation and already restored state.
        # When: that generation is paired with corrupted bytes during a later load.
        corrupt = copy(parameter_dump.bytes)
        corrupt[end] ⊻= UInt8(1)
        @test_throws TensorPackFormatError load_state!(
            resumed,
            corrupt,
            parameter_dump.artifact,
        )

        # Then: content authentication is independent, and no saved semantic generation is replaced.
        @test dump_state(resumed).bytes == parameter_dump.bytes
        @test resumed.parameter_registry.parameter_generation_id ==
              parameter_dump.artifact.parameter_generation_id
    end
end

@testset "Should bind full source configuration and freeze when numerical results stay unchanged" begin
    # Given: a zero-loss graph with zero gradients, no decay, and two genuine source configurations.
    source, parameters, _, initialization, _, _ = native_phase_fixture()
    optimizer =
        configuration_identity_optimizer(source.optimizer_configuration; weight_decay = 0.0)
    record = configuration_identity_replace(source; optimizer)
    other = configuration_identity_replace(
        record;
        optimizer = configuration_identity_optimizer(optimizer; learning_rate = 0.02),
    )
    state = OptimizerStateAndLedger(
        create_state(optimizer, record.model_configuration, parameters),
        NeuronResetGenerationLedger(initialization.sha256),
    )
    input = native_phase_artifact(zeros(Float32, 2), (UInt64(1), UInt64(2)))
    target =
        native_phase_artifact(zeros(Float32, 2), (UInt64(1), UInt64(2)); role = "target")
    active = OptimizerFreezeSelection(record.model_configuration)
    frozen = OptimizerFreezeSelection(
        record.model_configuration,
        Tuple(UInt64(0):(Kamerton._optimizer_cohort_count(record.model_configuration)-1)),
    )

    # When: active zero updates and all-frozen updates derive native identities from the original sources.
    phase = cpu_phase_backward(record, parameters, input, target)
    first = cpu_phase_apply(phase, state, initialization, active)
    freeze_only = cpu_phase_apply(phase, state, initialization, frozen)
    changed_configuration =
        cpu_resident_update(other, parameters, state, initialization, input, target, active)

    # Then: byte-identical parameters still get a fresh generation bound to configuration and freeze.
    @test all(entry -> all(iszero, gradient_values(entry)), phase.gradients)
    @test native_phase_parameter_bytes(first.parameter_registry) ==
          native_phase_parameter_bytes(parameters)
    @test native_phase_parameter_bytes(freeze_only.parameter_registry) ==
          native_phase_parameter_bytes(parameters)
    @test native_phase_parameter_bytes(changed_configuration.parameter_registry) ==
          native_phase_parameter_bytes(parameters)
    @test length(
        unique((
            parameters.parameter_generation_id.value,
            first.parameter_registry.parameter_generation_id.value,
            freeze_only.parameter_registry.parameter_generation_id.value,
            changed_configuration.parameter_registry.parameter_generation_id.value,
        )),
    ) == 4
    @test first.state_and_ledger.optimizer_state.cohort_ages.first_beta_product_storage !=
          state.optimizer_state.cohort_ages.first_beta_product_storage
end
