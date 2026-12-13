@testset "Should reset FP32 moments and refuse actual q8 storage when Reactant CPU resets a $width-element matrix" for width in
                                                                                                                       (
    4095,
    4096,
)
    # Given: the same hybrid optimizer on the real CPU route, just below and at its q8 boundary.
    declaration = only(
        row for row in Kamerton._runner_declared_execution_routes("julia") if
        row["device_id"] == "cpu" && row["backend_id"] == "reactant_xla"
    )
    configuration = optimizer_test_record(;
        optimizer_variant = :hybrid_blockwise_adamw8bit,
        input_width = width,
        model_width = 1,
        intermediate_width = 2,
        execution_configuration = Kamerton._runner_execution(
            Kamerton._parse_json(Kamerton._canonical_json(declaration)),
        ),
    )
    model = configuration.model_configuration
    optimizer = configuration.optimizer_configuration
    parameters = initialize_parameters(model, test_initialization_input(0))
    initialization = optimizer_test_initialization(configuration)
    state = OptimizerStateAndLedger(
        create_state(optimizer, model, parameters),
        NeuronResetGenerationLedger(initialization.sha256),
    )
    bindings, request = optimizer_test_reset_request(configuration, parameters, state)
    before = dump_state(bindings, state)
    actual_q8 = any(
        pair -> pair.first_moment isa BlockwiseQ8MomentStorage,
        state.optimizer_state.parameter_states,
    )
    @test actual_q8 == (width == 4096)
    # When: use the same native reset path as the ordinary reset-neurons command.
    sources = (;
        admitted = (; parameters, state, initialization, history = nothing),
        reset_request = request,
    )
    reset() = REACTANT_EXTENSION._reactant_runner_reset_candidate(configuration, sources)
    # Then: FP32 storage can reset and actual q8 storage is refused, with neither source mutated.
    if width == 4095
        products = reset()
        # The accepted reset must carry a real CPU observation.
        @test products.observation.scheme == Kamerton._RUNNER_HOST_TARGET_SCHEME
        next = products.candidate.state_and_ledger
        entry = only(next.neuron_reset_generation_ledger.entries)
        @test (
            entry.block_number,
            entry.intermediate_index,
            entry.neuron_reset_generation,
        ) == (0, 1, 1)
        @test next.optimizer_state.cohort_ages.update_count ==
              state.optimizer_state.cohort_ages.update_count
    else
        # The q8 moment is refused for the measured CPU limitation before adoption.
        refusal = captured_test_failure(reset)
        @test refusal isa CapabilityRefused &&
              refusal.message == "reactant_cpu_blockwise_q8_storage_unavailable_xla_ftz_daz"
    end
    after = dump_state(bindings, state)
    @test before.descriptor_storage == after.descriptor_storage
    @test before.state_tensorpack_storage == after.state_tensorpack_storage
    @test before.neuron_reset_generation_ledger_storage ==
          after.neuron_reset_generation_ledger_storage
end
