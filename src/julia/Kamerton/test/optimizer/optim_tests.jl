include("optimizer_test_support.jl")

@testset "Should create exact tagged storage when each optimizer variant is selected" begin
    # Given: one tiny fp32 case and one threshold-sized hybrid case
    fp32_record = optimizer_test_record()
    hybrid_record = optimizer_test_record(
        optimizer_variant = :hybrid_blockwise_adamw8bit,
        input_width = 64,
        model_width = 64,
        intermediate_width = 64,
        output_width = 2,
        output_bias = false,
    )

    # When: fresh state is created from each authenticated parameter generation
    fp32_parameters =
        initialize_parameters(fp32_record.model_configuration, test_initialization_input(0))
    fp32_state = create_state(
        fp32_record.optimizer_configuration,
        fp32_record.model_configuration,
        fp32_parameters,
    )
    hybrid_parameters = initialize_parameters(
        hybrid_record.model_configuration,
        test_initialization_input(0),
    )
    hybrid_state = create_state(
        hybrid_record.optimizer_configuration,
        hybrid_record.model_configuration,
        hybrid_parameters,
    )

    # Then: representation, canonical q8 zeros, products, and identities are exact
    @test all(
        parameter -> parameter.first_moment isa Binary32MomentStorage,
        fp32_state.parameter_states,
    )
    @test hybrid_state.parameter_states[1].first_moment isa BlockwiseQ8MomentStorage
    @test all(==(UInt8(127)), q8_codes(hybrid_state.parameter_states[1].first_moment))
    @test all(==(UInt8(0)), q8_codes(hybrid_state.parameter_states[1].second_moment))
    @test all(==(0.0f0), q8_scales(hybrid_state.parameter_states[1].first_moment))
    @test bytes2hex(sha256(Kamerton._q8_codebook_bytes(Kamerton._q8_codebooks()[1]))) ==
          "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c"
    @test bytes2hex(sha256(Kamerton._q8_codebook_bytes(Kamerton._q8_codebooks()[2]))) ==
          "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821"
    @test fp32_state.parameter_generation_id.value ==
          fp32_parameters.parameter_generation_id.value
    @test fp32_state.cohort_ages.update_count == 0
    hybrid_bindings = OptimizerStateBindings(hybrid_record, hybrid_parameters)
    hybrid_dump = dump_state(
        hybrid_bindings,
        OptimizerStateAndLedger(hybrid_state, optimizer_test_ledger(hybrid_record)),
    )
    hybrid_loaded = load_state(hybrid_bindings, hybrid_dump)
    @test q8_codes(hybrid_loaded.optimizer_state.parameter_states[1].first_moment) ==
          q8_codes(hybrid_state.parameter_states[1].first_moment)
end

@testset "Should round trip all checkpoint members when persisted state is authenticated" begin
    # Given: fresh state and its initialization-rooted reset ledger
    record = optimizer_test_record()
    parameters =
        initialize_parameters(record.model_configuration, test_initialization_input(0))
    state =
        create_state(record.optimizer_configuration, record.model_configuration, parameters)
    ledger = optimizer_test_ledger(record)
    bindings = OptimizerStateBindings(record, parameters)

    # When: the indivisible state-and-ledger value is dumped and loaded
    state_dump = dump_state(bindings, OptimizerStateAndLedger(state, ledger))
    loaded = load_state(bindings, state_dump)

    # Then: all three identities, state bytes, ages, and continuity root authenticate
    @test state_dump.artifact.descriptor_byte_count ==
          ncodeunits(state_dump.descriptor_storage)
    @test state_dump.artifact.descriptor_sha256 ==
          bytes2hex(sha256(codeunits(state_dump.descriptor_storage)))
    @test loaded.optimizer_state.parameter_generation_id.value ==
          parameters.parameter_generation_id.value
    @test loaded.optimizer_state.cohort_ages.update_count == 0
    @test loaded.neuron_reset_generation_ledger == ledger
    @test dump_state(bindings, loaded).state_tensorpack_storage ==
          state_dump.state_tensorpack_storage
end

@testset "Should refuse the whole load when one persisted member is altered" begin
    # Given: one valid dump and a one-byte-corrupted TensorPack copy
    record = optimizer_test_record()
    parameters =
        initialize_parameters(record.model_configuration, test_initialization_input(0))
    state =
        create_state(record.optimizer_configuration, record.model_configuration, parameters)
    bindings = OptimizerStateBindings(record, parameters)
    state_dump =
        dump_state(bindings, OptimizerStateAndLedger(state, optimizer_test_ledger(record)))
    altered = Vector{UInt8}(codeunits(state_dump.state_tensorpack_storage))
    altered[end] = xor(altered[end], UInt8(1))
    forged = OptimizerStateDump(
        state_dump.descriptor_storage,
        String(altered),
        state_dump.neuron_reset_generation_ledger_storage,
        state_dump.artifact,
    )

    # When: load authenticates all members before exposing state
    refusal = captured_test_failure(() -> load_state(bindings, forged))

    # Then: no candidate is returned and every live authority remains unchanged
    @test refusal isa OptimizerError
    @test refusal.code === :payload_authentication_failed
    @test parameters.parameter_generation_id.value == state.parameter_generation_id.value
    @test state.cohort_ages.update_count == 0
end

@testset "Should apply decay-first AdamW when every cohort is active" begin
    # Given: one fresh state and a complete constant-gradient registry
    record = optimizer_test_record()
    plan = plan_parameter_shapes(record.model_configuration)
    parameters = Kamerton._parameter_registry_from_values(
        record.model_configuration,
        [fill(1.0f0, Int(descriptor.shape.checked_element_count)) for descriptor in plan],
    )
    state =
        create_state(record.optimizer_configuration, record.model_configuration, parameters)
    gradients = optimizer_test_gradients(parameters; value = 0.5f0)

    # When: one atomic optimizer step is constructed
    candidate = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        record.model_configuration,
        record.optimizer_configuration,
        OptimizerStepRequest(
            parameters,
            gradients,
            state,
            OptimizerFreezeSelection(record.model_configuration),
            Kamerton._OptimizerOnlyContext(),
        ),
    )

    # Then: fixed fp32 KAT bits, per-cohort ages, and generation bindings advance together
    @test reinterpret(UInt32, parameter_values(candidate.parameter_registry[1])[1]) ==
          UInt32(0x3f7d2f1b)
    @test reinterpret(
        UInt32,
        binary32_values(candidate.optimizer_state.parameter_states[1].first_moment)[1],
    ) == UInt32(0x3d4cccd0)
    @test reinterpret(
        UInt32,
        binary32_values(candidate.optimizer_state.parameter_states[1].second_moment)[1],
    ) == UInt32(0x39831200)
    @test candidate.optimizer_state.cohort_ages.update_count == 1
    @test all(
        ==(Float32(record.optimizer_configuration.beta_one)),
        Kamerton._float32_values(
            candidate.optimizer_state.cohort_ages.first_beta_product_storage,
        ),
    )
    @test candidate.optimizer_state.parameter_generation_id.value ==
          candidate.parameter_registry.parameter_generation_id.value
end

@testset "Should preserve every frozen byte when all update cohorts are frozen" begin
    # Given: one fresh state and a complete freeze selection
    record = optimizer_test_record()
    parameters =
        initialize_parameters(record.model_configuration, test_initialization_input(0))
    state =
        create_state(record.optimizer_configuration, record.model_configuration, parameters)
    gradients = optimizer_test_gradients(parameters)
    cohort_count = Kamerton._optimizer_cohort_count(record.model_configuration)
    freeze = OptimizerFreezeSelection(
        record.model_configuration,
        collect(UInt64(0):(cohort_count-1)),
    )

    # When: a successful all-frozen step advances only the root receipt
    candidate = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        record.model_configuration,
        record.optimizer_configuration,
        OptimizerStepRequest(
            parameters,
            gradients,
            state,
            freeze,
            Kamerton._OptimizerOnlyContext(),
        ),
    )

    # Then: parameters, moments, and cohort products are byte-identical while count advances
    @test all(
        index ->
            reinterpret(UInt32, parameter_values(parameters[index])) ==
            reinterpret(UInt32, parameter_values(candidate.parameter_registry[index])),
        eachindex(parameters),
    )
    @test all(
        index ->
            optimizer_test_moment_bytes(state.parameter_states[index].first_moment) ==
            optimizer_test_moment_bytes(
                candidate.optimizer_state.parameter_states[index].first_moment,
            ),
        eachindex(state.parameter_states),
    )
    @test candidate.optimizer_state.cohort_ages.first_beta_product_storage ==
          state.cohort_ages.first_beta_product_storage
    @test candidate.optimizer_state.cohort_ages.update_count == 1
end

@testset "Should reencode a mixed q8 block when only some cohorts are active" begin
    # Given: a threshold-sized matrix whose first 256-cell q8 block spans four row cohorts
    record = optimizer_test_record(
        optimizer_variant = :hybrid_blockwise_adamw8bit,
        input_width = 64,
        model_width = 64,
        intermediate_width = 64,
        output_width = 2,
        output_bias = false,
    )
    parameters =
        initialize_parameters(record.model_configuration, test_initialization_input(0))
    state =
        create_state(record.optimizer_configuration, record.model_configuration, parameters)
    gradients = optimizer_test_gradients(parameters)

    # When: only the first input-projection row cohort is frozen
    candidate = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        record.model_configuration,
        record.optimizer_configuration,
        OptimizerStepRequest(
            parameters,
            gradients,
            state,
            OptimizerFreezeSelection(record.model_configuration, (UInt64(0),)),
            Kamerton._OptimizerOnlyContext(),
        ),
    )

    # Then: its parameters stay exact, active rows change, and the full mixed block is canonical
    before = parameter_values(parameters[1])
    after = parameter_values(candidate.parameter_registry[1])
    @test reinterpret(UInt32, before[1:64]) == reinterpret(UInt32, after[1:64])
    @test reinterpret(UInt32, before[65:128]) != reinterpret(UInt32, after[65:128])
    first_moment = candidate.optimizer_state.parameter_states[1].first_moment
    @test q8_scales(first_moment)[1] > 0.0f0
    @test any(code -> code in (UInt8(0), UInt8(255)), q8_codes(first_moment)[1:256])
end

"""Fresh state after one all-cohort CPU optimizer update, plus a reset request on that state."""
function optimizer_test_updated_reset_request(record)
    parameters =
        initialize_parameters(record.model_configuration, test_initialization_input(0))
    fresh =
        create_state(record.optimizer_configuration, record.model_configuration, parameters)
    stepped = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        record.model_configuration,
        record.optimizer_configuration,
        OptimizerStepRequest(
            parameters,
            optimizer_test_gradients(parameters),
            fresh,
            OptimizerFreezeSelection(record.model_configuration),
            Kamerton._OptimizerOnlyContext(),
        ),
    )
    current =
        OptimizerStateAndLedger(stepped.optimizer_state, optimizer_test_ledger(record))
    bindings, request =
        optimizer_test_reset_request(record, stepped.parameter_registry, current)
    return (; stepped, bindings, request)
end

@testset "Should reset parameters moments ages ledger and event when material authenticates" begin
    # Given: one already-updated state, its root ledger, and a production-backed provider adapter
    record = optimizer_test_record()
    (; stepped, bindings, request) = optimizer_test_updated_reset_request(record)

    # When: reset validates authority, advances continuity, and stages all correlated values
    candidate = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        OptimizerTestResetProvider(record.model_configuration, false),
    )

    # Then: generation, selected slices, moments, cohort age, ledger, and event are coherent
    @test candidate.parameter_registry.parameter_generation_id.value !=
          stepped.parameter_registry.parameter_generation_id.value
    @test candidate.state_and_ledger.neuron_reset_generation_ledger.entries ==
          (NeuronResetGenerationEntry(0, 1, 1),)
    selected_ordinal = Kamerton._intermediate_cohort_ordinal(
        record.model_configuration,
        UInt64(0),
        UInt64(1),
    )
    first_products = Kamerton._float32_values(
        candidate.state_and_ledger.optimizer_state.cohort_ages.first_beta_product_storage,
    )
    @test first_products[Int(selected_ordinal)+1] == 1.0f0
    @test candidate.state_and_ledger.optimizer_state.cohort_ages.update_count == 1
    expected_material = materialize_neuron_reset_weight_slices(
        record.model_configuration,
        test_initialization_input(0),
        NeuronResetSliceAddress(0, 1, 1),
    )
    @test reinterpret(UInt32, parameter_values(candidate.parameter_registry[3])[3:4]) ==
          reinterpret(UInt32, up_projection_row(expected_material))
    @test reinterpret(
        UInt32,
        binary32_values(
            candidate.state_and_ledger.optimizer_state.parameter_states[3].first_moment,
        )[3:4],
    ) == fill(UInt32(0), 2)
    @test reinterpret(
        UInt32,
        binary32_values(
            candidate.state_and_ledger.optimizer_state.parameter_states[5].second_moment,
        )[[2, 5]],
    ) == fill(UInt32(0), 2)
    @test candidate.event.pre_parameter_generation_id ==
          stepped.parameter_registry.parameter_generation_id.value
    @test occursin("kamerton.neuron-reset-event/v1", String(candidate.event_payload))
    @test load_state(
        OptimizerStateBindings(record, candidate.parameter_registry),
        dump_state(
            OptimizerStateBindings(record, candidate.parameter_registry),
            candidate.state_and_ledger,
        ),
    ) isa OptimizerStateAndLedger
end


@testset "Should reencode only intersecting q8 blocks when reset selects one unit" begin
    # Given: nonzero hybrid moments whose selected up row intersects only the first q8 block
    record = optimizer_test_record(
        optimizer_variant = :hybrid_blockwise_adamw8bit,
        input_width = 64,
        model_width = 64,
        intermediate_width = 64,
        output_width = 2,
        output_bias = false,
    )
    (; stepped, bindings, request) = optimizer_test_updated_reset_request(record)
    current_up = stepped.optimizer_state.parameter_states[3].first_moment

    # When: one authenticated reset zeroes the selected row and its moment coordinates
    candidate = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        OptimizerTestResetProvider(record.model_configuration, false),
    )

    # Then: selected codes are canonical zero and the next untouched block is byte-identical
    next_up = candidate.state_and_ledger.optimizer_state.parameter_states[3].first_moment
    @test all(==(UInt8(127)), q8_codes(next_up)[65:128])
    @test q8_codes(next_up)[257:512] == q8_codes(current_up)[257:512]
    @test reinterpret(UInt32, q8_scales(next_up)[2]) ==
          reinterpret(UInt32, q8_scales(current_up)[2])
    @test candidate.state_and_ledger.optimizer_state.cohort_ages.update_count == 1
end

@testset "Should publish no reset candidate when provider material authentication fails" begin
    # Given: fresh state and a provider that lies about one slice digest
    record = optimizer_test_record()
    parameters =
        initialize_parameters(record.model_configuration, test_initialization_input(0))
    state_and_ledger = OptimizerStateAndLedger(
        create_state(
            record.optimizer_configuration,
            record.model_configuration,
            parameters,
        ),
        optimizer_test_ledger(record),
    )
    bindings, request = optimizer_test_reset_request(record, parameters, state_and_ledger)
    generation_before = parameters.parameter_generation_id.value

    # When: the optimizer authenticates the complete provider response
    refusal = captured_test_failure(
        () -> reset_state(
            record.model_configuration,
            record.optimizer_configuration,
            bindings.configuration_sha256,
            request,
            OptimizerTestResetProvider(record.model_configuration, true),
        ),
    )

    # Then: the refusal is typed and every current value remains unchanged
    @test refusal isa OptimizerError
    @test refusal.code === :invalid_reset_material
    @test parameters.parameter_generation_id.value == generation_before
    @test isempty(state_and_ledger.neuron_reset_generation_ledger.entries)
    @test state_and_ledger.optimizer_state.cohort_ages.update_count == 0
end
