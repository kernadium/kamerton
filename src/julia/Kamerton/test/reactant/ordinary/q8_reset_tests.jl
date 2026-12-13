"""Read back all resident words explicitly for the test; no readback is added to the reset."""
function resident_reset_checkpoint(
    backend,
    configuration,
    resident_parameters,
    resident_state,
)
    model = configuration.model_configuration
    parameters = Kamerton._parameter_registry_from_values(
        model,
        Kamerton._compute_host_flat_params(backend, resident_parameters),
        resident_state.parameter_generation_id,
    )
    state = Kamerton.compute_optimizer_state_to_host(
        backend,
        model,
        configuration.optimizer_configuration,
        resident_state,
    )
    dump = dump_state(OptimizerStateBindings(configuration, parameters), state)
    return (
        write_tensor_pack(Kamerton._engine_state_records(parameters)),
        dump.descriptor_storage,
        dump.state_tensorpack_storage,
        dump.neuron_reset_generation_ledger_storage,
    )
end

"""Check logical reset values and untouched encoded blocks, without a cross-route codec tolerance."""
function assert_two_cohort_reset(configuration, inputs, result, reference)
    model = configuration.model_configuration
    observed = result.state_and_ledger.optimizer_state
    expected = reference.state_and_ledger.optimizer_state
    @test model.model_width == 64
    @test write_tensor_pack(Kamerton._engine_state_records(result.parameter_registry)) ==
          write_tensor_pack(Kamerton._engine_state_records(reference.parameter_registry))
    prior_states = inputs.state.optimizer_state.parameter_states
    parameter_names(states) = Tuple(row.descriptor.name.canonical_name for row in states)
    names = parameter_names(prior_states)
    @test names ==
          parameter_names(observed.parameter_states) ==
          parameter_names(expected.parameter_states)
    @test allunique(names)
    unchanged_matrix = "input_projection.weight"
    overlapping_matrices =
        ("blocks.00000000.up_projection.weight", "blocks.00000000.gate_projection.weight")
    @test all(name -> name in names, (unchanged_matrix, overlapping_matrices...))
    for (prior, next, fixed) in
        zip(prior_states, observed.parameter_states, expected.parameter_states)
        name = prior.descriptor.name.canonical_name
        for (moment, zero_code) in ((:first_moment, 0x7f), (:second_moment, 0x00))
            previous, candidate = getproperty(prior, moment), getproperty(next, moment)
            if name == unchanged_matrix || name in overlapping_matrices
                @test previous isa BlockwiseQ8MomentStorage &&
                      candidate isa BlockwiseQ8MomentStorage
            end
            if previous isa Binary32MomentStorage
                @test candidate.value_storage == getproperty(fixed, moment).value_storage
            elseif name == unchanged_matrix
                @test candidate.code_storage == previous.code_storage
                @test candidate.scale_storage == previous.scale_storage
            elseif name in overlapping_matrices
                # Rows 1 and 2 (zero-based) share block 0. No other block is re-encoded.
                @test all(==(zero_code), codeunits(candidate.code_storage)[65:192])
                @test codeunits(candidate.code_storage)[257:end] ==
                      codeunits(previous.code_storage)[257:end]
                @test codeunits(candidate.scale_storage)[5:end] ==
                      codeunits(previous.scale_storage)[5:end]
            end
        end
    end
    ages, expected_ages = observed.cohort_ages, expected.cohort_ages
    @test ages.first_beta_product_storage == expected_ages.first_beta_product_storage
    @test ages.second_beta_product_storage == expected_ages.second_beta_product_storage
    @test ages.update_count == inputs.state.optimizer_state.cohort_ages.update_count
    @test result.generation_ledger_payload == reference.generation_ledger_payload
end

function assert_reset_checkpoint_retry(configuration, initialization, candidate, golden)
    parameters = candidate.parameter_registry
    bindings = OptimizerStateBindings(configuration, parameters)
    checkpoint = dump_state(bindings, candidate.state_and_ledger)
    function restore(member, history)
        state = load_state(bindings, member)
        return load_training(
            configuration,
            parameters,
            state,
            initialization;
            last_reset_event = history,
        )
    end
    # Neither a changed state byte nor a missing event authorizes a fresh resident owner.
    invalid_member = captured_test_failure(
        () -> restore(corrupt_optimizer_tensorpack(checkpoint), candidate),
    )
    @test invalid_member isa OptimizerError &&
          invalid_member.code === :payload_authentication_failed
    missing_event = captured_test_failure(() -> restore(checkpoint, nothing))
    @test missing_event isa OptimizerError &&
          missing_event.code === :invalid_phase_authority

    restored = restore(checkpoint, candidate)
    @test restored.optimizer_state.last_reset_event.event_sha256 == candidate.event_sha256
    saved = Kamerton.compute_train_dump_state(restored)
    @test saved.parameter_registry.parameter_generation_id ==
          parameters.parameter_generation_id
    @test write_tensor_pack(Kamerton._engine_state_records(saved.parameter_registry)) ==
          golden["reset_parameters"]
    redump = dump_state(
        OptimizerStateBindings(configuration, saved.parameter_registry),
        saved.state_and_ledger,
    )
    @test redump.descriptor_storage == checkpoint.descriptor_storage
    @test codeunits(redump.state_tensorpack_storage) ==
          golden["reset_optimizer_state_tensorpack"]
    @test codeunits(redump.neuron_reset_generation_ledger_storage) ==
          golden["reset_neuron_reset_ledger"]
end

@testset "Should reproduce the fixed q8 reset and preserve resident state when the ROCm reset material is corrupt" begin
    # Given: case 3's authenticated apply-2 state; at least one moment really is blockwise q8.
    golden = authenticated_golden_case_bytes(
        "3",
        "bf16";
        expected_case_id = "hybrid_q8_four_apply_v1",
    )
    configuration = configuration_identity_replace(
        authenticated_configuration_fixture(golden["configuration"]);
        execution = calibrated_gpu_execution(),
    )
    inputs, sources = golden_reset_sources(golden, configuration)
    @test any(
        pair -> pair.first_moment isa BlockwiseQ8MomentStorage,
        inputs.state.optimizer_state.parameter_states,
    )
    # When: the ordinary reset runs on its physically observed GPU with fixed persisted inputs.
    products = REACTANT_EXTENSION._reactant_runner_reset_candidate(configuration, sources)
    # Then: check full parameter, code/scale and ledger bytes, age and explicit event differences.
    @test products.observation.value == configuration.execution_configuration.device_id
    assert_golden_reset_reproduced(golden, configuration, products.candidate, inputs)
    assert_reset_checkpoint_retry(
        configuration,
        inputs.initialization,
        products.candidate,
        golden,
    )

    # Keep the same resident state and poison only the independently checked reset material digest.
    backend = REACTANT_EXTENSION.ReactantComputeBackend("rocm")
    model, optimizer =
        configuration.model_configuration, configuration.optimizer_configuration
    resident_parameters = Tuple(
        Kamerton.backend_array(backend, Vector{Float32}(parameter_values(entry))) for
        entry in inputs.parameters
    )
    resident_state = Kamerton.compute_place_optimizer_state(
        backend,
        model,
        optimizer,
        inputs.parameters.parameter_generation_id,
        inputs.state.optimizer_state,
        inputs.state.neuron_reset_generation_ledger,
    )
    before = resident_reset_checkpoint(
        backend,
        configuration,
        resident_parameters,
        resident_state,
    )
    function apply_resident_reset(coordinates, authorities, provider)
        return Kamerton.backend_execution_scope(backend) do
            Kamerton.compute_reset_neurons(
                backend,
                model,
                optimizer,
                authorities.configuration_sha256,
                resident_parameters,
                resident_state,
                coordinates,
                authorities,
                provider,
            )
        end
    end
    # Authentication of replacement values must precede adoption.
    error = captured_test_failure() do
        apply_resident_reset(
            inputs.coordinates,
            inputs.authorities,
            OptimizerTestResetProvider(model, true),
        )
    end
    # No master, moment word, block scale, age, generation, or ledger entry may change on refusal.
    @test error isa OptimizerError && error.code === :invalid_reset_material
    @test resident_reset_checkpoint(
        backend,
        configuration,
        resident_parameters,
        resident_state,
    ) == before

    # Retry with two valid reset rows in the same q8 block of the up and gate matrices.
    coordinates = (OptimizerResetCoordinate(0, 1), OptimizerResetCoordinate(0, 2))
    action = bytes2hex(Kamerton.sha256(codeunits("reset-neurons:block-0:intermediate-1,2")))
    original = inputs.authorities
    authorities = OptimizerResetAuthorityValues(;
        (
            name => getproperty(original, name) for
            name in propertynames(original) if name !== :action_identity_sha256
        )...,
        action_identity_sha256 = action,
    )
    request = OptimizerResetRequest(
        inputs.parameters,
        inputs.state,
        coordinates,
        Vector{UInt8}(inputs.ledger),
        authorities,
    )
    material = OptimizerTestResetProvider(model, false)
    # The same state can reset successfully after refusal.
    changed = apply_resident_reset(coordinates, authorities, material)
    logical =
        reset_state(model, optimizer, authorities.configuration_sha256, request, material)
    # Compare exact replacements and untouched encoded blocks, not another route's re-encoding.
    assert_two_cohort_reset(configuration, inputs, changed.candidate, logical)
    @test resident_reset_checkpoint(
        backend,
        configuration,
        resident_parameters,
        resident_state,
    ) == before
end
