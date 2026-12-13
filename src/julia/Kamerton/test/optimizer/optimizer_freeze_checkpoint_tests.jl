"""All persisted inputs to an optimizer step; keep byte comparisons outside execution."""
function optimizer_checkpoint_bytes(configuration, candidate, ledger)
    parameters = candidate.parameter_registry
    state = OptimizerStateAndLedger(candidate.optimizer_state, ledger)
    dump = dump_state(OptimizerStateBindings(configuration, parameters), state)
    return (
        write_tensor_pack(Kamerton._engine_state_records(parameters)),
        dump.descriptor_storage,
        dump.state_tensorpack_storage,
        dump.neuron_reset_generation_ledger_storage,
    )
end

"""Supply legal-size storage with an illegal negative-zero first scale for one q8 matrix."""
function with_negative_zero_q8_scale(state)
    pair = first(state.parameter_states)
    scales = q8_scales(pair.first_moment)
    scales[1] = -0.0f0
    invalid = Kamerton._q8_storage(:first, q8_codes(pair.first_moment), scales)
    replacement =
        Kamerton.OptimizerParameterMomentState(pair.descriptor, invalid, pair.second_moment)
    return Kamerton.OptimizerState(
        state.optimizer_variant,
        (replacement, Base.tail(state.parameter_states)...),
        state.cohort_ages,
        state.parameter_generation_id,
        Val(:owned),
    )
end

function assert_failed_updates_preserve_checkpoint(initial, apply, checkpoint, hybrid)
    parameters = initial.parameter_registry
    original = checkpoint(initial)
    # When: a nonfinite gradient, an overflowing finite update, or an invalid stored scale is refused.
    poisoned = optimizer_test_gradients(parameters)
    # Poison one borrowed word *after* the valid registry was built, so this exercises the optimizer.
    first(poisoned).tensor.storage_identity.storage[end] = NaN32
    overflowing = optimizer_test_gradients(parameters; value = floatmax(Float32))
    for (gradients, code) in
        ((poisoned, :nonfinite_gradient), (overflowing, :nonfinite_update))
        refusal = captured_test_failure(() -> apply(initial, (0,); gradients))
        @test refusal isa OptimizerError && refusal.code === code
        @test checkpoint(initial) == original
    end
    if hybrid
        invalid = with_negative_zero_q8_scale(initial.optimizer_state)
        refusal = captured_test_failure(() -> apply(initial, (0,); state = invalid))
        @test refusal isa OptimizerError && refusal.code === :state_representation_mismatch
        @test checkpoint(initial) == original
    end
end

function assert_optimizer_freeze_and_retry(backend, execution, variant)
    # Given: a 17 x 241 input projection. Its 4,097 elements span 16 full blocks and one tail.
    configuration = optimizer_test_record(;
        optimizer_variant = variant,
        input_width = 241,
        model_width = 17,
        intermediate_width = 2,
        execution_configuration = execution,
    )
    model = configuration.model_configuration
    optimizer = configuration.optimizer_configuration
    parameters = initialize_parameters(model, test_initialization_input(0))
    ledger = optimizer_test_ledger(configuration)
    initial = (;
        parameter_registry = parameters,
        optimizer_state = create_state(optimizer, model, parameters),
    )
    checkpoint(candidate) = optimizer_checkpoint_bytes(configuration, candidate, ledger)
    function apply(
        prior,
        frozen;
        gradients = optimizer_test_gradients(prior.parameter_registry; value = 0.5f0),
        state = prior.optimizer_state,
    )
        request = OptimizerStepRequest(
            prior.parameter_registry,
            gradients,
            state,
            OptimizerFreezeSelection(model, frozen),
            Kamerton._OptimizerOnlyContext(),
        )
        return Kamerton.backend_execution_scope(backend) do
            Kamerton.compute_apply_optimizer_step(backend, model, optimizer, request)
        end
    end
    input_moments(candidate) = first(candidate.optimizer_state.parameter_states)
    @test input_moments(initial).descriptor.name.canonical_name == "input_projection.weight"
    hybrid = variant === :hybrid_blockwise_adamw8bit
    @test (input_moments(initial).first_moment isa BlockwiseQ8MomentStorage) == hybrid
    original = checkpoint(initial)
    assert_failed_updates_preserve_checkpoint(initial, apply, checkpoint, hybrid)
    # Then: retry succeeds; the first row stays frozen, then a whole block stays frozen, then it thaws.
    mixed = apply(initial, (0,))
    full = apply(mixed, (0, 1))
    thawed = apply(full, ())
    @test checkpoint(mixed) == checkpoint(apply(initial, (0,)))
    @test checkpoint(initial) == original
    @test Tuple(
        item.optimizer_state.cohort_ages.update_count for item in (mixed, full, thawed)
    ) == (1, 2, 3)
    words(candidate) =
        reinterpret(UInt32, parameter_values(first(candidate.parameter_registry)))
    @test words(mixed)[1:241] == words(initial)[1:241]
    @test words(mixed)[242:482] != words(initial)[242:482]
    @test words(full)[1:482] == words(mixed)[1:482]
    @test words(thawed)[1:241] != words(full)[1:241]
    for (field, beta) in (
        (:first_beta_product_storage, optimizer.beta_one),
        (:second_beta_product_storage, optimizer.beta_two),
    )
        ages(candidate) = Kamerton._float32_values(
            getproperty(candidate.optimizer_state.cohort_ages, field),
        )
        @test ages(mixed)[1:2] == Float32[1, beta]
        @test ages(full)[1:2] == ages(mixed)[1:2]
        @test ages(thawed)[1:2] == Float32[beta, Float32(beta)*Float32(beta)]
    end
    if hybrid
        for (moment, zero_code) in ((:first_moment, 0x7f), (:second_moment, 0x00))
            previous = getproperty(input_moments(mixed), moment)
            current = getproperty(input_moments(full), moment)
            @test ncodeunits(previous.code_storage) == 4097
            @test ncodeunits(previous.scale_storage) == 17 * 4
            @test all(==(zero_code), codeunits(previous.code_storage)[1:241])
            @test any(!=(zero_code), codeunits(previous.code_storage)[242:256])
            @test codeunits(current.code_storage)[1:256] ==
                  codeunits(previous.code_storage)[1:256]
            @test codeunits(current.scale_storage)[1:4] ==
                  codeunits(previous.scale_storage)[1:4]
        end
    end
end
