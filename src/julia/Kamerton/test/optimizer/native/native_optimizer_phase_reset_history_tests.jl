@testset "Should join historical reset authority when native updates continue after reset" begin
    # Given: a real reset event, current nonempty ledger, and its original initialization record.
    record, parameters, state, initialization, input, target = native_phase_fixture()
    bindings, request = optimizer_test_reset_request(record, parameters, state)
    reset = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        Kamerton._InitializationResetMaterialProvider(record, initialization),
    )
    freeze = OptimizerFreezeSelection(record.model_configuration)
    phase = cpu_phase_backward(record, reset.parameter_registry, input, target)
    history = Kamerton._native_reset_history(
        record,
        initialization,
        reset.state_and_ledger.neuron_reset_generation_ledger,
        record.optimizer_configuration.optimizer_variant,
        reset,
    )

    # When: native apply requires the event, then continues twice without reexecuting historical reset.
    @test_throws OptimizerError cpu_phase_apply(
        phase,
        reset.state_and_ledger,
        initialization,
        freeze,
    )
    first = cpu_phase_apply(
        phase,
        reset.state_and_ledger,
        initialization,
        freeze;
        last_reset_event = history,
    )
    second = cpu_resident_update(
        record,
        first.parameter_registry,
        first.state_and_ledger,
        initialization,
        input,
        target,
        freeze;
        last_reset_event = history,
    )

    # Then: current generation advances while the authenticated historical event/ledger remain unchanged.
    @test first.parameter_registry.parameter_generation_id.value !=
          reset.event.post_parameter_generation_id
    @test second.parameter_registry.parameter_generation_id !=
          first.parameter_registry.parameter_generation_id
    @test second.state_and_ledger.neuron_reset_generation_ledger ==
          reset.state_and_ledger.neuron_reset_generation_ledger
    @test second.state_and_ledger.optimizer_state.cohort_ages.update_count == UInt64(2)
    @test_throws OptimizerError cpu_phase_apply(
        cpu_phase_backward(record, parameters, input, target),
        state,
        initialization,
        freeze;
        last_reset_event = reset,
    )
end

function native_history_has_only_scalar_metadata(value)
    value isa Union{Nothing,String,Symbol,Unsigned} && return true
    value isa Union{Tuple,NamedTuple} &&
        return all(native_history_has_only_scalar_metadata, value)
    value isa Union{Kamerton._NativeResetHistory,OptimizerResetEvent} || return false
    return all(
        name -> native_history_has_only_scalar_metadata(getfield(value, name)),
        fieldnames(typeof(value)),
    )
end

@testset "Should retain only authenticated scalar event history after reset adoption when given one genuine reset candidate that owns a complete parameter/moment generation" begin
    # Given: one genuine reset candidate that owns a complete parameter/moment generation.
    record, parameters, state, initialization, _, _ = native_phase_fixture()
    bindings, request = optimizer_test_reset_request(record, parameters, state)
    reset = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        Kamerton._InitializationResetMaterialProvider(record, initialization),
    )
    ledger = reset.state_and_ledger.neuron_reset_generation_ledger
    variant = record.optimizer_configuration.optimizer_variant

    # When: the admission boundary authenticates it and extracts only compact history.
    history = Kamerton._native_reset_history(record, initialization, ledger, variant, reset)
    @test isimmutable(history)
    @test history.event.action_identity_sha256 == reset.event.action_identity_sha256
    @test native_history_has_only_scalar_metadata(history)
    @test history.event_payload == reset.event_payload
    @test history.event_sha256 == reset.event_sha256
    @test Kamerton._native_apply_lineage(
        record,
        initialization,
        ledger,
        variant,
        history,
    ) == (reset.generation_ledger_sha256, reset.event_sha256)

    # And: even extra private references on an extensible source selection cannot
    # keep a historical numerical owner alive after compact extraction.
    event = reset.event
    extended = OptimizerResetEvent(
        event.action_identity_sha256,
        event.initialization_event_identity_sha256,
        event.policy_identity_sha256,
        event.parameter_seed,
        event.optimizer_variant,
        Tuple(
            merge(slice, (obsolete_owner = reset.state_and_ledger,)) for
            slice in event.selected_slices
        ),
        event.pre_parameter_generation_id,
        event.post_parameter_generation_id,
        event.pre_generation_ledger_sha256,
        event.post_generation_ledger_sha256,
    )
    compact = Kamerton._native_reset_history(
        record,
        initialization,
        ledger,
        variant,
        Kamerton._NativeResetHistory(extended, reset.event_payload, reset.event_sha256),
    )
    @test native_history_has_only_scalar_metadata(compact)
    @test all(slice -> !hasproperty(slice, :obsolete_owner), compact.event.selected_slices)

    # Then: payload, digest, initialization and ledger authentication remain mandatory.
    @testset "Should refuse foreign history when reset lineage is authenticated" begin
        # Given: the compact authenticated event and independent history mutations.
        # When: history admission receives altered payload, digest, ledger or initialization.
        # Then: every invalid lineage refuses with OptimizerError.
        @test_throws OptimizerError Kamerton._native_reset_history(
            record,
            initialization,
            ledger,
            variant,
            Kamerton._NativeResetHistory(
                event,
                reset.event_payload * " ",
                reset.event_sha256,
            ),
        )
        @test_throws OptimizerError Kamerton._native_reset_history(
            record,
            initialization,
            ledger,
            variant,
            Kamerton._NativeResetHistory(event, reset.event_payload, "ff"^32),
        )
        @test_throws OptimizerError Kamerton._native_reset_history(
            record,
            initialization,
            NeuronResetGenerationLedger(initialization.sha256),
            variant,
            history,
        )
        other_initialization = test_initialization_record(
            record.model_configuration;
            seed = 1,
            optimizer = record.optimizer_configuration,
        )
        @test_throws OptimizerError Kamerton._native_reset_history(
            record,
            other_initialization,
            ledger,
            variant,
            history,
        )
    end

end
