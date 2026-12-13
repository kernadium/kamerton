"""Build one complete parameter/state/ledger/event reset candidate without adoption."""
function reset_state(
    model::ModelConfiguration,
    configuration::OptimizerConfiguration,
    expected_configuration_sha256::AbstractString,
    request::OptimizerResetRequest,
    material_provider::AbstractOptimizerResetMaterialProvider,
)
    generation, prior_ledger = _authenticate_reset_current(
        model,
        configuration,
        expected_configuration_sha256,
        request,
    )
    next_ledger, slices = _prepare_reset_material(
        model,
        prior_ledger,
        generation,
        request.selected_coordinates,
        request.authorities,
        material_provider,
    )
    next_parameter_values, next_parameter_states, next_ages = _apply_reset_transition(
        model,
        request.parameter_registry,
        request.current.optimizer_state,
        slices,
    )
    _validate_parameter_registry(model, request.parameter_registry)
    next_ledger_payload = _encode_neuron_reset_ledger(model, next_ledger)
    next_ledger_sha = bytes2hex(sha256(next_ledger_payload))
    # PROTOCOL-001: reset advances transaction identity even if parameter bytes match.
    # Reuse the resident route's authenticated transcript; fingerprints remain checkpoint-owned.
    next_generation = _optimizer_device_reset_next_generation(
        generation,
        request.current.optimizer_state.cohort_ages.update_count,
        request.authorities.configuration_sha256,
        request.authorities,
        next_ledger_sha,
        slices,
    )
    next_registry =
        _parameter_registry_from_values(model, next_parameter_values, next_generation)
    next_registry.parameter_generation_id.value != generation.value || throw(
        OptimizerError(
            :parameter_generation_unchanged,
            "reset did not advance the parameter generation",
        ),
    )
    next_state = OptimizerState(
        configuration.optimizer_variant,
        Tuple(next_parameter_states),
        next_ages,
        next_registry.parameter_generation_id,
        Val(:owned),
    )
    _validate_optimizer_state(
        model,
        configuration,
        next_registry.parameter_generation_id,
        next_state,
    )
    event, event_payload = _build_reset_event(
        configuration,
        request.authorities,
        generation.value,
        next_registry.parameter_generation_id.value,
        request.authorities.generation_ledger_sha256,
        next_ledger_sha,
        slices,
    )
    return OptimizerResetCandidate(
        model,
        next_registry,
        OptimizerStateAndLedger(next_state, next_ledger),
        next_ledger_payload,
        next_ledger_sha,
        event,
        event_payload,
        bytes2hex(sha256(event_payload)),
        Val(:owned),
    )
end

function _prepare_reset_material(
    model,
    prior_ledger,
    generation::ParameterGenerationId,
    selected_coordinates,
    authorities::OptimizerResetAuthorityValues,
    material_provider::AbstractOptimizerResetMaterialProvider,
)
    next_ledger, selections =
        _advance_neuron_reset_ledger(model, prior_ledger, selected_coordinates)
    material_request = OptimizerResetMaterialRequest(
        authorities.configuration_identity,
        authorities.configuration_sha256,
        generation.value,
        authorities.parameter_seed_identity,
        authorities.initialization_event_identity_sha256,
        selections,
        authorities.neuron_reset_prng_identity,
    )
    material_result = materialize_reset(material_provider, material_request)
    slices = _authenticate_reset_material(model, material_request, material_result)
    return next_ledger, slices
end
