const _RESET_CONFIGURATION_IDENTITY = "kamerton:configuration:1.0"
const _RESET_MATERIAL_PROVIDER_IDENTITY = "kamerton:reset-material-provider:1.0"
const _RESET_MATERIAL_ROUTE_IDENTITY = "kamerton:prng:neuron-reset-weight-slices:1"
const _RESET_SLICE_DOMAIN = Vector{UInt8}(codeunits("kamerton.neuron-reset-slice/v1\0"))

function _authenticate_reset_current(model, configuration, expected_sha, request)
    _authenticate_reset_authorities(model, expected_sha, request)
    _validate_parameter_registry(model, request.parameter_registry)
    generation = request.parameter_registry.parameter_generation_id
    generation.value == request.authorities.current_parameter_generation_id || throw(
        OptimizerError(
            :invalid_reset_authority,
            "reset current parameter generation is stale",
        ),
    )
    _validate_optimizer_state(
        model,
        configuration,
        generation,
        request.current.optimizer_state,
    )
    prior = _authenticate_reset_ledger(
        model,
        generation,
        request.current.neuron_reset_generation_ledger,
        request.generation_ledger_payload,
        request.authorities,
    )
    return generation, prior
end

function _authenticate_reset_ledger(
    model,
    generation::ParameterGenerationId,
    expected_ledger::NeuronResetGenerationLedger,
    generation_ledger_payload::AbstractString,
    authorities::OptimizerResetAuthorityValues,
)
    prior = _authenticate_reset_ledger_payload(
        model,
        generation,
        generation_ledger_payload,
        authorities,
    )
    prior == expected_ledger || throw(
        OptimizerError(
            :invalid_reset_authority,
            "reset ledger bytes disagree with current optimizer continuity",
        ),
    )
    return prior
end

function _authenticate_reset_ledger_payload(
    model,
    generation::ParameterGenerationId,
    generation_ledger_payload::AbstractString,
    authorities::OptimizerResetAuthorityValues,
)
    generation.value == authorities.current_parameter_generation_id || throw(
        OptimizerError(
            :invalid_reset_authority,
            "reset current parameter generation is stale",
        ),
    )
    ledger_payload = Vector{UInt8}(codeunits(generation_ledger_payload))
    bytes2hex(sha256(ledger_payload)) == authorities.generation_ledger_sha256 || throw(
        OptimizerError(
            :invalid_reset_authority,
            "reset ledger digest does not authenticate its bytes",
        ),
    )
    prior = _decode_neuron_reset_ledger(model, ledger_payload)
    prior.initialization_event_identity_sha256 ==
    authorities.initialization_event_identity_sha256 || throw(
        OptimizerError(
            :invalid_reset_authority,
            "reset ledger bytes disagree with current optimizer continuity",
        ),
    )
    return prior
end

function _authenticate_reset_authorities(model, expected_configuration_sha, request)
    return _authenticate_reset_authority_values(
        model,
        expected_configuration_sha,
        request.authorities,
    )
end

function _authenticate_reset_authority_values(
    model,
    expected_configuration_sha,
    authorities::OptimizerResetAuthorityValues,
)
    _require_reset_configuration_authority(expected_configuration_sha, authorities)
    identities = (
        authorities.current_parameter_generation_id,
        authorities.generation_ledger_sha256,
        authorities.initialization_event_identity_sha256,
        authorities.action_identity_sha256,
    )
    all(_is_sha256, identities) && (
        authorities.policy_identity_sha256 === nothing ||
        _is_sha256(authorities.policy_identity_sha256)
    ) || throw(
        OptimizerError(:invalid_reset_authority, "reset identity authority is malformed"),
    )
    occursin(r"^0x[0-9a-f]{16}\z", authorities.parameter_seed_identity) &&
    authorities.neuron_reset_prng_identity ==
    _consumed_versions()["spec_versions"]["neuron_reset_prng"] || throw(
        OptimizerError(:invalid_reset_authority, "reset seed or PRNG authority is invalid"),
    )
    return nothing
end

function _require_reset_configuration_authority(expected_configuration_sha, authorities)
    expected_configuration_sha isa AbstractString &&
    _is_sha256(expected_configuration_sha) &&
    authorities.configuration_identity == _RESET_CONFIGURATION_IDENTITY &&
    authorities.configuration_sha256 == expected_configuration_sha || throw(
        OptimizerError(
            :invalid_reset_authority,
            "reset configuration authority is invalid",
        ),
    )
    return nothing
end
