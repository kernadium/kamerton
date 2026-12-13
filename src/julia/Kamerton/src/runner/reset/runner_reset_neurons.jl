"""
Ordinary `reset-neurons` on the Julia CPU BLAS and Reactant routes (PROTOCOL-001 reset-neurons binding,
reset_neurons_request_mapping, reset_selection_leaf; OPT-AGE-001 neuron_reset_transaction). One
explicit request-local reset of the selected intermediate cohorts from the authenticated complete state:
new PRNG-001 weight slices, zeroed moments, reset products, an advanced generation and ledger, the
update count unchanged. The four next-state artifacts and the produced neuron reset event publish
create-once, report last. A later state needs its producer report; a state after an earlier reset
carries that reset's `last_reset_event`.
"""

# Contract: PROTOCOL-001 phase_payload_bindings.reset-neurons roles and their artifact types.
const _RUNNER_RESET_INPUTS = (
    "parameters" => _RUNNER_TENSORPACK_IDENTITY,
    "optimizer_state" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
    "optimizer_state_tensorpack" => _RUNNER_TENSORPACK_IDENTITY,
    "neuron_reset_ledger" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
    "initialization_record" => ("kamerton:initialization:1.0", "application/json"),
    "reset_selection" => (_RUNNER_PROTOCOL_CONTRACT_ID, "application/json"),
)
const _RUNNER_RESET_OPTIONAL_INPUTS = ("parameter_state_report", "last_reset_event")
const _RUNNER_RESET_OUTPUTS = (
    "next_parameters" => _RUNNER_TENSORPACK_IDENTITY,
    "next_optimizer_state" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
    "next_optimizer_state_tensorpack" => _RUNNER_TENSORPACK_IDENTITY,
    "next_neuron_reset_ledger" => _RUNNER_OPTIMIZER_STATE_IDENTITY,
    "neuron_reset_event" => (_RUNNER_PROTOCOL_CONTRACT_ID, "application/json"),
)

function _runner_reset_configuration(request::RunnerRequest)
    request.verb == "reset-neurons" ||
        _runner_forward_not_implemented("only ordinary reset-neurons is routed here")
    return _runner_graph_configuration(request)
end

function _runner_admit_reset_neurons(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
)
    configuration.optimizer_configuration isa OptimizerConfiguration ||
        throw(ConfigurationError("reset-neurons requires a training configuration"))
    # NAMESPACE-001: the workload is null exactly when the operation has no batch; a reset has none.
    configuration.workload_configuration === nothing || throw(
        ConfigurationError(
            "reset-neurons has no batch, so its workload configuration must be null",
        ),
    )
    _runner_require_verb_input_roles(
        request,
        _RUNNER_RESET_INPUTS,
        _RUNNER_RESET_OPTIONAL_INPUTS,
        "reset-neurons",
    )
    _runner_require_verb_output_roles(request, _RUNNER_RESET_OUTPUTS, "reset-neurons")
    _runner_admit_reset_execution(executor, configuration.execution_configuration)
    return configuration
end





"""
The request-local reset selection (PROTOCOL-001 reset_selection_leaf): exact canonical
{"selected_coordinates":[{"block_number":"b","intermediate_index":"i"},...]} bytes, nonempty, ascending
by block then intermediate, unique and inside the model. Any malformed or out-of-range selection is
exit 2 (PROTOCOL-001 train_and_reset_failure_rules.exit_2).
"""
function _runner_reset_selection(model::ModelConfiguration, artifact::RunnerArtifactPayload)
    bytes = _runner_bytes(artifact.bytes)
    malformed(message) = RunnerError(:invalid_request, "reset selection " * message)
    document = try
        _parse_json(bytes)
    catch error
        error isa ConfigurationError || rethrow()
        throw(malformed("is not strict JSON"))
    end
    _canonical_json(document) == bytes || throw(malformed("is not canonical RFC 8785 JSON"))
    entries =
        document isa _JsonObject &&
        length(document.members) == 1 &&
        only(document.members).first == "selected_coordinates" ?
        only(document.members).second : nothing
    entries isa Vector && !isempty(entries) ||
        throw(malformed("must hold a nonempty selected_coordinates array"))
    decimal(value) =
        value isa String && occursin(r"^(?:0|[1-9][0-9]*)\z", value) ?
        tryparse(UInt64, value) : nothing
    coordinates = map(entries) do entry
        fields =
            entry isa _JsonObject && length(entry.members) == 2 ? Dict(entry.members) :
            nothing
        values =
            fields === nothing ||
            Set(keys(fields)) != Set(("block_number", "intermediate_index")) ? nothing :
            (decimal(fields["block_number"]), decimal(fields["intermediate_index"]))
        values !== nothing && all(!isnothing, values) || throw(
            malformed(
                "coordinates must be closed canonical unsigned-decimal block and intermediate pairs",
            ),
        )
        values[1] < model.block_count && values[2] < model.intermediate_width ||
            throw(malformed("coordinate is outside the model"))
        OptimizerResetCoordinate(values[1], values[2])
    end
    all(index -> isless(coordinates[index-1], coordinates[index]), 2:length(coordinates)) ||
        throw(
            malformed(
                "coordinates must be unique and ascending by block then intermediate",
            ),
        )
    return Tuple(coordinates)
end


"""Bind the existing reset authority once, independently of numerical backend."""
function _runner_reset_request(
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    artifacts::Dict,
    admitted,
    coordinates,
)
    digest = configuration_sha256(_runner_bytes(request.configuration_json))
    initialization = admitted.initialization
    # PROTOCOL-001 reset_neurons_request_mapping.fields: the action is this request; the policy is null.
    authorities = OptimizerResetAuthorityValues(
        configuration_identity = CONFIGURATION_CONTRACT_ID,
        configuration_sha256 = digest,
        current_parameter_generation_id = admitted.descriptor.generation.value,
        parameter_seed_identity = "0x" * string(
            initialization.parameter_seed;
            base = 16,
            pad = 16,
        ),
        generation_ledger_sha256 = artifacts["neuron_reset_ledger"].reference.sha256,
        initialization_event_identity_sha256 = admitted.state.neuron_reset_generation_ledger.initialization_event_identity_sha256,
        action_identity_sha256 = request.sha256,
        policy_identity_sha256 = nothing,
        neuron_reset_prng_identity = _consumed_versions()["spec_versions"]["neuron_reset_prng"],
    )
    return OptimizerResetRequest(
        admitted.parameters,
        admitted.state,
        coordinates,
        Vector{UInt8}(codeunits(artifacts["neuron_reset_ledger"].bytes)),
        authorities,
    )
end

"""Build and authenticate the private reset candidate (OPT-AGE-001 neuron_reset_transaction)."""
function _runner_reset_candidate(
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    artifacts::Dict,
    admitted,
    coordinates,
)
    reset_request =
        _runner_reset_request(request, configuration, artifacts, admitted, coordinates)
    digest = configuration_sha256(_runner_bytes(request.configuration_json))
    candidate = reset_state(
        configuration.model_configuration,
        configuration.optimizer_configuration::OptimizerConfiguration,
        digest,
        reset_request,
        _InitializationResetMaterialProvider(configuration, admitted.initialization),
    )
    return _runner_require_reset_candidate(admitted, candidate)
end

function _runner_require_reset_candidate(admitted, candidate)
    candidate.state_and_ledger.optimizer_state.cohort_ages.update_count ==
    admitted.state.optimizer_state.cohort_ages.update_count || throw(
        OptimizerError(
            :invalid_reset_authority,
            "a reset must not advance the diagnostic update count",
        ),
    )
    return candidate
end




function _runner_native_reset_execution_candidate(
    executor::AbstractRunnerExecutor,
    request,
    configuration,
    artifacts,
    admitted,
    coordinates,
)
    reset_request =
        _runner_reset_request(request, configuration, artifacts, admitted, coordinates)
    candidate = _runner_native_training_products(
        executor,
        request,
        configuration,
        (; admitted, reset_request),
    )
    return _runner_require_reset_candidate(admitted, candidate)
end

function _runner_reset_result(
    request::RunnerRequest,
    outputs::Tuple,
    source_configuration_sha256::String,
)
    # A reset is not an optimizer update: no update evidence (PROTOCOL-001 update_evidence.location).
    return _runner_operation_result(
        request,
        0,
        outputs;
        source_state_configuration_sha256 = source_configuration_sha256,
    )
end

_runner_reset_failure(request::RunnerRequest, error) =
    _runner_optimizer_failure(request, error, "reset_neurons")

function _runner_execute_reset_neurons(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    inputs::Tuple,
)
    try
        configuration = _runner_admit_reset_neurons(
            executor,
            request,
            _runner_reset_configuration(request),
        )
        artifacts = Dict(
            artifact.reference.name => artifact for
            artifact in _authenticate_dispatch_inputs(request, inputs)
        )
        # PROTOCOL-001 train_and_reset_failure_rules.precedence: the selection grammar, then the state joins.
        coordinates = _runner_reset_selection(
            configuration.model_configuration,
            artifacts["reset_selection"],
        )
        admitted = _runner_training_state(configuration, artifacts)
        candidate = _runner_reset_execution_candidate(
            executor,
            request,
            configuration,
            artifacts,
            admitted,
            coordinates,
        )
        dump = _runner_dump_candidate_state(configuration, candidate)
        _runner_bytes(dump.neuron_reset_generation_ledger_storage) ==
        Vector{UInt8}(codeunits(candidate.generation_ledger_payload)) || throw(
            OptimizerError(
                :invalid_reset_authority,
                "the dumped ledger differs from the reset candidate's",
            ),
        )
        declarations = Dict(output.name => output for output in request.expected_outputs)
        # The reset ledger guard above must precede parameter/state serialization.
        state_bytes = _runner_next_state_bytes(candidate.parameter_registry, dump)
        produced = Dict{String,Any}(
            "next_parameters" => state_bytes.next_parameters,
            "next_optimizer_state" => state_bytes.next_optimizer_state,
            "next_optimizer_state_tensorpack" =>
                state_bytes.next_optimizer_state_tensorpack,
            "next_neuron_reset_ledger" => state_bytes.next_neuron_reset_ledger,
            "neuron_reset_event" => Vector{UInt8}(codeunits(candidate.event_payload)),
        )
        outputs = Tuple(
            RunnerArtifactPayload(
                declarations[declaration.name],
                produced[declaration.name],
            ) for declaration in request.expected_outputs
        )
        return _runner_reset_result(request, outputs, admitted.descriptor.configuration_sha)
    catch error
        return _runner_reset_failure(request, error)
    end
end
