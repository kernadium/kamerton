"""Encode four state payloads from a caller-created, already-validated checkpoint dump."""
function _runner_next_state_bytes(parameters::ParameterRegistry, dump::OptimizerStateDump)
    return (;
        next_parameters = write_tensor_pack(_engine_state_records(parameters)),
        next_optimizer_state = _runner_bytes(dump.descriptor_storage),
        next_optimizer_state_tensorpack = _runner_bytes(dump.state_tensorpack_storage),
        next_neuron_reset_ledger = _runner_bytes(
            dump.neuron_reset_generation_ledger_storage,
        ),
    )
end

function _runner_next_state_payloads(
    declarations::Dict,
    parameters::ParameterRegistry,
    dump::OptimizerStateDump,
)
    state_bytes = _runner_next_state_bytes(parameters, dump)
    produce(name, bytes) = RunnerArtifactPayload(declarations[name], bytes)
    return Dict{String,RunnerArtifactPayload}(
        "next_parameters" => produce("next_parameters", state_bytes.next_parameters),
        "next_optimizer_state" =>
            produce("next_optimizer_state", state_bytes.next_optimizer_state),
        "next_optimizer_state_tensorpack" => produce(
            "next_optimizer_state_tensorpack",
            state_bytes.next_optimizer_state_tensorpack,
        ),
        "next_neuron_reset_ledger" =>
            produce("next_neuron_reset_ledger", state_bytes.next_neuron_reset_ledger),
    )
end

_runner_dump_candidate_state(configuration, candidate) = dump_state(
    OptimizerStateBindings(configuration, candidate.parameter_registry),
    candidate.state_and_ledger,
)

function _runner_train_step_output_payloads(
    request,
    configuration,
    candidate,
    output_bytes,
    backward_bytes,
    gradient_bytes,
)
    declarations = Dict(output.name => output for output in request.expected_outputs)
    produce(name, bytes) = RunnerArtifactPayload(declarations[name], bytes)
    dump = _runner_dump_candidate_state(configuration, candidate)
    produced = Dict{String,RunnerArtifactPayload}(
        "output" => produce("output", output_bytes),
        "backward_output" => produce("backward_output", backward_bytes),
        "gradient_snapshot" => produce("gradient_snapshot", gradient_bytes),
    )
    # Preserve the original first-three-output failures before any state encoding.
    merge!(
        produced,
        _runner_next_state_payloads(declarations, candidate.parameter_registry, dump),
    )
    return declarations, produced
end

_runner_update_side(
    parameters,
    tensorpack,
    descriptor,
    ledger,
    generation::String,
    update_count::UInt64,
) = Dict{String,Any}(
    "parameters" => _runner_content_identity(parameters),
    "optimizer_state_tensorpack" => _runner_content_identity(tensorpack),
    "optimizer_state" => _runner_content_identity(descriptor),
    "neuron_reset_ledger" => _runner_content_identity(ledger),
    "parameter_generation_id" => generation,
    "update_count" => string(update_count),
)

_runner_update_evidence(
    artifacts::Dict,
    produced::Dict,
    incoming::String,
    before_count::UInt64,
    candidate,
    after_count::UInt64,
) = Dict{String,Any}(
    "before" => _runner_update_side(
        artifacts["parameters"].reference,
        artifacts["optimizer_state_tensorpack"].reference,
        artifacts["optimizer_state"].reference,
        artifacts["neuron_reset_ledger"].reference,
        incoming,
        before_count,
    ),
    "after" => _runner_update_side(
        produced["next_parameters"].reference,
        produced["next_optimizer_state_tensorpack"].reference,
        produced["next_optimizer_state"].reference,
        produced["next_neuron_reset_ledger"].reference,
        candidate.parameter_registry.parameter_generation_id.value,
        after_count,
    ),
    "freeze_selection_artifact_identity" =>
        _runner_content_identity(artifacts["freeze_selection"].reference),
)

function _runner_pack_train_step(
    request,
    configuration,
    artifacts,
    admitted,
    candidate,
    output_bytes,
    backward_bytes,
    gradient_bytes,
    provenance;
    diagnostic_capture_bytes = nothing,
)
    before_count = admitted.state.optimizer_state.cohort_ages.update_count
    after_count = candidate.state_and_ledger.optimizer_state.cohort_ages.update_count
    after_count == before_count + 1 || throw(
        OptimizerError(
            :invalid_phase_authority,
            "one train-step must advance the diagnostic update count exactly once",
        ),
    )
    declarations, produced = _runner_train_step_output_payloads(
        request,
        configuration,
        candidate,
        output_bytes,
        backward_bytes,
        gradient_bytes,
    )
    incoming = admitted.parameters.parameter_generation_id.value
    snapshot = _runner_gradient_snapshot(
        request,
        configuration,
        admitted.parameters,
        incoming,
        produced["gradient_snapshot"],
        provenance.producer,
        provenance.versions,
    )
    evidence = _runner_update_evidence(
        artifacts,
        produced,
        incoming,
        before_count,
        candidate,
        after_count,
    )
    if haskey(declarations, "diagnostic_capture")
        diagnostic_capture_bytes === nothing && _runner_forward_not_implemented(
            "train-step capture requires retained incoming-generation stores",
        )
        payload, capture_snapshot = _runner_capture_publication(
            request,
            configuration,
            diagnostic_capture_bytes,
            snapshot,
        )
        produced["diagnostic_capture"] = payload
        snapshot = (snapshot, capture_snapshot)
    end
    outputs = Tuple(produced[declaration.name] for declaration in request.expected_outputs)
    return outputs, snapshot, evidence
end

function _runner_train_step_result(
    request::RunnerRequest,
    outputs::Tuple,
    snapshot,
    evidence,
    source_configuration_sha256::String,
)
    return _runner_operation_result(
        request,
        0,
        outputs;
        snapshots = snapshot isa Tuple ? Any[snapshot...] : Any[snapshot],
        update_evidence = evidence,
        source_state_configuration_sha256 = source_configuration_sha256,
    )
end
