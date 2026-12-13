"""
The fifteen closed gradient_snapshot_v1 members from explicit facts. A producer passes its own request's
facts; a consumer passes the facts its request authenticates, so both sides build one exact record.
"""
function _runner_gradient_snapshot_record(;
    execution,
    configuration_digest::String,
    model::ModelConfiguration,
    parameters::ParameterRegistry,
    generation_id::String,
    input_identity,
    target_identity,
    producer,
    producer_verb::String,
    payload_inventory,
    versions,
)
    return _runner_graph_snapshot_record(;
        execution,
        configuration_digest,
        model,
        generation_id,
        fingerprint = _parameter_generation_id(parameters.entries).value,
        input_identity,
        target_identity,
        producer,
        producer_verb,
        payload_inventory,
        versions,
        phase = "backward",
        snapshot_type = "gradient_snapshot_v1",
        payload_name = "gradient_snapshot",
    )
end

"""Shared closed graph-snapshot identity grammar; numerical payloads remain backend-owned."""
function _runner_graph_snapshot_record(;
    execution,
    configuration_digest::String,
    model::ModelConfiguration,
    generation_id::String,
    fingerprint::String,
    input_identity,
    target_identity,
    producer,
    producer_verb::String,
    payload_inventory,
    versions,
    phase::String,
    snapshot_type::String,
    payload_name::String,
)
    return Dict{String,Any}(
        "spec_versions" => versions["spec_versions"],
        "file_format_versions" => versions["file_format_versions"],
        "protocol_versions" => versions["protocol_versions"],
        "configuration_sha256" => configuration_digest,
        "parameter_inventory_sha256" => _runner_parameter_inventory_sha256(model),
        # Graph-only bare parameters: generation and fingerprint are equal by the byte convention,
        # but they stay separately sourced keys (adopted generation versus recomputed bytes).
        "parameter_generation_id" => generation_id,
        "parameter_fingerprint_sha256" => fingerprint,
        "optimizer_state_identity" => nothing,
        "prng_identity" => nothing,
        "input_artifact_identities" => Any[input_identity],
        "target_artifact_identity" => target_identity,
        "execution_identities" => Dict{String,Any}(
            "requested_execution" => execution,
            "resolved_execution" => execution,
        ),
        "producer_identity" => producer,
        "snapshot_identity" => Dict{String,Any}(
            "producer_verb" => producer_verb,
            "phase" => phase,
            "type" => snapshot_type,
            "payload_artifact_name" => payload_name,
        ),
        "payload_inventory_identity" => payload_inventory,
    )
end

_runner_request_execution_object(request::RunnerRequest) =
    Dict(_parse_json(_runner_bytes(request.canonical_json)).members)["requested_execution"]

_runner_request_configuration_digest(request::RunnerRequest) =
    configuration_sha256(_runner_bytes(request.configuration_json))

"""The gradient_snapshot_v1 record of this producer request (backward or train-step)."""
function _runner_gradient_snapshot(
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    parameters::ParameterRegistry,
    generation_id::String,
    artifact::RunnerArtifactPayload,
    producer::Dict{String,Any},
    versions,
)
    references = Dict(reference.name => reference for reference in request.inputs)
    return _runner_gradient_snapshot_record(;
        execution = _runner_request_execution_object(request),
        configuration_digest = _runner_request_configuration_digest(request),
        model = configuration.model_configuration,
        parameters,
        generation_id,
        input_identity = _runner_content_identity(references["input"]),
        target_identity = _runner_content_identity(references["target"]),
        producer,
        producer_verb = request.verb,
        payload_inventory = _runner_payload_inventory(artifact),
        versions,
    )
end
