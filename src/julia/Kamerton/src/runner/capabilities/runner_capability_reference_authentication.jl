function _runner_require_referenced_capability_artifact(reference, artifact)
    _runner_string(reference["evidence_path"], "evidence path") == artifact.path &&
    _runner_string(reference["evidence_media_type"], "evidence media type") ==
    artifact.media_type &&
    _runner_capability_positive_u64(
        reference["evidence_byte_count"],
        "evidence byte_count",
    ) == artifact.byte_count &&
    _runner_sha256(reference["evidence_sha256"], "evidence sha256") == artifact.sha256 ||
        throw(
            RunnerError(
                :invalid_result,
                "capability evidence reference does not authenticate the retained artifact",
            ),
        )
    return nothing
end

"""On the device route every runtime query is one executed assessment, named by its identity."""
function _runner_require_assessment_query(
    reference,
    evidence,
    authority::RunnerCapabilityAuthority,
)
    (
        _runner_capability_device_route(authority) ||
        authority.requested_execution.backend_id == "reactant_xla"
    ) && reference.provenance_class == "runtime_query" || return nothing
    reference.query_id == evidence.root["assessment_identity"] || throw(
        RunnerError(
            :invalid_result,
            "device runtime query does not bind its executed assessment identity",
        ),
    )
    return nothing
end

function _runner_capability_reference_fields(provenance_class::String)
    common = (
        "provenance_class",
        "evidence_path",
        "evidence_media_type",
        "evidence_byte_count",
        "evidence_sha256",
        "evidence_json_pointer",
        "producer_argv",
        "producer_exit_code",
        "producer_identity_sha256",
    )
    delta = if provenance_class == "runtime_query"
        ("query_id", "executed_device_identity")
    elseif provenance_class == "compile_target"
        ("target_identity", "capability_predicate")
    elseif provenance_class == "measured_for_named_target"
        ("named_target_id", "measurement_id", "owner", "expiry", "hardware_debt_registry_entry")
    else
        throw(RunnerError(:invalid_result, "capability evidence provenance class is unknown"))
    end
    return (common..., delta...)
end

function _runner_authenticate_reference_artifact(
    reference::Dict,
    artifact::RunnerArtifactReference,
    authority::RunnerCapabilityAuthority,
)
    _runner_require_referenced_capability_artifact(reference, artifact)
    arguments = _runner_array(reference["producer_argv"], "evidence producer_argv")
    Tuple(
        _runner_capability_nonblank(argument, "producer argument") for argument in arguments
    ) == authority.producer_argv ||
        throw(RunnerError(:invalid_result, "capability evidence producer argv is foreign"))
    exit_code = reference["producer_exit_code"]
    exit_code isa Integer && !(exit_code isa Bool) && exit_code == 0 || throw(
        RunnerError(
            :invalid_result,
            "capability evidence producer exit must be integer zero",
        ),
    )
    _runner_sha256(reference["producer_identity_sha256"], "evidence producer identity") ==
    authority.producer_identity_sha256 || throw(
        RunnerError(
            :invalid_result,
            "capability evidence reference has a foreign producer identity",
        ),
    )
    return nothing
end

function _runner_authenticate_reference_delta(
    reference::Dict,
    provenance_class::String,
    device_key,
)
    query_id = nothing
    target_identity = nothing
    capability_predicate = nothing
    if provenance_class == "runtime_query"
        query_id = _runner_capability_nonblank(reference["query_id"], "runtime query_id")
        _runner_capability_device_key(
            reference["executed_device_identity"],
            "runtime executed_device_identity",
        ) == device_key || throw(
            RunnerError(:invalid_result, "runtime evidence belongs to another device"),
        )
    elseif provenance_class == "compile_target"
        target_identity = _runner_capability_target(
            reference["target_identity"],
            "compile target_identity",
        )
        target_identity == device_key.target_identity || throw(
            RunnerError(:invalid_result, "compile evidence belongs to another target"),
        )
        capability_predicate = _runner_capability_predicate_reference(
            reference["capability_predicate"],
            "compile capability_predicate",
        )
    else
        for field in
            ("named_target_id", "measurement_id", "owner", "hardware_debt_registry_entry")
            _runner_capability_nonblank(reference[field], "measured evidence $field")
        end
        expiry = _runner_string(reference["expiry"], "measured evidence expiry")
        occursin(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$", expiry) ||
            throw(RunnerError(:invalid_result, "measured evidence expiry is noncanonical"))
    end
    return (
        query_id = query_id,
        target_identity = target_identity,
        capability_predicate = capability_predicate,
    )
end

function _runner_authenticate_capability_reference(
    value,
    artifact::RunnerArtifactReference,
    authority::RunnerCapabilityAuthority,
    device_key,
)
    value isa _JsonObject || throw(
        RunnerError(:invalid_result, "capability evidence reference must be one object"),
    )
    raw = Dict(value.members)
    provenance_class = _runner_capability_nonblank(
        get(raw, "provenance_class", nothing),
        "evidence provenance_class",
    )
    reference = _runner_closed_object(
        value,
        _runner_capability_reference_fields(provenance_class),
        "capability evidence reference",
    )
    _runner_authenticate_reference_artifact(reference, artifact, authority)
    pointer = _runner_capability_nonblank(
        reference["evidence_json_pointer"],
        "evidence JSON pointer",
    )
    delta = _runner_authenticate_reference_delta(reference, provenance_class, device_key)
    return (
        provenance_class = provenance_class,
        pointer = pointer,
        query_id = delta.query_id,
        target_identity = delta.target_identity,
        capability_predicate = delta.capability_predicate,
    )
end
