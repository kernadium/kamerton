function _runner_capability_reference(
    artifact::RunnerArtifactReference,
    authority::RunnerCapabilityAuthority,
    device::Dict,
    pointer::String;
    query_id = nothing,
    predicate = nothing,
)
    record = Dict{String,Any}(
        "evidence_path" => artifact.path,
        "evidence_media_type" => artifact.media_type,
        "evidence_byte_count" => string(artifact.byte_count),
        "evidence_sha256" => artifact.sha256,
        "evidence_json_pointer" => pointer,
        "producer_argv" => Any[authority.producer_argv...],
        "producer_exit_code" => 0,
        "producer_identity_sha256" => authority.producer_identity_sha256,
    )
    if predicate === nothing
        record["provenance_class"] = "runtime_query"
        record["query_id"] = query_id
        record["executed_device_identity"] = deepcopy(device)
    else
        record["provenance_class"] = "compile_target"
        record["target_identity"] = deepcopy(device["target_identity"])
        record["capability_predicate"] = predicate
    end
    return record
end

"""One executed assessment names every device-route query; host queries name their own fact."""
function _runner_capability_query_id(
    evidence,
    authority::RunnerCapabilityAuthority,
    subject::String,
)
    (
        _runner_capability_device_route(authority) ||
        authority.requested_execution.backend_id == "reactant_xla" ||
        endswith(subject, _RUNNER_ENVIRONMENT_MATH_KIND)
    ) && return evidence.root["assessment_identity"]
    return "julia.runtime_query.$subject"
end

function _runner_capability_slot(
    expectation::_RunnerTopologyExpectation,
    slot_id::String,
    evidence,
    authority::RunnerCapabilityAuthority,
    reference_for,
)
    if expectation.state === :not_applicable
        registration =
            _runner_require_registration(authority, nothing, expectation.route_kind::String)
        return Dict{String,Any}(
            "slot_state" => "not_applicable",
            "reason_code" => registration.unsupported_reason_code,
            "route_predicate" => Dict{String,Any}(
                "predicate_id" => registration.predicate_id,
                "predicate_value" => false,
            ),
        )
    end
    reference = reference_for(
        expectation.pointer;
        query_id = _runner_capability_query_id(evidence, authority, "topology.$slot_id"),
    )
    expectation.state === :reported && return Dict{String,Any}(
        "slot_state" => "reported",
        "value" => expectation.value,
        "provenance" => reference,
    )
    return Dict{String,Any}(
        "slot_state" => "not_exposed",
        "reason_code" => _RUNNER_NOT_EXPOSED_REASON,
        "non_exposure_evidence" => reference,
    )
end

function _runner_capability_topology(
    evidence,
    authority::RunnerCapabilityAuthority,
    reference_for,
)
    slot(slot_id) = _runner_capability_slot(
        evidence.topology[slot_id],
        slot_id,
        evidence,
        authority,
        reference_for,
    )
    level(name) = Dict{String,Any}(
        "capacity" => slot("cache_hierarchy.$name.capacity"),
        "line_size" => slot("cache_hierarchy.$name.line_size"),
    )
    return Dict{String,Any}(
        "compute_unit_count" => slot("compute_unit_count"),
        "wave_width" => slot("wave_width"),
        "cache_hierarchy" => Dict{String,Any}(
            "l1" => level("l1"),
            "l2" => level("l2"),
            "llc" => level("llc"),
        ),
        "shared_memory_size" => slot("shared_memory_size"),
    )
end
