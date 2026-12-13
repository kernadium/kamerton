function _runner_require_false_predicate(
    value,
    reason_code::String,
    expected_kind::String,
    predicates::Dict,
    authority::RunnerCapabilityAuthority,
)
    reference = _runner_capability_predicate_reference(value, "topology route_predicate")
    reference.predicate_value &&
        throw(RunnerError(:invalid_result, "not-applicable route predicate must be false"))
    registration = _runner_require_registration(authority, nothing, expected_kind)
    reference.predicate_id == registration.predicate_id || throw(
        RunnerError(
            :invalid_result,
            "topology route predicate names the wrong registered route",
        ),
    )
    haskey(predicates, reference.predicate_id) || throw(
        RunnerError(
            :invalid_result,
            "topology route predicate has no same-device result row",
        ),
    )
    predicates[reference.predicate_id].predicate_value === false || throw(
        RunnerError(
            :invalid_result,
            "topology route predicate does not resolve same-device false",
        ),
    )
    reason_code == registration.unsupported_reason_code || throw(
        RunnerError(
            :invalid_result,
            "topology reason differs from its predicate registration",
        ),
    )
    return nothing
end

"""Authenticate one runtime-query topology reference against its expected evidence pointer."""
function _runner_validate_topology_reference(
    value,
    expectation::_RunnerTopologyExpectation,
    evidence,
    artifact::RunnerArtifactReference,
    authority::RunnerCapabilityAuthority,
    device_key,
)
    reference =
        _runner_authenticate_capability_reference(value, artifact, authority, device_key)
    reference.provenance_class == "runtime_query" &&
    reference.pointer == expectation.pointer || throw(
        RunnerError(:invalid_result, "topology evidence reference points to another fact"),
    )
    _runner_require_assessment_query(reference, evidence, authority)
    return _runner_resolve_json_pointer(evidence.document, reference.pointer)
end

function _runner_validate_not_exposed_slot(
    value,
    expectation::_RunnerTopologyExpectation,
    evidence,
    artifact::RunnerArtifactReference,
    authority::RunnerCapabilityAuthority,
    device_key,
)
    slot = _runner_closed_object(
        value,
        ("slot_state", "reason_code", "non_exposure_evidence"),
        "topology fact slot",
    )
    _runner_string(slot["slot_state"], "topology slot_state") == "not_exposed" &&
    _runner_string(slot["reason_code"], "topology reason_code") ==
    _RUNNER_NOT_EXPOSED_REASON || throw(
        RunnerError(
            :invalid_result,
            "topology fact must carry the exact non-exposure its evidence records",
        ),
    )
    resolved = _runner_validate_topology_reference(
        slot["non_exposure_evidence"],
        expectation,
        evidence,
        artifact,
        authority,
        device_key,
    )
    resolved == "not_exposed" || throw(
        RunnerError(
            :invalid_result,
            "topology evidence pointer does not resolve non-exposure",
        ),
    )
    return nothing
end

function _runner_validate_reported_slot(
    value,
    expectation::_RunnerTopologyExpectation,
    evidence,
    artifact::RunnerArtifactReference,
    authority::RunnerCapabilityAuthority,
    device_key,
)
    slot = _runner_closed_object(
        value,
        ("slot_state", "value", "provenance"),
        "topology fact slot",
    )
    _runner_string(slot["slot_state"], "topology slot_state") == "reported" &&
    _runner_string(slot["value"], "topology reported value") == expectation.value || throw(
        RunnerError(
            :invalid_result,
            "topology reported value differs from its executed query",
        ),
    )
    resolved = _runner_validate_topology_reference(
        slot["provenance"],
        expectation,
        evidence,
        artifact,
        authority,
        device_key,
    )
    resolved == expectation.value || throw(
        RunnerError(
            :invalid_result,
            "topology provenance does not resolve the reported value",
        ),
    )
    return nothing
end

function _runner_validate_not_applicable_slot(
    value,
    expected_kind::String,
    predicates::Dict,
    authority::RunnerCapabilityAuthority,
)
    slot = _runner_closed_object(
        value,
        ("slot_state", "reason_code", "route_predicate"),
        "topology fact slot",
    )
    _runner_string(slot["slot_state"], "topology slot_state") == "not_applicable" || throw(
        RunnerError(:invalid_result, "route-owned topology fact must be not_applicable"),
    )
    reason = _runner_capability_nonblank(slot["reason_code"], "topology reason_code")
    _runner_require_false_predicate(
        slot["route_predicate"],
        reason,
        expected_kind,
        predicates,
        authority,
    )
    return nothing
end

"""The nine fact slots of one device row, keyed by their PROTOCOL-001 slot identities."""
function _runner_topology_slots(value)
    topology = _runner_closed_object(
        value,
        ("compute_unit_count", "wave_width", "cache_hierarchy", "shared_memory_size"),
        "capability topology",
    )
    cache = _runner_closed_object(
        topology["cache_hierarchy"],
        ("l1", "l2", "llc"),
        "capability cache hierarchy",
    )
    slots = Dict{String,Any}(
        "compute_unit_count" => topology["compute_unit_count"],
        "wave_width" => topology["wave_width"],
        "shared_memory_size" => topology["shared_memory_size"],
    )
    for level in ("l1", "l2", "llc")
        record = _runner_closed_object(
            cache[level],
            ("capacity", "line_size"),
            "topology cache level",
        )
        slots["cache_hierarchy.$level.capacity"] = record["capacity"]
        slots["cache_hierarchy.$level.line_size"] = record["line_size"]
    end
    return slots
end

function _runner_validate_capability_topology(
    value,
    evidence,
    artifact::RunnerArtifactReference,
    authority::RunnerCapabilityAuthority,
    device_key,
    predicates::Dict,
)
    slots = _runner_topology_slots(value)
    for slot_id in _RUNNER_TOPOLOGY_SLOT_IDS
        expectation = evidence.topology[slot_id]
        if expectation.state === :reported
            _runner_validate_reported_slot(
                slots[slot_id],
                expectation,
                evidence,
                artifact,
                authority,
                device_key,
            )
        elseif expectation.state === :not_exposed
            _runner_validate_not_exposed_slot(
                slots[slot_id],
                expectation,
                evidence,
                artifact,
                authority,
                device_key,
            )
        else
            _runner_validate_not_applicable_slot(
                slots[slot_id],
                expectation.route_kind::String,
                predicates,
                authority,
            )
        end
    end
    return nothing
end

function _runner_validate_instruction_routes(value)
    routes = _runner_array(value, "capability instruction_routes")
    isempty(routes) || throw(
        RunnerError(:invalid_result, "current Julia routes claim no instruction route"),
    )
    return nothing
end
