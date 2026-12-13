function _runner_capability_nonblank(value, role::String)
    text = _runner_string(value, role)
    !isempty(strip(text)) || throw(RunnerError(:invalid_result, "$role must be nonblank"))
    return text
end

function _runner_capability_boolean(value, role::String)
    value isa Bool || throw(RunnerError(:invalid_result, "$role must be boolean"))
    return value
end

"""Only dtype questions admit missing proof; provider/refusal predicates remain boolean."""
function _runner_capability_answer(value, role::String)
    (value isa Bool || value == "not_claimed") ||
        throw(RunnerError(:invalid_result, "$role must be boolean or not_claimed"))
    return value
end

function _runner_capability_missing_proof(registration, authority)
    registration.dtype !== nothing || throw(
        RunnerError(:invalid_result, "only dtype capability questions admit not_claimed"),
    )
    kind = registration.predicate_kind
    kind == "type_present" &&
        return "No executed conversion proves presence for this dtype."
    kind == "native_matrix_core_on_this_device" && return (
        "No emitted-instruction or executed-counter proof establishes or excludes native matrix units " *
        "for this route on the observed device."
    )
    return authority.requested_execution.backend_id == "reactant_xla" ?
           "The executed 8x8 probe retained no recognized vendor custom-call target; full training-shape library use is unproved." :
           "The selected BLAS entry has no executed library-acceleration qualification for this dtype."
end

function _runner_capability_positive_u64(value, role::String)
    count = _runner_byte_count(value, role)
    count > 0 || throw(RunnerError(:invalid_result, "$role must be positive"))
    return count
end

function _runner_capability_member(value::_JsonObject, name::String)
    for member in value.members
        member.first == name && return member.second
    end
    throw(RunnerError(:invalid_result, "capability evidence field $name is absent"))
end

function _runner_capability_target(value, role::String)
    target = _runner_closed_object(value, ("scheme", "value"), role)
    scheme = _runner_capability_nonblank(target["scheme"], "$role scheme")
    scheme in _RUNNER_CAPABILITY_TARGET_SCHEMES || throw(
        RunnerError(
            :invalid_result,
            "$role scheme is outside this engine's target-identity schemes",
        ),
    )
    return (
        scheme = scheme,
        value = _runner_capability_nonblank(target["value"], "$role value"),
    )
end

function _runner_capability_device_key(value, role::String)
    record = _runner_closed_object(
        value,
        ("engine_id", "backend_id", "provider_id", "device_id", "target_identity"),
        role,
    )
    return _runner_capability_flat_key(record, role)
end

function _runner_capability_key_matches_request(key, request::RunnerRequest)
    execution = request.requested_execution
    return key.engine_id == execution.engine_id &&
           key.backend_id == execution.backend_id &&
           key.provider_id == execution.provider_id &&
           key.device_id == execution.device_id
end
