function _runner_validate_capability_dtype_rows(
    value,
    evidence,
    predicates::Dict,
    authority,
)
    rows = _runner_array(value, "capability dtype_capabilities")
    evidence_rows = _runner_array(evidence.root["dtype_predicates"], "evidence dtype rows")
    length(rows) == length(_RUNNER_CAPABILITY_DTYPES) ||
        throw(RunnerError(:invalid_result, "capability dtype denominator is incomplete"))
    for (index, dtype) in enumerate(_RUNNER_CAPABILITY_DTYPES)
        row = _runner_closed_object(
            rows[index],
            (
                "dtype",
                "type_present",
                "library_accelerated",
                "native_matrix_core_on_this_device",
            ),
            "capability dtype row",
        )
        evidence_row = Dict((evidence_rows[index]::_JsonObject).members)
        _runner_string(row["dtype"], "capability dtype") == dtype ||
            throw(RunnerError(:invalid_result, "capability dtype order is noncanonical"))
        for kind in _RUNNER_DTYPE_PREDICATE_KINDS
            value = _runner_capability_answer(row[kind], "capability dtype predicate")
            value == evidence_row[kind] || throw(
                RunnerError(
                    :invalid_result,
                    "capability dtype value differs from retained evidence",
                ),
            )
            registration = _runner_require_registration(authority, dtype, kind)
            predicates[registration.predicate_id].predicate_value == value || throw(
                RunnerError(
                    :invalid_result,
                    "capability dtype value differs from its predicate row",
                ),
            )
        end
        row["native_matrix_core_on_this_device"] == "not_claimed" || throw(
            RunnerError(
                :invalid_result,
                "current Julia routes have no positive or negative native-matrix instruction proof",
            ),
        )
    end
    return nothing
end

function _runner_validate_capability_device(
    value,
    request::RunnerRequest,
    evidence,
    artifact::RunnerArtifactReference,
    authority::RunnerCapabilityAuthority,
    predicates::Dict,
)
    row = _runner_closed_object(
        value,
        (
            "engine_id",
            "backend_id",
            "provider_id",
            "device_id",
            "target_identity",
            "topology",
            "dtype_capabilities",
            "instruction_routes",
        ),
        "capability device row",
    )
    device_key = _runner_capability_flat_key(row, "capability device")
    device_key == evidence.device_key &&
    _runner_capability_key_matches_request(device_key, request) || throw(
        RunnerError(
            :invalid_result,
            "capability device identity is not the requested route",
        ),
    )
    _runner_validate_capability_dtype_rows(
        row["dtype_capabilities"],
        evidence,
        predicates,
        authority,
    )
    _runner_validate_instruction_routes(row["instruction_routes"])
    _runner_validate_capability_topology(
        row["topology"],
        evidence,
        artifact,
        authority,
        device_key,
        predicates,
    )
    return nothing
end
