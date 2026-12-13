function _runner_capability_predicate_row(
    registration,
    evidence,
    authority,
    device,
    reference_for,
)
    pointer = _runner_expected_predicate_pointer(registration, authority)
    value = _runner_resolve_json_pointer(evidence.document, pointer)
    row = merge(
        deepcopy(device),
        Dict{String,Any}(
            "predicate_id" => registration.predicate_id,
            "predicate_value" => value,
            "evidence_reference" => nothing,
        ),
    )
    if value == "not_claimed"
        row["missing_proof"] = _runner_capability_missing_proof(registration, authority)
    else
        row["evidence_reference"] =
            registration.evaluation_classification == "runtime_query" ?
            reference_for(
                pointer;
                query_id = _runner_capability_query_id(
                    evidence,
                    authority,
                    registration.predicate_id,
                ),
            ) :
            reference_for(
                pointer;
                predicate = Dict{String,Any}(
                    "predicate_id" => registration.predicate_id,
                    "predicate_value" => value,
                ),
            )
    end
    return row
end

"""Compose the result from retained evidence and source-declared roster, never numerical outcomes."""
function _runner_capability_result(
    payload::RunnerArtifactPayload,
    authority::RunnerCapabilityAuthority,
)
    evidence = _runner_parse_capability_evidence(payload, authority)
    key = evidence.device_key
    device = Dict{String,Any}(
        "engine_id" => key.engine_id,
        "backend_id" => key.backend_id,
        "provider_id" => key.provider_id,
        "device_id" => key.device_id,
        "target_identity" => Dict{String,Any}(
            "scheme" => key.target_identity.scheme,
            "value" => key.target_identity.value,
        ),
    )
    reference_for(pointer; query_id = nothing, predicate = nothing) =
        _runner_capability_reference(
            payload.reference,
            authority,
            device,
            pointer;
            query_id,
            predicate,
        )
    rows = Any[]
    for registration in authority.registrations
        push!(
            rows,
            _runner_capability_predicate_row(
                registration,
                evidence,
                authority,
                device,
                reference_for,
            ),
        )
    end
    dtype_rows =
        Any[Dict{String,Any}(row.members) for row in evidence.root["dtype_predicates"]]
    row = merge(
        deepcopy(device),
        Dict{String,Any}(
            "topology" =>
                _runner_capability_topology(evidence, authority, reference_for),
            "dtype_capabilities" => dtype_rows,
            "instruction_routes" => Any[],
        ),
    )
    result = Dict{String,Any}(
        "dtype_denominator_id" => _RUNNER_PROTOCOL_CONTRACT_ID,
        "device_rows" => Any[row],
        "predicate_rows" => rows,
        "selftest_fixture_roster_sha256" =>
            _runner_selftest_roster_sha256(key.engine_id),
        "training_state_residency" => _runner_training_state_residency(key.engine_id),
        "repeatability" => _runner_repeatability(key.engine_id),
    )
    return _runner_add_resident_forward_capability!(result, evidence)
end
