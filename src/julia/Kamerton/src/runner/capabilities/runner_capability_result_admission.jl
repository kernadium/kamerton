function _runner_require_capability_route_success(authority, evidence, predicates)
    if _runner_has_registration(authority, _RUNNER_ENVIRONMENT_MATH_KIND)
        strict =
            _runner_require_registration(authority, nothing, _RUNNER_ENVIRONMENT_MATH_KIND)
        evidence.root["predicate_id"] == strict.predicate_id &&
        evidence.root["predicate_value"] ===
        predicates[strict.predicate_id].predicate_value || throw(
            RunnerError(
                :invalid_result,
                "strict capability identity or value is unauthenticated",
            ),
        )
    else
        target =
            _runner_require_registration(authority, nothing, _RUNNER_TARGET_IDENTITY_KIND)
        predicates[target.predicate_id].predicate_value === true || throw(
            RunnerError(
                :invalid_result,
                "a capability success requires its observed target-identity predicate",
            ),
        )
    end
    return nothing
end

function _runner_validate_capability_result(
    value,
    request::RunnerRequest,
    evidence,
    artifact::RunnerArtifactReference,
    authority::RunnerCapabilityAuthority,
)
    result = _runner_closed_object(
        value,
        (
            "dtype_denominator_id",
            "device_rows",
            "predicate_rows",
            "selftest_fixture_roster_sha256",
            "training_state_residency",
            "repeatability",
            (
                haskey(evidence.root, "resident_forward_sequence") ?
                ("resident_forward_sequence",) : ()
            )...,
        ),
        "capabilities result",
    )
    _runner_validate_route_declarations(result, request.requested_execution.engine_id)
    _runner_require_resident_forward_evidence(result, evidence)
    _runner_sha256(result["selftest_fixture_roster_sha256"], "declared selftest roster") ==
    _runner_selftest_roster_sha256(request.requested_execution.engine_id) || throw(
        RunnerError(
            :invalid_result,
            "capability selftest roster differs from declared execution routes",
        ),
    )
    _runner_string(result["dtype_denominator_id"], "dtype_denominator_id") ==
    _RUNNER_PROTOCOL_CONTRACT_ID || throw(
        RunnerError(:invalid_result, "capability dtype denominator identity is invalid"),
    )
    device_rows = _runner_array(result["device_rows"], "capability device_rows")
    length(device_rows) == 1 || throw(
        RunnerError(
            :invalid_result,
            "current Julia capability route must report exactly one device",
        ),
    )
    device_record = _runner_closed_object(
        device_rows[1],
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
    device_key = _runner_capability_flat_key(device_record, "capability device")
    predicates = _runner_validate_capability_predicates(
        result["predicate_rows"],
        evidence,
        artifact,
        authority,
        device_key,
    )
    _runner_require_capability_route_success(authority, evidence, predicates)
    _runner_validate_capability_device(
        device_rows[1],
        request,
        evidence,
        artifact,
        authority,
        predicates,
    )
    return nothing
end

"""
PROTOCOL-001 report_rules/11: provenance is exactly the five closed members. A capabilities
success consumes no state and runs no training, selftest or update, so every member is empty or
null; the producer identity is bound by the evidence and every evidence reference instead.
"""
function _runner_validate_capability_provenance(value)
    provenance = _runner_closed_object(
        value,
        (
            "snapshots",
            "train_steps",
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256",
        ),
        "capabilities provenance",
    )
    isempty(_runner_array(provenance["snapshots"], "provenance snapshots")) &&
    isempty(_runner_array(provenance["train_steps"], "provenance train_steps")) &&
    provenance["selftest"] === nothing &&
    provenance["update_evidence"] === nothing &&
    provenance["source_state_configuration_sha256"] === nothing || throw(
        RunnerError(
            :invalid_result,
            "capabilities provenance must carry no snapshot, step, selftest, update or source state",
        ),
    )
    return nothing
end

function _authenticate_runner_capability_success(
    root::Dict,
    request::RunnerRequest,
    result::RunnerExecutionResult,
    authority::RunnerCapabilityAuthority,
)
    length(result.outputs) == 1 || throw(
        RunnerError(
            :invalid_result,
            "capability success must carry one retained evidence artifact",
        ),
    )
    payload = result.outputs[1]
    evidence = _runner_parse_capability_evidence(payload, authority)
    _runner_capability_key_matches_request(evidence.device_key, request) || throw(
        RunnerError(
            :invalid_result,
            "capability evidence belongs to another execution route",
        ),
    )
    _runner_validate_capability_provenance(root["provenance"])
    authority.target_identity !== nothing &&
    evidence.device_key.target_identity == authority.target_identity || throw(
        RunnerError(
            :invalid_result,
            "capability evidence target identity is not the observed authority target",
        ),
    )
    _runner_validate_capability_result(
        root["capabilities"],
        request,
        evidence,
        payload.reference,
        authority,
    )
    return nothing
end
