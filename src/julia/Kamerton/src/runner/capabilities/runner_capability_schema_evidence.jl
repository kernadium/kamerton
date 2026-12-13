function _runner_parse_capability_evidence_route end

function _runner_parse_capability_evidence_route(
    ::Val,
    ::_JsonObject,
    ::RunnerCapabilityAuthority,
)
    throw(
        RunnerError(
            :invalid_result,
            "capability evidence parser is not loaded for this route",
        ),
    )
end

function _runner_parse_capability_evidence(
    payload::RunnerArtifactPayload,
    authority::RunnerCapabilityAuthority,
)
    bytes = _runner_bytes(payload.bytes)
    document = try
        _check_runner_json_depth(bytes)
        _parse_json(bytes)
    catch error
        error isa Union{ConfigurationError,RunnerError} || rethrow()
        throw(
            RunnerError(:invalid_result, "capability evidence is not bounded strict JSON"),
        )
    end
    _canonical_json(document) == bytes || throw(
        RunnerError(:invalid_result, "capability evidence must be canonical RFC 8785 JSON"),
    )
    document isa _JsonObject ||
        throw(RunnerError(:invalid_result, "capability evidence must be one object"))
    schema = _runner_string(
        _runner_capability_member(document, "schema"),
        "capability evidence schema",
    )
    if authority.requested_execution.backend_id == "reactant_xla"
        schema == _RUNNER_REACTANT_CAPABILITY_EVIDENCE_SCHEMA || throw(
            RunnerError(
                :invalid_result,
                "capability evidence schema is unsupported for the Reactant route",
            ),
        )
        return _runner_parse_capability_evidence_route(
            Val(:reactant_xla),
            document,
            authority,
        )
    end
    schema == _RUNNER_CAPABILITY_EVIDENCE_SCHEMA || throw(
        RunnerError(
            :invalid_result,
            "capability evidence schema is unsupported for this route",
        ),
    )
    return _runner_parse_host_capability_evidence(document, authority)
end

function _runner_parse_host_capability_evidence(
    document::_JsonObject,
    authority::RunnerCapabilityAuthority,
)
    root = _runner_closed_object(
        document,
        (
            "assessment_identity",
            "battery_revision",
            "device_key",
            "dtype_predicates",
            "dtype_probes",
            "executed_runtime_identity",
            "fixture_identity",
            "predicate_id",
            "predicate_value",
            "producer_identity_sha256",
            "provider_predicates",
            "schema",
            "topology_queries",
            "witness_results",
            _runner_resident_forward_evidence_fields(document)...,
        ),
        "capability evidence",
    )
    _runner_string(root["schema"], "capability evidence schema") ==
    _RUNNER_CAPABILITY_EVIDENCE_SCHEMA ||
        throw(RunnerError(:invalid_result, "capability evidence schema is unsupported"))
    _runner_sha256(root["assessment_identity"], "capability assessment identity")
    _runner_capability_nonblank(root["battery_revision"], "capability battery_revision")
    _runner_capability_nonblank(
        root["executed_runtime_identity"],
        "capability executed_runtime_identity",
    )
    _runner_validate_fixture_identity(root["fixture_identity"])
    predicate =
        _runner_capability_boolean(root["predicate_value"], "strict predicate_value")
    _runner_validate_witness_results(root["witness_results"], predicate)
    _runner_string(root["producer_identity_sha256"], "evidence producer identity") ==
    authority.producer_identity_sha256 || throw(
        RunnerError(:invalid_result, "capability evidence has a foreign producer identity"),
    )
    _runner_validate_evidence_denominators(root, authority)
    _runner_validate_dtype_probes(root)
    _runner_validate_topology_queries(root["topology_queries"])
    _runner_validate_resident_forward_assessment(root, document, "julia")
    return (
        document = document,
        root = root,
        device_key = _runner_capability_device_key(
            root["device_key"],
            "capability evidence device_key",
        ),
        topology = _runner_host_topology_expectations(),
    )
end
