# source-exception: rules=SOURCE_COMPLEXITY; reason=Equality across all eleven ExecutionConfiguration fields is one flat conjunction; owner=Julia Family
function _same_runner_execution(left::ExecutionConfiguration, right::ExecutionConfiguration)
    return left.engine_id == right.engine_id &&
           left.backend_id == right.backend_id &&
           left.provider_id == right.provider_id &&
           left.configuration_id == right.configuration_id &&
           left.target_id == right.target_id &&
           left.device_id == right.device_id &&
           left.master_dtype == right.master_dtype &&
           left.compute_dtype == right.compute_dtype &&
           left.accumulation_dtype == right.accumulation_dtype &&
           left.storage_dtype == right.storage_dtype &&
           left.materialization_permission == right.materialization_permission
end

function _runner_report_artifact(value, role::String)
    record = _runner_closed_object(
        value,
        ("name", "contract_id", "media_type", "path", "byte_count", "sha256"),
        role,
    )
    return RunnerArtifactReference(
        _runner_string(record["name"], "$role name"),
        _runner_string(record["contract_id"], "$role contract_id"),
        _runner_string(record["media_type"], "$role media_type"),
        _runner_string(record["path"], "$role path"),
        _runner_string(record["byte_count"], "$role byte_count"),
        _runner_string(record["sha256"], "$role sha256"),
    )
end

function _runner_status_for_exit(exit_code::Int)
    return (
        "success",
        "failed",
        "usage_or_configuration_error",
        "non_finite",
        "io_or_format_error",
        "capability_refused",
    )[exit_code+1]
end

function _authenticate_runner_refusal(
    value,
    request::RunnerRequest,
    authority::RunnerCapabilityAuthority,
)
    refusal = _runner_closed_object(
        value,
        ("reason_code", "explanation", "capability_predicate_id", "predicate_value"),
        "capability refusal",
    )
    reason_code = _runner_capability_nonblank(refusal["reason_code"], "refusal reason_code")
    _runner_capability_nonblank(refusal["explanation"], "refusal explanation")
    predicate_id = _runner_capability_nonblank(
        refusal["capability_predicate_id"],
        "refusal capability_predicate_id",
    )
    refusal["predicate_value"] === false || throw(
        RunnerError(:invalid_result, "capability-refusal predicate must be exactly false"),
    )
    registration = _runner_require_registration(authority, predicate_id)
    registration.provider_route_id == _runner_provider_route(request.requested_execution) ||
        throw(
            RunnerError(
                :invalid_result,
                "capability refusal predicate belongs to another route",
            ),
        )
    registration.unsupported_reason_code == reason_code || throw(
        RunnerError(
            :invalid_result,
            "capability refusal reason differs from its predicate registration",
        ),
    )
    return nothing
end

function _runner_reached_route(request::RunnerRequest)
    return "$(request.requested_execution.engine_id).$(request.verb)"
end

function _authenticate_runner_error(value, request::RunnerRequest, exit_code::Int)
    value isa _JsonObject ||
        throw(RunnerError(:invalid_result, "protocol error must be one object"))
    raw = Dict(value.members)
    reason_code =
        _runner_capability_nonblank(get(raw, "reason_code", nothing), "error reason_code")
    expected_fields =
        reason_code == "operation_not_implemented" ?
        ("reason_code", "message", "reached_route") : ("reason_code", "message")
    record = _runner_closed_object(value, expected_fields, "protocol error")
    _runner_capability_nonblank(record["message"], "error message")
    if reason_code == "operation_not_implemented"
        exit_code == 1 || throw(
            RunnerError(
                :invalid_result,
                "operation_not_implemented must use report-first failed exit one",
            ),
        )
        reached_route =
            _runner_capability_nonblank(record["reached_route"], "error reached_route")
        reached_route == _runner_reached_route(request) || throw(
            RunnerError(
                :invalid_result,
                "operation_not_implemented does not name the exact reached route",
            ),
        )
    end
    return nothing
end

# source-exception: rules=SOURCE_COMPLEXITY; reason=Authenticate success, capability-refusal, and protocol-error report shapes in one closed exit-code dispatch; owner=Julia Family
function _authenticate_runner_report_shape(
    root::Dict,
    request::RunnerRequest,
    result::RunnerExecutionResult,
    exit_code::Int,
    authority::Union{Nothing,RunnerCapabilityAuthority},
)
    root["provenance"] isa _JsonObject ||
        throw(RunnerError(:invalid_result, "report provenance must be one object"))
    refusal = root["refusal"]
    protocol_error = root["error"]
    capabilities = root["capabilities"]
    if exit_code == 0
        refusal === nothing && protocol_error === nothing || throw(
            RunnerError(:invalid_result, "success report cannot carry refusal or error"),
        )
        if request.verb == "capabilities"
            authority isa RunnerCapabilityAuthority || throw(
                RunnerError(
                    :invalid_result,
                    "capabilities success requires capability authority",
                ),
            )
            _authenticate_runner_capability_success(root, request, result, authority)
        else
            capabilities === nothing || throw(
                RunnerError(
                    :invalid_result,
                    "non-capabilities report cannot carry capabilities",
                ),
            )
        end
    elseif exit_code == 5
        authority isa RunnerCapabilityAuthority || throw(
            RunnerError(
                :invalid_result,
                "capability refusal requires capability authority",
            ),
        )
        refusal isa _JsonObject && protocol_error === nothing && capabilities === nothing ||
            throw(
                RunnerError(:invalid_result, "capability refusal report shape is invalid"),
            )
        _authenticate_runner_refusal(refusal, request, authority)
    else
        protocol_error isa _JsonObject && refusal === nothing && capabilities === nothing ||
            throw(RunnerError(:invalid_result, "failure report shape is invalid"))
        _authenticate_runner_error(protocol_error, request, exit_code)
    end
    return nothing
end

function _authenticate_runner_artifacts(
    root::Dict,
    key::String,
    expected,
    role::String,
    source_label::String,
)
    reported = map(
        value -> _runner_report_artifact(value, "report $role"),
        _runner_array(root[key], "report $key"),
    )
    length(reported) == length(expected) ||
        throw(RunnerError(:invalid_result, "report $role evidence is incomplete"))
    all(eachindex(reported)) do index
        _same_artifact_reference(reported[index], expected[index])
    end || throw(
        RunnerError(:invalid_result, "report $role evidence disagrees with $source_label"),
    )
    return nothing
end

# source-exception: rules=SOURCE_COMPLEXITY; reason=Authenticate complete protocol report envelope, request binding, execution route, and artifacts in one pass; owner=Julia Family
function _authenticate_runner_result_unmapped(
    request::RunnerRequest,
    result::RunnerExecutionResult,
    authority::Union{Nothing,RunnerCapabilityAuthority},
)
    _require_authenticated_runner_request(request)
    (
        authority === nothing ||
        _same_runner_execution(authority.requested_execution, request.requested_execution)
    ) || throw(
        RunnerError(:invalid_result, "capability authority belongs to another execution"),
    )
    bytes, document = _runner_authenticated_report_document(request, result)
    _canonical_json(document) == bytes ||
        throw(RunnerError(:invalid_result, "report bytes must be canonical RFC 8785 JSON"))
    root = _runner_closed_object(
        document,
        (
            "contract_id",
            "request_id",
            "request_sha256",
            "verb",
            "status",
            "exit_code",
            "requested_execution",
            "resolved_execution",
            "inputs",
            "outputs",
            "refusal",
            "error",
            "capabilities",
            "provenance",
        ),
        "report",
    )
    _require_runner_report_request_binding(root, request)
    raw_exit = root["exit_code"]
    raw_exit isa Integer && !(raw_exit isa Bool) && 0 <= raw_exit <= 5 || throw(
        RunnerError(:invalid_result, "report exit_code is outside the closed registry"),
    )
    exit_code = Int(raw_exit)
    exit_code == result.exit_code ||
        throw(RunnerError(:invalid_result, "report/result exit mismatch"))
    _runner_string(root["status"], "report status") == _runner_status_for_exit(exit_code) ||
        throw(RunnerError(:invalid_result, "report status disagrees with exit_code"))
    requested = _runner_execution(root["requested_execution"])
    resolved = _runner_execution(root["resolved_execution"])
    _same_runner_execution(requested, request.requested_execution) ||
        throw(RunnerError(:invalid_result, "report requested execution disagrees"))
    _same_runner_execution(requested, resolved) ||
        throw(RunnerError(:invalid_result, "unpermitted execution substitution"))
    _authenticate_runner_artifacts(root, "inputs", request.inputs, "input", "request")
    _authenticate_runner_artifacts(
        root,
        "outputs",
        Tuple(output.reference for output in result.outputs),
        "output",
        "bytes",
    )
    _authenticate_runner_report_shape(root, request, result, exit_code, authority)
    _runner_authenticate_selftest_provenance(root, request, exit_code)
    return nothing
end

function _authenticate_runner_result(
    request::RunnerRequest,
    result::RunnerExecutionResult,
    authority::Union{Nothing,RunnerCapabilityAuthority},
)
    try
        return _authenticate_runner_result_unmapped(request, result, authority)
    catch error
        if error isa RunnerError && error.code != :invalid_result
            throw(RunnerError(:invalid_result, error.message))
        end
        rethrow()
    end
end

function _runner_authenticated_report_document(request, result)
    bytes = _runner_bytes(result.report_bytes)
    _check_runner_json_depth(bytes)
    document = try
        _parse_json(bytes)
    catch error
        error isa ConfigurationError || rethrow()
        throw(RunnerError(:invalid_result, error.message))
    end
    request.verb == "selftest" && (document = _runner_selftest_report_numbers(document))
    try
        _validate_runner_json_domain(document)
    catch error
        error isa RunnerError || rethrow()
        throw(RunnerError(:invalid_result, error.message))
    end
    return (bytes, document)
end

function _require_runner_report_request_binding(root, request)
    _runner_string(root["contract_id"], "report contract_id") ==
    _RUNNER_PROTOCOL_CONTRACT_ID ||
        throw(RunnerError(:invalid_result, "report contract_id is unsupported"))
    _runner_string(root["request_id"], "report request_id") == request.request_id ||
        throw(RunnerError(:invalid_result, "request/report request_id mismatch"))
    _runner_sha256(root["request_sha256"], "report request_sha256") == request.sha256 ||
        throw(RunnerError(:invalid_result, "request/report digest mismatch"))
    _runner_string(root["verb"], "report verb") == request.verb ||
        throw(RunnerError(:invalid_result, "request/report verb mismatch"))
    return nothing
end
