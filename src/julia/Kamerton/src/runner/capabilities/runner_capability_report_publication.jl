function _runner_capability_report(
    request::RunnerRequest,
    exit_code::Int,
    outputs::Tuple,
    capabilities,
    refusal,
)
    return _runner_operation_result(request, exit_code, outputs; capabilities, refusal)
end

"""Retain the evidence, compose from its bytes, and authenticate the whole result before publication."""
function _runner_capability_success(
    request::RunnerRequest,
    authority::RunnerCapabilityAuthority,
    evidence::Dict,
)
    payload =
        RunnerArtifactPayload(only(request.expected_outputs), _canonical_json(evidence))
    capabilities = try
        _runner_capability_result(payload, authority)
    catch error
        # The engine's own evidence failed its parser: a producer fault, never a caller error.
        error isa RunnerError && error.code != :invalid_result || rethrow()
        throw(RunnerError(:invalid_result, error.message))
    end
    result = _runner_capability_report(request, 0, (payload,), capabilities, nothing)
    _authenticate_runner_result(request, result, authority)
    return (result = result, authority = authority)
end

"""The registered refusal: exit 5 with the exact predicate evaluated false and its owned reason."""
function _runner_capability_refusal(
    request::RunnerRequest,
    authority::RunnerCapabilityAuthority,
    kind::String,
    explanation::String;
    dtype::Union{Nothing,String} = nothing,
)
    registration = _runner_require_registration(authority, dtype, kind)
    refusal = Dict{String,Any}(
        "reason_code" => registration.unsupported_reason_code,
        "explanation" => explanation,
        "capability_predicate_id" => registration.predicate_id,
        "predicate_value" => false,
    )
    result = _runner_capability_report(request, 5, (), nothing, refusal)
    _authenticate_runner_result(request, result, authority)
    return (result = result, authority = authority)
end
