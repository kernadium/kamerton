mutable struct _RunnerRequestAdmissionToken end
const _RUNNER_REQUEST_ADMISSION_TOKEN = _RunnerRequestAdmissionToken()
mutable struct _RunnerRequestAuthority
    verified::Bool
end

struct RunnerRequest
    request_id::String
    verb::String
    output_directory::String
    requested_execution::ExecutionConfiguration
    allow_substitution::Bool
    configuration_json::String
    inputs::Tuple
    expected_outputs::Tuple
    canonical_json::String
    sha256::String
    _authority::_RunnerRequestAuthority

    function RunnerRequest(
        request_id::String,
        verb::String,
        output_directory::String,
        requested_execution::ExecutionConfiguration,
        allow_substitution::Bool,
        configuration_json::String,
        inputs::Tuple,
        expected_outputs::Tuple,
        canonical_json::String,
        sha256::String,
        admission_token::_RunnerRequestAdmissionToken,
    )
        admission_token === _RUNNER_REQUEST_ADMISSION_TOKEN || throw(
            RunnerError(
                :invalid_request,
                "runner request construction requires internal parsed authority",
            ),
        )
        authority = _RunnerRequestAuthority(false)
        request = new(
            request_id,
            verb,
            output_directory,
            requested_execution,
            allow_substitution,
            configuration_json,
            inputs,
            expected_outputs,
            canonical_json,
            sha256,
            authority,
        )
        _register_runner_request(authority)
        return request
    end
end

const _AUTHENTICATED_RUNNER_REQUESTS = WeakKeyDict{_RunnerRequestAuthority,Nothing}()
const _AUTHENTICATED_RUNNER_REQUESTS_LOCK = ReentrantLock()

function _register_runner_request(authority::_RunnerRequestAuthority)
    lock(_AUTHENTICATED_RUNNER_REQUESTS_LOCK) do
        _AUTHENTICATED_RUNNER_REQUESTS[authority] = nothing
    end
    return nothing
end

function _runner_request_semantic_identity(request::RunnerRequest)
    execution = request.requested_execution
    execution_identity = (
        execution.engine_id,
        execution.backend_id,
        execution.provider_id,
        execution.configuration_id,
        execution.target_id,
        execution.device_id,
        execution.master_dtype,
        execution.compute_dtype,
        execution.accumulation_dtype,
        execution.storage_dtype,
        execution.materialization_permission,
    )
    input_identity = Tuple(
        (
            input.name,
            input.contract_id,
            input.media_type,
            input.path,
            input.byte_count,
            input.sha256,
        ) for input in request.inputs
    )
    output_identity = Tuple(
        (output.name, output.contract_id, output.media_type, output.path) for
        output in request.expected_outputs
    )
    return (
        request.request_id,
        request.verb,
        request.output_directory,
        execution_identity,
        request.allow_substitution,
        request.configuration_json,
        input_identity,
        output_identity,
    )
end

function _verify_runner_request_canonical_identity(request::RunnerRequest)
    reparsed = parse_request(_runner_bytes(request.canonical_json))
    request.canonical_json == reparsed.canonical_json &&
    request.sha256 == reparsed.sha256 &&
    _runner_request_semantic_identity(request) ==
    _runner_request_semantic_identity(reparsed) || throw(
        RunnerError(
            :invalid_request,
            "runner request fields do not match their canonical parsed identity",
        ),
    )
    return nothing
end

function _require_authenticated_runner_request(request::RunnerRequest)
    authority = request._authority
    status = lock(_AUTHENTICATED_RUNNER_REQUESTS_LOCK) do
        haskey(_AUTHENTICATED_RUNNER_REQUESTS, authority) ?
        (authority.verified ? :verified : :pending) : :absent
    end
    status != :absent || throw(
        RunnerError(
            :invalid_request,
            "runner request is forged or did not cross parse_request",
        ),
    )
    status == :verified && return nothing
    _verify_runner_request_canonical_identity(request)
    lock(_AUTHENTICATED_RUNNER_REQUESTS_LOCK) do
        haskey(_AUTHENTICATED_RUNNER_REQUESTS, authority) || throw(
            RunnerError(
                :invalid_request,
                "runner request authority expired during verification",
            ),
        )
        authority.verified = true
    end
    return nothing
end
