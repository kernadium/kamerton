mutable struct _RunnerDispatchAdmissionToken end
const _RUNNER_DISPATCH_ADMISSION_TOKEN = _RunnerDispatchAdmissionToken()

struct RunnerDispatchRequest{E<:AbstractRunnerExecutor,W<:AbstractRunnerArtifactWriter}
    request::RunnerRequest
    executor::E
    writer::W
    publication_plan::RunnerPublicationPlan
    authenticated_inputs::Tuple
    capability_authority::Union{Nothing,RunnerCapabilityAuthority}

    function RunnerDispatchRequest{E,W}(
        request::RunnerRequest,
        executor::E,
        writer::W,
        publication_plan::RunnerPublicationPlan,
        authenticated_inputs::Tuple,
        capability_authority::Union{Nothing,RunnerCapabilityAuthority},
        admission_token::_RunnerDispatchAdmissionToken,
    ) where {E<:AbstractRunnerExecutor,W<:AbstractRunnerArtifactWriter}
        admission_token === _RUNNER_DISPATCH_ADMISSION_TOKEN || throw(
            RunnerError(
                :invalid_request,
                "dispatch construction requires internal admission authority",
            ),
        )
        return new{E,W}(
            request,
            executor,
            writer,
            publication_plan,
            authenticated_inputs,
            capability_authority,
        )
    end
end

function _authenticate_dispatch_inputs(request::RunnerRequest, inputs)
    captured = Tuple(inputs)
    length(captured) == length(request.inputs) ||
        throw(RunnerError(:input_digest_mismatch, "dispatch input set is incomplete"))
    for index in eachindex(captured)
        payload = captured[index]
        payload isa RunnerArtifactPayload || throw(
            RunnerError(
                :input_digest_mismatch,
                "dispatch inputs must carry authenticated exact bytes",
            ),
        )
        _same_artifact_reference(payload.reference, request.inputs[index]) || throw(
            RunnerError(
                :input_digest_mismatch,
                "dispatch input evidence disagrees with request order",
            ),
        )
    end
    return captured
end

function RunnerDispatchRequest(
    request::RunnerRequest,
    executor::E,
    writer::W;
    request_directory::AbstractString,
    report_destination::AbstractString,
    authenticated_inputs = (),
    capability_authority::Union{Nothing,RunnerCapabilityAuthority} = nothing,
) where {E<:AbstractRunnerExecutor,W<:AbstractRunnerArtifactWriter}
    _require_authenticated_runner_request(request)
    (
        capability_authority === nothing || _same_runner_execution(
            capability_authority.requested_execution,
            request.requested_execution,
        )
    ) || throw(
        RunnerError(
            :invalid_request,
            "capability authority belongs to another requested execution",
        ),
    )
    plan = RunnerPublicationPlan(
        request;
        request_directory = request_directory,
        report_destination = report_destination,
    )
    _runner_require_unused_report_destination(writer, plan)
    return RunnerDispatchRequest{E,W}(
        request,
        executor,
        writer,
        plan,
        _authenticate_dispatch_inputs(request, authenticated_inputs),
        capability_authority,
        _RUNNER_DISPATCH_ADMISSION_TOKEN,
    )
end

function _runner_require_unused_report_destination(writer, plan::RunnerPublicationPlan)
    artifact_exists(writer, plan.report_destination) && throw(
        RunnerError(
            :output_commit_failed,
            "ordinary report destination must be unused at admission",
        ),
    )
    return nothing
end

"""Carry an already authenticated runtime refusal to ordinary report publication."""
struct _RunnerObservedCapabilityRefusal <: Exception
    result::RunnerExecutionResult
    authority::RunnerCapabilityAuthority
end

function _runner_with_capability_outcome(action, authority = nothing)
    try
        return (; result = action(), authority)
    catch error
        error isa _RunnerObservedCapabilityRefusal || rethrow()
        return (; error.result, error.authority)
    end
end

"""Dispatch one admitted ordinary request and publish its authenticated report."""
function dispatch(request::RunnerDispatchRequest)
    outcome = _runner_with_capability_outcome(request.capability_authority) do
        _execute_runner_request(request.executor, request.request, request.authenticated_inputs)
    end
    result = outcome.result
    result isa RunnerExecutionResult ||
        throw(RunnerError(:invalid_result, "executor returned an invalid result type"))
    _authenticate_runner_result(request.request, result, outcome.authority)
    try
        publish_artifacts(
            request.publication_plan,
            result,
            request.writer;
            capability_authority = outcome.authority,
        )
    catch error
        error isa RunnerError && error.code == :output_commit_failed || rethrow()
        return RunnerSingleRequestResult(4, false, UInt8[])
    end
    return RunnerSingleRequestResult(
        result.exit_code,
        true,
        _runner_bytes(result.report_bytes),
    )
end
