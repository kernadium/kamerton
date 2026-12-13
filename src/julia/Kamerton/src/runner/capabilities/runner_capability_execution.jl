"""The capabilities process path: admission, one executed assessment, then create-once publication."""
function _runner_capabilities_process(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    base::String,
    report::String,
    request_file::String,
)
    writer = FileSystemRunnerArtifactWriter()
    plan = RunnerPublicationPlan(
        request;
        request_directory = base,
        report_destination = report,
    )
    _runner_prepare_publication_root!(plan)
    _runner_require_unused_report_destination(writer, plan)
    invocation = _RunnerCapabilityInvocation(
        request_file,
        relpath(plan.report_destination, normpath(abspath(base))),
    )
    admitted = false
    outcome = try
        _runner_require_training_dtype(request)
        admitted = true
        _runner_execute_capabilities(executor, request, invocation)
    catch error
        result =
            admitted ? _runner_capability_failure(executor, request, error) :
            _runner_operation_failure(request, error, "capabilities")
        (result = result, authority = nothing)
    end
    _runner_publish_process_outcome(plan, outcome, writer)
    return outcome.result.exit_code
end

"""After capability admission, internal probes cannot manufacture caller/artifact errors."""
function _runner_capabilities_execution_failure(request::RunnerRequest, error)
    error isa Union{InterruptException,_RunnerObservedCapabilityRefusal} && throw(error)
    error isa RunnerError &&
        error.code === :operation_not_implemented &&
        return _runner_operation_failure(request, error, "capabilities")
    strict =
        (error isa DataTypeError && error.code === :non_finite) ||
        (error isa OperatorError && error.code in (:nonfinite_input, :nonfinite_result))
    failure =
        strict ? error :
        EngineError(:capabilities_execution_failed, sprint(showerror, error))
    return _runner_operation_failure(request, failure, "capabilities")
end
