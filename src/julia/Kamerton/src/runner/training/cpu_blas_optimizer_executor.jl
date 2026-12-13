
_runner_admit_apply_execution(::_RunnerForwardExecutor, execution::ExecutionConfiguration) =
    _require_cpu_blas_route(execution, "apply-optimizer")

function _runner_apply_execution_candidate(
    ::_RunnerForwardExecutor,
    request,
    configuration,
    authority,
    admitted,
    gradients,
)
    return _compute_apply_candidate(
        cpu_blas_backend(),
        configuration,
        authority.parameters,
        gradients,
        authority.input_sha256,
        authority.target_sha256,
        admitted.state,
        admitted.initialization,
        admitted.freeze;
        last_reset_event = admitted.history,
    )
end

_runner_admit_reset_execution(::_RunnerForwardExecutor, execution::ExecutionConfiguration) =
    _require_cpu_blas_route(execution, "reset-neurons")

function _runner_reset_execution_candidate(
    ::_RunnerForwardExecutor,
    request,
    configuration,
    artifacts,
    admitted,
    coordinates,
)
    reset_request =
        _runner_reset_request(request, configuration, artifacts, admitted, coordinates)
    reset_result =
        _compute_reset_candidate(cpu_blas_backend(), configuration, admitted, reset_request)
    return _runner_require_reset_candidate(admitted, reset_result.candidate)
end

function _runner_selftest_apply_candidate(
    ::_RunnerForwardExecutor,
    configuration;
    parameters,
    gradients,
    input_sha256,
    target_sha256,
    state,
    initialization,
    freeze,
    last_reset_event = nothing,
)
    return _compute_apply_candidate(
        cpu_blas_backend(),
        configuration,
        parameters,
        gradients,
        input_sha256,
        target_sha256,
        state,
        initialization,
        freeze;
        last_reset_event,
    )
end
