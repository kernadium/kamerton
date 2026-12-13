_require_cpu_sequence_output(output::Union{TensorView,AbstractMatrix{<:_COMPUTE_SCALAR}}) =
    output
function _require_cpu_sequence_output(::Any)
    return _runner_forward_not_implemented(
        "requested execution returned no host sequence output",
    )
end

function _runner_forward_outputs(
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    inputs::Tuple,
)
    if _runner_is_forward_sequence(request)
        sources = _runner_forward_sequence_sources(configuration, request, inputs)
        _, raw_output = _cpu_forward_sequence(configuration, sources)
        output = _require_cpu_sequence_output(raw_output)
        return (
            RunnerArtifactPayload(
                only(request.expected_outputs),
                _runner_forward_tensorpack("output", output),
            ),
        )
    end
    sources = _runner_graph_sources(configuration, inputs)
    result = _cpu_blas_forward_values(cpu_blas_backend(), configuration, sources)
    records = _runner_forward_output_records(
        Tuple(declaration.name for declaration in request.expected_outputs),
        configuration,
        result,
        _cpu_blas_forward_record,
    )
    return _runner_native_forward_payloads(request, records)
end


"""Ordinary graph-only no-cache forward on the pinned CPU BLAS implementation."""
struct _RunnerForwardExecutor <: AbstractRunnerExecutor end

_runner_inspect_route(::_RunnerForwardExecutor) = :host

_runner_admit_backward_execution(
    ::_RunnerForwardExecutor,
    execution::ExecutionConfiguration,
) = _require_cpu_blas_route(execution, "backward")

_runner_backward_route(::_RunnerForwardExecutor) = :host

_runner_admit_train_step_execution(
    ::_RunnerForwardExecutor,
    execution::ExecutionConfiguration,
) = _require_cpu_blas_route(execution, "train-step")

_runner_admit_selftest_execution(::_RunnerForwardExecutor, execution) =
    _runner_admit_backward_execution(_RunnerForwardExecutor(), execution)

_runner_admit_initialization_execution(
    ::_RunnerForwardExecutor,
    configuration::ConfigurationRecord,
) = _require_cpu_blas_route(configuration.execution_configuration, "init")

"""Host route: the initialized registry is published as generated."""
_runner_initialization_parameters(
    ::_RunnerForwardExecutor,
    ::RunnerRequest,
    ::ConfigurationRecord,
    parameters::ParameterRegistry,
) = parameters

"""Refuse a request outside the declared host route; the message names its verb."""
function _require_cpu_blas_route(execution::ExecutionConfiguration, verb::String)
    _runner_declared_route(execution, :host) || _runner_forward_not_implemented(
        "requested execution has no ordinary $verb implementation",
    )
    return nothing
end

_runner_admit_forward_execution(
    ::_RunnerForwardExecutor,
    execution::ExecutionConfiguration,
) = _require_cpu_blas_route(execution, "forward")

function _execute_runner_request(
    executor::_RunnerForwardExecutor,
    request::RunnerRequest,
    inputs::Tuple,
)
    request.verb == "selftest" && return _runner_execute_selftest(executor, request)
    request.verb == "inspect" && return _runner_execute_inspect(executor, request, inputs)
    _require_authenticated_runner_request(request)
    routed = _runner_execute_graph_operation(executor, request, inputs)
    routed === nothing || return routed
    try
        configuration =
            _runner_admit_forward(executor, request, _runner_forward_configuration(request))
        authenticated = _authenticate_dispatch_inputs(request, inputs)
        outputs = _runner_forward_outputs(request, configuration, authenticated)
        return _runner_forward_result(request, 0, outputs, nothing)
    catch error
        return _runner_forward_failure(request, error)
    end
end

_runner_admit_forward_sequence_execution(executor::_RunnerForwardExecutor, configuration) =
    _runner_admit_forward_execution(executor, configuration.execution_configuration)

function _cpu_forward_sequence(configuration, sources)
    owner = compute_load_prediction(cpu_blas_backend(), configuration, sources.parameters)
    output = _runner_predict_sequence!(owner, sources.inputs, sources.forward_count)
    return owner, output
end

"""Retain the unified prediction owner across RUN chunks, publishing only at FINISH."""
function _runner_prepare_forward_session(
    ::_RunnerForwardExecutor,
    request,
    configuration,
    sources,
)
    owner = compute_load_prediction(cpu_blas_backend(), configuration, sources.parameters)
    return _runner_loaded_forward_session(
        AbstractMatrix,
        request,
        sources,
        owner,
        output -> _compute_cache_encode("output", output),
    )
end
