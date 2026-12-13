"""Reactant's runner passes only authenticated inputs to the selected native backend."""
struct _RunnerReactantExecutor{NativePort} <: AbstractRunnerExecutor
    native_port::NativePort
end

function _runner_prepare_forward_session(
    executor::_RunnerReactantExecutor,
    request,
    configuration,
    sources,
)
    _runner_require_reactant_session_owner(configuration)
    return _runner_native_products(
        executor,
        request,
        configuration,
        merge(sources, (; session_preparation = true)),
    )
end

function _runner_prepare_training_session(
    executor::_RunnerReactantExecutor,
    request,
    configuration,
    sources,
)
    _runner_require_reactant_session_owner(configuration)
    return _runner_native_training_products(
        executor,
        request,
        configuration,
        merge(sources, (; session_preparation = true)),
    )
end

"""Refuse CPU blockwise-q8 state before device state import and backend acquisition.

The decision needs only the configuration: the CPU route, an optimizer-state verb and at
least one q8-eligible parameter. NUMERICS-001's disclosed FTZ/DAZ authorizes no software
fallback. Input authentication and the host-side q8 decode run first; the refusal comes
before the native port imports device state or acquires a backend client. Every other
configuration passes unchanged: deciding its route is route admission's check, not this one.
"""
function _runner_require_reactant_cpu_q8_admission(request, configuration)
    request.verb in _RUNNER_OPTIMIZER_STATE_VERBS || return nothing
    return _require_reactant_model_storage(configuration)
end

function _runner_native_training_products(
    executor::_RunnerReactantExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    sources::NamedTuple,
)
    _runner_require_reactant_cpu_q8_admission(request, configuration)
    return _runner_native_products(executor, request, configuration, sources)
end

_execute_runner_request(
    executor::_RunnerReactantExecutor,
    request::RunnerRequest,
    inputs::Tuple,
) = _runner_native_request(executor, request, inputs)

"""Candidate selectors from the retained Julia identity proposal and existing traced fixtures."""
function _runner_reactant_route(execution::ExecutionConfiguration)
    return _runner_declared_route(execution, :reactant) ||
           _runner_declared_route(execution, :reactant_cpu)
end

function _runner_require_reactant_execution_route(execution::ExecutionConfiguration)
    _runner_reactant_route(execution) || _runner_forward_not_implemented(
        "requested execution is not an accepted Julia route (accepted routes: cpu_blas, reactant_xla on cpu or gfx1151)",
    )
    return nothing
end

function _runner_admit_reactant_execution(execution::ExecutionConfiguration)
    _runner_require_reactant_execution_route(execution)
    _runner_dependency_locks(:reactant)
    return nothing
end

_runner_admit_forward_execution(
    ::_RunnerReactantExecutor,
    execution::ExecutionConfiguration,
) = _runner_admit_reactant_execution(execution)
_runner_admit_forward_sequence_execution(::_RunnerReactantExecutor, configuration) = nothing
_runner_admit_backward_execution(
    ::_RunnerReactantExecutor,
    execution::ExecutionConfiguration,
) = _runner_admit_reactant_execution(execution)
_runner_admit_train_step_execution(
    ::_RunnerReactantExecutor,
    execution::ExecutionConfiguration,
) = _runner_admit_reactant_execution(execution)
_runner_admit_apply_execution(
    ::_RunnerReactantExecutor,
    execution::ExecutionConfiguration,
) = _runner_admit_reactant_execution(execution)
_runner_admit_reset_execution(
    ::_RunnerReactantExecutor,
    execution::ExecutionConfiguration,
) = _runner_admit_reactant_execution(execution)

_runner_backward_route(::_RunnerReactantExecutor) = :reactant

function _runner_admit_initialization_execution(
    ::_RunnerReactantExecutor,
    configuration::ConfigurationRecord,
)
    return _runner_admit_reactant_execution(configuration.execution_configuration)
end

# ARCH's shared host deterministic initialization leaf supplies these bytes. This
# verb makes no claim that a graph or optimizer has already executed on a device.
_runner_initialization_parameters(
    ::_RunnerReactantExecutor,
    ::RunnerRequest,
    ::ConfigurationRecord,
    parameters::ParameterRegistry,
) = parameters

_runner_backward_numerics(
    executor::_RunnerReactantExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    sources,
) = executor.native_port(
    request,
    configuration,
    _runner_owned_native_sources(executor, request, configuration, sources),
)

_runner_backward_numerics_failure(
    ::_RunnerReactantExecutor,
    request::RunnerRequest,
    error,
) = _runner_native_execution_failure(request, error; operation = "backward")
_runner_capability_failure(::_RunnerReactantExecutor, request::RunnerRequest, error) =
    _runner_capabilities_execution_failure(request, error)

_runner_cached_forward_products(
    executor::_RunnerReactantExecutor,
    request,
    configuration,
    sources,
) = _runner_native_cached_forward_products(executor, request, configuration, sources)

_runner_cached_backward_products(
    executor::_RunnerReactantExecutor,
    request,
    configuration,
    sources,
) = _runner_native_cached_backward_products(executor, request, configuration, sources)

_runner_reset_execution_candidate(
    executor::_RunnerReactantExecutor,
    request,
    configuration,
    artifacts,
    admitted,
    coordinates,
) = _runner_native_reset_execution_candidate(
    executor,
    request,
    configuration,
    artifacts,
    admitted,
    coordinates,
)

_runner_train_step_execution_products(
    executor::_RunnerReactantExecutor,
    request,
    configuration,
    artifacts,
    admitted,
    facts;
    capture_preparation::Bool = false,
) = _runner_native_train_step_execution_products(
    executor,
    request,
    configuration,
    artifacts,
    admitted,
    facts;
    capture_preparation,
)

_runner_train_execution_steps(
    executor::_RunnerReactantExecutor,
    request,
    configuration,
    artifacts,
    admitted,
    ordinals,
) = _runner_native_train_execution_steps(
    executor,
    request,
    configuration,
    artifacts,
    admitted,
    ordinals,
)

_runner_inspect_route(::_RunnerReactantExecutor) = :reactant

_runner_admit_selftest_execution(executor::_RunnerReactantExecutor, execution) =
    _runner_admit_backward_execution(executor, execution)

_runner_selftest_graph_products(
    executor::_RunnerReactantExecutor,
    context,
    row,
    execution,
) = _runner_native_selftest_graph_products(executor, context, row, execution)

_runner_selftest_apply_candidate(
    executor::_RunnerReactantExecutor,
    configuration;
    parameters,
    gradients,
    input_sha256,
    target_sha256,
    state,
    initialization,
    freeze,
    last_reset_event = nothing,
) = _runner_native_selftest_apply_candidate(
    executor,
    configuration;
    parameters,
    gradients,
    input_sha256,
    target_sha256,
    state,
    initialization,
    freeze,
    last_reset_event,
)

_runner_apply_execution_candidate(
    executor::_RunnerReactantExecutor,
    request,
    configuration,
    authority,
    admitted,
    gradients,
) = _runner_native_apply_execution_candidate(
    executor,
    request,
    configuration,
    authority,
    admitted,
    gradients,
)
