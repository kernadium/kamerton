# Shared native admission/publication policy; concrete executor bindings stay private.

_runner_native_error(code::Symbol, message::String) = RunnerError(code, message)

function _runner_owned_apply_sources(configuration, sources)
    owned_apply = (; prepare = () -> _runner_device_apply_sources(configuration, sources))
    return merge(sources, (; owned_apply))
end

"""Pass caller-owned policy through the existing private native source bag, without executing it."""
function _runner_owned_native_sources(executor, request, configuration, sources)
    route = _runner_backward_route(executor)
    checkpoint = value -> _runner_checkpoint_candidate(configuration, value)
    owned_runtime = (
        checkpoint = checkpoint,
        failure = _runner_native_error,
        backward_batch_identity = _RUNNER_BACKWARD_BATCH_IDENTITY,
        source_tensor = _native_phase_tensor,
        cache_plan = () -> _runner_device_cache_plan(configuration),
        cache_blocks = _RUNNER_CACHE_BLOCK_INTERMEDIATES,
        cache_metadata = (parameters, batch, digest, schema) ->
            _runner_cache_metadata(configuration, parameters, batch, digest, schema),
        cache_views = (records, expected) ->
            _runner_cache_tensor_views(configuration, records; expected),
        cache_producer = toolchain ->
            _runner_cache_producer_for_route(route, toolchain),
        capture_groups = () -> _runner_capture_groups(sources),
        capture_plan = groups -> _runner_capture_plan(configuration, groups),
        capture_pack = (groups, records, anchor) ->
            _runner_capture_pack(configuration, groups, records, anchor),
        producer_mismatch = _runner_producer_mismatch,
    )
    owned_training = (;
        products = trajectory ->
            hasproperty(sources, :session_preparation) ?
            _runner_prepare_resident_training_session(
                request,
                sources,
                trajectory;
                owned_runtime,
            ) :
            _runner_resident_training_products(request, sources, trajectory; owned_runtime),
    )
    return merge(sources, (; owned_runtime, owned_training))
end

"""Keep post-admission native failures in execution, never in the artifact-I/O bucket."""
function _runner_native_products(
    executor::AbstractRunnerExecutor,
    request,
    configuration,
    sources,
)
    try
        return executor.native_port(
            request,
            configuration,
            _runner_owned_native_sources(executor, request, configuration, sources),
        )
    catch error
        error isa Union{InterruptException,_RunnerObservedCapabilityRefusal} && rethrow()
        error isa Union{
            OptimizerError,
            DataTypeError,
            OperatorError,
            EngineError,
            RunnerError,
            CapabilityRefused,
            ParameterRegistryError,
            StrictMathFixtureError,
        } && rethrow()
        throw(
            RunnerError(
                Symbol(replace(request.verb, "-" => "_"), "_execution_failed"),
                sprint(showerror, error),
            ),
        )
    end
end

function _runner_native_execution_failure(
    request::RunnerRequest,
    error;
    operation::String = "forward",
)
    error isa Union{InterruptException,_RunnerObservedCapabilityRefusal} && throw(error)
    # Numerical failures keep their typed disposition. This boundary is
    # after source admission: runtime/import/I/O failures are execution failures,
    # not malformed input artifacts. Private CapabilityRefused lacks registered
    # predicate evidence, so it cannot synthesize a capability_refused/exit5 report.
    error isa Union{DataTypeError,OperatorError,EngineError,RunnerError} &&
        return _runner_operation_failure(request, error, operation)
    message = sprint(showerror, error)
    record = Dict{String,Any}(
        "reason_code" => "$(operation)_execution_failed",
        "message" => isempty(message) ? string(typeof(error)) : message,
    )
    return _runner_forward_result(request, 1, (), record)
end

"""The ordinary verbs that import, advance or reset optimizer state."""
const _RUNNER_OPTIMIZER_STATE_VERBS =
    ("train-step", "train", "apply-optimizer", "reset-neurons")

"""Route an already authenticated ordinary graph operation through its consumer port."""
function _runner_execute_graph_operation(executor, request::RunnerRequest, inputs::Tuple)
    request.verb == "backward" && return _runner_execute_backward(executor, request, inputs)
    (request.verb == "init" || request.verb in _RUNNER_OPTIMIZER_STATE_VERBS) &&
        return _runner_execute_mutation_request(executor, request, inputs)
    request.verb in ("backward-from-cache", "dump-activations") &&
        return _runner_execute_cache_consumer(executor, request, inputs)
    request.verb == "forward" &&
        any(output -> output.name == "activation_cache", request.expected_outputs) &&
        return _runner_execute_cached_forward(executor, request, inputs)
    return nothing
end

function _runner_native_request(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    inputs::Tuple,
)
    _require_authenticated_runner_request(request)
    request.verb == "selftest" && return _runner_execute_selftest(executor, request)
    request.verb == "inspect" && return _runner_execute_inspect(executor, request, inputs)
    routed = _runner_execute_graph_operation(executor, request, inputs)
    routed === nothing || return routed
    admitted = try
        configuration = _runner_admit_forward(
            executor,
            request,
            _runner_forward_configuration(request),
        )
        authenticated = _authenticate_dispatch_inputs(request, inputs)
        sources =
            _runner_is_forward_sequence(request) ?
            _runner_forward_sequence_sources(configuration, request, authenticated) :
            _runner_native_forward_sources(
                request,
                _runner_graph_sources(configuration, authenticated),
            )
        (; configuration, sources)
    catch error
        return _runner_forward_failure(request, error)
    end
    try
        outputs = executor.native_port(request, admitted.configuration, admitted.sources)
        return _runner_forward_result(request, 0, outputs, nothing)
    catch error
        return _runner_native_execution_failure(request, error)
    end
end

"""Construct wire publication payloads only after native numerical records are returned."""
function _runner_native_forward_sources(request::RunnerRequest, sources)
    return merge(
        sources,
        (; output_names = Tuple(output.name for output in request.expected_outputs)),
    )
end

function _runner_native_forward_payloads(request::RunnerRequest, records::Tuple)
    return map(request.expected_outputs, records) do declaration, record
        RunnerArtifactPayload(declaration, write_tensor_pack((record,)))
    end
end

function _runner_native_forward_outputs(request, configuration, sources, native_forward)
    records = native_forward(sources.output_names, configuration, sources)
    return _runner_native_forward_payloads(request, records)
end
