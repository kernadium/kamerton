"""Ordinary cache transport reuses each backend's retained graph, never another forward."""
function _runner_cache_producer(executor, toolchain)
    return _runner_cache_producer_for_route(_runner_backward_route(executor), toolchain)
end

function _runner_cache_forward_failure end
function _runner_cache_consumer_failure end
function _runner_host_cache_state end

_runner_cache_forward_failure(executor::AbstractRunnerExecutor, request, error) =
    _runner_native_execution_failure(request, error; operation = "forward")

_runner_cache_consumer_failure(
    executor::AbstractRunnerExecutor,
    request,
    error,
    operation,
) = _runner_native_execution_failure(request, error; operation)

function _runner_cache_producer_for_route(route, toolchain)
    return _runner_producer_identity(
        _runner_producer_family(route),
        route,
        _runner_source_context(),
        _runner_dependency_locks(route),
        toolchain,
    )
end

function _runner_prepare_cached_backward_host(
    configuration::ConfigurationRecord,
    sources,
    authority;
    include_aliases::Bool,
)
    model = configuration.model_configuration
    workload = configuration.workload_configuration::WorkloadConfiguration
    _require_graph_parameter_inventory(model, sources.parameters)
    _require_graph_target(model, workload, sources.target)
    host_params = compute_parameters_from_registry(model, sources.parameters)
    _compute_model_params_all_finite(host_params) || throw(
        DataTypeError(
            :nonfinite_parameter,
            "cached backward parameters contain a non-finite value",
        ),
    )
    host_cache = compute_restore_activation_cache(
        configuration,
        authority.records;
        params = include_aliases ? host_params : nothing,
        include_aliases,
    )
    dtype = configuration.execution_configuration.compute_dtype
    target_host =
        dtype === :bf16 ?
        _compute_target_matrix_from_tensor_view(
            model,
            workload,
            sources.target,
            Core.BFloat16,
        ) :
        _compute_target_matrix_from_tensor_view(model, workload, sources.target, Float32)
    compute_all_finite(target_host) || throw(
        DataTypeError(
            :nonfinite_forward_target,
            "cached backward target contains a non-finite value",
        ),
    )
    return (;
        host_params,
        host_cache,
        target_host,
        loss_kind = _compute_loss_kind_from_configuration(configuration),
    )
end




_runner_native_cached_forward_products(
    executor::AbstractRunnerExecutor,
    request,
    configuration,
    sources,
) = executor.native_port(
    request,
    configuration,
    _runner_owned_native_sources(
        executor,
        request,
        configuration,
        merge(sources, (; retain_cache = true)),
    ),
)

function _runner_execute_cached_forward(executor, request, inputs)
    local configuration, sources, versions
    try
        configuration =
            _runner_admit_forward(executor, request, _runner_forward_configuration(request))
        authenticated = _authenticate_dispatch_inputs(request, inputs)
        sources = _runner_graph_sources(configuration, authenticated)
        _runner_source_context()
        _runner_dependency_locks(_runner_backward_route(executor))
        versions = _runner_consumed_versions()
    catch error
        return _runner_forward_failure(request, error)
    end
    try
        products =
            _runner_cached_forward_products(executor, request, configuration, sources)
        producer = _runner_cache_producer(executor, products.toolchain)
        outputs = map(request.expected_outputs) do declaration
            bytes =
                declaration.name == "activation_cache" ?
                _runner_cache_pack(products.records, products.metadata) :
                write_tensor_pack((
                    declaration.name == "output" ? products.output : products.loss,
                ))
            RunnerArtifactPayload(declaration, bytes)
        end
        cache = only(
            output for output in outputs if output.reference.name == "activation_cache"
        )
        input = only(input for input in request.inputs if input.name == "input")
        snapshot = _runner_cache_snapshot(
            configuration,
            products.metadata,
            cache,
            _runner_content_identity(input),
            producer,
            versions,
        )
        return _runner_forward_result(
            request,
            0,
            outputs,
            nothing;
            snapshots = Any[snapshot],
        )
    catch error
        return _runner_cache_forward_failure(executor, request, error)
    end
end

function _runner_admit_cache_consumer(executor, request, configuration)
    dump = request.verb == "dump-activations"
    _runner_require_cache_consumer_roles(request, dump)
    if dump
        configuration.workload_configuration === nothing ||
            throw(ConfigurationError("dump requires null workload"))
        _runner_admit_forward_execution(executor, configuration.execution_configuration)
    else
        configuration.workload_configuration isa WorkloadConfiguration &&
        configuration.workload_configuration.loss_identity !== nothing ||
            throw(ConfigurationError("backward-from-cache requires a configured loss"))
        _runner_admit_backward_execution(executor, configuration.execution_configuration)
    end
    return nothing
end




_runner_native_cached_backward_products(
    executor::AbstractRunnerExecutor,
    request,
    configuration,
    sources,
) = executor.native_port(
    request,
    configuration,
    _runner_owned_native_sources(executor, request, configuration, sources),
)

function _runner_execute_cache_consumer(executor, request, inputs)
    consumed = Ref(false)
    operation = replace(request.verb, '-' => '_')
    admitted = try
        configuration = _runner_graph_configuration(request)
        _runner_admit_cache_consumer(executor, request, configuration)
        artifacts = Dict(
            input.reference.name => input for
            input in _authenticate_dispatch_inputs(request, inputs)
        )
        cache = _runner_cache_authority(request, configuration, artifacts)
        if request.verb == "dump-activations"
            output = RunnerArtifactPayload(
                only(request.expected_outputs),
                _runner_bytes(artifacts["activation_cache"].bytes),
            )
            return _runner_forward_result(
                request,
                0,
                (output,),
                nothing;
                snapshots = Any[cache.snapshot],
            )
        end
        sources = _runner_restore_cached_backward_sources(
            configuration,
            artifacts,
            cache,
            consumed,
        )
        route = _runner_backward_route(executor)
        (;
            configuration,
            sources,
            route,
            source = _runner_source_context(),
            dependency_locks = _runner_dependency_locks(route),
            versions = _runner_consumed_versions(),
            cache_input_identity = cache.input_identity,
        )
    catch error
        return _runner_operation_failure(request, error, operation)
    end
    try
        products = _runner_cached_backward_products(
            executor,
            request,
            admitted.configuration,
            admitted.sources,
        )
        outputs, snapshot = _runner_backward_publication(request, admitted, products)
        return _runner_forward_result(
            request,
            0,
            outputs,
            nothing;
            snapshots = Any[snapshot],
        )
    catch error
        result = _runner_cache_consumer_failure(executor, request, error, operation)
        if consumed[]
            report = Dict(_parse_json(_runner_bytes(result.report_bytes)).members)
            record = Dict(report["error"].members)
            record["message"] *= "; this invocation consumed its restored cache authority; execute forward before a later backward attempt"
            report["error"] = record
            return RunnerExecutionResult(result.exit_code, _canonical_json(report), ())
        end
        return result
    end
end

function _runner_require_cache_consumer_roles(request, dump)
    expected =
        dump ? ("activation_cache", "activation_cache_report") :
        ("activation_cache", "activation_cache_report", "parameters", "target")
    Set(input.name for input in request.inputs) == Set(expected) ||
        throw(ConfigurationError("cache consumer input roles are incomplete or unknown"))
    for input in request.inputs
        input.name == "activation_cache_report" ? _runner_require_protocol_json(input) :
        _runner_require_tensorpack(input)
    end
    outputs = dump ? ("activation_cache",) : ("backward_output", "gradient_snapshot")
    Set(output.name for output in request.expected_outputs) == Set(outputs) ||
        throw(ConfigurationError("cache consumer output roles are incomplete or unknown"))
    foreach(_runner_require_tensorpack, request.expected_outputs)
    return nothing
end

function _runner_restore_cached_backward_sources(configuration, artifacts, cache, consumed)
    parameters = _runner_forward_parameters(
        configuration,
        artifacts["parameters"];
        generation = cache.metadata["parameter_generation_id"],
    )
    _parameter_generation_id(parameters.entries).value ==
    cache.metadata["parameter_fingerprint_sha256"] || throw(
        _runner_producer_mismatch("cache fingerprint differs from explicit parameters"),
    )
    workload, model =
        configuration.workload_configuration, configuration.model_configuration
    shape, dtype =
        workload.loss_identity === :mean_squared_error ?
        ((workload.batch_size, model.output_width), FP32) : ((workload.batch_size,), UINT32)
    target = _native_phase_tensor(
        artifacts["target"],
        "target",
        shape,
        dtype;
        expected_name = "target",
    )
    _require_graph_target(model, workload, target)
    sources = (; parameters, target, cache, cache_authority_consumed = consumed)
    return sources
end
