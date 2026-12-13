const _RUNNER_INSPECT_GROUPS = (
    ("activation_cache", "activation_cache_report"),
    ("gradient_snapshot", "gradient_snapshot_report"),
    ("optimizer_state", "optimizer_state_tensorpack"),
    ("diagnostic_capture", "diagnostic_capture_report"),
)

function _runner_admit_inspect(executor, request, configuration)
    names = Set(input.name for input in request.inputs)
    "parameters" in names && issubset(
        names,
        Set((
            "parameters",
            _RUNNER_INSPECT_GROUPS[1]...,
            _RUNNER_INSPECT_GROUPS[2]...,
            _RUNNER_INSPECT_GROUPS[3]...,
            _RUNNER_INSPECT_GROUPS[4]...,
        )),
    ) || throw(ConfigurationError("inspect input inventory differs"))
    _runner_require_inspect_evidence_roles(request, names)
    length(request.expected_outputs) == 1 ||
        throw(ConfigurationError("inspect requires one diagnostic snapshot output"))
    output = only(request.expected_outputs)
    # Preparation checks the proposal's role/media only. No diagnostic artifact
    # contract identity is selected here; public execution remains inactive.
    output.name == "diagnostic_snapshot" && output.media_type == "application/json" ||
        throw(ConfigurationError("inspect diagnostic snapshot declaration differs"))
    _runner_admit_selftest_execution(executor, configuration.execution_configuration)
    return configuration
end




"""Check exact source/build identity without probing or executing a numerical runtime."""
function _runner_inspect_producer(executor, producer)
    _runner_validate_snapshot_producer(producer)
    document = producer isa _JsonObject ? Dict(producer.members) : producer
    rows = [row isa _JsonObject ? Dict(row.members) : row for row in document["toolchain"]]
    toolchain =
        Tuple((row["name"], row["version"]) for row in rows if row["name"] != "julia")
    route = _runner_inspect_route(executor)
    route === :host &&
        !isempty(toolchain) &&
        throw(
            _runner_producer_mismatch(
                "host inspection has foreign runtime toolchain evidence",
            ),
        )
    _canonical_json(producer) ==
    _canonical_json(_runner_cache_producer_for_route(route, toolchain)) || throw(
        _runner_producer_mismatch("inspection requires its exact producer source/build"),
    )
    return nothing
end

function _runner_inspect_sources(executor, request, configuration, inputs)
    artifacts = Dict(artifact.reference.name => artifact for artifact in inputs)
    identities = [
        _runner_content_identity(artifacts[name].reference) for
        name in sort!(collect(keys(artifacts)))
    ]
    cache, gradient, capture =
        _runner_inspect_retained_authorities(executor, request, configuration, artifacts)
    descriptor =
        haskey(artifacts, "optimizer_state") ?
        _runner_optimizer_persisted(
            () -> _decode_optimizer_descriptor(
                _runner_bytes(artifacts["optimizer_state"].bytes),
            ),
            "inspection optimizer descriptor",
        ) : nothing
    parameters = _runner_inspect_bound_parameters(
        configuration,
        artifacts,
        cache,
        gradient,
        descriptor,
        capture,
    )
    neurons, layers, losses, gradients = _runner_inspect_signal_values(
        executor,
        configuration,
        parameters,
        cache,
        capture,
        gradient,
        artifacts,
    )
    engine_identities =
        filter(identity -> !(identity["name"] in _RUNNER_INSPECT_GROUPS[3]), identities)
    engine = _RunnerDiagnosticEngineSnapshot(
        configuration_sha256(serialize_configuration(configuration)),
        parameters.parameter_generation_id.value,
        bytes2hex(sha256(_canonical_json(engine_identities))),
        Tuple(DiagnosticNumericSeries(parameter_values(entry)) for entry in parameters),
        gradients,
        neurons,
        layers,
        losses,
    )
    optimizer =
        descriptor === nothing ? nothing :
        _runner_inspect_optimizer(
            configuration,
            parameters,
            descriptor,
            artifacts["optimizer_state_tensorpack"],
            filter(identity -> identity["name"] in _RUNNER_INSPECT_GROUPS[3], identities),
        )
    return (; engine, optimizer, identities, parameters, configuration)
end

"""Inactive preparation: authenticated evidence consumers and the existing diagnostic evaluator."""
function _runner_prepare_inspection(executor, request, inputs)
    _require_authenticated_runner_request(request)
    configuration =
        _runner_admit_inspect(executor, request, _runner_graph_configuration(request))
    admitted = _runner_inspect_sources(
        executor,
        request,
        configuration,
        _authenticate_dispatch_inputs(request, inputs),
    )
    inspection = inspect(
        DiagnosticInspectionRequest(configuration, admitted.engine, admitted.optimizer),
    )
    return (; inspection, admitted)
end

function _runner_execute_inspect(executor, request, inputs)
    _require_authenticated_runner_request(request)
    try
        _runner_admit_inspect(executor, request, _runner_graph_configuration(request))
        _authenticate_dispatch_inputs(request, inputs)
        _runner_forward_not_implemented(
            "inspect diagnostic snapshot codec and namespace binding are not activated",
        )
    catch error
        error isa Union{InterruptException,_RunnerObservedCapabilityRefusal} && rethrow()
        return _runner_operation_failure(request, error, "inspect")
    end
end

function _runner_require_inspect_evidence_roles(request, names)
    for group in _RUNNER_INSPECT_GROUPS
        all(name -> name in names, group) ||
            all(name -> !(name in names), group) ||
            throw(ConfigurationError("inspect optional evidence group must be complete"))
    end
    for input in request.inputs
        input.name in (
            "activation_cache_report",
            "gradient_snapshot_report",
            "diagnostic_capture_report",
            "optimizer_state",
        ) ? _runner_require_protocol_json(input; operation = "inspect") :
        _runner_require_tensorpack(input; operation = "inspect")
    end
    return nothing
end

function _runner_inspect_retained_authorities(executor, request, configuration, artifacts)
    cache =
        haskey(artifacts, "activation_cache") ?
        _runner_cache_authority(request, configuration, artifacts) : nothing
    gradient =
        haskey(artifacts, "gradient_snapshot") ?
        _runner_gradient_authority(
            request,
            configuration,
            artifacts,
            _runner_consumed_versions();
            capture_preparation = haskey(artifacts, "diagnostic_capture"),
        ) : nothing
    cache === nothing || _runner_inspect_producer(executor, cache.producer)
    capture =
        haskey(artifacts, "diagnostic_capture") ?
        _runner_capture_authority(executor, request, configuration, artifacts; cache) :
        nothing
    if gradient !== nothing
        report = _runner_decode_producer_report(
            artifacts["gradient_snapshot_report"],
            "inspection gradient report",
        )
        snapshot = only(
            filter(report.provenance["snapshots"]) do row
                Dict(Dict(row.members)["snapshot_identity"].members)["type"] ==
                "gradient_snapshot_v1"
            end,
        )
        _runner_inspect_producer(executor, Dict(snapshot.members)["producer_identity"])
    end
    return cache, gradient, capture
end

function _runner_inspect_bound_parameters(
    configuration,
    artifacts,
    cache,
    gradient,
    descriptor,
    capture,
)
    generations = String[]
    cache === nothing || push!(generations, cache.metadata["parameter_generation_id"])
    gradient === nothing || push!(generations, gradient.generation)
    descriptor === nothing || push!(generations, descriptor.generation.value)
    capture === nothing || push!(generations, capture.metadata["parameter_generation_id"])
    length(unique(generations)) <= 1 ||
        throw(_runner_producer_mismatch("inspection evidence generations differ"))
    parameters = _runner_forward_parameters(
        configuration,
        artifacts["parameters"];
        generation = isempty(generations) ? nothing : first(generations),
    )
    return parameters
end

function _runner_inspect_signal_values(
    executor,
    configuration,
    parameters,
    cache,
    capture,
    gradient,
    artifacts,
)
    neurons, layers =
        cache === nothing ?
        (
            Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}(),
            Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}(),
        ) :
        _runner_inspect_cache_signals(
            executor,
            configuration,
            parameters,
            cache,
            _runner_inspect_route(executor),
        )
    losses =
        capture === nothing ? nothing :
        _runner_inspect_capture_signals!(configuration, capture, neurons, layers)
    gradients =
        gradient === nothing ? nothing :
        Tuple(
            DiagnosticNumericSeries(
                first(
                    _tolerance_record_values(
                        _runner_tensor_record(
                            entry.descriptor.name.canonical_name,
                            entry.tensor,
                        ),
                    ),
                ),
            ) for entry in _runner_imported_gradients(
                configuration.model_configuration,
                parameters,
                artifacts["gradient_snapshot"],
            )
        )
    return neurons, layers, losses, gradients
end
