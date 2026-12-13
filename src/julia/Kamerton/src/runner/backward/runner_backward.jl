"""
Ordinary backward on the Julia CPU BLAS and Reactant routes (PROTOCOL-001). Bare parameters
are a graph-only capture; a parameter_state_report adopts the generation an
optimizer update produced for exactly these parameters.
"""

# Contract: PROTOCOL-001 phase_payload_bindings.backward roles. The three TensorPack inputs are
# mandatory; the three protocol JSON inputs and diagnostic_capture are its optional variants.
const _RUNNER_BACKWARD_TENSORPACK_INPUTS = ("parameters", "input", "target")
const _RUNNER_BACKWARD_PROTOCOL_INPUTS =
    ("parameter_state_report", "last_reset_event", "diagnostic_capture_selection")
const _RUNNER_BACKWARD_OUTPUTS =
    ("backward_output", "gradient_snapshot", "diagnostic_capture")
# Private one-process forward/backward pairing; it never leaves this invocation.
const _RUNNER_BACKWARD_BATCH_IDENTITY = "ordinary_backward"
const _RUNNER_BACKWARD_FAMILY_ID = "julia"

function _runner_backward_configuration(request::RunnerRequest)
    request.verb == "backward" ||
        _runner_forward_not_implemented("only ordinary backward is routed here")
    return _runner_graph_configuration(request)
end

function _runner_require_protocol_json(artifact; operation::String = "backward")
    artifact.contract_id == _RUNNER_PROTOCOL_CONTRACT_ID &&
    artifact.media_type == "application/json" || throw(
        ConfigurationError(
            "$operation protocol artifacts must declare engine protocol JSON",
        ),
    )
    return nothing
end

function _runner_admit_backward(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
)
    workload = configuration.workload_configuration
    workload isa WorkloadConfiguration && workload.loss_identity !== nothing ||
        throw(ConfigurationError("backward requires a nonnull workload and loss"))
    inputs = _runner_require_backward_input_roles(request)
    _runner_require_backward_output_roles(request, inputs)
    _runner_admit_backward_execution(executor, configuration.execution_configuration)
    return configuration
end















"""Refuse products that are not exactly PROTOCOL-001's backward inventory for this configuration."""
function _runner_require_backward_products(configuration::ConfigurationRecord, products)
    model = configuration.model_configuration
    workload = configuration.workload_configuration::WorkloadConfiguration
    compute = configuration.execution_configuration.compute_dtype === :bf16 ? BF16 : FP32
    _runner_require_backward_output_records(model, workload, compute, products)
    plan = plan_parameter_shapes(model)
    gradients = Dict(record.name => record for record in products.gradient_records)
    length(gradients) == length(products.gradient_records) == length(plan) &&
    all(plan) do descriptor
        record = get(gradients, descriptor.name.canonical_name, nothing)
        record !== nothing &&
        record.dtype === FP32 &&
        record.shape == descriptor.shape.dimensions
    end || throw(
        RunnerError(
            :backward_products_invalid,
            "gradient records differ from the primary parameter inventory",
        ),
    )
    return nothing
end

"""Publish the two backward packs and bind them into one gradient_snapshot_v1."""
function _runner_backward_publication(
    request::RunnerRequest,
    admitted,
    products;
    capture_preparation::Bool = false,
)
    _runner_require_backward_products(admitted.configuration, products)
    # The capture carries the admitted generation: the recomputed byte fingerprint for graph-only
    # parameters, or the generation adopted from the parameter state report.
    admitted_generation = admitted.sources.parameters.parameter_generation_id.value
    products.source_parameter_generation_id == admitted_generation || throw(
        RunnerError(
            :snapshot_binding_failed,
            admitted_generation ==
            _parameter_generation_id(admitted.sources.parameters.entries).value ?
            "backward generation differs from the parameter fingerprint" :
            "backward generation differs from the adopted generation",
        ),
    )
    declarations = Dict(output.name => output for output in request.expected_outputs)
    # PROTOCOL-001 tensor_content: backward_output holds exactly input_gradient (its store dtype)
    # and scalar FP32 loss; gradient_snapshot holds one FP32 tensor per primary parameter.
    backward_output = RunnerArtifactPayload(
        declarations["backward_output"],
        write_tensor_pack(products.backward_records),
    )
    gradient_snapshot = RunnerArtifactPayload(
        declarations["gradient_snapshot"],
        write_tensor_pack(products.gradient_records),
    )
    producer = _runner_producer_identity(
        _runner_producer_family(admitted.route),
        admitted.route,
        admitted.source,
        admitted.dependency_locks,
        products.toolchain,
    )
    snapshot = _runner_backward_gradient_snapshot(
        request,
        admitted,
        products,
        gradient_snapshot,
        producer,
    )
    produced =
        Dict("backward_output" => backward_output, "gradient_snapshot" => gradient_snapshot)
    if haskey(declarations, "diagnostic_capture")
        capture_preparation || _runner_forward_not_implemented(
            "backward diagnostic-capture variants are not activated",
        )
        hasproperty(products, :diagnostic_capture_bytes) || throw(
            RunnerError(
                :operation_not_implemented,
                "native invocation did not retain capture stores",
            ),
        )
        payload, capture_snapshot = _runner_capture_publication(
            request,
            admitted.configuration,
            products.diagnostic_capture_bytes,
            snapshot,
        )
        produced["diagnostic_capture"] = payload
        snapshot = (snapshot, capture_snapshot)
    end
    outputs = Tuple(produced[declaration.name] for declaration in request.expected_outputs)
    return outputs, snapshot
end

function _runner_execute_backward(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    inputs::Tuple,
)
    admitted = try
        configuration = _runner_admit_backward(
            executor,
            request,
            _runner_backward_configuration(request),
        )
        authenticated = _authenticate_dispatch_inputs(request, inputs)
        # PROTOCOL-001 graph_consumers: the adopted generation is joined before any numerical work.
        sources = _runner_graph_sources(configuration, authenticated)
        route = _runner_backward_route(executor)
        # Source, lock and decision facts are bound before numerical work, so a missing binding
        # wastes no host or device compute.
        (;
            configuration,
            sources,
            route,
            source = _runner_source_context(),
            dependency_locks = _runner_dependency_locks(route),
            versions = _runner_consumed_versions(),
        )
    catch error
        return _runner_operation_failure(request, error, "backward")
    end
    products = try
        _runner_backward_numerics(executor, request, admitted.configuration, admitted.sources)
    catch error
        return _runner_backward_numerics_failure(executor, request, error)
    end
    try
        outputs, snapshot = _runner_backward_publication(request, admitted, products)
        return _runner_forward_result(
            request,
            0,
            outputs,
            nothing;
            snapshots = snapshot isa Tuple ? Any[snapshot...] : Any[snapshot],
        )
    catch error
        return _runner_operation_failure(request, error, "backward")
    end
end

function _runner_require_backward_input_roles(request)
    inputs = Set(input.name for input in request.inputs)
    for input in request.inputs
        if input.name in _RUNNER_BACKWARD_TENSORPACK_INPUTS
            _runner_require_tensorpack(input; operation = "backward")
        elseif input.name in _RUNNER_BACKWARD_PROTOCOL_INPUTS
            _runner_require_protocol_json(input)
        else
            throw(ConfigurationError("backward input role is unknown"))
        end
    end
    issubset(_RUNNER_BACKWARD_TENSORPACK_INPUTS, inputs) ||
        throw(ConfigurationError("backward input roles are incomplete"))
    "last_reset_event" in inputs &&
        !("parameter_state_report" in inputs) &&
        throw(ConfigurationError("last_reset_event cannot replace parameter_state_report"))
    return inputs
end

function _runner_require_backward_output_roles(request, inputs)
    outputs = Set(output.name for output in request.expected_outputs)
    for output in request.expected_outputs
        output.name in _RUNNER_BACKWARD_OUTPUTS ||
            throw(ConfigurationError("backward output role is unknown"))
        _runner_require_tensorpack(output; operation = "backward")
    end
    issubset(("backward_output", "gradient_snapshot"), outputs) ||
        throw(ConfigurationError("backward output roles are incomplete"))
    ("diagnostic_capture_selection" in inputs) == ("diagnostic_capture" in outputs) ||
        throw(ConfigurationError("diagnostic capture selection and output must be paired"))
    "diagnostic_capture_selection" in inputs && _runner_forward_not_implemented(
        "backward diagnostic-capture variants are not activated",
    )
    return nothing
end

function _runner_require_backward_output_records(model, workload, compute, products)
    records = Dict(record.name => record for record in products.backward_records)
    length(records) == length(products.backward_records) == 2 &&
    haskey(records, "input_gradient") &&
    haskey(records, "loss") &&
    records["input_gradient"].dtype === compute &&
    records["input_gradient"].shape == (workload.batch_size, model.input_width) &&
    records["loss"].dtype === FP32 &&
    records["loss"].shape == () || throw(
        RunnerError(
            :backward_products_invalid,
            "backward output records differ from the protocol inventory",
        ),
    )
    return nothing
end

function _runner_backward_gradient_snapshot(
    request,
    admitted,
    products,
    gradient_snapshot,
    producer,
)
    snapshot = if hasproperty(admitted, :cache_input_identity)
        execution =
            Dict(_parse_json(_runner_bytes(request.canonical_json)).members)["requested_execution"]
        target = only(input for input in request.inputs if input.name == "target")
        _runner_gradient_snapshot_record(;
            execution,
            configuration_digest = configuration_sha256(
                _runner_bytes(request.configuration_json),
            ),
            model = admitted.configuration.model_configuration,
            parameters = admitted.sources.parameters,
            generation_id = products.source_parameter_generation_id,
            input_identity = admitted.cache_input_identity,
            target_identity = _runner_content_identity(target),
            producer,
            producer_verb = request.verb,
            payload_inventory = _runner_payload_inventory(gradient_snapshot),
            versions = admitted.versions,
        )
    else
        _runner_gradient_snapshot(
            request,
            admitted.configuration,
            admitted.sources.parameters,
            products.source_parameter_generation_id,
            gradient_snapshot,
            producer,
            admitted.versions,
        )
    end
    return snapshot
end
