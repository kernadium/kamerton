function _require_runner_forward_loss_authority(inputs, outputs, workload)
    has_loss = "loss" in outputs
    has_loss == ("target" in inputs) && has_loss == (workload.loss_identity !== nothing) ||
        throw(
            ConfigurationError(
                "forward loss, target and configured loss identity must agree",
            ),
        )
    "last_reset_event" in inputs &&
        !("parameter_state_report" in inputs) &&
        throw(ConfigurationError("last_reset_event cannot replace parameter_state_report"))
    return nothing
end

function _runner_execute_mutation_request(executor, request, inputs)
    request.verb == "init" &&
        return _runner_execute_initialization(executor, request, inputs)
    request.verb == "train-step" &&
        return _runner_execute_train_step(executor, request, inputs)
    request.verb == "train" && return _runner_execute_train(executor, request, inputs)
    request.verb == "apply-optimizer" &&
        return _runner_execute_apply_optimizer(executor, request, inputs)
    return _runner_execute_reset_neurons(executor, request, inputs)
end

function _require_runner_forward_artifact_roles(request, workload)
    inputs = Set(input.name for input in request.inputs)
    outputs = Set(output.name for output in request.expected_outputs)
    issubset(
        inputs,
        Set((
            "parameters",
            "input",
            "target",
            "parameter_state_report",
            "last_reset_event",
        )),
    ) && issubset(Set(("parameters", "input")), inputs) ||
        throw(ConfigurationError("forward input roles are incomplete or unknown"))
    "output" in outputs && issubset(outputs, Set(("output", "loss", "activation_cache"))) ||
        throw(ConfigurationError("forward output roles are incomplete or unknown"))
    _require_runner_forward_loss_authority(inputs, outputs, workload)
    return nothing
end

function _runner_forward_configuration(request::RunnerRequest)
    request.verb == "forward" ||
        _runner_forward_not_implemented("only ordinary forward is implemented")
    return _runner_graph_configuration(request)
end

"""Parse the request's complete configuration and join it exactly to the requested execution."""
function _runner_graph_configuration(request::RunnerRequest)
    bytes = _runner_bytes(request.configuration_json)
    configuration = validate_configuration(
        parse_configuration(
            bytes;
            expected_byte_count = length(bytes),
            expected_sha256 = configuration_sha256(bytes),
        ),
    )
    _same_runner_execution(
        configuration.execution_configuration,
        request.requested_execution,
    ) || throw(ConfigurationError("configuration and request execution must agree exactly"))
    return configuration
end

function _runner_forward_not_implemented(message::String)
    throw(RunnerError(:operation_not_implemented, message))
end

function _runner_admit_forward(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
)
    request.verb == "forward" ||
        _runner_forward_not_implemented("only ordinary forward is implemented")
    workload = configuration.workload_configuration
    workload isa WorkloadConfiguration ||
        throw(ConfigurationError("forward requires a workload"))
    if _runner_is_forward_sequence(request)
        _runner_admit_forward_sequence(request, configuration)
        _runner_admit_forward_sequence_execution(executor, configuration)
    else
        _require_runner_forward_artifact_roles(request, workload)
    end
    for artifact in (request.inputs..., request.expected_outputs...)
        if artifact.name in
           ("parameter_state_report", "last_reset_event", _RUNNER_FORWARD_CONTROL_ROLE)
            _runner_require_protocol_json(artifact; operation = "forward")
        else
            _runner_require_tensorpack(artifact)
        end
    end
    _runner_admit_forward_execution(executor, configuration.execution_configuration)
    return configuration
end

function _runner_require_tensorpack(artifact; operation::String = "forward")
    artifact.contract_id == "kamerton:tensorpack:1.0" &&
    artifact.media_type == "application/vnd.kamerton.tensorpack.v1" || throw(
        ConfigurationError("$operation numerical artifacts must declare TensorPack 1.0"),
    )
    return nothing
end

function _runner_forward_parameters(
    configuration::ConfigurationRecord,
    artifact::RunnerArtifactPayload;
    generation::Union{Nothing,String,ParameterGenerationId} = nothing,
)
    model = configuration.model_configuration
    records = read_tensor_pack(
        _runner_bytes(artifact.bytes);
        expected_sha256 = artifact.reference.sha256,
        resource_budget = _engine_state_resource_budget(plan_parameter_shapes(model)),
    )
    # A bare pack is graph-only under the engine protocol: its generation is its byte
    # fingerprint and no lineage is asserted. Only an authenticated parameter_state_report
    # supplies an adopted one.
    generation_id =
        generation isa ParameterGenerationId || generation === nothing ? generation :
        ParameterGenerationId(generation)
    return _registry_from_state_records(model, records, generation_id)
end

function _runner_forward_tensorpack(name::String, tensor::TensorView)
    return write_tensor_pack((_runner_tensor_record(name, tensor),))
end

function _runner_forward_tensorpack(name::String, values::AbstractMatrix{<:_COMPUTE_SCALAR})
    return write_tensor_pack((_compute_cache_encode(name, values),))
end

"""One strict TensorPack record in exact row-major order and the tensor's own store dtype."""
_runner_tensor_record(name::String, tensor::TensorView) =
    _engine_tensor_record(name, tensor)

"""Project `(output, loss)` results into ordered TensorPack records by requested role."""
function _runner_forward_output_records(
    output_names::Tuple,
    configuration::ConfigurationRecord,
    result,
    make_record::Function,
)
    model = configuration.model_configuration
    workload = configuration.workload_configuration::WorkloadConfiguration
    output_shape = (workload.batch_size, model.output_width)
    return map(output_names) do name
        allocation, shape =
            name == "output" ? (result.output, output_shape) : (result.loss, ())
        make_record(name, allocation, shape)
    end
end

function _runner_forward_sources(
    configuration::ConfigurationRecord,
    inputs::Tuple;
    generation::Union{Nothing,String} = nothing,
)
    artifacts = Dict(artifact.reference.name => artifact for artifact in inputs)
    model = configuration.model_configuration
    workload = configuration.workload_configuration::WorkloadConfiguration
    parameters =
        _runner_forward_parameters(configuration, artifacts["parameters"]; generation)
    input = _native_phase_tensor(
        artifacts["input"],
        "input",
        (workload.batch_size, model.input_width),
        FP32;
        expected_name = "input",
    )
    # Original fp32 nonfinite sources are failures before a device runtime
    # is invoked, independent of its availability or subsequent compute conversion.
    for row in axes(input, 1), column in axes(input, 2)
        _require_finite(input[row, column])
    end
    target = if !haskey(artifacts, "target")
        nothing
    elseif workload.loss_identity === :mean_squared_error
        _native_phase_tensor(
            artifacts["target"],
            "target",
            (workload.batch_size, model.output_width),
            FP32;
            expected_name = "target",
        )
    else
        _native_phase_tensor(
            artifacts["target"],
            "target",
            (workload.batch_size,),
            UINT32;
            expected_name = "target",
        )
    end
    target === nothing || _require_graph_target(model, workload, target)
    return (; parameters, input, target)
end

"""Join graph-consumer generation authority before decoding parameters or running graph math."""
function _runner_graph_sources(configuration::ConfigurationRecord, inputs::Tuple)
    generation = _runner_state_producer_generation(
        Dict(artifact.reference.name => artifact for artifact in inputs);
        consumer = :graph,
    )
    return _runner_forward_sources(configuration, inputs; generation)
end
