"""Ordinary initialization on the existing educational host route (PROTOCOL-001 `init`)."""

# Contract: PROTOCOL-001 phase_isolation.init outputs. The graph-only branch publishes exactly the
# first table, the training branch exactly the second; each role has one fixed contract and media.
const _RUNNER_TENSORPACK_IDENTITY =
    ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1")
const _RUNNER_INITIALIZATION_GRAPH_OUTPUTS = (
    "initial_parameters" => _RUNNER_TENSORPACK_IDENTITY,
    "initialization_record" => ("kamerton:initialization:1.0", "application/json"),
)
const _RUNNER_INITIALIZATION_TRAINING_OUTPUTS = (
    _RUNNER_INITIALIZATION_GRAPH_OUTPUTS...,
    "initial_optimizer_state_tensorpack" => _RUNNER_TENSORPACK_IDENTITY,
    "initial_neuron_reset_ledger" =>
        ("kamerton:optimizer_state:1.0", "application/json"),
    "initial_optimizer_state" => ("kamerton:optimizer_state:1.0", "application/json"),
)
# Derived: the one closed field {"parameter_seed":"0x<16 lowercase hex>"} as exact RFC 8785 bytes
# is 1 + 16 + 1 + 20 + 1 = 39 bytes; any other extent cannot be a lawful initialization input.
const _RUNNER_INITIALIZATION_INPUT_BYTE_COUNT = 39

function _runner_initialization_configuration(request::RunnerRequest)
    request.verb == "init" ||
        _runner_forward_not_implemented("only ordinary init is routed here")
    return _runner_graph_configuration(request)
end

function _runner_admit_initialization(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
)
    configuration.workload_configuration === nothing ||
        throw(ConfigurationError("init requires null workload_configuration"))
    length(request.inputs) == 1 && only(request.inputs).name == "initialization_input" ||
        throw(ConfigurationError("init requires exactly one initialization_input"))
    _runner_require_protocol_json(only(request.inputs); operation = "init")
    expected =
        configuration.optimizer_configuration === nothing ?
        _RUNNER_INITIALIZATION_GRAPH_OUTPUTS : _RUNNER_INITIALIZATION_TRAINING_OUTPUTS
    declared = Dict(output.name => output for output in request.expected_outputs)
    length(declared) == length(request.expected_outputs) == length(expected) &&
    all(expected) do (name, (contract, media))
        haskey(declared, name) &&
        declared[name].contract_id == contract &&
        declared[name].media_type == media
    end || throw(
        ConfigurationError("init outputs must be exactly the configured branch's roles"),
    )
    _runner_admit_initialization_execution(executor, configuration)
    return configuration
end









function _runner_initialization_input(artifact::RunnerArtifactPayload)
    try
        return decode_initialization_input(
            _runner_bytes(artifact.bytes);
            expected_byte_count = artifact.reference.byte_count,
            expected_sha256 = artifact.reference.sha256,
        )
    catch error
        error isa ConfigurationError || rethrow()
        throw(RunnerError(:invalid_initialization_input, error.message))
    end
end

_runner_initialization_reference(payload::RunnerArtifactPayload) =
    InitializationArtifactReference(
        name = payload.reference.name,
        path = payload.reference.path,
        byte_count = payload.reference.byte_count,
        sha256 = payload.reference.sha256,
    )

"""Construct the complete branch privately in the protocol's construction order."""
function _runner_initialization_outputs(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    inputs::Tuple,
)
    input = _runner_initialization_input(only(inputs))
    model = configuration.model_configuration
    declarations = Dict(output.name => output for output in request.expected_outputs)
    produce(name, bytes) = RunnerArtifactPayload(declarations[name], bytes)
    parameters = _runner_initialization_parameters(
        executor,
        request,
        configuration,
        initialize_parameters(model, input),
    )
    produced = Dict{String,RunnerArtifactPayload}(
        "initial_parameters" => produce(
            "initial_parameters",
            write_tensor_pack(_engine_state_records(parameters)),
        ),
    )
    optimizer = configuration.optimizer_configuration
    state = optimizer === nothing ? nothing : create_state(optimizer, model, parameters)
    if state !== nothing
        produced["initial_optimizer_state_tensorpack"] = produce(
            "initial_optimizer_state_tensorpack",
            write_tensor_pack(_optimizer_state_records(state, model)),
        )
    end
    record = initialization_record(
        configuration,
        input,
        _runner_initialization_reference(produced["initial_parameters"]),
        parameters.parameter_generation_id.value,
        state === nothing ? nothing :
        _runner_initialization_reference(produced["initial_optimizer_state_tensorpack"]),
    )
    produced["initialization_record"] =
        produce("initialization_record", encode_initialization_record(record))
    if state !== nothing
        bindings = OptimizerStateBindings(configuration, parameters)
        # The descriptor binds its producing configuration; it must be this request's exact bytes.
        bindings.configuration_sha256 ==
        configuration_sha256(_runner_bytes(request.configuration_json)) || throw(
            RunnerError(
                :initialization_binding_failed,
                "optimizer state binds another configuration",
            ),
        )
        dump = dump_state(
            bindings,
            OptimizerStateAndLedger(state, NeuronResetGenerationLedger(record.sha256)),
        )
        # The record already references the state TensorPack; lineage publication may not change it.
        dump.state_tensorpack_storage ==
        produced["initial_optimizer_state_tensorpack"].bytes || throw(
            RunnerError(
                :initialization_binding_failed,
                "initial state TensorPack changed during lineage publication",
            ),
        )
        produced["initial_neuron_reset_ledger"] = produce(
            "initial_neuron_reset_ledger",
            _runner_bytes(dump.neuron_reset_generation_ledger_storage),
        )
        produced["initial_optimizer_state"] =
            produce("initial_optimizer_state", _runner_bytes(dump.descriptor_storage))
    end
    return Tuple(produced[declaration.name] for declaration in request.expected_outputs)
end

"""PROTOCOL-001 init failure classes; the remaining typed errors keep the shared mapping."""
function _runner_initialization_error_class(error)
    error isa RunnerError &&
        error.code === :invalid_initialization_input &&
        return (4, "invalid_initialization_artifact")
    # No Julia capability predicate is registered, so a private runtime refusal cannot become an
    # exit-5 report. A nonfinite initializer value is unreachable from the bounded initializer
    # (Inferred) and would surface here as ParameterRegistryError.
    error isa Union{
        CapabilityRefused,
        RandomInputError,
        NormalSamplerWindowExhausted,
        ParameterRegistryError,
        StrictMathFixtureError,
    } && return (1, "initialization_execution_failed")
    if error isa OptimizerError
        return error.code === :nonfinite_state ? (3, "non_finite") :
               (1, "initialization_execution_failed")
    end
    return _runner_operation_error_class(error, "initialization")
end

_runner_initialization_failure(request::RunnerRequest, error) =
    _runner_failure_result(request, error, _runner_initialization_error_class(error))

function _runner_execute_initialization(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    inputs::Tuple,
)
    try
        configuration = _runner_admit_initialization(
            executor,
            request,
            _runner_initialization_configuration(request),
        )
        authenticated = _authenticate_dispatch_inputs(request, inputs)
        outputs =
            _runner_initialization_outputs(executor, request, configuration, authenticated)
        return _runner_forward_result(request, 0, outputs, nothing)
    catch error
        return _runner_initialization_failure(request, error)
    end
end
