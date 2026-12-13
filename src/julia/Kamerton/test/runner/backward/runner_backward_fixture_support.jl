# Existing backend-neutral authenticated request/value fixtures; no numerical execution.

const BACKWARD_TINY_INVENTORY_SHA256 = "418b84cd407378a175bbd3b66bf2e74920ba9ae14abe4b735aa096782fc8f8e5"

const BACKWARD_THREE_BLOCK_UNBIASED_INVENTORY_SHA256 = "d89b2c78c117828b90c74ddde99958fc3872a29d1192b0f8cfcce71120d7a1a7"

const BACKWARD_SEED_ZERO_GENERATION = "556af3caad7330265f9c58e2def1b9a445e631a2491e833bf6c6425126e5f660"

const BACKWARD_SOURCE_COMMIT = "0123456789abcdef0123456789abcdef01234567"

const BACKWARD_SOURCE_TREE = "89abcdef0123456789abcdef0123456789abcdef"

const BACKWARD_TENSORPACK =
    ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1")

const BACKWARD_PROTOCOL_JSON = ("kamerton:engine_protocol:1.0", "application/json")

const BACKWARD_REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "../../../../../.."))

backward_declaration(name, path, contract = BACKWARD_TENSORPACK) =
    RunnerOutputDeclaration(name, contract[1], contract[2], path)

backward_protocol_input(name) = RunnerArtifactPayload(
    backward_declaration(name, "$name.json", BACKWARD_PROTOCOL_JSON),
    Vector{UInt8}(codeunits("{}")),
)

function runner_backward_fixture(;
    loss = :mean_squared_error,
    bf16 = false,
    block_count = 1,
    output_bias = true,
    input_values = Float32[0.25, 0.25],
    inputs = nothing,
    outputs = nothing,
)
    original, _, _, _, _, _ = native_phase_fixture(; bf16)
    base = original.model_configuration
    model = ModelConfiguration(
        input_width = base.input_width,
        model_width = base.model_width,
        intermediate_width = base.intermediate_width,
        block_count = block_count,
        output_width = base.output_width,
        output_bias = output_bias,
        rms_epsilon = base.rms_epsilon,
    )
    parameters = initialize_parameters(model, test_initialization_input(0))
    configuration = configuration_identity_replace(
        original;
        model = model,
        workload = WorkloadConfiguration(batch_size = 1, loss_identity = loss),
        optimizer = nothing,
    )
    input = native_phase_artifact(input_values, (UInt64(1), model.input_width))
    target =
        loss === :softmax_cross_entropy ?
        RunnerArtifactPayload(
            backward_declaration("target", "target.tensorpack"),
            write_tensor_pack((
                TensorRecord(
                    name = "target",
                    dtype = Kamerton.UINT32,
                    shape = (UInt64(1),),
                    payload = UInt8[1, 0, 0, 0],
                ),
            )),
        ) :
        native_phase_artifact(
            Float32[0.1, -0.2],
            (UInt64(1), model.output_width);
            role = "target",
        )
    parameter_artifact = RunnerArtifactPayload(
        backward_declaration("parameters", "parameters.tensorpack"),
        write_tensor_pack(Kamerton._engine_state_records(parameters)),
    )
    artifacts = something(inputs, (parameter_artifact, input, target))
    declared = something(
        outputs,
        (
            backward_declaration("backward_output", "out/backward_output.tensorpack"),
            backward_declaration("gradient_snapshot", "out/gradient_snapshot.tensorpack"),
        ),
    )
    document = request_document(
        verb = "backward",
        configuration = Kamerton._parse_json(serialize_configuration(configuration)),
        inputs = Tuple(artifact.reference for artifact in artifacts),
        expected_outputs = declared,
    )
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    return parse_request(Kamerton._canonical_json(document)),
    configuration,
    parameters,
    artifacts
end

backward_source_environment(commit = BACKWARD_SOURCE_COMMIT, tree = BACKWARD_SOURCE_TREE) =
    (
        Kamerton._RUNNER_SOURCE_COMMIT_VARIABLE => commit,
        Kamerton._RUNNER_SOURCE_TREE_VARIABLE => tree,
    )

backward_report(result) =
    Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(result.report_bytes))).members)

backward_members(value) = Dict(value.members)

backward_json(value) = String(Kamerton._canonical_json(value))

function backward_records(artifact)
    bytes = Vector{UInt8}(codeunits(artifact.bytes))
    budget = TensorPackResourceBudget(
        maximum_file_byte_count = length(bytes),
        maximum_tensor_count = 64,
        maximum_total_payload_byte_count = length(bytes),
    )
    records = read_tensor_pack(
        bytes;
        expected_sha256 = artifact.reference.sha256,
        resource_budget = budget,
    )
    return Dict(record.name => record for record in records)
end

"""Open the fixture's public inputs for an in-memory call, independent of output publication."""
function native_graph_operands(configuration, parameters, inputs)
    sources = Kamerton._runner_forward_sources(configuration, inputs)
    return Kamerton._compute_prepare_graph_operands(
        configuration,
        parameters,
        sources.input,
        sources.target,
    )
end

function backward_bits(tensor)
    dimensions = Int.(tensor.shape_dimensions)
    positions =
        isempty(dimensions) ? [()] :
        length(dimensions) == 1 ? [(row,) for row = 1:dimensions[1]] :
        [(row, column) for row = 1:dimensions[1] for column = 1:dimensions[2]]
    values = [tensor[position...] for position in positions]
    return eltype(values) === Kamerton.BFloat16 ? UInt16[value.bits for value in values] :
           UInt32[reinterpret(UInt32, value) for value in values]
end

record_bits(record) =
    record.dtype === Kamerton.BF16 ?
    reinterpret(UInt16, Vector{UInt8}(record.payload_storage)) :
    reinterpret(UInt32, Vector{UInt8}(record.payload_storage))

function cache_request(verb, configuration, inputs, outputs)
    document = request_document(;
        verb,
        configuration = Kamerton._parse_json(serialize_configuration(configuration)),
        inputs = Tuple(input.reference for input in inputs),
        expected_outputs = outputs,
    )
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    return parse_request(Kamerton._canonical_json(document))
end

function cache_report_artifact(result)
    return RunnerArtifactPayload(
        backward_declaration(
            "activation_cache_report",
            "forward-report.json",
            BACKWARD_PROTOCOL_JSON,
        ),
        Kamerton._runner_bytes(result.report_bytes),
    )
end

function runner_backward_execute(
    request,
    inputs;
    executor = Kamerton._RunnerForwardExecutor(),
    environment = backward_source_environment(),
)
    return withenv(environment...) do
        Kamerton._execute_runner_request(executor, request, inputs)
    end
end
