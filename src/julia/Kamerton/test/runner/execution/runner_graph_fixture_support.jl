# Existing backend-neutral authenticated request/value fixtures; no numerical execution.

using .RunnerTestSupport

function runner_forward_fixture_artifacts(loss, batch_size, model, parameters)
    input = native_phase_artifact(
        fill(0.25f0, batch_size * Int(model.input_width)),
        (UInt64(batch_size), model.input_width),
    )
    target = native_phase_artifact(
        repeat(Float32[0.1, -0.2], batch_size),
        (UInt64(batch_size), model.output_width);
        role = "target",
    )
    parameter_bytes = write_tensor_pack(Kamerton._engine_state_records(parameters))
    parameter_artifact = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "parameters",
            input.reference.contract_id,
            input.reference.media_type,
            "parameters.tensorpack",
        ),
        parameter_bytes,
    )
    if loss === :softmax_cross_entropy
        target = RunnerArtifactPayload(
            RunnerOutputDeclaration(
                "target",
                input.reference.contract_id,
                input.reference.media_type,
                "target.tensorpack",
            ),
            write_tensor_pack((
                TensorRecord(
                    name = "target",
                    dtype = Kamerton.UINT32,
                    shape = (UInt64(batch_size),),
                    payload = repeat(UInt8[1, 0, 0, 0], batch_size),
                ),
            )),
        )
    end
    return input, target, parameter_artifact
end

function runner_forward_fixture(;
    loss = nothing,
    bf16 = false,
    batch_size = 1,
    block_count = 1,
    output_bias = true,
    extra_inputs = (),
    extra_outputs = (),
)
    original, _, _, _, input, _ = native_phase_fixture(; bf16)
    original_model = original.model_configuration
    model = ModelConfiguration(
        input_width = original_model.input_width,
        model_width = original_model.model_width,
        intermediate_width = original_model.intermediate_width,
        block_count = block_count,
        output_width = original_model.output_width,
        output_bias = output_bias,
        rms_epsilon = original_model.rms_epsilon,
    )
    parameters = initialize_parameters(model, test_initialization_input(0))
    configuration = configuration_identity_replace(
        original;
        model = model,
        workload = WorkloadConfiguration(batch_size = batch_size, loss_identity = loss),
        optimizer = nothing,
    )
    input, target, parameter_artifact =
        runner_forward_fixture_artifacts(loss, batch_size, model, parameters)
    inputs =
        (parameter_artifact, input, (loss === nothing ? () : (target,))..., extra_inputs...)
    outputs = (
        RunnerOutputDeclaration(
            "output",
            input.reference.contract_id,
            input.reference.media_type,
            "out/output.tensorpack",
        ),
        (
            loss === nothing ? () :
            (
                RunnerOutputDeclaration(
                    "loss",
                    input.reference.contract_id,
                    input.reference.media_type,
                    "out/loss.tensorpack",
                ),
            )
        )...,
        extra_outputs...,
    )
    document = request_document(
        verb = "forward",
        configuration = Kamerton._parse_json(serialize_configuration(configuration)),
        inputs = Tuple(artifact.reference for artifact in inputs),
        expected_outputs = outputs,
    )
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    return parse_request(Kamerton._canonical_json(document)),
    configuration,
    parameters,
    inputs
end

function runner_forward_sequence_fixture(;
    count = 3,
    values = (0.25f0, -0.5f0),
    bf16 = true,
)
    request, configuration, parameters, ordinary = runner_forward_fixture(; bf16)
    sources = Tuple(
        native_phase_artifact(
            fill(value, Int(configuration.model_configuration.input_width)),
            (UInt64(1), configuration.model_configuration.input_width);
            role = "step_$(lpad(string(index - 1), 8, '0'))_input",
            name = "input",
        ) for (index, value) in enumerate(values)
    )
    control = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "forward_sequence_control",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "control.json",
        ),
        Kamerton._canonical_json(
            Dict{String,Any}(
                "schema" => "kamerton.forward-sequence-control/v1",
                "forward_count" => count,
            ),
        ),
    )
    inputs = (ordinary[1], sources..., control)
    document =
        Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(request.canonical_json))).members)
    document["inputs"] = [artifact_document(input.reference) for input in inputs]
    return parse_request(Kamerton._canonical_json(document)),
    configuration,
    parameters,
    inputs
end

function capability_request(execution; request_id = "capabilities-1", verb = "capabilities")
    output = RunnerOutputDeclaration(
        "capability_evidence",
        "kamerton:engine_protocol:1.0",
        "application/json",
        "out/capability.json",
    )
    document = request_document(
        request_id = request_id,
        verb = verb,
        expected_outputs = verb == "selftest" ? () : (output,),
    )
    document["requested_execution"] = execution_document(execution)
    return parse_request(Kamerton._canonical_json(document))
end

function runner_forward_execute(request, inputs)
    return Kamerton._execute_runner_request(
        Kamerton._RunnerForwardExecutor(),
        request,
        inputs,
    )
end

function runner_forward_replace_input(request, inputs, replacement)
    changed_inputs = map(inputs) do artifact
        artifact.reference.name == replacement.reference.name ? replacement : artifact
    end
    document =
        Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(request.canonical_json))).members)
    document["inputs"] =
        [artifact_document(artifact.reference) for artifact in changed_inputs]
    return parse_request(Kamerton._canonical_json(document)), changed_inputs
end
