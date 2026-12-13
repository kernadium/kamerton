initialization_output(name, path) =
    RunnerOutputDeclaration(name, INITIALIZATION_OUTPUT_IDENTITIES[name]..., path)

"""Construct an initialization request with the same paths and seed on every Julia route."""
function initialization_request(
    configuration;
    seed = INITIALIZATION_GOLDEN_SEED,
    outputs,
    output_directory = "out",
    input_bytes = initialization_input_bytes(seed),
    inputs = nothing,
)
    input = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "initialization_input",
            INITIALIZATION_PROTOCOL_JSON...,
            "initialization_input.json",
        ),
        input_bytes,
    )
    artifacts = something(inputs, (input,))
    document = request_document(
        verb = "init",
        output_directory = output_directory,
        configuration = Kamerton._parse_json(serialize_configuration(configuration)),
        inputs = Tuple(artifact.reference for artifact in artifacts),
        expected_outputs = outputs,
    )
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    return parse_request(Kamerton._canonical_json(document)), artifacts
end

function initialization_graph_outputs()
    return (
        initialization_output("initial_parameters", INITIALIZATION_GRAPH_PARAMETER_PATH),
        initialization_output("initialization_record", "out/initialization_record.json"),
    )
end

"""Run init through the public launcher in a fresh process and inspect its declared files."""
function with_public_initialization_output(check_files, request, inputs)
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mkpath(build)
    mktempdir(build) do directory
        request_path = stage_runner_process_inputs(directory, request, inputs)
        for output in request.expected_outputs
            mkpath(dirname(joinpath(directory, output.path)))
        end
        report_path = joinpath(request.output_directory, "report.json")
        command = public_julia_runner_command("init", request_path; report = report_path)
        process = captured_test_process(command)
        @test process.exit_code == 0
        @test isempty(process.stdout) && isempty(process.stderr)
        process.exit_code == 0 && check_files(directory, report_path)
    end
end
