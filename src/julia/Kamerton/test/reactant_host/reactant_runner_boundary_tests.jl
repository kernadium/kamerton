# Protocol-only Reactant runner boundary controls: no Reactant runtime import.

function runner_boundary_reactant_configuration(device_id = "gfx1151")
    original = canonical_configuration_record(include_optimizer = false)
    execution = runner_declared_execution("julia", device_id; backend = "reactant_xla")
    return ConfigurationRecord(
        contract_id = original.contract_id,
        model_configuration = original.model_configuration,
        workload_configuration = nothing,
        optimizer_configuration = nothing,
        execution_configuration = execution,
    )
end

@testset "Should refuse incomplete verb inputs when the Reactant native dispatcher is reached [$verb]" for (
    verb,
    expected_message,
) in (
    ("init", "exactly one initialization_input"),
    ("inspect", "inspect input inventory differs"),
    ("apply-optimizer", "training configuration"),
    ("backward-from-cache", "cache consumer input roles"),
    ("dump-activations", "cache consumer input roles"),
)
    # Given: a valid graph-only configuration missing that verb's mandatory inputs
    core = Kamerton
    configuration = canonical_configuration_record(include_optimizer = false)
    document = request_document(
        verb = verb,
        configuration = core._parse_json(serialize_configuration(configuration)),
    )
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    request = parse_request(core._canonical_json(document))
    executor = KamertonReactantHost._RunnerReactantExecutor(
        (args...) -> error("native port must not run"),
    )
    # When: the actual verb dispatcher reaches its own admission path
    result = core._runner_native_request(executor, request, ())
    report = Dict(core._parse_json(core._runner_bytes(result.report_bytes)).members)
    # Then: missing sources are exit-two failures, never empty success
    @test result.exit_code == 2
    @test report["verb"] == verb
    @test occursin(expected_message, Dict(report["error"].members)["message"])
    @test isempty(result.outputs)
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should match host init when Reactant selects $device" for device in
                                                                    ("cpu", "gfx1151")
    # Given: the declared Reactant execution, existing deterministic initialization input and graph roles
    core = Kamerton
    configuration = runner_boundary_reactant_configuration(device)
    source = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "initialization_input",
            core._RUNNER_PROTOCOL_CONTRACT_ID,
            "application/json",
            "input.json",
        ),
        initialization_input_bytes(0),
    )
    outputs = Tuple(
        RunnerOutputDeclaration(name, identity[1], identity[2], "out/$name") for
        (name, identity) in core._RUNNER_INITIALIZATION_GRAPH_OUTPUTS
    )
    document = request_document(
        verb = "init",
        configuration = core._parse_json(serialize_configuration(configuration)),
        inputs = (source.reference,),
        expected_outputs = outputs,
    )
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    request = parse_request(core._canonical_json(document))
    result = with_reactant_runner_environment() do
        # When: the public native dispatcher executes the existing host deterministic initialization leaf
        core._runner_native_request(
            KamertonReactantHost._RunnerReactantExecutor(nothing),
            request,
            (source,),
        )
    end
    # Then: complete configured outputs authenticate without graph/optimizer or vendor execution
    @test result.exit_code == 0
    @test Tuple(output.reference.name for output in result.outputs) ==
          ("initial_parameters", "initialization_record")
    @test all(
        output ->
            output.reference.sha256 ==
            bytes2hex(core.sha256(core._runner_bytes(output.bytes))),
        result.outputs,
    )
    # Initialization generates its bytes on the host for either declared device.
    host_configuration = configuration_identity_replace(
        configuration;
        execution = cpu_blas_test_execution(
            "initialization_test";
            compute_dtype = configuration.execution_configuration.compute_dtype,
        ),
    )
    host_request = reactant_runner_request(request, host_configuration)
    host_result =
        core._execute_runner_request(core._RunnerForwardExecutor(), host_request, (source,))
    @test host_result.exit_code == 0
    @test map(output -> output.bytes, result.outputs) ==
          map(output -> output.bytes, host_result.outputs)
    parameters = first(result.outputs)
    @test !isempty(authenticated_tensorpack(core._runner_bytes(parameters.bytes)))
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should retain the inspect codec hold when complete valid Reactant roles reach public inspection" begin
    # Given: valid configured inspection roles and authenticated parameter transport
    core = Kamerton
    configuration = runner_boundary_reactant_configuration()
    parameters = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "parameters",
            core._RUNNER_TENSORPACK_IDENTITY...,
            "parameters.tensorpack",
        ),
        write_tensor_pack(()),
    )
    output = RunnerOutputDeclaration(
        "diagnostic_snapshot",
        core._RUNNER_PROTOCOL_CONTRACT_ID,
        "application/json",
        "out/diagnostic.json",
    )
    document = request_document(
        verb = "inspect",
        configuration = core._parse_json(serialize_configuration(configuration)),
        inputs = (parameters.reference,),
        expected_outputs = (output,),
    )
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    request = parse_request(core._canonical_json(document))
    result = with_reactant_runner_environment() do
        # When: the real public inspection path completes admission and input authentication
        core._runner_native_request(
            KamertonReactantHost._RunnerReactantExecutor(nothing),
            request,
            (parameters,),
        )
    end
    # Then: the known codec hold is report-first, never replaced by an invalid-input failure or fake success
    report = Dict(core._parse_json(core._runner_bytes(result.report_bytes)).members)
    failure = Dict(report["error"].members)
    @test result.exit_code == 1
    @test failure["reason_code"] == "operation_not_implemented"
    @test occursin("codec and namespace binding are not activated", failure["message"])
    @test isempty(result.outputs)
end

@testset "Should retain ordinary report-first failure when Reactant selftest products are unavailable" begin
    # Given: the shipping ordinary entry and a declared route, not a substitute product.
    core = Kamerton
    document = request_document(verb = "selftest", output_directory = "selftest-out")
    document["requested_execution"] =
        core._execution_object(runner_declared_execution("julia", "gfx1151"))
    request = parse_request(core._canonical_json(document))
    called = Ref(false)
    executor = KamertonReactantHost._RunnerReactantExecutor(
        (args...) -> begin
            called[] = true
            throw(
                RunnerError(
                    :operation_not_implemented,
                    "test native graph product unavailable",
                ),
            )
        end,
    )
    mktempdir() do directory
        request_path = joinpath(directory, "request.json")
        report_path = joinpath(directory, "selftest-out/report.json")
        write(request_path, core._runner_bytes(request.canonical_json))
        # When: only the existing pinned project is selected; no backend is imported.
        exit_code = with_reactant_runner_environment() do
            core._runner_ordinary_main(
                ["selftest", "--request", request_path, "--report", report_path];
                executor,
            )
        end
        bytes = read(report_path)
        core._authenticate_runner_result(
            request,
            RunnerExecutionResult(exit_code, bytes),
            nothing,
        )
        report = Dict(core._parse_json(bytes).members)
        failure = Dict(report["error"].members)
        # Then: no revision veto prevents the actual port, but its failure is not numerical evidence.
        @test exit_code == report["exit_code"] == 1
        @test report["status"] == "failed"
        @test failure["reason_code"] == "operation_not_implemented"
        @test occursin("test native graph product unavailable", failure["message"])
        @test called[]
        @test Dict(report["provenance"].members)["selftest"] === nothing
        @test isempty(report["outputs"])
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should refuse a GPU train-step before the native port when the host project has no Reactant environment" begin
    # Given: an actual GPU configuration under the ordinary host-only test project.
    golden = train_step_golden_cell("2a", "bf16")
    request, sources, _ =
        train_step_golden_request(golden, "2a", "bf16"; backend = :reactant)
    calls = Ref(0)
    executor = KamertonReactantHost._RunnerReactantExecutor(
        (_, _, _) -> (calls[] += 1; error("port must not run")),
    )

    # When: the Reactant executor admits the train-step
    run = mktempdir(directory -> train_step_run(request, sources, directory; executor))

    # Then: the existing runtime binding still fails before any device port invocation.
    error = train_step_members(
        train_step_members(train_step_json(run.published["report.json"]))["error"],
    )
    @test calls[] == 0 && run.exit_code == 1
    @test error["reason_code"] == "train_step_execution_failed"
    @test occursin("environments/reactant", error["message"])
end
