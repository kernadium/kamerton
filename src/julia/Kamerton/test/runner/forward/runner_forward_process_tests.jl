@testset "Should reject malformed numerical artifacts without publishing partial forward output when given valid requests with one independently authenticated but semantically invalid artifact" begin
    # Given: valid requests with one independently authenticated but semantically invalid artifact.
    # When: each malformed artifact reaches ordinary forward admission.
    # Then: every refusal publishes no partial forward output.
    request, _, _, inputs = runner_forward_fixture()
    corrupt_bytes = Vector{UInt8}(codeunits(inputs[2].bytes))
    corrupt_bytes[end] ⊻= UInt8(1)
    corrupt = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "input",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "input.tensorpack",
        ),
        corrupt_bytes,
    )
    cases = (
        (
            "wrong-name",
            native_phase_artifact(
                Float32[0.25, 0.25],
                (UInt64(1), UInt64(2));
                name = "other",
            ),
            2,
        ),
        ("wrong-shape", native_phase_artifact(Float32[0.25], (UInt64(1), UInt64(1))), 2),
        (
            "non-finite",
            native_phase_artifact(Float32[Inf, 0.25], (UInt64(1), UInt64(2))),
            3,
        ),
        (
            "not-a-number",
            native_phase_artifact(Float32[NaN, 0.25], (UInt64(1), UInt64(2))),
            3,
        ),
        ("corrupt-inner-crc", corrupt, 4),
    )
    @testset "Should publish no partial artifact [$case_id] when malformed forward input is admitted" for (
            case_id,
            artifact,
            expected,
        ) in cases
        # Given: a valid request and this independently authenticated malformed artifact.
        changed, changed_inputs = runner_forward_replace_input(request, inputs, artifact)
        writer = TestWriter()
        # When: ordinary dispatch runs the actual no-cache executor and existing publication seam.
        result = dispatch(
            RunnerDispatchRequest(
                changed,
                Kamerton._RunnerForwardExecutor(),
                writer;
                request_directory = pwd(),
                report_destination = "out/report.json",
                authenticated_inputs = changed_inputs,
            ),
        )
        # Then: only a failure report is committed, with no output created by failed numerical work.
        @test result.exit_code == expected
        @test result.report_published
        @test length(writer.artifacts) == 1
    end
    class_request, _, _, class_inputs =
        runner_forward_fixture(loss = :softmax_cross_entropy)
    invalid_class = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "target",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "target.tensorpack",
        ),
        write_tensor_pack((
            TensorRecord(
                name = "target",
                dtype = Kamerton.UINT32,
                shape = (UInt64(1),),
                payload = UInt8[2, 0, 0, 0],
            ),
        )),
    )
    changed, changed_inputs =
        runner_forward_replace_input(class_request, class_inputs, invalid_class)
    @test runner_forward_execute(changed, changed_inputs).exit_code == 2
end

@testset "Should publish output and optional loss create-once with report last when given a valid MSE request and a transactional writer, without capability identity fabrication" begin
    # Given: a valid MSE request and a transactional writer, without capability identity fabrication.
    request, _, _, inputs = runner_forward_fixture(loss = :mean_squared_error)
    writer = TestWriter()
    dispatch_request = RunnerDispatchRequest(
        request,
        Kamerton._RunnerForwardExecutor(),
        writer;
        request_directory = pwd(),
        report_destination = "out/report.json",
        authenticated_inputs = inputs,
    )
    # When: ordinary forward commits one complete set and an exact retry reaches occupied destinations.
    result = dispatch(dispatch_request)
    before = copy(writer.artifacts)
    retry = dispatch(dispatch_request)
    # Then: output, loss, report order is exact and replay cannot overwrite any committed byte.
    @test result.exit_code == 0 && result.report_published
    @test basename.(only(writer.publication_orders)) ==
          ["output.tensorpack", "loss.tensorpack", "report.json"]
    @test retry.exit_code == 4 && !retry.report_published
    @test writer.artifacts == before
    failing = TestWriter(fail_before_commit = true)
    failed = dispatch(
        RunnerDispatchRequest(
            request,
            Kamerton._RunnerForwardExecutor(),
            failing;
            request_directory = pwd(),
            report_destination = "out/report.json",
            authenticated_inputs = inputs,
        ),
    )
    @test failed.exit_code == 4 && !failed.report_published
    @test isempty(failing.artifacts)
end

@testset "Should execute the ordinary forward argv contract in a fresh host process when given exact request/input files below an isolated repository build directory" begin
    # Given: exact request/input files below an isolated repository build directory.
    # When: the real fresh-process entry runs valid and corrupted input cases.
    # Then: valid publication and corrupt-input refusal have independent controls.
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mkpath(build)
    mktempdir(build) do directory
        request, _, _, inputs =
            runner_forward_fixture(loss = :softmax_cross_entropy, bf16 = true)
        request_path = stage_runner_process_inputs(directory, request, inputs)
        command = public_julia_runner_command("forward", request_path)
        expected = runner_forward_execute(request, inputs)
        @testset "Should publish executor bytes when the fresh process resolves request-relative paths" begin
            # Given: exact authenticated request and input files in the isolated directory.
            # When: the actual executable adapter resolves relative paths against the request directory.
            process = captured_test_process(command)
            # Then: no human prose appears on stdout and exact executor artifacts/report are published.
            @test process.exit_code == 0
            @test isempty(process.stdout)
            @test isempty(process.stderr)
            @test read(joinpath(directory, "out", "report.json"), String) ==
                  expected.report_bytes
            for output in expected.outputs
                @test read(joinpath(directory, output.reference.path), String) ==
                      output.bytes
            end
        end
        @testset "Should refuse altered input content when the authenticated source is corrupted" begin
            # Given: the already published valid result and the original authenticated input identity.
            # When: the original authenticated input content is corrupted.
            corrupted = copy(Vector{UInt8}(codeunits(inputs[2].bytes)))
            corrupted[end] ⊻= UInt8(1)
            write(joinpath(directory, "input.tensorpack"), corrupted)
            # Then: corrupt content is refused without replacing the existing valid output.
            @test Kamerton._runner_ordinary_process(
                request,
                directory,
                "out/corrupt-report.json";
                executor = Kamerton._RunnerForwardExecutor(),
            ) == 4
            @test read(joinpath(directory, "out", "output.tensorpack"), String) ==
                  expected.outputs[1].bytes
        end
    end
end
