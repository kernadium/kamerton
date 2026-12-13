@testset "Should classify forward failures from owner reasons rather than message prose when given explicit owner reasons whose messages deliberately suggest a different category" begin
    # Given: explicit owner reasons whose messages deliberately suggest a different category.
    # When: each reason reaches the forward failure classifier.
    # Then: the typed owner reason, not its prose, selects the reported category.
    request, _, _, _ = runner_forward_fixture()
    cases = (
        (OperatorError(:class_index_out_of_range, "checksum failure"), 2),
        (EngineError(:parameter_inventory_mismatch, "execution failed"), 2),
        (RunnerError(:invalid_tensor_value, "missing file"), 2),
        (DataTypeError(:non_finite, "owner-observed infinity"), 3),
        (DataTypeError(:nonfinite_parameter, "parameter"), 3),
        (DataTypeError(:nonfinite_forward_input, "input"), 3),
        (DataTypeError(:nonfinite_forward_target, "target"), 3),
        (DataTypeError(:nonfinite_forward_output, "forward"), 3),
        (DataTypeError(:nonfinite_activation_cache, "saved activation"), 3),
        (DataTypeError(:nonfinite_backward_output, "backward"), 3),
        (DataTypeError(:unsupported_storage_dtype, "non-finite"), 1),
        (OperatorError(:nonfinite_result, "owner-observed intermediate"), 3),
        (RunnerError(:input_digest_mismatch, "invalid shape"), 4),
        (RunnerError(:output_commit_failed, "invalid shape"), 4),
        (OperatorError(:execution_failed, "checksum failure"), 1),
        (EngineError(:stale_or_missing_cache, "invalid shape"), 1),
        (RunnerError(:invalid_result, "missing file"), 1),
        (DataTypeError("numeric input contains a non-finite value"), 1),
    )
    @testset "Should classify the typed owner failure [$(typeof(error))-$(error.code)] when prose suggests another category" for (
            error,
            expected,
        ) in cases
        # Given: this typed owner reason with deliberately misleading error prose.
        # When: an admitted forward's consumer maps the exact typed owner failure.
        result = Kamerton._runner_forward_failure(request, error)
        # Then: report status/exit agree, no partial artifact appears, and wording has no authority.
        @test result.exit_code == expected
        @test isempty(result.outputs)
        @test Kamerton._authenticate_runner_result(request, result, nothing) === nothing
    end
end

@testset "Should carry an explicit non-finite reason from the actual dtype owner when given actual NaN/infinity in both host compute-storage representations" begin
    # Given: actual NaN/infinity in both host compute-storage representations.
    # When: each storage representation reaches dtype admission.
    # Then: the actual dtype owner reports the declared nonfinite reason.
    @testset "Should retain the nonfinite reason [$case_id] when the dtype owner checks the value" for (
        case_id,
        value,
    ) in (
        ("fp32-nan", Float32(NaN)),
        ("fp32-infinity", Float32(Inf)),
        ("bf16-infinity", BFloat16(UInt16(0x7f80))),
    )
        # Given: this independently specified nonfinite stored value.
        # When: the ordinary scalar finite check observes the invalid value.
        failure = captured_test_failure(() -> Kamerton._require_finite(value))
        # Then: the runner can classify the owning engine's refusal without inspecting prose.
        @test failure isa DataTypeError
        @test failure.code === :non_finite
    end
end

@testset "Should classify valid-container dtype and parameter-shape errors as usage errors when given authenticated valid TensorPacks with incorrect numerical semantics" begin
    # Given: authenticated valid TensorPacks with incorrect numerical semantics.
    request, _, _, inputs = runner_forward_fixture()
    wrong_dtype = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "input",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "input.tensorpack",
        ),
        write_tensor_pack((
            TensorRecord(
                name = "input",
                dtype = Kamerton.UINT32,
                shape = (UInt64(1), UInt64(2)),
                payload = zeros(UInt8, 8),
            ),
        )),
    )
    records = read_tensor_pack(
        Vector{UInt8}(codeunits(inputs[1].bytes));
        expected_sha256 = inputs[1].reference.sha256,
        resource_budget = tensorpack_budget(),
    )
    wrong_parameters = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "parameters",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "parameters.tensorpack",
        ),
        write_tensor_pack(Base.tail(records)),
    )
    for artifact in (wrong_dtype, wrong_parameters)
        # When: complete container authentication succeeds before exact numerical admission fails.
        changed, changed_inputs = runner_forward_replace_input(request, inputs, artifact)
        result = runner_forward_execute(changed, changed_inputs)
        # Then: this is invalid value/shape, not a missing path or malformed container.
        @test result.exit_code == 2
        @test isempty(result.outputs)
    end
end

@testset "Should preserve missing-path classification when ordinary forward reads its sources" begin
    # Given: a valid request with an existing output directory but absent input files.
    request, _, _, _ = runner_forward_fixture()
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mkpath(build)
    mktempdir(build) do directory
        mkpath(joinpath(directory, "out"))
        # When: the actual process adapter attempts the declared missing source path.
        result = Kamerton._runner_ordinary_process(
            request,
            directory,
            "out/report.json";
            executor = Kamerton._RunnerForwardExecutor(),
        )
        report = Dict(
            Kamerton._parse_json(read(joinpath(directory, "out", "report.json"))).members,
        )
        # Then: I/O remains exit four, report-only, distinct from valid-container shape/value errors.
        @test result == 4
        @test report["status"] == "io_or_format_error"
        @test isempty(report["outputs"])
        @test readdir(joinpath(directory, "out")) == ["report.json"]
    end
end
