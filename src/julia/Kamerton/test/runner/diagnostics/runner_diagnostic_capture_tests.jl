include("runner_diagnostic_capture_fixture_support.jl")

@testset "Should join inactive capture authority before numerical inspection [$cached] when diagnostics consume bound capture authority" for cached in
                                                                                                                                             (
    false,
    true,
)
    # Given: the original generation and authenticated capture authorities.
    core = Kamerton
    configuration, evidence = capture_authority_fixture(; cached, prepared_producer = true)
    # When: diagnostics join the original inactive capture authority
    # Then: join inactive capture authority before numerical inspection [$cached]
    @test_throws RunnerError capture_authority_fixture(;
        cached,
        prepared_producer = true,
        wrong_selection = true,
    )
    for mutation in (
        identity -> identity["parameter_generation_id"] = "f"^64,
        identity -> identity["configuration_sha256"] = "f"^64,
        identity -> identity["snapshot_identity"]["producer_verb"] = "forward",
    )
        @test_throws RunnerError capture_authority_fixture(;
            cached,
            prepared_producer = true,
            producer_mutation = mutation,
        )
    end
    withenv(backward_source_environment()...) do
        prepared = core._runner_prepare_inspection(
            Kamerton._RunnerForwardExecutor(),
            inspect_test_request(configuration, evidence),
            evidence,
        )
        @test prepared.admitted.engine.losses !== nothing
        @test haskey(prepared.admitted.engine.neurons, (0, :gradient))
        @test haskey(prepared.admitted.engine.layers, (1, :activation_gradient))
        for controls in ((; wrong_batch = true), (; wrong_selection = true))
            changed_configuration, changed =
                capture_authority_fixture(; cached, controls...)
            @test_throws RunnerError core._runner_prepare_inspection(
                Kamerton._RunnerForwardExecutor(),
                inspect_test_request(changed_configuration, changed),
                changed,
            )
        end
        report = Dict(core._parse_json(core._runner_bytes(evidence[5].bytes)).members)
        report["request_id"] = "another_report"
        different = RunnerArtifactPayload(
            backward_declaration(
                "gradient_snapshot_report",
                "gradient-report.json",
                BACKWARD_PROTOCOL_JSON,
            ),
            core._canonical_json(report),
        )
        changed = (evidence[1:4]..., different, evidence[6:end]...)
        @test_throws RunnerError core._runner_prepare_inspection(
            Kamerton._RunnerForwardExecutor(),
            inspect_test_request(configuration, changed),
            changed,
        )
    end
end

@testset "Should validate the inactive closed capture selection before numerical work when the declared case is exercised" begin
    # Given: the declared inputs and cases in this test
    core = Kamerton
    groups = core._RUNNER_CAPTURE_GROUPS
    # When: the declared cases execute their operations
    # Then: validate the inactive closed capture selection before numerical work
    @test core._runner_capture_selection(
        core._canonical_json(Dict("signal_groups" => collect(groups))),
    ) == groups
    for value in (
        Any[],
        ["output_gradient", "output_gradient"],
        ["per_sample_losses", "output_gradient"],
        ["unknown"],
        Any[true],
    )
        @test_throws ConfigurationError core._runner_capture_selection(
            core._canonical_json(Dict("signal_groups" => value)),
        )
    end
    @test_throws ConfigurationError core._runner_capture_selection(
        Vector{UInt8}(codeunits("{\"signal_groups\":[\"output_gradient\"]}\n")),
    )
    @test_throws RunnerError core._runner_capture_selection(
        core._canonical_json(Dict("signal_groups" => ["output_gradient"], "extra" => 1)),
    )
end

@testset "Should decode each complete selected capture group combination [$bf16] when authenticated optimizer and capture evidence is consumed" for bf16 in
                                                                                                                                                    (
    false,
    true,
)
    # Given: a validated optimizer configuration and original source generation.
    core = Kamerton
    configuration = optimizer_test_record(output_width = 3)
    bf16 && (
        configuration = configuration_identity_replace(
            configuration;
            execution = runner_forward_fixture(bf16 = true)[2].execution_configuration,
        )
    )
    parameters = initialize_parameters(
        configuration.model_configuration,
        test_initialization_input(0),
    )
    anchor = (
        batch_identity = "capture_codec_control",
        cache_integrity_digest = "f"^64,
        parameter_generation_id = parameters.parameter_generation_id.value,
        capture_numeric_trace = false,
    )
    for mask = 1:15
        groups = Tuple(
            group for (index, group) in enumerate(core._RUNNER_CAPTURE_GROUPS) if
            mask & (1 << (index-1)) != 0
        )
        records = capture_test_records(configuration, groups)
        bytes = core._runner_capture_pack(configuration, groups, records, anchor)
        artifact = RunnerArtifactPayload(
            backward_declaration("diagnostic_capture", "capture.tensorpack"),
            bytes,
        )
        decoded = core._runner_capture_decode(configuration, artifact)
        # When: the existing capture decoder authenticates the selected complete groups
        # Then: decode each complete selected capture group combination [$bf16]
        @test decoded.groups == groups
        @test decoded.metadata["batch_identity"] == anchor.batch_identity
        @test decoded.metadata["capture_numeric_trace"] === false
        @test length(decoded.records) == length(records)
        neurons = Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}()
        layers = Dict{Tuple{Int,Symbol},DiagnosticNumericMatrix}()
        losses =
            core._runner_inspect_capture_signals!(configuration, decoded, neurons, layers)
        @test haskey(neurons, (0, :gradient)) == ("gated_activation_gradients" in groups)
        @test haskey(layers, (0, :activation_gradient)) ==
              ("layer_activation_gradients" in groups)
        @test haskey(layers, (1, :activation_gradient)) == ("output_gradient" in groups)
        @test (losses !== nothing) == ("per_sample_losses" in groups)
        if "output_gradient" in groups
            @test layers[(1, :activation_gradient)].column_count == 3
        end
        "layer_activation_gradients" in groups &&
            @test layers[(0, :activation_gradient)].column_count == 2
    end
end

@testset "Should refuse incomplete extra and malformed capture stores instead of NoEvidence when authenticated optimizer and capture evidence is consumed" begin
    # Given: a validated optimizer configuration and original source generation.
    core = Kamerton
    configuration = optimizer_test_record(output_width = 3)
    groups = core._RUNNER_CAPTURE_GROUPS
    records = capture_test_records(configuration, groups)
    anchor = (
        batch_identity = "capture_codec_control",
        cache_integrity_digest = "f"^64,
        parameter_generation_id = "e"^64,
        capture_numeric_trace = false,
    )
    # When: capture admission receives malformed or incomplete stores
    # Then: refuse incomplete extra and malformed capture stores instead of NoEvidence
    @testset "Should refuse invalid capture stores when the producer packs diagnostics" begin
        # Given: complete stores, one source generation and independent corruptions.
        # When: capture admission sees missing, extra, wrong-shape or nonfinite stores.
        # Then: typed refusal prevents publishing malformed evidence.
        @test_throws RunnerError core._runner_capture_pack(
            configuration,
            groups,
            records[2:end],
            anchor,
        )
        @test_throws RunnerError core._runner_capture_pack(
            configuration,
            groups,
            (records..., first(records)),
            anchor,
        )
        extra = TensorRecord(
            name = "unknown",
            dtype = core.FP32,
            shape = (),
            payload = optimizer_test_payload(Float32[0]),
        )
        @test_throws RunnerError core._runner_capture_pack(
            configuration,
            groups,
            (records..., extra),
            anchor,
        )
        wrong = TensorRecord(
            name = first(records).name,
            dtype = core.FP32,
            shape = (UInt64(6),),
            payload = optimizer_test_payload(fill(0.25f0, 6)),
        )
        @test_throws RunnerError core._runner_capture_pack(
            configuration,
            groups,
            (wrong, records[2:end]...),
            anchor,
        )
        nonfinite = TensorRecord(
            name = first(records).name,
            dtype = first(records).dtype,
            shape = first(records).shape,
            payload = optimizer_test_payload(fill(NaN32, Int(prod(first(records).shape)))),
        )
        @test_throws DiagnosticError core._runner_capture_pack(
            configuration,
            groups,
            (nonfinite, records[2:end]...),
            anchor,
        )
        @test_throws EngineError core._runner_capture_pack(
            configuration,
            groups,
            records,
            merge(anchor, (; batch_identity = "unicode_λ")),
        )
    end

    bytes = core._runner_capture_pack(configuration, groups, records, anchor)
    packed = read_tensor_pack(
        bytes;
        expected_sha256 = bytes2hex(sha256(bytes)),
        resource_budget = TensorPackResourceBudget(
            maximum_file_byte_count = length(bytes),
            maximum_tensor_count = 100,
            maximum_total_payload_byte_count = length(bytes),
        ),
    )
    omitted = write_tensor_pack(
        Tuple(row for row in packed if row.name != "metadata.capture_numeric_trace"),
    )
    @test_throws RunnerError core._runner_capture_decode(
        configuration,
        RunnerArtifactPayload(
            backward_declaration("diagnostic_capture", "capture.tensorpack"),
            omitted,
        ),
    )
    trace = TensorRecord(
        name = "metadata.capture_numeric_trace",
        dtype = core.UINT8,
        shape = (),
        payload = UInt8[2],
    )
    changed =
        write_tensor_pack(Tuple(row.name == trace.name ? trace : row for row in packed))
    @test_throws RunnerError core._runner_capture_decode(
        configuration,
        RunnerArtifactPayload(
            backward_declaration("diagnostic_capture", "capture.tensorpack"),
            changed,
        ),
    )
end
