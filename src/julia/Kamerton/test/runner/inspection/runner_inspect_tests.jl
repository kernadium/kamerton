function inspect_test_request(configuration, inputs)
    return cache_request(
        "inspect",
        configuration,
        inputs,
        (
            backward_declaration(
                "diagnostic_snapshot",
                "out/diagnostic.json",
                BACKWARD_PROTOCOL_JSON,
            ),
        ),
    )
end

@testset "Should prepare owned parameter-only diagnostics without activating the inspect codec when authenticated graph evidence enters inspection" begin
    # Given: an authenticated graph request with its declared input payloads.
    core = Kamerton
    _, configuration, _, inputs = runner_forward_fixture()
    evidence = (first(inputs),)
    request = inspect_test_request(configuration, evidence)
    prepared = core._runner_prepare_inspection(
        Kamerton._RunnerForwardExecutor(),
        request,
        evidence,
    )
    inspection = prepared.inspection
    # When: inspection authenticates the original evidence without rerunning the graph
    # Then: prepare owned parameter-only diagnostics without activating the inspect codec
    @test !isempty(inspection.metrics)
    @test any(metric -> metric.disposition === :observed, inspection.metrics)
    @test any(metric -> metric.disposition === :no_evidence, inspection.metrics)
    @test prepared.admitted.engine.gradients === nothing
    @test isempty(prepared.admitted.engine.neurons)
    @test prepared.admitted.optimizer === nothing
    projection = Dict(
        core._parse_json(core._runner_inspect_document(inspection, prepared.admitted)).members,
    )
    @test projection["registry_contract_id"] == "kamerton:diagnostics-raw-fields:1.0"
    @test length(projection["metrics"]) == length(inspection.metrics)
    @test length(projection["evidence_artifact_identities"]) == 1
    for row in projection["metrics"]
        metric = Dict(row.members)
        if metric["disposition"] == "NoEvidence"
            @test metric["values"] === metric["provenance"] === nothing
            @test !isempty(Dict(metric["unavailable_reason"].members)["reason_id"])
        end
    end
    result =
        core._execute_runner_request(Kamerton._RunnerForwardExecutor(), request, evidence)
    @test result.exit_code == 1 && isempty(result.outputs)
    @test backward_members(backward_report(result)["error"])["reason_code"] ==
          "operation_not_implemented"
    # Partial optional groups are invalid, not successful NoEvidence.
    partial = (evidence..., backward_protocol_input("activation_cache_report"))
    @test_throws ConfigurationError core._runner_prepare_inspection(
        Kamerton._RunnerForwardExecutor(),
        inspect_test_request(configuration, partial),
        partial,
    )
end

@testset "Should consume authenticated ordinary cache and gradient evidence without rerunning a graph [$bf16] when authenticated graph evidence enters inspection" for bf16 in
                                                                                                                                                                       (
    false,
    true,
)
    # Given: an authenticated graph request with its declared input payloads.
    core = Kamerton
    request, configuration, _, inputs = runner_forward_fixture(
        loss = :mean_squared_error,
        bf16 = bf16,
        extra_outputs = (backward_declaration("activation_cache", "out/cache.tensorpack"),),
    )
    forward = runner_backward_execute(request, inputs)
    # When: the ordinary reverse consumer authenticates the persisted cache
    # Then: consume authenticated ordinary cache and gradient evidence without rerunning a graph [$bf16]
    @test forward.exit_code == 0
    cache = only(
        output for output in forward.outputs if output.reference.name == "activation_cache"
    )
    backward_request = cache_request(
        "backward",
        configuration,
        inputs,
        (
            backward_declaration("backward_output", "out/backward.tensorpack"),
            backward_declaration("gradient_snapshot", "out/gradient.tensorpack"),
        ),
    )
    backward = runner_backward_execute(backward_request, inputs)
    @test backward.exit_code == 0
    gradient = only(
        output for
        output in backward.outputs if output.reference.name == "gradient_snapshot"
    )
    gradient_report = RunnerArtifactPayload(
        backward_declaration(
            "gradient_snapshot_report",
            "backward-report.json",
            BACKWARD_PROTOCOL_JSON,
        ),
        core._runner_bytes(backward.report_bytes),
    )
    evidence =
        (first(inputs), cache, cache_report_artifact(forward), gradient, gradient_report)
    inspect_request = inspect_test_request(configuration, evidence)
    prepared = withenv(backward_source_environment()...) do
        core._runner_prepare_inspection(
            Kamerton._RunnerForwardExecutor(),
            inspect_request,
            evidence,
        )
    end
    @testset "Should derive observed diagnostics when authenticated graph evidence is inspected" begin
        # Given: authentic retained cache and parameter-gradient artifacts.
        # When: inspection consumes them without graph execution.
        # Then: available metrics and unsupported activation-gradient evidence are distinguished.
        @test prepared.admitted.engine.gradients !== nothing
        @test length(prepared.admitted.engine.gradients) ==
              length(prepared.admitted.parameters)
        @test length(prepared.admitted.engine.neurons) == 2
        @test length(prepared.admitted.engine.layers) == 2
        @test any(
            metric ->
                endswith(metric.field.field_id, "activation_statistics") &&
                metric.disposition === :observed,
            prepared.inspection.metrics,
        )
        @test any(
            metric ->
                endswith(metric.field.field_id, "absolute_mean") &&
                metric.disposition === :observed,
            prepared.inspection.metrics,
        )
        @test all(
            metric ->
                !endswith(metric.field.field_id, "gradient_statistics") ||
                metric.disposition === :no_evidence,
            prepared.inspection.metrics,
        )
    end

    withenv(backward_source_environment("f"^40, BACKWARD_SOURCE_TREE)...) do
        @test_throws RunnerError core._runner_prepare_inspection(
            Kamerton._RunnerForwardExecutor(),
            inspect_request,
            evidence,
        )
    end
    decoded = core._runner_cache_decode(cache)
    for metadata in (
        merge(decoded.metadata, Dict("integrity_digest" => "f"^64)),
        merge(decoded.metadata, Dict("parameter_fingerprint_sha256" => "f"^64)),
    )
        replacement, report =
            cache_rebind(forward, cache, configuration, decoded.records, metadata)
        changed = (first(inputs), replacement, report)
        withenv(backward_source_environment()...) do
            @test_throws RunnerError core._runner_prepare_inspection(
                Kamerton._RunnerForwardExecutor(),
                inspect_test_request(configuration, changed),
                changed,
            )
        end
    end
    partial = evidence[1:2]
    @test_throws ConfigurationError core._runner_prepare_inspection(
        Kamerton._RunnerForwardExecutor(),
        inspect_test_request(configuration, partial),
        partial,
    )
end

@testset "Should authenticate optimizer descriptor and moments without applying an update [$variant] when a producer-bound training state enters the consumer boundary" for variant in
                                                                                                                                                                            (
    :adamw32,
    :hybrid_blockwise_adamw8bit,
)
    # Given: an initialized graph generation and original input/target artifacts.
    core = Kamerton
    configuration, parameters, state, _, _, _ = native_phase_fixture(; variant)
    configuration = configuration_identity_replace(
        configuration;
        execution = runner_forward_fixture()[2].execution_configuration,
    )
    parameter_artifact = RunnerArtifactPayload(
        backward_declaration("parameters", "parameters.tensorpack"),
        write_tensor_pack(core._engine_state_records(parameters)),
    )
    dumped = dump_state(OptimizerStateBindings(configuration, parameters), state)
    descriptor = RunnerArtifactPayload(
        backward_declaration("optimizer_state", "state.json", BACKWARD_PROTOCOL_JSON),
        codeunits(dumped.descriptor_storage),
    )
    payload = RunnerArtifactPayload(
        backward_declaration("optimizer_state_tensorpack", "state.tensorpack"),
        codeunits(dumped.state_tensorpack_storage),
    )
    evidence = (parameter_artifact, descriptor, payload)
    request = inspect_test_request(configuration, evidence)
    before = native_phase_moment_bytes(state.optimizer_state)
    prepared = core._runner_prepare_inspection(
        Kamerton._RunnerForwardExecutor(),
        request,
        evidence,
    )
    # When: inspection authenticates the original evidence without rerunning the graph
    # Then: authenticate optimizer descriptor and moments without applying an update [$variant]
    @test prepared.admitted.optimizer.variant === variant
    @test length(prepared.admitted.optimizer.states) == length(parameters)
    @test any(
        metric ->
            endswith(metric.field.field_id, "moment_norms") &&
            metric.disposition === :observed,
        prepared.inspection.metrics,
    )
    @test all(
        metric ->
            !endswith(metric.field.field_id, "update_norm") ||
            metric.disposition === :no_evidence,
        prepared.inspection.metrics,
    )
    @test native_phase_moment_bytes(state.optimizer_state) == before
    changed = Vector{UInt8}(codeunits(payload.bytes))
    changed[end] ⊻= UInt8(1)
    corrupt = RunnerArtifactPayload(
        backward_declaration("optimizer_state_tensorpack", "state.tensorpack"),
        changed,
    )
    corrupted = (parameter_artifact, descriptor, corrupt)
    @test_throws OptimizerError core._runner_prepare_inspection(
        Kamerton._RunnerForwardExecutor(),
        inspect_test_request(configuration, corrupted),
        corrupted,
    )
end
