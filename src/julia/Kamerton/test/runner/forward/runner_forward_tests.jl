

using .RunnerTestSupport

function native_forward_for_publication(configuration, parameters, inputs)
    operands = native_graph_operands(configuration, parameters, inputs)
    forward = Kamerton.compute_graph_forward(
        Kamerton.cpu_blas_backend(),
        operands.host_params,
        operands.input_host,
        operands.rms_epsilon,
    )
    loss =
        operands.target_host === nothing ? nothing :
        Kamerton._compute_loss_from_output(
            forward.output,
            operands.target_host,
            operands.loss_kind,
        )
    return (; forward, loss)
end

@testset "Should execute multiple no-cache blocks and rows without output bias when given an ordinary non-SCEN-specific model with two rows, three blocks, and no output bias" begin
    # Given: an ordinary non-SCEN-specific model with two rows, three blocks, and no output bias.
    request, configuration, parameters, inputs = runner_forward_fixture(
        loss = :mean_squared_error,
        bf16 = true,
        batch_size = 2,
        block_count = 3,
        output_bias = false,
    )
    native = native_forward_for_publication(configuration, parameters, inputs)
    # When: prediction releases block intermediates rather than retaining a backward inventory.
    result = runner_forward_execute(request, inputs)
    # Then: exact graph/loss stores agree with the same existing numerical implementation.
    @test result.exit_code == 0
    @test record_bits(only(values(backward_records(result.outputs[1])))) ==
          native_wire_words(native.forward.output)
    @test only(record_bits(backward_records(result.outputs[2])["loss"])) ==
          reinterpret(UInt32, native.loss)
end

@testset "Should execute no-cache $loss forward with bf16=$bf16 from exact sources when given current configuration, bare graph-only parameters, and original source artifacts" for loss in
                                                                                                                                                                                    (
        nothing,
        :mean_squared_error,
        :softmax_cross_entropy,
    ),
    bf16 in (false, true)
    # Given: current configuration, bare graph-only parameters, and original source artifacts.
    request, configuration, parameters, inputs = runner_forward_fixture(; loss, bf16)
    native = native_forward_for_publication(configuration, parameters, inputs)
    # Retain existing weak keys during this assertion so unrelated garbage collection
    # cannot masquerade as a change in prediction's authority ownership.
    authorities = collect(keys(Kamerton._AUTHENTICATED_FORWARD_AUTHORITIES))

    # When: ordinary prediction executes without a training forward owner or cache inventory.
    result = runner_forward_execute(request, inputs)
    @test result.exit_code == 0
    @test Set(keys(Kamerton._AUTHENTICATED_FORWARD_AUTHORITIES)) == Set(authorities)
    @test !hasproperty(native.forward, :cache)
    @test record_bits(backward_records(result.outputs[1])["output"]) ==
          native_wire_words(native.forward.output)
    if loss !== nothing
        @test only(record_bits(backward_records(result.outputs[2])["loss"])) ==
              reinterpret(UInt32, native.loss)
    end

    # Then: current closed provenance claims no snapshot, update, capability, or training authority.
    report =
        Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(result.report_bytes))).members)
    provenance = Dict(report["provenance"].members)
    @test Set(keys(provenance)) == Set((
        "snapshots",
        "train_steps",
        "selftest",
        "update_evidence",
        "source_state_configuration_sha256",
    ))
    @test isempty(provenance["snapshots"]) && isempty(provenance["train_steps"])
    @test provenance["selftest"] ===
          provenance["update_evidence"] ===
          provenance["source_state_configuration_sha256"] ===
          nothing
    @test report["capabilities"] === nothing
    @test Kamerton._canonical_json(report["inputs"][2]) ==
          Kamerton._canonical_json(artifact_document(inputs[2].reference))
    @test Kamerton._authenticate_runner_result(request, result, nothing) === nothing
end

@testset "Should retain exact pre-BF16 source identity without inventing training authority when given adjacent FP32 sources which round to identical BF16 input values" begin
    # Given: adjacent FP32 sources which round to identical BF16 input values.
    request, configuration, _, inputs = runner_forward_fixture(bf16 = true)
    changed =
        native_phase_artifact(Float32[nextfloat(0.25f0), 0.25f0], (UInt64(1), UInt64(2)))
    document =
        Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(request.canonical_json))).members)
    document["inputs"] =
        [artifact_document(inputs[1].reference), artifact_document(changed.reference)]
    other = parse_request(Kamerton._canonical_json(document))

    # When: each request uses its own authenticated original source, not converted replacement bytes.
    left = runner_forward_execute(request, inputs)
    right = runner_forward_execute(other, (inputs[1], changed))

    # Then: output bytes agree but request/report source identities remain distinct.
    @test left.exit_code == right.exit_code == 0
    @test left.outputs[1].bytes == right.outputs[1].bytes
    @test request.sha256 != other.sha256
    @test left.report_bytes != right.report_bytes
    @test Kamerton._runner_forward_parameters(configuration, inputs[1]).parameter_generation_id ==
          Kamerton._parameter_generation_id(
        Kamerton._runner_forward_parameters(configuration, inputs[1]).entries,
    )
end

@testset "Should reject malformed or deferred forward variants before output publication when given a valid prediction request and a closed set of deliberately invalid/deferred mutations" begin
    # Given: a valid prediction request and a closed set of deliberately invalid/deferred mutations.
    # When: each closed mutation reaches request admission.
    # Then: malformed or deferred variants refuse before output publication.
    request, _, _, inputs = runner_forward_fixture()
    document =
        Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(request.canonical_json))).members)
    mutations = (
        (
            "undeclared-loss",
            2,
            candidate -> push!(
                candidate["inputs"],
                artifact_document(
                    native_phase_artifact(
                        Float32[0, 0],
                        (UInt64(1), UInt64(2));
                        role = "target",
                    ).reference,
                ),
            ),
        ),
        ("missing-output", 2, candidate -> (candidate["expected_outputs"] = [])),
        (
            "cache-source-binding-missing",
            1,
            candidate -> push!(
                candidate["expected_outputs"],
                Kamerton._parse_json(
                    Kamerton._canonical_json(
                        Dict(
                            "name" => "activation_cache",
                            "contract_id" => "kamerton:tensorpack:1.0",
                            "media_type" => "application/vnd.kamerton.tensorpack.v1",
                            "path" => "out/cache.tensorpack",
                        ),
                    ),
                ),
            ),
        ),
        (
            "producer-payload-missing",
            4,
            candidate -> push!(
                candidate["inputs"],
                artifact_document(
                    RunnerArtifactPayload(
                        RunnerOutputDeclaration(
                            "parameter_state_report",
                            "kamerton:engine_protocol:1.0",
                            "application/json",
                            "producer.json",
                        ),
                        UInt8[0x7b, 0x7d],
                    ).reference,
                ),
            ),
        ),
    )
    @testset "Should refuse the changed request [$case_id] when its declared forward fields disagree" for (
            case_id,
            expected,
            mutate!,
        ) in mutations
        # Given: the valid fixture and this independent request mutation.
        candidate = deepcopy(document)
        mutate!(candidate)
        # When: the actual executor reaches the malformed or deliberately unimplemented branch.
        changed = parse_request(Kamerton._canonical_json(candidate))
        source_variables =
            (Kamerton._RUNNER_SOURCE_COMMIT_VARIABLE, Kamerton._RUNNER_SOURCE_TREE_VARIABLE)
        source_bindings = map(name -> get(ENV, name, nothing), source_variables)
        result = if case_id == "cache-source-binding-missing"
            withenv((name => nothing for name in source_variables)...) do
                runner_forward_execute(changed, inputs)
            end
        else
            runner_forward_execute(changed, inputs)
        end
        # Then: no numerical artifacts are returned and the failure is a valid ordinary report.
        @test result.exit_code == expected
        @test isempty(result.outputs)
        @test Kamerton._authenticate_runner_result(changed, result, nothing) === nothing
        if case_id == "cache-source-binding-missing"
            @test map(name -> get(ENV, name, nothing), source_variables) == source_bindings
            report = Dict(
                Kamerton._parse_json(Vector{UInt8}(codeunits(result.report_bytes))).members,
            )
            error = Dict(report["error"].members)
            @test error["reason_code"] == "forward_execution_failed"
            @test occursin(
                "snapshot requires a consumed source tree and optional public commit claim",
                error["message"],
            )
        end
    end
end

@testset "Should require capabilities authority only at actual capability boundaries when given existing fixture reports and no fabricated Julia target identity" begin
    # Given: existing fixture reports and no fabricated Julia target identity.
    request = make_request(verb = "forward")
    authority = test_capability_authority(request.requested_execution)
    # When: ordinary success and failure are authenticated without capability authority.
    # Then: only exit five still requires authority at this boundary.
    for code in (0, 1)
        result = RunnerExecutionResult(
            code,
            Kamerton._canonical_json(RunnerTestSupport.report_document(request, code, ())),
            (),
        )
        @test Kamerton._authenticate_runner_result(request, result, nothing) === nothing
    end
    refused = RunnerExecutionResult(
        5,
        Kamerton._canonical_json(RunnerTestSupport.report_document(request, 5, ())),
        (),
    )
    @test_throws RunnerError Kamerton._authenticate_runner_result(request, refused, nothing)
    @test Kamerton._authenticate_runner_result(request, refused, authority) === nothing
    capabilities = make_request(
        verb = "capabilities",
        expected_outputs = (
            RunnerOutputDeclaration(
                "capability_evidence",
                "kamerton:engine_protocol:1.0",
                "application/json",
                "out/evidence.json",
            ),
        ),
    )
    success = RunnerExecutionResult(
        0,
        Kamerton._canonical_json(RunnerTestSupport.report_document(capabilities, 0, ())),
        (),
    )
    @test_throws RunnerError Kamerton._authenticate_runner_result(
        capabilities,
        success,
        nothing,
    )
    forward, _, _, inputs = runner_forward_fixture()
    @test_throws RunnerError Kamerton._authenticate_runner_result(
        forward,
        runner_forward_execute(forward, inputs),
        authority,
    )
    @test_throws RunnerError RunnerDispatchRequest(
        forward,
        Kamerton._RunnerForwardExecutor(),
        TestWriter();
        request_directory = pwd(),
        report_destination = "out/report.json",
        authenticated_inputs = inputs,
        capability_authority = authority,
    )
    changed_report = RunnerTestSupport.report_document(request, 0, ())
    changed_report["resolved_execution"]["device_id"] = "other_device"
    @test_throws RunnerError Kamerton._authenticate_runner_result(
        request,
        RunnerExecutionResult(0, Kamerton._canonical_json(changed_report), ()),
        nothing,
    )
    changed_report = RunnerTestSupport.report_document(request, 0, ())
    changed_report["requested_execution"]["device_id"] = "other_device"
    @test_throws RunnerError Kamerton._authenticate_runner_result(
        request,
        RunnerExecutionResult(0, Kamerton._canonical_json(changed_report), ()),
        nothing,
    )
end

@testset "Should refuse a Reactant request without host fallback when only the OpenBLAS executor is used" begin
    # Given: a valid Reactant execution, deliberately delivered to the wrong executor.
    request, configuration, _, inputs = runner_forward_fixture()
    changed = train_step_execution("2a", "bf16"; backend = :reactant)
    document =
        Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(request.canonical_json))).members)
    document["requested_execution"] = execution_document(changed)
    document["configuration"] = Kamerton._parse_json(
        serialize_configuration(
            configuration_identity_replace(configuration; execution = changed),
        ),
    )
    request = parse_request(Kamerton._canonical_json(document))
    # When: the host-only process executor reaches that unavailable implementation.
    result = runner_forward_execute(request, inputs)
    report =
        Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(result.report_bytes))).members)
    # Then: failure names the reached route and never fabricates capability or host output.
    @test result.exit_code == 1 && isempty(result.outputs)
    @test Dict(report["error"].members)["reason_code"] == "operation_not_implemented"
    @test Dict(report["error"].members)["reached_route"] == "julia.forward"
    @test Kamerton._authenticate_runner_result(request, result, nothing) === nothing
    # An otherwise valid empty-config verb is not mislabeled as a caller configuration error.
    deferred = make_request()
    deferred_result = runner_forward_execute(deferred, ())
    @test deferred_result.exit_code == 1 && isempty(deferred_result.outputs)
    @test Kamerton._authenticate_runner_result(deferred, deferred_result, nothing) ===
          nothing
end

@testset "Should reject an unknown engine when checking the OpenBLAS execution declaration" begin
    # Given: an ordinary host request with exactly one unregistered token.
    _, configuration, _, _ = runner_forward_fixture()
    execution = configuration.execution_configuration
    fields =
        (; (name => getfield(execution, name) for name in fieldnames(typeof(execution)))...)
    unknown =
        ExecutionConfiguration(; merge(fields, (; engine_id = "test_unknown_engine"))...)
    # When: the OpenBLAS adapter admits an execution.
    # Then: changing the engine token alone cannot select that adapter.
    @test Kamerton._julia_matching_execution_declaration(unknown, (:host,)) === nothing
    @test_throws RunnerError Kamerton._require_cpu_blas_route(unknown, "forward")
end
