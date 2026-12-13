@testset "Should publish the provisional golden training state when init runs golden roster $roster_id [$numeric_mode]" for (
        roster_id,
        case_id,
    ) in (
        ("2a", "adamw32_four_apply_v1"),
        ("2b", "adamw32_four_apply_v1"),
        ("3", "hybrid_q8_four_apply_v1"),
    ),
    numeric_mode in ("fp32", "bf16")
    # Given: the golden case's model, optimizer and scenario seed under a host init execution.
    golden, _, request, inputs =
        initialization_training_fixture(roster_id, case_id, numeric_mode)

    # When: ordinary init constructs the training branch.
    result = initialization_execute(request, inputs)

    # Then: four artifacts equal the golden bytes; the descriptor differs only by its configuration.
    @test result.exit_code == 0
    @test [output.reference.name for output in result.outputs] == [
        "initial_parameters",
        "initial_optimizer_state_tensorpack",
        "initialization_record",
        "initial_neuron_reset_ledger",
        "initial_optimizer_state",
    ]
    produced = initialization_outputs(result)
    for role in (
        "initial_parameters",
        "initial_optimizer_state_tensorpack",
        "initialization_record",
        "initial_neuron_reset_ledger",
    )
        @test Vector{UInt8}(codeunits(produced[role].bytes)) == golden[role][1]
    end
    descriptor = initialization_members(
        initialization_json(codeunits(produced["initial_optimizer_state"].bytes)),
    )
    expected =
        initialization_members(initialization_json(golden["initial_optimizer_state"][1]))
    @test Set(keys(descriptor)) == Set(keys(expected))
    for key in keys(expected)
        key == "configuration_sha256" && continue
        @test String(Kamerton._canonical_json(descriptor[key])) ==
              String(Kamerton._canonical_json(expected[key]))
    end
    @test descriptor["configuration_sha256"] ==
          configuration_sha256(Kamerton._runner_bytes(request.configuration_json))
    provenance = initialization_members(initialization_report(result)["provenance"])
    @test isempty(provenance["snapshots"]) && isempty(provenance["train_steps"])
    @test provenance["selftest"] ===
          provenance["update_evidence"] ===
          provenance["source_state_configuration_sha256"] ===
          nothing
    @test Kamerton._authenticate_runner_result(request, result, nothing) === nothing
end

@testset "Should publish golden parameters and the canonical record when graph-only init runs roster $roster_id" for roster_id in
                                                                                                                     (
    "1a",
    "1b",
)
    # Given: the golden graph case of this roster, the scenario seed and one declared parameter path.
    golden = initialization_golden_case(roster_id, "case1_benign_graph_v1", "fp32")
    configuration = initialization_golden_configuration(golden, :fp32; optimizer = false)
    request, inputs =
        initialization_request(configuration; outputs = initialization_graph_outputs())
    record_sha256, generation = INITIALIZATION_CANONICAL_GRAPH_RECORDS[roster_id]

    # When: ordinary init constructs the graph-only branch.
    result = initialization_execute(request, inputs)

    # Then: exactly two outputs; parameters equal the golden bytes and the record the canonical one.
    @test result.exit_code == 0
    @test [output.reference.name for output in result.outputs] == ["initial_parameters", "initialization_record"]
    produced = initialization_outputs(result)
    @test Vector{UInt8}(codeunits(produced["initial_parameters"].bytes)) ==
          golden["initial_parameters"][1]
    @test produced["initialization_record"].reference.sha256 == record_sha256
    record = initialization_members(
        initialization_json(codeunits(produced["initialization_record"].bytes)),
    )
    @test record["parameter_generation_id"] == generation
    @test record["initial_state_tensorpack_or_null"] === nothing
end

# Named mutation rows separate fixture construction from each executed behavior.
const INITIALIZATION_REQUEST_MUTATIONS = (
    (
        "workload-present",
        2,
        "invalid_configuration",
        fixture -> initialization_request(
            ConfigurationRecord(
                contract_id = CONFIGURATION_CONTRACT_ID,
                model_configuration = fixture.configuration.model_configuration,
                workload_configuration = WorkloadConfiguration(
                    batch_size = 1,
                    loss_identity = nothing,
                ),
                optimizer_configuration = nothing,
                execution_configuration = fixture.configuration.execution_configuration,
            );
            outputs = initialization_graph_outputs(),
        ),
    ),
    (
        "training-outputs-for-graph-only",
        2,
        "invalid_configuration",
        fixture -> initialization_request(
            fixture.configuration;
            outputs = (
                initialization_graph_outputs()...,
                initialization_output(
                    "initial_optimizer_state",
                    "out/initial_optimizer_state.json",
                ),
            ),
        ),
    ),
    (
        "missing-record-output",
        2,
        "invalid_configuration",
        fixture -> initialization_request(
            fixture.configuration;
            outputs = initialization_graph_outputs()[1:1],
        ),
    ),
    (
        "record-declared-as-tensorpack",
        2,
        "invalid_configuration",
        fixture -> initialization_request(
            fixture.configuration;
            outputs = (
                initialization_graph_outputs()[1],
                RunnerOutputDeclaration(
                    "initialization_record",
                    INITIALIZATION_OUTPUT_IDENTITIES["initial_parameters"]...,
                    "out/initialization_record.json",
                ),
            ),
        ),
    ),
    (
        "extra-input-role",
        2,
        "invalid_configuration",
        fixture -> initialization_request(
            fixture.configuration;
            outputs = initialization_graph_outputs(),
            inputs = (
                fixture.input,
                RunnerArtifactPayload(
                    RunnerOutputDeclaration(
                        "parameters",
                        INITIALIZATION_OUTPUT_IDENTITIES["initial_parameters"]...,
                        "parameters.tensorpack",
                    ),
                    UInt8[0],
                ),
            ),
        ),
    ),
    (
        "input-declared-as-tensorpack",
        2,
        "invalid_configuration",
        fixture -> initialization_request(
            fixture.configuration;
            outputs = initialization_graph_outputs(),
            inputs = (
                RunnerArtifactPayload(
                    RunnerOutputDeclaration(
                        "initialization_input",
                        INITIALIZATION_OUTPUT_IDENTITIES["initial_parameters"]...,
                        "initialization_input.json",
                    ),
                    initialization_input_bytes(1),
                ),
            ),
        ),
    ),
    (
        "uppercase-seed",
        4,
        "invalid_initialization_artifact",
        fixture -> initialization_request(
            fixture.configuration;
            outputs = initialization_graph_outputs(),
            input_bytes = Vector{UInt8}(
                codeunits("{\"parameter_seed\":\"0x000000000000012A\"}"),
            ),
        ),
    ),
    (
        "unknown-input-field",
        4,
        "invalid_initialization_artifact",
        fixture -> initialization_request(
            fixture.configuration;
            outputs = initialization_graph_outputs(),
            input_bytes = Vector{UInt8}(
                codeunits("{\"parameter_seed\":\"0x0000000000000123\",\"x\":1}"),
            ),
        ),
    ),
)

@testset "Should refuse a malformed init request [$case_id] before initialization when given one closed malformed mutation of an otherwise valid graph-only init request" for (
        case_id,
        expected_exit,
        expected_reason,
        mutate,
    ) in INITIALIZATION_REQUEST_MUTATIONS
    # Given: one closed malformed mutation of an otherwise valid graph-only init request.
    configuration = initialization_small_host_graph()
    _, valid_inputs =
        initialization_request(configuration; outputs = initialization_graph_outputs())
    request, inputs = mutate((; configuration, input = only(valid_inputs)))

    # When: the host route executes it.
    result = initialization_execute(request, inputs)

    # Then: the exact failure class is reported and nothing is published.
    @test result.exit_code == expected_exit && isempty(result.outputs)
    @test initialization_members(initialization_report(result)["error"])["reason_code"] ==
          expected_reason
end

@testset "Should refuse an initialization input whose declared extent is not the exact encoded size when given a graph-only request whose input file carries one extra trailing byte, declared honestly" begin
    # Given: a graph-only request whose input file carries one extra trailing byte, declared honestly.
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mkpath(build)
    mktempdir(build) do directory
        configuration = initialization_small_host_graph()
        padded = vcat(initialization_input_bytes(INITIALIZATION_GOLDEN_SEED), UInt8[0x20])
        request, inputs = initialization_request(
            configuration;
            outputs = initialization_graph_outputs(),
            input_bytes = padded,
        )
        mkpath(joinpath(directory, "out"))
        write(joinpath(directory, only(inputs).reference.path), only(inputs).bytes)

        # When: the ordinary process path admits and reads it.
        exit_code = Kamerton._runner_ordinary_process(
            request,
            directory,
            "out/report.json";
            executor = Kamerton._RunnerForwardExecutor(),
        )

        # Then: the extent is refused before reading as an input artifact, and only the report exists.
        @test exit_code == 4
        report = initialization_members(
            initialization_json(read(joinpath(directory, "out", "report.json"))),
        )
        error = initialization_members(report["error"])
        @test error["reason_code"] == "invalid_initialization_artifact"
        @test occursin("exact encoded size", error["message"])
        @test readdir(joinpath(directory, "out")) == ["report.json"]
    end
end

@testset "Should report failed without a capability claim when strict normal math is unavailable" begin
    # Given: a valid graph-only request while the strict binary32 normal-math battery is marked failed.
    configuration = initialization_small_host_graph()
    request, inputs =
        initialization_request(configuration; outputs = initialization_graph_outputs())
    supported = Kamerton._STRICT_NORMAL_MATH_IS_SUPPORTED[]

    # When: ordinary init runs while the runtime cannot provide strict normal math.
    result = try
        Kamerton._STRICT_NORMAL_MATH_IS_SUPPORTED[] = false
        initialization_execute(request, inputs)
    finally
        Kamerton._STRICT_NORMAL_MATH_IS_SUPPORTED[] = supported
    end

    # Then: a failed report names the refusal; no unregistered predicate or exit-5 refusal is invented.
    @test supported
    @test result.exit_code == 1 && isempty(result.outputs)
    report = initialization_report(result)
    @test report["refusal"] === nothing
    error = initialization_members(report["error"])
    @test error["reason_code"] == "initialization_execution_failed"
    @test occursin("strict binary32 normal-math battery", error["message"])
end
