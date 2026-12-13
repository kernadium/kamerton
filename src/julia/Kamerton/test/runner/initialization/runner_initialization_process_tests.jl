@testset "Should publish golden initialization artifacts when the Julia CPU executable receives training roster $roster_id" for (
    roster_id,
    case_id,
) in GOLDEN_CONFIGURATION_ROSTERS[3:end]
    # Given: the golden model and optimizer exactly as written, host execution, null workload.
    golden, _, request, inputs = initialization_training_fixture(roster_id, case_id, "fp32")
    request_configuration = Kamerton._runner_bytes(request.configuration_json)
    for section in ("model_configuration", "optimizer_configuration")
        @test golden_configuration_member(request_configuration, section) ==
              golden_configuration_member(golden["configuration"][1], section)
    end
    # When: the public executable creates the request's declared files in a fresh process.
    with_public_initialization_output(request, inputs) do directory, _
        published(name) = read(
            joinpath(
                directory,
                only(
                    filter(
                        output -> output.name == name,
                        collect(request.expected_outputs),
                    ),
                ).path,
            ),
        )

        # Then: fresh state and model identity always match; the seed-derived rosters match fully.
        @test published("initial_optimizer_state_tensorpack") ==
              golden["initial_optimizer_state_tensorpack"][1]
        record =
            initialization_members(initialization_json(published("initialization_record")))
        golden_record =
            initialization_members(initialization_json(golden["initialization_record"][1]))
        @test record["model_sha256"] == golden_record["model_sha256"]
        if roster_id != "1-adv"
            for role in (
                "initial_parameters",
                "initialization_record",
                "initial_neuron_reset_ledger",
            )
                @test published(role) == golden[role][1]
            end
        end
    end
end

@testset "Should reproduce all BF16 initialization bytes when the Julia CPU executable starts a hybrid optimizer" begin
    # Given: the same authenticated scenario, input and configuration for both runs.
    _, _, request, inputs =
        initialization_training_fixture("3", "hybrid_q8_four_apply_v1", "bf16")
    expected = initialization_execute(request, inputs)
    @test expected.exit_code == 0
    @test length(expected.outputs) == length(request.expected_outputs) == 5

    # When: the public CPU process handles ordinary init.
    with_public_initialization_output(request, inputs) do directory, report_path
        # Then: the complete report and each of the five artifacts equal the in-process bytes.
        @test read(joinpath(directory, report_path), String) == expected.report_bytes
        for output in expected.outputs
            @test read(joinpath(directory, output.reference.path), String) == output.bytes
        end
    end
end
