const FORWARD_ADOPTION_OUTPUTS = (("output", TRAIN_STEP_PACK), ("loss", TRAIN_STEP_PACK))

@testset "Should join later and reset generations before Reactant graph work when the next graph consumes an authenticated training report" begin
    # Given: the retained training cell and authenticated producer inputs.
    golden = train_step_golden_cell("2a", "bf16")
    host_configuration = apply_configuration(golden, "2a", "bf16")
    device_configuration =
        last(train_step_golden_request(golden, "2a", "bf16"; backend = :reactant))
    step = adoption_train_step(golden, "2a", "bf16")
    reset = reset_run(golden, reset_configuration(host_configuration), step)
    for (kind, producer) in (("later", step), ("reset", reset))
        # When: reset publishes its actual next generation
        # Then: join later and reset generations before Reactant graph work
        @test producer.exit_code == 0
        parameters = producer.published["next_parameters.tensorpack"]
        history =
            kind == "reset" ?
            ((
                "last_reset_event",
                APPLY_JSON,
                producer.published["neuron_reset_event.json"],
            ),) : ()
        expected_generation =
            kind == "reset" ?
            Kamerton._decode_reset_event(producer.published["neuron_reset_event.json"]).post_parameter_generation_id :
            train_step_members(
                train_step_members(
                    train_step_members(
                        adoption_report(producer.published["report.json"])["provenance"],
                    )["update_evidence"],
                )["after"],
            )["parameter_generation_id"]
        for verb in ("forward", "backward")
            outputs = verb == "forward" ? FORWARD_ADOPTION_OUTPUTS : ADOPTION_BACKWARD
            calls = Ref(0)
            executor = KamertonReactantHost._RunnerReactantExecutor(
                (_, _, sources) -> begin
                    calls[] += 1
                    @test sources.parameters.parameter_generation_id.value ==
                          expected_generation
                    @test sources.parameters.parameter_generation_id !=
                          Kamerton._parameter_generation_id(sources.parameters.entries)
                    # Stop at the existing numerical boundary: this is not a GPU success claim.
                    error("test-only authenticated native boundary")
                end,
            )
            for (case_id, parameter_bytes, report_bytes, code) in (
                ("valid", parameters, producer.published["report.json"], 1),
                (
                    "mismatch",
                    golden["apply01_starting_parameters"],
                    producer.published["report.json"],
                    2,
                ),
                ("malformed", parameters, UInt8[0xff], 4),
            )
                inputs = (
                    apply_graph_inputs(golden; parameters = parameter_bytes)...,
                    ("parameter_state_report", APPLY_JSON, report_bytes),
                    history...,
                )
                before = calls[]
                result =
                    apply_execute(verb, device_configuration, inputs, outputs; executor)
                @test result.exit_code == code
                @test calls[] - before == (case_id == "valid" ? 1 : 0)
                @test collect(keys(result.published)) == ["report.json"]
                if case_id == "valid"
                    error = train_step_members(
                        adoption_report(result.published["report.json"])["error"],
                    )
                    @test error["reason_code"] == "$(verb)_execution_failed"
                    @test occursin(
                        "test-only authenticated native boundary",
                        error["message"],
                    )
                end
            end
        end
    end
end

@testset "Should adopt produced parameters when ordinary forward consumes [$roster/$mode]" for (
    roster,
    mode,
) in (
    ("2a", "bf16"),
    ("3", "fp32"),
)
    # Given: genuine successful producers for every admitted state-producing verb.
    golden = train_step_golden_cell(roster, mode)
    configuration = apply_configuration(golden, roster, mode)
    step = adoption_train_step(golden, roster, mode)
    applied = apply_execute(
        "apply-optimizer",
        configuration,
        apply_inputs(golden, apply_backward(golden, configuration)),
        APPLY_NEXT,
    )
    trained = apply_execute("train", configuration, train_inputs(golden), APPLY_NEXT)
    reset = reset_run(golden, reset_configuration(configuration), step)
    for (kind, producer) in (
        ("train-step", step),
        ("apply-optimizer", applied),
        ("train", trained),
        ("reset-neurons", reset),
    )
        @testset "Should preserve graph results when adopting a [$kind] report" begin
            # Given: the producer's exact parameters, report, and required reset history.
            parameters = producer.published["next_parameters.tensorpack"]
            bare_inputs = apply_graph_inputs(golden; parameters)
            history =
                kind == "reset-neurons" ?
                ((
                    "last_reset_event",
                    APPLY_JSON,
                    reset.published["neuron_reset_event.json"],
                ),) : ()
            inputs = (
                bare_inputs...,
                ("parameter_state_report", APPLY_JSON, producer.published["report.json"]),
                history...,
            )

            # When: both ordinary forward and its shared graph-source join consume the report.
            observed =
                apply_execute("forward", configuration, inputs, FORWARD_ADOPTION_OUTPUTS)
            bare = apply_execute(
                "forward",
                configuration,
                bare_inputs,
                FORWARD_ADOPTION_OUTPUTS,
            )
            prediction = ConfigurationRecord(
                contract_id = configuration.contract_id,
                model_configuration = configuration.model_configuration,
                workload_configuration = WorkloadConfiguration(
                    batch_size = configuration.workload_configuration.batch_size,
                    loss_identity = nothing,
                ),
                optimizer_configuration = nothing,
                execution_configuration = configuration.execution_configuration,
            )
            prediction_only = apply_execute(
                "forward",
                prediction,
                Tuple(item for item in inputs if item[1] != "target"),
                (("output", TRAIN_STEP_PACK),),
            )
            _, sources =
                apply_request("forward", configuration, inputs, FORWARD_ADOPTION_OUTPUTS)
            adopted = Kamerton._runner_graph_sources(configuration, sources)
            expected_generation =
                kind == "reset-neurons" ?
                Kamerton._decode_reset_event(reset.published["neuron_reset_event.json"]).post_parameter_generation_id :
                train_step_members(
                    train_step_members(
                        train_step_members(
                            adoption_report(producer.published["report.json"])["provenance"],
                        )["update_evidence"],
                    )["after"],
                )["parameter_generation_id"]

            # Then: adoption changes generation authority, not graph math or producer ownership.
            @test producer.exit_code == observed.exit_code == bare.exit_code == 0
            @test prediction_only.exit_code == 0
            @test prediction_only.published["output.tensorpack"] ==
                  observed.published["output.tensorpack"]
            @test adopted.parameters.parameter_generation_id.value == expected_generation
            @test adopted.parameters.parameter_generation_id !=
                  Kamerton._parameter_generation_id(adopted.parameters.entries)
            @test observed.published["output.tensorpack"] ==
                  bare.published["output.tensorpack"]
            @test observed.published["loss.tensorpack"] == bare.published["loss.tensorpack"]
            provenance = train_step_members(
                adoption_report(observed.published["report.json"])["provenance"],
            )
            @test isempty(provenance["snapshots"]) && isempty(provenance["train_steps"])
            @test provenance["update_evidence"] ===
                  provenance["source_state_configuration_sha256"] ===
                  nothing
            @test sort(collect(keys(observed.published))) ==
                  ["loss.tensorpack", "output.tensorpack", "report.json"]
        end
    end
    # When: reset publishes its actual next generation
    # Then: adopt produced parameters when ordinary forward consumes [$roster/$mode]
end

@testset "Should refuse invalid producer authority when ordinary forward would otherwise succeed" begin
    # Given: real update/reset reports over finite parameters and otherwise valid graph inputs.
    # When: each producer-authority mutation reaches ordinary forward admission.
    # Then: invalid update/reset authority refuses before publishing an otherwise valid graph.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    step = adoption_train_step(golden, "2a", "bf16")
    reset = reset_run(golden, reset_configuration(configuration), step)
    report = step.published["report.json"]
    parameters = step.published["next_parameters.tensorpack"]
    event = reset.published["neuron_reset_event.json"]
    for (case_id, code, producer_bytes, parameter_bytes, extras, identity) in (
        ("not-canonical", 4, vcat(report, UInt8[0x0a]), parameters, (), APPLY_JSON),
        ("empty-report", 4, Vector{UInt8}(codeunits("{}")), parameters, (), APPLY_JSON),
        (
            "wrong-parameters",
            2,
            report,
            golden["apply01_starting_parameters"],
            (),
            APPLY_JSON,
        ),
        ("wrong-contract", 2, report, parameters, (), TRAIN_STEP_PACK),
        (
            "event-with-update",
            2,
            report,
            parameters,
            (("last_reset_event", APPLY_JSON, event),),
            APPLY_JSON,
        ),
        (
            "missing-reset-event",
            2,
            reset.published["report.json"],
            reset.published["next_parameters.tensorpack"],
            (),
            APPLY_JSON,
        ),
        (
            "wrong-reset-event",
            2,
            reset.published["report.json"],
            reset.published["next_parameters.tensorpack"],
            (("last_reset_event", APPLY_JSON, vcat(event, UInt8[0x0a])),),
            APPLY_JSON,
        ),
    )
        @testset "Should publish only refusal when [$case_id] invalidates forward adoption" begin
            # Given: exactly one invalid authority component.
            inputs = (
                apply_graph_inputs(golden; parameters = parameter_bytes)...,
                ("parameter_state_report", identity, producer_bytes),
                extras...,
            )
            # When: the real ordinary writer runs, not merely a helper validator.
            observed =
                apply_execute("forward", configuration, inputs, FORWARD_ADOPTION_OUTPUTS)
            # Then: no bare-parameter fallback or partial numerical artifacts escape.
            @test observed.exit_code == code
            @test collect(keys(observed.published)) == ["report.json"]
        end
    end
    @testset "Should join producer authority before numerical entry when the Reactant adapter receives an adopting forward" begin
        # Given: the same valid authority directed at the Reactant numerical boundary.
        device_configuration =
            last(train_step_golden_request(golden, "2a", "bf16"; backend = :reactant))
        calls = Ref(0)
        executor = KamertonReactantHost._RunnerReactantExecutor(
            (_, _, sources) -> begin
                calls[] += 1
                @test sources.parameters.parameter_generation_id !=
                      Kamerton._parameter_generation_id(sources.parameters.entries)
                error("test-only native boundary reached")
            end,
        )
        # When: the existing adapter receives the adopting forward request.
        device = apply_execute(
            "forward",
            device_configuration,
            (
                apply_graph_inputs(golden; parameters)...,
                ("parameter_state_report", APPLY_JSON, report),
            ),
            FORWARD_ADOPTION_OUTPUTS;
            executor,
        )
        # Then: the report is joined before the stub is reached; no physical execution is claimed.
        @test device.exit_code == 1 && calls[] == 1
        @test collect(keys(device.published)) == ["report.json"]
    end
end
