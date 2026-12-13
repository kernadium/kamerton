# Ordinary backward adopting a later training generation (PROTOCOL-001 graph_consumers and
# producer_report) on the host route, and apply 2 of the four-apply golden cells judged through the
# chain: apply 1 (train-step, or backward plus apply-optimizer) from the golden initial state, a backward
# adopting that report, and apply-optimizer on the adopted snapshot under the golden apply-2 freeze.
# Golden artifacts record exact BF16 scalar-order stores. BLAS graph stores instead use the
# existing stamped comparator; FP32 remains accuracy-not-established. Exact generation,
# optimizer-composition and ledger rules are independent. Helpers: runner_training_golden_support.jl.

@testset "Should record the producer's generation when backward adopts apply 1 and apply-optimizer runs apply 2 [$roster_id/$numeric_mode]" for (
        roster_id,
        numeric_mode,
    ) in ADOPTION_CELLS
    # Given: apply 1 as one train-step from the golden initial state
    golden = train_step_golden_cell(roster_id, numeric_mode)
    configuration = apply_configuration(golden, roster_id, numeric_mode)
    train = adoption_train_step(golden, roster_id, numeric_mode)
    parameters = train.published["next_parameters.tensorpack"]

    # When: backward adopts that report over its next parameters, a bare backward reads the same bytes,
    # and apply-optimizer runs apply 2 on the adopted snapshot
    # Then: generation authority, exact composition and stamped comparison remain separate.
    adopted = adoption_backward(golden, configuration, parameters; producer = train)
    bare = adoption_backward(golden, configuration, parameters)
    applied = adoption_apply(golden, configuration, train, adopted)

    after = train_step_members(
        train_step_members(
            train_step_members(
                adoption_report(train.published["report.json"])["provenance"],
            )["update_evidence"],
        )["after"],
    )
    snapshot, graph_only = adoption_snapshot(adopted.published["report.json"]),
    adoption_snapshot(bare.published["report.json"])
    @testset "Should adopt the producer generation when backward reads its next parameters" begin
        # Given: the producer's after generation and the independently fingerprinted bare capture.
        # When: adopted and bare snapshot identities are inspected.
        # Then: only the adopted capture carries training-generation authority.
        @test train.exit_code ==
              adopted.exit_code ==
              bare.exit_code ==
              applied.exit_code ==
              0
        @test snapshot["parameter_generation_id"] == after["parameter_generation_id"]
        @test snapshot["parameter_fingerprint_sha256"] ==
              graph_only["parameter_fingerprint_sha256"] ==
              graph_only["parameter_generation_id"] !=
              snapshot["parameter_generation_id"]
    end
    @testset "Should preserve graph stores when only producer-generation authority is adopted" begin
        # Given: adopted and bare reverse captures over identical parameter stores.
        # When: their numerical stores and remaining snapshot bindings are compared.
        # Then: adoption changes authority, not graph values or other identities.
        @test adopted.published["gradient_snapshot.tensorpack"] ==
              bare.published["gradient_snapshot.tensorpack"]
        @test adopted.published["backward_output.tensorpack"] ==
              bare.published["backward_output.tensorpack"]
        for key in keys(snapshot)
            key == "parameter_generation_id" && continue
            @test Kamerton._canonical_json(snapshot[key]) ==
                  Kamerton._canonical_json(graph_only[key])
        end
        provenance = train_step_members(
            adoption_report(adopted.published["report.json"])["provenance"],
        )
        @test provenance["update_evidence"] === nothing &&
              provenance["source_state_configuration_sha256"] === nothing
    end
    @testset "Should compose apply two when the adopted gradients update the producer state" begin
        # Given: the producer's actual optimizer state and adopted gradient snapshot.
        # When: the independent optimizer computes apply two.
        # Then: exact stores, ledger and transaction generations agree.
        oracle = assert_golden_apply_continuation(
            configuration,
            golden,
            train,
            adopted,
            applied;
            apply_id = "apply02",
        )
        @test applied.published["next_neuron_reset_ledger.json"] ==
              golden["apply02_next_neuron_reset_ledger"]
        evidence = train_step_members(
            train_step_members(
                adoption_report(applied.published["report.json"])["provenance"],
            )["update_evidence"],
        )
        @test train_step_members(evidence["before"])["parameter_generation_id"] ==
              after["parameter_generation_id"]
        @test (
            train_step_members(evidence["before"])["update_count"],
            train_step_members(evidence["after"])["update_count"],
        ) == ("1", "2")
    end
    @testset "Should publish matching reverse and next-parameter store schemas when apply two adopts apply one" begin
        # Given: actual adopted reverse and next-parameter stores alongside fixed golden references.
        # When: the published backward_output and next_parameters packs are decoded.
        # Then: record keys, dtypes and shapes match the golden schema; distances are logged as diagnostics.
        backward = train_step_records(adopted.published["backward_output.tensorpack"])
        expected = train_step_records(golden["apply02_expected_backward"])
        assert_backward_output_schema(backward, expected)
        next_parameters =
            train_step_records(applied.published["next_parameters.tensorpack"])
        expected_next_parameters = train_step_records(golden["apply02_next_parameters"])
        @test keys(next_parameters) == keys(expected_next_parameters)
        label = "$roster_id/$numeric_mode apply02-chain"
        train_step_evidence("$label backward", backward, expected)
        train_step_evidence(
            "$label next_parameters",
            next_parameters,
            expected_next_parameters,
        )
    end
end

@testset "Should publish a graph-only apply-two reverse capture when backward runs over the retained starting parameters [$roster_id/$numeric_mode]" for (
        roster_id,
        numeric_mode,
    ) in ADOPTION_CELLS
    # Given: the golden apply-2 starting parameters, which no producer report binds
    golden = train_step_golden_cell(roster_id, numeric_mode)
    configuration = apply_configuration(golden, roster_id, numeric_mode)

    # When: a bare backward reads them (a graph-only capture)
    run = adoption_backward(golden, configuration, golden["apply02_starting_parameters"])

    # Then: the capture claims no training generation and matches the golden reverse schemas; distances are diagnostic.
    snapshot = adoption_snapshot(run.published["report.json"])
    @test run.exit_code == 0 &&
          snapshot["parameter_generation_id"] == snapshot["parameter_fingerprint_sha256"]
    backward = train_step_records(run.published["backward_output.tensorpack"])
    expected = train_step_records(golden["apply02_expected_backward"])
    assert_backward_output_schema(backward, expected)
    gradients = train_step_records(run.published["gradient_snapshot.tensorpack"])
    expected_gradients = train_step_records(golden["apply02_expected_gradient_snapshot"])
    @test keys(gradients) == keys(expected_gradients)
    label = "$roster_id/$numeric_mode apply02-isolated"
    train_step_evidence("$label backward", backward, expected)
    train_step_evidence("$label gradients", gradients, expected_gradients)
end

@testset "Should judge the bf16 apply-two reverse stores when the existing cell stamp covers [$roster_id/bf16]" for roster_id in
                                                                                                                    ADOPTION_ROSTERS
    # Given: golden cell roster_id in bf16 for both the chained apply-two adoption and the isolated starting-parameter capture.
    golden = train_step_golden_cell(roster_id, "bf16")
    configuration = apply_configuration(golden, roster_id, "bf16")
    train = adoption_train_step(golden, roster_id, "bf16")

    # When: both bf16 apply-two reverse paths publish backward_output.tensorpack.
    adopted = adoption_backward(
        golden,
        configuration,
        train.published["next_parameters.tensorpack"];
        producer = train,
    )
    isolated =
        adoption_backward(golden, configuration, golden["apply02_starting_parameters"])

    # Then: the stamped canonical comparator judges both bf16 reverse input_gradient stores.
    @test train.exit_code == adopted.exit_code == isolated.exit_code == 0
    for run in (adopted, isolated)
        backward = train_step_records(run.published["backward_output.tensorpack"])
        assert_stamped_backward_input(roster_id, "apply02", backward["input_gradient"])
    end
end

@testset "Should reach the same apply 2 when apply 1 runs as backward and apply-optimizer instead of train-step" begin
    # Given: golden cell 2b in bf16 and apply 1 both ways from the golden initial state
    golden = train_step_golden_cell("2b", "bf16")
    configuration = apply_configuration(golden, "2b", "bf16")
    train = adoption_train_step(golden, "2b", "bf16")
    isolated = apply_execute(
        "apply-optimizer",
        configuration,
        apply_inputs(golden, apply_backward(golden, configuration)),
        APPLY_NEXT,
    )

    # When: each apply-1 report is adopted by a backward and apply 2 runs on each adopted snapshot
    chains = map((train, isolated)) do producer
        adopted = adoption_backward(
            golden,
            configuration,
            producer.published["next_parameters.tensorpack"];
            producer,
        )
        (adopted, adoption_apply(golden, configuration, producer, adopted))
    end

    # Then: the same generation is adopted, the same gradients are captured, and apply 2 is byte-identical
    (train_adopted, train_applied), (isolated_adopted, isolated_applied) = chains
    @test train_applied.exit_code == 0 && isolated_applied.exit_code == 0
    @test adoption_snapshot(train_adopted.published["report.json"])["parameter_generation_id"] ==
          adoption_snapshot(isolated_adopted.published["report.json"])["parameter_generation_id"]
    @test train_adopted.published["gradient_snapshot.tensorpack"] ==
          isolated_adopted.published["gradient_snapshot.tensorpack"]
    for (name, identity) in APPLY_NEXT
        @test train_applied.published[apply_file(name, identity)] ==
              isolated_applied.published[apply_file(name, identity)]
    end
end

@testset "Should reproduce the in-process adopting backward bytes when a fresh host process answers" begin
    # Given: golden cell 2a in bf16, apply 1 as a train-step, and the adopting backward request files
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    train = adoption_train_step(golden, "2a", "bf16")
    request, sources = apply_request(
        "backward",
        configuration,
        (
            apply_graph_inputs(
                golden;
                parameters = train.published["next_parameters.tensorpack"],
            )...,
            ("parameter_state_report", APPLY_JSON, train.published["report.json"]),
        ),
        ADOPTION_BACKWARD,
    )
    # When: the executable adapter runs the same files in a fresh process
    expected, process, actual = run_fresh_host_runner_case(
        "backward",
        request,
        sources,
        train_step_run;
        env = TRAIN_STEP_SOURCE,
    )

    # Then: no prose on either stream, and every published byte equals the in-process run
    @test expected.exit_code == 0 && process.exit_code == 0
    @test String(process.stdout) == ""
    @test String(process.stderr) == ""
    if actual["report.json"] != expected.published["report.json"]
        expected_report = adoption_report(expected.published["report.json"])
        actual_report = adoption_report(actual["report.json"])
        for field in keys(expected_report)
            expected_report[field] == actual_report[field] || @info(
                "Fresh-process report differs",
                field,
                expected = expected_report[field],
                actual = actual_report[field]
            )
        end
    end
    @test actual == expected.published
end

# Named mutation rows separate fixture construction from each executed behavior.
const BACKWARD_ADOPTION_MUTATIONS = (
    ("report-not-canonical", 4, "invalid_backward_artifact", "not canonical"),
    (
        "report-of-a-failure",
        4,
        "invalid_backward_artifact",
        "not one closed successful report",
    ),
    (
        "report-of-a-backward",
        2,
        "invalid_backward_value",
        "a backward report names no parameter state producer",
    ),
    (
        "report-of-a-train",
        4,
        "invalid_backward_artifact",
        "a train report publishes non-train provenance",
    ),
    (
        "report-of-a-reset-with-update-evidence",
        4,
        "invalid_backward_artifact",
        "carries optimizer update evidence",
    ),
    (
        "parameters-not-the-producer's-next",
        2,
        "invalid_backward_value",
        "differ from the producer's next_parameters",
    ),
    (
        "reset-event-with-an-update-producer",
        2,
        "invalid_backward_value",
        "accompanies only a reset-neurons",
    ),
    (
        "evidence-count-not-advanced",
        4,
        "invalid_backward_artifact",
        "does not record its step count and a new generation",
    ),
    (
        "evidence-generation-not-advanced",
        4,
        "invalid_backward_artifact",
        "does not record its step count and a new generation",
    ),
    (
        "evidence-unbound-ledger",
        4,
        "invalid_backward_artifact",
        "does not bind the report's neuron_reset_ledger",
    ),
    (
        "evidence-unbound-freeze",
        4,
        "invalid_backward_artifact",
        "does not bind the report's freeze selection",
    ),
    (
        "producer-without-source-state",
        4,
        "invalid_backward_artifact",
        "does not record its source state configuration",
    ),
)

@testset "Should refuse a backward parameter state report [$case_id] without falling back to graph-only capture when given golden cell 2a in bf16, apply 1 as a train-step, and one defect in the adopting backward" for (
        case_id,
        expected_code,
        reason,
        fragment,
    ) in BACKWARD_ADOPTION_MUTATIONS
    # Given: golden cell 2a in bf16, apply 1 as a train-step, and one defect in the adopting backward
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    train = adoption_train_step(golden, "2a", "bf16")
    report = train.published["report.json"]
    parameters = train.published["next_parameters.tensorpack"]
    after = train_step_members(
        train_step_members(
            train_step_members(adoption_report(report)["provenance"])["update_evidence"],
        )["after"],
    )["parameter_generation_id"]
    before = train_step_members(
        train_step_members(
            train_step_members(adoption_report(report)["provenance"])["update_evidence"],
        )["before"],
    )["parameter_generation_id"]
    extra = ()
    executor = Kamerton._RunnerForwardExecutor()
    if case_id == "report-not-canonical"
        report = vcat(report, UInt8[0x20])
    elseif case_id == "report-of-a-failure"
        failed = adoption_backward(
            golden,
            configuration,
            parameters;
            environment = (
                "KAMERTON_SOURCE_COMMIT" => nothing,
                "KAMERTON_SOURCE_TREE" => nothing,
            ),
        )
        @test failed.exit_code == 1
        report = failed.published["report.json"]
    elseif case_id == "report-of-a-backward"
        report =
            adoption_backward(golden, configuration, golden["apply01_starting_parameters"]).published["report.json"]
    elseif case_id == "report-of-a-train"
        report = apply_rewrite(report, "\"verb\":\"train-step\"" => "\"verb\":\"train\"")
    elseif case_id == "report-of-a-reset-with-update-evidence"
        report =
            apply_rewrite(report, "\"verb\":\"train-step\"" => "\"verb\":\"reset-neurons\"")
    elseif case_id == "parameters-not-the-producer's-next"
        parameters = golden["apply01_starting_parameters"]
    elseif case_id == "reset-event-with-an-update-producer"
        extra = (("last_reset_event", APPLY_JSON, golden["neuron_reset_event"]),)
    elseif case_id == "evidence-count-not-advanced"
        report = apply_rewrite(report, "\"update_count\":\"1\"" => "\"update_count\":\"2\"")
    elseif case_id == "evidence-generation-not-advanced"
        report = apply_rewrite(report, after => before)
    elseif case_id == "evidence-unbound-ledger"
        report = adoption_rewrite_member(
            report,
            ("provenance", "update_evidence", "before", "neuron_reset_ledger", "sha256"),
            "0" ^ 64,
        )
    elseif case_id == "evidence-unbound-freeze"
        report = adoption_rewrite_member(
            report,
            (
                "provenance",
                "update_evidence",
                "freeze_selection_artifact_identity",
                "sha256",
            ),
            "0" ^ 64,
        )
    elseif case_id == "producer-without-source-state"
        report = adoption_rewrite_member(
            report,
            ("provenance", "source_state_configuration_sha256"),
            nothing,
        )
    end
    inputs = (
        apply_graph_inputs(golden; parameters)...,
        ("parameter_state_report", APPLY_JSON, report),
        extra...,
    )

    # When: the ordinary file path admits and runs the backward
    run = apply_execute("backward", configuration, inputs, ADOPTION_BACKWARD; executor)

    # Then: only the report is published, with the classified failure; no capture is published at all
    failure = adoption_report(run.published["report.json"])
    error = train_step_members(failure["error"])
    @test run.exit_code == expected_code && collect(keys(run.published)) == ["report.json"]
    @test error["reason_code"] == reason && occursin(fragment, error["message"])
    @test isempty(train_step_members(failure["provenance"])["snapshots"])
    println("BACKWARD_ADOPTION_REFUSAL $case_id exit=$(run.exit_code) ", error["message"])
end
