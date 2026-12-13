# Named mutation rows separate fixture construction from each executed behavior.
const APPLY_OPTIMIZER_REFUSAL_CASES = (
    (
        "producer-report-not-canonical",
        4,
        "invalid_apply_optimizer_artifact",
        "not canonical",
    ),
    (
        "producer-report-of-a-failure",
        4,
        "invalid_apply_optimizer_artifact",
        "not one closed successful report",
    ),
    (
        "producer-is-forward",
        2,
        "invalid_apply_optimizer_value",
        "a forward report cannot bind gradients",
    ),
    (
        "producer-is-backward-from-cache",
        2,
        "invalid_apply_optimizer_value",
        "cache gradient producer lacks its exact cache input roles",
    ),
    (
        "golden-gradients-substituted",
        2,
        "invalid_apply_optimizer_value",
        "not the producer's output",
    ),
    (
        "parameters-not-the-producer's",
        2,
        "invalid_apply_optimizer_value",
        "produced from other parameters",
    ),
    (
        "configuration-not-the-producer's",
        2,
        "invalid_apply_optimizer_value",
        "does not bind this request",
    ),
    (
        "later-state-with-graph-only-snapshot",
        2,
        "invalid_apply_optimizer_value",
        "generation",
    ),
    (
        "fingerprint-generation-claimed-by-later-state",
        2,
        "invalid_apply_optimizer_value",
        "graph-only gradient capture cannot be adopted into a later training generation",
    ),
    (
        "initialization-record-of-another-lineage",
        2,
        "invalid_apply_optimizer_value",
        "lineage differ",
    ),
    (
        "freeze-ordinal-outside-layout",
        2,
        "invalid_apply_optimizer_value",
        "invalid_freeze_selection",
    ),
    (
        "reset-event-on-an-empty-ledger",
        2,
        "invalid_apply_optimizer_value",
        "empty reset ledger forbids",
    ),
    (
        "reactant-route-on-host-executor",
        1,
        "operation_not_implemented",
        "no ordinary apply-optimizer implementation",
    ),
)

@testset "Should refuse an apply-optimizer [$case_id] without publishing any next state when given golden cell 2a in bf16, a valid backward producer, and one defect" for (
        case_id,
        expected_code,
        reason,
        fragment,
    ) in APPLY_OPTIMIZER_REFUSAL_CASES
    # Given: golden cell 2a in bf16, a valid backward producer, and one defect
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    backward = apply_backward(golden, configuration)
    report = backward.published["report.json"]
    replace = Dict{String,Vector{UInt8}}()
    extra = ()
    apply = "apply01"
    if case_id == "producer-report-not-canonical"
        replace["gradient_snapshot_report"] = vcat(report, UInt8[0x20])
    elseif case_id == "producer-report-of-a-failure"
        failed = apply_execute(
            "backward",
            configuration,
            apply_graph_inputs(golden),
            (("backward_output", TRAIN_STEP_PACK), ("gradient_snapshot", TRAIN_STEP_PACK));
            environment = (
                "KAMERTON_SOURCE_COMMIT" => nothing,
                "KAMERTON_SOURCE_TREE" => nothing,
            ),
        )
        @test failed.exit_code == 1
        replace["gradient_snapshot_report"] = failed.published["report.json"]
    elseif case_id == "producer-is-forward"
        forward = apply_execute(
            "forward",
            configuration,
            apply_graph_inputs(golden),
            (("output", TRAIN_STEP_PACK), ("loss", TRAIN_STEP_PACK)),
        )
        @test forward.exit_code == 0
        replace["gradient_snapshot_report"] = forward.published["report.json"]
    elseif case_id == "producer-is-backward-from-cache"
        replace["gradient_snapshot_report"] = apply_rewrite(
            report,
            "\"verb\":\"backward\"" => "\"verb\":\"backward-from-cache\"",
            "\"producer_verb\":\"backward\"" => "\"producer_verb\":\"backward-from-cache\"",
        )
    elseif case_id == "golden-gradients-substituted"
        replace["gradient_snapshot"] = golden["apply01_expected_gradient_snapshot"]
    elseif case_id == "parameters-not-the-producer's"
        replace["parameters"] = golden["apply02_starting_parameters"]
    elseif case_id == "configuration-not-the-producer's"
        execution = configuration.execution_configuration
        configuration = ConfigurationRecord(
            contract_id = configuration.contract_id,
            model_configuration = configuration.model_configuration,
            workload_configuration = configuration.workload_configuration,
            optimizer_configuration = configuration.optimizer_configuration,
            execution_configuration = ExecutionConfiguration(
                engine_id = execution.engine_id,
                backend_id = execution.backend_id,
                provider_id = execution.provider_id,
                # Admit a different registered profile so this case reaches producer binding.
                # Unknown identifiers are covered by the route-admission refusal tests.
                configuration_id = "golden_train_step_2b_bf16",
                target_id = execution.target_id,
                device_id = execution.device_id,
                master_dtype = execution.master_dtype,
                compute_dtype = execution.compute_dtype,
                accumulation_dtype = execution.accumulation_dtype,
                storage_dtype = execution.storage_dtype,
                materialization_permission = execution.materialization_permission,
            ),
        )
    elseif case_id == "later-state-with-graph-only-snapshot"
        apply = "apply02"
        backward = apply_backward(
            golden,
            configuration;
            parameters = golden["apply02_starting_parameters"],
        )
    elseif case_id == "fingerprint-generation-claimed-by-later-state"
        # The golden apply-1 next state, its descriptor rewritten to claim the parameters' fingerprint as
        # generation, and a graph-only backward over those parameters: the generation join alone passes.
        apply = "apply02"
        backward = apply_backward(
            golden,
            configuration;
            parameters = golden["apply02_starting_parameters"],
        )
        fingerprint = train_step_members(
            only(
                train_step_members(
                    train_step_members(train_step_json(backward.published["report.json"]))["provenance"],
                )["snapshots"],
            ),
        )["parameter_fingerprint_sha256"]
        descriptor = golden["apply02_starting_optimizer_state"]
        generation =
            train_step_members(train_step_json(descriptor))["parameter_generation_id"]
        replace["optimizer_state"] = apply_rewrite(descriptor, generation => fingerprint)
    elseif case_id == "initialization-record-of-another-lineage"
        replace["initialization_record"] =
            train_step_golden_cell("2b", "bf16")["initialization_record"]
    elseif case_id == "freeze-ordinal-outside-layout"
        replace["freeze_selection"] =
            Vector{UInt8}(codeunits("{\"frozen_cohort_ordinals\":[\"99999\"]}"))
    elseif case_id == "reset-event-on-an-empty-ledger"
        extra = (("last_reset_event", APPLY_JSON, golden["neuron_reset_event"]),)
    else
        execution = train_step_execution("2a", "bf16"; backend = :reactant)
        configuration = ConfigurationRecord(
            contract_id = configuration.contract_id,
            model_configuration = configuration.model_configuration,
            workload_configuration = configuration.workload_configuration,
            optimizer_configuration = configuration.optimizer_configuration,
            execution_configuration = execution,
        )
    end
    inputs = (apply_inputs(golden, backward; apply, replace)..., extra...)

    # When: the ordinary file path admits and runs the request
    run = apply_execute("apply-optimizer", configuration, inputs, APPLY_NEXT)

    # Then: only the report is published, with the classified failure and no update evidence
    failure = train_step_members(train_step_json(run.published["report.json"]))
    error = train_step_members(failure["error"])
    @test run.exit_code == expected_code && collect(keys(run.published)) == ["report.json"]
    @test error["reason_code"] == reason && occursin(fragment, error["message"])
    @test train_step_members(failure["provenance"])["update_evidence"] === nothing
    println("APPLY_OPTIMIZER_REFUSAL $case_id exit=$(run.exit_code) ", error["message"])
end

@testset "Should reject foreign producer execution before the candidate Reactant apply port when given an Reactant consumer and a genuine host-route backward producer" begin
    # Given: an Reactant consumer and a genuine host-route backward producer.
    golden = train_step_golden_cell("2a", "bf16")
    host = apply_configuration(golden, "2a", "bf16")
    configuration = ConfigurationRecord(
        contract_id = host.contract_id,
        model_configuration = host.model_configuration,
        workload_configuration = host.workload_configuration,
        optimizer_configuration = host.optimizer_configuration,
        execution_configuration = train_step_execution("2a", "bf16"; backend = :reactant),
    )
    calls = Ref(0)
    executor = KamertonReactantHost._RunnerReactantExecutor(
        (_, _, _) -> (calls[] += 1; error("port must not run")),
    )

    # When: the Reactant executor admits the apply-optimizer
    run = apply_execute(
        "apply-optimizer",
        configuration,
        apply_inputs(golden, apply_backward(golden, host)),
        APPLY_NEXT;
        executor,
    )

    # Then: configuration/execution authentication rejects the foreign producer before native work.
    error = train_step_members(
        train_step_members(train_step_json(run.published["report.json"]))["error"],
    )
    @test calls[] == 0 && run.exit_code == 2
    @test error["reason_code"] == "invalid_apply_optimizer_value"
    @test occursin("producer_binding_mismatch", error["message"])
end
