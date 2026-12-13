# Named mutation rows separate fixture construction from each executed behavior.
const RESET_REQUEST_MUTATIONS = (
    ("selection-not-canonical", 2, "invalid_reset_neurons_value", "is not canonical"),
    ("selection-outside-the-model", 2, "invalid_reset_neurons_value", "outside the model"),
    ("selection-not-ascending", 2, "invalid_reset_neurons_value", "unique and ascending"),
    (
        "workload-not-null",
        2,
        "invalid_configuration",
        "workload configuration must be null",
    ),
    (
        "later-state-without-report",
        2,
        "invalid_reset_neurons_value",
        "requires parameter_state_report",
    ),
    (
        "report-of-another-state",
        2,
        "invalid_reset_neurons_value",
        "differ from the producer's next_",
    ),
    (
        "report-of-a-train",
        4,
        "invalid_reset_neurons_artifact",
        "the train chain is not a closed authentic sequence",
    ),
    (
        "reset-event-on-an-empty-ledger",
        2,
        "invalid_reset_neurons_value",
        "empty reset ledger forbids",
    ),
    (
        "reactant-native-failure",
        1,
        "reset_neurons_execution_failed",
        "test_native_port_unavailable",
    ),
)

@testset "Should refuse a reset-neurons request [$case_id] without publishing any next state when given golden cell 2a in bf16, applies 1 and 2 through the verbs, and one defect in the reset request" for (
        case_id,
        expected_code,
        reason,
        fragment,
    ) in RESET_REQUEST_MUTATIONS
    # Given: golden cell 2a in bf16, applies 1 and 2 through the verbs, and one defect in the reset request
    golden = train_step_golden_cell("2a", "bf16")
    configuration, applied2 = reset_prefix(golden, "2a", "bf16")
    reset_config = reset_configuration(configuration)
    replace = Dict{String,Vector{UInt8}}()
    extra = ()
    report = true
    executor = Kamerton._RunnerForwardExecutor()
    if case_id == "selection-not-canonical"
        replace["reset_selection"] = vcat(reset_selection(golden), UInt8[0x20])
    elseif case_id == "selection-outside-the-model"
        replace["reset_selection"] = Vector{UInt8}(
            codeunits(
                "{\"selected_coordinates\":[{\"block_number\":\"9\",\"intermediate_index\":\"0\"}]}",
            ),
        )
    elseif case_id == "selection-not-ascending"
        replace["reset_selection"] = Vector{UInt8}(
            codeunits(
                "{\"selected_coordinates\":[{\"block_number\":\"1\",\"intermediate_index\":\"5\"},{\"block_number\":\"0\",\"intermediate_index\":\"5\"}]}",
            ),
        )
    elseif case_id == "workload-not-null"
        reset_config = configuration
    elseif case_id == "later-state-without-report"
        report = false
    elseif case_id == "report-of-another-state"
        replace["parameter_state_report"] =
            adoption_train_step(golden, "2a", "bf16").published["report.json"]
    elseif case_id == "report-of-a-train"
        replace["parameter_state_report"] = apply_rewrite(
            applied2.published["report.json"],
            "\"verb\":\"apply-optimizer\"" => "\"verb\":\"train\"",
        )
    elseif case_id == "reset-event-on-an-empty-ledger"
        extra = (("last_reset_event", APPLY_JSON, golden["neuron_reset_event"]),)
    else
        executor = KamertonReactantHost._RunnerReactantExecutor(
            (_, _, _) -> throw(CapabilityRefused("test_native_port_unavailable")),
        )
        reset_config = ConfigurationRecord(
            contract_id = reset_config.contract_id,
            model_configuration = reset_config.model_configuration,
            workload_configuration = nothing,
            optimizer_configuration = reset_config.optimizer_configuration,
            execution_configuration = train_step_execution(
                "2a",
                "bf16";
                backend = :reactant,
            ),
        )
    end

    # When: the ordinary file path admits and runs the reset
    run = reset_run(golden, reset_config, applied2; replace, extra, report, executor)

    # Then: only the report is published, with the classified failure
    failure = adoption_report(run.published["report.json"])
    error = train_step_members(failure["error"])
    @test run.exit_code == expected_code && collect(keys(run.published)) == ["report.json"]
    @test error["reason_code"] == reason && occursin(fragment, error["message"])
    println("RESET_NEURONS_REFUSAL $case_id exit=$(run.exit_code) ", error["message"])
end

# Named mutation rows separate fixture construction from each executed behavior.
const RESET_CONSUMER_MUTATIONS = (
    ("apply-without-event", "apply-optimizer", 2, "nonempty reset ledger requires"),
    ("apply-with-a-superseded-event", "apply-optimizer", 4, "semantic versions differ"),
    (
        "apply-with-a-noncanonical-event",
        "apply-optimizer",
        4,
        "bytes are not its canonical encoding",
    ),
    (
        "apply-with-overflowing-block_number",
        "apply-optimizer",
        4,
        "contains a malformed selected slice",
    ),
    (
        "apply-with-overflowing-intermediate_index",
        "apply-optimizer",
        4,
        "contains a malformed selected slice",
    ),
    (
        "apply-with-overflowing-update_cohort_ordinal",
        "apply-optimizer",
        4,
        "contains a malformed selected slice",
    ),
    (
        "backward-without-event",
        "backward",
        2,
        "requires its produced event as last_reset_event",
    ),
    (
        "backward-with-a-foreign-event",
        "backward",
        2,
        "is not the report's neuron_reset_event",
    ),
)

@testset "Should refuse a post-reset consumer [$case_id] whose reset event is absent, foreign or superseded when given golden cell 2a in bf16 through the reset" for (
        case_id,
        verb,
        expected_code,
        fragment,
    ) in RESET_CONSUMER_MUTATIONS
    # Given: golden cell 2a in bf16 through the reset
    golden = train_step_golden_cell("2a", "bf16")
    configuration, applied2 = reset_prefix(golden, "2a", "bf16")
    reset = reset_run(golden, reset_configuration(configuration), applied2)
    event = reset.published["neuron_reset_event.json"]
    parameters = reset.published["next_parameters.tensorpack"]
    superseded = apply_rewrite(
        event,
        Kamerton._consumed_versions()["spec_versions"]["neuron_reset_prng"] => "unrecognized_neuron_reset_v1",
    )

    # When: the consumer runs with the defect
    run = if verb == "backward"
        adoption_backward(
            golden,
            configuration,
            parameters;
            producer = reset,
            extra = case_id == "backward-without-event" ? () :
                    (("last_reset_event", APPLY_JSON, golden["neuron_reset_event"]),),
        )
    else
        adopted = adoption_backward(
            golden,
            configuration,
            parameters;
            producer = reset,
            extra = (("last_reset_event", APPLY_JSON, event),),
        )
        supplied = if startswith(case_id, "apply-with-overflowing-")
            field = replace(case_id, "apply-with-overflowing-" => "")
            # Derived: one above the persisted unsigned 64-bit decimal field's maximum.
            mutated = apply_rewrite(
                event,
                Regex("\"$field\":\"[0-9]+\"") => "\"$field\":\"18446744073709551616\"",
            )
            @test mutated != event
            mutated
        else
            case_id == "apply-without-event" ? nothing :
            case_id == "apply-with-a-noncanonical-event" ?
            apply_rewrite(event, "{\"action" => "{ \"action") : superseded
        end
        adoption_apply(
            golden,
            configuration,
            reset,
            adopted;
            apply_id = "apply03",
            event = supplied,
        )
    end

    # Then: only the report, with the classified failure
    error = train_step_members(adoption_report(run.published["report.json"])["error"])
    @test reset.exit_code == 0 &&
          run.exit_code == expected_code &&
          collect(keys(run.published)) == ["report.json"]
    @test occursin(fragment, error["message"])
    println("POST_RESET_REFUSAL $case_id exit=$(run.exit_code) ", error["message"])
end
