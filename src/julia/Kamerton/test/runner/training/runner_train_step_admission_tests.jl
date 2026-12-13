# Named mutation rows separate fixture construction from each executed behavior.
const TRAIN_STEP_REQUEST_MUTATIONS = (
    (
        "later-state-without-report",
        2,
        "invalid_train_step_value",
        "requires parameter_state_report",
    ),
    (
        "initialization-record-of-another-lineage",
        2,
        "invalid_train_step_value",
        "lineage differ",
    ),
    (
        "producer-report-supplied",
        4,
        "invalid_train_step_artifact",
        "not a closed EngineReport",
    ),
    ("source-binding-absent", 1, "train_step_execution_failed", "consumed source tree"),
    (
        "descriptor-not-canonical",
        4,
        "invalid_train_step_artifact",
        "optimizer descriptor is not an authentic artifact",
    ),
    (
        "freeze-selection-not-canonical",
        4,
        "invalid_train_step_artifact",
        "freeze selection is not canonical",
    ),
    (
        "freeze-ordinal-not-a-string",
        2,
        "invalid_train_step_value",
        "canonical unsigned decimal strings",
    ),
    (
        "freeze-ordinal-outside-layout",
        2,
        "invalid_train_step_value",
        "invalid_freeze_selection",
    ),
    (
        "reactant-gpu-route-on-host-executor",
        1,
        "operation_not_implemented",
        "no ordinary train-step implementation",
    ),
)

@testset "Should refuse a train-step [$case_id] without publishing any next state when given golden cell 2a in bf16 with one defect in its request or environment" for (
        case_id,
        expected_code,
        reason,
        fragment,
    ) in TRAIN_STEP_REQUEST_MUTATIONS
    # Given: golden cell 2a in bf16 with one defect in its request or environment
    golden = train_step_golden_cell("2a", "bf16")
    environment = TRAIN_STEP_SOURCE
    replace = Dict{String,Vector{UInt8}}()
    extra_inputs = ()
    backend = :host
    if case_id == "later-state-without-report"
        for (role, golden_role) in (
            ("parameters", "apply02_starting_parameters"),
            ("optimizer_state", "apply02_starting_optimizer_state"),
            ("optimizer_state_tensorpack", "apply02_starting_optimizer_state_tensorpack"),
            ("neuron_reset_ledger", "apply02_starting_neuron_reset_ledger"),
        )
            replace[role] = golden[golden_role]
        end
    elseif case_id == "initialization-record-of-another-lineage"
        replace["initialization_record"] =
            train_step_golden_cell("2b", "bf16")["initialization_record"]
    elseif case_id == "producer-report-supplied"
        extra_inputs = (
            RunnerArtifactPayload(
                RunnerOutputDeclaration(
                    "parameter_state_report",
                    "kamerton:engine_protocol:1.0",
                    "application/json",
                    "parameter_state_report.json",
                ),
                Vector{UInt8}(codeunits("{}")),
            ),
        )
    elseif case_id == "source-binding-absent"
        environment =
            ("KAMERTON_SOURCE_COMMIT" => nothing, "KAMERTON_SOURCE_TREE" => nothing)
    elseif case_id == "descriptor-not-canonical"
        replace["optimizer_state"] =
            vcat(golden["apply01_starting_optimizer_state"], UInt8[0x20])
    elseif case_id == "freeze-selection-not-canonical"
        replace["freeze_selection"] =
            Vector{UInt8}(codeunits("{\"frozen_cohort_ordinals\": []}"))
    elseif case_id == "freeze-ordinal-not-a-string"
        replace["freeze_selection"] =
            Vector{UInt8}(codeunits("{\"frozen_cohort_ordinals\":[5]}"))
    elseif case_id == "freeze-ordinal-outside-layout"
        replace["freeze_selection"] =
            Vector{UInt8}(codeunits("{\"frozen_cohort_ordinals\":[\"99999\"]}"))
    else
        backend = :reactant
    end
    request, sources, _ =
        train_step_golden_request(golden, "2a", "bf16"; replace, extra_inputs, backend)

    # When: the ordinary file path admits and runs the request
    run = mktempdir(directory -> train_step_run(request, sources, directory; environment))

    # Then: only the report is published, with the classified failure and no update evidence
    report = train_step_members(train_step_json(run.published["report.json"]))
    @test run.exit_code == expected_code && collect(keys(run.published)) == ["report.json"]
    error = train_step_members(report["error"])
    @test error["reason_code"] == reason && occursin(fragment, error["message"])
    @test train_step_members(report["provenance"])["update_evidence"] === nothing
end
