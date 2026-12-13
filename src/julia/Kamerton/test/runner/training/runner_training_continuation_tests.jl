
@testset "Should continue a host train-step when [$roster_id/$mode/reset=$after_reset] supplies authentic state lineage" for (
    roster_id,
    mode,
    after_reset,
) in (
    ("2a", "bf16", false),
    ("2a", "bf16", true),
    ("3", "fp32", false),
    ("3", "fp32", true),
)
    # Given: a real update or reset producer, with an independently composed backward/apply oracle.
    golden = train_step_golden_cell(roster_id, mode)
    configuration = apply_configuration(golden, roster_id, mode)
    first = adoption_train_step(golden, roster_id, mode)
    producer =
        after_reset ? reset_run(golden, reset_configuration(configuration), first) : first
    history = after_reset ? producer.published["neuron_reset_event.json"] : nothing
    extra = history === nothing ? () : (("last_reset_event", APPLY_JSON, history),)
    backward = adoption_backward(
        golden,
        configuration,
        producer.published["next_parameters.tensorpack"];
        producer,
        extra,
    )
    oracle = adoption_apply(
        golden,
        configuration,
        producer,
        backward;
        apply_id = "apply01",
        event = history,
    )

    # When: train-step consumes that same state and historical event without replaying the reset.
    observed = apply_execute(
        "train-step",
        configuration,
        continuation_inputs(golden, producer; history),
        TRAIN_STEP_OUTPUTS,
    )

    # Then: its four next-state bytes and incoming backward outputs match independent composition.
    @test first.exit_code ==
          producer.exit_code ==
          backward.exit_code ==
          oracle.exit_code ==
          observed.exit_code ==
          0
    for (role, identity) in APPLY_NEXT
        file = apply_file(role, identity)
        @test observed.published[file] == oracle.published[file]
    end
    @test observed.published["backward_output.tensorpack"] ==
          backward.published["backward_output.tensorpack"]
    @test observed.published["gradient_snapshot.tensorpack"] ==
          backward.published["gradient_snapshot.tensorpack"]
    @test length(observed.published) == 8
    provenance =
        train_step_members(adoption_report(observed.published["report.json"])["provenance"])
    descriptor =
        train_step_members(train_step_json(producer.published["next_optimizer_state.json"]))
    @test provenance["source_state_configuration_sha256"] ==
          descriptor["configuration_sha256"]
    if after_reset
        missing = apply_execute(
            "train-step",
            configuration,
            continuation_inputs(golden, producer),
            TRAIN_STEP_OUTPUTS,
        )
        @test missing.exit_code == 2 && collect(keys(missing.published)) == ["report.json"]
    end
end

@testset "Should reject unauthenticated continuation when a host training state has a malformed join" begin
    # Given: one real first update and its state/report, reused for independent request mutations.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    producer = adoption_train_step(golden, "2a", "bf16")
    # When: the ordinary training step publishes its actual next generation
    # Then: reject unauthenticated continuation when a host training state has a malformed join
    @test producer.exit_code == 0
    for (case_id, expected_code, replacement, report) in (
        ("missing-report", 2, Dict{String,Vector{UInt8}}(), false),
        (
            "noncanonical-report",
            4,
            Dict(
                "parameter_state_report" =>
                    vcat(producer.published["report.json"], UInt8[0x20]),
            ),
            true,
        ),
        (
            "unrelated-parameters",
            2,
            Dict("parameters" => golden["apply01_starting_parameters"]),
            true,
        ),
        (
            "foreign-lineage",
            2,
            Dict(
                "initialization_record" =>
                    train_step_golden_cell("2b", "bf16")["initialization_record"],
            ),
            true,
        ),
        (
            "generation-disagreement",
            2,
            Dict(
                "parameter_state_report" => adoption_rewrite_member(
                    producer.published["report.json"],
                    ("provenance", "update_evidence", "after", "parameter_generation_id"),
                    "ab"^32,
                ),
            ),
            true,
        ),
    )
        @testset "Should refuse continuation [$case_id] when its authority does not bind the state" begin
            # Given: one independently mutated input in an otherwise valid continuation request.
            inputs = continuation_inputs(golden, producer; replace = replacement, report)
            # When: the ordinary runner authenticates and attempts the continuation.
            observed =
                apply_execute("train-step", configuration, inputs, TRAIN_STEP_OUTPUTS)
            # Then: no next-state artifact or successful update evidence escapes.
            @test observed.exit_code == expected_code &&
                  collect(keys(observed.published)) == ["report.json"]
            provenance = train_step_members(
                adoption_report(observed.published["report.json"])["provenance"],
            )
            @test provenance["update_evidence"] === nothing &&
                  isempty(provenance["train_steps"])
        end
    end
end
