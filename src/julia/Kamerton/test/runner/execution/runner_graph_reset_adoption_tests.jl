@testset "Should classify malformed reset history when graph consumers authenticate its report digest" begin
    # Given: a real reset producer and an event with a malformed decimal that is rebound into its report.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    step = adoption_train_step(golden, "2a", "bf16")
    reset = reset_run(golden, reset_configuration(configuration), step)
    original = reset.published["neuron_reset_event.json"]
    event_document = Kamerton._parse_json(original)
    selected = first(train_step_members(event_document)["selected_slices"])
    index = findfirst(pair -> pair.first == "block_number", selected.members)
    selected.members[index] = "block_number" => "18446744073709551616"
    malformed = Vector{UInt8}(Kamerton._canonical_json(event_document))
    # When: the reset consumer joins its producer-bound generation
    # Then: classify malformed reset history when graph consumers authenticate its report digest
    @test malformed != original
    document = Kamerton._parse_json(reset.published["report.json"])
    outputs = train_step_members(document)["outputs"]
    event_reference = only(
        item for
        item in outputs if train_step_members(item)["name"] == "neuron_reset_event"
    )
    for (name, value) in
        (("sha256", train_step_sha(malformed)), ("byte_count", string(length(malformed))))
        index = findfirst(pair -> pair.first == name, event_reference.members)
        event_reference.members[index] = name => value
    end
    report = Vector{UInt8}(Kamerton._canonical_json(document))
    inputs = (
        apply_graph_inputs(
            golden;
            parameters = reset.published["next_parameters.tensorpack"],
        )...,
        ("parameter_state_report", APPLY_JSON, report),
        ("last_reset_event", APPLY_JSON, malformed),
    )
    for (verb, outputs) in (
        ("forward", (("output", TRAIN_STEP_PACK), ("loss", TRAIN_STEP_PACK))),
        ("backward", ADOPTION_BACKWARD),
    )
        @testset "Should commit artifact refusal when [$verb] reaches malformed reset decoding" begin
            # Given: matching producer-event digest and byte count, so the actual decoder is reached.
            @test train_step_members(event_reference)["sha256"] == train_step_sha(malformed)
            @test train_step_members(event_reference)["byte_count"] ==
                  string(length(malformed))
            # When: the ordinary request consumes the report and history through the real writer.
            observed = apply_execute(verb, configuration, inputs, outputs)
            # Then: exact persisted-state decoding errors become structured exit four, never raw exceptions.
            failure = train_step_members(
                adoption_report(observed.published["report.json"])["error"],
            )
            @test observed.exit_code == 4
            @test failure["reason_code"] == "invalid_$(verb)_artifact"
            @test occursin("contains a malformed selected slice", failure["message"])
            @test collect(keys(observed.published)) == ["report.json"]
        end
    end
end
