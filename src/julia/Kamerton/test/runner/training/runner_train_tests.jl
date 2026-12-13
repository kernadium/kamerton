
@testset "Should compose ordinary train when [$roster_id/$mode] repeats two authenticated batches" for (
    roster_id,
    mode,
) in (
    ("2a", "bf16"),
    ("3", "fp32"),
)
    # Given: the same starting state, batches and fixed freeze selection executed as separate steps.
    golden = train_step_golden_cell(roster_id, mode)
    configuration = apply_configuration(golden, roster_id, mode)
    first = adoption_train_step(golden, roster_id, mode)
    second = apply_execute(
        "train-step",
        configuration,
        continuation_inputs(golden, first),
        TRAIN_STEP_OUTPUTS,
    )

    # When: one train step, two train steps, and the same two with physically reversed role order run.
    # Then: step composition, role-order repeat and continued producer authority remain separate.
    single =
        apply_execute("train", configuration, train_inputs(golden; count = 1), APPLY_NEXT)
    pair = apply_execute("train", configuration, train_inputs(golden), APPLY_NEXT)
    reordered =
        apply_execute("train", configuration, reverse(train_inputs(golden)), APPLY_NEXT)

    @testset "Should equal isolated step composition when train executes the same authenticated batches" begin
        # Given: separate steps and ordered or role-reordered ordinary train runs.
        # When: final artifacts and inline provenance are inspected.
        # Then: composition binds the actual losses and generations.
        @test first.exit_code ==
              second.exit_code ==
              single.exit_code ==
              pair.exit_code ==
              reordered.exit_code ==
              0
        for (role, identity) in APPLY_NEXT
            file = apply_file(role, identity)
            @test single.published[file] == first.published[file]
            @test pair.published[file] ==
                  second.published[file] ==
                  reordered.published[file]
        end
        @test sort(collect(keys(pair.published))) == sort(
            [apply_file(role, identity) for (role, identity) in APPLY_NEXT] ∪ ["report.json"],
        )
        @test train_update_side(pair, "before")["update_count"] == "0"
        @test train_update_side(pair, "after")["update_count"] == "2"
        steps = train_provenance(pair)["train_steps"]
        @test length(steps) == 2
        for (index, expected) in enumerate((first, second))
            row = train_step_members(steps[index])
            ordinal = lpad(string(index - 1), 8, '0')
            @test row["step_ordinal"] == ordinal
            @test row["incoming_parameter_generation_id"] ==
                  train_update_side(expected, "before")["parameter_generation_id"]
            @test row["outgoing_parameter_generation_id"] ==
                  train_update_side(expected, "after")["parameter_generation_id"]
            loss = only(
                reinterpret(
                    Float32,
                    train_step_payload(
                        train_step_records(
                            expected.published["backward_output.tensorpack"],
                        )["loss"],
                    ),
                ),
            )
            @test row["loss"] == Float64(loss)
            for role in ("input", "target")
                identity = train_step_members(row["$(role)_artifact_identity"])
                @test identity["name"] == "step_$(ordinal)_$role"
                @test identity["sha256"] == train_step_sha(golden["logical_$role"])
            end
        end
    end
    @testset "Should continue the final train generation when later graph consumers adopt its report" begin
        # Given: the final train report as producer authority, not a byte-fingerprint substitute.
        # When: backward and another train/step adopt it.
        backward = adoption_backward(
            golden,
            configuration,
            pair.published["next_parameters.tensorpack"];
            producer = pair,
        )
        third = apply_execute(
            "train-step",
            configuration,
            continuation_inputs(golden, pair),
            TRAIN_STEP_OUTPUTS,
        )
        continued = apply_execute(
            "train",
            configuration,
            train_inputs(golden; count = 1, producer = pair),
            APPLY_NEXT,
        )
        # Then: the exact final generation is adopted and the continuation matches another ordinary step.
        @test backward.exit_code == third.exit_code == continued.exit_code == 0
        @test adoption_snapshot(backward.published["report.json"])["parameter_generation_id"] ==
              train_update_side(pair, "after")["parameter_generation_id"]
        for (role, identity) in APPLY_NEXT
            @test continued.published[apply_file(role, identity)] ==
                  third.published[apply_file(role, identity)]
        end
    end
end

@testset "Should preserve explicit reset lineage when ordinary train starts from a reset producer" begin
    # Given: a real first update followed by an explicit batchless reset.
    golden = train_step_golden_cell("3", "bf16")
    configuration = apply_configuration(golden, "3", "bf16")
    first = adoption_train_step(golden, "3", "bf16")
    reset = reset_run(golden, reset_configuration(configuration), first)
    history = reset.published["neuron_reset_event.json"]
    step = apply_execute(
        "train-step",
        configuration,
        continuation_inputs(golden, reset; history),
        TRAIN_STEP_OUTPUTS,
    )
    # When: train consumes that same state and historical event once.
    observed = apply_execute(
        "train",
        configuration,
        train_inputs(golden; count = 1, producer = reset, history),
        APPLY_NEXT,
    )
    # Then: final bytes match without another reset; later reset can adopt the train producer.
    @test first.exit_code == reset.exit_code == step.exit_code == observed.exit_code == 0
    for (role, identity) in APPLY_NEXT
        @test observed.published[apply_file(role, identity)] ==
              step.published[apply_file(role, identity)]
    end
    again = reset_run(
        golden,
        reset_configuration(configuration),
        observed;
        extra = (("last_reset_event", APPLY_JSON, history),),
    )
    @test again.exit_code == 0
    @test train_update_side(observed, "after")["update_count"] == "2"
end

@testset "Should keep private steps unpublished when a later train batch fails" begin
    # Given: an authentic two-step request with a nonfinite value only in its second input.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    record = only(values(train_step_records(golden["logical_input"])))
    payload = train_step_payload(record)
    payload[1:4] = collect(reinterpret(UInt8, Float32[NaN32]))
    corrupted = write_tensor_pack((
        TensorRecord(
            name = record.name,
            dtype = record.dtype,
            shape = record.shape,
            payload = payload,
        ),
    ))
    inputs = Tuple(
        (name, identity, name == "step_00000001_input" ? corrupted : bytes) for
        (name, identity, bytes) in train_inputs(golden)
    )
    # When: step zero succeeds privately and step one observes the nonfinite input.
    observed = apply_execute("train", configuration, inputs, APPLY_NEXT)
    # Then: only the failure report exists, with neither partial update evidence nor inline steps.
    @test observed.exit_code == 3 && collect(keys(observed.published)) == ["report.json"]
    @test isempty(train_provenance(observed)["train_steps"])
    @test train_provenance(observed)["update_evidence"] === nothing
end
