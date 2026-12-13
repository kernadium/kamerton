@testset "Should apply cache-backward gradients as the same isolated optimizer step [$numeric_mode] when a producer-bound reverse snapshot is applied" for numeric_mode in
                                                                                                                                                           (
    "fp32",
    "bf16",
)
    # Given: the retained training cell and authenticated producer inputs.
    golden = train_step_golden_cell("1-adv", numeric_mode)
    configuration = apply_configuration(golden, "1-adv", numeric_mode)
    graph_inputs = apply_graph_inputs(golden)
    retained = apply_execute(
        "forward",
        configuration,
        graph_inputs,
        (
            ("output", TRAIN_STEP_PACK),
            ("loss", TRAIN_STEP_PACK),
            ("activation_cache", TRAIN_STEP_PACK),
        ),
    )
    # When: ordinary apply consumes the producer-bound snapshot
    # Then: apply cache-backward gradients as the same isolated optimizer step [$numeric_mode]
    @test retained.exit_code == 0
    if retained.exit_code == 0
        dumped = apply_execute(
            "dump-activations",
            reset_configuration(configuration),
            (
                (
                    "activation_cache",
                    TRAIN_STEP_PACK,
                    retained.published["activation_cache.tensorpack"],
                ),
                ("activation_cache_report", APPLY_JSON, retained.published["report.json"]),
            ),
            (("activation_cache", TRAIN_STEP_PACK),),
        )
        @test dumped.exit_code == 0
        @test dumped.published["activation_cache.tensorpack"] ==
              retained.published["activation_cache.tensorpack"]
        inputs = (
            ("parameters", TRAIN_STEP_PACK, golden["apply01_starting_parameters"]),
            ("target", TRAIN_STEP_PACK, golden["logical_target"]),
            (
                "activation_cache",
                TRAIN_STEP_PACK,
                dumped.published["activation_cache.tensorpack"],
            ),
            ("activation_cache_report", APPLY_JSON, retained.published["report.json"]),
        )
        cached =
            apply_execute("backward-from-cache", configuration, inputs, ADOPTION_BACKWARD)
        ordinary = apply_backward(golden, configuration)
        @test cached.exit_code == ordinary.exit_code == 0
        if cached.exit_code == 0
            @test cached.published["gradient_snapshot.tensorpack"] ==
                  ordinary.published["gradient_snapshot.tensorpack"]
            candidate = apply_execute(
                "apply-optimizer",
                configuration,
                apply_inputs(golden, cached),
                APPLY_NEXT,
            )
            expected = apply_execute(
                "apply-optimizer",
                configuration,
                apply_inputs(golden, ordinary),
                APPLY_NEXT,
            )
            @test candidate.exit_code == expected.exit_code == 0
            for (name, identity) in APPLY_NEXT
                @test candidate.published[apply_file(name, identity)] ==
                      expected.published[apply_file(name, identity)]
            end
        end
    end
end

# Ordinary apply-optimizer on the host route (PROTOCOL-001, NAMESPACE-001) over the golden
# training cells. The verb consumes only producer-bound gradients: the snapshot and the successful report
# of this engine's backward or train-step, so golden gradients, which no producer report binds, never
# enter it (the golden-gradient judgment of every apply is the native test in runner_train_step_golden_tests.jl).
# Exact where measured exact: all four next artifacts equal the train-step over the same
# starting artifacts in every cell (PROTOCOL-001 composition_case), the next state is the engine optimizer over the
# consumed snapshot, and every next ledger is golden. Stored reference gradients need not
# equal BLAS graph stores; if they do, exact OPT-STATE-001 composition still applies.
# Helpers: runner_training_golden_support.jl.

@testset "Should publish the train-step's next state when apply-optimizer consumes a backward snapshot [$roster_id/$numeric_mode]" for (
        roster_id,
        numeric_mode,
    ) in TRAIN_STEP_CELLS
    # Given: the golden first apply's initial state and this engine's backward over the same parameters
    golden = train_step_golden_cell(roster_id, numeric_mode)
    configuration = apply_configuration(golden, roster_id, numeric_mode)
    backward = apply_backward(golden, configuration)
    inputs = apply_inputs(golden, backward)

    # When: apply-optimizer consumes the producer-bound snapshot twice, and train-step runs once
    # Then: publication, optimizer composition and stamped comparison have separate controls.
    first, second = apply_execute("apply-optimizer", configuration, inputs, APPLY_NEXT),
    apply_execute("apply-optimizer", configuration, inputs, APPLY_NEXT)
    request, sources, _ = train_step_golden_request(golden, roster_id, numeric_mode)
    train = mktempdir(directory -> train_step_run(request, sources, directory))

    report = train_step_members(train_step_json(first.published["report.json"]))
    provenance = train_step_members(report["provenance"])
    starting =
        train_step_members(train_step_json(golden["apply01_starting_optimizer_state"]))
    evidence = train_step_members(provenance["update_evidence"])
    before, after =
        train_step_members(evidence["before"]), train_step_members(evidence["after"])
    @testset "Should publish repeatable next artifacts when the same snapshot is applied" begin
        # Given: two isolated applies and the same starting transaction.
        # When: publication bytes and declared output order are inspected.
        # Then: exactly the requested artifacts repeat.
        @test backward.exit_code == 0 && first.exit_code == 0 && train.exit_code == 0
        @test sort(collect(keys(first.published))) == sort([
            [apply_file(name, identity) for (name, identity) in APPLY_NEXT]...,
            "report.json",
        ])
        @test first.published == second.published
        @test [train_step_members(output)["name"] for output in report["outputs"]] == [name for (name, _) in APPLY_NEXT]
    end
    @testset "Should bind the update evidence when a producer-bound snapshot is applied" begin
        # Given: the starting descriptor and successful report's transaction evidence.
        # When: before/after bindings are compared with actual input and output identities.
        # Then: the report binds one update without publishing a new reverse snapshot.
        @test isempty(provenance["snapshots"]) &&
              isempty(provenance["train_steps"]) &&
              provenance["selftest"] === nothing
        @test provenance["source_state_configuration_sha256"] ==
              starting["configuration_sha256"]
        references = Dict(
            name => sha for (name, _, sha) in (
                (name, identity, train_step_sha(bytes)) for
                (name, identity, bytes) in inputs
            )
        )
        for role in (
            "parameters",
            "optimizer_state_tensorpack",
            "optimizer_state",
            "neuron_reset_ledger",
        )
            @test train_step_members(before[role])["sha256"] == references[role] &&
                  train_step_members(before[role])["name"] == role
            side = train_step_members(after[role])
            @test side["name"] == "next_$role" &&
                  side["sha256"] == train_step_sha(
                first.published[apply_file(
                    "next_$role",
                    role in ("parameters", "optimizer_state_tensorpack") ? TRAIN_STEP_PACK :
                    TRAIN_STEP_STATE,
                )],
            )
        end
        @test before["parameter_generation_id"] == starting["parameter_generation_id"]
        @test (before["update_count"], after["update_count"]) == ("0", "1")
        @test train_step_members(evidence["freeze_selection_artifact_identity"])["sha256"] ==
              references["freeze_selection"]
        descriptor = train_step_members(
            train_step_json(first.published["next_optimizer_state.json"]),
        )
        @test descriptor["parameter_generation_id"] == after["parameter_generation_id"]
    end
    @testset "Should equal train-step composition when both consume the same starting artifacts" begin
        # Given: the ordinary train-step and isolated apply over the same producer stores.
        # When: all four next artifacts are compared.
        # Then: protocol composition includes the concrete generation identity.
        for (name, identity) in APPLY_NEXT
            @test first.published[apply_file(name, identity)] ==
                  train.published[apply_file(name, identity)]
        end
    end
    @testset "Should match the independent optimizer when actual producer gradients are applied" begin
        # Given: the actual producer snapshot, not substituted reference gradients.
        # When: the independent host optimizer computes its candidate.
        # Then: OPT-STATE-001 stores and the neuron reset ledger match exactly.
        oracle = train_step_update_oracle(
            configuration,
            golden,
            backward.published["gradient_snapshot.tensorpack"],
        )
        @test first.published["next_parameters.tensorpack"] == oracle.parameters
        @test first.published["next_optimizer_state_tensorpack.tensorpack"] == oracle.state
        @test first.published["next_neuron_reset_ledger.json"] ==
              golden["apply01_next_neuron_reset_ledger"]
    end
    if backward.published["gradient_snapshot.tensorpack"] ==
       golden["apply01_expected_gradient_snapshot"]
        @testset "Should reproduce the saved optimizer outputs when the same gradient bytes are applied again" begin
            # Given: the producer actually returned the reference gradient, not merely one within tolerance.
            # When: apply-optimizer consumes its authenticated bytes.
            # Then: parameters and state must also have the reference bytes. The preceding
            # checks always verify the update for the actual gradient; the saved-gradient
            # cases run unconditionally in runner_train_step_golden_tests.jl.
            @test first.published["next_parameters.tensorpack"] ==
                  golden["apply01_next_parameters"]
            @test first.published["next_optimizer_state_tensorpack.tensorpack"] ==
                  golden["apply01_next_optimizer_state_tensorpack"]
        end
    end
end

@testset "Should replay a train-step's update when apply-optimizer consumes that train-step's snapshot" begin
    # Given: golden cell 3 in bf16 (hybrid q8) and one train-step over its initial state
    golden = train_step_golden_cell("3", "bf16")
    request, sources, configuration = train_step_golden_request(golden, "3", "bf16")
    train = mktempdir(directory -> train_step_run(request, sources, directory))

    # When: apply-optimizer consumes the train-step's own gradient snapshot and report
    applied = apply_execute(
        "apply-optimizer",
        configuration,
        apply_inputs(golden, train),
        APPLY_NEXT,
    )

    # Then: the same transaction publishes the same four next artifacts
    @test train.exit_code == 0 && applied.exit_code == 0
    for (name, identity) in APPLY_NEXT
        @test applied.published[apply_file(name, identity)] ==
              train.published[apply_file(name, identity)]
    end
end

@testset "Should update under the supplied freeze selection when apply-optimizer freezes a cohort" begin
    # Given: golden cell 2a in bf16, its backward producer, and cohort 531 frozen (the golden apply02 ordinal)
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    backward = apply_backward(golden, configuration)
    freeze = Vector{UInt8}(codeunits("{\"frozen_cohort_ordinals\":[\"531\"]}"))

    # When: apply-optimizer and train-step run the same step under that selection, and apply-optimizer without it
    frozen = apply_execute(
        "apply-optimizer",
        configuration,
        apply_inputs(golden, backward; replace = Dict("freeze_selection" => freeze)),
        APPLY_NEXT,
    )
    active = apply_execute(
        "apply-optimizer",
        configuration,
        apply_inputs(golden, backward),
        APPLY_NEXT,
    )
    request, sources, _ = train_step_golden_request(
        golden,
        "2a",
        "bf16";
        replace = Dict("freeze_selection" => freeze),
    )
    train = mktempdir(directory -> train_step_run(request, sources, directory))

    # Then: both routes publish the same frozen update, which differs from the unfrozen one
    @test frozen.exit_code == 0 && active.exit_code == 0 && train.exit_code == 0
    for (name, identity) in APPLY_NEXT
        @test frozen.published[apply_file(name, identity)] ==
              train.published[apply_file(name, identity)]
    end
    @test frozen.published["next_parameters.tensorpack"] !=
          active.published["next_parameters.tensorpack"]
end

@testset "Should keep every parameter bit but refuse graph-only gradients over them when an all-frozen apply advances the state" begin
    # Given: golden cell 2a in bf16, its backward producer, and every cohort frozen
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    backward = apply_backward(golden, configuration)
    count = Kamerton._optimizer_cohort_count(configuration.model_configuration)
    freeze = Vector{UInt8}(
        codeunits(
            "{\"frozen_cohort_ordinals\":[" *
            join(("\"$ordinal\"" for ordinal = 0:(count-1)), ",") *
            "]}",
        ),
    )

    # When: the all-frozen update runs, and a graph-only backward over its unchanged parameters feeds the next apply
    # Then: frozen store preservation and producer-generation refusal are checked separately.
    frozen = apply_execute(
        "apply-optimizer",
        configuration,
        apply_inputs(golden, backward; replace = Dict("freeze_selection" => freeze)),
        APPLY_NEXT,
    )
    request, sources, _ = train_step_golden_request(
        golden,
        "2a",
        "bf16";
        replace = Dict("freeze_selection" => freeze),
    )
    train = mktempdir(directory -> train_step_run(request, sources, directory))
    published_next(name) = frozen.published[name]
    again = apply_backward(
        golden,
        configuration;
        parameters = published_next("next_parameters.tensorpack"),
    )
    later = Dict(
        "parameters" => published_next("next_parameters.tensorpack"),
        "optimizer_state" => published_next("next_optimizer_state.json"),
        "optimizer_state_tensorpack" =>
            published_next("next_optimizer_state_tensorpack.tensorpack"),
        "neuron_reset_ledger" => published_next("next_neuron_reset_ledger.json"),
    )
    refused = apply_execute(
        "apply-optimizer",
        configuration,
        apply_inputs(golden, again; replace = later),
        APPLY_NEXT,
    )

    @testset "Should advance transaction identity when an all-frozen update keeps every parameter bit" begin
        # Given: isolated apply and train-step under the same all-frozen selection.
        # When: parameter bytes and transaction evidence are inspected.
        # Then: numerical bytes remain unchanged while the update count and generation advance.
        @test frozen.exit_code == 0 && train.exit_code == 0
        @test published_next("next_parameters.tensorpack") ==
              golden["apply01_starting_parameters"]
        for (name, identity) in APPLY_NEXT
            @test frozen.published[apply_file(name, identity)] ==
                  train.published[apply_file(name, identity)]
        end
        evidence = train_step_members(
            train_step_members(train_step_json(published_next("report.json")))["provenance"],
        )["update_evidence"]
        before, after = train_step_members(train_step_members(evidence)["before"]),
        train_step_members(train_step_members(evidence)["after"])
        @test (before["update_count"], after["update_count"]) == ("0", "1")
        @test after["parameter_generation_id"] != before["parameter_generation_id"]
    end
    @testset "Should refuse graph-only generation substitution when unchanged bytes have later authority" begin
        # Given: a bare reverse capture over byte-identical but later-generation parameters.
        # When: that capture is supplied to the later optimizer state.
        # Then: PROTOCOL-001 graph-consumer authority is not replaced by byte equality.
        refusal = train_step_members(
            train_step_members(train_step_json(refused.published["report.json"]))["error"],
        )
        @test again.exit_code == 0 &&
              refused.exit_code == 2 &&
              collect(keys(refused.published)) == ["report.json"]
        @test refusal["reason_code"] == "invalid_apply_optimizer_value"
    end
end

@testset "Should reproduce the in-process apply-optimizer bytes when a fresh host process answers" begin
    # Given: golden cell 2a in bf16, its backward producer, and the apply-optimizer request files
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    request, sources = apply_request(
        "apply-optimizer",
        configuration,
        apply_inputs(golden, apply_backward(golden, configuration)),
        APPLY_NEXT,
    )
    # When: the executable adapter runs the same files in a fresh process
    result = run_fresh_host_runner_case("apply-optimizer", request, sources, train_step_run)

    # Then: no prose on either stream, and every published byte equals the in-process run
    @test result.expected.exit_code == 0 && result.process.exit_code == 0
    @test isempty(result.process.stdout) && isempty(result.process.stderr)
    @test result.actual == result.expected.published
end

include("runner_apply_optimizer_admission_tests.jl")
