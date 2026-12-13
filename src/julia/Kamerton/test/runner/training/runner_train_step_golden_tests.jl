# Ordinary train-step on the host route over the golden training cells
# (1-adv, 2a, 2b: AdamW32; 3: hybrid q8; bf16 and fp32), first apply only: its starting state is
# the golden initial training state, which PROTOCOL-001 lets a state consumer take without a
# producer report. Stamped comparisons judge bf16 output/reverse stores, not scalar-order bits.
# Exact protocol controls retain every next ledger and all four
# next artifacts of the engine optimizer over every golden apply's own gradients. Elsewhere the fp32
# accumulation differences NUMERICS-001 permits reach the fp32 gradient records, and distances to
# the golden objects are printed as evidence only. Helpers: runner_training_golden_support.jl.

@testset "Should exercise the ordinary golden step when golden cell [$roster_id/$numeric_mode] trains once from its initial state" for (
        roster_id,
        numeric_mode,
    ) in TRAIN_STEP_CELLS
    # Given: the golden first apply, whose starting state is the golden initial training state
    golden = train_step_golden_cell(roster_id, numeric_mode)
    request, sources, configuration =
        train_step_golden_request(golden, roster_id, numeric_mode)

    # When: the ordinary file path runs the step twice
    # Then: publication, own repetition and stamped store comparisons have independent controls.
    first, second = mktempdir() do first_directory
        mktempdir(
            second_directory -> (
                train_step_run(request, sources, first_directory),
                train_step_run(request, sources, second_directory),
            ),
        )
    end

    published(name) = first.published[name]
    report = train_step_members(train_step_json(published("report.json")))
    provenance = train_step_members(report["provenance"])
    starting_descriptor =
        train_step_members(train_step_json(golden["apply01_starting_optimizer_state"]))
    evidence = train_step_members(provenance["update_evidence"])
    before, after =
        train_step_members(evidence["before"]), train_step_members(evidence["after"])

    @testset "Should repeat all published artifacts when the same ordinary step runs twice [$roster_id/$numeric_mode]" begin
        # Given: two fresh runs of the same authenticated initial state.
        # When: the ordinary file path completes in both directories.
        # Then: each run publishes the full closure with identical bytes.
        # Seven outputs and the report remain byte-identical across runs.
        @test first.exit_code == 0
        @test sort(collect(keys(first.published))) == sort([
            "backward_output.tensorpack",
            "gradient_snapshot.tensorpack",
            "next_optimizer_state.json",
            "next_optimizer_state_tensorpack.tensorpack",
            "next_parameters.tensorpack",
            "next_neuron_reset_ledger.json",
            "output.tensorpack",
            "report.json",
        ])
        @test first.published == second.published
    end

    @testset "Should bind update evidence when the ordinary step publishes provenance [$roster_id/$numeric_mode]" begin
        # Given: the request inputs and completed report.
        # When: the consumer reads the published provenance.
        # Then: before and after identities bind the same actual transition.
        @test isempty(provenance["train_steps"]) && provenance["selftest"] === nothing
        @test provenance["source_state_configuration_sha256"] ==
              starting_descriptor["configuration_sha256"]
        snapshot = train_step_members(only(provenance["snapshots"]))
        @test train_step_members(snapshot["snapshot_identity"])["producer_verb"] ==
              "train-step"
        @test snapshot["parameter_generation_id"] ==
              starting_descriptor["parameter_generation_id"]
        references = Dict(input.name => input for input in request.inputs)
        identity(reference) = Dict(
            "name" => reference.name,
            "contract_id" => reference.contract_id,
            "media_type" => reference.media_type,
            "byte_count" => string(reference.byte_count),
            "sha256" => reference.sha256,
        )
        for role in (
            "parameters",
            "optimizer_state_tensorpack",
            "optimizer_state",
            "neuron_reset_ledger",
        )
            @test train_step_members(before[role]) == identity(references[role])
        end
        @test before["update_count"] == "0" && after["update_count"] == "1"
        @test before["parameter_generation_id"] ==
              starting_descriptor["parameter_generation_id"]
        @test after["parameter_generation_id"] != before["parameter_generation_id"]
        @test train_step_members(evidence["freeze_selection_artifact_identity"]) ==
              identity(references["freeze_selection"])
        @test [train_step_members(output)["name"] for output in report["outputs"]] == [name for (name, _) in TRAIN_STEP_OUTPUTS]
        outputs = Dict(
            train_step_members(output)["name"] => train_step_members(output) for
            output in report["outputs"]
        )
        for (role, name) in (
            ("parameters", "next_parameters"),
            ("optimizer_state_tensorpack", "next_optimizer_state_tensorpack"),
            ("optimizer_state", "next_optimizer_state"),
            ("neuron_reset_ledger", "next_neuron_reset_ledger"),
        )
            side = train_step_members(after[role])
            @test side["sha256"] == outputs[name]["sha256"] && side["name"] == name
        end
    end

    @testset "Should preserve compatibility fields when the step publishes next state [$roster_id/$numeric_mode]" begin
        # Given: the authenticated golden descriptor and actual next state.
        # When: the next descriptor and ledger are read.
        # Then: only the engine-derived generation and configuration digest may differ.
        descriptor =
            train_step_members(train_step_json(published("next_optimizer_state.json")))
        golden_descriptor = train_step_members(
            train_step_json(golden["apply01_composed_next_optimizer_state"]),
        )
        @test descriptor["configuration_sha256"] ==
              configuration_sha256(Kamerton._runner_bytes(request.configuration_json))
        @test descriptor["parameter_generation_id"] == after["parameter_generation_id"]
        for field in (
            "contract_id",
            "optimizer_state_compatibility",
            "optimizer_state_compatibility_sha256",
            "optimizer_variant",
            "neuron_reset_generation_ledger",
        )
            @test Kamerton._canonical_json(descriptor[field]) ==
                  Kamerton._canonical_json(golden_descriptor[field])
        end
        @test train_step_members(descriptor["state_tensorpack"])["sha256"] ==
              train_step_sha(published("next_optimizer_state_tensorpack.tensorpack"))
        @test published("next_neuron_reset_ledger.json") ==
              golden["apply01_next_neuron_reset_ledger"]
    end

    @testset "Should compose the optimizer when the step publishes its own gradients [$roster_id/$numeric_mode]" begin
        # Given: the completed gradient snapshot.
        # When: the existing independent optimizer oracle consumes those gradients.
        # Then: next parameters and state equal that oracle exactly.
        oracle = train_step_update_oracle(
            configuration,
            golden,
            published("gradient_snapshot.tensorpack"),
        )
        @test published("next_parameters.tensorpack") == oracle.parameters
        @test published("next_optimizer_state_tensorpack.tensorpack") == oracle.state
    end

    composed_forward = train_step_records(golden["apply01_composed_forward"])
    composed_backward = train_step_records(golden["apply01_composed_backward"])
    site = haskey(composed_forward, "prediction") ? "prediction" : "logits"
    output = train_step_records(published("output.tensorpack"))["output"]
    backward = train_step_records(published("backward_output.tensorpack"))
    gradients = train_step_records(published("gradient_snapshot.tensorpack"))
    if numeric_mode == "bf16"
        @testset "Should use the stamped judge when mandatory bf16 stores are published [$roster_id/$numeric_mode]" begin
            # Given: actual forward and reverse stores plus the original stamp.
            # When: the canonical comparator evaluates the stores.
            # Then: every selected store passes or reports an identified missing control.
            forward_judgment = calibrated_published_graph_judgment(
                roster_id,
                "apply01",
                "forward",
                Dict("output_projection" => output),
            )
            reverse_stores = Kamerton._runner_selftest_graph_store_records(
                merge(backward, gradients),
                "canonical_backward_v1",
            )
            backward_judgment = calibrated_published_graph_judgment(
                roster_id,
                "apply01",
                "backward",
                reverse_stores,
            )
            assert_calibrated_comparison_pass(forward_judgment)
            assert_calibrated_comparison_pass(backward_judgment)
            println(
                "GOLDEN_TRAIN_COMPARISON $roster_id/bf16 ",
                (forward = forward_judgment, backward = backward_judgment),
            )
        end
    end

    label = "$roster_id/$numeric_mode"
    train_step_evidence(
        "$label output",
        Dict(site => output),
        Dict(site => composed_forward[site]),
    )
    train_step_evidence("$label backward", merge(backward, gradients), composed_backward)
    train_step_evidence(
        "$label next_parameters",
        train_step_records(published("next_parameters.tensorpack")),
        train_step_records(golden["apply01_composed_next_parameters"]),
    )
    train_step_evidence(
        "$label next_state",
        train_step_records(published("next_optimizer_state_tensorpack.tensorpack")),
        train_step_records(golden["apply01_composed_next_optimizer_state_tensorpack"]),
    )
end

# Roster 1-adv carries one apply; 2a, 2b and 3 carry four, where apply02
# freezes cohort 531 and apply03 starts from the reset state that reset-neurons produced.
const TRAIN_STEP_APPLIES = Tuple(
    (roster_id, numeric_mode, apply) for (roster_id, numeric_mode) in TRAIN_STEP_CELLS
    for apply in
    (roster_id == "1-adv" ? ("apply01",) : ("apply01", "apply02", "apply03", "apply04"))
)

"""
All four next artifacts of golden apply `apply` from the engine optimizer over that apply's golden gradients,
written under the golden configuration with the golden next generation supplied: the generation is
engine-derived by contract (PROTOCOL-001 phase_identity_projection), so only its value is borrowed, and every
other descriptor field, the payloads and the ledger are the engine's own.
"""
function train_step_golden_next_artifacts(golden, apply)
    bytes = golden["configuration"]
    configuration = validate_configuration(
        parse_configuration(
            bytes;
            expected_byte_count = length(bytes),
            expected_sha256 = configuration_sha256(bytes),
        ),
    )
    model = configuration.model_configuration
    oracle = train_step_update_oracle(
        configuration,
        golden,
        golden["$(apply)_expected_gradient_snapshot"];
        apply,
    )
    generation =
        Kamerton._decode_optimizer_descriptor(golden["$(apply)_next_optimizer_state"]).generation
    parameters = Kamerton._registry_from_state_records(
        model,
        read_tensor_pack(
            oracle.parameters;
            expected_sha256 = train_step_sha(oracle.parameters),
            resource_budget = Kamerton._engine_state_resource_budget(
                plan_parameter_shapes(model),
            ),
        ),
        generation,
    )
    state = oracle.candidate.optimizer_state
    dump = Kamerton.dump_state(
        Kamerton.OptimizerStateBindings(configuration, parameters),
        Kamerton.OptimizerStateAndLedger(
            Kamerton.OptimizerState(
                state.optimizer_variant,
                state.parameter_states,
                state.cohort_ages,
                generation,
                Val(:owned),
            ),
            oracle.ledger,
        ),
    )
    return Dict(
        "next_parameters" => oracle.parameters,
        "next_optimizer_state_tensorpack" => oracle.state,
        "next_optimizer_state" => Kamerton._runner_bytes(dump.descriptor_storage),
        "next_neuron_reset_ledger" =>
            Kamerton._runner_bytes(dump.neuron_reset_generation_ledger_storage),
    )
end

@testset "Should reproduce every golden next artifact when the engine optimizer applies the golden gradients [$roster_id/$numeric_mode $apply]" for (
        roster_id,
        numeric_mode,
        apply,
    ) in TRAIN_STEP_APPLIES
    # Given: the golden starting state, gradient snapshot and freeze selection of one golden apply
    golden = train_step_golden_cell(roster_id, numeric_mode)

    # When: the engine optimizer applies exactly those gradients once
    produced = train_step_golden_next_artifacts(golden, apply)

    # Then: next parameters, state, descriptor and ledger are the golden bytes (AdamW32 and the q8 codec alike)
    for name in (
        "next_parameters",
        "next_optimizer_state_tensorpack",
        "next_optimizer_state",
        "next_neuron_reset_ledger",
    )
        @test produced[name] == golden["$(apply)_$(name)"]
    end
end

@testset "Should update under the supplied freeze selection when a train-step freezes a cohort" begin
    # Given: golden cell 2a in bf16 whose first apply freezes cohort 531, the ordinal the golden apply02 freezes
    golden = train_step_golden_cell("2a", "bf16")
    freeze = Vector{UInt8}(codeunits("{\"frozen_cohort_ordinals\":[\"531\"]}"))
    frozen_request, frozen_sources, configuration = train_step_golden_request(
        golden,
        "2a",
        "bf16";
        replace = Dict("freeze_selection" => freeze),
    )
    request, sources, _ = train_step_golden_request(golden, "2a", "bf16")

    # When: the same first step runs with and without the frozen cohort
    # Then: frozen storage and the unfrozen transition are checked independently.
    frozen =
        mktempdir(directory -> train_step_run(frozen_request, frozen_sources, directory))
    active = mktempdir(directory -> train_step_run(request, sources, directory))

    @testset "Should change only optimizer composition when a cohort is frozen" begin
        # Given: active and frozen steps over the same graph inputs.
        # When: the independent optimizer uses the frozen selection.
        # Then: gradients stay unchanged and exact optimizer stores differ as prescribed.
        @test frozen.exit_code == 0 && active.exit_code == 0
        @test frozen.published["gradient_snapshot.tensorpack"] ==
              active.published["gradient_snapshot.tensorpack"]
        oracle = train_step_update_oracle(
            configuration,
            golden,
            frozen.published["gradient_snapshot.tensorpack"];
            freeze,
        )
        @test frozen.published["next_parameters.tensorpack"] == oracle.parameters
        @test frozen.published["next_optimizer_state_tensorpack.tensorpack"] == oracle.state
        @test frozen.published["next_parameters.tensorpack"] !=
              active.published["next_parameters.tensorpack"]
    end
    @testset "Should bind the supplied selection when the frozen update publishes evidence" begin
        # Given: the exact supplied freeze bytes.
        # When: the update report's selection identity is inspected.
        # Then: its digest and byte count bind those bytes.
        provenance = train_step_members(
            train_step_members(train_step_json(frozen.published["report.json"]))["provenance"],
        )
        identity = train_step_members(
            train_step_members(provenance["update_evidence"])["freeze_selection_artifact_identity"],
        )
        @test identity["sha256"] == train_step_sha(freeze) &&
              identity["byte_count"] == string(length(freeze))
    end
end

@testset "Should reproduce the in-process train-step bytes when a fresh host process answers" begin
    # Given: golden cell 2a in bf16 laid out as request files in a build directory
    golden = train_step_golden_cell("2a", "bf16")
    request, sources, _ = train_step_golden_request(golden, "2a", "bf16")
    # When: the executable adapter runs the same files in a fresh process
    result = run_fresh_host_runner_case(
        "train-step",
        request,
        sources,
        train_step_run;
        env = TRAIN_STEP_SOURCE,
    )

    # Then: no prose on either stream, and every published byte equals the in-process run
    @test result.process.exit_code == 0
    @test isempty(result.process.stdout) && isempty(result.process.stderr)
    @test result.actual == result.expected.published
end

@testset "Should match single-threaded train-step bytes when a fresh host process runs with multiple Julia threads" begin
    # Given: golden cell 2a in bf16 and a fresh host child launched with two Julia threads
    golden = train_step_golden_cell("2a", "bf16")
    request, sources, _ = train_step_golden_request(golden, "2a", "bf16")
    env = (TRAIN_STEP_SOURCE..., "JULIA_NUM_THREADS" => "2")

    # When: the single-threaded in-process runner and multi-threaded fresh process run the same step
    result = run_fresh_host_runner_case("train-step", request, sources, train_step_run; env)

    # Then: the multi-threaded child exits cleanly and publishes byte-identical gradients and state
    @test Threads.nthreads() == 1
    @test result.process.exit_code == 0
    @test isempty(result.process.stdout) && isempty(result.process.stderr)
    @test result.actual["gradient_snapshot.tensorpack"] ==
          result.expected.published["gradient_snapshot.tensorpack"]
    @test result.actual == result.expected.published
end

include("runner_train_step_admission_tests.jl")
