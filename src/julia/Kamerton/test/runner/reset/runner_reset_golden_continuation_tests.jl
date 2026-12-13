@testset "Should reproduce the golden reset state when the engine resets the golden apply-2 state [$roster_id/$numeric_mode]" for (
        roster_id,
        numeric_mode,
    ) in ADOPTION_CELLS
    # Given: the golden apply-2 next state and the golden generator's reset authorities
    golden = train_step_golden_cell(roster_id, numeric_mode)

    # When: the engine resets it at the engine level
    reset = reset_engine_golden(golden)

    # Then: parameters, state and ledger are the golden bytes; the event and descriptor differ only in the
    # engine-derived post generation; the update count is unchanged
    @test write_tensor_pack(
        Kamerton._engine_state_records(reset.candidate.parameter_registry),
    ) == golden["reset_parameters"]
    @test Kamerton._runner_bytes(reset.dump.state_tensorpack_storage) ==
          golden["reset_optimizer_state_tensorpack"]
    @test Kamerton._runner_bytes(reset.dump.neuron_reset_generation_ledger_storage) ==
          golden["reset_neuron_reset_ledger"]
    observed = train_step_members(
        train_step_json(Vector{UInt8}(codeunits(reset.candidate.event_payload))),
    )
    @test reset_differing(observed, reset.event) == ["post_parameter_generation_id"]
    @test reset_differing(
        train_step_members(
            train_step_json(Kamerton._runner_bytes(reset.dump.descriptor_storage)),
        ),
        train_step_members(train_step_json(golden["reset_optimizer_state"])),
    ) == ["parameter_generation_id"]
    @test reset.candidate.state_and_ledger.optimizer_state.cohort_ages.update_count ==
          reset.before.optimizer_state.cohort_ages.update_count
    @test reset.event["action_identity_sha256"] == reset.digest
end

@testset "Should carry the chain through the reset and applies 3 and 4 with the golden ledgers [$roster_id/$numeric_mode] when given applies 1 and 2 through the verbs from the golden initial state" for (
        roster_id,
        numeric_mode,
    ) in ADOPTION_CELLS
    # Given: applies 1 and 2 through the verbs from the golden initial state
    golden = train_step_golden_cell(roster_id, numeric_mode)

    # When: reset-neurons runs on apply 2's state, backward adopts the reset with its event, apply 3 runs with
    # the event, backward adopts apply 3, and apply 4 runs with the event
    # Then: reset authority, continued optimizer composition and reverse store schemas remain separate.
    chain = reset_continuation_chain(golden, roster_id, numeric_mode)
    (; configuration, applied2, reset, event, adopted3, applied3, adopted4, applied4) =
        chain

    report = adoption_report(reset.published["report.json"])
    descriptor =
        train_step_members(train_step_json(reset.published["next_optimizer_state.json"]))
    observed = train_step_members(train_step_json(event))
    @testset "Should publish the reset artifacts when the apply-two state is reset" begin
        # Given: successful apply-two state and the reset configuration.
        # When: the reset's report and descriptor are inspected.
        # Then: five artifacts bind the correct source and new configuration.
        @test all(
            run -> run.exit_code == 0,
            (applied2, reset, adopted3, applied3, adopted4, applied4),
        )
        @test [train_step_members(output)["name"] for output in report["outputs"]] == [name for (name, _) in RESET_NEXT]
        provenance = train_step_members(report["provenance"])
        @test isempty(provenance["snapshots"]) &&
              isempty(provenance["train_steps"]) &&
              provenance["update_evidence"] === nothing
        @test provenance["source_state_configuration_sha256"] == train_step_members(
            train_step_json(applied2.published["next_optimizer_state.json"]),
        )["configuration_sha256"]
        @test descriptor["configuration_sha256"] == configuration_sha256(
            Vector{UInt8}(serialize_configuration(reset_configuration(configuration))),
        )
    end
    @testset "Should bind the reset event when the protocol derives the action and generation identities" begin
        # Given: the original reference event and the actual reset report.
        # When: event identities are compared with the producer and reset descriptor.
        # Then: only protocol-derived identities differ; the exact ledger is retained.
        @test reset.published["next_neuron_reset_ledger.json"] ==
              golden["reset_neuron_reset_ledger"]
        expected = train_step_members(train_step_json(golden["neuron_reset_event"]))
        @test reset_differing(observed, expected) == [
            "action_identity_sha256",
            "post_parameter_generation_id",
            "pre_parameter_generation_id",
        ]
        after2 = train_step_members(
            train_step_members(
                train_step_members(
                    adoption_report(applied2.published["report.json"])["provenance"],
                )["update_evidence"],
            )["after"],
        )
        @test observed["action_identity_sha256"] == report["request_sha256"]
        @test observed["pre_parameter_generation_id"] == after2["parameter_generation_id"]
        @test observed["post_parameter_generation_id"] ==
              descriptor["parameter_generation_id"]
    end
    @testset "Should carry reset authority when later reverse captures and updates continue the chain" begin
        # Given: the actual reset event and the subsequent reverse captures.
        # When: adopted generations and apply-three/apply-four ledgers are inspected.
        # Then: reset authority and exact ledger history survive continuation.
        @test adoption_snapshot(adopted3.published["report.json"])["parameter_generation_id"] ==
              observed["post_parameter_generation_id"]
        @test applied3.published["next_neuron_reset_ledger.json"] ==
              golden["apply03_next_neuron_reset_ledger"]
        @test applied4.published["next_neuron_reset_ledger.json"] ==
              golden["apply04_next_neuron_reset_ledger"]
    end
    @testset "Should compose each later optimizer update when its own producer gradients are consumed" begin
        # Given: each producer's state and actual adopted gradient snapshot.
        # When: the independent optimizer computes the corresponding candidate.
        # Then: exact OPT-STATE-001 parameter and state stores agree.
        for (apply_id, producer, adopted, applied) in (
            ("apply03", reset, adopted3, applied3),
            ("apply04", applied3, adopted4, applied4),
        )
            assert_golden_apply_continuation(
                configuration,
                golden,
                producer,
                adopted,
                applied;
                apply_id,
            )
        end
    end
    @testset "Should publish matching post-reset reverse and parameter store schemas when applies three and four complete" begin
        # Given: unchanged phase references and actual post-reset reverse and parameter stores.
        # When: the published apply03, apply04 and reset tensorpacks are decoded.
        # Then: record keys, dtypes and shapes match the golden schema; distances are logged as diagnostics.
        for (apply_id, adopted, applied) in
            (("apply03", adopted3, applied3), ("apply04", adopted4, applied4))
            backward = train_step_records(adopted.published["backward_output.tensorpack"])
            expected_backward = train_step_records(golden["$(apply_id)_expected_backward"])
            assert_backward_output_schema(backward, expected_backward)
            next_parameters =
                train_step_records(applied.published["next_parameters.tensorpack"])
            expected_parameters = train_step_records(golden["$(apply_id)_next_parameters"])
            @test keys(next_parameters) == keys(expected_parameters)
            label = "$roster_id/$numeric_mode $apply_id-chain"
            train_step_evidence("$label backward", backward, expected_backward)
            train_step_evidence(
                "$label next_parameters",
                next_parameters,
                expected_parameters,
            )
        end
        reset_parameters = train_step_records(reset.published["next_parameters.tensorpack"])
        expected_reset = train_step_records(golden["reset_parameters"])
        @test keys(reset_parameters) == keys(expected_reset)
        train_step_evidence(
            "$roster_id/$numeric_mode reset-chain next_parameters",
            reset_parameters,
            expected_reset,
        )
    end
end

@testset "Should judge the bf16 post-reset reverse stores when the existing cell stamp covers [$roster_id/bf16]" for roster_id in
                                                                                                                     ADOPTION_ROSTERS
    # Given: golden bf16 cell carried through apply 1, apply 2, reset-neurons, and applies 3 and 4.
    golden = train_step_golden_cell(roster_id, "bf16")

    # When: the post-reset continuation chain publishes apply03 and apply04 reverse captures.
    chain = reset_continuation_chain(golden, roster_id, "bf16")

    # Then: the stamped canonical comparator judges both bf16 post-reset input_gradient stores.
    @test all(
        run -> run.exit_code == 0,
        (chain.applied2, chain.reset, chain.adopted3, chain.applied3, chain.adopted4),
    )
    for (apply_id, adopted) in (("apply03", chain.adopted3), ("apply04", chain.adopted4))
        backward = train_step_records(adopted.published["backward_output.tensorpack"])
        assert_stamped_backward_input(roster_id, apply_id, backward["input_gradient"])
    end
end
