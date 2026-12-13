@testset "Should match two independent library steps when ordinary training runs on the original CPU batches" begin
    # Given: a loaded OpenBLAS model and two distinct authenticated input batches.
    golden = train_step_golden_cell("2a", "bf16")
    configuration = apply_configuration(golden, "2a", "bf16")
    supplied = distinct_train_inputs(golden)
    _, payloads = apply_request("train", configuration, supplied, APPLY_NEXT)
    artifacts = Dict(payload.reference.name => payload for payload in payloads)
    admitted = Kamerton._runner_train_step_state(configuration, artifacts)
    owner = Kamerton.compute_load_training(
        Kamerton.cpu_blas_backend(),
        configuration,
        admitted.parameters,
        admitted.state;
        initialization = admitted.initialization,
    )
    @test artifacts["step_00000000_input"].reference.sha256 !=
          artifacts["step_00000001_input"].reference.sha256

    # When: an ordinary train command and the resident library independently consume the same batches.
    ordinary = apply_execute("train", configuration, supplied, APPLY_NEXT)
    @test ordinary.exit_code == 0
    report = adoption_report(ordinary.published["report.json"])
    steps = train_step_members(report["provenance"])["train_steps"]
    @test length(steps) == 2
    for (step, ordinal) in zip(steps, ("00000000", "00000001"))
        input = artifacts["step_$(ordinal)_input"]
        target = artifacts["step_$(ordinal)_target"]
        slot = Kamerton.compute_place_training_batch(owner, input, target)
        Kamerton.compute_train_step!(owner, slot, admitted.freeze)
        # Then: each reported loss and both original source identities match that library step.
        row = train_step_members(step)
        @test row["step_ordinal"] == ordinal
        @test row["loss"] == Float64(Kamerton.compute_train_read_last_loss(owner))
        for (role, artifact) in (("input", input), ("target", target))
            source = train_step_members(row["$(role)_artifact_identity"])
            @test source["name"] == artifact.reference.name
            @test source["sha256"] == artifact.reference.sha256
        end
    end

    # Both paths must also agree on every byte of the final model and optimizer checkpoint.
    candidate = Kamerton.compute_train_dump_state(owner)
    parameters, state = native_phase_dump(configuration, candidate)
    @test train_step_members(last(steps))["outgoing_parameter_generation_id"] ==
          candidate.parameter_registry.parameter_generation_id.value
    @test candidate.state_and_ledger.optimizer_state.cohort_ages.update_count == 2
    @test ordinary.published["next_parameters.tensorpack"] == parameters.bytes
    @test ordinary.published["next_optimizer_state.json"] ==
          codeunits(state.descriptor_storage)
    @test ordinary.published["next_optimizer_state_tensorpack.tensorpack"] ==
          codeunits(state.state_tensorpack_storage)
    @test ordinary.published["next_neuron_reset_ledger.json"] ==
          codeunits(state.neuron_reset_generation_ledger_storage)
end
