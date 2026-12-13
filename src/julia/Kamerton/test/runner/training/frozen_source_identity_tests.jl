"""Serialize exactly the four checkpoint members that the public training boundary exports."""
function loaded_training_checkpoint(owner)
    snapshot = Kamerton.compute_train_dump_state(owner)
    parameters = snapshot.parameter_registry
    bindings = OptimizerStateBindings(owner.configuration, parameters)
    optimizer = dump_state(bindings, snapshot.state_and_ledger)
    parameter_bytes = write_tensor_pack(Kamerton._engine_state_records(parameters))
    members = (
        parameter_bytes,
        optimizer.descriptor_storage,
        optimizer.state_tensorpack_storage,
        optimizer.neuron_reset_generation_ledger_storage,
    )
    return (; parameters, optimizer, members)
end

function reload_training_checkpoint(fixture, saved)
    bytes = saved.members[1]
    artifact = EngineStateArtifact(
        byte_count = length(bytes),
        sha256 = hash_tensor_pack(bytes),
        parameter_generation_id = saved.parameters.parameter_generation_id,
    )
    parameters = Kamerton._load_parameter_registry(
        fixture.configuration.model_configuration,
        bytes,
        artifact,
    )
    state = load_state(
        OptimizerStateBindings(fixture.configuration, parameters),
        saved.optimizer,
    )
    return load_training(fixture.configuration, parameters, state, fixture.initialization)
end

function assert_frozen_batch_source_identity(fixture)
    @testset "Should keep original FP32 source identities even when frozen training sees identical BF16 values" begin
        model = fixture.configuration.model_configuration
        freeze = OptimizerFreezeSelection(
            model,
            UInt64(0):(Kamerton._optimizer_cohort_count(model)-1),
        )
        tensor(first, second) =
            canonical_tensor_view(Float32[first, second], (UInt64(1), UInt64(2)))
        input, target = tensor(0.25f0, -0.5f0), tensor(0.125f0, -0.375f0)
        next_input = tensor(nextfloat(0.25f0), -0.5f0)
        next_target = tensor(nextfloat(0.125f0), -0.375f0)
        @test Kamerton.compute_cast(Core.BFloat16, collect(input)) ==
              Kamerton.compute_cast(Core.BFloat16, collect(next_input))
        @test Kamerton.compute_cast(Core.BFloat16, collect(target)) ==
              Kamerton.compute_cast(Core.BFloat16, collect(next_target))
        fresh() = load_training(
            fixture.configuration,
            fixture.parameters,
            fixture.state,
            fixture.initialization,
        )
        # Given: the three requests differ only in one original input or target word.
        reference, changed_input, changed_target = fresh(), fresh(), fresh()
        before = loaded_training_checkpoint(reference)
        slot = Kamerton.compute_place_training_batch(reference, input, target)
        for foreign in (changed_input, changed_target)
            failed = captured_test_failure(
                () -> Kamerton.compute_train_step!(foreign, slot, freeze),
            )
            @test failed isa OptimizerError && failed.code === :invalid_phase_authority
            @test loaded_training_checkpoint(foreign).members == before.members
        end
        wrong_model = ModelConfiguration(
            input_width = model.input_width,
            model_width = model.model_width,
            intermediate_width = model.intermediate_width + 1,
            block_count = model.block_count,
            output_width = model.output_width,
            output_bias = model.output_bias,
            rms_epsilon = model.rms_epsilon,
        )
        wrong_freeze = OptimizerFreezeSelection(wrong_model)
        failed = captured_test_failure(
            () -> Kamerton.compute_train_step!(reference, slot, wrong_freeze),
        )
        @test failed isa OptimizerError && failed.code === :invalid_freeze_selection
        @test loaded_training_checkpoint(reference).members == before.members

        # When: all three public library owners run one step, before any host checkpoint can feed back.
        Kamerton.compute_train_step!(reference, slot, freeze)
        input_result = train_step!(changed_input, next_input, target, freeze)
        target_result = train_step!(changed_target, input, next_target, freeze)
        @test input_result.loss ===
              target_result.loss ===
              Kamerton.compute_train_read_last_loss(reference)
        saved = map(loaded_training_checkpoint, (reference, changed_input, changed_target))
        # Then: the numerical bytes agree, but no two source pairs share the same transaction.
        @test all(state -> state.members[1] == before.members[1], saved)
        @test all(state -> state.members[3] == first(saved).members[3], saved)
        @test all(state -> state.members[4] == before.members[4], saved)
        @test allunique(
            state.parameters.parameter_generation_id.value for state in (before, saved...)
        )
        @test all(
            owner -> owner.optimizer_state.update_count == 1,
            (reference, changed_input, changed_target),
        )

        # A fresh owner authenticates the exported bytes and continues exactly on the same route.
        restored = reload_training_checkpoint(fixture, first(saved))
        @test loaded_training_checkpoint(restored).members == first(saved).members
        active = OptimizerFreezeSelection(model)
        first_result = train_step!(reference, input, target, active)
        restored_result = train_step!(restored, input, target, active)
        @test first_result == restored_result
        @test loaded_training_checkpoint(reference).members ==
              loaded_training_checkpoint(restored).members
    end
end
