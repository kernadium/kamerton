# Loading a compatible optimizer configuration must preserve the original checkpoint's source.

@testset "Should preserve source provenance when compatible configuration loads and replays state" begin
    # Given: valid source state and a target changing only projection-excluded run fields.
    source = optimizer_test_record()
    parameters =
        initialize_parameters(source.model_configuration, test_initialization_input(0))
    initial = OptimizerStateAndLedger(
        create_state(
            source.optimizer_configuration,
            source.model_configuration,
            parameters,
        ),
        optimizer_test_ledger(source),
    )
    original = dump_state(OptimizerStateBindings(source, parameters), initial)
    optimizer = configuration_identity_optimizer(
        source.optimizer_configuration;
        learning_rate = 0.025,
        weight_decay = 0.05,
        optimizer_epsilon = 1.0e-6,
    )
    target =
        configuration_identity_replace(source; optimizer = optimizer, workload = nothing)
    bindings = OptimizerStateBindings(target, parameters)

    # When: target independently derives compatibility, adopts source, and merely replays it.
    # Then: replay and real-transition provenance have independent controls.
    restored = load_state(bindings, original)
    replay = dump_state(bindings, restored)

    @testset "Should replay exact provenance when compatibility excludes run fields" begin
        # Given: a compatible target and original checkpoint.
        # When: the original checkpoint is loaded and replayed.
        # Then: source bytes and generation remain identical.
        # Every source member, generation, and producer configuration remains byte-exact.
        @test bindings.configuration_sha256 != original.artifact.configuration_sha256
        @test replay.descriptor_storage == original.descriptor_storage
        @test replay.state_tensorpack_storage == original.state_tensorpack_storage
        @test replay.neuron_reset_generation_ledger_storage ==
              original.neuron_reset_generation_ledger_storage
        @test replay.artifact.parameter_generation_id ==
              original.artifact.parameter_generation_id
        @test restored.source_provenance.configuration_sha256 ==
              original.artifact.configuration_sha256
    end

    @testset "Should refuse incompatible state [$name] when one beta changes" for name in (
        :beta_one,
        :beta_two,
    )
        # Given: one changed compatibility beta.
        incompatible = configuration_identity_replace(
            target;
            optimizer = configuration_identity_optimizer(optimizer; (name => 0.5,)...),
        )
        # When: the consumer loads the original checkpoint.
        failure = captured_test_failure(
            () ->
                load_state(OptimizerStateBindings(incompatible, parameters), original),
        )
        # Then: typed configuration refusal identifies the boundary.
        @test failure isa OptimizerError
        @test failure.code === :configuration_mismatch
    end

    @testset "Should refuse compatibility first when payload bytes are malformed" begin
        # Given: a beta mismatch and malformed state member.
        # When: the original descriptor reaches compatibility admission.
        # Then: configuration refusal precedes member authentication and source state stays intact.
        poisoned = OptimizerStateDump(
            original.descriptor_storage,
            "unread malformed state",
            original.neuron_reset_generation_ledger_storage,
            original.artifact,
        )
        incompatible = configuration_identity_replace(
            target;
            optimizer = configuration_identity_optimizer(optimizer; beta_one = 0.5),
        )
        first_failure = captured_test_failure(
            () ->
                load_state(OptimizerStateBindings(incompatible, parameters), poisoned),
        )
        @test first_failure isa OptimizerError
        @test first_failure.code === :configuration_mismatch
        @test dump_state(OptimizerStateBindings(source, parameters), initial).descriptor_storage ==
              original.descriptor_storage
    end

    @testset "Should refuse stale provenance when an optimizer transition changes state" begin
        # Given: a restored checkpoint with retained producer provenance.
        # When: a real optimizer update prepares new state.
        # Then: the old proof cannot authenticate that changed state.
        # An updated candidate attempts to retain the old producer proof.
        candidate = Kamerton.compute_apply_optimizer_step(
            Kamerton.cpu_blas_backend(),
            target.model_configuration,
            optimizer,
            OptimizerStepRequest(
                parameters,
                optimizer_test_gradients(parameters),
                restored.optimizer_state,
                OptimizerFreezeSelection(target.model_configuration),
                Kamerton._OptimizerOnlyContext(),
            ),
        )
        poisoned_provenance = OptimizerStateAndLedger(
            candidate.optimizer_state,
            restored.neuron_reset_generation_ledger,
            restored.source_provenance,
        )

        # A real transition cannot present unchanged replay provenance.
        @test_throws OptimizerError dump_state(
            OptimizerStateBindings(target, candidate.parameter_registry),
            poisoned_provenance,
        )
    end
end
