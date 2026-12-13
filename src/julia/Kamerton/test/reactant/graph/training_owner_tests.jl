function reactant_library_training_fixture(; loss = :mean_squared_error)
    route = only(
        row["resolved_execution"] for
        row in Kamerton._runner_training_state_residency("julia") if
        row["resolved_execution"]["provider_id"] == "reactant_project_owned_optimizer"
    )
    execution =
        Kamerton._execution_from_json(Kamerton._parse_json(Kamerton._canonical_json(route)))
    prediction = Kamerton._runner_prediction_support_fixture(execution)
    optimizer = OptimizerConfiguration(
        optimizer_variant = :adamw32,
        variant_payload = OptimizerVariantPayload(),
        learning_rate = 0.0001,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1.0e-8,
        weight_decay = 0.1,
    )
    model = prediction.configuration.model_configuration
    configuration = ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = loss,
        ),
        optimizer_configuration = optimizer,
        execution_configuration = execution,
    )
    initialization = test_initialization_record(model; seed = 0x0123, optimizer)
    state = OptimizerStateAndLedger(
        create_state(optimizer, model, prediction.parameters),
        NeuronResetGenerationLedger(initialization.sha256),
    )
    return (;
        configuration,
        parameters = prediction.parameters,
        state,
        initialization,
        input = prediction.inputs[1],
        target = loss === :softmax_cross_entropy ?
                 native_tensor_view(
            UInt32[0];
            transform = NormalizedLayoutTransform((0x00,), (UInt64(1),)),
        ) : prediction.inputs[2],
    )
end

@testset "Should compile $loss session routes without consuming inputs when preparing a session" for loss in
                                                                                                     (
    :mean_squared_error,
    :softmax_cross_entropy,
)
    # Given: complete admitted state and a freeze mask; deliberately NO batch artifacts/ordinals.
    fixture = reactant_library_training_fixture(; loss)
    configuration = fixture.configuration
    freeze = OptimizerFreezeSelection(configuration.model_configuration, (UInt64(0),))
    sources = (;
        admitted = (;
            fixture.parameters,
            fixture.state,
            fixture.initialization,
            history = nothing,
            freeze,
        ),
        session_preparation = true,
        owned_training = (; products = identity),
        owned_runtime = (; failure = Kamerton._runner_native_error),
    )
    expected = native_session_candidate_bytes(
        configuration,
        (; parameter_registry = fixture.parameters, state_and_ledger = fixture.state),
    )
    # When: the same ordinary-products entry prepares the real resident GPU owner for OPEN.
    owner =
        REACTANT_EXTENSION._reactant_runner_native_products("train", configuration, sources)
    @test owner isa Kamerton.ComputeTrainOwner
    @test !owner.retired
    compiled_after_prepare = REACTANT_EXTENSION._reactant_compiled_step_cache_size()
    prepared_params = owner.params
    checkpoint_candidate =
        checkpoint -> Kamerton._runner_checkpoint_candidate(configuration, checkpoint)
    actual = Kamerton._runner_resident_candidate(owner, checkpoint_candidate)
    # Then: all required executable routes exist BEFORE any numerical step or input read.
    @test native_session_candidate_bytes(configuration, actual) == expected
    @test owner.optimizer_state.update_count == 0
    @test owner.step_cursor == 0
    @test owner.optimizer_state.last_reset_event === nothing
    @test owner.last_incoming_parameter_generation_id === nothing
    @test owner.transfer_counts.full_payload_uploads == UInt64(1)
    @test owner.transfer_counts.full_payload_downloads == UInt64(1)
    @test owner.transfer_counts.status_word_reads == UInt64(0)
    @test owner.transfer_counts.loss_scalar_reads == UInt64(0)
    @test compiled_after_prepare >= 1
    # Two real ordinary steps consume the original sources after preparation with 0 recompiles.
    slot = Kamerton.compute_place_training_batch(owner, fixture.input, fixture.target)
    for ordinal = 1:2
        Kamerton.compute_train_step!(owner, slot, freeze)
        @test owner.optimizer_state.update_count == UInt64(ordinal)
        @test owner.step_cursor == UInt64(ordinal)
        @test owner.params === prepared_params
        @test owner.transfer_counts.full_payload_uploads == UInt64(1)
        @test owner.transfer_counts.status_word_reads == UInt64(ordinal)
        @test owner.transfer_counts.loss_scalar_reads == UInt64(0)
        @test REACTANT_EXTENSION._reactant_compiled_step_cache_size() ==
              compiled_after_prepare
        # The preparation did not thaw the frozen cohort or advance its beta products.
        @test Array(owner.optimizer_state.first_beta_products)[1] == 1.0f0
        @test Array(owner.optimizer_state.second_beta_products)[1] == 1.0f0
    end
end

@testset "Should preserve native optimizer bytes when Reactant training advances through session prefixes" begin
    # Given: one declared GPU training configuration and complete independent starting states.
    fixture = reactant_library_training_fixture()
    # When: the shared recording-free comparison executes ordinary and retained trajectories.
    # Then: its exact state-byte assertions cover the same completed work on this GPU route.
    assert_native_training_prefix_equivalence(
        KamertonReactantHost._RunnerReactantExecutor(identity),
        fixture,
    )
end

@testset "Should advance the public loaded owner when the ordinary Reactant training port imports complete state" begin
    # Given: the ordinary port's complete admitted state and caller-owned product continuation.
    fixture = reactant_library_training_fixture()
    freeze = OptimizerFreezeSelection(fixture.configuration.model_configuration)
    configuration_json =
        Kamerton._parse_json(serialize_configuration(fixture.configuration))
    execution_json = Dict(configuration_json.members)["execution_configuration"]
    request = parse_request(
        Kamerton._canonical_json(
            Dict{String,Any}(
                "contract_id" => "kamerton:engine_protocol:1.0",
                "request_id" => "loaded_training_products",
                "verb" => "train",
                "output_directory" => "outputs",
                "allow_substitution" => false,
                "configuration" => configuration_json,
                "requested_execution" => execution_json,
                "inputs" => Any[],
                "expected_outputs" => Any[],
            ),
        ),
    )
    artifacts = Dict{String,RunnerArtifactPayload}()
    for (role, tensor) in (("input", fixture.input), ("target", fixture.target))
        artifacts["step_00000000_$role"] = RunnerArtifactPayload(
            RunnerOutputDeclaration(
                role,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "$role.tensorpack",
            ),
            write_tensor_pack((Kamerton._engine_tensor_record(role, tensor),)),
        )
    end
    sources = (;
        admitted = (;
            parameters = fixture.parameters,
            state = fixture.state,
            initialization = fixture.initialization,
            history = nothing,
            freeze,
        ),
        artifacts,
        ordinals = ("00000000",),
    )
    owned = Kamerton._runner_owned_native_sources(
        KamertonReactantHost._RunnerReactantExecutor(
            (args...) -> error("unused native entry"),
        ),
        request,
        fixture.configuration,
        sources,
    )
    # When: the ordinary numerical-products entry uses its actual shared dispatcher continuation.
    outcome = REACTANT_EXTENSION._reactant_runner_training_products(
        "train",
        fixture.configuration,
        owned,
    )
    # Then: that path performed a real update on its retained owner, not a disconnected façade.
    @test outcome.candidate.state_and_ledger.optimizer_state.cohort_ages.update_count == 1
    @test only(outcome.steps)["loss"] == 490.0f0
end

@testset "Should reuse a loaded training model when application code advances two steps and predicts" begin
    # Given: a complete library-owned initial state, not an ordinary runner request.
    fixture = reactant_library_training_fixture()
    owner = load_training(
        fixture.configuration,
        fixture.parameters,
        fixture.state,
        fixture.initialization,
    )
    original_output =
        Tuple(Float32.(vec(Array(predict!(owner, fixture.input, fixture.target).output))))
    @test original_output == (12.0f0, 28.0f0)
    resident_parameters = owner.params
    resident_optimizer = owner.optimizer_state
    incoming = resident_optimizer.parameter_generation_id.value
    freeze = OptimizerFreezeSelection(fixture.configuration.model_configuration)
    Kamerton.compute_prepare_training_step!(owner, freeze)
    prepared_executables = REACTANT_EXTENSION._reactant_compiled_step_cache_size()
    # When: application code advances the loaded GPU owner twice.
    for ordinal = 1:2
        result = train_step!(owner, fixture.input, fixture.target, freeze)
        # Then: state and executable ownership persist while the current generation advances.
        @test owner.params === resident_parameters
        @test owner.optimizer_state === resident_optimizer
        @test REACTANT_EXTENSION._reactant_compiled_step_cache_size() ==
              prepared_executables
        @test owner.last_incoming_parameter_generation_id == incoming
        @test resident_optimizer.parameter_generation_id.value != incoming
        @test resident_optimizer.update_count == result.update_count == UInt64(ordinal)
        @test isfinite(result.loss)
        incoming = resident_optimizer.parameter_generation_id.value
    end
    prediction = predict!(owner, fixture.input, fixture.target)
    @test resident_optimizer.parameter_generation_id.value == incoming
    @test isfinite(prediction.loss)
    @test prediction.loss < 490.0f0
    @test Tuple(Float32.(vec(Array(prediction.output)))) != original_output
    @test REACTANT_EXTENSION._reactant_compiled_step_cache_size() == prepared_executables
    @test owner.optimizer_state === resident_optimizer
    @test owner.transfer_counts.full_payload_uploads == 1
    @test owner.transfer_counts.full_payload_downloads == 0
end
