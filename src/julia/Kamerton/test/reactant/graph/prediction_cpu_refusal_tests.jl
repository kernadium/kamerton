@testset "Should check the actual import-cached allocator when selecting a Reactant GPU client" begin
    # Given: the pinned vendor caches and a client callback that must never create a device client.
    cached_preallocate = Reactant.XLA.XLA_REACTANT_GPU_PREALLOCATE
    cached_fraction = Reactant.XLA.XLA_REACTANT_GPU_MEM_FRACTION
    previous_preallocate = cached_preallocate[]
    previous_fraction = cached_fraction[]
    initialized = getfield(Reactant.XLA.global_backend_state, :initialized)
    extension = Base.get_extension(Kamerton, :KamertonReactantExt)
    # When: each declared allocator configuration enters the real pre-client admission check.
    try
        @testset "Should enforce cached allocator admission when $case_id is requested" for (
            case_id,
            configured,
            preallocate_value,
            fraction_text,
            fraction_value,
            allowed,
        ) in (
            ("unset-preallocate", nothing, true, "0.25", 0.25, false),
            ("late-false", "false", true, "0.25", 0.25, false),
            ("unset-fraction", "false", false, nothing, 0.75, false),
            ("late-fraction", "false", false, "0.25", 0.75, false),
            ("matching-default", "false", false, "0.25", 0.25, true),
            ("explicit-override", "true", true, "0.5", 0.5, true),
        )
            # Given: import-cached allocator values and their explicit environment declarations.
            cached_preallocate[] = preallocate_value
            cached_fraction[] = fraction_value
            calls = Ref(0)
            select_client() = (calls[] += 1; error("client-selection-marker"))
            # When: the real adapter reads the actual cached Refs before its selection callback.
            failure = withenv(
                "XLA_REACTANT_GPU_PREALLOCATE" => configured,
                "XLA_REACTANT_GPU_MEM_FRACTION" => fraction_text,
            ) do
                try
                    extension._require_reactant_optimizer_backend("rocm"; select_client)
                    nothing
                catch error
                    error
                end
            end
            # Then: unsafe import order cannot reach client selection; explicit matching choices can.
            @test calls[] == Int(allowed)
            @test allowed ? failure isa ErrorException : failure isa CapabilityRefused
            @test getfield(Reactant.XLA.global_backend_state, :initialized) == initialized
        end
    finally
        cached_preallocate[] = previous_preallocate
        cached_fraction[] = previous_fraction
    end
    # Then: every row checks admission before client selection and cached values are restored.
end

@testset "Should refuse GPU substitution when the loaded Reactant implementation observes an actual CPU client" begin
    # Given: the real loaded vendor extension with an actual CPU client, not an absent extension.
    previous = getfield(Reactant.XLA.global_backend_state, :default_client)
    try
        Reactant.set_default_backend("cpu")
        @test Base.get_extension(Kamerton, :KamertonReactantExt) !== nothing
        @test Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "cpu"
        rows = Kamerton._runner_resident_forward_rows("julia")
        gpu_route = only(
            row["resolved_execution"] for
            row in rows if row["resolved_execution"]["device_id"] == "gfx1151"
        )
        gpu_execution = Kamerton._execution_from_json(
            Kamerton._parse_json(Kamerton._canonical_json(gpu_route)),
        )
        gpu_fixture = Kamerton._runner_prediction_support_fixture(gpu_execution)
        # When: a GPU route enters the public loaded-owner doorway on an active CPU client.
        failure = try
            load_prediction(gpu_fixture.configuration, gpu_fixture.parameters)
            nothing
        catch error
            error
        end
        # Then: an actual loaded CPU runtime cannot silently satisfy the GPU owner.
        @test failure isa CapabilityRefused
        @test failure.message == "reactant_backend_substituted"
    finally
        Reactant.set_default_backend(previous)
    end
end

@testset "Should execute loaded CPU prediction and training owners when the Reactant client is CPU" begin
    # Given: the declared CPU execution route and an active PJRT CPU client.
    previous = getfield(Reactant.XLA.global_backend_state, :default_client)
    try
        Reactant.set_default_backend("cpu")
        extension = Base.get_extension(Kamerton, :KamertonReactantExt)
        rows = Kamerton._runner_resident_forward_rows("julia")
        cpu_route = only(
            row["resolved_execution"] for
            row in rows if row["resolved_execution"]["provider_id"] ==
            "reactant_project_owned_cpu_optimizer"
        )
        cpu_execution = Kamerton._execution_from_json(
            Kamerton._parse_json(Kamerton._canonical_json(cpu_route)),
        )
        fixture = Kamerton._runner_prediction_support_fixture(cpu_execution)
        owner = load_prediction(fixture.configuration, fixture.parameters)
        # When: loaded CPU prediction and ordinary target observation run on CPU.
        first_output = predict!(owner, fixture.inputs[1])
        second_output = predict!(owner, fixture.inputs[2])
        output_client = Reactant.XLA.client(Reactant.XLA.device(first_output))
        @test output_client == Reactant.XLA.default_backend()
        @test Reactant.XLA.platform_name(output_client) == "cpu"
        @test Tuple(Float32.(vec(Array(first_output)))) == fixture.expected[1]
        @test Tuple(Float32.(vec(Array(second_output)))) == fixture.expected[2]
        @test owner.completed_count == UInt64(2)
        probe_evidence = extension._reactant_probe_resident_forward(
            (; observed = true),
            (; backend_id = "cpu", prediction_fixture = () -> fixture),
        )
        # Then: CPU predictions match the exact oracle and only the CPU route is ready.
        @test all(probe_evidence.resident_forward_sequence) do row
            expected_status =
                row["resolved_execution"]["provider_id"] == cpu_route["provider_id"] ?
                "implemented" : "not_started"
            row["status"] == expected_status
        end
        if get(ENV, "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND", "cpu") == "cpu"
            model = fixture.configuration.model_configuration
            optimizer = OptimizerConfiguration(
                optimizer_variant = :adamw32,
                variant_payload = OptimizerVariantPayload(),
                learning_rate = 0.0001,
                beta_one = 0.9,
                beta_two = 0.999,
                optimizer_epsilon = 1.0e-8,
                weight_decay = 0.1,
            )
            training_configuration = ConfigurationRecord(
                contract_id = CONFIGURATION_CONTRACT_ID,
                model_configuration = model,
                workload_configuration = WorkloadConfiguration(
                    batch_size = 1,
                    loss_identity = :mean_squared_error,
                ),
                optimizer_configuration = optimizer,
                execution_configuration = cpu_execution,
            )
            initialization = test_initialization_record(model; seed = 0x0123, optimizer)
            state = OptimizerStateAndLedger(
                create_state(optimizer, model, fixture.parameters),
                NeuronResetGenerationLedger(initialization.sha256),
            )
            trajectory = load_training(
                training_configuration,
                fixture.parameters,
                state,
                initialization,
            )
            freeze = OptimizerFreezeSelection(model)
            Kamerton.compute_prepare_training_step!(trajectory, freeze)
            prepared_executables = extension._reactant_compiled_step_cache_size()
            incoming_generation = trajectory.optimizer_state.parameter_generation_id.value
            resident_parameters = trajectory.params
            step_result =
                train_step!(trajectory, fixture.inputs[1], fixture.inputs[2], freeze)
            @test extension._reactant_compiled_step_cache_size() == prepared_executables
            predicted = predict!(trajectory, fixture.inputs[1], fixture.inputs[2])
            @test step_result.update_count ==
                  trajectory.optimizer_state.update_count ==
                  UInt64(1)
            @test trajectory.last_incoming_parameter_generation_id == incoming_generation
            @test trajectory.optimizer_state.parameter_generation_id.value !=
                  incoming_generation
            @test trajectory.params === resident_parameters
            @test trajectory.transfer_counts.full_payload_uploads == 1
            @test trajectory.transfer_counts.full_payload_downloads == 0
            @test step_result.loss == 490.0f0
            @test isfinite(predicted.loss)
        end
    finally
        Reactant.set_default_backend(previous)
    end
end

@testset "Should refuse the target observation when a CPU allocation reaches a route without a CPU join" begin
    # Given: an actual allocation on the loaded CPU client, observed for a route that supplies
    # no CPU join (the loaded graphics-card owners pass nothing).
    previous = getfield(Reactant.XLA.global_backend_state, :default_client)
    try
        Reactant.set_default_backend("cpu")
        allocation = Reactant.to_rarray(Float32[1])
        client = Reactant.XLA.client(allocation)
        extension = Base.get_extension(Kamerton, :KamertonReactantExt)
        # When: the executed-target observation reads that allocation's actual device.
        failure = try
            extension._reactant_executed_target_observation(
                allocation,
                client,
                "gfx1151",
                nothing,
            )
            nothing
        catch error
            error
        end
        # Then: the route refuses an unobserved target instead of calling a missing join.
        @test failure isa CapabilityRefused
        @test failure.message == "target_identity_not_observed"
    finally
        Reactant.set_default_backend(previous)
    end
end
