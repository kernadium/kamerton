# Host Reactant staged training products and native selftest boundary tests.

@testset "Should bind staged native training products and join train sequences when the Reactant executor publishes staged products" begin
    # Given: the retained golden training cell and staged Reactant products without vendor execution.
    engine = Kamerton
    host = KamertonReactantHost
    golden = train_step_golden_cell("1-adv", "bf16")
    request, sources, configuration = train_step_golden_request(golden, "1-adv", "bf16")
    artifacts = Dict(source.reference.name => source for source in sources)
    admitted = engine._runner_train_step_state(configuration, artifacts)
    candidate = _reactant_host_golden_candidate(configuration, golden, "apply01_next")
    output_record, backward_records, gradient_records =
        _reactant_host_mock_backward_records(configuration)
    products = (
        output = output_record,
        backward_records = backward_records,
        gradient_records = gradient_records,
        candidate = candidate,
        source_parameter_generation_id = admitted.parameters.parameter_generation_id.value,
        toolchain = (),
    )
    calls = Ref(0)
    executor = host._RunnerReactantExecutor(
        (seen_request, seen_configuration, seen_sources) -> begin
            calls[] += 1
            @test seen_request === request && seen_configuration === configuration
            @test seen_sources.admitted === admitted &&
                  seen_sources.artifacts === artifacts
            products
        end,
    )

    # When: staged native training products cross the shared Reactant publication boundary.
    @test engine._runner_native_training_products(
        executor,
        request,
        configuration,
        (; artifacts, admitted),
    ) === products
    @test calls[] == 1
    @test engine._runner_require_backward_products(configuration, products) === nothing

    facts = with_reactant_runner_environment() do
        withenv(TRAIN_STEP_SOURCE...) do
            (
                source = engine._runner_source_context(),
                locks = engine._runner_dependency_locks(:reactant),
                versions = engine._runner_consumed_versions(),
            )
        end
    end
    provenance = (
        producer = engine._runner_producer_identity(
            engine._RUNNER_BACKWARD_FAMILY_ID,
            :host,
            facts.source,
            facts.locks,
        ),
        versions = facts.versions,
    )
    packed = engine._runner_pack_train_step(
        request,
        configuration,
        artifacts,
        admitted,
        candidate,
        write_tensor_pack((products.output,)),
        write_tensor_pack(products.backward_records),
        write_tensor_pack(products.gradient_records),
        provenance,
    )

    # Then: publication binds incoming/outgoing generations, capture preparation, corrupt product refusal, and train sequences.
    @test length(packed[1]) == 7
    @test packed[3]["before"]["parameter_generation_id"] ==
          products.source_parameter_generation_id
    @test packed[3]["after"]["parameter_generation_id"] ==
          candidate.parameter_registry.parameter_generation_id.value
    @test packed[3]["after"]["update_count"] == "1"

    groups = engine._RUNNER_CAPTURE_GROUPS
    selection = RunnerArtifactPayload(
        backward_declaration(
            "diagnostic_capture_selection",
            "selection.json",
            BACKWARD_PROTOCOL_JSON,
        ),
        engine._canonical_json(Dict("signal_groups" => collect(groups))),
    )
    capture_doc = request_document(
        verb = "train-step",
        request_id = "reactant-capture-train-step",
        configuration = engine._parse_json(serialize_configuration(configuration)),
        inputs = Tuple(source.reference for source in (sources..., selection)),
        expected_outputs = (
            request.expected_outputs...,
            backward_declaration("diagnostic_capture", "out/capture.tensorpack"),
        ),
    )
    capture_doc["requested_execution"] =
        execution_document(configuration.execution_configuration)
    capture_request = parse_request(engine._canonical_json(capture_doc))
    capture_artifacts = merge(artifacts, Dict("diagnostic_capture_selection" => selection))
    prepared_calls = Ref(0)
    capture_port = host._RunnerReactantExecutor(
        (seen_request, seen_configuration, seen_sources) -> begin
            prepared_calls[] += 1
            @test seen_request === capture_request && seen_configuration === configuration
            @test seen_sources.diagnostic_capture_groups == groups
            throw(CapabilityRefused("recording-only captured Reactant port"))
        end,
    )
    @test_throws RunnerError engine._runner_train_step_execution_products(
        capture_port,
        capture_request,
        configuration,
        capture_artifacts,
        admitted,
        facts,
    )
    @test prepared_calls[] == 0
    @test_throws CapabilityRefused engine._runner_train_step_execution_products(
        capture_port,
        capture_request,
        configuration,
        capture_artifacts,
        admitted,
        facts;
        capture_preparation = true,
    )
    @test prepared_calls[] == 1

    for replacement in (
        (source_parameter_generation_id = repeat("0", 64),),
        (output = first(products.backward_records),),
        (gradient_records = (),),
    )
        rejected = host._RunnerReactantExecutor((args...) -> merge(products, replacement))
        failure = captured_test_failure() do
            engine._runner_train_step_execution_products(
                rejected,
                request,
                configuration,
                artifacts,
                admitted,
                facts,
            )
        end
        @test failure isa RunnerError
        @test engine._runner_train_step_failure(request, failure).outputs == ()
    end

    # Consecutive train sequence join and truncation refusal for _RunnerReactantExecutor.
    train_request, train_sources =
        apply_request("train", configuration, train_inputs(golden), APPLY_NEXT)
    train_artifacts = Dict(source.reference.name => source for source in train_sources)
    ordinals = engine._runner_train_roles(train_request.inputs)
    step1_gen = admitted.parameters.parameter_generation_id.value
    step2_gen = candidate.parameter_registry.parameter_generation_id.value
    steps = [
        Dict{String,Any}(
            "step_ordinal" => 0,
            "input_artifact_identity" => engine._runner_content_identity(
                train_artifacts["step_00000000_input"].reference,
            ),
            "target_artifact_identity" => engine._runner_content_identity(
                train_artifacts["step_00000000_target"].reference,
            ),
            "loss" => Float32(0.5),
            "incoming_parameter_generation_id" => step1_gen,
            "outgoing_parameter_generation_id" => step2_gen,
        ),
        Dict{String,Any}(
            "step_ordinal" => 1,
            "input_artifact_identity" => engine._runner_content_identity(
                train_artifacts["step_00000001_input"].reference,
            ),
            "target_artifact_identity" => engine._runner_content_identity(
                train_artifacts["step_00000001_target"].reference,
            ),
            "loss" => Float32(0.4),
            "incoming_parameter_generation_id" => step2_gen,
            "outgoing_parameter_generation_id" => step2_gen,
        ),
    ]
    train_calls = Ref(0)
    train_executor = host._RunnerReactantExecutor(
        (seen_request, seen_configuration, seen_sources) -> begin
            train_calls[] += 1
            @test seen_request === train_request && seen_sources.ordinals === ordinals
            (candidate = candidate, steps = steps)
        end,
    )
    observed_train = engine._runner_train_execution_steps(
        train_executor,
        train_request,
        configuration,
        train_artifacts,
        admitted,
        ordinals,
    )
    @test observed_train === (candidate, steps)
    @test train_calls[] == 1
    truncated = host._RunnerReactantExecutor(
        (args...) -> (candidate = candidate, steps = steps[1:1]),
    )
    @test_throws OptimizerError engine._runner_train_execution_steps(
        truncated,
        train_request,
        configuration,
        train_artifacts,
        admitted,
        ordinals,
    )
end

@testset "Should pass imported optimizer sources and preserve graph inventory across Reactant native selftest adapters when selftest runs on host" begin
    # Given: a Reactant-configured selftest fixture, imported gradients, and host recording adapters.
    core = Kamerton
    host = KamertonReactantHost
    base, parameters, state, initialization, input, target =
        native_phase_fixture(bf16 = true)
    configuration = reactant_runner_configuration(base)
    model = configuration.model_configuration
    zero_grad_records = Tuple(
        TensorRecord(
            name = descriptor.name.canonical_name,
            dtype = core.FP32,
            shape = descriptor.shape.dimensions,
            payload = zeros(
                UInt8,
                Int(descriptor.shape.checked_element_count) * sizeof(Float32),
            ),
        ) for descriptor in plan_parameter_shapes(model)
    )
    grad_payload = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "gradient_snapshot",
            TRAIN_STEP_PACK...,
            "gradient_snapshot.tensorpack",
        ),
        write_tensor_pack(zero_grad_records),
    )
    gradients = core._runner_imported_gradients(model, parameters, grad_payload)
    freeze = (frozen_parameter_ordinals = (), frozen_cohort_ordinals = ())
    apply_calls = Ref(0)
    apply_native =
        (phase, admitted, sources) -> begin
            apply_calls[] += 1
            @test phase.verb == "apply-optimizer"
            @test admitted === configuration
            @test sources.parameters === parameters
            @test sources.gradients === gradients
            @test sources.admitted.state === state
            @test sources.admitted.initialization === initialization
            @test sources.admitted.freeze === freeze
            @test sources.admitted.history === nothing
            @test sources.input_sha256 == input.reference.sha256
            @test sources.target_sha256 == target.reference.sha256
            return :recorded_native_sources_only
        end

    # When: _runner_selftest_apply_candidate and _runner_selftest_graph_products run on _RunnerReactantExecutor.
    apply_result = with_reactant_runner_environment() do
        core._runner_selftest_apply_candidate(
            host._RunnerReactantExecutor(apply_native),
            configuration;
            parameters,
            gradients,
            input_sha256 = input.reference.sha256,
            target_sha256 = target.reference.sha256,
            state,
            initialization,
            freeze,
        )
    end
    @test apply_result === :recorded_native_sources_only && apply_calls[] == 1

    _, host_cfg, _, _ = runner_forward_fixture(bf16 = true, loss = :mean_squared_error)
    execution = reactant_runner_configuration(host_cfg).execution_configuration
    inventory_bytes = core._runner_read_selftest_inventory()
    context = core._runner_selftest_fixture_context(
        core._runner_selftest_inventory(inventory_bytes),
    )
    selected = core._runner_selftest_selected_rows(execution, inventory_bytes)
    row = only(
        entry for
        entry in selected.rows if entry["purpose"] == "graph_case1a_forward_backward"
    )
    phases = String[]
    graph_native =
        (phase, phase_cfg, sources) -> begin
            push!(phases, phase.verb)
            if phase.verb == "forward"
                plan = core._runner_device_cache_plan(phase_cfg)
                records = Tuple(
                    TensorRecord(
                        name = name,
                        dtype = dtype,
                        shape = shape,
                        payload = zeros(
                            UInt8,
                            Int(prod(shape)) * (
                                dtype === core.BF16 ? sizeof(UInt16) : sizeof(Float32)
                            ),
                        ),
                    ) for (name, dtype, shape) in plan
                )
                return (;
                    records,
                    batch_identity = core._RUNNER_BACKWARD_BATCH_IDENTITY,
                    toolchain = (),
                )
            end
            @test phase.verb == "backward"
            _, backward_records, gradient_records =
                _reactant_host_mock_backward_records(phase_cfg)
            return (;
                backward_records,
                gradient_records,
                source_parameter_generation_id = sources.parameters.parameter_generation_id.value,
                toolchain = (),
            )
        end
    products = with_reactant_runner_environment() do
        core._runner_selftest_graph_products(
            host._RunnerReactantExecutor(graph_native),
            context,
            row,
            execution,
        )
    end

    # Then: Reactant selftest executes forward+backward and retains complete observable inventories.
    @test phases == ["forward", "backward"]
    @test products.configuration.execution_configuration == execution
    @test length(products.forward_records) ==
          products.configuration.model_configuration.block_count + 1
    @test "output_projection" in (record.name for record in products.forward_records)
    @test length(products.backward_records) ==
          length(plan_parameter_shapes(products.configuration.model_configuration)) + 2
    loss = only(record for record in products.backward_records if record.name == "loss")
    @test loss.dtype === core.FP32 && loss.shape == ()
    @test all(
        record ->
            record.dtype === core.FP32 || record.name == "input_projection.input_gradient",
        products.backward_records,
    )
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
