# Host-only Reactant-executor tests covering staged resident reset, reset retry,
# staged apply, staged training publication, resident training sequencing, and
# native selftest ports without loading a GPU runtime.

function _reactant_host_golden_candidate(configuration, golden, prefix::String)
    engine = Kamerton
    state_artifacts = Dict(
        "parameters" => RunnerArtifactPayload(
            RunnerOutputDeclaration(
                "parameters",
                TRAIN_STEP_PACK...,
                "parameters.tensorpack",
            ),
            golden["$(prefix)_parameters"],
        ),
        "optimizer_state" => RunnerArtifactPayload(
            RunnerOutputDeclaration(
                "optimizer_state",
                TRAIN_STEP_STATE...,
                "optimizer_state.json",
            ),
            golden["$(prefix)_optimizer_state"],
        ),
        "optimizer_state_tensorpack" => RunnerArtifactPayload(
            RunnerOutputDeclaration(
                "optimizer_state_tensorpack",
                TRAIN_STEP_PACK...,
                "optimizer_state_tensorpack.tensorpack",
            ),
            golden["$(prefix)_optimizer_state_tensorpack"],
        ),
        "neuron_reset_ledger" => RunnerArtifactPayload(
            RunnerOutputDeclaration(
                "neuron_reset_ledger",
                TRAIN_STEP_STATE...,
                "neuron_reset_ledger.json",
            ),
            golden["$(prefix)_neuron_reset_ledger"],
        ),
        "initialization_record" => RunnerArtifactPayload(
            RunnerOutputDeclaration(
                "initialization_record",
                APPLY_RECORD...,
                "initialization_record.json",
            ),
            golden["initialization_record"],
        ),
    )
    _, descriptor_bytes, descriptor =
        engine._runner_decode_optimizer_bindings(state_artifacts)
    parameters = engine._runner_forward_parameters(
        configuration,
        state_artifacts["parameters"];
        generation = descriptor.generation,
    )
    state = engine._runner_load_optimizer_state(
        configuration,
        parameters,
        state_artifacts,
        descriptor_bytes,
        descriptor,
    )
    return (; parameter_registry = parameters, state_and_ledger = state)
end

function _reactant_host_mock_backward_records(configuration)
    engine = Kamerton
    model = configuration.model_configuration
    storage_dtype =
        configuration.execution_configuration.compute_dtype === :bf16 ? engine.BF16 :
        engine.FP32
    storage_bytes = storage_dtype === engine.BF16 ? sizeof(UInt16) : sizeof(Float32)
    batch_rows = configuration.workload_configuration.batch_size
    output_record = TensorRecord(
        name = "output",
        dtype = storage_dtype,
        shape = (batch_rows, model.output_width),
        payload = zeros(UInt8, Int(batch_rows * model.output_width) * storage_bytes),
    )
    input_grad_record = TensorRecord(
        name = "input_gradient",
        dtype = storage_dtype,
        shape = (batch_rows, model.input_width),
        payload = zeros(UInt8, Int(batch_rows * model.input_width) * storage_bytes),
    )
    loss_record = TensorRecord(
        name = "loss",
        dtype = engine.FP32,
        shape = (),
        payload = collect(reinterpret(UInt8, Float32[0.25f0])),
    )
    gradient_records = Tuple(
        TensorRecord(
            name = descriptor.name.canonical_name,
            dtype = engine.FP32,
            shape = descriptor.shape.dimensions,
            payload = zeros(
                UInt8,
                Int(descriptor.shape.checked_element_count) * sizeof(Float32),
            ),
        ) for descriptor in plan_parameter_shapes(model)
    )
    return output_record, (input_grad_record, loss_record), gradient_records
end

@testset "Should forward admitted reset sources and wrap native reset failures when the Reactant executor executes reset-neurons" begin
    # Given: the retained training cell, authenticated reset inputs, and expected reset candidate.
    engine = Kamerton
    constructor = KamertonReactantHost._RunnerReactantExecutor
    golden = train_step_golden_cell("2a", "bf16")
    _, _, training_configuration = train_step_golden_request(golden, "2a", "bf16")
    configuration = reset_configuration(training_configuration)
    inputs = (
        Tuple(
            (name, identity, golden[role]) for
            (name, role, identity) in TRAIN_STEP_INPUTS if
            name ∉ ("input", "target", "freeze_selection")
        )...,
        ("reset_selection", APPLY_JSON, reset_selection(golden)),
    )
    request, sources = apply_request("reset-neurons", configuration, inputs, RESET_NEXT)
    artifacts = Dict(source.reference.name => source for source in sources)
    admitted = engine._runner_training_state(configuration, artifacts)
    coordinates = engine._runner_reset_selection(
        configuration.model_configuration,
        artifacts["reset_selection"],
    )
    expected = engine._runner_reset_candidate(
        request,
        configuration,
        artifacts,
        admitted,
        coordinates,
    )
    calls = Ref(0)
    executor = constructor(
        (seen_request, seen_configuration, seen_sources) -> begin
            calls[] += 1
            @test seen_request === request && seen_configuration === configuration
            @test seen_sources.admitted === admitted
            @test seen_configuration.workload_configuration === nothing
            expected
        end,
    )

    # When: reset execution forwards through the native port, wraps SystemError, and checks admission refusal.
    observed = engine._runner_reset_execution_candidate(
        executor,
        request,
        configuration,
        artifacts,
        admitted,
        coordinates,
    )
    failed = constructor((args...) -> throw(SystemError("native reset", 5)))
    error = captured_test_failure(
        () -> engine._runner_reset_execution_candidate(
            failed,
            request,
            configuration,
            artifacts,
            admitted,
            coordinates,
        ),
    )
    before_refusal = calls[]
    result = engine._runner_execute_reset_neurons(executor, request, sources)

    # Then: candidate forwarding, SystemError wrapping, and ordinary admission refusal hold.
    @test observed === expected && calls[] == 1
    @test error isa RunnerError && error.code === :reset_neurons_execution_failed
    @test first(engine._runner_optimizer_error_class(error, "reset_neurons")) == 1
    @test result.exit_code == 1
    @test isempty(result.outputs)
    @test calls[] == before_refusal
end

@testset "Should share final-only resident sequencing for Reactant adapter controls when a final-only resident sequence consumes authenticated input packs" begin
    # Given: the Reactant executor constructor and final-only resident sequence inputs.
    # When: the shared resident training sequencing contract executes.
    # Then: source authentication, final-only checkpoints, and capture rejections agree.
    assert_resident_training_sequencing(
        KamertonReactantHost._RunnerReactantExecutor,
        :reactant,
    )
end

@testset "Should pass only producer-authenticated gradients to staged resident apply when the Reactant executor consumes a backward gradient snapshot" begin
    # Given: the retained golden training cell, imported gradient snapshot, and golden apply candidate.
    engine = Kamerton
    host = KamertonReactantHost
    golden = train_step_golden_cell("1-adv", "bf16")
    base_request, base_sources, configuration =
        train_step_golden_request(golden, "1-adv", "bf16")
    base_artifacts = Dict(source.reference.name => source for source in base_sources)
    admitted_state = engine._runner_train_step_state(configuration, base_artifacts)
    grad_artifact = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "gradient_snapshot",
            TRAIN_STEP_PACK...,
            "gradient_snapshot.tensorpack",
        ),
        golden["apply01_expected_gradient_snapshot"],
    )
    gradients = engine._runner_imported_gradients(
        configuration.model_configuration,
        admitted_state.parameters,
        grad_artifact,
    )
    apply_cfg = apply_configuration(golden, "1-adv", "bf16")
    request, sources = apply_request(
        "apply-optimizer",
        apply_cfg,
        (
            ("parameters", TRAIN_STEP_PACK, golden["apply01_starting_parameters"]),
            (
                "gradient_snapshot",
                TRAIN_STEP_PACK,
                golden["apply01_expected_gradient_snapshot"],
            ),
            (
                "optimizer_state",
                TRAIN_STEP_STATE,
                golden["apply01_starting_optimizer_state"],
            ),
            (
                "optimizer_state_tensorpack",
                TRAIN_STEP_PACK,
                golden["apply01_starting_optimizer_state_tensorpack"],
            ),
            (
                "neuron_reset_ledger",
                TRAIN_STEP_STATE,
                golden["apply01_starting_neuron_reset_ledger"],
            ),
            ("freeze_selection", APPLY_JSON, golden["apply01_freeze_selection"]),
            ("initialization_record", APPLY_RECORD, golden["initialization_record"]),
        ),
        APPLY_NEXT,
    )
    artifacts = Dict(source.reference.name => source for source in sources)
    admitted = engine._runner_apply_state(apply_cfg, artifacts, admitted_state.parameters)
    expected = _reactant_host_golden_candidate(apply_cfg, golden, "apply01_next")
    authority = (
        parameters = admitted_state.parameters,
        input_sha256 = train_step_sha(golden["logical_input"]),
        target_sha256 = train_step_sha(golden["logical_target"]),
    )
    calls = Ref(0)
    executor = host._RunnerReactantExecutor(
        (seen_request, seen_configuration, joined) -> begin
            calls[] += 1
            @test seen_request === request && seen_configuration === apply_cfg
            @test joined.gradients === gradients &&
                  joined.parameters === authority.parameters
            @test joined.admitted === admitted
            @test joined.input_sha256 == authority.input_sha256 &&
                  joined.target_sha256 == authority.target_sha256
            prepared = joined.owned_apply.prepare()
            @test prepared.native !== nothing
            @test prepared.snapshot == engine._snapshot_gradients(
                apply_cfg.model_configuration,
                authority.parameters,
                gradients,
            )
            expected
        end,
    )

    # When: the Reactant executor supplies the staged apply candidate and shared publication packs it.
    observed = engine._runner_apply_execution_candidate(
        executor,
        request,
        apply_cfg,
        authority,
        admitted,
        gradients,
    )
    packed, evidence = engine._runner_apply_products(
        request,
        apply_cfg,
        artifacts,
        authority.parameters,
        admitted,
        observed,
    )

    # Then: staged apply forwards exact authenticated gradients and preserves publication contracts.
    @test observed === expected && calls[] == 1
    @test length(packed) == 4
    @test evidence["before"]["parameter_generation_id"] ==
          authority.parameters.parameter_generation_id.value
    @test evidence["after"]["parameter_generation_id"] ==
          expected.parameter_registry.parameter_generation_id.value
    @test evidence["after"]["update_count"] == "1"
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
