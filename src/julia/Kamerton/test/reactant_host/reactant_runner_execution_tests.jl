# Host-only Reactant runner boundary tests: verify adapter routing, admission, and
# source-boundary closures without loading a GPU runtime.
@testset "Should expose Reactant capability and owned-native source closures when host adapters bind without vendors" begin
    # Given: a Reactant-configured forward request and minimal recording sources.
    core = Kamerton
    host = KamertonReactantHost
    host_request, configuration, _, _ = runner_forward_fixture(bf16 = true)
    reactant_configuration = reactant_runner_configuration(configuration)
    request = reactant_runner_request(host_request, reactant_configuration)

    # When: capability and owned-native source wrappers bind the Reactant executor.
    capability_sources = host._runner_reactant_capability_sources(request, (; marker = :ok))
    ordinals = ("00000000", "00000001")
    artifact(name) = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            name,
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "$name.tensorpack",
        ),
        UInt8[1],
    )
    artifacts = Dict(
        "step_$(ordinal)_$role" => artifact("step_$(ordinal)_$role") for
        ordinal in ordinals for role in ("input", "target")
    )
    train_request = parse_request(
        core._canonical_json(RunnerTestSupport.request_document(verb = "train")),
    )
    owned_sources = core._runner_owned_native_sources(
        host._RunnerReactantExecutor(identity),
        train_request,
        nothing,
        (; artifacts, admitted = (; freeze = :recorded), ordinals),
    )

    # Then: owned error, artifact, and tensor-source ports match core contracts.
    @test capability_sources.marker === :ok
    @test capability_sources.owned_capability.failure === core._runner_native_error
    @test capability_sources.owned_capability.loaded_artifact ===
          core._runner_loaded_artifact
    @test owned_sources.owned_runtime.failure === core._runner_native_error
    @test owned_sources.owned_runtime.source_tensor === core._native_phase_tensor
    @test hasproperty(owned_sources, :owned_training)
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should route ordinary selftest and reject unknown profiles when the Reactant executor validates requests" begin
    # Given: an authenticated selftest request bound to the declared Reactant route.
    core = Kamerton
    host = KamertonReactantHost
    host_request, base, _, inputs =
        runner_forward_fixture(bf16 = true, loss = :mean_squared_error)
    configuration = reactant_runner_configuration(base)
    document = request_document(verb = "selftest", configuration = Dict{String,Any}())
    document["requested_execution"] =
        execution_document(configuration.execution_configuration)
    selftest_request = parse_request(core._canonical_json(document))
    calls = Ref(0)
    executor = host._RunnerReactantExecutor(
        (phase, admitted, sources) -> begin
            calls[] += 1
            @test phase.verb == "forward"
            @test admitted.execution_configuration == configuration.execution_configuration
            @test sources.retain_cache === true
            throw(RunnerError(:reactant_selftest_control, "recording control"))
        end,
    )

    # When: selftest enters the recording port under a synthetic ROCm environment.
    result = with_reactant_runner_environment() do
        core._execute_runner_request(executor, selftest_request, ())
    end

    # Then: the recording port runs once and refuses without fabricating selftest proof.
    @test calls[] == 1 && result.exit_code == 1 && isempty(result.outputs)
    @test backward_members(backward_report(result)["provenance"])["selftest"] === nothing

    # Unknown profile and forbidden materialization permission must refuse before native work.
    fields = (;
        (
            name => getfield(configuration.execution_configuration, name) for
            name in fieldnames(ExecutionConfiguration)
        )...
    )
    for change in (
        (configuration_id = "not_a_declared_profile",),
        (materialization_permission = "forbid",),
    )
        execution = ExecutionConfiguration(; merge(fields, change)...)
        changed = configuration_identity_replace(configuration; execution)
        bad_request = reactant_runner_request(host_request, changed)
        @test_throws ConfigurationError core._runner_declared_route(execution, :reactant)
        native_calls = Ref(0)
        guarded = host._RunnerReactantExecutor((args...) -> (native_calls[] += 1; nothing))
        rejected = core._execute_runner_request(guarded, bad_request, inputs)
        @test rejected.exit_code == 2 && isempty(rejected.outputs) && native_calls[] == 0
    end
end

@testset "Should enforce Reactant training, apply, and reset admission boundaries when native ports execute or fail" begin
    # Given: a declared Reactant execution configuration and host-only recording executors.
    core = Kamerton
    host = KamertonReactantHost
    host_request, base, _, _ = runner_forward_fixture(bf16 = true)
    reactant_configuration = reactant_runner_configuration(base)
    failing =
        host._RunnerReactantExecutor((args...) -> throw(SystemError("reactant_port", 5)))

    # When: route admission validates host and declared Reactant configurations.
    admit_ops = (
        core._runner_admit_train_step_execution,
        core._runner_admit_apply_execution,
        core._runner_admit_reset_execution,
    )
    # Then: host execution is refused and declared routes require the Reactant environment.
    for admit in admit_ops
        @test_throws RunnerError admit(failing, base.execution_configuration)
        @test_throws RunnerError "requires its declared environment environments/reactant" admit(
            failing,
            reactant_configuration.execution_configuration,
        )
    end

    # Unexpected exceptions from native apply/reset/train ports map to typed RunnerErrors.
    apply_request_obj = parse_request(
        core._canonical_json(RunnerTestSupport.request_document(verb = "apply-optimizer")),
    )
    apply_error = captured_test_failure(
        () -> core._runner_apply_execution_candidate(
            failing,
            apply_request_obj,
            base,
            (; parameters = nothing, input_sha256 = "", target_sha256 = ""),
            (; state = nothing),
            nothing,
        ),
    )
    @test apply_error isa RunnerError &&
          apply_error.code === :apply_optimizer_execution_failed

    train_request_obj = parse_request(
        core._canonical_json(RunnerTestSupport.request_document(verb = "train-step")),
    )
    train_error = captured_test_failure(
        () -> core._runner_native_training_products(
            failing,
            train_request_obj,
            base,
            (; artifacts = Dict(), admitted = nothing),
        ),
    )
    @test train_error isa RunnerError &&
          first(core._runner_optimizer_error_class(train_error, "train-step")) == 1

    reset_request_obj = parse_request(
        core._canonical_json(RunnerTestSupport.request_document(verb = "reset-neurons")),
    )
    reset_error = captured_test_failure(
        () -> core._runner_native_training_products(
            failing,
            reset_request_obj,
            base,
            (; admitted = nothing, reset_request = nothing),
        ),
    )
    @test reset_error isa RunnerError &&
          reset_error.code === :reset_neurons_execution_failed
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
