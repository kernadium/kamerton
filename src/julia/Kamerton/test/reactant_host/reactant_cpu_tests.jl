isdefined(@__MODULE__, :RunnerTestSupport) ||
    include("../runner/execution/runner_test_support.jl")

@testset "Should admit declared CPU session ownership and refuse foreign or Q8 CPU sessions when preparing a Reactant session" begin
    # Given: declared CPU execution, a foreign execution, and a blockwise-Q8 CPU configuration.
    calls = Ref(0)
    native_port(request, _, sources) =
        (calls[] += 1; (request.verb, sources.session_preparation))
    executor = KamertonReactantHost._RunnerReactantExecutor(native_port)
    cpu_execution = reactant_cpu_test_execution()
    model = ModelConfiguration(;
        input_width = 64,
        model_width = 64,
        intermediate_width = 64,
        block_count = 1,
        output_width = 64,
        output_bias = false,
        rms_epsilon = 1.0e-5,
    )
    template = canonical_configuration_record(; include_optimizer = true)
    make_configuration(execution, optimizer_variant) = configuration_identity_replace(
        template;
        model,
        execution,
        optimizer = configuration_identity_optimizer(
            template.optimizer_configuration;
            optimizer_variant,
        ),
    )
    function session_request(verb)
        document = RunnerTestSupport.request_document(; verb)
        document["requested_execution"] =
            RunnerTestSupport.execution_document(cpu_execution)
        return parse_request(Kamerton._canonical_json(document))
    end
    forward_request = session_request("forward")
    train_request = session_request("train")
    # When: declared CPU forward and AdamW32 training sessions prepare through the runner.
    adamw32 = make_configuration(cpu_execution, :adamw32)
    @test Kamerton._runner_prepare_forward_session(
        executor,
        forward_request,
        adamw32,
        (;),
    ) == ("forward", true)
    @test Kamerton._runner_prepare_training_session(
        executor,
        train_request,
        adamw32,
        (;),
    ) == ("train", true)
    # Then: declared CPU sessions enter the native port while foreign or Q8 ones refuse.
    foreign_document = RunnerTestSupport.execution_document(cpu_execution)
    foreign_document["provider_id"] = "foreign_provider"
    foreign_json = Kamerton._parse_json(Kamerton._canonical_json(foreign_document))
    foreign = make_configuration(Kamerton._runner_execution(foreign_json), :adamw32)
    for (prepare, request) in (
        (Kamerton._runner_prepare_forward_session, forward_request),
        (Kamerton._runner_prepare_training_session, train_request),
    )
        @test_throws RunnerError prepare(executor, request, foreign, (;))
    end
    quantized = make_configuration(cpu_execution, :hybrid_blockwise_adamw8bit)
    quantized_failure = captured_test_failure(
        () -> Kamerton._runner_prepare_training_session(
            executor,
            train_request,
            quantized,
            (;),
        ),
    )
    @test quantized_failure isa CapabilityRefused
    @test quantized_failure.message == KamertonReactantHost._REACTANT_CPU_Q8_REFUSAL
    @test calls[] == 2
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should retain authenticated 2a lifecycle inputs when CPU fixtures are prepared" begin
    # Given: the existing canonical helpers and no imported vendor runtime
    core = Kamerton
    fixture = reactant_host_lifecycle_fixture()
    # When: the source-declared CPU execution constructs the unchanged AdamW32 fixture
    admitted = with_reactant_host_lifecycle_inputs(
        fixture,
        "2a",
        "cpu-2a-host";
        backend = "cpu",
    ) do prepared
        (; golden, configuration, initial, batches, request, inputs) = prepared
        original = Base.invokelatest(
            getfield(fixture, :reactant_canonical_graph_configuration),
            golden,
        )
        # Then: only execution changes; inputs authenticate without importing a vendor runtime.
        @test configuration.model_configuration == original.model_configuration
        @test configuration.workload_configuration == original.workload_configuration
        @test configuration.optimizer_configuration == original.optimizer_configuration
        @test configuration.optimizer_configuration.optimizer_variant === :adamw32
        @test core._execution_object(configuration.execution_configuration) ==
              core._execution_object(reactant_cpu_test_execution())
        @test core._authenticate_dispatch_inputs(request, inputs) == inputs
        @test core._runner_train_roles(request.inputs) == ("00000000", "00000001")
        for ordinal in ("00000000", "00000001"), role in ("input", "target")
            @test batches["step_$(ordinal)_$role"].bytes == initial[role].bytes
            @test batches["step_$(ordinal)_$role"].reference.sha256 ==
                  initial[role].reference.sha256
        end
        # The helper keeps environments/reactant active while it runs, so the admitted route
        # passes ordinary admission here: the positive control for the refusal below.
        @test KamertonReactantHost._runner_reactant_route(
            configuration.execution_configuration,
        )
        @test core._runner_admit_ordinary(
            KamertonReactantHost._RunnerReactantExecutor(nothing),
            request,
        ) isa core.ConfigurationRecord
        @test KamertonReactantHost._runner_admit_reactant_execution(
            configuration.execution_configuration,
        ) === nothing
        @test !isdefined(fixture, :Reactant)
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
        (; request, configuration)
    end
    # Back in this host lane's own environment, the same admitted route requires its declared
    # environment, which this lane lacks.
    @test_throws RunnerError "requires its declared environment environments/reactant" core._runner_admit_ordinary(
        KamertonReactantHost._RunnerReactantExecutor(nothing),
        admitted.request,
    )
    @test_throws RunnerError "requires its declared environment environments/reactant" KamertonReactantHost._runner_admit_reactant_execution(
        admitted.configuration.execution_configuration,
    )
end

@testset "Should keep CPU disclosure separate from activation when declared training modes are selected" begin
    # Given: the existing CPU/GPU declarations, with no imported vendor runtime
    core = Kamerton
    routes = reactant_test_routes()
    fixture = Module(gensym(:ReactantTrainingModeFixture))
    Core.eval(fixture, :(using Kamerton))
    Core.eval(
        fixture,
        :(
            const _runner_reactant_backend =
                $(KamertonReactantHost._runner_reactant_backend)
        ),
    )
    source =
        read(joinpath(@__DIR__, "../../ext/runtime/reactant_compile_options.jl"), String)
    pos = firstindex(source)
    while pos <= lastindex(source)
        expr, pos = Meta.parse(source, pos)
        if expr isa Expr &&
           expr.head == :(=) &&
           expr.args[1] isa Expr &&
           expr.args[1].args[1] == :_reactant_bfloat16_graph_execution_fields_match
            Core.eval(fixture, expr)
            break
        end
    end
    matches = getfield(fixture, :_reactant_bfloat16_graph_execution_fields_match)
    fields_match = KamertonReactantHost._runner_reactant_training_fields_match
    target_source =
        read(joinpath(@__DIR__, "../../ext/runner/reactant_runner_training.jl"), String)
    target_predicate, _ = Meta.parse(target_source, 1)
    Core.eval(fixture, target_predicate)
    admit_target = getfield(fixture, :_reactant_runner_admit_training_target)
    # When: the same field predicate used by the extension checks each declared mode
    for route in routes
        execution = core._runner_execution(core._parse_json(core._canonical_json(route)))
        cpu = execution.device_id == "cpu"
        # Then: field matching selects every declared route; disclosure stays separate.
        @test !hasproperty(execution, :execution_mode)
        @test KamertonReactantHost._runner_reactant_training_fields_match(execution)
        @test Base.invokelatest(matches, execution, fields_match)
        @test KamertonReactantHost._runner_reactant_route(execution)
        backend = cpu ? "cpu" : "rocm"
        scheme = cpu ? core._RUNNER_HOST_TARGET_SCHEME : core._RUNNER_DEVICE_TARGET_SCHEME
        value = cpu ? core._runner_host_target_value() : execution.device_id
        observation = (; scheme, value)
        @test core._runner_capability_route_scheme(execution) == scheme
        @test Base.invokelatest(admit_target, execution, backend, observation) === nothing
        @testset "Should refuse substituted targets when resident metadata changes [$id]" for (
            id,
            selected,
            observed,
            reason,
        ) in (
            (
                "backend-first",
                cpu ? "rocm" : "cpu",
                (; scheme = "wrong", value = "wrong"),
                "reactant_backend_substituted",
            ),
            (
                "scheme",
                backend,
                (; scheme = "wrong", value),
                "target_identity_not_observed",
            ),
            ("value", backend, (; scheme, value = "wrong"), "target_identity_not_observed"),
        )
            # Given: the declared route and one substituted target field
            # When: the owning runner checks the resident target
            # Then: backend admission precedes target identity refusal
            @test_throws CapabilityRefused reason Base.invokelatest(
                admit_target,
                execution,
                selected,
                observed,
            )
        end
        wrong = copy(route)
        wrong["provider_id"] = "foreign_provider"
        substituted = core._runner_execution(core._parse_json(core._canonical_json(wrong)))
        @test !KamertonReactantHost._runner_reactant_training_fields_match(substituted)
        @test !Base.invokelatest(matches, substituted, fields_match)
        @test_throws CapabilityRefused "backend_unsupported" KamertonReactantHost._runner_reactant_backend(
            substituted,
        )
        @test_throws CapabilityRefused "backend_unsupported" core._runner_capability_route_scheme(
            substituted,
        )
    end
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should select shared traced bodies when a declared CPU or GPU route is prepared" begin
    # Given: only source-declared CPU and GPU declared routes.
    routes = reactant_test_routes()
    executions = map(routes) do route
        Kamerton._runner_execution(Kamerton._parse_json(Kamerton._canonical_json(route)))
    end

    # When: the private body selector resolves the existing provider/device seam without a runtime
    @test Set(execution.device_id for execution in executions) == Set(("cpu", "gfx1151"))
    for execution in executions
        backend = KamertonReactantHost._runner_reactant_backend(execution)
        # Then: both share the traced body and must retain their own authenticated client.
        @test backend == (execution.device_id == "cpu" ? "cpu" : "rocm")
        @test KamertonReactantHost._runner_reactant_route(execution)
    end
    for (field, value) in (
        ("device_id", "other-device"),
        ("provider_id", "julia_project_owned_blas"),
        ("engine_id", "unregistered_engine"),
        ("configuration_id", "other-profile"),
    )
        corrupted = copy(first(routes))
        corrupted[field] = value
        execution = Kamerton._runner_execution(
            Kamerton._parse_json(Kamerton._canonical_json(corrupted)),
        )
        @test_throws CapabilityRefused "backend_unsupported" KamertonReactantHost._runner_reactant_backend(
            execution,
        )
        @test_throws CapabilityRefused "backend_unsupported" Kamerton._runner_capability_route_scheme(
            execution,
        )
    end
    residency = Kamerton._runner_training_state_residency("julia")
    @test only(
        row["status"] for row in residency if
        row["resolved_execution"]["provider_id"] == "reactant_project_owned_cpu_optimizer"
    ) == "implemented"
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
