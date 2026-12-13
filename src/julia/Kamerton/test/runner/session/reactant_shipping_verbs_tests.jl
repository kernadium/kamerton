function _reactant_shipping_runner_context(reactant_route::String)
    provider_id = _reactant_provider_id(reactant_route)
    execution = declared_reactant_test_execution(provider_id)
    executor = KamertonReactantHost._RunnerReactantExecutor(
        (req, cfg, srcs) -> reactant_loaded_native_port(
            req,
            cfg,
            srcs,
            ("julia", "src/julia/Kamerton/bin/reactant.jl");
            prepare_session = hasproperty(srcs, :session_preparation),
        ),
    )
    return (; execution, executor)
end

@testset "Should execute all shipping Julia Reactant verbs, cyclic sessions, and session-prepare contracts when Reactant runs" begin
    # Given: the shipping Julia Reactant route and executor for the active Reactant backend
    reactant_route = _require_reactant_route(ENV)
    ctx = _reactant_shipping_runner_context(reactant_route)
    assert_loaded_model_independence(
        REACTANT_EXTENSION.ReactantComputeBackend(reactant_route),
        ctx.execution,
    )

    # When: all 11 verbs, cyclic --session train, and ComputeTrainOwner session-prepare execute
    assert_shipping_runner_all_verbs(
        ctx.executor,
        ctx.execution;
        is_reactant = true,
        expect_selftest_roster = (reactant_route == "rocm"),
    )
    assert_reactant_cpu_session_prepare_contract(REACTANT_EXTENSION, ctx.execution)
    assert_reactant_unified_diagnostic_capture(
        ctx.executor,
        REACTANT_EXTENSION,
        ctx.execution,
    )

    # Then: the observed shipping execution matches the active Reactant route
    @test ctx.execution.backend_id == "reactant_xla"
end

@testset "Should refuse inspect, FP16 dtypes, and undeclared providers when Julia Reactant runs" begin
    # Given: the shipping Julia Reactant route and executor for the active Reactant backend
    ctx = _reactant_shipping_runner_context(_require_reactant_route(ENV))

    # When: inspect, FP16 capabilities, and undeclared-provider capabilities are dispatched
    assert_shipping_runner_refusals(ctx.executor, ctx.execution)

    # Then: the shipping route remains bound to Julia
    @test ctx.execution.engine_id == "julia"
end
