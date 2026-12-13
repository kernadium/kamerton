@testset "Should retain eleven execution fields when the declared Julia routes are serialized" begin
    # Given: the three registered Julia routes, with no backend import or numerical execution.
    core = Kamerton
    names = (
        :engine_id,
        :backend_id,
        :provider_id,
        :configuration_id,
        :target_id,
        :device_id,
        :master_dtype,
        :compute_dtype,
        :accumulation_dtype,
        :storage_dtype,
        :materialization_permission,
    )
    @test fieldnames(ExecutionConfiguration) == names
    routes = core._runner_declared_execution_routes("julia"; include_not_started = true)
    @test Set(route["provider_id"] for route in routes) == Set((
        "julia_project_owned_blas",
        "reactant_project_owned_cpu_optimizer",
        "reactant_project_owned_optimizer",
    ))
    for route in routes
        # When: an ordinary closed execution object passes through its actual decoder.
        execution = core._runner_execution(core._parse_json(core._canonical_json(route)))
        # Then: all schema fields survive and no extra selector is emitted.
        @test !hasproperty(execution, :execution_mode)
        @test length(route) == 11
        @test core._canonical_json(core._execution_object(execution)) ==
              core._canonical_json(route)
    end
end

@testset "Should refuse a repeatability setting when the ordinary execution decoder sees it" begin
    # Given: each declared engine route with one injected caller-selectable repeatability member.
    core = Kamerton
    routes = core._runner_declared_execution_routes("julia"; include_not_started = true)
    @test !isempty(routes)
    for execution in routes
        execution["repeatability"] = "repeatable"
        # When: the actual public requested-execution decoder consumes that closed object.
        failure = try
            core._runner_execution(core._parse_json(core._canonical_json(execution)))
            nothing
        catch error
            error
        end
        # Then: closed-shape refusal, not an unrelated dtype/backend failure, explains rejection.
        @test failure isa RunnerError
        @test failure.code === :invalid_request
        @test failure.message == "execution_configuration fields are incomplete or unknown"
    end
end

@testset "Should refuse an unknown selector when an execution object carries an extra field [$selector]" for selector in
                                                                                                             (
    "strict",
    "performance",
    "repeatable",
)
    # Given: a valid declared route with one extra caller-authored selector.
    core = Kamerton
    route = first(core._runner_declared_execution_routes("julia"))
    route["execution_mode"] = selector
    # When: the actual request/configuration execution decoder sees that field.
    # Then: it refuses the closed shape, rather than treating the selector as a default or alias.
    @test_throws RunnerError core._runner_execution(
        core._parse_json(core._canonical_json(route)),
    )
end

@testset "Should disclose no assessment when default repeatability is projected for each Julia route" begin
    # Given: discovery has executed neither two independent comparisons nor a paired cost test.
    core = Kamerton
    # When: the same source declaration used by capabilities produces its assessment rows.
    rows = core._runner_repeatability("julia")
    parsed = core._parse_json(core._canonical_json(rows))
    # Then: all declared routes remain covered without fabricating a pass or mismatch.
    @test !isempty(rows)
    @test length(rows) == length(core._runner_training_state_residency("julia"))
    @test all(
        row -> row["declaration"] == "repeatable" && row["status"] == "not_assessed",
        rows,
    )
    @test core._runner_validate_repeatability(parsed, "julia") === nothing
    @test all(row -> !haskey(row["resolved_execution"], "execution_mode"), rows)
end

@testset "Should refuse unsupported assessment claims when repeatability discovery has no evidence [$field,$claim]" for (
    field,
    claim,
) in (
    ("declaration", "not_repeatable"),
    ("status", "matched"),
    ("status", "unsupported"),
)
    # Given: a complete default discovery result and no actual mismatch or backend-option evidence.
    core = Kamerton
    rows = core._runner_repeatability("julia")
    rows[1][field] = claim
    # When: an unsupported assertion is inserted into the otherwise authenticated route roster.
    # Then: the existing result boundary refuses it instead of deriving a verdict from timing noise.
    @test_throws RunnerError core._runner_validate_repeatability(
        core._parse_json(core._canonical_json(rows)),
        "julia",
    )
end

@testset "Should retire private mode carriers when conversion and finite bindings are constructed" begin
    # Given: unchanged direct conversion and finite-validation mechanisms.
    core = Kamerton
    conversion = core._ConversionBindingRequest(core.FP64, core.FP32)
    finite =
        core._FiniteValidationBindingRequest(core.FP32, "edge.fixture", "fixture_operation")
    # When: their provider request carriers are constructed without a graph selector.
    # Then: identities contain only actual means; extra positional selectors are not accepted.
    @test fieldnames(typeof(conversion)) == (:source_dtype, :destination_dtype)
    @test fieldnames(typeof(finite)) == (:dtype, :consumer_edge_id, :operation_id)
    @test_throws MethodError core._ConversionBindingRequest(core.FP64, core.FP32, :strict)
    @test_throws MethodError core._FiniteValidationBindingRequest(
        core.FP32,
        :strict,
        "edge.fixture",
        "fixture_operation",
    )
end

@testset "Should preserve exit three when a mode-less finite binding rejects a nonfinite value" begin
    # Given: an authenticated opaque finite binding with unchanged actual input checks.
    core = Kamerton
    request =
        core._FiniteValidationBindingRequest(core.FP32, "edge.fixture", "fixture_operation")
    binding = core._resolve_finite_validation_binding(
        request;
        provider_identity = "fixture.provider",
    ).value.binding
    # When: that binding consumes a nonfinite source value.
    failure = try
        validate_finite(Float32(Inf), binding)
        nothing
    catch error
        error
    end
    # Then: it remains a numerical failure on the ordinary route, never an optional mode behavior.
    @test failure isa DataTypeError
    @test failure.code === :non_finite
    @test core._runner_operation_error_class(failure, "forward") == (3, "non_finite")
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should authenticate both route declarations when the capability result carries repeatability" begin
    # Given: the two source-owned discovery rosters and no vendor runtime or retained assessment.
    core = Kamerton
    result = Dict{String,Any}(
        "training_state_residency" => core._runner_training_state_residency("julia"),
        "repeatability" => core._runner_repeatability("julia"),
    )
    parsed(value) = Dict(core._parse_json(core._canonical_json(value)).members)
    # When: the exact combined admission seam used by the public capability result executes.
    @test core._runner_validate_route_declarations(parsed(result), "julia") === nothing
    repeatability = deepcopy(result)
    repeatability["repeatability"][1]["status"] = "matched"
    residency = deepcopy(result)
    residency["training_state_residency"][1]["status"] = "unsupported"
    # Then: neither newly asserted assessment nor invalid preexisting residency escapes validation.
    @test_throws RunnerError core._runner_validate_route_declarations(
        parsed(repeatability),
        "julia",
    )
    @test_throws RunnerError core._runner_validate_route_declarations(
        parsed(residency),
        "julia",
    )
end
