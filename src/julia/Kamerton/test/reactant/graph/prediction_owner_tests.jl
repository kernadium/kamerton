isdefined(@__MODULE__, :reactant_loaded_native_port) || include("../../../bin/reactant.jl")

@testset "Should reuse prepared weights when a GPU Reactant owner predicts independent basis outputs" begin
    # Given: a nontrivial two-wide graph with independently derived exact output literals.
    route = only(
        row["resolved_execution"] for
        row in Kamerton._runner_training_state_residency("julia") if
        row["resolved_execution"]["provider_id"] == "reactant_project_owned_optimizer"
    )
    execution =
        Kamerton._execution_from_json(Kamerton._parse_json(Kamerton._canonical_json(route)))
    fixture = Kamerton._runner_prediction_support_fixture(execution)
    owner = load_prediction(fixture.configuration, fixture.parameters)
    weights = owner.params
    compiled = owner.executable
    @test compiled !== nothing
    @test Kamerton._prediction_prepared_identity(owner) === weights
    @test owner.completed_count == 0
    @test fieldtype(typeof(owner), :executable) !== Any
    # When: application code completes two cycles on the same loaded model.
    for ordinal = 1:4
        result = predict!(owner, fixture.inputs[mod1(ordinal, 2)])
        # Then: independent exact outputs, weight and executable identities remain correct.
        @test Tuple(Float32.(vec(Array(result)))) == fixture.expected[mod1(ordinal, 2)]
        @test owner.completed_count == UInt64(ordinal)
        @test owner.params === weights
        @test owner.executable === compiled
        @test Kamerton._prediction_prepared_identity(owner) === weights
    end
    # A GPU capability claim must come from the physical target and its actual prediction probe.
    context = REACTANT_EXTENSION._reactant_compute_observe_target(fixture.configuration)
    evidence = REACTANT_EXTENSION._reactant_probe_resident_forward(
        context.observation,
        (; backend_id = "rocm", prediction_fixture = () -> fixture),
    )
    @test evidence.value == execution.device_id
    rows = evidence.resident_forward_sequence
    implemented =
        only(row["resolved_execution"] for row in rows if row["status"] == "implemented")
    @test implemented == route
    @test all(row -> row["status"] in ("implemented", "not_started"), rows)
end

@testset "Should preserve actual GPU prediction bytes when Reactant RUN prefixes declare maximum=$declared" for (
    declared,
    counts,
) in (
    (3, (1, 2)),
    (7, (1, 1)),
)
    # Given: the declared GPU owner and two independently discriminating input values.
    route = only(
        row["resolved_execution"] for
        row in Kamerton._runner_training_state_residency("julia") if
        row["resolved_execution"]["provider_id"] == "reactant_project_owned_optimizer"
    )
    execution =
        Kamerton._execution_from_json(Kamerton._parse_json(Kamerton._canonical_json(route)))
    fixture = Kamerton._runner_prediction_support_fixture(execution)
    request = native_session_test_request(fixture.configuration, "forward")
    sources = (;
        parameters = fixture.parameters,
        inputs = fixture.inputs,
        forward_count = declared,
    )
    admissions = Ref(0)
    function native_port(request, configuration, sources)
        admissions[] += 1
        return withenv(
            "KAMERTON_SOURCE_COMMIT" => get(
                ENV,
                "KAMERTON_SOURCE_COMMIT",
                "0123456789abcdef0123456789abcdef01234567",
            ),
            "KAMERTON_SOURCE_TREE" => get(
                ENV,
                "KAMERTON_SOURCE_TREE",
                "89abcdef0123456789abcdef0123456789abcdef",
            ),
        ) do
            reactant_loaded_native_port(
                request,
                configuration,
                sources,
                ("julia", "src/julia/Kamerton/bin/reactant.jl");
                prepare_session = hasproperty(sources, :session_preparation),
            )
        end
    end
    executor = KamertonReactantHost._RunnerReactantExecutor(native_port)
    operation = Kamerton._runner_prepare_forward_session(
        executor,
        request,
        fixture.configuration,
        sources,
    )
    owner = getfield(operation.run, :owner)
    compiled = owner.executable
    prepared_params = owner.params
    @test owner isa Kamerton.ComputePredictionOwner
    @test compiled !== nothing
    @test owner.completed_count == 0
    @test admissions[] == 1
    # When: completed RUNs stop at either the entire allowance or a shorter positive prefix.
    completed = [operation.run(count) for count in counts]
    @test admissions[] == 1
    @test owner.executable === compiled && owner.params === prepared_params
    result = operation.finish()
    actual_sources = merge(sources, (; forward_count = sum(counts)))
    ordinary = Kamerton._runner_native_products(
        executor,
        request,
        fixture.configuration,
        actual_sources,
    )
    repeated = Kamerton._runner_native_products(
        executor,
        request,
        fixture.configuration,
        actual_sources,
    )
    # Then: the unchanged ordinary serializer receives the same final completed device output.
    @test completed == [1, sum(counts)]
    @test operation.work_limit == declared && owner.completed_count == sum(counts)
    @test result.exit_code == 0
    @test only(result.outputs).bytes == only(ordinary).bytes == only(repeated).bytes
    @test admissions[] == 3 # Every ordinary request re-enters the actual capability authority path.
end

@testset "Should publish the independent last input when ordinary Reactant completes a full cyclic sequence" begin
    # Given: K=3 and N=7, so a shortened one-cycle prefix ends on a different input.
    route = only(
        row["resolved_execution"] for
        row in Kamerton._runner_training_state_residency("julia") if
        row["resolved_execution"]["provider_id"] == "reactant_project_owned_optimizer"
    )
    execution =
        Kamerton._execution_from_json(Kamerton._parse_json(Kamerton._canonical_json(route)))
    fixture = Kamerton._runner_prediction_support_fixture(execution)
    third = native_tensor_view(
        reshape(Float32[0, -1], 1, 2);
        transform = NormalizedLayoutTransform((UInt8(0), UInt8(1)), (UInt64(1), UInt64(1))),
    )
    sources = (;
        parameters = fixture.parameters,
        inputs = [fixture.inputs; [third]],
        forward_count = 7,
    )
    # When: the ordinary Reactant sequence itself, not only the library owner, executes.
    records =
        REACTANT_EXTENSION._reactant_runner_forward_sequence(fixture.configuration, sources)
    # Then: only the final two-element BF16 output is published, with independent exact bits.
    @test length(records) == 1
    @test Kamerton._payload_bytes(only(records)) == UInt8[0x40, 0x41, 0xe0, 0x41]
    # A correctly shaped host allocation must never substitute for a completed device result.
    shape = Tuple(Int.(only(records).shape))
    host_substitute = zeros(Core.BFloat16, shape)
    failure = captured_test_failure(
        () -> REACTANT_EXTENSION._reactant_runner_sequence_record(
            fixture.configuration,
            host_substitute,
        ),
    )
    @test failure isa EngineError && failure.code === :gradient_inventory_mismatch
    @test Kamerton._runner_operation_error_class(failure, "forward") ==
          (1, "forward_execution_failed")
end
