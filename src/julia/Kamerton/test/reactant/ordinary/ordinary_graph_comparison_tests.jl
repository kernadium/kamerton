# Actual producer outputs judged externally; no engine-selftest tolerance grading.
if REACTANT_OPTIMIZER_TEST_BACKEND == "rocm"
    isdefined(@__MODULE__, :assert_calibrated_comparison_pass) ||
        include("../../calibrated/calibrated_graph_test_support.jl")
    isdefined(@__MODULE__, :ordinary_phase_graph_fixture) ||
        include("ordinary_phase_cli_test_support.jl")
    isdefined(@__MODULE__, :with_public_initialization_output) ||
        include("../../runner/initialization/public_initialization_test_support.jl")
    include("public_backward_tests.jl")

    @testset "Should reproduce the reference initialization when the public ROCm route opens BF16 case 1a" begin
        # Given: the canonical model, its graph-only seed and the paths named by its record.
        golden = reactant_canonical_case("1a")
        configuration = configuration_identity_replace(
            reactant_canonical_graph_configuration(golden);
            workload = nothing,
            optimizer = nothing,
        )
        request, inputs =
            initialization_request(configuration; outputs = initialization_graph_outputs())
        # Initialization is host-owned even for a GPU request; it must not call a GPU math port.
        executor = KamertonReactantHost._RunnerReactantExecutor(
            (args...) ->
                error("graph-only initialization entered the native math port"),
        )

        # When: in-process initialization and a fresh public executable receive the same request.
        result = Kamerton._execute_runner_request(executor, request, inputs)
        @test result.exit_code == 0
        @test Kamerton._authenticate_runner_result(request, result, nothing) === nothing
        with_public_initialization_output(request, inputs) do directory, report_path
            # Then: both artifacts match the independent reference and the whole report repeats.
            @test Tuple(output.reference.name for output in result.outputs) ==
                  ("initial_parameters", "initialization_record")
            report = read(joinpath(directory, report_path))
            @test report == Kamerton._runner_bytes(result.report_bytes)
            report_fields = initialization_members(initialization_json(report))
            @test initialization_members(report_fields["resolved_execution"])["device_id"] ==
                  request.requested_execution.device_id
            parameters, record = result.outputs
            read_output(output) = read(joinpath(directory, output.reference.path))
            @test read_output(parameters) ==
                  Kamerton._runner_bytes(parameters.bytes) ==
                  golden["initial_parameters"][1]
            record_bytes = read_output(record)
            @test record_bytes == Kamerton._runner_bytes(record.bytes)
            @test bytes2hex(Kamerton.sha256(record_bytes)) ==
                  first(INITIALIZATION_CANONICAL_GRAPH_RECORDS["1a"])
        end
    end

    function ordinary_graph_comparison_products(roster, phase)
        core = Kamerton
        fixture = ordinary_phase_graph_fixture(roster, phase)
        forward_fixture = fixture.forward_reference
        backward_fixture = calibrated_graph_fixture(roster, phase, "backward")
        configuration = fixture.configuration
        sources = core._runner_graph_sources(configuration, Tuple(values(fixture.initial)))
        executor = reactant_native_products_executor()
        owned = core._runner_owned_native_sources(executor, nothing, configuration, sources)
        parameter_bytes = write_tensor_pack(core._engine_state_records(sources.parameters))
        first_forward = REACTANT_EXTENSION._reactant_runner_cached_forward_products(
            configuration,
            owned,
        )
        first_backward =
            REACTANT_EXTENSION._reactant_runner_backward_products(configuration, owned)
        first = (
            calibrated_graph_observation(forward_fixture, first_forward),
            calibrated_graph_observation(backward_fixture, first_backward),
        )
        first_bytes = map(write_tensor_pack, first)
        repeated_forward = REACTANT_EXTENSION._reactant_runner_cached_forward_products(
            configuration,
            owned,
        )
        repeated_backward =
            REACTANT_EXTENSION._reactant_runner_backward_products(configuration, owned)
        repeated = (
            calibrated_graph_observation(forward_fixture, repeated_forward),
            calibrated_graph_observation(backward_fixture, repeated_backward),
        )
        return (;
            first_bytes,
            repeated_bytes = map(write_tensor_pack, repeated),
            before = parameter_bytes,
            after = write_tensor_pack(core._engine_state_records(sources.parameters)),
            transports = (
                calibrated_graph_phase_input(forward_fixture, first[1]),
                calibrated_graph_phase_input(backward_fixture, first[2]),
            ),
        )
    end

    @testset "Should independently judge ordinary Julia graph roles when authenticated native phases execute" begin
        # Given: 15 independent retained phase contexts, not one continuous trajectory.
        cases = CALIBRATED_GRAPH_PHASES
        # When: each ordinary forward/backward executes twice and the existing judge runs.
        products = Tuple(
            ordinary_graph_comparison_products(roster, phase) for (roster, phase) in cases
        )
        results = calibrated_graph_judge(
            Tuple(transport for product in products for transport in product.transports),
        )
        # Then: own-route repeats remain exact and every unresolved accuracy role stays visible.
        @test length(results) == 30
        # Case 2a adds one forward and four gradient roles on each of four applies.
        @test sum(length(result["comparisons"]) for result in results) == 274
        for product in products
            @test product.first_bytes == product.repeated_bytes
            @test product.before == product.after
        end
        for result in results
            assert_calibrated_comparison_pass(result)
        end
        println(
            "JULIA_ORDINARY_GRAPH_COMPARISONS ",
            String(Kamerton._canonical_json(results)),
        )
    end

    @testset "Should publish uncached output and loss when [$roster] runs" for roster in
                                                                               ("1a", "1b")
        # Given: canonical parameters, inputs and targets for MSE or cross-entropy.
        fixture = ordinary_phase_graph_fixture(roster, "phase01")
        expected = only(
            record for
            record in calibrated_graph_fixture_records(fixture.forward_reference) if
            record.name in ("prediction", "logits")
        )

        # When: ordinary dispatch runs forward with no request for an activation cache.
        published = reactant_canonical_lifecycle_dispatch(
            fixture.configuration,
            "forward",
            "rocm-forward-$roster",
            fixture.initial;
            roles = reactant_tensor_roles(("output", "loss")),
        )

        # Then: judge the published output against the reference, not a CPU engine.
        report =
            initialization_members(initialization_json(codeunits(published.report.bytes)))
        @test Tuple(initialization_members(row)["name"] for row in report["outputs"]) ==
              ("output", "loss")
        output = only(ordinary_trajectory_pack(published.outputs["output"]))
        loss = only(ordinary_trajectory_pack(published.outputs["loss"]))
        @test output.name == "output"
        @test output.dtype === expected.dtype && output.shape == expected.shape
        @test loss.name == "loss" && loss.dtype === Kamerton.FP32 && loss.shape == ()
        judgment = calibrated_published_graph_judgment(
            roster,
            "phase01",
            "forward",
            Dict("output_projection" => output),
        )
        assert_calibrated_comparison_pass(judgment)
        reference = calibrated_graph_fixture(roster, "phase01", "backward")
        expected_loss = only(
            record for record in calibrated_graph_fixture_records(reference) if
            record.name == "loss"
        )
        # A distance for the published loss is a diagnostic, not a second accuracy verdict.
        differences = stored_float_distances(output, expected)
        println(
            "JULIA_ROCM_FORWARD $roster/bf16 output_exact=",
            count(iszero, differences),
            "/",
            length(differences),
            " loss_distance=",
            only(stored_float_distances(loss, expected_loss)),
        )
    end
end
