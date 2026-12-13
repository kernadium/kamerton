# Test-only synthetic envelopes exercise the resolved comparator API, not route
# qualification. Production Julia bindings remain empty and reports NoEvidence.
function selftest_unit_resolution(asset)
    requirements = Kamerton._tolerance_requirements(asset["route_envelope_requirements"])
    keys = unique(
        (row.function_family, first(row.ulp_coefficients).evaluation_dtype) for
        row in requirements
    )
    admitted = Tuple(
        (;
            catalog_route_id = "unit-" * family * "-" * dtype,
            function_envelopes = ((;
                function_family = family,
                evaluation_dtype = dtype,
                maximum_error_ulps = 0.0,
            ),),
        ) for (family, dtype) in keys
    )
    bindings = Tuple(
        (;
            requirement_id = row.requirement_id,
            catalog_route_id = "unit-" *
                               row.function_family *
                               "-" *
                               first(row.ulp_coefficients).evaluation_dtype,
        ) for row in requirements
    )
    return bindings, admitted
end

@testset "Should retain exact finite norm and BF16 predicates [julia-selftest-tol] when the retained norm and BF16 controls execute" begin
    # Given: FP32 numeric witnesses with their original tolerance bounds.
    core = Kamerton
    # When: the existing norm and BF16 predicates evaluate retained inputs
    # Then: retain exact finite norm and BF16 predicates [julia-selftest-tol]
    @test core._tolerance_upper_norm([3.0, 4.0]) == 5.0
    @test core._tolerance_norm_is_covered(5.0, [3.0, 4.0])
    @test !core._tolerance_norm_is_covered(prevfloat(5.0), [3.0, 4.0])
    @test core._tolerance_upper_norm([nextfloat(0.0)]) == nextfloat(0.0)
    @test core._tolerance_upper_sum(1.0, eps(1.0)/2) == nextfloat(1.0)
    @test core._tolerance_upper_product(nextfloat(1.0), nextfloat(1.0)) >=
          nextfloat(nextfloat(1.0))
    @test_throws DiagnosticError core._tolerance_upper_norm([Inf])
    @test_throws DiagnosticError core._tolerance_upper_sum(true, 0.0)
    passed =
        core._tolerance_numeric_diagnostic("boundary", [3.0, 4.0], [6.0, 8.0], 5.0, nothing)
    @test passed.passed
    @test passed.relative_limit === nothing
    @test passed.first_violating_flat_index === nothing
    @test passed.bf16_mismatch_count === nothing
    failed = core._tolerance_numeric_diagnostic(
        "boundary",
        [3.0, 4.0],
        [6.0, 8.0],
        prevfloat(5.0),
        nothing,
    )
    @test failed.failure_reason_ids == ("normwise_limit",)
    @test failed.first_violating_flat_index == 1
    gate = (; permitted_count = 0, maximum_non_exempt_code_distance = 2)
    discrete = core._tolerance_numeric_diagnostic(
        "bf16",
        [0.0, 1.0],
        [0.0, 1.0],
        0.0,
        nothing;
        golden_codes = UInt16[0x0000, 0x3f80],
        candidate_codes = UInt16[0x8000, 0x3f83],
        gate,
    )
    @test discrete.bf16_mismatch_count == 2
    @test discrete.maximum_nonexempt_bf16_code_distance == 3
    @test discrete.failure_reason_ids ==
          ("bf16_mismatch_count", "bf16_non_exempt_code_distance")
    @test discrete.first_violating_flat_index == 1
    exempt = core._tolerance_numeric_diagnostic(
        "bf16",
        [0.0, 1.0],
        [0.0, 1.0],
        0.0,
        nothing;
        golden_codes = UInt16[0x0000, 0x3f80],
        candidate_codes = UInt16[0x8000, 0x3f83],
        gate,
        exempt = (1,),
    )
    @test exempt.maximum_nonexempt_bf16_code_distance == 0
    @test exempt.bf16_mismatch_count == 2
    @test exempt.failure_reason_ids == ("bf16_mismatch_count",)
    @test exempt.first_violating_flat_index == 0
    nonfinite = core._tolerance_numeric_diagnostic("nonfinite", [0.0], [Inf], 0.0, nothing)
    @test nonfinite.failure_reason_ids == ("nonfinite_candidate",)
    @test_throws DataTypeError core._tolerance_result_document(
        core.ToleranceComparisonVerdict("fail", (nonfinite,), ()),
    )
    document = core._tolerance_result_document(
        core.ToleranceComparisonVerdict("pass", (passed,), ()),
    )
    @test length(document["comparisons"][1]) == 16
    @test document["comparisons"][1]["max_abs_limit"] === nothing
    @test document["comparisons"][1]["elementwise_violation"] === nothing
    @test core._runner_tolerance_result_status(
        core._parse_json(core._canonical_json(document)),
    ) == "pass"
    violation = core.ToleranceElementwiseViolation(3, (1, 1), -2.0, -2.5, 0.5, 0.05)
    elementwise_failed = core.NumericToleranceComparisonDiagnostic(
        "weights",
        false,
        2.0,
        0.5,
        0.1,
        nothing,
        0.1,
        0.5,
        0.25,
        3,
        nothing,
        nothing,
        nothing,
        ("elementwise_limit",),
        0.05,
        violation,
    )
    elementwise_doc = core._tolerance_result_document(
        core.ToleranceComparisonVerdict("fail", (elementwise_failed,), ()),
    )
    elementwise_report = core._runner_selftest_report_numbers(
        core._parse_json(core._canonical_json(Dict("tolerance_result" => elementwise_doc))),
    )
    @test core._runner_tolerance_result_status(
        Dict(elementwise_report.members)["tolerance_result"],
    ) == "fail"
    large = deepcopy(document)
    large["comparisons"][1]["reference_norm"] = 1.0e20
    report = core._parse_json(core._canonical_json(Dict("tolerance_result" => large)))
    normalized = core._runner_selftest_report_numbers(report)
    @test core._canonical_json(normalized) == core._canonical_json(report)
    @test core._validate_runner_json_domain(normalized) === nothing
    @test core._runner_tolerance_result_status(
        Dict(normalized.members)["tolerance_result"],
    ) == "pass"
    large["comparisons"][1]["bf16_mismatch_count"] = big(2)^60
    @test_throws RunnerError core._validate_runner_json_domain(
        core._runner_selftest_report_numbers(
            core._parse_json(core._canonical_json(Dict("tolerance_result" => large))),
        ),
    )
    @testset "Should reject malformed tolerance data [$key] when a stored field changes type or domain" for (
        key,
        value,
    ) in (
        ("relative_limit", "invalid"),
        ("max_abs_limit", -0.1),
        ("elementwise_violation", Dict("flat_index" => 0)),
        ("first_violating_flat_index", -1),
        ("bf16_mismatch_count", true),
    )
        # Given: the authenticated tolerance document and this malformed field value.
        malformed = deepcopy(document)
        malformed["comparisons"][1][key] = value
        # When: the existing tolerance-result parser authenticates the changed document.
        # Then: the field cannot be accepted as a valid stamped comparison result.
        @test_throws Union{RunnerError,DiagnosticError} core._runner_tolerance_result_status(
            core._parse_json(core._canonical_json(malformed)),
        )
    end
end

@testset "Should compare BF16 gates with retained decimal count encoding [julia-selftest-bf16-codec] when retained decimal count encoding is compared" begin
    # Given: the retained manifest and its authenticated declaration fields.
    core = Kamerton
    object(value) = core._parse_json(core._canonical_json(value))
    row = Dict(
        "comparison_id" => "sample",
        "concrete_absolute_floor" => 0.0,
        "dependencies" => Any[],
        "numeric_mode" => "bf16",
        "shape" => [1],
        "relative_accumulation_limit" => nothing,
        "bfloat16_discrete_gate" =>
            Dict("permitted_count" => "0", "maximum_non_exempt_code_distance" => 2),
        "cancellation_exempt_flat_indices" => ["0"],
    )
    asset = Dict("comparisons" => [object(row)], "route_envelope_requirements" => Any[])
    declaration = (Dict("comparison_id" => "sample"),)
    bytes = UInt8[]
    core._append_u16!(bytes, 0x0000)
    positive = TensorRecord(
        name = "sample",
        dtype = core.BF16,
        shape = (UInt64(1),),
        payload = bytes,
    )
    negative_bytes = UInt8[]
    core._append_u16!(negative_bytes, 0x8000)
    negative = TensorRecord(
        name = "sample",
        dtype = core.BF16,
        shape = (UInt64(1),),
        payload = negative_bytes,
    )
    golden = Dict("sample" => positive)
    passed = core._tolerance_compare_graph_observables(asset, declaration, golden, golden)
    # When: the existing comparator authenticates the retained count encoding
    # Then: compare BF16 gates with retained decimal count encoding [julia-selftest-bf16-codec]
    @test passed.status == "pass"
    @test only(passed.comparisons).bf16_permitted_mismatch_count == 0
    failed = core._tolerance_compare_graph_observables(
        asset,
        declaration,
        golden,
        Dict("sample" => negative),
    )
    @test failed.status == "fail"
    @test only(failed.comparisons).bf16_mismatch_count == 1
    @test only(failed.comparisons).maximum_nonexempt_bf16_code_distance == 0
end

@testset "Should reject absent or substituted authenticated fixture bytes [julia-selftest-auth] when retained selftest fixture bytes are absent or substituted" begin
    # Given: independently specified records and their canonical protocol names.
    core = Kamerton
    identity = Dict("sha256" => repeat("0", 64), "byte_count" => "1")
    mktempdir() do directory
        # When: the fixture loader authenticates absent or substituted bytes
        # Then: reject absent or substituted authenticated fixture bytes [julia-selftest-auth]
        @test_throws RunnerError core._runner_selftest_bytes(directory, identity)
    end
    root = joinpath(core._runner_repository_root(), core._RUNNER_SELFTEST_ROOT)
    identity["path"] = "../substituted"
    @test_throws RunnerError core._runner_selftest_bytes(root, identity)
end

@testset "Should preserve ordered all-or-none elementary resolution [julia-selftest-resolution] when elementary bounds are resolved in declared order" begin
    # Given: the original default and leaf-specific tolerance rules.
    core = Kamerton
    coefficient = (; evaluation_dtype = "binary32", absolute_contribution_per_ulp = 2.0)
    requirement(id) = (;
        requirement_id = id,
        target_comparison_id = "output",
        function_family = "sqrt",
        ulp_coefficients = (coefficient,),
        base_floor_overlap_reason_id = "fp32_optimizer_operation_rounding",
    )
    requirements = (requirement("z"), requirement("a"))
    missing = core._tolerance_resolve_bounds(Dict("output" => 1.0), requirements, (), ())
    # When: elementary bounds are resolved in declared order
    # Then: preserve ordered all-or-none elementary resolution [julia-selftest-resolution]
    @test missing isa core.ToleranceComparisonNoEvidence
    @test missing.detail_ids == ("a", "z")
    envelope = (;
        function_family = "sqrt",
        evaluation_dtype = "binary32",
        maximum_error_ulps = 0.5,
    )
    admitted = ((; catalog_route_id = "unit-test-route", function_envelopes = (envelope,)),)
    bindings = Tuple(
        (; requirement_id = id, catalog_route_id = "unit-test-route") for id in ("z", "a")
    )
    resolved = core._tolerance_resolve_bounds(
        Dict("output" => 1.0),
        requirements,
        bindings,
        admitted,
    )
    @test resolved.effective_absolute_floors["output"] == 3.0
    @test Tuple(row.requirement_id for row in resolved.route_contributions) == ("a", "z")
    @test resolved.conservative_overlap_reason_ids == ("fp32_optimizer_operation_rounding",)
    @test core._tolerance_resolve_bounds(
        Dict("output" => 1.0),
        requirements,
        bindings[1:1],
        admitted,
    ) isa core.ToleranceComparisonNoEvidence
    @test_throws DiagnosticError core._tolerance_resolve_bounds(
        Dict("output" => 1.0),
        requirements,
        (bindings[1], bindings[1]),
        admitted,
    )
end

@testset "Should execute six retained host rows without blessing unresolved bounds [julia-selftest-$mode] when the ordinary retained selftest runs" for mode in
                                                                                                                                                        (
    "fp32",
    "bf16",
)
    # Given: an admitted selftest request bound to the current host route.
    core = Kamerton
    request = selftest_host_request(mode)
    result = core._runner_execute_selftest(Kamerton._RunnerForwardExecutor(), request)
    # When: ordinary selftest executes every retained row
    # Then: execute six retained host rows without blessing unresolved bounds [julia-selftest-$mode]
    @test result.exit_code == 1
    @test isempty(result.outputs)
    report = Dict(core._parse_json(core._runner_bytes(result.report_bytes)).members)
    @test report["verb"] == "selftest"
    @test report["status"] == "failed"
    @test Dict(report["error"].members)["reason_code"] == "selftest_no_evidence"
    proof = Dict(Dict(report["provenance"].members)["selftest"].members)
    rows = [Dict(value.members) for value in proof["results"]]
    @test length(rows) == 6
    @test count(row -> row["verdict"] == "pass", rows) == 4
    @test count(row -> row["verdict"] == "no_evidence", rows) == 2
    graph = only(
        row for
        row in rows if startswith(row["fixture_id"], "graph_case1a_forward_backward__")
    )
    graph_evidence = Dict(graph["comparison_evidence"].members)
    @test length(graph_evidence["comparisons"]) == 17
    for value in graph_evidence["comparisons"]
        tolerance = Dict(Dict(value.members)["tolerance_result"].members)
        @test tolerance["reason_id"] == "unresolved_elementary_function_envelope"
        @test !isempty(tolerance["detail_ids"])
    end
    optimizer =
        only(row for row in rows if startswith(row["fixture_id"], "optimizer_apply_kat__"))
    optimizer_evidence = Dict(optimizer["comparison_evidence"].members)
    @test length(optimizer_evidence["variants"]) == 2
    for value in optimizer_evidence["variants"]
        variant = Dict(value.members)
        @test length(variant["steps"]) == 4
        for value in variant["steps"]
            step = Dict(value.members)
            @test step["observed_update_count"] == step["exact_update_count"]
            @test Tuple(Dict(value.members)["group"] for value in step["groups"]) ==
                  core._RUNNER_SELFTEST_OPTIMIZER_GROUPS
            for group in step["groups"], entry in Dict(group.members)["comparisons"]
                tolerance = Dict(Dict(entry.members)["tolerance_result"].members)
                @test tolerance["reason_id"] == "unresolved_elementary_function_envelope"
            end
        end
    end
    @test core._authenticate_runner_result(request, result, nothing) === nothing
    writer = TestWriter()
    published = dispatch(
        RunnerDispatchRequest(
            request,
            TestExecutor(result_overrides = Dict(request.request_id => result)),
            writer;
            request_directory = pwd(),
            report_destination = "out/selftest-report.json",
        ),
    )
    @test published.exit_code == 1
    @test published.report_published
    @test length(writer.artifacts) == 1
    if mode == "fp32"
        context, optimizer_row, steps = selftest_optimizer_first_steps(request)
        products = core._runner_selftest_optimizer_products(
            context,
            optimizer_row,
            request.requested_execution,
            Kamerton._RunnerForwardExecutor(),
        )
        for (step, product) in zip(steps, products)
            bindings, admitted = selftest_unit_resolution(step.asset)
            resolved = core._tolerance_compare_optimizer_state(
                step.asset,
                step.configuration,
                step.golden,
                first(product.products).candidate,
                bindings,
                admitted,
            )
            @test resolved isa core.ToleranceComparisonVerdict
            @test length(resolved.comparisons) ==
                  3 * length(
                core.plan_parameter_shapes(product.configuration.model_configuration),
            ) + 2
            @test core._runner_tolerance_result_status(
                core._parse_json(
                    core._canonical_json(core._tolerance_result_document(resolved)),
                ),
            ) == resolved.status
        end
    end
    if mode == "fp32"
        @testset "Should reject the altered selftest proof [$case_id] when result authentication runs" for (
            case_id,
            mutation,
        ) in (
            ("incomplete-results", proof -> pop!(proof["results"])),
            (
                "wrong-roster-digest",
                proof -> proof["fixture_roster_sha256"] = repeat("0", 64),
            ),
            (
                "unregistered-fixture",
                proof -> (
                    row = Dict(proof["results"][1].members);
                    row["fixture_id"] = "diagnostic_only";
                    proof["results"][1] = row
                ),
            ),
            (
                "invented-verdict",
                proof -> (
                    index = findfirst(
                        value->startswith(
                            Dict(value.members)["fixture_id"],
                            "graph_case1a",
                        ),
                        proof["results"],
                    );
                    row = Dict(proof["results"][index].members);
                    row["verdict"] = "pass";
                    proof["results"][index] = row
                ),
            ),
        )
            # Given: the complete authenticated report and this independent proof mutation.
            malformed = deepcopy(report)
            provenance = Dict(malformed["provenance"].members)
            bad_proof = Dict(provenance["selftest"].members)
            mutation(bad_proof)
            provenance["selftest"] = bad_proof
            malformed["provenance"] = provenance
            bad_result = core.RunnerExecutionResult(
                result.exit_code,
                core._canonical_json(malformed),
            )
            # When: the existing result authenticator checks the changed proof.
            # Then: no altered denominator, fixture identity or verdict is accepted.
            @test_throws RunnerError core._authenticate_runner_result(
                request,
                bad_result,
                nothing,
            )
        end
    end
end

include("runner_selftest_graph_store_tests.jl")
