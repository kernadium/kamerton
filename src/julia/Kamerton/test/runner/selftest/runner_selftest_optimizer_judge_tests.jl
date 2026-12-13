function selftest_host_request(mode::String)
    core = Kamerton
    route = only(
        filter(
            value ->
                value["backend_id"] == "cpu_blas" &&
                value["device_id"] == "cpu" &&
                value["configuration_id"] == "fp32_diagnostic" &&
                value["compute_dtype"] == mode,
            core._runner_declared_execution_routes("julia"),
        ),
    )
    document = request_document(verb = "selftest", configuration = Dict{String,Any}())
    document["requested_execution"] = route
    return parse_request(core._canonical_json(document))
end

"""Each optimizer variant's step-one golden state, tolerance asset and configuration."""
function selftest_optimizer_first_steps(request)
    core = Kamerton
    bytes = core._runner_read_selftest_inventory()
    context = core._runner_selftest_fixture_context(core._runner_selftest_inventory(bytes))
    selected = core._runner_selftest_selected_rows(request.requested_execution, bytes)
    row = only(row for row in selected.rows if row["purpose"] == "optimizer_apply_kat")
    steps = map(Dict(row["comparison"].members)["variants"]) do value
        variant = Dict(value.members)
        source = core._runner_selftest_case(context, variant["source_case_manifest"])
        configuration = core._runner_selftest_configuration(
            context,
            source,
            request.requested_execution,
        )
        step = Dict(first(variant["steps"]).members)
        golden = core._runner_selftest_optimizer_state(
            context,
            configuration,
            Tuple(pairs(Dict(step["expected_state"].members))),
        )
        group = Dict(first(step["groups"]).members)
        entry = Dict(first(group["comparisons"]).members)
        asset = core._runner_selftest_asset(
            context,
            source,
            entry["tolerance_asset_identity"],
            "optimizer_apply_tolerance_v1",
        )
        (; configuration, golden, asset)
    end
    return context, row, steps
end

@testset "Should fail a wrong beta product when the other optimizer rows lack envelopes [julia-judge-$variant]" for variant in
                                                                                                                    (
    1,
    2,
)
    # Given: a step-one golden state, its asset with no route envelope bound, and the same
    # state with its first cohort's first beta product halved.
    core = Kamerton
    _, _, steps = selftest_optimizer_first_steps(selftest_host_request("fp32"))
    (; configuration, golden, asset) = steps[variant]
    state = golden.state.optimizer_state
    ages = state.cohort_ages
    products = core._float32_values(ages.first_beta_product_storage)
    products[1] /= 2
    altered = core.OptimizerState(
        state.optimizer_variant,
        state.parameter_states,
        core.UpdateCohortAgeState(
            String(copy(reinterpret(UInt8, products))),
            ages.second_beta_product_storage,
            ages.update_count,
            Val(:owned),
        ),
        state.parameter_generation_id,
        Val(:owned),
    )
    candidate(optimizer_state) =
        (; parameter_registry = golden.parameters, state_and_ledger = (; optimizer_state))
    _, beta_rows = core._tolerance_optimizer_groups(
        asset,
        core.plan_parameter_shapes(configuration.model_configuration),
    )

    # When: the judge compares both states with the golden state.
    unchanged = core._tolerance_compare_optimizer_state(
        asset,
        configuration,
        golden,
        candidate(state),
    )
    wrong = core._tolerance_compare_optimizer_state(
        asset,
        configuration,
        golden,
        candidate(altered),
    )

    # Then: missing envelopes leave the golden state NoEvidence; the wrong product fails,
    # and a failed row is never hidden by another row's NoEvidence.
    @test unchanged isa core.ToleranceComparisonNoEvidence
    @test wrong isa core.ToleranceComparisonVerdict && wrong.status == "fail"
    @test [row.comparison_id for row in wrong.comparisons if !row.passed] == [first(beta_rows)["comparison_id"]]
    @test core._runner_selftest_verdict(("no_evidence", wrong.status)) == "fail"
    @test core._runner_selftest_verdict(("pass", "no_evidence")) == "no_evidence"
end

@testset "Should report no_evidence when a selftest row has no comparison [$id]" for (
    id,
    statuses,
) in (
    ("empty-tuple", ()),
    ("empty-generator", (status for status in String[])),
)
    # Given: a row whose comparison status list is empty
    # When: the row verdict is formed
    verdict = Kamerton._runner_selftest_verdict(statuses)
    # Then: zero comparisons are never a pass
    @test verdict == "no_evidence"
end

"""The judge's beta rows, base floors and an unchanged candidate for one step-one state."""
function selftest_optimizer_exact_inputs(step)
    core = Kamerton
    (; configuration, golden, asset) = step
    groups, beta_rows = core._tolerance_optimizer_groups(
        asset,
        core.plan_parameter_shapes(configuration.model_configuration),
    )
    base = core._tolerance_optimizer_base((
        groups[1]...,
        groups[2]...,
        groups[3]...,
        beta_rows...,
    ))
    candidate(optimizer_state) =
        (; parameter_registry = golden.parameters, state_and_ledger = (; optimizer_state))
    return (; beta_rows, base, candidate)
end

@testset "Should refuse an envelope bound to a beta-product row when the optimizer judge grades it [julia-judge-$variant]" for variant in
                                                                                                                               (
    1,
    2,
)
    # Given: a step-one golden state and a route requirement that targets a beta-product row
    core = Kamerton
    _, _, steps = selftest_optimizer_first_steps(selftest_host_request("fp32"))
    (; golden) = steps[variant]
    (; beta_rows, base, candidate) = selftest_optimizer_exact_inputs(steps[variant])
    count = golden.state.optimizer_state.cohort_ages.update_count
    bound = ((; target_comparison_id = first(beta_rows)["comparison_id"]),)
    unchanged = candidate(golden.state.optimizer_state)
    # When: the exact rows are graded without and with that requirement
    rows, exact =
        core._tolerance_optimizer_exact_rows(beta_rows, (), golden, unchanged, base, count)
    refused = captured_test_failure() do
        core._tolerance_optimizer_exact_rows(beta_rows, bound, golden, unchanged, base, count)
    end
    # Then: the clean rows pass, and a beta-product envelope is refused as invalid evidence
    @test isempty(exact) && !isempty(rows) && all(row -> row.passed, rows)
    @test refused isa core.DiagnosticError
    @test refused.code === :invalid_tolerance_evidence
    @test occursin(
        "beta-product rows take no elementary envelope",
        sprint(showerror, refused),
    )
end

@testset "Should fail a wrong update count when every route envelope is still unresolved [julia-judge-$variant]" for variant in
                                                                                                                     (
    1,
    2,
)
    # Given: the step-one golden state, its asset with no route envelope bound, and the same
    # state with an update count one too high
    core = Kamerton
    _, _, steps = selftest_optimizer_first_steps(selftest_host_request("fp32"))
    (; configuration, golden, asset) = steps[variant]
    (; candidate) = selftest_optimizer_exact_inputs(steps[variant])
    state = golden.state.optimizer_state
    ages = state.cohort_ages
    altered = core.OptimizerState(
        state.optimizer_variant,
        state.parameter_states,
        core.UpdateCohortAgeState(
            ages.first_beta_product_storage,
            ages.second_beta_product_storage,
            ages.update_count + 1,
            Val(:owned),
        ),
        state.parameter_generation_id,
        Val(:owned),
    )
    # When: the judge compares both states with the golden state
    unchanged = core._tolerance_compare_optimizer_state(
        asset,
        configuration,
        golden,
        candidate(state),
    )
    wrong = core._tolerance_compare_optimizer_state(
        asset,
        configuration,
        golden,
        candidate(altered),
    )
    # Then: the unchanged state stays NoEvidence; the wrong count fails on its exact reason
    @test unchanged isa core.ToleranceComparisonNoEvidence
    @test wrong isa core.ToleranceComparisonVerdict && wrong.status == "fail"
    @test wrong.exact_failure_reason_ids == ("exact_update_count",)
end

@testset "Should name the selftest failure by its worst row when rows fail or lack evidence [$id]" for (
    id,
    verdicts,
    reason,
) in (
    ("mismatch-outranks-no-evidence", ("no_evidence", "fail"), "selftest_mismatch"),
    ("no-evidence-only", ("no_evidence", "pass"), "selftest_no_evidence"),
    ("mismatch-only", ("fail", "pass"), "selftest_mismatch"),
)
    # Given: a completed six-row selftest whose first two rows carry these verdicts
    core = Kamerton
    request = selftest_host_request("fp32")
    fixtures = ["row$index" for index = 1:6]
    selected =
        (; roster_sha256 = "0"^64, rows = [Dict("fixture_id" => name) for name in fixtures])
    results = [
        Dict{String,Any}(
            "fixture_id" => name,
            "verdict" => index <= 2 ? verdicts[index] : "pass",
        ) for (index, name) in enumerate(fixtures)
    ]
    # When: the completed result is reported
    result = core._runner_selftest_completed_result(request, selected, results)
    document = Dict(core._parse_json(core._runner_bytes(result.report_bytes)).members)
    # Then: a failed row names a mismatch even beside missing evidence
    @test result.exit_code == 1
    @test Dict(document["error"].members)["reason_code"] == reason
end

@testset "Should reject a no_evidence row verdict over a failed entry when the selftest result is read [$claimed]" for claimed in
                                                                                                                       (
    "fail",
    "no_evidence",
)
    # Given: synthetic NoEvidence entries for the case 1a graph row, with the first entry
    # replaced by an actual failed judge verdict (an update count one too high)
    core = Kamerton
    expected, result =
        RunnerTestSupport.selftest_identity_fixture("graph_case1a_forward_backward")
    _, _, steps = selftest_optimizer_first_steps(selftest_host_request("fp32"))
    (; configuration, golden, asset) = steps[1]
    (; candidate) = selftest_optimizer_exact_inputs(steps[1])
    state = golden.state.optimizer_state
    ages = state.cohort_ages
    altered = core.OptimizerState(
        state.optimizer_variant,
        state.parameter_states,
        core.UpdateCohortAgeState(
            ages.first_beta_product_storage,
            ages.second_beta_product_storage,
            ages.update_count + 1,
            Val(:owned),
        ),
        state.parameter_generation_id,
        Val(:owned),
    )
    failed = core._tolerance_result_document(
        core._tolerance_compare_optimizer_state(
            asset,
            configuration,
            golden,
            candidate(altered),
        ),
    )
    unavailable = String(
        core._canonical_json(
            Dict(
                "status" => "no_evidence",
                "reason_id" => "unresolved_elementary_function_envelope",
                "detail_ids" => ["synthetic_serializer_control_not_engine_evidence"],
            ),
        ),
    )
    @test occursin(unavailable, String(core._canonical_json(result)))
    result["verdict"] = claimed
    text = replace(
        String(core._canonical_json(result)),
        unavailable => String(core._canonical_json(failed));
        count = 1,
    )
    # When: the ordinary reader recomputes the row verdict from its entries
    read_result() = core._runner_authenticate_selftest_result(
        expected,
        core._parse_json(Vector{UInt8}(text)),
    )
    observed = claimed == "fail" ? read_result() : captured_test_failure(read_result)
    # Then: one failed entry makes the row fail; claiming no_evidence over it is refused
    if claimed == "fail"
        @test observed == "fail"
    else
        @test observed isa RunnerError
        @test occursin(
            "selftest verdict differs from comparison evidence",
            sprint(showerror, observed),
        )
    end
end
