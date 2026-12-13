function _runner_selftest_no_evidence_status(value, status)
    row = _runner_closed_object(
        value,
        ("status", "reason_id", "detail_ids"),
        "tolerance no-evidence result",
    )
    row["reason_id"] in (
        "comparison_role_closure",
        "comparison_tensor_contract",
        "unresolved_elementary_function_envelope",
    ) || throw(RunnerError(:invalid_result, "unknown tolerance no-evidence reason"))
    all(
        item -> item isa String && !isempty(item),
        _runner_array(row["detail_ids"], "no-evidence details"),
    ) || throw(RunnerError(:invalid_result, "invalid no-evidence details"))
    return status
end

function _runner_selftest_safe_index(value, role::String)
    value isa Integer && !(value isa Bool) && 0 <= value <= _MAXIMUM_SAFE_JSON_INTEGER ||
        throw(RunnerError(:invalid_result, "$role is invalid"))
end

function _runner_selftest_numeric_optional_counts(comparison)
    for name in (
        "first_violating_flat_index",
        "bf16_mismatch_count",
        "bf16_permitted_mismatch_count",
        "maximum_nonexempt_bf16_code_distance",
    )
        comparison[name] === nothing || _runner_selftest_safe_index(comparison[name], name)
    end
end

function _runner_selftest_elementwise_violation(value)
    value === nothing && return nothing
    violation = _runner_closed_object(
        value,
        ("flat_index", "element_index", "expected", "actual", "absolute_error", "limit"),
        "elementwise violation",
    )
    _runner_selftest_safe_index(violation["flat_index"], "flat_index")
    for axis in _runner_array(violation["element_index"], "element_index")
        _runner_selftest_safe_index(axis, "element_index")
    end
    for name in ("expected", "actual")
        item = violation[name]
        item isa Real && !(item isa Bool) && isfinite(Float64(item)) ||
            throw(RunnerError(:invalid_result, "$name must be finite"))
    end
    _tolerance_nonnegative(violation["absolute_error"], "absolute_error")
    _tolerance_nonnegative(violation["limit"], "limit")
end

function _runner_selftest_numeric_comparison(value)
    comparison = _runner_closed_object(
        value,
        Tuple(String.(fieldnames(NumericToleranceComparisonDiagnostic))),
        "numeric comparison",
    )
    comparison["comparison_id"] isa String &&
    !isempty(comparison["comparison_id"]) &&
    comparison["passed"] isa Bool || throw(
        RunnerError(:invalid_result, "invalid numeric comparison identity or boolean"),
    )
    for name in (
        "reference_norm",
        "error_norm",
        "absolute_limit",
        "effective_limit",
        "maximum_absolute_error",
        "maximum_finite_relative_error",
    )
        _tolerance_nonnegative(comparison[name], name)
    end
    comparison["relative_limit"] === nothing ||
        _tolerance_nonnegative(comparison["relative_limit"], "relative limit")
    comparison["max_abs_limit"] === nothing ||
        _tolerance_nonnegative(comparison["max_abs_limit"], "max abs limit")
    _runner_selftest_elementwise_violation(comparison["elementwise_violation"])
    _runner_selftest_numeric_optional_counts(comparison)
    failures = _runner_array(comparison["failure_reason_ids"], "numeric failure reasons")
    all(
        reason -> reason in (
            "nonfinite_candidate",
            "normwise_limit",
            "elementwise_limit",
            "undeclared_subnormal_flush",
            "below_head_gradient_row",
            "exact_zero",
            "exact_cohort_product",
            "gross_error_on_no_evidence",
            "bf16_mismatch_count",
            "bf16_non_exempt_code_distance",
        ),
        failures,
    ) && comparison["passed"] == isempty(failures) || throw(
        RunnerError(:invalid_result, "numeric passed flag disagrees with failure reasons"),
    )
    return comparison
end

function _runner_selftest_optimizer_step_groups!(variant, observed_variant, capture)
    for (expected, actual) in zip(variant["steps"], observed_variant["steps"])
        step = Dict(expected.members)
        observed_step = _runner_closed_object(
            actual,
            Tuple((keys(step)..., "observed_update_count")),
            "selftest optimizer apply",
        )
        all(
            name -> _canonical_json(step[name]) == _canonical_json(observed_step[name]),
            ("apply_index", "asset_version", "exact_update_count", "expected_state"),
        ) || throw(
            RunnerError(:invalid_result, "selftest optimizer expected metadata differs"),
        )
        _runner_byte_count(observed_step["observed_update_count"], "observed update count")
        length(step["groups"]) == length(observed_step["groups"]) == 5 ||
            throw(RunnerError(:invalid_result, "selftest omitted optimizer group"))
        seen = Dict{String,Int}()
        for (expected, actual) in zip(step["groups"], observed_step["groups"])
            group = Dict(expected.members)
            actual_group = _runner_closed_object(
                actual,
                ("group", "comparisons"),
                "selftest optimizer group",
            )
            group["group"] == actual_group["group"] || throw(
                RunnerError(:invalid_result, "selftest optimizer group order differs"),
            )
            capture(
                group["comparisons"],
                actual_group["comparisons"],
                _runner_selftest_optimizer_pack_name(step, group["group"]),
                seen,
            )
        end
    end
end

function _runner_selftest_optimizer_variants!(source, evidence, capture)
    length(source["variants"]) == length(evidence["variants"]) == 2 ||
        throw(RunnerError(:invalid_result, "selftest omitted optimizer variant"))
    for (expected, actual) in zip(source["variants"], evidence["variants"])
        variant = Dict(expected.members)
        observed_variant = _runner_closed_object(
            actual,
            Tuple(keys(variant)),
            "selftest optimizer variant",
        )
        all(
            name ->
                _canonical_json(variant[name]) == _canonical_json(observed_variant[name]),
            ("optimizer_variant", "source_case_manifest"),
        ) || throw(RunnerError(:invalid_result, "selftest substituted optimizer variant"))
        length(variant["steps"]) == length(observed_variant["steps"]) == 4 ||
            throw(RunnerError(:invalid_result, "selftest omitted optimizer apply"))
        _runner_selftest_optimizer_step_groups!(variant, observed_variant, capture)
    end
end

function _runner_selftest_exact_status(expected, row, context)
    comparison = Dict(expected["comparison"].members)
    evidence = _runner_closed_object(
        row["comparison_evidence"],
        ("expected_sha256", "observed_sha256"),
        "exact selftest evidence",
    )
    answer = _runner_selftest_common_identity(
        expected["fixture_id"],
        _runner_selftest_shared_bytes(context, comparison["expected_sha256"]),
    )
    _canonical_json(row["expected_identity"]) == _canonical_json(answer) ||
        throw(RunnerError(:invalid_result, "selftest exact expected identity differs"))
    actual = _runner_closed_object(
        row["observed_identity"],
        Tuple(keys(answer)),
        "observed common output",
    )
    all(
        actual[field] == answer[field] for field in ("name", "contract_id", "media_type")
    ) &&
    _runner_byte_count(actual["byte_count"], "observed common extent") > 0 &&
    answer["sha256"] == evidence["expected_sha256"] == comparison["expected_sha256"] &&
    _runner_sha256(actual["sha256"], "selftest observed digest") ==
    evidence["observed_sha256"] ||
        throw(RunnerError(:invalid_result, "selftest exact identities differ"))
    return _canonical_json(answer) == _canonical_json(actual) ? "pass" : "fail"
end

function _runner_authenticate_selftest_result(expected, value; context = nothing)
    row = _runner_closed_object(
        value,
        (
            "fixture_id",
            "comparison_kind",
            "expected_identity",
            "observed_identity",
            "comparison_evidence",
            "verdict",
        ),
        "selftest result",
    )
    row["fixture_id"] == expected["fixture_id"] ||
        throw(RunnerError(:invalid_result, "selftest fixture or order differs"))
    comparison = Dict(expected["comparison"].members)
    row["comparison_kind"] == comparison["kind"] ||
        throw(RunnerError(:invalid_result, "selftest comparison kind differs"))
    verdict = if comparison["kind"] == "exact_bytes"
        context === nothing && (
            context = _runner_selftest_fixture_context(
                _runner_selftest_inventory(_runner_read_selftest_inventory()),
            )
        )
        _runner_selftest_exact_status(expected, row, context)
    else
        verdict, expected_ids, observed_ids = _runner_selftest_numerical_status(
            expected["comparison"],
            row["comparison_evidence"],
        )
        _canonical_json(row["expected_identity"]) == _canonical_json(expected_ids) &&
        _canonical_json(row["observed_identity"]) == _canonical_json(observed_ids) ||
            throw(RunnerError(:invalid_result, "selftest numerical identities differ"))
        verdict
    end
    row["verdict"] == verdict || throw(
        RunnerError(:invalid_result, "selftest verdict differs from comparison evidence"),
    )
    return verdict
end

const _RUNNER_TOLERANCE_FLOAT_FIELDS = (
    "reference_norm",
    "error_norm",
    "absolute_limit",
    "relative_limit",
    "effective_limit",
    "maximum_absolute_error",
    "maximum_finite_relative_error",
    "max_abs_limit",
)

const _RUNNER_VIOLATION_FLOAT_FIELDS = ("expected", "actual", "absolute_error", "limit")

# Only the typed tolerance float slots use the selected binary64 numeric codec.
# Exact counts and every other report integer retain the ordinary JSON domain.
function _runner_selftest_report_member(name::String, item, float_fields::Tuple)
    if name in float_fields && item isa Integer && !(item isa Bool)
        return Float64(item)
    elseif name == "elementwise_violation" && !isempty(float_fields)
        return _runner_selftest_report_numbers(item, _RUNNER_VIOLATION_FLOAT_FIELDS)
    elseif name == "tolerance_result"
        return _runner_selftest_tolerance_numbers(item)
    end
    return _runner_selftest_report_numbers(item)
end

function _runner_selftest_report_numbers(value, float_fields::Tuple = ())
    value isa _JsonObject && return _JsonObject(
        Pair{String,Any}[
            name => _runner_selftest_report_member(name, item, float_fields) for
            (name, item) in value.members
        ],
    )
    value isa Vector && return Any[_runner_selftest_report_numbers(item) for item in value]
    return value
end

function _runner_selftest_tolerance_numbers(value)
    value isa _JsonObject || return value
    return _JsonObject(
        Pair{String,Any}[
            name => (
                name == "comparisons" && item isa Vector ?
                Any[
                    _runner_selftest_report_numbers(row, _RUNNER_TOLERANCE_FLOAT_FIELDS) for row in item
                ] : item
            ) for (name, item) in value.members
        ],
    )
end

function _runner_tolerance_result_status(value)
    raw = Dict(value.members)
    status = get(raw, "status", nothing)
    if status == "no_evidence"
        return _runner_selftest_no_evidence_status(value, status)
    end
    row = _runner_closed_object(
        value,
        ("status", "comparisons", "exact_failure_reason_ids"),
        "tolerance verdict",
    )
    status in ("pass", "fail") ||
        throw(RunnerError(:invalid_result, "invalid tolerance verdict status"))
    rows = _runner_array(row["comparisons"], "numeric comparisons")
    isempty(rows) &&
        throw(RunnerError(:invalid_result, "numeric verdict cannot omit all comparisons"))
    all_passed = true
    for value in rows
        comparison = _runner_selftest_numeric_comparison(value)
        all_passed &= comparison["passed"]
    end
    exact = _runner_array(row["exact_failure_reason_ids"], "exact comparison failures")
    all(==("exact_update_count"), exact) &&
    (status == "pass") == (all_passed && isempty(exact)) || throw(
        RunnerError(
            :invalid_result,
            "tolerance verdict disagrees with its independent comparisons",
        ),
    )
    return status
end

function _runner_selftest_entry_status(expected, observed)
    source = Dict(expected.members)
    evidence = _runner_closed_object(
        observed,
        Tuple((keys(source)..., "observed_pack_identity", "tolerance_result")),
        "selftest numerical evidence",
    )
    all(
        name -> _canonical_json(evidence[name]) == _canonical_json(source[name]),
        keys(source),
    ) || throw(
        RunnerError(:invalid_result, "selftest numerical expectation was substituted"),
    )
    identity = _runner_closed_object(
        evidence["observed_pack_identity"],
        ("contract_id", "media_type", "byte_count", "sha256"),
        "observed comparison pack",
    )
    identity["contract_id"] == "kamerton:tensorpack:1.0" &&
    identity["media_type"] == "application/vnd.kamerton.tensorpack.v1" &&
    _runner_byte_count(identity["byte_count"], "observed pack extent") > 0 ||
        throw(RunnerError(:invalid_result, "invalid observed pack contract"))
    _runner_sha256(identity["sha256"], "observed pack digest")
    return _runner_tolerance_result_status(evidence["tolerance_result"]),
    source["expected_pack_identity"],
    evidence["observed_pack_identity"]
end

function _runner_selftest_numerical_status(expected, observed)
    source = Dict(expected.members)
    evidence = _runner_closed_object(
        observed,
        Tuple(keys(source)),
        "selftest numerical comparison",
    )
    _canonical_json(evidence["admitted_route"]) ==
    _canonical_json(source["admitted_route"]) ||
        throw(RunnerError(:invalid_result, "selftest comparison route differs"))
    expected_ids, observed_ids, statuses = Any[], Any[], String[]
    function capture(expected_entries, actual_entries, name, seen)
        length(expected_entries) == length(actual_entries) ||
            throw(RunnerError(:invalid_result, "selftest omitted numerical observables"))
        for (expected, actual) in zip(expected_entries, actual_entries)
            status, expected_id, observed_id =
                _runner_selftest_entry_status(expected, actual)
            push!(statuses, status)
            _runner_selftest_retain_pack_identities!(
                expected_ids,
                observed_ids,
                seen,
                name,
                expected_id,
                observed_id,
            )
        end
    end
    if haskey(source, "comparisons")
        length(source["comparisons"]) == length(evidence["comparisons"]) ||
            throw(RunnerError(:invalid_result, "selftest omitted numerical observables"))
        seen = Dict{String,Int}()
        for (expected, actual) in zip(source["comparisons"], evidence["comparisons"])
            capture(
                (expected,),
                (actual,),
                _runner_selftest_graph_pack_name(Dict(expected.members)["phase"]),
                seen,
            )
        end
    else
        _runner_selftest_optimizer_variants!(source, evidence, capture)
    end
    return _runner_selftest_verdict(statuses), expected_ids, observed_ids
end

"""
One row verdict: any failed or unknown comparison fails it; no_evidence never hides one. A row
with no comparison at all is no_evidence, never a pass (zero comparisons fail closed).
"""
function _runner_selftest_verdict(statuses)
    observed = collect(statuses)
    isempty(observed) && return "no_evidence"
    all(==("pass"), observed) && return "pass"
    return all(in(("pass", "no_evidence")), observed) ? "no_evidence" : "fail"
end

function _runner_authenticate_selftest_provenance(root, request, exit_code)
    request.verb == "selftest" || return nothing
    provenance = _runner_closed_object(
        root["provenance"],
        (
            "snapshots",
            "train_steps",
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256",
        ),
        "selftest provenance",
    )
    value = provenance["selftest"]
    value === nothing && exit_code != 0 && return nothing
    selftest = _runner_closed_object(
        value,
        ("fixture_roster_sha256", "results"),
        "completed selftest",
    )
    inventory_bytes = _runner_read_selftest_inventory()
    selected = _runner_selftest_selected_rows(request.requested_execution, inventory_bytes)
    selftest["fixture_roster_sha256"] == selected.roster_sha256 ||
        throw(RunnerError(:invalid_result, "selftest full roster digest differs"))
    results = _runner_array(selftest["results"], "selftest results")
    length(results) == 6 ||
        throw(RunnerError(:invalid_result, "partial selftest cannot complete"))
    all_passed = true
    context = _runner_selftest_fixture_context(_runner_selftest_inventory(inventory_bytes))
    for (expected, value) in zip(selected.rows, results)
        verdict = _runner_authenticate_selftest_result(expected, value; context)
        all_passed &= verdict == "pass"
    end
    exit_code == (all_passed ? 0 : 1) || throw(
        RunnerError(
            :invalid_result,
            "selftest exit disagrees with six independent results",
        ),
    )
    return nothing
end

function _runner_selftest_numerical_row_result(
    row,
    execution,
    expected_identities,
    observed_identities,
    evidence_key::String,
    evidence,
    verdict,
)
    return Dict{String,Any}(
        "fixture_id" => row["fixture_id"],
        "comparison_kind" => "numerical",
        "expected_identity" => expected_identities,
        "observed_identity" => observed_identities,
        "comparison_evidence" => Dict(
            "kind" => "numerical",
            "admitted_route" => _execution_object(execution),
            evidence_key => evidence,
        ),
        "verdict" => verdict,
    )
end
