function _tolerance_optimizer_groups(asset, plan)
    groups = Tuple(
        Tuple(Dict(value.members) for value in asset[group]) for
        group in ("master_parameters", "first_moments", "second_moments")
    )
    all(group -> length(group) == length(plan), groups) || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "optimizer tolerance group extent differs",
        ),
    )
    for (group, suffix) in
        zip(groups, (".master_parameter", ".first_moment", ".second_moment"))
        Tuple(row["comparison_id"] for row in group) ==
        Tuple(descriptor.name.canonical_name * suffix for descriptor in plan) || throw(
            DiagnosticError(
                :invalid_tolerance_evidence,
                "optimizer tolerance group order differs",
            ),
        )
    end
    beta_rows = (
        Dict(asset["first_beta_product"].members),
        Dict(asset["second_beta_product"].members),
    )
    return groups, beta_rows
end

function _tolerance_optimizer_base(rows)
    base = Dict{String,Float64}()
    for row in rows
        shape = Tuple(row["shape"])
        floor = _tolerance_floor_coordinates(row["per_coordinate_absolute_limits"], shape)
        absolute = _tolerance_nonnegative(row["concrete_absolute_floor"], "optimizer floor")
        _tolerance_norm_is_covered(absolute, floor) || throw(
            DiagnosticError(
                :invalid_tolerance_evidence,
                "optimizer floor underbounds coordinates",
            ),
        )
        base[row["comparison_id"]] = absolute
    end
    length(base) == length(rows) || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "duplicate optimizer comparison identity",
        ),
    )
    return base
end

function _tolerance_optimizer_q8_bindings(plan, groups, golden)
    for index in eachindex(plan),
        (group, field) in ((groups[2], :first_moment), (groups[3], :second_moment))

        moment = getfield(golden.state.optimizer_state.parameter_states[index], field)
        row = group[index]
        q8 = row["q8_reconstruction"]
        if moment isa BlockwiseQ8MomentStorage
            q8 === nothing && throw(
                DiagnosticError(
                    :invalid_tolerance_evidence,
                    "q8 comparison omits reconstruction floor",
                ),
            )
            limits =
                _tolerance_validate_q8_binding(q8, moment, plan[index].shape.dimensions)
            combined = _tolerance_floor_coordinates(
                row["per_coordinate_absolute_limits"],
                plan[index].shape.dimensions,
            )
            all(combined .>= limits) || throw(
                DiagnosticError(
                    :invalid_tolerance_evidence,
                    "moment floor underbounds q8 child",
                ),
            )
        elseif q8 !== nothing
            throw(
                DiagnosticError(
                    :invalid_tolerance_evidence,
                    "binary32 moment cannot carry a q8 floor",
                ),
            )
        end
    end
end

# source-exception: rules=SOURCE_FUNCTION_SIZE; reason=Keep optimizer state authentication, exact beta checks, and per-parameter tolerance diagnostics in one comparison pass; owner=Julia Family
function _tolerance_compare_optimizer_state(
    asset,
    configuration,
    golden,
    candidate,
    bindings::Tuple = (),
    admitted::Tuple = (),
)
    model = configuration.model_configuration
    optimizer = configuration.optimizer_configuration::OptimizerConfiguration
    asset["asset_version"] == "tol001_optimizer_apply_asset_v1" || throw(
        DiagnosticError(:invalid_tolerance_evidence, "optimizer tolerance version differs"),
    )
    expected_count = _tolerance_count(asset["exact_update_count"], "tolerance update count")
    expected_count == golden.state.optimizer_state.cohort_ages.update_count || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "tolerance count differs from golden state",
        ),
    )
    _validate_optimizer_state(
        model,
        optimizer,
        golden.parameters.parameter_generation_id,
        golden.state.optimizer_state,
    )
    _validate_optimizer_state(
        model,
        optimizer,
        candidate.parameter_registry.parameter_generation_id,
        candidate.state_and_ledger.optimizer_state,
    )
    plan = plan_parameter_shapes(model)
    groups, beta_rows = _tolerance_optimizer_groups(asset, plan)
    rows = (groups[1]..., groups[2]..., groups[3]..., beta_rows...)
    base = _tolerance_optimizer_base(rows)
    # Complete golden storage authentication and q8 data-dependent binding precede
    # elementary resolution, as in the selected canonical optimizer comparator.
    _tolerance_optimizer_q8_bindings(plan, groups, golden)
    requirements = _tolerance_requirements(asset["route_envelope_requirements"])
    exact_rows, exact = _tolerance_optimizer_exact_rows(
        beta_rows,
        requirements,
        golden,
        candidate,
        base,
        expected_count,
    )
    exact_passed = isempty(exact) && all(row -> row.passed, exact_rows)
    resolution = _tolerance_resolve_bounds(base, requirements, bindings, admitted)
    if resolution isa ToleranceComparisonNoEvidence
        exact_passed && return resolution
        return ToleranceComparisonVerdict("fail", Tuple(exact_rows), exact)
    end
    diagnostics = NumericToleranceComparisonDiagnostic[]
    for index in eachindex(plan)
        golden_state = golden.state.optimizer_state.parameter_states[index]
        candidate_state = candidate.state_and_ledger.optimizer_state.parameter_states[index]
        values = (
            (
                Float64.(parameter_values(golden.parameters[index])),
                Float64.(parameter_values(candidate.parameter_registry[index])),
            ),
            (
                _tolerance_moment_values(golden_state.first_moment),
                _tolerance_moment_values(candidate_state.first_moment),
            ),
            (
                _tolerance_moment_values(golden_state.second_moment),
                _tolerance_moment_values(candidate_state.second_moment),
            ),
        )
        for (group, pair) in zip(groups, values)
            name = group[index]["comparison_id"]
            push!(
                diagnostics,
                _tolerance_numeric_diagnostic(
                    name,
                    pair[1],
                    pair[2],
                    resolution.effective_absolute_floors[name],
                    nothing,
                ),
            )
        end
    end
    append!(diagnostics, exact_rows)
    status = exact_passed && all(row -> row.passed, diagnostics) ? "pass" : "fail"
    return ToleranceComparisonVerdict(status, Tuple(diagnostics), exact)
end

"""
Judge the beta products and the update count before any envelope is resolved.

Beta products are products of exact constants (no division or square root) and the update
count is exact, so a missing route envelope elsewhere can never hide their failure.
"""
function _tolerance_optimizer_exact_rows(
    beta_rows,
    requirements,
    golden,
    candidate,
    base,
    expected_count,
)
    beta_ids = Set(row["comparison_id"] for row in beta_rows)
    any(row -> row.target_comparison_id in beta_ids, requirements) && throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "beta-product rows take no elementary envelope",
        ),
    )
    rows = NumericToleranceComparisonDiagnostic[]
    expected_products = _cohort_products(golden.state.optimizer_state.cohort_ages)
    observed_products =
        _cohort_products(candidate.state_and_ledger.optimizer_state.cohort_ages)
    for (row, expected, observed) in zip(beta_rows, expected_products, observed_products)
        name = row["comparison_id"]
        push!(
            rows,
            _tolerance_numeric_diagnostic(
                name,
                Float64.(expected),
                Float64.(observed),
                base[name],
                nothing,
            ),
        )
    end
    exact =
        candidate.state_and_ledger.optimizer_state.cohort_ages.update_count ==
        expected_count ? () : ("exact_update_count",)
    return rows, exact
end
