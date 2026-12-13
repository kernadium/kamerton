function _tolerance_requirement_identities(row)
    for name in ("requirement_id", "route_id", "target_comparison_id", "physical_reason_id")
        row[name] isa String && !isempty(row[name]) || throw(
            DiagnosticError(:invalid_tolerance_evidence, "elementary identity is empty"),
        )
    end
    overlap = row["base_floor_overlap_reason_id"]
    overlap === nothing ||
        overlap isa String && !isempty(overlap) ||
        throw(
            DiagnosticError(
                :invalid_tolerance_evidence,
                "elementary overlap reason is invalid",
            ),
        )
    return overlap
end

function _tolerance_requirement_bindings(requirements, bindings)
    ordered = sort!(collect(requirements); by = row -> row.requirement_id)
    identifiers = Tuple(row.requirement_id for row in ordered)
    length(unique(identifiers)) == length(identifiers) || throw(
        DiagnosticError(:invalid_tolerance_evidence, "duplicate elementary requirement"),
    )
    bound = Dict{String,String}()
    for binding in bindings
        binding.requirement_id in identifiers && !haskey(bound, binding.requirement_id) ||
            throw(
                DiagnosticError(
                    :invalid_tolerance_evidence,
                    "unknown or duplicate elementary binding",
                ),
            )
        bound[binding.requirement_id] = binding.catalog_route_id
    end
    return ordered, bound
end

function _tolerance_select_requirements(base, ordered, bound, admitted)
    selected = Any[]
    unresolved = String[]
    for requirement in ordered
        haskey(base, requirement.target_comparison_id) || throw(
            DiagnosticError(
                :invalid_tolerance_evidence,
                "elementary target has no base floor",
            ),
        )
        route_id = get(bound, requirement.requirement_id, nothing)
        routes = filter(route -> route.catalog_route_id == route_id, admitted)
        envelopes =
            isempty(routes) ? () :
            filter(
                item -> item.function_family == requirement.function_family,
                only(routes).function_envelopes,
            )
        coefficients =
            isempty(envelopes) ? () :
            filter(
                item -> item.evaluation_dtype == only(envelopes).evaluation_dtype,
                requirement.ulp_coefficients,
            )
        if route_id === nothing || isempty(envelopes) || isempty(coefficients)
            push!(unresolved, requirement.requirement_id)
            continue
        end
        envelope, coefficient = only(envelopes), only(coefficients)
        contribution = _tolerance_upper_product(
            coefficient.absolute_contribution_per_ulp,
            envelope.maximum_error_ulps,
        )
        push!(
            selected,
            (;
                requirement_id = requirement.requirement_id,
                target_comparison_id = requirement.target_comparison_id,
                catalog_route_id = route_id,
                evaluation_dtype = envelope.evaluation_dtype,
                maximum_error_ulps = Float64(envelope.maximum_error_ulps),
                absolute_contribution = contribution,
                base_floor_overlap_reason_id = requirement.base_floor_overlap_reason_id,
            ),
        )
    end
    return selected, unresolved
end

function _tolerance_accumulate_contributions(base, selected)
    effective =
        Dict(identifier => base[identifier] for identifier in sort!(collect(keys(base))))
    subtotals = Dict(identifier => 0.0 for identifier in keys(effective))
    overlaps = String[]
    for row in selected
        target = row.target_comparison_id
        effective[target] =
            _tolerance_upper_sum(effective[target], row.absolute_contribution)
        subtotals[target] =
            _tolerance_upper_sum(subtotals[target], row.absolute_contribution)
        row.base_floor_overlap_reason_id === nothing ||
            push!(overlaps, row.base_floor_overlap_reason_id)
    end
    return _ResolvedToleranceBounds(
        effective,
        subtotals,
        Tuple(selected),
        Tuple(sort!(unique(overlaps))),
    )
end

function _tolerance_requirement_coefficient(value)
    coefficient = _tolerance_closed_object(
        value,
        (
            "evaluation_dtype",
            "result_quantum_norm",
            "propagation_coefficient",
            "absolute_contribution_per_ulp",
        ),
        "elementary coefficient",
    )
    coefficient["evaluation_dtype"] in ("binary32", "binary64") || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "elementary evaluation dtype is unsupported",
        ),
    )
    quantum = _tolerance_nonnegative(coefficient["result_quantum_norm"], "result quantum")
    propagation = _tolerance_nonnegative(
        coefficient["propagation_coefficient"],
        "propagation coefficient",
    )
    contribution = _tolerance_nonnegative(
        coefficient["absolute_contribution_per_ulp"],
        "ULP contribution",
    )
    contribution == _tolerance_upper_product(quantum, propagation) || throw(
        DiagnosticError(:invalid_tolerance_evidence, "ULP coefficient arithmetic differs"),
    )
    (;
        evaluation_dtype = coefficient["evaluation_dtype"],
        absolute_contribution_per_ulp = contribution,
    )
end

function _tolerance_requirement(value)
    row = _tolerance_closed_object(
        value,
        (
            "requirement_id",
            "route_id",
            "function_family",
            "target_comparison_id",
            "ulp_coefficients",
            "catalog_series_id",
            "physical_reason_id",
            "base_floor_overlap_reason_id",
        ),
        "elementary requirement",
    )
    row["catalog_series_id"] == "tol001_elementary_envelopes_v1" || throw(
        DiagnosticError(:invalid_tolerance_evidence, "elementary catalog series differs"),
    )
    coefficients = Tuple(map(_tolerance_requirement_coefficient, row["ulp_coefficients"]))
    isempty(coefficients) && throw(
        DiagnosticError(:invalid_tolerance_evidence, "elementary coefficients are empty"),
    )
    length(unique(item.evaluation_dtype for item in coefficients)) ==
    length(coefficients) ||
        throw(DiagnosticError(:invalid_tolerance_evidence, "duplicate elementary dtype"))
    row["function_family"] in ("division", "exp", "log", "reciprocal", "sqrt") || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "elementary function family is unsupported",
        ),
    )
    overlap = _tolerance_requirement_identities(row)
    (;
        requirement_id = row["requirement_id"],
        route_id = row["route_id"],
        function_family = row["function_family"],
        target_comparison_id = row["target_comparison_id"],
        ulp_coefficients = coefficients,
        base_floor_overlap_reason_id = overlap,
    )
end

struct _ResolvedToleranceBounds
    effective_absolute_floors::Dict{String,Float64}
    route_absolute_subtotals::Dict{String,Float64}
    route_contributions::Tuple
    conservative_overlap_reason_ids::Tuple{Vararg{String}}
end

"""The selected resolver: ordered open slots, no partial resolution or inferred route admission."""
function _tolerance_resolve_bounds(
    base::Dict{String,Float64},
    requirements::Tuple,
    bindings::Tuple,
    admitted::Tuple,
)
    isempty(base) &&
        throw(DiagnosticError(:invalid_tolerance_evidence, "base floors must be nonempty"))
    foreach(value -> _tolerance_nonnegative(value, "base floor"), values(base))
    ordered, bound = _tolerance_requirement_bindings(requirements, bindings)
    selected, unresolved = _tolerance_select_requirements(base, ordered, bound, admitted)
    isempty(unresolved) ||
        return _tolerance_no_evidence("unresolved_elementary_function_envelope", unresolved)
    return _tolerance_accumulate_contributions(base, selected)
end

function _tolerance_requirements(values)
    return Tuple(map(values) do value
        _tolerance_requirement(value)
    end)
end
