function _tolerance_graph_asset_closure(asset)
    rows = Tuple(Dict(value.members) for value in asset["comparisons"])
    base = Dict{String,Float64}(
        row["comparison_id"] =>
            _tolerance_nonnegative(row["concrete_absolute_floor"], "concrete floor") for
        row in rows
    )
    length(base) == length(rows) && !isempty(rows) || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "duplicate or empty tolerance comparison inventory",
        ),
    )
    # Authenticate the whole asset's internal dependency closure, not only the
    # observable subset that the retained phase pack actually stores.
    resolved = Set{String}()
    for row in rows
        dependencies = Tuple(Dict(value.members) for value in row["dependencies"])
        all(
            dependency ->
                dependency["source_comparison_id"] in resolved &&
                dependency["source_absolute_floor"] ==
                base[dependency["source_comparison_id"]] &&
                dependency["propagated_absolute_floor"] == _tolerance_upper_product(
                    dependency["source_absolute_floor"],
                    dependency["amplification_factor"],
                ),
            dependencies,
        ) || throw(
            DiagnosticError(
                :invalid_tolerance_evidence,
                "tolerance dependency closure differs",
            ),
        )
        push!(resolved, row["comparison_id"])
    end
    return rows, base
end

function _tolerance_graph_missing_roles(declarations, golden, candidate)
    missing = String[]
    for (role, records) in (("golden", golden), ("candidate", candidate)),
        declaration in declarations

        name = declaration["comparison_id"]
        haskey(records, name) || push!(missing, role * ":missing:" * name)
    end
    return missing
end

function _tolerance_graph_tensor_contracts end

function _tolerance_record_values end

function _tolerance_compare_graph_observables(
    asset,
    declarations,
    golden,
    candidate,
    bindings::Tuple = (),
    admitted::Tuple = (),
)
    rows, base = _tolerance_graph_asset_closure(asset)
    requirements = _tolerance_requirements(asset["route_envelope_requirements"])
    by_name = Dict(row["comparison_id"] => row for row in rows)
    missing = _tolerance_graph_missing_roles(declarations, golden, candidate)
    isempty(missing) || return _tolerance_no_evidence("comparison_role_closure", missing)
    problems = _tolerance_graph_tensor_contracts(declarations, by_name, golden, candidate)
    isempty(problems) ||
        return _tolerance_no_evidence("comparison_tensor_contract", problems)
    resolution = _tolerance_resolve_bounds(base, requirements, bindings, admitted)
    resolution isa ToleranceComparisonNoEvidence && return resolution
    diagnostics = Tuple(
        map(declarations) do declaration
            name = declaration["comparison_id"]
            row = by_name[name]
            golden_values, golden_codes = _tolerance_record_values(golden[name])
            candidate_values, candidate_codes =
                _tolerance_record_values(candidate[name])
            gate =
                row["bfloat16_discrete_gate"] === nothing ? nothing :
                Dict(row["bfloat16_discrete_gate"].members)
            typed_gate =
                gate === nothing ? nothing :
                (;
                    permitted_count = Int(
                        _tolerance_count(gate["permitted_count"], "BF16 permitted count"),
                    ),
                    maximum_non_exempt_code_distance = Int(
                        gate["maximum_non_exempt_code_distance"],
                    ),
                )
            _tolerance_numeric_diagnostic(
                name,
                golden_values,
                candidate_values,
                resolution.effective_absolute_floors[name],
                row["relative_accumulation_limit"];
                golden_codes,
                candidate_codes,
                gate = typed_gate,
                exempt = Tuple(
                    Int(_tolerance_count(index, "BF16 exempt index")) for
                    index in row["cancellation_exempt_flat_indices"]
                ),
            )
        end,
    )
    return ToleranceComparisonVerdict(
        all(row -> row.passed, diagnostics) ? "pass" : "fail",
        diagnostics,
        (),
    )
end
