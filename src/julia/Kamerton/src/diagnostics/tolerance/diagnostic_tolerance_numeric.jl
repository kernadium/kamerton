function _tolerance_numeric_maximum_relative(finite_candidate, golden, errors)
    maximum_relative = 0.0
    if finite_candidate
        for index in eachindex(golden)
            golden[index] == 0.0 && continue
            ratio = errors[index] / abs(golden[index])
            isfinite(ratio) && (maximum_relative = max(maximum_relative, ratio))
        end
    else
        maximum_relative = Inf
    end
    return maximum_relative
end

_tolerance_ordered_bf16(raw::UInt16) =
    raw & 0x8000 != 0 ? 0x8000 - Int(raw & 0x7fff) : 0x8000 + Int(raw & 0x7fff)

function _tolerance_bf16_diagnostics(
    golden::Vector{UInt16},
    candidate::Vector{UInt16},
    gate,
    exempt,
)
    length(golden) == length(candidate) ||
        throw(DiagnosticError(:invalid_tolerance_evidence, "bf16 code extents disagree"))
    mismatches = count(index -> golden[index] != candidate[index], eachindex(golden))
    maximum_distance = 0
    first_rail = nothing
    exemptions = Set(exempt)
    for index in eachindex(golden)
        index - 1 in exemptions && continue
        distance = abs(
            _tolerance_ordered_bf16(candidate[index]) -
            _tolerance_ordered_bf16(golden[index]),
        )
        maximum_distance = max(maximum_distance, distance)
        distance > gate.maximum_non_exempt_code_distance &&
            first_rail === nothing &&
            (first_rail = index - 1)
    end
    failures = String[]
    mismatches > gate.permitted_count && push!(failures, "bf16_mismatch_count")
    first_rail !== nothing && push!(failures, "bf16_non_exempt_code_distance")
    return mismatches, gate.permitted_count, maximum_distance, first_rail, failures
end

# source-exception: rules=SOURCE_COMPLEXITY; reason=Normwise coverage, optional bf16 code-rail comparison, and ordered first-violation selection share one coupled tolerance verdict; owner=Julia Family
function _tolerance_numeric_diagnostic(
    comparison_id::String,
    golden::Vector{Float64},
    candidate::Vector{Float64},
    absolute_limit,
    relative_accumulation_limit;
    golden_codes = nothing,
    candidate_codes = nothing,
    gate = nothing,
    exempt = (),
)
    length(golden) == length(candidate) && !isempty(golden) || throw(
        DiagnosticError(:invalid_tolerance_evidence, "comparison tensor extents disagree"),
    )
    all(isfinite, golden) || throw(
        DiagnosticError(:invalid_tolerance_evidence, "authenticated golden must be finite"),
    )
    reference_norm = _tolerance_upper_norm(golden)
    absolute = _tolerance_nonnegative(absolute_limit, "absolute limit")
    relative =
        relative_accumulation_limit === nothing ? nothing :
        _tolerance_upper_product(relative_accumulation_limit, reference_norm)
    effective = relative === nothing ? absolute : max(absolute, relative)
    finite_candidate = all(isfinite, candidate)
    errors = finite_candidate ? abs.(candidate .- golden) : fill(Inf, length(golden))
    error_norm = finite_candidate ? _tolerance_upper_norm(errors) : Inf
    normwise = finite_candidate && _tolerance_norm_is_covered(effective, errors)
    maximum_relative = _tolerance_numeric_maximum_relative(finite_candidate, golden, errors)
    failures = String[]
    finite_candidate || push!(failures, "nonfinite_candidate")
    finite_candidate && !normwise && push!(failures, "normwise_limit")
    mismatches = permitted = maximum_distance = first_rail = nothing
    if golden_codes !== nothing || candidate_codes !== nothing
        golden_codes !== nothing && candidate_codes !== nothing && gate !== nothing ||
            throw(
                DiagnosticError(
                    :invalid_tolerance_evidence,
                    "bf16 comparison requires both codes and its gate",
                ),
            )
        mismatches, permitted, maximum_distance, first_rail, bf16_failures =
            _tolerance_bf16_diagnostics(golden_codes, candidate_codes, gate, exempt)
        append!(failures, bf16_failures)
    end
    first_violation = if !finite_candidate
        (findfirst(value -> !isfinite(value), candidate)::Int) - 1
    elseif first_rail !== nothing
        first_rail
    elseif !normwise
        findmax(errors)[2] - 1
    elseif mismatches !== nothing && mismatches > permitted
        expected_codes = golden_codes::Vector{UInt16}
        observed_codes = candidate_codes::Vector{UInt16}
        (
            findfirst(
                index -> expected_codes[index] != observed_codes[index],
                eachindex(expected_codes),
            )::Int
        ) - 1
    else
        nothing
    end
    return NumericToleranceComparisonDiagnostic(
        comparison_id,
        isempty(failures),
        reference_norm,
        error_norm,
        absolute,
        relative,
        effective,
        maximum(errors),
        maximum_relative,
        first_violation,
        mismatches,
        permitted,
        maximum_distance,
        Tuple(failures),
    )
end
