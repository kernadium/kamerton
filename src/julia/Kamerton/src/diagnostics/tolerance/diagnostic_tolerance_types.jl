function _tolerance_closed_object(value, fields::Tuple, role::String)
    value isa _JsonObject ||
        throw(DiagnosticError(:invalid_tolerance_evidence, "$role must be an object"))
    document = Dict(value.members)
    length(document) == length(fields) && Set(keys(document)) == Set(fields) || throw(
        DiagnosticError(:invalid_tolerance_evidence, "$role has missing or extra fields"),
    )
    return document
end

function _tolerance_count(value, role::String)
    value isa String && occursin(r"^(0|[1-9][0-9]{0,19})\z", value) || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "$role must be canonical uint64 decimal",
        ),
    )
    count = tryparse(UInt64, value)
    count === nothing &&
        throw(DiagnosticError(:invalid_tolerance_evidence, "$role exceeds uint64"))
    return count
end

"""Family-local projection of the selected canonical TOL comparison result."""
struct ToleranceComparisonNoEvidence
    status::String
    reason_id::String
    detail_ids::Tuple{Vararg{String}}
end

struct ToleranceElementwiseViolation
    flat_index::Int
    element_index::Tuple{Vararg{Int}}
    expected::Float64
    actual::Float64
    absolute_error::Float64
    limit::Float64
end

struct NumericToleranceComparisonDiagnostic
    comparison_id::String
    passed::Bool
    reference_norm::Float64
    error_norm::Float64
    absolute_limit::Float64
    relative_limit::Union{Nothing,Float64}
    effective_limit::Float64
    maximum_absolute_error::Float64
    maximum_finite_relative_error::Float64
    first_violating_flat_index::Union{Nothing,Int}
    bf16_mismatch_count::Union{Nothing,Int}
    bf16_permitted_mismatch_count::Union{Nothing,Int}
    maximum_nonexempt_bf16_code_distance::Union{Nothing,Int}
    failure_reason_ids::Tuple{Vararg{String}}
    max_abs_limit::Union{Nothing,Float64}
    elementwise_violation::Union{Nothing,ToleranceElementwiseViolation}
end

NumericToleranceComparisonDiagnostic(
    comparison_id::String,
    passed::Bool,
    reference_norm::Float64,
    error_norm::Float64,
    absolute_limit::Float64,
    relative_limit::Union{Nothing,Float64},
    effective_limit::Float64,
    maximum_absolute_error::Float64,
    maximum_finite_relative_error::Float64,
    first_violating_flat_index::Union{Nothing,Int},
    bf16_mismatch_count::Union{Nothing,Int},
    bf16_permitted_mismatch_count::Union{Nothing,Int},
    maximum_nonexempt_bf16_code_distance::Union{Nothing,Int},
    failure_reason_ids::Tuple{Vararg{String}},
) = NumericToleranceComparisonDiagnostic(
    comparison_id,
    passed,
    reference_norm,
    error_norm,
    absolute_limit,
    relative_limit,
    effective_limit,
    maximum_absolute_error,
    maximum_finite_relative_error,
    first_violating_flat_index,
    bf16_mismatch_count,
    bf16_permitted_mismatch_count,
    maximum_nonexempt_bf16_code_distance,
    failure_reason_ids,
    nothing,
    nothing,
)

struct ToleranceComparisonVerdict
    status::String
    comparisons::Tuple{Vararg{NumericToleranceComparisonDiagnostic}}
    exact_failure_reason_ids::Tuple{Vararg{String}}
end

_tolerance_no_evidence(reason::String, details) =
    ToleranceComparisonNoEvidence("no_evidence", reason, Tuple(String.(details)))

function _tolerance_nonnegative(value, role::String)
    value isa Real && !(value isa Bool) || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "$role must be a finite nonnegative number",
        ),
    )
    checked = Float64(value)
    isfinite(checked) && checked >= 0.0 || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "$role must be finite and nonnegative",
        ),
    )
    return checked
end

function _tolerance_result_document(value::ToleranceComparisonNoEvidence)
    return Dict{String,Any}(
        "status" => value.status,
        "reason_id" => value.reason_id,
        "detail_ids" => collect(value.detail_ids),
    )
end

function _tolerance_elementwise_document(
    violation::Union{Nothing,ToleranceElementwiseViolation},
)
    violation === nothing && return nothing
    violation.flat_index >= 0 && all(>=(0), violation.element_index) || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "elementwise violation index is negative",
        ),
    )
    all(
        isfinite,
        (violation.expected, violation.actual, violation.absolute_error, violation.limit),
    ) || throw(
        DataTypeError(
            :non_finite,
            "elementwise violation cannot serialize a nonfinite value",
        ),
    )
    violation.absolute_error >= 0.0 && violation.limit >= 0.0 || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "elementwise violation error or limit is negative",
        ),
    )
    return Dict{String,Any}(
        "flat_index" => violation.flat_index,
        "element_index" => collect(violation.element_index),
        "expected" => violation.expected,
        "actual" => violation.actual,
        "absolute_error" => violation.absolute_error,
        "limit" => violation.limit,
    )
end

function _tolerance_result_document(value::ToleranceComparisonVerdict)
    comparisons = Any[]
    for row in value.comparisons
        document = Dict{String,Any}(
            String(name) => getfield(row, name) for name in fieldnames(typeof(row))
        )
        document["failure_reason_ids"] = collect(row.failure_reason_ids)
        document["elementwise_violation"] =
            _tolerance_elementwise_document(row.elementwise_violation)
        row.max_abs_limit === nothing ||
            !isfinite(row.max_abs_limit) ||
            row.max_abs_limit >= 0.0 ||
            throw(
                DiagnosticError(
                    :invalid_tolerance_evidence,
                    "tolerance max_abs_limit is negative",
                ),
            )
        for name in (
            "first_violating_flat_index",
            "bf16_mismatch_count",
            "bf16_permitted_mismatch_count",
            "maximum_nonexempt_bf16_code_distance",
        )
            count = document[name]
            count === nothing ||
                count >= 0 ||
                throw(
                    DiagnosticError(
                        :invalid_tolerance_evidence,
                        "tolerance diagnostic count is negative",
                    ),
                )
        end
        all(value -> !(value isa AbstractFloat) || isfinite(value), values(document)) ||
            throw(
                DataTypeError(
                    :non_finite,
                    "tolerance diagnostic cannot serialize a nonfinite value",
                ),
            )
        push!(comparisons, document)
    end
    return Dict{String,Any}(
        "status" => value.status,
        "comparisons" => comparisons,
        "exact_failure_reason_ids" => collect(value.exact_failure_reason_ids),
    )
end
