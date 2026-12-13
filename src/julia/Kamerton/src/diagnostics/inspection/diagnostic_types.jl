const _DIAGNOSTIC_FIELD_CONTRACT_ID = "kamerton:diagnostics-raw-fields:1.0"
const _DIAGNOSTIC_MAXIMUM_SUBJECT_COUNT = 1_000_000
const _DIAGNOSTIC_WEIGHT_BLOCK_ELEMENT_COUNT = UInt64(256)

function _diagnostic_checked_integer(
    ::Type{IntegerType},
    value,
    minimum,
    maximum,
    code::Symbol,
    message::AbstractString,
) where {IntegerType<:Integer}
    value isa Integer && !(value isa Bool) && minimum <= value <= maximum ||
        throw(DiagnosticError(code, message))
    return IntegerType(value)
end

_diagnostic_checked_int(value, minimum, maximum, code, message) =
    _diagnostic_checked_integer(Int, value, minimum, maximum, code, message)

_diagnostic_checked_uint64(value, code, message) =
    _diagnostic_checked_integer(UInt64, value, 0, typemax(UInt64), code, message)

"""Immutable finite binary64 values owned by a read-only diagnostic snapshot."""
struct DiagnosticNumericSeries
    values::Tuple{Vararg{Float64}}

    function DiagnosticNumericSeries(values)
        values isa Tuple ||
            values isa AbstractVector ||
            throw(
                DiagnosticError(
                    :invalid_snapshot,
                    "diagnostic series must be one finite collection",
                ),
            )
        captured = Tuple(Float64(value) for value in values)
        !isempty(captured) && all(isfinite, captured) || throw(
            DiagnosticError(
                :invalid_snapshot,
                "diagnostic series must contain finite binary64 values",
            ),
        )
        new(captured)
    end
end

Base.length(series::DiagnosticNumericSeries) = length(series.values)
Base.getindex(series::DiagnosticNumericSeries, index::Int) = series.values[index]
Base.iterate(series::DiagnosticNumericSeries, state...) = iterate(series.values, state...)

"""Immutable row-major binary64 matrix with explicit positive extents."""
struct DiagnosticNumericMatrix
    row_count::Int
    column_count::Int
    values::DiagnosticNumericSeries

    function DiagnosticNumericMatrix(row_count, column_count, values)
        rows = _diagnostic_checked_int(
            row_count,
            1,
            typemax(Int),
            :invalid_snapshot,
            "diagnostic matrix row count must be a positive local integer",
        )
        columns = _diagnostic_checked_int(
            column_count,
            1,
            typemax(Int),
            :invalid_snapshot,
            "diagnostic matrix column count must be a positive local integer",
        )
        series =
            values isa DiagnosticNumericSeries ? values : DiagnosticNumericSeries(values)
        big(rows) * columns == length(series) || throw(
            DiagnosticError(
                :invalid_snapshot,
                "diagnostic matrix values disagree with their row-major extents",
            ),
        )
        new(rows, columns, series)
    end
end

function _diagnostic_matrix_value(matrix::DiagnosticNumericMatrix, row::Int, column::Int)
    1 <= row <= matrix.row_count && 1 <= column <= matrix.column_count || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic matrix coordinate is outside its snapshot",
        ),
    )
    return matrix.values[(row-1)*matrix.column_count+column]
end

"""Logical optimizer inputs for one parameter; diagnostics owns every formula over them."""
struct DiagnosticOptimizerParameterSnapshot
    first_moment::DiagnosticNumericSeries
    second_moment::DiagnosticNumericSeries
    first_beta_product::DiagnosticNumericSeries
    second_beta_product::DiagnosticNumericSeries
    uses_blockwise_q8::Bool

    function DiagnosticOptimizerParameterSnapshot(
        first_moment::DiagnosticNumericSeries,
        second_moment::DiagnosticNumericSeries,
        first_beta_product::DiagnosticNumericSeries,
        second_beta_product::DiagnosticNumericSeries,
        uses_blockwise_q8::Bool,
    )
        count = length(first_moment)
        length(second_moment) == count &&
        length(first_beta_product) == count &&
        length(second_beta_product) == count || throw(
            DiagnosticError(
                :invalid_snapshot,
                "diagnostic optimizer inputs require one value per parameter element",
            ),
        )
        all(value -> value >= 0.0, second_moment) || throw(
            DiagnosticError(
                :invalid_snapshot,
                "diagnostic second moments must be nonnegative",
            ),
        )
        all(value -> 0.0 <= value <= 1.0, first_beta_product) &&
        all(value -> 0.0 <= value <= 1.0, second_beta_product) || throw(
            DiagnosticError(
                :invalid_snapshot,
                "diagnostic cohort beta products must be in the closed unit interval",
            ),
        )
        new(
            first_moment,
            second_moment,
            first_beta_product,
            second_beta_product,
            uses_blockwise_q8,
        )
    end
end

abstract type AbstractDiagnosticEngineSnapshot end
abstract type AbstractDiagnosticOptimizerSnapshot end

# Consumer-owned read-only snapshot ports; adapters only add implementations.
function diagnostic_configuration_sha256 end
function diagnostic_parameter_generation_id end
function diagnostic_snapshot_identity end
function diagnostic_parameter end
function diagnostic_parameter_gradient end
function diagnostic_per_sample_losses end
function diagnostic_layer_signal end
function diagnostic_neuron_signal end
function diagnostic_optimizer_variant end
function diagnostic_first_moment_codebook end
function diagnostic_optimizer_parameter_state end

diagnostic_configuration_sha256(::AbstractDiagnosticEngineSnapshot) = throw(
    DiagnosticError(:invalid_snapshot, "engine snapshot lacks configuration authority"),
)
diagnostic_parameter_generation_id(::AbstractDiagnosticEngineSnapshot) =
    throw(DiagnosticError(:invalid_snapshot, "engine snapshot lacks parameter authority"))
diagnostic_snapshot_identity(::AbstractDiagnosticEngineSnapshot) =
    throw(DiagnosticError(:invalid_snapshot, "engine snapshot lacks an evidence identity"))
diagnostic_parameter(::AbstractDiagnosticEngineSnapshot, ::Int) = nothing
diagnostic_parameter_gradient(::AbstractDiagnosticEngineSnapshot, ::Int) = nothing
diagnostic_per_sample_losses(::AbstractDiagnosticEngineSnapshot) = nothing
diagnostic_layer_signal(::AbstractDiagnosticEngineSnapshot, ::Int, ::Symbol) = nothing
diagnostic_neuron_signal(::AbstractDiagnosticEngineSnapshot, ::Int, ::Symbol) = nothing

diagnostic_configuration_sha256(::AbstractDiagnosticOptimizerSnapshot) = throw(
    DiagnosticError(:invalid_snapshot, "optimizer snapshot lacks configuration authority"),
)
diagnostic_parameter_generation_id(::AbstractDiagnosticOptimizerSnapshot) = throw(
    DiagnosticError(:invalid_snapshot, "optimizer snapshot lacks parameter authority"),
)
diagnostic_snapshot_identity(::AbstractDiagnosticOptimizerSnapshot) = throw(
    DiagnosticError(:invalid_snapshot, "optimizer snapshot lacks an evidence identity"),
)
diagnostic_optimizer_variant(::AbstractDiagnosticOptimizerSnapshot) =
    throw(DiagnosticError(:invalid_snapshot, "optimizer snapshot lacks a variant identity"))
diagnostic_first_moment_codebook(::AbstractDiagnosticOptimizerSnapshot) = nothing
diagnostic_optimizer_parameter_state(::AbstractDiagnosticOptimizerSnapshot, ::Int) = nothing

struct DiagnosticComponentDefinition
    identity::String
    numeric_kind::Symbol
end

struct DiagnosticFieldDefinition
    field_id::String
    level::Symbol
    formula_id::String
    provenance_class::Symbol
    components::Tuple{Vararg{DiagnosticComponentDefinition}}
end

struct DiagnosticSubjectId
    level::Symbol
    primary_ordinal::Int
    member_ordinal::Union{Nothing,Int}
    canonical_identity::String

    function DiagnosticSubjectId(level::Symbol, primary_ordinal, member_ordinal = nothing)
        level in (:per_neuron, :per_weight_block, :per_layer) || throw(
            DiagnosticError(
                :invalid_subject,
                "diagnostic subject level is outside the closed registry",
            ),
        )
        primary = _diagnostic_checked_int(
            primary_ordinal,
            0,
            typemax(Int),
            :invalid_subject,
            "diagnostic subject ordinal must be a nonnegative local integer",
        )
        member = if level === :per_layer
            member_ordinal === nothing || throw(
                DiagnosticError(
                    :invalid_subject,
                    "diagnostic subject coordinates disagree with their level",
                ),
            )
            nothing
        else
            _diagnostic_checked_int(
                member_ordinal,
                0,
                typemax(Int),
                :invalid_subject,
                "diagnostic subject member must be a nonnegative local integer",
            )
        end
        prefix =
            level === :per_neuron ? "per_neuron:" :
            level === :per_weight_block ? "per_weight_block:" : "per_layer:"
        identity = member === nothing ? "$prefix$primary" : "$prefix$primary:$member"
        new(level, primary, member, identity)
    end
end

Base.:(==)(left::DiagnosticSubjectId, right::DiagnosticSubjectId) =
    left.level === right.level &&
    left.primary_ordinal == right.primary_ordinal &&
    left.member_ordinal == right.member_ordinal
Base.hash(value::DiagnosticSubjectId, seed::UInt) =
    hash((value.level, value.primary_ordinal, value.member_ordinal), seed)

struct DiagnosticRawValue
    numeric_kind::Symbol
    number::Float64
    count::UInt64

    function DiagnosticRawValue(numeric_kind::Symbol, number, count)
        numeric_kind in (:finite_number, :unsigned_count) || throw(
            DiagnosticError(
                :invalid_formula_result,
                "diagnostic raw-value kind is outside the closed registry",
            ),
        )
        converted_number = try
            Float64(number)
        catch error
            error isa InexactError ||
                error isa MethodError ||
                error isa OverflowError ||
                rethrow()
            throw(
                DiagnosticError(
                    :invalid_formula_result,
                    "diagnostic number must be finite",
                ),
            )
        end
        converted_count = _diagnostic_checked_uint64(
            count,
            :invalid_formula_result,
            "diagnostic count must be an unsigned 64-bit integer",
        )
        if numeric_kind === :finite_number
            isfinite(converted_number) && converted_count == 0 || throw(
                DiagnosticError(
                    :invalid_formula_result,
                    "diagnostic finite numbers require a finite value and zero count payload",
                ),
            )
        else
            reinterpret(UInt64, converted_number) == UInt64(0) || throw(
                DiagnosticError(
                    :invalid_formula_result,
                    "diagnostic counts require a canonical positive-zero number payload",
                ),
            )
        end
        new(numeric_kind, converted_number, converted_count)
    end
end

_diagnostic_finite(value) = DiagnosticRawValue(:finite_number, value, UInt64(0))

struct DiagnosticRawNumbers
    values::Tuple{Vararg{DiagnosticRawValue}}

    function DiagnosticRawNumbers(field::DiagnosticFieldDefinition, values)
        captured = Tuple(values)
        length(captured) == length(field.components) && all(eachindex(captured)) do index
            captured[index] isa DiagnosticRawValue &&
            captured[index].numeric_kind === field.components[index].numeric_kind
        end || throw(
            DiagnosticError(
                :invalid_formula_result,
                "diagnostic result arity or kinds disagree with the field registry",
            ),
        )
        new(captured)
    end
end

struct DiagnosticProvenance
    provenance_class::Symbol
    identity_sha256::String
end

struct DiagnosticUnavailableReason
    reason_code::String
    message::String
end

struct DiagnosticMetric
    subject_id::DiagnosticSubjectId
    field::DiagnosticFieldDefinition
    disposition::Symbol
    raw_numbers::Union{Nothing,DiagnosticRawNumbers}
    provenance::Union{Nothing,DiagnosticProvenance}
    unavailable_reason::Union{Nothing,DiagnosticUnavailableReason}
    evaluation_identity_sha256::String
end

struct DiagnosticInspection
    registry_version::String
    configuration_sha256::String
    snapshot_identity_sha256::String
    metrics::Tuple{Vararg{DiagnosticMetric}}
    inspection_identity_sha256::String
end

struct DiagnosticInspectionRequest
    configuration::ConfigurationRecord
    engine_snapshot::AbstractDiagnosticEngineSnapshot
    optimizer_snapshot::Union{Nothing,AbstractDiagnosticOptimizerSnapshot}
end
