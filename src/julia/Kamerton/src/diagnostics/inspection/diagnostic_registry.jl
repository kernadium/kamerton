const _DIAGNOSTIC_FIELDS = let
    component(identity, kind) = DiagnosticComponentDefinition(identity, kind)
    field(suffix, level, provenance, components...) = DiagnosticFieldDefinition(
        "diagnostics.raw.v1.$suffix",
        level,
        "diagnostics.formula.v1.$suffix",
        provenance,
        Tuple(components),
    )
    finite(identity) = component(identity, :finite_number)
    count(identity) = component(identity, :unsigned_count)
    (
        field(
            "per_neuron.activation_statistics",
            :per_neuron,
            :engine_snapshot,
            finite("activation_mean"),
            finite("activation_std"),
            finite("activation_min"),
            finite("activation_max"),
        ),
        field(
            "per_neuron.gradient_statistics",
            :per_neuron,
            :engine_snapshot,
            finite("gradient_mean"),
            finite("gradient_std"),
            finite("gradient_norm"),
        ),
        field(
            "per_neuron.zero_fraction",
            :per_neuron,
            :engine_snapshot,
            finite("zero_fraction"),
        ),
        field(
            "per_neuron.near_zero_fraction",
            :per_neuron,
            :engine_snapshot,
            finite("near_zero_fraction"),
        ),
        field(
            "per_neuron.contribution_score",
            :per_neuron,
            :engine_snapshot,
            finite("contribution_score"),
        ),
        field(
            "per_neuron.error_correlation_score",
            :per_neuron,
            :engine_snapshot,
            finite("error_correlation_score"),
        ),
        field(
            "per_neuron.gate_open_rate",
            :per_neuron,
            :engine_snapshot,
            finite("gate_open_rate"),
            finite("mean_sigmoid_gate"),
        ),
        field(
            "per_weight_block.absolute_mean",
            :per_weight_block,
            :engine_snapshot,
            finite("weight_abs_mean"),
            finite("gradient_abs_mean"),
        ),
        field(
            "per_weight_block.absolute_max",
            :per_weight_block,
            :engine_snapshot,
            finite("weight_abs_max"),
            finite("gradient_abs_max"),
        ),
        field(
            "per_weight_block.update_to_weight_ratio",
            :per_weight_block,
            :engine_and_optimizer_snapshots,
            finite("update_abs_mean"),
            finite("update_to_weight_ratio"),
        ),
        field(
            "per_weight_block.moment_norms",
            :per_weight_block,
            :optimizer_snapshot,
            finite("adamw_m_norm"),
            finite("adamw_v_norm"),
        ),
        field(
            "per_weight_block.quantization_error",
            :per_weight_block,
            :engine_and_optimizer_snapshots,
            finite("normalized_mean_round_trip_error"),
        ),
        field(
            "per_layer.activation_norm",
            :per_layer,
            :engine_snapshot,
            finite("activation_norm"),
        ),
        field(
            "per_layer.gradient_norm",
            :per_layer,
            :engine_snapshot,
            finite("gradient_norm"),
        ),
        field("per_layer.weight_norm", :per_layer, :engine_snapshot, finite("weight_norm")),
        field(
            "per_layer.update_norm",
            :per_layer,
            :engine_and_optimizer_snapshots,
            finite("update_norm"),
        ),
        field(
            "per_layer.dead_neuron_count",
            :per_layer,
            :engine_snapshot,
            count("dead_neuron_count"),
        ),
        field(
            "per_layer.high_error_neuron_count",
            :per_layer,
            :engine_snapshot,
            count("high_error_neuron_count"),
        ),
        field(
            "per_layer.saturation_count",
            :per_layer,
            :engine_snapshot,
            count("saturation_count"),
        ),
    )
end

_diagnostic_fields(level::Symbol) =
    filter(field -> field.level === level, _DIAGNOSTIC_FIELDS)

function _diagnostic_subjects(model::ModelConfiguration)
    total = big(model.block_count) * model.intermediate_width + model.block_count + 1
    total <= _DIAGNOSTIC_MAXIMUM_SUBJECT_COUNT || throw(
        DiagnosticError(
            :resource_bound_exceeded,
            "diagnostic subject roster exceeds its implementation resource bound",
        ),
    )
    plan = plan_parameter_shapes(model)
    weight_counts = Int[]
    sizehint!(weight_counts, length(plan))
    for descriptor in plan
        count =
            descriptor.kind === :matrix_weight ?
            cld(
                big(descriptor.shape.checked_element_count),
                _DIAGNOSTIC_WEIGHT_BLOCK_ELEMENT_COUNT,
            ) : big(1)
        total += count
        total <= _DIAGNOSTIC_MAXIMUM_SUBJECT_COUNT || throw(
            DiagnosticError(
                :resource_bound_exceeded,
                "diagnostic subject roster exceeds its implementation resource bound",
            ),
        )
        push!(weight_counts, Int(count))
    end
    subjects = DiagnosticSubjectId[]
    sizehint!(subjects, Int(total))
    for block = UInt64(0):(model.block_count-UInt64(1))
        for intermediate = UInt64(0):(model.intermediate_width-UInt64(1))
            push!(subjects, DiagnosticSubjectId(:per_neuron, block, intermediate))
        end
    end
    for parameter_index in eachindex(plan)
        for block_ordinal = 0:(weight_counts[parameter_index]-1)
            push!(
                subjects,
                DiagnosticSubjectId(:per_weight_block, parameter_index - 1, block_ordinal),
            )
        end
    end
    for layer = UInt64(0):model.block_count
        push!(subjects, DiagnosticSubjectId(:per_layer, layer))
    end
    return Tuple(subjects), plan
end

function _diagnostic_weight_block_range(
    descriptor::ParameterShapeDescriptor,
    block_ordinal::Int,
)
    element_count = descriptor.shape.checked_element_count
    block_count =
        descriptor.kind === :matrix_weight ?
        cld(element_count, _DIAGNOSTIC_WEIGHT_BLOCK_ELEMENT_COUNT) : UInt64(1)
    0 <= block_ordinal < block_count || throw(
        DiagnosticError(
            :invalid_subject,
            "diagnostic weight-block ordinal is outside its parameter",
        ),
    )
    descriptor.kind === :matrix_weight || return 1, Int(element_count)
    start = UInt64(block_ordinal) * _DIAGNOSTIC_WEIGHT_BLOCK_ELEMENT_COUNT
    count = min(_DIAGNOSTIC_WEIGHT_BLOCK_ELEMENT_COUNT, element_count - start)
    return Int(start) + 1, Int(count)
end

const _DIAGNOSTIC_UNAVAILABLE_REASONS = Dict{Symbol,DiagnosticUnavailableReason}(
    :activation_source_unavailable => DiagnosticUnavailableReason(
        "activation_source_unavailable",
        "The authenticated activation snapshot does not contain this required value.",
    ),
    :gradient_source_unavailable => DiagnosticUnavailableReason(
        "gradient_source_unavailable",
        "The authenticated gradient snapshot does not contain this required value.",
    ),
    :loss_source_unavailable => DiagnosticUnavailableReason(
        "loss_source_unavailable",
        "The authenticated per-sample loss snapshot does not contain this required value.",
    ),
    :gate_source_unavailable => DiagnosticUnavailableReason(
        "gate_source_unavailable",
        "The authenticated gate snapshot does not contain this required value.",
    ),
    :parameter_source_unavailable => DiagnosticUnavailableReason(
        "parameter_source_unavailable",
        "The authenticated parameter snapshot does not contain this required value.",
    ),
    :update_source_unavailable => DiagnosticUnavailableReason(
        "update_source_unavailable",
        "The authenticated gradient or optimizer snapshot cannot form this hypothetical update.",
    ),
    :optimizer_moment_source_unavailable => DiagnosticUnavailableReason(
        "optimizer_moment_source_unavailable",
        "The authenticated optimizer snapshot does not contain this required moment.",
    ),
    :quantization_source_unavailable => DiagnosticUnavailableReason(
        "quantization_source_unavailable",
        "This parameter is not q8-backed or its authenticated q8 codebook is unavailable.",
    ),
)

function _diagnostic_unavailable(reason::Symbol)
    value = get(_DIAGNOSTIC_UNAVAILABLE_REASONS, reason, nothing)
    value isa DiagnosticUnavailableReason || throw(
        DiagnosticError(
            :invalid_formula_result,
            "diagnostic unavailable reason is outside the closed registry",
        ),
    )
    return value
end
