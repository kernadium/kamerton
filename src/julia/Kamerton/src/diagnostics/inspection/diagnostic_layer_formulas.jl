function _diagnostic_layer_require_loss_shape(losses, context)
    losses isa DiagnosticNumericSeries &&
    length(losses) == _diagnostic_workload(context).batch_size || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic per-sample loss shape disagrees with configuration",
        ),
    )
end

function _diagnostic_layer_signal_count(matrix, kind, losses)
    count = UInt64(0)
    for column = 1:matrix.column_count
        values = _diagnostic_column(matrix, column)
        if kind === :dead
            fraction = _diagnostic_fraction(values, _DIAGNOSTIC_ZERO_ABSOLUTE)
            count += fraction > _DIAGNOSTIC_DEAD_ZERO_FRACTION
        elseif kind === :high_error
            losses isa DiagnosticNumericSeries || throw(
                DiagnosticError(
                    :invalid_snapshot,
                    "diagnostic per-sample losses are invalid",
                ),
            )
            correlation = _diagnostic_error_correlation(values, losses)
            count += correlation > _DIAGNOSTIC_HIGH_ERROR_CORRELATION
        elseif kind === :saturated
            _, mean_sigmoid = _diagnostic_gate_rates(values)
            count += mean_sigmoid > _DIAGNOSTIC_SATURATED_OPEN_MEAN
            count += mean_sigmoid < _DIAGNOSTIC_SATURATED_CLOSED_MEAN
        else
            throw(
                DiagnosticError(:invalid_formula, "diagnostic layer count kind is invalid"),
            )
        end
    end
    return count, nothing
end

function _diagnostic_layer_signal_norm(context, signal_kind::Symbol, missing_reason::Symbol)
    matrix = _diagnostic_layer_signal(context, signal_kind)
    matrix === nothing && return _diagnostic_no_evidence(context, missing_reason)
    return _diagnostic_observe(
        context,
        :engine_snapshot,
        (_diagnostic_finite(_diagnostic_rms(matrix.values)),),
    )
end

function _diagnostic_layer_weight_norm(context)
    value = _diagnostic_layer_parameter_norm(context)
    value === nothing &&
        return _diagnostic_no_evidence(context, :parameter_source_unavailable)
    return _diagnostic_observe(context, :engine_snapshot, (_diagnostic_finite(value),))
end

function _diagnostic_layer_update_norm_metric(context)
    value = _diagnostic_layer_update_norm(context)
    value === nothing && return _diagnostic_no_evidence(context, :update_source_unavailable)
    return _diagnostic_observe(
        context,
        :engine_and_optimizer_snapshots,
        (_diagnostic_finite(value),),
    )
end

function _diagnostic_layer_signal(context, signal::Symbol)
    matrix = diagnostic_layer_signal(
        context.engine_snapshot,
        context.subject.primary_ordinal,
        signal,
    )
    matrix === nothing && return nothing
    matrix isa DiagnosticNumericMatrix || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic layer source returned the wrong value type",
        ),
    )
    model = context.configuration.model_configuration
    layer = context.subject.primary_ordinal
    expected_columns =
        signal === :activation_gradient && layer == model.block_count ? model.output_width :
        model.model_width
    layer <= model.block_count &&
    matrix.row_count == _diagnostic_workload(context).batch_size &&
    matrix.column_count == expected_columns || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic layer signal shape disagrees with configuration",
        ),
    )
    return matrix
end

function _diagnostic_belongs_to_layer(descriptor, layer, include_scale, block_count)
    if layer < block_count
        return descriptor.block_ordinal == layer && (
            descriptor.kind === :matrix_weight ||
            include_scale && descriptor.graph_role === :block_normalization_scale
        )
    end
    return layer == block_count &&
           descriptor.graph_role in (:final_normalization_scale, :output_projection_weight)
end

function _diagnostic_layer_parameter_norm(context)
    square_sum = 0.0
    found = false
    block_count = context.configuration.model_configuration.block_count
    for (parameter_index, descriptor) in enumerate(context.parameter_plan)
        _diagnostic_belongs_to_layer(
            descriptor,
            context.subject.primary_ordinal,
            false,
            block_count,
        ) || continue
        found = true
        values = diagnostic_parameter(context.engine_snapshot, parameter_index - 1)
        values === nothing && return nothing
        values isa DiagnosticNumericSeries || throw(
            DiagnosticError(
                :invalid_snapshot,
                "diagnostic parameter source returned the wrong value type",
            ),
        )
        _diagnostic_require_parameter_extent(context, parameter_index, values)
        square_sum =
            _diagnostic_add(square_sum, _diagnostic_sum_squares(values, 1, length(values)))
    end
    found ||
        throw(DiagnosticError(:invalid_subject, "diagnostic layer has no graph weights"))
    return sqrt(square_sum)
end

function _diagnostic_layer_update_norm(context)
    square_sum = 0.0
    found = false
    block_count = context.configuration.model_configuration.block_count
    for (parameter_index, descriptor) in enumerate(context.parameter_plan)
        _diagnostic_belongs_to_layer(
            descriptor,
            context.subject.primary_ordinal,
            true,
            block_count,
        ) || continue
        found = true
        hypothesis = _diagnostic_hypothetical_update(context, parameter_index)
        hypothesis === nothing && return nothing
        square_sum = _diagnostic_add(
            square_sum,
            _diagnostic_sum_squares(hypothesis.updates, 1, length(hypothesis.updates)),
        )
    end
    found ||
        throw(DiagnosticError(:invalid_subject, "diagnostic layer has no graph parameters"))
    return sqrt(square_sum)
end

function _diagnostic_layer_count(context, kind::Symbol)
    model = context.configuration.model_configuration
    layer = context.subject.primary_ordinal
    layer == model.block_count && return UInt64(0), nothing
    layer < model.block_count || throw(
        DiagnosticError(
            :invalid_subject,
            "diagnostic layer ordinal is outside the graph roster",
        ),
    )
    signal = kind === :saturated ? :gate_preactivation : :activation
    matrix = _diagnostic_neuron_matrix(context, layer, signal)
    matrix === nothing && return nothing,
    kind === :saturated ? :gate_source_unavailable : :activation_source_unavailable
    losses =
        kind === :high_error ? diagnostic_per_sample_losses(context.engine_snapshot) :
        nothing
    if kind === :high_error
        losses === nothing && return nothing, :loss_source_unavailable
        _diagnostic_layer_require_loss_shape(losses, context)
    end
    return _diagnostic_layer_signal_count(matrix, kind, losses)
end

function _diagnostic_layer_formula(context)
    field = context.field.field_id
    if field == "diagnostics.raw.v1.per_layer.activation_norm"
        return _diagnostic_layer_signal_norm(
            context,
            :activation,
            :activation_source_unavailable,
        )
    elseif field == "diagnostics.raw.v1.per_layer.gradient_norm"
        return _diagnostic_layer_signal_norm(
            context,
            :activation_gradient,
            :gradient_source_unavailable,
        )
    elseif field == "diagnostics.raw.v1.per_layer.weight_norm"
        return _diagnostic_layer_weight_norm(context)
    elseif field == "diagnostics.raw.v1.per_layer.update_norm"
        return _diagnostic_layer_update_norm_metric(context)
    end
    count_kind = if field == "diagnostics.raw.v1.per_layer.dead_neuron_count"
        :dead
    elseif field == "diagnostics.raw.v1.per_layer.high_error_neuron_count"
        :high_error
    elseif field == "diagnostics.raw.v1.per_layer.saturation_count"
        :saturated
    else
        throw(DiagnosticError(:invalid_formula, "per-layer formula is outside the registry"))
    end
    value, unavailable = _diagnostic_layer_count(context, count_kind)
    value === nothing && return _diagnostic_no_evidence(context, unavailable::Symbol)
    return _diagnostic_observe(
        context,
        :engine_snapshot,
        (DiagnosticRawValue(:unsigned_count, 0.0, UInt64(value)),),
    )
end
