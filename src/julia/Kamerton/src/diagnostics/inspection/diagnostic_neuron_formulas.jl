function _diagnostic_neuron_activation_statistics(context, activation)
    activation === nothing &&
        return _diagnostic_no_evidence(context, :activation_source_unavailable)
    mean, standard_deviation, _, minimum, maximum = _diagnostic_distribution(activation)
    return _diagnostic_observe(
        context,
        :engine_snapshot,
        (
            _diagnostic_finite(mean),
            _diagnostic_finite(standard_deviation),
            _diagnostic_finite(minimum),
            _diagnostic_finite(maximum),
        ),
    )
end

function _diagnostic_neuron_gradient_statistics(context)
    gradient = _diagnostic_neuron_series(context, :gradient)
    gradient === nothing &&
        return _diagnostic_no_evidence(context, :gradient_source_unavailable)
    mean, standard_deviation, square_sum, _, _ = _diagnostic_distribution(gradient)
    return _diagnostic_observe(
        context,
        :engine_snapshot,
        (
            _diagnostic_finite(mean),
            _diagnostic_finite(standard_deviation),
            _diagnostic_finite(sqrt(square_sum)),
        ),
    )
end

function _diagnostic_neuron_threshold_fraction(context, activation, threshold)
    activation === nothing &&
        return _diagnostic_no_evidence(context, :activation_source_unavailable)
    return _diagnostic_observe(
        context,
        :engine_snapshot,
        (_diagnostic_finite(_diagnostic_fraction(activation, threshold)),),
    )
end

function _diagnostic_neuron_contribution_score(context, activation)
    activation === nothing &&
        return _diagnostic_no_evidence(context, :activation_source_unavailable)
    down = _diagnostic_down_projection(context)
    down === nothing &&
        return _diagnostic_no_evidence(context, :parameter_source_unavailable)
    intermediate = Int(context.configuration.model_configuration.intermediate_width)
    neuron = context.subject.member_ordinal
    outgoing_square_sum = 0.0
    for row = 0:(length(down)÷intermediate-1)
        weight = down[row*intermediate+neuron+1]
        outgoing_square_sum =
            _diagnostic_add(outgoing_square_sum, _diagnostic_multiply(weight, weight))
    end
    contribution = _diagnostic_multiply(
        _diagnostic_absolute_mean(activation, 1, length(activation)),
        sqrt(outgoing_square_sum),
    )
    return _diagnostic_observe(
        context,
        :engine_snapshot,
        (_diagnostic_finite(contribution),),
    )
end

function _diagnostic_neuron_error_correlation_score(context, activation)
    activation === nothing &&
        return _diagnostic_no_evidence(context, :activation_source_unavailable)
    losses = diagnostic_per_sample_losses(context.engine_snapshot)
    losses === nothing && return _diagnostic_no_evidence(context, :loss_source_unavailable)
    losses isa DiagnosticNumericSeries &&
    length(losses) == _diagnostic_workload(context).batch_size || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic per-sample loss shape disagrees with configuration",
        ),
    )
    return _diagnostic_observe(
        context,
        :engine_snapshot,
        (_diagnostic_finite(_diagnostic_error_correlation(activation, losses)),),
    )
end

function _diagnostic_neuron_gate_open_rate(context)
    gate = _diagnostic_neuron_series(context, :gate_preactivation)
    gate === nothing && return _diagnostic_no_evidence(context, :gate_source_unavailable)
    open_rate, mean_sigmoid = _diagnostic_gate_rates(gate)
    return _diagnostic_observe(
        context,
        :engine_snapshot,
        (_diagnostic_finite(open_rate), _diagnostic_finite(mean_sigmoid)),
    )
end

function _diagnostic_workload(context)
    workload = context.configuration.workload_configuration
    workload isa WorkloadConfiguration || throw(
        DiagnosticError(
            :invalid_snapshot,
            "batched diagnostic evidence requires an explicit workload",
        ),
    )
    return workload
end

function _diagnostic_neuron_matrix(context, block, signal)
    matrix = diagnostic_neuron_signal(context.engine_snapshot, block, signal)
    matrix === nothing && return nothing
    matrix isa DiagnosticNumericMatrix || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic neuron source returned the wrong value type",
        ),
    )
    model = context.configuration.model_configuration
    matrix.row_count == _diagnostic_workload(context).batch_size &&
    matrix.column_count == model.intermediate_width || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic neuron signal shape disagrees with configuration",
        ),
    )
    return matrix
end

function _diagnostic_neuron_series(context, signal::Symbol)
    matrix = _diagnostic_neuron_matrix(context, context.subject.primary_ordinal, signal)
    matrix === nothing && return nothing
    return _diagnostic_column(matrix, (context.subject.member_ordinal::Int) + 1)
end

function _diagnostic_down_projection(context)
    for (index, descriptor) in enumerate(context.parameter_plan)
        descriptor.graph_role === :block_down_projection_weight &&
        descriptor.block_ordinal == context.subject.primary_ordinal || continue
        model = context.configuration.model_configuration
        descriptor.shape.dimensions == (model.model_width, model.intermediate_width) ||
            throw(
                DiagnosticError(
                    :invalid_snapshot,
                    "diagnostic down-projection descriptor has an invalid graph shape",
                ),
            )
        values = diagnostic_parameter(context.engine_snapshot, index - 1)
        values === nothing && return nothing
        values isa DiagnosticNumericSeries &&
        length(values) == descriptor.shape.checked_element_count || throw(
            DiagnosticError(
                :invalid_snapshot,
                "diagnostic down-projection evidence disagrees with its exact extent",
            ),
        )
        return values
    end
    throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic block has no down-projection parameter",
        ),
    )
end

function _diagnostic_neuron_formula(context)
    suffix = context.field.field_id
    activation =
        suffix in (
            "diagnostics.raw.v1.per_neuron.activation_statistics",
            "diagnostics.raw.v1.per_neuron.zero_fraction",
            "diagnostics.raw.v1.per_neuron.near_zero_fraction",
            "diagnostics.raw.v1.per_neuron.contribution_score",
            "diagnostics.raw.v1.per_neuron.error_correlation_score",
        ) ? _diagnostic_neuron_series(context, :activation) : nothing
    if suffix == "diagnostics.raw.v1.per_neuron.activation_statistics"
        return _diagnostic_neuron_activation_statistics(context, activation)
    elseif suffix == "diagnostics.raw.v1.per_neuron.gradient_statistics"
        return _diagnostic_neuron_gradient_statistics(context)
    elseif suffix == "diagnostics.raw.v1.per_neuron.zero_fraction"
        return _diagnostic_neuron_threshold_fraction(
            context,
            activation,
            _DIAGNOSTIC_ZERO_ABSOLUTE,
        )
    elseif suffix == "diagnostics.raw.v1.per_neuron.near_zero_fraction"
        return _diagnostic_neuron_threshold_fraction(
            context,
            activation,
            _DIAGNOSTIC_NEAR_ZERO_ABSOLUTE,
        )
    elseif suffix == "diagnostics.raw.v1.per_neuron.contribution_score"
        return _diagnostic_neuron_contribution_score(context, activation)
    elseif suffix == "diagnostics.raw.v1.per_neuron.error_correlation_score"
        return _diagnostic_neuron_error_correlation_score(context, activation)
    elseif suffix == "diagnostics.raw.v1.per_neuron.gate_open_rate"
        return _diagnostic_neuron_gate_open_rate(context)
    end
    throw(DiagnosticError(:invalid_formula, "per-neuron formula is outside the registry"))
end
