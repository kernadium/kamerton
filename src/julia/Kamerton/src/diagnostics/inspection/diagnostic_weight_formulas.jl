struct _DiagnosticHypotheticalUpdate
    updates::DiagnosticNumericSeries
    next_first_moments::DiagnosticNumericSeries
end

function _diagnostic_require_parameter_extent(context, parameter_index, values)
    expected = context.parameter_plan[parameter_index].shape.checked_element_count
    length(values) == expected || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic parameter evidence disagrees with its graph shape",
        ),
    )
    return nothing
end

function _diagnostic_optimizer_state(context, parameter_index)
    optimizer = context.optimizer_snapshot
    optimizer === nothing && return nothing
    state = diagnostic_optimizer_parameter_state(optimizer, parameter_index - 1)
    state === nothing && return nothing
    state isa DiagnosticOptimizerParameterSnapshot || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic optimizer source returned the wrong value type",
        ),
    )
    for values in (
        state.first_moment,
        state.second_moment,
        state.first_beta_product,
        state.second_beta_product,
    )
        _diagnostic_require_parameter_extent(context, parameter_index, values)
    end
    return state
end

function _diagnostic_hypothetical_update(context, parameter_index)
    optimizer_configuration = context.configuration.optimizer_configuration
    optimizer_configuration === nothing && return nothing
    context.optimizer_snapshot === nothing && return nothing
    gradient = diagnostic_parameter_gradient(context.engine_snapshot, parameter_index - 1)
    gradient === nothing && return nothing
    gradient isa DiagnosticNumericSeries || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic gradient source returned the wrong value type",
        ),
    )
    state = _diagnostic_optimizer_state(context, parameter_index)
    state === nothing && return nothing
    _diagnostic_require_parameter_extent(context, parameter_index, gradient)
    updates = Vector{Float64}(undef, length(gradient))
    next_first_moments = similar(updates)
    beta_one = optimizer_configuration.beta_one
    beta_two = optimizer_configuration.beta_two
    one_minus_beta_one = _diagnostic_subtract(1.0, beta_one)
    one_minus_beta_two = _diagnostic_subtract(1.0, beta_two)
    for element_index in eachindex(updates)
        gradient_value = gradient[element_index]
        next_first = _diagnostic_add(
            _diagnostic_multiply(beta_one, state.first_moment[element_index]),
            _diagnostic_multiply(one_minus_beta_one, gradient_value),
        )
        next_second = _diagnostic_add(
            _diagnostic_multiply(beta_two, state.second_moment[element_index]),
            _diagnostic_multiply(
                one_minus_beta_two,
                _diagnostic_multiply(gradient_value, gradient_value),
            ),
        )
        next_first_product =
            _diagnostic_multiply(state.first_beta_product[element_index], beta_one)
        next_second_product =
            _diagnostic_multiply(state.second_beta_product[element_index], beta_two)
        first_correction = _diagnostic_subtract(1.0, next_first_product)
        second_correction = _diagnostic_subtract(1.0, next_second_product)
        first_correction > 0.0 && second_correction > 0.0 && next_second >= 0.0 || throw(
            DiagnosticError(
                :invalid_snapshot,
                "diagnostic AdamW cohort inputs cannot form a next-step bias correction",
            ),
        )
        next_first_moments[element_index] = next_first
        updates[element_index] = _diagnostic_divide(
            _diagnostic_multiply(
                optimizer_configuration.learning_rate,
                _diagnostic_divide(next_first, first_correction),
            ),
            _diagnostic_add(
                sqrt(_diagnostic_divide(next_second, second_correction)),
                optimizer_configuration.optimizer_epsilon,
            ),
        )
    end
    return _DiagnosticHypotheticalUpdate(
        DiagnosticNumericSeries(updates),
        DiagnosticNumericSeries(next_first_moments),
    )
end

function _diagnostic_nearest_code(normalized::Float32, codebook)
    nearest_code = 1
    nearest_distance = abs(codebook[1] - Float64(normalized))
    for code = 2:length(codebook)
        distance = abs(codebook[code] - Float64(normalized))
        if distance < nearest_distance
            nearest_code = code
            nearest_distance = distance
        end
    end
    return nearest_code
end

function _diagnostic_normalized_q8_error(next_first_moments, start, count, codebook)
    logical_block = Vector{Float32}(undef, count)
    scale = 0.0f0
    for block_offset = 0:(count-1)
        value = Float32(next_first_moments[start+block_offset])
        isfinite(value) || throw(
            DiagnosticError(
                :invalid_snapshot,
                "diagnostic q8 candidate does not materialize as finite binary32",
            ),
        )
        logical_block[block_offset+1] = value
        scale = max(scale, abs(value))
    end
    scale == 0.0f0 && return 0.0
    error_sum = 0.0
    for value in logical_block
        normalized = Float32(value / scale)
        nearest_code = _diagnostic_nearest_code(normalized, codebook)
        round_trip = Float32(scale * Float32(codebook[nearest_code]))
        error_sum = _diagnostic_add(error_sum, abs(Float64(round_trip) - Float64(value)))
    end
    return _diagnostic_divide(
        _diagnostic_divide(error_sum, Float64(count)),
        _diagnostic_add(Float64(scale), _DIAGNOSTIC_WEIGHT_RATIO_EPSILON),
    )
end

function _diagnostic_parameter_block(context)
    parameter_index = context.subject.primary_ordinal + 1
    descriptor = context.parameter_plan[parameter_index]
    start, count = _diagnostic_weight_block_range(
        descriptor,
        something(context.subject.member_ordinal),
    )
    parameter = diagnostic_parameter(context.engine_snapshot, parameter_index - 1)
    parameter === nothing &&
        return nothing, nothing, start, count, :parameter_source_unavailable
    parameter isa DiagnosticNumericSeries || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic parameter source returned the wrong value type",
        ),
    )
    _diagnostic_require_parameter_extent(context, parameter_index, parameter)
    gradient = diagnostic_parameter_gradient(context.engine_snapshot, parameter_index - 1)
    gradient === nothing &&
        return parameter, nothing, start, count, :gradient_source_unavailable
    gradient isa DiagnosticNumericSeries || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic gradient source returned the wrong value type",
        ),
    )
    _diagnostic_require_parameter_extent(context, parameter_index, gradient)
    return parameter, gradient, start, count, nothing
end

function _diagnostic_weight_magnitude(context, field::String, start, count)
    parameter, gradient, _, _, reason = _diagnostic_parameter_block(context)
    reason === nothing || return _diagnostic_no_evidence(context, reason)
    parameter = parameter::DiagnosticNumericSeries
    gradient = gradient::DiagnosticNumericSeries
    reduction =
        endswith(field, "absolute_mean") ? _diagnostic_absolute_mean :
        _diagnostic_absolute_maximum
    return _diagnostic_observe(
        context,
        :engine_snapshot,
        (
            _diagnostic_finite(reduction(parameter, start, count)),
            _diagnostic_finite(reduction(gradient, start, count)),
        ),
    )
end

function _diagnostic_weight_update(context, parameter_index, start, count)
    parameter = diagnostic_parameter(context.engine_snapshot, parameter_index - 1)
    parameter === nothing &&
        return _diagnostic_no_evidence(context, :parameter_source_unavailable)
    parameter isa DiagnosticNumericSeries || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic parameter source returned the wrong value type",
        ),
    )
    _diagnostic_require_parameter_extent(context, parameter_index, parameter)
    hypothesis = _diagnostic_hypothetical_update(context, parameter_index)
    hypothesis === nothing &&
        return _diagnostic_no_evidence(context, :update_source_unavailable)
    weight_mean = _diagnostic_absolute_mean(parameter, start, count)
    update_mean = _diagnostic_absolute_mean(hypothesis.updates, start, count)
    ratio = _diagnostic_divide(
        update_mean,
        _diagnostic_add(weight_mean, _DIAGNOSTIC_WEIGHT_RATIO_EPSILON),
    )
    return _diagnostic_observe(
        context,
        :engine_and_optimizer_snapshots,
        (_diagnostic_finite(update_mean), _diagnostic_finite(ratio)),
    )
end

function _diagnostic_weight_moments(context, parameter_index, start, count)
    state = _diagnostic_optimizer_state(context, parameter_index)
    state === nothing &&
        return _diagnostic_no_evidence(context, :optimizer_moment_source_unavailable)
    return _diagnostic_observe(
        context,
        :optimizer_snapshot,
        (
            _diagnostic_finite(_diagnostic_l2(state.first_moment, start, count)),
            _diagnostic_finite(_diagnostic_l2(state.second_moment, start, count)),
        ),
    )
end

function _diagnostic_weight_quantization(context, parameter_index, start, count)
    state = _diagnostic_optimizer_state(context, parameter_index)
    codebook =
        context.optimizer_snapshot === nothing ? nothing :
        diagnostic_first_moment_codebook(context.optimizer_snapshot)
    if state === nothing || !state.uses_blockwise_q8 || codebook === nothing
        return _diagnostic_no_evidence(context, :quantization_source_unavailable)
    end
    codebook isa DiagnosticNumericSeries || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic q8 codebook has the wrong value type",
        ),
    )
    length(codebook) == 256 || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic q8 codebook must contain one value per unsigned-byte code",
        ),
    )
    hypothesis = _diagnostic_hypothetical_update(context, parameter_index)
    hypothesis === nothing &&
        return _diagnostic_no_evidence(context, :quantization_source_unavailable)
    error = _diagnostic_normalized_q8_error(
        hypothesis.next_first_moments,
        start,
        count,
        codebook,
    )
    return _diagnostic_observe(
        context,
        :engine_and_optimizer_snapshots,
        (_diagnostic_finite(error),),
    )
end

function _diagnostic_weight_formula(context)
    field = context.field.field_id
    parameter_index = context.subject.primary_ordinal + 1
    descriptor = context.parameter_plan[parameter_index]
    start, count = _diagnostic_weight_block_range(
        descriptor,
        something(context.subject.member_ordinal),
    )
    field in (
        "diagnostics.raw.v1.per_weight_block.absolute_mean",
        "diagnostics.raw.v1.per_weight_block.absolute_max",
    ) && return _diagnostic_weight_magnitude(context, field, start, count)
    field == "diagnostics.raw.v1.per_weight_block.update_to_weight_ratio" &&
        return _diagnostic_weight_update(context, parameter_index, start, count)
    field == "diagnostics.raw.v1.per_weight_block.moment_norms" &&
        return _diagnostic_weight_moments(context, parameter_index, start, count)
    field == "diagnostics.raw.v1.per_weight_block.quantization_error" &&
        return _diagnostic_weight_quantization(context, parameter_index, start, count)
    throw(
        DiagnosticError(
            :invalid_formula,
            "per-weight-block formula is outside the registry",
        ),
    )
end
