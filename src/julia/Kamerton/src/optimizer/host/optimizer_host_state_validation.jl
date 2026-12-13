function _validate_optimizer_state(
    model::ModelConfiguration,
    configuration::OptimizerConfiguration,
    parameter_generation_id::ParameterGenerationId,
    state::OptimizerState,
)
    state.optimizer_variant === configuration.optimizer_variant || throw(
        OptimizerError(
            :optimizer_variant_mismatch,
            "optimizer state variant disagrees with its configuration",
        ),
    )
    state.parameter_generation_id.value == parameter_generation_id.value || throw(
        OptimizerError(
            :parameter_generation_mismatch,
            "optimizer state belongs to a different parameter generation",
        ),
    )
    plan = plan_parameter_shapes(model)
    length(state.parameter_states) == length(plan) || throw(
        OptimizerError(
            :state_inventory_mismatch,
            "optimizer state parameter count disagrees with GRAPH-001",
        ),
    )
    _q8_codebooks()
    for index in eachindex(plan)
        descriptor = plan[index]
        parameter_state = state.parameter_states[index]
        _same_parameter_descriptor(descriptor, parameter_state.descriptor) || throw(
            OptimizerError(
                :state_inventory_mismatch,
                "optimizer state parameter order disagrees with GRAPH-001",
            ),
        )
        _validate_moment_storage(
            configuration.optimizer_variant,
            descriptor,
            parameter_state.first_moment,
            :first,
        )
        _validate_moment_storage(
            configuration.optimizer_variant,
            descriptor,
            parameter_state.second_moment,
            :second,
        )
    end
    _validate_cohort_ages(model, state.cohort_ages)
    return nothing
end

function _validate_moment_storage(
    variant::Symbol,
    descriptor::ParameterShapeDescriptor,
    storage::AbstractOptimizerMomentStorage,
    kind::Symbol,
)
    element_count = Int(descriptor.shape.checked_element_count)
    expected_q8 = _uses_blockwise_q8(variant, descriptor)
    if !expected_q8
        _require_binary32_moment_values(storage, element_count, kind)
        return nothing
    end
    storage isa BlockwiseQ8MomentStorage || throw(
        OptimizerError(
            :state_representation_mismatch,
            "parameter requires blockwise-q8 moment storage",
        ),
    )
    storage.moment_kind === kind || throw(
        OptimizerError(
            :state_representation_mismatch,
            "q8 moment role disagrees with its state slot",
        ),
    )
    codes = q8_codes(storage)
    scales = q8_scales(storage)
    length(codes) == element_count &&
    length(scales) == Int(_q8_scale_count(descriptor.shape.checked_element_count)) || throw(
        OptimizerError(
            :state_representation_mismatch,
            "q8 codes or scales disagree with the parameter extent",
        ),
    )
    block_buffer = Vector{Float32}(undef, _OPTIMIZER_Q8_BLOCK_SIZE)
    for block_number in eachindex(scales)
        first = (block_number - 1) * _OPTIMIZER_Q8_BLOCK_SIZE + 1
        last = min(length(codes), block_number * _OPTIMIZER_Q8_BLOCK_SIZE)
        decoded = _decode_q8_block!(
            @view(block_buffer[1:(last-first+1)]),
            kind,
            @view(codes[first:last]),
            scales[block_number],
        )
        kind === :second &&
            any(value -> value < 0.0f0, decoded) &&
            throw(
                OptimizerError(
                    :invalid_numeric_domain,
                    "decoded second moment contains a negative value",
                ),
            )
    end
    return nothing
end

function _validate_cohort_ages(model::ModelConfiguration, ages::UpdateCohortAgeState)
    first = _float32_values(ages.first_beta_product_storage)
    second = _float32_values(ages.second_beta_product_storage)
    expected = _optimizer_cohort_count(model)
    length(first) == expected && length(second) == expected || throw(
        OptimizerError(
            :cohort_product_extent_mismatch,
            "cohort beta-product vectors disagree with OPT-AGE-001",
        ),
    )
    for value in Iterators.flatten((first, second))
        isfinite(value) && 0.0f0 <= value <= 1.0f0 && !(value == 0.0f0 && signbit(value)) ||
            throw(
                OptimizerError(
                    :invalid_numeric_domain,
                    "cohort beta product is outside canonical [0,1]",
                ),
            )
    end
    return nothing
end

function _cohort_products(ages::UpdateCohortAgeState)
    return (
        _float32_values(ages.first_beta_product_storage),
        _float32_values(ages.second_beta_product_storage),
    )
end

function _require_moment_numeric_domain(
    kind,
    values,
    label::String,
    negative_message::String,
)
    all(isfinite, values) ||
        throw(OptimizerError(:nonfinite_state, "$label contains a nonfinite value"))
    kind === :second &&
        any(value -> value < 0.0f0, values) &&
        throw(OptimizerError(:invalid_numeric_domain, negative_message))
    return nothing
end

function _require_binary32_moment_values(storage, element_count, kind)
    storage isa Binary32MomentStorage || throw(
        OptimizerError(
            :state_representation_mismatch,
            "parameter requires binary32 moment storage",
        ),
    )
    values = binary32_values(storage)
    length(values) == element_count || throw(
        OptimizerError(
            :state_representation_mismatch,
            "binary32 moment extent disagrees with its parameter",
        ),
    )
    return _require_moment_numeric_domain(
        kind,
        values,
        "binary32 moment",
        "uncentered second moment contains a negative value",
    )
end
