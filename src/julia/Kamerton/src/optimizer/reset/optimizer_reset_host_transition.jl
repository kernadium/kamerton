function _apply_reset_transition(model, parameters, state, slices)
    next_parameters = Vector{Vector{Float32}}(undef, length(parameters))
    next_states = OptimizerParameterMomentState[]
    for index in eachindex(parameters)
        descriptor = parameters[index].descriptor
        values = parameter_values(parameters[index])
        for element_index in eachindex(values)
            replacement = _reset_replacement(descriptor, UInt64(element_index - 1), slices)
            replacement === nothing || (values[element_index] = replacement)
        end
        next_parameters[index] = values
        current = state.parameter_states[index]
        push!(
            next_states,
            OptimizerParameterMomentState(
                descriptor,
                _reset_moment_storage(descriptor, current.first_moment, :first, slices),
                _reset_moment_storage(descriptor, current.second_moment, :second, slices),
            ),
        )
    end
    first, second = _cohort_products(state.cohort_ages)
    for slice in slices
        index = Int(slice.selection.update_cohort_ordinal) + 1
        first[index] = 1.0f0
        second[index] = 1.0f0
    end
    ages = UpdateCohortAgeState(
        _float32_storage(first),
        _float32_storage(second),
        state.cohort_ages.update_count,
        Val(:owned),
    )
    return next_parameters, next_states, ages
end

function _reset_moment_storage(descriptor, current, kind, slices)
    if current isa Binary32MomentStorage
        values = binary32_values(current)
        for index in eachindex(values)
            _reset_replacement(descriptor, UInt64(index - 1), slices) === nothing ||
                (values[index] = 0.0f0)
        end
        return Binary32MomentStorage(_float32_storage(values), Val(:owned))
    end
    current isa BlockwiseQ8MomentStorage && current.moment_kind === kind || throw(
        OptimizerError(:state_representation_mismatch, "reset q8 moment role is invalid"),
    )
    codes = q8_codes(current)
    scales = q8_scales(current)
    for block_number in eachindex(scales)
        first_index = (block_number - 1) * _OPTIMIZER_Q8_BLOCK_SIZE + 1
        last_index = min(length(codes), block_number * _OPTIMIZER_Q8_BLOCK_SIZE)
        touched = any(
            index ->
                _reset_replacement(descriptor, UInt64(index - 1), slices) !== nothing,
            first_index:last_index,
        )
        touched || continue
        values = _decode_q8_block(
            kind,
            @view(codes[first_index:last_index]),
            scales[block_number],
        )
        for local_index in eachindex(values)
            global_index = first_index + local_index - 1
            _reset_replacement(descriptor, UInt64(global_index - 1), slices) === nothing ||
                (values[local_index] = 0.0f0)
        end
        encoded, scale = _encode_q8_block(kind, values)
        codes[first_index:last_index] = encoded
        scales[block_number] = scale
    end
    return _q8_storage(kind, codes, scales)
end

function _reset_replacement(descriptor, element::UInt64, slices)
    descriptor.block_ordinal === nothing && return nothing
    dimensions = descriptor.shape.dimensions
    for slice in slices
        coordinate = slice.selection.coordinate
        coordinate.block_number == descriptor.block_ordinal || continue
        intermediate = coordinate.intermediate_index
        if descriptor.graph_role === :block_up_projection_weight &&
           element ÷ dimensions[2] == intermediate
            return slice.up_projection_row[Int(element%dimensions[2])+1]
        elseif descriptor.graph_role === :block_gate_projection_weight &&
               element ÷ dimensions[2] == intermediate
            return slice.gate_projection_row[Int(element%dimensions[2])+1]
        elseif descriptor.graph_role === :block_down_projection_weight &&
               element % dimensions[2] == intermediate
            return slice.down_projection_column[Int(element÷dimensions[2])+1]
        end
    end
    return nothing
end
