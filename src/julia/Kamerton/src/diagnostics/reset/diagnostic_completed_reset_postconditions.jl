function _completed_reset_selected_slice(descriptor, bits, intermediate, role)
    Base.@nospecialize bits
    if role in (:block_up_projection_weight, :block_gate_projection_weight)
        width = Int(descriptor.shape.dimensions[2])
        start = intermediate * width + 1
        return Tuple(bits[start:(start+width-1)])
    end
    rows = Int(descriptor.shape.dimensions[1])
    columns = Int(descriptor.shape.dimensions[2])
    return Tuple(bits[row*columns+intermediate+1] for row = 0:(rows-1))
end

function _completed_reset_require_selected_slice(snapshot, plan, slice, role, expected)
    parameter_index = _completed_reset_find_parameter(plan, role, slice.block_number)
    descriptor = plan[parameter_index]
    actual = snapshot.parameters[parameter_index].parameter.bits
    _completed_reset_selected_slice(descriptor, actual, slice.intermediate_index, role) ==
    expected.bits || throw(
        _completed_reset_failure(
            :selected_parameter_material,
            "post-reset parameter slice differs from authenticated deterministic material",
        ),
    )
    return nothing
end

function _completed_reset_require_parameters(context, plan, material)
    for parameter_index in eachindex(plan)
        descriptor = plan[parameter_index]
        before = context.before.parameters[parameter_index].parameter.bits
        after = context.after.parameters[parameter_index].parameter.bits
        selected =
            _completed_reset_selected_elements(descriptor, context.event.selected_slices)
        for index in eachindex(selected)
            !selected[index] &&
                before[index] != after[index] &&
                throw(
                    _completed_reset_failure(
                        :untouched_parameter,
                        "an unselected parameter element changed during reset",
                    ),
                )
        end
    end
    for index in eachindex(context.event.selected_slices)
        slice = context.event.selected_slices[index]
        replayed = material[index]
        _completed_reset_require_selected_slice(
            context.after,
            plan,
            slice,
            :block_up_projection_weight,
            replayed.up_projection_row,
        )
        _completed_reset_require_selected_slice(
            context.after,
            plan,
            slice,
            :block_gate_projection_weight,
            replayed.gate_projection_row,
        )
        _completed_reset_require_selected_slice(
            context.after,
            plan,
            slice,
            :block_down_projection_weight,
            replayed.down_projection_column,
        )
    end
    return nothing
end

function _completed_reset_require_binary32_moment(selected, before, after)
    before_bits = before.binary32.bits
    after_bits = after.binary32.bits
    for index in eachindex(selected)
        expected = selected[index] ? UInt32(0) : before_bits[index]
        after_bits[index] == expected || throw(
            _completed_reset_failure(
                :binary32_moment_image,
                "binary32 optimizer moments do not match the exact reset image",
            ),
        )
    end
    return nothing
end

function _completed_reset_require_q8_moment(
    context,
    descriptor,
    selected,
    before,
    after,
    moment_kind,
)
    replayed = replay_completed_reset_q8(
        context.q8_replay,
        CompletedResetQ8ReplayRequest(descriptor, moment_kind, before, Tuple(selected)),
    )
    replayed isa CompletedResetMomentSnapshot || throw(
        _completed_reset_failure(
            :q8_moment_replay,
            "q8 optimizer replay returned no expected image",
        ),
    )
    replayed.representation_id == _COMPLETED_RESET_BLOCKWISE_Q8 &&
    replayed.binary32 === nothing &&
    replayed.codes !== nothing &&
    replayed.scales !== nothing || throw(
        _completed_reset_failure(
            :q8_moment_replay,
            "q8 optimizer replay returned the wrong representation",
        ),
    )
    element_count = Int(descriptor.shape.checked_element_count)
    scale_count = cld(element_count, _COMPLETED_RESET_Q8_BLOCK_SIZE)
    _completed_reset_require_bytes(
        replayed.codes,
        element_count,
        "replayed q8 code",
        :q8_moment_replay,
    )
    _completed_reset_require_binary32(
        replayed.scales,
        scale_count,
        "replayed q8 scale",
        :q8_moment_replay,
    )
    replayed.codes.bytes == after.codes.bytes &&
    replayed.scales.bits == after.scales.bits || throw(
        _completed_reset_failure(
            :q8_moment_image,
            "q8 optimizer codes and scales do not match the exact touched-block reset image",
        ),
    )
    return nothing
end

function _completed_reset_require_optimizer(context, plan)
    for parameter_index in eachindex(plan)
        descriptor = plan[parameter_index]
        selected =
            _completed_reset_selected_elements(descriptor, context.event.selected_slices)
        before = context.before.parameters[parameter_index]
        after = context.after.parameters[parameter_index]
        for (before_moment, after_moment, kind) in (
            (before.first_moment, after.first_moment, :first),
            (before.second_moment, after.second_moment, :second),
        )
            if before_moment.representation_id == _COMPLETED_RESET_BINARY32
                _completed_reset_require_binary32_moment(
                    selected,
                    before_moment,
                    after_moment,
                )
            else
                _completed_reset_require_q8_moment(
                    context,
                    descriptor,
                    selected,
                    before_moment,
                    after_moment,
                    kind,
                )
            end
        end
    end
    return nothing
end

function _completed_reset_require_cohorts(context)
    before = context.before.cohorts
    after = context.after.cohorts
    length(before.first_beta_product.bits) == length(after.first_beta_product.bits) &&
    length(before.second_beta_product.bits) == length(after.second_beta_product.bits) &&
    before.update_count == after.update_count || throw(
        _completed_reset_failure(
            :cohort_inventory,
            "reset changed the cohort inventory or independent update receipt",
        ),
    )
    selected = Set(slice.update_cohort_ordinal for slice in context.event.selected_slices)
    one_bits = reinterpret(UInt32, 1.0f0)
    for index in eachindex(after.first_beta_product.bits)
        is_selected = UInt64(index - 1) in selected
        expected_first = is_selected ? one_bits : before.first_beta_product.bits[index]
        expected_second = is_selected ? one_bits : before.second_beta_product.bits[index]
        after.first_beta_product.bits[index] == expected_first &&
        after.second_beta_product.bits[index] == expected_second || throw(
            _completed_reset_failure(
                :cohort_values,
                "selected cohort products were not reset to one or untouched cohorts were re-aged",
            ),
        )
    end
    return nothing
end
