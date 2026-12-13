function _completed_reset_material_descriptors(plan, block_number)
    return (
        plan[_completed_reset_find_parameter(
            plan,
            :block_up_projection_weight,
            block_number,
        )],
        plan[_completed_reset_find_parameter(
            plan,
            :block_gate_projection_weight,
            block_number,
        )],
        plan[_completed_reset_find_parameter(
            plan,
            :block_down_projection_weight,
            block_number,
        )],
    )
end

function _completed_reset_authenticate_material_slice(plan, actual, expected)
    actual isa CompletedResetMaterialSlice && actual.selection == expected || throw(
        _completed_reset_failure(
            :material_replay,
            "reset-material replay does not bind the completed event",
        ),
    )
    descriptors = _completed_reset_material_descriptors(plan, expected.block_number)
    fields = (
        (
            actual.up_projection_row,
            descriptors[1],
            descriptors[1].shape.dimensions[2],
            expected.up_projection_row_sha256,
            "replayed up-projection row",
        ),
        (
            actual.gate_projection_row,
            descriptors[2],
            descriptors[2].shape.dimensions[2],
            expected.gate_projection_row_sha256,
            "replayed gate-projection row",
        ),
        (
            actual.down_projection_column,
            descriptors[3],
            descriptors[3].shape.dimensions[1],
            expected.down_projection_column_sha256,
            "replayed down-projection column",
        ),
    )
    for (payload, descriptor, expected_count, expected_sha256, role) in fields
        _completed_reset_require_binary32(
            payload,
            Int(expected_count),
            role,
            :material_replay,
        )
        _completed_reset_hash_slice(descriptor.name.canonical_name, payload.bits) ==
        expected_sha256 || throw(
            _completed_reset_failure(
                :material_replay,
                "the $role does not match the frozen domain-separated event digest",
            ),
        )
    end
    return nothing
end

function _completed_reset_authenticate_material(context, plan)
    request = CompletedResetMaterialReplayRequest(
        context.configuration_sha256,
        context.before.parameter_generation_id,
        context.event.parameter_seed,
        context.event.initialization_identity_sha256,
        context.event.selected_slices,
    )
    replayed = replay_completed_reset_material(context.material_replay, request)
    replayed isa Tuple ||
        replayed isa AbstractVector ||
        throw(
            _completed_reset_failure(
                :material_replay,
                "reset-material replay returned a missing result",
            ),
        )
    length(replayed) == length(context.event.selected_slices) || throw(
        _completed_reset_failure(
            :material_replay,
            "reset-material replay returned the wrong slice inventory",
        ),
    )
    for (actual, expected) in zip(replayed, context.event.selected_slices)
        _completed_reset_authenticate_material_slice(plan, actual, expected)
    end
    return Tuple(replayed)
end
