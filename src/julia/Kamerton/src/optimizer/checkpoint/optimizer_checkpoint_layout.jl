function _optimizer_state_layout(model::ModelConfiguration, variant::Symbol)
    layout = NamedTuple[]
    for descriptor in plan_parameter_shapes(model)
        base = descriptor.name.canonical_name
        if _uses_blockwise_q8(variant, descriptor)
            scale_shape = (_q8_scale_count(descriptor.shape.checked_element_count),)
            for (kind, suffix) in ((:first, "first_moment"), (:second, "second_moment"))
                push!(
                    layout,
                    (
                        name = "$base.$suffix.moment_code",
                        dtype = UINT8,
                        shape = descriptor.shape.dimensions,
                        role = (kind, :code, descriptor.name.canonical_name),
                    ),
                )
                push!(
                    layout,
                    (
                        name = "$base.$suffix.moment_scale",
                        dtype = FP32,
                        shape = scale_shape,
                        role = (kind, :scale, descriptor.name.canonical_name),
                    ),
                )
            end
        else
            push!(
                layout,
                (
                    name = "$base.first_moment",
                    dtype = FP32,
                    shape = descriptor.shape.dimensions,
                    role = (:first, :binary32, descriptor.name.canonical_name),
                ),
            )
            push!(
                layout,
                (
                    name = "$base.second_moment",
                    dtype = FP32,
                    shape = descriptor.shape.dimensions,
                    role = (:second, :binary32, descriptor.name.canonical_name),
                ),
            )
        end
    end
    cohort_shape = (_optimizer_cohort_count(model),)
    push!(
        layout,
        (
            name = "optimizer_state.first_beta_product",
            dtype = FP32,
            shape = cohort_shape,
            role = (:age, :first, ""),
        ),
    )
    push!(
        layout,
        (
            name = "optimizer_state.second_beta_product",
            dtype = FP32,
            shape = cohort_shape,
            role = (:age, :second, ""),
        ),
    )
    push!(
        layout,
        (
            name = "optimizer_state.update_count",
            dtype = UINT64,
            shape = (),
            role = (:age, :count, ""),
        ),
    )
    sort!(layout; by = entry -> entry.name)
    return layout
end

function _optimizer_state_budget(model::ModelConfiguration, variant::Symbol)
    layout = _optimizer_state_layout(model, variant)
    file_bytes = big(32)
    payload_bytes = big(0)
    for entry in layout
        elements = isempty(entry.shape) ? big(1) : prod(big, entry.shape)
        payload = elements * big(_dtype_byte_count(entry.dtype))
        payload_bytes += payload
        before_payload =
            file_bytes + big(32 + 8 * length(entry.shape) + ncodeunits(entry.name))
        padding = mod(-Int(mod(before_payload, 64)), 64)
        file_bytes = before_payload + big(padding) + payload
    end
    file_bytes <= typemax(UInt64) && payload_bytes <= typemax(UInt64) || throw(
        OptimizerError(
            :payload_extent_out_of_bounds,
            "optimizer state TensorPack resource budget overflows unsigned 64-bit arithmetic",
        ),
    )
    return TensorPackResourceBudget(
        maximum_file_byte_count = UInt64(file_bytes),
        maximum_tensor_count = UInt64(length(layout)),
        maximum_total_payload_byte_count = UInt64(payload_bytes),
    )
end

function _optimizer_state_records(state::OptimizerState, model::ModelConfiguration)
    by_name = Dict(
        entry.descriptor.name.canonical_name => entry for entry in state.parameter_states
    )
    records = TensorRecord[]
    for entry in _optimizer_state_layout(model, state.optimizer_variant)
        role, representation, parameter_name = entry.role
        payload = if role === :age
            representation === :first ?
            codeunits(state.cohort_ages.first_beta_product_storage) :
            representation === :second ?
            codeunits(state.cohort_ages.second_beta_product_storage) :
            _uint64_storage(state.cohort_ages.update_count)
        else
            parameter_state = get(by_name, parameter_name, nothing)
            parameter_state isa OptimizerParameterMomentState || throw(
                OptimizerError(
                    :state_inventory_mismatch,
                    "optimizer state is missing a parameter moment",
                ),
            )
            moment =
                role === :first ? parameter_state.first_moment :
                parameter_state.second_moment
            representation === :binary32 ? codeunits(moment.value_storage) :
            representation === :code ? codeunits(moment.code_storage) :
            codeunits(moment.scale_storage)
        end
        push!(
            records,
            TensorRecord(
                name = entry.name,
                dtype = entry.dtype,
                shape = entry.shape,
                payload = payload,
            ),
        )
    end
    return Tuple(records)
end
