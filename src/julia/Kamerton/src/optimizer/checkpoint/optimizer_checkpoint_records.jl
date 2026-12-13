function _require_payload_identity(bytes, descriptor, artifact)
    descriptor == artifact || throw(
        OptimizerError(
            :invalid_descriptor,
            "optimizer descriptor member identity disagrees with its external artifact",
        ),
    )
    UInt64(length(bytes)) == descriptor.byte_count &&
    bytes2hex(sha256(bytes)) == descriptor.sha256 || throw(
        OptimizerError(
            :payload_authentication_failed,
            "optimizer checkpoint member bytes disagree with their identity",
        ),
    )
    return nothing
end

function _state_from_records(bindings::OptimizerStateBindings, records::Tuple)
    layout = _optimizer_state_layout(
        bindings.model_configuration,
        bindings.optimizer_configuration.optimizer_variant,
    )
    length(records) == length(layout) || throw(
        OptimizerError(
            :state_inventory_mismatch,
            "optimizer TensorPack record count disagrees with its layout",
        ),
    )
    by_name = Dict(record.name => record for record in records)
    length(by_name) == length(records) || throw(
        OptimizerError(
            :state_inventory_mismatch,
            "optimizer TensorPack contains duplicate names",
        ),
    )
    for expected in layout
        record = get(by_name, expected.name, nothing)
        record isa TensorRecord &&
        record.dtype === expected.dtype &&
        record.shape == expected.shape || throw(
            OptimizerError(
                :state_inventory_mismatch,
                "optimizer TensorPack name, dtype, or shape is invalid",
            ),
        )
    end
    parameter_states = OptimizerParameterMomentState[]
    for descriptor in plan_parameter_shapes(bindings.model_configuration)
        base = descriptor.name.canonical_name
        first = _moment_from_records(
            by_name,
            base,
            descriptor,
            :first,
            bindings.optimizer_configuration.optimizer_variant,
        )
        second = _moment_from_records(
            by_name,
            base,
            descriptor,
            :second,
            bindings.optimizer_configuration.optimizer_variant,
        )
        push!(parameter_states, OptimizerParameterMomentState(descriptor, first, second))
    end
    first_product = by_name["optimizer_state.first_beta_product"].payload_storage
    second_product = by_name["optimizer_state.second_beta_product"].payload_storage
    update_count = _uint64_from_bytes(
        codeunits(by_name["optimizer_state.update_count"].payload_storage),
    )
    ages = UpdateCohortAgeState(first_product, second_product, update_count, Val(:owned))
    return OptimizerState(
        bindings.optimizer_configuration.optimizer_variant,
        Tuple(parameter_states),
        ages,
        bindings.parameter_registry.parameter_generation_id,
        Val(:owned),
    )
end

function _moment_from_records(by_name, base, descriptor, kind, variant)
    suffix = kind === :first ? "first_moment" : "second_moment"
    if _uses_blockwise_q8(variant, descriptor)
        codes = by_name["$base.$suffix.moment_code"].payload_storage
        scales = by_name["$base.$suffix.moment_scale"].payload_storage
        return BlockwiseQ8MomentStorage(kind, codes, scales, Val(:owned))
    end
    return Binary32MomentStorage(by_name["$base.$suffix"].payload_storage, Val(:owned))
end
