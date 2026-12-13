function _authenticate_reset_material(model, request, result)
    result isa OptimizerResetMaterialResult || throw(
        OptimizerError(
            :material_provider_refused,
            "reset material provider returned the wrong result type",
        ),
    )
    result.request == request &&
    result.provider_identity == _RESET_MATERIAL_PROVIDER_IDENTITY &&
    result.seed_identity == request.parameter_seed_identity &&
    result.route_identity == _RESET_MATERIAL_ROUTE_IDENTITY &&
    result.initialization_lineage_identity_sha256 ==
    request.initialization_lineage_identity_sha256 &&
    length(result.slices) == length(request.selections) || throw(
        OptimizerError(
            :invalid_reset_material,
            "reset material provider binding is invalid",
        ),
    )
    plan = plan_parameter_shapes(model)
    decoded = NamedTuple[]
    for (expected, material) in zip(request.selections, result.slices)
        material.selection == expected || throw(
            OptimizerError(
                :invalid_reset_material,
                "reset material selection echo is invalid",
            ),
        )
        coordinate = expected.coordinate
        up = plan[3+4*Int(coordinate.block_number)]
        gate = plan[4+4*Int(coordinate.block_number)]
        down = plan[5+4*Int(coordinate.block_number)]
        push!(
            decoded,
            (
                selection = expected,
                up_projection_row = _decode_reset_tensor(
                    material.up_projection_row,
                    up,
                    :row,
                    coordinate.intermediate_index,
                    model.model_width,
                ),
                gate_projection_row = _decode_reset_tensor(
                    material.gate_projection_row,
                    gate,
                    :row,
                    coordinate.intermediate_index,
                    model.model_width,
                ),
                down_projection_column = _decode_reset_tensor(
                    material.down_projection_column,
                    down,
                    :column,
                    coordinate.intermediate_index,
                    model.model_width,
                ),
                projection_names = (
                    up.name.canonical_name,
                    gate.name.canonical_name,
                    down.name.canonical_name,
                ),
            ),
        )
    end
    return Tuple(decoded)
end

function _decode_reset_tensor(material, descriptor, axis, fixed_index, extent)
    bytes = Vector{UInt8}(codeunits(material.payload_storage))
    material.parameter_name == descriptor.name.canonical_name &&
    material.axis === axis &&
    material.fixed_index == fixed_index &&
    material.extent == extent &&
    UInt64(length(bytes)) == extent * UInt64(4) &&
    _is_sha256(material.payload_sha256) &&
    bytes2hex(sha256(bytes)) == material.payload_sha256 || throw(
        OptimizerError(
            :invalid_reset_material,
            "reset tensor metadata, extent, or digest is invalid",
        ),
    )
    storage = String(bytes)
    _storage_is_finite(storage) || throw(
        OptimizerError(
            :invalid_reset_material,
            "reset tensor contains a nonfinite fp32 value",
        ),
    )
    return _float32_values(storage)
end
