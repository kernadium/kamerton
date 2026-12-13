function _update_digest_text!(digest, value::AbstractString)
    SHA.update!(digest, codeunits(value))
    SHA.update!(digest, (UInt8(0),))
    return nothing
end

"""The low `ByteCount` bytes of `bits`, least significant first (cache v1 byte order)."""
function _little_endian_bytes(bits::UInt64, ::Val{ByteCount}) where {ByteCount}
    return ntuple(
        byte_index -> UInt8((bits >> (8 * (byte_index - 1))) & 0xff),
        Val(ByteCount),
    )
end

function _update_digest_unsigned!(digest, value::UInt64)
    SHA.update!(digest, _little_endian_bytes(value, Val(8)))
    return nothing
end

# Stored values keep their storage width (derived): binary32 has 4 bytes and BF16 has 2.
function _update_digest_value!(digest, value::Float32)
    SHA.update!(digest, _little_endian_bytes(UInt64(reinterpret(UInt32, value)), Val(4)))
    return nothing
end

function _update_digest_value!(digest, value::BFloat16)
    SHA.update!(digest, _little_endian_bytes(UInt64(value.bits), Val(2)))
    return nothing
end

function _update_digest_tensor!(
    digest,
    role::String,
    tensor::TensorView{Storage,Rank},
) where {Storage,Rank}
    _update_digest_text!(digest, role)
    _update_digest_text!(digest, string(tensor.element_dtype))
    _update_digest_unsigned!(digest, UInt64(Rank))
    for dimension in tensor.shape_dimensions
        _update_digest_unsigned!(digest, dimension)
    end
    Kamerton._require_tensor_view_storage_current(tensor)
    storage_identity = tensor.storage_identity
    # compile_target: Base.ENDIAN_BOM is 0x04030201 only on little-endian builds, whose
    # stored bytes already are the cache v1 byte order; other hosts take the element path.
    if Base.ENDIAN_BOM == 0x04030201 &&
       storage_identity isa
       Union{ArrayTensorStorageIdentity,OwnedMemoryTensorStorageIdentity} &&
       tensor.strides_elements ==
       Kamerton._canonical_row_major_strides(tensor.shape_dimensions)
        # Cache v1 hashes little-endian row-major values, not headers or allocation padding.
        # A canonical logical span can feed SHA in one update without changing one byte.
        bytes = reinterpret(UInt8, vec(storage_identity.storage))
        first_byte = Int(tensor.storage_offset_elements) * sizeof(Storage) + 1
        last_byte = first_byte + length(tensor) * sizeof(Storage) - 1
        SHA.update!(digest, @view bytes[first_byte:last_byte])
    else
        # Strided/backend storage and big-endian hosts retain the exact v1 byte encoding.
        for index in Kamerton._tensor_row_major_indices(tensor)
            _update_digest_value!(digest, tensor[Tuple(index)...])
        end
    end
    return nothing
end

function _update_digest_model!(digest, model::ModelConfiguration)
    for (name, value) in (
        ("input_width", string(model.input_width)),
        ("model_width", string(model.model_width)),
        ("intermediate_width", string(model.intermediate_width)),
        ("block_count", string(model.block_count)),
        ("output_width", string(model.output_width)),
        ("output_bias", string(model.output_bias)),
        ("rms_epsilon_bits", string(reinterpret(UInt64, model.rms_epsilon))),
    )
        _update_digest_text!(digest, name)
        _update_digest_text!(digest, value)
    end
    return nothing
end

function _forward_state_integrity_digest(model::ModelConfiguration, state::_ForwardState)
    digest = SHA.SHA2_256_CTX()
    _update_digest_text!(digest, "kamerton.julia.activation_cache/v1")
    _update_digest_model!(digest, model)
    _update_digest_unsigned!(digest, state.workload_configuration.batch_size)
    _update_digest_text!(digest, string(state.workload_configuration.loss_identity))
    _update_digest_text!(digest, state.parameter_generation_id.value)
    _update_digest_text!(digest, state.batch_identity)
    _update_digest_text!(digest, string(state.execution_profile))
    _update_digest_tensor!(digest, "input", state.compute_input)
    _update_digest_tensor!(digest, "input_projection", state.input_projection)
    for block in state.blocks
        prefix = Kamerton._block_prefix(block.block_number)
        _update_digest_tensor!(digest, prefix * "residual_stream", block.residual_stream)
        _update_digest_tensor!(
            digest,
            prefix * "normalization_scale",
            block.normalization_scale,
        )
        _update_digest_tensor!(digest, prefix * "mean_square", block.mean_square)
        _update_digest_tensor!(
            digest,
            prefix * "inverse_root_mean_square",
            block.inverse_root_mean_square,
        )
        _update_digest_tensor!(digest, prefix * "normalized", block.normalized)
        _update_digest_tensor!(digest, prefix * "up_projection", block.up_projection)
        _update_digest_tensor!(digest, prefix * "gate_projection", block.gate_projection)
        _update_digest_tensor!(digest, prefix * "gated_activation", block.gated_activation)
        _update_digest_tensor!(
            digest,
            prefix * "next_residual_stream",
            block.next_residual_stream,
        )
    end
    final_record = state.final_normalization
    _update_digest_tensor!(
        digest,
        "final_normalization.residual_stream",
        final_record.residual_stream,
    )
    _update_digest_tensor!(
        digest,
        "final_normalization.normalization_scale",
        final_record.normalization_scale,
    )
    _update_digest_tensor!(
        digest,
        "final_normalization.mean_square",
        final_record.mean_square,
    )
    _update_digest_tensor!(
        digest,
        "final_normalization.inverse_root_mean_square",
        final_record.inverse_root_mean_square,
    )
    _update_digest_tensor!(
        digest,
        "final_normalization.normalized",
        final_record.normalized,
    )
    _update_digest_tensor!(digest, "output_projection", state.output)
    return bytes2hex(SHA.digest!(digest))
end
