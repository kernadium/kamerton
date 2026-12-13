function _float32_storage(values)
    bytes = Vector{UInt8}(undef, 4 * length(values))
    for index in eachindex(values)
        value = Float32(values[index])
        isfinite(value) ||
            throw(OptimizerError(:nonfinite_state, "optimizer value is nonfinite"))
        _write_float32!(bytes, index, value)
    end
    return String(bytes)
end

function _uint64_storage(value::UInt64)
    bytes = Vector{UInt8}(undef, 8)
    for offset = 0:7
        bytes[offset+1] = UInt8((value >> (8 * offset)) & 0xff)
    end
    return bytes
end

function _uint64_from_bytes(bytes)
    length(bytes) == 8 || throw(
        OptimizerError(
            :state_representation_mismatch,
            "optimizer update count must contain exactly eight bytes",
        ),
    )
    value = UInt64(0)
    for offset = 0:7
        value |= UInt64(bytes[offset+1]) << (8 * offset)
    end
    return value
end
