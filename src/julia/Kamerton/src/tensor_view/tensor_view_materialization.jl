const _BFLOAT16_DISCARDED_BIT_MASK = UInt32(0x0000ffff)
const _BFLOAT16_HALFWAY = UInt32(0x00008000)

function _store_kernel_value(::Type{Float32}, value::Float32)
    _require_finite(value)
    return value
end

function _store_kernel_value(::Type{BFloat16}, value::Float32)
    _require_finite(value)
    source_bits = reinterpret(UInt32, value)
    destination_bits = source_bits >> 16
    discarded_bits = source_bits & _BFLOAT16_DISCARDED_BIT_MASK
    if discarded_bits > _BFLOAT16_HALFWAY ||
       (discarded_bits == _BFLOAT16_HALFWAY && isodd(destination_bits))
        destination_bits += one(UInt32)
    end
    result = BFloat16(UInt16(destination_bits))
    _require_finite(result)
    return result
end

function _allocate_canonical_tensor(
    ::Type{Storage},
    shape_dimensions::NTuple{Rank,Int},
    role::String,
) where {Storage,Rank}
    element_count = 1
    for dimension in shape_dimensions
        dimension > 0 ||
            throw(OperatorError(:dimension_mismatch, "$role dimensions must be positive"))
        element_count = try
            Base.checked_mul(element_count, dimension)
        catch error
            error isa OverflowError || rethrow()
            throw(
                OperatorError(
                    :extent_overflow,
                    "$role element count overflows this Julia process",
                ),
            )
        end
    end
    try
        storage = Memory{Storage}(undef, element_count)
        unsigned_shape_dimensions = ntuple(axis -> UInt64(shape_dimensions[axis]), Rank)
        return TensorView(
            _owned_memory_storage_identity(storage);
            rank = Rank,
            shape_dimensions = unsigned_shape_dimensions,
            strides_elements = _canonical_row_major_strides(unsigned_shape_dimensions),
            storage_offset_elements = 0,
            storage_extent_elements = element_count,
            axis_order = ntuple(axis -> UInt8(axis - 1), Rank),
            transform = _identity_transform(Rank),
            element_dtype = _storage_element_dtype(Storage),
        )
    catch error
        if error isa OutOfMemoryError || error isa OverflowError
            throw(
                OperatorError(
                    :extent_overflow,
                    "$role extent cannot be represented by this Julia process",
                ),
            )
        end
        rethrow()
    end
end
