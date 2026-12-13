"""Encode one graph tensor using its own store dtype and exact logical row-major order."""
function _engine_tensor_record(name::String, tensor::TensorView)
    payload = UInt8[]
    for logical_index in _row_major_logical_indices(tensor.shape_dimensions)
        value = tensor[logical_index...]
        _require_finite(value)
        _append_store_word!(payload, value)
    end
    return TensorRecord(;
        name,
        dtype = tensor.element_dtype,
        shape = tensor.shape_dimensions,
        payload,
    )
end

# One stored word per element, chosen by the element type. A TensorView's element_dtype
# must equal its storage's element type at construction (BFloat16 is BF16, Float32 is FP32,
# UInt32 is UINT32), so this dispatch selects the same word as the record's dtype.
_append_store_word!(payload::Vector{UInt8}, value::BFloat16) =
    _append_u16!(payload, destination_bits(value))
_append_store_word!(payload::Vector{UInt8}, value::Float32) =
    _append_u32!(payload, destination_bits(value))
_append_store_word!(payload::Vector{UInt8}, value::UInt32) = _append_u32!(payload, value)

"""Canonical application-library batch identity, shared by resident engine adapters."""
_engine_tensor_identity(name, tensor) =
    bytes2hex(sha256(write_tensor_pack((_engine_tensor_record(name, tensor),))))
