function _dtype_byte_count(dtype::TensorDType)
    dtype in (FP32, UINT32) && return UInt64(4)
    dtype in (FP64, UINT64) && return UInt64(8)
    dtype in (FP16, BF16) && return UInt64(2)
    return UInt64(1)
end

struct TensorPackResourceBudget
    maximum_file_byte_count::UInt64
    maximum_tensor_count::UInt64
    maximum_total_payload_byte_count::UInt64

    function TensorPackResourceBudget(;
        maximum_file_byte_count,
        maximum_tensor_count,
        maximum_total_payload_byte_count,
    )
        file_count =
            _tensorpack_unsigned(maximum_file_byte_count, "maximum_file_byte_count")
        tensor_count = _tensorpack_unsigned(maximum_tensor_count, "maximum_tensor_count")
        tensor_count <= typemax(UInt32) || throw(
            TensorPackResourceError(
                "maximum_tensor_count must be an unsigned 32-bit integer",
            ),
        )
        payload_count = _tensorpack_unsigned(
            maximum_total_payload_byte_count,
            "maximum_total_payload_byte_count",
        )
        new(file_count, tensor_count, payload_count)
    end
end

function _tensorpack_unsigned(value, role::String)
    value isa Integer && !(value isa Bool) && 0 <= value <= typemax(UInt64) ||
        throw(TensorPackResourceError("$role must be an unsigned 64-bit integer"))
    return UInt64(value)
end

_tensor_record_payload_storage(payload::Base.CodeUnits{UInt8,String}) = payload.s
_tensor_record_payload_storage(payload::AbstractVector{UInt8}) =
    String(Vector{UInt8}(payload))

function _validate_tensor_record_fields(name, dtype, shape, payload)
    canonical_name = _validate_tensor_name(name)
    dtype isa TensorDType || throw(TensorPackFormatError("tensor dtype is unknown"))
    shape isa Tuple ||
        throw(TensorPackFormatError("tensor shape must be an immutable tuple"))
    length(shape) <= 8 || throw(TensorPackFormatError("tensor rank must be in [0,8]"))
    checked_shape = UInt64[]
    element_count = UInt64(1)
    for dimension in shape
        dimension isa Integer &&
        !(dimension isa Bool) &&
        1 <= dimension <= typemax(UInt64) ||
            throw(TensorPackFormatError("tensor dimension must be positive u64"))
        checked_dimension = UInt64(dimension)
        element_count = _tensorpack_checked_multiply(
            element_count,
            checked_dimension,
            "tensor element count",
        )
        push!(checked_shape, checked_dimension)
    end
    payload_byte_count = _tensorpack_checked_multiply(
        element_count,
        _dtype_byte_count(dtype),
        "tensor payload byte count",
    )
    payload isa AbstractVector{UInt8} ||
        throw(TensorPackFormatError("tensor payload must be bytes"))
    UInt64(length(payload)) == payload_byte_count ||
        throw(TensorPackFormatError("tensor payload byte count mismatch"))
    return canonical_name, dtype, Tuple(checked_shape)
end

struct TensorRecord
    name::String
    dtype::TensorDType
    shape::Tuple{Vararg{UInt64}}
    payload_storage::String

    function TensorRecord(; name, dtype, shape, payload)
        canonical_name, checked_dtype, checked_shape =
            _validate_tensor_record_fields(name, dtype, shape, payload)
        new(
            canonical_name,
            checked_dtype,
            checked_shape,
            _tensor_record_payload_storage(payload),
        )
    end
end

function _validate_tensor_name(name)
    name isa AbstractString || throw(TensorPackFormatError("tensor name must be a string"))
    canonical_name = String(name)::String
    name_bytes = collect(codeunits(canonical_name))
    1 <= length(name_bytes) <= 512 ||
        throw(TensorPackFormatError("tensor name byte count must be in [1,512]"))
    isascii(canonical_name) &&
    occursin(r"^[a-z][a-z0-9_]*(\.(?:[a-z][a-z0-9_]*|[0-9]+))*\z", canonical_name) ||
        throw(TensorPackFormatError("tensor name is outside the canonical grammar"))
    return canonical_name
end

function _tensorpack_checked_multiply(left::UInt64, right::UInt64, role::String)
    left != 0 &&
        right > typemax(UInt64) ÷ left &&
        throw(TensorPackFormatError("$role overflows unsigned 64-bit arithmetic"))
    return left * right
end

function _tensorpack_checked_add(left::UInt64, right::UInt64, role::String)
    right > typemax(UInt64) - left &&
        throw(TensorPackFormatError("$role overflows unsigned 64-bit arithmetic"))
    return left + right
end

_payload_bytes(record::TensorRecord) = Vector{UInt8}(codeunits(record.payload_storage))

function Base.:(==)(left::TensorRecord, right::TensorRecord)
    return left.name == right.name &&
           left.dtype == right.dtype &&
           left.shape == right.shape &&
           codeunits(left.payload_storage) == codeunits(right.payload_storage)
end
