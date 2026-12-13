function _tensorpack_sort_unique_by_name(items)
    ordered = sort(collect(items); by = item -> item.name)
    names = [item.name for item in ordered]
    length(unique(names)) == length(names) ||
        throw(TensorPackFormatError("TensorPack contains a duplicate tensor name"))
    length(ordered) <= typemax(UInt32) ||
        throw(TensorPackFormatError("TensorPack tensor count exceeds u32"))
    return ordered
end

function _tensorpack_ordered_records(records)
    records isa Tuple ||
        records isa AbstractVector ||
        throw(TensorPackFormatError("TensorPack records must be one finite collection"))
    all(record -> record isa TensorRecord, records) ||
        throw(TensorPackFormatError("TensorPack collection contains a noncanonical record"))
    return _tensorpack_sort_unique_by_name(records)
end

const _TensorPackBytes = Union{Vector{UInt8},Base.CodeUnits{UInt8,String}}

function _tensorpack_decode_header(
    bytes::_TensorPackBytes,
    resource_budget::TensorPackResourceBudget,
)
    length(bytes) >= _TENSORPACK_HEADER_BYTE_COUNT ||
        throw(TensorPackFormatError("TensorPack header is truncated"))
    @view(bytes[1:16]) == _TENSORPACK_MAGIC ||
        throw(TensorPackFormatError("TensorPack magic is invalid"))
    _read_u16(bytes, 17) == 1 ||
        throw(TensorPackFormatError("TensorPack major version is unsupported"))
    _read_u16(bytes, 19) == 0 ||
        throw(TensorPackFormatError("TensorPack minor version is unsupported"))
    tensor_count = UInt64(_read_u32(bytes, 21))
    _read_u32(bytes, 25) == _TENSORPACK_ALIGNMENT ||
        throw(TensorPackFormatError("TensorPack payload alignment is unsupported"))
    _read_u32(bytes, 29) == 0 ||
        throw(TensorPackFormatError("TensorPack file flags are nonzero"))
    tensor_count <= resource_budget.maximum_tensor_count || throw(
        TensorPackResourceError("TensorPack exceeds the tensor-count resource budget"),
    )
    tensor_count <= typemax(Int) ||
        throw(TensorPackResourceError("TensorPack tensor count exceeds local indexing"))

    return tensor_count
end

function _tensorpack_decode_record_header(bytes::_TensorPackBytes, position::Int)
    position + 31 <= length(bytes) ||
        throw(TensorPackFormatError("TensorPack record header is truncated"))
    name_byte_count = Int(_read_u16(bytes, position))
    dtype_code = bytes[position+2]
    rank = Int(bytes[position+3])
    _read_u32(bytes, position + 4) == 0 ||
        throw(TensorPackFormatError("TensorPack record flags are nonzero"))
    declared_element_count = _read_u64(bytes, position + 8)
    declared_payload_byte_count = _read_u64(bytes, position + 16)
    declared_crc = _read_u32(bytes, position + 24)
    _read_u32(bytes, position + 28) == 0 ||
        throw(TensorPackFormatError("TensorPack record reserved field is nonzero"))
    1 <= name_byte_count <= 512 ||
        throw(TensorPackFormatError("TensorPack name byte count is invalid"))
    rank <= 8 || throw(TensorPackFormatError("TensorPack rank is invalid"))
    dtype = _tensorpack_dtype_from_code(dtype_code)
    position += 32
    return position,
    name_byte_count,
    rank,
    dtype,
    declared_element_count,
    declared_payload_byte_count,
    declared_crc
end

function _tensorpack_decode_dimensions(
    bytes::_TensorPackBytes,
    position::Int,
    rank::Int,
    dtype::TensorDType,
    declared_element_count::UInt64,
    declared_payload_byte_count::UInt64,
)
    position + 8 * rank - 1 <= length(bytes) ||
        throw(TensorPackFormatError("TensorPack dimensions are truncated"))
    dimensions = UInt64[]
    element_count = UInt64(1)
    for _ = 1:rank
        dimension = _read_u64(bytes, position)
        dimension > 0 || throw(TensorPackFormatError("TensorPack dimension is zero"))
        element_count = _tensorpack_checked_multiply(
            element_count,
            dimension,
            "TensorPack element count",
        )
        push!(dimensions, dimension)
        position += 8
    end
    element_count == declared_element_count ||
        throw(TensorPackFormatError("TensorPack element count mismatch"))
    expected_payload_byte_count = _tensorpack_checked_multiply(
        element_count,
        _dtype_byte_count(dtype),
        "TensorPack payload byte count",
    )
    expected_payload_byte_count == declared_payload_byte_count ||
        throw(TensorPackFormatError("TensorPack payload byte count mismatch"))
    return position, dimensions
end

function _tensorpack_decode_name(
    bytes::_TensorPackBytes,
    position::Int,
    name_byte_count::Int,
    previous_name::Union{Nothing,String},
)
    position + name_byte_count - 1 <= length(bytes) ||
        throw(TensorPackFormatError("TensorPack name is truncated"))
    name = String(Vector{UInt8}(@view bytes[position:(position+name_byte_count-1)]))::String
    isvalid(name) || throw(TensorPackFormatError("TensorPack name is invalid UTF-8"))
    _validate_tensor_name(name)
    previous_name === nothing ||
        previous_name < name ||
        throw(TensorPackFormatError("TensorPack names are unsorted or duplicated"))
    previous_name = name
    position += name_byte_count
    return position, name, previous_name
end

function _tensorpack_decode_alignment(bytes::_TensorPackBytes, position::Int)
    padding_byte_count = mod(-(position - 1), _TENSORPACK_ALIGNMENT)
    position + padding_byte_count - 1 <= length(bytes) ||
        throw(TensorPackFormatError("TensorPack alignment padding is truncated"))
    all(iszero, @view bytes[position:(position+padding_byte_count-1)]) ||
        throw(TensorPackFormatError("TensorPack alignment padding is nonzero"))
    position += padding_byte_count
    (position - 1) % _TENSORPACK_ALIGNMENT == 0 ||
        throw(TensorPackFormatError("TensorPack payload is misaligned"))
    return position
end

function _tensorpack_decode_payload(
    bytes::_TensorPackBytes,
    position::Int,
    total_payload::UInt64,
    declared_payload_byte_count::UInt64,
    resource_budget::TensorPackResourceBudget,
    declared_crc::UInt32,
)
    total_payload = _tensorpack_checked_add(
        total_payload,
        declared_payload_byte_count,
        "TensorPack total payload byte count",
    )
    total_payload <= resource_budget.maximum_total_payload_byte_count ||
        throw(TensorPackResourceError("TensorPack exceeds the payload resource budget"))
    declared_payload_byte_count <= typemax(Int) ||
        throw(TensorPackResourceError("TensorPack payload exceeds local indexing"))
    remaining_byte_count = length(bytes) - position + 1
    declared_payload_byte_count <= UInt64(remaining_byte_count) ||
        throw(TensorPackFormatError("TensorPack payload is truncated"))
    payload_last = position + Int(declared_payload_byte_count) - 1
    payload_range = position:payload_last
    _crc32_iso_hdlc(@view bytes[payload_range]) == declared_crc ||
        throw(TensorPackFormatError("TensorPack payload CRC mismatch"))
    return total_payload, payload_range, payload_last
end

const _TENSORPACK_MAGIC = Vector{UInt8}(codeunits("kamerton_tpk\0\0\0\0"))
const _TENSORPACK_HEADER_BYTE_COUNT = 32
const _TENSORPACK_ALIGNMENT = 64

struct _TensorMetadata
    name::String
    dtype::TensorDType
    shape::Tuple{Vararg{UInt64}}
    payload_range::UnitRange{Int}
end

function _tensorpack_dtype_code(dtype::TensorDType)::UInt8
    dtype === FP32 && return UInt8(1)
    dtype === FP64 && return UInt8(2)
    dtype === FP16 && return UInt8(3)
    dtype === BF16 && return UInt8(4)
    dtype === UINT8 && return UInt8(5)
    dtype === INT8 && return UInt8(6)
    dtype === UINT32 && return UInt8(7)
    dtype === UINT64 && return UInt8(8)
    throw(TensorPackFormatError("TensorPack dtype is unknown"))
end

function _tensorpack_dtype_from_code(code::UInt8)::TensorDType
    code == UInt8(1) && return FP32
    code == UInt8(2) && return FP64
    code == UInt8(3) && return FP16
    code == UInt8(4) && return BF16
    code == UInt8(5) && return UINT8
    code == UInt8(6) && return INT8
    code == UInt8(7) && return UINT32
    code == UInt8(8) && return UINT64
    throw(TensorPackFormatError("TensorPack dtype code is unknown"))
end

hash_tensor_pack(payload::AbstractVector{UInt8}) = bytes2hex(sha256(payload))

function _tensorpack_header_bytes!(bytes::Vector{UInt8}, record_count::Int)
    append!(bytes, _TENSORPACK_MAGIC)
    _append_u16!(bytes, 1)
    _append_u16!(bytes, 0)
    _append_u32!(bytes, UInt32(record_count))
    _append_u32!(bytes, _TENSORPACK_ALIGNMENT)
    _append_u32!(bytes, 0)
    return nothing
end

function _tensorpack_record_prefix!(
    bytes::Vector{UInt8},
    name::String,
    dtype::TensorDType,
    shape::Tuple{Vararg{UInt64}},
    payload::AbstractVector{UInt8},
    offset::Int,
)
    name_units = codeunits(name)
    element_count = isempty(shape) ? UInt64(1) : prod(shape)
    _append_u16!(bytes, UInt16(length(name_units)))
    push!(bytes, _tensorpack_dtype_code(dtype))
    push!(bytes, UInt8(length(shape)))
    _append_u32!(bytes, 0)
    _append_u64!(bytes, element_count)
    _append_u64!(bytes, UInt64(length(payload)))
    _append_u32!(bytes, _crc32_iso_hdlc(payload))
    _append_u32!(bytes, 0)
    for dimension in shape
        _append_u64!(bytes, dimension)
    end
    append!(bytes, name_units)
    unpadded = offset + 32 + 8 * length(shape) + length(name_units)
    pad = mod(-unpadded, _TENSORPACK_ALIGNMENT)
    for _ = 1:pad
        push!(bytes, UInt8(0))
    end
    (unpadded + pad) % _TENSORPACK_ALIGNMENT == 0 ||
        error("internal TensorPack alignment failure")
    return nothing
end

function _tensorpack_total_byte_count(ordered)
    total = _TENSORPACK_HEADER_BYTE_COUNT
    for record in ordered
        unpadded = total + 32 + 8 * length(record.shape) + ncodeunits(record.name)
        total =
            unpadded +
            mod(-unpadded, _TENSORPACK_ALIGNMENT) +
            ncodeunits(record.payload_storage)
    end
    return total
end

function write_tensor_pack(records)
    ordered = _tensorpack_ordered_records(records)
    bytes = Vector{UInt8}()
    sizehint!(bytes, _tensorpack_total_byte_count(ordered))
    _tensorpack_header_bytes!(bytes, length(ordered))
    for record in ordered
        payload = codeunits(record.payload_storage)
        _tensorpack_record_prefix!(
            bytes,
            record.name,
            record.dtype,
            record.shape,
            payload,
            length(bytes),
        )
        append!(bytes, payload)
    end
    return bytes
end

function _hash_tensor_pack_entries(entries)
    validated = [
        let (canonical_name, checked_dtype, checked_shape) =
                _validate_tensor_record_fields(
                    entry.name,
                    entry.dtype,
                    entry.shape,
                    entry.payload,
                )
            (;
                name = canonical_name,
                dtype = checked_dtype,
                shape = checked_shape,
                payload = entry.payload,
            )
        end for entry in entries
    ]
    ordered = _tensorpack_sort_unique_by_name(validated)
    scratch = Vector{UInt8}()
    sizehint!(scratch, 640)
    digest = SHA.SHA2_256_CTX()
    _tensorpack_header_bytes!(scratch, length(ordered))
    SHA.update!(digest, scratch)
    offset = length(scratch)
    for entry in ordered
        empty!(scratch)
        _tensorpack_record_prefix!(
            scratch,
            entry.name,
            entry.dtype,
            entry.shape,
            entry.payload,
            offset,
        )
        SHA.update!(digest, scratch)
        SHA.update!(digest, entry.payload)
        offset += length(scratch) + length(entry.payload)
    end
    return bytes2hex(SHA.digest!(digest))
end

_tensorpack_immutable_bytes(payload::Base.CodeUnits{UInt8,String}) = payload
_tensorpack_immutable_bytes(payload::AbstractVector{UInt8}) = Vector{UInt8}(payload)

function read_tensor_pack(
    payload::AbstractVector{UInt8};
    expected_sha256,
    resource_budget::TensorPackResourceBudget,
)
    bytes, metadata = _authenticate_tensorpack(
        payload;
        expected_sha256 = expected_sha256,
        resource_budget = resource_budget,
    )
    return Tuple(_tensor_record(bytes, entry) for entry in metadata)
end

function _authenticate_tensorpack(
    payload::AbstractVector{UInt8};
    expected_sha256,
    resource_budget::TensorPackResourceBudget,
)
    expected_sha256 isa AbstractString && occursin(r"^[0-9a-f]{64}\z", expected_sha256) ||
        throw(TensorPackFormatError("expected TensorPack SHA-256 is malformed"))
    UInt64(length(payload)) <= resource_budget.maximum_file_byte_count ||
        throw(TensorPackResourceError("TensorPack exceeds the file resource budget"))
    bytes = _tensorpack_immutable_bytes(payload)
    hash_tensor_pack(bytes) == expected_sha256 ||
        throw(TensorPackFormatError("TensorPack SHA-256 mismatch"))
    metadata = _decode_tensorpack_metadata(bytes, resource_budget)
    return bytes, metadata
end

function _tensor_record(bytes::_TensorPackBytes, entry::_TensorMetadata)
    return TensorRecord(
        name = entry.name,
        dtype = entry.dtype,
        shape = entry.shape,
        payload = @view(bytes[entry.payload_range]),
    )
end

function read_tensor_pack(
    payload::AbstractVector{UInt8},
    tensor_name;
    expected_sha256,
    resource_budget::TensorPackResourceBudget,
)
    canonical_name = _validate_tensor_name(tensor_name)
    bytes, metadata = _authenticate_tensorpack(
        payload;
        expected_sha256 = expected_sha256,
        resource_budget = resource_budget,
    )
    selected = findfirst(entry -> entry.name == canonical_name, metadata)
    selected === nothing && throw(KeyError(canonical_name))
    return _tensor_record(bytes, metadata[selected])
end

function _decode_tensorpack_metadata(
    bytes::_TensorPackBytes,
    resource_budget::TensorPackResourceBudget,
)
    tensor_count = _tensorpack_decode_header(bytes, resource_budget)
    position = _TENSORPACK_HEADER_BYTE_COUNT + 1
    metadata = _TensorMetadata[]
    previous_name = nothing
    total_payload = UInt64(0)
    for _ = 1:Int(tensor_count)
        position,
        name_byte_count,
        rank,
        dtype,
        declared_element_count,
        declared_payload_byte_count,
        declared_crc = _tensorpack_decode_record_header(bytes, position)
        position, dimensions = _tensorpack_decode_dimensions(
            bytes,
            position,
            rank,
            dtype,
            declared_element_count,
            declared_payload_byte_count,
        )
        position, name, previous_name =
            _tensorpack_decode_name(bytes, position, name_byte_count, previous_name)
        position = _tensorpack_decode_alignment(bytes, position)
        total_payload, payload_range, payload_last = _tensorpack_decode_payload(
            bytes,
            position,
            total_payload,
            declared_payload_byte_count,
            resource_budget,
            declared_crc,
        )
        push!(metadata, _TensorMetadata(name, dtype, Tuple(dimensions), payload_range))
        position = payload_last + 1
    end
    position == length(bytes) + 1 ||
        throw(TensorPackFormatError("TensorPack contains trailing bytes"))
    return metadata
end

read_tensor_pack(::Any; expected_sha256, resource_budget) =
    throw(TensorPackFormatError("TensorPack payload must be an exact byte vector"))

read_tensor_pack(::Any, tensor_name; expected_sha256, resource_budget) = throw(
    TensorPackFormatError(
        "TensorPack payload for tensor $(repr(tensor_name)) must be an exact byte vector",
    ),
)

hash_tensor_pack(::Any) =
    throw(TensorPackFormatError("TensorPack payload must be an exact byte vector"))
