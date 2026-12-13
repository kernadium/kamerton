"""
    AbstractTensorStorageIdentity{Element}

Backend-adapter support interface for one retained tensor allocation. This is not an
ARCH-001 facade operation: it is the narrow dependency-inversion seam through which a
backend package supplies storage lifetime, identity, dtype, and element access without
making the backend-free Julia family package depend on that runtime.

Every concrete subtype must retain its allocation for the identity's lifetime, implement
`storage_extent_elements`, `storage_element_dtype`, `read_storage_element`, and
`write_storage_element!`, and give `isequal`/`hash` allocation-identity semantics. A backend
that forbids scalar host access may make the two access operations return a typed
`TensorViewError`; its backend kernels consume the same descriptor without using them.
"""
abstract type AbstractTensorStorageIdentity{Element} end

function storage_extent_elements(::AbstractTensorStorageIdentity)
    throw(
        TensorViewError(
            :unsupported_view_or_dtype,
            "tensor storage adapter must report its exact element extent",
        ),
    )
end

function storage_element_dtype(::AbstractTensorStorageIdentity)
    throw(
        TensorViewError(
            :unsupported_view_or_dtype,
            "tensor storage adapter must report one closed element dtype",
        ),
    )
end

function read_storage_element(::AbstractTensorStorageIdentity, ::Int)
    throw(
        TensorViewError(
            :unsupported_view_or_dtype,
            "tensor storage adapter does not support scalar reads",
        ),
    )
end

function write_storage_element!(::AbstractTensorStorageIdentity, value, ::Int)
    throw(
        TensorViewError(
            :unsupported_view_or_dtype,
            "tensor storage adapter does not support scalar writes for $(typeof(value))",
        ),
    )
end

_storage_element_dtype(::Type{Float32}) = FP32
_storage_element_dtype(::Type{Float64}) = FP64
_storage_element_dtype(::Type{Float16}) = FP16
_storage_element_dtype(::Type{BFloat16}) = BF16
_storage_element_dtype(::Type{UInt8}) = UINT8
_storage_element_dtype(::Type{Int8}) = INT8
_storage_element_dtype(::Type{UInt32}) = UINT32
_storage_element_dtype(::Type{UInt64}) = UINT64
_storage_element_dtype(::Type) = throw(
    TensorViewError(
        :unsupported_view_or_dtype,
        "native storage element type is outside the closed dtype set",
    ),
)

function _array_storage_snapshot(storage::Array{Element}) where {Element}
    element_byte_count = UInt(sizeof(Element))
    element_count = UInt(length(storage))
    element_count <= typemax(UInt) ÷ element_byte_count || throw(
        TensorViewError(
            :extent_overflow,
            "tensor storage byte extent overflows this Julia process",
        ),
    )
    data_address = GC.@preserve storage UInt(pointer(storage))
    return data_address, element_count * element_byte_count
end

"""
The concrete zero-copy storage identity used by the dependency-free host Array adapter.

Sequential structural mutation is detected before access. Because Julia Array resizing is not
thread-safe, callers must synchronize structural mutation against every retained TensorView use.
"""
struct ArrayTensorStorageIdentity{Element,Storage<:Array{Element}} <:
       AbstractTensorStorageIdentity{Element}
    storage::Storage
    data_address::UInt
    byte_extent::UInt

    function ArrayTensorStorageIdentity(
        storage::Storage,
    ) where {Element,Storage<:Array{Element}}
        isempty(storage) && throw(
            TensorViewError(
                :storage_extent_mismatch,
                "tensor storage extent must be positive",
            ),
        )
        _storage_element_dtype(Element)
        isbitstype(Element) || throw(
            TensorViewError(
                :unsupported_view_or_dtype,
                "Array tensor storage requires a fixed-width isbits element type",
            ),
        )
        data_address, byte_extent = _array_storage_snapshot(storage)
        return new{Element,Storage}(storage, data_address, byte_extent)
    end
end

function _require_array_storage_identity_current(identity::ArrayTensorStorageIdentity)
    data_address, byte_extent = _array_storage_snapshot(identity.storage)
    byte_extent == identity.byte_extent || throw(
        TensorViewError(
            :storage_extent_mismatch,
            "borrowed Array storage extent changed after TensorView admission",
        ),
    )
    data_address == identity.data_address || throw(
        TensorViewError(
            :storage_identity_mismatch,
            "borrowed Array storage identity changed after TensorView admission",
        ),
    )
    return nothing
end

function storage_extent_elements(
    identity::ArrayTensorStorageIdentity{Element},
) where {Element}
    _require_array_storage_identity_current(identity)
    return UInt64(identity.byte_extent ÷ UInt(sizeof(Element)))
end

storage_element_dtype(::ArrayTensorStorageIdentity{Element}) where {Element} =
    _storage_element_dtype(Element)

function read_storage_element(
    identity::ArrayTensorStorageIdentity{Element},
    index::Int,
) where {Element}
    _require_array_storage_identity_current(identity)
    return identity.storage[index]
end

function write_storage_element!(
    identity::ArrayTensorStorageIdentity{Element},
    value::Element,
    index::Int,
) where {Element}
    _require_array_storage_identity_current(identity)
    identity.storage[index] = value
    return nothing
end

function Base.:(==)(left::ArrayTensorStorageIdentity, right::ArrayTensorStorageIdentity)
    _require_array_storage_identity_current(left)
    _require_array_storage_identity_current(right)
    return left.storage === right.storage
end

Base.isequal(left::ArrayTensorStorageIdentity, right::ArrayTensorStorageIdentity) =
    left == right
function Base.hash(identity::ArrayTensorStorageIdentity, seed::UInt)
    _require_array_storage_identity_current(identity)
    return hash(objectid(identity.storage), seed)
end

"""Fixed-size storage privately owned by an operator result TensorView."""
struct OwnedMemoryTensorStorageIdentity{Element} <: AbstractTensorStorageIdentity{Element}
    storage::Memory{Element}

    function OwnedMemoryTensorStorageIdentity(storage::Memory{Element}) where {Element}
        isempty(storage) && throw(
            TensorViewError(
                :storage_extent_mismatch,
                "owned tensor storage extent must be positive",
            ),
        )
        _storage_element_dtype(Element)
        isbitstype(Element) || throw(
            TensorViewError(
                :unsupported_view_or_dtype,
                "owned tensor storage requires a fixed-width isbits element type",
            ),
        )
        return new{Element}(storage)
    end
end

storage_extent_elements(identity::OwnedMemoryTensorStorageIdentity) =
    UInt64(length(identity.storage))
storage_element_dtype(::OwnedMemoryTensorStorageIdentity{Element}) where {Element} =
    _storage_element_dtype(Element)

function read_storage_element(
    identity::OwnedMemoryTensorStorageIdentity{Element},
    index::Int,
) where {Element}
    return identity.storage[index]
end

function write_storage_element!(
    identity::OwnedMemoryTensorStorageIdentity{Element},
    value::Element,
    index::Int,
) where {Element}
    identity.storage[index] = value
    return nothing
end

function Base.:(==)(
    left::OwnedMemoryTensorStorageIdentity,
    right::OwnedMemoryTensorStorageIdentity,
)
    return left.storage === right.storage
end

Base.isequal(
    left::OwnedMemoryTensorStorageIdentity,
    right::OwnedMemoryTensorStorageIdentity,
) = left == right
Base.hash(identity::OwnedMemoryTensorStorageIdentity, seed::UInt) =
    hash(objectid(identity.storage), seed)

_array_storage_identity(storage::Array) = ArrayTensorStorageIdentity(storage)
_owned_memory_storage_identity(storage::Memory) = OwnedMemoryTensorStorageIdentity(storage)
const _FP32_STORAGE_BYTE_COUNT = UInt64(4)

function _admit_float32_storage_extent(element_count::UInt64, role::String)
    element_count <= typemax(UInt64) ÷ _FP32_STORAGE_BYTE_COUNT || throw(
        ParameterRegistryError("$role byte extent overflows unsigned 64-bit arithmetic"),
    )
    byte_count = element_count * _FP32_STORAGE_BYTE_COUNT
    byte_count <= UInt64(typemax(Int)) ||
        throw(ParameterRegistryError("$role cannot be represented by this Julia engine"))
    return Int(element_count), Int(byte_count)
end

function _write_float32!(storage::Vector{UInt8}, element_index::Int, value::Float32)
    bits = reinterpret(UInt32, value)
    offset = 4 * (element_index - 1)
    storage[offset+1] = UInt8(bits & 0xff)
    storage[offset+2] = UInt8((bits >> 8) & 0xff)
    storage[offset+3] = UInt8((bits >> 16) & 0xff)
    storage[offset+4] = UInt8(bits >> 24)
    return nothing
end

function _read_float32(storage, element_index::Int)
    offset = 4 * (element_index - 1)
    bits =
        UInt32(storage[offset+1]) | UInt32(storage[offset+2]) << 8 |
        UInt32(storage[offset+3]) << 16 | UInt32(storage[offset+4]) << 24
    return reinterpret(Float32, bits)
end

function _float32_values(storage::String)
    bytes = codeunits(storage)
    values = Vector{Float32}(undef, ncodeunits(storage) ÷ 4)
    for index in eachindex(values)
        values[index] = _read_float32(bytes, index)
    end
    return values
end

function _storage_is_finite(storage::String)
    bytes = codeunits(storage)
    for index = 1:(ncodeunits(storage)÷4)
        isfinite(_read_float32(bytes, index)) || return false
    end
    return true
end
