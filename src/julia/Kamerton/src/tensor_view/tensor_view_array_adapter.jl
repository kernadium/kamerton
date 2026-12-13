function _native_storage_parent(array::AbstractArray)
    current = array
    for _ = 1:32
        candidate = try
            parent(current)
        catch error
            error isa MethodError || rethrow()
            current
        end
        candidate === current && break
        current = candidate
    end
    current isa Array || throw(
        TensorViewError(
            :unsupported_view_or_dtype,
            "native Array adapter requires an Array-backed zero-copy parent chain",
        ),
    )
    return current
end

function _native_strides(array::AbstractArray, rank::Int)
    values = try
        strides(array)
    catch error
        error isa MethodError || rethrow()
        throw(
            TensorViewError(
                :unsupported_view_or_dtype,
                "native Array adapter requires element-stride metadata",
            ),
        )
    end
    return _stride_tuple(values, rank)
end

function _native_storage_offset(
    array::AbstractArray{Element},
    storage::Array{Element},
) where {Element}
    isbitstype(Element) || throw(
        TensorViewError(
            :unsupported_view_or_dtype,
            "native Array adapter requires fixed-width isbits element storage",
        ),
    )
    source_address, storage_address = try
        GC.@preserve array storage begin
            UInt(pointer(array)), UInt(pointer(storage))
        end
    catch error
        error isa MethodError || rethrow()
        throw(
            TensorViewError(
                :unsupported_view_or_dtype,
                "native Array adapter cannot authenticate the source base address",
            ),
        )
    end
    source_address >= storage_address || throw(
        TensorViewError(
            :out_of_bounds,
            "native view base address precedes its retained parent storage",
        ),
    )
    byte_offset = source_address - storage_address
    element_byte_count = UInt(sizeof(Element))
    byte_offset % element_byte_count == 0 || throw(
        TensorViewError(
            :unsupported_view_or_dtype,
            "native view base address is not element-aligned",
        ),
    )
    return UInt64(byte_offset ÷ element_byte_count)
end

function _validate_native_transform(
    transform::NormalizedLayoutTransform{Rank},
    native_strides::NTuple{Rank,UInt64},
    storage::Array,
) where {Rank}
    ndims(storage) == Rank || throw(
        TensorViewError(
            :rank_mismatch,
            "native parent rank must equal the logical view rank",
        ),
    )
    storage_strides = _stride_tuple(strides(storage), Rank)
    for logical_axis = 1:Rank
        source_axis = Int(transform.source_axis_for_logical_axis[logical_axis]) + 1
        expected_stride = _checked_layout_multiply(
            storage_strides[source_axis],
            transform.step_elements[logical_axis],
            "native transform stride",
        )
        expected_stride == native_strides[logical_axis] || throw(
            TensorViewError(
                :transform_mismatch,
                "normalized transform does not reproduce native logical strides",
            ),
        )
    end
    return nothing
end

"""
    native_tensor_view(array; transform)

Authenticate a complete zero-copy descriptor through the dependency-free host `Array`
adapter. The normalized transform is mandatory provenance; omission never grants inferred
materialization. Backend packages add more-specific methods for their array types and construct
their own `AbstractTensorStorageIdentity` subtypes.
"""
function native_tensor_view(
    array::AbstractArray{Element,Rank};
    transform = nothing,
) where {Element,Rank}
    transform isa NormalizedLayoutTransform{Rank} || throw(
        TensorViewError(
            transform === nothing ? :missing_transform : :rank_mismatch,
            "native adapter requires one rank-matched normalized transform",
        ),
    )
    try
        Base.require_one_based_indexing(array)
    catch error
        error isa ArgumentError || rethrow()
        throw(
            TensorViewError(
                :unsupported_view_or_dtype,
                "native adapter requires one-based logical axes",
            ),
        )
    end
    checked_rank = _layout_rank(Rank)
    shape_dimensions = ntuple(axis -> UInt64(size(array, axis)), checked_rank)
    native_strides = _native_strides(array, checked_rank)
    storage = _native_storage_parent(array)
    eltype(storage) === Element || throw(
        TensorViewError(
            :unsupported_view_or_dtype,
            "native view and retained parent must use one exact element type",
        ),
    )
    _validate_native_transform(transform, native_strides, storage)
    offset = _native_storage_offset(array, storage)
    axis_order = _expected_axis_order(native_strides)
    return TensorView(
        _array_storage_identity(storage);
        rank = checked_rank,
        shape_dimensions = shape_dimensions,
        strides_elements = native_strides,
        storage_offset_elements = offset,
        storage_extent_elements = length(storage),
        axis_order = axis_order,
        transform = transform,
        element_dtype = _storage_element_dtype(Element),
    )
end
