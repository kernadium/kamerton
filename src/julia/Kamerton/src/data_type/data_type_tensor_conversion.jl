function convert_tensor end

"""Atomic result of one authenticated direct tensor conversion."""
struct TensorConversionResult{Destination}
    destination::Destination
    executed_route_disclosure::ResolvedConversionRouteIdentity
    materialization_records::Tuple
end

function _tensor_conversion_element_count(source::TensorView{<:Any,Rank}) where {Rank}
    _, element_count = _checked_process_extent(
        source.shape_dimensions,
        source.strides_elements,
        source.storage_offset_elements,
        DataTypeError(
            "tensor-conversion source dimensions, element count, or storage address exceed this Julia process",
        ),
    )
    return element_count
end

"""
A shape's logical indices in row-major order (the last axis varies fastest), as tuples whose
length the compiler knows. CartesianIndices runs its first axis fastest, so the walk runs over
the reversed shape and reverses each index back.
"""
_row_major_logical_indices(shape_dimensions::NTuple{Rank,UInt64}) where {Rank} =
    Iterators.map(
        reversed_index -> reverse(Tuple(reversed_index)),
        CartesianIndices(reverse(Int.(shape_dimensions))),
    )

function _advance_row_major_indices!(
    logical_indices::Vector{Int},
    shape_dimensions::NTuple{Rank,UInt64},
) where {Rank}
    for axis = Rank:-1:1
        logical_indices[axis] += 1
        logical_indices[axis] <= shape_dimensions[axis] && return nothing
        logical_indices[axis] = 1
    end
    return nothing
end

function _allocate_tensor_conversion_storage(
    ::Type{Destination},
    element_count::Int,
) where {Destination}
    try
        return Memory{Destination}(undef, element_count)
    catch error
        if error isa OutOfMemoryError || error isa OverflowError
            throw(DataTypeError("tensor-conversion destination allocation failed"))
        end
        rethrow()
    end
end

function _conversion_destination_type(route_identity::ResolvedConversionRouteIdentity)
    return route_identity.route_identity.destination_dtype === FP32 ? Float32 : BFloat16
end

function _direct_tensor_conversion(
    source::TensorView{Float64,Rank},
    route_identity::ResolvedConversionRouteIdentity,
) where {Rank}
    element_count = _tensor_conversion_element_count(source)
    _require_tensor_view_storage_current(source)
    destination_type = _conversion_destination_type(route_identity)
    destination_storage =
        _allocate_tensor_conversion_storage(destination_type, element_count)
    for (destination_index, logical_index) in
        enumerate(_row_major_logical_indices(source.shape_dimensions))
        source_value = source[logical_index...]
        destination_storage[destination_index] =
            _convert_scalar_with_route(source_value, route_identity)
    end
    destination_identity = _owned_memory_storage_identity(destination_storage)
    destination = TensorView(
        destination_identity;
        rank = Rank,
        shape_dimensions = source.shape_dimensions,
        strides_elements = _canonical_row_major_strides(source.shape_dimensions),
        storage_offset_elements = 0,
        storage_extent_elements = element_count,
        axis_order = ntuple(axis -> UInt8(axis - 1), Rank),
        transform = _identity_transform(Rank),
        element_dtype = route_identity.route_identity.destination_dtype,
    )
    return TensorConversionResult(destination, route_identity, ())
end

function convert_tensor(source::TensorView{Float64}, binding)
    route_identity = _authenticate_conversion_binding(binding)
    source.element_dtype === FP64 || throw(
        DataTypeError(
            "tensor-conversion source dtype does not match authenticated authority",
        ),
    )
    return _direct_tensor_conversion(source, route_identity)
end

function convert_tensor(::Any, binding)
    _authenticate_conversion_binding(binding)
    throw(DataTypeError("tensor conversion requires one protected fp64 TensorView source"))
end

convert_tensor(::Any) =
    throw(DataTypeError("tensor conversion requires one authenticated conversion binding"))

function _validate_finite_tensor(source::TensorView{<:Any,Rank}) where {Rank}
    _checked_process_extent(
        source.shape_dimensions,
        source.strides_elements,
        source.storage_offset_elements,
        DataTypeError(
            "finite-validation dimensions, element count, or storage address exceed this Julia process",
        ),
    )
    _require_tensor_view_storage_current(source)
    for logical_index in CartesianIndices(source)
        _require_finite(source[logical_index])
    end
    return nothing
end

function validate_finite(source::TensorView, binding)
    binding_dtype = _authenticate_finite_validation_binding(binding)
    source.element_dtype === binding_dtype || throw(
        DataTypeError(
            "finite-validation TensorView dtype does not match authenticated authority",
        ),
    )
    return _validate_finite_tensor(source)
end
