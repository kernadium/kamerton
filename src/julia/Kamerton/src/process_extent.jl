"""
    _checked_process_extent(
        shape_dimensions,
        strides_elements,
        storage_offset_elements,
        failure,
    )

Convert one already-valid UInt64 tensor descriptor into extents this Julia process can
index. Every dimension and the complete element count must fit `Int`. The descriptor's
maximum zero-based storage address is computed with checked UInt64 multiplication and
addition, and its corresponding one-based address must also fit `Int`. The caller supplies
its public-boundary exception so this internal arithmetic primitive does not own error
policy.
"""
function _checked_process_extent(
    shape_dimensions::NTuple{Rank,UInt64},
    strides_elements::NTuple{Rank,UInt64},
    storage_offset_elements::UInt64,
    failure::Failure,
) where {Rank,Failure<:Exception}
    # runtime_query: Julia arrays, axes, CartesianIndices, allocations, and storage indices
    # are Int-indexed. Tensor storage addresses are zero-based until `_tensor_address`
    # converts them to one-based indices, so that final addition is part of the preflight.
    maximum_process_extent = UInt64(typemax(Int))
    element_count = UInt64(1)
    maximum_address = storage_offset_elements
    for axis = 1:Rank
        dimension = shape_dimensions[axis]
        dimension <= maximum_process_extent || throw(failure)
        dimension == 0 || element_count <= typemax(UInt64) ÷ dimension || throw(failure)
        element_count *= dimension
        element_count <= maximum_process_extent || throw(failure)

        maximum_address = _checked_process_axis_reach(
            dimension,
            strides_elements,
            axis,
            maximum_address,
            failure,
        )
    end
    maximum_address < typemax(UInt64) || throw(failure)
    maximum_address + UInt64(1) <= maximum_process_extent || throw(failure)

    process_dimensions = ntuple(axis -> Int(shape_dimensions[axis]), Rank)
    return process_dimensions, Int(element_count)
end

function _checked_process_axis_reach(
    dimension,
    strides_elements,
    axis,
    maximum_address,
    failure,
)
    reach_factor = dimension - UInt64(1)
    stride = strides_elements[axis]
    reach_factor == 0 || stride <= typemax(UInt64) ÷ reach_factor || throw(failure)
    reach = reach_factor * stride
    reach <= typemax(UInt64) - maximum_address || throw(failure)
    maximum_address += reach
    return maximum_address
end
