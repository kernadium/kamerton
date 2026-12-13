_shape_tuple(values, rank::Int) = _shape_tuple(values, Val(rank))

function _shape_tuple(values, ::Val{Rank}) where {Rank}
    values isa Tuple ||
        values isa AbstractVector ||
        throw(
            TensorViewError(
                :rank_mismatch,
                "shape_dimensions must be an immutable tuple or vector",
            ),
        )
    length(values) == Rank || throw(
        TensorViewError(:rank_mismatch, "shape_dimensions length must equal tensor rank"),
    )
    shape = ntuple(Val(Rank)) do axis
        value = _layout_unsigned(values[axis], "shape dimension"; zero_allowed = true)
        value != 0 || throw(
            TensorViewError(
                :dimension_mismatch,
                "tensor shape dimensions must be positive",
            ),
        )
        value
    end
    element_count = UInt64(1)
    for dimension in shape
        element_count =
            _checked_layout_multiply(element_count, dimension, "tensor element count")
    end
    return shape
end

_stride_tuple(values, rank::Int) = _stride_tuple(values, Val(rank))

function _stride_tuple(values, ::Val{Rank}) where {Rank}
    values isa Tuple ||
        values isa AbstractVector ||
        throw(
            TensorViewError(
                :rank_mismatch,
                "strides_elements must be an immutable tuple or vector",
            ),
        )
    length(values) == Rank || throw(
        TensorViewError(:rank_mismatch, "strides_elements length must equal tensor rank"),
    )
    return ntuple(Val(Rank)) do axis
        value = values[axis]
        value isa Integer && !(value isa Bool) || throw(
            TensorViewError(
                :extent_overflow,
                "tensor element strides must be signed-process or unsigned-64 integers",
            ),
        )
        value < 0 && throw(
            TensorViewError(
                :negative_stride,
                "negative tensor element strides are forbidden",
            ),
        )
        value == 0 && throw(
            TensorViewError(
                :zero_stride,
                "zero or broadcast tensor element strides are forbidden",
            ),
        )
        value <= typemax(UInt64) || throw(
            TensorViewError(
                :extent_overflow,
                "tensor element stride exceeds unsigned 64-bit arithmetic",
            ),
        )
        UInt64(value)
    end
end

function _expected_axis_order(strides_elements::NTuple{Rank,UInt64}) where {Rank}
    axes = collect(0:(Rank-1))
    sort!(
        axes;
        lt = (left, right) -> begin
            left_stride = strides_elements[left+1]
            right_stride = strides_elements[right+1]
            left_stride > right_stride || (left_stride == right_stride && left < right)
        end,
    )
    return ntuple(index -> UInt8(axes[index]), Rank)
end

function _validate_layout_bounds_and_nonoverlap(
    shape_dimensions::NTuple{Rank,UInt64},
    strides_elements::NTuple{Rank,UInt64},
    storage_offset_elements::UInt64,
    storage_extent_elements::UInt64,
) where {Rank}
    maximum_address = storage_offset_elements
    for axis = 1:Rank
        reach = _checked_layout_multiply(
            shape_dimensions[axis] - UInt64(1),
            strides_elements[axis],
            "tensor maximum address",
        )
        maximum_address =
            _checked_layout_add(maximum_address, reach, "tensor maximum address")
    end
    maximum_address < storage_extent_elements || throw(
        TensorViewError(
            :out_of_bounds,
            "tensor maximum address must be inside storage_extent_elements",
        ),
    )

    varying_axes = [axis for axis = 1:Rank if shape_dimensions[axis] > UInt64(1)]
    sort!(varying_axes; by = axis -> (strides_elements[axis], axis))
    covered_span = UInt64(1)
    for axis in varying_axes
        strides_elements[axis] >= covered_span || throw(
            TensorViewError(
                :overlapping_elements,
                "tensor descriptor fails the deterministic nonoverlap proof",
            ),
        )
        reach = _checked_layout_multiply(
            shape_dimensions[axis] - UInt64(1),
            strides_elements[axis],
            "tensor covered span",
        )
        covered_span = _checked_layout_add(covered_span, reach, "tensor covered span")
    end
    final_span =
        _checked_layout_add(storage_offset_elements, covered_span, "tensor covered span")
    final_span <= storage_extent_elements || throw(
        TensorViewError(
            :out_of_bounds,
            "tensor covered span must be inside storage_extent_elements",
        ),
    )
    return nothing
end
