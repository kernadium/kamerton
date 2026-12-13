function _tensor_view_is_contiguous_zero_offset(
    view,
    canonical,
    identity_axis_order,
    identity_transform,
)
    return view.storage_offset_elements == 0 &&
           canonical &&
           identity_axis_order &&
           identity_transform
end

function _canonical_row_major_strides(shape_dimensions::NTuple{Rank,UInt64}) where {Rank}
    strides_elements = Vector{UInt64}(undef, Rank)
    next_stride = UInt64(1)
    for axis = Rank:-1:1
        strides_elements[axis] = next_stride
        next_stride = _checked_layout_multiply(
            next_stride,
            shape_dimensions[axis],
            "canonical row-major stride",
        )
    end
    return ntuple(axis -> strides_elements[axis], Rank)
end

function tensor_view_class(view::TensorView{<:Any,Rank}) where {Rank}
    canonical = view.strides_elements == _canonical_row_major_strides(view.shape_dimensions)
    identity_axis_order = view.axis_order == ntuple(axis -> UInt8(axis - 1), Rank)
    identity_transform = _is_identity(view.transform)
    if _tensor_view_is_contiguous_zero_offset(
        view,
        canonical,
        identity_axis_order,
        identity_transform,
    )
        return :contiguous_zero_offset_row_major
    elseif view.storage_offset_elements == 0 &&
           (!identity_axis_order || _has_nonidentity_permutation(view.transform))
        return :transposed_or_permuted_zero_offset
    elseif view.storage_offset_elements != 0 && canonical && identity_transform
        return :offset_contiguous
    end
    return :strided_noncontiguous
end
