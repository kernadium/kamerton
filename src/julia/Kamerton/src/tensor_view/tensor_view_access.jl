Base.size(view::TensorView{<:Any,Rank}) where {Rank} =
    ntuple(axis -> Int(view.shape_dimensions[axis]), Rank)
Base.axes(view::TensorView{<:Any,Rank}) where {Rank} =
    ntuple(axis -> Base.OneTo(Int(view.shape_dimensions[axis])), Rank)
Base.IndexStyle(::Type{<:TensorView}) = IndexCartesian()
Base.strides(view::TensorView{<:Any,Rank}) where {Rank} =
    ntuple(axis -> Int(view.strides_elements[axis]), Rank)
Base.stride(view::TensorView, axis::Integer) = strides(view)[axis]

function _require_tensor_view_storage_current(view::TensorView)
    storage_extent_elements(view.storage_identity) == view.storage_extent_elements || throw(
        TensorViewError(
            :storage_extent_mismatch,
            "tensor storage extent changed after TensorView admission",
        ),
    )
    return nothing
end

function _tensor_address(
    view::TensorView{<:Any,Rank},
    indices::NTuple{Rank,Int},
) where {Rank}
    address = view.storage_offset_elements
    for axis = 1:Rank
        index = indices[axis]
        1 <= index <= view.shape_dimensions[axis] || throw(BoundsError(view, indices))
        reach = _checked_layout_multiply(
            UInt64(index - 1),
            view.strides_elements[axis],
            "tensor logical address",
        )
        address = _checked_layout_add(address, reach, "tensor logical address")
    end
    return Int(address) + 1
end

function Base.getindex(
    view::TensorView{Element,Rank},
    indices::Vararg{Int,Rank},
) where {Element,Rank}
    _require_tensor_view_storage_current(view)
    storage_index = _tensor_address(view, indices)
    return read_storage_element(view.storage_identity, storage_index)::Element
end

function Base.getindex(
    view::TensorView{Element,Rank},
    index::CartesianIndex{Rank},
) where {Element,Rank}
    return getindex(view, Tuple(index)...)
end

function Base.mightalias(left::TensorView, right::TensorView)
    _require_tensor_view_storage_current(left)
    _require_tensor_view_storage_current(right)
    return isequal(left.storage_identity, right.storage_identity)
end

function _write_tensor_value!(
    view::TensorView{Element,Rank},
    value::Element,
    indices::Vararg{Int,Rank},
) where {Element,Rank}
    _require_tensor_view_storage_current(view)
    storage_index = _tensor_address(view, indices)
    write_storage_element!(view.storage_identity, value, storage_index)
    return nothing
end

# Internal operation boundaries authenticate extent and storage lifetime before
# these accesses. Public getindex remains checked, including backend identities.
function _read_prevalidated_tensor_element(
    view::TensorView{Storage,Rank,Identity},
    indices::Vararg{Int,Rank},
) where {
    Storage,
    Rank,
    Identity<:Union{ArrayTensorStorageIdentity,OwnedMemoryTensorStorageIdentity},
}
    address = Int(view.storage_offset_elements) + 1
    for axis = 1:Rank
        address += (indices[axis] - 1) * Int(view.strides_elements[axis])
    end
    return @inbounds view.storage_identity.storage[address]
end

_read_prevalidated_tensor_element(view::TensorView, indices::Int...) = view[indices...]

function _write_prevalidated_owned_tensor_element!(
    view::TensorView{Storage,Rank,<:OwnedMemoryTensorStorageIdentity},
    value::Storage,
    indices::Vararg{Int,Rank},
) where {Storage,Rank}
    address = Int(view.storage_offset_elements) + 1
    for axis = 1:Rank
        address += (indices[axis] - 1) * Int(view.strides_elements[axis])
    end
    @inbounds view.storage_identity.storage[address] = value
    return nothing
end

_write_prevalidated_owned_tensor_element!(view::TensorView, value, indices::Int...) =
    _write_tensor_value!(view, value, indices...)

"""Type-stable rightmost-axis-first traversal, preserving NUMERICS-001 row-major order."""
_tensor_row_major_indices(view::TensorView) = (
    CartesianIndex(reverse(Tuple(index))) for
    index in CartesianIndices(reverse(size(view)))
)
