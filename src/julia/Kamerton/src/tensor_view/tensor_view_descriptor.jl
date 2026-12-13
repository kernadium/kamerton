"""An immutable, validated nine-field LAYOUT-001 tensor descriptor and storage handle."""
struct TensorView{Element,Rank,StorageIdentity<:AbstractTensorStorageIdentity{Element}} <:
       AbstractArray{Element,Rank}
    rank::UInt8
    shape_dimensions::NTuple{Rank,UInt64}
    strides_elements::NTuple{Rank,UInt64}
    storage_offset_elements::UInt64
    storage_extent_elements::UInt64
    storage_identity::StorageIdentity
    axis_order::NTuple{Rank,UInt8}
    transform::NormalizedLayoutTransform{Rank}
    element_dtype::TensorDType

    function TensorView(
        rank,
        shape_dimensions,
        strides_elements,
        storage_offset_elements,
        declared_storage_extent_elements,
        storage_identity::StorageIdentity,
        axis_order,
        transform::NormalizedLayoutTransform{Rank},
        element_dtype,
    ) where {Element,Rank,StorageIdentity<:AbstractTensorStorageIdentity{Element}}
        checked_rank = _layout_rank(rank)
        checked_rank == Rank ||
            throw(TensorViewError(:rank_mismatch, "transform rank must equal tensor rank"))
        shape = _shape_tuple(shape_dimensions, Val(Rank))
        strides = _stride_tuple(strides_elements, Val(Rank))
        storage_offset_elements isa Integer &&
            storage_offset_elements < 0 &&
            throw(
                TensorViewError(
                    :out_of_bounds,
                    "storage_offset_elements cannot be negative",
                ),
            )
        offset = _layout_unsigned(
            storage_offset_elements,
            "storage_offset_elements";
            zero_allowed = true,
        )
        extent = _layout_unsigned(
            declared_storage_extent_elements,
            "storage_extent_elements";
            zero_allowed = true,
        )
        extent != 0 || throw(
            TensorViewError(
                :storage_extent_mismatch,
                "storage_extent_elements must be positive",
            ),
        )
        extent == storage_extent_elements(storage_identity) || throw(
            TensorViewError(
                :storage_extent_mismatch,
                "storage extent must name the exact retained allocation",
            ),
        )
        axes = _layout_axis_tuple(axis_order, Val(Rank), "axis_order")
        axes == _expected_axis_order(strides) || throw(
            TensorViewError(
                :axis_order_mismatch,
                "axis_order must match deterministic slowest-to-fastest stride order",
            ),
        )
        element_dtype isa TensorDType || throw(
            TensorViewError(
                :unsupported_view_or_dtype,
                "element_dtype must be a closed TensorDType",
            ),
        )
        element_dtype == storage_element_dtype(storage_identity) || throw(
            TensorViewError(
                :unsupported_view_or_dtype,
                "element_dtype must exactly match retained storage",
            ),
        )
        _validate_layout_bounds_and_nonoverlap(shape, strides, offset, extent)
        return new{Element,Rank,StorageIdentity}(
            UInt8(checked_rank),
            shape,
            strides,
            offset,
            extent,
            storage_identity,
            axes,
            transform,
            element_dtype,
        )
    end
end

function TensorView(
    storage_identity::StorageIdentity;
    rank,
    shape_dimensions,
    strides_elements,
    storage_offset_elements,
    storage_extent_elements,
    axis_order,
    transform,
    element_dtype,
) where {Element,StorageIdentity<:AbstractTensorStorageIdentity{Element}}
    return TensorView(
        rank,
        shape_dimensions,
        strides_elements,
        storage_offset_elements,
        storage_extent_elements,
        storage_identity,
        axis_order,
        transform,
        element_dtype,
    )
end

function TensorView(
    storage::Storage;
    rank,
    shape_dimensions,
    strides_elements,
    storage_offset_elements,
    storage_extent_elements,
    axis_order,
    transform,
    element_dtype,
) where {Element,Storage<:Array{Element}}
    return TensorView(
        _array_storage_identity(storage);
        rank = rank,
        shape_dimensions = shape_dimensions,
        strides_elements = strides_elements,
        storage_offset_elements = storage_offset_elements,
        storage_extent_elements = storage_extent_elements,
        axis_order = axis_order,
        transform = transform,
        element_dtype = element_dtype,
    )
end
