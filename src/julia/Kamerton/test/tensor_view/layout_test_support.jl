const LAYOUT_VIEW_CLASSES = (
    :contiguous_zero_offset_row_major,
    :transposed_or_permuted_zero_offset,
    :offset_contiguous,
    :strided_noncontiguous,
)

function layout_tensor_view(
    logical_values::AbstractMatrix{Element},
    view_class::Symbol,
) where {Element}
    rows, columns = size(logical_values)
    shape_dimensions = (rows, columns)
    if view_class === :contiguous_zero_offset_row_major
        strides_elements = (columns, 1)
        storage_offset_elements = 0
        axis_order = (0, 1)
        transform = NormalizedLayoutTransform((0, 1), (1, 1))
    elseif view_class === :transposed_or_permuted_zero_offset
        strides_elements = (1, rows)
        storage_offset_elements = 0
        axis_order = (1, 0)
        transform = NormalizedLayoutTransform((1, 0), (1, 1))
    elseif view_class === :offset_contiguous
        strides_elements = (columns, 1)
        storage_offset_elements = 1
        axis_order = (0, 1)
        transform = NormalizedLayoutTransform((0, 1), (1, 1))
    elseif view_class === :strided_noncontiguous
        strides_elements = (2 * columns, 2)
        storage_offset_elements = 0
        axis_order = (0, 1)
        transform = NormalizedLayoutTransform((0, 1), (2, 2))
    else
        throw(ArgumentError("unknown test view class"))
    end
    maximum_address =
        storage_offset_elements +
        (rows - 1) * strides_elements[1] +
        (columns - 1) * strides_elements[2]
    storage = fill(first(logical_values), maximum_address + 1)
    for column = 1:columns
        for row = 1:rows
            address =
                storage_offset_elements +
                (row - 1) * strides_elements[1] +
                (column - 1) * strides_elements[2]
            storage[address+1] = logical_values[row, column]
        end
    end
    return TensorView(
        storage;
        rank = 2,
        shape_dimensions = shape_dimensions,
        strides_elements = strides_elements,
        storage_offset_elements = storage_offset_elements,
        storage_extent_elements = length(storage),
        axis_order = axis_order,
        transform = transform,
        element_dtype = Kamerton._storage_element_dtype(Element),
    )
end
