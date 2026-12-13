# Shared authenticated value/initialization fixtures; no backend numerical execution.

function engine_tensor_view(
    values::Vector{Element},
    shape_dimensions::NTuple{Rank,UInt64};
    strides_elements = Kamerton._canonical_row_major_strides(shape_dimensions),
    storage_offset_elements = UInt64(0),
) where {Element,Rank}
    return TensorView(
        values;
        rank = Rank,
        shape_dimensions = shape_dimensions,
        strides_elements = strides_elements,
        storage_offset_elements = storage_offset_elements,
        storage_extent_elements = length(values),
        axis_order = Kamerton._expected_axis_order(strides_elements),
        transform = NormalizedLayoutTransform(
            ntuple(axis -> UInt8(axis - 1), Rank),
            ntuple(_ -> UInt64(1), Rank),
        ),
        element_dtype = Kamerton._storage_element_dtype(Element),
    )
end

function engine_model(; output_bias = true, output_width = 2)
    return ModelConfiguration(
        input_width = 2,
        model_width = 2,
        intermediate_width = 3,
        block_count = 1,
        output_width = output_width,
        output_bias = output_bias,
        rms_epsilon = 1.0e-6,
    )
end
