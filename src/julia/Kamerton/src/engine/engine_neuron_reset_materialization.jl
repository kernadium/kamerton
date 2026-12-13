"""One explicit block/intermediate reset generation selection."""
struct NeuronResetSliceAddress
    block_number::Int
    intermediate_index::Int
    neuron_reset_generation::Int

    function NeuronResetSliceAddress(
        block_number,
        intermediate_index,
        neuron_reset_generation,
    )
        values = (block_number, intermediate_index, neuron_reset_generation)
        roles = ("block_number", "intermediate_index", "neuron_reset_generation")
        checked = map(values, roles) do value, role
            value isa Integer &&
            !(value isa Bool) &&
            typemin(Int) <= big(value) <= typemax(Int) ||
                throw(RandomInputError("$role must be an exact engine-sized integer"))
            Int(value)
        end
        new(checked...)
    end
end

"""One complete, immutable, privately materialized three-slice reset candidate."""
struct NeuronResetWeightSlices
    slice_address::NeuronResetSliceAddress
    up_projection_storage::String
    gate_projection_storage::String
    down_projection_storage::String

    function NeuronResetWeightSlices(
        slice_address::NeuronResetSliceAddress,
        up_projection_storage::String,
        gate_projection_storage::String,
        down_projection_storage::String,
        ::Val{:owned},
    )
        byte_count = ncodeunits(up_projection_storage)
        byte_count % 4 == 0 &&
        ncodeunits(gate_projection_storage) == byte_count &&
        ncodeunits(down_projection_storage) == byte_count || throw(
            ParameterRegistryError(
                "neuron-reset candidate must own three equal fp32 slices",
            ),
        )
        all(
            _storage_is_finite,
            (up_projection_storage, gate_projection_storage, down_projection_storage),
        ) || throw(
            ParameterRegistryError(
                "neuron-reset candidate contains a nonfinite fp32 value",
            ),
        )
        new(
            slice_address,
            up_projection_storage,
            gate_projection_storage,
            down_projection_storage,
        )
    end
end

"""Return a fresh copy of the selected up-projection row."""
up_projection_row(candidate::NeuronResetWeightSlices) =
    _float32_values(candidate.up_projection_storage)

"""Return a fresh copy of the selected gate-projection row."""
gate_projection_row(candidate::NeuronResetWeightSlices) =
    _float32_values(candidate.gate_projection_storage)

"""Return a fresh copy of the selected down-projection column."""
down_projection_column(candidate::NeuronResetWeightSlices) =
    _float32_values(candidate.down_projection_storage)

function _validate_reset_slice_address(
    model_configuration::ModelConfiguration,
    slice_address::NeuronResetSliceAddress,
)
    block = _checked_prng_coordinate(
        slice_address.block_number,
        model_configuration.block_count - UInt64(1),
        "block_number",
    )
    intermediate = _checked_prng_coordinate(
        slice_address.intermediate_index,
        model_configuration.intermediate_width - UInt64(1),
        "intermediate_index",
    )
    generation = _checked_prng_coordinate(
        slice_address.neuron_reset_generation,
        _NEURON_RESET_GENERATION_MAXIMUM,
        "neuron_reset_generation";
        minimum = UInt64(1),
    )
    return block, intermediate, generation
end

function _production_reset_value(
    model_configuration,
    initialization,
    block,
    intermediate,
    model_index,
    matrix_role,
    generation,
)
    return neuron_reset_value(
        model_configuration,
        initialization;
        block_number = block,
        intermediate_index = intermediate,
        model_index = model_index,
        matrix_role = matrix_role,
        neuron_reset_generation = generation,
    )
end

function _reset_slice_storage(
    model_configuration::ModelConfiguration,
    block::UInt64,
    intermediate::UInt64,
    generation::UInt64,
    matrix_role::Symbol,
    element_count::Int,
    byte_count::Int,
    value_provider,
)
    return _materialize_float32_storage(element_count, byte_count, "neuron-reset") do index
        value_provider(
            model_configuration,
            block,
            intermediate,
            UInt64(index - 1),
            matrix_role,
            generation,
        )
    end
end

function _materialize_neuron_reset_weight_slices(
    model_configuration::ModelConfiguration,
    slice_address::NeuronResetSliceAddress,
    value_provider,
)
    block, intermediate, generation =
        _validate_reset_slice_address(model_configuration, slice_address)
    element_count, byte_count = _admit_float32_storage_extent(
        model_configuration.model_width,
        "neuron-reset weight slice",
    )
    roles = (
        :block_up_projection_weight,
        :block_gate_projection_weight,
        :block_down_projection_weight,
    )
    storages = map(roles) do role
        _reset_slice_storage(
            model_configuration,
            block,
            intermediate,
            generation,
            role,
            element_count,
            byte_count,
            value_provider,
        )
    end
    return NeuronResetWeightSlices(slice_address, storages..., Val(:owned))
end

"""Atomically materialize all three PRNG-owned reset weight slices."""
materialize_neuron_reset_weight_slices(
    model_configuration::ModelConfiguration,
    initialization::AuthenticatedInitializationInput,
    slice_address::NeuronResetSliceAddress,
) = _materialize_neuron_reset_weight_slices(
    model_configuration,
    slice_address,
    (model, block, intermediate, index, role, generation) -> _production_reset_value(
        model,
        initialization,
        block,
        intermediate,
        index,
        role,
        generation,
    ),
)

materialize_neuron_reset_weight_slices(::Any, ::Any, ::Any) = throw(
    RandomInputError("reset materialization requires exact model and slice-address values"),
)
