function _reset_matrix_descriptor(
    model_configuration::ModelConfiguration,
    block_number::UInt64,
    matrix_role::Symbol,
)
    block_start = 2 + 4 * Int(block_number)
    offset =
        matrix_role === :block_up_projection_weight ? 1 :
        matrix_role === :block_gate_projection_weight ? 2 :
        matrix_role === :block_down_projection_weight ? 3 :
        throw(RandomInputError("matrix_role is outside the explicit neuron-reset registry"))
    return plan_parameter_shapes(model_configuration)[block_start+offset]
end

"""Materialize one selected reset-slice value at a checked model coordinate."""
function neuron_reset_value(
    model_configuration::ModelConfiguration,
    initialization::AuthenticatedInitializationInput;
    block_number,
    intermediate_index,
    model_index,
    matrix_role,
    neuron_reset_generation,
)
    seed = _initialization_seed(initialization)
    block = _checked_prng_coordinate(
        block_number,
        model_configuration.block_count - UInt64(1),
        "block_number",
    )
    intermediate = _checked_prng_coordinate(
        intermediate_index,
        model_configuration.intermediate_width - UInt64(1),
        "intermediate_index",
    )
    model = _checked_prng_coordinate(
        model_index,
        model_configuration.model_width - UInt64(1),
        "model_index",
    )
    role =
        matrix_role isa Symbol ? matrix_role :
        matrix_role isa AbstractString && isvalid(matrix_role) ? Symbol(matrix_role) :
        throw(RandomInputError("matrix_role must be an exact closed identifier"))
    descriptor = _reset_matrix_descriptor(model_configuration, block, role)
    ordinal = parameter_matrix_ordinal(model_configuration, descriptor)
    element_index =
        role === :block_down_projection_weight ?
        model * model_configuration.intermediate_width + intermediate :
        intermediate * model_configuration.model_width + model
    normal = _neuron_reset_normal_conversion(
        key = seed,
        neuron_reset_generation = neuron_reset_generation,
        random_matrix_ordinal = ordinal,
        element_index = element_index,
    )
    return Float32(normal * parameter_initialization_scale(model_configuration, descriptor))
end

neuron_reset_value(::Any, ::Any; kwargs...) =
    throw(RandomInputError("neuron_reset_value requires an exact ModelConfiguration"))
