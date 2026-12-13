function _configuration_block_descriptor_index(block, offset)
    return block === nothing ? 0 : offset + 4 * Int(block)
end

function _require_configuration_descriptor_owner(model_configuration, descriptor, index)
    plan = plan_parameter_shapes(model_configuration)
    1 <= index <= length(plan) || throw(
        RandomInputError("descriptor is not owned by the supplied model configuration"),
    )
    expected = plan[index]
    expected.name.canonical_name == descriptor.name.canonical_name &&
    expected.shape.dimensions == descriptor.shape.dimensions &&
    expected.kind === descriptor.kind &&
    expected.graph_role === descriptor.graph_role &&
    expected.block_ordinal == descriptor.block_ordinal || throw(
        RandomInputError("descriptor is not owned by the supplied model configuration"),
    )
    return nothing
end

function _configuration_descriptor_index(
    model_configuration::ModelConfiguration,
    descriptor::ParameterShapeDescriptor,
)
    role = descriptor.graph_role
    block = descriptor.block_ordinal
    index = if role === :input_projection_weight
        1
    elseif role === :block_normalization_scale
        _configuration_block_descriptor_index(block, 2)
    elseif role === :block_up_projection_weight
        _configuration_block_descriptor_index(block, 3)
    elseif role === :block_gate_projection_weight
        _configuration_block_descriptor_index(block, 4)
    elseif role === :block_down_projection_weight
        _configuration_block_descriptor_index(block, 5)
    elseif role === :final_normalization_scale
        2 + 4 * Int(model_configuration.block_count)
    elseif role === :output_projection_weight
        3 + 4 * Int(model_configuration.block_count)
    elseif role === :output_projection_bias
        4 + 4 * Int(model_configuration.block_count)
    else
        0
    end
    _require_configuration_descriptor_owner(model_configuration, descriptor, index)
    return index
end

"""Return the frozen random-matrix ordinal for a configuration-owned descriptor."""
function parameter_matrix_ordinal(
    model_configuration::ModelConfiguration,
    descriptor::ParameterShapeDescriptor,
)
    _configuration_descriptor_index(model_configuration, descriptor)
    role = descriptor.graph_role
    role === :input_projection_weight && return UInt64(0)
    role === :output_projection_weight &&
        return UInt64(1) + UInt64(3) * model_configuration.block_count
    block = descriptor.block_ordinal
    block === nothing &&
        throw(RandomInputError("descriptor is not a random GRAPH-001 matrix"))
    role_offset =
        role === :block_up_projection_weight ? UInt64(1) :
        role === :block_gate_projection_weight ? UInt64(2) :
        role === :block_down_projection_weight ? UInt64(3) :
        throw(RandomInputError("descriptor is not a random GRAPH-001 matrix"))
    return role_offset + UInt64(3) * block
end

function parameter_matrix_ordinal(::Any, ::Any)
    throw(
        RandomInputError(
            "parameter_matrix_ordinal requires exact model and descriptor values",
        ),
    )
end

"""Resolve the frozen H_FANIN plus down-only D1 binary32 scale."""
function parameter_initialization_scale(
    model_configuration::ModelConfiguration,
    descriptor::ParameterShapeDescriptor,
)
    parameter_matrix_ordinal(model_configuration, descriptor)
    role = descriptor.graph_role
    fan_in =
        role === :input_projection_weight ? model_configuration.input_width :
        role in (
            :block_up_projection_weight,
            :block_gate_projection_weight,
            :output_projection_weight,
        ) ? model_configuration.model_width : model_configuration.intermediate_width
    base_scale = inverse_square_root32(fan_in)
    role === :block_down_projection_weight || return base_scale
    depth_scale = inverse_square_root32(model_configuration.block_count)
    return multiply_positive_normal32(base_scale, depth_scale)
end

parameter_initialization_scale(::Any, ::Any) = throw(
    RandomInputError(
        "parameter_initialization_scale requires exact model and descriptor values",
    ),
)

"""Materialize one zero-based row-major parameter element without partial tensor state."""
function parameter_initialization_value(
    model_configuration::ModelConfiguration,
    initialization_input::AuthenticatedInitializationInput,
    descriptor::ParameterShapeDescriptor,
    element_index,
)
    return _parameter_initialization_value(
        model_configuration,
        _initialization_seed(initialization_input),
        descriptor,
        element_index,
    )
end

function _parameter_initialization_value(
    model_configuration::ModelConfiguration,
    parameter_seed::UInt64,
    descriptor::ParameterShapeDescriptor,
    element_index,
)
    _configuration_descriptor_index(model_configuration, descriptor)
    maximum = descriptor.shape.checked_element_count - UInt64(1)
    checked_index = _checked_prng_coordinate(element_index, maximum, "element_index")
    if descriptor.kind === :normalization_scale
        return 1.0f0
    elseif descriptor.kind === :bias
        return 0.0f0
    end
    ordinal = parameter_matrix_ordinal(model_configuration, descriptor)
    normal = normal_conversion(
        key = parameter_seed,
        random_matrix_ordinal = ordinal,
        element_index = checked_index,
    )
    return Float32(normal * parameter_initialization_scale(model_configuration, descriptor))
end

"""
One configuration-owned matrix's values: the scaled PRNG-001 normal of each element.

`values(model, descriptor, element_index)` equals `_parameter_initialization_value` for that
element bit for bit; the descriptor ownership check, matrix ordinal, H_FANIN/D1 scale and normal
admission are resolved once per matrix instead of once per element.
"""
struct _MatrixParameterValues
    sampler::_MatrixNormalSampler
    scale::Float32
end

(values::_MatrixParameterValues)(_, _, element_index::UInt64) =
    Float32(values.sampler(element_index) * values.scale)

"""Resolve one configuration-owned descriptor once into its element-value provider."""
function _parameter_tensor_values(
    model_configuration::ModelConfiguration,
    parameter_seed::UInt64,
    descriptor::ParameterShapeDescriptor,
)
    _configuration_descriptor_index(model_configuration, descriptor)
    descriptor.kind === :normalization_scale && return (_, _, _) -> 1.0f0
    descriptor.kind === :bias && return (_, _, _) -> 0.0f0
    sampler = _MatrixNormalSampler(
        key = parameter_seed,
        random_matrix_ordinal = parameter_matrix_ordinal(model_configuration, descriptor),
    )
    scale = parameter_initialization_scale(model_configuration, descriptor)
    return _MatrixParameterValues(sampler, scale)
end

parameter_initialization_value(::Any, ::Any, ::Any, ::Any) = throw(
    RandomInputError(
        "parameter_initialization_value requires exact model, descriptor, and index values",
    ),
)
