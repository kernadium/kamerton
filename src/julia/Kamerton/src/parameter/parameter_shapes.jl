struct TensorShape
    dimensions::Tuple{Vararg{UInt64}}
    checked_element_count::UInt64

    function TensorShape(dimensions::Tuple)
        length(dimensions) <= 8 ||
            throw(ConfigurationError("TensorShape rank must be in [0,8]"))
        checked = UInt64[]
        element_count = UInt64(1)
        for dimension in dimensions
            value = _checked_unsigned(dimension, typemax(UInt64), "TensorShape dimension")
            value > 0 ||
                throw(ConfigurationError("TensorShape dimensions must be positive"))
            element_count =
                _checked_product(element_count, value, "TensorShape element count")
            push!(checked, value)
        end
        new(Tuple(checked), element_count)
    end
end

TensorShape(::Any) =
    throw(ConfigurationError("TensorShape dimensions must be an immutable tuple"))

Base.ndims(shape::TensorShape) = length(shape.dimensions)

struct ParameterName
    canonical_name::String

    function ParameterName(canonical_name::AbstractString)
        name = String(canonical_name)
        _parameter_name_components(name) === nothing && throw(
            ConfigurationError("canonical_name is outside the GRAPH-001 name grammar"),
        )
        new(name)
    end
end

ParameterName(::Any) = throw(ConfigurationError("canonical_name must be an exact string"))

const _FIXED_PARAMETER_NAMES = Set((
    "final_normalization.normalization_scale",
    "input_projection.weight",
    "output_projection.bias",
    "output_projection.weight",
))
const _BLOCK_PARAMETER_PATTERN =
    r"^blocks\.([0-9]{8})\.(down_projection\.weight|gate_projection\.weight|normalization_scale|up_projection\.weight)\z"

function _parameter_name_components(name::String)
    isvalid(name) && isascii(name) || return nothing
    name in _FIXED_PARAMETER_NAMES && return (name, nothing)
    matched = match(_BLOCK_PARAMETER_PATTERN, name)
    matched === nothing && return nothing
    return (
        String(matched.captures[2]::AbstractString),
        parse(UInt64, matched.captures[1]::AbstractString),
    )
end

struct ParameterShapeDescriptor
    name::ParameterName
    shape::TensorShape
    kind::Symbol
    graph_role::Symbol
    block_ordinal::Union{Nothing,UInt64}

    function ParameterShapeDescriptor(name, shape, kind, graph_role, block_ordinal)
        name isa ParameterName ||
            throw(ConfigurationError("descriptor name must be an exact ParameterName"))
        shape isa TensorShape ||
            throw(ConfigurationError("descriptor shape must be an exact TensorShape"))
        kind isa Symbol ||
            throw(ConfigurationError("descriptor kind must be an exact closed symbol"))
        graph_role isa Symbol || throw(
            ConfigurationError("descriptor graph_role must be an exact closed symbol"),
        )
        components = _parameter_name_components(name.canonical_name)
        components === nothing &&
            throw(ConfigurationError("descriptor name is outside GRAPH-001"))
        expected_kind, expected_role, expected_rank =
            _parameter_descriptor_contract(components[1])
        kind === expected_kind && graph_role === expected_role || throw(
            ConfigurationError("descriptor name, kind, and graph_role are inconsistent"),
        )
        name_block_ordinal = components[2]
        checked_block_ordinal =
            _checked_descriptor_block_ordinal(name_block_ordinal, block_ordinal)
        ndims(shape) == expected_rank || throw(
            ConfigurationError("descriptor shape rank is inconsistent with graph_role"),
        )
        new(name, shape, kind, graph_role, checked_block_ordinal)
    end
end

function _parameter_descriptor_contract(name_component::AbstractString)
    name_component == "input_projection.weight" &&
        return (:matrix_weight, :input_projection_weight, 2)
    name_component == "normalization_scale" &&
        return (:normalization_scale, :block_normalization_scale, 1)
    name_component == "up_projection.weight" &&
        return (:matrix_weight, :block_up_projection_weight, 2)
    name_component == "gate_projection.weight" &&
        return (:matrix_weight, :block_gate_projection_weight, 2)
    name_component == "down_projection.weight" &&
        return (:matrix_weight, :block_down_projection_weight, 2)
    name_component == "final_normalization.normalization_scale" &&
        return (:normalization_scale, :final_normalization_scale, 1)
    name_component == "output_projection.weight" &&
        return (:matrix_weight, :output_projection_weight, 2)
    name_component == "output_projection.bias" && return (:bias, :output_projection_bias, 1)
    throw(ConfigurationError("descriptor name component is outside GRAPH-001"))
end

struct ParameterShapePlan <: AbstractVector{ParameterShapeDescriptor}
    model_configuration::ModelConfiguration
end

Base.IndexStyle(::Type{ParameterShapePlan}) = IndexLinear()
Base.size(plan::ParameterShapePlan) = (length(plan),)
Base.length(plan::ParameterShapePlan) =
    Int(4 * plan.model_configuration.block_count + 3 + plan.model_configuration.output_bias)

plan_parameter_shapes(model_configuration::ModelConfiguration) =
    ParameterShapePlan(model_configuration)

plan_parameter_shapes(::Any) = throw(
    ConfigurationError("parameter shape planning requires an exact ModelConfiguration"),
)

function Base.getindex(plan::ParameterShapePlan, index::Int)
    checkbounds(plan, index)
    configuration = plan.model_configuration
    logical_index = index - 1
    logical_index == 0 && return _parameter_descriptor(
        "input_projection.weight",
        (configuration.model_width, configuration.input_width),
        :matrix_weight,
        :input_projection_weight,
        nothing,
    )
    block_region_end = 1 + 4 * configuration.block_count
    if logical_index < block_region_end
        block_ordinal, within_block = divrem(UInt64(logical_index - 1), UInt64(4))
        return _block_parameter_descriptor(configuration, block_ordinal, within_block)
    elseif logical_index == block_region_end
        return _parameter_descriptor(
            "final_normalization.normalization_scale",
            (configuration.model_width,),
            :normalization_scale,
            :final_normalization_scale,
            nothing,
        )
    elseif logical_index == block_region_end + 1
        return _parameter_descriptor(
            "output_projection.weight",
            (configuration.output_width, configuration.model_width),
            :matrix_weight,
            :output_projection_weight,
            nothing,
        )
    end
    return _parameter_descriptor(
        "output_projection.bias",
        (configuration.output_width,),
        :bias,
        :output_projection_bias,
        nothing,
    )
end

function _block_parameter_descriptor(
    configuration::ModelConfiguration,
    block_ordinal::UInt64,
    within_block::UInt64,
)
    prefix = "blocks." * lpad(string(block_ordinal), 8, '0')
    if within_block == 0
        return _parameter_descriptor(
            "$prefix.normalization_scale",
            (configuration.model_width,),
            :normalization_scale,
            :block_normalization_scale,
            block_ordinal,
        )
    elseif within_block == 1
        return _parameter_descriptor(
            "$prefix.up_projection.weight",
            (configuration.intermediate_width, configuration.model_width),
            :matrix_weight,
            :block_up_projection_weight,
            block_ordinal,
        )
    elseif within_block == 2
        return _parameter_descriptor(
            "$prefix.gate_projection.weight",
            (configuration.intermediate_width, configuration.model_width),
            :matrix_weight,
            :block_gate_projection_weight,
            block_ordinal,
        )
    end
    return _parameter_descriptor(
        "$prefix.down_projection.weight",
        (configuration.model_width, configuration.intermediate_width),
        :matrix_weight,
        :block_down_projection_weight,
        block_ordinal,
    )
end

function _parameter_descriptor(name, dimensions, kind, graph_role, block_ordinal)
    return ParameterShapeDescriptor(
        ParameterName(name),
        TensorShape(dimensions),
        kind,
        graph_role,
        block_ordinal,
    )
end

function _checked_descriptor_block_ordinal(name_block_ordinal, block_ordinal)
    checked_block_ordinal = if name_block_ordinal === nothing
        block_ordinal === nothing ||
            throw(ConfigurationError("fixed descriptor block_ordinal must be absent"))
        nothing
    else
        block_ordinal isa Integer &&
        !(block_ordinal isa Bool) &&
        0 <= block_ordinal <= typemax(UInt64) || throw(
            ConfigurationError(
                "block descriptor block_ordinal must be an unsigned 64-bit integer",
            ),
        )
        UInt64(block_ordinal) == name_block_ordinal || throw(
            ConfigurationError(
                "block descriptor block_ordinal must equal its name ordinal",
            ),
        )
        UInt64(block_ordinal)
    end
    return checked_block_ordinal
end
