@enum EducationalExecutionProfile begin
    FP32_DIAGNOSTIC
    BFLOAT16_CONFORMANCE
end

mutable struct _ForwardAuthority
    consumed::Bool
end

const _AUTHENTICATED_FORWARD_AUTHORITIES = WeakKeyDict{_ForwardAuthority,Nothing}()
const _AUTHENTICATED_FORWARD_AUTHORITIES_LOCK = ReentrantLock()

function _new_forward_authority()
    authority = _ForwardAuthority(false)
    lock(_AUTHENTICATED_FORWARD_AUTHORITIES_LOCK) do
        _AUTHENTICATED_FORWARD_AUTHORITIES[authority] = nothing
    end
    return authority
end

function _require_forward_authority(authority::_ForwardAuthority)
    authenticated = lock(_AUTHENTICATED_FORWARD_AUTHORITIES_LOCK) do
        haskey(_AUTHENTICATED_FORWARD_AUTHORITIES, authority) && !authority.consumed
    end
    authenticated || throw(
        EngineError(
            :stale_or_missing_cache,
            "forward authority is forged, missing, or terminal",
        ),
    )
    return nothing
end

function _consume_forward_authority!(authority::_ForwardAuthority)
    consumed = lock(_AUTHENTICATED_FORWARD_AUTHORITIES_LOCK) do
        if haskey(_AUTHENTICATED_FORWARD_AUTHORITIES, authority) && !authority.consumed
            authority.consumed = true
            true
        else
            false
        end
    end
    consumed || throw(
        EngineError(
            :stale_or_missing_cache,
            "forward authority is forged, missing, or terminal",
        ),
    )
    return nothing
end

function _invalidate_forward_authority!(authority::_ForwardAuthority)
    lock(_AUTHENTICATED_FORWARD_AUTHORITIES_LOCK) do
        authority.consumed = true
    end
    return nothing
end

"""Engine-owned identity and one-use authority for the most recent training forward."""
struct ActivationCache
    parameter_generation_id::ParameterGenerationId
    batch_identity::String
    execution_profile::EducationalExecutionProfile
    integrity_digest::String
    authority::_ForwardAuthority

    function ActivationCache(
        parameter_generation_id::ParameterGenerationId,
        batch_identity::String,
        execution_profile::EducationalExecutionProfile,
        integrity_digest::String,
        authority::_ForwardAuthority,
        ::Val{:owned},
    )
        new(
            parameter_generation_id,
            batch_identity,
            execution_profile,
            integrity_digest,
            authority,
        )
    end
end

"""One complete engine owner: immutable model, current parameter generation, and cache slot."""
mutable struct InitializedEngine
    model_configuration::ModelConfiguration
    parameter_registry::ParameterRegistry
    activation_cache::Union{Nothing,ActivationCache}
    forward_state::Any
    operation_lock::ReentrantLock

    function InitializedEngine(
        model_configuration::ModelConfiguration,
        parameter_registry::ParameterRegistry,
        activation_cache::Union{Nothing,ActivationCache},
        forward_state,
        ::Val{:owned},
    )
        parameter_registry.model_configuration === model_configuration || throw(
            EngineError(
                :parameter_inventory_mismatch,
                "engine parameters do not belong to the supplied model configuration",
            ),
        )
        new(
            model_configuration,
            parameter_registry,
            activation_cache,
            forward_state,
            ReentrantLock(),
        )
    end
end

"""One immutable fp32 parameter gradient in canonical GRAPH-001 order."""
struct GradientRegistryEntry{Gradient<:TensorView{Float32}} <: AbstractGradientRegistryEntry
    descriptor::ParameterShapeDescriptor
    tensor::Gradient
end

function _tensor_view_is_contiguous_full_storage(
    view::TensorView{Float32,Rank,OwnedMemoryTensorStorageIdentity{Float32}},
) where {Rank}
    view.storage_offset_elements == UInt64(0) || return false
    storage_len = UInt64(length(view.storage_identity.storage))
    view.storage_extent_elements == storage_len || return false
    expected = UInt64(1)
    for axis = Rank:-1:1
        view.strides_elements[axis] == expected || return false
        expected *= view.shape_dimensions[axis]
    end
    return expected == storage_len
end

_tensor_view_is_contiguous_full_storage(::TensorView{Float32}) = false

function _require_finite_gradient_tensor(gradient::TensorView{Float32,Rank}) where {Rank}
    finite = true
    if _tensor_view_is_contiguous_full_storage(gradient)
        finite = all(isfinite, gradient.storage_identity.storage)
    else
        for logical_index in CartesianIndices(gradient)
            if !isfinite(gradient[logical_index])
                finite = false
                break
            end
        end
    end
    finite || throw(
        EngineError(
            :nonfinite_gradient,
            "gradient registry contains a nonfinite fp32 value",
        ),
    )
    return nothing
end

"""Complete fp32 gradients bound to their exact source parameter generation."""
struct GradientRegistry <: AbstractGradientRegistry{GradientRegistryEntry}
    entries::Tuple{Vararg{GradientRegistryEntry}}
    source_parameter_generation_id::ParameterGenerationId

    function GradientRegistry(
        parameters::ParameterRegistry,
        gradients_by_name::Dict{String,TensorView},
        ::Val{:owned},
    )
        length(gradients_by_name) == length(parameters) || throw(
            EngineError(
                :gradient_inventory_mismatch,
                "gradient count does not match the source parameter registry",
            ),
        )
        entries = GradientRegistryEntry[]
        sizehint!(entries, length(parameters))
        for parameter in parameters
            name = parameter.descriptor.name.canonical_name
            gradient = pop!(gradients_by_name, name, nothing)
            gradient isa TensorView{Float32} || throw(
                EngineError(
                    :gradient_inventory_mismatch,
                    "gradient dtype, name, or order does not match the parameter registry",
                ),
            )
            gradient.shape_dimensions == parameter.descriptor.shape.dimensions || throw(
                EngineError(
                    :gradient_inventory_mismatch,
                    "gradient shape does not match the parameter registry",
                ),
            )
            _require_tensor_view_storage_current(gradient)
            _require_finite_gradient_tensor(gradient)
            push!(entries, GradientRegistryEntry(parameter.descriptor, gradient))
        end
        isempty(gradients_by_name) || throw(
            EngineError(
                :gradient_inventory_mismatch,
                "gradient registry contains an unexpected name",
            ),
        )
        new(Tuple(entries), parameters.parameter_generation_id)
    end
end

Base.IndexStyle(::Type{GradientRegistry}) = IndexLinear()
Base.size(registry::GradientRegistry) = (length(registry.entries),)
Base.length(registry::GradientRegistry) = length(registry.entries)
Base.getindex(registry::GradientRegistry, index::Int) = registry.entries[index]

function _registry_entry_by_name(entries, canonical_name::AbstractString)
    for entry in entries
        entry.descriptor.name.canonical_name == canonical_name && return entry
    end
    throw(KeyError(String(canonical_name)))
end

Base.getindex(registry::GradientRegistry, name::AbstractString) =
    _registry_entry_by_name(registry.entries, name)

"""Return a fresh row-major fp32 copy of one engine-owned gradient."""
function gradient_values(entry::GradientRegistryEntry)
    values = Vector{Float32}(undef, length(entry.tensor))
    for (value_index, logical_index) in
        enumerate(_row_major_logical_indices(entry.tensor.shape_dimensions))
        values[value_index] = entry.tensor[logical_index...]
    end
    return values
end

gradient_values(registry::GradientRegistry, name) = gradient_values(registry[name])

gradient_registry_descriptor(entry::GradientRegistryEntry) = entry.descriptor
gradient_registry_generation(registry::GradientRegistry) =
    registry.source_parameter_generation_id
gradient_registry_tensor(entry::GradientRegistryEntry) = entry.tensor

Base.@kwdef struct _BlockActivationRecord{Storage}
    block_number::Int
    residual_stream::TensorView{Storage,2}
    normalization_scale::TensorView{Storage,1}
    mean_square::TensorView{Float32,1}
    inverse_root_mean_square::TensorView{Float32,1}
    normalized::TensorView{Storage,2}
    up_projection::TensorView{Storage,2}
    gate_projection::TensorView{Storage,2}
    gated_activation::TensorView{Storage,2}
    next_residual_stream::TensorView{Storage,2}
end

Base.@kwdef struct _FinalNormalizationRecord{Storage}
    residual_stream::TensorView{Storage,2}
    normalization_scale::TensorView{Storage,1}
    mean_square::TensorView{Float32,1}
    inverse_root_mean_square::TensorView{Float32,1}
    normalized::TensorView{Storage,2}
end

Base.@kwdef mutable struct _ForwardState{Storage}
    parameter_generation_id::ParameterGenerationId
    batch_identity::String
    execution_profile::EducationalExecutionProfile
    workload_configuration::WorkloadConfiguration
    compute_input::TensorView{Storage,2}
    input_projection::TensorView{Storage,2}
    blocks::Tuple{Vararg{_BlockActivationRecord{Storage}}}
    final_normalization::_FinalNormalizationRecord{Storage}
    output::TensorView{Storage,2}
    integrity_digest::String
    authority::_ForwardAuthority
end

"""Prediction plus the unforgeable engine-private authority for its matching backward."""
struct GraphForwardResult{Storage,State<:_ForwardState{Storage}}
    output::TensorView{Storage,2}
    _state::State

    function GraphForwardResult(
        output::TensorView{Storage,2},
        state::State,
        ::Val{:owned},
    ) where {Storage,State<:_ForwardState{Storage}}
        output === state.output || throw(
            EngineError(
                :stale_or_missing_cache,
                "graph output does not belong to its retained forward state",
            ),
        )
        new{Storage,State}(output, state)
    end
end

"""Loss, input gradient, and complete parameter gradients from one consumed forward."""
struct GraphBackwardResult{InputGradient<:TensorView}
    loss::TensorView{Float32,0}
    input_gradient::InputGradient
    gradient_registry::GradientRegistry
end
