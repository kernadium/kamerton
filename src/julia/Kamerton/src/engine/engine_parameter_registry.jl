
"""One canonical descriptor and its immutable little-endian fp32 payload."""
struct ParameterRegistryEntry <: AbstractParameterRegistryEntry
    descriptor::ParameterShapeDescriptor
    value_storage::String

    function ParameterRegistryEntry(
        descriptor::ParameterShapeDescriptor,
        value_storage::String,
        ::Val{:owned},
    )
        expected_bytes = descriptor.shape.checked_element_count * _FP32_STORAGE_BYTE_COUNT
        UInt64(ncodeunits(value_storage)) == expected_bytes || throw(
            ParameterRegistryError(
                "parameter storage extent does not match its configuration-owned descriptor",
            ),
        )
        _storage_is_finite(value_storage) || throw(
            ParameterRegistryError(
                "privately captured parameter contains a nonfinite fp32 value",
            ),
        )
        new(descriptor, value_storage)
    end
end

"""Complete engine-owned GRAPH-001 parameters in configuration order."""
struct ParameterRegistry <: AbstractParameterRegistry{ParameterRegistryEntry}
    model_configuration::ModelConfiguration
    entries::Tuple{Vararg{ParameterRegistryEntry}}
    parameter_generation_id::ParameterGenerationId

    function ParameterRegistry(
        model_configuration::ModelConfiguration,
        entries::Tuple,
        parameter_generation_id::ParameterGenerationId,
        ::Val{:owned},
    )
        plan = plan_parameter_shapes(model_configuration)
        length(entries) == length(plan) || throw(
            ParameterRegistryError(
                "parameter entry count does not match the configuration-owned plan",
            ),
        )
        for index in eachindex(plan)
            entry = entries[index]
            entry isa ParameterRegistryEntry || throw(
                ParameterRegistryError("parameter registry contains a noncanonical entry"),
            )
            _same_parameter_descriptor(entry.descriptor, plan[index]) || throw(
                ParameterRegistryError(
                    "parameter entry order does not match the configuration-owned plan",
                ),
            )
        end
        new(model_configuration, entries, parameter_generation_id)
    end
end

Base.IndexStyle(::Type{ParameterRegistry}) = IndexLinear()
Base.size(registry::ParameterRegistry) = (length(registry.entries),)
Base.length(registry::ParameterRegistry) = length(registry.entries)
Base.getindex(registry::ParameterRegistry, index::Int) = registry.entries[index]

Base.getindex(registry::ParameterRegistry, name::ParameterName) =
    _registry_entry_by_name(registry.entries, name.canonical_name)

Base.getindex(registry::ParameterRegistry, name::AbstractString) =
    registry[ParameterName(name)]

parameter_registry_descriptor(entry::ParameterRegistryEntry) = entry.descriptor
parameter_registry_generation(registry::ParameterRegistry) =
    registry.parameter_generation_id
parameter_registry_storage(entry::ParameterRegistryEntry) = entry.value_storage
parameter_registry_model(registry::ParameterRegistry) = registry.model_configuration

# Borrowed adapters are serial unless they explicitly promise concurrent copy-on-read access.
_parameter_registry_supports_concurrent_reads(::AbstractParameterRegistry) = false
_parameter_registry_supports_concurrent_reads(::ParameterRegistry) = true

"""Return a fresh fp32 copy; mutation cannot affect the registry-owned payload."""
parameter_values(entry::ParameterRegistryEntry) = _float32_values(entry.value_storage)

parameter_values(registry::ParameterRegistry, name) = parameter_values(registry[name])

function _materialize_float32_storage(
    producer,
    element_count::Int,
    byte_count::Int,
    role::String,
)
    storage = Vector{UInt8}(undef, byte_count)
    for index = 1:element_count
        value = producer(index)
        value isa Float32 || throw(
            ParameterRegistryError("$role value provider must return exact fp32 values"),
        )
        isfinite(value) || throw(
            ParameterRegistryError("$role value provider returned a nonfinite fp32 value"),
        )
        _write_float32!(storage, index, value)
    end
    return String(storage)
end

function _parameter_storage(
    model_configuration::ModelConfiguration,
    descriptor::ParameterShapeDescriptor,
    value_provider,
)
    element_count, byte_count = _admit_float32_storage_extent(
        descriptor.shape.checked_element_count,
        "initial parameter tensor $(descriptor.name.canonical_name)",
    )
    return _materialize_float32_storage(element_count, byte_count, "parameter") do index
        value_provider(model_configuration, descriptor, UInt64(index - 1))
    end
end

function _parameter_generation_id(entries)
    digest = SHA.SHA2_256_CTX()
    for entry in entries
        SHA.update!(digest, codeunits(entry.descriptor.name.canonical_name))
        SHA.update!(digest, (UInt8(0),))
        dimensions = join(string.(entry.descriptor.shape.dimensions), ',')
        SHA.update!(digest, codeunits(dimensions::String))
        SHA.update!(digest, (UInt8(0),))
        SHA.update!(digest, codeunits(entry.value_storage))
    end
    return ParameterGenerationId(bytes2hex(SHA.digest!(digest)))
end

function _initialize_parameters(model_configuration::ModelConfiguration, value_provider)
    plan = plan_parameter_shapes(model_configuration)
    for descriptor in plan
        _admit_float32_storage_extent(
            descriptor.shape.checked_element_count,
            "initial parameter tensor $(descriptor.name.canonical_name)",
        )
    end
    entries = ParameterRegistryEntry[]
    sizehint!(entries, length(plan))
    for descriptor in plan
        storage = _parameter_storage(model_configuration, descriptor, value_provider)
        push!(entries, ParameterRegistryEntry(descriptor, storage, Val(:owned)))
    end
    owned_entries = Tuple(entries)
    generation_id = _parameter_generation_id(owned_entries)
    return ParameterRegistry(model_configuration, owned_entries, generation_id, Val(:owned))
end

"""
The production PRNG-001 provider: each tensor resolves its plan lookup, ownership check,
scale search, and coordinate setup once per matrix rather than per weight, producing
identical TensorPack bytes.
"""
struct _ProductionParameterValues
    parameter_seed::UInt64
end

# The per-tensor provider's concrete type differs by parameter kind; this one dynamic dispatch
# per tensor lets the element loop specialize on it.
_parameter_storage(
    model_configuration::ModelConfiguration,
    descriptor::ParameterShapeDescriptor,
    production::_ProductionParameterValues,
) = _parameter_storage(
    model_configuration,
    descriptor,
    _parameter_tensor_values(model_configuration, production.parameter_seed, descriptor),
)

"""Atomically materialize one complete production PRNG-001 parameter generation."""
function initialize_parameters(
    model_configuration::ModelConfiguration,
    initialization_input::AuthenticatedInitializationInput,
)
    seed = _initialization_seed(initialization_input)
    return _initialize_parameters(model_configuration, _ProductionParameterValues(seed))
end

initialize_parameters(::Any, ::Any) = throw(
    ParameterRegistryError("parameter initialization requires an exact ModelConfiguration"),
)
