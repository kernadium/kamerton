"""A lowercase SHA-256 identity for one complete parameter generation."""
struct ParameterGenerationId
    value::String

    function ParameterGenerationId(value::AbstractString)
        identity = String(value)::String
        occursin(r"^[0-9a-f]{64}\z", identity) || throw(
            ParameterRegistryError(
                "parameter generation identity must be lowercase SHA-256",
            ),
        )
        new(identity)
    end
end

ParameterGenerationId(::Any) =
    throw(ParameterRegistryError("parameter generation identity must be an exact string"))

abstract type AbstractParameterRegistryEntry end
abstract type AbstractParameterRegistry{Entry} <: AbstractVector{Entry} end

# Read-only ports. Implementations retain their own storage, validation and copy algorithms.
function parameter_values end
function parameter_registry_descriptor end
function parameter_registry_generation end
function parameter_registry_storage end
function parameter_registry_model end

"""Whether concurrent tasks can read parameter entries and obtain private values."""
function _parameter_registry_supports_concurrent_reads end
