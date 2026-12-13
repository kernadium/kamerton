"""Authenticated identity of one canonical engine-parameter checkpoint."""
struct EngineStateArtifact
    byte_count::UInt64
    sha256::String
    parameter_generation_id::ParameterGenerationId

    function EngineStateArtifact(; byte_count, sha256, parameter_generation_id)
        byte_count isa Integer &&
        !(byte_count isa Bool) &&
        0 <= byte_count <= typemax(UInt64) || throw(
            EngineError(
                :invalid_state_artifact,
                "engine-state byte_count must be an unsigned 64-bit integer",
            ),
        )
        sha256 isa AbstractString && occursin(r"^[0-9a-f]{64}\z", sha256) || throw(
            EngineError(
                :invalid_state_artifact,
                "engine-state sha256 must be lowercase hexadecimal SHA-256",
            ),
        )
        parameter_generation_id isa ParameterGenerationId || throw(
            EngineError(
                :invalid_state_artifact,
                "engine-state parameter generation identity has the wrong type",
            ),
        )
        new(UInt64(byte_count), String(sha256), parameter_generation_id)
    end
end

"""Complete in-memory TensorPack state projection and its authenticated identity."""
struct EngineStateDump
    bytes::Vector{UInt8}
    artifact::EngineStateArtifact

    function EngineStateDump(
        bytes::Vector{UInt8},
        artifact::EngineStateArtifact,
        ::Val{:owned},
    )
        UInt64(length(bytes)) == artifact.byte_count || throw(
            EngineError(
                :invalid_state_artifact,
                "engine-state bytes disagree with their artifact extent",
            ),
        )
        hash_tensor_pack(bytes) == artifact.sha256 || throw(
            EngineError(
                :invalid_state_artifact,
                "engine-state bytes disagree with their artifact digest",
            ),
        )
        new(bytes, artifact)
    end
end

function _require_engine_parameter_inventory(engine::InitializedEngine)
    return _require_graph_parameter_inventory(
        engine.model_configuration,
        engine.parameter_registry,
    )
end

function _require_graph_parameter_inventory(
    model::ModelConfiguration,
    parameters::AbstractParameterRegistry,
)
    _same_model_configuration(parameter_registry_model(parameters), model) || throw(
        EngineError(
            :parameter_inventory_mismatch,
            "engine parameters disagree with the engine model configuration",
        ),
    )
    plan = plan_parameter_shapes(model)
    length(parameters) == length(plan) || throw(
        EngineError(
            :parameter_inventory_mismatch,
            "engine parameter count disagrees with the configuration-owned plan",
        ),
    )
    for parameter_index in eachindex(plan)
        _same_parameter_descriptor(
            parameter_registry_descriptor(parameters[parameter_index]),
            plan[parameter_index],
        ) || throw(
            EngineError(
                :parameter_inventory_mismatch,
                "engine parameter name, order, or shape disagrees with its plan",
            ),
        )
    end
    return plan
end

function _engine_state_resource_budget(plan)
    maximum_file_byte_count = big(32)
    maximum_payload_byte_count = big(0)
    for descriptor in plan
        payload_byte_count = big(descriptor.shape.checked_element_count) * 4
        maximum_payload_byte_count += payload_byte_count
        maximum_file_byte_count +=
            32 +
            8 * length(descriptor.shape.dimensions) +
            ncodeunits(descriptor.name.canonical_name) +
            63 +
            payload_byte_count
    end
    maximum_file_byte_count <= typemax(UInt64) &&
    maximum_payload_byte_count <= typemax(UInt64) || throw(
        EngineError(
            :state_resource_overflow,
            "engine-state resource budget overflows unsigned 64-bit arithmetic",
        ),
    )
    return TensorPackResourceBudget(
        maximum_file_byte_count = UInt64(maximum_file_byte_count),
        maximum_tensor_count = UInt64(length(plan)),
        maximum_total_payload_byte_count = UInt64(maximum_payload_byte_count),
    )
end

function _engine_state_records(parameters::ParameterRegistry)
    return Tuple(
        TensorRecord(
            name = entry.descriptor.name.canonical_name,
            dtype = FP32,
            shape = entry.descriptor.shape.dimensions,
            payload = codeunits(entry.value_storage),
        ) for entry in parameters
    )
end

"""
    dump_state(engine)

Project the complete engine-owned parameter registry into canonical TensorPack bytes.
"""
function dump_state(engine::InitializedEngine)
    return lock(engine.operation_lock) do
        _dump_state_locked(engine)
    end
end

function _dump_state_locked(engine::InitializedEngine)
    plan = _require_engine_parameter_inventory(engine)
    _engine_state_resource_budget(plan)
    bytes = write_tensor_pack(_engine_state_records(engine.parameter_registry))
    artifact = EngineStateArtifact(
        byte_count = length(bytes),
        sha256 = hash_tensor_pack(bytes),
        parameter_generation_id = engine.parameter_registry.parameter_generation_id,
    )
    return EngineStateDump(bytes, artifact, Val(:owned))
end

dump_state(::Any) = throw(
    EngineError(
        :invalid_engine_owner,
        "engine-state dump requires one exact InitializedEngine",
    ),
)

function _registry_from_state_records(
    model_configuration::ModelConfiguration,
    records::Tuple,
    parameter_generation_id::Union{Nothing,ParameterGenerationId},
)
    plan = plan_parameter_shapes(model_configuration)
    length(records) == length(plan) || throw(
        EngineError(
            :parameter_inventory_mismatch,
            "engine-state parameter count disagrees with the configuration-owned plan",
        ),
    )
    records_by_name = Dict(record.name => record for record in records)
    length(records_by_name) == length(records) || throw(
        EngineError(
            :parameter_inventory_mismatch,
            "engine-state contains duplicate parameter names",
        ),
    )
    entries = ParameterRegistryEntry[]
    sizehint!(entries, length(plan))
    for descriptor in plan
        record = pop!(records_by_name, descriptor.name.canonical_name, nothing)
        record isa TensorRecord &&
        record.dtype === FP32 &&
        record.shape == descriptor.shape.dimensions || throw(
            EngineError(
                :parameter_inventory_mismatch,
                "engine-state name, shape, or dtype disagrees with its parameter plan",
            ),
        )
        push!(
            entries,
            ParameterRegistryEntry(descriptor, record.payload_storage, Val(:owned)),
        )
    end
    isempty(records_by_name) || throw(
        EngineError(
            :parameter_inventory_mismatch,
            "engine-state contains an unexpected parameter",
        ),
    )
    owned_entries = Tuple(entries)
    # Only a graph-only bare import may derive generation from bytes. Authenticated
    # checkpoints continue passing their separately persisted generation unchanged.
    generation =
        parameter_generation_id === nothing ? _parameter_generation_id(owned_entries) :
        parameter_generation_id
    return ParameterRegistry(model_configuration, owned_entries, generation, Val(:owned))
end

"""
    load_state!(engine, bytes, artifact)

Authenticate and atomically adopt one complete parameter registry. Success invalidates every
outstanding forward authority; refusal leaves the live engine unchanged.
"""
function load_state!(
    engine::InitializedEngine,
    bytes::AbstractVector{UInt8},
    artifact::EngineStateArtifact,
)
    return lock(engine.operation_lock) do
        _load_state_locked!(engine, bytes, artifact)
    end
end

function _load_state_locked!(
    engine::InitializedEngine,
    bytes::AbstractVector{UInt8},
    artifact::EngineStateArtifact,
)
    candidate = _load_parameter_registry(engine.model_configuration, bytes, artifact)

    current_cache = engine.activation_cache
    current_cache === nothing || _invalidate_forward_authority!(current_cache.authority)
    engine.parameter_registry = candidate
    engine.activation_cache = nothing
    engine.forward_state = nothing
    return nothing
end

"""Authenticate checkpoint bytes and retain their independently persisted semantic generation."""
function _load_parameter_registry(
    model_configuration::ModelConfiguration,
    bytes::AbstractVector{UInt8},
    artifact::EngineStateArtifact,
)
    UInt64(length(bytes)) == artifact.byte_count || throw(
        EngineError(
            :state_byte_count_mismatch,
            "engine-state bytes do not have the artifact-declared extent",
        ),
    )
    plan = plan_parameter_shapes(model_configuration)
    records = read_tensor_pack(
        bytes;
        expected_sha256 = artifact.sha256,
        resource_budget = _engine_state_resource_budget(plan),
    )
    return _registry_from_state_records(
        model_configuration,
        records,
        artifact.parameter_generation_id,
    )
end

function load_state!(::Any, ::Any, ::Any)
    throw(
        EngineError(
            :invalid_state_load,
            "engine-state load requires an engine, exact bytes, and an EngineStateArtifact",
        ),
    )
end
