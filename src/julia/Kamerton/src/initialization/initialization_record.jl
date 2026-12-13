const _INITIALIZATION_CONTRACT_ID = "kamerton:initialization:1.0"

"""Closed ordinary TensorPack reference retained by initialization lineage."""
struct InitializationArtifactReference
    name::String
    path::String
    byte_count::UInt64
    sha256::String

    function InitializationArtifactReference(; name, path, byte_count, sha256)
        name in ("initial_parameters", "initial_optimizer_state_tensorpack") ||
            throw(ConfigurationError("initialization artifact role is unsupported"))
        path isa AbstractString &&
        isvalid(path) &&
        !isempty(path) &&
        !occursin('\0', path) &&
        !startswith(path, '/') &&
        all(part -> !(part in ("", ".", "..")), split(path, '/')) || throw(
            ConfigurationError(
                "initialization artifact path must be canonical and relative",
            ),
        )
        count = _checked_dimension(
            byte_count,
            typemax(UInt64),
            "initialization artifact byte_count",
        )
        sha256 isa AbstractString && occursin(r"^[0-9a-f]{64}\z", sha256) ||
            throw(ConfigurationError("initialization artifact sha256 is malformed"))
        new(String(name), String(path), count, String(sha256))
    end
end

function _initialization_reference_document(reference::InitializationArtifactReference)
    return Dict{String,Any}(
        "name" => reference.name,
        "contract_id" => "kamerton:tensorpack:1.0",
        "media_type" => "application/vnd.kamerton.tensorpack.v1",
        "path" => reference.path,
        "byte_count" => string(reference.byte_count),
        "sha256" => reference.sha256,
    )
end

function _initialization_reference_from_json(value, expected_name)
    document = _closed_object(
        value,
        ("name", "contract_id", "media_type", "path", "byte_count", "sha256"),
        "initialization artifact",
    )
    document["name"] == expected_name &&
    document["contract_id"] == "kamerton:tensorpack:1.0" &&
    document["media_type"] == "application/vnd.kamerton.tensorpack.v1" ||
        throw(ConfigurationError("initialization artifact identity is unsupported"))
    count_text = document["byte_count"]
    count_text isa String && occursin(r"^[1-9][0-9]{0,19}\z", count_text) ||
        throw(ConfigurationError("initialization artifact count is not canonical"))
    count = tryparse(UInt64, count_text)
    count === nothing &&
        throw(ConfigurationError("initialization artifact count overflows uint64"))
    return InitializationArtifactReference(
        name = document["name"],
        path = document["path"],
        byte_count = count,
        sha256 = document["sha256"],
    )
end

"""Authenticated immutable current ordinary initialization lineage, including original bytes."""
struct InitializationRecord
    model_sha256::String
    parameter_seed::UInt64
    parameter_tensorpack::InitializationArtifactReference
    parameter_generation_id::String
    initial_state_tensorpack_or_null::Union{Nothing,InitializationArtifactReference}
    canonical_storage::String
    sha256::String

    function InitializationRecord(storage::String, digest::String, ::Val{:authenticated})
        payload = codeunits(storage)
        _authenticate_configuration(payload, length(payload), digest)
        root = _closed_object(
            _parse_configuration_document(payload),
            (
                "contract_id",
                "model_sha256",
                "parameter_seed",
                "spec_versions",
                "file_format_versions",
                "protocol_versions",
                "initializer_algorithm_id",
                "parameter_tensorpack",
                "parameter_generation_id",
                "initial_state_tensorpack_or_null",
            ),
            "initialization record",
        )
        root["contract_id"] == _INITIALIZATION_CONTRACT_ID &&
        root["initializer_algorithm_id"] ==
        _consumed_versions()["spec_versions"]["initialization"] || throw(
            ConfigurationError("initialization contract or initializer is unsupported"),
        )
        _require_record_versions(root, _INITIALIZATION_VERSION_KEYS)
        model_digest = root["model_sha256"]
        generation = root["parameter_generation_id"]
        all(
            value -> value isa String && occursin(r"^[0-9a-f]{64}\z", value),
            (model_digest, generation),
        ) || throw(ConfigurationError("initialization model or generation is malformed"))
        seed = _parse_parameter_seed(root["parameter_seed"])
        parameters = _initialization_reference_from_json(
            root["parameter_tensorpack"],
            "initial_parameters",
        )
        state = root["initial_state_tensorpack_or_null"]
        state =
            state === nothing ? nothing :
            _initialization_reference_from_json(state, "initial_optimizer_state_tensorpack")
        new(model_digest, seed, parameters, generation, state, storage, digest)
    end
end

function decode_initialization_record(
    payload::AbstractVector{UInt8};
    expected_byte_count,
    expected_sha256,
)
    storage = String(Vector{UInt8}(payload))
    _authenticate_configuration(codeunits(storage), expected_byte_count, expected_sha256)
    return InitializationRecord(storage, String(expected_sha256), Val(:authenticated))
end

function encode_initialization_record(record::InitializationRecord)
    payload = Vector{UInt8}(codeunits(record.canonical_storage))
    _authenticate_configuration(payload, length(payload), record.sha256)
    return payload
end

initialization_record_sha256(payload::AbstractVector{UInt8}) = bytes2hex(sha256(payload))

function initialization_record(
    configuration::ConfigurationRecord,
    input::AuthenticatedInitializationInput,
    parameter_tensorpack::InitializationArtifactReference,
    parameter_generation_id::AbstractString,
    initial_state_tensorpack_or_null::Union{Nothing,InitializationArtifactReference},
)
    configuration.workload_configuration === nothing ||
        throw(ConfigurationError("init requires null workload_configuration"))
    (configuration.optimizer_configuration === nothing) ==
    (initial_state_tensorpack_or_null === nothing) || throw(
        ConfigurationError("initial optimizer state must match optimizer_configuration"),
    )
    seed = _initialization_seed(input)
    payload = _canonical_json(
        Dict{String,Any}(
            "contract_id" => _INITIALIZATION_CONTRACT_ID,
            "model_sha256" => model_sha256(configuration.model_configuration),
            "parameter_seed" => "0x" * string(seed; base = 16, pad = 16),
            _consumed_version_projection(_INITIALIZATION_VERSION_KEYS)...,
            "initializer_algorithm_id" =>
                _consumed_versions()["spec_versions"]["initialization"],
            "parameter_tensorpack" =>
                _initialization_reference_document(parameter_tensorpack),
            "parameter_generation_id" => String(parameter_generation_id),
            "initial_state_tensorpack_or_null" =>
                initial_state_tensorpack_or_null === nothing ? nothing :
                _initialization_reference_document(initial_state_tensorpack_or_null),
        ),
    )
    return decode_initialization_record(
        payload;
        expected_byte_count = length(payload),
        expected_sha256 = initialization_record_sha256(payload),
    )
end

function _require_initialization_record(
    model::ModelConfiguration,
    record::InitializationRecord,
)
    encode_initialization_record(record)
    record.model_sha256 == model_sha256(model) || throw(
        ConfigurationError("initialization record model does not match the admitted model"),
    )
    return record
end
