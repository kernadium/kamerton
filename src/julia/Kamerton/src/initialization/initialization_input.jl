"""The exact authenticated ordinary initialization input; bytes remain immutable."""
struct AuthenticatedInitializationInput
    canonical_storage::String
    byte_count::UInt64
    sha256::String

    function AuthenticatedInitializationInput(
        storage::String,
        count::UInt64,
        digest::String,
        ::Val{:authenticated},
    )
        _decode_initialization_seed(codeunits(storage), count, digest)
        new(storage, count, digest)
    end
end

function initialization_input_bytes(parameter_seed)
    seed = _checked_unsigned(parameter_seed, typemax(UInt64), "parameter_seed")
    return _canonical_json(
        Dict{String,Any}("parameter_seed" => "0x" * string(seed; base = 16, pad = 16)),
    )
end

initialization_input_sha256(payload::AbstractVector{UInt8}) = bytes2hex(sha256(payload))

function _decode_initialization_seed(payload, expected_byte_count, expected_sha256)
    _authenticate_configuration(payload, expected_byte_count, expected_sha256)
    document = _closed_object(
        _parse_configuration_document(payload),
        ("parameter_seed",),
        "initialization input",
    )
    return _parse_parameter_seed(document["parameter_seed"])
end

function decode_initialization_input(
    payload::AbstractVector{UInt8};
    expected_byte_count,
    expected_sha256,
)
    storage = String(Vector{UInt8}(payload))
    _decode_initialization_seed(codeunits(storage), expected_byte_count, expected_sha256)
    return AuthenticatedInitializationInput(
        storage,
        UInt64(expected_byte_count),
        String(expected_sha256),
        Val(:authenticated),
    )
end

function _initialization_seed(input::AuthenticatedInitializationInput)
    return _decode_initialization_seed(
        codeunits(input.canonical_storage),
        input.byte_count,
        input.sha256,
    )
end
