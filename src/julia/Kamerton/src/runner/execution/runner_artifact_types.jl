struct RunnerOutputDeclaration
    name::String
    contract_id::String
    media_type::String
    path::String

    function RunnerOutputDeclaration(name, contract_id, media_type, path)
        checked_name =
            _runner_identifier(name, "output name"; pattern = r"^[a-z][a-z0-9_]*\z")
        return new(
            checked_name,
            _runner_contract_id(contract_id, "output contract_id"),
            _runner_media_type(media_type, "output media_type"),
            _runner_artifact_path(path, "output path"),
        )
    end
end

struct RunnerArtifactReference
    name::String
    contract_id::String
    media_type::String
    path::String
    byte_count::UInt64
    sha256::String

    function RunnerArtifactReference(
        name,
        contract_id,
        media_type,
        path,
        byte_count,
        sha256,
    )
        declaration = RunnerOutputDeclaration(name, contract_id, media_type, path)
        return new(
            declaration.name,
            declaration.contract_id,
            declaration.media_type,
            declaration.path,
            byte_count isa UInt64 ? byte_count :
            _runner_byte_count(byte_count, "byte_count"),
            _runner_sha256(sha256, "artifact sha256"),
        )
    end
end

struct RunnerArtifactPayload
    reference::RunnerArtifactReference
    bytes::String

    function RunnerArtifactPayload(
        reference::RunnerArtifactReference,
        bytes::AbstractVector{UInt8},
    )
        owned = _runner_owned_bytes(bytes)
        ncodeunits(owned) == reference.byte_count || throw(
            RunnerError(:output_set_mismatch, "produced artifact byte count disagrees"),
        )
        bytes2hex(sha256(codeunits(owned))) == reference.sha256 ||
            throw(RunnerError(:output_set_mismatch, "produced artifact SHA-256 disagrees"))
        return new(reference, owned)
    end
end

function RunnerArtifactPayload(
    declaration::RunnerOutputDeclaration,
    bytes::AbstractVector{UInt8},
)
    owned = _runner_owned_bytes(bytes)
    reference = RunnerArtifactReference(
        declaration.name,
        declaration.contract_id,
        declaration.media_type,
        declaration.path,
        UInt64(ncodeunits(owned)),
        bytes2hex(sha256(codeunits(owned))),
    )
    return RunnerArtifactPayload(reference, _runner_bytes(owned))
end
