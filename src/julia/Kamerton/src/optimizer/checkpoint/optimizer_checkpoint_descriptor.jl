function _parse_optimizer_descriptor_root(payload::AbstractVector{UInt8})
    length(payload) <= 1404 || throw(
        OptimizerError(
            :payload_extent_out_of_bounds,
            "optimizer descriptor exceeds its closed byte bound",
        ),
    )
    document = try
        _parse_json(payload)
    catch error
        throw(OptimizerError(:invalid_descriptor, sprint(showerror, error)))
    end
    _canonical_json(document) == payload || throw(
        OptimizerError(
            :invalid_descriptor,
            "optimizer descriptor is not canonical RFC 8785 JSON",
        ),
    )
    root = try
        _closed_object(
            document,
            (
                "configuration_sha256",
                "optimizer_state_compatibility",
                "optimizer_state_compatibility_sha256",
                "contract_id",
                "optimizer_variant",
                "parameter_generation_id",
                "neuron_reset_generation_ledger",
                "state_tensorpack",
            ),
            "optimizer descriptor",
        )
    catch error
        throw(OptimizerError(:invalid_descriptor, sprint(showerror, error)))
    end
    root["contract_id"] == _OPTIMIZER_STATE_CONTRACT_ID || throw(
        OptimizerError(:invalid_descriptor, "optimizer descriptor contract is unsupported"),
    )
    return root
end

function _payload_identity(payload::AbstractVector{UInt8})
    isempty(payload) && throw(
        OptimizerError(
            :payload_extent_out_of_bounds,
            "optimizer checkpoint member must be nonempty",
        ),
    )
    return _OptimizerPayloadIdentity(UInt64(length(payload)), bytes2hex(sha256(payload)))
end

function _encode_optimizer_descriptor(
    configuration_sha::String,
    compatibility::OptimizerStateCompatibility,
    variant::Symbol,
    parameter_generation_id::ParameterGenerationId,
    state_identity::_OptimizerPayloadIdentity,
    ledger_identity::_OptimizerPayloadIdentity,
)
    return _canonical_json(
        Dict{String,Any}(
            "configuration_sha256" => configuration_sha,
            "optimizer_state_compatibility" =>
                _optimizer_state_compatibility_document(compatibility),
            "optimizer_state_compatibility_sha256" =>
                optimizer_state_compatibility_sha256(compatibility),
            "contract_id" => _OPTIMIZER_STATE_CONTRACT_ID,
            "optimizer_variant" => String(variant),
            "parameter_generation_id" => parameter_generation_id.value,
            "neuron_reset_generation_ledger" => Dict{String,Any}(
                "byte_count" => string(ledger_identity.byte_count),
                "sha256" => ledger_identity.sha256,
            ),
            "state_tensorpack" => Dict{String,Any}(
                "byte_count" => string(state_identity.byte_count),
                "sha256" => state_identity.sha256,
            ),
        ),
    )
end

function _decode_optimizer_descriptor(payload::AbstractVector{UInt8})
    root = _parse_optimizer_descriptor_root(payload)
    configuration_sha = root["configuration_sha256"]
    generation = root["parameter_generation_id"]
    variant_text = root["optimizer_variant"]
    configuration_sha isa String &&
    _is_sha256(configuration_sha) &&
    generation isa String &&
    _is_sha256(generation) &&
    variant_text isa String || throw(
        OptimizerError(
            :invalid_descriptor,
            "optimizer descriptor identities are malformed",
        ),
    )
    variant = Symbol(variant_text)
    variant in (:adamw32, :hybrid_blockwise_adamw8bit) || throw(
        OptimizerError(:invalid_descriptor, "optimizer descriptor variant is unknown"),
    )
    compatibility = try
        OptimizerStateCompatibility(_canonical_json(root["optimizer_state_compatibility"]))
    catch error
        throw(OptimizerError(:invalid_descriptor, sprint(showerror, error)))
    end
    optimizer_state_compatibility_sha256(compatibility) ==
    root["optimizer_state_compatibility_sha256"] || throw(
        OptimizerError(
            :compatibility_authentication_failed,
            "persisted compatibility digest differs",
        ),
    )
    _optimizer_state_compatibility_document(compatibility)["optimizer_variant"] ==
    variant_text || throw(
        OptimizerError(
            :optimizer_variant_mismatch,
            "descriptor and projection variants differ",
        ),
    )
    state_identity = _decode_payload_identity(root["state_tensorpack"])
    ledger_identity = _decode_payload_identity(root["neuron_reset_generation_ledger"])
    return (
        configuration_sha = configuration_sha,
        compatibility = compatibility,
        variant = variant,
        generation = ParameterGenerationId(generation),
        state_identity = state_identity,
        ledger_identity = ledger_identity,
    )
end

function _decode_payload_identity(value)
    item = try
        _closed_object(value, ("byte_count", "sha256"), "optimizer payload identity")
    catch error
        throw(OptimizerError(:invalid_descriptor, sprint(showerror, error)))
    end
    count = _parse_canonical_u64_string(item["byte_count"], "payload byte_count")
    digest = item["sha256"]
    count > 0 && digest isa String && _is_sha256(digest) || throw(
        OptimizerError(:invalid_descriptor, "optimizer payload identity is malformed"),
    )
    return _OptimizerPayloadIdentity(count, digest)
end
