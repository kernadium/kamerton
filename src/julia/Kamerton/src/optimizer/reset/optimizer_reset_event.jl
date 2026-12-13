function _reset_slice_sha256(parameter_name::String, values::Vector{Float32})
    digest = SHA.SHA2_256_CTX()
    SHA.update!(digest, _RESET_SLICE_DOMAIN)
    SHA.update!(digest, codeunits(parameter_name))
    SHA.update!(digest, Vector{UInt8}(codeunits("\0fp32\0")))
    SHA.update!(digest, codeunits(string(length(values))))
    SHA.update!(digest, UInt8[0])
    SHA.update!(digest, codeunits(_float32_storage(values)))
    return bytes2hex(SHA.digest!(digest))
end

function _build_reset_event(
    configuration,
    authorities,
    pre_generation,
    post_generation,
    pre_ledger_sha,
    post_ledger_sha,
    slices,
)
    event_slices = map(slices) do slice
        names = slice.projection_names
        (
            block_number = slice.selection.coordinate.block_number,
            intermediate_index = slice.selection.coordinate.intermediate_index,
            neuron_reset_generation = slice.selection.neuron_reset_generation,
            update_cohort_ordinal = slice.selection.update_cohort_ordinal,
            up_projection_row_sha256 = _reset_slice_sha256(
                names[1],
                slice.up_projection_row,
            ),
            gate_projection_row_sha256 = _reset_slice_sha256(
                names[2],
                slice.gate_projection_row,
            ),
            down_projection_column_sha256 = _reset_slice_sha256(
                names[3],
                slice.down_projection_column,
            ),
        )
    end
    event = OptimizerResetEvent(
        authorities.action_identity_sha256,
        authorities.initialization_event_identity_sha256,
        authorities.policy_identity_sha256,
        authorities.parameter_seed_identity,
        configuration.optimizer_variant,
        Tuple(event_slices),
        pre_generation,
        post_generation,
        pre_ledger_sha,
        post_ledger_sha,
    )
    return event, _encode_reset_event(event)
end

function _encode_reset_event(event::OptimizerResetEvent)
    selected_documents = Any[
        Dict{String,Any}(
            "block_number" => string(slice.block_number),
            "intermediate_index" => string(slice.intermediate_index),
            "neuron_reset_generation" => slice.neuron_reset_generation,
            "reset_slice_sha256" => Dict{String,Any}(
                "down_projection_column" => slice.down_projection_column_sha256,
                "gate_projection_row" => slice.gate_projection_row_sha256,
                "up_projection_row" => slice.up_projection_row_sha256,
            ),
            "update_cohort_ordinal" => string(slice.update_cohort_ordinal),
        ) for slice in event.selected_slices
    ]
    return _canonical_json(
        Dict{String,Any}(
            "action_identity_sha256" => event.action_identity_sha256,
            _consumed_version_projection(_NEURON_RESET_VERSION_KEYS)...,
            "initialization_event_identity_sha256" =>
                event.initialization_event_identity_sha256,
            "optimizer_variant" => String(event.optimizer_variant),
            "parameter_seed" => event.parameter_seed,
            "policy_identity_sha256" => event.policy_identity_sha256,
            "post_parameter_generation_id" => event.post_parameter_generation_id,
            "post_neuron_reset_generation_ledger_sha256" =>
                event.post_generation_ledger_sha256,
            "pre_parameter_generation_id" => event.pre_parameter_generation_id,
            "pre_neuron_reset_generation_ledger_sha256" =>
                event.pre_generation_ledger_sha256,
            "schema" => _NEURON_RESET_EVENT_SCHEMA,
            "selected_slices" => selected_documents,
        ),
    )
end

const _RESET_EVENT_FIELDS = (
    "action_identity_sha256",
    "spec_versions",
    "file_format_versions",
    "protocol_versions",
    "initialization_event_identity_sha256",
    "optimizer_variant",
    "parameter_seed",
    "policy_identity_sha256",
    "post_parameter_generation_id",
    "post_neuron_reset_generation_ledger_sha256",
    "pre_parameter_generation_id",
    "pre_neuron_reset_generation_ledger_sha256",
    "schema",
    "selected_slices",
)
const _RESET_EVENT_SLICE_FIELDS = (
    "block_number",
    "intermediate_index",
    "neuron_reset_generation",
    "reset_slice_sha256",
    "update_cohort_ordinal",
)
const _RESET_EVENT_SLICE_DIGEST_FIELDS =
    ("down_projection_column", "gate_projection_row", "up_projection_row")

"""
Decode one neuron reset event as the exact inverse of `_encode_reset_event`: closed fields,
uniform consumed semantic maps, and bytes equal to the canonical re-encoding. An old
decision-hash shape is refused, never relabelled.
Lineage, generation and ledger joins are the consumer's (`_native_apply_lineage`).
"""
function _decode_reset_event(payload::AbstractVector{UInt8})
    bytes = Vector{UInt8}(payload)
    refused(message) =
        OptimizerError(:invalid_persisted_state, "neuron reset event " * message)
    document = try
        _parse_json(bytes)
    catch error
        error isa ConfigurationError || rethrow()
        throw(refused("is not strict JSON"))
    end
    closed(value, fields) =
        value isa _JsonObject &&
        length(value.members) == length(fields) &&
        Set(member.first for member in value.members) == Set(fields) ? Dict(value.members) :
        nothing
    root = closed(document, _RESET_EVENT_FIELDS)
    root === nothing && throw(refused("fields are incomplete or unknown"))
    _require_reset_event_versions(root, refused)
    root["schema"] == _NEURON_RESET_EVENT_SCHEMA || throw(refused("has another schema"))
    text(key) = root[key] isa String ? root[key] : throw(refused("$key is not a string"))
    variant = text("optimizer_variant")
    variant in ("adamw32", "hybrid_blockwise_adamw8bit") ||
        throw(refused("names an unknown optimizer variant"))
    policy = root["policy_identity_sha256"]
    policy === nothing ||
        policy isa String ||
        throw(refused("policy identity is neither null nor a string"))
    decimal(value) =
        value isa String && occursin(r"^(?:0|[1-9][0-9]*)\z", value) ?
        tryparse(UInt64, value) : nothing
    slices = _decode_reset_event_slices(root, closed, decimal, refused)
    event = OptimizerResetEvent(
        text("action_identity_sha256"),
        text("initialization_event_identity_sha256"),
        policy,
        text("parameter_seed"),
        Symbol(variant),
        Tuple(slices),
        text("pre_parameter_generation_id"),
        text("post_parameter_generation_id"),
        text("pre_neuron_reset_generation_ledger_sha256"),
        text("post_neuron_reset_generation_ledger_sha256"),
    )
    _encode_reset_event(event) == bytes ||
        throw(refused("bytes are not its canonical encoding"))
    return event
end

function _require_reset_event_versions(root, refused)
    try
        return _require_record_versions(root, _NEURON_RESET_VERSION_KEYS)
    catch error
        error isa ConfigurationError || rethrow()
        throw(refused("semantic versions differ: " * error.message))
    end
end

function _decode_reset_event_slices(root, closed, decimal, refused)
    root["selected_slices"] isa Vector || throw(refused("selected slices are not an array"))
    slices = map(root["selected_slices"]) do value
        slice = closed(value, _RESET_EVENT_SLICE_FIELDS)
        digests =
            slice === nothing ? nothing :
            closed(slice["reset_slice_sha256"], _RESET_EVENT_SLICE_DIGEST_FIELDS)
        coordinates =
            slice === nothing ? nothing :
            map(
                decimal,
                (
                    slice["block_number"],
                    slice["intermediate_index"],
                    slice["update_cohort_ordinal"],
                ),
            )
        generation = slice === nothing ? nothing : slice["neuron_reset_generation"]
        digests !== nothing &&
        all(!isnothing, coordinates) &&
        generation isa Integer &&
        !(generation isa Bool) &&
        0 <= generation <= typemax(UInt32) &&
        all(value -> value isa String, values(digests)) ||
            throw(refused("contains a malformed selected slice"))
        (
            block_number = coordinates[1],
            intermediate_index = coordinates[2],
            neuron_reset_generation = UInt32(generation),
            update_cohort_ordinal = coordinates[3],
            up_projection_row_sha256 = digests["up_projection_row"],
            gate_projection_row_sha256 = digests["gate_projection_row"],
            down_projection_column_sha256 = digests["down_projection_column"],
        )
    end
    return slices
end
