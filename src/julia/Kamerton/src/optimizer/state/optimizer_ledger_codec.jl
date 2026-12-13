function _neuron_reset_ledger_encoded_byte_count(ledger::NeuronResetGenerationLedger)
    empty_payload = _canonical_json(
        Dict{String,Any}(
            "initialization_event_identity_sha256" =>
                ledger.initialization_event_identity_sha256,
            "neuron_reset_generation_entries" => Any[],
            "schema" => _NEURON_RESET_LEDGER_SCHEMA,
        ),
    )
    isempty(ledger.entries) && return big(length(empty_payload))
    entry_fixed = ncodeunits(
        "{\"block_number\":\"\",\"intermediate_index\":\"\",\"neuron_reset_generation\":}",
    )
    entries = big(length(ledger.entries) - 1)
    for entry in ledger.entries
        entries +=
            entry_fixed +
            ndigits(entry.block_number) +
            ndigits(entry.intermediate_index) +
            ndigits(entry.neuron_reset_generation)
    end
    return big(length(empty_payload)) + entries
end

function _encode_neuron_reset_ledger(
    model::ModelConfiguration,
    ledger::NeuronResetGenerationLedger,
)
    _validate_ledger(model, ledger)
    expected_count = _neuron_reset_ledger_encoded_byte_count(ledger)
    expected_count <= _OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT || throw(
        OptimizerError(
            :payload_extent_out_of_bounds,
            "optimizer reset ledger exceeds the compatibility member bound",
        ),
    )
    entries = Any[
        Dict{String,Any}(
            "block_number" => string(entry.block_number),
            "intermediate_index" => string(entry.intermediate_index),
            "neuron_reset_generation" => entry.neuron_reset_generation,
        ) for entry in ledger.entries
    ]
    payload = _canonical_json(
        Dict{String,Any}(
            "initialization_event_identity_sha256" =>
                ledger.initialization_event_identity_sha256,
            "neuron_reset_generation_entries" => entries,
            "schema" => _NEURON_RESET_LEDGER_SCHEMA,
        ),
    )
    length(payload) == expected_count ||
        error("internal reset-ledger extent calculation failed")
    return payload
end

function _decode_neuron_reset_ledger(
    model::ModelConfiguration,
    payload::AbstractVector{UInt8},
)
    document = try
        _parse_json(payload)
    catch error
        throw(OptimizerError(:invalid_neuron_reset_ledger, sprint(showerror, error)))
    end
    _canonical_json(document) == payload || throw(
        OptimizerError(
            :invalid_neuron_reset_ledger,
            "reset ledger is not canonical RFC 8785 JSON",
        ),
    )
    root = try
        _closed_object(
            document,
            (
                "initialization_event_identity_sha256",
                "neuron_reset_generation_entries",
                "schema",
            ),
            "neuron reset ledger",
        )
    catch error
        throw(OptimizerError(:invalid_neuron_reset_ledger, sprint(showerror, error)))
    end
    root["schema"] == _NEURON_RESET_LEDGER_SCHEMA || throw(
        OptimizerError(:invalid_neuron_reset_ledger, "reset ledger schema is unsupported"),
    )
    raw_entries = root["neuron_reset_generation_entries"]
    raw_entries isa AbstractVector || throw(
        OptimizerError(
            :invalid_neuron_reset_ledger,
            "reset ledger entries must be an array",
        ),
    )
    entries = _decode_neuron_reset_generation_entries(raw_entries)
    identity = root["initialization_event_identity_sha256"]
    identity isa String || throw(
        OptimizerError(
            :invalid_neuron_reset_ledger,
            "ledger initialization identity must be a string",
        ),
    )
    ledger = NeuronResetGenerationLedger(identity, entries)
    _validate_ledger(model, ledger)
    return ledger
end

function _parse_canonical_u64_string(value, role::String)
    value isa String && occursin(r"^(0|[1-9][0-9]*)\z", value) || throw(
        OptimizerError(
            :invalid_persisted_state,
            "$role must be a canonical unsigned decimal string",
        ),
    )
    parsed = tryparse(UInt64, value)
    parsed === nothing && throw(
        OptimizerError(
            :invalid_persisted_state,
            "$role exceeds unsigned 64-bit arithmetic",
        ),
    )
    return parsed
end

function _decode_neuron_reset_generation_entries(raw_entries)
    entries = NeuronResetGenerationEntry[]
    for raw_entry in raw_entries
        item = try
            _closed_object(
                raw_entry,
                ("block_number", "intermediate_index", "neuron_reset_generation"),
                "neuron reset ledger entry",
            )
        catch error
            throw(OptimizerError(:invalid_neuron_reset_ledger, sprint(showerror, error)))
        end
        block = _parse_canonical_u64_string(item["block_number"], "block_number")
        intermediate =
            _parse_canonical_u64_string(item["intermediate_index"], "intermediate_index")
        generation = item["neuron_reset_generation"]
        generation isa Integer && !(generation isa Bool) || throw(
            OptimizerError(
                :invalid_neuron_reset_ledger,
                "reset generation must be an integer",
            ),
        )
        push!(entries, NeuronResetGenerationEntry(block, intermediate, generation))
    end
    return entries
end
