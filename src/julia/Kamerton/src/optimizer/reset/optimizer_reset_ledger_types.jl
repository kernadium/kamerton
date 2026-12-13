"""One positive reset generation at a block/intermediate coordinate."""
struct NeuronResetGenerationEntry
    block_number::UInt64
    intermediate_index::UInt64
    neuron_reset_generation::UInt32

    function NeuronResetGenerationEntry(
        block_number,
        intermediate_index,
        neuron_reset_generation,
    )
        block_number isa Integer &&
        !(block_number isa Bool) &&
        0 <= block_number <= typemax(UInt64) || throw(
            OptimizerError(
                :invalid_neuron_reset_ledger,
                "ledger block number is not an unsigned 64-bit integer",
            ),
        )
        intermediate_index isa Integer &&
        !(intermediate_index isa Bool) &&
        0 <= intermediate_index <= typemax(UInt64) || throw(
            OptimizerError(
                :invalid_neuron_reset_ledger,
                "ledger intermediate index is not an unsigned 64-bit integer",
            ),
        )
        neuron_reset_generation isa Integer &&
        !(neuron_reset_generation isa Bool) &&
        1 <= neuron_reset_generation <= _MAXIMUM_NEURON_RESET_GENERATION || throw(
            OptimizerError(
                :invalid_neuron_reset_ledger,
                "ledger reset generation is outside the complete PRNG-001 domain",
            ),
        )
        new(
            UInt64(block_number),
            UInt64(intermediate_index),
            UInt32(neuron_reset_generation),
        )
    end
end

"""Immutable sparse reset-generation ledger rooted in one initialization event."""
struct NeuronResetGenerationLedger
    initialization_event_identity_sha256::String
    entries::Tuple{Vararg{NeuronResetGenerationEntry}}

    function NeuronResetGenerationLedger(
        initialization_event_identity_sha256::AbstractString,
        entries = (),
    )
        identity = String(initialization_event_identity_sha256)
        _is_sha256(identity) || throw(
            OptimizerError(
                :invalid_neuron_reset_ledger,
                "initialization-event identity must be lowercase SHA-256",
            ),
        )
        entries isa Tuple ||
            entries isa AbstractVector ||
            throw(
                OptimizerError(
                    :invalid_neuron_reset_ledger,
                    "ledger entries must be one finite collection",
                ),
            )
        owned = Tuple(entries)
        all(entry -> entry isa NeuronResetGenerationEntry, owned) || throw(
            OptimizerError(
                :invalid_neuron_reset_ledger,
                "ledger contains a noncanonical entry",
            ),
        )
        _strictly_sorted_ledger(owned) || throw(
            OptimizerError(
                :invalid_neuron_reset_ledger,
                "ledger entries must be coordinate-sorted and unique",
            ),
        )
        new(identity, owned)
    end
end

Base.:(==)(left::NeuronResetGenerationEntry, right::NeuronResetGenerationEntry) =
    left.block_number == right.block_number &&
    left.intermediate_index == right.intermediate_index &&
    left.neuron_reset_generation == right.neuron_reset_generation

Base.:(==)(left::NeuronResetGenerationLedger, right::NeuronResetGenerationLedger) =
    left.initialization_event_identity_sha256 ==
    right.initialization_event_identity_sha256 && left.entries == right.entries

_is_sha256(value::AbstractString) = occursin(r"^[0-9a-f]{64}\z", value)

function _strictly_sorted_ledger(entries)
    for index = 2:length(entries)
        prior = entries[index-1]
        current = entries[index]
        (prior.block_number, prior.intermediate_index) <
        (current.block_number, current.intermediate_index) || return false
    end
    return true
end
