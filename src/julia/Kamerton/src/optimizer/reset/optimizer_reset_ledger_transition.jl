function _advance_neuron_reset_ledger(model, prior, coordinates)
    isempty(coordinates) &&
        throw(OptimizerError(:invalid_reset_selection, "reset selection must be nonempty"))
    for index = 2:length(coordinates)
        isless(coordinates[index-1], coordinates[index]) || throw(
            OptimizerError(
                :invalid_reset_selection,
                "reset coordinates must be strictly increasing",
            ),
        )
    end
    entries = NeuronResetGenerationEntry[prior.entries...]
    selections = OptimizerResetSelection[]
    for coordinate in coordinates
        coordinate.block_number < model.block_count &&
        coordinate.intermediate_index < model.intermediate_width || throw(
            OptimizerError(
                :invalid_reset_selection,
                "reset coordinate is outside GRAPH-001",
            ),
        )
        existing = findfirst(
            entry ->
                entry.block_number == coordinate.block_number &&
                entry.intermediate_index == coordinate.intermediate_index,
            entries,
        )
        generation =
            existing === nothing ? UInt32(1) :
            entries[existing].neuron_reset_generation + UInt32(1)
        generation <= _MAXIMUM_NEURON_RESET_GENERATION || throw(
            OptimizerError(
                :reset_generation_exhausted,
                "reset generation exceeds the complete PRNG-001 domain",
            ),
        )
        next_entry = NeuronResetGenerationEntry(
            coordinate.block_number,
            coordinate.intermediate_index,
            generation,
        )
        if existing === nothing
            push!(entries, next_entry)
            sort!(entries; by = entry -> (entry.block_number, entry.intermediate_index))
        else
            entries[existing] = next_entry
        end
        push!(
            selections,
            OptimizerResetSelection(
                coordinate,
                _intermediate_cohort_ordinal(
                    model,
                    coordinate.block_number,
                    coordinate.intermediate_index,
                ),
                generation,
            ),
        )
    end
    return NeuronResetGenerationLedger(prior.initialization_event_identity_sha256, entries),
    Tuple(selections)
end
