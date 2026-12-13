using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Resets;

/// <summary>
/// Educational neuron-reset-generation advance: index the current entries by neuron coordinate,
/// then give each selected neuron its next generation.
/// </summary>
internal static class NeuronResetGenerationLedgerAdvance
{
    internal static NeuronResetGenerationEntry[] Advance(
        IReadOnlyList<NeuronResetGenerationEntry> neuronResetGenerationEntries,
        ReadOnlySpan<NeuronCoordinate> coordinates
    )
    {
        SortedDictionary<NeuronCoordinate, NeuronResetGenerationEntry> entriesByCoordinate = [];
        foreach (NeuronResetGenerationEntry entry in neuronResetGenerationEntries)
        {
            entriesByCoordinate.Add(new NeuronCoordinate(entry.BlockNumber, entry.IntermediateIndex), entry);
        }

        int[] nextGenerations = new int[coordinates.Length];
        for (int coordinateIndex = 0; coordinateIndex < coordinates.Length; coordinateIndex++)
        {
            NeuronCoordinate coordinate = coordinates[coordinateIndex];
            int priorGeneration = entriesByCoordinate.TryGetValue(coordinate, out NeuronResetGenerationEntry? prior)
                ? prior.NeuronResetGeneration
                : 0;
            if (priorGeneration == NeuronResetGenerationLedgerContract.MaximumGeneration)
            {
                throw new OptimizerException("neuron_reset_generation cannot exceed the complete PRNG-001 domain.");
            }

            nextGenerations[coordinateIndex] = priorGeneration + 1;
        }

        for (int coordinateIndex = 0; coordinateIndex < coordinates.Length; coordinateIndex++)
        {
            NeuronCoordinate coordinate = coordinates[coordinateIndex];
            entriesByCoordinate[coordinate] = new NeuronResetGenerationEntry(
                coordinate.BlockNumber,
                coordinate.IntermediateIndex,
                nextGenerations[coordinateIndex]
            );
        }

        NeuronResetGenerationEntry[] advancedEntries = new NeuronResetGenerationEntry[entriesByCoordinate.Count];
        int entryIndex = 0;
        foreach (NeuronResetGenerationEntry entry in entriesByCoordinate.Values)
        {
            advancedEntries[entryIndex++] = entry;
        }

        return advancedEntries;
    }
}
