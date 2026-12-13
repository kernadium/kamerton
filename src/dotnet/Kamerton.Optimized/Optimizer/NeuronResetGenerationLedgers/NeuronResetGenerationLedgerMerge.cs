using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.Optimized.Optimizer.NeuronResetGenerationLedgers;

/// <summary>
/// Optimized neuron-reset-generation advance: one linear merge of the sorted current entries with
/// the sorted selected neurons, sized by a first counting pass.
/// </summary>
internal static class NeuronResetGenerationLedgerMerge
{
    internal static NeuronResetGenerationEntry[] Advance(
        IReadOnlyList<NeuronResetGenerationEntry> neuronResetGenerationEntries,
        ReadOnlySpan<NeuronCoordinate> coordinates
    )
    {
        int overlapCount = CountOverlaps(neuronResetGenerationEntries, coordinates);
        NeuronResetGenerationEntry[] advancedEntries = new NeuronResetGenerationEntry[
            checked(neuronResetGenerationEntries.Count + coordinates.Length - overlapCount)
        ];
        MergeAdvancedEntries(neuronResetGenerationEntries, coordinates, advancedEntries);
        return advancedEntries;
    }

    private static int CountOverlaps(
        IReadOnlyList<NeuronResetGenerationEntry> neuronResetGenerationEntries,
        ReadOnlySpan<NeuronCoordinate> coordinates
    )
    {
        int existingIndex = 0;
        int coordinateIndex = 0;
        int overlapCount = 0;
        while (existingIndex < neuronResetGenerationEntries.Count && coordinateIndex < coordinates.Length)
        {
            int comparison = Compare(neuronResetGenerationEntries[existingIndex], coordinates[coordinateIndex]);
            if (comparison < 0)
            {
                existingIndex++;
            }
            else if (comparison > 0)
            {
                coordinateIndex++;
            }
            else
            {
                overlapCount++;
                existingIndex++;
                coordinateIndex++;
            }
        }

        return overlapCount;
    }

    private static void MergeAdvancedEntries(
        IReadOnlyList<NeuronResetGenerationEntry> neuronResetGenerationEntries,
        ReadOnlySpan<NeuronCoordinate> coordinates,
        Span<NeuronResetGenerationEntry> destination
    )
    {
        int existingIndex = 0;
        int coordinateIndex = 0;
        int destinationIndex = 0;
        while (existingIndex < neuronResetGenerationEntries.Count && coordinateIndex < coordinates.Length)
        {
            NeuronResetGenerationEntry existing = neuronResetGenerationEntries[existingIndex];
            NeuronCoordinate coordinate = coordinates[coordinateIndex];
            int comparison = Compare(existing, coordinate);
            if (comparison < 0)
            {
                destination[destinationIndex++] = existing;
                existingIndex++;
            }
            else if (comparison > 0)
            {
                destination[destinationIndex++] = AdvanceEntry(coordinate, priorGeneration: 0);
                coordinateIndex++;
            }
            else
            {
                destination[destinationIndex++] = AdvanceEntry(coordinate, existing.NeuronResetGeneration);
                existingIndex++;
                coordinateIndex++;
            }
        }

        while (existingIndex < neuronResetGenerationEntries.Count)
        {
            destination[destinationIndex++] = neuronResetGenerationEntries[existingIndex++];
        }

        while (coordinateIndex < coordinates.Length)
        {
            destination[destinationIndex++] = AdvanceEntry(coordinates[coordinateIndex++], priorGeneration: 0);
        }
    }

    private static NeuronResetGenerationEntry AdvanceEntry(NeuronCoordinate coordinate, int priorGeneration)
    {
        if (priorGeneration >= NeuronResetGenerationLedgerContract.MaximumGeneration)
        {
            throw new OptimizerException("neuron_reset_generation cannot exceed the complete PRNG-001 domain.");
        }

        return new NeuronResetGenerationEntry(
            coordinate.BlockNumber,
            coordinate.IntermediateIndex,
            checked(priorGeneration + 1)
        );
    }

    private static int Compare(NeuronResetGenerationEntry entry, NeuronCoordinate coordinate)
    {
        // Same numeric block-then-neuron order as NeuronCoordinate.CompareTo; callers use the sign.
        int blockOrder = entry.BlockNumber.CompareTo(coordinate.BlockNumber);
        if (blockOrder != 0)
        {
            return blockOrder;
        }

        return entry.IntermediateIndex.CompareTo(coordinate.IntermediateIndex);
    }
}
