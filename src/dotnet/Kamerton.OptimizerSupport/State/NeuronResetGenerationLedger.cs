using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Immutable sparse generation ledger for one authenticated initialization lineage.</summary>
internal sealed class NeuronResetGenerationLedger<TPlan, TPolicy>
    : IEquatable<NeuronResetGenerationLedger<TPlan, TPolicy>>
    where TPlan : class
    where TPolicy : struct, INeuronResetGenerationLedgerPolicy<TPlan>
{
    private readonly NeuronResetGenerationLedgerValue value;

    internal NeuronResetGenerationLedger(
        string initializationEventIdentitySha256,
        IReadOnlyList<NeuronResetGenerationEntry>? neuronResetGenerationEntries
    )
    {
        value = new NeuronResetGenerationLedgerValue(initializationEventIdentitySha256, neuronResetGenerationEntries);
        NeuronResetGenerationEntries = value.NeuronResetGenerationEntries;
    }

    internal string InitializationEventIdentitySha256 => value.InitializationEventIdentitySha256;

    internal IReadOnlyList<NeuronResetGenerationEntry> NeuronResetGenerationEntries { get; }

    internal int GetGenerationOrZero(NeuronCoordinate coordinate)
    {
        int blockNumber = coordinate.BlockNumber;
        int intermediateIndex = coordinate.IntermediateIndex;
        int lower = 0;
        int upper = NeuronResetGenerationEntries.Count - 1;
        while (lower <= upper)
        {
            int middle = lower + ((upper - lower) / 2);
            NeuronResetGenerationEntry entry = NeuronResetGenerationEntries[middle];
            if (entry.BlockNumber == blockNumber && entry.IntermediateIndex == intermediateIndex)
            {
                return entry.NeuronResetGeneration;
            }

            if (
                entry.BlockNumber < blockNumber
                || (entry.BlockNumber == blockNumber && entry.IntermediateIndex < intermediateIndex)
            )
            {
                lower = middle + 1;
            }
            else
            {
                upper = middle - 1;
            }
        }

        return 0;
    }

    internal static NeuronResetGenerationLedger<TPlan, TPolicy> CreateRoot(string initializationEventIdentitySha256)
    {
        return new NeuronResetGenerationLedger<TPlan, TPolicy>(initializationEventIdentitySha256, []);
    }

    internal void Validate(TPlan parameterPlan)
    {
        _ = ValidateAndGetBounds(parameterPlan);
    }

    internal NeuronResetGenerationLedger<TPlan, TPolicy> Advance(
        TPlan parameterPlan,
        IReadOnlyList<NeuronCoordinate>? selectedCoordinates
    )
    {
        NeuronBounds bounds = ValidateAndGetBounds(parameterPlan);
        NeuronCoordinate[] coordinates = CaptureSelectedCoordinates(bounds, selectedCoordinates);
        NeuronResetGenerationEntry[] advancedEntries = TPolicy.AdvanceEntries(
            NeuronResetGenerationEntries,
            coordinates
        );

        return new NeuronResetGenerationLedger<TPlan, TPolicy>(InitializationEventIdentitySha256, advancedEntries);
    }

    public bool Equals(NeuronResetGenerationLedger<TPlan, TPolicy>? other)
    {
        return ReferenceEquals(this, other) || (other is not null && value.Equals(other.value));
    }

    public override bool Equals(object? other)
    {
        return other is NeuronResetGenerationLedger<TPlan, TPolicy> ledger && Equals(ledger);
    }

    public override int GetHashCode()
    {
        return value.GetHashCode();
    }

    public static bool operator ==(
        NeuronResetGenerationLedger<TPlan, TPolicy>? left,
        NeuronResetGenerationLedger<TPlan, TPolicy>? right
    )
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(
        NeuronResetGenerationLedger<TPlan, TPolicy>? left,
        NeuronResetGenerationLedger<TPlan, TPolicy>? right
    )
    {
        return !(left == right);
    }

    private NeuronBounds ValidateAndGetBounds(TPlan parameterPlan)
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        NeuronBounds bounds = TPolicy.DescribeNeuronBounds(parameterPlan);
        _ = NeuronResetGenerationLedgerContract.RequireInitializationIdentity(InitializationEventIdentitySha256);
        foreach (NeuronResetGenerationEntry entry in NeuronResetGenerationEntries)
        {
            ValidateCoordinate(bounds, entry.BlockNumber, entry.IntermediateIndex);
            NeuronResetGenerationLedgerContract.RequireGeneration(entry.NeuronResetGeneration);
        }

        return bounds;
    }

    private static NeuronCoordinate[] CaptureSelectedCoordinates(
        NeuronBounds bounds,
        IReadOnlyList<NeuronCoordinate>? selectedCoordinates
    )
    {
        if (selectedCoordinates is null || selectedCoordinates.Count == 0)
        {
            throw new OptimizerException("selected_coordinates must be a nonempty complete sequence.");
        }

        NeuronCoordinate[] captured = new NeuronCoordinate[selectedCoordinates.Count];
        for (int coordinateIndex = 0; coordinateIndex < captured.Length; coordinateIndex++)
        {
            NeuronCoordinate coordinate = selectedCoordinates[coordinateIndex];
            ValidateCoordinate(bounds, coordinate.BlockNumber, coordinate.IntermediateIndex);
            captured[coordinateIndex] = coordinate;
            // NeuronCoordinate orders block number first, then intermediate index.
            if (coordinateIndex > 0 && !(coordinate > captured[coordinateIndex - 1]))
            {
                throw new OptimizerException("selected coordinates must be numerically sorted and distinct.");
            }
        }

        return captured;
    }

    private static void ValidateCoordinate(NeuronBounds bounds, int blockNumber, int intermediateIndex)
    {
        NeuronResetGenerationLedgerContract.RequireNonnegativeCoordinate(blockNumber, "block_number");
        NeuronResetGenerationLedgerContract.RequireNonnegativeCoordinate(intermediateIndex, "intermediate_index");
        if (blockNumber >= bounds.BlockCount)
        {
            throw new OptimizerException("block_number is outside the authenticated plan bound.");
        }

        if (intermediateIndex >= bounds.IntermediateWidth)
        {
            throw new OptimizerException("intermediate_index is outside the authenticated plan bound.");
        }
    }
}
