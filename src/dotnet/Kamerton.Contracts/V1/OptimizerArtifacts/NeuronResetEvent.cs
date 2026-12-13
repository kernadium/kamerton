using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Binds one selected coordinate to its exact neuron-reset material.</summary>
internal sealed record NeuronResetEventSlice
{
    internal NeuronResetEventSlice(
        int blockNumber,
        int intermediateIndex,
        ulong updateCohortOrdinal,
        int neuronResetGeneration,
        string? upProjectionRowSha256,
        string? gateProjectionRowSha256,
        string? downProjectionColumnSha256
    )
    {
        BlockNumber = NeuronResetEventContract.RequireNonnegative(blockNumber, "Block number");
        IntermediateIndex = NeuronResetEventContract.RequireNonnegative(intermediateIndex, "Intermediate index");
        UpdateCohortOrdinal = updateCohortOrdinal;
        NeuronResetGeneration = NeuronResetEventContract.RequireGeneration(neuronResetGeneration);
        UpProjectionRowSha256 = NeuronResetEventContract.RequireSha256(upProjectionRowSha256, "Up-projection row");
        GateProjectionRowSha256 = NeuronResetEventContract.RequireSha256(
            gateProjectionRowSha256,
            "Gate-projection row"
        );
        DownProjectionColumnSha256 = NeuronResetEventContract.RequireSha256(
            downProjectionColumnSha256,
            "Down-projection column"
        );
    }

    internal int BlockNumber { get; }

    internal string DownProjectionColumnSha256 { get; }

    internal string GateProjectionRowSha256 { get; }

    internal int IntermediateIndex { get; }

    internal int NeuronResetGeneration { get; }

    internal ulong UpdateCohortOrdinal { get; }

    internal string UpProjectionRowSha256 { get; }
}

/// <summary>Complete immutable evidence for one neuron-reset action.</summary>
internal sealed class NeuronResetEvent : IEquatable<NeuronResetEvent>
{
    private readonly ReadOnlyCollection<NeuronResetEventSlice> selectedSlices;

    internal NeuronResetEvent(
        string? actionIdentitySha256,
        string? initializationEventIdentitySha256,
        string? policyIdentitySha256,
        string? parameterSeed,
        OptimizerVariant optimizerVariant,
        IReadOnlyList<NeuronResetEventSlice>? selectedSlices,
        string? preParameterGenerationId,
        string? postParameterGenerationId,
        string? preNeuronResetGenerationLedgerSha256,
        string? postNeuronResetGenerationLedgerSha256,
        ConsumedVersions? versions = null
    )
    {
        _ = NeuronResetEventContract.RequireOptimizerVariant(optimizerVariant);
        Versions = versions ?? ConsumedVersions.NeuronResetEvent(optimizerVariant);
        Versions.RequireExact(ConsumedVersions.NeuronResetEvent(optimizerVariant));
        ActionIdentitySha256 = NeuronResetEventContract.RequireSha256(actionIdentitySha256, "Action identity");
        InitializationEventIdentitySha256 = NeuronResetEventContract.RequireSha256(
            initializationEventIdentitySha256,
            "Initialization-event identity"
        );
        PolicyIdentitySha256 = policyIdentitySha256 is null
            ? null
            : NeuronResetEventContract.RequireSha256(policyIdentitySha256, "Policy identity");
        ParameterSeed = NeuronResetEventContract.RequireParameterSeed(parameterSeed);
        OptimizerVariant = optimizerVariant;
        this.selectedSlices = CaptureSlices(selectedSlices);
        PreParameterGenerationId = NeuronResetEventContract.RequireSha256(
            preParameterGenerationId,
            "Pre-reset parameter generation identity"
        );
        PostParameterGenerationId = NeuronResetEventContract.RequireSha256(
            postParameterGenerationId,
            "Post-reset parameter generation identity"
        );
        PreNeuronResetGenerationLedgerSha256 = NeuronResetEventContract.RequireSha256(
            preNeuronResetGenerationLedgerSha256,
            "Pre-reset generation-ledger identity"
        );
        PostNeuronResetGenerationLedgerSha256 = NeuronResetEventContract.RequireSha256(
            postNeuronResetGenerationLedgerSha256,
            "Post-reset generation-ledger identity"
        );
    }

    internal ConsumedVersions Versions { get; }

    internal string ActionIdentitySha256 { get; }

    internal string InitializationEventIdentitySha256 { get; }

    internal OptimizerVariant OptimizerVariant { get; }

    internal string ParameterSeed { get; }

    internal string? PolicyIdentitySha256 { get; }

    internal string PostNeuronResetGenerationLedgerSha256 { get; }

    internal string PostParameterGenerationId { get; }

    internal string PreNeuronResetGenerationLedgerSha256 { get; }

    internal string PreParameterGenerationId { get; }

    internal IReadOnlyList<NeuronResetEventSlice> SelectedSlices => selectedSlices;

    public bool Equals(NeuronResetEvent? other)
    {
        if (ReferenceEquals(this, other))
        {
            return true;
        }

        if (other is null || !HasEqualScalars(other) || selectedSlices.Count != other.selectedSlices.Count)
        {
            return false;
        }

        for (int sliceIndex = 0; sliceIndex < selectedSlices.Count; sliceIndex++)
        {
            if (selectedSlices[sliceIndex] != other.selectedSlices[sliceIndex])
            {
                return false;
            }
        }

        return true;
    }

    public override bool Equals(object? value)
    {
        return value is NeuronResetEvent other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(ActionIdentitySha256, StringComparer.Ordinal);
        hash.Add(InitializationEventIdentitySha256, StringComparer.Ordinal);
        hash.Add(PolicyIdentitySha256, StringComparer.Ordinal);
        hash.Add(ParameterSeed, StringComparer.Ordinal);
        hash.Add(OptimizerVariant);
        hash.Add(PreParameterGenerationId, StringComparer.Ordinal);
        hash.Add(PostParameterGenerationId, StringComparer.Ordinal);
        hash.Add(PreNeuronResetGenerationLedgerSha256, StringComparer.Ordinal);
        hash.Add(PostNeuronResetGenerationLedgerSha256, StringComparer.Ordinal);
        foreach (NeuronResetEventSlice selectedSlice in selectedSlices)
        {
            hash.Add(selectedSlice);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(NeuronResetEvent? left, NeuronResetEvent? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(NeuronResetEvent? left, NeuronResetEvent? right)
    {
        return !(left == right);
    }

    private static ReadOnlyCollection<NeuronResetEventSlice> CaptureSlices(IReadOnlyList<NeuronResetEventSlice>? source)
    {
        if (source is null || source.Count == 0)
        {
            throw new OptimizerException("Selected neuron-reset slices must be a nonempty complete sequence.");
        }

        NeuronResetEventSlice[] captured = new NeuronResetEventSlice[source.Count];
        for (int sliceIndex = 0; sliceIndex < captured.Length; sliceIndex++)
        {
            NeuronResetEventSlice selectedSlice = source[sliceIndex]
                ?? throw new OptimizerException("Selected neuron-reset slices must contain complete slice records.");
            captured[sliceIndex] = selectedSlice;
            if (sliceIndex > 0 && !IsStrictlyAfter(captured[sliceIndex - 1], selectedSlice))
            {
                throw new OptimizerException("Selected neuron-reset slices must be numerically sorted and unique.");
            }
        }

        return Array.AsReadOnly(captured);
    }

    private bool HasEqualScalars(NeuronResetEvent other)
    {
        return string.Equals(ActionIdentitySha256, other.ActionIdentitySha256, StringComparison.Ordinal)
            && string.Equals(
                InitializationEventIdentitySha256,
                other.InitializationEventIdentitySha256,
                StringComparison.Ordinal
            )
            && string.Equals(PolicyIdentitySha256, other.PolicyIdentitySha256, StringComparison.Ordinal)
            && string.Equals(ParameterSeed, other.ParameterSeed, StringComparison.Ordinal)
            && OptimizerVariant == other.OptimizerVariant
            && string.Equals(PreParameterGenerationId, other.PreParameterGenerationId, StringComparison.Ordinal)
            && string.Equals(PostParameterGenerationId, other.PostParameterGenerationId, StringComparison.Ordinal)
            && string.Equals(
                PreNeuronResetGenerationLedgerSha256,
                other.PreNeuronResetGenerationLedgerSha256,
                StringComparison.Ordinal
            )
            && string.Equals(
                PostNeuronResetGenerationLedgerSha256,
                other.PostNeuronResetGenerationLedgerSha256,
                StringComparison.Ordinal
            );
    }

    private static bool IsStrictlyAfter(NeuronResetEventSlice prior, NeuronResetEventSlice candidate)
    {
        return candidate.BlockNumber > prior.BlockNumber
            || (candidate.BlockNumber == prior.BlockNumber && candidate.IntermediateIndex > prior.IntermediateIndex);
    }
}

internal static class NeuronResetEventContract
{
    // PRNG-001 derives the complete inclusive neuron-reset generation ceiling.
    private const int MaximumNeuronResetGeneration = 30_023_997;

    internal static int RequireGeneration(int value)
    {
        return value is >= 1 and <= MaximumNeuronResetGeneration
            ? value
            : throw new OptimizerException("Neuron-reset generation must be an integer in [1,30023997].");
    }

    internal static int RequireNonnegative(int value, string role)
    {
        return value >= 0 ? value : throw new OptimizerException($"{role} must be a nonnegative integer.");
    }

    internal static OptimizerVariant RequireOptimizerVariant(OptimizerVariant value)
    {
        try
        {
            _ = OptimizerVariantContract.GetId(value);
            return value;
        }
        catch (OptimizerConfigurationException error)
        {
            throw new OptimizerException("Optimizer variant is outside the closed OPT-STATE-001 registry.", error);
        }
    }

    internal static string RequireParameterSeed(string? value)
    {
        bool valid =
            value is { Length: 18 }
            && value.StartsWith("0x", StringComparison.Ordinal)
            && HexDigestFormat.IsLowerHex(value.AsSpan(2));

        return valid
            ? value!
            : throw new OptimizerException("Parameter seed must be 0x plus 16 lowercase hexadecimal digits.");
    }

    internal static string RequireSha256(string? value, string role)
    {
        return HexDigestFormat.IsLowerSha256(value)
            ? value
            : throw new OptimizerException($"{role} must be a 64-character lowercase SHA-256.");
    }
}
