using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Closed provider identities for the optimizer-owned neuron-reset material seam.</summary>
internal static class NeuronResetMaterialContract
{
    internal const string ConfigurationIdentity = "kamerton:configuration:1.0";
    internal const string ProviderIdentity = "kamerton:reset-material-provider:1.0";
    internal const string RouteIdentity = "kamerton:prng:neuron-reset-weight-slices:1";
    internal static string PrngSemanticsId =>
        ConsumedVersions.ReadCore().SpecVersions.GetProperty("neuron_reset_prng").GetString()!;

    internal static void RequireGeneration(int value)
    {
        if (value is < 1 or > 30_023_997)
        {
            throw new OptimizerException("neuron_reset_generation must be an integer in [1,30023997].");
        }
    }
}

/// <summary>Optimizer-derived identity of one selected intermediate unit.</summary>
internal sealed record NeuronResetSelection
{
    internal NeuronResetSelection(
        int blockNumber,
        int intermediateIndex,
        ulong updateCohortOrdinal,
        int resetGeneration
    )
    {
        if (blockNumber < 0 || intermediateIndex < 0)
        {
            throw new OptimizerException("Neuron-reset selection coordinates must be nonnegative.");
        }

        NeuronResetMaterialContract.RequireGeneration(resetGeneration);
        BlockNumber = blockNumber;
        IntermediateIndex = intermediateIndex;
        UpdateCohortOrdinal = updateCohortOrdinal;
        ResetGeneration = resetGeneration;
    }

    internal int BlockNumber { get; }

    internal int IntermediateIndex { get; }

    internal int ResetGeneration { get; }

    internal ulong UpdateCohortOrdinal { get; }
}

/// <summary>Fixed tensor axis for one row or column reset slice.</summary>
internal enum NeuronResetTensorAxis
{
    Row = 0,
    Column = 1,
}

/// <summary>One ephemeral little-endian binary32 reset slice behind a bounded source.</summary>
internal sealed class NeuronResetTensorMaterial
{
    internal const ulong TinyPayloadMaximumByteCount = 16UL * 1024UL * 1024UL;

    private readonly byte[]? tinyPayload;

    /// <summary>Bounded in-memory constructor for slices no larger than 16 MiB.</summary>
    internal NeuronResetTensorMaterial(
        string parameterName,
        NeuronResetTensorAxis axis,
        int fixedIndex,
        ulong extent,
        ulong elementCount,
        ReadOnlySpan<byte> littleEndianBinary32Payload,
        string payloadSha256
    )
        : this(
            parameterName,
            axis,
            fixedIndex,
            extent,
            elementCount,
            CaptureTiny(littleEndianBinary32Payload),
            payloadSha256
        ) { }

    /// <summary>Primary constructor for one independently reopenable bounded slice.</summary>
    internal NeuronResetTensorMaterial(
        string parameterName,
        NeuronResetTensorAxis axis,
        int fixedIndex,
        ulong extent,
        ulong elementCount,
        IOptimizerBoundedByteSource payloadSource,
        string payloadSha256
    )
    {
        ParameterName = parameterName ?? throw new OptimizerException("Reset tensor parameter name is missing.");
        Axis = axis;
        FixedIndex = fixedIndex;
        Extent = extent;
        ElementCount = elementCount;
        PayloadSource = payloadSource ?? throw new OptimizerException("Reset tensor payload source is missing.");
        PayloadSha256 = payloadSha256 ?? throw new OptimizerException("Reset tensor payload SHA-256 is missing.");
    }

    private NeuronResetTensorMaterial(
        string parameterName,
        NeuronResetTensorAxis axis,
        int fixedIndex,
        ulong extent,
        ulong elementCount,
        TinyPayloadSource payloadSource,
        string payloadSha256
    )
        : this(
            parameterName,
            axis,
            fixedIndex,
            extent,
            elementCount,
            (IOptimizerBoundedByteSource)payloadSource,
            payloadSha256
        )
    {
        tinyPayload = payloadSource.Bytes;
    }

    internal NeuronResetTensorAxis Axis { get; }

    internal ulong ElementCount { get; }

    internal ulong Extent { get; }

    internal int FixedIndex { get; }

    internal ReadOnlySpan<byte> LittleEndianBinary32Payload =>
        tinyPayload
        ?? throw new InvalidOperationException(
            "Whole-byte reset payload access is available only through the tiny adapter."
        );

    internal string ParameterName { get; }

    internal IOptimizerBoundedByteSource PayloadSource { get; }

    internal string PayloadSha256 { get; }

    private static TinyPayloadSource CaptureTiny(ReadOnlySpan<byte> payload)
    {
        return (ulong)payload.Length <= TinyPayloadMaximumByteCount
            ? new TinyPayloadSource(payload.ToArray())
            : throw new OptimizerException(
                "Reset tensor whole-byte adapter is limited to 16 MiB; use a bounded source."
            );
    }

    private sealed class TinyPayloadSource(byte[] bytes) : IOptimizerBoundedByteSource
    {
        internal byte[] Bytes { get; } = bytes;

        public ulong ByteCount => checked((ulong)Bytes.LongLength);

        public Stream OpenSource()
        {
            return new MemoryStream(Bytes, writable: false);
        }
    }
}

/// <summary>Complete three-tensor reset material for one selected intermediate unit.</summary>
internal sealed record NeuronResetSliceMaterial
{
    internal NeuronResetSliceMaterial(
        NeuronResetSelection selection,
        NeuronResetTensorMaterial upProjectionRow,
        NeuronResetTensorMaterial gateProjectionRow,
        NeuronResetTensorMaterial downProjectionColumn
    )
    {
        Selection = selection ?? throw new OptimizerException("Reset slice selection is missing.");
        UpProjectionRow = upProjectionRow ?? throw new OptimizerException("Reset up-projection row is missing.");
        GateProjectionRow = gateProjectionRow ?? throw new OptimizerException("Reset gate-projection row is missing.");
        DownProjectionColumn = downProjectionColumn
            ?? throw new OptimizerException("Reset down-projection column is missing.");
    }

    internal NeuronResetTensorMaterial DownProjectionColumn { get; }

    internal NeuronResetTensorMaterial GateProjectionRow { get; }

    internal NeuronResetSelection Selection { get; }

    internal NeuronResetTensorMaterial UpProjectionRow { get; }
}

/// <summary>Complete optimizer-owned request for deterministic reset material.</summary>
internal sealed class NeuronResetMaterialRequest : IEquatable<NeuronResetMaterialRequest>
{
    private readonly ReadOnlyCollection<NeuronResetSelection> selections;

    internal NeuronResetMaterialRequest(
        string configurationIdentity,
        string configurationSha256,
        OptimizerParameterGenerationId currentParameterGenerationId,
        string parameterSeedIdentity,
        string initializationLineageIdentitySha256,
        IReadOnlyList<NeuronResetSelection>? selections,
        string prngSemanticsId
    )
    {
        ConfigurationIdentity = configurationIdentity
            ?? throw new OptimizerException("Reset configuration identity is missing.");
        ConfigurationSha256 = configurationSha256
            ?? throw new OptimizerException("Reset configuration SHA-256 is missing.");
        CurrentParameterGenerationId = currentParameterGenerationId
            ?? throw new OptimizerException("Reset parameter generation identity is missing.");
        ParameterSeedIdentity = parameterSeedIdentity
            ?? throw new OptimizerException("Reset parameter-seed identity is missing.");
        InitializationLineageIdentitySha256 = initializationLineageIdentitySha256
            ?? throw new OptimizerException("Reset initialization lineage is missing.");
        this.selections = CaptureSelections(selections);
        PrngSemanticsId = prngSemanticsId ?? throw new OptimizerException("Reset PRNG semantics are missing.");
    }

    internal string ConfigurationIdentity { get; }

    internal string ConfigurationSha256 { get; }

    internal OptimizerParameterGenerationId CurrentParameterGenerationId { get; }

    internal string InitializationLineageIdentitySha256 { get; }

    internal string ParameterSeedIdentity { get; }

    internal string PrngSemanticsId { get; }

    internal IReadOnlyList<NeuronResetSelection> Selections => selections;

    public bool Equals(NeuronResetMaterialRequest? other)
    {
        return ReferenceEquals(this, other)
            || (other is not null && HasEqualAuthorities(other) && HasEqualSelections(other));
    }

    public override bool Equals(object? value)
    {
        return value is NeuronResetMaterialRequest other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(ConfigurationIdentity, StringComparer.Ordinal);
        hash.Add(ConfigurationSha256, StringComparer.Ordinal);
        hash.Add(CurrentParameterGenerationId);
        hash.Add(ParameterSeedIdentity, StringComparer.Ordinal);
        hash.Add(InitializationLineageIdentitySha256, StringComparer.Ordinal);
        hash.Add(PrngSemanticsId, StringComparer.Ordinal);
        foreach (NeuronResetSelection selection in selections)
        {
            hash.Add(selection);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(NeuronResetMaterialRequest? left, NeuronResetMaterialRequest? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(NeuronResetMaterialRequest? left, NeuronResetMaterialRequest? right)
    {
        return !(left == right);
    }

    private static ReadOnlyCollection<NeuronResetSelection> CaptureSelections(
        IReadOnlyList<NeuronResetSelection>? source
    )
    {
        if (source is null)
        {
            throw new OptimizerException("Reset selections are missing.");
        }

        NeuronResetSelection[] captured = new NeuronResetSelection[source.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = source[index] ?? throw new OptimizerException("Reset selection is incomplete.");
        }

        return Array.AsReadOnly(captured);
    }

    private bool HasEqualAuthorities(NeuronResetMaterialRequest other)
    {
        return string.Equals(ConfigurationIdentity, other.ConfigurationIdentity, StringComparison.Ordinal)
            && string.Equals(ConfigurationSha256, other.ConfigurationSha256, StringComparison.Ordinal)
            && CurrentParameterGenerationId == other.CurrentParameterGenerationId
            && string.Equals(ParameterSeedIdentity, other.ParameterSeedIdentity, StringComparison.Ordinal)
            && string.Equals(
                InitializationLineageIdentitySha256,
                other.InitializationLineageIdentitySha256,
                StringComparison.Ordinal
            )
            && string.Equals(PrngSemanticsId, other.PrngSemanticsId, StringComparison.Ordinal);
    }

    private bool HasEqualSelections(NeuronResetMaterialRequest other)
    {
        if (selections.Count != other.selections.Count)
        {
            return false;
        }

        for (int index = 0; index < selections.Count; index++)
        {
            if (selections[index] != other.selections[index])
            {
                return false;
            }
        }

        return true;
    }
}

/// <summary>One complete immutable provider result with an exact request echo.</summary>
internal sealed class NeuronResetMaterialResult
{
    private readonly ReadOnlyCollection<NeuronResetSliceMaterial> slices;

    internal NeuronResetMaterialResult(
        NeuronResetMaterialRequest request,
        string providerIdentity,
        string seedIdentity,
        string routeIdentity,
        string initializationLineageIdentitySha256,
        IReadOnlyList<NeuronResetSliceMaterial>? slices
    )
    {
        Request = request ?? throw new OptimizerException("Reset request echo is missing.");
        ProviderIdentity = providerIdentity ?? throw new OptimizerException("Reset provider identity is missing.");
        SeedIdentity = seedIdentity ?? throw new OptimizerException("Reset provider seed identity is missing.");
        RouteIdentity = routeIdentity ?? throw new OptimizerException("Reset route identity is missing.");
        InitializationLineageIdentitySha256 = initializationLineageIdentitySha256
            ?? throw new OptimizerException("Reset provider initialization lineage is missing.");
        this.slices = CaptureSlices(slices);
    }

    internal string InitializationLineageIdentitySha256 { get; }

    internal string ProviderIdentity { get; }

    internal NeuronResetMaterialRequest Request { get; }

    internal string RouteIdentity { get; }

    internal string SeedIdentity { get; }

    internal IReadOnlyList<NeuronResetSliceMaterial> Slices => slices;

    private static ReadOnlyCollection<NeuronResetSliceMaterial> CaptureSlices(
        IReadOnlyList<NeuronResetSliceMaterial>? source
    )
    {
        if (source is null)
        {
            throw new OptimizerException("Reset provider slices are missing.");
        }

        NeuronResetSliceMaterial[] captured = new NeuronResetSliceMaterial[source.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = source[index] ?? throw new OptimizerException("Reset provider slice is incomplete.");
        }

        return Array.AsReadOnly(captured);
    }
}
