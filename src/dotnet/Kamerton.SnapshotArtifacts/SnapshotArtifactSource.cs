using System;
using System.Globalization;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.TensorPack;

namespace Kamerton.SnapshotArtifacts;

/// <summary>
/// Owns a retained byte-authenticated stream and its physical inventory, not graph/configuration authority.
/// </summary>
internal sealed class SnapshotArtifactSource : IDisposable
{
    private readonly IDisposable? privateStage;

    private SnapshotArtifactSource(
        Stream source,
        ulong byteCount,
        string sha256,
        JsonElement inventory,
        IDisposable? privateStage
    )
    {
        Source = source;
        ByteCount = byteCount;
        Sha256 = sha256;
        Inventory = inventory;
        this.privateStage = privateStage;
    }

    internal Stream Source { get; }
    internal ulong ByteCount { get; }
    internal string Sha256 { get; }
    internal JsonElement Inventory { get; }

    /// <summary>
    /// Takes ownership immediately, authenticates every byte and record, and retains the rewound source until disposal.
    /// </summary>
    internal static SnapshotArtifactSource Authenticate(
        Stream source,
        ulong byteCount,
        string sha256,
        TensorPackResourceBudget budget,
        IDisposable? privateStage = null
    )
    {
        try
        {
            JsonElement inventory = SnapshotTensorArtifacts.ReadInventory(source, byteCount, sha256, budget);
            source.Position = 0;
            return new SnapshotArtifactSource(source, byteCount, sha256, inventory, privateStage);
        }
        catch
        {
            source.Dispose();
            privateStage?.Dispose();
            throw;
        }
    }

    internal SnapshotPayload BindStagedCopy(ArtifactReference artifact)
    {
        return artifact.Sha256 == Sha256 && artifact.ByteCount == ByteCount.ToString(CultureInfo.InvariantCulture)
            ? new SnapshotPayload(artifact, Inventory)
            : throw new InvalidDataException("Snapshot bytes changed after authenticated inventory capture.");
    }

    public void Dispose()
    {
        try
        {
            Source.Dispose();
        }
        finally
        {
            privateStage?.Dispose();
        }
    }
}
