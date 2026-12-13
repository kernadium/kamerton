using System.Collections.Generic;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Snapshot;

/// <summary>
/// Binds shared authenticated snapshot bytes to this engine's existing staged publication transaction.
/// </summary>
internal static class SnapshotPublication
{
    internal static SnapshotPayload Stage(
        ArtifactPublicationTransaction transaction,
        string name,
        IReadOnlyList<ITensorPackRecordSource> records
    )
    {
        using SnapshotArtifactSource prepared = SnapshotTensorArtifacts.Prepare(records);
        return prepared.BindStagedCopy(transaction.StageOutput(name, prepared.Source, prepared.ByteCount));
    }
}
